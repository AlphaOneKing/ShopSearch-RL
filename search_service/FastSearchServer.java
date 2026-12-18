import com.fasterxml.jackson.core.JsonGenerator;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import io.anserini.search.SimpleSearcher;
import io.anserini.search.query.BagOfWordsQueryGenerator;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Pattern;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.MultiBits;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.util.Bits;

/**
 * ShoppingBench 官方搜索服务（src/search_engine/server.py）的等价重写。
 *
 * 目标：同样的请求，返回的商品、顺序、字段与官方完全一致，只是更快。
 *
 * 官方的做法：每次查询先按 BM25 取出最多 10 万个商品（连同完整内容），再在 Python 里逐个
 * 按店铺 / 价格 / 服务标签过滤，凑满 50 个为止。耗时与取回条数成正比，且同一时间只能处理一个请求。
 *
 * 这里的做法：
 *   1. 启动时把每个商品的店铺、价格、服务标签、销量读进内存数组（按 Lucene 内部文档号索引）。
 *   2. 查询时只向 Lucene 要"文档号 + 排名"，不取商品内容；过滤在内存数组上完成。
 *   3. 没有任何过滤条件时只取前 50 名（后面的用不到）。
 *   4. 只对最终要返回的那一页（最多 10 个）读取商品内容。
 *   5. 多线程处理请求。
 *
 * 排序规则与官方用的 Anserini SimpleSearcher 相同：BM25(k1=0.9, b=0.4) 分数降序，
 * 同分时按商品编号的字符串顺序（BREAK_SCORE_TIES_BY_DOCID）。分析器和相似度直接取自
 * SimpleSearcher 实例，不自己另配。
 */
public class FastSearchServer {
  static final int CAPACITY = 100000;
  static final int PAGE_SIZE = 10;
  static final int MAX_PAGE = 5;
  static final int MAX_KEEP = MAX_PAGE * PAGE_SIZE;

  // Flask 的 jsonify 默认按键名排序输出，这里保持相同的键顺序。
  static final String[] SEARCH_FIELDS = {"price", "product_id", "service", "shop_id", "sold_count", "title"};
  static final String[] INFORMATION_FIELDS = {"attributes", "description", "product_id", "short_description", "sku_options"};
  static final List<String> SERVICES = List.of("official", "freeShipping", "COD", "flashsale");

  // 与 io.anserini.search.SimpleSearcher.BREAK_SCORE_TIES_BY_DOCID 的定义相同。
  static final Sort SORT = new Sort(SortField.FIELD_SCORE, new SortField("id", SortField.Type.STRING_VAL));

  static final ObjectMapper MAPPER = new ObjectMapper();
  static final Set<String> RAW_ONLY = Set.of("raw");
  static final Pattern PY_FLOAT =
      Pattern.compile("[+-]?(\\d+(_\\d+)*(\\.(\\d+(_\\d+)*)?)?|\\.\\d+(_\\d+)*)([eE][+-]?\\d+(_\\d+)*)?");

  /** 借 SimpleSearcher 的构造逻辑拿到与官方完全相同的 reader / analyzer / similarity。 */
  static class Core extends SimpleSearcher {
    Core(String indexDir) throws IOException {
      super(indexDir);
    }

    IndexReader reader() {
      return reader;
    }
  }

  static IndexReader reader;
  static IndexSearcher searcher;
  static Analyzer analyzer;

  // 按 Lucene 内部文档号索引的商品元数据。
  static int[] shopCode;      // 店铺编号的整数代码；-1 表示该字段不是字符串（与任何查询都不相等）
  static double[] price;
  static double[] soldCount;
  static byte[] serviceMask;  // 第 i 位 = 是否带 SERVICES[i]
  static final ConcurrentHashMap<String, Integer> shopCodes = new ConcurrentHashMap<>();

  static final AtomicLong nRequests = new AtomicLong();

  // ---- 过载保护。目标：同时在算的请求不超过 threads 个；等着算的不超过 MAX_WAITING 个、每个最多等 MAX_QUEUE_NANOS；
  // 再多的请求立刻回 503，不排队，所以排队占的内存有上限。/health 不参加排队，服务再忙也能马上回答。
  //
  // 做法：每个请求一来就有自己的线程（线程池不设队列），在 handle() 里先拿"计算名额"（WORK）再干活。
  // 线程池的上限是 threads + MAX_WAITING + 8；连这个上限也满了时，请求交给一个专门的线程去回 503（SHED）。
  // 早先的做法是固定大小的线程池加一个不限长的队列，超时只在请求出队时才检查：慢查询把线程占满之后，
  // 后来的请求（包括 /health）会无限堆在队列里。
  static final int MAX_WAITING = 256;
  static final long MAX_QUEUE_NANOS = TimeUnit.SECONDS.toNanos(15);
  // 一个请求从到达算起最多活这么久；等别的线程正在算的同一个查询时，等到这个期限为止
  static final long REQUEST_BUDGET_NANOS = TimeUnit.SECONDS.toNanos(30);
  static java.util.concurrent.Semaphore WORK;
  static final AtomicInteger nWaiting = new AtomicInteger();
  static final ThreadLocal<Boolean> SHED = ThreadLocal.withInitial(() -> false);
  static final ThreadLocal<Boolean> HOLDS_PERMIT = ThreadLocal.withInitial(() -> false);
  static final ThreadLocal<Long> DEADLINE = new ThreadLocal<>();
  static final AtomicLong nShed = new AtomicLong();
  static final AtomicLong nShedInline = new AtomicLong();
  static String indexPath = "";
  // 索引内容的指纹：每个商品原始记录的 SHA-256 取前 16 字节，全部加起来（与顺序无关）。
  // 同一批商品不管建索引时怎么分段、谁先谁后，指纹都相同；任何一个商品的记录变了，指纹就变。
  // 只看商品数分不出"数量相同、内容不同"的两份索引。
  static String indexId = "";
  static int nThreads = 0;

  public static void main(String[] args) {
    try {
      run(args);
    } catch (Throwable t) {
      // 启动失败（索引打不开、某个商品的记录读不出来……）必须让进程退出。
      // 否则后台线程还活着，进程不退出也不监听端口，启动脚本只能干等到超时
      t.printStackTrace();
      System.err.println("FATAL: search server failed to start");
      System.exit(1);
    }
  }

  static void run(String[] args) throws Exception {
    String indexDir = "indexes";
    String host = "127.0.0.1";
    int port = 5631;
    int threads = Math.min(32, Math.max(4, Runtime.getRuntime().availableProcessors()));
    for (int i = 0; i + 1 < args.length; i += 2) {
      switch (args[i]) {
        case "--index" -> indexDir = args[i + 1];
        case "--host" -> host = args[i + 1];
        case "--port" -> port = Integer.parseInt(args[i + 1]);
        case "--threads" -> threads = Integer.parseInt(args[i + 1]);
        default -> throw new IllegalArgumentException("unknown option " + args[i]);
      }
    }
    MAPPER.getFactory().configure(JsonGenerator.Feature.ESCAPE_NON_ASCII, true);
    indexPath = new java.io.File(indexDir).getAbsolutePath();

    long t0 = System.currentTimeMillis();
    Core core = new Core(indexDir);
    reader = core.reader();
    analyzer = core.get_analyzer();
    searcher = new IndexSearcher(reader);
    searcher.setSimilarity(core.get_similarity());
    loadMetadata(threads);
    System.err.printf(
        "metadata loaded: %d docs, %d shops, %.1fs%n",
        reader.maxDoc(), shopCodes.size(), (System.currentTimeMillis() - t0) / 1000.0);

    HttpServer server = HttpServer.create(new InetSocketAddress(host, port), 1024);
    server.createContext("/find_product", ex -> handle(ex, FastSearchServer::findProduct));
    server.createContext("/view_product_information", ex -> handle(ex, FastSearchServer::viewProductInformation));
    server.createContext("/get_product", ex -> handle(ex, FastSearchServer::getProduct));
    server.createContext("/health", ex -> handle(ex, HEALTH));
    server.createContext("/", ex -> handle(ex, USAGE));
    nThreads = threads;
    WORK = new java.util.concurrent.Semaphore(threads, true);
    // 回 503 的专用线程。它的队列也满了时，不能把请求悄悄丢掉（客户端只能干等到超时）：
    // 改由提交任务的线程（HTTP 服务的接收线程）当场回 503。这会让接收新连接慢下来，正好是过载时该有的反压。
    // /health 走到这条路上时照常回答（见 handle），所以主线程池满了也不影响健康检查。
    final ExecutorService shedder = new java.util.concurrent.ThreadPoolExecutor(
        2, 2, 0L, TimeUnit.SECONDS, new java.util.concurrent.LinkedBlockingQueue<>(2048),
        (task, executor) -> {
          nShedInline.incrementAndGet();
          try {
            task.run();
          } catch (Throwable t) {
            // 接收线程不能因为一个请求出错而退出
          }
        });
    final ExecutorService pool = new java.util.concurrent.ThreadPoolExecutor(
        threads, threads + MAX_WAITING + 8, 60L, TimeUnit.SECONDS, new java.util.concurrent.SynchronousQueue<>(),
        (task, executor) -> shedder.execute(() -> {
          SHED.set(true);
          try {
            task.run();
          } finally {
            SHED.set(false);
          }
        }));
    server.setExecutor(pool);
    server.start();
    System.err.printf("listening on %s:%d with %d threads%n", host, port, threads);
    System.err.println("Load indexes done.");
  }

  // ---------------------------------------------------------------- 启动时载入元数据

  static void loadMetadata(int threads) throws Exception {
    final int maxDoc = reader.maxDoc();
    shopCode = new int[maxDoc];
    price = new double[maxDoc];
    soldCount = new double[maxDoc];
    serviceMask = new byte[maxDoc];
    final Bits live = MultiBits.getLiveDocs(reader);
    final AtomicInteger nextCode = new AtomicInteger();
    final AtomicInteger anomalies = new AtomicInteger();
    final AtomicInteger badShape = new AtomicInteger();
    final AtomicLong idHi = new AtomicLong();
    final AtomicLong idLo = new AtomicLong();

    ExecutorService pool = Executors.newFixedThreadPool(threads);
    List<Future<?>> futures = new ArrayList<>();
    final int chunk = 20000;
    for (int start = 0; start < maxDoc; start += chunk) {
      final int from = start;
      final int to = Math.min(maxDoc, start + chunk);
      futures.add(pool.submit(() -> {
        StoredFields sf = reader.storedFields();
        java.security.MessageDigest sha = java.security.MessageDigest.getInstance("SHA-256");
        long hi = 0;
        long lo = 0;
        for (int d = from; d < to; d++) {
          shopCode[d] = -1;
          price[d] = Double.NaN;
          if (live != null && !live.get(d)) {
            continue;
          }
          String raw = sf.document(d, RAW_ONLY).get("raw");
          java.nio.ByteBuffer digest = java.nio.ByteBuffer.wrap(sha.digest(raw.getBytes(StandardCharsets.UTF_8)));
          hi += digest.getLong();
          lo += digest.getLong();
          JsonNode p = MAPPER.readTree(raw).get("product");
          JsonNode pid = p.get("product_id");
          JsonNode title = p.get("title");
          JsonNode sv0 = p.get("service");
          if (pid == null || !pid.isTextual() || pid.textValue().isEmpty() || title == null || !title.isTextual()
              || p.get("shop_id") == null || !p.get("shop_id").isTextual() || sv0 == null || !sv0.isArray()) {
            if (badShape.incrementAndGet() <= 3) {
              System.err.printf("WARNING: unusual product record: product_id=%s title=%s shop_id=%s service=%s%n",
                  pid, title == null ? null : title.getNodeType(), p.get("shop_id"), sv0 == null ? null : sv0.getNodeType());
            }
          }
          JsonNode shop = p.get("shop_id");
          if (shop != null && shop.isTextual()) {
            shopCode[d] = shopCodes.computeIfAbsent(shop.textValue(), k -> nextCode.getAndIncrement());
          }
          JsonNode pr = p.get("price");
          JsonNode sc = p.get("sold_count");
          if (pr == null || !pr.isNumber() || sc == null || !sc.isNumber()) {
            anomalies.incrementAndGet();
          }
          price[d] = pr != null && pr.isNumber() ? pr.doubleValue() : Double.NaN;
          soldCount[d] = sc != null && sc.isNumber() ? sc.doubleValue() : Double.NaN;
          int mask = 0;
          JsonNode sv = p.get("service");
          if (sv != null && sv.isArray()) {
            for (JsonNode s : sv) {
              int idx = s.isTextual() ? SERVICES.indexOf(s.textValue()) : -1;
              if (idx >= 0) {
                mask |= 1 << idx;
              }
            }
          }
          serviceMask[d] = (byte) mask;
        }
        idHi.addAndGet(hi);
        idLo.addAndGet(lo);
        return null;
      }));
    }
    try {
      for (Future<?> f : futures) {
        f.get();
      }
    } finally {
      // 某一块读失败时 f.get() 会抛异常：不管成功失败都要把线程池关掉，否则这些线程会让进程一直不退出
      pool.shutdownNow();
    }
    indexId = String.format("%016x%016x", idHi.get(), idLo.get());
    if (badShape.get() > 0) {
      System.err.printf("WARNING: %d docs lack a string product_id / title / shop_id or a service array%n", badShape.get());
    }
    if (anomalies.get() > 0) {
      System.err.printf("WARNING: %d docs have a non-numeric price or sold_count%n", anomalies.get());
    }
    if (reader.numDocs() != maxDoc) {
      System.err.printf("WARNING: index has deleted docs (numDocs=%d, maxDoc=%d)%n", reader.numDocs(), maxDoc);
    }
  }

  // ---------------------------------------------------------------- /find_product

  static JsonNode findProduct(Map<String, String> args) throws IOException {
    ArrayNode out = MAPPER.createArrayNode();

    // 以下四步解析与官方 process_page / process_price / process_sort / process_service 逐条对应。
    Integer page = parsePage(args.get("page"));
    Double[] range = parsePrice(args.get("price"));
    String sort = parseSort(args.get("sort"));
    int serviceReq = parseService(args.get("service"));

    if (page == null) {
      return out;
    }
    String q = args.get("q");
    if (q == null) {
      throw new IllegalArgumentException("missing parameter q");
    }

    String shopId = args.get("shop_id");
    boolean byShop = shopId != null && !shopId.isEmpty();
    Double low = range[0];
    Double high = range[1];
    boolean filtered = byShop || low != null || high != null || serviceReq != 0;

    int[] keep = new int[MAX_KEEP];
    int n = 0;
    Integer code = byShop ? shopCodes.get(shopId) : null;
    if (!byShop || code != null) {  // 库里没有这家店时不可能有结果，直接跳过检索
      int wantShop = byShop ? code : -1;
      // 如果前 10 万名的完整排名已在缓存里，无论当前需要多少条都直接复用缓存，省去 Lucene 检索。
      int[] cachedDeep = DEEP_CACHE.get(q);
      if (cachedDeep != null) {
        n = filterDocs(cachedDeep, byShop, wantShop, low, high, serviceReq, keep);
      } else {
        // 取回条数分档。排名靠前的一段本来就是前 10 万名的开头，所以在小档里凑满 50 个，
        // 与扫完 10 万名得到的是同一批商品。
        //   没有过滤条件：不会跳过任何商品，只看前 50 名。
        //   只有价格 / 服务标签：先看前 2000 名，不够再看前 10 万名。
        //   指定了店铺：一家店的商品很少，小档几乎凑不满，直接看前 10 万名。
        int[] stages;
        if (!filtered) {
          stages = new int[] {MAX_KEEP};
        } else if (byShop) {
          stages = new int[] {CAPACITY};
        } else {
          stages = new int[] {2000, CAPACITY};
        }
        for (int k : stages) {
          int[] ranked = rankedDocs(q, k);
          n = filterDocs(ranked, byShop, wantShop, low, high, serviceReq, keep);
          if (n >= MAX_KEEP || ranked.length < k) {
            break;  // 已凑满，或者匹配的商品已经全部看过
          }
        }
      }
    }

    // 排序只作用于这最多 50 个商品，且是稳定排序（与 Python list.sort 一致）。
    List<Integer> docs = new ArrayList<>(n);
    for (int i = 0; i < n; i++) {
      docs.add(keep[i]);
    }
    if ("order".equals(sort)) {
      docs.sort((a, b) -> cmp(soldCount[b], soldCount[a]));
    } else if ("priceasc".equals(sort)) {
      docs.sort((a, b) -> cmp(price[a], price[b]));
    } else if ("pricedesc".equals(sort)) {
      docs.sort((a, b) -> cmp(price[b], price[a]));
    }

    StoredFields sf = reader.storedFields();
    int from = (page - 1) * PAGE_SIZE;
    int to = Math.min(docs.size(), page * PAGE_SIZE);
    for (int i = from; i < to; i++) {
      JsonNode p = MAPPER.readTree(sf.document(docs.get(i), RAW_ONLY).get("raw")).get("product");
      out.add(project(p, SEARCH_FIELDS));
    }
    return out;
  }

  static int filterDocs(int[] ranked, boolean byShop, int wantShop, Double low, Double high, int serviceReq, int[] keep) {
    int n = 0;
    for (int d : ranked) {
      if (byShop && shopCode[d] != wantShop) {
        continue;
      }
      if (low != null && price[d] < low) {
        continue;
      }
      if (high != null && price[d] > high) {
        continue;
      }
      if ((serviceMask[d] & serviceReq) != serviceReq) {
        continue;
      }
      keep[n++] = d;
      if (n >= MAX_KEEP) {
        break;
      }
    }
    return n;
  }

  // 前 10 万名的文档号列表按查询词缓存。索引是只读的，同一个查询词的排名不会变，所以缓存不影响结果。
  // 训练时同一道题会同时做好几遍，查询词经常重复；IN_FLIGHT 合并并发未命中的相同查询，避免缓存击穿。
  static final int CACHE_ENTRIES = 512;  // 每项最多 10 万个 int，约 400KB
  static final Map<String, int[]> DEEP_CACHE = java.util.Collections.synchronizedMap(
      new java.util.LinkedHashMap<String, int[]>(1024, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, int[]> eldest) {
          return size() > CACHE_ENTRIES;
        }
      });
  static final ConcurrentHashMap<String, CompletableFuture<int[]>> DEEP_IN_FLIGHT = new ConcurrentHashMap<>();

  static int[] queryLucene(String q, int k) throws IOException {
    Query query = new BagOfWordsQueryGenerator().buildQuery("contents", analyzer, q);
    TopDocs rs = searcher.search(query, k, SORT, true);
    int[] docs = new int[rs.scoreDocs.length];
    for (int i = 0; i < docs.length; i++) {
      docs[i] = rs.scoreDocs[i].doc;
    }
    return docs;
  }

  /** 按官方的排序规则返回前 k 名的 Lucene 文档号（不读取商品内容）。 */
  static int[] rankedDocs(String q, int k) throws IOException {
    int[] cached = DEEP_CACHE.get(q);
    if (cached != null) {
      return cached;
    }
    if (k < CAPACITY) {
      return queryLucene(q, k);
    }
    CompletableFuture<int[]> mine = new CompletableFuture<>();
    CompletableFuture<int[]> existing = DEEP_IN_FLIGHT.putIfAbsent(q, mine);
    if (existing != null) {
      // 等别人算的时候自己不干活：把计算名额让出来，等到了结果之后的过滤和取商品很轻，不再重新排队
      if (HOLDS_PERMIT.get()) {
        HOLDS_PERMIT.set(false);
        WORK.release();
      }
      Long deadline = DEADLINE.get();
      long waitNanos = deadline == null ? REQUEST_BUDGET_NANOS : Math.max(0L, deadline - System.nanoTime());
      try {
        return existing.get(waitNanos, TimeUnit.NANOSECONDS);
      } catch (TimeoutException e) {
        throw new IOException("timed out waiting for an in-flight search of the same query", e);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IOException("interrupted waiting for in-flight search", e);
      } catch (ExecutionException e) {
        Throwable cause = e.getCause();
        if (cause instanceof IOException ioe) {
          throw ioe;
        }
        if (cause instanceof RuntimeException re) {
          throw re;
        }
        throw new IOException(cause);
      }
    }
    try {
      int[] docs = queryLucene(q, CAPACITY);
      DEEP_CACHE.put(q, docs);
      mine.complete(docs);
      return docs;
    } catch (Throwable t) {
      mine.completeExceptionally(t);
      if (t instanceof IOException ioe) {
        throw ioe;
      }
      if (t instanceof RuntimeException re) {
        throw re;
      }
      if (t instanceof Error err) {
        throw err;
      }
      throw new IOException(t);
    } finally {
      DEEP_IN_FLIGHT.remove(q, mine);
    }
  }

  static int cmp(double a, double b) {
    if (a < b) {
      return -1;
    }
    if (a > b) {
      return 1;
    }
    if (Double.isNaN(a)) {
      return Double.isNaN(b) ? 0 : 1;
    }
    if (Double.isNaN(b)) {
      return -1;
    }
    return 0;
  }

  static ObjectNode project(JsonNode product, String[] fields) {
    ObjectNode o = MAPPER.createObjectNode();
    for (String f : fields) {
      o.set(f, product.get(f));
    }
    return o;
  }

  /**
   * 与官方 process_page 逐条对应：
   *   if not page or not page.isdigit() or not (1 <= int(page) <= MAX_PAGE): return None
   * 三个细节：
   *   1. 前导零不影响取值（"0000000001" 是第 1 页）。
   *   2. 其它文字里的十进制数字（如阿拉伯-印度数字）Python 的 int() 能读，这里也按数值读。
   *   3. 上标、带圈数字这类字符，Python 的 isdigit() 认但 int() 不认，官方会抛异常返回 500，这里同样抛异常。
   */
  static Integer parsePage(String page) {
    if (page == null || page.isEmpty()) {
      return null;
    }
    long v = 0;
    boolean digitButNotDecimal = false;
    for (int i = 0; i < page.length(); ) {
      int cp = page.codePointAt(i);
      i += Character.charCount(cp);
      if (Character.isDigit(cp)) {
        v = Math.min(v * 10 + Character.digit(cp, 10), 1_000_000L);  // 封顶即可，反正超过 MAX_PAGE 就无效
      } else if (Character.getType(cp) == Character.OTHER_NUMBER
          && Character.getNumericValue(cp) >= 0 && Character.getNumericValue(cp) <= 9) {
        digitButNotDecimal = true;
      } else {
        return null;
      }
    }
    if (digitButNotDecimal) {
      throw new NumberFormatException("invalid literal for int() with base 10: '" + page + "'");
    }
    return (v >= 1 && v <= MAX_PAGE) ? (int) v : null;
  }

  static Double[] parsePrice(String s) {
    Double[] none = {null, null};
    if (s == null || s.isEmpty() || !s.contains("-")) {
      return none;
    }
    String[] parts = s.split("-", -1);
    if (parts.length != 2) {
      return none;
    }
    return new Double[] {pyFloat(parts[0]), pyFloat(parts[1])};
  }

  /** 模拟 Python 的 float(x)，解析失败返回 null（对应官方的 convert_str_to_float）。 */
  /** 把其它文字里的十进制数字（全角、阿拉伯-印度数字等）换成 ASCII 数字。Python 的 float() 认这些写法。 */
  static String asciiDigits(String s) {
    StringBuilder sb = null;
    for (int i = 0; i < s.length(); ) {
      int cp = s.codePointAt(i);
      int n = Character.charCount(cp);
      if (cp > 127 && Character.isDigit(cp)) {
        if (sb == null) {
          sb = new StringBuilder(s.length()).append(s, 0, i);
        }
        sb.append((char) ('0' + Character.digit(cp, 10)));
      } else if (sb != null) {
        sb.appendCodePoint(cp);
      }
      i += n;
    }
    return sb == null ? s : sb.toString();
  }

  static Double pyFloat(String s) {
    String t = asciiDigits(s.strip());
    String lower = t.toLowerCase();
    String unsigned = lower.startsWith("+") || lower.startsWith("-") ? lower.substring(1) : lower;
    if (unsigned.equals("inf") || unsigned.equals("infinity")) {
      return lower.startsWith("-") ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
    }
    if (unsigned.equals("nan")) {
      return Double.NaN;
    }
    if (!PY_FLOAT.matcher(t).matches()) {
      return null;
    }
    return Double.parseDouble(t.replace("_", ""));
  }

  static String parseSort(String s) {
    return ("order".equals(s) || "priceasc".equals(s) || "pricedesc".equals(s)) ? s : null;
  }

  static int parseService(String s) {
    int mask = 0;
    if (s == null || s.isEmpty()) {
      return mask;
    }
    for (String part : s.split(",", -1)) {
      int idx = SERVICES.indexOf(part);
      if (idx >= 0) {
        mask |= 1 << idx;
      }
    }
    return mask;
  }

  // ---------------------------------------------------------------- /view_product_information

  static JsonNode viewProductInformation(Map<String, String> args) throws IOException {
    ArrayNode out = MAPPER.createArrayNode();
    String ids = args.get("product_ids");
    if (ids == null) {
      throw new IllegalArgumentException("missing parameter product_ids");
    }
    StoredFields sf = reader.storedFields();
    for (String id : ids.split(",", -1)) {
      TopDocs rs = searcher.search(new TermQuery(new Term("id", id)), 1);
      if (rs.scoreDocs.length == 0) {
        continue;
      }
      JsonNode p = MAPPER.readTree(sf.document(rs.scoreDocs[0].doc, RAW_ONLY).get("raw")).get("product");
      out.add(project(p, INFORMATION_FIELDS));
    }
    return out;
  }

  // ---------------------------------------------------------------- /get_product（官方没有的内部接口）
  //
  // 按商品编号返回完整的商品记录（全部字段），给判分程序和 calc_checkout 工具用。
  // 模型用的两个接口（/find_product、/view_product_information）不受影响。

  static JsonNode getProduct(Map<String, String> args) throws IOException {
    ArrayNode out = MAPPER.createArrayNode();
    String ids = args.get("product_ids");
    if (ids == null) {
      throw new IllegalArgumentException("missing parameter product_ids");
    }
    StoredFields sf = reader.storedFields();
    for (String id : ids.split(",", -1)) {
      TopDocs rs = searcher.search(new TermQuery(new Term("id", id)), 1);
      if (rs.scoreDocs.length == 0) {
        continue;
      }
      out.add(MAPPER.readTree(sf.document(rs.scoreDocs[0].doc, RAW_ONLY).get("raw")).get("product"));
    }
    return out;
  }

  static JsonNode usage(Map<String, String> args) {
    ObjectNode o = MAPPER.createObjectNode();
    o.put("/find_product", "q,page,shop_id,price,sort,service");
    o.put("/view_product_information", "product_ids");
    return o;
  }

  /** 服务的自述：启动脚本用它确认"端口上确实是这个搜索服务、索引已经载入"，而不只是有东西在监听。 */
  static JsonNode health(Map<String, String> args) {
    ObjectNode o = MAPPER.createObjectNode();
    o.put("service", "shopsearch-fast");
    o.put("docs", reader.numDocs());
    o.put("index", indexPath);
    o.put("index_id", indexId);
    o.put("requests", nRequests.get());
    o.put("shed", nShed.get());
    o.put("shed_inline", nShedInline.get());
    o.put("busy", WORK == null ? 0 : nThreads - WORK.availablePermits());
    o.put("waiting", nWaiting.get());
    return o;
  }

  // ---------------------------------------------------------------- HTTP 外壳

  interface Handler {
    JsonNode apply(Map<String, String> args) throws Exception;
  }

  static final Handler HEALTH = FastSearchServer::health;
  static final Handler USAGE = FastSearchServer::usage;

  static void handle(HttpExchange ex, Handler h) throws IOException {
    int status = 200;
    byte[] body;
    final long arrived = System.nanoTime();
    final boolean light = h == HEALTH || h == USAGE;      // 不查索引的两个接口：不占计算名额，再忙也立刻回答
    String refuse = null;
    boolean acquired = false;
    if (!light) {
      if (SHED.get()) {
        refuse = "overloaded: too many requests in progress";
      } else if (nWaiting.incrementAndGet() > MAX_WAITING) {
        nWaiting.decrementAndGet();
        refuse = "overloaded: too many requests waiting";
      } else {
        try {
          acquired = WORK.tryAcquire(MAX_QUEUE_NANOS, TimeUnit.NANOSECONDS);
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
        } finally {
          nWaiting.decrementAndGet();
        }
        if (!acquired) {
          refuse = "overloaded: the request waited too long for a free worker";
        }
      }
    }
    if (refuse != null) {
      nShed.incrementAndGet();
      ObjectNode err = MAPPER.createObjectNode();
      err.put("error", refuse);
      body = toFlaskJson(err).getBytes(StandardCharsets.UTF_8);
      ex.getResponseHeaders().set("Content-Type", "application/json");
      ex.sendResponseHeaders(503, body.length);
      try (OutputStream os = ex.getResponseBody()) {
        os.write(body);
      }
      return;
    }
    HOLDS_PERMIT.set(acquired);
    DEADLINE.set(arrived + REQUEST_BUDGET_NANOS);
    try {
      body = toFlaskJson(h.apply(parseQuery(ex.getRequestURI().getRawQuery()))).getBytes(StandardCharsets.UTF_8);
    } catch (Exception e) {
      status = 500;
      ObjectNode err = MAPPER.createObjectNode();
      err.put("error", String.valueOf(e));
      body = toFlaskJson(err).getBytes(StandardCharsets.UTF_8);
    } finally {
      if (HOLDS_PERMIT.get()) {
        HOLDS_PERMIT.set(false);
        WORK.release();
      }
      DEADLINE.remove();
    }
    nRequests.incrementAndGet();
    ex.getResponseHeaders().set("Content-Type", "application/json");
    ex.sendResponseHeaders(status, body.length);
    try (OutputStream os = ex.getResponseBody()) {
      os.write(body);
    }
  }

  // ---------------------------------------------------------------- 与 Flask jsonify 逐字节一致的输出
  //
  // 官方用 Flask 的 jsonify 输出：所有层级的键按码点排序、紧凑分隔符、非 ASCII 字符转成小写的 \\uXXXX、
  // 浮点数用 Python 的 repr 写法、末尾加一个换行。这里照同样的规则写，使返回内容与官方逐字节相同。

  static String toFlaskJson(JsonNode n) {
    StringBuilder sb = new StringBuilder(1024);
    writePy(sb, n);
    sb.append('\n');
    return sb.toString();
  }

  static final java.util.Comparator<String> BY_CODE_POINT = (a, b) -> {
    int i = 0;
    int j = 0;
    while (i < a.length() && j < b.length()) {
      int ca = a.codePointAt(i);
      int cb = b.codePointAt(j);
      if (ca != cb) {
        return Integer.compare(ca, cb);
      }
      i += Character.charCount(ca);
      j += Character.charCount(cb);
    }
    return Integer.compare(a.length() - i, b.length() - j);
  };

  static void writePy(StringBuilder sb, JsonNode n) {
    if (n == null || n.isNull() || n.isMissingNode()) {
      sb.append("null");
    } else if (n.isObject()) {
      java.util.TreeMap<String, JsonNode> sorted = new java.util.TreeMap<>(BY_CODE_POINT);
      n.fields().forEachRemaining(e -> sorted.put(e.getKey(), e.getValue()));
      sb.append('{');
      boolean first = true;
      for (Map.Entry<String, JsonNode> e : sorted.entrySet()) {
        if (!first) {
          sb.append(',');
        }
        first = false;
        writePyString(sb, e.getKey());
        sb.append(':');
        writePy(sb, e.getValue());
      }
      sb.append('}');
    } else if (n.isArray()) {
      sb.append('[');
      for (int i = 0; i < n.size(); i++) {
        if (i > 0) {
          sb.append(',');
        }
        writePy(sb, n.get(i));
      }
      sb.append(']');
    } else if (n.isTextual()) {
      writePyString(sb, n.textValue());
    } else if (n.isBoolean()) {
      sb.append(n.booleanValue() ? "true" : "false");
    } else if (n.isIntegralNumber()) {
      sb.append(n.bigIntegerValue().toString());
    } else if (n.isNumber()) {
      sb.append(pyRepr(n.doubleValue()));
    } else {
      sb.append(n.toString());
    }
  }

  /** Python json 在 ensure_ascii=True 时的字符串转义：空格到 ~ 之外的字符一律写成小写的 \\uXXXX。 */
  static void writePyString(StringBuilder sb, String s) {
    sb.append('"');
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      switch (c) {
        case '"' -> sb.append("\\\"");
        case '\\' -> sb.append("\\\\");
        case '\n' -> sb.append("\\n");
        case '\r' -> sb.append("\\r");
        case '\t' -> sb.append("\\t");
        case '\b' -> sb.append("\\b");
        case '\f' -> sb.append("\\f");
        default -> {
          if (c >= 0x20 && c <= 0x7e) {
            sb.append(c);
          } else {
            sb.append("\\u");
            String hex = Integer.toHexString(c);
            for (int k = hex.length(); k < 4; k++) {
              sb.append('0');
            }
            sb.append(hex);
          }
        }
      }
    }
    sb.append('"');
  }

  /** Python 的 repr(float)：最短可还原的十进制写法；指数小于 -4 或不小于 16 时用科学计数法。 */
  static String pyRepr(double d) {
    if (Double.isNaN(d)) {
      return "NaN";
    }
    if (Double.isInfinite(d)) {
      return d > 0 ? "Infinity" : "-Infinity";
    }
    String sign = (d < 0 || (d == 0 && 1 / d < 0)) ? "-" : "";
    double a = Math.abs(d);
    if (a == 0) {
      return sign + "0.0";
    }
    java.math.BigDecimal bd = new java.math.BigDecimal(Double.toString(a)).stripTrailingZeros();
    String digits = bd.unscaledValue().toString();
    int decpt = digits.length() - bd.scale();  // 数值 = 0.digits × 10^decpt
    StringBuilder sb = new StringBuilder(sign);
    if (decpt <= -4 || decpt > 16) {
      sb.append(digits.charAt(0));
      if (digits.length() > 1) {
        sb.append('.').append(digits, 1, digits.length());
      }
      int exp = decpt - 1;
      sb.append('e').append(exp < 0 ? '-' : '+');
      String e = Integer.toString(Math.abs(exp));
      if (e.length() < 2) {
        sb.append('0');
      }
      sb.append(e);
    } else if (decpt <= 0) {
      sb.append("0.");
      for (int i = 0; i < -decpt; i++) {
        sb.append('0');
      }
      sb.append(digits);
    } else if (digits.length() <= decpt) {
      sb.append(digits);
      for (int i = digits.length(); i < decpt; i++) {
        sb.append('0');
      }
      sb.append(".0");
    } else {
      sb.append(digits, 0, decpt).append('.').append(digits, decpt, digits.length());
    }
    return sb.toString();
  }

  /** 与 Flask 的 request.args.get 一致：同名参数取第一个，"+" 解码为空格。 */
  static Map<String, String> parseQuery(String raw) {
    Map<String, String> m = new HashMap<>();
    if (raw == null || raw.isEmpty()) {
      return m;
    }
    for (String pair : raw.split("&")) {
      if (pair.isEmpty()) {
        continue;
      }
      int eq = pair.indexOf('=');
      String k = URLDecoder.decode(eq < 0 ? pair : pair.substring(0, eq), StandardCharsets.UTF_8);
      String v = eq < 0 ? "" : URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8);
      m.putIfAbsent(k, v);
    }
    return m;
  }
}
