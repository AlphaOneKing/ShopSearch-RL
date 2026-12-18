"""商品判定规则：官方评测规则的移植。

对应官方的两个文件：
  - ShoppingBench/src/agent/rewards/orm.py      → rule_score（逐条检查标题、价格、服务标签、SKU 和属性）
  - ShoppingBench/src/agent/run_evaluate.py     → evaluate_recommendation（单品 / 店铺 / 用券三类题的成功条件）

与官方的唯一差别是标题相似度函数可以替换：正式评测用官方指定的向量模型（EmbeddingTitleSim），
单元测试和没有模型的环境用词重合度（LexicalTitleSim，仅供开发，不是官方口径）。
"""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from typing import Callable, Optional

from .checkout import checkout

TitleSim = Callable[[str, str], float]
TITLE_THRESHOLD = 0.5


class LexicalTitleSim:
    """词集合的 Jaccard 相似度。只用于开发和测试，不是官方口径。"""

    def __call__(self, product_title: str, reward_title: str) -> float:
        a = set(product_title.lower().split())
        b = set(reward_title.lower().split())
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)


class EmbeddingTitleSim:
    """官方口径：Qwen/Qwen3-Embedding-0.6B 的余弦相似度。

    官方的算法是把两个标题放在同一次 encode 调用里，再取 similarity 矩阵的 [0][1]（exact 方法）。
    这样每一对标题都要过一次模型，算过程分时太慢。所以这里分两步：
      1. 每个标题只编码一次并缓存，用缓存的向量算相似度（快）。
      2. 如果结果离阈值 0.5 很近（差距小于 exact_margin），再用官方的算法重算一遍，以它为准。
    两种算法的结果只有很小的差别：在 Mac（MPS）上实测 750 对标题，最大相差 0.0072，平均 0.0018。
    exact_margin 取 0.05，约为实测最大差距的 7 倍，所以离阈值远的时候两种算法的结论相同。

    需要安装 sentence-transformers；model_name 可以是本地目录。
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: Optional[str] = None,
                 exact_margin: float = 0.05, batch_size: int = 64, cache_size: int = 200_000):
        from sentence_transformers import SentenceTransformer  # 延迟导入，避免没装时整个包不可用

        self.model = SentenceTransformer(model_name, device=device)
        self.exact_margin = exact_margin
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._vectors: OrderedDict[str, object] = OrderedDict()
        self._exact: OrderedDict[tuple[str, str], float] = OrderedDict()
        self.n_exact_fallbacks = 0
        # 模型和两个缓存都不能多线程同时用。锁在这里面，调用方不用在外面再套一层把查商品的网络请求也锁进去
        self._lock = threading.RLock()

    def warm(self, titles) -> None:
        """成批编码还没见过的标题。判分程序会在每一步调用它，避免一个一个地过模型。"""
        with self._lock:
            self._warm(titles)

    def _warm(self, titles) -> None:
        wanted = list(dict.fromkeys(titles))
        new = [t for t in wanted if t not in self._vectors]
        if new:
            vectors = self.model.encode(new, batch_size=self.batch_size, normalize_embeddings=True)
            for t, v in zip(new, vectors):
                self._vectors[t] = v
        # 这一批标题（包括早就在缓存里的）都标成"最近用过"，再淘汰最旧的。
        # 否则缓存满时，本批里较旧的标题会被本批新加的挤掉，紧接着的读取就找不到了。
        for t in wanted:
            self._vectors.move_to_end(t)
        while len(self._vectors) > max(self.cache_size, len(wanted)):
            self._vectors.popitem(last=False)

    def fast(self, product_title: str, reward_title: str) -> float:
        with self._lock:
            self._warm([product_title, reward_title])
            return float(self._vectors[product_title] @ self._vectors[reward_title])

    def exact(self, product_title: str, reward_title: str) -> float:
        with self._lock:
            return self._exact_locked(product_title, reward_title)

    def _exact_locked(self, product_title: str, reward_title: str) -> float:
        key = (product_title, reward_title)
        if key not in self._exact:
            embeddings = self.model.encode([product_title, reward_title])
            self._exact[key] = float(self.model.similarity(embeddings, embeddings)[0][1])
            while len(self._exact) > self.cache_size:
                self._exact.popitem(last=False)
        else:
            self._exact.move_to_end(key)
        return self._exact[key]

    def __call__(self, product_title: str, reward_title: str) -> float:
        with self._lock:
            s = self.fast(product_title, reward_title)
            if abs(s - TITLE_THRESHOLD) < self.exact_margin:
                self.n_exact_fallbacks += 1
                return self.exact(product_title, reward_title)
            return s


def rule_score(
    product: dict,
    reward: dict,
    title_sim: TitleSim,
    *,
    use_id_shortcut: bool = True,
    detail_known: bool = True,
) -> tuple[float, Counter, Counter]:
    """官方 rule_score_reward 的移植，返回（满足比例, 各类条件总数, 各类条件命中数）。

    两个开关只在算过程分时用，判最终结果时保持默认值：
      use_id_shortcut=False  不走"推荐的就是目标商品则直接满分"的捷径，逐条检查条件。
      detail_known=False     模型还没看过这个商品的详情，SKU 和属性条件一律按未满足计。
    """
    total_count = 0
    hit_count = 0
    total_counter: Counter = Counter()
    hit_counter: Counter = Counter()

    if use_id_shortcut and product["product_id"] == reward["product_id"]:
        return 1, total_counter, hit_counter

    # title
    if "title" in reward:
        for title in reward["title"]:
            total_count += 1
            total_counter["title"] += 1
            if title_sim(product["title"], title) >= TITLE_THRESHOLD:
                hit_count += 1
                hit_counter["title"] += 1
    # price
    if "price" in reward:
        price = product["price"]
        for price_range in reward["price"]:
            for mode, (lower_bound, upper_bound) in price_range.items():
                total_count += 1
                total_counter["price"] += 1
                if mode == "less than" and price <= upper_bound:
                    hit_count += 1
                    hit_counter["price"] += 1
                elif mode == "greater than" and price >= lower_bound:
                    hit_count += 1
                    hit_counter["price"] += 1
                elif mode == "between" and lower_bound <= price <= upper_bound:
                    hit_count += 1
                    hit_counter["price"] += 1
    # service
    if "service" in reward:
        for serv in reward["service"]:
            total_count += 1
            total_counter["service"] += 1
            if serv in product["service"]:
                hit_count += 1
                hit_counter["service"] += 1
    # sku options & attributes：对商品的每个 SKU 选项分别算命中数，取最好的一个
    sku_flattens = [set()]
    if "sku_options" in product and product["sku_options"]:
        for option in product["sku_options"].values():
            sku_flattens.append({(k, v) for k, v in option.items()})
    attr_flatten = set()
    if "attributes" in product and product["attributes"]:
        for k, vs in product["attributes"].items():
            for v in vs:
                attr_flatten.add((k, v))
    max_total = 0
    max_hit = 0
    for sku_flatten in sku_flattens:
        cur_total = 0
        cur_hit = 0
        if "sku_options" in reward:
            for option in reward["sku_options"]:
                for k, v in option.items():
                    cur_total += 1
                    if detail_known and ((k, v) in sku_flatten or (k, v) in attr_flatten):
                        cur_hit += 1
        if "attributes" in reward:
            for attr in reward["attributes"]:
                for k, vs in attr.items():
                    for v in vs:
                        cur_total += 1
                        if detail_known and ((k, v) in sku_flatten or (k, v) in attr_flatten):
                            cur_hit += 1
        max_total = cur_total if cur_total > max_total else max_total
        max_hit = cur_hit if cur_hit > max_hit else max_hit
    total_count += max_total
    total_counter["sku & attrs"] += max_total
    hit_count += max_hit
    hit_counter["sku & attrs"] += max_hit

    if total_count == 0:
        # 题目没有任何可检查的条件。官方代码在这里会除零报错；这里按"没有满足"处理。
        return 0.0, total_counter, hit_counter
    return hit_count / total_count, total_counter, hit_counter


def infer_task_type(task: dict) -> str:
    """官方的三类题：有 voucher 字段的是用券题；reward 是列表的是店铺题；否则是单品题。"""
    if task.get("task_type") in ("product", "shop", "voucher"):
        return task["task_type"]
    if task.get("voucher"):
        return "voucher"
    return "shop" if isinstance(task["reward"], list) else "product"


def reward_items(task: dict) -> list[dict]:
    return task["reward"] if isinstance(task["reward"], list) else [task["reward"]]


def evaluate_recommendation(task: dict, product_ids: list[str], store, title_sim: TitleSim) -> dict:
    """官方 eval_product / eval_shop / eval_voucher 的移植。

    product_ids 是按顺序推荐的商品编号。官方按位置对应：第 i 个编号对第 i 件要买的商品。
    返回的 success 与官方的"success rate"口径一致。
    """
    task_type = infer_task_type(task)
    items = reward_items(task)
    found = store.get_many(product_ids)

    if task_type == "product":
        product = found.get(product_ids[0]) if product_ids else None
        if product is None:
            return {"task_type": task_type, "success": False, "rule": 0.0, "num_hits": 0, "products": []}
        rule, _, _ = rule_score(product, items[0], title_sim)
        return {"task_type": task_type, "success": rule >= 1, "rule": rule, "num_hits": 1, "products": [product]}

    rule_sum = 0.0
    num_hits = 0
    products = []
    for i, sub_reward in enumerate(items):
        if i >= len(product_ids):
            continue
        product = found.get(product_ids[i])
        if product is None:
            continue
        rule, _, _ = rule_score(product, sub_reward, title_sim)
        rule_sum += rule
        num_hits += 1
        products.append(product)
    rule = rule_sum / len(items)
    out = {"task_type": task_type, "rule": rule, "num_hits": num_hits, "products": products}

    if task_type == "shop":
        shop_ok = num_hits == len(items) and len({p["shop_id"] for p in products}) == 1
        out["shop"] = 1 if shop_ok else 0
        out["success"] = rule >= 1 and shop_ok
        return out

    voucher = task["voucher"]
    budget_ok = False
    if num_hits == len(items):
        budget_ok = bool(checkout(products, voucher, voucher["budget"])["within_budget"])
    out["budget"] = 1 if budget_ok else 0
    out["success"] = rule >= 1 and budget_ok
    return out


def final_price(task: dict, products: list[dict]) -> float:
    """推荐的这些商品最终要付多少钱：券可用就是用券后的价格，否则是总价。"""
    return checkout(products, task.get("voucher"))["final_price"]
