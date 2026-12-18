"""官方搜索服务（ShoppingBench/src/search_engine/server.py）的延迟与并发测试。

只用标准库，通过 HTTP 调用已经启动的服务，不依赖仓库里的任何代码。

用法：
    python3 bench_search.py --repo /path/to/ShoppingBench [--base http://127.0.0.1:5631] [--n 60]

查询的构造方式：从官方测试题的目标商品标题里取前几个词，模拟 agent 实际会发的短关键词查询。
"""

import argparse
import json
import random
import statistics
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def short_query(title, n_words=5):
    words = [w for w in title.replace(",", " ").split() if w]
    return " ".join(words[:n_words])


def call(base, path, params, timeout=300):
    url = f"{base}{path}?{urllib.parse.urlencode(params)}"
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read()
    dt = time.perf_counter() - t0
    return dt, json.loads(body)


def pct(values, p):
    if not values:
        return float("nan")
    values = sorted(values)
    k = min(len(values) - 1, max(0, int(round(p / 100 * (len(values) - 1)))))
    return values[k]


def summarize(name, lat, extra=""):
    if not lat:
        print(f"{name:<34} 无样本")
        return
    print(
        f"{name:<34} n={len(lat):<4} p50={pct(lat, 50) * 1000:8.0f}ms  p95={pct(lat, 95) * 1000:8.0f}ms  "
        f"max={max(lat) * 1000:8.0f}ms  mean={statistics.mean(lat) * 1000:8.0f}ms  {extra}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:5631")
    ap.add_argument("--n", type=int, default=60, help="每类顺序测试的查询数")
    ap.add_argument("--conc", default="8,32,64", help="并发档位")
    ap.add_argument("--conc-total", type=int, default=192, help="每个并发档位的总请求数")
    ap.add_argument("--rate", default="", help="固定到达速率档位（次/秒），如 40,80,160；留空则不测")
    ap.add_argument("--rate-seconds", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    prod = load_jsonl(f"{args.repo}/data/synthesize_product_test.jsonl")
    shop = load_jsonl(f"{args.repo}/data/synthesize_shop_test.jsonl")

    # ---- 1. 普通查询：单品题的目标标题前 5 个词 ----
    plain = []
    for rec in random.sample(prod, min(args.n, len(prod))):
        title = rec["reward"]["title"][0]
        plain.append({"q": short_query(title), "page": 1})

    # 预热（JVM 与文件缓存）
    for params in plain[:5]:
        call(args.base, "/find_product", params)

    lat = {k: [] for k in ["plain", "price", "service", "page5", "shop", "shop_miss", "detail"]}
    hits_first = 0

    for params in plain:
        dt, res = call(args.base, "/find_product", params)
        lat["plain"].append(dt)
        hits_first += 1 if res else 0
    summarize("1 普通查询（只有关键词）", lat["plain"], f"有结果 {hits_first}/{len(plain)}")

    # ---- 2. 带价格区间 ----
    for rec in random.sample(prod, min(args.n, len(prod))):
        title = rec["reward"]["title"][0]
        dt, _ = call(args.base, "/find_product", {"q": short_query(title), "page": 1, "price": "100-500"})
        lat["price"].append(dt)
    summarize("2 关键词 + 价格区间 100-500", lat["price"])

    # ---- 3. 带服务标签 ----
    for rec in random.sample(prod, min(args.n, len(prod))):
        title = rec["reward"]["title"][0]
        dt, _ = call(args.base, "/find_product", {"q": short_query(title), "page": 1, "service": "freeShipping,COD"})
        lat["service"].append(dt)
    summarize("3 关键词 + 两个服务标签", lat["service"])

    # ---- 4. 翻到第 5 页 ----
    for params in plain[: max(10, args.n // 2)]:
        dt, _ = call(args.base, "/find_product", {**params, "page": 5})
        lat["page5"].append(dt)
    summarize("4 普通查询第 5 页", lat["page5"])

    # ---- 5. 店内搜索：先定位第 1 件商品所在店铺，再在该店搜第 2 件 ----
    shop_cases = []
    for rec in random.sample(shop, min(len(shop), args.n * 2)):
        items = rec["reward"]
        first, second = items[0], items[1]
        _, res = call(args.base, "/find_product", {"q": short_query(first["title"][0], 8), "page": 1})
        sid = next((p["shop_id"] for p in res if p["product_id"] == first["product_id"]), None)
        if sid is None:
            continue
        shop_cases.append((sid, short_query(second["title"][0])))
        if len(shop_cases) >= args.n:
            break
    found = 0
    for sid, q in shop_cases:
        dt, res = call(args.base, "/find_product", {"q": q, "page": 1, "shop_id": sid})
        lat["shop"].append(dt)
        found += 1 if res else 0
    summarize("5 店内搜索（关键词 + shop_id）", lat["shop"], f"有结果 {found}/{len(shop_cases)}")

    # ---- 6. 店内搜索但该店没有这类商品（最坏情况：要扫完全部候选） ----
    for (sid, _), other in zip(shop_cases, reversed(shop_cases)):
        dt, res = call(args.base, "/find_product", {"q": other[1], "page": 1, "shop_id": sid})
        lat["shop_miss"].append(dt)
    summarize("6 店内搜索，店里没有该商品", lat["shop_miss"])

    # ---- 7. 看详情（一次 3 个商品） ----
    ids = [rec["reward"]["product_id"] for rec in prod]
    for i in range(0, min(len(ids), args.n * 3), 3):
        dt, _ = call(args.base, "/view_product_information", {"product_ids": ",".join(ids[i : i + 3])})
        lat["detail"].append(dt)
    summarize("7 看详情（一次 3 个商品）", lat["detail"])

    # ---- 8. 并发：混合负载（普通 60% / 价格 15% / 店内 25%） ----
    mixed = []
    for i in range(args.conc_total):
        r = random.random()
        if r < 0.60 or not shop_cases:
            mixed.append(random.choice(plain))
        elif r < 0.75:
            mixed.append({**random.choice(plain), "price": "100-500"})
        else:
            sid, q = random.choice(shop_cases)
            mixed.append({"q": q, "page": 1, "shop_id": sid})

    print()
    for c in [int(x) for x in args.conc.split(",") if x]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            lats = list(ex.map(lambda p: call(args.base, "/find_product", p)[0], mixed))
        wall = time.perf_counter() - t0
        summarize(f"8 并发 {c}（混合负载）", lats, f"总耗时 {wall:.1f}s  吞吐 {len(mixed) / wall:.1f} 次/秒")

    # ---- 9. 固定到达速率：每秒发 R 个请求，不管前面的是否返回（更接近训练时的实际负载） ----
    # 延迟从"计划发出的时刻"算起，所以包含了排队等待的时间。
    if args.rate:
        print()
    for rate in [int(x) for x in args.rate.split(",") if x]:
        n = int(rate * args.rate_seconds)
        jobs = [random.choice(mixed) for _ in range(n)]
        start = time.perf_counter() + 0.2

        def timed(i_and_params):
            i, params = i_and_params
            due = start + i / rate
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            call(args.base, "/find_product", params)
            return time.perf_counter() - due

        with ThreadPoolExecutor(max_workers=min(512, max(64, rate * 4))) as ex:
            lats = list(ex.map(timed, enumerate(jobs)))
        summarize(f"9 每秒 {rate} 个请求，持续 {args.rate_seconds:.0f}s", lats)


if __name__ == "__main__":
    main()
