"""造题第一步：生成蓝图（抽商品、定判分条件、划分训练/dev/test），并做不需要大模型的两项质检。

不调用任何大模型。需要搜索服务在运行。

    python3 make_blueprints.py --meta ../data/catalog_meta.tsv --official-data ../ShoppingBench/data \
        --out-dir ../data/blueprints --train 11000 --dev 700 --test 420 --seed 20261204 \
        [--embedding-model ../models/Qwen3-Embedding-0.6B]

质检：
  - 可达性：目标商品用标题关键词搜不到的蓝图直接丢弃。
  - 无解题：压价之后在商品库里仍能搜到合格商品的丢弃（需要标题相似度；给了 --embedding-model 才用官方口径）。

题型配比（方案 v1.1 第 3.2 节）：单品多约束 30%、同店多品 20%、用券 25%、无解 8%、应拒绝 5%、简单 12%。
单品多约束题按 --product-oversample（默认 2 倍）多造，所以写出的蓝图总数比 --train 等参数大 30%。
"""

import argparse
import collections
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch import qc, taskgen  # noqa: E402
from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.rules import LexicalTitleSim  # noqa: E402

MIX = list(taskgen.TASK_MIX)
DIALOGUE_SHARE = 0.31   # 87% 的题型可拼历史对话，0.87 * 0.31 ≈ 27%（落在 25%–30% 区间）


def official_test_ids(data_dir):
    ids = set()
    for name in os.listdir(data_dir):
        if not name.endswith("_test.jsonl"):
            continue
        with open(os.path.join(data_dir, name), encoding="utf-8") as f:
            for line in f:
                reward = json.loads(line)["reward"]
                for item in reward if isinstance(reward, list) else [reward]:
                    ids.add(item["product_id"])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--official-data", required=True, help="官方 data 目录，用来把测试题涉及的商品和店铺排除掉")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--train", type=int, default=11000)
    ap.add_argument("--dev", type=int, default=700)
    ap.add_argument("--test", type=int, default=420)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--embedding-model", default="")
    ap.add_argument("--product-oversample", type=float, default=2.0,
                    help="单品多约束题多造的倍数。试采里这类题只有约四成能过质检，其它题型约九成，"
                         "所以多造一倍，质检后才够占 30%")
    ap.add_argument("--append", nargs=4, metavar=("KIND", "TRAIN", "DEV", "TEST"), default=None,
                    help="补造模式：不重写已有的蓝图文件，只在三份文件末尾各追加若干条指定题型的蓝图。"
                         "例如 --append product 2700 200 120。新蓝图不会用已有蓝图用过的商品，题号接着往后编")
    args = ap.parse_args()
    if args.seed == 42:
        sys.exit("种子不能用 42：官方的题就是用 42 生成的，会重新抽到官方的商品。")

    client = SearchClient(args.server)
    store = HttpProductStore(client)
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
    else:
        sim = LexicalTitleSim()
        print("注意：没有给 --embedding-model，无解题的验证用的是词重合度，不是官方口径。")

    banned_products = official_test_ids(args.official_data)
    banned_shops = {p["shop_id"] for p in store.get_many(banned_products).values()}
    print(f"排除官方测试题涉及的 {len(banned_products)} 个商品、{len(banned_shops)} 家店铺")
    t0 = time.time()
    pools = taskgen.load_pools(args.meta, banned_products, banned_shops)
    for name, pool in pools.items():
        print(f"  {name}: {len(pool.product_ids)} 个可用商品，{len(pool.by_shop)} 家店，"
              f"其中 {len(pool.shops_with_at_least(2))} 家有 2 件以上（读清单 {time.time() - t0:.0f}s）")

    os.makedirs(args.out_dir, exist_ok=True)
    append_extra = dict(zip(("train", "dev", "test"), map(int, args.append[1:]))) if args.append else {}
    for split, total in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        rng = random.Random(f"{args.seed}:{split}")
        pool = pools[split]
        multi_shops = {n: pool.shops_with_at_least(n) for n in (2, 3, 4)}
        used = set()
        existing = collections.Counter()
        out_path = os.path.join(args.out_dir, f"blueprints.{split}.jsonl")
        if args.append:
            if args.append[0] not in dict(MIX):
                sys.exit(f"--append 的题型必须是 {[k for k, _ in MIX]} 之一")
            if not os.path.exists(out_path):
                sys.exit(f"补造模式需要已有的 {out_path}")
            with open(out_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    used.update(row.get("target_product_ids") or [])
                    existing[row["kind"]] += 1
            # 换一个随机序列，否则会把已有蓝图用过的那些商品原样再抽一遍
            rng = random.Random(f"{args.seed}:{split}:append:{args.append[0]}:{existing[args.append[0]]}")
        stats = collections.Counter()
        ranks = collections.defaultdict(list)

        def fetch(ids):
            got = store.get_many(ids)
            return [got[i] for i in ids] if len(got) == len(ids) else None

        def pick_products(n):
            for _ in range(50):
                ids = rng.sample(pool.product_ids, n)
                if not used.intersection(ids):
                    return fetch(ids)
            return None

        def pick_from_one_shop(n):
            for _ in range(50):
                shop = rng.choice(multi_shops[n])
                ids = rng.sample(pool.by_shop[shop], n)
                if not used.intersection(ids):
                    return fetch(ids)
            return None

        def make(kind):
            if kind == "refuse":
                return taskgen.refuse_blueprint(rng)
            if kind in ("product", "simple", "no_solution"):
                products = pick_products(1)
                if not products:
                    return None
                if kind == "no_solution":
                    return taskgen.no_solution_blueprint(products[0], rng)
                return taskgen.product_blueprint(products[0], rng, simple=kind == "simple")
            if kind == "shop":
                products = pick_from_one_shop(rng.randint(2, 4))
                return taskgen.shop_blueprint(products, rng) if products else None
            voucher_type = rng.choice(["platform", "shop"])
            products = pick_products(rng.randint(1, 4)) if voucher_type == "platform" else pick_from_one_shop(rng.randint(2, 4))
            return taskgen.voucher_blueprint(products, voucher_type, rng) if products else None

        made = collections.Counter(existing)
        with open(out_path, "a" if args.append else "w", encoding="utf-8") as fout:
            for kind, share in MIX:
                target = round(total * share * (args.product_oversample if kind == "product" else 1.0))
                if args.append:
                    if kind != args.append[0]:
                        continue
                    target = existing[kind] + append_extra[split]
                attempts = 0
                while made[kind] < target and attempts < target * 30 + 100:
                    attempts += 1
                    bp = make(kind)
                    if bp is None:
                        stats[f"{kind}: 条件凑不上，重抽"] += 1
                        continue
                    if kind != "refuse":
                        r = qc.reachability(bp, client)
                        if not r["reachable"]:
                            stats[f"{kind}: 目标商品搜不到，丢弃"] += 1
                            continue
                        ranks[kind] += [x["rank"] for x in r["items"]]
                        bp["reachability"] = r["items"]
                    if kind == "no_solution":
                        v = qc.verify_no_solution(bp, client, store, sim)
                        if not v["no_solution"]:
                            stats["no_solution: 压价后仍有合格商品，丢弃"] += 1
                            continue
                        bp["no_solution_check"] = {"n_candidates": v["n_candidates"]}
                    bp["kind"] = kind
                    bp["split"] = split
                    bp["task_id"] = f"{split}-{kind}-{made[kind]:05d}"
                    bp["with_dialogue"] = kind in ("product", "shop", "voucher", "simple") and rng.random() < DIALOGUE_SHARE
                    used.update(bp["target_product_ids"])
                    fout.write(json.dumps(bp, ensure_ascii=False) + "\n")
                    made[kind] += 1
                    stats[f"{kind}: 通过"] += 1
        n_new = sum(made.values()) - sum(existing.values())
        print(f"\n[{split}] {'追加' if args.append else '写出'} {n_new} 条蓝图 → {out_path}（累计 {time.time() - t0:.0f}s）")
        for key in sorted(stats):
            print(f"    {key}: {stats[key]}")
        for kind, rs in ranks.items():
            rs = sorted(rs)
            print(f"    {kind}: 目标商品的搜索名次 中位数 {rs[len(rs) // 2]}，前 10 名占 {sum(r <= 10 for r in rs) / len(rs):.0%}")


if __name__ == "__main__":
    main()
