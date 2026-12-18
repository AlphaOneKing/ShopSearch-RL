"""把 270 万商品的 documents.jsonl 扫一遍，生成一份很小的清单，供造题时抽样用。

每行：商品编号、店铺编号、价格、可用属性个数、可用规格个数、服务标签个数、标题长度（制表符分隔）。
"可用"指键名不是配送时间这类无意义的字段。

用法：
    python3 build_catalog_meta.py --documents ../ShoppingBench/resources/documents.jsonl --out ../data/catalog_meta.tsv
"""

import argparse
import json
import os
import re
import time

JUNK_KEY = re.compile(r"delivery[_ ]time", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--documents", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    n = 0
    with open(args.documents, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            p = json.loads(line)["product"]
            n_attr = sum(1 for k, v in (p.get("attributes") or {}).items() if k and v and not JUNK_KEY.search(k))
            n_sku = sum(1 for opt in (p.get("sku_options") or {}).values() if any(not JUNK_KEY.search(k) for k in opt))
            row = (p["product_id"], p["shop_id"], p.get("price") or 0, n_attr, n_sku, len(p.get("service") or []),
                   len(p.get("title") or ""))
            fout.write("\t".join(str(x) for x in row) + "\n")
            n += 1
    print(f"{n} products → {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
