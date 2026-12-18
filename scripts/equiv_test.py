"""等价性测试：同一批请求分别发给官方搜索服务和重写后的服务，逐条比较返回内容。

判定标准：两边返回的 JSON 解析后完全相等（商品、顺序、字段值都相同）。
官方返回 5xx 的请求（例如缺少必填参数），只要求新服务也返回 5xx。

只用标准库。两个服务需要事先启动好。

用法：
    python3 equiv_test.py --repo /path/to/ShoppingBench \
        --official http://127.0.0.1:5631 --new http://127.0.0.1:5632 --out report.json
"""

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

GENERIC = [
    "case", "phone case", "dress", "women dress summer", "led light", "shoes men", "bag", "watch",
    "toy", "usb cable", "t shirt", "cover", "set", "black", "for", "1", "2 pcs", "wireless bluetooth earphones",
    "stainless steel water bottle", "car seat cover", "hair clip", "kids", "mini", "new 2023",
]
PRICES = [
    "100-500", "0-100", "1000-", "-300", "50-50.5", "500-100", " 100 - 500 ", "1e2-5e2", "abc-500",
    "100-xyz", "100", "100-200-300", "-", "0-0", "99.99-100.01", "10000-", "inf-", "-inf", "1_000-2_000", "nan-500",
    "\uff10-\uff11\uff10\uff10", "\uff11\uff10\uff10-\uff15\uff10\uff10", "\u0661\u0660\u0660-500", "100\uff0e5-500",
]
SERVICES = [
    "freeShipping", "COD", "official", "flashsale", "official,flashsale", "freeShipping,COD",
    "freeShipping,bogus", "bogus", "COD,COD", "official,freeShipping,COD,flashsale", " freeShipping", "cod", ",",
]
SORTS = ["order", "priceasc", "pricedesc", "foo", ""]
EXPECTED_ERRORS = {"H 缺查询词", "H 页码应报错", "I 缺参数"}      # 这几类请求官方本来就返回 5xx


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def short(title, n):
    words = [w for w in title.replace(",", " ").split() if w]
    return " ".join(words[:n])


def fetch(base, path, params, timeout=600):
    url = f"{base}{path}"
    if params is not None:
        url += "?" + urllib.parse.urlencode(params)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    dt = time.perf_counter() - t0
    try:
        data = json.loads(body)
    except Exception:
        data = None
    return status, data, dt, body


def build_cases(repo, new_base, rng):
    prod = load_jsonl(f"{repo}/data/synthesize_product_test.jsonl")
    shop = load_jsonl(f"{repo}/data/synthesize_shop_test.jsonl")
    vou = load_jsonl(f"{repo}/data/synthesize_voucher_test.jsonl")
    titles = [r["reward"]["title"][0] for r in prod]
    cases = []

    def tq():
        return short(rng.choice(titles), rng.randint(2, 6))

    def anyq():
        return rng.choice(GENERIC) if rng.random() < 0.4 else tq()

    # A 无过滤
    for _ in range(45):
        cases.append(("A 无过滤", "/find_product", {"q": tq(), "page": rng.choice([1, 1, 1, 2, 3, 5])}))
    for g in GENERIC:
        cases.append(("A 无过滤", "/find_product", {"q": g, "page": rng.choice([1, 2, 5])}))

    # B 价格
    for p in PRICES:
        for _ in range(3):
            cases.append(("B 价格", "/find_product", {"q": anyq(), "page": rng.choice([1, 1, 2, 5]), "price": p}))

    # C 服务标签
    for s in SERVICES:
        for _ in range(3):
            cases.append(("C 服务标签", "/find_product", {"q": anyq(), "page": rng.choice([1, 1, 3]), "service": s}))

    # D / E 店内搜索：用新服务定位每道店铺题第 1 件商品所在的店铺（只是为了构造输入）
    shop_cases = []
    for rec in rng.sample(shop, len(shop)):
        first = rec["reward"][0]
        _, res, _, _ = fetch(new_base, "/find_product", {"q": short(first["title"][0], 8), "page": 1})
        sid = next((p["shop_id"] for p in (res or []) if p["product_id"] == first["product_id"]), None)
        if sid:
            shop_cases.append((sid, [short(it["title"][0], rng.randint(2, 5)) for it in rec["reward"][1:]]))
        if len(shop_cases) >= 60:
            break
    for sid, qs in shop_cases[:50]:
        cases.append(("D 店内有货", "/find_product", {"q": qs[0], "page": 1, "shop_id": sid}))
    for sid, _ in shop_cases[:25]:
        cases.append(("D 店内泛词", "/find_product", {"q": rng.choice(GENERIC), "page": rng.choice([1, 2]), "shop_id": sid}))
    for (sid, _), (_, other) in zip(shop_cases[:30], reversed(shop_cases[:30])):
        cases.append(("E 店内无货", "/find_product", {"q": other[0], "page": 1, "shop_id": sid}))
    for sid in ["999999999999", "0", "abc", " "]:
        cases.append(("E 店铺不存在", "/find_product", {"q": anyq(), "page": 1, "shop_id": sid}))
    cases.append(("E 店铺为空串", "/find_product", {"q": tq(), "page": 1, "shop_id": ""}))

    # F 排序
    for s in SORTS:
        for _ in range(6):
            params = {"q": anyq(), "page": rng.choice([1, 2, 3, 4, 5]), "sort": s}
            if rng.random() < 0.5:
                params["price"] = rng.choice(["100-500", "0-100", "1000-"])
            cases.append(("F 排序", "/find_product", params))

    # G 组合
    for sid, qs in shop_cases[50:60] + shop_cases[:15]:
        params = {"q": rng.choice(qs + GENERIC[:6]), "page": rng.choice([1, 2]), "shop_id": sid}
        if rng.random() < 0.7:
            params["price"] = rng.choice(["0-1000", "100-", "-500"])
        if rng.random() < 0.6:
            params["service"] = rng.choice(["freeShipping", "COD", "official,COD"])
        if rng.random() < 0.6:
            params["sort"] = rng.choice(["order", "priceasc", "pricedesc"])
        cases.append(("G 组合", "/find_product", params))
    for _ in range(15):
        cases.append(("G 组合", "/find_product", {
            "q": anyq(), "page": rng.choice([1, 2, 5]), "price": rng.choice(PRICES[:6]),
            "service": rng.choice(SERVICES[:6]), "sort": rng.choice(SORTS[:3])}))

    # H 边界
    for pg in ["0", "6", "abc", "", "01", " 1", "1.0", "-1", "１"]:
        cases.append(("H 页码边界", "/find_product", {"q": tq(), "page": pg}))
    # 页码的特殊写法：前导零、其它文字的十进制数字（官方能读）、上标 / 带圈数字（官方会抛异常，标了"应报错"）
    for pg in ["01", "0000000001", "0000000006", "\u0663", "1\u0663", "\uff12"]:
        cases.append(("H 页码特殊写法", "/find_product", {"q": tq(), "page": pg}))
    for pg in ["\u00b2", "1\u00b2", "\u2460"]:
        cases.append(("H 页码应报错", "/find_product", {"q": tq(), "page": pg}))
    cases.append(("H 缺页码", "/find_product", {"q": tq()}))
    cases.append(("H 缺查询词", "/find_product", {"page": 1}))
    for q in ["", "the and of", "g1/2", "50% off", "a&b=c", "女 dress", '"phone case"', "phone-case", "AND OR NOT",
              "title:phone", "(case)", "x" * 300, vou[0]["query"], shop[0]["query"], prod[3]["query"]]:
        cases.append(("H 特殊查询词", "/find_product", {"q": q, "page": 1}))
    long_q = shop[1]["query"]
    cases.append(("H 长查询+价格", "/find_product", {"q": long_q, "page": 1, "price": "100-500"}))

    # I 看详情
    ids = [r["reward"]["product_id"] for r in prod]
    for i in range(0, 60, 3):
        cases.append(("I 看详情", "/view_product_information", {"product_ids": ",".join(ids[i:i + 3])}))
    for v in ["0", "nope", f"{ids[0]},nope,{ids[1]}", f"{ids[0]},{ids[0]}", f"{ids[0]},", ",", "", f" {ids[0]}"]:
        cases.append(("I 看详情边界", "/view_product_information", {"product_ids": v}))
    cases.append(("I 缺参数", "/view_product_information", {}))
    cases.append(("J 首页", "/", None))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--official", default="http://127.0.0.1:5631")
    ap.add_argument("--new", default="http://127.0.0.1:5632")
    ap.add_argument("--out", default="equiv_report.json")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cases = build_cases(args.repo, args.new, rng)
    print(f"共 {len(cases)} 条请求", flush=True)

    stats, mismatches, rows = {}, [], []
    t_off = t_new = 0.0
    n_bytes_equal = 0
    for i, (cat, path, params) in enumerate(cases, 1):
        s1, d1, dt1, b1 = fetch(args.official, path, params)
        s2, d2, dt2, b2 = fetch(args.new, path, params)
        t_off += dt1
        t_new += dt2
        n_bytes_equal += 1 if (s1 < 500 and b1 == b2) else 0
        if s1 >= 500:
            # 两边都报错只在明确标了"应报错"的用例里算通过；正常请求两边都 5xx 说明服务本身有问题
            ok = s2 >= 500 and cat in EXPECTED_ERRORS
        else:
            ok = (s1 == s2) and (d1 == d2) and d1 is not None
        st = stats.setdefault(cat, [0, 0])
        st[0] += 1
        st[1] += 1 if ok else 0
        n_items = len(d1) if isinstance(d1, list) else None
        rows.append({"cat": cat, "path": path, "params": params, "ok": ok, "official_status": s1, "new_status": s2,
                     "n_items": n_items, "official_s": round(dt1, 4), "new_s": round(dt2, 4)})
        if not ok:
            def ids(d):
                return [p.get("product_id") for p in d] if isinstance(d, list) else d
            mismatches.append({"cat": cat, "path": path, "params": params, "official_status": s1, "new_status": s2,
                               "official_ids": ids(d1), "new_ids": ids(d2)})
        if i % 25 == 0:
            print(f"  {i}/{len(cases)}  不一致 {len(mismatches)}  官方累计 {t_off:.0f}s  新服务累计 {t_new:.1f}s", flush=True)

    print("\n类别                 通过/总数")
    for cat in sorted(stats):
        total, ok = stats[cat]
        print(f"  {cat:<16} {ok}/{total}")
    total = sum(v[0] for v in stats.values())
    passed = sum(v[1] for v in stats.values())
    nonempty = sum(1 for r in rows if r["n_items"])
    print(f"\n合计 {passed}/{total} 一致；其中官方返回非空结果的请求 {nonempty} 条")
    print(f"返回内容逐字节相同的请求：{n_bytes_equal} 条")
    print(f"总耗时：官方 {t_off:.1f}s，新服务 {t_new:.2f}s，约 {t_off / max(t_new, 1e-9):.0f} 倍")
    for m in mismatches[:10]:
        print("\n不一致：", json.dumps(m, ensure_ascii=False)[:900])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"total": total, "passed": passed, "stats": stats, "mismatches": mismatches, "rows": rows},
                  f, ensure_ascii=False, indent=1)
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
