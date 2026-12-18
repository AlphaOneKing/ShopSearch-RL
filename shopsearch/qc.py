"""题目质检（方案 v1.1 第 3.3 节的四道检查里，除"判分程序探针"以外的三道，加上去重）。

  1. reachability        用合理的搜索词实测，目标商品能不能在前几页搜到。搜不到的题模型没法做。
  2. shortcut            用户原话直接搜一次，第一条就合格的题太简单，没有探索价值。
  3. verify_no_solution  无解题：确认压价之后商品库里确实找不到合格商品（带去品牌/属性词、服务过滤与按价升序的强化近似验证）。
  4. audit_backtranslation  让大模型只看题干、反向提取条件，再和出题时的条件对比，查改写有没有丢条件、改条件或漏掉同店要求。
  5. near_duplicates     题干（含历史对话用户轮）向量相似度过高的只留一条。

前三项只需要搜索服务；第 4 项需要大模型；第 5 项需要向量模型。
"""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

from .rules import infer_task_type, reward_items, rule_score

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'./+-]*")


def user_text(task: dict, strip_external: bool = True) -> str:
    """拼接这道题里用户说过的全部内容（含 dialogue_prefix 中的 user 轮）。"""
    said = [t["content"] for t in task.get("dialogue_prefix") or [] if t.get("role") == "user"]
    query = task.get("query") or ""
    if strip_external and task.get("external"):
        query = query.replace(task["external"], "").strip()
    parts = [p.strip() for p in said + [query] if isinstance(p, str) and p.strip()]
    return "\n".join(parts)


def title_queries(title: str, lengths=(3, 5, 8)) -> list[str]:
    """从标题里取前 3 / 5 / 8 个词，模拟模型会发的短关键词查询。"""
    words = _WORD.findall(title)
    out = []
    for n in lengths:
        q = " ".join(words[:n])
        if q and q not in out:
            out.append(q)
    return out


def _no_solution_queries(item: dict, task: dict) -> list[str]:
    """为无解题构造更全面的查询词：覆盖前几词、去首词/前两词（剥离品牌或促销前缀）、尾词、属性词和改写后题干。"""
    title = (item.get("title") or [""])[0]
    words = _WORD.findall(title)
    out = list(title_queries(title))

    def add(q: str) -> None:
        q = " ".join(q.split())
        if q and q not in out:
            out.append(q)

    # 去掉前 1~2 个词（常见品牌名或促销前缀，如 "Sunbest"、"Local Shipment"）
    for drop in (1, 2):
        if len(words) > drop + 1:
            add(" ".join(words[drop : drop + 4]))
            if len(words) > drop + 4:
                add(" ".join(words[drop : drop + 6]))
    # 标题尾部通常包含核心品类名
    if len(words) >= 4:
        add(" ".join(words[-4:]))

    # 拼接最多两个属性/规格值（BM25 索引包含 SKU 和属性）
    vals = [str(v) for opt in item.get("sku_options", []) for v in opt.values()]
    vals += [str(v) for attr in item.get("attributes", []) for vs in attr.values() for v in vs]
    base_short = " ".join(words[1:4] if len(words) > 3 else words[:3])
    if base_short and vals:
        add(base_short + " " + " ".join(vals[:2]))

    # 如果已经完成口语改写，也把用户原话里的关键词拿去搜
    ut = user_text(task, strip_external=True)
    if ut:
        u_words = _WORD.findall(ut)
        if u_words:
            add(" ".join(u_words[:8]))
    return out


def find_rank(client, query: str, target_id: str, pages: int = 3, shop_id: Optional[str] = None) -> Optional[int]:
    """目标商品在这个查询下排第几（从 1 开始）；前 pages 页里没有就返回 None。"""
    for page in range(1, pages + 1):
        results = client.find_product(query, page, shop_id=shop_id)
        for i, card in enumerate(results):
            if card["product_id"] == target_id:
                return (page - 1) * 10 + i + 1
        if len(results) < 10:
            break
    return None


def reachability(task: dict, client, pages: int = 3) -> dict:
    """每件目标商品能否被搜到。同店的第 2 件及以后，允许用"在这家店里搜"的方式。"""
    items = reward_items(task)
    shop_ids = task.get("target_shop_ids") or []
    same_shop = infer_task_type(task) == "shop" or (task.get("voucher") or {}).get("voucher_type") == "shop"
    out = []
    for i, item in enumerate(items):
        best = None
        for q in title_queries(item["title"][0]):
            rank = find_rank(client, q, item["product_id"], pages)
            via = "global"
            if rank is None and same_shop and i > 0 and len(shop_ids) == 1:
                rank = find_rank(client, q, item["product_id"], pages, shop_id=shop_ids[0])
                via = "in_shop"
            if rank is not None and (best is None or rank < best["rank"]):
                best = {"rank": rank, "query": q, "via": via}
        out.append({"product_id": item["product_id"], **(best or {"rank": None, "query": None, "via": None})})
    return {"reachable": all(x["rank"] is not None for x in out), "items": out}


def shortcut(task: dict, client, store, title_sim) -> bool:
    """单品推荐题：把用户原话（含历史对话里的用户轮）整句拿去搜，第一条结果就满足全部条件，则认为是捷径题。"""
    if infer_task_type(task) != "product" or task.get("expected_status", "recommend") != "recommend":
        return False
    q = user_text(task, strip_external=True)
    if not q:
        return False
    results = client.find_product(q, 1)
    if not results:
        return False
    product = store.get(results[0]["product_id"])
    return product is not None and rule_score(product, reward_items(task)[0], title_sim)[0] >= 1


def shortcut_quota(n_regular: int, share: float, n_simple: int = 0, n_simple_shortcut: int = 0) -> int:
    """"单品多约束"题里最多保留多少道捷径题，使捷径题在全部单品类题目里的占比不超过 share。

    官方的 Product 题对应我们的"单品多约束"加"简单需求"两类，官方 250 道里约 31% 是捷径题。
    简单题本身大多是捷径题（试采 16 道里 13 道），它们全部保留，所以要把它们算进去：

        (简单题里的捷径题 + 保留的捷径题) / (非捷径单品题 + 全部简单题 + 保留的捷径题) <= share

    n_regular 是通过质检的非捷径单品多约束题数。share=0 表示捷径题全部删掉。
    """
    if share <= 0 or n_regular <= 0:
        return 0
    if share >= 1:
        return 10 ** 9
    return max(0, int((share * (n_regular + n_simple) - n_simple_shortcut) / (1.0 - share) + 1e-9))


def verify_no_solution(task: dict, client, store, title_sim, pages: int = 5) -> dict:
    """无解题的强化近似验证：用多组关键词（含去品牌前缀、属性词、改写后题干）配合价格上限、服务标签过滤和按价升序去搜，
    候选里没有一个满足全部条件才算通过。

    只能保证"按多种常规搜法找不到"，仍不能替代人工抽检。
    """
    item = reward_items(task)[0]
    upper = None
    for rng in item.get("price", []):
        for mode, (_lo, hi) in rng.items():
            if mode in ("less than", "between"):
                upper = hi
    price_arg = f"0-{upper}" if upper is not None else None
    service_arg = ",".join(item["service"]) if item.get("service") else None

    candidates = {}
    queries = _no_solution_queries(item, task)
    for idx, q in enumerate(queries):
        # 主查询同时查默认相关度排序和按价格升序，其余查询查相关度排序
        sorts = (None, "priceasc") if idx < 4 else (None,)
        for sort_opt in sorts:
            for page in range(1, pages + 1):
                results = client.find_product(q, page, price=price_arg, sort=sort_opt, service=service_arg)
                for card in results:
                    candidates[card["product_id"]] = True
                if len(results) < 10:
                    break
    found = store.get_many(candidates)
    if hasattr(title_sim, "warm") and found:
        title_sim.warm([p["title"] for p in found.values()] + list(item.get("title", [])))
    solutions = [pid for pid, p in found.items()
                 if rule_score(p, item, title_sim, use_id_shortcut=False)[0] >= 1]
    return {"no_solution": not solutions, "n_candidates": len(found), "solutions": solutions[:5]}


# ---------------------------------------------------------------- 反向提取条件

# 捷径判定和无解复验的算法版本号。改了 shortcut 或 verify_no_solution 的逻辑要改这个号，已缓存的检查结果才会作废。
SEARCH_CHECK_VERSION = "search-2026-12-05"

# 反向提取提示词和比对规则的版本号。改了提示词或 audit_backtranslation 的判定规则都要改这个号。
AUDIT_VERSION = "audit-2026-12-05b"

BACKTRANSLATE_PROMPT = """Below is what a user said to a shopping assistant. List the requirements the user stated, product by product, in the order the user mentioned the products. Do not guess anything the user did not say.

# User
{text}

# Output Format
```json
{{
    "same_shop": false,
    "products": [
        {{
            "category": "the kind of product",
            "requirements": ["each stated feature, e.g. color: black", "..."],
            "price_min": null,
            "price_max": null,
            "services": []
        }}
    ]
}}
```
`same_shop` is true if and only if the user asks to buy the listed products from the same shop/store. `price_min` / `price_max` are numbers or null. `services` may contain any of: "official" (LazMall), "freeShipping", "COD" (cash on delivery), "flashsale" (LazFlash). Ignore any budget or voucher rules."""


def backtranslate_prompt(task: dict) -> str:
    return BACKTRANSLATE_PROMPT.format(text=user_text(task, strip_external=True))


def _norm(s) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(s).lower())


def _token_match(word: str, text_tokens: set[str]) -> bool:
    if word in text_tokens:
        return True
    # 兼容常见单复数词尾差异（如 bottle / bottles、inch / inches）
    if len(word) >= 4:
        for cand in (word + "s", word + "es", word[:-1] if word.endswith("s") else "", word[:-2] if word.endswith("es") else ""):
            if cand and cand in text_tokens:
                return True
    return False


def _to_num(x):
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.strip())
        except ValueError:
            return None
    return "__invalid__"


def _price_equal(expected_lo, expected_hi, got_lo, got_hi) -> bool:
    gl = _to_num(got_lo)
    gh = _to_num(got_hi)
    if gl == "__invalid__" or gh == "__invalid__":
        return False
    # less than X 的场景，模型提取出 price_min=0 或 null 都等价
    if expected_lo is None and expected_hi is not None and gl == 0.0:
        gl = None
    lo_ok = (expected_lo is None and gl is None) or (expected_lo is not None and gl is not None and abs(expected_lo - gl) <= 1e-6)
    hi_ok = (expected_hi is None and gh is None) or (expected_hi is not None and gh is not None and abs(expected_hi - gh) <= 1e-6)
    return lo_ok and hi_ok


def _expected_price(item: dict) -> tuple:
    """题目的价格区间。有多条价格条件时取交集：下界取最大的，上界取最小的。"""
    lo = hi = None
    for rng in item.get("price", []):
        for mode, (a, b) in rng.items():
            new_lo = a if mode in ("greater than", "between") else None
            new_hi = b if mode in ("less than", "between") else None
            if new_lo is not None:
                lo = new_lo if lo is None else max(lo, new_lo)
            if new_hi is not None:
                hi = new_hi if hi is None else min(hi, new_hi)
    return lo, hi


class UnparseableAudit(ValueError):
    """大模型的反向提取结果不是预期的结构。这不说明题目有问题，应当重试，而不是把题目判为不合格。"""


# ---------------------------------------------------------------- 不需要大模型的题干检查

_YES_NO = {"yes", "no", "true", "false"}
_NOISE = {"int"}                      # 尺码值里的前缀，如 "int:xl"，用户不会说出来
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _forms(word: str) -> set[str]:
    """一个词可能的词干：原词，以及去掉 s / es / ed / ing 之后的形式。两个词的词干有交集就算同一个词。"""
    out = {word}
    for suffix in ("ing", "es", "ed", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            out.add(word[: -len(suffix)])
    return out


def _is_yes_no(value) -> bool:
    return str(value).strip().lower() in _YES_NO


def _value_words(name: str, value) -> list[str]:
    """一个属性值里需要在用户原话中出现的词。是 / 否类的值看属性名。"""
    if _is_yes_no(value):
        return _norm(str(name).replace("_", " "))
    return [w for w in _norm(value) if w not in _NOISE]


def _value_stated(words: list[str], said: set[str], said_forms: set[str], loose: bool = False) -> bool:
    """数字必须原样出现；其它词允许单复数、-ing 这类词形变化。

    值里的每个词都要出现（否则 "carbon fiber composite" 缩成 "carbon fiber" 也能过）。
    loose=True（是 / 否类的值，比对的是属性名）时出现一半即可，因为用户会换一种说法，
    例如 battery_required=yes 说成 "battery included"。
    在试采的 84 道真实改写题上实测，这个标准没有误杀。
    """
    if not words:
        return True
    hits = 0
    for w in words:
        if w[0].isdigit():
            if w not in said:
                return False
            hits += 1
        elif _forms(w) & said_forms:
            hits += 1
    need = len(words) / 2 if loose else len(words)
    return hits >= need - 1e-9


_CONDITION_FIELDS = ("title", "price", "attributes", "sku_options", "service")


def _condition_numbers(items: list[dict]) -> set[float]:
    """题目条件里出现过的数字：只从判分条件本身取（标题、价格、属性、规格、服务）。

    不能从蓝图的需求清单文本里取：那份清单每条开头带编号（"1. The `title` is ..."），
    编号 1、2、3 会被当成"条件里有的数字"，于是用户原话里凭空多出的 "1 lock" 也查不出来。
    商品编号也不算，它是一长串数字，但不是用户会说出来的条件。
    """
    numbers = set()
    for item in items:
        blob = json.dumps({k: item[k] for k in _CONDITION_FIELDS if k in item}, ensure_ascii=False)
        numbers |= {float(n) for n in _NUMBER.findall(blob)}
    return numbers


def audit_user_text(task: dict) -> list[str]:
    """只看用户原话的确定性检查，不调用大模型。返回发现的问题列表。

    1. 每个要判分的属性 / 规格值，都要能在用户原话里找到（否则模型不可能知道这个条件）。
    2. 用户原话里的数字，都要能在出题条件里找到（否则是改写时凭空加了条件，例如多出一个 "500 ml"）。
    在试采的 100 道题、314 个属性值上实测，这两条没有误杀。
    """
    if task.get("expected_status") == "refuse" or not task.get("reward"):
        return []
    text = user_text(task, strip_external=True)
    said = set(_norm(text))
    said_forms = {f for w in said for f in _forms(w)}
    items = reward_items(task)
    issues = []
    for i, item in enumerate(items):
        pairs = [(k, v) for opt in item.get("sku_options", []) for k, v in opt.items()]
        pairs += [(k, v) for attr in item.get("attributes", []) for k, vs in attr.items() for v in vs]
        for name, value in pairs:
            if not _value_stated(_value_words(name, value), said, said_forms, loose=_is_yes_no(value)):
                issues.append(f"product {i + 1}: {name}={value!r} is not stated in the user's words")
    allowed_numbers = _condition_numbers(items)
    # 多件商品的题，用户会给商品编号（"(4)"、"4."）或者说"这 4 件"，这些小整数不是新加的条件。
    # 单件商品的题没有编号可言，出现 "1 lock" 这样的数字就是多出来的条件。
    if len(items) > 1:
        allowed_numbers |= {float(i) for i in range(1, len(items) + 1)}
    extra = sorted({n for n in _NUMBER.findall(text) if float(n) not in allowed_numbers})
    if extra:
        issues.append(f"numbers {extra} appear in the user's words but not in the task conditions")
    return issues


_AUDIT_SERVICES = {"official", "freeShipping", "COD", "flashsale"}


def _check_extraction(extracted, products) -> None:
    """提取结果的结构不完整（缺字段、类型不对）时抛 UnparseableAudit。

    必须先过这一关再比对内容。否则 {"products": [{}]} 这样的空壳，对没有价格条件的题会被当成"完全对得上"，
    对有价格条件的题会被当成"价格不符"——两种结论都不是题目本身的问题，却会被存进缓存当成定论。
    """
    def bad(why):
        raise UnparseableAudit(f"extraction is not the expected JSON structure: {why}")

    if not isinstance(extracted, dict):
        bad("top level is not an object")
    if not isinstance(extracted.get("same_shop"), bool):
        bad("same_shop must be true or false")
    for i, p in enumerate(products):
        if not isinstance(p, dict):
            bad(f"product {i + 1} is not an object")
        missing = [k for k in ("category", "requirements", "price_min", "price_max", "services") if k not in p]
        if missing:
            bad(f"product {i + 1} lacks {missing}")
        if not isinstance(p["category"], str) or not p["category"].strip():
            bad(f"product {i + 1}: category must be a non-empty string")
        if not isinstance(p["requirements"], list) or not all(isinstance(r, str) for r in p["requirements"]):
            bad(f"product {i + 1}: requirements must be a list of strings")
        if not isinstance(p["services"], list) or not all(isinstance(x, str) for x in p["services"]):
            bad(f"product {i + 1}: services must be a list of strings")
        # services 里出现四种服务标签之外的字符串不算结构问题：大模型有时会把商品属性
        # （如 "right passenger side"）错填到这一栏。比对时只看四种服务标签，其余的忽略。
        for key in ("price_min", "price_max"):
            if _to_num(p[key]) == "__invalid__" or (isinstance(p[key], str) and _to_num(p[key]) is None) \
                    or isinstance(p[key], bool):
                bad(f"product {i + 1}: {key} must be a number or null")


def audit_backtranslation(task: dict, llm_output: str, min_value_overlap: float = 0.5) -> list[str]:
    """返回发现的问题列表；空列表表示题干和出题条件对得上。"""
    m = re.search(r"```json(.+?)```", llm_output, re.DOTALL)
    try:
        extracted = json.loads((m.group(1) if m else llm_output).strip())
        products = extracted["products"]
        assert isinstance(products, list)
    except Exception:
        raise UnparseableAudit("extraction is not the expected JSON structure")
    _check_extraction(extracted, products)
    items = reward_items(task)
    if len(products) != len(items):
        return [f"number of products: expected {len(items)}, extracted {len(products)}"]
    issues = []
    if infer_task_type(task) == "shop" and extracted.get("same_shop") is not True:
        issues.append("missing same_shop requirement in the query")
    for i, (item, got) in enumerate(zip(items, products)):
        lo, hi = _expected_price(item)
        if not _price_equal(lo, hi, got.get("price_min"), got.get("price_max")):
            issues.append(f"product {i + 1}: price range expected ({lo}, {hi}), extracted "
                          f"({got.get('price_min')}, {got.get('price_max')})")
        got_services = set(got.get("services") or []) & _AUDIT_SERVICES
        if set(item.get("service", [])) != got_services:
            issues.append(f"product {i + 1}: services expected {sorted(item.get('service', []))}, "
                          f"extracted {sorted(got_services)}")
        text = set(_norm(got.get("category", "")) + [w for r in got.get("requirements") or [] for w in _norm(r)])
        pairs = [(k, v) for opt in item.get("sku_options", []) for k, v in opt.items()]
        pairs += [(k, v) for attr in item.get("attributes", []) for k, vs in attr.items() for v in vs]
        for name, v in pairs:
            words = _value_words(name, v)
            if words and sum(_token_match(w, text) for w in words) / len(words) < min_value_overlap:
                issues.append(f"product {i + 1}: value {v!r} not found in the query")
    return issues


# ---------------------------------------------------------------- 去重

def near_duplicates(vectors, threshold: float = 0.88) -> list[int]:
    """vectors 是归一化后的题干向量（numpy 数组）。返回应删除的下标：与前面某条相似度超过阈值的。"""
    import numpy as np

    v = np.asarray(vectors, dtype="float64")
    if not np.isfinite(v).all():
        raise ValueError("题干向量里有 NaN 或无穷大，向量模型的输出不正常")
    drop = []
    kept = np.zeros(len(v), dtype=bool)
    # macOS 自带的线性代数库在矩阵乘法上会报虚假的溢出 / 除零警告。输入已确认全是有限值，
    # 这里关掉警告，再检查一遍结果是有限值。
    with np.errstate(all="ignore"):
        for i in range(len(v)):
            best = float((v[kept] @ v[i]).max()) if kept.any() else -1.0
            if not np.isfinite(best):
                raise ValueError("相似度算出了 NaN 或无穷大")
            if best > threshold:
                drop.append(i)
            else:
                kept[i] = True
    return drop
