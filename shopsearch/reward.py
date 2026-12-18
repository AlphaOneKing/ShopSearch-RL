"""判分程序：给一条完整轨迹算终局分、每一步的过程分，以及 GCA 需要的标注。

对应方案 v1.1 第 5 节。全部是确定性的规则计算，不调用任何大模型。

终局分
    没有合法提交 / 工具次数用完                               -0.2
    推荐了对话里没出现过的商品                                 0
    应拒绝的题：正确拒绝且 product_ids 为空 1.0；否则          -0.5
    无解题：状态为 partial_alternative、规范化后至少 2 次不同搜索、
            替代品真实出现过且标题相关（相似度 >= 0.5）：
            报价正确 1.0，报价不对 0.7，否则                   0
    推荐题：按官方规则成功且报价正确  1.0（超出合理步数每步 -0.03，最低 0.85）
            按官方规则成功但报价不对  0.7
            按官方规则失败            0

过程分
    进度 Φ：
      - 单品题：已看到商品中满足条件比例的最大值（属性与 SKU 需看过详情才计入）。
      - 没看过详情的商品，单件最多算到 0.9。所以 Φ 要到 1.0（"找到证据"），每件商品都得看过详情。
      - 同店多品题：按单个店铺内对全部商品的平均满足比例取最大值，避免跨店凑满 Φ=1。
      - 用券题：未凑齐满足预算（及同店券同店要求）的已验候选组合前，Φ 封顶 0.9；凑齐后才到 1.0。
    每一步的过程分 = 0.2 × (这一步之后的 Φ - 之前的 Φ)；最后一步再减去 0.2 × Φ，使整条轨迹的过程分之和为 0。
    另有两项小奖惩（计入总分）：
      - 用券题第一次合法调用 calc_checkout（传入与题目一致的券规则、预算和商品件数）：+0.05，每局最多一次；
      - 无效调用或与本局之前等价的重复调用每次 -0.05，累计最多 -0.15。

GCA 分段标注（只对推荐题）
    valid_search / redundant_search / answer / invalid（进入 GCA 路由时 invalid 归入 redundant_search）。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Optional

from .checkout import price_after_voucher
from .rules import TITLE_THRESHOLD, evaluate_recommendation, final_price, infer_task_type, reward_items, rule_score
from .tools import normalize_search_key

EPS = 1e-9
# 判分程序的版本号。改了终局分、进度分、"找到证据"或 final_grounded 的算法都要改这个号。
# 已存下来的轨迹会在续跑时用新版本重新判分（不需要重新调用模型）。
JUDGE_VERSION = "judge-2026-12-05c"
VOUCHER_INFEASIBLE_CAP = 0.9


@dataclass
class RewardConfig:
    shaping_scale: float = 0.2
    calc_bonus: float = 0.05
    penalty: float = 0.05
    penalty_cap: float = 0.15
    no_finish: float = -0.2
    refuse_wrong: float = -0.5
    price_wrong: float = 0.7
    step_decay: float = 0.03
    success_floor: float = 0.85
    price_tolerance: float = 0.01
    partial_min_searches: int = 2
    # "找到证据"的口径。True（默认）：不管题目有没有属性条件，商品一律要看过详情才算核验过。
    # False：按模型实际看到的信息判断——标题、价格、服务标签在搜索结果里就看得到，只有属性和规格要看详情。
    # 选 True 的原因：老师的合格轨迹全部是先看详情再提交（试采 47 条无一例外），SFT 学到的就是这个习惯。
    # 如果用 False，只有标题和价格条件的题在搜索那一步就算"找到证据"，之后那次看详情会被 GCA 标成
    # "多余搜索"而扣分，等于在 RL 阶段反过来教模型跳过核验。
    evidence_requires_detail: bool = True


@dataclass
class TrajectoryScore:
    terminal: float
    terminal_reason: str
    total: float
    step_rewards: list = field(default_factory=list)    # 每一步的过程分（进度差 + 小奖惩），与 steps 等长
    shaping: list = field(default_factory=list)         # 其中的进度差部分，整条轨迹求和为 0
    extras: list = field(default_factory=list)          # 其中的小奖惩部分
    phi: list = field(default_factory=list)             # 每一步之后的进度
    official_success: Optional[bool] = None             # 按官方规则是否成功（只对推荐题有意义）
    price_ok: Optional[bool] = None
    evidence_found: bool = False                        # 是否曾经"找到证据"（Φ 达到 1）
    final_grounded: Optional[bool] = None               # 最终提交的那几件商品本身是否都核验过（只对推荐题）
    first_evidence_step: Optional[int] = None
    segments: list = field(default_factory=list)        # 每一步属于 valid_search / redundant_search / answer / invalid
    traj_type: Optional[str] = None                     # A / B1 / B2 / C / D，只对推荐题标注


def default_step_budget(task: dict) -> int:
    """合理步数：每件商品一次搜索加一次看详情，再留两步（算账和一次重试）。"""
    return task.get("step_budget", 2 * len(reward_items(task)) + 2)


def _has_voucher_sum(price_lists: list[list[float]], lo: float, hi: float, voucher: dict, budget: float) -> bool:
    """用折半枚举精确判断各槽位是否能选出一组商品，使总价满足券门槛且用券后不超预算。"""
    if not price_lists or any(not ps for ps in price_lists):
        return False
    uniq = [sorted(set(ps)) for ps in price_lists]
    mid = len(uniq) // 2
    left = [0.0]
    for ps in uniq[:mid]:
        left = [a + b for a in left for b in ps]
    right = [0.0]
    for ps in uniq[mid:]:
        right = [a + b for a in right for b in ps]
    right.sort()
    for a in left:
        idx = bisect.bisect_left(right, lo - a - EPS)
        while idx < len(right):
            total = a + right[idx]
            if total > hi + EPS:
                break
            if total >= voucher["threshold"] - EPS and price_after_voucher(total, voucher) <= budget + EPS:
                return True
            idx += 1
    return False


def _voucher_feasible(slots: list[list[dict]], voucher: dict) -> bool:
    """已验候选商品中是否存在满足预算（原价直达或合法用券后达标）的组合。"""
    if not slots or any(not s for s in slots):
        return False
    budget = voucher["budget"]
    # 与官方 eval_voucher 一致：总价本身不超预算时，不需要用券也算达标
    if sum(min(p["price"] for p in s) for s in slots) <= budget + EPS:
        return True
    if voucher["discount_type"] == "fixed":
        max_total = budget + voucher["face_value"]
    else:
        disc = voucher["discount"]
        max_total = min(budget / (1.0 - disc), budget + voucher["cap"]) if disc < 1.0 else budget + voucher["cap"]
    if max_total + EPS < voucher["threshold"]:
        return False
    if voucher["voucher_type"] == "platform":
        return _has_voucher_sum([[p["price"] for p in s] for s in slots], voucher["threshold"], max_total, voucher, budget)
    common_shops = set.intersection(*({p["shop_id"] for p in s} for s in slots))
    for sid in common_shops:
        shop_prices = [[p["price"] for p in s if p["shop_id"] == sid] for s in slots]
        if _has_voucher_sum(shop_prices, voucher["threshold"], max_total, voucher, budget):
            return True
    return False


def _same_shop_phi(scores: dict[str, list[float]], products_cache: dict[str, dict], n_items: int) -> float:
    by_shop: dict[str, list[float]] = {}
    for pid, sc in scores.items():
        p = products_cache.get(pid)
        if p is None:
            continue
        best = by_shop.setdefault(p["shop_id"], [0.0] * n_items)
        for i in range(n_items):
            if sc[i] > best[i]:
                best[i] = sc[i]
    if not by_shop:
        return 0.0
    return max(sum(best) / n_items for best in by_shop.values())


def _indep_phi(scores: dict[str, list[float]], n_items: int) -> float:
    if not scores:
        return 0.0
    best = [0.0] * n_items
    for sc in scores.values():
        for i in range(n_items):
            if sc[i] > best[i]:
                best[i] = sc[i]
    return sum(best) / n_items


def _compute_phi(task: dict, task_type: Optional[str], items: list[dict],
                 scores: dict[str, list[float]], products_cache: dict[str, dict]) -> float:
    n_items = len(items)
    if n_items == 0 or not scores:
        return 0.0
    if task_type == "product":
        return _indep_phi(scores, n_items)
    if task_type == "shop":
        return _same_shop_phi(scores, products_cache, n_items)
    # voucher：必须同时存在满足预算（及店铺券同店要求）的已验组合才算进度达到 1.0
    voucher = task["voucher"]
    slots = [[products_cache[pid] for pid, sc in scores.items() if sc[i] >= 1.0 - EPS and pid in products_cache]
             for i in range(n_items)]
    if _voucher_feasible(slots, voucher):
        return 1.0
    base = (_same_shop_phi(scores, products_cache, n_items)
            if voucher["voucher_type"] == "shop" else _indep_phi(scores, n_items))
    return VOUCHER_INFEASIBLE_CAP * base


def _calc_matches_task(arguments, task: dict, n_items: int) -> bool:
    """用券算账奖励的防刷校验：必须传入与题目一致的商品件数、券规则和预算。"""
    if not isinstance(arguments, dict):
        return False
    raw_ids = arguments.get("product_ids")
    if isinstance(raw_ids, str):
        ids = [x.strip() for x in raw_ids.split(",") if x.strip()]
    elif isinstance(raw_ids, list):
        ids = raw_ids
    else:
        return False
    if len(ids) != n_items:
        return False
    tv = task.get("voucher") or {}
    v = arguments.get("voucher")
    if not isinstance(v, dict):
        return False
    if v.get("voucher_type") != tv.get("voucher_type") or v.get("discount_type") != tv.get("discount_type"):
        return False
    if abs(v.get("threshold", -1) - tv["threshold"]) > 1e-6:
        return False
    if tv["discount_type"] == "fixed":
        if v.get("face_value") is None or abs(v["face_value"] - tv["face_value"]) > 1e-6:
            return False
    else:
        if (v.get("discount") is None or v.get("cap") is None
                or abs(v["discount"] - tv["discount"]) > 1e-6 or abs(v["cap"] - tv["cap"]) > 1e-6):
            return False
    budget = arguments.get("budget")
    if budget is None or abs(budget - tv["budget"]) > 1e-6:
        return False
    return True


def _partial_relevant(task: dict, product_ids: list[str], store, title_sim) -> tuple[bool, list[dict]]:
    """无解题替代品的基本相关性检查：至少与用户要找的商品类别/标题相近（相似度 >= 0.5）。"""
    found = store.get_many(product_ids)
    products = [found[pid] for pid in product_ids if pid in found]
    if len(products) != len(product_ids):
        return False, []
    if not task.get("reward"):
        return True, products
    items = reward_items(task)
    if len(products) < len(items):
        return False, products
    if hasattr(title_sim, "warm"):
        title_sim.warm([p["title"] for p in products[:len(items)]]
                       + [t for item in items for t in item.get("title", [])])
    for product, item in zip(products, items):
        titles = item.get("title") or []
        if titles and not any(title_sim(product["title"], t) >= TITLE_THRESHOLD for t in titles):
            return False, products
    return True, products


def score_trajectory(task: dict, steps: list, final: Optional[dict], store, title_sim,
                     cfg: RewardConfig = RewardConfig()) -> TrajectoryScore:
    expected = task.get("expected_status", "recommend")
    is_recommend_task = expected == "recommend"
    items = reward_items(task) if is_recommend_task else []
    task_type = infer_task_type(task) if is_recommend_task else None

    # ---------------- 过程分 ----------------
    observed: set = set()
    detailed: set = set()
    products_cache: dict[str, dict] = {}
    scores: dict[str, list[float]] = {}
    phi_trace, shaping, extras = [], [], []
    prev_phi = 0.0
    calc_bonus_given = False
    penalty_total = 0.0
    search_keys = set()

    for record in steps:
        touched = []
        if record.valid:
            for pid in record.new_observed:
                if pid not in observed:
                    observed.add(pid)
                    touched.append(pid)
            for pid in record.new_detailed:
                if pid not in detailed:
                    detailed.add(pid)
                    touched.append(pid)
            if record.kind == "search":
                search_keys.add(normalize_search_key(record.arguments))
        if items and touched:
            products = store.get_many(touched)
            products_cache.update(products)
            if hasattr(title_sim, "warm"):   # 向量模型：把这一步新出现的标题成批编码
                title_sim.warm([p["title"] for p in products.values()]
                               + [t for item in items for t in item.get("title", [])])
            for pid in dict.fromkeys(touched):
                product = products.get(pid)
                if product is None:
                    continue
                scores[pid] = [
                    rule_score(product, item, title_sim, use_id_shortcut=False, detail_known=pid in detailed)[0]
                    for item in items
                ]
                if cfg.evidence_requires_detail and pid not in detailed:
                    # 统一要求看详情的口径：没看过详情的商品最多算"接近满足"，凑不出 Φ=1
                    scores[pid] = [min(x, VOUCHER_INFEASIBLE_CAP) for x in scores[pid]]
        phi = _compute_phi(task, task_type, items, scores, products_cache) if items else 0.0
        phi_trace.append(phi)
        shaping.append(cfg.shaping_scale * (phi - prev_phi))
        prev_phi = phi

        extra = 0.0
        if (task_type == "voucher" and record.kind == "calc" and record.valid
                and not calc_bonus_given and _calc_matches_task(record.arguments, task, len(items))):
            extra += cfg.calc_bonus
            calc_bonus_given = True
        if (not record.valid or record.repeat) and penalty_total < cfg.penalty_cap - EPS:
            p = min(cfg.penalty, cfg.penalty_cap - penalty_total)
            extra -= p
            penalty_total += p
        extras.append(extra)

    if shaping:
        shaping[-1] -= cfg.shaping_scale * prev_phi   # 结束时进度归零，过程分之和为 0
    step_rewards = [s + e for s, e in zip(shaping, extras)]

    # ---------------- 终局分 ----------------
    official_success = None
    price_ok = None
    if final is None:
        terminal, reason = cfg.no_finish, "no_finish"
    elif expected == "refuse":
        if final["status"] == "refuse" and not final["product_ids"]:
            terminal, reason = 1.0, "refuse_ok"
        else:
            terminal, reason = cfg.refuse_wrong, "should_refuse"
    elif expected == "partial_alternative":
        basic_ok = (final["status"] == "partial_alternative" and bool(final["product_ids"])
                    and not final["unobserved_ids"] and len(search_keys) >= cfg.partial_min_searches)
        if not basic_ok:
            terminal, reason = 0.0, "partial_fail"
        else:
            rel_ok, alt_products = _partial_relevant(task, final["product_ids"], store, title_sim)
            if not rel_ok:
                terminal, reason = 0.0, "partial_irrelevant"
            else:
                truth = final_price(task, alt_products)
                reported = final.get("reported_total_price")
                price_ok = reported is not None and abs(reported - truth) <= cfg.price_tolerance
                if price_ok:
                    terminal, reason = 1.0, "partial_ok"
                else:
                    terminal, reason = cfg.price_wrong, "partial_price_wrong"
    else:
        if final["unobserved_ids"]:
            terminal, reason = 0.0, "unobserved_product"
        elif final["status"] != "recommend":
            terminal, reason = 0.0, "wrong_status"
        else:
            ev = evaluate_recommendation(task, final["product_ids"], store, title_sim)
            official_success = bool(ev["success"])
            if not official_success:
                terminal, reason = 0.0, "rule_fail"
            else:
                truth = final_price(task, ev["products"])
                reported = final.get("reported_total_price")
                price_ok = reported is not None and abs(reported - truth) <= cfg.price_tolerance
                if price_ok:
                    n_calls = sum(1 for r in steps if r.kind != "finish")
                    over = max(0, n_calls - default_step_budget(task))
                    terminal, reason = max(cfg.success_floor, 1.0 - cfg.step_decay * over), "success"
                else:
                    terminal, reason = cfg.price_wrong, "success_price_wrong"

    score = TrajectoryScore(
        terminal=terminal, terminal_reason=reason, total=terminal + sum(step_rewards),
        step_rewards=step_rewards, shaping=shaping, extras=extras, phi=phi_trace,
        official_success=official_success, price_ok=price_ok,
    )
    if is_recommend_task and final is not None:
        # "曾经找到证据"说的是对话里出现过一组合格的商品；这里另外检查最终提交的这几件是不是它们自己核验过的，
        # 防止"核验了 A，最后提交的却是没核验过的 B，而 B 恰好也对"被当成有依据的答案。
        ids = final.get("product_ids") or []
        # 件数必须正好等于题目要的件数。官方评测只看前几个编号，多交的会被忽略；但多交一件没核验过的商品，
        # 就不是"每件都有依据"的答案了，不能当老师的示范。
        score.final_grounded = bool(
            official_success and len(ids) == len(items)
            and all(scores.get(pid, [0.0] * len(items))[i] >= 1.0 - EPS for i, pid in enumerate(ids)))

    # ---------------- GCA 标注（只对推荐题） ----------------
    if is_recommend_task:
        first = next((i for i, p in enumerate(phi_trace) if p >= 1 - EPS), None)
        score.first_evidence_step = first
        score.evidence_found = first is not None
        for i, record in enumerate(steps):
            if record.kind in ("search", "detail"):
                score.segments.append("valid_search" if first is not None and i <= first else "redundant_search")
            elif record.kind in ("calc", "finish"):
                score.segments.append("answer")
            else:
                score.segments.append("invalid")
        correct = terminal >= cfg.success_floor - EPS
        if score.evidence_found:
            score.traj_type = "A" if correct else ("B1" if final is not None else "B2")
        else:
            score.traj_type = "D" if correct else "C"
    return score


def _search_key(arguments) -> str:
    return normalize_search_key(arguments)
