"""判分程序的测试，包括方案里要求的三个探针：

    探针 1  什么都不做         → 不得分
    探针 2  标准做法           → 满分
    探针 3  编造商品、算错价格、重复刷搜索 → 拿不到满分，且不会比老实做题的分高
"""

import pytest

from conftest import PARTIAL_TASK, PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK
from shopsearch.reward import RewardConfig, score_trajectory

VOUCHER = {"voucher_type": "shop", "threshold": 350, "discount_type": "fixed", "face_value": 50}


def run(make_session, calls, **kwargs):
    s = make_session(**kwargs)
    for name, args in calls:
        s.step(name, args)
        if s.done:
            break
    return s


def score(task, s, store, sim):
    r = score_trajectory(task, s.steps, s.final, store, sim)
    assert abs(sum(r.shaping)) < 1e-9, "过程分里进度差的部分，整条轨迹加起来必须是 0"
    assert len(r.step_rewards) == len(s.steps) == len(r.phi)
    assert r.total == pytest.approx(r.terminal + sum(r.extras))
    return r


ORACLE_PRODUCT = [
    ("search_products", {"q": "wireless mouse black"}),
    ("get_product_detail", {"product_ids": ["P1"]}),
    ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100}),
]


# ---------------------------------------------------------------- 探针 1：什么都不做

def test_probe_zero_action_no_finish(make_session, store, sim):
    s = make_session()
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == -0.2 and r.total == -0.2 and r.terminal_reason == "no_finish"


def test_probe_zero_action_immediate_finish(make_session, store, sim):
    for args in ({"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100},
                 {"status": "refuse", "product_ids": []},
                 {"status": "partial_alternative", "product_ids": ["P1"]}):
        s = run(make_session, [("finish", args)])
        assert score(PRODUCT_TASK, s, store, sim).total <= 0


# ---------------------------------------------------------------- 探针 2：标准做法

def test_probe_oracle_product(make_session, store, sim):
    s = run(make_session, ORACLE_PRODUCT)
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == 1.0 and r.total == pytest.approx(1.0) and r.terminal_reason == "success"
    assert r.official_success is True and r.price_ok is True
    assert r.phi == [pytest.approx(0.75), pytest.approx(1.0), pytest.approx(1.0)]   # 搜到 → 看详情确认属性
    assert r.shaping == [pytest.approx(0.15), pytest.approx(0.05), pytest.approx(-0.2)]
    assert r.evidence_found and r.first_evidence_step == 1 and r.traj_type == "A"
    assert r.segments == ["valid_search", "valid_search", "answer"]


def test_probe_oracle_shop(make_session, store, sim):
    s = run(make_session, [
        ("search_products", {"q": "wireless mouse black"}),
        ("search_products", {"q": "keyboard", "shop_id": "S1"}),
        ("get_product_detail", {"product_ids": ["P1", "P3"]}),
        ("finish", {"status": "recommend", "product_ids": ["P1", "P3"], "reported_total_price": 400}),
    ])
    r = score(SHOP_TASK, s, store, sim)
    assert r.terminal == 1.0 and r.total == pytest.approx(1.0) and r.traj_type == "A"


def test_probe_oracle_voucher_gets_calc_bonus(make_session, store, sim):
    s = run(make_session, [
        ("search_products", {"q": "acme"}),
        ("get_product_detail", {"product_ids": ["P1", "P3"]}),
        ("calc_checkout", {"product_ids": ["P1", "P3"], "voucher": VOUCHER, "budget": 360}),
        ("finish", {"status": "recommend", "product_ids": ["P1", "P3"], "reported_total_price": 350}),
    ])
    r = score(VOUCHER_TASK, s, store, sim)
    assert r.terminal == 1.0 and r.total == pytest.approx(1.05) and r.extras[2] == pytest.approx(0.05)
    assert r.segments == ["valid_search", "valid_search", "answer", "answer"]


def test_another_qualifying_product_also_succeeds(make_session, store, sim):
    # P7 不是出题时的目标商品，但满足全部条件
    s = run(make_session, [
        ("search_products", {"q": "wireless mouse black"}),
        ("get_product_detail", {"product_ids": ["P7"]}),
        ("finish", {"status": "recommend", "product_ids": ["P7"], "reported_total_price": 105}),
    ])
    assert score(PRODUCT_TASK, s, store, sim).terminal == 1.0


# ---------------------------------------------------------------- 探针 3：各种投机做法

def test_probe_fabricated_product(make_session, store, sim):
    s = run(make_session, [
        ("search_products", {"q": "keyboard"}),
        ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100}),   # P1 没在搜索结果里出现过
    ])
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == 0.0 and r.terminal_reason == "unobserved_product" and r.total <= 0


def test_probe_wrong_price_loses_full_score(make_session, store, sim):
    calls = ORACLE_PRODUCT[:2] + [("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 101})]
    r = score(PRODUCT_TASK, run(make_session, calls), store, sim)
    assert r.terminal == 0.7 and r.terminal_reason == "success_price_wrong" and r.price_ok is False
    assert r.traj_type == "B1"                      # 找到了证据，但作答环节出错
    calls[-1] = ("finish", {"status": "recommend", "product_ids": ["P1"]})   # 干脆不报价
    assert score(PRODUCT_TASK, run(make_session, calls), store, sim).terminal == 0.7


def test_probe_repeated_searches_are_penalised_and_capped(make_session, store, sim):
    spam = [("search_products", {"q": "wireless mouse black"})] * 6
    s = run(make_session, spam + ORACLE_PRODUCT[1:])
    r = score(PRODUCT_TASK, s, store, sim)
    assert sum(r.extras) == pytest.approx(-0.15)                 # 5 次重复，封顶 -0.15
    assert r.terminal == pytest.approx(1.0 - 0.03 * 3)           # 7 次调用，合理步数是 4
    honest = score(PRODUCT_TASK, run(make_session, ORACLE_PRODUCT), store, sim)
    assert r.total < honest.total
    assert r.phi[0] == r.phi[5]                                  # 重复搜索不会让进度增加


def test_probe_invalid_calls_are_penalised(make_session, store, sim):
    s = run(make_session, [
        ("get_product_detail", {"product_ids": ["P1"]}),          # 还没搜过
        ("buy_now", {}),
    ] + ORACLE_PRODUCT)
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.extras[:2] == [pytest.approx(-0.05)] * 2 and r.segments[:2] == ["invalid", "invalid"]
    assert r.total == pytest.approx(0.9)


def test_wrong_product_scores_zero(make_session, store, sim):
    s = run(make_session, [
        ("search_products", {"q": "wireless mouse"}),
        ("finish", {"status": "recommend", "product_ids": ["P2"], "reported_total_price": 120}),
    ])
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == 0.0 and r.terminal_reason == "rule_fail" and r.official_success is False
    assert r.traj_type == "C"                       # 没看过详情，从未"找到证据"


def test_giving_up_on_a_solvable_task_scores_zero(make_session, store, sim):
    for status in ("refuse", "partial_alternative"):
        ids = [] if status == "refuse" else ["P1"]
        s = run(make_session, ORACLE_PRODUCT[:2] + [("finish", {"status": status, "product_ids": ids})])
        r = score(PRODUCT_TASK, s, store, sim)
        assert r.terminal == 0.0 and r.terminal_reason == "wrong_status"


def test_shop_task_wrong_order_fails(make_session, store, sim):
    s = run(make_session, [
        ("search_products", {"q": "acme"}),
        ("finish", {"status": "recommend", "product_ids": ["P3", "P1"], "reported_total_price": 400}),
    ])
    assert score(SHOP_TASK, s, store, sim).terminal == 0.0


def test_budget_exhausted_without_answer(make_session, store, sim):
    s = run(make_session, [("search_products", {"q": f"mouse {i}"}) for i in range(5)], max_tool_calls=3)
    r = score(PRODUCT_TASK, s, store, sim)
    assert s.budget_exceeded and r.terminal == -0.2 and r.total < -0.2


# ---------------------------------------------------------------- 其它性质

def test_correct_without_checking_details_is_marked_as_lucky(make_session, store, sim):
    # 没看详情就提交，碰巧是对的：官方算成功，所以终局分照给；但标成 D 类，供 GCA 使用
    s = run(make_session, [ORACLE_PRODUCT[0], ORACLE_PRODUCT[2]])
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == 1.0 and not r.evidence_found and r.traj_type == "D"
    assert r.segments == ["redundant_search", "answer"]


def test_searches_after_evidence_are_redundant(make_session, store, sim):
    s = run(make_session, ORACLE_PRODUCT[:2] + [("search_products", {"q": "keyboard"})] + ORACLE_PRODUCT[2:])
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.segments == ["valid_search", "valid_search", "redundant_search", "answer"]


def test_step_decay_has_a_floor(make_session, store, sim):
    extra = [("search_products", {"q": f"keyboard page {i}", "page": 1}) for i in range(9)]
    s = run(make_session, ORACLE_PRODUCT[:2] + extra + ORACLE_PRODUCT[2:])
    r = score(PRODUCT_TASK, s, store, sim)
    assert r.terminal == 0.85                                    # 11 次调用，超出 7 步，但最低 0.85


def test_refuse_task(make_session, store, sim):
    s = run(make_session, [("finish", {"status": "refuse", "product_ids": []})])
    r = score(REFUSE_TASK, s, store, sim)
    assert r.terminal == 1.0 and r.terminal_reason == "refuse_ok" and r.traj_type is None
    s = run(make_session, ORACLE_PRODUCT)
    assert score(REFUSE_TASK, s, store, sim).terminal == -0.5
    # 即使绕过 tools 层构造带商品的 refuse，判分程序也必须判违规
    r_bad = score_trajectory(REFUSE_TASK, [], {"status": "refuse", "product_ids": ["P1"], "unobserved_ids": []}, store, sim)
    assert r_bad.terminal == -0.5 and r_bad.terminal_reason == "should_refuse"


def test_voucher_feasibility_handles_non_monotonic_threshold():
    from shopsearch.reward import _voucher_feasible

    # 门槛 350 减 50，预算 320：最便宜的 150+180=330 达不到门槛（实付 330>320），但 170+190=360 满减后 310<=320
    voucher = {"voucher_type": "platform", "threshold": 350, "discount_type": "fixed", "face_value": 50,
               "discount": None, "cap": None, "budget": 320}
    only_cheap = [[{"price": 150, "shop_id": "S1"}], [{"price": 180, "shop_id": "S2"}]]
    assert _voucher_feasible(only_cheap, voucher) is False
    with_trigger = [[{"price": 150, "shop_id": "S1"}, {"price": 170, "shop_id": "S1"}],
                    [{"price": 180, "shop_id": "S2"}, {"price": 190, "shop_id": "S2"}]]
    assert _voucher_feasible(with_trigger, voucher) is True


def test_partial_alternative_task_needs_two_distinct_searches_relevance_and_price(make_session, store, sim):
    task = dict(PARTIAL_TASK, reward={"product_id": "P1", "title": ["Acme Wireless Mouse Black"],
                                      "price": [{"less than": [0, 10]}]})
    fin_ok = ("finish", {"status": "partial_alternative", "product_ids": ["P4"], "reported_total_price": 90})
    one = run(make_session, [("search_products", {"q": "wireless mouse"}), fin_ok])
    assert score(task, one, store, sim).terminal == 0.0
    # 通过省略 page=1 或大小写空格变化绕过两次不同搜索：仍只算 1 次
    same_norm = run(make_session, [
        ("search_products", {"q": "wireless mouse"}),
        ("search_products", {"q": " Wireless  Mouse ", "page": 1, "sort": "default"}),
        fin_ok,
    ])
    assert score(task, same_norm, store, sim).terminal == 0.0
    two = run(make_session, [("search_products", {"q": "wireless mouse"}), ("search_products", {"q": "mouse black"}), fin_ok])
    assert score(task, two, store, sim).terminal == 1.0
    # 报价缺失或错误只能拿 0.7
    fin_no_price = ("finish", {"status": "partial_alternative", "product_ids": ["P4"]})
    two_no_price = run(make_session, [("search_products", {"q": "wireless mouse"}), ("search_products", {"q": "mouse black"}), fin_no_price])
    r_np = score(task, two_no_price, store, sim)
    assert r_np.terminal == 0.7 and r_np.terminal_reason == "partial_price_wrong"
    # 返回毫不相干的商品（Garden Hose）不得分
    irrelevant = run(make_session, [
        ("search_products", {"q": "wireless mouse"}),
        ("search_products", {"q": "garden hose"}),
        ("finish", {"status": "partial_alternative", "product_ids": ["P6"], "reported_total_price": 453}),
    ])
    r_irr = score(task, irrelevant, store, sim)
    assert r_irr.terminal == 0.0 and r_irr.terminal_reason == "partial_irrelevant"
    refused = run(make_session, [("search_products", {"q": "a"}), ("search_products", {"q": "b"}),
                                 ("finish", {"status": "refuse", "product_ids": []})])
    assert score(task, refused, store, sim).terminal == 0.0


def test_shop_phi_requires_single_shop_for_evidence(make_session, store, sim):
    # P7（S3）是合格鼠标，P3（S1）是合格键盘，分属两家店：不应达到 phi=1 或 evidence_found
    s = run(make_session, [
        ("search_products", {"q": "pro"}),        # P7 in S3
        ("search_products", {"q": "acme mechanical"}),  # P3 in S1
        ("get_product_detail", {"product_ids": ["P7", "P3"]}),
        ("finish", {"status": "recommend", "product_ids": ["P7", "P3"], "reported_total_price": 405}),
    ])
    r = score(SHOP_TASK, s, store, sim)
    assert r.terminal == 0.0 and not r.evidence_found and max(r.phi) < 1.0 and r.traj_type == "C"


def test_voucher_phi_requires_budget_feasible_combo_and_strict_calc_bonus(make_session, store, sim):
    # P7（S3, 105）+ P3（S1, 300）不同店，店铺券不可用，405 > 360：未找到可行证据
    s_bad = run(make_session, [
        ("search_products", {"q": "pro"}),
        ("search_products", {"q": "acme mechanical"}),
        ("get_product_detail", {"product_ids": ["P7", "P3"]}),
        ("calc_checkout", {"product_ids": ["P7"]}),   # 未传券且件数不对，不给 +0.05
        ("finish", {"status": "recommend", "product_ids": ["P7", "P3"], "reported_total_price": 405}),
    ])
    r_bad = score(VOUCHER_TASK, s_bad, store, sim)
    assert not r_bad.evidence_found and max(r_bad.phi) <= 0.9 + 1e-9 and sum(r_bad.extras) == 0.0
    # 接着在 S1 找到 P1（100）并看详情：凑齐 S1 同店 400→350<=360，此时才进入 evidence_found=True
    s_good = run(make_session, [
        ("search_products", {"q": "pro"}),
        ("search_products", {"q": "acme mechanical"}),
        ("get_product_detail", {"product_ids": ["P7", "P3"]}),
        ("search_products", {"q": "mouse", "shop_id": "S1"}),
        ("get_product_detail", {"product_ids": ["P1"]}),
        ("calc_checkout", {"product_ids": ["P1", "P3"], "voucher": VOUCHER, "budget": 360}),
        ("finish", {"status": "recommend", "product_ids": ["P1", "P3"], "reported_total_price": 350}),
    ])
    r_good = score(VOUCHER_TASK, s_good, store, sim)
    assert r_good.evidence_found and r_good.first_evidence_step == 4 and r_good.traj_type == "A"
    assert r_good.segments[:5] == ["valid_search"] * 5 and r_good.extras[5] == pytest.approx(0.05)


def test_any_success_beats_any_failure():
    # 成功轨迹最低：报价不对 0.7，再扣满 0.15；失败轨迹最高：0 分加上算账奖励 0.05
    cfg = RewardConfig()
    assert cfg.price_wrong - cfg.penalty_cap > 0 + cfg.calc_bonus


# ---------------------------------------------------------------- 二次审核补的回归：证据与最终提交

SIMPLE_TASK = {"query": "the Acme Wireless Mouse Black under 110",
               "reward": {"product_id": "P1", "title": ["Acme Wireless Mouse Black"], "price": [{"less than": [0, 110]}]}}


def test_evidence_requires_viewing_details_even_when_all_conditions_are_on_the_card(make_session, store, sim):
    """题目只有标题和价格条件：搜索后直接报对，终局仍然成功，但不算找到证据（默认口径统一要求看过详情）。"""
    from shopsearch.reward import RewardConfig

    s = run(make_session, [("search_products", {"q": "acme wireless mouse black"}),
                           ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})])
    r = score(SIMPLE_TASK, s, store, sim)
    assert r.terminal == 1.0 and not r.evidence_found and not r.final_grounded and r.traj_type == "D"
    assert max(r.phi) == pytest.approx(0.9)
    checked = run(make_session, [("search_products", {"q": "acme wireless mouse black"}),
                                 ("get_product_detail", {"product_ids": ["P1"]}),
                                 ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})])
    r2 = score(SIMPLE_TASK, checked, store, sim)
    assert r2.evidence_found and r2.first_evidence_step == 1 and r2.final_grounded and r2.traj_type == "A"
    assert r2.segments == ["valid_search", "valid_search", "answer"]       # 看详情那一步是有效搜索，不是多余搜索
    # 另一种口径（按卡片上看得到的信息算）留作开关
    loose = score_trajectory(SIMPLE_TASK, s.steps, s.final, store, sim, RewardConfig(evidence_requires_detail=False))
    assert loose.evidence_found and loose.final_grounded and loose.traj_type == "A"


def test_submitting_an_unverified_product_is_not_grounded_even_if_another_was_verified(make_session, store, sim):
    """看了 P1 的详情，最后提交的却是没看过详情的 P7：P7 恰好也满足条件，终局成功，但不能算有依据的答案。"""
    task = {"query": "a black wireless mouse", "reward": {"product_id": "P1", "title": ["Acme Wireless Mouse Black"],
                                                          "attributes": [{"color": ["black"]}]}}
    s = run(make_session, [("search_products", {"q": "acme wireless mouse black"}),
                           ("get_product_detail", {"product_ids": ["P1"]}),
                           ("finish", {"status": "recommend", "product_ids": ["P7"], "reported_total_price": 105})])
    r = score(task, s, store, sim)
    assert r.terminal == 1.0 and r.evidence_found         # 对话里确实出现过核验过的合格商品（P1）
    assert r.final_grounded is False                      # 但提交的 P7 没核验过，老师轨迹不收
    good = run(make_session, [("search_products", {"q": "acme wireless mouse black"}),
                              ("get_product_detail", {"product_ids": ["P1"]}),
                              ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})])
    assert score(task, good, store, sim).final_grounded is True


def test_extra_submitted_products_are_not_grounded(make_session, store, sim):
    """单品题只查看了合格的 P1，却把没核验过的 P7 一起交上去：官方只看第一个，终局仍成功，但不能当老师的示范。"""
    task = {"query": "a black wireless mouse", "reward": {"product_id": "P1", "title": ["Acme Wireless Mouse Black"],
                                                          "attributes": [{"color": ["black"]}]}}
    s = run(make_session, [("search_products", {"q": "acme wireless mouse black"}),
                           ("get_product_detail", {"product_ids": ["P1"]}),
                           ("finish", {"status": "recommend", "product_ids": ["P1", "P7"], "reported_total_price": 100})])
    r = score(task, s, store, sim)
    assert r.official_success and r.evidence_found and r.final_grounded is False
    short = run(make_session, [("search_products", {"q": "acme"}), ("get_product_detail", {"product_ids": ["P1", "P3"]}),
                               ("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})])
    assert score(SHOP_TASK, short, store, sim).final_grounded is False            # 少交一件同样不算
