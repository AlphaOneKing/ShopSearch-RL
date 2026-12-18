import pytest

from conftest import CATALOG, KEYBOARD, MOUSE, PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK
from shopsearch.checkout import checkout, validate_voucher
from shopsearch.rules import evaluate_recommendation, infer_task_type, rule_score

BY_ID = {p["product_id"]: p for p in CATALOG}


# ---------------------------------------------------------------- 算账

def test_fixed_platform_voucher_matches_official_example():
    # 官方测试集第一道用券题：总价 453，满 170 减 34，用券后 419，预算 425
    voucher = {"voucher_type": "platform", "threshold": 170, "discount_type": "fixed", "face_value": 34}
    r = checkout([BY_ID["P6"]], voucher, 425)
    assert r["total_price"] == 453 and r["voucher_applicable"] and r["price_after_voucher"] == 419
    assert r["final_price"] == 419 and r["within_budget"] is True


def test_shop_voucher_needs_single_shop():
    voucher = {"voucher_type": "shop", "threshold": 100, "discount_type": "fixed", "face_value": 50}
    r = checkout([BY_ID["P1"], BY_ID["P5"]], voucher, 340)   # 两家店，总价 380
    assert r["voucher_applicable"] is False and r["final_price"] == 380 and r["within_budget"] is False
    r = checkout([BY_ID["P1"], BY_ID["P3"]], voucher, 360)   # 同一家店，总价 400 → 350
    assert r["voucher_applicable"] is True and r["final_price"] == 350 and r["within_budget"] is True


def test_percentage_voucher_uses_cap():
    voucher = {"voucher_type": "platform", "threshold": 100, "discount_type": "percentage", "discount": 0.5, "cap": 30}
    r = checkout([BY_ID["P3"]], voucher)        # 300：打五折是 150，但最多减 30 → 270
    assert r["price_after_voucher"] == 270
    voucher["cap"] = 1000
    assert checkout([BY_ID["P3"]], voucher)["price_after_voucher"] == 150


def test_threshold_is_inclusive_like_official_code():
    voucher = {"voucher_type": "platform", "threshold": 300, "discount_type": "fixed", "face_value": 10}
    assert checkout([BY_ID["P3"]], voucher)["voucher_applicable"] is True       # 300 >= 300
    voucher["threshold"] = 300.01
    assert checkout([BY_ID["P3"]], voucher)["voucher_applicable"] is False


def test_within_budget_without_voucher():
    assert checkout([BY_ID["P1"]], None, 100)["within_budget"] is True
    assert checkout([BY_ID["P1"]], None, 99.99)["within_budget"] is False
    assert checkout([BY_ID["P1"]])["within_budget"] is None


@pytest.mark.parametrize("bad", [
    "not a dict",
    {"voucher_type": "store", "threshold": 1, "discount_type": "fixed", "face_value": 1},
    {"voucher_type": "shop", "threshold": "1", "discount_type": "fixed", "face_value": 1},
    {"voucher_type": "shop", "threshold": -10, "discount_type": "fixed", "face_value": 1},
    {"voucher_type": "shop", "threshold": float("nan"), "discount_type": "fixed", "face_value": 1},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "fixed"},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "fixed", "face_value": -5},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "percentage", "discount": 0.1},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "percentage", "discount": 15, "cap": 30},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "percentage", "discount": 0, "cap": 30},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "percentage", "discount": 0.2, "cap": -1},
    {"voucher_type": "shop", "threshold": 1, "discount_type": "half"},
])
def test_validate_voucher_rejects(bad):
    with pytest.raises(ValueError):
        validate_voucher(bad)


# ---------------------------------------------------------------- 单个商品的判定

def test_target_product_scores_one_by_id(sim):
    score, total, hit = rule_score(BY_ID["P1"], MOUSE, sim)
    assert score == 1 and not total and not hit


def test_target_product_also_satisfies_every_criterion(sim):
    score, total, hit = rule_score(BY_ID["P1"], MOUSE, sim, use_id_shortcut=False)
    assert score == 1.0 and total == hit and total["title"] == 1 and total["sku & attrs"] == 1


def test_other_product_can_be_a_valid_answer(sim):
    # P7 不是目标商品，但满足全部条件：合格商品不止一个
    assert rule_score(BY_ID["P7"], MOUSE, sim)[0] == 1.0


def test_each_criterion_can_fail(sim):
    assert rule_score(BY_ID["P2"], MOUSE, sim)[0] == pytest.approx(2 / 4)   # 价格 120 超了，颜色是白的
    assert rule_score(BY_ID["P4"], MOUSE, sim)[0] == pytest.approx(3 / 4)   # 没有包邮
    assert rule_score(BY_ID["P3"], MOUSE, sim)[0] == pytest.approx(1 / 4)   # 只有包邮对得上


def test_price_modes(sim):
    p = BY_ID["P1"]   # 价格 100
    def s(price):
        return rule_score(p, {"product_id": "X", "price": [price]}, sim)[0]
    assert s({"less than": [0, 100]}) == 1 and s({"less than": [0, 99]}) == 0
    assert s({"greater than": [100, None]}) == 1 and s({"greater than": [101, None]}) == 0
    assert s({"between": [100, 100]}) == 1 and s({"between": [101, 200]}) == 0


def test_sku_and_attributes_take_best_sku_option(sim):
    reward = {"product_id": "X", "sku_options": [{"color family": "grey"}], "attributes": [{"connectivity": ["wireless"]}]}
    score, total, hit = rule_score(BY_ID["P1"], reward, sim)
    assert score == 1.0 and total["sku & attrs"] == 2 and hit["sku & attrs"] == 2
    reward["sku_options"] = [{"color family": "red"}]
    assert rule_score(BY_ID["P1"], reward, sim)[0] == pytest.approx(1 / 2)


def test_detail_unknown_hides_attribute_hits(sim):
    full = rule_score(BY_ID["P1"], MOUSE, sim, use_id_shortcut=False)[0]
    partial = rule_score(BY_ID["P1"], MOUSE, sim, use_id_shortcut=False, detail_known=False)[0]
    assert full == 1.0 and partial == pytest.approx(3 / 4)


def test_reward_without_criteria_does_not_crash(sim):
    assert rule_score(BY_ID["P2"], {"product_id": "P1"}, sim)[0] == 0.0


# ---------------------------------------------------------------- 三类题的成功条件

def test_task_type_inference():
    assert infer_task_type(PRODUCT_TASK) == "product"
    assert infer_task_type(SHOP_TASK) == "shop"
    assert infer_task_type(VOUCHER_TASK) == "voucher"


def test_product_task_uses_first_id_only(store, sim):
    assert evaluate_recommendation(PRODUCT_TASK, ["P1", "P2"], store, sim)["success"] is True
    assert evaluate_recommendation(PRODUCT_TASK, ["P2", "P1"], store, sim)["success"] is False
    assert evaluate_recommendation(PRODUCT_TASK, ["P7"], store, sim)["success"] is True
    assert evaluate_recommendation(PRODUCT_TASK, [], store, sim)["success"] is False
    assert evaluate_recommendation(PRODUCT_TASK, ["nope"], store, sim)["success"] is False


def test_shop_task_is_positional_and_needs_one_shop(store, sim):
    assert evaluate_recommendation(SHOP_TASK, ["P1", "P3"], store, sim)["success"] is True
    assert evaluate_recommendation(SHOP_TASK, ["P3", "P1"], store, sim)["success"] is False      # 顺序反了
    assert evaluate_recommendation(SHOP_TASK, ["P1"], store, sim)["success"] is False            # 少一件
    r = evaluate_recommendation(SHOP_TASK, ["P7", "P3"], store, sim)                             # 都合格但不同店
    assert r["rule"] == 1.0 and r["shop"] == 0 and r["success"] is False
    assert evaluate_recommendation(SHOP_TASK, ["P1", "P3", "P6"], store, sim)["success"] is True  # 多出来的被忽略


def test_voucher_task_checks_budget_after_voucher(store, sim):
    assert evaluate_recommendation(VOUCHER_TASK, ["P1", "P3"], store, sim)["success"] is True     # 400 → 350 <= 360
    r = evaluate_recommendation(VOUCHER_TASK, ["P7", "P3"], store, sim)                           # 两家店，券不可用，405 > 360
    assert r["rule"] == 1.0 and r["budget"] == 0 and r["success"] is False
    assert evaluate_recommendation(VOUCHER_TASK, ["P1"], store, sim)["success"] is False


def test_embedding_cache_eviction_never_drops_titles_in_use(monkeypatch):
    """缓存满了以后，正在用的标题不能被同一批新加的标题挤掉。"""
    import sys
    import types

    class StubModel:
        def __init__(self, *a, **k):
            pass

        def encode(self, sentences, **kwargs):
            class Vec(float):
                def __matmul__(self, other):
                    return 1.0 if float(self) == float(other) else 0.9
            return [Vec(len(s)) for s in sentences]

        def similarity(self, a, b):
            return [[1.0, 0.9], [0.9, 1.0]]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=StubModel))
    from shopsearch.rules import EmbeddingTitleSim

    sim = EmbeddingTitleSim("stub", cache_size=2)
    sim.warm(["a", "bb"])
    # "a" 是缓存里最旧的；和一个新标题一起用时不能报 KeyError
    assert sim.fast("a", "ccc") == 0.9
    assert len(sim._vectors) == 2 and "a" in sim._vectors and "ccc" in sim._vectors
    # 一批比缓存还大时，这一批全部保留到用完
    sim.warm(["d1", "d22", "d333", "d4444"])
    assert all(t in sim._vectors for t in ["d1", "d22", "d333", "d4444"])
    sim.warm(["e"])
    assert len(sim._vectors) == 2
