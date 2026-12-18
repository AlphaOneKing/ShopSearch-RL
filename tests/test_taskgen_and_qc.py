import json
import random

import pytest

from conftest import CATALOG, PRODUCT_TASK, SHOP_TASK, FakeClient
from shopsearch import qc, taskgen
from shopsearch.rules import evaluate_recommendation, rule_score

BY_ID = {p["product_id"]: p for p in CATALOG}


# ---------------------------------------------------------------- 划分与商品清单

def test_split_is_deterministic_and_roughly_proportional():
    splits = [taskgen.split_of_shop(str(i)) for i in range(20000)]
    assert splits == [taskgen.split_of_shop(str(i)) for i in range(20000)]
    share = {s: splits.count(s) / len(splits) for s in ("train", "dev", "test")}
    assert 0.02 < share["test"] < 0.04 and 0.04 < share["dev"] < 0.06 and share["train"] > 0.9


def test_load_pools_filters_and_excludes(tmp_path):
    rows = [
        ("A1", "10", 50.0, 2, 1, 0, 30),     # 干净
        ("A2", "10", 0.0, 2, 1, 0, 30),      # 价格为 0
        ("A3", "10", 50.0, 0, 0, 0, 30),     # 没有属性也没有规格
        ("A4", "10", 50.0, 1, 0, 0, 5),      # 标题太短
        ("B1", "11", 50.0, 1, 0, 0, 30),     # 商品在排除名单里
        ("C1", "12", 50.0, 1, 0, 0, 30),     # 店铺在排除名单里
        ("A5", "10", 80.0, 0, 2, 1, 30),     # 干净
    ]
    path = tmp_path / "meta.tsv"
    path.write_text("".join("\t".join(map(str, r)) + "\n" for r in rows))
    pools = taskgen.load_pools(str(path), exclude_products={"B1"}, exclude_shops={"12"})
    pool = pools[taskgen.split_of_shop("10")]
    assert pool.product_ids == ["A1", "A5"] and pool.by_shop == {"10": ["A1", "A5"]}
    assert sum(len(p.product_ids) for p in pools.values()) == 2
    assert pool.shops_with_at_least(2) == ["10"] and pool.shops_with_at_least(3) == []


# ---------------------------------------------------------------- 判分条件

def test_sample_criteria_is_reproducible():
    a = taskgen.sample_criteria(BY_ID["P1"], random.Random(5))
    b = taskgen.sample_criteria(BY_ID["P1"], random.Random(5))
    assert a == b and a[0]["product_id"] == "P1" and a[0]["title"] == ["Acme Wireless Mouse Black"]
    assert a[1][0] == "1. The `title` is `Acme Wireless Mouse Black`."


def test_target_product_always_satisfies_its_own_criteria(sim):
    # 出题的基本保证：目标商品逐条满足题目的条件（不靠"编号相同"的捷径）
    for seed in range(300):
        rng = random.Random(seed)
        product = rng.choice(CATALOG)
        reward, lines = taskgen.sample_criteria(product, rng)
        assert rule_score(product, reward, sim, use_id_shortcut=False)[0] == 1.0, (seed, reward)
        n_conditions = (len(reward.get("title", [])) + sum(len(o) for o in reward.get("sku_options", []))
                        + sum(len(a) for a in reward.get("attributes", [])) + len(reward.get("service", []))
                        + len(reward.get("price", [])))
        assert len(lines) == n_conditions


def test_delivery_time_keys_are_not_used_as_criteria():
    product = dict(BY_ID["P1"], sku_options={"1": {"min_delivery_time": "5", "color family": "black"}},
                   attributes={"max_delivery_time": ["10"], "color": ["black"]})
    for seed in range(50):
        reward, lines = taskgen.sample_criteria(product, random.Random(seed))
        assert "delivery" not in json.dumps(reward) and "delivery" not in " ".join(lines)


def test_exclude_drops_fields():
    for seed in range(30):
        reward, _ = taskgen.sample_criteria(BY_ID["P3"], random.Random(seed), exclude=("price", "service"))
        assert "price" not in reward and "service" not in reward


def test_voucher_blueprint_is_solvable_by_its_targets(store, sim):
    made = 0
    for seed in range(200):
        rng = random.Random(seed)
        for vtype, products in (("shop", [BY_ID["P1"], BY_ID["P3"]]), ("platform", [BY_ID["P4"], BY_ID["P6"]])):
            bp = taskgen.voucher_blueprint(products, vtype, rng)
            if bp is None:
                continue
            made += 1
            v = bp["voucher"]
            assert v["budget"] >= v["price_after_voucher"] and v["threshold"] <= sum(p["price"] for p in products)
            assert all("price" not in r for r in bp["reward"]) and bp["external"].startswith("My budget is only")
            ids = [p["product_id"] for p in products]
            assert evaluate_recommendation(bp, ids, store, sim)["success"] is True
    assert made > 250


def test_shop_and_product_blueprints(store, sim):
    bp = taskgen.shop_blueprint([BY_ID["P1"], BY_ID["P3"]], random.Random(1))
    assert bp["task_type"] == "shop" and bp["target_shop_ids"] == ["S1"] and len(bp["requirements"]) == 2
    assert evaluate_recommendation(bp, ["P1", "P3"], store, sim)["success"] is True
    simple = taskgen.product_blueprint(BY_ID["P1"], random.Random(1), simple=True)
    assert simple["difficulty"] == "simple" and set(simple["reward"]) <= {"product_id", "title", "price"}
    normal = [taskgen.product_blueprint(BY_ID["P1"], random.Random(s)) for s in range(40)]
    assert all(bp is None or len(bp["reward"]) > 2 for bp in normal) and any(normal)


def test_no_solution_blueprint_excludes_its_own_target(sim):
    bp = next(b for b in (taskgen.no_solution_blueprint(BY_ID["P1"], random.Random(s)) for s in range(40)) if b)
    assert bp["expected_status"] == "partial_alternative"
    upper = bp["reward"]["price"][0]["less than"][1]
    assert upper < BY_ID["P1"]["price"]
    assert rule_score(BY_ID["P1"], bp["reward"], sim, use_id_shortcut=False)[0] < 1


def test_refuse_blueprint():
    bp = taskgen.refuse_blueprint(random.Random(0))
    assert bp["expected_status"] == "refuse" and bp["refuse_category"] in taskgen.REFUSE_CATEGORIES


# ---------------------------------------------------------------- 口语改写

def test_render_prompt_lists_requirements():
    bp = taskgen.shop_blueprint([BY_ID["P1"], BY_ID["P3"]], random.Random(1))
    prompt = taskgen.render_prompt(bp, random.Random(0))
    assert "## Product 1" in prompt and "## Product 2" in prompt and "a shop that sells multiple products" in prompt
    assert bp["requirements"][1][0] in prompt and '"query": "..."' in prompt
    dialogue = taskgen.render_prompt(bp, random.Random(0), with_dialogue=True)
    assert '"dialogue"' in dialogue and "clarifying question" in dialogue
    refuse = taskgen.render_prompt(taskgen.refuse_blueprint(random.Random(0)), random.Random(0))
    assert "declines such requests" in refuse


def test_parse_rendered_query_and_voucher_suffix():
    bp = next(b for b in (taskgen.voucher_blueprint([BY_ID["P1"], BY_ID["P3"]], "shop", random.Random(s)) for s in range(20)) if b)
    task = taskgen.parse_rendered('```json\n{"query": "need a mouse and a keyboard"}\n```', bp)
    assert task["query"].startswith("need a mouse and a keyboard\n\nMy budget is only") and task["dialogue_prefix"] == []
    assert bp["query"] is None                       # 蓝图本身不被修改


def test_parse_rendered_dialogue():
    bp = taskgen.product_blueprint(BY_ID["P1"], random.Random(1), simple=True)
    out = json.dumps({"dialogue": [{"role": "user", "content": "a mouse"}, {"role": "assistant", "content": "which color?"},
                                   {"role": "user", "content": "black, wireless"}]})
    task = taskgen.parse_rendered(out, bp)
    assert task["query"] == "black, wireless" and [t["role"] for t in task["dialogue_prefix"]] == ["user", "assistant"]


@pytest.mark.parametrize("bad", [
    "no json here", '{"query": ""}', '{"query": 3}',
    '{"dialogue": [{"role": "user", "content": "a"}]}',
    '{"dialogue": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}, {"role": "user", "content": "c"}]}',
])
def test_parse_rendered_rejects_bad_output(bad):
    bp = taskgen.product_blueprint(BY_ID["P1"], random.Random(1), simple=True)
    assert taskgen.parse_rendered(bad, bp) is None


def test_render_task_retries_once():
    bp = taskgen.product_blueprint(BY_ID["P1"], random.Random(1), simple=True)
    outputs = iter(["garbage", '{"query": "a black mouse"}'])
    task = taskgen.render_task(bp, lambda prompt: next(outputs), random.Random(0))
    assert task["query"] == "a black mouse"
    assert taskgen.render_task(bp, lambda prompt: "garbage", random.Random(0)) is None


# ---------------------------------------------------------------- 质检

def test_title_queries():
    assert qc.title_queries("Acme Wireless Mouse, Black (2.4G) for PC & Mac") == [
        "Acme Wireless Mouse", "Acme Wireless Mouse Black 2.4G", "Acme Wireless Mouse Black 2.4G for PC Mac"]
    assert qc.title_queries("Hose") == ["Hose"]


def test_find_rank_and_reachability():
    client = FakeClient(CATALOG)
    assert qc.find_rank(client, "wireless mouse", "P4") == 3
    assert qc.find_rank(client, "wireless mouse", "P3") is None
    r = qc.reachability(dict(SHOP_TASK, target_shop_ids=["S1"]), client)
    assert r["reachable"] and [x["rank"] for x in r["items"]] == [1, 1]
    unreachable = dict(PRODUCT_TASK, reward=dict(PRODUCT_TASK["reward"], product_id="P6"))   # 标题和目标对不上
    assert qc.reachability(unreachable, client)["reachable"] is False


def test_shortcut(store, sim):
    client = FakeClient(CATALOG)
    easy = dict(PRODUCT_TASK, query="acme wireless mouse black")          # 原话一搜第一条就是合格商品
    hard = dict(PRODUCT_TASK, query="wireless mouse white")               # 第一条是 P2，不合格
    assert qc.shortcut(easy, client, store, sim) is True
    assert qc.shortcut(hard, client, store, sim) is False
    assert qc.shortcut(dict(SHOP_TASK, query="acme"), client, store, sim) is False   # 只检查单品题


def test_verify_no_solution(store, sim):
    client = FakeClient(CATALOG)
    # 带品牌前缀的目标标题：剥离首词 "Acme" 后仍应能检出别家的低价合格品 P4（90 元）
    cheap = {"product_id": "P1", "title": ["Acme Wireless Mouse Black"], "price": [{"less than": [0, 50]}]}
    r = qc.verify_no_solution({"query": "a black wireless mouse under 50", "reward": cheap}, client, store, sim)
    assert r["no_solution"] is True
    loose = {"product_id": "P1", "title": ["Acme Wireless Mouse Black"], "price": [{"less than": [0, 95]}]}
    r = qc.verify_no_solution({"query": "a black wireless mouse under 95", "reward": loose}, client, store, sim)
    assert r["no_solution"] is False and "P4" in r["solutions"]


def test_shortcut_uses_dialogue_prefix(store, sim):
    client = FakeClient(CATALOG)
    task = dict(PRODUCT_TASK,
                dialogue_prefix=[{"role": "user", "content": "acme wireless"}, {"role": "assistant", "content": "which?"}],
                query="mouse black")
    assert qc.shortcut(task, client, store, sim) is True


def test_backtranslation_audit():
    task = {"query": "black wireless mouse under 110 with free shipping", "reward": PRODUCT_TASK["reward"]}
    assert "black wireless mouse under 110" in qc.backtranslate_prompt(task)
    good = json.dumps({"same_shop": False, "products": [{"category": "wireless mouse", "requirements": ["color: black"],
                                      "price_min": None, "price_max": 110, "services": ["freeShipping"]}]})
    assert qc.audit_backtranslation(task, good) == []
    # less than 110 提取成 price_min=0 也不应误杀
    zero_min = json.dumps({"same_shop": False, "products": [{"category": "wireless mouse", "requirements": ["color: black"],
                                          "price_min": 0, "price_max": "110", "services": ["freeShipping"]}]})
    assert qc.audit_backtranslation(task, zero_min) == []
    lost_price = json.dumps({"same_shop": False, "products": [{"category": "wireless mouse", "requirements": ["color: black"],
                                           "price_min": None, "price_max": None, "services": ["freeShipping"]}]})
    assert any("price range" in x for x in qc.audit_backtranslation(task, lost_price))
    lost_color = json.dumps({"same_shop": False, "products": [{"category": "wireless mouse", "requirements": [],
                                           "price_min": None, "price_max": 110, "services": []}]})
    issues = qc.audit_backtranslation(task, lost_color)
    assert any("'black'" in x for x in issues) and any("services" in x for x in issues)
    assert qc.audit_backtranslation(task, json.dumps({"same_shop": False, "products": []})) == ["number of products: expected 1, extracted 0"]
    # 结构残缺的回复（空壳、缺字段、类型不对）一律要求重试，不能得出"通过"或"不合格"的结论
    for broken in ({"products": [{}]}, {"same_shop": False, "products": [{}]},
                   {"same_shop": False, "products": [{"category": "mouse", "requirements": "black", "price_min": None,
                                                      "price_max": 110, "services": ["freeShipping"]}]},
                   {"same_shop": False, "products": [{"category": "mouse", "requirements": [], "price_min": None,
                                                      "price_max": [110], "services": ["freeShipping"]}]},
                   {"same_shop": False, "products": [{"category": "mouse", "requirements": [], "price_min": None,
                                                      "price_max": 110, "services": "freeShipping"}]},
                   {"same_shop": "no", "products": []}, [1, 2]):
        with pytest.raises(qc.UnparseableAudit):
            qc.audit_backtranslation(task, json.dumps(broken))
        with pytest.raises(qc.UnparseableAudit):                    # 没有价格条件的题也不能让空壳蒙混过关
            qc.audit_backtranslation({"query": "a mouse", "reward": {"product_id": "P1", "title": ["Acme Wireless Mouse Black"]}},
                                     json.dumps(broken))
    with pytest.raises(qc.UnparseableAudit):      # 结构不对要重试，不能当成"题目不合格"
        qc.audit_backtranslation(task, "???")
    # 同店题漏掉 same_shop 必须检出
    shop_no_same = json.dumps({"same_shop": False, "products": [
        {"category": "wireless mouse", "requirements": ["black"], "price_min": None, "price_max": None, "services": ["freeShipping"]},
        {"category": "mechanical keyboard", "requirements": ["blue"], "price_min": None, "price_max": None, "services": []},
    ]})
    assert any("same_shop" in x for x in qc.audit_backtranslation(SHOP_TASK, shop_no_same))
    shop_ok = json.dumps({"same_shop": True, "products": [
        {"category": "wireless mouse", "requirements": ["black"], "price_min": None, "price_max": None, "services": ["freeShipping"]},
        {"category": "mechanical keyboard", "requirements": ["blue"], "price_min": None, "price_max": None, "services": []},
    ]})
    assert qc.audit_backtranslation(SHOP_TASK, shop_ok) == []


def test_backtranslation_prompt_uses_all_user_turns_and_skips_voucher_text():
    task = {"query": "black one please\n\nMy budget is only `5`", "external": "My budget is only `5`",
            "dialogue_prefix": [{"role": "user", "content": "I want a mouse"}, {"role": "assistant", "content": "color?"}],
            "reward": PRODUCT_TASK["reward"]}
    prompt = qc.backtranslate_prompt(task)
    assert "I want a mouse\nblack one please" in prompt and "My budget" not in prompt and "color?" not in prompt


def test_near_duplicates():
    np = pytest.importorskip("numpy")
    v = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.1, 0.995]], dtype="float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert qc.near_duplicates(v, 0.88) == [1, 3]


def test_shortcut_quota_keeps_share_of_product_tasks():
    from shopsearch.qc import shortcut_quota

    assert shortcut_quota(70, 0.30) == 30          # 70 道非捷径 + 30 道捷径 = 捷径占 30%
    assert shortcut_quota(7, 0.30) == 3
    assert shortcut_quota(0, 0.30) == 0            # 没有非捷径题时不保留，避免单品题全是捷径题
    assert shortcut_quota(50, 0.0) == 0            # 0 表示全删
    assert shortcut_quota(5, 1.0) >= 10 ** 6
    for n in range(1, 200):                        # 任何情况下占比都不超过设定值
        k = shortcut_quota(n, 0.30)
        assert k / (n + k) <= 0.30 + 1e-9
    # 简单题也算单品类题目，而且大多本身就是捷径题：把它们算进去之后，名额变少
    assert shortcut_quota(70, 0.30, n_simple=30, n_simple_shortcut=24) == 8      # (24+8)/(70+30+8) = 29.6%
    assert shortcut_quota(10, 0.30, n_simple=30, n_simple_shortcut=27) == 0      # 简单题已经超额，一道都不留
    for n in range(1, 120, 7):
        for s_all, s_sc in ((0, 0), (20, 10), (50, 45)):
            k = shortcut_quota(n, 0.30, s_all, s_sc)
            assert k == 0 or (s_sc + k) / (n + s_all + k) <= 0.30 + 1e-9
