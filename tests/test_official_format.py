from shopsearch.official_format import generate_tool_call_id, to_official_rollout


def run(make_session, calls):
    s = make_session()
    for name, args in calls:
        s.step(name, args)
    return s


def calls_of(step):
    return [(c["name"], c["parameters"]) for c in step["completion"]["message"].get("tool_call", [])]


def test_tool_names_are_mapped_to_official_ones(make_session):
    s = run(make_session, [
        ("search_products", {"q": "acme", "page": 2, "shop_id": "S1", "sort": "priceasc"}),
        ("search_products", {"q": "acme"}),
        ("get_product_detail", {"product_ids": ["P1", "P3"]}),
        ("calc_checkout", {"product_ids": ["P1", "P3"]}),
        ("finish", {"status": "recommend", "product_ids": ["P1", "P3"], "reported_total_price": 400}),
    ])
    out = to_official_rollout("the query", s.steps, thinks=["t0", "t1", "t2", "t3", "t4"])
    assert len(out) == 5
    assert calls_of(out[0]) == [("find_product", {"q": "acme", "page": 2, "shop_id": "S1", "sort": "priceasc"})]
    assert calls_of(out[1]) == [("find_product", {"q": "acme", "page": 1})]
    assert calls_of(out[2]) == [("view_product_information", {"product_ids": "P1,P3"})]
    assert calls_of(out[3])[0][0] == "calc_checkout"
    assert calls_of(out[4]) == [("recommend_product", {"product_ids": "P1,P3"}), ("terminate", {"status": "success"})]
    for i, step in enumerate(out):
        assert step["extra_info"] == {"step": i + 1, "query": "the query", "timestamp": 0}
        assert step["completion"]["message"]["think"] == f"t{i}"
        assert step["completion"]["message"]["obs"][0]["tool_call_id"] == step["completion"]["message"]["tool_call"][0]["tool_call_id"]


def test_refuse_has_no_recommendation(make_session):
    s = run(make_session, [("finish", {"status": "refuse", "product_ids": []})])
    out = to_official_rollout("q", s.steps)
    assert calls_of(out[0]) == [("terminate", {"status": "failure"})]


def test_partial_alternative_still_passes_products(make_session):
    s = run(make_session, [("search_products", {"q": "mouse"}),
                           ("finish", {"status": "partial_alternative", "product_ids": ["P4"]})])
    out = to_official_rollout("q", s.steps)
    assert calls_of(out[1]) == [("recommend_product", {"product_ids": "P4"}), ("terminate", {"status": "failure"})]


def test_empty_trajectory_still_yields_one_step():
    out = to_official_rollout("q", [])
    assert len(out) == 1 and out[0]["extra_info"]["query"] == "q" and out[0]["completion"]["message"] == {}


def test_tool_call_id_is_stable_and_distinct():
    # 与官方实现逐个对比的检查放在 scripts/check_against_official.py 里（需要官方仓库）
    a = generate_tool_call_id("find_product", {"q": "x", "page": 1})
    assert len(a) == 8 and a == generate_tool_call_id("find_product", {"q": "x", "page": 1})
    assert a != generate_tool_call_id("find_product", {"q": "x", "page": 2})


def test_invalid_finish_does_not_emit_bogus_call(make_session):
    s = run(make_session, [("finish", {"status": "refuse", "product_ids": ["P1"]}),
                           ("finish", {"status": "refuse", "product_ids": []})])
    out = to_official_rollout("q", s.steps)
    assert calls_of(out[0]) == []
    assert calls_of(out[1]) == [("terminate", {"status": "failure"})]


def test_rejected_calls_are_not_exported_as_executed_tool_calls(make_session):
    """环境拒绝的调用（例如整数编号指向没见过的商品）不能出现在官方格式的工具调用里。"""
    from shopsearch.official_format import to_official_rollout

    s = make_session()
    s.step("search_products", {"q": "wireless mouse"})
    s.step("get_product_detail", {"product_ids": [1, 2]})             # 没在搜索结果里出现过 → 无效
    s.step("search_products", {"q": ""})                               # 空查询 → 无效
    s.step("calc_checkout", {"product_ids": [7]})                      # 无效
    s.step("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})
    assert [r.valid for r in s.steps] == [True, False, False, False, True]
    rollout = to_official_rollout("q", s.steps, thinks=["a", "b", "c", "d", "e"])
    names = [[c["name"] for c in step["completion"]["message"].get("tool_call", [])] for step in rollout]
    assert names == [["find_product"], [], [], [], ["recommend_product", "terminate"]]
    assert all(step["completion"]["message"]["think"] for step in rollout)     # 每一轮的推理文本都保留
