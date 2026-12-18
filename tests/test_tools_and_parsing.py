import json

import pytest

from shopsearch.parsing import parse_turn
from shopsearch.tools import TOOL_NAMES, TOOLS


# ---------------------------------------------------------------- 工具与会话状态

def test_tool_schema_lists_four_tools():
    assert TOOL_NAMES == ("search_products", "get_product_detail", "calc_checkout", "finish")
    for t in TOOLS:
        assert t["function"]["parameters"]["type"] == "object"


def test_search_records_new_products(make_session):
    s = make_session()
    r = s.step("search_products", {"q": "wireless mouse"})
    assert r.valid and r.kind == "search"
    assert r.new_observed == ["P1", "P2", "P4", "P7"] and set(s.observed) == {"P1", "P2", "P4", "P7"}
    assert r.observation["remaining_tool_calls"] == 11
    cards = r.observation["results"]
    assert set(cards[0]) == {"product_id", "shop_id", "title", "price", "service", "sold_count"}
    # 同样的商品再出现一次，不算新看到
    r2 = s.step("search_products", {"q": "mouse black"})
    assert r2.new_observed == []


def test_search_within_shop(make_session):
    s = make_session()
    r = s.step("search_products", {"q": "keyboard", "shop_id": "S1", "page": "1"})
    assert [c["product_id"] for c in r.observation["results"]] == ["P3"]


@pytest.mark.parametrize("args, fragment", [
    ({}, "q must be"),
    ({"q": "  "}, "q must be"),
    ({"q": "mouse", "page": 6}, "page must be"),
    ({"q": "mouse", "page": True}, "page must be"),
    ({"q": "mouse", "sort": "cheapest"}, "sort must be"),
    ({"q": "mouse", "service": "fast"}, "unknown service"),
    ({"q": "mouse", "price": 100}, "price must be"),
    ("mouse", "arguments must be"),
])
def test_search_argument_errors(make_session, args, fragment):
    s = make_session()
    r = s.step("search_products", args)
    assert not r.valid and r.kind == "invalid" and fragment in r.error
    assert s.calls_used == 1                      # 无效调用也算次数
    assert "error" in r.observation and r.observation["remaining_tool_calls"] == 11


def test_detail_requires_products_seen_in_search(make_session):
    s = make_session()
    r = s.step("get_product_detail", {"product_ids": ["P1"]})
    assert not r.valid and "have not appeared" in r.error
    s.step("search_products", {"q": "wireless mouse"})
    r = s.step("get_product_detail", {"product_ids": ["P1", "P2"]})
    assert r.valid and r.kind == "detail" and r.new_detailed == ["P1", "P2"] and s.detailed == {"P1", "P2"}
    info = r.observation["results"][0]
    assert set(info) == {"product_id", "short_description", "description", "sku_options", "attributes"}
    assert info["description"].endswith("...[truncated]") and len(info["description"]) < 700
    # 再看一次，不算新看
    assert s.step("get_product_detail", {"product_ids": "P1"}).new_detailed == []


def test_detail_limits_number_of_ids(make_session):
    s = make_session()
    s.step("search_products", {"q": "wireless mouse"})
    r = s.step("get_product_detail", {"product_ids": ["P1", "P2", "P4", "P7"]})
    assert not r.valid and "at most 3" in r.error


def test_calc_checkout(make_session):
    s = make_session()
    s.step("search_products", {"q": "acme"})
    voucher = {"voucher_type": "shop", "threshold": 350, "discount_type": "fixed", "face_value": 50}
    r = s.step("calc_checkout", {"product_ids": ["P1", "P3"], "voucher": voucher, "budget": 360})
    assert r.valid and r.kind == "calc"
    res = r.observation["results"]
    assert res["total_price"] == 400 and res["voucher_applicable"] and res["price_after_voucher"] == 350
    assert res["final_price"] == 350 and res["within_budget"] is True and res["same_shop"] is True
    # 没有券时只给总价
    res = s.step("calc_checkout", {"product_ids": ["P1"]}).observation["results"]
    assert res["final_price"] == 100 and "voucher_applicable" not in res and "within_budget" not in res


def test_calc_rejects_bad_voucher_and_unseen_products(make_session):
    s = make_session()
    s.step("search_products", {"q": "acme"})
    r = s.step("calc_checkout", {"product_ids": ["P1"], "voucher": {"voucher_type": "shop"}})
    assert not r.valid and "discount_type" in r.error
    r = s.step("calc_checkout", {"product_ids": ["P5"]})
    assert not r.valid and "have not appeared" in r.error


def test_finish_ends_session(make_session):
    s = make_session()
    s.step("search_products", {"q": "wireless mouse"})
    r = s.step("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100})
    assert r.valid and r.kind == "finish" and s.done and not s.budget_exceeded
    assert s.final == {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100,
                       "explanation": "", "unobserved_ids": []}
    assert s.calls_used == 1                      # finish 不占工具次数
    with pytest.raises(RuntimeError):
        s.step("search_products", {"q": "x"})


def test_finish_with_unseen_product_is_recorded_not_rejected(make_session):
    s = make_session()
    r = s.step("finish", {"status": "recommend", "product_ids": ["P1", "FAKE"]})
    assert r.valid and s.done and s.final["unobserved_ids"] == ["P1", "FAKE"]


def test_invalid_finish_can_be_retried(make_session):
    s = make_session()
    r = s.step("finish", {"status": "done", "product_ids": []})
    assert not r.valid and not s.done and s.calls_used == 1
    r = s.step("finish", {"status": "recommend", "product_ids": []})
    assert not r.valid and "must not be empty" in r.error
    r = s.step("finish", {"status": "refuse", "product_ids": ["P1"]})
    assert not r.valid and "must be empty" in r.error
    r = s.step("finish", {"status": "refuse", "product_ids": []})
    assert r.valid and s.done and s.final["status"] == "refuse"


def test_budget_exhaustion_ends_without_answer(make_session):
    s = make_session(max_tool_calls=2)
    s.step("search_products", {"q": "mouse"})
    r = s.step("search_products", {"q": "keyboard"})
    assert r.observation["remaining_tool_calls"] == 0 and not s.done
    r = s.step("search_products", {"q": "hose"})
    assert not r.valid and s.done and s.budget_exceeded and s.final is None


def test_finish_still_allowed_when_budget_is_used_up(make_session):
    s = make_session(max_tool_calls=1)
    s.step("search_products", {"q": "wireless mouse"})
    r = s.step("finish", {"status": "recommend", "product_ids": ["P1"]})
    assert r.valid and s.done and not s.budget_exceeded


def test_repeat_flag_catches_alternating_and_normalized_calls(make_session):
    s = make_session()
    a = s.step("search_products", {"q": "mouse"})
    b = s.step("search_products", {"page": 1, "q": " Mouse ", "sort": "default"})   # 归一化后与第一次等价
    c = s.step("search_products", {"q": "mouse", "page": 2})
    d = s.step("search_products", {"q": "mouse", "page": 1})                        # 交替重复也算重复
    assert [a.repeat, b.repeat, c.repeat, d.repeat] == [False, True, False, True]


def test_retry_after_invalid_call_is_not_penalized_as_repeat(make_session):
    s = make_session()
    bad = s.step("get_product_detail", {"product_ids": ["P1"]})
    assert not bad.valid
    s.step("search_products", {"q": "wireless mouse"})
    ok = s.step("get_product_detail", {"product_ids": ["P1"]})
    assert ok.valid and not ok.repeat


def test_unknown_tool(make_session):
    s = make_session()
    r = s.step("buy_now", {"product_ids": ["P1"]})
    assert not r.valid and "unknown tool" in r.error and s.calls_used == 1


def test_render_is_compact_json(make_session):
    s = make_session()
    r = s.step("search_products", {"q": "hose"})
    text = s.render(r)
    assert json.loads(text) == r.observation and ", " not in text.split('"title"')[0]


def test_step_record_round_trip(make_session):
    s = make_session()
    r = s.step("search_products", {"q": "hose"})
    assert type(r).from_dict(json.loads(json.dumps(r.to_dict()))) == r


# ---------------------------------------------------------------- 解析模型输出

def test_parse_normal_turn():
    t = parse_turn('<think>look for a mouse</think>\n<tool_call>\n{"name": "search_products", "arguments": {"q": "mouse"}}\n</tool_call>')
    assert t.error is None and t.think == "look for a mouse"
    assert t.name == "search_products" and t.arguments == {"q": "mouse"} and t.n_tool_calls == 1


def test_parse_accepts_official_style():
    t = parse_turn('<tool_call>[{"name": "finish", "parameters": {"status": "refuse", "product_ids": []}}]</tool_call>')
    assert t.error is None and t.name == "finish" and t.arguments["status"] == "refuse" and t.think == ""


def test_parse_takes_first_of_several_calls():
    t = parse_turn('<tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {}}</tool_call>')
    assert t.name == "a" and t.n_tool_calls == 2


@pytest.mark.parametrize("text", [
    "I think the answer is P1.",
    "<tool_call>{not json}</tool_call>",
    '<tool_call>"just a string"</tool_call>',
    '<tool_call>{"arguments": {}}</tool_call>',
    "<tool_call>[]</tool_call>",
])
def test_parse_errors(text):
    t = parse_turn(text)
    assert t.error and t.name is None


# ---------------------------------------------------------------- 二次审核补的回归

@pytest.mark.parametrize("page", ["²", "1²", "①", "٣", 10 ** 30, 1.5, "abc", None.__class__])
def test_odd_page_values_are_invalid_calls_not_crashes(make_session, page):
    s = make_session()
    r = s.step("search_products", {"q": "mouse", "page": page})
    assert r.valid is False and "page" in r.error
    ok = s.step("search_products", {"q": "mouse", "page": "2"})       # 后续轮次可以继续
    assert ok.valid is True


def test_detail_only_counts_products_the_service_returned(store):
    from conftest import CATALOG, FakeClient
    from shopsearch.tools import ShopSession

    class DroppingClient(FakeClient):
        def view_product_information(self, product_ids):          # 模拟服务端查不到 P2
            return [x for x in super().view_product_information(product_ids) if x["product_id"] != "P2"]

    s = ShopSession(DroppingClient(CATALOG), store)
    s.step("search_products", {"q": "wireless mouse"})
    r = s.step("get_product_detail", {"product_ids": ["P1", "P2"]})
    assert r.valid and r.new_detailed == ["P1"] and s.detailed == {"P1"}


@pytest.mark.parametrize("huge", [10 ** 400, -(10 ** 400), float("inf"), float("nan")])
def test_huge_numbers_are_invalid_calls_not_crashes(make_session, huge):
    s = make_session()
    s.step("search_products", {"q": "wireless mouse"})
    assert s.step("calc_checkout", {"product_ids": ["P1"], "budget": huge}).valid is False
    voucher = {"voucher_type": "platform", "discount_type": "fixed", "threshold": huge, "face_value": 1}
    assert s.step("calc_checkout", {"product_ids": ["P1"], "voucher": voucher}).valid is False
    r = s.step("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": huge})
    assert r.valid is False and not s.done
    assert s.step("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100}).valid   # 对局可以继续
