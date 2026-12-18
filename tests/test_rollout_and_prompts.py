import json

import pytest

from conftest import CATALOG, PARTIAL_TASK, PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch.parsing import parse_turn
from shopsearch.prompts import format_assistant_turn, initial_messages, system_rules, to_api_messages, tools_block
from shopsearch.reward import score_trajectory
from shopsearch.rollout import Episode, choose_takeover_step, continue_episode, run_episode, to_sft_sample
from shopsearch.scripted import OraclePolicy
from shopsearch.tools import TOOLS


def scripted(turns):
    """按顺序吐出预先写好的若干轮输出。"""
    it = iter(turns)
    return lambda messages: next(it)


def turn(name, args, think="ok"):
    return format_assistant_turn(think, name, args)


# ---------------------------------------------------------------- 提示词与消息格式

def test_system_rules_mention_budget_and_order():
    text = system_rules(9)
    assert "at most 9 tool calls" in text and "same order" in text and "Never invent" in text


def test_tools_block_uses_qwen_wording():
    block = tools_block()
    assert block.startswith("# Tools\n\nYou may call one or more functions")
    assert block.count("\n{\"type\": \"function\"") == len(TOOLS)
    assert block.endswith('{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def test_initial_messages_include_dialogue_prefix():
    task = dict(PRODUCT_TASK, dialogue_prefix=[{"role": "user", "content": "I need a mouse"},
                                                {"role": "assistant", "content": "Any preference?"}])
    roles = [m["role"] for m in initial_messages(task)]
    assert roles == ["system", "user", "assistant", "user"]


def test_to_api_messages_wraps_tool_results():
    msgs = initial_messages(PRODUCT_TASK) + [
        {"role": "assistant", "content": turn("search_products", {"q": "mouse"})},
        {"role": "tool", "content": '{"results":[]}'},
        {"role": "tool", "content": '{"results":[1]}'},
        {"role": "assistant", "content": "x"},
    ]
    api = to_api_messages(msgs)
    assert [m["role"] for m in api] == ["system", "user", "assistant", "user", "assistant"]
    assert api[0]["content"].endswith("</tool_call>") and "# Tools" in api[0]["content"]
    assert api[3]["content"] == '<tool_response>\n{"results":[]}\n</tool_response>\n<tool_response>\n{"results":[1]}\n</tool_response>'
    assert all(set(m) == {"role", "content"} for m in api)


def test_assistant_turn_round_trips_through_parser():
    t = parse_turn(turn("finish", {"status": "refuse", "product_ids": []}, think="must refuse"))
    assert t.error is None and t.think == "must refuse" and t.name == "finish"


# ---------------------------------------------------------------- 做完一道题

@pytest.mark.parametrize("task, expected_total", [(PRODUCT_TASK, 1.0), (SHOP_TASK, 1.0), (VOUCHER_TASK, 1.05),
                                                   (REFUSE_TASK, 1.0), (PARTIAL_TASK, 1.0)])
def test_oracle_policy_solves_every_task_type(store, sim, task, expected_total):
    if task is PARTIAL_TASK:
        task = dict(task, reward={"product_id": "P4", "title": ["Zeta Wireless Mouse Black"]})
    ep = run_episode(task, OraclePolicy(task), FakeClient(CATALOG), store)
    assert ep.stop_reason == "finished" and ep.final is not None
    r = score_trajectory(task, ep.steps, ep.final, store, sim)
    assert r.total == pytest.approx(expected_total)


def test_episode_message_layout(store):
    ep = run_episode(PRODUCT_TASK, OraclePolicy(PRODUCT_TASK), FakeClient(CATALOG), store)
    roles = [m["role"] for m in ep.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert len(ep.steps) == len(ep.thinks) == len(ep.assistant_mask) == roles.count("assistant") == 3
    assert ep.assistant_mask == [1, 1, 1] and ep.takeover_step is None
    assert json.loads(ep.messages[3]["content"])["remaining_tool_calls"] == 11
    assert Episode.from_dict(json.loads(json.dumps(ep.to_dict()))) == ep


def test_unparseable_output_counts_as_invalid_call(store):
    ep = run_episode(PRODUCT_TASK, lambda m: "I will just answer: P1.", FakeClient(CATALOG), store, max_tool_calls=3)
    assert ep.stop_reason == "budget_exceeded" and ep.final is None
    assert len(ep.steps) == 4 and all(not s.valid for s in ep.steps)
    assert "no <tool_call>" in json.loads(ep.messages[3]["content"])["error"]


def test_llm_failure_stops_episode(store):
    def broken(messages):
        raise TimeoutError("api down")
    ep = run_episode(PRODUCT_TASK, broken, FakeClient(CATALOG), store)
    assert ep.stop_reason.startswith("llm_error") and ep.steps == [] and ep.final is None


# ---------------------------------------------------------------- 接管式纠错

def test_takeover_before_a_wrong_answer(store, sim):
    student = scripted([turn("search_products", {"q": "wireless mouse"}),
                        turn("finish", {"status": "recommend", "product_ids": ["P2"], "reported_total_price": 120})])
    bad = run_episode(PRODUCT_TASK, student, FakeClient(CATALOG), store)
    assert score_trajectory(PRODUCT_TASK, bad.steps, bad.final, store, sim).terminal == 0.0
    k = choose_takeover_step(bad)
    assert k == 1                                  # 没有明显错误，在提交之前接手
    fixed = continue_episode(bad, k, OraclePolicy(PRODUCT_TASK), FakeClient(CATALOG), store)
    assert fixed.takeover_step == 1 and fixed.assistant_mask == [0, 1, 1, 1]
    assert fixed.messages[:4] == bad.messages[:4]  # 小模型走的那一步和它看到的结果原样保留
    assert score_trajectory(PRODUCT_TASK, fixed.steps, fixed.final, store, sim).terminal == 1.0
    sample = to_sft_sample(fixed)
    assert sample["assistant_mask"] == [0, 1, 1, 1] and sample["takeover_step"] == 1


def test_takeover_right_after_first_error(store):
    student = scripted([turn("get_product_detail", {"product_ids": ["P1"]}),      # 还没搜就看详情：无效
                        turn("search_products", {"q": "mouse"}),
                        turn("finish", {"status": "refuse", "product_ids": []})])
    bad = run_episode(PRODUCT_TASK, student, FakeClient(CATALOG), store)
    assert choose_takeover_step(bad) == 1          # 保留那次错误，让老师看到之后纠正
    fixed = continue_episode(bad, 1, OraclePolicy(PRODUCT_TASK), FakeClient(CATALOG), store)
    assert fixed.assistant_mask[0] == 0 and fixed.stop_reason == "finished"
    assert not fixed.steps[0].valid and fixed.steps[1].valid


def test_takeover_leaves_room_for_the_teacher(store):
    calls = [turn("search_products", {"q": f"mouse {i}"}) for i in range(6)]
    student = scripted(calls + [turn("search_products", {"q": "mouse 5"})] * 3)   # 第 7 步起重复
    bad = run_episode(PRODUCT_TASK, student, FakeClient(CATALOG), store, max_tool_calls=8)
    assert bad.stop_reason == "budget_exceeded"
    k = choose_takeover_step(bad, max_tool_calls=8, min_remaining=4)
    assert k == 4                                  # 第一个错误在第 7 步，但要给老师留 4 次调用


def test_takeover_at_step_zero_is_a_plain_teacher_episode(store):
    student = scripted([turn("finish", {"status": "refuse", "product_ids": []})])
    bad = run_episode(PRODUCT_TASK, student, FakeClient(CATALOG), store)
    assert choose_takeover_step(bad) == 0
    fixed = continue_episode(bad, 0, OraclePolicy(PRODUCT_TASK), FakeClient(CATALOG), store)
    assert fixed.assistant_mask == [1, 1, 1]


def test_dialogue_prefix_keeps_assistant_mask_aligned(store):
    task = dict(PRODUCT_TASK, dialogue_prefix=[
        {"role": "user", "content": "I want a wireless mouse"},
        {"role": "assistant", "content": "Any color or budget preference?"},
    ])
    ep = run_episode(task, OraclePolicy(task), FakeClient(CATALOG), store)
    assistant_count = sum(1 for m in ep.messages if m["role"] == "assistant")
    assert assistant_count == len(ep.steps) + 1
    assert len(ep.assistant_mask) == assistant_count
    assert ep.assistant_mask == [0, 1, 1, 1]

    student = scripted([
        turn("search_products", {"q": "wireless mouse"}),
        turn("finish", {"status": "recommend", "product_ids": ["P2"], "reported_total_price": 120}),
    ])
    bad = run_episode(task, student, FakeClient(CATALOG), store)
    fixed = continue_episode(bad, 1, OraclePolicy(task), FakeClient(CATALOG), store)
    fixed_assistants = sum(1 for m in fixed.messages if m["role"] == "assistant")
    assert len(fixed.assistant_mask) == fixed_assistants
    assert fixed.assistant_mask == [0, 0, 1, 1, 1]


# ---------------------------------------------------------------- 老师走原生工具调用

from shopsearch.prompts import from_native_message, native_system_prompt, to_native_messages  # noqa: E402


def _native(content, name=None, args=None, **extra):
    msg = {"role": "assistant", "content": content, **extra}
    if name is not None:
        msg["tool_calls"] = [{"id": "x", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}}]
    return msg


def test_native_system_prompt_keeps_rules_but_not_the_text_format():
    text = native_system_prompt(9)
    assert "at most 9 tool calls" in text and "Never invent" in text
    assert "<think>" not in text and "exactly one tool" in text


def test_from_native_message_writes_qwen_format():
    text = from_native_message(_native("Search for the mouse first.", "search_products", {"q": "wireless mouse"}))
    assert text == format_assistant_turn("Search for the mouse first.", "search_products", {"q": "wireless mouse"})
    parsed = parse_turn(text)
    assert parsed.error is None and parsed.think == "Search for the mouse first."
    assert parsed.name == "search_products" and parsed.arguments == {"q": "wireless mouse"}


def test_from_native_message_edge_cases():
    # content 为空时退而用 reasoning_content；多个工具调用只留第一个
    msg = _native("", "search_products", {"q": "a"}, reasoning_content="think it over")
    msg["tool_calls"].append({"id": "y", "type": "function", "function": {"name": "finish", "arguments": "{}"}})
    parsed = parse_turn(from_native_message(msg))
    assert parsed.think == "think it over" and parsed.name == "search_products" and parsed.n_tool_calls == 1
    # 模型自己加的 <think> 标签要去掉，不能嵌套
    assert parse_turn(from_native_message(_native("<think>hm</think>", "finish", {"status": "refuse", "product_ids": []}))).think == "hm"
    # 没有工具调用：原样返回，解析器判无效
    assert parse_turn(from_native_message(_native("I cannot decide."))).error
    # 参数不是合法 JSON：判无效，不报异常
    bad = _native("x", "finish", {})
    bad["tool_calls"][0]["function"]["arguments"] = '{"status": "refuse", '
    assert parse_turn(from_native_message(bad)).error


def test_to_native_messages_layout(store):
    ep = run_episode(PRODUCT_TASK, scripted([
        turn("search_products", {"q": "wireless mouse"}, think="look"),
        "no tool call here",
        turn("get_product_detail", {"product_ids": ["P1"]}, think="check"),
        turn("finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100}, think="done"),
    ]), FakeClient(CATALOG), store)
    native = to_native_messages(ep.messages)
    assert native[0]["role"] == "system" and "<tools>" not in native[0]["content"]
    assert [m["role"] for m in native] == ["system", "user", "assistant", "tool", "assistant", "user",
                                           "assistant", "tool", "assistant"]
    first = native[2]
    assert first["content"] == "look" and first["tool_calls"][0]["function"]["name"] == "search_products"
    assert json.loads(first["tool_calls"][0]["function"]["arguments"]) == {"q": "wireless mouse"}
    assert native[3]["tool_call_id"] == first["tool_calls"][0]["id"]
    # 无效的那一轮原样发出，它的报错信息作为 user 消息
    assert native[4] == {"role": "assistant", "content": "no tool call here"} and "<tool_response>" in native[5]["content"]
    # 每个 tool 消息都能对上前一个 assistant 的调用编号，且编号不重复
    ids = [m["tool_calls"][0]["id"] for m in native if m.get("tool_calls")]
    assert len(ids) == len(set(ids)) == 3


def test_native_teacher_episode_is_stored_in_student_format(store, sim):
    """老师走原生工具调用，存下来的轨迹仍是小模型看到的文本格式，系统提示也是标准的那份。"""
    replies = iter([
        _native("Search by keywords.", "search_products", {"q": "wireless mouse"}),
        _native("Check color and shipping.", "get_product_detail", {"product_ids": ["P1"]}),
        _native("P1 fits.", "finish", {"status": "recommend", "product_ids": ["P1"], "reported_total_price": 100}),
    ])
    seen = []

    def teacher(messages):
        seen.append(to_native_messages(messages))
        return from_native_message(next(replies))

    ep = run_episode(PRODUCT_TASK, teacher, FakeClient(CATALOG), store)
    assert ep.stop_reason == "finished" and all(s.valid for s in ep.steps)
    assert ep.thinks == ["Search by keywords.", "Check color and shipping.", "P1 fits."]
    assert ep.messages[0]["content"] == system_rules(12)
    assert all(m["content"].startswith("<think>\n") and "</tool_call>" in m["content"]
               for m in ep.messages if m["role"] == "assistant")
    assert score_trajectory(PRODUCT_TASK, ep.steps, ep.final, store, sim).terminal_reason == "success"
    # 发给老师的第三次请求里，前两轮都带着工具调用和对应的返回
    assert [m["role"] for m in seen[2]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
