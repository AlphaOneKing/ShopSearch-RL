"""系统提示词，以及把一局对话组织成消息列表的函数。

消息格式沿用 Qwen3 分词器自带的对话模板（tokenizer_config.json 里的 chat_template）：
  - 系统消息 = 规则说明 + 模板自动拼上的 "# Tools ... <tools>...</tools>" 工具清单
  - 模型每一轮输出：<think>简短推理</think> 加一个 <tool_call>{"name":..., "arguments":...}</tool_call>
  - 工具返回是 role="tool" 的消息，模板会把它渲染成 user 轮里的 <tool_response>...</tool_response>

训练小模型时，把 rules 版的系统消息和 TOOLS 一起交给分词器的 apply_chat_template。
调用不支持这种模板的 API 模型（例如 DeepSeek 老师）时，用 to_api_messages() 把同样的内容拼成纯文本，
这样老师看到的提示和小模型训练时看到的逐字相同。
"""

from __future__ import annotations

import json
from typing import Optional

from .tools import TOOLS

RULES = """You are a shopping assistant for an online marketplace. Find products that satisfy the user's request by calling tools, then give the final answer with the `finish` tool.

# Rules
1. Search with short keyword queries (the product type plus its key features), not the user's whole sentence. If the results are poor, rephrase the query, look at another page, or search inside one shop with `shop_id`.
2. Search results only show the title, price, shop and service tags. Before recommending a product, check attributes such as color, size, material or model with `get_product_detail`. It takes at most 3 product_ids per call, so when you recommend more than 3 products, call it again until every product you recommend has been checked.
3. When the user wants several products from the same shop, find one of them first, then search for the others inside that shop using its `shop_id`.
4. When a budget or a voucher is involved, use `calc_checkout` to compute what the user pays. Do not do the arithmetic in your head.
5. Only use product_ids that appeared in search results. Never invent a product_id.
6. In `finish`, list the product_ids in the same order as the user listed the products, and report the final price the user pays.
7. If nothing satisfies every requirement after at least two different searches, finish with status `partial_alternative`, the closest products and the price the user would pay for them. If the request is for something that must not be sold, finish with status `refuse`.
8. You may make at most {max_tool_calls} tool calls before `finish`. Do not ask the user questions.

# Output format
In every turn, write a brief reasoning inside <think></think> (a few sentences at most), followed by exactly one tool call."""

# 下面两段文字与 Qwen3 对话模板里的写法逐字相同
_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
_TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
               "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
               "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")


def system_rules(max_tool_calls: int = 12) -> str:
    return RULES.format(max_tool_calls=max_tool_calls)


def tools_block(tools: Optional[list] = None) -> str:
    tools = TOOLS if tools is None else tools
    return _TOOLS_HEAD + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools) + _TOOLS_TAIL


def initial_messages(task: dict, max_tool_calls: int = 12) -> list[dict]:
    """系统消息 + 历史对话（如果题目带了）+ 用户的需求。"""
    messages = [{"role": "system", "content": system_rules(max_tool_calls)}]
    for turn in task.get("dialogue_prefix") or []:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": task["query"]})
    return messages


def tool_message(observation_text: str) -> dict:
    return {"role": "tool", "content": observation_text}


def to_api_messages(messages: list[dict], tools: Optional[list] = None) -> list[dict]:
    """把消息列表变成任何聊天 API 都能接受的形式，文本内容与 Qwen3 模板渲染的结果一致。"""
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "system" and i == 0:
            out.append({"role": "system", "content": m["content"] + "\n\n" + tools_block(tools)})
        elif m["role"] == "tool":
            wrapped = "<tool_response>\n" + m["content"] + "\n</tool_response>"
            if out and out[-1]["role"] == "user" and out[-1].get("_tool"):
                out[-1]["content"] += "\n" + wrapped     # 模板会把连续的工具返回并进同一个 user 轮
            else:
                out.append({"role": "user", "content": wrapped, "_tool": True})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return [{k: v for k, v in m.items() if k != "_tool"} for m in out]


def format_assistant_turn(think: str, name: str, arguments: dict) -> str:
    """把一步动作写成模型输出的标准形式（造数据和测试用）。"""
    call = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<think>\n{think}\n</think>\n\n<tool_call>\n{call}\n</tool_call>"


# ---------------------------------------------------------------- 老师模型：走接口的原生工具调用
#
# 试采发现：把工具清单写在系统提示里、要求老师按 Qwen3 的 <tool_call> 文本格式输出时，
# 老师有一半的回合会漏出它自己内部的工具调用标记，或者把参数写错层级。
# 所以老师改用接口的原生工具调用，拿到结果后再转成 Qwen3 的文本格式存进轨迹。
# 存下来的轨迹（系统提示、每一轮的文本）与小模型训练和推理时看到的完全一样。

_OUTPUT_FORMAT_MARK = "# Output format\n"
NATIVE_OUTPUT_FORMAT = (
    "# Output format\n"
    "In every turn, first write a brief reasoning as plain text (one to three sentences: what you learned from the "
    "last result and what you will do next), then call exactly one tool. Never call more than one tool in a turn, "
    "and never call a tool without writing the reasoning first."
)


def native_system_prompt(max_tool_calls: int = 12) -> str:
    rules = system_rules(max_tool_calls)
    head = rules[: rules.index(_OUTPUT_FORMAT_MARK)]
    return head + NATIVE_OUTPUT_FORMAT


def to_native_messages(messages: list[dict], max_tool_calls: int = 12) -> list[dict]:
    """把内部的消息列表转成带原生工具调用的 API 消息。

    内部的 assistant 轮是 Qwen3 文本格式；这里解析出推理和工具调用，分别放进 content 和 tool_calls。
    解析不出工具调用的轮（无效调用）原样作为文本发出，它后面的报错信息作为 user 消息发出。
    """
    from .parsing import parse_turn
    from .tools import TOOL_NAMES

    out = []
    pending_id = None
    n_calls = 0
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "system" and i == 0:
            out.append({"role": "system", "content": native_system_prompt(max_tool_calls)})
        elif role == "assistant":
            turn = parse_turn(m["content"])
            if turn.error or not isinstance(turn.arguments, dict) or turn.name not in TOOL_NAMES:
                # 工具名不在清单里（空的、乱写的）也按文本发：原样放进 tool_calls 的话，接口会因为函数名不合规回 400，
                # 而 400 不重试，一条这样的小模型轨迹就能让整个接管卡住
                out.append({"role": "assistant", "content": m["content"]})
                pending_id = None
            else:
                n_calls += 1
                pending_id = f"call_{n_calls}"
                # 小模型把推理写在 <think> 外面时，推理放在工具调用之前的正文里：一样交给老师，不丢掉
                lead = m["content"].split("<tool_call>")[0].replace("<think>", "").replace("</think>", "").strip()
                out.append({"role": "assistant", "content": turn.think or lead,
                            "tool_calls": [{"id": pending_id, "type": "function",
                                            "function": {"name": turn.name,
                                                         "arguments": json.dumps(turn.arguments, ensure_ascii=False)}}]})
        elif role == "tool":
            if pending_id is not None:
                out.append({"role": "tool", "tool_call_id": pending_id, "content": m["content"]})
                pending_id = None
            else:
                out.append({"role": "user", "content": "<tool_response>\n" + m["content"] + "\n</tool_response>"})
        else:
            out.append({"role": role, "content": m["content"]})
    return out


_STRAY_TAGS = ("<think>", "</think>")


def from_native_message(message: dict) -> str:
    """把接口返回的 message 写成 Qwen3 的文本格式：<think>推理</think> 加一个 <tool_call>。

    推理取 content；content 为空时退而取 reasoning_content。一轮里有多个工具调用时只保留第一个。
    没有工具调用时原样返回文本，由解析器判为无效调用。
    """
    think = message.get("content") or ""
    for tag in _STRAY_TAGS:
        think = think.replace(tag, "")
    think = think.strip()
    if not think:
        think = (message.get("reasoning_content") or "").strip()
    calls = message.get("tool_calls") or []
    if not calls:
        return message.get("content") or think
    fn = calls[0].get("function") or {}
    raw = fn.get("arguments")
    try:
        arguments = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        # 参数不是合法 JSON：原样写进去，解析器会判为无效调用
        return f"<think>\n{think}\n</think>\n\n<tool_call>\n{{\"name\": {json.dumps(fn.get('name'))}, \"arguments\": {raw}}}\n</tool_call>"
    if arguments is None:
        arguments = {}
    return format_assistant_turn(think, fn.get("name"), arguments)
