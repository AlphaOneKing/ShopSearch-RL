"""把模型输出的一轮文本解析成一次工具调用。

约定的格式（Qwen3 的原生工具调用格式）：

    <think>简短的推理</think>
    <tool_call>
    {"name": "search_products", "arguments": {"q": "...", "page": 1}}
    </tool_call>

每一轮只执行第一个 <tool_call>。解析不出来时返回 error，由调用方当作一次无效调用处理。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class ParsedTurn:
    think: str = ""
    name: Optional[str] = None
    arguments: object = None
    error: Optional[str] = None
    n_tool_calls: int = 0


def parse_turn(text: str) -> ParsedTurn:
    turn = ParsedTurn()
    m = _THINK.search(text)
    if m:
        turn.think = m.group(1).strip()
    calls = _TOOL_CALL.findall(text)
    turn.n_tool_calls = len(calls)
    if not calls:
        turn.error = "no <tool_call>...</tool_call> block found"
        return turn
    try:
        obj = json.loads(calls[0].strip())
    except json.JSONDecodeError as e:
        turn.error = f"tool call is not valid JSON: {e.msg}"
        return turn
    except (ValueError, RecursionError) as e:
        # json.loads 不只会抛 JSONDecodeError：嵌套上千层的括号会抛 RecursionError，几千位的整数会抛 ValueError。
        # 模型陷入重复输出时两种都写得出来。它们都是"模型写的不是一个能用的工具调用"，不能变成没人接的异常
        # （评测会因此中断；RL 里会被记成基础设施故障，而默认对基础设施故障零容忍）。
        turn.error = f"tool call is not valid JSON: {type(e).__name__}"
        return turn
    if isinstance(obj, list) and len(obj) >= 1:
        obj = obj[0]
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        turn.error = 'tool call must be an object with a "name" and "arguments"'
        return turn
    turn.name = obj["name"]
    turn.arguments = obj.get("arguments", obj.get("parameters", {}))
    return turn
