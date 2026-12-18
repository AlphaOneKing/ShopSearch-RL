"""把我们的轨迹转成官方 run_rollout.py 写出的格式，这样可以直接用官方的 run_evaluate.py 打分。

官方格式：JSONL，每行是一道题的全部步骤（一个列表），每一步形如
    {"prompt": [...], "completion": {"reasoning_content", "content", "message"}, "extra_info": {"step", "query", "timestamp"}}
官方评测只用到：
    第一步的 extra_info.query（必须与题目文件里的 query 完全相同）
    每一步 message.tool_call 里最后一次 recommend_product 的 product_ids（逗号分隔的字符串，不能有空格）
    最后一步是否调用了 terminate（只影响长度分，不影响成功率）

工具名的对应关系：
    search_products     → find_product
    get_product_detail  → view_product_information
    calc_checkout       → 原样保留（官方没有这个工具，评测时会被忽略）
    finish              → recommend_product + terminate（拒答时只有 terminate）
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Iterable, Optional


def generate_tool_call_id(name: str, parameters: dict, length: int = 8) -> str:
    """与官方 util/message.py 的同名函数一致。"""
    digest = hashlib.md5(f"{name}\n{parameters}".encode("utf-8")).digest()
    clean = base64.urlsafe_b64encode(digest).decode("utf-8").replace("=", "").replace("+", "").replace("/", "")
    return clean[:length]


def _call(name: str, parameters: dict) -> dict:
    return {"name": name, "parameters": parameters, "tool_call_id": generate_tool_call_id(name, parameters)}


def _official_calls(record) -> list[dict]:
    if not record.valid:
        # 环境拒绝了的调用没有真正执行。不能导出成工具调用，否则官方评测会把它当成执行过的。
        # 这一轮的推理文本仍会保留在导出的记录里。
        return []
    a = record.arguments if isinstance(record.arguments, dict) else {}
    if record.tool == "search_products":
        params = {"q": a.get("q", ""), "page": a.get("page", 1)}
        for k in ("shop_id", "price", "sort", "service"):
            if a.get(k):
                params[k] = a[k]
        return [_call("find_product", params)]
    if record.tool == "get_product_detail":
        return [_call("view_product_information", {"product_ids": _join(a.get("product_ids"))})]
    if record.tool == "finish":
        calls = []
        status = a.get("status")
        if status in ("recommend", "partial_alternative") and a.get("product_ids"):
            calls.append(_call("recommend_product", {"product_ids": _join(a.get("product_ids"))}))
        calls.append(_call("terminate", {"status": "success" if status == "recommend" else "failure"}))
        return calls
    if isinstance(record.tool, str):
        return [_call(record.tool, a)]
    return []


def _join(ids) -> str:
    if isinstance(ids, str):
        ids = ids.split(",")
    return ",".join(str(x).strip() for x in (ids or []))


def to_official_rollout(query: str, steps: Iterable, thinks: Optional[list] = None, system_prompt: str = "") -> list[dict]:
    """steps 是 ShopSession.steps；thinks 是每一步对应的推理文本（可省略）。"""
    out = []
    for i, record in enumerate(steps):
        calls = _official_calls(record)
        message = {}
        think = thinks[i] if thinks and i < len(thinks) else ""
        if think:
            message["think"] = think
        if calls:
            message["tool_call"] = calls
            message["obs"] = [{"tool_call_id": calls[0]["tool_call_id"], "results": record.observation}]
        content = ""
        if think:
            content += f"<think>{think}</think>\n"
        if calls:
            plain = [{"name": c["name"], "parameters": c["parameters"]} for c in calls]
            content += f"<tool_call>{json.dumps(plain, ensure_ascii=False)}</tool_call>"
        out.append({
            "prompt": [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
            "completion": {"reasoning_content": "", "content": content, "message": message},
            "extra_info": {"step": i + 1, "query": query, "timestamp": 0},
        })
    if not out:
        # 官方评测用第一步的 extra_info.query 当键，一步都没有时补一个空步骤，保证这道题被计入
        out.append({
            "prompt": [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
            "completion": {"reasoning_content": "", "content": "", "message": {}},
            "extra_info": {"step": 1, "query": query, "timestamp": 0},
        })
    return out


def write_official_rollouts(path: str, rollouts: Iterable[list]) -> None:
    """先写临时文件再整体替换：写到一半出错时，原来的文件不变。"""
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for rollout in rollouts:
                f.write(json.dumps(rollout, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
