"""连通探针：让老师模型用原生工具调用做一道题，逐轮打印接口返回的形状。

    python3 probe_teacher.py --tasks ../data/trial/tasks.train.clean.jsonl --model deepseek-chat

只调用几次接口。用来在正式采样前确认：接口接受我们发的消息格式、模型确实返回了工具调用、
每轮有没有写推理。打印的内容里没有密钥。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.llm import ChatClient  # noqa: E402
from shopsearch.prompts import from_native_message, to_native_messages  # noqa: E402
from shopsearch.rollout import run_episode  # noqa: E402
from shopsearch.tools import TOOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--kind", default="product")
    args = ap.parse_args()

    with open(args.tasks, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    task = next((t for t in tasks if t.get("kind") == args.kind), tasks[0])
    chat = ChatClient(args.model, temperature=0.7, top_p=0.9, max_tokens=768)
    client = SearchClient(args.server)

    def llm(messages):
        msg = chat.complete(to_native_messages(messages), tools=TOOLS)
        calls = msg.get("tool_calls") or []
        print(f"  第 {chat.usage['calls']} 次返回：content {len(msg.get('content') or '')} 字符，"
              f"reasoning_content {len(msg.get('reasoning_content') or '')} 字符，"
              f"工具调用 {len(calls)} 个" + (f"（{calls[0]['function']['name']}）" if calls else ""))
        return from_native_message(msg)

    print(f"题目 {task['task_id']}（{task.get('kind')}）")
    ep = run_episode(task, llm, client, HttpProductStore(client), max_tool_calls=12)
    print(f"结束原因：{ep.stop_reason}；共 {len(ep.steps)} 步，无效 {sum(1 for s in ep.steps if not s.valid)} 步，"
          f"没写推理 {sum(1 for t in ep.thinks if not t.strip())} 轮")
    if ep.steps:
        first = next(m["content"] for m in ep.messages if m["role"] == "assistant" and "<tool_call>" in m["content"])
        print("转换后的第一轮（存进轨迹的样子）：")
        print(first[:600])
    print("token 用量：", chat.usage)
    if ep.stop_reason.startswith("llm_error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
