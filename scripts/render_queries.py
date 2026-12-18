"""造题第二步：让大模型把蓝图里的条件改写成口语需求，得到完整的题目。

需要大模型的密钥（从环境变量读，见 shopsearch/llm.py）：
    export LLM_BASE_URL=https://api.deepseek.com
    export LLM_API_KEY=你的密钥
    python3 render_queries.py --blueprints ../data/blueprints/blueprints.train.jsonl \
        --out ../data/tasks/tasks.train.jsonl --model deepseek-chat --threads 8

两种文件分开：
    <out>.work.jsonl   工作记录。每做完一道题追加一行，中断后靠它续跑。下游不读这个文件。
    <out>              成品。只有这一批蓝图全部有了着落（改写成功，或明确放弃）才生成，一次性整体替换。
    <out>.dropped      明确放弃的题（模型连续几次都没按格式输出）和原因。
只要还有题没着落（接口报错、被中断），就不动成品文件，脚本以退出码 2 结束，重跑同一条命令即可。
放弃的题超过 --max-dropped-share（默认 2%）时不生成成品，以退出码 1 结束：这说明提示词或模型有系统性的问题。

续跑：每条工作记录带一个指纹（蓝图内容 + 提示词版本 + 模型 + 温度 + 种子）。指纹对得上的直接复用；
蓝图或提示词变了的题重新改写，不会把旧题当成新题用。按 Ctrl-C 后只有正在进行的几个请求会跑完。

--limit N 是试跑：只处理 N 道，把目前做完的题作为成品发布（不要求整批完成）。
--fake 不调用大模型，直接把条件清单拼成题干，只用于空跑后面的流程。
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch import taskgen  # noqa: E402
from shopsearch.pipeline import (EXIT_PENDING, FailFast, atomic_write_jsonl, bounded_map,  # noqa: E402
                                 fingerprint, read_jsonl)


def fake_render(bp):
    def plain(lines):
        # 需求清单每条开头带编号（"1. The `title` is ..."）。真实改写不会把这些编号写进题干，替身也去掉
        return " ".join(re.sub(r"^\s*\d+\.\s*", "", line) for line in lines)

    reqs = bp["requirements"]
    if bp["task_type"] == "refuse":
        text = f"I want to buy {bp['refuse_category']}."
    elif reqs and isinstance(reqs[0], list):
        text = " ".join((f"({i + 1}) " if len(reqs) > 1 else "") + plain(r) for i, r in enumerate(reqs))
    else:
        text = plain(reqs)
    return taskgen.parse_rendered(json.dumps({"query": text}), bp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprints", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--format-attempts", type=int, default=4, help="同一道题模型没按格式输出时，最多试几次，之后放弃这道题")
    ap.add_argument("--max-dropped-share", type=float, default=0.02, help="放弃的题超过这个比例就不生成成品")
    ap.add_argument("--accept-legacy", action="store_true",
                    help="把旧格式输出文件里没有指纹的题当作有效（只在确认蓝图和提示词都没变过时使用）")
    args = ap.parse_args()

    if not os.path.exists(args.blueprints):
        sys.exit(f"找不到蓝图文件 {args.blueprints}")
    blueprints = read_jsonl(args.blueprints)
    by_id = {bp["task_id"]: bp for bp in blueprints}
    if not blueprints or len(by_id) != len(blueprints):
        sys.exit("蓝图文件是空的，或者有重复的 task_id")
    config = ("fake",) if args.fake else (taskgen.RENDER_PROMPT_VERSION, args.model, args.temperature, args.seed)

    def render_fp(bp):
        return fingerprint(bp, config)

    work_path = args.out + ".work.jsonl"
    done, dropped = {}, {}            # task_id → 改写好的题 / 放弃的原因（只收指纹对得上的记录）
    n_stale = 0
    for row in read_jsonl(work_path):
        bp = by_id.get(row.get("task_id"))
        if bp is None or row.get("render_fp") != render_fp(bp):
            n_stale += 1
        elif row.get("status") == "ok":
            done[row["task_id"]] = row["task"]
        elif row.get("status") == "dropped":
            dropped[row["task_id"]] = row.get("reason", "")
    if not os.path.exists(work_path):
        # 第一次用新格式：把已有成品里指纹对得上的题接过来，免得重复花钱
        for row in read_jsonl(args.out):
            bp = by_id.get(row.get("task_id"))
            fp = row.get("render_fp")
            if bp is not None and (fp == render_fp(bp) or (fp is None and args.accept_legacy)):
                done[row["task_id"]] = dict(row, render_fp=render_fp(bp))
            else:
                n_stale += 1
        if done:
            atomic_write_jsonl(work_path, ({"task_id": tid, "render_fp": t["render_fp"], "status": "ok", "task": t}
                                           for tid, t in done.items()))
    if n_stale:
        print(f"有 {n_stale} 条旧记录与现在的蓝图 / 提示词 / 模型对不上，不复用，对应的题会重新改写")

    todo = [bp for bp in blueprints if bp["task_id"] not in done and bp["task_id"] not in dropped]
    if args.limit:
        # 蓝图文件是按题型排的；限量试跑时各题型轮流取，保证每种题都有
        groups = {}
        for bp in todo:
            groups.setdefault(bp.get("kind"), []).append(bp)
        todo = [g[i] for i in range(max(map(len, groups.values()), default=0)) for g in groups.values() if i < len(g)]
        todo = todo[: args.limit]
    print(f"{len(blueprints)} 条蓝图，已完成 {len(done)}，已放弃 {len(dropped)}，本次处理 {len(todo)}")

    chat = None
    if not args.fake:
        from shopsearch.llm import ChatClient
        chat = ChatClient(args.model, temperature=args.temperature, max_tokens=1024)

    def work(bp):
        if args.fake:
            return fake_render(bp)
        rng = random.Random(f"{args.seed}:{bp['task_id']}")
        return taskgen.render_task(bp, lambda prompt: chat([{"role": "user", "content": prompt}]), rng,
                                   with_dialogue=bool(bp.get("with_dialogue")), attempts=args.format_attempts)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_ok = n_dropped = 0
    errors = []
    guard = FailFast()
    interrupted = False
    with open(work_path, "a", encoding="utf-8") as fwork:
        try:
            for bp, task, err in bounded_map(work, todo, args.threads):
                guard.record(err is None)
                tid = bp["task_id"]
                if err is not None:        # 接口报错：不记入工作记录，下次运行重试
                    errors.append(repr(err)[:200])
                    if guard.should_stop:
                        print(f"前 {guard.failed} 个请求全部失败，停止。多半是密钥、接口地址或模型名不对。")
                        break
                    continue
                if task is None:           # 模型连续几次都没按格式输出：明确放弃，记下来
                    row = {"task_id": tid, "render_fp": render_fp(bp), "status": "dropped",
                           "reason": f"模型连续 {args.format_attempts} 次没有按格式输出"}
                    dropped[tid] = row["reason"]
                    n_dropped += 1
                else:
                    task["render_fp"] = render_fp(bp)
                    row = {"task_id": tid, "render_fp": task["render_fp"], "status": "ok", "task": task}
                    done[tid] = task
                    n_ok += 1
                fwork.write(json.dumps(row, ensure_ascii=False) + "\n")
                fwork.flush()
        except KeyboardInterrupt:
            interrupted = True
            print("\n已中断：不再发新请求，已完成的题都已记入工作记录。")
    print(f"本次改写成功 {n_ok} 道，放弃 {n_dropped} 道，接口报错 {len(errors)} 道")
    if chat:
        print("token 用量：", chat.usage)
    if errors:
        print(f"接口报错的第一条：{errors[0]}")

    unresolved = [bp["task_id"] for bp in blueprints if bp["task_id"] not in done and bp["task_id"] not in dropped]
    if errors or interrupted or (unresolved and not args.limit):
        print(f"还有 {len(unresolved)} 道题没有着落，成品文件 {os.path.basename(args.out)} 保持不变。"
              "重跑同一条命令会接着做，已完成的不会重复花钱。")
        sys.exit(EXIT_PENDING)
    settled = len(done) + len(dropped)
    if dropped and len(dropped) / settled > args.max_dropped_share:
        print(f"放弃的题有 {len(dropped)} 道，占 {len(dropped) / settled:.1%}，超过 {args.max_dropped_share:.0%} 的上限。"
              "这说明提示词或模型有系统性的问题，不生成成品。")
        sys.exit(1)
    n = atomic_write_jsonl(args.out, (done[bp["task_id"]] for bp in blueprints if bp["task_id"] in done))
    atomic_write_jsonl(args.out + ".dropped", ({"task_id": tid, "reason": why} for tid, why in dropped.items()))
    scope = "试跑，只含目前做完的题" if unresolved else "这一批蓝图全部有了着落"
    print(f"成品 {n} 道题 → {args.out}（{scope}；放弃 {len(dropped)} 道，见 {os.path.basename(args.out)}.dropped）")


if __name__ == "__main__":
    main()
