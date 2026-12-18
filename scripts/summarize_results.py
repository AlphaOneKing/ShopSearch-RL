"""把多次评测的结果汇总成一张表（Markdown），用来写报告。只读，不改任何东西。

    python3 scripts/summarize_results.py runs/base/eval_dev_768 runs/e1a/eval_dev_epoch3 runs/rl/groupA_seed1/eval_dev_step150 \\
        [--baseline runs/e1a/eval_dev_epoch3] [--names 原始模型,E1a,A组]

每个参数是 eval_student.py 的一个输出目录。每个目录都先核对清单（run.json）和文件对得上才读。
给了 --baseline 时，另外列出每一行相对它的逐题配对差和 95% 区间（对题目重抽样），区间不含 0 的打 *。
几次评测的题目范围、判分版本、相似度模型、采样参数（温度、top_p、top_k、单轮输出上限）不一样时会提示：那样的数字不能放在一张表里直接比。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.metrics import paired_compare  # noqa: E402
from shopsearch.pipeline import BatchMismatch, jsonl_from_bytes, read_verified  # noqa: E402

KINDS = ["simple", "product", "shop", "voucher", "no_solution", "refuse"]


def load(path: str) -> dict:
    manifest, blobs = read_verified(path, need=["metrics.json", "per_task.jsonl"])
    return {"dir": path, "manifest": manifest, "metrics": json.loads(blobs["metrics.json"].decode("utf-8")),
            "per_task": jsonl_from_bytes(blobs["per_task.jsonl"], os.path.join(path, "per_task.jsonl"))}


def pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--baseline", default="", help="逐题配对比较的基准（也是一个评测输出目录）")
    ap.add_argument("--names", default="", help="每一行显示的名字，逗号分开，个数要和目录一样多；不给就用目录名")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    names = [n.strip() for n in args.names.split(",")] if args.names else [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    if len(names) != len(args.dirs):
        sys.exit("--names 的个数和目录的个数不一样")
    try:
        runs = [load(d) for d in args.dirs]
        base = load(args.baseline) if args.baseline else None
    except BatchMismatch as e:
        sys.exit(str(e))

    head = ["模型", "题数", "成功率", "±", "有证据", "调用", "无效步", "没提交"] + KINDS + (["相对基准", "95% 区间"] if base else [])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, run in zip(names, runs):
        o, by = run["metrics"]["overall"], run["metrics"]["by_kind"]
        ci = "" if o.get("success_ci95") is None else f"{o['success_ci95'] * 100:.1f}"
        row = [name, str(o["n_tasks"]), pct(o["success"]), ci, pct(o["grounded_success"]), f"{o['avg_tool_calls']:.2f}",
               pct(o["invalid_step_rate"]), pct(o["no_finish_rate"])] + [pct(by[k]["success"]) if k in by else "—" for k in KINDS]
        if base:
            r = paired_compare(base["per_task"], run["per_task"], n_boot=args.boot)
            if r.get("n_common"):
                lo, hi = r["ci95"]
                row += [f"{r['diff'] * 100:+.1f}%" + ("" if lo <= 0 <= hi else " *"), f"[{lo * 100:+.1f}%, {hi * 100:+.1f}%]（{r['n_common']} 题）"]
            else:
                row += ["—", "没有共同的题"]
        print("| " + " | ".join(row) + " |")

    # 能不能放在一起比（基准也算在内）
    notes = []
    everything = runs + ([base] if base else [])
    for field, what in (("tasks_fp", "题目范围"), ("judge_version", "判分程序的版本"), ("title_sim", "标题相似度用的模型"),
                        ("samples", "每题做几遍"), ("temperature", "温度"), ("index_id", "搜索索引"),
                        ("max_tokens", "单轮输出上限"), ("top_p", "top_p"), ("top_k", "top_k")):
        # policy（做题的是谁）不在这里查：它和模型一样，是被比较的对象本身，不是口径
        values = {json.dumps(r["manifest"].get(field), ensure_ascii=False) for r in everything}
        if len(values) > 1:
            notes.append(f"{what}不全相同（{'、'.join(sorted(values))[:160]}）")
    if any(r["manifest"].get("partial") for r in everything):
        notes.append("其中有加了 --limit 的试跑结果")
    if notes:
        print("\n注意：" + "；".join(notes) + "。这样的数字不能直接比。")
    if base:
        print("\n带 * 的：95% 区间不包含 0。")


if __name__ == "__main__":
    main()
