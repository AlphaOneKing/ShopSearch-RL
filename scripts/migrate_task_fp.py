"""一次性的升级：把已有文件里的题目指纹从旧算法换成新算法，并核对已经换过的。不调用模型，不改动任何题目和轨迹的内容。

背景：题目指纹用来确认"这条旧记录对应的题目，和现在题目文件里的是同一道"。旧算法只看
query / dialogue_prefix / reward / voucher / expected_status 五项，漏了 task_type 和 step_budget——这两项也影响判分。
新算法把它们加了进去，于是所有题目的指纹都变了；不升级的话，已有的分池清单、老师的做题记录、训练样本会全部被当成"过期"。

怎么确定一条旧记录该写哪个指纹：
  - 做题记录（episodes.jsonl）每一行里存着当时那道题的完整内容（episode.task）。指纹直接用它重新算：
    这才是"这条轨迹是照着哪道题做的"。算出来和现在题目文件里那道题的新指纹一样，这条记录就仍然有效；不一样就是过期。
    不能只因为"旧指纹对得上"就给它盖上现在的指纹——旧指纹本来就看不见 task_type 和 step_budget 有没有变过。
  - 训练样本（sft.jsonl）每一行没有存题目。它是从同目录的 episodes.jsonl 生成的，所以到那里去找同一道题、
    对话内容也相同的记录，用那条记录的指纹。找不到来源的样本不改，单独报告。
  - 分池清单（pools.json）只有指纹，没有题目内容，无从独立核对；它只在"每道题的旧指纹都对得上"时整体升级。
    它的作用是把题分到各个池子里，不涉及判分，所以这一条的风险只是"分池之后有人改了某道题的题型或步数预算"，
    这种情况下游的做题记录核对会发现。

    python3 scripts/migrate_task_fp.py                 只检查，报告每个文件的情况（默认）
    python3 scripts/migrate_task_fp.py --write         真的改。每个文件都是先写临时文件再整体替换

默认处理 data/pools/pools.json 和 data/ 下所有带 task_fp 的 episodes.jsonl、sft.jsonl；也可以用 --files 指定。
可以重复运行：已经升级过、内容也对得上的文件再跑一遍什么都不会改。发现"已经盖了新指纹、但内嵌的题目对不上"的记录
（早先版本的这个脚本可能造成）时退出码为 1，加 --write 会把它们改回正确的指纹（于是它们如实地成为过期记录）。
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.pipeline import (fingerprint, iter_jsonl, read_jsonl, task_fingerprint,  # noqa: E402
                                 task_fingerprint_v1)


def rewrite(path: str, rows, write: bool) -> None:
    """rows 是一个生成器，逐行产出改好的记录。write=False 时只把它跑完（为了统计），不落盘。"""
    if not write:
        for _ in rows:
            pass
        return
    tmp = path + ".migrate.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=["data/tasks/tasks.train.clean.jsonl", "data/tasks/tasks.dev.clean.jsonl",
                                                   "data/tasks/tasks.test.clean.jsonl"])
    ap.add_argument("--pools", default="data/pools/pools.json")
    ap.add_argument("--files", nargs="*", default=None, help="要处理的 JSONL 文件；不给就找 data/*/episodes.jsonl 和 data/*/sft.jsonl")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    by_id = {}
    for path in args.tasks:
        if os.path.exists(path):
            for t in read_jsonl(path):
                by_id[t["task_id"]] = t
    if not by_id:
        sys.exit("没有读到任何题目")
    old_fp = {tid: task_fingerprint_v1(t) for tid, t in by_id.items()}
    new_fp = {tid: task_fingerprint(t) for tid, t in by_id.items()}
    print(f"题目 {len(by_id)} 道")
    problems = 0

    # ---------------- 分池清单
    if args.pools and os.path.exists(args.pools):
        with open(args.pools, encoding="utf-8") as f:
            meta = json.load(f)
        fps = meta.get("task_fps") or {}
        state = {"old": 0, "new": 0, "bad": []}
        for tid, fp in fps.items():
            if tid in by_id and fp == new_fp[tid]:
                state["new"] += 1
            elif tid in by_id and fp == old_fp[tid]:
                state["old"] += 1
            else:
                state["bad"].append(tid)
        print(f"{args.pools}: 旧指纹 {state['old']}，已是新指纹 {state['new']}，对不上 {len(state['bad'])}")
        if state["bad"]:
            sys.exit(f"  有题目和分池时的内容对不上（例如 {state['bad'][:3]}）：题目文件在分池之后改过。没有修改任何文件。")
        if state["old"]:
            # 整批输入的指纹也是由每道题的指纹算出来的，一起换。先确认旧的对得上
            ids = sorted(fps)
            # 分池脚本算整批指纹时，题型配比是"（题型, 比例）的列表"，存进 pools.json 时转成了字典。两种形式都试，用对得上的那种
            forms = [meta["mix"], [[k, v] for k, v in meta["mix"].items()]]
            match = [m for m in forms if fingerprint(sorted((tid, old_fp[tid]) for tid in ids), meta["sizes"], meta["seed"], m)
                     == meta.get("input_fp")]
            if state["new"] == 0 and not match:
                sys.exit("  pools.json 里的整批指纹按旧算法算不出来，这份清单不是现在这个脚本的旧版本写的。没有修改任何文件。")
            meta["task_fps"] = {tid: new_fp[tid] for tid in fps}
            meta["input_fp"] = fingerprint(sorted((tid, new_fp[tid]) for tid in ids), meta["sizes"], meta["seed"], (match or forms[1:])[0])
            if args.write:
                with open(args.pools + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(args.pools + ".tmp", args.pools)
                print("  已更新")
            else:
                print("  需要更新（加 --write 才会改）")

    # ---------------- 做题记录和训练样本
    files = args.files
    if files is None:
        files = sorted(glob.glob("data/*/episodes.jsonl") + glob.glob("data/*/sft.jsonl"))
    # 先处理做题记录，再处理训练样本：样本的指纹要从同目录的做题记录里找来源
    files = sorted(files, key=lambda p: (os.path.basename(p) != "episodes.jsonl", p))
    todo_any = False
    for path in files:
        counts = {"ok": 0, "upgrade": 0, "stale": 0, "restamped": 0, "unknown": 0, "none": 0}
        sources = None
        if os.path.basename(path) != "episodes.jsonl":
            # 训练样本的来源：同目录做题记录里，同一道题、对话内容相同的那一行（题目内容用它内嵌的那一份）
            sibling = os.path.join(os.path.dirname(path), "episodes.jsonl")
            sources = {}
            for row in iter_jsonl(sibling):
                ep = row.get("episode") or {}
                if isinstance(ep.get("task"), dict) and "messages" in ep:
                    sources[(row.get("task_id"), fingerprint(ep["messages"]))] = task_fingerprint(ep["task"])

        def rows():
            for row in iter_jsonl(path):
                tid, stored = row.get("task_id"), row.get("task_fp")
                task = (row.get("episode") or {}).get("task")
                if stored is None:
                    counts["none"] += 1
                    yield row
                    continue
                if isinstance(task, dict):                           # 做题记录：以内嵌的题目为准
                    # 存着的指纹应当是这三种之一：内嵌题目的新指纹、旧指纹，或者（被早先的脚本盖错时）现在这道题的新指纹。
                    # 都不是的话这条记录另有问题，不动它
                    known = (task_fingerprint(task), task_fingerprint_v1(task), new_fp.get(tid))
                    true_fp = task_fingerprint(task) if stored in known else None
                elif sources is not None and "messages" in row:      # 训练样本：到做题记录里找来源
                    true_fp = sources.get((tid, fingerprint(row["messages"])))
                else:
                    true_fp = None
                if true_fp is None:
                    counts["unknown"] += 1                           # 追溯不到来源：不动它
                elif stored == true_fp:
                    counts["ok" if true_fp == new_fp.get(tid) else "stale"] += 1
                elif stored == new_fp.get(tid):
                    counts["restamped"] += 1                         # 盖着现在的指纹，实际却是照着另一个版本的题做的
                    row["task_fp"] = true_fp
                else:
                    counts["upgrade" if true_fp == new_fp.get(tid) else "stale"] += 1
                    row["task_fp"] = true_fp
                yield row

        rewrite(path, rows(), write=False)               # 先空跑一遍统计
        will_change = counts["upgrade"] or counts["restamped"]
        if args.write and will_change:
            for k in counts:
                counts[k] = 0
            rewrite(path, rows(), write=True)
        todo_any |= bool(will_change) and not args.write
        problems += counts["restamped"] if not args.write else 0
        problems += counts["unknown"]
        note = ("已更新" if args.write and will_change else ("需要更新" if will_change else "不用改"))
        print(f"{path}: 有效 {counts['ok']}，待升级 {counts['upgrade']}，本来就过期 {counts['stale']}，"
              f"盖错了指纹 {counts['restamped']}，追溯不到来源 {counts['unknown']}，没有指纹 {counts['none']} → {note}")
    if not args.write and todo_any:
        print("\n以上只是检查。确认无误后加 --write。")
    if problems:
        print(f"\n有 {problems} 条记录需要注意（盖错了指纹，或追溯不到来源），见上。")
        sys.exit(1)


if __name__ == "__main__":
    main()
