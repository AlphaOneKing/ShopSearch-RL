"""筛选 RL 训练题（方案 v1.1 第 4.3 节）：每道候选题让小模型做 8 遍，只留下做对 1 到 6 遍的。

全对的题太简单，模型已经会了；全错的题太难，8 遍里没有一遍成功，RL 得不到任何"这样做更好"的信号。

前一步：用 eval_student.py 在 RL 候选池上每题做 8 遍：
    python3 scripts/eval_student.py --tasks data/tasks/tasks.train.clean.jsonl --task-ids data/pools/rl_candidates.ids.txt \\
        --out runs/e1b/rl_candidates --model e1b --model-path runs/e1b/epoch_N --student-url http://127.0.0.1:8000/v1 \\
        --samples 8 --temperature 1.0 \\
        --embedding-model models/Qwen3-Embedding-0.6B
这一步：
    python3 scripts/filter_rl_tasks.py --per-task runs/e1b/rl_candidates/per_task.jsonl \\
        --candidates data/pools/rl_candidates.ids.txt --out data/pools/rl_train.ids.txt

检查：
  - per_task.jsonl 必须和同目录的清单 run.json 对得上（eval_student.py 完整跑完才写清单，里面记着这个文件的 SHA-256）。
    对不上说明这个文件不是那一次完整运行写的——例如上一次评测发布到一半出了错，留下的是更早一次的结果。
  - 候选池里的每道题都必须有结果，而且每道题做的遍数都等于 --samples。缺题或遍数不够说明上一步没跑完，
    这时不输出清单（确实只想用一部分时加 --allow-partial）。
输出：题号清单（按候选池里的顺序），旁边一份同名的 .report.json 记录筛选前后的统计。
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.pipeline import (BatchMismatch, jsonl_from_bytes, load_pool_meta, read_jsonl, read_verified,  # noqa: E402
                                 task_fingerprint)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-task", required=True, help="eval_student.py 输出的 per_task.jsonl")
    ap.add_argument("--candidates", required=True, help="RL 候选池的题号清单")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8, help="每道题应该做了几遍")
    ap.add_argument("--min-success", type=int, default=1)
    ap.add_argument("--max-success", type=int, default=6)
    ap.add_argument("--target", type=int, default=1500, help="希望至少留下多少道；不够时只提醒，不报错")
    ap.add_argument("--tasks", default="", help="题目文件。候选池旁边没有分池记录 pools.json 时，用它核对每道题的内容")
    ap.add_argument("--skip-batch-check", action="store_true", help="不核对做题结果对应的题目内容是否就是现在的题（只在调试时用）")
    ap.add_argument("--allow-partial", action="store_true", help="候选池里有题没有结果时仍然输出（只在已有结果的题里筛）")
    args = ap.parse_args()

    for path in (args.per_task, args.candidates):
        if not os.path.exists(path):
            sys.exit(f"找不到文件 {path}")
    if not 0 <= args.min_success <= args.max_success <= args.samples:
        sys.exit("需要 0 ≤ --min-success ≤ --max-success ≤ --samples")
    try:
        manifest, blobs = read_verified(os.path.dirname(os.path.abspath(args.per_task)), need=[os.path.basename(args.per_task)])
    except BatchMismatch as e:
        sys.exit(str(e))
    if manifest.get("samples") != args.samples:
        sys.exit(f"那次评测每题做了 {manifest.get('samples')} 遍，和 --samples {args.samples} 不一致。")
    if manifest.get("partial") and not args.allow_partial:
        sys.exit("那次评测是加了 --limit 的试跑，只做了一部分题。完整跑一遍，或者确实只用这一部分时加 --allow-partial。")
    with open(args.candidates, encoding="utf-8") as f:
        candidates = [line.strip() for line in f if line.strip()]
    # 解析的就是验过签的那份字节，不再按路径重新读文件
    results = {r["task_id"]: r for r in jsonl_from_bytes(blobs[os.path.basename(args.per_task)], args.per_task)}
    # 做题结果是照着哪个版本的题做的：每道题的指纹要和现在的题对得上。只按题号对的话，
    # 题目改过之后，旧题的成绩会被拿来决定新题进不进 RL 池
    if not args.skip_batch_check:
        if args.tasks:
            if not os.path.exists(args.tasks):
                sys.exit(f"找不到文件 {args.tasks}")
            current = {t["task_id"]: task_fingerprint(t) for t in read_jsonl(args.tasks)}
        else:
            try:
                current = load_pool_meta(args.candidates)["task_fps"]
            except BatchMismatch as e:
                sys.exit(f"{e}\n（候选池不是分池脚本生成的时，用 --tasks 给出题目文件来核对。）")
        stale = [t for t, r in results.items() if t in current and r.get("task_fp") != current[t]]
        if stale:
            sys.exit(f"有 {len(stale)} 道题的做题结果对应的不是现在的题目内容（例如 {stale[:3]}）：题目在评测之后改过，"
                     "或者这份结果是旧版脚本写的。重新跑一遍评测。")
    extra = [t for t in results if t not in set(candidates)]
    if extra:
        sys.exit(f"做题结果里有 {len(extra)} 道题不在候选池里（例如 {extra[:3]}）：结果和候选池不是同一批。")
    wrong_n = [t for t, r in results.items() if r["n"] != args.samples]
    if wrong_n:
        sys.exit(f"有 {len(wrong_n)} 道题做的遍数不是 {args.samples}（例如 {wrong_n[0]} 做了 {results[wrong_n[0]]['n']} 遍）。"
                 "上一步没有跑完，或者 --samples 给得不对。")
    missing = [t for t in candidates if t not in results]
    if missing and not args.allow_partial:
        sys.exit(f"候选池里有 {len(missing)} 道题没有做题结果（例如 {missing[:3]}）。上一步没有跑完；确实只用一部分时加 --allow-partial。")

    kept, table = [], collections.defaultdict(collections.Counter)
    hist = collections.Counter()
    for tid in candidates:
        r = results.get(tid)
        if r is None:
            continue
        hist[r["n_success"]] += 1
        if r["n_success"] < args.min_success:
            bucket = "太难"
        elif r["n_success"] > args.max_success:
            bucket = "太简单"
        else:
            bucket = "留下"
            kept.append(tid)
        table[r["kind"]][bucket] += 1
        table[r["kind"]]["n"] += 1

    print(f"候选 {len(candidates)} 道，有结果 {len(results)} 道；留下做对 {args.min_success}–{args.max_success} 遍（共 {args.samples} 遍）的 {len(kept)} 道")
    print(f"{'题型':<14}{'候选':>6}{'留下':>6}{'太简单':>7}{'太难':>6}")
    for kind in sorted(table):
        c = table[kind]
        print(f"{kind:<14}{c['n']:>8}{c['留下']:>8}{c['太简单']:>9}{c['太难']:>8}")
    print("做对遍数的分布：" + "，".join(f"{k} 遍 {hist[k]} 道" for k in range(args.samples + 1)))
    if len(kept) < args.target:
        print(f"注意：留下的题少于目标 {args.target} 道。可以放宽范围（例如 --max-success {min(args.samples, args.max_success + 1)}），或从备用池补题。")
    if not kept:
        sys.exit("没有任何题留下，不输出清单。")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    report = {"per_task": os.path.abspath(args.per_task), "candidates": os.path.abspath(args.candidates),
              "eval_config_fp": manifest.get("config_fp"), "eval_model": manifest.get("model"),
              "eval_per_task_sha256": manifest["files"][os.path.basename(args.per_task)]["sha256"],
              "samples": args.samples, "min_success": args.min_success, "max_success": args.max_success,
              "n_candidates": len(candidates), "n_with_results": len(results), "n_missing": len(missing), "n_kept": len(kept),
              "by_kind": {k: dict(v) for k, v in sorted(table.items())}, "success_histogram": {str(k): hist[k] for k in range(args.samples + 1)}}
    for path, text in ((args.out + ".report.json", json.dumps(report, ensure_ascii=False, indent=1)),
                       (args.out, "".join(t + "\n" for t in kept))):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    print(f"清单 → {args.out}（{len(kept)} 道）")


if __name__ == "__main__":
    main()
