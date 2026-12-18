"""比较两个模型在同一批题上的成绩（方案 v1.1 第 7.4 节）：逐题配对，比只看两个总分更灵敏。

    python3 scripts/compare_runs.py runs/a_seed1/eval_dev/per_task.jsonl runs/b_seed1/eval_dev/per_task.jsonl

输入是 eval_student.py 输出的两份 per_task.jsonl，先给基准（A），再给要比的（B）。
输出 B 减 A 的成功率之差，以及对题目重抽样得到的 95% 区间。区间不包含 0，才能说两者有差别。
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.metrics import paired_compare  # noqa: E402
from shopsearch.pipeline import BatchMismatch, jsonl_from_bytes, read_verified  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--allow-different-judge", action="store_true", help="两次评测的判分版本或相似度模型不同时仍然比较")
    args = ap.parse_args()
    for path in (args.a, args.b):
        if not os.path.exists(path):
            sys.exit(f"找不到文件 {path}")
    manifests, tables = [], []
    for path in (args.a, args.b):            # 每一份都要和它旁边的清单对得上，否则不是一次完整评测的结果
        name = os.path.basename(path)
        try:
            manifest, blobs = read_verified(os.path.dirname(os.path.abspath(path)), need=[name])
        except BatchMismatch as e:
            sys.exit(str(e))
        manifests.append(manifest)
        tables.append(jsonl_from_bytes(blobs[name], path))    # 解析的就是验过签的那份字节，不再按路径重新读文件
    for field, what in (("judge_version", "判分程序的版本"), ("title_sim", "标题相似度用的模型")):
        if manifests[0].get(field) != manifests[1].get(field) and not args.allow_different_judge:
            sys.exit(f"两次评测的{what}不同（{manifests[0].get(field)} 和 {manifests[1].get(field)}），分数不能直接比。"
                     "把旧的那次用现在的设置重新汇总一遍（重跑它的评测命令，不会重新做题）；确实要比时加 --allow-different-judge。")
    a, b = tables
    kinds = collections.defaultdict(lambda: ([], []))
    for rows, side in ((a, 0), (b, 1)):
        for r in rows:
            kinds[r["kind"]][side].append(r)
    print(f"{'题型':<14}{'共同题数':>6}{'A':>9}{'B':>9}{'B−A':>9}{'95% 区间':>20}{'B 更好':>8}{'A 更好':>8}")
    for name, (ra, rb) in [(k, v) for k, v in sorted(kinds.items())] + [("合计", (a, b))]:
        r = paired_compare(ra, rb, n_boot=args.boot)
        if not r["n_common"]:
            continue
        lo, hi = r["ci95"]
        mark = "" if lo <= 0 <= hi else "  *"
        print(f"{name:<14}{r['n_common']:>10}{r['mean_a']:>9.1%}{r['mean_b']:>9.1%}{r['diff']:>+9.1%}"
              f"{f'[{lo:+.1%}, {hi:+.1%}]':>22}{r['b_better']:>9}{r['a_better']:>10}{mark}")
    total = paired_compare(a, b, n_boot=args.boot)
    if total.get("changed"):
        print(f"有 {total['changed']} 道题两边题号相同、题目内容不同（题目文件在两次评测之间改过），没有参与比较")
    if not total.get("n_common"):
        sys.exit("两次评测没有任何一道相同的题，无法比较。")
    if total.get("only_in_a") or total.get("only_in_b"):
        print(f"只在 A 里的题 {total['only_in_a']} 道，只在 B 里的题 {total['only_in_b']} 道，没有参与比较")
    print("带 * 的行：95% 区间不包含 0。")


if __name__ == "__main__":
    main()
