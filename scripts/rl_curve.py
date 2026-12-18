"""从 RL 训练日志（rl/run_rl.sh 写的 train.out）里取出每一步的指标，存成一张表，并打印摘要。

    python3 scripts/rl_curve.py runs/rl/groupA_seed1/train.out [--out runs/rl/groupA_seed1/curve.jsonl]

框架每一步打印一行 "step:N - 名字:数值 - 名字:数值 - ..."。这里只做解析，不改任何东西。
摘要里的列：
  得分        这一步采样的轨迹的平均总分（critic/score/mean）。注意它是训练题上、带采样温度的分数，不是 dev 成绩。
  轮数        平均每条轨迹几轮
  概率差      采样时 vLLM 给的概率和 actor 重算的概率之差的均值（training/rollout_probs_diff_mean）。正常约 0.003；
              明显变大说明采样用的模型和训练用的模型不一致。
  裁剪        PPO 裁剪比例（actor/pg_clipfrac）
  解释方差    只有 B 组有：critic 的估分能解释多少实际回报的波动（critic/vf_explained_var），越接近 1 越好，小于 0 说明还不如猜平均值
  用时        这一步的总秒数
"""

import argparse
import json
import math
import os
import re
import sys

STEP = re.compile(r"step:(\d+) - (.*)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NUMPY = re.compile(r"^np\.(?:float|int|uint)\d*\((.*)\)$")     # NumPy 2.x 把数值打印成 np.float64(0.0006)
COLUMNS = [("得分", "critic/score/mean"), ("轮数", "num_turns/mean"), ("概率差", "training/rollout_probs_diff_mean"),
           ("裁剪", "actor/pg_clipfrac"), ("梯度", "actor/grad_norm"), ("解释方差", "critic/vf_explained_var"),
           ("估分损失", "critic/vf_loss"), ("用时", "timing_s/step")]


def parse(lines) -> list[dict]:
    """每一步一行。同一步出现多次（日志被重复打印）时取最后一次。"""
    steps = {}
    for line in lines:
        m = STEP.search(ANSI.sub("", line))
        if not m:
            continue
        row = {"step": int(m.group(1))}
        for part in m.group(2).split(" - "):
            key, sep, value = part.strip().rpartition(":")
            if not sep or not key:
                continue
            value = value.strip()
            wrapped = NUMPY.match(value)
            if wrapped:
                value = wrapped.group(1)
            try:
                row[key] = float(value)
            except ValueError:
                row[key] = value
        if len(row) > 3:                     # "step:479" 这种只有步数的片段不算
            steps[row["step"]] = row
    return [steps[k] for k in sorted(steps)]


def finite(v) -> bool:
    """是一个能参与统计的数（nan、inf 和没解析出来的文字都不算）。"""
    return isinstance(v, float) and math.isfinite(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log")
    ap.add_argument("--out", default="", help="把每一步的全部指标存成 JSONL")
    ap.add_argument("--every", type=int, default=10, help="摘要里每隔多少步打印一行（最后一步总会打印）")
    args = ap.parse_args()
    if args.every <= 0:
        sys.exit("--every 要是正整数")
    with open(args.log, encoding="utf-8", errors="replace") as f:
        rows = parse(f)
    if not rows:
        sys.exit(f"{args.log} 里没有找到任何一步的指标")
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(args.out + ".tmp", args.out)
    cols = [(name, key) for name, key in COLUMNS if any(finite(r.get(key)) for r in rows)]
    print(f"{'步':>5}" + "".join(f"{name:>12}" for name, _ in cols))
    for i, row in enumerate(rows):
        if row["step"] % args.every and i not in (0, len(rows) - 1):
            continue
        cells = []
        for _, key in cols:
            v = row.get(key)
            cells.append(f"{v:>12.4f}" if finite(v) else f"{'—':>12}")
        print(f"{row['step']:>5}" + "".join(cells))
    scores = [r["critic/score/mean"] for r in rows if finite(r.get("critic/score/mean"))]
    if len(scores) >= 10:
        k = max(1, len(scores) // 5)
        print(f"得分：前 {k} 步平均 {sum(scores[:k]) / k:.3f}，后 {k} 步平均 {sum(scores[-k:]) / k:.3f}（训练题上的采样得分，仅供看趋势）")
    timed = [r["timing_s/step"] for r in rows if finite(r.get("timing_s/step"))]
    missing = len(rows) - len(timed)
    print(f"共 {len(rows)} 步，累计 {sum(timed) / 3600:.1f} 小时" + (f"（有 {missing} 步没有记录用时，没算进去）" if missing else "") + (f"；每步的全部指标 → {args.out}" if args.out else ""))


if __name__ == "__main__":
    main()
