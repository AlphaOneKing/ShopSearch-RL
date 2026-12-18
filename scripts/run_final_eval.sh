#!/bin/bash
# 最终评测：一份权重依次在几套题上各评一遍（温度 0、每题 1 遍，和 dev 评测的设置相同）。在服务器的项目根目录里运行，占一张显卡。
#
#     GPU=0 PORT=8000 bash scripts/run_final_eval.sh runs/e1a/epoch_3 e1a-epoch3 runs/final/e1a
#     GPU=1 PORT=8001 bash scripts/run_final_eval.sh runs/rl/groupA_seed1/checkpoints/global_step_150/actor/huggingface a1-step150 runs/final/a1_step150
#
# 评哪几套题由 SETS 决定（默认 "test official"，空格分开，按顺序做）：
#   test      我们自己的冻结测试集 data/tasks/tasks.test.clean.jsonl。每个模型只评一次，不拿它选模型。
#   official  官方仓库的 750 道测试题（单品、店铺、用券各 250 道），按这个顺序拼成 data/tasks/official_test.jsonl；
#             另外导出一份官方格式的轨迹（eval_official/official_rollouts.jsonl），可以交给官方的 run_evaluate.py 判分。
#   dev       data/tasks/tasks.dev.clean.jsonl
# 每套题的结果放在 <输出目录>/eval_<题目名>；已经评完的（目录里有 run.json）跳过，所以中断后重跑同一条命令会接着做。
# 一套题没评成不影响下一套，最后的退出码是 1。EVAL_ARGS 里的参数原样交给 eval_student.py；
# GPU、PORT、THREADS、MAX_LEN 等环境变量原样传给 scripts/run_eval.sh。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ $# -ge 3 ] || { sed -n 2,5p "$0"; exit 1; }
MODEL="$1"; NAME="$2"; OUT="${3%/}"
read -r -a SETS_LIST <<< "${SETS:-test official}"
read -r -a EXTRA <<< "${EVAL_ARGS:-}"
OFFICIAL="data/tasks/official_test.jsonl"
say() { echo "[final $(date '+%m-%d %H:%M:%S')] $*"; }

make_official() {      # 把官方三类测试题拼成一个文件。两张卡同时跑时各拼各的再改名，内容相同，不会互相写坏
  [ -f "$OFFICIAL" ] && return 0
  local src="ShoppingBench/data" tmp="$OFFICIAL.tmp.$$" kind lines
  for kind in product shop voucher; do
    [ -f "$src/synthesize_${kind}_test.jsonl" ] || { echo "找不到官方测试题 ${src}/synthesize_${kind}_test.jsonl"; return 1; }
  done
  mkdir -p "$(dirname "$OFFICIAL")"
  cat "$src/synthesize_product_test.jsonl" "$src/synthesize_shop_test.jsonl" "$src/synthesize_voucher_test.jsonl" > "$tmp"
  lines="$(wc -l < "$tmp" | tr -d ' ')"
  if [ "$lines" -ne 750 ]; then echo "官方测试题拼出来是 ${lines} 行，不是 750 行"; rm -f "$tmp"; return 1; fi
  mv "$tmp" "$OFFICIAL"
}

CHILD=""
# 被要求停下时：把停止信号转给正在跑的那次评测，等它把推理服务停干净再退出
trap 'trap "" INT TERM; if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; wait "$CHILD" 2>/dev/null || true; fi; exit 130' INT TERM

FAILED=0
for name in "${SETS_LIST[@]}"; do
  ARGS=()
  case "$name" in
    test) TASK_FILE="data/tasks/tasks.test.clean.jsonl" ;;
    dev) TASK_FILE="data/tasks/tasks.dev.clean.jsonl" ;;
    official)
      make_official || { FAILED=1; continue; }
      TASK_FILE="$OFFICIAL"; ARGS=(--official-out "$OUT/eval_official/official_rollouts.jsonl") ;;
    *) echo "不认识的题目名 ${name}（只能是 test、official、dev）"; exit 1 ;;
  esac
  DEST="$OUT/eval_$name"
  if [ -f "$DEST/run.json" ]; then say "${NAME} 的 ${name} 已经评过，跳过"; continue; fi
  say "${NAME}：开始评 ${name}（${TASK_FILE}）"
  RC=0
  TASKS="$TASK_FILE" bash scripts/run_eval.sh "$MODEL" "$NAME" "$DEST" ${ARGS[@]+"${ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} &
  CHILD=$!
  wait "$CHILD" || RC=$?
  CHILD=""
  if [ "$RC" -eq 0 ]; then say "${NAME}：${name} 评完"; else say "${NAME}：${name} 没有正常结束（退出码 ${RC}）"; FAILED=1; fi
done
say "${NAME}：全部结束$([ "$FAILED" -eq 0 ] || echo "，有没评成的")"
exit "$FAILED"
