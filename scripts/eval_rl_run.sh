#!/bin/bash
# 评测一次 RL 训练存下的全部权重（dev 题），再和基准逐题比较。在服务器的项目根目录里运行，两张卡都要空着。
#
#     bash scripts/eval_rl_run.sh runs/rl/groupA_seed1 a1 [基准的评测目录，默认 runs/e1a/eval_dev_epoch3]
#
# 第二个参数是模型名的前缀（例如 a1 → a1-step50、a1-step100……）。每份权重的结果放在 <训练目录>/eval_dev_step<N>。
# 两张卡各评一份，评完一份接着评下一份；已经评完的（目录里有 run.json）跳过，所以中断后重跑会接着做。
# 交给 eval_student.py 的其他参数用环境变量 EVAL_ARGS 给，例如 EVAL_ARGS="--samples 3 --temperature 0.7"（这时输出目录要另取：OUT_TAG=pass3）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ $# -ge 2 ] || { sed -n 2,7p "$0"; exit 1; }
RUN="$1"; PREFIX="$2"; BASE="${3:-runs/e1a/eval_dev_epoch3}"
OUT_TAG="${OUT_TAG:-dev}"
RL_ENV="${RL_ENV:-/root/envs/rl}"
read -r -a EXTRA <<< "${EVAL_ARGS:-}"
ckpt_ready() {      # ckpt_ready <…/actor/huggingface>：这个目录里的权重是不是完整、可以评测的
  local d="$1" a
  a="$(dirname "$d")"
  [ -f "$d/config.json" ] && compgen -G "$d/*.safetensors" > /dev/null || return 1
  [ -f "$d/MERGED_OK" ] && return 0            # merge_fsdp_ckpt.sh 发布完才写这个标记
  # 没有标记：只有"框架直接存成 HuggingFace 目录"的权重算数——旁边不能有分片，也不能有发布到一半的暂存目录
  [ ! -d "$a/.hf_staging" ] && ! compgen -G "$a/model_world_size_*_rank_*.pt" > /dev/null
}
CKPTS=()
for d in "$RUN"/checkpoints/global_step_*/actor/huggingface; do
  ckpt_ready "$d" && CKPTS+=("$d")
done
[ "${#CKPTS[@]}" -gt 0 ] || { echo "${RUN}/checkpoints 里没有找到存好的权重（global_step_*/actor/huggingface）"; exit 1; }
step_of() { echo "$1" | sed -E 's#.*/global_step_([0-9]+)/.*#\1#'; }
# 按步数从小到大排
IFS=$'\n' CKPTS=($(for d in "${CKPTS[@]}"; do echo "$(step_of "$d") $d"; done | sort -n | cut -d' ' -f2-)); unset IFS
echo "要评测 ${#CKPTS[@]} 份权重：$(for d in "${CKPTS[@]}"; do printf 'step%s ' "$(step_of "$d")"; done)"
mkdir -p data/logs

worker() {      # worker <显卡号> <端口>：从自己那一半里一份一份评
  local gpu="$1" port="$2" i d step out log rc
  CHILD=""
  # 被要求停下时：把停止信号转给正在跑的那次评测，并等它把推理服务停干净（run_eval.sh 收尾要几十秒）再退出。
  # 不这样做的话，这个子进程一退出，评测就成了没人管的孤儿，推理服务会一直占着显卡。
  trap 'trap "" INT TERM; if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; wait "$CHILD" 2>/dev/null || true; fi; exit 130' INT TERM
  for i in "${!CKPTS[@]}"; do
    [ $((i % 2)) -eq "$gpu" ] || continue
    d="${CKPTS[$i]}"; step="$(step_of "$d")"; out="$RUN/eval_${OUT_TAG}_step${step}"
    if [ -f "$out/run.json" ]; then echo "step${step}：已经评过，跳过"; continue; fi
    echo "step${step}：第 ${gpu} 张卡开始评测"
    log="data/logs/eval_${PREFIX}_${OUT_TAG}_step${step}.log"
    GPU="$gpu" PORT="$port" bash scripts/run_eval.sh "$d" "${PREFIX}-step${step}" "$out" ${EXTRA[@]+"${EXTRA[@]}"} > "$log" 2>&1 &
    CHILD=$!
    rc=0; wait "$CHILD" || rc=$?
    CHILD=""
    [ "$rc" -eq 0 ] || echo "step${step}：评测没有正常结束（退出码 ${rc}），看 ${log}"
  done
}
P0=""; P1=""
stop_workers() {      # 停止信号只转给两个 worker，由它们各自停掉自己的评测；等它们都收尾完再退出
  set +e
  trap '' INT TERM
  [ -n "$P0" ] && kill -TERM "$P0" 2>/dev/null
  [ -n "$P1" ] && kill -TERM "$P1" 2>/dev/null
  wait
  echo "已中断，两张卡上的评测都已停下。"
  exit 130
}
trap stop_workers INT TERM
worker 0 8000 &
P0=$!
worker 1 8001 &
P1=$!
wait "$P0" || true
wait "$P1" || true

hold_for_pull() {      # 结果取走之前先别把控制权还给调用方（接力脚本接下来会关机）
  # 只有服务器上存在 data/hold_for_pull 这个文件时才等。本地的 scripts/pull_results.sh 看到下面这行 RESULTS_READY、
  # 把结果同步完，会在服务器上建 data/pulled_ok；等到它，或者等满 HOLD_SECONDS 秒（默认 900），就结束。永远返回 0。
  [ -f data/hold_for_pull ] || return 0
  local waited=0 limit="${HOLD_SECONDS:-900}"
  echo
  echo "RESULTS_READY $(date '+%m-%d %H:%M:%S')：等本地把结果取走（最多 ${limit} 秒）"
  sync || true
  while [ ! -f data/pulled_ok ] && [ "$waited" -lt "$limit" ]; do sleep 5 || true; waited=$((waited + 5)); done
  if [ -f data/pulled_ok ]; then echo "本地已经取走结果（等了 ${waited} 秒）"; else echo "等了 ${limit} 秒没有等到本地来取，不再等"; fi
  return 0
}

DONE=(); NAMES=""
for d in "${CKPTS[@]}"; do
  step="$(step_of "$d")"; out="$RUN/eval_${OUT_TAG}_step${step}"
  if [ -f "$out/run.json" ]; then DONE+=("$out"); NAMES="${NAMES:+$NAMES,}${PREFIX}-step${step}"; fi
done
[ "${#DONE[@]}" -gt 0 ] || { echo "没有任何一份评测完成"; hold_for_pull; exit 1; }
echo
RC=0
if [ -f "$BASE/run.json" ]; then
  "$RL_ENV/bin/python" scripts/summarize_results.py "$BASE" "${DONE[@]}" --baseline "$BASE" --names "基准,$NAMES" || RC=$?
else
  echo "（找不到基准 ${BASE}，只列出各份权重自己的成绩）"
  "$RL_ENV/bin/python" scripts/summarize_results.py "${DONE[@]}" --names "$NAMES" || RC=$?
fi
hold_for_pull
exit "$RC"
