#!/bin/bash
# RL 训练结束之后自动收尾：评测存下的全部权重（dev、test、官方 750 题），汇总，然后关机。
# 训练用 run_rl_chain.sh 启动（ON_DONE=none），再在服务器的项目根目录里后台运行这个脚本，把接力脚本的进程号给它：
#
#     nohup setsid bash scripts/after_rl_eval.sh runs/rl/groupB_seed1 b1 <接力脚本的进程号> \
#         > data/logs/after_rl_eval.log 2>&1 < /dev/null &
#
# 它先等那个进程结束，然后依次：
#   0. 合并：训练用 ACTOR_SAVE=shards 存的权重是分片，先用 scripts/merge_fsdp_ckpt.sh 合并成能评测的目录，步数大的先合并。
#      合并结果先写到 MERGE_ROOT（默认 /root/merged_ckpt，系统盘；数据盘存完分片后放不下）。
#      服务器上有 data/delete_shards_ok 这个文件时（用户同意删 32 位分片后由人建）：核对通过就删分片，结果搬回训练目录，每份都能合并；
#      没有这个文件时分片不动，结果留在 MERGE_ROOT，那里放不下的那几份就不合并、不评测（系统盘一般只够放训练终点那一份）。
#   1. dev：scripts/eval_rl_run.sh <训练目录> <前缀>（两张卡各评一份），输出写到 <训练目录>/eval_summary.txt；
#   2. test 和官方题：每份权重跑 scripts/run_final_eval.sh，两张卡各评一份，步数最大的那份先评，
#      输出在 runs/final/<前缀>_step<N>/eval_test 和 eval_official；
#   3. 汇总：和 SFT 基准（runs/final/e1a）以及 runs/final 下已有的其他模型逐题比较，
#      写到 runs/final/summary_test_<前缀>.txt 和 summary_official_<前缀>.txt；
#   4. 关机（ON_DONE=shutdown，默认）。ON_DONE=none 时不关机。
# 哪一步失败或超时都不妨碍后面的步骤和关机：权重都在盘上，评过的有 run.json，下次开机重跑同样的命令会接着做。
# 训练没有存出任何权重（中途失败）时不评测，照样关机——接力脚本自己也会关机（ON_STOP=shutdown），谁先到都一样。
# 要手动停训练又不想关机：先停这个脚本和接力脚本（pkill -f "[a]fter_rl_eval.sh"；pkill -f "[r]un_rl_chain.sh"）。
# 环境变量：ON_DONE、EVAL_TIMEOUT（dev 评测的时限，默认 10800 秒）、FINAL_TIMEOUT（每份权重 test + 官方题的时限，默认 7200 秒）、
#   FINAL_OUT（默认 runs/final）、BASE_NAME（基准在 FINAL_OUT 下的目录名，默认 e1a）、POLL_SECONDS、SHUTDOWN_CMD、SHUTDOWN_DELAY。
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export PATH=/root/envs/rl/bin:/root/miniconda3/bin:$PATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ $# -ge 2 ] || { sed -n 2,6p "$0"; exit 1; }
RUN="${1%/}"; PREFIX="$2"; WAIT_PID="${3:-}"
ON_DONE="${ON_DONE:-shutdown}"
FINAL_OUT="${FINAL_OUT:-runs/final}"; FINAL_OUT="${FINAL_OUT%/}"
BASE_NAME="${BASE_NAME:-e1a}"
SHUTDOWN_CMD="${SHUTDOWN_CMD:-/usr/bin/shutdown}"
case "$ON_DONE" in shutdown|none) ;; *) echo "ON_DONE 只能是 shutdown 或 none"; exit 1 ;; esac
case "$WAIT_PID" in ''|*[!0-9]*) [ -z "$WAIT_PID" ] || { echo "第三个参数要是进程号"; exit 1; } ;; esac
mkdir -p data/logs "$FINAL_OUT"
say() { echo "[after $(date '+%m-%d %H:%M')] $*"; }
power_off() {
  if [ "$ON_DONE" != "shutdown" ]; then say "$1（按设定不关机）"; return 0; fi
  say "$1：60 秒后关机"
  sync; sleep "${SHUTDOWN_DELAY:-60}"; sync
  if [ -x "$SHUTDOWN_CMD" ]; then "$SHUTDOWN_CMD"; else say "找不到 ${SHUTDOWN_CMD}，没有关机"; fi
}
limited() {       # limited <秒数> <命令…>：有 timeout 就限时（先 TERM，3 分钟后强制结束），没有就直接跑
  local secs="$1"; shift
  if command -v timeout >/dev/null 2>&1; then timeout --signal=TERM --kill-after=180 "$secs" "$@"; else "$@"; fi
}

if [ -n "$WAIT_PID" ]; then
  say "等进程 ${WAIT_PID} 结束（训练目录 ${RUN}）"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep "${POLL_SECONDS:-60}"; done
  say "进程 ${WAIT_PID} 已结束"
fi
TRAIN_PATTERN="${TRAIN_PATTERN:-[v]erl_tool.trainer.main_ppo|[r]l/run_rl\\.sh}"      # 认训练进程用的模式（测试时换掉）
# 接力脚本没了不等于训练停了（接力脚本被单独杀掉时，训练还在跑）：再等训练进程自己退出，最多等 TRAIN_GRACE 秒
waited=0
while pgrep -f "$TRAIN_PATTERN" > /dev/null 2>&1 && [ "$waited" -lt "${TRAIN_GRACE:-1800}" ]; do
  [ "$waited" -eq 0 ] && say "训练进程还在，等它退出"
  sleep "${POLL_SECONDS:-60}"; waited=$((waited + ${POLL_SECONDS:-60}))
done
if pgrep -f "$TRAIN_PATTERN" > /dev/null 2>&1; then
  # 等了这么久还在：多半是有人单独停了接力脚本、训练其实还要跑很久。这时合并、评测、关机都会毁掉训练，所以什么都不做
  say "训练进程在 ${TRAIN_GRACE:-1800} 秒后仍在运行。不评测、不关机，退出。"
  exit 3
fi

step_of() { echo "$1" | sed -E 's#.*/global_step_([0-9]+)/.*#\1#'; }
# ---- 0. 合并分片（没有分片的权重原样跳过）
MERGE_ROOT="${MERGE_ROOT:-/root/merged_ckpt}"
ACTORS=()
for a in "$RUN"/checkpoints/global_step_*/actor; do
  [ -d "$a" ] && ACTORS+=("$a")
done
if [ "${#ACTORS[@]}" -gt 0 ]; then
  IFS=$'\n' ACTORS=($(for a in "${ACTORS[@]}"; do echo "$(step_of "$a/") $a"; done | sort -rn | cut -d' ' -f2-)); unset IFS
  for a in "${ACTORS[@]}"; do
    compgen -G "$a/model_world_size_*_rank_*.pt" > /dev/null || continue
    [ -f "$a/huggingface/MERGED_OK" ] && continue
    step="$(step_of "$a/")"; RC=0
    # 合并结果总是先写到 MERGE_ROOT（另一块盘）：数据盘存完分片后剩的空间不够再放一份
    if [ -f data/delete_shards_ok ]; then
      say "step${step}：合并分片（核对通过后删分片，结果搬回训练目录）"
      limited "${MERGE_TIMEOUT:-5400}" env DELETE_SHARDS=1 MERGE_DIR="$MERGE_ROOT/${PREFIX}_step${step}" bash scripts/merge_fsdp_ckpt.sh "$a" > "data/logs/merge_${PREFIX}_step${step}.log" 2>&1 || RC=$?
    else
      say "step${step}：合并分片（分片保留，结果留在 ${MERGE_ROOT}/${PREFIX}_step${step}）"
      limited "${MERGE_TIMEOUT:-5400}" env MERGE_DIR="$MERGE_ROOT/${PREFIX}_step${step}" bash scripts/merge_fsdp_ckpt.sh "$a" > "data/logs/merge_${PREFIX}_step${step}.log" 2>&1 || RC=$?
    fi
    tail -n 3 "data/logs/merge_${PREFIX}_step${step}.log" 2>/dev/null
    say "step${step}：合并结束，退出码 ${RC}（2 表示磁盘放不下，这一份不评测）"
  done
fi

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
if [ "${#CKPTS[@]}" -eq 0 ]; then
  power_off "${RUN}/checkpoints 里没有存好的权重，不评测"
  exit 1
fi
# 步数从大到小：训练终点那份排第一，先评
IFS=$'\n' CKPTS=($(for d in "${CKPTS[@]}"; do echo "$(step_of "$d") $d"; done | sort -rn | cut -d' ' -f2-)); unset IFS
say "找到 ${#CKPTS[@]} 份权重：$(for d in "${CKPTS[@]}"; do printf 'step%s ' "$(step_of "$d")"; done)"

# ---- 1. dev
say "dev 评测开始，输出在 ${RUN}/eval_summary.txt"
RC=0
limited "${EVAL_TIMEOUT:-10800}" bash scripts/eval_rl_run.sh "$RUN" "$PREFIX" > "$RUN/eval_summary.txt" 2>&1 || RC=$?
tail -n 12 "$RUN/eval_summary.txt" 2>/dev/null
say "dev 评测结束，退出码 ${RC}（124 表示超时）"

# ---- 2. test 和官方题：两张卡各评一份
final_worker() {
  local gpu="$1" i d step rc
  for i in "${!CKPTS[@]}"; do
    [ $((i % 2)) -eq "$gpu" ] || continue
    d="${CKPTS[$i]}"; step="$(step_of "$d")"; rc=0
    limited "${FINAL_TIMEOUT:-7200}" env GPU="$gpu" PORT="$((8000 + gpu))" bash scripts/run_final_eval.sh \
      "$d" "${PREFIX}-step${step}" "$FINAL_OUT/${PREFIX}_step${step}" > "data/logs/final_${PREFIX}_step${step}.log" 2>&1 || rc=$?
    say "step${step}：test 和官方题评测结束，退出码 ${rc}（日志 data/logs/final_${PREFIX}_step${step}.log）"
  done
}
say "test 和官方题评测开始"
final_worker 0 &
W0=$!
final_worker 1 &
W1=$!
wait "$W0" || true
wait "$W1" || true

# ---- 3. 汇总（失败不影响关机）
for set in test official; do
  base="$FINAL_OUT/$BASE_NAME/eval_$set"
  [ -f "$base/run.json" ] || { say "没有基准 ${base}，跳过 ${set} 的汇总"; continue; }
  DIRS=("$base"); NAMES="$BASE_NAME"
  for d in "$FINAL_OUT"/*/eval_"$set"; do
    [ -f "$d/run.json" ] || continue
    name="$(basename "$(dirname "$d")")"
    [ "$name" = "$BASE_NAME" ] && continue
    DIRS+=("$d"); NAMES="$NAMES,$name"
  done
  out="$FINAL_OUT/summary_${set}_${PREFIX}.txt"
  limited "${SUMMARY_TIMEOUT:-900}" python3 scripts/summarize_results.py "${DIRS[@]}" --baseline "$base" --names "$NAMES" > "$out" 2>&1 \
    || say "${set} 的汇总没有成功，看 ${out}"
  say "${set} 汇总：${out}"
  cat "$out" 2>/dev/null
done

power_off "RL 之后的评测都结束了"
exit 0
