#!/bin/bash
# 评测一份权重：起推理服务 → 做题并判分 → 停掉推理服务。在服务器的项目根目录里运行，需要一张空闲的显卡。
#
#     GPU=0 PORT=8000 bash scripts/run_eval.sh <权重目录> <名字> <输出目录> [交给 eval_student.py 的其他参数……]
#
# 例子：
#     GPU=0 PORT=8000 bash scripts/run_eval.sh runs/e1a/epoch_3 e1a-epoch3 runs/e1a/eval_dev_epoch3
#     GPU=1 PORT=8001 MAX_LEN=32768 bash scripts/run_eval.sh models/Qwen3-4B qwen3-4b-base runs/base/eval_dev_long --max-tokens 4096
#         没训练过的原始模型。它默认先写很长的思考，按训练后模型的单轮上限（768）会被截断在思考里，成绩偏低，
#         拿这个数当基线会夸大训练的效果。所以基线要报两个口径：同样的上限（768）和放宽的上限（单轮 4096、
#         上下文 32768，看 "推理用量" 里的 truncated 是否接近 0）。
#     GPU=0 bash scripts/run_eval.sh runs/e1a/epoch_3 e1a-epoch3 runs/e1a/new_pool --task-ids data/pools/new.ids.txt
#     GPU=0,1 THREADS=96 bash scripts/run_eval.sh runs/e1a/epoch_3 e1a-epoch3 runs/e1a/rl_filter --samples 8 --temperature 1.0 ...
#         题多的时候两张卡一起用：每张卡起一个推理服务，请求轮流发。
# 两张卡也可以各跑一份不同的评测（GPU 和 PORT 都要不同）。中断后重跑同一条命令会接着做。
#
# 推理服务用 scripts/serve_student.py 启动：它把加载时的权重摘要写进服务对外的模型名，评测脚本靠它确认
# "服务内存里的权重就是磁盘上这一份"。判分用的向量模型和推理服务放在同一张卡上，所以推理服务不占满显存。
#
# 可选的环境变量：GPU（默认 0）、PORT（默认 8000）、TASKS（默认 dev 题）、THREADS（同时做几道题，默认 32）、
#   MAX_LEN（上下文上限，默认 16384，和 SFT 训练时相同）、GPU_UTIL（推理服务占这张卡显存的比例，默认 0.80）、
#   RL_ENV（装了 vLLM 的 Python 环境，默认 /root/envs/rl，见 scripts/setup_rl_env.sh）、
#   EMB（判分用的向量模型，默认 models/Qwen3-Embedding-0.6B）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ $# -ge 3 ] || { sed -n 2,9p "$0"; exit 1; }
MODEL="$1"; NAME="$2"; OUT="$3"; shift 3
GPU="${GPU:-0}"
PORT="${PORT:-8000}"
TASKS="${TASKS:-data/tasks/tasks.dev.clean.jsonl}"
THREADS="${THREADS:-32}"
MAX_LEN="${MAX_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.80}"      # 同一张卡上还有判分用的向量模型（32 位，连同运行时约 3.5GB）
RL_ENV="${RL_ENV:-/root/envs/rl}"
EMB="${EMB:-models/Qwen3-Embedding-0.6B}"

[ -x "$RL_ENV/bin/vllm" ] || { echo "${RL_ENV} 里没有 vllm。先运行 bash scripts/setup_rl_env.sh"; exit 1; }
for path in "$MODEL/config.json" "$TASKS" "$EMB"; do
  [ -e "$path" ] || { echo "找不到 ${path}"; exit 1; }
done
curl -fsS -m 3 "http://127.0.0.1:5631/health" 2>/dev/null | "$RL_ENV/bin/python" scripts/check_service.py search >/dev/null \
  || { echo "搜索服务没有在运行（或不是最新版）。先启动：nohup bash search_service/run.sh > data/logs/search_server.log 2>&1 &"; exit 1; }

export PATH="$RL_ENV/bin:$PATH" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
mkdir -p data/logs
# GPU 可以给多张（逗号分开，例如 GPU=0,1）：每张卡起一个推理服务，端口依次是 PORT、PORT+1……，加载同一份权重，
# 评测把请求轮流发给它们。判分用的向量模型放在第一张卡上。
IFS=',' read -r -a GPU_LIST <<< "$GPU"
SERVE_PIDS=()
LOGS=()
URLS=""
for i in "${!GPU_LIST[@]}"; do
  port=$((PORT + i))
  log="data/logs/serve_${NAME}$([ "$i" -gt 0 ] && echo ".$i" || true).log"
  : > "$log"       # 先在这里清空：同一个名字连着评几套题时，上一次的日志里已经有"就绪"字样，不能让下面的等待读到它
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$i]}" python3 scripts/serve_student.py --model-path "$MODEL" --name "$NAME" --port "$port" -- \
    --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" > "$log" 2>&1 &
  SERVE_PIDS+=("$!")
  LOGS+=("$log")
  URLS="${URLS:+$URLS,}http://127.0.0.1:${port}/v1"
done
export CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}"
EVAL_PID=""
# 收尾：先让评测停下（它收到 TERM 会把已经做完的写下来再退出），再停推理服务（serve_student.py 会把 vLLM 整个进程组停掉）。
# 评测放在后台、用 wait 等它：放在前台的话，bash 要等它自己跑完才处理收到的信号，停不下来。
stop_pid() {      # stop_pid <进程号> <最多等几秒>：先 TERM，到时间还在就再 TERM 一次，最后 KILL
  local pid="$1" grace="$2" i
  kill -0 "$pid" 2>/dev/null || return 0
  kill -TERM "$pid" 2>/dev/null || true
  for ((i = 0; i < grace * 5; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
  if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid" 2>/dev/null || true; sleep 2; fi
  if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
  wait "$pid" 2>/dev/null || true
}
cleanup() {
  local code=$?
  trap - EXIT
  trap '' INT TERM                           # 收尾期间再来的停止信号不理会，否则收尾被打断，推理服务就留下了
  # 评测最多等 20 秒：它在等已经发出去的请求回来，推理服务正常时几秒就够；等不到就不等了
  [ -n "$EVAL_PID" ] && stop_pid "$EVAL_PID" 20
  for pid in ${SERVE_PIDS[@]+"${SERVE_PIDS[@]}"}; do
    stop_pid "$pid" 45                       # serve_student.py 自己要花最多 30 秒停掉 vLLM 的整个进程组
  done
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "正在启动推理服务（显卡 ${GPU}，端口从 ${PORT} 起，日志 ${LOGS[*]}）……"
for _ in $(seq 1 600); do
  ready=0
  for i in "${!SERVE_PIDS[@]}"; do
    if grep -q "推理服务就绪" "${LOGS[$i]}" 2>/dev/null; then ready=$((ready + 1)); continue; fi
    kill -0 "${SERVE_PIDS[$i]}" 2>/dev/null || { echo "推理服务没有启动成功（${LOGS[$i]}）："; tail -15 "${LOGS[$i]}"; exit 1; }
  done
  [ "$ready" -eq "${#SERVE_PIDS[@]}" ] && break
  sleep 2
done
[ "$ready" -eq "${#SERVE_PIDS[@]}" ] || { echo "等了 20 分钟推理服务还没有全部就绪，看 ${LOGS[*]}"; exit 1; }
grep -h "推理服务就绪" "${LOGS[@]}"

python3 scripts/eval_student.py --tasks "$TASKS" --out "$OUT" --model "$NAME" --model-path "$MODEL" \
  --student-url "$URLS" --embedding-model "$EMB" --threads "$THREADS" "$@" &
EVAL_PID=$!
RC=0
wait "$EVAL_PID" || RC=$?
EVAL_PID=""
exit "$RC"
