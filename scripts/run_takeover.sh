#!/bin/bash
# 接管式纠错（方案 4.2 节），在本机运行：小模型做错的题，由老师（DeepSeek）从出错的地方接手做完。会调用付费接口。
#
#     bash scripts/run_takeover.sh <小模型在新题上的评测目录> [输出目录，默认 data/takeover]
#
# 评测目录是 eval_student.py 在服务器上的输出（从服务器拷回本机的整个目录，里面要有 run.json 和 first_pass.jsonl）。
# 密钥从本机的密钥文件读（见 scripts/_env.sh），不出现在命令行和日志里。
#
# 可选的环境变量：
#   LIMIT     最多处理多少条做错的轨迹（默认 1000，按题型分层取）。这是花钱的上限，改大之前先确认
#   ATTEMPTS  每条做错的轨迹最多让老师接手几次（默认 1）
#   THREADS   同时接管几条（默认 16）
#   RETRY_INFRA=1  接口多次报错停下之后，恢复了再重跑时加
#   TAKEOVER_POINT、TEACHER_NOTE  从哪里接手、给不给老师额外的说明，见 takeover.py 的 --takeover-point 和 --teacher-note
# 中断后重跑同一条命令会接着做，已经做完的不会重复花钱。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ $# -ge 1 ] || { sed -n 2,5p "$0"; exit 1; }
STUDENT="$1"
OUT="${2:-data/takeover}"
PY="ShoppingBench/.venv/bin/python"
TASKS="data/tasks/tasks.train.clean.jsonl"
EMB="models/Qwen3-Embedding-0.6B"
LIMIT="${LIMIT:-1000}"
ATTEMPTS="${ATTEMPTS:-1}"
THREADS="${THREADS:-16}"
LOG="$OUT/logs"
mkdir -p "$LOG"
[ -f "$STUDENT/run.json" ] && [ -f "$STUDENT/first_pass.jsonl" ] || { echo "${STUDENT} 里没有 run.json 或 first_pass.jsonl：不是一次完整评测的输出目录。"; exit 1; }
. "$ROOT/scripts/_env.sh"      # 终端里没设密钥时，从本地密钥文件读取
KEY="${LLM_API_KEY:-${OPENAI_API_KEY:-}}"
URL="${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}"
MODEL="${LLM_MODEL:-deepseek-chat}"
[ -n "$KEY" ] && [ -n "$URL" ] || { echo "没有找到接口密钥或地址（见 scripts/_env.sh 开头的说明）。"; exit 1; }
curl -fsS -m 3 "http://127.0.0.1:5631/health" 2>/dev/null | "$PY" scripts/check_service.py search >/dev/null \
  || { echo "本机的搜索服务没有在运行。先启动：nohup bash search_service/run.sh > data/logs/search_service.log 2>&1 &"; exit 1; }
echo "接口地址: $URL   模型: $MODEL   密钥长度: ${#KEY}   线程: $THREADS   上限: ${LIMIT} 条   每条最多接手 ${ATTEMPTS} 次"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EXTRA=()
if [ -n "${RETRY_INFRA:-}" ]; then EXTRA+=(--retry-infra); fi
"$PY" scripts/takeover.py --tasks "$TASKS" --student-episodes "$STUDENT" --out "$OUT" --model "$MODEL" \
  --limit "$LIMIT" --attempts "$ATTEMPTS" --threads "$THREADS" --embedding-model "$EMB" \
  --takeover-point "${TAKEOVER_POINT:-auto}" --teacher-note "${TEACHER_NOTE:-none}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 \
  | grep -v "^W1\|Loading weights" | tee -a "$LOG/takeover.log"
