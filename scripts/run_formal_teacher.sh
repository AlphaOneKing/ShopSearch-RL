#!/bin/bash
# 正式采老师轨迹：老师池里的题每题最多做 2 次，合格的轨迹成为第一阶段 SFT 的训练数据。
#
# 前提：run_formal_tasks.sh 已经跑完（data/tasks/tasks.train.clean.jsonl 和 data/pools/teacher.ids.txt 都在）。
# 在设置了密钥的终端里运行：
#     bash scripts/run_formal_teacher.sh
#
# 密钥：当前终端里的 LLM_API_KEY、LLM_BASE_URL；没有设置时自动读本地密钥文件（见 scripts/_env.sh）。可选：LLM_MODEL（默认 deepseek-chat）、THREADS（默认 8）。
# 可以随时中断再重跑：做过的题不会重做；接口报错的题会在重跑时接着做。
# 同一道题接口报错超过 3 次后不再自动重试。这时脚本会停下，训练样本文件保持不变。接口恢复后这样重跑：
#     RETRY_INFRA=1 bash scripts/run_formal_teacher.sh
# 输出在 data/teacher/（episodes.jsonl 是原始记录，sft.jsonl 是训练样本），日志在 data/teacher/logs/。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="ShoppingBench/.venv/bin/python"
THREADS="${THREADS:-8}"
EMB="models/Qwen3-Embedding-0.6B"
TASKS="data/tasks/tasks.train.clean.jsonl"
POOL="data/pools/teacher.ids.txt"
OUT="data/teacher"
LOG="$OUT/logs"
mkdir -p "$LOG"

. "$ROOT/scripts/_env.sh"      # 终端里没设密钥时，从本地密钥文件读取
KEY="${LLM_API_KEY:-${OPENAI_API_KEY:-}}"
URL="${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}"
MODEL="${LLM_MODEL:-deepseek-chat}"
[ -s "$TASKS" ] && [ -s "$POOL" ] || { echo "找不到 $TASKS 或 ${POOL}，先跑 run_formal_tasks.sh。"; exit 1; }
echo "接口地址: $URL   模型: $MODEL   密钥长度: ${#KEY}   线程: $THREADS   老师池: $(wc -l < "$POOL" | tr -d ' ') 道题"

if ! curl -s -m 3 -o /dev/null "http://127.0.0.1:5631/"; then
  echo "搜索服务没有在运行，现在启动（日志在 $LOG/search_server.log）……"
  JAVA_HOME="${JAVA_HOME:-$(/usr/libexec/java_home)}" nohup search_service/run.sh > "$LOG/search_server.log" 2>&1 &
  for _ in $(seq 1 90); do
    curl -s -m 2 -o /dev/null "http://127.0.0.1:5631/" && break
    sleep 1
  done
  curl -s -m 3 -o /dev/null "http://127.0.0.1:5631/" || { echo "搜索服务启动失败，看 $LOG/search_server.log"; exit 1; }
fi

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trap 'echo; echo "脚本在中途停下了。上面提示还有题没做完时，重跑同一条命令即可；提示接口多次报错、已停止自动重试时，等接口恢复后在命令前加 RETRY_INFRA=1 重跑。已完成的不会重复花钱。"' ERR

echo
echo "===== 探针：用一道题确认老师模型的原生工具调用可用 ====="
"$PY" scripts/probe_teacher.py --tasks "$TASKS" --model "$MODEL" 2>&1 | grep -v "^W1\|Loading weights" | tee "$LOG/probe.log"

echo
echo "===== 老师做题 ====="
EXTRA=()
if [ -n "${RETRY_INFRA:-}" ]; then EXTRA+=(--retry-infra); fi
"$PY" scripts/sample_teacher.py --tasks "$TASKS" --task-ids "$POOL" --out "$OUT" \
  --model "$MODEL" --threads "$THREADS" --embedding-model "$EMB" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | grep -v "^W1\|Loading weights" | tee -a "$LOG/teacher.log"

echo
echo "全部完成。训练样本在 $ROOT/$OUT/sft.jsonl，日志在 $ROOT/$LOG/。回到对话里说一声即可。"
