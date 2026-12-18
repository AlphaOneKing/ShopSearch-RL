#!/bin/bash
# 试采：改写 50 道题 → 质检 → 让老师做题。目的是实测合格率和每条轨迹的费用。
#
# 在设置了密钥的那个终端里运行：
#     bash scripts/run_trial.sh
#
# 密钥：当前终端里的 LLM_API_KEY、LLM_BASE_URL；没有设置时自动读本地密钥文件（见 scripts/_env.sh）。可选：LLM_MODEL（默认 deepseek-chat）、TRIAL_N（默认 50）。
# 三步的输出都会同时存到 data/trial/logs/ 下，日志里只有统计数字，没有密钥。
# 可以中断后重跑，已完成的题会跳过。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="ShoppingBench/.venv/bin/python"
N="${TRIAL_N:-50}"
EMB="models/Qwen3-Embedding-0.6B"
OUT="data/trial"
LOG="$OUT/logs"
mkdir -p "$LOG"

. "$ROOT/scripts/_env.sh"      # 终端里没设密钥时，从本地密钥文件读取
KEY="${LLM_API_KEY:-${OPENAI_API_KEY:-}}"
URL="${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}"
MODEL="${LLM_MODEL:-deepseek-chat}"
echo "接口地址: $URL   模型: $MODEL   密钥长度: ${#KEY}   题数: $N"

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

echo
echo "===== 第 1 步：把蓝图改写成口语题目 ====="
"$PY" scripts/render_queries.py --blueprints "$OUT/blueprints/blueprints.train.jsonl" \
  --out "$OUT/tasks.train.jsonl" --model "$MODEL" --limit "$N" 2>&1 | tee "$LOG/1_render.log"

echo
echo "===== 第 2 步：质检（捷径、无解复验、反向提取、去重） ====="
"$PY" scripts/qc_tasks.py --tasks "$OUT/tasks.train.jsonl" --out "$OUT/tasks.train.clean.jsonl" \
  --embedding-model "$EMB" --model "$MODEL" 2>&1 | grep -v "^WARNING\|Warning" | tee "$LOG/2_qc.log"

echo
echo "===== 探针：用一道题确认老师模型的原生工具调用可用 ====="
"$PY" scripts/probe_teacher.py --tasks "$OUT/tasks.train.clean.jsonl" --model "$MODEL" 2>&1 | tee "$LOG/0_probe.log"

echo
echo "===== 第 3 步：老师做题，每题最多试 2 次 ====="
"$PY" scripts/sample_teacher.py --tasks "$OUT/tasks.train.clean.jsonl" --out "$OUT/teacher" \
  --model "$MODEL" --embedding-model "$EMB" 2>&1 | grep -v "^WARNING\|Warning" | tee "$LOG/3_teacher.log"

echo
echo "全部完成。日志在 $ROOT/$LOG/，回到对话里说一声即可，不需要粘贴输出。"
