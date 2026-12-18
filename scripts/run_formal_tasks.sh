#!/bin/bash
# 正式造题的第二、三、四步：把蓝图改写成口语题目，做质检，最后分池。dev / test / train 三份依次处理。
#
# 前提：data/blueprints/ 下已经有 make_blueprints.py 生成的三份蓝图。
# 在设置了密钥的终端里运行：
#     bash scripts/run_formal_tasks.sh
#
# 密钥：当前终端里的 LLM_API_KEY、LLM_BASE_URL；没有设置时自动读本地密钥文件（见 scripts/_env.sh）。可选：LLM_MODEL（默认 deepseek-chat）、THREADS（默认 16）。
# 可以随时中断再重跑：改写过的题和审计过的题都会跳过，不重复花钱。
# 有接口报错的题时，脚本会停下并提示"重跑同一条命令"——这是正常的保护：还有题没做完时不发布残缺的结果。
# 输出在 data/tasks/ 和 data/pools/，日志在 data/tasks/logs/（只有统计数字，没有密钥）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="ShoppingBench/.venv/bin/python"
THREADS="${THREADS:-16}"
EMB="models/Qwen3-Embedding-0.6B"
BP="data/blueprints"
OUT="data/tasks"
LOG="$OUT/logs"
mkdir -p "$LOG"

. "$ROOT/scripts/_env.sh"      # 终端里没设密钥时，从本地密钥文件读取
KEY="${LLM_API_KEY:-${OPENAI_API_KEY:-}}"
URL="${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}"
MODEL="${LLM_MODEL:-deepseek-chat}"
for split in train dev test; do
  [ -s "$BP/blueprints.$split.jsonl" ] || { echo "找不到 $BP/blueprints.$split.jsonl，蓝图还没造完。"; exit 1; }
done
echo "接口地址: $URL   模型: $MODEL   密钥长度: ${#KEY}   线程: $THREADS"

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
trap 'echo; echo "脚本在中途停下了。如果上面提示还有题没做完（接口报错或被中断），重跑同一条命令即可，已完成的不会重复花钱。"' ERR

for split in dev test train; do
  echo
  echo "===== [$split] 改写 ====="
  "$PY" scripts/render_queries.py --blueprints "$BP/blueprints.$split.jsonl" \
    --out "$OUT/tasks.$split.jsonl" --model "$MODEL" --threads "$THREADS" 2>&1 | tee -a "$LOG/render.$split.log"
  echo
  echo "===== [$split] 质检 ====="
  "$PY" scripts/qc_tasks.py --tasks "$OUT/tasks.$split.jsonl" --out "$OUT/tasks.$split.clean.jsonl" \
    --embedding-model "$EMB" --model "$MODEL" --threads "$THREADS" 2>&1 | grep -v "^W1\|Loading weights" | tee -a "$LOG/qc.$split.log"
done

echo
echo "===== 分池 ====="
"$PY" scripts/assign_pools.py --tasks "$OUT/tasks.train.clean.jsonl" --out-dir data/pools \
  --other "$OUT/tasks.dev.clean.jsonl" "$OUT/tasks.test.clean.jsonl" 2>&1 | tee "$LOG/pools.log"

echo
echo "全部完成。题目在 $ROOT/$OUT/，各池的题号清单在 $ROOT/data/pools/，日志在 $ROOT/$LOG/。回到对话里说一声即可。"
