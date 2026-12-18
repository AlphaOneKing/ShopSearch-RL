#!/bin/bash
# 第一阶段模仿学习（E1a）：在有显卡的服务器上运行。方案 v1.1 第 4.1 节。
#
#     bash scripts/run_sft_e1a.sh
#
# 依次做四件事，前一件不过就停：
#   1. 检查数据（不加载模型）：样本条数、长度、文本格式是否与分词器的对话模板一致。
#   2. 显存测试：用最长的两条样本做两次参数更新（第二次时优化器的状态已经在显存里，才是正式训练时的峰值）。
#   3. 冒烟：32 条样本训练 1 个 epoch，确认损失在下降、权重能存下来。
#   4. 正式训练：2,000 条样本，3 个 epoch，每个 epoch 存一份权重到 runs/e1a/epoch_N。
#
# 可选的环境变量：MODEL（默认 models/Qwen3-4B）、OUT（默认 runs/e1a）、PY（默认 python3）、
#                 EPOCHS（默认 3）、LR（默认 1e-5）、SKIP_SMOKE=1（跳过第 3 步）、
#                 EXTRA（原样追加给 train_sft.py 的参数，例如本机自测用 EXTRA="--tiny-random-model --limit 64"）。
# 需要的 Python 包见 requirements-train.txt。模型用 ModelScope 下载：
#     python3 scripts/download_modelscope.py --model Qwen/Qwen3-4B --out models/Qwen3-4B
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-python3}"
MODEL="${MODEL:-models/Qwen3-4B}"
OUT="${OUT:-runs/e1a}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-5}"
TRAIN=(data/teacher/sft.jsonl data/teacher_topup/sft.jsonl)
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

[ -f "$MODEL/config.json" ] || { echo "找不到模型 ${MODEL}。先下载：$PY scripts/download_modelscope.py --model Qwen/Qwen3-4B --out $MODEL"; exit 1; }
for f in "${TRAIN[@]}"; do [ -s "$f" ] || { echo "找不到训练样本 $f"; exit 1; }; done
# 输出目录里已经有权重目录（epoch_N）时一律不开跑，也不删：带完成标记 COMPLETE 的是存好的成品；
# 不带标记的可能是上次存到一半留下的，也可能是旧版脚本存的完整权重——脚本分不清，由人来看过再决定。
EXISTING=()
for d in "$OUT"/epoch_*; do [ -e "$d" ] && EXISTING+=("$d"); done
if [ "${#EXISTING[@]}" -gt 0 ]; then
  echo "${OUT} 里已经有权重目录，没有开始训练，也没有删除任何东西："
  for d in "${EXISTING[@]}"; do
    case "$d" in
      *.saving.*) echo "  ${d}  （某次保存中断留下的临时目录，可以删）" ;;
      *) if [ -f "$d/COMPLETE" ]; then echo "  ${d}  （已存好）"; else echo "  ${d}  （没有完成标记：存到一半，或是旧版脚本存的）"; fi ;;
    esac
  done
  echo "要重新训练：把 ${OUT} 改名，或者换一个 OUT。"
  exit 1
fi
mkdir -p "$OUT"
export TOKENIZERS_PARALLELISM=false

echo "===== 1. 检查数据 ====="
"$PY" scripts/train_sft.py --model "$MODEL" --train "${TRAIN[@]}" --out "$OUT" --dry-run ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo
echo "===== 2. 显存测试 ====="
"$PY" scripts/train_sft.py --model "$MODEL" --train "${TRAIN[@]}" --out "$OUT" --memory-test ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

if [ -z "${SKIP_SMOKE:-}" ]; then
  echo
  echo "===== 3. 冒烟：32 条样本 ====="
  rm -rf "$OUT.smoke"
  "$PY" scripts/train_sft.py --model "$MODEL" --train "${TRAIN[@]}" --out "$OUT.smoke" \
    --limit 32 --epochs 1 --accum 8 --lr "$LR" --log-every 1 --save last ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  rm -rf "$OUT.smoke"
fi

echo
echo "===== 4. 正式训练 ====="
"$PY" scripts/train_sft.py --model "$MODEL" --train "${TRAIN[@]}" --out "$OUT" --epochs "$EPOCHS" --lr "$LR" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$OUT/train.out"

echo
echo "完成。每个 epoch 的权重在 $ROOT/$OUT/epoch_N，训练曲线在 $OUT/train_log.jsonl。下一步：在 dev 上评测，选一个 epoch。"
