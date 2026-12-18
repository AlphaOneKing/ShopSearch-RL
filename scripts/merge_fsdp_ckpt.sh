#!/bin/bash
# 把 ACTOR_SAVE=shards 存下的一份权重（每张卡一个 model_world_size_N_rank_R.pt，32 位）合并成能评测的 HuggingFace 目录（16 位）。
# 训练结束、内存空出来之后再跑（合并和核对时两个分片都要读进内存，约 30GB）。在服务器的项目根目录里运行：
#
#     bash scripts/merge_fsdp_ckpt.sh runs/rl/groupB_seed1/checkpoints/global_step_115/actor
#
# 分三段，每一段做完都留标记，中途失败后重跑同一条命令会从断的地方接着做：
#   1. 合并：调用框架自带的工具（python3 -m verl.model_merger merge --backend fsdp）写到 MERGE_DIR（标记 .merging）。
#   2. 核对（标记 .verified）：
#      a. 结构：每个 .safetensors 的文件大小、每个张量的字节数和文件头一致；多个文件时索引文件和实际文件一致；
#         张量名字、形状和参照模型 REF 一致，精度都是 bfloat16；lm_head.weight 的形状和词向量相同。
#      b. 数值（scripts/checks/check_merged_vs_shards.py）：把两个分片重新拼一遍、转成 16 位，和合并结果逐个张量比较，
#         必须完全相同；没有 NaN / Inf；lm_head.weight 等于词向量；配置能被推理服务正确读取。
#      任何一项不通过：分片不动，MERGE_DIR 清掉，退出码 1。
#   3. 发布到 <actor>/huggingface（标记 MERGED_OK）：
#      先整份拷到同一块盘上的暂存目录 <actor>/.hf_staging 并逐字节比对，再改名进 huggingface。
#      DELETE_SHARDS=1 时删 .pt 分片：数据盘放得下就先发布再删；放不下才先删（这时核对过的那份还完整留在 MERGE_DIR，
#      发布失败可以重跑）。不设时分片不动，huggingface 里放指向 MERGE_DIR 的符号链接。
# 环境变量：
#   REF            参照模型目录，只用来核对名字和形状（默认 runs/e1a/epoch_3）
#   MERGE_DIR      合并结果先写到哪里（默认 <actor>/merged_tmp）。数据盘放不下时指到别的盘
#   DELETE_SHARDS  1：发布后删掉 .pt 分片（32 位，删了不能恢复）。不设（默认）：分片不动
#   MIN_FREE_GB    MERGE_DIR 所在的盘至少要剩多少 GB 才开始合并（默认 10）
#   MERGER_CMD / VALUE_CHECK_CMD   合并命令和数值核对命令（测试时换成替身）
# 退出码：0 成功或已合并；1 出错；2 磁盘空间不够（什么都没删）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH=/root/envs/rl/bin:/root/miniconda3/bin:$PATH HF_HUB_OFFLINE=1      # 不经登录的 ssh 里没有 python3
[ $# -ge 1 ] || { sed -n 2,6p "$0"; exit 1; }
abspath() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
A="$(abspath "${1%/}")"
cd "$ROOT"
HF="$A/huggingface"
STAGE="$A/.hf_staging"
REF="$(abspath "${REF:-runs/e1a/epoch_3}")"
M="$(abspath "${MERGE_DIR:-$A/merged_tmp}")"
MERGER_CMD="${MERGER_CMD:-python3 -m verl.model_merger}"
VALUE_CHECK_CMD="${VALUE_CHECK_CMD:-python3 scripts/checks/check_merged_vs_shards.py}"
[ -d "$A" ] || { echo "没有这个目录：${A}"; exit 1; }
has_shards() { compgen -G "$A/model_world_size_*_rank_*.pt" > /dev/null; }
free_kb() { df -Pk "$1" | awk 'NR==2 {print $4}'; }

if [ -f "$HF/MERGED_OK" ]; then
  FIRST="$(compgen -G "$HF/*.safetensors" | head -1 || true)"
  if [ "${DELETE_SHARDS:-}" = "1" ] && [ -n "$FIRST" ] && [ ! -L "$FIRST" ]; then
    # 上次发布完（huggingface 里是真文件）、还没来得及收尾就断了：把分片和系统盘上那份清掉
    if has_shards; then rm -f "$A"/model_world_size_*_rank_*.pt; echo "已删掉 32 位分片"; fi
    if [ -f "$M/.verified" ]; then rm -rf "$M"; fi
  fi
  echo "已经合并过：${HF}"
  exit 0
fi
[ -f "$HF/config.json" ] || { echo "${A} 里缺 huggingface/config.json"; exit 1; }

if [ ! -f "$M/.verified" ]; then
  # ---- 1. 合并
  has_shards || { echo "${A} 里没有分片文件（model_world_size_*_rank_*.pt），也没有核对过的合并结果（${M}）"; exit 1; }
  [ -f "$A/fsdp_config.json" ] || { echo "${A} 里缺 fsdp_config.json"; exit 1; }
  compgen -G "$REF/*.safetensors" > /dev/null || { echo "参照模型 ${REF} 里没有 .safetensors"; exit 1; }
  if [ -e "$M" ]; then      # 上次合并到一半留下的（带我们自己的标记）清掉重来；不带标记的不碰
    [ -f "$M/.merging" ] || { echo "${M} 已经存在，而且不是这个脚本留下的。换一个 MERGE_DIR。"; exit 1; }
    rm -rf "$M"
  fi
  mkdir -p "$(dirname "$M")"
  FREE_GB=$(( $(free_kb "$(dirname "$M")") / 1048576 ))
  if [ "$FREE_GB" -lt "${MIN_FREE_GB:-10}" ]; then
    echo "磁盘空间不够：$(dirname "$M") 只剩 ${FREE_GB}GB，合并一份要约 9GB。没有做任何事。"
    exit 2
  fi
  mkdir "$M"
  touch "$M/.merging"
  # 合并或核对失败时把半成品清掉：留着会占住系统盘，下一份权重就没地方合并了。核对通过（标记换成 .verified）之后不再清
  trap 'if [ -f "$M/.merging" ]; then rm -rf "$M"; fi' EXIT
  echo "合并 ${A} → ${M}"
  $MERGER_CMD merge --backend fsdp --local_dir "$A" --target_dir "$M"

  # ---- 2a. 结构核对：只用标准库，直接读 .safetensors 的文件头（8 字节长度 + JSON）
  python3 - "$M" "$REF" <<'PY'
import glob, json, os, struct, sys

BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
problems = []

def header(d, check_layout):
    out, where = {}, {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            meta = json.loads(h.read(n))
        end = 0
        for k, v in meta.items():
            if k == "__metadata__":
                continue
            if k in out:
                problems.append(f"张量 {k} 在两个文件里都有")
            out[k] = (v["dtype"], tuple(v["shape"]))
            where[k] = os.path.basename(f)
            a, b = v["data_offsets"]
            size = BYTES.get(v["dtype"], 0)
            for dim in v["shape"]:
                size *= dim
            if check_layout and b - a != size:
                problems.append(f"张量 {k} 的字节数 {b - a} 和形状、精度算出来的 {size} 不一致")
            end = max(end, b)
        if check_layout and os.path.getsize(f) != 8 + n + end:
            problems.append(f"{os.path.basename(f)} 的大小是 {os.path.getsize(f)}，按文件头应当是 {8 + n + end}（文件不完整？）")
    return out, where

new, where = header(sys.argv[1], True)
ref, _ = header(sys.argv[2], False)
files = {os.path.basename(f) for f in glob.glob(os.path.join(sys.argv[1], "*.safetensors"))}
index = os.path.join(sys.argv[1], "model.safetensors.index.json")
if not new:
    problems.append("合并结果里没有张量")
if os.path.exists(index):
    wm = json.load(open(index)).get("weight_map", {})
    if wm != where:
        problems.append("索引文件 model.safetensors.index.json 和实际文件里的张量对不上")
elif len(files) != 1:
    problems.append(f"有 {len(files)} 个 .safetensors 文件，却没有索引文件")
# lm_head.weight 和词向量是同一份参数：SFT 存的目录里不单独存它，框架存的会多存这一份，两种都对
TIED = {"lm_head.weight"}
if set(new) - TIED != set(ref) - TIED:
    problems.append(f"张量名字不一致：多出 {len(set(new) - set(ref) - TIED)} 个，缺 {len(set(ref) - set(new) - TIED)} 个")
bad_shape = [k for k in new if k in ref and new[k][1] != ref[k][1]]
if bad_shape:
    problems.append(f"{len(bad_shape)} 个张量形状不一致，例如 {bad_shape[0]}")
if "lm_head.weight" in new and new["lm_head.weight"][1] != new.get("model.embed_tokens.weight", (None, None))[1]:
    problems.append("lm_head.weight 的形状和词向量不同")
bad_dtype = sorted({v[0] for v in new.values()} - {"BF16"})
if bad_dtype:
    problems.append(f"精度不是 bfloat16：{bad_dtype}")
if problems:
    print("合并结果核对不通过：" + "；".join(problems[:6]))
    sys.exit(1)
print(f"结构核对通过：{len(new)} 个张量，{len(files)} 个文件，名字和形状与参照模型一致，精度 bfloat16")
PY
  # ---- 2b. 数值核对：和分片逐个张量比较
  $VALUE_CHECK_CMD "$A" "$M"
  touch "$M/.verified"
  rm -f "$M/.merging"
  trap - EXIT
else
  echo "接着上次：${M} 里已经有核对过的合并结果"
fi

# ---- 3. 发布
NEED_KB=$(du -sk "$M" | awk '{print $1}')
SHARD_KB=0
if has_shards; then SHARD_KB=$(du -skc "$A"/model_world_size_*_rank_*.pt | awk 'END {print $1}'); fi
rm -rf "$STAGE"                       # 上次发布到一半留下的暂存目录：里面的东西 MERGE_DIR 里都有
if [ "${DELETE_SHARDS:-}" = "1" ]; then
  FREE_KB=$(free_kb "$A")
  if [ "$FREE_KB" -lt $((NEED_KB + 1048576)) ]; then
    if [ $((FREE_KB + SHARD_KB)) -lt $((NEED_KB + 1048576)) ]; then
      echo "磁盘空间不够：${A} 所在的盘删掉分片后也放不下合并结果。没有删任何东西，核对过的结果留在 ${M}。"
      exit 2
    fi
    # 数据盘放不下两样东西：只能先删分片。核对过的那份完整留在 MERGE_DIR，下面任何一步失败都可以重跑
    rm -f "$A"/model_world_size_*_rank_*.pt
    echo "已删掉 32 位分片（先删再发布：数据盘放不下两份）"
  fi
  mkdir "$STAGE"
  for f in "$M"/*; do
    [ -f "$f" ] || continue
    cp -f "$f" "$STAGE/"
    cmp -s "$f" "$STAGE/$(basename "$f")" || { echo "拷到数据盘的 $(basename "$f") 和原件不一致。核对过的结果还在 ${M}，重跑会接着做。"; exit 1; }
  done
  for f in "$STAGE"/*; do mv -f "$f" "$HF/"; done      # 同一块盘上改名
  rmdir "$STAGE"
  touch "$HF/MERGED_OK"
  if has_shards; then rm -f "$A"/model_world_size_*_rank_*.pt; echo "已删掉 32 位分片"; fi
  rm -rf "$M"
else
  for f in "$M"/*; do
    [ -f "$f" ] || continue
    case "$f" in
      *.safetensors) ln -sf "$f" "$HF/$(basename "$f")" ;;
      *) cp -f "$f" "$HF/" ;;
    esac
  done
  touch "$HF/MERGED_OK"
  echo "分片没有动；合并结果在 ${M}，${HF} 里是指向它的符号链接"
fi
echo "合并完成：${HF}"
