#!/bin/bash
# 服务器上的初始化。全部步骤都不需要显卡，可以在"无卡模式"下做完。在解包后的项目根目录里运行：
#     bash scripts/server_setup.sh
#
# 每一步做完都会打印结果，某一步失败时会停下并说明原因，修好后重跑即可（已经做完的步骤会跳过）。
# 无卡模式下的部分（第 1–3 步、编译、单元测试、数据检查）已经在服务器上跑通；启动搜索服务和做题检查还没有实跑过。
#
# 依次做：
#   1. 检查 Python、磁盘空间、Java
#   2. 安装 Python 依赖
#   3. 从 ModelScope 下载两个模型：判分用的 Qwen3-Embedding-0.6B（约 1.2GB）和要训练的 Qwen3-4B（约 8GB）
#   4. 编译并启动搜索服务
#   5. 自检：单元测试；训练样本的数据检查；用"知道答案"的脚本在 dev 题上做 30 道题，验证搜索服务和判分
#   6. 导出 RL 训练数据的 dev 部分（训练部分要等筛完题才有）
# 不做的事：安装 verl-tool 和 vLLM（版本要跟着服务器的 CUDA 走，见脚本结尾打印的说明）。
#
# 无卡模式的容器只有 2GB 内存和半个 CPU 核：上传、装依赖、下载模型、编译都能做，但搜索服务（要 6GB 内存）
# 和判分用的向量模型起不来。脚本会检查实际可用的内存，不够 12GB 时跳过第 4 步的启动和第 5、6 步里需要它们的部分，
# 并提示开显卡后重跑。重跑时已经做完的步骤会跳过。
#
# 可选的环境变量：PY（默认优先用 /root/miniconda3/bin/python，其次 python3）、SKIP_4B=1（先不下载 Qwen3-4B）、
#                 PIP_INDEX（pip 的镜像地址）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ -z "${PY:-}" ]; then
  if [ -x /root/miniconda3/bin/python ]; then PY=/root/miniconda3/bin/python; else PY=python3; fi
fi
step() { echo; echo "===== $1 ====="; }
# 这个进程实际能用多少内存（GB）：取"容器的内存上限"和"机器当前可用内存"里小的那个。
# 容器的上限要沿着 cgroup 的层级一路往上看：自己这一层写着 max（不限）时，上面某一层可能有限制。
# 两样都读不到才按"够用"处理。
MEM_GB=$("$PY" - <<'PYEOF'
import os
limits = []
def read(path):
    try:
        v = open(path).read().strip()
        return None if v in ("", "max") else int(v)
    except (OSError, ValueError):
        return None
try:                                             # cgroup v2：/proc/self/cgroup 里是 "0::/路径"
    rel = [l.strip().split("::", 1)[1] for l in open("/proc/self/cgroup") if l.startswith("0::")]
except OSError:
    rel = []
path = "/sys/fs/cgroup" + (rel[0] if rel else "")
while path.startswith("/sys/fs/cgroup"):
    v = read(os.path.join(path, "memory.max"))
    if v is not None:
        limits.append(v)
    if path == "/sys/fs/cgroup":
        break
    path = os.path.dirname(path)
v1 = read("/sys/fs/cgroup/memory/memory.limit_in_bytes")      # cgroup v1
if v1 is not None and v1 < 1 << 60:
    limits.append(v1)
try:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            limits.append(int(line.split()[1]) * 1024)
except OSError:
    pass
print(min(limits) // 2**30 if limits else 9999)
PYEOF
)
ENOUGH_MEM=1; [ "$MEM_GB" -lt 12 ] && ENOUGH_MEM=0
JAVA_BIN="${JAVA_BIN:-java}"
[ -x "$(dirname "$PY")/java" ] && JAVA_BIN="$(dirname "$PY")/java" && export PATH="$(dirname "$PY"):$PATH"

step "1. 检查环境"
"$PY" -c "import sys; assert sys.version_info >= (3, 10), '需要 Python 3.10 及以上'; print('Python', sys.version.split()[0])"
df -h "$ROOT" | tail -1 | awk '{print "项目所在磁盘剩余:", $4}'
echo "可用内存: ${MEM_GB} GB$([ "$ENOUGH_MEM" = 0 ] && echo "（不足 12GB：需要大内存的步骤会跳过）")"
if "$JAVA_BIN" -version 2>&1 | grep -q 'version "\(2[1-9]\|[3-9][0-9]\)'; then
  "$JAVA_BIN" -version 2>&1 | head -1
else
  echo "没有找到 21 及以上版本的 Java（搜索服务需要）。可以用 conda 安装：conda install -y -c conda-forge openjdk=21"
  exit 1
fi

step "2. 安装 Python 依赖"
PIP_ARGS=()
[ -n "${PIP_INDEX:-}" ] && PIP_ARGS+=(-i "$PIP_INDEX")
"$PY" -m pip install -q ${PIP_ARGS[@]+"${PIP_ARGS[@]}"} -r requirements-train.txt sentence-transformers pandas pyarrow pytest
"$PY" -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| 显卡数', torch.cuda.device_count())"

step "3. 下载模型（ModelScope）"
mkdir -p models
# 每次都调用下载脚本：它会按大小和 SHA-256 逐个核对，已经下完的文件直接跳过。
# 不能只看 config.json 在不在——它最小、最先下完，大文件下到一半断了的话它也在。
mkdir -p data/logs
fetch() {      # fetch <ModelScope 上的名字> <本地目录>
  local log="data/logs/download_$(basename "$2").log"
  "$PY" scripts/download_modelscope.py --model "$1" --out "$2" > "$log" 2>&1 || { tail -5 "$log"; echo "下载 $1 失败，完整日志在 ${log}。重跑这个脚本会接着下。"; exit 1; }
  head -1 "$log"; tail -1 "$log"
}
fetch Qwen/Qwen3-Embedding-0.6B models/Qwen3-Embedding-0.6B
if [ -z "${SKIP_4B:-}" ]; then
  fetch Qwen/Qwen3-4B models/Qwen3-4B
fi
du -sh models/* | sed 's/^/  /'

step "4. 编译并启动搜索服务"
# 每次都调用编译脚本：源码和 jar 没变时它自己会跳过。只看 .class 在不在的话，源码更新之后还会接着跑旧代码
bash search_service/build.sh
mkdir -p data/logs
# 判断"搜索服务在运行"的标准：/health 返回 200（-f：503 之类算失败），而且回答经 check_service.py 核对：
# 服务名对、商品数是正整数。只看端口通不通、或者回答里有没有 docs 这个词，旧版服务、别的程序、坏掉的索引都会被当成可用
search_ok() { curl -fsS -m 3 "http://127.0.0.1:5631/health" 2>/dev/null | "$PY" scripts/check_service.py search >/dev/null 2>&1; }
if [ "$ENOUGH_MEM" = 1 ]; then
  if ! search_ok; then
    if curl -s -m 3 -o /dev/null "http://127.0.0.1:5631/"; then
      echo "5631 端口上有一个服务，但不是最新版的搜索服务（没有 /health 接口，或者没在正常回答）。"
      echo "先把它停掉再重跑这个脚本：pkill -f FastSearchServer"
      exit 1
    fi
    nohup bash search_service/run.sh > data/logs/search_server.log 2>&1 &
    SEARCH_PID=$!
    for _ in $(seq 1 180); do
      search_ok && break
      kill -0 "$SEARCH_PID" 2>/dev/null || { echo "搜索服务启动后退出了："; tail -5 data/logs/search_server.log; exit 1; }
      sleep 1
    done
  fi
  search_ok || { echo "搜索服务没有启动成功，看 data/logs/search_server.log"; exit 1; }
  echo "搜索服务在运行：http://127.0.0.1:5631，索引里有 $(curl -fsS -m 3 http://127.0.0.1:5631/health | "$PY" scripts/check_service.py search) 个商品"
else
  echo "已编译。内存不够，搜索服务留到开显卡之后再启动。"
fi

step "5. 自检"
export TOKENIZERS_PARALLELISM=false
"$PY" -m pytest tests -q 2>&1 | tail -3
"$PY" -m shopsearch.advantage_torch
TOK=models/Qwen3-4B; [ -f "$TOK/config.json" ] || TOK=models/Qwen3-Embedding-0.6B
"$PY" scripts/train_sft.py --model "$TOK" --train data/teacher/sft.jsonl data/teacher_topup/sft.jsonl --out runs/_check --dry-run
if [ "$ENOUGH_MEM" = 1 ]; then
  rm -rf runs/_check_oracle
  "$PY" scripts/eval_student.py --tasks data/tasks/tasks.dev.clean.jsonl --out runs/_check_oracle --policy oracle --limit 30 \
    --threads 4 --embedding-model models/Qwen3-Embedding-0.6B | tail -8
  rm -rf runs/_check_oracle
else
  echo "跳过：用脚本策略做题的检查需要搜索服务和向量模型，留到开显卡之后。"
fi

step "6. 导出 RL 数据的 dev 部分"
"$PY" scripts/export_rl_data.py --tasks data/tasks/tasks.dev.clean.jsonl --out data/rl/dev.parquet --limit 64 --tokenizer "$TOK"

echo
if [ "$ENOUGH_MEM" = 0 ]; then
  echo "无卡模式下能做的都做完了。开显卡之后再运行一次这个脚本，它会补上搜索服务的启动和做题检查，然后才开始训练。"
fi
echo "接下来需要显卡："
echo "  第一阶段 SFT：bash scripts/run_sft_e1a.sh"
echo "还需要手动安装（版本要和服务器的 CUDA 匹配，装之前先看 third_party/verl-tool/README.md）："
echo "  vLLM，用来给 eval_student.py 提供小模型的推理服务"
echo "  verl-tool：pip install -e third_party/verl-tool/verl && pip install -e third_party/verl-tool，"
echo "            然后运行 $PY rl/install_into_verl_tool.py third_party/verl-tool"
