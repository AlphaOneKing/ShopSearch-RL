#!/bin/bash
# 给 RL 训练和小模型评测准备一个单独的 Python 环境：vLLM + verl-tool（自带 verl）。在服务器的项目根目录里运行：
#     bash scripts/setup_rl_env.sh
# 不需要显卡，可以在 SFT 训练的同时做（只用网络、CPU 和磁盘）。可以重复运行，已经装好的会跳过。
#
# 为什么不装进 SFT 用的那个环境（/root/miniconda3）：
#   - vLLM 把 torch、transformers 的版本钉得很死（vLLM 0.11.0 要 torch 2.8.0、transformers 4.x），
#     装进同一个环境会把正在用的 transformers 5.x 换掉，正在跑的训练可能出错，训练脚本的行为也会跟着变；
#   - verl-tool 的依赖里有只能在 Python 3.10 上安装的旧包（pyext），官方说明也是用 3.10。
# 环境默认放在系统盘（/root/envs/rl，约 10GB）：数据盘要留给检查点。
#
# 版本依据（third_party/verl-tool，提交 383d4b1）：pyproject.toml 写的是 vllm<=0.11.0，verl/setup.py 写的是
# vllm>=0.8.5,<=0.11.0，README 说已适配 vllm 0.11.0。
#
# 可选的环境变量：RL_ENV（环境的位置）、PIP_INDEX（pip 镜像，默认清华）、VLLM_VERSION（默认 0.11.0）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ENV="${RL_ENV:-/root/envs/rl}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
VLLM_VERSION="${VLLM_VERSION:-0.11.0}"
VT="third_party/verl-tool"
step() { echo; echo "===== $1 ====="; }

[ -f "$VT/verl/setup.py" ] && [ -f "$VT/pyproject.toml" ] || { echo "找不到 ${VT}（或者里面没有 verl）"; exit 1; }

step "1. 建环境（Python 3.10）"
if [ ! -x "$ENV/bin/python" ]; then
  command -v conda >/dev/null 2>&1 || { echo "找不到 conda。先把 /root/miniconda3/bin 加进 PATH。"; exit 1; }
  conda create -y -q -p "$ENV" python=3.10
fi
"$ENV/bin/python" -c "import sys; assert sys.version_info[:2] == (3, 10), sys.version; print('Python', sys.version.split()[0], '→', sys.prefix)"
PIP=("$ENV/bin/python" -m pip install -q -i "$PIP_INDEX")
"${PIP[@]}" -U pip

step "2. vLLM ${VLLM_VERSION}、verl、verl-tool 和我们自己要用的包"
# 放在同一条 pip 命令里一起解依赖，并用约束文件把三样东西钉住：
#   - transformers 必须是 4.x：verl 0.7.0.dev 还在用 5.x 已经删掉的接口（AutoModelForVision2Seq）。
#     vLLM 0.11.0 只写了下限（>=4.55.2），不加约束 pip 会装最新的 5.x，装完一导入 verl 就报错（2026-12-07 实测）；
#   - torch 用 vLLM 0.11.0 要的 2.8.0，别的包不许把它换掉；
#   - numpy 是 verl 要求的 1.x。
# 分几条命令装的话，后装的包会把先装的依赖升上去，留下互相冲突的版本。
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
printf '%s\n' 'transformers>=4.55.2,<5' 'torch==2.8.0' 'numpy<2.0.0' > "$CONSTRAINTS"
"${PIP[@]}" -c "$CONSTRAINTS" "vllm==${VLLM_VERSION}" 'transformers>=4.55.2,<5' -e "$VT/verl" -e "$VT" \
  datasets sentence-transformers pandas pyarrow pytest

step "2b. flash-attn"
# verl 的 actor、critic 默认用 flash_attention_2，use_remove_padding=True 时还要用它的 bert_padding 工具函数。
# 它不在 verl 的必装依赖里（只在可选的 gpu 那一组），不单独装的话 RL 一启动就报错（第九轮审核 Gemini 指出）。
# 装的是它 GitHub 发布页上的官方预编译包（PyPI 上只有源码，`pip install flash-attn` 其实也是去同一个地址下这个包）。
# 自己下而不让 pip 去下，是因为服务器直连 GitHub 很慢、会断（2026-12-07 实测 9 分钟 3.5MB，pip 直接失败）：
# 这里走 AutoDL 的学术加速（/etc/network_turbo，只在下载这一个文件的子进程里打开），断了能续，下完核对是完整的压缩包。
# 包名里的 cu12 / torch2.8 / cp310 要和这个环境对得上；换了 torch 或 Python 版本要相应改 FLASH_ATTN_WHEEL_NAME。
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.3}"
FLASH_ATTN_WHEEL_NAME="${FLASH_ATTN_WHEEL_NAME:-flash_attn-${FLASH_ATTN_VERSION}+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl}"
WHEEL="${FLASH_ATTN_WHEEL:-/root/wheels/$FLASH_ATTN_WHEEL_NAME}"       # 已经有这个文件就直接用
if ! "$ENV/bin/python" -c "import flash_attn" 2>/dev/null; then
  if [ ! -s "$WHEEL" ]; then
    mkdir -p "$(dirname "$WHEEL")"
    (
      [ -f /etc/network_turbo ] && . /etc/network_turbo >/dev/null 2>&1
      curl -fL --retry 8 --retry-all-errors --retry-delay 3 -m 1800 -C - -sS -o "$WHEEL.part" \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/${FLASH_ATTN_WHEEL_NAME}"
    ) || { echo "下载 flash-attn 的预编译包失败。重跑这个脚本会接着下；也可以手动下好后用 FLASH_ATTN_WHEEL=路径 指给它。"; exit 1; }
    "$ENV/bin/python" -c 'import sys, zipfile; sys.exit(0 if zipfile.ZipFile(sys.argv[1]).testzip() is None else 1)' "$WHEEL.part" \
      || { echo "下载到的 $WHEEL.part 不是完整的包，已删除，重跑这个脚本。"; rm -f "$WHEEL.part"; exit 1; }
    mv "$WHEEL.part" "$WHEEL"
  fi
  "${PIP[@]}" -c "$CONSTRAINTS" "$WHEEL"
fi

step "3. 依赖是否自洽"
# pip check 列出"装着的版本不满足别的包的要求"的情况。有的话停下，不带着不一致的环境往下走
"$ENV/bin/python" -m pip check || { echo "上面这些包的版本互相不满足要求，需要处理后重跑。"; exit 1; }
"$ENV/bin/python" -m pip cache purge >/dev/null 2>&1 || true      # 系统盘只有 30GB，下载缓存不留

step "4. 把 ShopSearch 的工具、奖励和采样循环装进 verl-tool，并打补丁"
"$ENV/bin/python" rl/install_into_verl_tool.py "$VT"
"$ENV/bin/python" rl/install_into_verl_tool.py "$VT" --check

step "5. 核对"
"$ENV/bin/python" - <<'PYEOF'
import importlib.metadata as md
for name in ("torch", "vllm", "transformers", "ray", "tensordict", "numpy", "verl", "verl-tool", "sentence-transformers", "flash-attn"):
    try:
        print(f"  {name:<22}{md.version(name)}")
    except md.PackageNotFoundError:
        print(f"  {name:<22}没有装上")
        raise SystemExit(1)
import torch, transformers
assert transformers.__version__.startswith("4."), "transformers 必须是 4.x"
print("  显卡数", torch.cuda.device_count(), "| CUDA", torch.version.cuda)
import verl, verl_tool  # noqa: F401
from verl.trainer.ppo import core_algos  # noqa: F401
from verl_tool.agent_loop import shop_agent_loop  # noqa: F401
import flash_attn
from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input  # noqa: F401
print("  flash-attn", flash_attn.__version__)
print("  verl、verl_tool 和我们的采样循环可以导入")
PYEOF
echo
echo "装好了。用法：RL 训练和 serve_student.py 都在这个环境里跑，例如"
echo "  export PATH=$ENV/bin:\$PATH"
echo "  python3 scripts/serve_student.py --model-path runs/e1a/epoch_3 --name e1a-epoch3 --port 8000"
