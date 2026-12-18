#!/bin/bash
# RL 训练：A 组（GRPO 对照）和 B 组（Bi-level GAE + GCA）共用这一个脚本。方案 v1.1 第 6 节。
#
#     GROUP=A SEED=1 bash rl/run_rl.sh          A 组，种子 1
#     GROUP=B SEED=1 bash rl/run_rl.sh          B 组，种子 1
#     GROUP=B SEED=1 STEPS=10 bash rl/run_rl.sh 冒烟：只跑 10 步
#
# !!! 这个脚本还没有在服务器上跑过。参数名都对照 verl-tool（提交 383d4b1）的示例脚本和配置文件核过，
# !!! 但显存、每步耗时、几个标了"待冒烟确定"的取值，都要按方案第 9 节步骤 4 的冒烟结果调整。
#
# 开跑前要准备好：
#   1. verl-tool 已安装，并运行过 python3 rl/install_into_verl_tool.py <verl-tool 目录>
#   2. 搜索服务在运行（search_service/run.sh，默认 127.0.0.1:5631），而且是带 /health 接口的新版
#   3. 训练数据：python3 scripts/export_rl_data.py ... --out data/rl/train.parquet（和一小份 data/rl/dev.parquet）
#   4. 起点权重 INIT（第二阶段 SFT 存下的目录，例如 runs/e1b/epoch_2）
#
# 环境变量：
#   GROUP      A 或 B（必填）
#   SEED       随机种子，1 或 2（必填）。两组用同一个种子时，题目顺序相同
#   INIT       起点权重目录（必填）
#   REF        KL 项的参照模型（默认和 INIT 相同）。从中途存下的权重接着训练时用：INIT 给那份中途的权重，
#              REF 仍然给最初的起点，这样 KL 约束的还是"别离最初的模型太远"，和不中断时一样
#   DATA_SEED  题目洗牌用的种子（默认和 SEED 相同）。接着训练时换一个：用同一个的话，题目会按和上一段完全相同的
#              顺序再出一遍
#   VERL_TOOL  verl-tool 的目录（默认 third_party/verl-tool）
#   CRITIC     B 组 critic 的初始权重（默认和 INIT 相同；显存不够时换成 Qwen3-1.7B 的目录）
#   STEPS      更新 actor 的步数（默认 150）。B 组在这之前还有 CRITIC_ONLY_STEPS 步只训练 critic，所以 B 组实际跑
#              STEPS+CRITIC_ONLY_STEPS 步，两组 actor 被更新的次数相同；多出来的是 B 组的额外开销，报告里单独列
#   CRITIC_ONLY_STEPS  B 组开头只训练 critic 的步数（默认 15）。冒烟时设成 1，这样几步之内就能走到 actor 的更新
#   SAVE_FREQ  每多少步存一次权重（默认 50）。最后一步框架一定会存。注意 B 组的步数里含只训练 critic 的那几步：
#              它第 50 步的权重，actor 只更新了 35 次，和 A 组第 50 步的不是同一个进度；两组能直接比的是最后一份
#   REWARD_DEVICE / OPT_OFFLOAD / PPO_TOKENS   内存和显存的三个开关，见脚本里的说明
#   FUSED      算对数概率时分块算、不占整张词表大小的显存（默认 True）
#   VLLM_MEM   采样用的 vLLM 占每张显卡显存的比例（默认 0.5）。更新参数时 vLLM 会休眠让出显存，见下面的说明
#   MAX_INFRA_FAIL  一步里容忍多大比例的轨迹因为基础设施故障作废（默认 0）。作废的轨迹先在采样时重采，这里管的是重采后仍作废的
#   EXPECT_DOCS     搜索索引里应当有多少个商品（可选）。给了就核对，防止连到另一份索引上
#   N_GPUS     显卡数（默认 2）
#   EMB        判分用的向量模型目录（默认 models/Qwen3-Embedding-0.6B）
# 路径可以写相对路径（相对于运行这个脚本时所在的目录），脚本会先换成绝对路径再用。
#
# 不支持断点续训：检查点里只存推理用的权重（每份约 16GB），不存优化器状态——连同优化器一起存，一份要 50GB 以上，
# 数据盘放不下。中途失败就换一个 OUT 从头跑；150 步的量级重跑得起。
#
# 冒烟要覆盖到的（方案第 9 节步骤 4）：A 组至少完成 2 次 actor 更新；B 组用 CRITIC_ONLY_STEPS=1 STEPS=3 跑过 critic 预热、
# 进入 actor 更新。第一次更新才会分配优化器的状态，显存峰值在第二次更新才稳定，只跑 1 步看不出会不会爆显存。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
abspath() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
GROUP="${GROUP:?要给 GROUP=A 或 GROUP=B}"
SEED="${SEED:?要给 SEED，例如 SEED=1}"
INIT="$(abspath "${INIT:?要给 INIT=起点权重的目录}")"
VERL_TOOL="$(abspath "${VERL_TOOL:-$ROOT/third_party/verl-tool}")"
CRITIC="$(abspath "${CRITIC:-$INIT}")"
REF="$(abspath "${REF:-$INIT}")"
DATA_SEED="${DATA_SEED:-$SEED}"
STEPS="${STEPS:-150}"
N_GPUS="${N_GPUS:-2}"
EMB="$(abspath "${EMB:-$ROOT/models/Qwen3-Embedding-0.6B}")"
SEARCH_URL="${SHOP_SEARCH_URL:-http://127.0.0.1:5631}"
TRAIN="$(abspath "${TRAIN:-$ROOT/data/rl/train.parquet}")"
DEV="$(abspath "${DEV:-$ROOT/data/rl/dev.parquet}")"
RUN="group${GROUP}_seed${SEED}"
OUT="$(abspath "${OUT:-$ROOT/runs/rl/$RUN}")"

# ---- 两组完全相同的设置（方案 6.1 节）
BATCH_TASKS=32            # 每步 32 道题
N_PER_TASK=4              # 每题 4 遍，共 128 条轨迹
MINI_BATCH_TASKS=8        # 每步更新 4 次，每次 8 道题的 32 条轨迹。方案没有规定，待冒烟确定
LR=1e-6
KL_COEF=0.01              # 对参考模型的 KL，作为损失项，不放进奖励
CLIP_LOW=0.2
CLIP_HIGH=0.28
TEMPERATURE=1.0
MAX_PROMPT=3072           # 开头最长 2,211 tokens（export_rl_data.py 统计的）
MAX_RESPONSE=13312        # 开头 + 回复 = 16,384，与 SFT 的上下文上限相同
MAX_ACTION=768            # 单轮输出上限
MAX_OBS=4096              # 单次工具返回的上限；我们的工具返回远小于它，不应该触发截断
MAX_TURNS=16              # 框架的轮数上限。真正的上限由环境管（12 次工具调用加 1 次提交），这里只要比它大
# 采样时让 vLLM 把每个 token 的对数概率也带回来（+actor_rollout_ref.agent.logprobs=True）。训练本身不用它（PPO 用的是
# actor 自己重算的那一份），但框架每一步会比较两者（日志里的 training/rollout_probs_diff_*）：差得多说明"采样用的模型"
# 和"训练算梯度的模型"看到的不是同一个东西（权重没同步、位置编码或拼接方式不一致等）。
# 不开的话采样那一份全是 0，这个指标恒为"1 减去 actor 的概率"，没有意义（第一次冒烟时均值 0.087 就是这么来的）。
SAVE_FREQ="${SAVE_FREQ:-50}"   # 每 50 步存一次权重（第 50、100、150 步），用 eval_student.py 在 dev 上测
# ACTOR_SAVE：每次存盘存什么。hf_model（默认）：直接存成能评测的 HuggingFace 目录，存的时候内存临时多占约 31GB；
#   shards：只存每张卡自己那一半参数（model_world_size_2_rank_{0,1}.pt），训练结束后用 scripts/merge_fsdp_ckpt.sh 合并成
#   HuggingFace 目录再评测。B 组的常驻内存比 A 组高约 15GB（多一个 critic），用 hf_model 存盘会超过内存上限被杀，要用 shards。
ACTOR_SAVE="${ACTOR_SAVE:-hf_model}"
case "$ACTOR_SAVE" in
  hf_model) ACTOR_SAVE_CONTENTS="['hf_model']" ;;
  shards)   ACTOR_SAVE_CONTENTS="['model']" ;;
  *) echo "ACTOR_SAVE 只能是 hf_model 或 shards"; exit 1 ;;
esac
# vLLM 采样时占每张显卡的比例。对照框架源码（verl/third_party/vllm/__init__.py、fsdp_workers.py）：采样结束后框架让 vLLM
# "休眠"（vllm>=0.8.5 时是第 2 级：权重和 KV 缓存都从显卡上放掉），参数更新期间显卡基本全归 actor / critic；
# 采样期间 actor 的参数和优化器状态则在内存里（param_offload / optimizer_offload）。所以这个比例只决定采样时
# KV 缓存有多大（并发能开多高），不影响更新时的显存峰值。早先按"两者同时在卡上"估的 0.35 太保守，KV 缓存只够
# 几条轨迹同时跑。这个值仍要在冒烟时确认（第九轮审核 Gemini 的推断，没有实测过）。
# （优化器状态留在显卡上之后，采样时每张卡已经有约 16GB 被它占着，所以从 0.6 调到 0.5。）
# （VLLM_MEM 的默认值要等 PARAM_OFFLOAD 定了才能定，见下面。）
TOOL_TIMEOUT=120          # 框架等一次工具调用的时间（秒）。要大于环境里搜索请求的总耗时上限（约 60 秒），否则这边重发时那边还在跑
MAX_INFRA_FAIL="${MAX_INFRA_FAIL:-0}"   # 一步里重采之后仍然作废的轨迹超过这个比例就停下。默认 0：一条都不容忍（原因见 shop_reward.py 开头）

# 算每个 token 的对数概率时不把整张"词表大小 × token 数"的表放进显存，而是分块算（框架的 use_fused_kernels）。
# 不开的话，一个小批 16K tokens 的那张表就有 4.6GiB，反向传播时还要再来几份：2026-12-07 第一次冒烟就是在这里爆的显存
# （actor 进程已经占了 38.8GiB，再要 3.95GiB 时不够）。算出来的数值和不分块时相同。
FUSED="${FUSED:-True}"
# 下面三项是 2026-12-07 冒烟时按实测定的。当时的情况：容器内存上限 144GB，存权重时两个训练进程合计占到约 125GB，
# 被 Ray 的内存保护杀掉；actor 更新时两张卡分别到 48.5GB 和 47GB，贴着 47.4GB 的上限。
#   REWARD_DEVICE  判分用的向量模型放哪里。auto 会落到第 0 张卡上（两个判分进程各占约 3.2GB），正好挤占 actor 更新的显存，
#                  所以默认放 CPU（多线程，见 shop_reward.py）。
#   OPT_OFFLOAD    不采样的时候要不要把 actor 的优化器状态（约 32GB）挪到内存里。默认不挪：它在更新时本来就在显卡上，
#                  采样时留在显卡上只是让 vLLM 少用一些（所以 VLLM_MEM 相应调低），换来内存少占 32GB。
#   PPO_TOKENS     更新时一个小批最多多少 tokens。不能小于单条轨迹的长度上限（开头 + 回复 = 16384）：框架会直接断言失败
#                  （试过 8192）。所以想靠它省显存，只能同时把 MAX_RESPONSE 调小。
REWARD_DEVICE="${REWARD_DEVICE:-cpu}"
#   PARAM_OFFLOAD  不采样的时候要不要把 actor 的权重（约 16GB）挪到内存里。A 组挪（冒烟就是这样通过的）；
#                  B 组默认不挪：B 组多一个 critic，存权重时内存超过了容器的 144GB 上限，进程被系统杀掉
#                  （2026-12-07 B 组冒烟，5 步都跑完了，死在最后的存盘上）。不挪的代价是采样时每张卡多占 8GB，
#                  所以 B 组的 VLLM_MEM 相应调到 0.4。这只影响采样的速度，不影响训练结果。
# 17:05 补充：B 组用这个设置跑通了存盘，但内存峰值仍到 143GB（两个训练进程 68 + 37GB，两个判分进程各约 11GB）。
# A 组没有 critic，但权重挪进内存的话也在同一水平，长跑中某次存盘很可能出事，所以两组都默认不挪。
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
if [ -z "${VLLM_MEM:-}" ]; then
  if [ "$PARAM_OFFLOAD" = "False" ]; then VLLM_MEM=0.4; else VLLM_MEM=0.5; fi
fi
OPT_OFFLOAD="${OPT_OFFLOAD:-False}"
PPO_TOKENS="${PPO_TOKENS:-16384}"
CRITIC_ONLY_STEPS="${CRITIC_ONLY_STEPS:-15}"      # B 组开头只训练 critic 的步数（方案 6.3 节）
case "$GROUP" in
  # A 组用 shop_grpo：就是框架自带的 GRPO（调用同一个函数），只多一步"先剔掉基础设施故障作废的轨迹"
  A) ADV=shop_grpo;     USE_CRITIC=False; WARMUP=0;  TOTAL_STEPS=$STEPS ;;
  # 框架的步数从 1 数起，判断条件是"critic_warmup <= 当前步数"才更新 actor。
  # 要让第 1..15 步只训练 critic，critic_warmup 得设成 16；总步数相应加 15，actor 仍然更新 STEPS 次，和 A 组一样多。
  B) ADV=bi_level_gae;  USE_CRITIC=True;  WARMUP=$((CRITIC_ONLY_STEPS + 1)); TOTAL_STEPS=$((STEPS + CRITIC_ONLY_STEPS)) ;;
  *) echo "GROUP 只能是 A 或 B"; exit 1 ;;
esac

for path in "$VERL_TOOL/verl_tool/servers/tools/shop_env.py" "$TRAIN" "$DEV" "$INIT/config.json" "$CRITIC/config.json" "$REF/config.json" "$EMB"; do
  [ -e "$path" ] || { echo "找不到 ${path}。见本脚本开头的准备事项。"; exit 1; }
done
# 起点权重在 transformers 4.x 下会不会读错（5.x 存的目录里 rope_theta 的位置变了，4.x 读成默认值，不报错）
for ckpt in "$INIT" "$CRITIC" "$REF"; do
  PROBLEM="$(SHOPSEARCH_CKPT="$ckpt" python3 -c 'import os, sys; sys.path.insert(0, sys.argv[1]); from shopsearch.checkpoint_meta import checkpoint_problem; print(checkpoint_problem(os.environ["SHOPSEARCH_CKPT"]))' "$ROOT")"
  [ -z "$PROBLEM" ] || { echo "${ckpt} 不能直接用：${PROBLEM}。先运行 python3 scripts/fix_checkpoint_meta.py --source <起点模型目录> ${ckpt}"; exit 1; }
done
python3 "$ROOT/rl/install_into_verl_tool.py" "$VERL_TOOL" --check >/dev/null || { echo "verl-tool 里的 ShopSearch 文件或补丁不是最新的，先运行 python3 rl/install_into_verl_tool.py $VERL_TOOL"; exit 1; }
# 搜索服务：要 HTTP 200（-f：503 之类算失败），而且回答得是我们的搜索服务给的：服务名对、商品数是正整数
# （给了 EXPECT_DOCS 时还要正好等于它）。只看"端口上有东西在听"或"回答里有 docs 这个词"都不够
CHECK_ARGS=(search); [ -n "${EXPECT_DOCS:-}" ] && CHECK_ARGS+=(--docs "$EXPECT_DOCS")
if ! SEARCH_DOCS="$(curl -fsS -m 5 "$SEARCH_URL/health" 2>/dev/null | python3 "$ROOT/scripts/check_service.py" "${CHECK_ARGS[@]}" 2>&1)"; then
  echo "搜索服务 ${SEARCH_URL} 不可用：${SEARCH_DOCS:-没有回答}"
  echo "用 bash search_service/run.sh 启动最新版的搜索服务。"; exit 1
fi
[ -e "$OUT" ] && { echo "${OUT} 已经存在。不支持续训：换一个 OUT，或先把它改名。"; exit 1; }
if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
  # 接到一个已经在跑的 Ray 上时，下面 export 的环境变量传不到它的工作进程里（找不到 shopsearch 包，或者连到别的搜索服务）
  echo "这台机器上已经有一个 Ray 在运行。先 ray stop，让训练自己启动 Ray。"; exit 1
fi
# 磁盘：每份检查点是 32 位的推理权重，约为起点权重（16 位）的 2 倍。放不下就不开跑，免得跑到一半写盘失败。
# 份数：每 SAVE_FREQ 步一份，最后一步一定存，所以是"总步数 ÷ 间隔"向上取整。
# critic 的权重不存（见下面 N_CRITIC 的说明）。
mkdir -p "$(dirname "$OUT")"
# 现在就把输出目录占住。不带 -p 的 mkdir 是原子的：两个启动脚本同时走到这里时，只有一个能建成，另一个退出。
# （上面那句"已经存在"只是为了早点给出明白的提示；真正保证只有一个训练写这个目录的是这一句。）
mkdir "$OUT" 2>/dev/null || { echo "${OUT} 刚刚被另一个训练占用了（或者建不出来）。换一个 OUT。"; exit 1; }
N_SAVES=$(( (TOTAL_STEPS + SAVE_FREQ - 1) / SAVE_FREQ ))
N_CRITIC=0                # critic 的权重不存：不支持续训，评测也只用 actor，存了只是每次多写 16GB
NEED_GB=$(python3 -c 'import os, sys
size = lambda d: sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / 2**30
print(int(int(sys.argv[3]) * 2 * size(sys.argv[1]) + int(sys.argv[4]) * 2 * size(sys.argv[2]) + 10))' "$INIT" "$CRITIC" "$N_SAVES" "$N_CRITIC")
FREE_GB=$(df -Pk "$(dirname "$OUT")" | awk 'NR==2 {print int($4 / 1048576)}')
if [ "$FREE_GB" -lt "$NEED_GB" ] && [ -z "${SKIP_DISK_CHECK:-}" ]; then
  echo "磁盘空间不够：这次训练要存 ${N_SAVES} 份 actor 检查点，估计需要 ${NEED_GB}GB，$(dirname "$OUT") 所在磁盘只剩 ${FREE_GB}GB。"
  echo "清理旧的检查点、调大 SAVE_FREQ，或确认估计偏高时加 SKIP_DISK_CHECK=1。"
  rmdir "$OUT" 2>/dev/null     # 是我们自己刚建的空目录：还回去，免得下次被"已经存在"挡住
  exit 1
fi

export SHOPSEARCH_ROOT="$ROOT" SHOP_SEARCH_URL="$SEARCH_URL" SHOP_MAX_TOOL_CALLS=12
export VERL_RUN_ID="$RUN" VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
# 不能设 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True：vLLM 的休眠功能用自己的显存池，和它不兼容，
# 引擎启动时直接断言失败（2026-12-07 冒烟时实测）。环境里带着这个设置时在这里去掉。
case "${PYTORCH_CUDA_ALLOC_CONF:-}" in *expandable_segments:True*) unset PYTORCH_CUDA_ALLOC_CONF ;; esac
# transformers 5.x 默认会从 Hugging Face Hub 下载"加速内核"；离线时加载模型会直接报错。框架的进程先于 shopsearch 导入 transformers，
# 所以在这里设（Ray 的工作进程继承这里的环境变量）。原因见 shopsearch/__init__.py
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
# 判分进程里有两百多个线程，glibc 默认给每个线程单独开一块内存池（每块 64MB），用过的内存还不回系统：
# A 组第一次正式训练里，两个判分进程各自从 10GB 涨到 17GB（其中约 12GB 在这种内存池里），整机的常驻内存
# 在前 5.5 小时从 70GB 涨到 92GB，到训练题全部过完一遍（约第 45 步）才停住。限制内存池的个数可以省下这一块，
# B 组多一个 critic，更需要这点余量。Ray 的工作进程继承这里的环境变量。
# 这个设置还没有在真实训练里验证过：第一次带着它跑时，看 gpu_mem.log 里 ray::RewardMana 的 rss_gb 是不是低于 17。
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"
cd "$VERL_TOOL"

# 动作结束符要写在文件里传给框架（它不能在命令行参数里带尖括号）
STOP_FILE="$OUT/action_stop_tokens.txt"
printf '%s' '</tool_call>' > "$STOP_FILE"
# 我们的采样循环（工具请求失败不抛异常、作废的轨迹重采）。框架只自动登记它自带的几个，别的要靠这个文件告诉它类在哪里
AGENT_FILE="$OUT/agent_loops.yaml"
printf '%s\n' '- name: shop_agent' '  _target_: verl_tool.agent_loop.shop_agent_loop.ShopAgentLoop' > "$AGENT_FILE"

# ---- 两个子进程（工具服务、训练）各自放进单独的会话（也就是单独的进程组），退出时按组收掉，连同它们的子进程。
# 只给这个脚本发 SIGTERM（例如从别的终端 kill）时也要收：否则训练进程会留在后台继续占着显卡。
# 训练进程自己异常退出时也要收：它启动的 Ray、vLLM 子进程可能还活着。所以进程号一直留着，到退出清理完才算完。
TOOL_PID=""; TRAINER_PID=""
# 用数组当命令前缀，而不是包一层函数：把函数放到后台运行时 $! 是外面那层子 shell 的进程号，杀掉它，真正的进程还活着。
# 没有 setsid 命令的系统（macOS）用 Python 做同样的事
if command -v setsid >/dev/null 2>&1; then LAUNCH=(setsid)
else LAUNCH=(python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])'); fi
group_alive() { kill -0 -- "-$1" 2>/dev/null || kill -0 "$1" 2>/dev/null; }
# 同一个会话里还有没有进程。我们启动的训练进程是会话的头（setsid），它和它的所有后代都在这个会话里。
# 只看进程组是不够的：Ray 的工作进程各自另起进程组，训练进程自己出错退出之后它们还活着、还占着显卡
# （2026-12-07 冒烟时实测：两个 ray::WorkerDict 留了下来，各占 8.7GB 显存）。
session_alive() { command -v pgrep >/dev/null 2>&1 && pgrep -s "$1" >/dev/null 2>&1; }
tree_alive() { group_alive "$1" || session_alive "$1"; }
stop_tree() {       # stop_tree <进程号> <等几秒>：先客气地终止整个进程组和整个会话，过时不退再强杀
  local pid="$1" grace="$2"
  [ -n "$pid" ] || return 0
  tree_alive "$pid" || return 0
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  command -v pkill >/dev/null 2>&1 && pkill -TERM -s "$pid" 2>/dev/null || true
  for _ in $(seq 1 "$grace"); do tree_alive "$pid" || return 0; sleep 1; done
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  command -v pkill >/dev/null 2>&1 && pkill -KILL -s "$pid" 2>/dev/null || true
}
MON_PID=""
cleanup() {
  local code=$?
  trap - EXIT
  trap '' INT TERM                           # 收尾期间再来的停止信号不理会，否则收尾被打断，占着显卡的进程就留下了
  # 监视进程可能早就自己退出了：kill 失败不能让收尾中止（这个脚本开着 set -e；早先这里一失败，下面两个 stop_tree 就不执行了）
  if [ -n "$MON_PID" ]; then
    pkill -P "$MON_PID" 2>/dev/null || true
    kill "$MON_PID" 2>/dev/null || true
  fi
  stop_tree "$TRAINER_PID" 30
  stop_tree "$TOOL_PID" 10
  exit "$code"
}
trap cleanup EXIT
trap 'echo "收到停止信号，正在结束训练和工具服务……"; exit 130' INT TERM

# 每 10 秒记一次各张显卡、各个进程占了多少显存：爆显存之后靠它看当时卡上都有谁
if command -v nvidia-smi >/dev/null 2>&1; then
  ( set +e +o pipefail                       # 监视是尽力而为：nvidia-smi 偶尔返回非零不能让它退出
    while true; do
      echo "== $(date +%T)"
      nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader 2>/dev/null | cut -c1-120
      # 内存：容器已用多少（cgroup），以及占得最多的三个进程。容器上限 144GB，Ray 在 95% 时开始杀进程
      echo "ram_gb $(awk '{printf "%.1f", $1 / 2^30}' /sys/fs/cgroup/memory.current 2>/dev/null || awk '{printf "%.1f", $1 / 2^30}' /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null)"
      # ram_gb 里包含文件缓存（刚写完 17GB 权重时会多出一大块，系统需要时会自动让出来）。
      # ram_held_gb 只算让不出来的部分：进程自己的内存（anon）加共享内存（shmem），这才是离上限还有多远
      awk '$1 == "anon" || $1 == "shmem" {s += $2} END {if (s) printf "ram_held_gb %.1f\n", s / 2^30}' /sys/fs/cgroup/memory.stat 2>/dev/null
      ps -eo rss,comm --sort=-rss 2>/dev/null | awk 'NR > 1 && NR <= 4 {printf "rss_gb %.1f %s\n", $1 / 2^20, $2}'
      sleep 10
    done ) > "$OUT/gpu_mem.log" 2>&1 &
  MON_PID=$!
fi

HOST=127.0.0.1
PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
# --tool_type 只写 shop_env：框架的 finish 工具（轨迹结束时通知各工具清理状态）总是会自动加载（tool_server.py 的
# _initialize_tools）。写成 "shop_env,finish" 反而启动不了：命令行解析器（fire）把带逗号的值变成元组，
# serve.py 把它存进环境变量时报 TypeError（2026-12-07 冒烟时实测）。
"${LAUNCH[@]}" python3 -m verl_tool.servers.serve --host "$HOST" --port "$PORT" --tool_type shop_env --workers_per_tool 8 \
  > "$OUT/tool_server.log" 2>&1 &
TOOL_PID=$!
# 就绪的标准：进程还活着、/health 返回 200（-f：503 之类算失败），再加下面的试探请求。
# 只看 /health 不够：对外的是一层路由，它的 /health 只说明路由自己活着；后面的工作进程即使工具初始化失败也照样报健康
READY=""
for _ in $(seq 1 90); do
  kill -0 "$TOOL_PID" 2>/dev/null || { echo "工具服务启动后退出了，看 $OUT/tool_server.log"; exit 1; }
  if curl -fsS -m 2 -o /dev/null "http://$HOST:$PORT/health" 2>/dev/null; then READY=1; break; fi
  sleep 1
done
[ -n "$READY" ] || { echo "工具服务没有就绪（90 秒内 /health 没有返回 200），看 $OUT/tool_server.log"; exit 1; }
# 试探：发一条格式不对的动作，环境应当回"第 0 步无效调用、轨迹没有结束"。由 check_service.py 核对整个回答，
# 不是只看里面有没有某个词。回不来或对不上，说明"路由 → 工作进程 → shop_env 工具"这条路不通，或者端口上是别的服务。
# 路由按轨迹编号把请求分给后面的工作进程，所以用 16 个不同的编号各试一次，尽量让每个工作进程都被试到
for i in $(seq 1 16); do
  if ! PROBE="$(curl -fsS -m 20 -H 'Content-Type: application/json' -X POST "http://$HOST:$PORT/get_observation" \
    -d "{\"trajectory_ids\":[\"__probe_${i}__\"],\"actions\":[\"<tool_call>not json</tool_call>\"],\"extra_fields\":[{\"shop_turn\":0}]}" 2>/dev/null \
    | python3 "$ROOT/scripts/check_service.py" tool 2>&1)"; then
    echo "工具服务的试探请求没有得到预期的回答：${PROBE:-没有回答}。看 ${OUT}/tool_server.log"; exit 1
  fi
  curl -fsS -m 10 -o /dev/null -H 'Content-Type: application/json' -X POST "http://$HOST:$PORT/get_observation" \
    -d "{\"trajectory_ids\":[\"__probe_${i}__\"],\"actions\":[\"\"],\"finish\":[true],\"is_last_step\":[true]}" 2>/dev/null || true
done
echo "工具服务已启动：http://$HOST:$PORT  组别 $GROUP  种子 $SEED  actor 更新 $STEPS 步（总共 $TOTAL_STEPS 步）  输出 $OUT"
echo "搜索索引 ${SEARCH_DOCS} 个商品；actor 检查点 ${N_SAVES} 份，估计共占 ${NEED_GB}GB（磁盘剩 ${FREE_GB}GB）"

EXTRA=()
if [ "$REF" != "$INIT" ]; then
  # 框架默认拿 actor 的起点当参照；这里单独指定（fsdp_workers.py 里读的是 actor_rollout_ref.ref.model.path，日志里会打印 reference model）
  EXTRA+=("actor_rollout_ref.ref.model={path:\"$REF\"}")
  echo "KL 的参照模型：${REF}（和起点 ${INIT} 不同）；题目洗牌的种子：${DATA_SEED}"
fi
if [ "$GROUP" = "B" ]; then
  # critic 的几项要显式写：它默认跟着 actor 打开"按 token 数动态凑批"，上限是 32,768 tokens，而且默认不去掉补位，
  # 会把好几条 1.6 万 token 的轨迹凑成一批稠密张量送进 4B 模型。这里关掉动态凑批（每次 1 条）、打开去补位。
  # critic 的权重不存：不续训，评测也只用 actor。
  # 判分用的向量模型设备写 auto：框架的奖励进程没有申请显卡，看不到显卡时自动用 CPU。
  EXTRA+=(
    critic.model.path="$CRITIC"
    critic.optim.lr=5e-6
    critic.cliprange_value=0.2
    critic.strategy=fsdp
    critic.ppo_micro_batch_size_per_gpu=1
    critic.use_dynamic_bsz=False
    critic.ppo_max_token_len_per_gpu=16384
    critic.forward_max_token_len_per_gpu=16384
    critic.model.use_remove_padding=True
    critic.checkpoint.save_contents="[]"
    trainer.max_critic_ckpt_to_keep=1
    critic.model.enable_gradient_checkpointing=True
    critic.model.fsdp_config.param_offload=True
    critic.model.fsdp_config.optimizer_offload=True
    +algorithm.bi_level.gamma_turn=1.0
    +algorithm.bi_level.lambda_turn=0.95
    +algorithm.bi_level.lambda_token=1.0
    +algorithm.bi_level.mix=0.75
    +algorithm.bi_level.whiten=True
    +algorithm.bi_level.use_gca="${USE_GCA:-True}"
    +algorithm.bi_level.gca_alpha="${GCA_ALPHA:-0.04}"
    +algorithm.bi_level.gca_require_group_variance=True
  )
fi

PYTHONUNBUFFERED=1 "${LAUNCH[@]}" python3 -m verl_tool.trainer.main_ppo \
  algorithm.adv_estimator=$ADV \
  algorithm.gamma=1.0 \
  algorithm.lam=1.0 \
  algorithm.use_kl_in_reward=False \
  algorithm.kl_ctrl.kl_coef=0 \
  +algorithm.max_infra_fail_share=$MAX_INFRA_FAIL \
  critic.enable=$USE_CRITIC \
  data.train_files="$TRAIN" \
  data.val_files="$DEV" \
  data.train_batch_size=$BATCH_TASKS \
  data.val_batch_size=64 \
  data.max_prompt_length=$MAX_PROMPT \
  data.max_response_length=$MAX_RESPONSE \
  data.truncation=error \
  data.shuffle=True \
  data.seed=$DATA_SEED \
  reward_model.reward_manager=shop_reward \
  reward_model.launch_reward_fn_async=False \
  +reward_model.reward_kwargs.search_url="$SEARCH_URL" \
  +reward_model.reward_kwargs.embedding_model="$EMB" \
  +reward_model.reward_kwargs.embedding_device="$REWARD_DEVICE" \
  actor_rollout_ref.model.path="$INIT" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.use_fused_kernels=$FUSED \
  actor_rollout_ref.actor.optim.lr=$LR \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_TASKS \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_TOKENS \
  actor_rollout_ref.actor.clip_ratio_low=$CLIP_LOW \
  actor_rollout_ref.actor.clip_ratio_high=$CLIP_HIGH \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPT_OFFLOAD \
  actor_rollout_ref.actor.checkpoint.save_contents="$ACTOR_SAVE_CONTENTS" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.agent.enable_agent=True \
  actor_rollout_ref.agent.tool_server_url="http://$HOST:$PORT/get_observation" \
  actor_rollout_ref.agent.max_prompt_length=$MAX_PROMPT \
  actor_rollout_ref.agent.max_start_length=$MAX_PROMPT \
  actor_rollout_ref.agent.max_response_length=$MAX_RESPONSE \
  actor_rollout_ref.agent.max_action_length=$MAX_ACTION \
  actor_rollout_ref.agent.max_obs_length=$MAX_OBS \
  actor_rollout_ref.agent.max_turns=$MAX_TURNS \
  actor_rollout_ref.agent.tool_call_timeout=$TOOL_TIMEOUT \
  actor_rollout_ref.agent.action_stop_tokens="$STOP_FILE" \
  actor_rollout_ref.agent.enable_mtrl=True \
  +actor_rollout_ref.agent.logprobs=True \
  actor_rollout_ref.agent.mtrl_role=user \
  actor_rollout_ref.agent.mask_observations=True \
  actor_rollout_ref.agent.truncate_obs_side=right \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=$N_PER_TASK \
  actor_rollout_ref.rollout.temperature=$TEMPERATURE \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_MEM \
  actor_rollout_ref.rollout.max_num_seqs=128 \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.rollout.agent.default_agent_loop=shop_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_FILE" \
  trainer.critic_warmup=$WARMUP \
  trainer.logger="['console']" \
  trainer.project_name=shopsearch \
  trainer.experiment_name="$RUN" \
  trainer.default_local_dir="$OUT/checkpoints" \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=$N_GPUS \
  trainer.nnodes=1 \
  trainer.save_freq=$SAVE_FREQ \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.total_epochs=1000 \
  trainer.total_training_steps=$TOTAL_STEPS \
  trainer.rollout_data_dir="$OUT/rollouts" \
  ${EXTRA[@]+"${EXTRA[@]}"} > >(tee "$OUT/train.out") 2>&1 &
TRAINER_PID=$!
RC=0
wait "$TRAINER_PID" || RC=$?
# 不清空 TRAINER_PID：训练进程退出后，它启动的子进程可能还在，退出清理时要按进程组一起收
if [ "$RC" -ne 0 ]; then
  echo "训练进程以退出码 $RC 结束，没有正常跑完。日志在 $OUT/train.out，工具服务的日志在 $OUT/tool_server.log。"
  exit "$RC"
fi
echo "训练结束。每一步的轨迹在 $OUT/rollouts，日志在 $OUT/train.out。"
echo "可以直接评测的权重目录是 $OUT/checkpoints/global_step_<步数>/actor/huggingface（配置、分词器、32 位权重都在里面），例如："
echo "  GPU=0 bash scripts/run_eval.sh $OUT/checkpoints/global_step_${TOTAL_STEPS}/actor/huggingface ${RUN}-step${TOTAL_STEPS} $OUT/eval_dev"
