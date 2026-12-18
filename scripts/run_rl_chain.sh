#!/bin/bash
# 筛 RL 题跑完之后自动接着做：挑题 → 导出 RL 训练数据 → 启动一次 RL 训练。在服务器的项目根目录里后台运行：
#     nohup setsid bash scripts/run_rl_chain.sh > data/logs/rl_chain.log 2>&1 < /dev/null &
# 它会一直等到筛题的评测进程结束。下面任何一条不满足就停下、不启动训练，等人来看：
#   - 筛题完整跑完（runs/e1a/rl_filter/run.json 存在）；
#   - 挑出来的题不少于 MIN_TASKS 道（默认 1000；方案的目标是至少 1500）；
#   - 训练数据里开头最长的一条不超过 3072 tokens（rl/run_rl.sh 里的 MAX_PROMPT）。
# 可选的环境变量：GROUP（默认 A）、SEED（默认 1）、INIT（默认 runs/e1a/epoch_3）、FILTER_DIR（默认 runs/e1a/rl_filter）、
#   AFTER      筛题、挑题、导出都做完之后干什么。rl（默认）：启动 RL 训练；shutdown：不训练，关机。
#   SKIP_PREP  设成 1：不等筛题、不挑题、不导出，直接用现成的 data/rl/train.parquet 启动训练（重跑或接着训练时用）。
#   其他变量（OUT、STEPS、REF、DATA_SEED、CRITIC……）原样传给 rl/run_rl.sh。给了 OUT 时，评测的就是那个目录。
#   EVAL_ALSO  ON_DONE=eval_shutdown 时另外要评测的训练目录，写成"目录:名字前缀"，多个用空格分开
#              （例如接着训练时，上一段存下的权重在另一个目录里）。
#   ON_STOP    中途停下（上面三条有一条不满足，或者 RL 训练以非零退出码结束）时干什么。shutdown（默认）：关机，
#              免得显卡空转到早上；none：什么都不做。
#   ON_DONE    RL 正常跑完之后干什么。none（默认）：什么都不做，不关机；shutdown：关机；
#              eval_shutdown：先在 dev 上评测这次存下的全部权重并和基准逐题比较（scripts/eval_rl_run.sh，
#              屏幕输出和汇总表写到 <训练目录>/eval_summary.txt），评完关机。评测失败、或者超过 EVAL_TIMEOUT 秒
#              （默认 10800，即 3 小时）还没完，也照样关机：权重都在盘上，下次开机重跑同一条评测命令会接着做。
#              注意：人手动停掉训练进程也算"以非零退出码结束"，60 秒后会关机。要手动停训练又不想关机，
#              先停这个脚本：pkill -f "[r]un_rl_chain.sh"。
# 关机用的是 AutoDL 容器里的 /usr/bin/shutdown（结束容器，实例关机、停止计费）；数据盘和系统盘的内容都保留。
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export PATH=/root/envs/rl/bin:/root/miniconda3/bin:$PATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
GROUP="${GROUP:-A}"; SEED="${SEED:-1}"; INIT="${INIT:-runs/e1a/epoch_3}"; FILTER_DIR="${FILTER_DIR:-runs/e1a/rl_filter}"
MIN_TASKS="${MIN_TASKS:-1000}"
AFTER="${AFTER:-rl}"; ON_STOP="${ON_STOP:-shutdown}"; ON_DONE="${ON_DONE:-none}"
SHUTDOWN_CMD="${SHUTDOWN_CMD:-/usr/bin/shutdown}"
case "$AFTER" in rl|shutdown) ;; *) echo "AFTER 只能是 rl 或 shutdown"; exit 1 ;; esac
case "$ON_STOP" in shutdown|none) ;; *) echo "ON_STOP 只能是 shutdown 或 none"; exit 1 ;; esac
case "$ON_DONE" in none|shutdown|eval_shutdown) ;; *) echo "ON_DONE 只能是 none、shutdown 或 eval_shutdown"; exit 1 ;; esac
mkdir -p data/logs data/pools data/rl
say() { echo "[chain $(date '+%m-%d %H:%M')] $*"; }
power_off() {     # 先把日志和结果落盘，留一分钟（这期间可以 pkill -f run_rl_chain.sh 取消），再关机
  say "$1：60 秒后关机"
  sync; sleep "${SHUTDOWN_DELAY:-60}"; sync
  if [ -x "$SHUTDOWN_CMD" ]; then "$SHUTDOWN_CMD"; else say "找不到 ${SHUTDOWN_CMD}，没有关机"; fi
}
stop_here() { say "$1"; [ "$ON_STOP" = "shutdown" ] && power_off "中途停下"; exit 1; }
RUN_DIR="${OUT:-runs/rl/group${GROUP}_seed${SEED}}"; RUN_DIR="${RUN_DIR%/}"
FILTER_DIR="${FILTER_DIR%/}"                 # 去掉结尾的斜杠：进程的命令行里写的是不带斜杠的
if [ -n "${SKIP_PREP:-}" ]; then
  [ -f data/rl/train.parquet ] || { say "SKIP_PREP=1 但没有 data/rl/train.parquet。没有做任何事。"; exit 2; }
  N="现成的"
else
# 模式的几处讲究：[r] 让它不会匹配到带着同样字样的外层命令行（例如一条 ssh / bash -c 里同时启动了筛题和这个脚本）；
# 目录名后面必须是空格或行尾，免得 rl_filter 匹配到 rl_filter_other 而永远等下去
filtering() { pgrep -f "[r]un_eval\\.sh .* ${FILTER_DIR}( |\$)" >/dev/null; }
if ! filtering && [ ! -f "$FILTER_DIR/run.json" ]; then
  # 筛题既没在跑、也没跑完：多半是忘了先启动筛题。这不是"半夜出了问题"，不关机，直接退出让人来看
  say "筛题没有在运行，${FILTER_DIR} 里也没有 run.json。先启动（或恢复）筛题，再运行这个脚本。没有做任何事。"
  exit 2
fi
say "等筛题结束（${FILTER_DIR}）"
while filtering; do sleep "${POLL_SECONDS:-60}"; done
[ -f "$FILTER_DIR/run.json" ] || stop_here "筛题没有完整跑完（没有 run.json）。看 data/logs/eval_rl_filter.log，重跑筛题的命令会接着做。"
python3 scripts/filter_rl_tasks.py --per-task "$FILTER_DIR/per_task.jsonl" --candidates data/pools/rl_candidates.ids.txt \
  --out data/pools/rl_train.ids.txt --samples 8 || stop_here "挑题失败"
N=$(wc -l < data/pools/rl_train.ids.txt | tr -d ' ')
[ "$N" -ge "$MIN_TASKS" ] || stop_here "只挑出 ${N} 道题，少于 ${MIN_TASKS}，等人决定（可以放宽到做对 1–7 遍，或从备用池补题）"
python3 scripts/export_rl_data.py --tasks data/tasks/tasks.train.clean.jsonl --task-ids data/pools/rl_train.ids.txt \
  --out data/rl/train.parquet --tokenizer models/Qwen3-4B | tee data/logs/export_rl_train.log || stop_here "导出失败"
LONGEST=$(grep -o '最长 [0-9]*' data/logs/export_rl_train.log | grep -o '[0-9]*' | tail -1)
[ -n "$LONGEST" ] && [ "$LONGEST" -le 3072 ] || stop_here "开头最长 ${LONGEST:-?} tokens，超过 3072（或没读到）"
fi
if [ "$AFTER" = "shutdown" ]; then
  power_off "筛题、挑题、导出都做完了（训练题 ${N} 道），按设定不启动训练"
  exit 0
fi
say "启动 RL：组别 ${GROUP}，种子 ${SEED}，起点 ${INIT}，训练题 ${N} 道，输出 ${RUN_DIR}（跑完之后：${ON_DONE}）"
RC=0
GROUP="$GROUP" SEED="$SEED" INIT="$INIT" bash rl/run_rl.sh || RC=$?
say "RL 结束，退出码 ${RC}"
[ "$RC" -eq 0 ] || stop_here "RL 训练没有正常跑完（退出码 ${RC}），日志在 ${RUN_DIR}/train.out"
case "$ON_DONE" in
  none) exit 0 ;;
  shutdown) power_off "RL 正常跑完，按设定不评测"; exit 0 ;;
esac
# eval_shutdown：评测存下的全部权重，然后关机。评测出什么状况都不能妨碍关机，所以这一段不用 stop_here、不提前退出
PREFIX="${EVAL_PREFIX:-$(echo "$GROUP" | tr 'A-Z' 'a-z')${SEED}}"
eval_one() {      # eval_one <训练目录> <名字前缀>
  local dir="${1%/}" prefix="$2" erc=0
  mkdir -p "$dir"
  say "评测 ${dir} 存下的权重（dev 题），输出在 ${dir}/eval_summary.txt"
  if command -v timeout >/dev/null 2>&1; then
    # 到时间先发 TERM（eval_rl_run.sh 会把两张卡上的评测和推理服务停干净），3 分钟后还在就强制结束
    timeout --signal=TERM --kill-after=180 "${EVAL_TIMEOUT:-10800}" bash scripts/eval_rl_run.sh "$dir" "$prefix" \
      > "$dir/eval_summary.txt" 2>&1 || erc=$?
  else
    bash scripts/eval_rl_run.sh "$dir" "$prefix" > "$dir/eval_summary.txt" 2>&1 || erc=$?
  fi
  tail -n 40 "$dir/eval_summary.txt" 2>/dev/null
  if [ "$erc" -eq 0 ]; then say "评测完成（${dir}）"; else say "评测没有正常完成（${dir}，退出码 ${erc}；124 表示超时）。权重都在，下次开机重跑：bash scripts/eval_rl_run.sh ${dir} ${prefix}"; fi
}
eval_one "$RUN_DIR" "$PREFIX"
for pair in ${EVAL_ALSO:-}; do
  eval_one "${pair%%:*}" "${pair##*:}"
done
power_off "RL 和评测都结束了"
exit 0
