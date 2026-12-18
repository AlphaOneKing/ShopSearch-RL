#!/bin/bash
# 在本机（不是服务器）的项目根目录里运行：每隔一会儿把服务器上一次 RL 训练的结果和日志拉回本地同名目录，
# 这样服务器评测完自动关机之后，不用开机也能看结果。只读服务器上的文件，除了下面两个小记号文件之外什么都不改。
#
#     HOST=root@<服务器地址> PORT=<端口> bash scripts/pull_results.sh runs/rl/groupA_seed1
#
# 拉回来的东西（都放在本地项目里和服务器相同的相对路径下）：
#   <训练目录>/ 里除 checkpoints（权重，每份 17GB）之外的全部：train.out、gpu_mem.log、rollouts/、
#               eval_dev_step*/（每份权重的评测明细）、eval_summary.txt（汇总表）
#   <训练目录>/server_logs/   服务器 data/logs 里的接力日志和各份权重的评测日志
#   基准的评测目录（BASE，默认 runs/e1a/eval_dev_epoch3），本地重算汇总表时要用
#
# 和服务器的配合：启动时在服务器上建 data/hold_for_pull、删掉 data/pulled_ok。scripts/eval_rl_run.sh 评测完会打印一行
# RESULTS_READY 并等着；这里看到这一行后再完整拉一遍，然后在服务器上建 data/pulled_ok，服务器才继续往下走（关机）。
# 服务器最多等 15 分钟，所以本机断网或休眠超过 15 分钟的话，最后那一点内容可能没拉到（文件还在服务器的硬盘上）。
#
# 可调的环境变量：INTERVAL 两次拉取之间隔几秒（默认 20）；MAX_HOURS 最多跑几小时（默认 10）；
# GONE_AFTER 连续多少次连不上就认为服务器已经关机（默认 45，约 15 分钟）；SKIP_ROLLOUTS=1 不拉训练时采样的轨迹（约 1GB）。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ $# -ge 1 ] || { sed -n 2,5p "$0"; exit 1; }
RUN="${1%/}"
HOST="${HOST:?要给出 HOST，例如 root@服务器地址}"
PORT="${PORT:?要给出 PORT（服务器每次开机可能会变）}"
REMOTE="${REMOTE:-/root/autodl-tmp/shopsearch}"
BASE="${BASE:-runs/e1a/eval_dev_epoch3}"
INTERVAL="${INTERVAL:-20}"; MAX_HOURS="${MAX_HOURS:-10}"; GONE_AFTER="${GONE_AFTER:-45}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -p $PORT"
say() { echo "[pull $(date '+%m-%d %H:%M:%S')] $*"; }
remote() { $SSH "$HOST" "cd '$REMOTE' && $1" < /dev/null; }
ok() { [ "$1" -eq 0 ] || [ "$1" -eq 24 ]; }       # 24：拉的过程中有文件被服务器改名或删掉，不算失败

pull_once() {
  local rc=0 opts=(--exclude 'checkpoints/')
  [ -n "${SKIP_ROLLOUTS:-}" ] && opts+=(--exclude 'rollouts/')
  mkdir -p "$RUN/server_logs" "$BASE"
  rsync -az -e "$SSH" "${opts[@]}" "$HOST:$REMOTE/$RUN/" "$RUN/" || rc=$?
  ok "$rc" || return "$rc"
  rsync -az -e "$SSH" --include 'rl_chain*.log' --include 'eval_*_step*.log' --exclude '*' "$HOST:$REMOTE/data/logs/" "$RUN/server_logs/" || rc=$?
  ok "$rc" || return "$rc"
  if [ ! -f "$BASE/run.json" ]; then
    rsync -az -e "$SSH" "$HOST:$REMOTE/$BASE/" "$BASE/" || rc=$?
    ok "$rc" || return "$rc"
  fi
  return 0
}

until remote "mkdir -p data && rm -f data/pulled_ok && touch data/hold_for_pull"; do
  say "连不上服务器，${INTERVAL} 秒后再试"; sleep "$INTERVAL"
done
say "已告诉服务器：评测完先等本地取走结果再关机。开始定时拉取 ${RUN}"
START=$(date +%s); FAILS=0; ACKED=0; PULLS=0
while [ $(( $(date +%s) - START )) -lt $(( MAX_HOURS * 3600 )) ]; do
  if pull_once; then
    FAILS=0; PULLS=$((PULLS + 1))
    [ "$PULLS" -eq 1 ] && say "第一次拉取完成"
    if [ "$ACKED" -eq 0 ] && grep -q "^RESULTS_READY" "$RUN/eval_summary.txt" 2>/dev/null; then
      # 这一行出现时评测明细已经全部写完；再完整拉一遍，确认拿到的是最终内容，然后才放行
      if pull_once && remote "touch data/pulled_ok"; then
        ACKED=1; say "评测结果已经拉回本地：${RUN}/eval_summary.txt。已通知服务器可以关机"
      fi
    fi
  else
    FAILS=$((FAILS + 1))
    if [ "$ACKED" -eq 1 ] && [ "$FAILS" -ge 3 ]; then say "服务器已经连不上（应该是关机了），结束"; exit 0; fi
    if [ "$FAILS" -ge "$GONE_AFTER" ]; then
      say "连续 ${FAILS} 次连不上服务器，结束。没有等到评测完成的记号；本地已有的内容在 ${RUN}/"
      exit 2
    fi
  fi
  sleep "$INTERVAL"
done
say "跑满 ${MAX_HOURS} 小时，结束（评测完成的记号：$([ "$ACKED" -eq 1 ] && echo 已收到 || echo 没收到)）"
[ "$ACKED" -eq 1 ]
