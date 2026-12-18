#!/bin/bash
# 把上服务器需要的文件打成一个包。在本机运行：
#     bash scripts/make_server_bundle.sh            打包到 dist/shopsearch_bundle.tar
#     bash scripts/make_server_bundle.sh --list     只列出要打包的内容和大小，不打包
#
# 包里有：代码（shopsearch、scripts、rl、tests、search_service）、verl-tool 源码（固定在写对接代码时对照的那个提交）、
#        训练样本、质检后的题目、分池清单、搜索索引（约 3GB）、搜索服务要用的 Anserini jar、
#        官方仓库的评测代码（ShoppingBench/src、run.sh 和它要读的 config/，用来在官方 750 题上出成绩）。
# 包里没有：模型权重（在服务器上直接从 ModelScope 下载，见 scripts/server_setup.sh）、本机的 Python 环境、
#          造题过程中的中间文件和缓存、官方仓库里建索引用的原始商品文件。密钥文件不在项目目录里，不会被打进去。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
JAR_SRC="ShoppingBench/.venv/lib/python3.10/site-packages/pyserini/resources/jars/anserini-1.0.0-fatjar.jar"
ITEMS=(
  shopsearch scripts rl tests search_service requirements-train.txt "ShopSearch-RL 方案 v1.1.md"
  third_party/verl-tool
  data/teacher/sft.jsonl data/teacher_topup/sft.jsonl
  data/tasks/tasks.train.clean.jsonl data/tasks/tasks.dev.clean.jsonl data/tasks/tasks.test.clean.jsonl
  data/pools
  ShoppingBench/indexes
  ShoppingBench/data
  ShoppingBench/src
  ShoppingBench/run.sh
  ShoppingBench/config
  "$JAR_SRC"
)
for item in "${ITEMS[@]}"; do [ -e "$item" ] || { echo "找不到 $item"; exit 1; }; done
echo "要打包的内容："
du -sch "${ITEMS[@]}" | sed 's/^/  /'
[ "${1:-}" = "--list" ] && exit 0
mkdir -p dist
OUT="dist/shopsearch_bundle.tar"
tar --exclude='__pycache__' --exclude='.git' --exclude='*.pyc' --exclude='.DS_Store' --exclude='write.lock' \
    --exclude='search_service/build' --exclude='.lock' -cf "${OUT}.tmp" "${ITEMS[@]}"
# 先核对、再发布。核对两件事：
#   1. 包里有入口脚本要用的东西（官方的 run.sh 按 config/<配置>/<模型>.json 找配置，缺了它会什么都不做就结束）；
#   2. 包里的关键源码和磁盘上现在的一模一样（防止包是旧的、源码改过之后没有重新打）。
tar -tf "${OUT}.tmp" > "${OUT}.tmp.list"
for need in ShoppingBench/run.sh ShoppingBench/config/rollout/ scripts/server_setup.sh scripts/check_service.py scripts/serve_student.py rl/run_rl.sh \
            rl/verl_tool_ext/shop_agent_loop.py search_service/FastSearchServer.java; do
  grep -q "^${need}" "${OUT}.tmp.list" || { echo "打出来的包里没有 ${need}"; rm -f "${OUT}.tmp" "${OUT}.tmp.list"; exit 1; }
done
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | awk '{print $1}'; }
for f in rl/run_rl.sh scripts/server_setup.sh search_service/FastSearchServer.java shopsearch/rl_bridge.py; do
  [ "$(tar -xOf "${OUT}.tmp" "$f" | sha)" = "$(sha < "$f")" ] || { echo "包里的 ${f} 和磁盘上的不一样"; rm -f "${OUT}.tmp" "${OUT}.tmp.list"; exit 1; }
done
rm -f "${OUT}.tmp.list"
sha < "${OUT}.tmp" > "${OUT}.sha256.tmp"
mv "${OUT}.tmp" "${OUT}"
mv "${OUT}.sha256.tmp" "${OUT}.sha256"
echo
echo "打好了：${ROOT}/${OUT}（$(du -h "${OUT}" | cut -f1)）"
echo "校验值（上传后在服务器上用 sha256sum 核对）：$(cat "${OUT}.sha256")"
echo "上传到服务器后：mkdir -p shopsearch && tar -xf shopsearch_bundle.tar -C shopsearch && cd shopsearch && bash scripts/server_setup.sh"
