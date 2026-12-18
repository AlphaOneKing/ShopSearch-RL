#!/bin/bash
# 启动新搜索服务。接口与官方 server.py 相同：/find_product 和 /view_product_information。
# 可用环境变量：INDEX（索引目录）、HOST（默认 127.0.0.1）、PORT（默认 5631）、THREADS（默认最多 32）、JVM_XMX（默认 6g）、ANSERINI_JAR。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
JAR="${ANSERINI_JAR:-$HERE/../ShoppingBench/.venv/lib/python3.10/site-packages/pyserini/resources/jars/anserini-1.0.0-fatjar.jar}"
INDEX="${INDEX:-$HERE/../ShoppingBench/indexes}"
ARGS=(--index "$INDEX" --host "${HOST:-127.0.0.1}" --port "${PORT:-5631}")
if [ -n "${THREADS:-}" ]; then ARGS+=(--threads "$THREADS"); fi
exec java "-Xmx${JVM_XMX:-6g}" -cp "$HERE/build:$JAR" FastSearchServer "${ARGS[@]}"
