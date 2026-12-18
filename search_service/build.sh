#!/bin/bash
# 编译新搜索服务。需要 JDK 21 及以上，以及 pyserini 自带的 Anserini fatjar。
# 源码和 jar 都没变时跳过（编译产物旁边记着上次编译时两者的校验值）；FORCE=1 强制重编。
# 只看 .class 在不在是不够的：源码改过之后旧的 .class 还在，服务会继续跑旧代码。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
JAR="${ANSERINI_JAR:-$HERE/../ShoppingBench/.venv/lib/python3.10/site-packages/pyserini/resources/jars/anserini-1.0.0-fatjar.jar}"
[ -f "$JAR" ] || { echo "找不到 Anserini 的 jar：$JAR"; exit 1; }
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'; }
STAMP="$HERE/build/.built_from"
WANT="$(sha "$HERE/FastSearchServer.java") $(wc -c < "$JAR" | tr -d ' ')"
if [ -z "${FORCE:-}" ] && [ -f "$HERE/build/FastSearchServer.class" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$WANT" ]; then
  echo "up to date: $HERE/build"
  exit 0
fi
rm -rf "$HERE/build"
mkdir -p "$HERE/build"
javac --release 21 -cp "$JAR" -d "$HERE/build" "$HERE/FastSearchServer.java"
echo "$WANT" > "$STAMP"
echo "built: $HERE/build"
