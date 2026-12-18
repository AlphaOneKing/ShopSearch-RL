# 由 run_*.sh 引用：当前终端里没有设置密钥时，从本地的密钥文件读取。
#
# 密钥文件默认在 ~/.config/shopsearch/llm.env（可用环境变量 SHOPSEARCH_ENV 指到别处），内容是两行：
#     export LLM_API_KEY=你的密钥
#     export LLM_BASE_URL=https://api.deepseek.com
# 可选第三行：export LLM_MODEL=模型名
#
# 这个文件故意放在项目目录之外：项目目录会整个发给别人审核代码，密钥不能跟着走。
# 文件权限必须是"只有本人可读写"（chmod 600），否则拒绝读取。
# 终端里已经设置了的变量优先，不会被文件覆盖。
SHOPSEARCH_ENV_FILE="${SHOPSEARCH_ENV:-$HOME/.config/shopsearch/llm.env}"
if [ -z "${LLM_API_KEY:-${OPENAI_API_KEY:-}}" ] && [ -f "$SHOPSEARCH_ENV_FILE" ]; then
  perms="$(stat -f '%Lp' "$SHOPSEARCH_ENV_FILE" 2>/dev/null || stat -c '%a' "$SHOPSEARCH_ENV_FILE" 2>/dev/null || echo unknown)"
  if [ "$perms" != "600" ] && [ "$perms" != "400" ]; then
    echo "密钥文件 $SHOPSEARCH_ENV_FILE 的权限是 ${perms}，别的用户也可能读到。先运行：chmod 600 \"$SHOPSEARCH_ENV_FILE\""
    exit 1
  fi
  _had_url="${LLM_BASE_URL:-}"
  _had_model="${LLM_MODEL:-}"
  # shellcheck disable=SC1090
  . "$SHOPSEARCH_ENV_FILE"
  [ -n "$_had_url" ] && export LLM_BASE_URL="$_had_url"
  [ -n "$_had_model" ] && export LLM_MODEL="$_had_model"
  echo "已从 $SHOPSEARCH_ENV_FILE 读取密钥设置"
fi
if [ -z "${LLM_API_KEY:-${OPENAI_API_KEY:-}}" ] || [ -z "${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}" ]; then
  echo "没有找到密钥：当前终端里没有设置 LLM_API_KEY / LLM_BASE_URL，也没有密钥文件 ${SHOPSEARCH_ENV_FILE}。"
  echo "两种办法任选一种："
  echo "  1. 存到本地文件（一次设置，以后在哪个终端运行都可以）：见方案文档"附：正式造题和采样的操作步骤"。"
  echo "  2. 只在当前终端里临时设置：read -s LLM_API_KEY && export LLM_API_KEY LLM_BASE_URL=https://api.deepseek.com"
  exit 1
fi
