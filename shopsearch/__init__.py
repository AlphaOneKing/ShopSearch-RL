"""ShopSearch-RL 的环境层：工具、会话状态、判分和官方格式转换。

只依赖标准库。标题相似度用到的向量模型是可选的（见 rules.EmbeddingTitleSim）。
"""

import os

# transformers 5.x 加载模型时默认会从 Hugging Face Hub 下载编译好的"加速内核"来替换部分层的实现（USE_HUB_KERNELS，默认开）。
# 这里统一关掉，用 PyTorch 自带的实现：
#   - 我们不从 Hugging Face 下载东西（模型都来自 ModelScope），离线时它会直接报错，模型加载不了；
#   - 判分用的向量模型在本机和服务器上必须是同一套实现，否则同一对标题的相似度可能有细微差别，判分结果跟着机器变。
# 已经在环境里明确设置过的值不动。我们所有的入口脚本都先导入 shopsearch、后导入 transformers，所以在这里设就够了。
os.environ.setdefault("USE_HUB_KERNELS", "NO")
