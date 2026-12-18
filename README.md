# ShopSearch-RL：电商搜索 Agent 的多轮工具交互强化学习

**中文** | [English](README.en.md)

在公开基准 [ShoppingBench](https://arxiv.org/abs/2508.04266)（AAAI 2026，270 万商品）上，用 Qwen3-4B 做全参数 SFT 和多轮工具交互的强化学习：模型走完整局对话（搜索、看详情、算价、提交），再按最终结果给分。对照了两种优势估计方法：GRPO 和 Bi-level GAE。

## 结果

### 官方测试题（Product、Shop、Voucher 三类共 750 题，官方脚本判分）

把模型的作答导出成官方格式，用官方仓库的 `run_evaluate.py` 判分。温度 0，每题 1 遍。

| 模型 | Product | Shop | Voucher | 合计 |
|---|---|---|---|---|
| 原始 Qwen3-4B | 36.0% | 13.6% | 7.6% | 19.1% |
| + SFT | 57.2% | 42.8% | 29.2% | 43.1% |
| + SFT + GRPO（100 步） | 70.0% | 54.4% | 38.8% | 54.4% |
| **+ SFT + GRPO（150 步）** | **68.8%** | **61.6%** | **42.0%** | **57.5%** |
| + SFT + Bi-level GAE（主模型更新 100 次） | 66.8% | 57.2% | 39.6% | 54.5% |
| 论文：Qwen3-4B | 36.4% | 8.8% | 8.4% | — |
| 论文：SFT-Qwen3-4B | 55.6% | 39.2% | 30.4% | — |
| 论文：SFT+RL-Qwen3-4B | 60.8% | 53.2% | 33.2% | — |
| 论文：GPT-4.1 | 59.6% | 46.4% | 30.4% | — |

- SFT → GRPO（150 步）同题配对提升 **+14.4 个百分点**，95% 区间 [+11.2, +17.6]，三类各自都显著。
- 论文的数字取自 arXiv 2508.04266v4 的表 1。论文还有第四类 Knowledge 题，这里没有评。

**和论文比较时要注意的差别：** 工具集和检索服务是本仓库重写的（四个工具，每题最多 12 次工具调用）；没有开思考模式；每个设置只有一个随机种子。原始模型（19.1% 对论文三类平均 17.9%）和 SFT（43.1% 对 41.7%）两个点与论文接近，但这只能说明量级对得上，不能证明评测协议完全等价。

### 自建冻结测试集（389 题，与训练题按目标商品和店铺隔离，每个模型只评一次）

| 模型 | 成功率 |
|---|---|
| 原始 Qwen3-4B | 26.7% |
| + SFT | 83.0% |
| + SFT + GRPO（100 步） | 89.2% |
| + SFT + GRPO（150 步） | 90.2% |
| + SFT + Bi-level GAE（主模型更新 100 次） | 90.5% |

SFT → GRPO（150 步）同题配对 +7.2 个百分点，95% 区间 [+3.9, +10.5]。自建题经过质检，比官方题容易得多（同一个模型 90.2% 对 57.5%），所以不能拿它和论文数字比。

### GRPO 对 Bi-level GAE：没有显著差别

两组的起点、数据、主模型更新次数（100 次）相同。

| 评测集 | GRPO | Bi-level GAE | 同题配对差（95% 区间） |
|---|---|---|---|
| 官方 750 题（官方脚本） | 54.4% | 54.5% | +0.1（[−2.7, +3.0]） |
| 自建测试集 389 题 | 89.2% | 90.5% | +1.3（[−1.1, +3.7]） |
| 自建 dev 631 题 | 85.9% | 86.7% | +0.8（[−1.3, +2.9]） |

Bi-level GAE 相对 SFT 有显著提升（官方题 +11.5，[+8.4, +14.5]），但不比 GRPO 更好，而训练耗时多约 50%（100 次更新 18.0 小时对约 12.1 小时）。这是一个如实报告的"没有差别"。

## 做了什么

**环境。** 四个工具：`search_products`、`get_product_detail`、`calc_checkout`、`finish`。判分规则从官方评测代码移植，并和官方代码逐项对照（`scripts/check_against_official.py`）。

**检索服务。** 官方的搜索服务单次查询约 1.6 秒，支撑不了 RL 采样。用 Java 重写（`search_service/FastSearchServer.java`）后约 3 毫秒，426 条对比请求与官方结果逐条一致（`search_service/equiv_report_*.json`）。

**数据。** 按官方的造题流程生成 17,400 道六类题目（单品多约束、简单、同店多品、用券、无解、应拒绝），经捷径题限额、回译一致性、去重等质检保留 9,670 道；按用途分池且互不重叠，训练题排除了官方测试题和自建评测题涉及的商品与店铺。

**SFT。** 用 DeepSeek 在真实工具环境里采样教师轨迹，筛出 2,000 条合格样本，全参数微调 Qwen3-4B。

**RL。** 基于 [verl](https://github.com/volcengine/verl)、[verl-tool](https://github.com/TIGER-AI-Lab/verl-tool) 和 vLLM，两张 48GB 显卡全参数更新：每步 32 题 × 4 条轨迹，学习率 1e-6，对参考模型的 KL 系数 0.01。训练前让 SFT 模型把 5,630 道候选题各做 8 遍，只保留做对 1–6 遍的 1,433 道——全对或全错的题组内没有对比信号。
- A 组：GRPO，150 步。
- B 组：Bi-level GAE（轮级加 token 级两层优势，独立的 Qwen3-1.7B critic）加 GCA 修正，15 步 critic 预热 + 100 步。

**几个排查出来的"不报错但算错"的问题。**
- transformers 5.x 保存的权重被 4.x 加载时，位置编码的一个参数被静默读成默认值（同一批数据 loss 0.36 对 0.64）。
- 框架的一个加速选项把对数概率降为 16 位，PPO 的概率比值只能取阶梯状的值。
- 推理服务默认按模型自带的生成配置加 top-k 截断，采样分布和训练时重算的分布不一致。

## 已知局限

- 每组只有一个随机种子；每题只评 1 遍（温度 0）。
- 官方脚本只看推荐的商品，不看模型自己报的结论类型。GRPO（150 步）的 431 个官方成功里，有 11 题是模型标成"部分替代"但商品满足全部条件，另有 2 题是多件题里同一个商品填了两个位置。去掉这 13 题是 55.7%（SFT 同口径 41.9%）。
- 训练题和测试题隔离的是题目、目标商品和店铺。SFT 的教师轨迹在全库上搜索，工具返回里出现过少量测试题的目标商品。
- 两组对照不是只差优势估计一处：B 组多 15 步 critic 预热（两组每步的题目批次因此错开），多一个 critic 模型；GCA 没有单独的消融。B 组的优势是在 16 位精度下算的（相对误差约 3%）。
- 模型权重、生成的题目和教师轨迹没有随仓库发布。

## 仓库结构

```
shopsearch/        工具环境、判分规则、奖励、造题与质检、优势估计（Bi-level GAE、GCA）
rl/                RL 启动脚本、接入 verl-tool 的环境与奖励、给框架打的补丁
scripts/           造题、教师采样、SFT、评测、官方脚本判分、训练后处理等
search_service/    Java 重写的检索服务，以及与官方结果的对比报告
tests/             单元测试（437 个）
results/           评测结果：指标、逐题结果、官方脚本的逐题判分、训练曲线
```

## 复现的大致步骤

各脚本开头都写了用法和参数，下面只列顺序。

1. 克隆官方仓库到 `ShoppingBench/`，按它的说明准备商品数据并建好 Lucene 索引。
2. 编译并启动检索服务：`bash search_service/build.sh`，`bash search_service/run.sh`（默认 `127.0.0.1:5631`）。
3. 造题、质检、分池：`scripts/make_blueprints.py`、`scripts/render_queries.py`、`scripts/qc_tasks.py`、`scripts/assign_pools.py`。
4. 采样教师轨迹并做 SFT：`scripts/sample_teacher.py`、`scripts/train_sft.py`。
5. 筛 RL 训练题并导出：`scripts/filter_rl_tasks.py`、`scripts/export_rl_data.py`。
6. 安装 verl-tool（提交 `383d4b1`）并打补丁：`python3 rl/install_into_verl_tool.py third_party/verl-tool`。
7. 训练：`GROUP=A SEED=1 INIT=<SFT 权重> bash rl/run_rl.sh`（B 组用 `GROUP=B`，并给 `CRITIC=<Qwen3-1.7B>`）。
8. 评测：`GPU=0 PORT=8000 bash scripts/run_final_eval.sh <权重目录> <名字> <输出目录>`。
9. 官方脚本判分：见 `scripts/score_with_official.py` 开头的命令。

测试：`python -m pytest tests -q`（一部分测试需要 PyTorch，个别需要 `third_party/verl-tool` 的源码，缺少时自动跳过）。

## 参考

- ShoppingBench: A Real-World Intent-Grounded Shopping Benchmark for LLM-based Agents. arXiv:2508.04266，AAAI 2026。
- Bi-level GAE：VAGEN，arXiv:2510.16907。
- GCA：arXiv:2610.23148。
- GRPO：DeepSeekMath，arXiv:2402.03300。
- 训练框架：[verl](https://github.com/volcengine/verl)、[verl-tool](https://github.com/TIGER-AI-Lab/verl-tool)；推理：[vLLM](https://github.com/vllm-project/vllm)。
