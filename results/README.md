# 评测结果

这里是 README 成绩表背后的原始输出（不含完整轨迹和模型权重）。

| 目录名 | 模型 |
|---|---|
| `base` | 原始 Qwen3-4B，不训练 |
| `e1a` | 全参数 SFT |
| `a1_step50` / `a1_step100` / `a1_step150` | SFT + GRPO，第 50 / 100 / 150 步 |
| `b1_step65` / `b1_step115` | SFT + Bi-level GAE（含 GCA），第 65 / 115 步，对应主模型更新 50 / 100 次 |

- `final/<模型>/eval_official/`：官方 750 道测试题（Product、Shop、Voucher 各 250）。
  - `official_script_scores.json`：把作答导出成官方格式后，用官方 `run_evaluate.py` 判分的逐题结果（`scripts/score_with_official.py` 生成）。README 里"官方脚本"一栏用的是它。
  - `metrics.json`、`per_task.jsonl`：本仓库自己更严的判分（还要求报价正确、结论类型正确）。
- `final/<模型>/eval_test/`：自建冻结测试集 389 题，每个模型只评这一次。
- `dev/<模型>/`：自建 dev 集 631 题，用来看训练过程。
- `final/summary_test.txt`、`final/summary_official_our_judge.txt`：`scripts/summarize_results.py` 的汇总（本仓库的判分，带同题配对的 95% 区间）。
- `train_curve_grpo.csv`、`train_curve_bilevel_gae.csv`：两组训练每一步的指标，从训练日志解析。
- 每个目录的 `run.json` 记录了评测设置：温度 0、每题 1 遍、单轮输出上限 768，所有模型相同。
