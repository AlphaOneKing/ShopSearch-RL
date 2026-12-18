# ShopSearch-RL: Multi-turn Tool-use Reinforcement Learning for an E-commerce Search Agent

[中文](README.md) | **English**

This project trains Qwen3-4B on the public benchmark [ShoppingBench](https://arxiv.org/abs/2508.04266) (AAAI 2026, 2.7M products) with full-parameter SFT followed by multi-turn tool-use reinforcement learning. The model plays out a whole episode (search, read product details, compute the checkout price, submit) and is rewarded on the final outcome. Two advantage estimators are compared: GRPO and Bi-level GAE.

## Results

### Official test tasks (750 tasks across Product, Shop and Voucher; scored by the official script)

The model's answers are exported to the official rollout format and scored with `run_evaluate.py` from the official repository. Temperature 0, one attempt per task.

| Model | Product | Shop | Voucher | Total |
|---|---|---|---|---|
| Qwen3-4B, untrained | 36.0% | 13.6% | 7.6% | 19.1% |
| + SFT | 57.2% | 42.8% | 29.2% | 43.1% |
| + SFT + GRPO (100 steps) | 70.0% | 54.4% | 38.8% | 54.4% |
| **+ SFT + GRPO (150 steps)** | **68.8%** | **61.6%** | **42.0%** | **57.5%** |
| + SFT + Bi-level GAE (100 policy updates) | 66.8% | 57.2% | 39.6% | 54.5% |
| Paper: Qwen3-4B | 36.4% | 8.8% | 8.4% | — |
| Paper: SFT-Qwen3-4B | 55.6% | 39.2% | 30.4% | — |
| Paper: SFT+RL-Qwen3-4B | 60.8% | 53.2% | 33.2% | — |
| Paper: GPT-4.1 | 59.6% | 46.4% | 30.4% | — |

- SFT → GRPO (150 steps), paired on the same tasks: **+14.4 points**, 95% CI [+11.2, +17.6]. The gain is significant in each of the three categories.
- Paper numbers are from Table 1 of arXiv 2508.04266v4. The paper has a fourth category (Knowledge) that is not evaluated here.

**Differences from the paper's setup.** The tool set and the search service are reimplemented in this repository (four tools, at most 12 tool calls per task); thinking mode is off; each setting has one random seed. The untrained model (19.1% vs. 17.9% for the paper's three-category average) and the SFT model (43.1% vs. 41.7%) land close to the paper, which shows the numbers are in the same range but does not prove the evaluation protocols are equivalent.

### Held-out test set built for this project (389 tasks, disjoint from training tasks by target product and shop, evaluated once per model)

| Model | Success rate |
|---|---|
| Qwen3-4B, untrained | 26.7% |
| + SFT | 83.0% |
| + SFT + GRPO (100 steps) | 89.2% |
| + SFT + GRPO (150 steps) | 90.2% |
| + SFT + Bi-level GAE (100 policy updates) | 90.5% |

SFT → GRPO (150 steps), paired: +7.2 points, 95% CI [+3.9, +10.5]. These tasks went through quality filtering and are much easier than the official ones (the same model scores 90.2% here and 57.5% on the official tasks), so they should not be compared with the paper's numbers.

### GRPO vs. Bi-level GAE: no significant difference

Both runs share the same starting checkpoint, data and number of policy updates (100).

| Evaluation set | GRPO | Bi-level GAE | Paired difference (95% CI) |
|---|---|---|---|
| Official 750 tasks (official script) | 54.4% | 54.5% | +0.1 ([−2.7, +3.0]) |
| Held-out test set, 389 tasks | 89.2% | 90.5% | +1.3 ([−1.1, +3.7]) |
| Dev set, 631 tasks | 85.9% | 86.7% | +0.8 ([−1.3, +2.9]) |

Bi-level GAE improves clearly over SFT (+11.5 on the official tasks, [+8.4, +14.5]) but is not better than GRPO, and it takes about 50% longer to train (18.0 hours vs. about 12.1 hours for 100 updates). This is reported as a null result.

## What was built

**Environment.** Four tools: `search_products`, `get_product_detail`, `calc_checkout`, `finish`. The scoring rules are ported from the official evaluation code and checked against it item by item (`scripts/check_against_official.py`).

**Search service.** The official search service takes about 1.6 seconds per query, too slow for RL rollouts. A Java rewrite (`search_service/FastSearchServer.java`) answers in about 3 ms; 426 comparison requests return the same results as the official service (`search_service/equiv_report_*.json`).

**Data.** 17,400 tasks of six types (single product with multiple constraints, simple, multi-product same shop, voucher, no solution, should refuse) are generated following the official pipeline; 9,670 remain after quality checks (a cap on shortcut tasks, back-translation consistency, de-duplication). Tasks are split into non-overlapping pools by purpose, and training tasks exclude the products and shops used by the official test tasks and by this project's own evaluation sets.

**SFT.** Teacher trajectories are sampled with DeepSeek in the real tool environment; 2,000 qualifying trajectories are used to fine-tune all parameters of Qwen3-4B.

**RL.** Built on [verl](https://github.com/volcengine/verl), [verl-tool](https://github.com/TIGER-AI-Lab/verl-tool) and vLLM, with full-parameter updates on two 48 GB GPUs: 32 tasks × 4 trajectories per step, learning rate 1e-6, KL coefficient 0.01 against a reference model. Before training, the SFT model attempts each of 5,630 candidate tasks 8 times, and only the 1,433 tasks solved 1–6 times are kept, because a group that is all-correct or all-wrong carries no contrastive signal.
- Group A: GRPO, 150 steps.
- Group B: Bi-level GAE (turn-level plus token-level advantages, with a separate Qwen3-1.7B critic) plus the GCA correction, 15 critic warm-up steps followed by 100 steps.

**Silent failures found along the way** (no error raised, wrong numbers produced):
- Weights saved with transformers 5.x and loaded with 4.x had one positional-encoding parameter silently replaced by its default (loss 0.36 vs. 0.64 on the same batch).
- A speed-up option in the framework cast log-probabilities to 16-bit, so PPO probability ratios could only take step-like values.
- The inference server applied top-k truncation from the model's default generation config, so the sampling distribution differed from the one recomputed during training.

## Known limitations

- One random seed per setting; one attempt per task (temperature 0).
- The official script checks only the recommended products, not the outcome type the model reports. Of the 431 official successes for GRPO (150 steps), 11 are tasks the model labelled as a "partial alternative" although the product meets every requirement, and 2 are multi-product tasks where the same product fills two slots. Removing these 13 gives 55.7% (41.9% for SFT under the same rule).
- Training and test tasks are disjoint by task, target product and shop. The SFT teacher trajectories searched the full catalogue, so a small number of test-task target products appeared in tool outputs.
- The two RL runs differ in more than the advantage estimator: group B has 15 critic warm-up steps (so the task batches of the two runs are offset) and an extra critic model, and GCA has no separate ablation. Group B's advantages were computed in 16-bit precision (relative error about 3%).
- Model weights, generated tasks and teacher trajectories are not included in this repository.

## Repository layout

```
shopsearch/        tool environment, scoring rules, rewards, task generation and QC, advantage estimators (Bi-level GAE, GCA)
rl/                RL launch script, environment and reward adapters for verl-tool, patches applied to the framework
scripts/           task generation, teacher sampling, SFT, evaluation, official-script scoring, post-training steps
search_service/    Java rewrite of the search service and its equivalence reports
tests/             unit tests (437)
results/           evaluation outputs: metrics, per-task results, per-task official-script scores, training curves
```

## Reproducing, in outline

Each script documents its usage and parameters at the top (in Chinese); only the order is listed here.

1. Clone the official repository into `ShoppingBench/`, prepare the product data and build the Lucene index as described there.
2. Build and start the search service: `bash search_service/build.sh`, then `bash search_service/run.sh` (default `127.0.0.1:5631`).
3. Generate, quality-check and pool the tasks: `scripts/make_blueprints.py`, `scripts/render_queries.py`, `scripts/qc_tasks.py`, `scripts/assign_pools.py`.
4. Sample teacher trajectories and run SFT: `scripts/sample_teacher.py`, `scripts/train_sft.py`.
5. Filter and export the RL training tasks: `scripts/filter_rl_tasks.py`, `scripts/export_rl_data.py`.
6. Install verl-tool (commit `383d4b1`) and apply the patches: `python3 rl/install_into_verl_tool.py third_party/verl-tool`.
7. Train: `GROUP=A SEED=1 INIT=<SFT checkpoint> bash rl/run_rl.sh` (for group B use `GROUP=B` and `CRITIC=<Qwen3-1.7B>`).
8. Evaluate: `GPU=0 PORT=8000 bash scripts/run_final_eval.sh <checkpoint dir> <name> <output dir>`.
9. Score with the official script: see the command at the top of `scripts/score_with_official.py`.

Tests: `python -m pytest tests -q` (some tests need PyTorch and a few need the verl-tool sources under `third_party/verl-tool`; they are skipped when unavailable).

Code comments, script messages and the files under `results/` are in Chinese.

## References

- ShoppingBench: A Real-World Intent-Grounded Shopping Benchmark for LLM-based Agents. arXiv:2508.04266, AAAI 2026.
- Bi-level GAE: VAGEN, arXiv:2510.16907.
- GCA: arXiv:2610.23148.
- GRPO: DeepSeekMath, arXiv:2402.03300.
- Training frameworks: [verl](https://github.com/volcengine/verl), [verl-tool](https://github.com/TIGER-AI-Lab/verl-tool); inference: [vLLM](https://github.com/vllm-project/vllm).
