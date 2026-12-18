"""RL 之后要用的几个脚本：权重转 16 位、训练曲线、结果汇总、失败归因。"""

import json
import os
import subprocess
import sys

import pytest

from test_backend_hardening import ROOT, _load_script, _run_launcher, _tasks, launcher  # noqa: F401
from test_pipeline import SCRIPTS, run_script

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")


def _fp32_checkpoint(path, bad=None):
    os.makedirs(path)
    torch.manual_seed(0)
    a = {"model.embed.weight": torch.randn(50, 8), "model.layers.0.w": torch.randn(8, 8) * 3}
    b = {"model.layers.1.w": torch.randn(8, 8) * 1e-3, "model.ids": torch.arange(5)}
    if bad is not None:
        b["model.layers.1.w"][0, 0] = bad
    safetensors.save_file(a, os.path.join(path, "model-00001-of-00002.safetensors"))
    safetensors.save_file(b, os.path.join(path, "model-00002-of-00002.safetensors"))
    weight_map = {**{k: "model-00001-of-00002.safetensors" for k in a}, **{k: "model-00002-of-00002.safetensors" for k in b}}
    json.dump({"metadata": {}, "weight_map": weight_map}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen3", "rope_theta": 1000000, "hidden_size": 8}, open(os.path.join(path, "config.json"), "w"))
    json.dump({"eos_token": "<|im_end|>"}, open(os.path.join(path, "tokenizer_config.json"), "w"))
    open(os.path.join(path, "tokenizer.json"), "w").write("{}")
    return {**a, **b}


def _slim(src, out):
    return subprocess.run([sys.executable, os.path.join(SCRIPTS, "slim_checkpoint.py"), str(src), "--out", str(out)],
                          capture_output=True, text=True, timeout=120)


def test_slimming_a_checkpoint_halves_it_without_touching_the_source(tmp_path):
    src, out = tmp_path / "hf", tmp_path / "bf16"
    original = _fp32_checkpoint(str(src))
    before = {n: open(src / n, "rb").read() for n in os.listdir(src)}
    done = _slim(src, out)
    assert done.returncode == 0, done.stdout + done.stderr
    assert {n: open(src / n, "rb").read() for n in os.listdir(src)} == before          # 源目录一个字节都没变
    assert sorted(os.listdir(out)) == ["COMPLETE", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    loaded = safetensors.load_file(str(out / "model.safetensors"))
    assert set(loaded) == set(original)
    for name, t in original.items():
        assert loaded[name].shape == t.shape
        if t.is_floating_point():
            assert loaded[name].dtype == torch.bfloat16
            assert float((loaded[name].float() - t).abs().max()) <= 0.01 * float(t.abs().max())
        else:
            assert loaded[name].dtype == t.dtype and torch.equal(loaded[name], t)      # 整数张量原样保留
    config = json.load(open(out / "config.json"))
    assert config["torch_dtype"] == "bfloat16" and config["rope_theta"] == 1000000 and config["use_cache"] is True
    mark = json.load(open(out / "COMPLETE"))
    assert mark["files"] == {"model.safetensors": os.path.getsize(out / "model.safetensors")}
    ts = _load_script("train_sft")
    assert ts.is_complete_checkpoint(str(out))                                          # 和 SFT 存的权重用同一种完成标记
    # 目标已经存在：不写、不覆盖
    again = _slim(src, out)
    assert again.returncode != 0 and "已经存在" in again.stdout + again.stderr
    # 输出放在源目录里面：拒绝
    assert _slim(src, src / "inner").returncode != 0 and not (src / "inner").exists()


def test_slimming_refuses_weights_with_nan_and_unsafe_configs_and_leaves_nothing_behind(tmp_path):
    src = tmp_path / "hf"
    _fp32_checkpoint(str(src), bad=float("nan"))
    out = tmp_path / "bf16"
    done = _slim(src, out)
    assert done.returncode != 0 and "NaN" in done.stdout + done.stderr
    assert not out.exists() and [n for n in os.listdir(tmp_path) if ".saving." in n] == []   # 没有留下半成品
    ok = tmp_path / "hf2"
    _fp32_checkpoint(str(ok))
    json.dump({"model_type": "qwen3", "rope_parameters": {"rope_theta": 1000000}}, open(ok / "config.json", "w"))
    done = _slim(ok, tmp_path / "bf16b")
    assert done.returncode != 0 and "rope_theta" in done.stdout + done.stderr


LOG = """
\x1b[36m(TaskRunner pid=1)\x1b[0m step:1 - actor/pg_clipfrac:0.0006 - training/rollout_probs_diff_mean:0.0034 - critic/score/mean:0.8355 - num_turns/mean:6.24 - timing_s/step:479.8 - actor/grad_norm:0.75
noise line step:479 only
\x1b[36m(TaskRunner pid=1)\x1b[0m step:2 - actor/pg_clipfrac:0.0002 - training/rollout_probs_diff_mean:0.0035 - critic/score/mean:0.8420 - num_turns/mean:5.68 - timing_s/step:372.9 - actor/grad_norm:0.54 - critic/vf_explained_var:-0.2 - training/rollout_actor_probs_pearson_corr:nan
(TaskRunner pid=1) step:2 - actor/pg_clipfrac:0.0003 - training/rollout_probs_diff_mean:0.0036 - critic/score/mean:0.8500 - num_turns/mean:5.70 - timing_s/step:400.0 - actor/grad_norm:0.50
"""


def test_the_training_curve_is_parsed_from_the_framework_log(tmp_path, capsys):
    rc = _load_script("rl_curve")
    rows = rc.parse(LOG.splitlines())
    assert [r["step"] for r in rows] == [1, 2]                                          # 只有步数的片段不算
    assert rows[0]["critic/score/mean"] == 0.8355 and rows[0]["timing_s/step"] == 479.8
    assert rows[1]["critic/score/mean"] == 0.85                                         # 同一步出现两次取最后一次
    log = tmp_path / "train.out"
    log.write_text(LOG)
    out = tmp_path / "curve.jsonl"
    done = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rl_curve.py"), str(log), "--out", str(out), "--every", "1"],
                          capture_output=True, text=True)
    assert done.returncode == 0 and "0.8355" in done.stdout and "得分" in done.stdout
    assert [json.loads(line)["step"] for line in open(out)] == [1, 2]
    empty = tmp_path / "empty.out"
    empty.write_text("nothing here\n")
    assert subprocess.run([sys.executable, os.path.join(SCRIPTS, "rl_curve.py"), str(empty)], capture_output=True).returncode != 0


def test_results_are_summarised_with_paired_differences_and_tampering_is_refused(tmp_path, monkeypatch, capsys):
    path, _ = _tasks(tmp_path, n=4)
    good, bad = tmp_path / "good", tmp_path / "bad"
    assert run_script("eval_student", ["--tasks", path, "--out", good, "--policy", "oracle"], monkeypatch) == 0
    assert run_script("eval_student", ["--tasks", path, "--out", bad, "--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    capsys.readouterr()
    assert run_script("summarize_results", [bad, good, "--baseline", bad, "--names", "差的,好的", "--boot", 200], monkeypatch) == 0
    table = capsys.readouterr().out
    rows = [line for line in table.splitlines() if line.startswith("| ")]
    assert len(rows) == 3 and "| 好的 | 12 | 100.0%" in table and rows[1].startswith("| 差的 | 12 | ")
    assert "| +0.0% | [+0.0%, +0.0%]（12 题）" in rows[1]                                # 基准和自己比：差为 0
    assert " * | [+" in rows[2]                                                         # 全对的那个显著好于会犯错的
    assert "注意" not in table                                                           # 同一批题、同一个判分版本：可以直接比
    assert run_script("summarize_results", [bad, good, "--names", "只有一个"], monkeypatch) != 0
    with open(good / "per_task.jsonl", "a") as f:                                       # 发布之后被改过：拒绝
        f.write("\n")
    assert run_script("summarize_results", [bad, good], monkeypatch) != 0


def test_failure_analysis_reports_outcomes_and_changes_between_two_runs(tmp_path, monkeypatch, capsys):
    path, _ = _tasks(tmp_path, n=3)
    good, bad = tmp_path / "good", tmp_path / "bad"
    assert run_script("eval_student", ["--tasks", path, "--out", good, "--policy", "oracle"], monkeypatch) == 0
    assert run_script("eval_student", ["--tasks", path, "--out", bad, "--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    capsys.readouterr()
    assert run_script("analyze_failures", [bad, "--tasks", path, "--compare", good], monkeypatch) == 0
    out = capsys.readouterr().out
    assert "各题型的结果分布" in out and "product" in out and "由错变对" in out
    import re
    assert "由对变错 0" in out and not re.search(r"由对变错 [1-9]", out)                  # 后者全对：只会由错变对
    assert re.search(r"由错变对 [1-9]", out)
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"task_id": "x", "query": "q", "reward": {}}) + "\n")
    assert run_script("analyze_failures", [bad, "--tasks", other], monkeypatch) != 0     # 题目文件给错了


def test_the_follow_up_shell_scripts_parse():
    for name in ("eval_rl_run.sh", "run_rl_chain.sh", "run_eval.sh", "run_takeover.sh", "setup_rl_env.sh", "pull_results.sh", "run_final_eval.sh", "after_rl_eval.sh", "merge_fsdp_ckpt.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(SCRIPTS, name)], capture_output=True).returncode == 0, name


# ---------------------------------------------------------------- 夜里的自动接力

def _chain_sandbox(tmp_path, kept=1200, longest=2000, rl_exit=0):
    """一个假的项目目录：挑题、导出、训练都换成替身，关机命令换成"写一个文件"。"""
    root = tmp_path / "proj"
    for d in ("scripts", "rl", "data/pools", "data/logs", "data/rl", "runs/e1a/rl_filter"):
        (root / d).mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(os.path.join(SCRIPTS, "run_rl_chain.sh"), root / "scripts" / "run_rl_chain.sh")
    (root / "scripts" / "filter_rl_tasks.py").write_text(
        f"import sys\nout = sys.argv[sys.argv.index('--out') + 1]\nopen(out, 'w').write(''.join(f't{{i}}\\n' for i in range({kept})))\n")
    (root / "scripts" / "export_rl_data.py").write_text(f"print('开头的长度（tokens）：中位 1500，最长 {longest}。')\n")
    (root / "rl" / "run_rl.sh").write_text(f"#!/bin/bash\necho started > '{root}/rl_started'\nexit {rl_exit}\n")
    (root / "scripts" / "eval_rl_run.sh").write_text(
        f"#!/bin/bash\necho \"$1 $2\" > '{root}/evaluated'\necho '| 模型 | 题数 |'\n[ -z \"${{EVAL_SLEEP:-}}\" ] || sleep \"$EVAL_SLEEP\"\nexit ${{EVAL_EXIT:-0}}\n")
    off = root / "off.sh"
    off.write_text(f"#!/bin/bash\necho off > '{root}/powered_off'\n")
    off.chmod(0o755)
    env = dict(os.environ, SHUTDOWN_CMD=str(off), SHUTDOWN_DELAY="0", POLL_SECONDS="1")
    return root, env


def _run_chain(root, env, **extra):
    return subprocess.run(["bash", str(root / "scripts" / "run_rl_chain.sh")], env=dict(env, **extra), capture_output=True, text=True, timeout=60)


def test_the_overnight_chain_starts_training_only_when_everything_checks_out(tmp_path):
    root, env = _chain_sandbox(tmp_path)
    # 筛题没在跑也没跑完：什么都不做，也不关机
    done = _run_chain(root, env)
    assert done.returncode == 2 and not (root / "rl_started").exists() and not (root / "powered_off").exists()
    (root / "runs/e1a/rl_filter/run.json").write_text("{}")
    done = _run_chain(root, env)
    assert done.returncode == 0 and (root / "rl_started").exists() and not (root / "powered_off").exists(), done.stdout + done.stderr


@pytest.mark.parametrize("kwargs, why", [({"kept": 300}, "少于"), ({"longest": 5000}, "超过 3072"), ({"rl_exit": 3}, "没有正常跑完")])
def test_the_overnight_chain_stops_and_powers_off_instead_of_running_blind(tmp_path, kwargs, why):
    root, env = _chain_sandbox(tmp_path, **kwargs)
    (root / "runs/e1a/rl_filter/run.json").write_text("{}")
    done = _run_chain(root, env)
    assert done.returncode != 0 and why in done.stdout and (root / "powered_off").exists(), done.stdout + done.stderr
    assert (root / "rl_started").exists() == ("rl_exit" in kwargs)     # 前两种情况根本没有启动训练
    (root / "powered_off").unlink()
    (root / "rl_started").unlink(missing_ok=True)
    _run_chain(root, env, ON_STOP="none")
    assert not (root / "powered_off").exists()                         # 说了不关机就不关


def test_the_overnight_chain_can_finish_with_a_shutdown_instead_of_training(tmp_path):
    root, env = _chain_sandbox(tmp_path)
    (root / "runs/e1a/rl_filter/run.json").write_text("{}")
    done = _run_chain(root, env, AFTER="shutdown")
    assert done.returncode == 0 and (root / "powered_off").exists() and not (root / "rl_started").exists(), done.stdout + done.stderr
    assert (root / "data/pools/rl_train.ids.txt").exists()             # 挑题和导出照常做完，明早开机就能直接训练
    assert _run_chain(root, env, AFTER="whatever").returncode != 0


@pytest.mark.parametrize("extra, evaluated, off", [
    ({}, False, False),                                              # 默认：跑完什么都不做（和以前一样）
    ({"ON_DONE": "shutdown"}, False, True),
    ({"ON_DONE": "eval_shutdown"}, True, True),
    ({"ON_DONE": "eval_shutdown", "EVAL_EXIT": "7"}, True, True),    # 评测失败也照样关机
    ({"ON_DONE": "eval_shutdown", "EVAL_SLEEP": "30", "EVAL_TIMEOUT": "1"}, True, True),   # 评测卡住：到时间关机
])
def test_after_training_the_chain_can_evaluate_and_then_power_off(tmp_path, extra, evaluated, off):
    root, env = _chain_sandbox(tmp_path)
    (root / "runs/e1a/rl_filter/run.json").write_text("{}")
    done = _run_chain(root, env, **extra)
    assert done.returncode == 0 and (root / "rl_started").exists(), done.stdout + done.stderr
    assert (root / "evaluated").exists() == evaluated and (root / "powered_off").exists() == off, done.stdout + done.stderr
    if evaluated:
        assert (root / "evaluated").read_text().split() == ["runs/rl/groupA_seed1", "a1"]
        assert "| 模型 | 题数 |" in (root / "runs/rl/groupA_seed1/eval_summary.txt").read_text()
        assert ("评测完成" in done.stdout) == (len(extra) == 1)


def test_a_failed_training_still_powers_off_without_evaluating(tmp_path):
    root, env = _chain_sandbox(tmp_path, rl_exit=3)
    (root / "runs/e1a/rl_filter/run.json").write_text("{}")
    bad = _run_chain(root, env, ON_DONE="evaluate")                    # 写错的取值：一开始就拒绝，什么都不做
    assert bad.returncode != 0 and not (root / "rl_started").exists() and not (root / "powered_off").exists()
    done = _run_chain(root, env, ON_DONE="eval_shutdown")
    assert done.returncode != 0 and (root / "powered_off").exists() and not (root / "evaluated").exists(), done.stdout + done.stderr


def test_slimming_refuses_a_source_with_a_missing_shard(tmp_path):
    """少一个分片文件时，早先照样转出一份缺权重、带完成标记的目录。"""
    src = tmp_path / "hf"
    _fp32_checkpoint(str(src))
    os.remove(src / "model-00002-of-00002.safetensors")
    done = _slim(src, tmp_path / "bf16")
    assert done.returncode != 0 and "不完整" in done.stdout + done.stderr and not (tmp_path / "bf16").exists()
    src2 = tmp_path / "hf2"
    _fp32_checkpoint(str(src2))
    os.remove(src2 / "model.safetensors.index.json")              # 多个分片却没有清单：无法确认齐不齐
    assert _slim(src2, tmp_path / "bf16b").returncode != 0


def test_the_fused_log_prob_patch_keeps_float32_and_two_patches_to_one_file_both_land(tmp_path):
    """框架的分块算概率函数把结果转回了 16 位（训练时开着 16 位混合精度）：PPO 的比值和 KL 项因此算不准。
    补丁让它保持 32 位。两处补丁在同一个文件里，早先的安装脚本每处都从原文算起，后一处会把前一处冲掉。"""
    from test_backend_hardening import _fake_verl_tool, _install
    root = _fake_verl_tool(tmp_path)
    target = root / "verl/verl/utils/experimental/torch_functional.py"
    assert ".to(orig_dtype), entropy.to(orig_dtype)" in target.read_text()
    assert _install(root, "--check").returncode != 0
    assert _install(root).returncode == 0
    text = target.read_text()
    assert "return token_log_probs, entropy  # ShopSearch:" in text and ".to(orig_dtype), entropy.to(orig_dtype)" not in text
    assert text.count("new_zeros(T, dtype=torch.float32, requires_grad=output_requires_grad)") == 2
    assert _install(root, "--check").returncode == 0 and _install(root).returncode == 0     # 重复运行不再改
    assert target.read_text() == text
    # 打好补丁的函数：16 位的输入，32 位的对数概率和熵，梯度照常回传
    import importlib.util
    spec = importlib.util.spec_from_file_location("patched_torch_functional", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    hidden = torch.randn(1, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    vocab = torch.randn(40, 16, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, 40, (1, 6))
    log_probs, entropy = mod.FusedLinearForPPO(chunk_size=4)(hidden, vocab, ids, temperature=1.0)
    assert log_probs.dtype == torch.float32 and entropy.dtype == torch.float32
    # 参照：打分（logits）本身仍按 16 位算（不开这个开关时也是这样），之后的 log_softmax 用 32 位、结果不再转回 16 位
    want = torch.log_softmax((hidden @ vocab.t()).float(), dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(log_probs, want, atol=1e-5)
    assert not torch.equal(log_probs, log_probs.to(torch.bfloat16).float())    # 确实带着 16 位表示不了的精度
    (log_probs.sum() + 0.1 * entropy.sum()).backward()
    assert hidden.grad is not None and hidden.grad.dtype == torch.bfloat16 and torch.isfinite(hidden.grad.float()).all()


# ---------------------------------------------------------------- 第十轮审核剩下的几条

NUMPY_LOG = """
(TaskRunner pid=1) step:1 - actor/pg_clipfrac:np.float64(0.0006) - training/rollout_probs_diff_mean:np.float32(0.0034) - critic/score/mean:0.8355 - num_turns/mean:np.float64(6.24) - timing_s/step:479.8 - global_step:np.int64(1)
(TaskRunner pid=1) step:2 - actor/pg_clipfrac:np.float64(0.0002) - training/rollout_probs_diff_mean:0.0034 - critic/score/mean:nan - num_turns/mean:np.float64(5.5) - timing_s/step:nan - actor/lr:1e-06
"""


def test_the_curve_survives_nan_and_numpy_wrapped_numbers(tmp_path):
    rc = _load_script("rl_curve")
    rows = rc.parse(NUMPY_LOG.splitlines())
    assert rows[0]["actor/pg_clipfrac"] == 0.0006 and rows[0]["num_turns/mean"] == 6.24 and rows[0]["global_step"] == 1.0
    log = tmp_path / "train.out"
    log.write_text(NUMPY_LOG)
    run = lambda *extra: subprocess.run([sys.executable, os.path.join(SCRIPTS, "rl_curve.py"), str(log), *extra],  # noqa: E731
                                        capture_output=True, text=True)
    done = run("--every", "1")
    assert done.returncode == 0 and "nan" not in done.stdout                            # 一步的 nan 不再把合计变成 nan
    assert "累计 0.1 小时" in done.stdout and "有 1 步没有记录用时" in done.stdout
    assert "裁剪" in done.stdout and "轮数" in done.stdout                               # np.float64(...) 的列没有被丢掉
    assert run("--every", "0").returncode != 0


def test_the_summary_warns_when_sampling_settings_differ_or_the_baseline_is_partial(tmp_path, monkeypatch, capsys):
    path, _ = _tasks(tmp_path, n=4)
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    assert run_script("eval_student", ["--tasks", path, "--out", a, "--policy", "oracle"], monkeypatch) == 0
    assert run_script("eval_student", ["--tasks", path, "--out", b, "--policy", "oracle", "--max-tokens", 4096, "--top-k", 20], monkeypatch) == 0
    assert run_script("eval_student", ["--tasks", path, "--out", c, "--policy", "oracle", "--limit", 6], monkeypatch) == 0
    capsys.readouterr()
    assert run_script("summarize_results", [a, b], monkeypatch) == 0
    out = capsys.readouterr().out
    assert "注意" in out and "单轮输出上限不全相同" in out and "top_k不全相同" in out
    assert run_script("summarize_results", [a, "--baseline", c], monkeypatch) == 0      # 只有基准是试跑：也要提示
    assert "--limit 的试跑结果" in capsys.readouterr().out


def test_failure_analysis_refuses_a_comparison_with_no_matching_tasks_and_follows_the_judge_on_multiple_ids(tmp_path, monkeypatch, capsys):
    path, tasks = _tasks(tmp_path, n=3)
    bad = tmp_path / "bad"
    assert run_script("eval_student", ["--tasks", path, "--out", bad, "--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    sub = tmp_path / "sub"
    sub.mkdir()
    renamed = [dict(t, task_id="other-" + t["task_id"]) for t in tasks]
    other_path = sub / "tasks.jsonl"
    other_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in renamed))
    other = tmp_path / "other"
    assert run_script("eval_student", ["--tasks", other_path, "--out", other, "--policy", "oracle"], monkeypatch) == 0
    capsys.readouterr()
    assert run_script("analyze_failures", [bad, "--tasks", path, "--compare", other], monkeypatch) != 0   # 以前：打印"0 道题"然后正常退出

    # 单品题交了两个编号：正式判分只看第一个，这里也照第一个逐条检查，不再整题跳过
    af = _load_script("analyze_failures")
    from conftest import CATALOG, PRODUCT_TASK
    from shopsearch.rules import LexicalTitleSim

    class Store:
        def get(self, pid):
            return CATALOG.get(pid) if isinstance(CATALOG, dict) else next((p for p in CATALOG if p["product_id"] == pid), None)

    target = PRODUCT_TASK["reward"]["product_id"]
    wrong = next(pid for pid in (CATALOG if isinstance(CATALOG, dict) else [p["product_id"] for p in CATALOG]) if pid != target)
    row = {"episode": {"final": {"product_ids": [wrong, target]}, "stop_reason": "finished",
                       "steps": [{"new_observed": [target, wrong], "new_detailed": [wrong]}]},
           "score": {"reason": "rule_fail"}}
    task = dict(PRODUCT_TASK, task_id="t", kind="product")
    by_kind, missed, found = af.analyse({"t": row}, {"t": task}, Store(), LexicalTitleSim())
    assert found["n"] == 1 and found["several"] == 1 and found["target_seen"] == 1 and found["final_detailed"] == 1
    assert "没有提交商品，或第一个编号不存在" not in missed and sum(missed.values()) >= 1
    assert by_kind["product"]["rule_fail"] == 1
    row["episode"].update(final=None, stop_reason="budget_exceeded: 12 calls")
    by_kind, _, _ = af.analyse({"t": row}, {"t": task}, Store(), LexicalTitleSim())
    assert by_kind["product"]["budget_exceeded"] == 1                                    # 没提交的按结束原因细分


def test_the_teacher_note_reaches_the_teacher_in_text_mode_too(tmp_path, monkeypatch):
    import shopsearch.llm
    from shopsearch.llm import LLMError

    took = _load_script("takeover")
    seen = []

    class Recorder:
        def __init__(self, model, **kwargs):
            self.usage = {"calls": 0}

        def __call__(self, messages, **overrides):
            seen.append(messages[0]["content"])
            raise LLMError("chat completion failed: HTTP 503")

    path, _ = _tasks(tmp_path)
    out = tmp_path / "student"
    assert run_script("eval_student", ["--tasks", path, "--out", out, "--policy", "noisy", "--noisy-ok", 0.0, "--threads", 2], monkeypatch) == 0
    monkeypatch.setattr(shopsearch.llm, "ChatClient", Recorder)
    run_script("takeover", ["--tasks", path, "--student-episodes", out, "--out", tmp_path / "t", "--policy", "api", "--model", "fake",
                            "--tool-mode", "text", "--teacher-note", "verify", "--attempts", 1, "--threads", 1], monkeypatch)
    assert seen and all(took.TEACHER_NOTES["verify"] in s for s in seen)


def _fake_eval_tree(tmp_path, n_ckpts=2):
    """eval_rl_run.sh 的沙盒：run_eval.sh 换成一个只会睡觉、收到 TERM 时留下记号再退出的替身。"""
    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    import shutil
    shutil.copy(os.path.join(SCRIPTS, "eval_rl_run.sh"), root / "scripts" / "eval_rl_run.sh")
    (root / "scripts" / "run_eval.sh").write_text(
        '#!/bin/bash\nmark="$PWD/marks/$2"\nmkdir -p "$PWD/marks"\necho $$ > "$mark.pid"\n'
        'trap \'sleep 0.5; echo stopped > "$mark.stopped"; exit 143\' TERM\n'
        'if [ -n "${QUICK:-}" ] && [ "$GPU" = "0" ]; then exit 0; fi\nsleep 60 &\nwait $!\n')
    for i in range(n_ckpts):
        d = root / "runs" / "x" / "checkpoints" / f"global_step_{(i + 1) * 50}" / "actor" / "huggingface"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_text("")
        (d / "model.safetensors").write_text("")
    return root


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@pytest.mark.parametrize("quick", [False, True])
def test_interrupting_the_checkpoint_evaluation_stops_both_evaluations(tmp_path, quick):
    import signal
    import time

    root = _fake_eval_tree(tmp_path)
    env = dict(os.environ, **({"QUICK": "1"} if quick else {}))
    proc = subprocess.Popen(["bash", "scripts/eval_rl_run.sh", "runs/x", "a1"], cwd=root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    marks = root / "marks"
    deadline = time.time() + 20
    while time.time() < deadline and not ((marks / "a1-step50.pid").exists() and (marks / "a1-step100.pid").exists()):
        time.sleep(0.1)
    pids = {name: int((marks / f"{name}.pid").read_text()) for name in ("a1-step50", "a1-step100")}
    time.sleep(0.5)                                                                     # quick 时让第 0 张卡的那份先结束
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 130, out
    running = ["a1-step100"] if quick else ["a1-step50", "a1-step100"]
    for name in running:
        assert (marks / f"{name}.stopped").exists(), (name, out)                        # 评测收到了停止信号，而且脚本等它收尾完才退出
    assert not any(_alive(pid) for pid in pids.values())


# ---------------------------------------------------------------- 从中途存下的权重接着训练

def test_resuming_keeps_the_original_reference_model_and_reshuffles_the_tasks(launcher):
    tmp_path, env, _ = launcher
    (tmp_path / "step50").mkdir()
    (tmp_path / "step50" / "config.json").write_text("{}")
    real = os.path.realpath(tmp_path)
    # 默认：参照就是起点，不额外传参数；洗牌的种子就是 SEED
    done = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/plain")
    assert done.returncode == 0, done.stdout + done.stderr
    args = json.load(open(tmp_path / "runs" / "plain" / "trainer_args.json"))["args"]
    assert "actor_rollout_ref.ref.model" not in args and args["data.seed"] == "1"
    # 接着训练：起点是中途的权重，参照仍是最初的模型，洗牌换种子
    done = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/resumed", INIT="step50", REF="init", DATA_SEED="51")
    assert done.returncode == 0, done.stdout + done.stderr
    args = json.load(open(tmp_path / "runs" / "resumed" / "trainer_args.json"))["args"]
    assert os.path.realpath(args["actor_rollout_ref.model.path"]) == os.path.join(real, "step50")
    ref = args["actor_rollout_ref.ref.model"]
    assert ref.startswith('{path:"') and os.path.realpath(ref[len('{path:"'):-2]) == os.path.join(real, "init")
    assert args["data.seed"] == "51" and "KL 的参照模型" in done.stdout
    # 参照模型的目录不存在：不开跑
    assert _run_launcher(tmp_path, env, GROUP="A", OUT="runs/x", REF="nowhere").returncode != 0


def test_the_chain_can_skip_preparation_and_evaluate_an_earlier_run_too(tmp_path):
    root, env = _chain_sandbox(tmp_path)
    (root / "rl" / "run_rl.sh").write_text(f"#!/bin/bash\necho \"$OUT $STEPS $REF $DATA_SEED $INIT\" > '{root}/rl_started'\nexit 0\n")
    (root / "scripts" / "eval_rl_run.sh").write_text(f"#!/bin/bash\necho \"$1 $2\" >> '{root}/evaluated'\necho '| 模型 | 题数 |'\n")
    # 没有现成的训练数据：什么都不做，也不关机
    done = _run_chain(root, env, SKIP_PREP="1")
    assert done.returncode == 2 and not (root / "rl_started").exists() and not (root / "powered_off").exists()
    (root / "data/rl/train.parquet").write_text("x")
    done = _run_chain(root, env, SKIP_PREP="1", ON_DONE="eval_shutdown", OUT="runs/rl/groupA_seed1_from50", STEPS="100", REF="runs/e1a/epoch_3",
                      DATA_SEED="51", INIT="runs/rl/groupA_seed1/checkpoints/global_step_50/actor/huggingface",
                      EVAL_PREFIX="a1from50", EVAL_ALSO="runs/rl/groupA_seed1:a1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (root / "data/pools/rl_train.ids.txt").exists()                           # 没有重新挑题
    assert (root / "rl_started").read_text().split() == ["runs/rl/groupA_seed1_from50", "100", "runs/e1a/epoch_3", "51",
                                                         "runs/rl/groupA_seed1/checkpoints/global_step_50/actor/huggingface"]
    assert (root / "evaluated").read_text().splitlines() == ["runs/rl/groupA_seed1_from50 a1from50", "runs/rl/groupA_seed1 a1"]
    assert (root / "runs/rl/groupA_seed1/eval_summary.txt").exists() and (root / "powered_off").exists()


# ---------------------------------------------------------------- 关机前把结果拉回本地

def _finished_eval_tree(tmp_path, summary_rc=0):
    """评测一跑就完成（留下 run.json）、汇总脚本换成替身的沙盒。"""
    root = _fake_eval_tree(tmp_path, n_ckpts=1)
    (root / "scripts" / "run_eval.sh").write_text('#!/bin/bash\nmkdir -p "$3"\necho "{}" > "$3/run.json"\n')
    (root / "env" / "bin").mkdir(parents=True)
    py = root / "env" / "bin" / "python"
    py.write_text(f"#!/bin/bash\necho '| 模型 | 题数 |'\nexit {summary_rc}\n")
    py.chmod(0o755)
    (root / "data").mkdir()
    return root, dict(os.environ, RL_ENV=str(root / "env"))


def test_the_evaluation_does_not_wait_for_anyone_unless_asked_to(tmp_path):
    root, env = _finished_eval_tree(tmp_path)
    done = subprocess.run(["bash", "scripts/eval_rl_run.sh", "runs/x", "a1"], cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "| 模型 |" in done.stdout and "RESULTS_READY" not in done.stdout


def test_the_evaluation_waits_until_the_results_have_been_fetched(tmp_path):
    import time

    root, env = _finished_eval_tree(tmp_path)
    (root / "data" / "hold_for_pull").write_text("")
    proc = subprocess.Popen(["bash", "scripts/eval_rl_run.sh", "runs/x", "a1"], cwd=root, env=dict(env, HOLD_SECONDS="60"),
                            stdout=open(root / "summary.txt", "w"), stderr=subprocess.STDOUT)
    deadline = time.time() + 20
    while time.time() < deadline and "RESULTS_READY" not in (root / "summary.txt").read_text():
        time.sleep(0.1)
    text = (root / "summary.txt").read_text()
    assert "RESULTS_READY" in text and text.index("| 模型 |") < text.index("RESULTS_READY")   # 汇总表先写完，才打出记号
    time.sleep(1)
    assert proc.poll() is None                                                               # 还在等
    (root / "data" / "pulled_ok").write_text("")
    assert proc.wait(timeout=20) == 0
    assert "本地已经取走结果" in (root / "summary.txt").read_text()


def test_the_wait_gives_up_after_its_limit_and_keeps_the_exit_code(tmp_path):
    root, env = _finished_eval_tree(tmp_path, summary_rc=3)
    (root / "data" / "hold_for_pull").write_text("")
    done = subprocess.run(["bash", "scripts/eval_rl_run.sh", "runs/x", "a1"], cwd=root, env=dict(env, HOLD_SECONDS="5"),
                          capture_output=True, text=True, timeout=40)
    assert done.returncode == 3, done.stdout + done.stderr                                   # 汇总失败的退出码原样带出来
    assert "RESULTS_READY" in done.stdout and "没有等到" in done.stdout


def _pull_sandbox(tmp_path):
    """pull_results.sh 的沙盒：ssh 和 rsync 换成在本机目录之间干活的替身；stub/down 存在时两者都连不上。"""
    import shutil

    local, remote, stub = tmp_path / "local", tmp_path / "remote", tmp_path / "stub"
    (local / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(SCRIPTS, "pull_results.sh"), local / "scripts" / "pull_results.sh")
    for d in ("runs/x/eval_dev_step50", "runs/e1a/eval_dev_epoch3", "data/logs"):
        (remote / d).mkdir(parents=True)
    (remote / "runs/x/train.out").write_text("step:1\n")
    (remote / "runs/x/eval_dev_step50/run.json").write_text("{}")
    (remote / "runs/e1a/eval_dev_epoch3/run.json").write_text("{}")
    (remote / "data/logs/rl_chain.log").write_text("chain\n")
    (remote / "data/pulled_ok").write_text("上一次留下的")
    stub.mkdir()
    (stub / "ssh").write_text('#!/bin/bash\n[ -f "$STUB/down" ] && exit 255\nfor last; do :; done\nexec bash -c "$last"\n')
    (stub / "rsync").write_text(
        '#!/bin/bash\n[ -f "$STUB/down" ] && exit 255\necho "$*" >> "$STUB/rsync.log"\nargs=(); skip=0\n'
        'for a in "$@"; do\n  if [ "$skip" -eq 1 ]; then skip=0; continue; fi\n'
        '  case "$a" in -e|--exclude|--include) skip=1 ;; -*) ;; *) args+=("$a") ;; esac\ndone\n'
        'src="${args[0]#*:}"; dest="${args[1]}"\n[ -d "$src" ] || exit 23\nmkdir -p "$dest"\ncp -R "$src". "$dest"\n')
    for name in ("ssh", "rsync"):
        (stub / name).chmod(0o755)
    env = dict(os.environ, PATH=f"{stub}{os.pathsep}{os.environ['PATH']}", STUB=str(stub), HOST="root@server", PORT="1",
               REMOTE=str(remote), INTERVAL="0.2", GONE_AFTER="5")
    return local, remote, stub, env


def _wait_for(condition, seconds=20):
    import time

    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


def test_pulling_results_releases_the_server_only_after_the_final_results_are_local(tmp_path):
    local, remote, stub, env = _pull_sandbox(tmp_path)
    proc = subprocess.Popen(["bash", "scripts/pull_results.sh", "runs/x/"], cwd=local, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert _wait_for(lambda: (local / "runs/x/train.out").exists() and (local / "runs/x/server_logs/rl_chain.log").exists())
        assert (remote / "data/hold_for_pull").exists()
        assert not (remote / "data/pulled_ok").exists()                    # 上一次留下的记号被清掉了，评测还没完就不放行
        assert (local / "runs/e1a/eval_dev_epoch3/run.json").exists()      # 基准的评测也拉回来了
        assert "--exclude checkpoints/" in (stub / "rsync.log").read_text()
        (remote / "runs/x/eval_summary.txt").write_text("| 模型 | 题数 |\n\nRESULTS_READY 12-08 22:40:00：等本地把结果取走\n")
        assert _wait_for(lambda: (remote / "data/pulled_ok").exists())
        assert "| 模型 |" in (local / "runs/x/eval_summary.txt").read_text()
        (stub / "down").write_text("")                                     # 服务器关机
        out, _ = proc.communicate(timeout=20)
    finally:
        proc.kill()
    assert proc.returncode == 0, out
    assert "已通知服务器可以关机" in out and "关机了" in out


def test_pulling_results_stops_with_an_error_when_the_server_vanishes_before_the_evaluation_ends(tmp_path):
    local, remote, stub, env = _pull_sandbox(tmp_path)
    proc = subprocess.Popen(["bash", "scripts/pull_results.sh", "runs/x"], cwd=local, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert _wait_for(lambda: (local / "runs/x/train.out").exists())
        (stub / "down").write_text("")
        out, _ = proc.communicate(timeout=30)
    finally:
        proc.kill()
    assert proc.returncode == 2, out
    assert not (remote / "data/pulled_ok").exists()
    assert (local / "runs/x/train.out").read_text() == "step:1\n"          # 之前拉到的内容留在本地


# ---------------------------------------------------------------- 最终评测（测试集 + 官方 750 题）

def _final_eval_tree(tmp_path, lines=250):
    """run_final_eval.sh 的沙盒：run_eval.sh 换成记下参数、留下 run.json 的替身（FAIL_ON 指定的那套题不留，退出码 3）。"""
    import shutil

    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(SCRIPTS, "run_final_eval.sh"), root / "scripts" / "run_final_eval.sh")
    (root / "scripts" / "run_eval.sh").write_text(
        '#!/bin/bash\necho "$TASKS|$*" >> calls.txt\ncase "$3" in *"eval_${FAIL_ON:-none}") exit 3 ;; esac\n'
        'mkdir -p "$3"\necho "{}" > "$3/run.json"\n')
    (root / "ShoppingBench" / "data").mkdir(parents=True)
    for kind in ("product", "shop", "voucher"):
        (root / "ShoppingBench" / "data" / f"synthesize_{kind}_test.jsonl").write_text(
            "".join(json.dumps({"query": f"{kind}{i}"}) + "\n" for i in range(lines)))
    return root


def test_final_evaluation_runs_the_test_set_then_the_official_tasks(tmp_path):
    root = _final_eval_tree(tmp_path)
    cmd = ["bash", "scripts/run_final_eval.sh", "runs/m", "m1", "runs/final/m1/"]
    done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (root / "calls.txt").read_text().splitlines() == [
        "data/tasks/tasks.test.clean.jsonl|runs/m m1 runs/final/m1/eval_test",
        "data/tasks/official_test.jsonl|runs/m m1 runs/final/m1/eval_official --official-out runs/final/m1/eval_official/official_rollouts.jsonl"]
    official = [json.loads(line)["query"] for line in open(root / "data/tasks/official_test.jsonl")]
    assert len(official) == 750 and (official[0], official[250], official[500]) == ("product0", "shop0", "voucher0")
    again = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)       # 评过的跳过
    assert again.returncode == 0 and again.stdout.count("跳过") == 2
    assert len((root / "calls.txt").read_text().splitlines()) == 2


def test_final_evaluation_carries_on_after_one_set_fails_and_reports_it(tmp_path):
    root = _final_eval_tree(tmp_path)
    env = dict(os.environ, FAIL_ON="test", SETS="test dev", EVAL_ARGS="--limit 5")
    done = subprocess.run(["bash", "scripts/run_final_eval.sh", "runs/m", "m1", "runs/final/m1"], cwd=root, env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "退出码 3" in done.stdout
    assert (root / "calls.txt").read_text().splitlines()[1] == "data/tasks/tasks.dev.clean.jsonl|runs/m m1 runs/final/m1/eval_dev --limit 5"
    assert (root / "runs/final/m1/eval_dev/run.json").exists() and not (root / "runs/final/m1/eval_test").exists()


def test_final_evaluation_refuses_an_incomplete_official_set_and_unknown_names(tmp_path):
    root = _final_eval_tree(tmp_path, lines=249)
    done = subprocess.run(["bash", "scripts/run_final_eval.sh", "runs/m", "m1", "runs/final/m1"], cwd=root,
                          env=dict(os.environ, SETS="official"), capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "不是 750 行" in done.stdout
    assert not (root / "calls.txt").exists() and not (root / "data/tasks/official_test.jsonl").exists()
    bad = subprocess.run(["bash", "scripts/run_final_eval.sh", "runs/m", "m1", "runs/final/m1"], cwd=root,
                         env=dict(os.environ, SETS="train"), capture_output=True, text=True, timeout=30)
    assert bad.returncode == 1 and "不认识的题目名" in bad.stdout


def _after_rl_tree(tmp_path, steps=(65, 115)):
    """after_rl_eval.sh 的沙盒：评测、汇总、关机都换成只记一笔的替身。"""
    import shutil

    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(SCRIPTS, "after_rl_eval.sh"), root / "scripts" / "after_rl_eval.sh")
    (root / "scripts" / "eval_rl_run.sh").write_text('#!/bin/bash\necho "dev|$*" >> calls.txt\nexit ${DEV_RC:-0}\n')
    (root / "scripts" / "run_final_eval.sh").write_text(
        '#!/bin/bash\necho "final|$GPU|$PORT|$*" >> calls.txt\n[ -n "${FINAL_FAIL:-}" ] && exit 4\n'
        'for s in test official; do mkdir -p "$3/eval_$s"; echo "{}" > "$3/eval_$s/run.json"; done\n')
    (root / "scripts" / "summarize_results.py").write_text(
        'import sys\nopen("calls.txt", "a").write("sum|" + " ".join(sys.argv[1:]) + "\\n")\n')
    (root / "off.sh").write_text('#!/bin/bash\necho "off" >> calls.txt\n')
    os.chmod(root / "off.sh", 0o755)
    for step in steps:
        d = root / "runs/rl/gB/checkpoints" / f"global_step_{step}" / "actor/huggingface"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_text("")
    for s in ("test", "official"):
        (root / "runs/final/e1a" / f"eval_{s}").mkdir(parents=True)
        (root / "runs/final/e1a" / f"eval_{s}" / "run.json").write_text("{}")
    env = dict(os.environ, SHUTDOWN_CMD=str(root / "off.sh"), SHUTDOWN_DELAY="0", POLL_SECONDS="1",
               TRAIN_PATTERN="no-such-training-process-zzz")      # 服务器上跑测试时真的有训练在跑，不能认它
    return root, env


def test_after_rl_evaluates_every_checkpoint_on_all_three_sets_then_powers_off(tmp_path):
    root, env = _after_rl_tree(tmp_path)
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB/", "b1"], cwd=root, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = (root / "calls.txt").read_text().splitlines()
    assert calls[0] == "dev|runs/rl/gB b1" and calls[-1] == "off"
    finals = sorted(c for c in calls if c.startswith("final|"))
    assert finals == [                                   # 训练终点那份在第 0 张卡，两份各占一张卡
        "final|0|8000|runs/rl/gB/checkpoints/global_step_115/actor/huggingface b1-step115 runs/final/b1_step115",
        "final|1|8001|runs/rl/gB/checkpoints/global_step_65/actor/huggingface b1-step65 runs/final/b1_step65"]
    sums = [c for c in calls if c.startswith("sum|")]
    assert sums[0] == ("sum|runs/final/e1a/eval_test runs/final/b1_step115/eval_test runs/final/b1_step65/eval_test "
                       "--baseline runs/final/e1a/eval_test --names e1a,b1_step115,b1_step65")
    assert len(sums) == 2 and "eval_official" in sums[1]
    assert (root / "runs/rl/gB/eval_summary.txt").exists() and (root / "runs/final/summary_official_b1.txt").exists()


def test_after_rl_still_powers_off_when_evaluations_fail_or_nothing_was_saved(tmp_path):
    root, env = _after_rl_tree(tmp_path)
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root,
                          env=dict(env, DEV_RC="7", FINAL_FAIL="1"), capture_output=True, text=True, timeout=60)
    calls = (root / "calls.txt").read_text().splitlines()
    assert done.returncode == 0 and "退出码 7" in done.stdout and done.stdout.count("退出码 4") == 2
    assert calls[-1] == "off" and len([c for c in calls if c.startswith("final|")]) == 2
    empty, env2 = _after_rl_tree(tmp_path / "second", steps=())
    none = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=empty, env=env2,
                          capture_output=True, text=True, timeout=60)
    assert none.returncode == 1 and "没有存好的权重" in none.stdout
    assert (empty / "calls.txt").read_text().splitlines() == ["off"]


def test_after_rl_waits_for_the_training_process_and_can_skip_the_shutdown(tmp_path):
    root, env = _after_rl_tree(tmp_path)
    import time

    # 睡眠进程由一个马上退出的 bash 启动：这样它不是测试进程的子进程，结束后不会留下"还查得到"的僵尸
    pid = subprocess.run(["bash", "-c", "sleep 3 > /dev/null 2>&1 & echo $!"], capture_output=True, text=True).stdout.strip()
    started = time.time()
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1", pid], cwd=root,
                          env=dict(env, ON_DONE="none"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and time.time() - started >= 2.5
    calls = (root / "calls.txt").read_text().splitlines()
    assert "off" not in calls and calls[0].startswith("dev|") and "按设定不关机" in done.stdout
    bad = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1", "abc"], cwd=root, env=env,
                         capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1 and "进程号" in bad.stdout


def _write_safetensors(path, tensors, truncate=0):
    """写一个结构合法的 .safetensors（文件头 + 全零的数据区）。truncate：数据区少写几个字节。"""
    import struct

    sizes = {"BF16": 2, "F32": 4}
    meta, offset = {}, 0
    for k, (dt, shape) in tensors.items():
        n = sizes[dt]
        for dim in shape:
            n *= dim
        meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    head = json.dumps(meta).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"\0" * (offset - truncate))


def _merge_tree(tmp_path, merged=None, truncate=0, values_ok=True):
    """merge_fsdp_ckpt.sh 的沙盒：两个分片文件、参照模型、按 merged.json 写出结果的合并替身、数值核对的替身。"""
    import shutil

    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(SCRIPTS, "merge_fsdp_ckpt.sh"), root / "scripts" / "merge_fsdp_ckpt.sh")
    actor = root / "runs/rl/gB/checkpoints/global_step_115/actor"
    (actor / "huggingface").mkdir(parents=True)
    (actor / "huggingface" / "config.json").write_text('{"from": "training"}')
    (actor / "fsdp_config.json").write_text('{"FSDP_version": 1, "world_size": 2}')
    for rank in (0, 1):
        (actor / f"model_world_size_2_rank_{rank}.pt").write_text("shard")
    ref = root / "runs/e1a/epoch_3"
    ref.mkdir(parents=True)
    _write_safetensors(ref / "model.safetensors", {"model.embed_tokens.weight": ("BF16", [2, 3]), "b.weight": ("BF16", [4])})
    if merged is None:      # 框架存的会多一份 lm_head.weight，应当放行
        merged = {"model.embed_tokens.weight": ("BF16", [2, 3]), "b.weight": ("BF16", [4]), "lm_head.weight": ("BF16", [2, 3])}
    (root / "merged.json").write_text(json.dumps({"tensors": merged, "truncate": truncate}))
    (root / "fake_merger.py").write_text(
        "import json, struct, sys\n"
        "out = sys.argv[sys.argv.index('--target_dir') + 1]\n"
        "assert sys.argv[1:4] == ['merge', '--backend', 'fsdp']\n"
        "spec = json.load(open('merged.json'))\n"
        "meta, off = {}, 0\n"
        "for k, (dt, shape) in spec['tensors'].items():\n"
        "    n = {'BF16': 2, 'F32': 4}[dt]\n"
        "    for d in shape: n *= d\n"
        "    meta[k] = {'dtype': dt, 'shape': shape, 'data_offsets': [off, off + n]}; off += n\n"
        "head = json.dumps(meta).encode()\n"
        "open(out + '/model.safetensors', 'wb').write(struct.pack('<Q', len(head)) + head + bytes(off - spec['truncate']))\n"
        "open(out + '/config.json', 'w').write('{\"from\": \"merger\"}')\n"
        "open('merger_calls.txt', 'a').write('x')\n")
    (root / "value_check.sh").write_text('#!/bin/bash\necho "values|$1|$2" >> value_calls.txt\n' + ("exit 0\n" if values_ok else "echo 数值核对不通过; exit 1\n"))
    env = dict(os.environ, MERGER_CMD="python3 fake_merger.py", VALUE_CHECK_CMD="bash value_check.sh", MIN_FREE_GB="0")
    return root, actor, env


MERGE_CMD = ["bash", "scripts/merge_fsdp_ckpt.sh", "runs/rl/gB/checkpoints/global_step_115/actor"]


def test_merging_shards_keeps_them_by_default_and_links_the_result(tmp_path):
    root, actor, env = _merge_tree(tmp_path)
    other = tmp_path / "other_disk/b1_step115"
    done = subprocess.run(MERGE_CMD[:2] + [MERGE_CMD[2] + "/"], cwd=root, env=dict(env, MERGE_DIR=str(other)),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "结构核对通过：3 个张量" in done.stdout, done.stdout + done.stderr
    hf = actor / "huggingface"
    assert len(list(actor.glob("model_world_size_*"))) == 2
    assert (hf / "model.safetensors").is_symlink() and (hf / "model.safetensors").exists() and (hf / "MERGED_OK").exists()
    assert json.load(open(hf / "config.json")) == {"from": "merger"}
    assert (other / ".verified").exists() and not (other / ".merging").exists()
    assert (root / "value_calls.txt").read_text().count("values|") == 1          # 数值核对确实被调用了
    again = subprocess.run(MERGE_CMD, cwd=root, env=dict(env, MERGE_DIR=str(other)), capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and "已经合并过" in again.stdout
    assert (root / "merger_calls.txt").read_text() == "x"


def test_merging_shards_deletes_them_only_when_asked_and_only_after_every_check_passes(tmp_path):
    root, actor, env = _merge_tree(tmp_path)
    done = subprocess.run(MERGE_CMD, cwd=root, env=dict(env, DELETE_SHARDS="1"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    hf = actor / "huggingface"
    assert not list(actor.glob("model_world_size_*")) and not (actor / "merged_tmp").exists() and not (actor / ".hf_staging").exists()
    assert (hf / "model.safetensors").is_file() and not (hf / "model.safetensors").is_symlink() and (hf / "MERGED_OK").exists()
    cases = (
        ("f32", dict(merged={"model.embed_tokens.weight": ("F32", [2, 3]), "b.weight": ("BF16", [4])}), "精度不是 bfloat16"),
        ("missing", dict(merged={"model.embed_tokens.weight": ("BF16", [2, 3])}), "缺 1 个"),
        ("shape", dict(merged={"model.embed_tokens.weight": ("BF16", [2, 3]), "b.weight": ("BF16", [5])}), "形状不一致"),
        ("tied", dict(merged={"model.embed_tokens.weight": ("BF16", [2, 3]), "b.weight": ("BF16", [4]), "lm_head.weight": ("BF16", [9, 1])}),
         "lm_head.weight 的形状和词向量不同"),
        ("truncated", dict(truncate=3), "文件不完整"),
        ("values", dict(values_ok=False), "数值核对不通过"),
    )
    for name, kwargs, words in cases:
        root2, actor2, env2 = _merge_tree(tmp_path / name, **kwargs)
        bad = subprocess.run(MERGE_CMD, cwd=root2, env=dict(env2, DELETE_SHARDS="1"), capture_output=True, text=True, timeout=60)
        assert bad.returncode == 1 and words in bad.stdout, name + bad.stdout + bad.stderr
        assert len(list(actor2.glob("model_world_size_*"))) == 2, name
        assert not list((actor2 / "huggingface").glob("*.safetensors")) and not (actor2 / "huggingface" / "MERGED_OK").exists()
        assert not (actor2 / "merged_tmp").exists(), name          # 半成品清掉了，不占着盘


def test_merging_resumes_from_a_verified_copy_after_the_shards_are_gone(tmp_path):
    """先删分片再发布的那条路：发布中途断了，重跑要能从核对过的那份接着发布，而不是报"没有分片"。"""
    root, actor, env = _merge_tree(tmp_path)
    other = tmp_path / "other_disk/b1_step115"
    first = subprocess.run(MERGE_CMD, cwd=root, env=dict(env, MERGE_DIR=str(other)), capture_output=True, text=True, timeout=60)
    assert first.returncode == 0
    # 摆成"分片已删、发布到一半"的现场：没有完成标记，huggingface 里没有权重，暂存目录里有半个文件
    hf = actor / "huggingface"
    (hf / "MERGED_OK").unlink()
    (hf / "model.safetensors").unlink()
    for shard in actor.glob("model_world_size_*"):
        shard.unlink()
    (actor / ".hf_staging").mkdir()
    (actor / ".hf_staging" / "model.safetensors").write_text("half")
    done = subprocess.run(MERGE_CMD, cwd=root, env=dict(env, MERGE_DIR=str(other), DELETE_SHARDS="1"),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "接着上次" in done.stdout, done.stdout + done.stderr
    assert (hf / "model.safetensors").is_file() and not (hf / "model.safetensors").is_symlink()
    assert (hf / "model.safetensors").stat().st_size > 20 and (hf / "MERGED_OK").exists()
    assert not other.exists() and not (actor / ".hf_staging").exists()
    assert (root / "merger_calls.txt").read_text() == "x"          # 没有重新合并


def test_merging_shards_does_nothing_when_the_disk_is_too_full(tmp_path):
    root, actor, env = _merge_tree(tmp_path)
    done = subprocess.run(MERGE_CMD, cwd=root, env=dict(env, MIN_FREE_GB="100000000"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "磁盘空间不够" in done.stdout
    assert not (actor / "merged_tmp").exists() and len(list(actor.glob("model_world_size_*"))) == 2


def test_half_published_checkpoints_are_not_evaluated(tmp_path):
    root, env = _after_rl_tree(tmp_path)
    a115 = root / "runs/rl/gB/checkpoints/global_step_115/actor"
    (a115 / "model_world_size_2_rank_0.pt").write_text("shard")          # 有权重文件，但分片还在、没有完成标记
    a65 = root / "runs/rl/gB/checkpoints/global_step_65/actor"
    (a65 / ".hf_staging").mkdir()                                        # 发布到一半
    (root / "scripts" / "merge_fsdp_ckpt.sh").write_text('#!/bin/bash\necho "merge|$1" >> calls.txt\nexit 1\n')
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root, env=env,
                          capture_output=True, text=True, timeout=60)
    calls = (root / "calls.txt").read_text().splitlines()
    assert done.returncode == 1 and "没有存好的权重" in done.stdout, done.stdout
    assert calls == ["merge|runs/rl/gB/checkpoints/global_step_115/actor", "off"]


def test_after_rl_merges_shards_first_and_skips_checkpoints_that_could_not_be_merged(tmp_path):
    root, env = _after_rl_tree(tmp_path)
    for step in (65, 115):
        actor = root / f"runs/rl/gB/checkpoints/global_step_{step}/actor"
        (actor / "huggingface" / "model.safetensors").unlink()
        (actor / "model_world_size_2_rank_0.pt").write_text("shard")
    # 合并的替身：记下参数；第 65 步装作磁盘放不下
    (root / "scripts" / "merge_fsdp_ckpt.sh").write_text(
        '#!/bin/bash\necho "merge|${DELETE_SHARDS:-0}|${MERGE_DIR:-}|$1" >> calls.txt\n'
        'case "$1" in *global_step_65*) exit 2 ;; esac\necho x > "$1/huggingface/model.safetensors"\ntouch "$1/huggingface/MERGED_OK"\n')
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root,
                          env=dict(env, MERGE_ROOT="/elsewhere"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = (root / "calls.txt").read_text().splitlines()
    assert calls[:3] == ["merge|0|/elsewhere/b1_step115|runs/rl/gB/checkpoints/global_step_115/actor",
                         "merge|0|/elsewhere/b1_step65|runs/rl/gB/checkpoints/global_step_65/actor",
                         "dev|runs/rl/gB b1"]
    finals = [c for c in calls if c.startswith("final|")]
    assert len(finals) == 1 and "global_step_115" in finals[0] and calls[-1] == "off"
    # 有同意删分片的标记文件时：原地合并并删分片
    root2, env2 = _after_rl_tree(tmp_path / "second")
    actor = root2 / "runs/rl/gB/checkpoints/global_step_115/actor"
    (actor / "huggingface" / "model.safetensors").unlink()
    (actor / "model_world_size_2_rank_0.pt").write_text("shard")
    shutil_copy = (root / "scripts" / "merge_fsdp_ckpt.sh").read_text()
    (root2 / "scripts" / "merge_fsdp_ckpt.sh").write_text(shutil_copy)
    (root2 / "data").mkdir(exist_ok=True)
    (root2 / "data" / "delete_shards_ok").write_text("")
    subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root2, env=env2,
                   capture_output=True, text=True, timeout=60)
    assert (root2 / "calls.txt").read_text().splitlines()[0] == "merge|1|/root/merged_ckpt/b1_step115|runs/rl/gB/checkpoints/global_step_115/actor"


def test_value_check_rebuilds_shards_the_way_the_framework_stores_them(tmp_path):
    """check_merged_vs_shards.py：切分过的参数沿切分维拼、复制的参数要求各份相同；合并结果错一个数就不通过。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from torch.distributed.tensor import Replicate, Shard

    check = _load_script(os.path.join("checks", "check_merged_vs_shards"))

    class Part:      # 和框架存的 DTensor 一样，带 _local_tensor 和 placements
        def __init__(self, t, placement):
            self._local_tensor, self.placements = t, (placement,)

    full = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 7
    assert torch.equal(check.rebuild([Part(full[:3], Shard(0)), Part(full[3:], Shard(0))]), full)
    assert torch.equal(check.rebuild([Part(full[:, :2], Shard(1)), Part(full[:, 2:], Shard(1))]), full)
    assert torch.equal(check.rebuild([Part(full, Replicate()), Part(full.clone(), Replicate())]), full)
    assert check.rebuild([Part(full, Replicate()), Part(full + 1, Replicate())]) is None
    assert torch.equal(check.rebuild([full[:2], full[2:]]), full)

    # 端到端（普通张量的分片）：对的通过，错一个数、多一个 NaN 都不通过
    actor, merged = tmp_path / "actor", tmp_path / "merged"
    actor.mkdir()
    merged.mkdir()
    (actor / "fsdp_config.json").write_text('{"FSDP_version": 1, "world_size": 2}')
    emb = torch.randn(8, 4)
    w = torch.randn(6, 4)
    torch.save({"model.embed_tokens.weight": emb[:4], "w": w[:3]}, actor / "model_world_size_2_rank_0.pt")
    torch.save({"model.embed_tokens.weight": emb[4:], "w": w[3:]}, actor / "model_world_size_2_rank_1.pt")
    json.dump({"model_type": "qwen3", "rope_theta": 1000000, "hidden_size": 8}, open(merged / "config.json", "w"))

    def run(tensors):
        save_file(tensors, str(merged / "model.safetensors"))
        return subprocess.run([sys.executable, os.path.join(SCRIPTS, "checks", "check_merged_vs_shards.py"), str(actor), str(merged)],
                              capture_output=True, text=True, timeout=120)

    good = {"model.embed_tokens.weight": emb.to(torch.bfloat16), "w": w.to(torch.bfloat16), "lm_head.weight": emb.to(torch.bfloat16)}
    ok = run(good)
    assert ok.returncode == 0 and "VALUES_OK" in ok.stdout, ok.stdout + ok.stderr
    wrong = dict(good, w=good["w"].clone())
    wrong["w"][5, 3] += 1
    bad = run(wrong)
    assert bad.returncode == 1 and "1 个张量和分片重新拼出来的不一样" in bad.stdout, bad.stdout + bad.stderr
    untied = run(dict(good, **{"lm_head.weight": (emb + 1).to(torch.bfloat16)}))
    assert untied.returncode == 1 and "lm_head.weight 和词向量不相同" in untied.stdout
    missing = run({"model.embed_tokens.weight": good["model.embed_tokens.weight"]})
    assert missing.returncode == 1 and "缺 1 个张量" in missing.stdout


def test_after_rl_does_nothing_while_the_training_process_is_still_alive(tmp_path):
    """接力脚本被单独杀掉、训练其实还在跑：不能合并、不能评测、更不能关机。"""
    root, env = _after_rl_tree(tmp_path)
    subprocess.run(["bash", "-c", "sleep 7.3173 > /dev/null 2>&1 &"])
    done = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root,
                          env=dict(env, TRAIN_PATTERN="[s]leep 7\\.3173", TRAIN_GRACE="2"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 3 and "不评测、不关机" in done.stdout, done.stdout + done.stderr
    assert not (root / "calls.txt").exists()
    # 训练进程在宽限时间内自己退出了：照常评测、关机
    subprocess.run(["bash", "-c", "sleep 2.4242 > /dev/null 2>&1 &"])
    later = subprocess.run(["bash", "scripts/after_rl_eval.sh", "runs/rl/gB", "b1"], cwd=root,
                           env=dict(env, TRAIN_PATTERN="[s]leep 2\\.4242", TRAIN_GRACE="30"), capture_output=True, text=True, timeout=60)
    assert later.returncode == 0 and (root / "calls.txt").read_text().splitlines()[-1] == "off"
