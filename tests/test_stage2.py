"""接管式纠错、筛选 RL 题、两次评测的对比。小模型用"会犯错的脚本策略"代替，老师用"知道答案"的脚本代替。"""

import json

import pytest

import shopsearch.llm
from conftest import PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK
from shopsearch import sft_data
from shopsearch.llm import LLMError
from shopsearch.pipeline import EXIT_PENDING, atomic_write_jsonl, commit_publish, read_jsonl, task_fingerprint
from test_pipeline import run_script
from test_sft_data import ToyTokenizer

BASE = [(PRODUCT_TASK, "product"), (SHOP_TASK, "shop"), (VOUCHER_TASK, "voucher"), (REFUSE_TASK, "refuse")]


def make_tasks(n_copies=6):
    """同样的四道题复制几份（题干加个编号），凑出足够多的题。"""
    tasks = []
    for c in range(n_copies):
        for task, kind in BASE:
            tasks.append(dict(task, task_id=f"{kind}-{c}", kind=kind, query=f"{task['query']} (order {c})"))
    return tasks


@pytest.fixture
def student_run(tmp_path, monkeypatch):
    """小模型（全部故意犯错）先把题做一遍。返回题目文件、小模型的记录文件、题目列表。"""
    tasks = make_tasks()
    path, out = tmp_path / "tasks.jsonl", tmp_path / "student"
    atomic_write_jsonl(str(path), tasks)
    argv = ["--tasks", path, "--out", out, "--policy", "noisy", "--noisy-ok", 0.0, "--threads", 2]
    assert run_script("eval_student", argv, monkeypatch) == 0
    return path, out / "episodes.jsonl", tasks


def test_takeover_produces_samples_that_only_learn_the_teacher_steps(student_run, tmp_path, monkeypatch):
    path, student, tasks = student_run
    out = tmp_path / "takeover"
    argv = ["--tasks", path, "--student-episodes", student, "--out", out, "--policy", "oracle", "--threads", 2]
    assert run_script("takeover", argv, monkeypatch) == 0
    samples = read_jsonl(str(out / "sft.jsonl"))
    by_id = {t["task_id"]: t for t in tasks}
    wrong = {r["task_id"] for r in read_jsonl(str(student))
             if r["score"]["reason"] not in ("success", "refuse_ok", "partial_ok")}
    assert wrong and {s["task_id"] for s in samples} == wrong          # 做错的题都被接管并纠正；做对的题不在里面
    assert not any(s["task_id"].startswith("refuse") for s in samples)
    tok = ToyTokenizer()
    for s in samples:
        k = s["takeover_step"]
        assert k >= 1 and s["assistant_mask"] == [0] * k + [1] * (len(s["assistant_mask"]) - k)
        assert s["task_fp"] == task_fingerprint(by_id[s["task_id"]])
        turns = [m["content"] for m in s["messages"] if m["role"] == "assistant"]
        text, _ = sft_data.render_chatml(s["messages"])
        enc = tok(text)
        e = sft_data.encode_sample(s, tok)
        learned = "".join(text[a:b] for (a, b), lab in zip(enc["offset_mapping"], e["labels"]) if lab != sft_data.IGNORE)
        assert learned == "".join(t + sft_data.IM_END for t in turns[k:])          # 小模型走的那几步不在学习目标里
        assert all(t in text for t in turns[:k])                                   # 但留在输入里
    # 重跑：不再调用老师，结果不变
    before = read_jsonl(str(out / "episodes.jsonl"))
    assert run_script("takeover", argv, monkeypatch) == 0
    assert read_jsonl(str(out / "episodes.jsonl")) == before and read_jsonl(str(out / "sft.jsonl")) == samples
    # 只要前 2 条
    assert run_script("takeover", argv + ["--max-samples", 2], monkeypatch) == 0
    assert read_jsonl(str(out / "sft.jsonl")) == samples[:2]


class FailingTeacher:
    """接口一直报错的老师。"""

    def __init__(self, model, **kwargs):
        self.usage = {}

    def complete(self, messages, tools=None, **overrides):
        raise LLMError("chat completion failed: HTTP 503")

    def __call__(self, messages, **overrides):
        raise LLMError("chat completion failed: HTTP 503")


def test_takeover_teacher_outage_never_publishes_and_resumes(student_run, tmp_path, monkeypatch):
    path, student, _ = student_run
    out = tmp_path / "takeover"
    monkeypatch.setattr(shopsearch.llm, "ChatClient", FailingTeacher)
    argv = ["--tasks", path, "--student-episodes", student, "--out", out, "--threads", 2, "--model", "fake"]
    assert run_script("takeover", argv, monkeypatch) == EXIT_PENDING
    assert not (out / "sft.jsonl").exists()
    # 换成能用的老师（脚本老师的配置指纹不同，之前的失败记录不算数）
    assert run_script("takeover", argv + ["--policy", "oracle"], monkeypatch) == 0
    assert len(read_jsonl(str(out / "sft.jsonl"))) > 0


def test_takeover_search_outage_is_not_recorded_as_a_permanent_replay_failure(student_run, tmp_path, monkeypatch):
    """搜索服务临时出错时必须中断这次运行，不能把题记成"重放对不上"然后永远跳过。"""
    import importlib.util
    import os
    import sys

    from shopsearch.client import SearchServiceError
    from shopsearch.rollout import ReplayError
    from test_pipeline import SCRIPTS

    assert issubclass(ReplayError, RuntimeError) and issubclass(SearchServiceError, RuntimeError)
    assert not issubclass(SearchServiceError, ReplayError)
    path, student, _ = student_run
    out = tmp_path / "takeover"
    argv = ["takeover", "--tasks", str(path), "--student-episodes", str(student), "--out", str(out), "--policy", "oracle", "--threads", "1"]
    spec = importlib.util.spec_from_file_location("script_takeover_outage", os.path.join(SCRIPTS, "takeover.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from conftest import CATALOG, FakeClient
    from shopsearch.client import DictProductStore
    monkeypatch.setattr(mod, "SearchClient", lambda url: FakeClient(CATALOG))
    monkeypatch.setattr(mod, "HttpProductStore", lambda client: DictProductStore(CATALOG))

    def outage(*args, **kwargs):
        raise SearchServiceError("connection refused")

    monkeypatch.setattr(mod, "continue_episode", outage)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SearchServiceError):
        mod.main()
    assert not (out / "sft.jsonl").exists()
    assert not any(r.get("status") == "replay_failed" for r in read_jsonl(str(out / "episodes.jsonl")))

    def diverged(*args, **kwargs):
        raise ReplayError("replay diverged at step 0")

    monkeypatch.setattr(mod, "continue_episode", diverged)           # 真的重放对不上：记下来，以后不再试
    mod.main()                                                       # 正常结束：这些题有了"用不了"的结论
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert rows and all(r["status"] == "replay_failed" for r in rows)
    assert read_jsonl(str(out / "sft.jsonl")) == []


def test_takeover_skips_student_trajectories_that_already_filled_the_context(student_run, tmp_path, monkeypatch, capsys):
    path, student, _ = student_run
    snapshot = student.parent / "first_pass.jsonl"                    # 接管读的是这份签过名的快照
    rows = read_jsonl(str(snapshot))
    victim = next(r for r in rows if r["score"]["reason"] not in ("success", "refuse_ok", "partial_ok"))
    victim["episode"]["stop_reason"] = "context_overflow: too long"
    atomic_write_jsonl(str(snapshot), rows)
    assert run_script("takeover", ["--tasks", path, "--student-episodes", student, "--out", tmp_path / "t0", "--policy", "oracle"],
                      monkeypatch) != 0                               # 快照被改过、和清单对不上：拒绝
    manifest = json.load(open(student.parent / "run.json", encoding="utf-8"))
    files = {name: str(student.parent / entry["path"]) for name, entry in manifest.pop("files").items()}
    commit_publish(str(student.parent), manifest, files)              # 重新签名，模拟"评测发布的就是这份"
    out = tmp_path / "takeover"
    assert run_script("takeover", ["--tasks", path, "--student-episodes", student, "--out", out, "--policy", "oracle"], monkeypatch) == 0
    assert victim["task_id"] not in {s["task_id"] for s in read_jsonl(str(out / "sft.jsonl"))}
    assert "上下文放不下" in capsys.readouterr().out


def test_takeover_rejects_student_records_from_another_batch(student_run, tmp_path, monkeypatch):
    path, student, tasks = student_run
    changed = tmp_path / "changed.jsonl"
    atomic_write_jsonl(str(changed), [dict(t, query=t["query"] + " please") for t in tasks])
    argv = ["--tasks", changed, "--student-episodes", student, "--out", tmp_path / "takeover", "--policy", "oracle"]
    assert run_script("takeover", argv, monkeypatch) != 0             # 题目内容变了：小模型的记录一条都对不上


def test_filter_keeps_only_tasks_solved_sometimes(tmp_path, monkeypatch):
    cands, per, out = tmp_path / "rl_candidates.ids.txt", tmp_path / "per_task.jsonl", tmp_path / "rl_train.ids.txt"
    ids = [f"t{i}" for i in range(9)]
    cands.write_text("".join(i + "\n" for i in ids))
    tasks = [dict(PRODUCT_TASK, task_id=f"t{i}", query=f"q{i}") for i in range(9)]
    tasks_path = tmp_path / "tasks.jsonl"
    atomic_write_jsonl(str(tasks_path), tasks)
    rows = [{"task_id": f"t{i}", "task_fp": task_fingerprint(tasks[i]), "kind": "product" if i < 5 else "shop", "n": 8, "n_success": i}
            for i in range(9)]
    def publish(per_rows, **info):
        """照 eval_student.py 的样子发布一批结果：每题结果 + 清单。"""
        atomic_write_jsonl(str(per), per_rows)
        commit_publish(str(tmp_path), dict({"samples": 8, "partial": False, "config_fp": "c"}, **info), {"per_task.jsonl": str(per)})

    publish(rows)
    argv = ["--per-task", per, "--candidates", cands, "--tasks", tasks_path, "--out", out, "--target", 3]
    assert run_script("filter_rl_tasks", argv, monkeypatch) == 0
    assert out.read_text().split() == ["t1", "t2", "t3", "t4", "t5", "t6"]      # 0 遍（太难）和 7、8 遍（太简单）被去掉
    # 没有办法核对题目内容（候选池旁边没有分池记录，也没给题目文件）：拒绝
    assert run_script("filter_rl_tasks", [a for a in argv if a not in ("--tasks", tasks_path)], monkeypatch) != 0
    # 题目在评测之后改过：题号还是那个题号，成绩却是旧题的，不能用
    atomic_write_jsonl(str(tasks_path), [dict(t, query=t["query"] + " changed") if t["task_id"] == "t3" else t for t in tasks])
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    atomic_write_jsonl(str(tasks_path), tasks)
    report = json.loads((tmp_path / "rl_train.ids.txt.report.json").read_text())
    assert report["n_kept"] == 6 and report["by_kind"]["product"] == {"太难": 1, "n": 5, "留下": 4}
    assert report["success_histogram"]["8"] == 1
    # 候选池里有题没做：默认不输出
    out.unlink()
    publish(rows[:6])
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0 and not out.exists()
    assert run_script("filter_rl_tasks", argv + ["--allow-partial"], monkeypatch) == 0
    assert out.read_text().split() == ["t1", "t2", "t3", "t4", "t5"]
    # 遍数不对、结果里有候选池之外的题：都拒绝
    publish(rows[:8] + [dict(rows[8], n=5)])
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    publish(rows + [{"task_id": "stranger", "task_fp": "x", "kind": "shop", "n": 8, "n_success": 3}])
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    # 清单和文件对不上、没有清单、清单说是试跑、清单里的遍数不同：都拒绝
    publish(rows)
    assert run_script("filter_rl_tasks", argv, monkeypatch) == 0
    atomic_write_jsonl(str(per), [dict(r, n_success=3) for r in rows])        # 清单写出之后文件被换过
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    publish(rows, partial=True)
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    assert run_script("filter_rl_tasks", argv + ["--allow-partial"], monkeypatch) == 0
    publish(rows, samples=4)
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0
    publish(rows)
    (tmp_path / "run.json").unlink()
    assert run_script("filter_rl_tasks", argv, monkeypatch) != 0


def test_eval_filter_and_compare_work_together(tmp_path, monkeypatch, capsys):
    tasks = make_tasks(8)
    path, cands = tmp_path / "tasks.jsonl", tmp_path / "ids.txt"
    atomic_write_jsonl(str(path), tasks)
    cands.write_text("".join(t["task_id"] + "\n" for t in tasks))
    runs = {}
    for name, p_ok in (("weak", 0.3), ("strong", 0.9)):
        out = tmp_path / name
        argv = ["--tasks", path, "--task-ids", cands, "--skip-batch-check", "--out", out, "--policy", "noisy",
                "--noisy-ok", p_ok, "--samples", 8, "--threads", 2]
        assert run_script("eval_student", argv, monkeypatch) == 0
        runs[name] = out / "per_task.jsonl"
    kept_path = tmp_path / "rl_train.ids.txt"
    assert run_script("filter_rl_tasks", ["--per-task", runs["weak"], "--candidates", cands, "--tasks", path, "--out", kept_path,
                                         "--target", 1], monkeypatch) == 0
    per = {r["task_id"]: r for r in read_jsonl(str(runs["weak"]))}
    kept = kept_path.read_text().split()
    assert kept and all(1 <= per[t]["n_success"] <= 6 for t in kept)
    assert not any(t.startswith("refuse") for t in kept)              # 拒绝题这个假模型 8 遍全对：太简单，被去掉
    capsys.readouterr()
    assert run_script("compare_runs", [runs["weak"], runs["strong"]], monkeypatch) == 0
    printed = capsys.readouterr().out
    assert "合计" in printed and "*" in printed.split("合计")[1].split("\n")[0]      # 强的明显更好：区间不含 0
