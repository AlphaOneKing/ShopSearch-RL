"""数据流水线的回归测试：续跑、接口失败、输入指纹、原子发布、分池。

脚本里的大模型客户端和搜索服务都换成替身，不发任何网络请求。
"""

import importlib.util
import json
import os
import random
import re
import sys
import threading
import time

import pytest

import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import qc, taskgen
from shopsearch.client import DictProductStore
from shopsearch.llm import LLMError
from shopsearch.pipeline import (EXIT_PENDING, atomic_write_jsonl, bounded_map, check_pool_batch, fingerprint,
                                 read_jsonl, task_fingerprint)
from shopsearch.scripted import OraclePolicy

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
BY_ID = {p["product_id"]: p for p in CATALOG}


# ---------------------------------------------------------------- 替身

class FakeChat:
    """代替 shopsearch.llm.ChatClient。reply(最后一条消息的文本, 全部消息) 返回回复，或者抛异常模拟接口报错。"""

    reply = None
    calls = []
    lock = threading.Lock()

    def __init__(self, model, **kwargs):
        self.usage = {"calls": 0}

    def __call__(self, messages, **overrides):
        with FakeChat.lock:
            FakeChat.calls.append(messages[-1]["content"])
            self.usage["calls"] += 1
        return FakeChat.reply(messages[-1]["content"], messages)


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setattr(shopsearch.llm, "ChatClient", FakeChat)
    FakeChat.calls = []
    FakeChat.reply = None
    return FakeChat


def run_script(name, argv, monkeypatch):
    """加载 scripts/ 下的脚本并运行 main()，返回退出码。搜索服务换成内存里的假商品库。"""
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "SearchClient"):
        monkeypatch.setattr(mod, "SearchClient", lambda url: FakeClient(CATALOG))
        monkeypatch.setattr(mod, "HttpProductStore", lambda client: DictProductStore(CATALOG))
    monkeypatch.setattr(sys, "argv", [name] + [str(a) for a in argv])
    try:
        mod.main()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    return 0


def make_blueprints(path, n=5):
    rows = []
    for i, pid in enumerate(["P1", "P2", "P3", "P4", "P5"][:n]):
        bp = taskgen.product_blueprint(BY_ID[pid], random.Random(i), simple=True)
        bp.update(kind="simple", split="train", task_id=f"train-simple-{i:05d}", with_dialogue=False)
        rows.append(bp)
    atomic_write_jsonl(path, rows)
    return rows


def render_reply(blueprints, fail=()):
    """按提示词里出现的商品标题找到对应的蓝图，把它的条件清单原样当作题干。fail 里的题号抛接口错误。"""
    def reply(prompt, messages):
        for bp in blueprints:
            if bp["reward"]["title"][0] in prompt:
                if bp["task_id"] in fail:
                    raise LLMError("chat completion failed: HTTP 503")
                # 和真实改写一样，不把需求清单每条开头的编号（"1. "）写进题干
                return json.dumps({"query": " ".join(re.sub(r"^\d+\.\s*", "", r) for r in bp["requirements"])})
        raise AssertionError("prompt does not match any blueprint")
    return reply


def audit_reply(tasks, fail=(), garbage=()):
    """反向提取的替身：给出与出题条件完全一致的提取结果。"""
    def reply(prompt, messages):
        for t in tasks:
            if qc.user_text(t) in prompt:
                if t["task_id"] in fail:
                    raise LLMError("chat completion failed: HTTP 503")
                if t["task_id"] in garbage:
                    return "sorry, I cannot do that"
                item = t["reward"]
                lo, hi = qc._expected_price(item)
                return json.dumps({"same_shop": False, "products": [{
                    "category": item["title"][0], "requirements": [t["query"]],
                    "price_min": lo, "price_max": hi, "services": item.get("service", [])}]})
        raise AssertionError("prompt does not match any task")
    return reply


# ---------------------------------------------------------------- 公共部件

def test_fingerprint_ignores_key_order_and_sees_content_changes():
    assert fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})
    t = dict(PRODUCT_TASK, task_id="x", shortcut=True)
    assert task_fingerprint(t) == task_fingerprint(dict(PRODUCT_TASK, task_id="y"))        # 题号和标记不算内容
    assert task_fingerprint(t) != task_fingerprint(dict(t, query=t["query"] + "!"))
    assert task_fingerprint(t) != task_fingerprint(dict(t, reward=dict(t["reward"], price=[{"less than": [0, 1]}])))


def test_atomic_write_keeps_old_file_when_writing_fails(tmp_path):
    path = tmp_path / "out.jsonl"
    atomic_write_jsonl(str(path), [{"a": 1}])

    def broken():
        yield {"a": 2}
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        atomic_write_jsonl(str(path), broken())
    assert read_jsonl(str(path)) == [{"a": 1}]
    assert os.listdir(tmp_path) == ["out.jsonl"]          # 临时文件已清理


def test_bounded_map_stops_submitting_after_the_consumer_stops():
    started = []

    def work(i):
        started.append(i)
        time.sleep(0.01)
        return i * 2

    seen = []
    for item, result, err in bounded_map(work, range(1000), threads=4):
        assert err is None and result == item * 2
        seen.append(item)
        if len(seen) == 10:
            break                                         # 相当于按了 Ctrl-C
    assert len(started) <= 10 + 8                         # 多出来的不超过窗口大小（线程数的 2 倍）


def test_bounded_map_reports_exceptions_per_item():
    def work(i):
        if i == 3:
            raise ValueError("boom")
        return i

    out = {item: (res, err) for item, res, err in bounded_map(work, range(6), threads=2)}
    assert isinstance(out[3][1], ValueError) and all(out[i] == (i, None) for i in range(6) if i != 3)


# ---------------------------------------------------------------- 改写

def test_render_all_requests_fail_exits_pending_and_fails_fast(tmp_path, chat, monkeypatch):
    bps = []
    for i in range(100):
        bp = taskgen.product_blueprint(BY_ID["P1"], random.Random(i), simple=True)
        bp.update(kind="simple", split="train", task_id=f"train-simple-{i:05d}", with_dialogue=False)
        bps.append(bp)
    atomic_write_jsonl(str(tmp_path / "bp.jsonl"), bps)
    out = tmp_path / "tasks.jsonl"

    def reply(prompt, messages):
        raise LLMError("chat completion failed: HTTP 401")

    chat.reply = reply
    code = run_script("render_queries", ["--blueprints", tmp_path / "bp.jsonl", "--out", out, "--threads", 2], monkeypatch)
    assert code == EXIT_PENDING
    assert not os.path.exists(out)                        # 没有成品
    assert len(chat.calls) <= 20 + 4                      # 一上来全失败就尽早停下，不把 100 个请求都发出去


def test_render_resume_only_redoes_failed_and_changed_tasks(tmp_path, chat, monkeypatch):
    bp_path, out = tmp_path / "bp.jsonl", tmp_path / "tasks.jsonl"
    bps = make_blueprints(str(bp_path))
    argv = ["--blueprints", bp_path, "--out", out, "--threads", 2]

    chat.reply = render_reply(bps, fail={"train-simple-00002"})
    assert run_script("render_queries", argv, monkeypatch) == EXIT_PENDING       # 一题 503
    assert not os.path.exists(out)                        # 这一批没做完：不发布成品，下游拿不到残缺的文件
    work = read_jsonl(str(out) + ".work.jsonl")           # 做完的 4 道记在工作记录里
    assert sorted(r["task_id"] for r in work) == [bp["task_id"] for bp in bps if bp["task_id"] != "train-simple-00002"]

    chat.calls.clear()
    chat.reply = render_reply(bps)
    assert run_script("render_queries", argv, monkeypatch) == 0                   # 恢复后只补失败的那道
    assert len(chat.calls) == 1 and len(read_jsonl(str(out))) == 5

    chat.calls.clear()
    assert run_script("render_queries", argv, monkeypatch) == 0                   # 输入完全相同：全部复用
    assert chat.calls == []

    # 同一个题号，判分条件变了：只有这道题重新改写，旧题不会被当成新题用
    bps[1]["reward"]["price"] = [{"less than": [0, 999]}]
    bps[1]["requirements"] = bps[1]["requirements"] + ["price less than 999"]
    atomic_write_jsonl(str(bp_path), bps)
    chat.calls.clear()
    chat.reply = render_reply(bps)
    assert run_script("render_queries", argv, monkeypatch) == 0
    assert len(chat.calls) == 1
    rows = {t["task_id"]: t for t in read_jsonl(str(out))}
    assert len(rows) == 5 and "999" in rows[bps[1]["task_id"]]["query"]

    # 成品已经完整。再改一道题并让它 503：成品文件必须原样保留，不能先被删掉一行
    before = open(out, encoding="utf-8").read()
    bps[3]["requirements"] = bps[3]["requirements"] + ["extra"]
    atomic_write_jsonl(str(bp_path), bps)
    chat.reply = render_reply(bps, fail={bps[3]["task_id"]})
    assert run_script("render_queries", argv, monkeypatch) == EXIT_PENDING
    assert open(out, encoding="utf-8").read() == before


def test_render_never_silently_drops_a_task(tmp_path, chat, monkeypatch):
    """模型对某道题总是不按格式输出：这道题要么明确记为放弃，要么让整批失败，不能悄悄少一道还报成功。"""
    bp_path, out = tmp_path / "bp.jsonl", tmp_path / "tasks.jsonl"
    bps = make_blueprints(str(bp_path), n=2)
    good = render_reply(bps)

    def reply(prompt, messages):
        return "not json at all" if bps[1]["reward"]["title"][0] in prompt else good(prompt, messages)

    chat.reply = reply
    argv = ["--blueprints", bp_path, "--out", out]
    assert run_script("render_queries", argv, monkeypatch) == 1          # 2 道里放弃 1 道，远超 2%：整批失败
    assert not os.path.exists(out)
    assert sum("not json" not in c for c in chat.calls) >= 0 and len(chat.calls) == 1 + 4     # 那道题试了 4 次
    # 明确允许放弃时才生成成品，而且放弃的题有记录
    chat.calls.clear()
    assert run_script("render_queries", argv + ["--max-dropped-share", 0.6], monkeypatch) == 0
    assert chat.calls == []                                # 放弃的结论已经记在工作记录里，不再重复请求
    assert [t["task_id"] for t in read_jsonl(str(out))] == [bps[0]["task_id"]]
    assert [r["task_id"] for r in read_jsonl(str(out) + ".dropped")] == [bps[1]["task_id"]]


def test_render_ignores_legacy_rows_without_fingerprint(tmp_path, chat, monkeypatch):
    bp_path, out = tmp_path / "bp.jsonl", tmp_path / "tasks.jsonl"
    bps = make_blueprints(str(bp_path), n=2)
    atomic_write_jsonl(str(out), [dict(bps[0], query="old text without fingerprint")])
    chat.reply = render_reply(bps)
    assert run_script("render_queries", ["--blueprints", bp_path, "--out", out], monkeypatch) == 0
    assert len(chat.calls) == 2                           # 没有指纹的旧题不算数，重新改写
    assert all("render_fp" in t for t in read_jsonl(str(out)))


# ---------------------------------------------------------------- 质检

def make_tasks(tmp_path, chat, monkeypatch):
    bp_path, path = tmp_path / "bp.jsonl", tmp_path / "tasks.jsonl"
    bps = make_blueprints(str(bp_path))
    chat.reply = render_reply(bps)
    assert run_script("render_queries", ["--blueprints", bp_path, "--out", path], monkeypatch) == 0
    chat.calls.clear()
    return path, read_jsonl(str(path))


QC_ARGS = ["--model", "fake", "--threads", 2, "--shortcut-share", 1.0]


def test_qc_all_requests_fail_keeps_previous_clean_file(tmp_path, chat, monkeypatch):
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    atomic_write_jsonl(str(out), [{"task_id": "from-an-earlier-run"}])

    def reply(prompt, messages):
        raise LLMError("chat completion failed: HTTP 401")

    chat.reply = reply
    assert run_script("qc_tasks", ["--tasks", path, "--out", out] + QC_ARGS, monkeypatch) == EXIT_PENDING
    assert read_jsonl(str(out)) == [{"task_id": "from-an-earlier-run"}]          # 旧文件原样保留
    assert len(read_jsonl(str(out) + ".pending")) == len(tasks)
    assert not os.path.exists(str(out) + ".rejected")


def test_qc_one_failure_is_pending_not_rejected_and_resume_only_redoes_it(tmp_path, chat, monkeypatch):
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    argv = ["--tasks", path, "--out", out] + QC_ARGS

    chat.reply = audit_reply(tasks, fail={"train-simple-00003"})
    assert run_script("qc_tasks", argv, monkeypatch) == EXIT_PENDING
    assert not os.path.exists(out)                        # 还有待重试的题：不发布残缺的 clean 文件
    assert [r["task_id"] for r in read_jsonl(str(out) + ".pending")] == ["train-simple-00003"]

    chat.calls.clear()
    chat.reply = audit_reply(tasks)
    assert run_script("qc_tasks", argv, monkeypatch) == 0
    assert len(chat.calls) == 1                           # 只补失败的那道
    assert len(read_jsonl(str(out))) == 5 and not os.path.exists(str(out) + ".pending")

    chat.calls.clear()
    assert run_script("qc_tasks", argv, monkeypatch) == 0  # 完全相同的输入：全部复用缓存
    assert chat.calls == []

    # 同一个题号改了题干：只有它重新审计
    tasks[0]["query"] = tasks[0]["query"] + " please"
    atomic_write_jsonl(str(path), tasks)
    chat.calls.clear()
    chat.reply = audit_reply(tasks)
    assert run_script("qc_tasks", argv, monkeypatch) == 0
    assert len(chat.calls) == 1


def test_qc_unparseable_reply_is_retried_then_left_pending(tmp_path, chat, monkeypatch):
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    chat.reply = audit_reply(tasks, garbage={"train-simple-00001"})
    code = run_script("qc_tasks", ["--tasks", path, "--out", out, "--audit-retries", 2] + QC_ARGS, monkeypatch)
    assert code == EXIT_PENDING
    assert len(chat.calls) == 4 + 3                       # 其余 4 题各 1 次，这一题当场试了 3 次
    assert [r["task_id"] for r in read_jsonl(str(out) + ".pending")] == ["train-simple-00001"]
    cache = read_jsonl(str(out) + ".audit_cache.jsonl")
    assert "train-simple-00001" not in {r["task_id"] for r in cache if "issues" in r}   # 没有被记成"题目不合格"
    assert [r["task_id"] for r in cache if r.get("unparseable")] == ["train-simple-00001"]  # 只记了一笔"这次回复结构不对"


def test_qc_real_mismatch_is_rejected_and_cached(tmp_path, chat, monkeypatch):
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    good = audit_reply(tasks)

    def reply(prompt, messages):
        text = good(prompt, messages)
        if qc.user_text(tasks[2]) in prompt:              # 提取结果里多出一个服务要求
            obj = json.loads(text)
            obj["products"][0]["services"] = sorted(set(obj["products"][0]["services"]) ^ {"official"})
            return json.dumps(obj)
        return text

    chat.reply = reply
    assert run_script("qc_tasks", ["--tasks", path, "--out", out] + QC_ARGS, monkeypatch) == 0
    assert tasks[2]["task_id"] not in {t["task_id"] for t in read_jsonl(str(out))}
    rejected = read_jsonl(str(out) + ".rejected")
    assert [r["task_id"] for r in rejected] == [tasks[2]["task_id"]] and "services" in rejected[0]["reason"]


# ---------------------------------------------------------------- 题干的确定性检查

def _bottle(query):
    return {"task_id": "x", "kind": "product", "query": query, "requirements": ["material: stainless steel", "capacity: 750 ml"],
            "reward": {"product_id": "B", "title": ["Acme Bottle"], "attributes": [{"material": ["stainless steel"]}],
                       "sku_options": [{"capacity": "750 ml"}], "price": [{"less than": [0, 150]}]}}


def test_user_text_audit_catches_changed_dropped_and_added_conditions():
    assert qc.audit_user_text(_bottle("a stainless steel bottle, 750 ml, under 150")) == []
    assert qc.audit_user_text(_bottle("stainless steel bottles of 750 ml, less than 150")) == []       # 单复数不算问题
    changed = qc.audit_user_text(_bottle("a stainless plastic bottle, 750 ml, under 150"))
    assert len(changed) == 1 and "material" in changed[0]
    dropped = qc.audit_user_text(_bottle("a stainless steel bottle under 150"))
    assert len(dropped) == 1 and "capacity" in dropped[0]
    added = qc.audit_user_text(_bottle("a stainless steel bottle, 750 ml and 500 ml, under 150"))
    assert len(added) == 1 and "500" in added[0]


def test_user_text_audit_handles_yes_no_values_and_size_prefix():
    task = {"task_id": "x", "kind": "product", "query": "a toy with battery included, size XL",
            "requirements": [], "reward": {"product_id": "T", "title": ["Toy"],
                                           "attributes": [{"battery_required": ["yes"]}], "sku_options": [{"size": "int:xl"}]}}
    assert qc.audit_user_text(task) == []
    assert qc.audit_user_text(dict(task, query="a toy, size XL")) != []


def test_price_conditions_are_intersected():
    assert qc._expected_price({"price": [{"less than": [0, 150]}, {"between": [50, 200]}]}) == (50, 150)
    assert qc._expected_price({"price": [{"greater than": [10, None]}, {"greater than": [30, None]}]}) == (30, None)
    assert qc._expected_price({"price": [{"less than": [0, 150]}]}) == (None, 150)


# ---------------------------------------------------------------- 老师采样

class OracleChat(FakeChat):
    """文本模式下的假老师：每道题用"知道答案"的脚本策略作答。fail 里的题第一次请求就报接口错误。"""

    tasks = []
    fail = set()
    policies = {}

    def __call__(self, messages, **overrides):
        query = messages[1]["content"]
        task = next(t for t in OracleChat.tasks if t["query"] == query)
        with FakeChat.lock:
            FakeChat.calls.append(task["task_id"])
        if task["task_id"] in OracleChat.fail:
            raise LLMError("chat completion failed: HTTP 503")
        key = (task["task_id"], threading.get_ident())
        if len(messages) == 2:
            OracleChat.policies[key] = OraclePolicy(task)
        last = messages[-1]
        internal = []
        if last["role"] == "user" and "<tool_response>" in last["content"]:
            body = last["content"].split("<tool_response>\n", 1)[1].rsplit("\n</tool_response>", 1)[0]
            internal = [{"role": "tool", "content": body}]
        return OracleChat.policies[key](internal)


@pytest.fixture
def teacher_setup(tmp_path, monkeypatch):
    tasks = [dict(t, task_id=f"t{i}", kind=k) for i, (t, k) in
             enumerate([(PRODUCT_TASK, "product"), (SHOP_TASK, "shop"), (VOUCHER_TASK, "voucher")])]
    path = tmp_path / "tasks.jsonl"
    atomic_write_jsonl(str(path), tasks)
    monkeypatch.setattr(shopsearch.llm, "ChatClient", OracleChat)
    FakeChat.calls = []
    OracleChat.tasks, OracleChat.fail, OracleChat.policies = tasks, set(), {}
    argv = ["--tasks", path, "--out", tmp_path / "teacher", "--tool-mode", "text", "--threads", 2, "--model", "fake"]
    return tasks, argv, tmp_path / "teacher"


def test_teacher_infra_failure_is_retried_on_resume(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    OracleChat.fail = {"t1"}
    assert run_script("sample_teacher", argv, monkeypatch) == EXIT_PENDING       # 一题 503
    assert not os.path.exists(out / "sft.jsonl")          # 这一批没做完：不发布训练样本
    assert {r["task_id"] for r in read_jsonl(str(out / "episodes.jsonl")) if r["accepted"]} == {"t0", "t2"}

    FakeChat.calls.clear()
    OracleChat.fail = set()
    assert run_script("sample_teacher", argv, monkeypatch) == 0                   # 恢复后这道题会继续做
    assert set(FakeChat.calls) == {"t1"}                                          # 其它题不再请求模型
    assert [r["task_id"] for r in read_jsonl(str(out / "sft.jsonl"))] == ["t0", "t1", "t2"]


def test_teacher_persistent_infra_failure_never_publishes_and_can_be_retried(teacher_setup, monkeypatch):
    """接口一直不通：重试到上限后停止自动重试，但不能把没有结果的题当成做完了去发布。"""
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    before = open(out / "sft.jsonl", encoding="utf-8").read()                    # 上一次完整的结果
    tasks[1]["query"] = tasks[1]["query"] + " please"                            # 一道题变了，需要重做
    atomic_write_jsonl(argv[1], tasks)
    OracleChat.tasks = tasks
    OracleChat.fail = {"t1"}                                                     # 而接口对它一直报 503
    FakeChat.calls.clear()
    strict = argv + ["--infra-retries", 1]
    codes = [run_script("sample_teacher", strict, monkeypatch) for _ in range(4)]
    assert codes == [EXIT_PENDING, 1, 1, 1]               # 先是待重试；超过上限后每次都以失败结束，绝不返回成功
    assert FakeChat.calls.count("t1") == 2                # 超过上限后不再空转请求
    assert open(out / "sft.jsonl", encoding="utf-8").read() == before            # 旧的成品始终原样保留

    OracleChat.fail = set()                               # 接口恢复
    assert run_script("sample_teacher", strict, monkeypatch) == 1                # 同样的命令不会自动重试
    assert run_script("sample_teacher", strict + ["--retry-infra"], monkeypatch) == 0
    assert [r["task_id"] for r in read_jsonl(str(out / "sft.jsonl"))] == ["t0", "t1", "t2"]


def test_teacher_can_explicitly_drop_infra_failed_tasks(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    OracleChat.fail = {"t1"}
    strict = argv + ["--infra-retries", 0]
    assert run_script("sample_teacher", strict, monkeypatch) == 1                # 0 次重试：第一次报错就停
    assert not os.path.exists(out / "sft.jsonl")
    assert run_script("sample_teacher", strict + ["--drop-infra-failed"], monkeypatch) == 0
    assert [r["task_id"] for r in read_jsonl(str(out / "sft.jsonl"))] == ["t0", "t2"]


def test_teacher_sft_is_rebuilt_from_episodes_without_calling_the_model(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    before = read_jsonl(str(out / "sft.jsonl"))
    assert len(before) == 3
    os.remove(out / "sft.jsonl")                          # 模拟"写完 episodes、还没写 sft 时中断"
    FakeChat.calls.clear()
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    assert FakeChat.calls == [] and read_jsonl(str(out / "sft.jsonl")) == before


def test_teacher_records_are_bound_to_task_content_and_config(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    tasks[0]["query"] = tasks[0]["query"] + " please"      # 同一个题号，题干变了
    atomic_write_jsonl(argv[1], tasks)
    OracleChat.tasks = tasks
    FakeChat.calls.clear()
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    assert set(FakeChat.calls) == {"t0"}                   # 只有这道题重做
    assert len(read_jsonl(str(out / "sft.jsonl"))) == 3
    # 换成脚本策略（另一种采样配置）：之前 api 策略的记录都不算这一批的
    FakeChat.calls.clear()
    oracle_argv = [a for a in argv if a not in ("--tool-mode", "text", "--model", "fake")] + ["--policy", "oracle"]
    assert run_script("sample_teacher", oracle_argv, monkeypatch) == 0
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert len({r["config_fp"] for r in rows}) == 2


# ---------------------------------------------------------------- 分池

def _pool_tasks(n_per_kind=40):
    tasks = []
    for kind, _ in taskgen.TASK_MIX:
        for i in range(n_per_kind):
            tasks.append({"task_id": f"train-{kind}-{i:05d}", "kind": kind, "query": f"{kind} {i}",
                          "target_product_ids": [f"{kind}{i}"], "target_shop_ids": [f"s-{kind}{i}"]})
    return tasks


def test_assign_pools_is_deterministic_exclusive_and_follows_the_mix(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    atomic_write_jsonl(str(path), _pool_tasks())
    argv = ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40]
    assert run_script("assign_pools", argv, monkeypatch) == 0

    def ids(name):
        return (out / f"{name}.ids.txt").read_text().split()

    first = {n: ids(n) for n in ("teacher", "rl_direct", "new", "reserve")}
    assert [len(first[n]) for n in ("teacher", "rl_direct", "new")] == [40, 20, 40]
    everything = [i for v in first.values() for i in v]
    assert len(everything) == len(set(everything)) == 240                      # 互不重叠，一道不漏
    assert sum(i.startswith("train-product-") for i in first["teacher"]) == 12  # 40 × 30%
    assert run_script("assign_pools", argv, monkeypatch) == 0                    # 重跑结果完全相同
    assert {n: ids(n) for n in first} == first
    # 池子大小变了：拒绝悄悄重分
    assert run_script("assign_pools", argv[:-1] + [30], monkeypatch) != 0
    assert {n: ids(n) for n in first} == first


def test_assign_pools_checks_quota_and_isolation(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    tasks = _pool_tasks()
    atomic_write_jsonl(str(path), tasks)
    too_big = ["--tasks", path, "--out-dir", out, "--teacher", 400, "--rl-direct", 20, "--new", 40]
    assert run_script("assign_pools", too_big, monkeypatch) != 0 and not os.path.exists(out)   # 题不够：不输出残缺的清单
    dev = tmp_path / "dev.jsonl"
    atomic_write_jsonl(str(dev), [{"task_id": "dev-0", "kind": "product", "target_product_ids": ["zzz"],
                                   "target_shop_ids": [tasks[0]["target_shop_ids"][0]]}])
    leaky = ["--tasks", path, "--out-dir", out, "--other", dev, "--teacher", 40, "--rl-direct", 20, "--new", 40]
    assert run_script("assign_pools", leaky, monkeypatch) != 0 and not os.path.exists(out)      # 与 dev 共用店铺：停


def test_finalize_rl_excludes_tasks_that_entered_sft(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    atomic_write_jsonl(str(path), _pool_tasks())
    assert run_script("assign_pools", ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40], monkeypatch) == 0
    teacher = (out / "teacher.ids.txt").read_text().split()
    sft = tmp_path / "sft.jsonl"
    fps = json.load(open(out / "pools.json", encoding="utf-8"))["task_fps"]
    atomic_write_jsonl(str(sft), [{"task_id": i, "task_fp": fps[i]} for i in teacher[:25]])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft], monkeypatch) == 0
    rl = (out / "rl_candidates.ids.txt").read_text().split()
    assert len(rl) == 100 - 25 and not set(rl) & set(teacher[:25])


def test_user_text_audit_allows_item_numbering_in_multi_item_tasks():
    items = [{"product_id": f"X{i}", "title": [f"Thing {c}"]} for i, c in enumerate("abcd")]
    task = {"task_id": "x", "kind": "shop", "requirements": [], "reward": items,
            "query": "(1) thing a (2) thing b (3) thing c (4) thing d, all 4 from the same shop"}
    assert qc.audit_user_text(task) == []
    assert qc.audit_user_text(dict(task, query=task["query"] + ", each 5 kg")) != []      # 5 不是编号，是多出来的条件


# ---------------------------------------------------------------- 第三轮审核补的回归

def test_teacher_failed_run_with_another_model_keeps_the_previous_sft(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    before = open(out / "sft.jsonl", encoding="utf-8").read()
    assert before.count("\n") == 3
    OracleChat.fail = {"t0", "t1", "t2"}                    # 换了模型，而且请求全部失败
    other = [a if a != "fake" else "another-model" for a in argv]
    assert run_script("sample_teacher", other, monkeypatch) == EXIT_PENDING
    assert open(out / "sft.jsonl", encoding="utf-8").read() == before            # 上一版完整的文件原样保留


def test_teacher_reapplies_current_thresholds_to_stored_episodes(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    assert len(read_jsonl(str(out / "sft.jsonl"))) == 3
    FakeChat.calls.clear()
    # 把推理长度上限改成 1 个字符：原来的轨迹都不再合格，不能因为记录里写着 accepted 就照旧导出
    assert run_script("sample_teacher", argv + ["--think-chars", 1, "--attempts", 1], monkeypatch) == 0
    assert FakeChat.calls == []                             # 用存下来的轨迹重新验收，不调用模型
    assert read_jsonl(str(out / "sft.jsonl")) == []
    assert run_script("sample_teacher", argv, monkeypatch) == 0                   # 门槛改回来，样本恢复
    assert len(read_jsonl(str(out / "sft.jsonl"))) == 3 and FakeChat.calls == []


def test_teacher_rescores_stored_episodes_when_the_judge_changes(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    rows = read_jsonl(str(out / "episodes.jsonl"))
    for r in rows:                                          # 伪造成"旧版判分程序判的，而且当时判错了"
        r["score"].update(judge_version="old", reason="rule_fail", evidence_found=False, final_grounded=False)
        r["accepted"] = False
    atomic_write_jsonl(str(out / "episodes.jsonl"), rows)
    os.remove(out / "sft.jsonl")
    FakeChat.calls.clear()
    assert run_script("sample_teacher", argv, monkeypatch) == 0
    assert FakeChat.calls == [] and len(read_jsonl(str(out / "sft.jsonl"))) == 3  # 用现在的判分程序重判，不重新采样


def test_teacher_refuses_a_pool_list_from_another_batch(teacher_setup, tmp_path, monkeypatch):
    tasks, argv, out = teacher_setup
    pools = tmp_path / "pools"
    path = argv[1]
    full = [dict(t, kind="product") for t in tasks]
    atomic_write_jsonl(path, full)
    OracleChat.tasks = full
    assert run_script("assign_pools", ["--tasks", path, "--out-dir", pools, "--teacher", 3, "--rl-direct", 0, "--new", 0,
                                       "--allow-short"], monkeypatch) == 0
    ids = pools / "teacher.ids.txt"
    with_pool = argv + ["--task-ids", ids]
    assert run_script("sample_teacher", with_pool, monkeypatch) == 0             # 同一批：正常
    assert all("task_fp" in r for r in read_jsonl(str(out / "sft.jsonl")))
    # 题号不变、题干改了，但没有重新分池：老师入口必须拒绝，不能拿旧清单配新题
    full[0]["query"] = full[0]["query"] + " please"
    atomic_write_jsonl(path, full)
    OracleChat.tasks = full
    FakeChat.calls.clear()
    assert run_script("sample_teacher", with_pool, monkeypatch) != 0
    assert FakeChat.calls == []
    os.remove(pools / "pools.json")                         # 清单旁边没有批次记录：同样拒绝
    assert run_script("sample_teacher", with_pool, monkeypatch) != 0


def test_finalize_rl_requires_existing_sft_from_the_same_batch(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    atomic_write_jsonl(str(path), _pool_tasks())
    assert run_script("assign_pools", ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40], monkeypatch) == 0
    fps = json.load(open(out / "pools.json", encoding="utf-8"))["task_fps"]
    teacher = (out / "teacher.ids.txt").read_text().split()

    def finalize(rows=None, name="sft.jsonl", extra=()):
        sft = tmp_path / name
        if rows is not None:
            atomic_write_jsonl(str(sft), rows)
        return run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft, *extra], monkeypatch)

    assert finalize(None, "does-not-exist.jsonl") != 0                            # 文件不存在：不能当成"没有题进 SFT"
    assert not os.path.exists(out / "rl_candidates.ids.txt")
    assert finalize([]) != 0 and finalize([], extra=["--allow-empty-sft"]) == 0   # 空文件要明确允许
    os.remove(out / "rl_candidates.ids.txt")
    assert finalize([{"task_id": teacher[0]}]) != 0                               # 旧格式，没有指纹
    assert finalize([{"task_id": teacher[0], "task_fp": "something-else"}]) != 0  # 同一个题号，内容不是这一批的
    assert finalize([{"task_id": "train-product-99999", "task_fp": "x"}]) != 0    # 根本不在池子里
    assert not os.path.exists(out / "rl_candidates.ids.txt")
    assert finalize([{"task_id": i, "task_fp": fps[i]} for i in teacher[:25]]) == 0
    assert len((out / "rl_candidates.ids.txt").read_text().split()) == 75


def test_qc_incomplete_audit_reply_is_never_cached_as_a_verdict(tmp_path, chat, monkeypatch):
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    good = audit_reply(tasks)

    def reply(prompt, messages):
        if qc.user_text(tasks[0]) in prompt:
            return json.dumps({"products": [{}]})          # 空壳
        if qc.user_text(tasks[1]) in prompt:
            return json.dumps({"same_shop": False, "products": [{"category": "x", "requirements": "oops",
                                                                 "price_min": None, "price_max": None, "services": 3}]})
        return good(prompt, messages)

    chat.reply = reply
    assert run_script("qc_tasks", ["--tasks", path, "--out", out, "--audit-retries", 1] + QC_ARGS, monkeypatch) == EXIT_PENDING
    cached = {r["task_id"] for r in read_jsonl(str(out) + ".audit_cache.jsonl") if "issues" in r}
    assert tasks[0]["task_id"] not in cached and tasks[1]["task_id"] not in cached      # 没有得出通过或不合格的结论
    assert sorted(r["task_id"] for r in read_jsonl(str(out) + ".pending")) == sorted([tasks[0]["task_id"], tasks[1]["task_id"]])
    assert len(chat.calls) == 3 + 2 * 2                    # 另外 3 题各 1 次；这两题各当场重试了 1 次


def test_user_text_audit_requires_every_word_of_a_value_and_no_stray_count():
    task = {"task_id": "x", "kind": "product", "requirements": [], "query": "a carbon fiber composite frame",
            "reward": {"product_id": "F", "title": ["Frame"], "attributes": [{"material": ["carbon fiber composite"]}]}}
    assert qc.audit_user_text(task) == []
    assert qc.audit_user_text(dict(task, query="a carbon fiber frame")) != []      # 值被缩短了
    assert qc.audit_user_text(dict(task, query="a carbon fiber composite frame with 1 lock")) != []   # 单件题里多出数字


def test_user_text_audit_on_real_blueprint_format_catches_an_added_item():
    """用真实的蓝图格式：需求清单每条开头带编号 "1."、"2."，这些编号不能让用户原话里多出来的 "1 lock" 蒙混过关。"""
    bp = taskgen.product_blueprint(BY_ID["P1"], random.Random(3))
    assert all(r[0].isdigit() and r[1] == "." for r in bp["requirements"])       # 确认清单确实带编号
    query = " ".join(r.split(". ", 1)[1] for r in bp["requirements"])
    task = dict(bp, task_id="x", kind="product", query=query)
    assert qc.audit_user_text(task) == []
    assert any("'1'" in issue for issue in qc.audit_user_text(dict(task, query=query + " It also needs to come with 1 lock.")))
    # 多件商品的题：编号 (1)(2) 是正常的，多出来的 "3 locks" 仍然要拦下
    shop = taskgen.shop_blueprint([BY_ID["P1"], BY_ID["P3"]], random.Random(1))
    text = " ".join(f"({i + 1}) " + " ".join(r.split(". ", 1)[1] for r in reqs) for i, reqs in enumerate(shop["requirements"]))
    shop_task = dict(shop, task_id="y", kind="shop", query=text + " Both from the same shop.")
    assert qc.audit_user_text(shop_task) == []
    assert qc.audit_user_text(dict(shop_task, query=shop_task["query"] + " Add 3 locks.")) != []


# ---------------------------------------------------------------- 第四轮审核补的回归

def test_interrupted_repooling_is_never_accepted_downstream(tmp_path, monkeypatch):
    """换种子重新分池，写到一半被打断：各池的清单有新有旧、互相重叠。下游必须拒绝，不能照用。"""
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    tasks = _pool_tasks()
    atomic_write_jsonl(str(path), tasks)
    base = ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40]
    assert run_script("assign_pools", base, monkeypatch) == 0
    fps = json.load(open(out / "pools.json", encoding="utf-8"))["task_fps"]
    old_teacher = (out / "teacher.ids.txt").read_text().split()

    # 重新分池（换种子），在写完第一个 .ids.txt 之后模拟进程被杀
    spec = importlib.util.spec_from_file_location("script_assign_pools_crash", os.path.join(SCRIPTS, "assign_pools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real_write, calls = mod.write_ids, []

    def crashing_write(p, ids):
        if calls:
            raise KeyboardInterrupt
        calls.append(p)
        real_write(p, ids)

    monkeypatch.setattr(mod, "write_ids", crashing_write)
    monkeypatch.setattr(sys, "argv", ["assign_pools"] + [str(a) for a in base + ["--seed", 7, "--force"]])
    with pytest.raises(KeyboardInterrupt):
        mod.main()
    on_disk = {n: (out / f"{n}.ids.txt").read_text().split() for n in ("teacher", "rl_direct", "new")}
    assert on_disk["teacher"] != old_teacher                               # 老师池已是新的
    assert set(on_disk["teacher"]) & (set(on_disk["rl_direct"]) | set(on_disk["new"]))   # 与旧的其它池重叠

    # 下游：生成 RL 候选池和老师采样都必须拒绝这份混合版本的清单
    sft = tmp_path / "sft.jsonl"
    atomic_write_jsonl(str(sft), [{"task_id": i, "task_fp": fps[i]} for i in on_disk["teacher"][:5]])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft], monkeypatch) != 0
    assert not os.path.exists(out / "rl_candidates.ids.txt")
    teacher_argv = ["--tasks", path, "--task-ids", out / "rl_direct.ids.txt", "--out", tmp_path / "t", "--policy", "oracle"]
    assert run_script("sample_teacher", teacher_argv, monkeypatch) != 0
    assert not os.path.exists(tmp_path / "t" / "episodes.jsonl")

    # 把分池完整跑完之后恢复正常，各池互不重叠，RL 候选池没有重复题号
    assert run_script("assign_pools", base + ["--seed", 7, "--force"], monkeypatch) == 0
    pools = {n: (out / f"{n}.ids.txt").read_text().split() for n in ("teacher", "rl_direct", "new", "reserve")}
    flat = [i for ids in pools.values() for i in ids]
    assert len(flat) == len(set(flat)) == len(tasks)
    atomic_write_jsonl(str(sft), [{"task_id": i, "task_fp": fps[i]} for i in pools["teacher"][:5]])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft], monkeypatch) == 0
    rl = (out / "rl_candidates.ids.txt").read_text().split()
    assert len(rl) == len(set(rl)) == 95


def test_pool_manifest_with_overlapping_members_is_rejected(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    atomic_write_jsonl(str(path), _pool_tasks())
    assert run_script("assign_pools", ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40], monkeypatch) == 0
    meta = json.load(open(out / "pools.json", encoding="utf-8"))
    meta["members"]["new"][0] = meta["members"]["teacher"][0]              # 人为制造一处重叠
    json.dump(meta, open(out / "pools.json", "w", encoding="utf-8"))
    (out / "new.ids.txt").write_text("".join(i + "\n" for i in meta["members"]["new"]))
    sft = tmp_path / "sft.jsonl"
    atomic_write_jsonl(str(sft), [{"task_id": meta["members"]["teacher"][1], "task_fp": meta["task_fps"][meta["members"]["teacher"][1]]}])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft], monkeypatch) != 0
    assert run_script("sample_teacher", ["--tasks", path, "--task-ids", out / "teacher.ids.txt", "--out", tmp_path / "t",
                                         "--policy", "oracle"], monkeypatch) != 0


def test_qc_unknown_service_strings_are_ignored_and_persistently_unparseable_tasks_are_dropped(tmp_path, chat, monkeypatch):
    """正式跑批时遇到的情况：大模型把商品属性错填进 services；以及某道题的回复结构一直不对。两者都不能让整批永远卡住。"""
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    good = audit_reply(tasks)

    def reply(prompt, messages):
        if qc.user_text(tasks[0]) in prompt:               # 多填了一个不是服务标签的字符串：其余内容都对，应当通过
            obj = json.loads(good(prompt, messages))
            obj["products"][0]["services"] = obj["products"][0]["services"] + ["right passenger side"]
            return json.dumps(obj)
        if qc.user_text(tasks[1]) in prompt:
            return "I cannot produce JSON"                  # 这道题的回复永远不对
        return good(prompt, messages)

    chat.reply = reply
    argv = ["--tasks", path, "--out", out, "--audit-retries", 0] + QC_ARGS
    assert run_script("qc_tasks", argv, monkeypatch) == EXIT_PENDING             # 第一次：留作待重试
    assert [r["task_id"] for r in read_jsonl(str(out) + ".pending")] == [tasks[1]["task_id"]]
    assert run_script("qc_tasks", argv, monkeypatch) == 0                         # 第二次仍不对：明确丢弃，整批完成
    kept = {t["task_id"] for t in read_jsonl(str(out))}
    assert tasks[0]["task_id"] in kept and tasks[1]["task_id"] not in kept
    rejected = read_jsonl(str(out) + ".rejected")
    assert [r["task_id"] for r in rejected] == [tasks[1]["task_id"]] and rejected[0]["reason"].startswith("audit_unparseable")
    chat.calls.clear()
    assert run_script("qc_tasks", argv, monkeypatch) == 0 and chat.calls == []    # 之后不再为它花钱


def test_qc_search_checks_are_cached_across_runs(tmp_path, chat, monkeypatch):
    """检索类检查（捷径、无解复验）很慢。审计没做完需要重跑时，这部分结果要能复用；题目变了才重新检查。"""
    path, tasks = make_tasks(tmp_path, chat, monkeypatch)
    out = tmp_path / "clean.jsonl"
    argv = ["--tasks", path, "--out", out] + QC_ARGS
    searches = []
    real = FakeClient.find_product

    def counting(self, q, *a, **k):
        searches.append(q)
        return real(self, q, *a, **k)

    monkeypatch.setattr(FakeClient, "find_product", counting)
    chat.reply = audit_reply(tasks, fail={tasks[0]["task_id"]})
    assert run_script("qc_tasks", argv, monkeypatch) == EXIT_PENDING      # 审计有一道没做完
    assert len(searches) == 5                                              # 5 道简单题各做了一次捷径检查
    searches.clear()
    chat.reply = audit_reply(tasks)
    assert run_script("qc_tasks", argv, monkeypatch) == 0
    assert searches == []                                                  # 重跑时检索类检查全部复用
    tasks[2]["query"] = tasks[2]["query"] + " please"
    atomic_write_jsonl(str(path), tasks)
    chat.reply = audit_reply(tasks)
    assert run_script("qc_tasks", argv, monkeypatch) == 0
    assert len(searches) == 1                                              # 只有内容变了的那道重新检查


def test_topup_teacher_moves_only_matching_reserve_tasks_and_is_idempotent(tmp_path, monkeypatch):
    path, out = tmp_path / "tasks.jsonl", tmp_path / "pools"
    tasks = _pool_tasks()
    for t in tasks:                                           # 单品题里编号为奇数的算捷径题
        if t["kind"] == "product":
            t["shortcut"] = int(t["task_id"][-5:]) % 2 == 1
    atomic_write_jsonl(str(path), tasks)
    base = ["--tasks", path, "--out-dir", out, "--teacher", 40, "--rl-direct", 20, "--new", 40]
    assert run_script("assign_pools", base, monkeypatch) == 0

    def ids(name):
        return (out / f"{name}.ids.txt").read_text().split()

    before = {n: ids(n) for n in ("teacher", "rl_direct", "new", "reserve")}
    by_id = {t["task_id"]: t for t in tasks}
    eligible = [i for i in before["reserve"] if by_id[i]["kind"] == "product" and not by_id[i]["shortcut"]]
    assert len(eligible) >= 3
    top = ["--tasks", path, "--out-dir", out, "--topup-teacher", 2]
    assert run_script("assign_pools", top, monkeypatch) == 0
    assert ids("teacher_topup") == eligible[:2]               # 只取非捷径的单品题，按备用池里的顺序
    assert {n: ids(n) for n in ("teacher", "rl_direct", "new")} == {n: before[n] for n in ("teacher", "rl_direct", "new")}
    assert ids("reserve") == [i for i in before["reserve"] if i not in eligible[:2]]
    assert run_script("assign_pools", top, monkeypatch) == 0    # 重跑不会多划
    assert ids("teacher_topup") == eligible[:2]
    assert run_script("assign_pools", top[:-1] + [3], monkeypatch) == 0     # 变大：只在后面追加
    assert ids("teacher_topup") == eligible[:3]
    assert run_script("assign_pools", top[:-1] + [1], monkeypatch) != 0     # 不能缩小
    assert run_script("assign_pools", top[:-1] + [3, "--topup-kind", "shop"], monkeypatch) != 0   # 不能换条件
    assert run_script("assign_pools", top[:-1] + [999], monkeypatch) != 0   # 不够划
    assert ids("teacher_topup") == eligible[:3]
    assert check_pool_batch(str(out / "teacher_topup.ids.txt"), by_id) == eligible[:3]   # 下游的批次核对认这个池子
    # 重新分池会丢掉补充老师池：不加 --force 时拒绝
    assert run_script("assign_pools", base, monkeypatch) != 0
    assert ids("teacher_topup") == eligible[:3]

    # 生成 RL 候选池：补充老师池的题可以进 SFT，备用池的题不行
    fps = json.load(open(out / "pools.json", encoding="utf-8"))["task_fps"]
    sft_a, sft_b = tmp_path / "sft_a.jsonl", tmp_path / "sft_b.jsonl"
    atomic_write_jsonl(str(sft_a), [{"task_id": i, "task_fp": fps[i]} for i in before["teacher"][:10]])
    atomic_write_jsonl(str(sft_b), [{"task_id": i, "task_fp": fps[i]} for i in eligible[:2]])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft_a, sft_b], monkeypatch) == 0
    rl = (out / "rl_candidates.ids.txt").read_text().split()
    assert len(rl) == 100 + 3 - 12 and eligible[2] in rl and not set(rl) & set(eligible[:2])
    atomic_write_jsonl(str(sft_b), [{"task_id": ids("reserve")[0], "task_fp": fps[ids("reserve")[0]]}])
    assert run_script("assign_pools", ["--out-dir", out, "--finalize-rl", sft_a, sft_b], monkeypatch) != 0


def test_teacher_max_samples_publishes_exactly_n_in_file_order(teacher_setup, monkeypatch):
    tasks, argv, out = teacher_setup
    assert run_script("sample_teacher", argv + ["--max-samples", 2], monkeypatch) == 0
    sft = read_jsonl(str(out / "sft.jsonl"))
    assert len(sft) == 2                                        # 三道都合格，只取文件顺序里的前两道
    first_two = {task_fingerprint(t) for t in tasks[:2]}
    assert {r["task_fp"] for r in sft} == first_two
    FakeChat.calls.clear()
    # 合格的不足 N 条：不发布，已有文件保持不变，也不重新调用模型
    assert run_script("sample_teacher", argv + ["--max-samples", 4], monkeypatch) == 1
    assert FakeChat.calls == [] and read_jsonl(str(out / "sft.jsonl")) == sft

