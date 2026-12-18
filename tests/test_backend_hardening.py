"""第六轮审核（后端可靠性）对应的回归测试。每一条对应一个被复现过的问题：

  - RL 工具环境：重发的请求不能再执行一遍；服务故障不能记成模型犯错；会话要能回收。
  - 客户端：断线要重试；返回的结构不对不能当成"查不到"或"模型没写"。
  - 评测链路：结束原因按类别分，不在报错文字里找关键词；一批产物要么是同一次运行的，要么被拒绝。
  - 追加日志的半行、按 Ctrl-C 之后的收尾、模型下载、权重保存、启动脚本。
"""

import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import shopsearch.client
import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import metrics, pipeline, rl_bridge
from shopsearch.client import DictProductStore, HttpProductStore, SearchClient, SearchServiceError
from shopsearch.llm import CompletionClient, ContextOverflow, LLMError
from shopsearch.pipeline import (EXIT_PENDING, BatchMismatch, FailFast, Interrupted, atomic_write_jsonl, bounded_map,
                                 read_jsonl, repair_jsonl_tail, task_fingerprint, task_fingerprint_v1)
from shopsearch.rollout import run_episode
from shopsearch.rules import LexicalTitleSim
from shopsearch.scripted import OraclePolicy
from shopsearch.tools import ShopSession
from test_pipeline import SCRIPTS, run_script

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH = '<think>\nSearch.\n</think>\n\n<tool_call>\n{"name": "search_products", "arguments": {"q": "mouse"}}\n</tool_call>'
FINISH_REFUSE = '<think>\nDone.\n</think>\n\n<tool_call>\n{"name": "finish", "arguments": {"status": "refuse", "product_ids": []}}\n</tool_call>'


def make_core(client=None, **kwargs):
    client = client or FakeClient(CATALOG)
    return rl_bridge.ShopToolCore(client, lambda: DictProductStore(CATALOG), **kwargs), client


def play(core, task, traj="t", replay_every_turn=False):
    """用"知道答案"的脚本在工具环境里走完一局。replay_every_turn 时每个请求都重发一遍，模拟回复丢失后的重试。"""
    from shopsearch.prompts import initial_messages
    policy, messages, infos = OraclePolicy(task), initial_messages(task), []
    for turn in range(20):
        action = policy(messages)
        result = core.act(traj, action, turn=turn)
        if replay_every_turn:
            assert core.act(traj, action, turn=turn) == result
        obs, done, valid = result
        infos.append(dict(obs, done=done, valid_action=valid))
        if done:
            return infos
        messages.append({"role": "assistant", "content": action})
        messages.append({"role": "tool", "content": obs["obs"][len("<tool_response>\n"): -len("\n</tool_response>")]})
    raise AssertionError("没有结束")


# ---------------------------------------------------------------- RL 工具环境：重发的请求

@pytest.mark.parametrize("task", [PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK, REFUSE_TASK])
def test_replayed_requests_do_not_run_the_turn_again_or_change_the_verdict(task):
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    core, client = make_core()
    clean = play(core, task, "clean")
    calls_clean = client.calls
    replayed = play(core, task, "replayed", replay_every_turn=True)
    assert client.calls == 2 * calls_clean                    # 每个请求都发了两遍，搜索却只多执行了一局的量
    assert [i["step"] for i in replayed] == [i["step"] for i in clean]
    assert not any(i["step"]["repeat"] for i in replayed)     # 重发的请求没有被记成"重复调用"
    a = rl_bridge.score_rollout(task, clean, len(clean), store, sim)
    b = rl_bridge.score_rollout(task, replayed, len(replayed), store, sim)
    assert a == b and a["success"] == 1.0 and a["infra_failed"] == 0.0
    assert core.stats["replayed"] == len(replayed)


def test_a_replayed_finish_keeps_the_original_verdict_instead_of_starting_an_empty_session():
    """正确提交之后回复丢了、同一个 finish 又来一遍：早先的做法是提交完立刻删会话，第二遍会新建一个空会话，
    把已经看过的商品判成没看过，成功被改判成失败。"""
    core, _ = make_core()
    infos = play(core, PRODUCT_TASK)
    last_action_turn = len(infos) - 1
    final = infos[-1]
    again, done, valid = core.act("t", core.sessions["t"].last_action, turn=last_action_turn)
    assert done and valid and again == {k: v for k, v in final.items() if k not in ("done", "valid_action")}
    assert again["final"]["unobserved_ids"] == [] and len(core.sessions["t"].session.steps) == len(infos)


def test_a_real_repeat_on_the_next_turn_is_still_counted_as_a_repeat():
    core, _ = make_core()
    first, _, _ = core.act("t", SEARCH, turn=0)
    second, _, _ = core.act("t", SEARCH, turn=1)                # 下一轮又写了同样的调用：这是模型的重复，照常执行、照常记
    assert first["step"]["repeat"] is False and second["step"]["repeat"] is True
    assert second["step"]["index"] == 1 and core.sessions["t"].session.calls_used == 2


def test_two_copies_of_one_request_arriving_together_run_once():
    class SlowClient(FakeClient):
        def find_product(self, *a, **k):
            time.sleep(0.15)
            return super().find_product(*a, **k)

    core, client = make_core(SlowClient(CATALOG))
    results = []
    threads = [threading.Thread(target=lambda: results.append(core.act("t", SEARCH, turn=0))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert client.calls == 1 and all(r == results[0] for r in results)
    assert results[0][0]["step"]["index"] == 0 and len(core.sessions["t"].session.steps) == 1


def test_lost_sessions_and_out_of_order_turns_are_reported_not_silently_restarted():
    core, _ = make_core()
    lost, done, valid = core.act("gone", SEARCH, turn=3)        # 工具服务重启过：第 3 轮来了，会话却没有了
    assert done and not valid and lost["infra_error"] == "session_lost" and "gone" not in core.sessions
    core.act("t", SEARCH, turn=0)
    skipped, done, _ = core.act("t", SEARCH, turn=2)
    assert done and skipped["infra_error"] == "turn_out_of_order"
    assert core.act("t", SEARCH, turn=1)[0]["infra_error"] == "turn_out_of_order"     # 出过故障的轨迹到此为止
    core.act("u", SEARCH, turn=0)
    assert core.act("u", FINISH_REFUSE, turn=0)[0]["infra_error"] == "turn_conflict"
    assert core.act("v", SEARCH, turn=-1)[0]["infra_error"] == "bad_turn"


# ---------------------------------------------------------------- RL 工具环境：服务故障不是模型的错

class BrokenSearch(FakeClient):
    def find_product(self, *a, **k):
        raise SearchServiceError("GET /find_product failed after 3 attempts: connection refused")


def test_a_search_outage_is_marked_as_infrastructure_failure_and_scores_nothing():
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    core, _ = make_core(BrokenSearch(CATALOG))
    obs, done, valid = core.act("t", SEARCH, turn=0)
    assert done and not valid and obs["infra_error"] == "search_service" and "step" not in obs
    out = rl_bridge.score_rollout(PRODUCT_TASK, [obs], 1, store, sim)
    assert out["infra_failed"] == 1.0 and out["score"] == 0.0 and out["outcome"] == "infra_failed"
    assert json.loads(out["turn_rewards"]) == [0.0] and json.loads(out["gca_info"])["traj_type"] is None
    # 对照：模型自己没写出完整的工具调用，才是扣分的"没有提交"
    bad = rl_bridge.score_rollout(PRODUCT_TASK, [], 1, store, sim)
    assert bad["infra_failed"] == 0.0 and bad["outcome"] == "no_finish" and bad["score"] < 0
    assert set(out) == set(bad)                               # 两种情况返回的键相同，框架才能拼成一批
    assert core.sessions["t"].session.calls_used == 0         # 没执行成的那一步不占调用次数


@pytest.mark.parametrize("record,expect", [
    ({"obs": "", "error": "Tool processing failed: boom", "tool_type": "shop_env", "success": True}, "tool_server"),
    ({"obs": "Tool call timeout after 30 seconds.", "success": False, "done": 1, "valid_action": 0}, "transport"),
    ({"obs": "", "invalid_reason": "No valid tool found for action", "success": True}, "no step record"),
    ("Tool call error: x", "not a dict"),
])
def test_failure_records_made_by_the_framework_itself_are_recognised(record, expect):
    """读自 verl-tool 提交 383d4b1：工具里抛了异常、请求重试用尽、找不到工具时，框架各自造出的记录长这样。
    它们都是"轨迹结束、动作无效"，不挑出来的话和模型写错了一模一样。"""
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    good = play(make_core()[0], PRODUCT_TASK)
    assert rl_bridge.infra_failure(good) == ""
    infos = good[:1] + [record]
    assert expect in rl_bridge.infra_failure(infos)
    out = rl_bridge.score_rollout(PRODUCT_TASK, infos, 2, store, sim)
    assert out["infra_failed"] == 1.0 and out["score"] == 0.0 and expect in out["infra_error"]


def test_session_step_is_all_or_nothing_when_the_search_service_fails():
    session = ShopSession(BrokenSearch(CATALOG), DictProductStore(CATALOG))
    with pytest.raises(SearchServiceError):
        session.step("search_products", {"q": "mouse"})
    assert session.calls_used == 0 and session.steps == [] and not session.done


# ---------------------------------------------------------------- RL 工具环境：会话回收

def test_abandoned_sessions_are_reclaimed_by_idle_time_and_by_capacity():
    now = [0.0]
    core, _ = make_core(idle_ttl=100.0, max_sessions=5, clock=lambda: now[0])
    for i in range(3):
        core.act(f"old{i}", SEARCH, turn=0)
    now[0] = 150.0
    core.act("fresh", SEARCH, turn=0)                           # 新建会话时顺手回收：三个超过 100 秒没动的被清掉
    assert set(core.sessions) == {"fresh"} and core.stats["evicted_idle"] == 3
    for i in range(1000):                                       # 一直有新轨迹、从不清理：总数不超过上限
        now[0] += 0.01
        core.act(f"n{i}", SEARCH, turn=0)
    assert len(core.sessions) <= 5 and core.stats["evicted_overflow"] > 900
    # 正在处理请求的会话不回收，也不被 close 删掉
    busy = core.sessions[next(iter(core.sessions))]
    busy.busy += 1
    tid = next(t for t, s in core.sessions.items() if s is busy)
    now[0] += 1000.0
    core.act("after", SEARCH, turn=0)
    core.close(tid)
    assert tid in core.sessions
    busy.busy -= 1
    core.close(tid)
    assert tid not in core.sessions


# ---------------------------------------------------------------- 优势估计：剔除作废的轨迹

def test_dropped_trajectories_take_no_part_in_the_advantages():
    torch = pytest.importorskip("torch")
    from shopsearch import advantage_torch as at

    mask = torch.tensor([[1, 1, 0, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 0]])
    values = torch.tensor([[0.1, 0.2, 0.0, 0.3], [0.0, 0.1, 0.0, 0.2], [0.5, 0.0, 0.4, 0.3], [9.0, 9.0, 9.0, 0.0]])
    tokens = torch.zeros_like(mask)
    turns = [json.dumps([0.1, 0.9]), json.dumps([0.0, -0.5]), json.dumps([0.2, 0.3]), json.dumps([0.0])]
    infos = [json.dumps({"traj_type": None, "segments": []})] * 4
    uids = ["a", "a", "b", "b"]
    kw = dict(structural_ids=[], use_gca=False)
    drop = torch.tensor([False, False, False, True])
    adv, ret, stats = at.shop_advantages(mask, values, tokens, turns, infos, uids, drop=drop, **kw)
    ref_adv, ref_ret, _ = at.shop_advantages(mask[:3], values[:3], tokens[:3], turns[:3], infos[:3], uids[:3], **kw)
    assert torch.allclose(adv[:3], ref_adv) and torch.allclose(ret[:3], ref_ret)      # 和"这条轨迹根本不在这一批里"完全一样
    assert adv[3].abs().sum() == 0 and torch.equal(ret[3], values[3]) and stats["dropped_trajectories"] == 1.0
    # 剔除规则
    failed = torch.tensor([False, True, False, False])
    assert at.rows_to_drop(failed, uids, max_share=0.5, min_group=1).tolist() == [False, True, False, False]
    assert at.rows_to_drop(failed, uids, max_share=0.5).tolist() == [True, True, False, False]   # 默认：a 组只剩一条，落单的也不用
    with pytest.raises(RuntimeError):
        at.rows_to_drop(torch.tensor([True, True, False, False]), uids, max_share=0.1)     # 作废太多：停下，不接着训练
    with pytest.raises(RuntimeError):
        at.rows_to_drop(failed, uids)                                                      # 默认一条都不容忍
    assert not at.rows_to_drop(torch.zeros(4, dtype=torch.bool), uids).any()


# ---------------------------------------------------------------- 搜索客户端

class _SearchHandler(BaseHTTPRequestHandler):
    script = []          # 每个请求依次取一项：("json", 状态码, 内容) / ("cut",) / ("close",)
    seen = []

    def do_GET(self):
        _SearchHandler.seen.append(self.path)
        kind, *rest = _SearchHandler.script.pop(0) if _SearchHandler.script else ("json", 200, [])
        if kind == "close":                                       # 什么都不回就断开 → RemoteDisconnected
            self.connection.close()
            return
        if kind == "cut":                                         # 声明 100 字节，只发 5 个就断开 → IncompleteRead
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"[{\"pr")
            self.wfile.flush()
            self.connection.close()
            return
        data = json.dumps(rest[1]).encode()
        self.send_response(rest[0])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def search_server(monkeypatch):
    httpd = HTTPServer(("127.0.0.1", 0), _SearchHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _SearchHandler.script, _SearchHandler.seen = [], []
    monkeypatch.setattr(shopsearch.client.time, "sleep", lambda s: None)
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_search_client_retries_dropped_connections(search_server):
    client = SearchClient(search_server, timeout=5, retries=2)
    card = {"product_id": "P1", "title": "x", "price": 9.5, "shop_id": "S1", "service": []}
    _SearchHandler.script = [("close",), ("cut",), ("json", 200, [card])]
    assert client.find_product("mouse") == [card] and len(_SearchHandler.seen) == 3
    _SearchHandler.script = [("close",), ("close",), ("close",)]
    with pytest.raises(SearchServiceError):
        client.find_product("mouse")


def test_a_malformed_reply_is_a_service_failure_and_never_cached_as_missing(search_server):
    client = SearchClient(search_server, timeout=5, retries=0)
    store = HttpProductStore(client)
    _SearchHandler.script = [("json", 200, {})]                   # 代理回了一个 200 的空对象
    with pytest.raises(SearchServiceError):
        store.get("P1")
    _SearchHandler.script = [("json", 200, [{"product_id": "P1", "title": "x", "price": 9.5, "shop_id": "S1", "service": []}])]
    assert store.get("P1")["title"] == "x"                        # 服务恢复后能查到：上一次没有把它记成"不存在"
    for bad in ([1, 2], [{"title": "no id"}], "oops", None):
        _SearchHandler.script = [("json", 200, bad)]
        with pytest.raises(SearchServiceError):
            client.get_products(["P9"])
    _SearchHandler.script = [("json", 200, [])]                   # 合法的"查不到"：记下来，不再重复查
    n = len(_SearchHandler.seen)
    assert store.get("P7") is None and store.get("P7") is None and len(_SearchHandler.seen) == n + 1
    _SearchHandler.script = [("json", 200, {"/find_product": "q"})]
    with pytest.raises(SearchServiceError):
        client.health()                                           # 旧版服务没有 /health，回的是用法说明
    _SearchHandler.script = [("json", 200, {"service": "shopsearch-fast", "docs": 3})]            # 没有索引指纹：旧版服务
    with pytest.raises(SearchServiceError):
        client.health()
    _SearchHandler.script = [("json", 200, {"service": "shopsearch-fast", "docs": 3, "index_id": "abc"})]
    assert client.health()["docs"] == 3


def test_product_store_can_be_shared_between_threads():
    class Slow(FakeClient):
        def get_products(self, ids):
            time.sleep(0.01)
            return super().get_products(ids)

    store = HttpProductStore(Slow(CATALOG), cache_size=3)
    ids = [p["product_id"] for p in CATALOG]
    errors = []

    def worker(k):
        try:
            for i in range(60):
                pid = ids[(i + k) % len(ids)]
                assert store.get(pid)["product_id"] == pid
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(store._cache) <= 3


# ---------------------------------------------------------------- 模型客户端和结束原因

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "a kettle"}]


def _fake_urlopen(script):
    """按脚本依次回答：异常对象就抛出，其余当作 200 的响应体。"""
    class Resp:
        def __init__(self, body):
            self.body = json.dumps(body).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    calls = []

    def urlopen(req, timeout=None):
        calls.append(req)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return Resp(item)

    return urlopen, calls


def _http_error(code, body, headers=None):
    import io
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, io.BytesIO(body.encode()))


def test_completion_client_treats_a_malformed_reply_as_a_service_failure(monkeypatch):
    monkeypatch.setattr(shopsearch.llm.time, "sleep", lambda s: None)
    client = CompletionClient("m", base_url="http://x/v1", retries=1)
    for bad in ({"choices": [{}]}, {"choices": [{"text": None}]}, {"choices": []}, {"choices": [["x"]]}, {}):
        urlopen, calls = _fake_urlopen([bad, bad])
        monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
        with pytest.raises(LLMError) as e:
            client(MESSAGES)
        assert len(calls) == 2 and not hasattr(e.value, "model_failure")      # 重试过，最后算接口故障
    ok = {"choices": [{"text": "", "finish_reason": "stop"}], "usage": {}}
    urlopen, _ = _fake_urlopen([ok])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    assert client(MESSAGES) == "" and client.usage["empty"] == 1              # text 确实是空字符串：模型什么都没写，合法


def test_clients_retry_dropped_connections_and_wait_as_told_when_rate_limited(monkeypatch):
    waits = []
    monkeypatch.setattr(shopsearch.llm.time, "sleep", waits.append)
    good = {"choices": [{"text": "hi", "finish_reason": "stop"}], "usage": {}}
    urlopen, calls = _fake_urlopen([http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b"ab"),
                                    ConnectionResetError("reset"), _http_error(429, "slow down", {"Retry-After": "40"}), good])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    assert CompletionClient("m", base_url="http://x/v1", retries=4)(MESSAGES) == "hi" and len(calls) == 5
    assert waits[-1] >= 40                                                    # 被限流时按接口说的时间等
    monkeypatch.setenv("LLM_BASE_URL", "http://x")
    monkeypatch.setenv("LLM_API_KEY", "k")
    chat_good = {"choices": [{"message": {"content": "yo"}}], "usage": {}}
    urlopen, calls = _fake_urlopen([http.client.RemoteDisconnected("closed"), {"choices": [{"message": None}]}, chat_good])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    assert shopsearch.llm.ChatClient("m", retries=3)(MESSAGES) == "yo" and len(calls) == 3


def test_the_way_an_episode_ended_is_decided_by_the_exception_type_not_by_words_in_the_message(monkeypatch):
    monkeypatch.setattr(shopsearch.llm.time, "sleep", lambda s: None)
    store = DictProductStore(CATALOG)
    client = CompletionClient("m", base_url="http://x/v1", retries=0)
    # 一条 503，正文里恰好带着 context_overflow 这个词：仍然是服务故障，这一遍应当重做
    urlopen, _ = _fake_urlopen([_http_error(503, "upstream said context_overflow while proxying")])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    ep = run_episode(PRODUCT_TASK, client, FakeClient(CATALOG), store)
    row = {"episode": ep.to_dict(), "score": {"reason": "no_finish"}}
    assert "context_overflow" in ep.stop_reason and metrics.stop_kind(row) == "llm_error" and metrics.is_infra_failure(row)
    # 真的放不进上下文（400，服务端明说了）：模型这一局的失败，不重做
    urlopen, _ = _fake_urlopen([_http_error(400, "This model's maximum context length is 16384 tokens.")])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    ep = run_episode(PRODUCT_TASK, client, FakeClient(CATALOG), store)
    row = {"episode": ep.to_dict(), "score": {"reason": "no_finish"}}
    assert metrics.stop_kind(row) == "context_overflow" and not metrics.is_infra_failure(row)
    assert metrics.outcome(row) == "context_overflow" and ContextOverflow.model_failure == "context_overflow"


def test_title_similarity_id_tells_apart_two_models_with_the_same_folder_name(tmp_path):
    for parent, weights in (("a", b"\x01" * 64), ("b", b"\x02" * 64), ("c", b"\x01" * 64)):
        d = tmp_path / parent / "model"
        d.mkdir(parents=True)
        (d / "config.json").write_text('{"hidden_size": 8}')
        (d / "model.safetensors").write_bytes(weights)
    a, b, c = (metrics.title_sim_id(str(tmp_path / p / "model")) for p in "abc")
    assert a.startswith("embedding:model@") and a != b and a == c             # 同名不同内容：不同；内容相同：相同
    assert not metrics.score_is_current({"judge_version": "v", "title_sim": a}, "v", b)
    assert metrics.title_sim_id("Qwen/Qwen3-Embedding-0.6B") == "embedding:Qwen3-Embedding-0.6B"


# ---------------------------------------------------------------- 流水线的公共部件

def test_task_fingerprint_covers_everything_the_judge_reads():
    task = dict(SHOP_TASK, task_type="shop")
    assert task_fingerprint(task) != task_fingerprint(dict(task, step_budget=0))
    assert task_fingerprint(task) != task_fingerprint(dict(task, task_type="voucher"))
    assert task_fingerprint(task) == task_fingerprint(dict(task, task_id="x", split="dev"))       # 不影响做题和判分的字段不算
    assert task_fingerprint_v1(task) == task_fingerprint_v1(dict(task, step_budget=0))            # 旧算法正是漏了这两项


def test_a_half_written_last_line_is_cut_off_and_the_log_can_be_appended_again(tmp_path):
    path = str(tmp_path / "episodes.jsonl")
    good = [{"task_id": "a", "v": 1}, {"task_id": "b", "v": "中文"}]
    atomic_write_jsonl(path, good)
    assert repair_jsonl_tail(path) == 0 and read_jsonl(path) == good
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"task_id": "c", "v"')                           # 写到一半进程被杀
    with pytest.raises(ValueError):
        read_jsonl(path)
    assert repair_jsonl_tail(path) == len('{"task_id": "c", "v"') and read_jsonl(path) == good
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"task_id": "c"}))                     # 完整的一行，只是少了换行：补上，不截
    assert repair_jsonl_tail(path) == 0 and read_jsonl(path) == good + [{"task_id": "c"}]
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"task_id": "d"}) + "\n")              # 修好之后接着追加，不会和上一行粘在一起
    assert [r["task_id"] for r in read_jsonl(path)] == ["a", "b", "c", "d"]
    with open(path, "w", encoding="utf-8") as f:
        f.write('{"task_id": "a"}\n{broken\n{"task_id": "b"}\n')    # 坏行在中间：不是没写完，是文件坏了，照常报错
    assert repair_jsonl_tail(path) == 0
    with pytest.raises(ValueError, match="第 2 行"):
        read_jsonl(path)
    only = str(tmp_path / "only.jsonl")
    with open(only, "w", encoding="utf-8") as f:
        f.write('{"half')
    assert repair_jsonl_tail(only) == 6 and read_jsonl(only) == [] and repair_jsonl_tail(str(tmp_path / "none")) == 0


def test_stopping_a_batch_sends_no_new_requests_and_keeps_what_just_finished():
    stop, requests, lock = threading.Event(), [], threading.Lock()

    def work(item):
        for i in range(5):                                        # 一道题要调用 5 次模型
            if stop.is_set():
                raise Interrupted()
            with lock:
                requests.append((item, i))
            time.sleep(0.03)
        return item * 10

    runner = bounded_map(work, range(50), threads=2, stop=stop, grace=5.0)
    got = []
    with pytest.raises(KeyboardInterrupt):
        for item, result, err in runner:
            got.append(result)
            if len(got) == 2:
                raise KeyboardInterrupt
    n_at_stop = len(requests)
    time.sleep(0.3)
    assert len(requests) == n_at_stop                             # 收尾之后没有任何新请求
    assert all(err is None for _, _, err in runner.leftover)      # 被打断的那几条不在里面
    done = set(got) | {r for _, r, _ in runner.leftover}
    finished_items = {item for item, i in requests if i == 4}
    assert {x * 10 for x in finished_items} <= done | {x * 10 for x, _ in requests[-2:]}
    assert len(done) <= 6                                         # 50 道题只做了开头的几道
    # 不传停止信号、正常跑完：和以前一样
    assert sorted(r for _, r, _ in bounded_map(lambda x: x + 1, range(10), threads=3)) == list(range(1, 11))


def test_fail_fast_also_stops_when_the_service_dies_in_the_middle():
    guard = FailFast(limit=10)
    for _ in range(9):
        guard.record(False)
    assert not guard.should_stop
    guard.record(False)
    assert guard.should_stop and "前 10 条" in guard.why
    guard = FailFast(limit=10)
    guard.record(True)                                            # 早先的做法：成功过一次之后，后面全挂也不会停
    for _ in range(49):
        guard.record(False)
    assert not guard.should_stop
    guard.record(False)
    assert guard.should_stop and "连续 50 条" in guard.why
    guard.record(True)
    assert not guard.should_stop


def test_a_manifest_marks_a_complete_batch_and_notices_swapped_files(tmp_path):
    out = str(tmp_path)
    with pytest.raises(BatchMismatch):
        pipeline.load_manifest(out)
    (tmp_path / "per_task.jsonl").write_text('{"task_id": "a"}\n')
    (tmp_path / "metrics.json").write_text("{}")
    pipeline.commit_publish(out, {"config_fp": "c1"}, {"per_task.jsonl": str(tmp_path / "per_task.jsonl"),
                                                       "metrics.json": str(tmp_path / "metrics.json")})
    assert pipeline.load_manifest(out, need=["per_task.jsonl", "metrics.json"])["config_fp"] == "c1"
    (tmp_path / "per_task.jsonl").write_text('{"task_id": "b"}\n')
    with pytest.raises(BatchMismatch):
        pipeline.load_manifest(out, need=["per_task.jsonl"])
    assert pipeline.load_manifest(out, need=["metrics.json"])
    with pytest.raises(BatchMismatch):
        pipeline.load_manifest(out, need=["official_rollouts"])
    pipeline.begin_publish(out)
    with pytest.raises(BatchMismatch):
        pipeline.load_manifest(out)


# ---------------------------------------------------------------- 评测、接管、筛题

def _tasks(tmp_path, n=3):
    base = [(PRODUCT_TASK, "product"), (SHOP_TASK, "shop"), (VOUCHER_TASK, "voucher")]
    tasks = [dict(t, task_id=f"{k}-{c}", kind=k, task_type=k, query=f"{t['query']} (order {c})") for c in range(n) for t, k in base]
    path = tmp_path / "tasks.jsonl"
    atomic_write_jsonl(str(path), tasks)
    return path, tasks


def test_takeover_uses_the_run_named_by_the_manifest_not_an_older_one_left_in_the_log(tmp_path, monkeypatch):
    """同一个输出目录先后跑过两个"模型"：先是全部做错的，再是全部做对的。episodes.jsonl 里两批记录都在。
    早先的接管脚本每道题取最先出现的一条，于是拿旧模型做错的轨迹去给新模型纠错。"""
    path, tasks = _tasks(tmp_path)
    out = tmp_path / "student"
    base = ["--tasks", path, "--out", out, "--threads", 2]
    assert run_script("eval_student", base + ["--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    assert run_script("eval_student", base + ["--policy", "oracle"], monkeypatch) == 0
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert len(rows) == 2 * len(tasks) and len({r["config_fp"] for r in rows}) == 2
    manifest = json.load(open(out / "run.json", encoding="utf-8"))
    assert manifest["policy"] == "oracle" and manifest["task_ids_list"] == [t["task_id"] for t in tasks]
    took = tmp_path / "takeover"
    argv = ["--tasks", path, "--student-episodes", out / "episodes.jsonl", "--out", took, "--policy", "oracle"]
    assert run_script("takeover", argv, monkeypatch) == 0
    assert read_jsonl(str(took / "sft.jsonl")) == []              # 现在这个模型全做对了：没有要纠正的
    # 没有清单（评测没跑完）时拒绝，而不是有什么用什么
    (out / "run.json").unlink()
    assert run_script("takeover", argv, monkeypatch) != 0


def test_a_failed_publish_leaves_no_manifest_so_nothing_downstream_trusts_the_mix(tmp_path, monkeypatch):
    """先完整跑一批（全部做错），再跑第二批（全部做对）并在发布到一半时出错：磁盘上是新的指标配旧的每题结果。"""
    import importlib.util

    path, tasks = _tasks(tmp_path)
    out, cands = tmp_path / "eval", tmp_path / "rl_candidates.ids.txt"
    cands.write_text("".join(t["task_id"] + "\n" for t in tasks))
    base = ["--tasks", path, "--out", out, "--threads", 2, "--samples", 2]
    assert run_script("eval_student", base + ["--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    old_per = (out / "per_task.jsonl").read_text()
    filt = ["--per-task", out / "per_task.jsonl", "--candidates", cands, "--tasks", path, "--out", tmp_path / "kept.txt",
            "--samples", 2, "--min-success", 0, "--max-success", 2]
    assert run_script("filter_rl_tasks", filt, monkeypatch) == 0

    spec = importlib.util.spec_from_file_location("script_eval_crash", os.path.join(SCRIPTS, "eval_student.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "SearchClient", lambda url: FakeClient(CATALOG))
    monkeypatch.setattr(mod, "HttpProductStore", lambda client: DictProductStore(CATALOG))

    def disk_full(path, rows):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mod, "atomic_write_jsonl", disk_full)
    monkeypatch.setattr(sys, "argv", ["eval_student"] + [str(a) for a in base + ["--policy", "oracle"]])
    with pytest.raises(OSError):
        mod.main()
    assert json.load(open(out / "metrics.json", encoding="utf-8"))["overall"]["success"] == 1.0   # 新的指标已经写出去了
    assert (out / "per_task.jsonl").read_text() == old_per                                     # 每题结果还是旧的
    assert not (out / "run.json").exists()
    (tmp_path / "kept.txt").unlink()
    assert run_script("filter_rl_tasks", filt, monkeypatch) != 0 and not (tmp_path / "kept.txt").exists()
    assert run_script("compare_runs", [out / "per_task.jsonl", out / "per_task.jsonl"], monkeypatch) != 0
    # 重跑同一条命令：不用重新做题，补完发布，下游恢复可用
    assert run_script("eval_student", base + ["--policy", "oracle"], monkeypatch) == 0
    assert run_script("filter_rl_tasks", filt, monkeypatch) == 0
    assert run_script("compare_runs", [out / "per_task.jsonl", out / "per_task.jsonl"], monkeypatch) == 0


def test_eval_resumes_after_a_half_written_record_and_notices_a_changed_step_budget(tmp_path, monkeypatch, capsys):
    path, tasks = _tasks(tmp_path, n=2)
    out = tmp_path / "eval"
    argv = ["--tasks", path, "--out", out, "--policy", "oracle", "--threads", 2]
    assert run_script("eval_student", argv, monkeypatch) == 0
    n = len(read_jsonl(str(out / "episodes.jsonl")))
    with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
        f.write('{"task_id": "product-0", "sample": 0, "epis')
    capsys.readouterr()
    assert run_script("eval_student", argv, monkeypatch) == 0
    assert "只写了一半" in capsys.readouterr().out and len(read_jsonl(str(out / "episodes.jsonl"))) == n
    # 只改一道题的步数预算：这道题要重做重判，别的题不动
    changed = [dict(t, step_budget=0) if t["task_id"] == "shop-0" else t for t in tasks]
    atomic_write_jsonl(str(path), changed)
    assert run_script("eval_student", argv, monkeypatch) == 0
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert len(rows) == n + 1 and rows[-1]["task_id"] == "shop-0"
    old = next(r for r in rows if r["task_id"] == "shop-0")
    assert rows[-1]["score"]["total"] < old["score"]["total"] and rows[-1]["task_fp"] != old["task_fp"]


def test_eval_keeps_results_that_finish_while_it_is_being_interrupted(tmp_path, monkeypatch):
    """按 Ctrl-C 的那一刻还有几遍刚做完没来得及记下：它们要落盘，下次不用重做。"""
    import importlib.util

    path, tasks = _tasks(tmp_path, n=4)
    out = tmp_path / "eval"
    spec = importlib.util.spec_from_file_location("script_eval_sigint", os.path.join(SCRIPTS, "eval_student.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "SearchClient", lambda url: FakeClient(CATALOG))
    monkeypatch.setattr(mod, "HttpProductStore", lambda client: DictProductStore(CATALOG))
    real, seen = mod.bounded_map, []

    def interrupting(fn, items, threads, **kw):
        runner = real(fn, items, threads, **kw)

        class Wrapper:
            leftover = runner.leftover

            def __iter__(self):
                for triple in runner:
                    seen.append(triple[0])
                    yield triple
                    if len(seen) == 3:
                        time.sleep(0.2)                           # 让别的线程再做完几遍
                        raise KeyboardInterrupt

        return Wrapper()

    monkeypatch.setattr(mod, "bounded_map", interrupting)
    monkeypatch.setattr(sys, "argv", ["eval_student", "--tasks", str(path), "--out", str(out), "--policy", "oracle", "--threads", "4"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == EXIT_PENDING and not (out / "run.json").exists()
    saved = read_jsonl(str(out / "episodes.jsonl"))
    assert len(saved) > 3                                         # 不止取走的那 3 遍：中断时刚做完的也在
    assert len({(r["task_id"], r["sample"]) for r in saved}) == len(saved) < len(tasks) + 1


# ---------------------------------------------------------------- 模型下载

def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"script_{name}_hard", os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Body:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status, self.headers, self.pos = data, status, headers or {}, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        chunk = self.data[self.pos:] if n < 0 else self.data[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk


def test_download_gives_up_on_permanent_errors_and_never_replaces_a_good_file_with_a_bad_one(tmp_path):
    import hashlib
    dl = _load_script("download_modelscope")
    dest = str(tmp_path / "model.bin")
    content = b"x" * 5000
    sha = hashlib.sha256(content).hexdigest()
    calls = []

    def always_404(req, timeout=None):
        calls.append(1)
        raise _http_error(404, "not found")

    with pytest.raises(dl.DownloadError, match="404"):
        dl.download("http://x/f", dest, len(content), sha, opener=always_404, sleep=lambda s: None)
    assert len(calls) == 1                                        # 重试没有用：一次就放弃
    calls.clear()

    def empty(req, timeout=None):
        calls.append(1)
        return _Body(b"")

    with pytest.raises(dl.DownloadError, match="没有下载到任何新内容"):
        dl.download("http://x/f", dest, len(content), sha, max_stalls=4, opener=empty, sleep=lambda s: None)
    assert len(calls) == 4                                        # 一直没有进展：有限次之后放弃，不是无限循环
    # 目标位置已经有一份好的；这次下载到的内容长度对、内容不对：好的那份不动
    old = b"z" * 5000                                             # 上一个版本的文件：和这次要的不是同一份
    with open(dest, "wb") as f:
        f.write(old)
    with pytest.raises(dl.DownloadError, match="SHA-256"):
        dl.download("http://x/f", dest, len(content), sha, opener=lambda req, timeout=None: _Body(b"y" * 5000), sleep=lambda s: None)
    assert open(dest, "rb").read() == old and not os.path.exists(dl.part_path(dest, sha))
    # 续传：服务器不认 Range、从头给了全文（200），或者给的起点不对：都从头下，结果仍然正确
    os.remove(dest)
    for status, headers in ((200, {}), (206, {"Content-Range": "bytes 0-4999/5000"})):
        with open(dl.part_path(dest, sha), "wb") as f:
            f.write(content[:1234])
        dl.download("http://x/f", dest, len(content), sha, opener=lambda req, timeout=None: _Body(content, status, headers), sleep=lambda s: None)
        assert open(dest, "rb").read() == content
        os.remove(dest)
    with open(dl.part_path(dest, sha), "wb") as f:
        f.write(content[:1234])
    seen = []

    def ranged(req, timeout=None):
        seen.append(req.headers["Range"])
        return _Body(content[1234:], 206, {"Content-Range": "bytes 1234-4999/5000"})

    dl.download("http://x/f", dest, len(content), sha, opener=ranged, sleep=lambda s: None)
    assert seen == ["bytes=1234-"] and open(dest, "rb").read() == content


# ---------------------------------------------------------------- 权重保存

def test_a_checkpoint_only_appears_when_complete_and_never_replaces_what_is_already_there(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    ts = _load_script("train_sft")
    final = str(tmp_path / "epoch_1")

    def write(model, tokenizer, path, dtype, fail=False):
        os.makedirs(path)
        with open(os.path.join(path, "model.safetensors"), "wb") as f:
            f.write(b"w" * 100)
        if fail:
            raise OSError(28, "No space left on device")
        for name in ("config.json", "tokenizer_config.json"):
            with open(os.path.join(path, name), "w") as f:
                f.write("{}")

    monkeypatch.setattr(ts, "_write_checkpoint", lambda m, t, p, d: write(m, t, p, d, fail=True))
    with pytest.raises(OSError):
        ts.save_checkpoint(None, None, final)
    assert os.listdir(tmp_path) == []                                               # 存到一半失败：正式路径上没有，临时目录也清掉了
    monkeypatch.setattr(ts, "_write_checkpoint", write)
    ts.save_checkpoint(None, None, final)
    assert ts.is_complete_checkpoint(final) and os.listdir(tmp_path) == ["epoch_1"]
    # 正式路径上已经有东西：不保存、不删除、不覆盖。包括没有完成标记的旧版权重——它可能是有用的
    old_style = str(tmp_path / "epoch_2")
    os.makedirs(old_style)
    with open(os.path.join(old_style, "model.safetensors"), "wb") as f:
        f.write(b"old weights")
    for target in (final, old_style):
        before = sorted(os.listdir(target))
        with pytest.raises(ts.CheckpointExists):
            ts.save_checkpoint(None, None, target)
        assert sorted(os.listdir(target)) == before
    assert open(os.path.join(old_style, "model.safetensors"), "rb").read() == b"old weights"
    assert not [n for n in os.listdir(tmp_path) if ".saving." in n]
    # 改名这一步失败（早先的做法是先删掉原有目录再改名）：原有的还在
    third = str(tmp_path / "epoch_3")

    def no_rename(a, b):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(ts.os, "rename", no_rename)
    with pytest.raises(OSError):
        ts.save_checkpoint(None, None, third)
    monkeypatch.undo()
    assert ts.is_complete_checkpoint(final) and not os.path.exists(third)
    with open(os.path.join(final, "model.safetensors"), "wb") as f:
        f.write(b"w" * 10)                                                          # 权重文件后来被截断：不再算完整
    assert not ts.is_complete_checkpoint(final)
    # 同一个输出目录同一时刻只能有一个训练进程
    lock = ts.lock_output_dir(str(tmp_path))
    with pytest.raises(RuntimeError):
        ts.lock_output_dir(str(tmp_path))
    lock.close()
    ts.lock_output_dir(str(tmp_path)).close()
    assert ts.planned_checkpoints("o", 3, "all") == ["o/epoch_1", "o/epoch_2", "o/epoch_3"] and ts.planned_checkpoints("o", 3, "last") == ["o/epoch_3"]


def test_sft_launcher_never_deletes_existing_checkpoints(tmp_path):
    """早先的启动脚本会把没有完成标记的权重目录当成半成品直接删掉——旧版脚本存的完整权重也没有标记。"""
    if not shutil.which("bash"):
        pytest.skip("需要 bash")
    # 启动脚本先检查训练样本在不在；样本不随仓库发布，没有时它走不到"已有权重目录"那一步
    if not all(os.path.getsize(os.path.join(ROOT, d, "sft.jsonl")) > 0 if os.path.exists(os.path.join(ROOT, d, "sft.jsonl")) else False
               for d in ("data/teacher", "data/teacher_topup")):
        pytest.skip("本机没有训练样本 data/teacher/sft.jsonl")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    out = tmp_path / "e1a"
    for name, marked in (("epoch_1", False), ("epoch_2", True)):
        (out / name).mkdir(parents=True)
        (out / name / "model.safetensors").write_bytes(b"weights")
        if marked:
            (out / name / "COMPLETE").write_text("{}")
    env = dict(os.environ, MODEL=str(model), OUT=str(out), PY=sys.executable)
    done = subprocess.run(["bash", os.path.join(ROOT, "scripts", "run_sft_e1a.sh")], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode != 0 and "没有删除任何东西" in done.stdout
    assert (out / "epoch_1" / "model.safetensors").read_bytes() == b"weights" and (out / "epoch_2" / "COMPLETE").exists()


# ---------------------------------------------------------------- 给框架打的补丁

VERL_TOOL = os.path.join(ROOT, "third_party", "verl-tool")
PATCHED = ["verl_tool/servers/tools/base.py", "verl_tool/workers/reward_manager/__init__.py",
           "verl_tool/agent_loop/verltool_agent_loop.py", "verl/verl/trainer/ppo/ray_trainer.py",
           "verl/verl/utils/experimental/torch_functional.py"]


def _fake_verl_tool(tmp_path):
    if not all(os.path.exists(os.path.join(VERL_TOOL, rel)) for rel in PATCHED):
        pytest.skip("本机没有 verl-tool 的源码")
    root = tmp_path / "vt"
    for rel in PATCHED:
        os.makedirs(root / os.path.dirname(rel), exist_ok=True)
        shutil.copyfile(os.path.join(VERL_TOOL, rel), root / rel)
    return root


def _install(root, *flags):
    return subprocess.run([sys.executable, os.path.join(ROOT, "rl", "install_into_verl_tool.py"), str(root), *flags],
                          capture_output=True, text=True)


def test_installer_checks_the_whole_patch_not_just_its_marker(tmp_path):
    root = _fake_verl_tool(tmp_path)
    assert _install(root, "--check").returncode == 1
    assert _install(root).returncode == 0 and _install(root, "--check").returncode == 0
    loop = (root / PATCHED[2]).read_text(encoding="utf-8")
    assert loop.count('extra_fields["shop_turn"] = step') == 1
    trainer_path = root / PATCHED[3]
    trainer = trainer_path.read_text(encoding="utf-8")
    assert '("bi_level_gae", "shop_grpo")' in trainer
    for rel in PATCHED[2:]:
        compile((root / rel).read_text(encoding="utf-8"), rel, "exec")            # 打完补丁仍然是合法的 Python
    # 标记行还在，真正传参的那一行被删了：早先的检查只找标记，会放行
    trainer_path.write_text(trainer.replace('            adv_kwargs["data"] = data\n', ""), encoding="utf-8")
    broken = _install(root, "--check")
    assert broken.returncode != 0 and "不完整" in broken.stdout + broken.stderr
    assert _install(root).returncode != 0                                         # 也不会在坏掉的基础上再打一遍
    # 早先版本的补丁（只给 bi_level_gae 传数据）：升级成现在的
    old = ('        # ShopSearch: Bi-level GAE needs the critic values and the per-trajectory labels from the reward manager\n'
           '        if str(getattr(adv_estimator, "value", adv_estimator)) == "bi_level_gae":\n'
           '            adv_kwargs["data"] = data\n\n')
    anchor = "        # calculate advantage estimator\n"
    original = open(os.path.join(VERL_TOOL, PATCHED[3]), encoding="utf-8").read()
    trainer_path.write_text(original.replace(anchor, old + anchor), encoding="utf-8")
    assert _install(root, "--check").returncode == 1 and _install(root).returncode == 0
    upgraded = trainer_path.read_text(encoding="utf-8")
    assert upgraded == trainer and _install(root, "--check").returncode == 0


# ---------------------------------------------------------------- RL 启动脚本（用替身进程实跑）

SERVE_STUB = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self._send({"status": "ok", "workers": 1})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        step = {"index": 0, "tool": None, "arguments": None, "kind": "invalid", "valid": False, "error": "bad json"}
        self._send({"observations": [{"obs": "<tool_response>\\n{}\\n</tool_response>", "step": step}], "dones": [False], "valids": [False]})
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''

TRAINER_STUB = '''
import json, os, sys, time
args = dict(a.lstrip("+").split("=", 1) for a in sys.argv[1:])
out = os.path.dirname(args["trainer.default_local_dir"])
with open(os.path.join(out, "trainer_args.json"), "w") as f:
    json.dump({"args": args, "cwd": os.getcwd(), "pid": os.getpid(), "root": os.environ.get("SHOPSEARCH_ROOT")}, f)
print("stub trainer started", flush=True)
time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
sys.exit(int(os.environ.get("STUB_EXIT", "0")))
'''


@pytest.fixture
def launcher(tmp_path):
    if not shutil.which("bash") or not shutil.which("curl"):
        pytest.skip("需要 bash 和 curl")
    root = _fake_verl_tool(tmp_path)
    assert _install(root).returncode == 0
    for pkg, name, body in (("verl_tool/servers", "serve.py", SERVE_STUB), ("verl_tool/trainer", "main_ppo.py", TRAINER_STUB)):
        os.makedirs(root / pkg, exist_ok=True)
        (root / pkg / name).write_text(body)
    for pkg in ("verl_tool", "verl_tool/servers", "verl_tool/trainer"):
        (root / pkg / "__init__.py").write_text("")
    for d in ("init", "emb"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "config.json").write_text("{}")
    for f in ("train.parquet", "dev.parquet"):
        (tmp_path / f).write_text("x")

    class Search(BaseHTTPRequestHandler):
        status = 200

        def do_GET(self):
            data = b'{"service": "shopsearch-fast", "docs": 5, "index_id": "abc"}' if self.path == "/health" else b'{"/find_product": "q"}'
            self.send_response(Search.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Search)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    env = dict(os.environ, INIT="init", EMB="emb", TRAIN="train.parquet", DEV="dev.parquet", VERL_TOOL="vt",
               SHOP_SEARCH_URL=f"http://127.0.0.1:{httpd.server_address[1]}", SEED="1", STEPS="2", SKIP_DISK_CHECK="1")
    yield tmp_path, env, Search
    httpd.shutdown()


def _run_launcher(tmp_path, env, **extra):
    return subprocess.run(["bash", os.path.join(ROOT, "rl", "run_rl.sh")], cwd=tmp_path, env=dict(env, **extra),
                          capture_output=True, text=True, timeout=120)


def test_rl_launcher_resolves_relative_paths_before_changing_directory(launcher):
    tmp_path, env, Search = launcher
    done = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a")
    assert done.returncode == 0, done.stdout + done.stderr
    info = json.load(open(tmp_path / "runs" / "a" / "trainer_args.json"))
    args = info["args"]
    real = os.path.realpath(tmp_path)
    assert os.path.realpath(info["cwd"]) == os.path.join(real, "vt") and info["root"] == ROOT
    for key, name in (("actor_rollout_ref.model.path", "init"), ("data.train_files", "train.parquet"),
                      ("data.val_files", "dev.parquet"), ("reward_model.reward_kwargs.embedding_model", "emb")):
        assert os.path.isabs(args[key]) and os.path.realpath(args[key]) == os.path.join(real, name)
    stop_file = args["actor_rollout_ref.agent.action_stop_tokens"]
    assert os.path.isabs(stop_file) and open(stop_file).read() == "</tool_call>"
    assert args["algorithm.adv_estimator"] == "shop_grpo" and args["critic.enable"] == "False"
    assert args["trainer.total_training_steps"] == "2" and args["actor_rollout_ref.agent.tool_call_timeout"] == "120"
    assert args["actor_rollout_ref.actor.checkpoint.save_contents"] == "['hf_model']"
    # 已有输出目录：拒绝，不覆盖
    again = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a")
    assert again.returncode != 0 and "已经存在" in again.stdout
    # B 组：只训练 critic 的步数加在总步数上，critic 的权重路径也是绝对路径
    done = _run_launcher(tmp_path, env, GROUP="B", OUT="runs/b", CRITIC_ONLY_STEPS="1")
    assert done.returncode == 0, done.stdout + done.stderr
    args = json.load(open(tmp_path / "runs" / "b" / "trainer_args.json"))["args"]
    assert args["algorithm.adv_estimator"] == "bi_level_gae" and args["trainer.critic_warmup"] == "2"
    assert args["trainer.total_training_steps"] == "3" and os.path.realpath(args["critic.model.path"]) == os.path.join(real, "init")
    # 训练进程失败：脚本也以失败结束，不打印"训练结束"
    failed = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/c", STUB_EXIT="3")
    assert failed.returncode == 3 and "训练结束" not in failed.stdout


def test_rl_launcher_refuses_a_search_service_that_answers_503_or_is_not_ours(launcher):
    tmp_path, env, Search = launcher
    Search.status = 503
    try:
        down = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a")
    finally:
        Search.status = 200
    assert down.returncode != 0 and "搜索服务" in down.stdout and not (tmp_path / "runs" / "a").exists()

    class Other(BaseHTTPRequestHandler):                          # 端口上是别的程序（或旧版搜索服务）：什么路径都回 200
        def do_GET(self):
            data = b'{"/find_product": "q"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        wrong = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a", SHOP_SEARCH_URL=f"http://127.0.0.1:{httpd.server_address[1]}")
    finally:
        httpd.shutdown()
    assert wrong.returncode != 0 and "搜索服务" in wrong.stdout


def test_stopping_the_rl_launcher_also_stops_the_trainer_and_the_tool_server(launcher):
    tmp_path, env, _ = launcher
    proc = subprocess.Popen(["bash", os.path.join(ROOT, "rl", "run_rl.sh")], cwd=tmp_path,
                            env=dict(env, GROUP="A", OUT="runs/a", STUB_SLEEP="120"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    marker = tmp_path / "runs" / "a" / "trainer_args.json"
    for _ in range(300):
        if marker.exists() and marker.stat().st_size > 0:
            break
        time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("替身训练进程没有启动：" + proc.stdout.read())
    trainer_pid = json.load(open(marker))["pid"]
    os.kill(proc.pid, signal.SIGTERM)                             # 只给启动脚本本身发信号，不是给整个进程组
    proc.wait(timeout=60)
    assert proc.returncode != 0

    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    for _ in range(100):
        if not alive(trainer_pid):
            break
        time.sleep(0.1)
    assert not alive(trainer_pid)
    out = subprocess.run(["pgrep", "-f", "verl_tool.servers.serve"], capture_output=True, text=True).stdout.split()
    mine = [p for p in out if str(tmp_path) in subprocess.run(["ps", "-o", "command=", "-p", p], capture_output=True, text=True).stdout]
    assert mine == []


# ---------------------------------------------------------------- 奖励管理器和优势估计的外壳（用假的框架模块加载）

def _load_shop_reward(monkeypatch):
    """rl/verl_tool_ext/shop_reward.py 要 import verl，本机没装。这里造几个最小的假模块让它能加载，
    其中 GRPO 的计算函数是从 verl 的源码里原样取出来的，所以"和框架自带的 GRPO 一致"是真的在和框架比。"""
    import collections
    import importlib.util
    import re
    import types
    from typing import Optional

    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    path = os.path.join(VERL_TOOL, "verl", "verl", "trainer", "ppo", "core_algos.py")
    if not os.path.exists(path):
        pytest.skip("本机没有 verl-tool 的源码")
    src = open(path, encoding="utf-8").read()
    start = src.index("def compute_grpo_outcome_advantage(")
    end = start + re.search(r"\n\n\n(?=def |@|class )", src[start:]).start()
    ns = {"torch": torch, "np": np, "defaultdict": collections.defaultdict, "Optional": Optional, "AlgoConfig": dict}
    exec(src[start:end], ns)
    registry = {}

    def register_adv_est(name):
        def deco(fn):
            registry[name] = fn
            return fn
        return deco

    mods = {name: types.ModuleType(name) for name in
            ("verl", "verl.trainer", "verl.trainer.ppo", "verl.trainer.ppo.core_algos", "verl.workers", "verl.workers.reward_manager")}
    mods["verl"].DataProto = object
    mods["verl.trainer.ppo.core_algos"].register_adv_est = register_adv_est
    mods["verl.trainer.ppo.core_algos"].compute_grpo_outcome_advantage = ns["compute_grpo_outcome_advantage"]
    mods["verl.trainer.ppo"].core_algos = mods["verl.trainer.ppo.core_algos"]
    mods["verl.workers.reward_manager"].register = lambda name: (lambda cls: cls)
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("SHOPSEARCH_ROOT", ROOT)
    spec = importlib.util.spec_from_file_location("shop_reward_under_test", os.path.join(ROOT, "rl", "verl_tool_ext", "shop_reward.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, registry, ns["compute_grpo_outcome_advantage"], torch, np


class _Batch:
    def __init__(self, batch, non_tensor):
        self.batch, self.non_tensor_batch, self.meta_info = batch, non_tensor, {}

    def __len__(self):
        return next(iter(self.batch.values())).shape[0]


def test_group_a_estimator_is_the_framework_grpo_with_failed_trajectories_left_out(monkeypatch):
    mod, registry, framework_grpo, torch, np = _load_shop_reward(monkeypatch)
    scores = [1.0, 0.0, 0.5, -0.2, 0.9, 0.3]
    uids = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)

    def batch(failed):
        rewards = torch.zeros(6, 4)
        rewards[:, 3] = torch.tensor(scores)
        mask = torch.ones(6, 4, dtype=torch.long)
        data = _Batch({"response_mask": mask}, {"infra_failed": np.array(failed, dtype=object),
                                                "infra_error": np.array(["x" if f else "" for f in failed], dtype=object)})
        return data, rewards, mask

    cfg = {"max_infra_fail_share": 0.5}
    data, rewards, mask = batch([0.0] * 6)
    adv, ret = registry["shop_grpo"](token_level_rewards=rewards.clone(), response_mask=mask, config=cfg, index=uids, data=data)
    want, want_ret = framework_grpo(token_level_rewards=rewards.clone(), response_mask=mask, index=uids)
    assert torch.equal(adv, want) and torch.equal(ret, want_ret) and int(mask.sum()) == 24      # 没有作废的：和框架自带的逐位相同

    data, rewards, mask = batch([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    adv, _ = registry["shop_grpo"](token_level_rewards=rewards.clone(), response_mask=mask, config=cfg, index=uids, data=data)
    keep = [0, 2, 3, 4, 5]
    sub, _ = framework_grpo(token_level_rewards=rewards[keep].clone(), response_mask=torch.ones(5, 4, dtype=torch.long), index=uids[keep])
    assert torch.allclose(adv[keep], sub) and adv[1].abs().sum() == 0                           # 作废的那条不进组内的均值方差
    assert not torch.allclose(adv[0], want[0]) and torch.allclose(adv[3:], want[3:])            # 同组的变了，别的组不受影响
    assert mask[1].sum() == 0 and int(mask.sum()) == 20                                          # 它的掩码被清零：后面的损失里没有它

    data, rewards, mask = batch([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    adv, _ = registry["shop_grpo"](token_level_rewards=rewards.clone(), response_mask=mask, config=cfg, index=uids, data=data)
    assert adv[:3].abs().sum() == 0 and mask[:3].sum() == 0 and torch.allclose(adv[3:], want[3:])  # 组里只剩一条：整组不用
    with pytest.raises(RuntimeError, match="基础设施故障"):
        data, rewards, mask = batch([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        registry["shop_grpo"](token_level_rewards=rewards, response_mask=mask, config={"max_infra_fail_share": 0.1}, index=uids, data=data)
    with pytest.raises(RuntimeError, match="基础设施故障"):                                     # 不配上限时：一条都不容忍
        data, rewards, mask = batch([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        registry["shop_grpo"](token_level_rewards=rewards, response_mask=mask, config={}, index=uids, data=data)
    with pytest.raises(ValueError):
        registry["shop_grpo"](token_level_rewards=rewards, response_mask=mask, config=cfg, index=uids, data=None)   # 框架没打补丁


def test_group_b_estimator_and_reward_manager_handle_failed_trajectories(monkeypatch):
    mod, registry, _, torch, np = _load_shop_reward(monkeypatch)
    monkeypatch.setattr(shopsearch.client, "SearchClient", lambda url, **kw: FakeClient(CATALOG))
    good = play(make_core()[0], PRODUCT_TASK)
    broken = good[:1] + [rl_bridge.infra_obs("search_service", "connection refused")]
    n_turns = len(good)
    L = 2 * n_turns
    data = _Batch(
        {"responses": torch.zeros(3, L, dtype=torch.long), "prompts": torch.zeros(3, 3, dtype=torch.long),
         "attention_mask": torch.ones(3, 3 + L, dtype=torch.long)},
        {"extra_info": np.array([rl_bridge.task_to_extra_info(PRODUCT_TASK, i) for i in range(3)], dtype=object),
         "tool_interact_info": np.array([good, good, broken], dtype=object),
         "verl_tool_metrics": np.array([{"num_turns": n_turns}, {"num_turns": n_turns}, {"num_turns": 2}], dtype=object)})
    manager = mod.ShopRewardManager(tokenizer=None, allow_lexical_similarity=True)
    out = manager(data, return_dict=True)
    extra = out["reward_extra_info"]
    assert extra["infra_failed"] == [0.0, 0.0, 1.0] and extra["outcome"] == ["success", "success", "infra_failed"]
    assert out["reward_tensor"].sum(dim=1).tolist() == pytest.approx([extra["score"][0], extra["score"][1], 0.0]) and extra["score"][0] > 0.9
    assert all(len(v) == 3 for v in extra.values())

    # 优势估计。每一轮一个 token，轮与轮之间隔一个观察
    row = torch.tensor([1, 0] * n_turns)
    mask = torch.stack([row, row, torch.tensor([1, 0, 1, 0] + [0] * (L - 4))])
    values = torch.tensor([[0.2] * L, [0.4] * L, [0.7] * L]) * mask
    rewards = torch.zeros(3, L)
    rewards[0, 2 * n_turns - 2] = extra["score"][0]
    rewards[1, 2 * n_turns - 2] = extra["score"][1]

    def batch(uids):
        non_tensor = {k: np.array(v, dtype=object) for k, v in extra.items()}
        non_tensor["shop_resamples"] = np.array([0.0, 2.0, 2.0], dtype=object)
        return _Batch({"response_mask": mask.clone(), "values": values, "responses": torch.zeros(3, L, dtype=torch.long)}, non_tensor), \
            np.array(uids, dtype=object)

    # 默认：重采之后还有作废的轨迹就停下，不带着它训练
    d, uids = batch(["a", "a", "a"])
    with pytest.raises(RuntimeError, match="基础设施故障"):
        registry["bi_level_gae"](token_level_rewards=rewards, response_mask=d.batch["response_mask"],
                                 config={"bi_level": {"use_gca": False}}, index=uids, data=d)
    # 容忍模式：作废的那条优势为 0、掩码清零；同题剩下的两条和"只有它们俩"时的结果相同
    cfg = {"max_infra_fail_share": 0.5, "bi_level": {"use_gca": False}}
    d, uids = batch(["a", "a", "a"])
    adv, ret = registry["bi_level_gae"](token_level_rewards=rewards, response_mask=d.batch["response_mask"], config=cfg, index=uids, data=d)
    assert adv[2].abs().sum() == 0 and torch.equal(ret[2], values[2]) and d.batch["response_mask"][2].sum() == 0
    assert d.batch["response_mask"][:2].sum() == 2 * n_turns and mod.LAST_ADV_STATS["dropped_trajectories"] == 1.0
    assert mod.LAST_ADV_STATS["reward_sum_mismatch"] == pytest.approx(0.0, abs=1e-6)
    from shopsearch import advantage_torch as at
    pair, pair_ret, _ = at.shop_advantages(mask[:2], values[:2], torch.zeros(2, L, dtype=torch.long), extra["turn_rewards"][:2],
                                           extra["gca_info"][:2], ["a", "a"], [], use_gca=False)
    assert torch.allclose(adv[:2], pair) and torch.allclose(ret[:2], pair_ret)
    # 两组的纳入标准相同：同一道题只剩一条好轨迹时，这道题整个不用（A 组的同一条规则见上一个测试）
    d, uids = batch(["a", "b", "b"])
    adv, _ = registry["bi_level_gae"](token_level_rewards=rewards, response_mask=d.batch["response_mask"], config=cfg, index=uids, data=d)
    assert d.batch["response_mask"][1:].sum() == 0 and adv[1:].abs().sum() == 0      # b 题：一条作废，剩下的一条也不用
    assert d.batch["response_mask"][0].sum() == 0                                    # a 题本来就只有一条：同样不够两条
