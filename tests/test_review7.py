"""第七轮审核（对第六轮修复的复审）对应的回归测试。每一条对应报告里复现过的一个问题。"""

import asyncio
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
import urllib.error

import pytest

import shopsearch.client
import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import metrics, pipeline, rl_bridge
from shopsearch.client import DictProductStore, HttpProductStore, SearchClient, SearchServiceError
from shopsearch.llm import ChatClient, CompletionClient, ContextOverflow, LLMError
from shopsearch.pipeline import (BatchMismatch, Interrupted, Partial, atomic_write_jsonl, bounded_map, commit_publish,
                                 exclusive_lock, read_jsonl, task_fingerprint)
from shopsearch.rollout import run_episode
from shopsearch.scripted import NoisyOraclePolicy
from test_backend_hardening import (FINISH_REFUSE, ROOT, SEARCH, _Body, _fake_urlopen, _fake_verl_tool, _http_error, _install,
                                    _load_script, _run_launcher, _tasks, launcher, make_core, play)  # noqa: F401
from test_pipeline import SCRIPTS, run_script

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "a kettle"}]


# ---------------------------------------------------------------- 商品缓存和搜索接口的回答

def test_a_cache_hit_survives_eviction_by_another_thread_during_the_fetch():
    """容量为 1 的缓存里有 A。线程甲要 A 和 B，停在取 B 的请求上；这时线程乙取 C，把 A 挤出缓存。
    甲的结果里必须仍然有 A：它开始时明明命中了。早先是请求回来之后再去读共享缓存，A 已经不在了。"""
    by_id = {p["product_id"]: p for p in CATALOG}
    a, b, c = list(by_id)[:3]
    gate, entered = threading.Event(), threading.Event()

    class Slow(FakeClient):
        def get_products(self, ids):
            if b in ids:
                entered.set()
                assert gate.wait(5)
            return super().get_products(ids)

    store = HttpProductStore(Slow(CATALOG), cache_size=1)
    assert store.get(a) == by_id[a]
    result = {}
    t = threading.Thread(target=lambda: result.update(store.get_many([a, b])))
    t.start()
    assert entered.wait(5)
    assert store.get(c) == by_id[c] and list(store._cache) == [c]       # A 已经被挤出去了
    gate.set()
    t.join()
    assert result == {a: by_id[a], b: by_id[b]} and len(store._cache) == 1
    # 确认不存在的编号也是同样的道理：开始时就知道它不存在，不会因为别的线程而变成"再查一次"
    assert store.get_many(["nope"]) == {} and store.get_many(["nope", ""]) == {}


@pytest.mark.parametrize("bad", [[{"product_id": None}], [{}], [{"product_id": 123}], [{"product_id": ""}], {"product_id": "P1"}])
def test_products_without_a_proper_id_are_a_service_failure(bad, monkeypatch):
    monkeypatch.setattr(shopsearch.client.time, "sleep", lambda s: None)

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(bad).encode()

    monkeypatch.setattr(shopsearch.client.urllib.request, "urlopen", lambda url, timeout=None: Resp())
    client = SearchClient("http://x", retries=0)
    store = HttpProductStore(client)
    for call in (lambda: client.find_product("mouse"), lambda: client.view_product_information(["P1"]), lambda: store.get("P1")):
        with pytest.raises(SearchServiceError):                       # 不是 KeyError，也不是"查不到"
            call()
    assert "P1" not in store._cache                                   # 没有被记成"不存在"


def test_products_that_were_not_asked_for_are_rejected(monkeypatch):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps([{"product_id": "OTHER", "title": "t", "price": 1.0, "shop_id": "S", "service": []}]).encode()

    monkeypatch.setattr(shopsearch.client.urllib.request, "urlopen", lambda url, timeout=None: Resp())
    with pytest.raises(SearchServiceError, match="not asked for"):
        SearchClient("http://x", retries=0).get_products(["P1"])


# ---------------------------------------------------------------- 模型客户端

def test_only_real_context_overflow_messages_count_as_the_models_failure(monkeypatch):
    monkeypatch.setattr(shopsearch.llm.time, "sleep", lambda s: None)
    client = CompletionClient("m", base_url="http://x/v1", retries=0)

    def outcome(code, body):
        urlopen, _ = _fake_urlopen([_http_error(code, body)])
        monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
        try:
            client(MESSAGES)
        except ContextOverflow:
            return "overflow"
        except LLMError:
            return "service"

    assert outcome(400, "request ID is too long") == "service"        # 早先凡是 400 里有 too long 就算上下文超限
    assert outcome(400, '{"error": {"message": "prompt is too long for this route"}}') == "service"
    assert outcome(400, "This model's maximum context length is 16384 tokens. However, you requested 17000 tokens") == "overflow"
    assert outcome(400, '{"error": {"code": "context_length_exceeded", "message": "x"}}') == "overflow"
    assert outcome(400, "The decoder prompt (length 20000) is longer than the maximum model length of 16384") == "overflow"
    assert outcome(503, "maximum context length") == "service"        # 不是 400：服务故障，哪怕正文里有这句话


class _BrokenBody(io.BytesIO):
    def read(self, *a):
        raise http.client.IncompleteRead(b"par")


def test_an_error_reply_cut_off_mid_body_is_still_retried(monkeypatch):
    """503 的正文读到一半连接断了。早先在 except 分支里读正文时抛异常，整个重试循环被跳过，只请求了一次。"""
    monkeypatch.setattr(shopsearch.llm.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_BASE_URL", "http://x")
    monkeypatch.setenv("LLM_API_KEY", "k")

    def cut_503():
        return urllib.error.HTTPError("http://x", 503, "busy", {}, _BrokenBody())

    good = {"choices": [{"text": "hi", "finish_reason": "stop"}], "usage": {}}
    urlopen, calls = _fake_urlopen([cut_503(), cut_503(), good])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    assert CompletionClient("m", base_url="http://x/v1", retries=2)(MESSAGES) == "hi" and len(calls) == 3
    urlopen, calls = _fake_urlopen([cut_503(), {"choices": [{"message": {"content": "yo"}}], "usage": {}}])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    assert ChatClient("m", retries=2)(MESSAGES) == "yo" and len(calls) == 2


def test_after_the_stop_signal_a_client_sends_nothing_more(monkeypatch):
    stop = threading.Event()
    client = CompletionClient("m", base_url="http://x/v1", retries=5)
    client.stop = stop
    calls = []

    def urlopen(req, timeout=None):
        calls.append(1)
        stop.set()                                                   # 第一次请求失败的同时，用户按了 Ctrl-C
        raise _http_error(503, "busy")

    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    t0 = time.time()
    with pytest.raises(Interrupted):
        client(MESSAGES)
    assert len(calls) == 1 and time.time() - t0 < 1                  # 没有等完退避时间，也没有发第二次
    with pytest.raises(Interrupted):
        client(MESSAGES)
    assert len(calls) == 1                                           # 信号已经在：一次都不发
    # 做题循环把它当作"被中断"，不是"接口出错的一局"
    with pytest.raises(Interrupted):
        run_episode(PRODUCT_TASK, client, FakeClient(CATALOG), DictProductStore(CATALOG))


# ---------------------------------------------------------------- RL 工具环境

def test_a_late_replay_of_an_earlier_turn_does_not_break_the_trajectory():
    core, client = make_core()
    r0 = core.act("t", SEARCH, turn=0)
    r1 = core.act("t", SEARCH.replace("mouse", "keyboard"), turn=1)
    n = client.calls
    assert core.act("t", SEARCH, turn=0) == r0                        # 第 0 轮的请求迟到了：原样回答
    r2 = core.act("t", SEARCH.replace("mouse", "kettle"), turn=2)     # 轨迹照常往下走
    assert "step" in r2[0] and r2[0]["step"]["index"] == 2 and client.calls == n + 1
    assert core.act("t", SEARCH.replace("mouse", "keyboard"), turn=1) == r1
    # 同一轮来了不一样的内容：只拒绝这一个请求，轨迹不受影响
    conflict, done, _ = core.act("t", FINISH_REFUSE, turn=1)
    assert done and conflict["infra_error"] == "turn_conflict"
    r3 = core.act("t", FINISH_REFUSE, turn=3)
    assert "step" in r3[0] and r3[1] is True and core.sessions["t"].failed is None
    assert core.act("t", FINISH_REFUSE, turn=3) == r3 and core.act("t", SEARCH, turn=0) == r0      # 结束之后仍然能原样重放


def test_closing_a_busy_session_is_remembered_and_capacity_is_a_hard_limit():
    gate, entered = threading.Event(), threading.Event()

    class Slow(FakeClient):
        def find_product(self, *a, **k):
            entered.set()
            assert gate.wait(5)
            return super().find_product(*a, **k)

    core, _ = make_core(Slow(CATALOG), max_sessions=1)
    result = []
    t = threading.Thread(target=lambda: result.append(core.act("a", SEARCH, turn=0)))
    t.start()
    assert entered.wait(5)
    core.close("a")                                                   # 正忙：先记下
    assert "a" in core.sessions and core.sessions["a"].close_requested
    over, done, valid = core.act("b", FINISH_REFUSE, turn=0)          # 唯一的位置被占着，回收不了：明确告知过载
    assert done and not valid and over["infra_error"] == "overloaded" and set(core.sessions) == {"a"}
    gate.set()
    t.join()
    assert "step" in result[0][0] and core.sessions == {} and core.stats["closed"] == 1     # 处理完才删
    assert "step" in core.act("b", FINISH_REFUSE, turn=0)[0]          # 位置空出来了


# ---------------------------------------------------------------- 采样循环：工具请求失败、作废的轨迹重采

def _load_agent_loop(monkeypatch, tool_script, retries="2"):
    """rl/verl_tool_ext/shop_agent_loop.py 要 import verl_tool，本机没装：造一个最小的假基类。
    假基类的 run() 每次按 tool_script 给出一条轨迹的交互记录；interact_with_tool_server() 按需要抛异常。"""
    pkg, sub = types.ModuleType("verl_tool"), types.ModuleType("verl_tool.agent_loop")
    pkg.__path__, sub.__path__ = [], []
    registry = {}
    reg = types.ModuleType("verl_tool.agent_loop.agent_loop")
    reg.register = lambda name: (lambda cls: registry.setdefault(name, cls))
    base = types.ModuleType("verl_tool.agent_loop.verltool_agent_loop")
    runs = []

    class VerlToolAgentLoop:
        async def interact_with_tool_server(self, traj_id, action, do_action, extra_fields=None, is_last_step=False):
            response = {"success": True}                             # 工具服务回了一个 200，但缺字段
            return {"obs": response["observations"][0]}

        async def run(self, sampling_params, **kwargs):
            runs.append(kwargs)
            infos = tool_script.pop(0)
            if infos == "call_tool":
                infos = [await self.interact_with_tool_server("traj", "<tool_call>x</tool_call>", True)]
            return types.SimpleNamespace(extra_fields={"tool_interact_info": infos})

    base.VerlToolAgentLoop = VerlToolAgentLoop
    for name, mod in (("verl_tool", pkg), ("verl_tool.agent_loop", sub), ("verl_tool.agent_loop.agent_loop", reg),
                      ("verl_tool.agent_loop.verltool_agent_loop", base)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("SHOPSEARCH_ROOT", ROOT)
    monkeypatch.setenv("SHOP_TRAJ_RETRIES", retries)
    spec = importlib.util.spec_from_file_location("verl_tool.agent_loop.shop_agent_loop",
                                                  os.path.join(ROOT, "rl", "verl_tool_ext", "shop_agent_loop.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert registry["shop_agent"] is mod.ShopAgentLoop
    return mod, runs


def test_a_failed_trajectory_is_sampled_again_and_a_broken_tool_reply_does_not_raise(monkeypatch):
    good = play(make_core()[0], PRODUCT_TASK)
    broken = good[:1] + [rl_bridge.infra_obs("search_service", "down")]
    # 第一条：工具服务回了缺字段的 200（框架会在取字段时抛 KeyError）；第二条：搜索故障；第三条：正常
    mod, runs = _load_agent_loop(monkeypatch, ["call_tool", broken, good])
    out = asyncio.run(mod.ShopAgentLoop().run({}, validate=False))
    assert len(runs) == 3 and out.extra_fields["tool_interact_info"] == good and out.extra_fields["shop_resamples"] == 2.0
    # 工具请求失败时得到的是一条带故障标记的记录，字段和框架自己的记录对得上
    record = asyncio.run(mod.ShopAgentLoop().interact_with_tool_server("traj", "act", True))
    assert record["infra_error"] == "tool_request" and record["done"] == 1 and record["valid_action"] == 0
    assert record["obs"] == "" and record["success"] is False and "KeyError" in record["infra_detail"]
    assert "tool_request" in rl_bridge.infra_failure([record])
    # 一直不好：重采次数用完后把最后一条交出去，由优势估计按上限处理；正常的轨迹不重采
    mod, runs = _load_agent_loop(monkeypatch, [broken, broken, broken, good])
    out = asyncio.run(mod.ShopAgentLoop().run({}))
    assert len(runs) == 3 and rl_bridge.infra_failure(out.extra_fields["tool_interact_info"]) and out.extra_fields["shop_resamples"] == 2.0
    mod, runs = _load_agent_loop(monkeypatch, [good, good])
    out = asyncio.run(mod.ShopAgentLoop().run({}))
    assert len(runs) == 1 and out.extra_fields["shop_resamples"] == 0.0
    # 模型自己没写完工具调用（交互记录为空）不是故障，不重采
    mod, runs = _load_agent_loop(monkeypatch, [[], good])
    asyncio.run(mod.ShopAgentLoop().run({}))
    assert len(runs) == 1


def test_installer_also_installs_the_agent_loop(tmp_path):
    root = _fake_verl_tool(tmp_path)
    os.makedirs(root / "verl_tool" / "agent_loop", exist_ok=True)
    assert _install(root).returncode == 0
    assert (root / "verl_tool" / "agent_loop" / "shop_agent_loop.py").read_text(encoding="utf-8") == \
        open(os.path.join(ROOT, "rl", "verl_tool_ext", "shop_agent_loop.py"), encoding="utf-8").read()
    (root / "verl_tool" / "agent_loop" / "shop_agent_loop.py").write_text("# stale")
    assert _install(root, "--check").returncode == 1


# ---------------------------------------------------------------- 就绪探测和启动脚本

def test_service_checks_look_at_the_whole_answer_not_for_a_word():
    cs = _load_script("check_service")
    ok = {"service": "shopsearch-fast", "docs": 2746368, "index_id": "abc"}
    assert cs.check_search(ok) == "" and cs.check_search(ok, docs=2746368, index_id="abc") == ""
    assert "index_id" in cs.check_search({"service": "shopsearch-fast", "docs": 2746368})     # 旧版服务：没有索引指纹
    assert "不是同一份索引" in cs.check_search(ok, index_id="other")
    for bad in ({"docs": None}, {"service": "shopsearch-fast", "docs": None}, {"service": "shopsearch-fast", "docs": 0},
                {"service": "shopsearch-fast", "docs": True}, {"service": "other", "docs": 5}, {"/find_product": "q"}, [], "docs"):
        assert cs.check_search(bad)
    assert "不是同一份索引" in cs.check_search(ok, docs=10)
    step = {"index": 0, "kind": "invalid", "valid": False}
    good = {"observations": [{"obs": "<tool_response>\n{}\n</tool_response>", "step": step}], "dones": [False], "valids": [False]}
    assert cs.check_tool(good) == ""
    for bad in ({"observations": [{"obs": "", "step": {}}], "dones": [False], "valids": [False]}, {"step": {}}, {},
                dict(good, dones=[True]), dict(good, observations=[dict(good["observations"][0], step=dict(step, index=3))]),
                dict(good, observations=[rl_bridge.infra_obs("session_lost")]), dict(good, observations=[]),
                dict(good, observations=[{"obs": "", "error": "Tool processing failed"}])):
        assert cs.check_tool(bad)
    # 真的环境对那条试探动作的回答能通过
    obs, done, valid = make_core()[0].act("__probe__", "<tool_call>not json</tool_call>", turn=0)
    assert cs.check_tool({"observations": [obs], "dones": [done], "valids": [valid]}) == ""


def test_rl_launcher_refuses_a_search_service_with_no_products_and_counts_checkpoints_exactly(launcher):
    tmp_path, env, Search = launcher
    real = Search.do_GET

    def null_docs(self):
        data = b'{"service": "shopsearch-fast", "docs": null}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    Search.do_GET = null_docs
    try:
        down = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a")
    finally:
        Search.do_GET = real
    assert down.returncode != 0 and "商品数不对" in down.stdout and not (tmp_path / "runs" / "a").exists()
    wrong = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a", EXPECT_DOCS="7")
    assert wrong.returncode != 0 and "不是同一份索引" in wrong.stdout
    # 150 步、每 50 步存一次：正好 3 份（早先多算一份）；B 组 165 步：4 份
    done = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a", STEPS="150", EXPECT_DOCS="5")
    assert done.returncode == 0 and "actor 检查点 3 份" in done.stdout, done.stdout + done.stderr
    args = json.load(open(tmp_path / "runs" / "a" / "trainer_args.json"))["args"]
    assert args["actor_rollout_ref.rollout.agent.default_agent_loop"] == "shop_agent"
    assert "shop_agent_loop.ShopAgentLoop" in open(args["actor_rollout_ref.rollout.agent.agent_loop_config_path"]).read()
    assert args["algorithm.max_infra_fail_share"] == "0"
    done = _run_launcher(tmp_path, env, GROUP="B", OUT="runs/b", STEPS="150")
    assert done.returncode == 0 and "actor 检查点 4 份" in done.stdout, done.stdout + done.stderr


def test_children_left_behind_by_a_crashed_trainer_are_cleaned_up(launcher):
    """训练进程自己以非零退出，它启动的子进程（Ray、vLLM）还活着。早先脚本在 wait 返回后就把进程号清空了，退出清理找不到它们。"""
    tmp_path, env, _ = launcher
    stub = tmp_path / "vt" / "verl_tool" / "trainer" / "main_ppo.py"
    stub.write_text(stub.read_text().replace(
        'print("stub trainer started", flush=True)',
        'import subprocess\nchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])\n'
        # 第二个子进程另起自己的进程组（Ray 的工作进程就是这样）：按进程组清理找不到它，要按会话清理
        'other = subprocess.Popen([sys.executable, "-c", "import os, time; os.setpgid(0, 0); time.sleep(300)"],\n'
        '                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n'
        'import time as _t; _t.sleep(0.5)\n'
        'open(os.path.join(out, "child.pid"), "w").write(f"{child.pid} {other.pid}")\nprint("stub trainer started", flush=True)'))
    done = _run_launcher(tmp_path, env, GROUP="A", OUT="runs/a", STUB_EXIT="3")
    assert done.returncode == 3
    child, other = (int(x) for x in open(tmp_path / "runs" / "a" / "child.pid").read().split())

    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    for _ in range(50):
        if not alive(child) and not alive(other):
            break
        time.sleep(0.1)
    try:
        assert not alive(child)
        if sys.platform.startswith("linux"):
            # 另起进程组的那个也要清掉。靠的是"同一个会话"；macOS 查不到进程的会话号，这一条只在 Linux（服务器）上成立
            assert not alive(other)
    finally:
        for pid in (child, other):
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_shell_scripts_brace_variables_that_are_followed_by_chinese_text():
    """macOS 自带的 bash 3.2 会把变量名后面紧跟的中文当成变量名的一部分，报"未绑定的变量"（打包脚本就是这样在最后一行失败的）。"""
    pattern = re.compile(r"(?<![\\$])\$[A-Za-z_][A-Za-z0-9_]*(?=[^\x00-\x7f])")
    offenders = []
    for folder in ("scripts", "rl", "search_service"):
        for name in sorted(os.listdir(os.path.join(ROOT, folder))):
            if name.endswith(".sh"):
                for n, line in enumerate(open(os.path.join(ROOT, folder, name), encoding="utf-8"), 1):
                    if not line.lstrip().startswith("#") and pattern.search(line):
                        offenders.append(f"{folder}/{name}:{n}")
    assert offenders == []


# ---------------------------------------------------------------- 下载

def test_download_never_stitches_a_misaligned_range_reply_into_the_file(tmp_path):
    dl = _load_script("download_modelscope")
    dest = str(tmp_path / "f.bin")
    content = b"abcdef"
    for sha in ("", __import__("hashlib").sha256(content).hexdigest()):
        with open(dl.part_path(dest, sha), "wb") as f:
            f.write(b"abc")
        seen = []

        def server(req, timeout=None):
            rng = req.headers.get("Range")
            seen.append(rng)
            if rng == "bytes=3-":                                     # 要的是从 3 开始，给的却是从 2 开始
                return _Body(content[2:], 206, {"Content-Range": "bytes 2-5/6"})
            if rng is None:
                return _Body(content, 200, {})
            start = int(rng.split("=")[1].rstrip("-"))
            return _Body(content[start:], 206, {"Content-Range": f"bytes {start}-5/6"})

        dl.download("http://x/f", dest, len(content), sha, opener=server, sleep=lambda s: None)
        assert open(dest, "rb").read() == content                     # 早先会拼出 cdefef：长度对，内容错
        assert seen[-1] is None                                       # 最后是不带 Range 从头要的
        os.remove(dest)
    # 总长对不上的 206 同样不用；服务器一直这样时有限次后放弃
    with open(dl.part_path(dest, __import__("hashlib").sha256(content).hexdigest()), "wb") as f:
        f.write(b"abc")
    n = []

    def always_wrong(req, timeout=None):
        n.append(1)
        if req.headers.get("Range"):
            return _Body(b"def", 206, {"Content-Range": "bytes 3-5/999"})
        return _Body(b"ab", 200, {})                                  # 每次从头下都只给两个字节就断

    with pytest.raises(dl.DownloadError):
        dl.download("http://x/f", dest, len(content), __import__("hashlib").sha256(content).hexdigest(),
                    max_stalls=3, opener=always_wrong, sleep=lambda s: None)
    assert len(n) < 20 and not os.path.exists(dest)


def test_download_handles_empty_files_and_does_not_resume_without_a_digest(tmp_path):
    dl = _load_script("download_modelscope")
    empty = str(tmp_path / "sub" / ".gitkeep")
    dl.download("http://x/e", empty, 0, "", opener=lambda req, timeout=None: pytest.fail("0 字节的文件不需要请求"), sleep=lambda s: None)
    assert os.path.getsize(empty) == 0 and not os.path.exists(empty + ".part")
    dest = str(tmp_path / "f.bin")
    content = b"0123456789"
    ranges = []
    replies = [content[:4], content]                                  # 第一次只收到 4 个字节就断了

    def server(req, timeout=None):
        ranges.append(req.headers.get("Range"))
        return _Body(replies.pop(0), 200, {})

    dl.download("http://x/f", dest, len(content), "", opener=server, sleep=lambda s: None)
    assert open(dest, "rb").read() == content and ranges == [None, None]     # 没有摘要可核对：第二次从头下，不续传


# ---------------------------------------------------------------- 指纹迁移

def test_migration_goes_by_the_task_stored_in_the_record_not_by_the_old_fingerprint(tmp_path, monkeypatch):
    """旧指纹看不见 step_budget。一条轨迹是照着"预算 4"的题做的，后来题目改成了"预算 0"：旧指纹仍然对得上，
    早先的迁移脚本就给它盖上了现在这道题的新指纹，把一条过期的轨迹变成了当前有效的。"""
    from shopsearch.pipeline import task_fingerprint_v1

    then = dict(SHOP_TASK, task_id="s1", task_type="shop", step_budget=4)
    now = dict(then, step_budget=0)
    same = dict(PRODUCT_TASK, task_id="p1", task_type="product")
    tasks = tmp_path / "tasks.jsonl"
    atomic_write_jsonl(str(tasks), [now, same])
    d = tmp_path / "data" / "teacher"
    d.mkdir(parents=True)

    def episode(task, fp):
        msgs = [{"role": "user", "content": task["query"]}]
        return {"task_id": task["task_id"], "task_fp": fp, "episode": {"task": task, "messages": msgs}}, \
               {"task_id": task["task_id"], "task_fp": fp, "messages": msgs}

    ep_stale, sft_stale = episode(then, task_fingerprint_v1(then))        # 旧指纹；内嵌的题目是旧版本
    ep_ok, sft_ok = episode(same, task_fingerprint_v1(same))
    ep_wrong, sft_wrong = episode(then, task_fingerprint(now))            # 早先的脚本盖错的：盖着现在的指纹，内嵌的却是旧题
    ep_wrong["task_id"] = sft_wrong["task_id"] = "s1"
    atomic_write_jsonl(str(d / "episodes.jsonl"), [ep_stale, ep_ok])
    atomic_write_jsonl(str(d / "sft.jsonl"), [sft_stale, sft_ok, {"task_id": "p1", "task_fp": "x", "messages": [{"role": "user", "content": "?"}]}])
    argv = ["--tasks", tasks, "--pools", "", "--files", d / "episodes.jsonl", d / "sft.jsonl"]
    assert run_script("migrate_task_fp", argv + ["--write"], monkeypatch) == 1      # 有一条样本追溯不到来源：报告出来
    eps, sfts = read_jsonl(str(d / "episodes.jsonl")), read_jsonl(str(d / "sft.jsonl"))
    assert eps[1]["task_fp"] == task_fingerprint(same) == sfts[1]["task_fp"]       # 题目没变：升级成现在的指纹
    assert eps[0]["task_fp"] == task_fingerprint(then) != task_fingerprint(now)    # 题目变过：指纹是旧题的，如实成为过期记录
    assert sfts[0]["task_fp"] == task_fingerprint(then) and sfts[2]["task_fp"] == "x"
    assert eps[0]["episode"] == ep_stale["episode"]                                # 内容一个字都没动
    # 已经被盖错的：检查时报错，--write 改回正确的指纹
    atomic_write_jsonl(str(d / "episodes.jsonl"), [ep_wrong])
    atomic_write_jsonl(str(d / "sft.jsonl"), [sft_wrong])
    assert run_script("migrate_task_fp", argv, monkeypatch) == 1
    assert read_jsonl(str(d / "episodes.jsonl"))[0]["task_fp"] == task_fingerprint(now)       # 只检查，没有改
    assert run_script("migrate_task_fp", argv + ["--write"], monkeypatch) == 0
    assert read_jsonl(str(d / "episodes.jsonl"))[0]["task_fp"] == task_fingerprint(then)
    assert read_jsonl(str(d / "sft.jsonl"))[0]["task_fp"] == task_fingerprint(then)
    assert run_script("migrate_task_fp", argv, monkeypatch) == 0                  # 再跑一遍：没有要改的


# ---------------------------------------------------------------- 评测的续跑身份、写锁、签名的快照

class _Student:
    """代替推理服务。answers 决定它做对还是做错：True 用知道答案的脚本，False 故意答错。"""
    good = True
    calls = 0

    def __init__(self, model, **kwargs):
        self.usage, self.timeout = {"calls": 0}, 1.0

    def __call__(self, messages, **overrides):
        _Student.calls += 1
        task = next(t for t in _Student.tasks if any(m["role"] == "user" and m["content"] == t["query"] for m in messages))
        return NoisyOraclePolicy(task, "ok" if _Student.good else "wrong_final")(messages)


def _weights(path, payload):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "model.safetensors"), "wb") as f:
        f.write(payload)
    return path


def test_eval_does_not_reuse_results_when_the_weights_or_the_endpoint_change(tmp_path, monkeypatch):
    path, tasks = _tasks(tmp_path, n=1)
    _Student.tasks, _Student.calls = tasks, 0
    monkeypatch.setattr(shopsearch.llm, "CompletionClient", _Student)
    tail = b"\x00" * (2 << 20)                                        # 两份权重一样大、开头 2MB 相同，只有最后几个字节不同
    w_a, w_b = _weights(str(tmp_path / "a" / "ckpt"), tail + b"AAAA"), _weights(str(tmp_path / "b" / "ckpt"), tail + b"BBBB")
    d_a, d_b = metrics.model_digest(w_a), metrics.model_digest(w_b)
    assert d_a != d_b
    loaded = {"name": f"shared-alias@{d_a}"}                          # 推理服务内存里是哪一份：serve_student.py 写进模型名的

    monkeypatch.setattr(shopsearch.llm, "served_models", lambda url, **kw: [{"id": loaded["name"], "root": "/some/path"}])
    out = tmp_path / "eval"
    base = ["--tasks", path, "--out", out, "--model", "shared-alias", "--threads", 2, "--student-url", "http://a/v1"]

    def success():
        return json.load(open(out / "metrics.json", encoding="utf-8"))["overall"]["success"]

    _Student.good = True
    assert run_script("eval_student", base + ["--model-path", w_a], monkeypatch) == 0 and success() == 1.0
    n = _Student.calls
    assert run_script("eval_student", base + ["--model-path", w_a], monkeypatch) == 0 and _Student.calls == n     # 同一份：续跑不重做
    # 磁盘上换成了 B，服务内存里还是 A（启动之后权重目录被更新）：服务里没有"名字@B 的摘要"，一次请求都不发，停下
    assert run_script("eval_student", base + ["--model-path", w_b], monkeypatch) != 0 and _Student.calls == n
    _Student.good = False                                             # 服务重启、加载了 B；这个模型全做错
    loaded["name"] = f"shared-alias@{d_b}"
    assert run_script("eval_student", base + ["--model-path", w_b], monkeypatch) == 0
    assert _Student.calls > n and success() == 0.0                    # 早先：一次请求都不发，照样报 100%
    n = _Student.calls
    other_url = [a if a != "http://a/v1" else "http://b/v1" for a in base]
    assert run_script("eval_student", other_url + ["--model-path", w_b], monkeypatch) == 0 and _Student.calls > n   # 换了推理地址：重做
    manifest = json.load(open(out / "run.json", encoding="utf-8"))
    assert manifest["weights"] == "sha256:" + d_b and manifest["student_url"] == "http://b/v1"
    assert manifest["served_model"] == f"shared-alias@{d_b}"
    # 已经全部做完的批次重新汇总时不需要推理服务（它可能已经关了）
    monkeypatch.setattr(shopsearch.llm, "served_models", lambda url, **kw: None)
    n = _Student.calls
    assert run_script("eval_student", other_url + ["--model-path", w_b], monkeypatch) == 0 and _Student.calls == n
    # 还有题要做、却连不上服务或服务没有带摘要的名字：身份核对不了，停下
    fresh = [a if a != out else tmp_path / "eval2" for a in base]
    assert run_script("eval_student", fresh + ["--model-path", w_b], monkeypatch) != 0
    monkeypatch.setattr(shopsearch.llm, "served_models", lambda url, **kw: [{"id": "shared-alias", "root": w_b}])
    assert run_script("eval_student", fresh + ["--model-path", w_b], monkeypatch) != 0 and _Student.calls == n
    # 不给权重目录：拒绝，除非明确说了不核对
    assert run_script("eval_student", fresh, monkeypatch) != 0
    assert run_script("eval_student", fresh + ["--allow-unverified-model"], monkeypatch) == 0


def test_one_output_directory_takes_one_writer_at_a_time(tmp_path, monkeypatch):
    path, _ = _tasks(tmp_path, n=1)
    out = tmp_path / "eval"
    lock = exclusive_lock(str(out))
    with pytest.raises(BatchMismatch):
        exclusive_lock(str(out))
    argv = ["--tasks", path, "--out", out, "--policy", "oracle"]
    assert run_script("eval_student", argv, monkeypatch) != 0 and not (out / "episodes.jsonl").exists()   # 别人占着：不写
    lock.close()
    assert run_script("eval_student", argv, monkeypatch) == 0
    assert run_script("eval_student", argv, monkeypatch) == 0         # 上一次结束后锁已经放开
    took = tmp_path / "takeover"
    lock = exclusive_lock(str(took))
    targv = ["--tasks", path, "--student-episodes", out, "--out", took, "--policy", "oracle"]
    assert run_script("takeover", targv, monkeypatch) != 0
    lock.close()
    assert run_script("takeover", targv, monkeypatch) == 0


def test_takeover_reads_the_signed_first_pass_not_the_working_log(tmp_path, monkeypatch):
    path, tasks = _tasks(tmp_path)
    out = tmp_path / "student"
    base = ["--tasks", path, "--out", out, "--policy", "noisy", "--noisy-ok", 0.0, "--threads", 2]
    assert run_script("eval_student", base, monkeypatch) == 0
    manifest = json.load(open(out / "run.json", encoding="utf-8"))
    assert "first_pass.jsonl" in manifest["files"] and len(read_jsonl(str(out / "first_pass.jsonl"))) == len(tasks)
    took = tmp_path / "takeover"
    targv = ["--tasks", path, "--student-episodes", out / "episodes.jsonl", "--out", took, "--policy", "oracle"]
    # 工作记录被整个换成别的内容（同样的配置指纹）：接管不受影响，因为它读的不是这个文件
    rows = read_jsonl(str(out / "episodes.jsonl"))
    for r in rows:
        r["episode"]["stop_reason"], r["score"]["reason"] = "finished", "success"
    atomic_write_jsonl(str(out / "episodes.jsonl"), rows)
    assert run_script("takeover", targv, monkeypatch) == 0 and len(read_jsonl(str(took / "sft.jsonl"))) > 0
    # 快照本身被换过：和清单里的 SHA-256 对不上，拒绝
    atomic_write_jsonl(str(out / "first_pass.jsonl"), rows)
    assert run_script("takeover", ["--tasks", path, "--student-episodes", out, "--out", tmp_path / "t2", "--policy", "oracle"],
                      monkeypatch) != 0
    # 每题做多遍时默认不存快照，接管会说明怎么办；加 --first-pass yes 才有
    multi = tmp_path / "multi"
    margv = ["--tasks", path, "--out", multi, "--policy", "noisy", "--noisy-ok", 0.0, "--samples", 2, "--threads", 2]
    assert run_script("eval_student", margv, monkeypatch) == 0 and not (multi / "first_pass.jsonl").exists()
    assert run_script("takeover", ["--tasks", path, "--student-episodes", multi, "--out", tmp_path / "t3", "--policy", "oracle"],
                      monkeypatch) != 0
    assert run_script("eval_student", margv + ["--first-pass", "yes"], monkeypatch) == 0
    assert len(read_jsonl(str(multi / "first_pass.jsonl"))) == len(tasks)
    assert run_script("takeover", ["--tasks", path, "--student-episodes", multi, "--out", tmp_path / "t3", "--policy", "oracle"],
                      monkeypatch) == 0


def test_compare_pairs_tasks_by_id_and_content_and_checks_the_judge(tmp_path, monkeypatch, capsys):
    """同一个题号、不同的题干，各跑一份合法的评测。早先只按题号配对，会把两道不同的题的成绩相减。"""
    path, tasks = _tasks(tmp_path, n=2)
    a, b = tmp_path / "a", tmp_path / "b"
    assert run_script("eval_student", ["--tasks", path, "--out", a, "--policy", "noisy", "--noisy-ok", 0.0], monkeypatch) == 0
    changed = tmp_path / "changed.jsonl"
    atomic_write_jsonl(str(changed), [dict(t, query=t["query"] + " (reworded)") for t in tasks])
    assert run_script("eval_student", ["--tasks", changed, "--out", b, "--policy", "oracle"], monkeypatch) == 0
    per = read_jsonl(str(a / "per_task.jsonl"))
    assert all(r["task_fp"] == task_fingerprint(t) for r, t in zip(per, sorted(tasks, key=lambda t: t["task_id"])))
    capsys.readouterr()
    assert run_script("compare_runs", [a / "per_task.jsonl", b / "per_task.jsonl"], monkeypatch) != 0
    assert "题目内容不同" in capsys.readouterr().out
    # 一半的题改过：只比没改过的那一半
    half = tmp_path / "half.jsonl"
    atomic_write_jsonl(str(half), [dict(t, query=t["query"] + " (reworded)") if i % 2 else t for i, t in enumerate(tasks)])
    c = tmp_path / "c"
    assert run_script("eval_student", ["--tasks", half, "--out", c, "--policy", "oracle"], monkeypatch) == 0
    capsys.readouterr()
    assert run_script("compare_runs", [a / "per_task.jsonl", c / "per_task.jsonl"], monkeypatch) == 0
    printed = capsys.readouterr().out
    assert f"有 {len(tasks) // 2} 道题两边题号相同、题目内容不同" in printed
    r = metrics.paired_compare(read_jsonl(str(a / "per_task.jsonl")), read_jsonl(str(c / "per_task.jsonl")))
    assert r["n_common"] == len(tasks) - len(tasks) // 2 and r["changed"] == len(tasks) // 2
    # 判分版本不同：拒绝
    manifest = json.load(open(c / "run.json", encoding="utf-8"))
    files = {name: str(c / entry["path"]) for name, entry in manifest.pop("files").items()}
    commit_publish(str(c), dict(manifest, judge_version="judge-older"), files)
    assert run_script("compare_runs", [a / "per_task.jsonl", c / "per_task.jsonl"], monkeypatch) != 0
    assert run_script("compare_runs", [a / "per_task.jsonl", c / "per_task.jsonl", "--allow-different-judge"], monkeypatch) == 0


# ---------------------------------------------------------------- 同一道题的几次尝试

def test_finished_attempts_are_kept_when_a_later_attempt_of_the_same_task_fails(tmp_path, monkeypatch):
    """老师第一次完整做完但不合格，第二次做到一半搜索服务出错。第一次的记录已经花了钱：要落盘，续跑时不再重做。"""
    path, tasks = _tasks(tmp_path, n=1)
    tasks = tasks[:1]
    atomic_write_jsonl(str(path), tasks)
    out = tmp_path / "teacher"
    spec = importlib.util.spec_from_file_location("script_teacher_partial", os.path.join(SCRIPTS, "sample_teacher.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "SearchClient", lambda url: FakeClient(CATALOG))
    monkeypatch.setattr(mod, "HttpProductStore", lambda client: DictProductStore(CATALOG))
    real, calls = mod.run_episode, []

    def flaky(task, llm, client, store, **kw):
        calls.append(1)
        if len(calls) == 1:
            return real(task, NoisyOraclePolicy(task, "wrong_final"), client, store, **kw)      # 做完了，但答错：不合格
        raise SearchServiceError("connection refused")

    monkeypatch.setattr(mod, "run_episode", flaky)
    argv = ["sample_teacher", "--tasks", str(path), "--out", str(out), "--policy", "oracle", "--attempts", "3", "--threads", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SearchServiceError):
        mod.main()
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert len(rows) == 1 and rows[0]["attempt"] == 0 and rows[0]["accepted"] is False      # 早先：日志是空的
    calls.clear()
    monkeypatch.setattr(mod, "run_episode", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    try:
        mod.main()
    except SystemExit as e:
        assert e.code in (0, None)
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert [r["attempt"] for r in rows] == [0, 1] and rows[1]["accepted"] is True and len(calls) == 1    # 只补做了第二次


def test_partial_results_surface_through_the_batch_runner():
    def work(item):
        if item == 1:
            raise Partial(["done-before-the-error"], SearchServiceError("down"))
        if item == 2:
            raise Partial(["done-before-ctrl-c"], Interrupted())
        return [f"ok-{item}"]

    got = {item: (rows, err) for item, rows, err in bounded_map(work, [0, 1, 2], threads=1)}
    assert got[0] == (["ok-0"], None)
    assert isinstance(got[1][1], Partial) and got[1][1].rows == ["done-before-the-error"] and isinstance(got[1][1].cause, SearchServiceError)
    assert isinstance(got[2][1], Partial) and isinstance(got[2][1].cause, Interrupted)
