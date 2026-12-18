"""第八轮审核（对第七轮修复的复审）对应的回归测试。每一条对应报告里复现过的一个问题。"""

import hashlib
import http.server
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

import shopsearch.client
import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, FakeClient
from shopsearch import pipeline, rl_bridge
from shopsearch.client import DictProductStore, HttpProductStore, SearchClient, SearchServiceError
from shopsearch.llm import _is_context_overflow
from shopsearch.pipeline import BatchMismatch, atomic_write_jsonl, begin_publish, commit_publish, jsonl_from_bytes, read_verified
from shopsearch.tools import ShopSession, StepRecord
from test_backend_hardening import (ROOT, _Batch, _Body, _load_script, _load_shop_reward, _run_launcher, _tasks,  # noqa: F401
                                    launcher, make_core, play)
from test_pipeline import SCRIPTS, run_script

CARD = {"product_id": "P1", "title": "Acme Mouse", "price": 9.5, "shop_id": "S1", "service": [], "sold_count": 3}


def _serve_json(monkeypatch, replies):
    """把 urlopen 换成按顺序吐 replies 的假服务，返回记录请求地址的列表。"""
    seen = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.data).encode()

    def urlopen(url, timeout=None):
        seen.append(url)
        return Resp(replies.pop(0) if len(replies) > 1 else replies[0])

    monkeypatch.setattr(shopsearch.client.urllib.request, "urlopen", urlopen)
    return seen


# ---------------------------------------------------------------- 1. 评测的身份：索引内容

def test_eval_does_not_reuse_results_from_an_index_with_the_same_size_but_other_products(tmp_path, monkeypatch):
    path, _ = _tasks(tmp_path, n=1)
    out = tmp_path / "eval"
    argv = ["--tasks", path, "--out", out, "--policy", "oracle", "--threads", 2]

    def n_rows():
        return sum(1 for _ in open(out / "episodes.jsonl", encoding="utf-8"))

    monkeypatch.setattr(FakeClient, "index_id", "index-A")
    assert run_script("eval_student", argv, monkeypatch) == 0
    n = n_rows()
    assert run_script("eval_student", argv, monkeypatch) == 0 and n_rows() == n          # 同一份索引：续跑不重做
    monkeypatch.setattr(FakeClient, "index_id", "index-B")                              # 商品数没变，内容变了
    assert run_script("eval_student", argv, monkeypatch) == 0 and n_rows() == 2 * n      # 早先：一次搜索都不发，照样报旧成绩
    manifest = json.load(open(out / "run.json", encoding="utf-8"))
    assert manifest["index_id"] == "index-B" and manifest["index_docs"] == len(CATALOG)

    def old_service(self):
        raise SearchServiceError("no index_id")

    monkeypatch.setattr(FakeClient, "health", old_service)                              # 认不出是哪份索引：停下
    assert run_script("eval_student", ["--tasks", path, "--out", tmp_path / "eval2", "--policy", "oracle"], monkeypatch) != 0
    assert not (tmp_path / "eval2" / "episodes.jsonl").exists()


def test_health_without_an_index_fingerprint_is_not_accepted(monkeypatch):
    _serve_json(monkeypatch, [{"service": "shopsearch-fast", "docs": 5}])
    with pytest.raises(SearchServiceError):
        SearchClient("http://x").health()
    _serve_json(monkeypatch, [{"service": "shopsearch-fast", "docs": 5, "index_id": "abc"}])
    assert SearchClient("http://x").health()["index_id"] == "abc"


# ---------------------------------------------------------------- 1b. 评测的身份：服务内存里的权重

STUB_SERVER = r'''
import http.server, json, os, sys
args = sys.argv[1:]
path, name, port = args[0], args[args.index("--served-model-name") + 1], int(args[args.index("--port") + 1])
if os.environ.get("STUB_TAMPER"):            # 模拟"加载期间权重被换掉"
    with open(os.path.join(path, "model.safetensors"), "ab") as f:
        f.write(b"changed")
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        data = json.dumps({"data": [{"id": name, "root": path}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_the_serving_launcher_puts_the_loaded_weights_digest_into_the_model_name(tmp_path):
    from shopsearch import metrics
    weights = tmp_path / "ckpt"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"w" * 1000)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB_SERVER)
    env = dict(os.environ, SERVE_CMD=f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))}")
    script = os.path.join(SCRIPTS, "serve_student.py")
    port = _free_port()
    digest = metrics.model_digest(str(weights))
    proc = subprocess.Popen([sys.executable, script, "--model-path", str(weights), "--name", "e1a", "--port", str(port)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        lines = []
        for line in proc.stdout:
            lines.append(line)
            if "就绪" in line:
                break
        assert "就绪" in lines[-1] and f"e1a@{digest}" in lines[-1], "".join(lines)
        assert shopsearch.llm.served_models(f"http://127.0.0.1:{port}/v1")[0]["id"] == f"e1a@{digest}"
        proc.send_signal(signal.SIGTERM)                              # 停掉启动脚本：推理服务也要跟着停
        proc.wait(timeout=20)
        deadline = time.time() + 10
        while _port_open(port) and time.time() < deadline:
            time.sleep(0.1)
        assert not _port_open(port)
    finally:
        if proc.poll() is None:
            proc.kill()
    # 加载期间权重目录被改了：说不清内存里是哪一份，启动脚本停掉服务、以失败结束
    port = _free_port()
    done = subprocess.run([sys.executable, script, "--model-path", str(weights), "--name", "e1a", "--port", str(port)],
                          env=dict(env, STUB_TAMPER="1"), capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and "加载期间权重目录被改过" in done.stdout + done.stderr
    assert not _port_open(port)
    # 模型名由脚本生成，不接受自己指定
    done = subprocess.run([sys.executable, script, "--model-path", str(weights), "--name", "e1a", "--port", str(port),
                           "--", "--served-model-name", "x"], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode != 0


# ---------------------------------------------------------------- 2. 验签和读取是同一份字节

def _publish(out, tag):
    path = os.path.join(out, "per_task.jsonl")
    begin_publish(out)
    atomic_write_jsonl(path, [{"task_id": "t", "tag": tag}])
    commit_publish(out, {"tag": tag}, {"per_task.jsonl": path})


def test_what_is_verified_is_what_is_parsed_even_if_the_directory_is_republished_in_between(tmp_path, monkeypatch):
    out = str(tmp_path)
    _publish(out, "A")
    manifest, blobs = read_verified(out, need=["per_task.jsonl"])
    _publish(out, "B")                                                # 验完之后、解析之前，另一次评测发布了新结果
    rows = jsonl_from_bytes(blobs["per_task.jsonl"])
    assert manifest["tag"] == "A" and rows == [{"task_id": "t", "tag": "A"}]             # 早先：验的是 A，读到的是 B
    assert hashlib.sha256(blobs["per_task.jsonl"]).hexdigest() == manifest["files"]["per_task.jsonl"]["sha256"]

    # 读清单和读产物之间被重新发布：读到的是 B 的文件，和手里 A 的清单对不上，拒绝
    _publish(out, "A")
    real_open = open
    state = {"armed": True}

    def racing_open(path, *a, **kw):
        if state["armed"] and str(path).endswith("per_task.jsonl") and "r" in (a[0] if a else kw.get("mode", "r")):
            state["armed"] = False
            _publish(out, "B")
        return real_open(path, *a, **kw)

    monkeypatch.setattr(pipeline, "open", racing_open, raising=False)
    with pytest.raises(BatchMismatch):
        read_verified(out, need=["per_task.jsonl"])
    monkeypatch.undo()
    assert read_verified(out, need=["per_task.jsonl"])[0]["tag"] == "B"


def test_downstream_scripts_parse_the_verified_bytes(tmp_path, monkeypatch):
    """筛题、对比、接管三个脚本都不再"验完之后按路径重新读"。"""
    for name in ("filter_rl_tasks", "compare_runs", "takeover"):
        source = open(os.path.join(SCRIPTS, f"{name}.py"), encoding="utf-8").read()
        assert "read_verified(" in source and "jsonl_from_bytes(" in source and "load_manifest(" not in source, name
    path, _ = _tasks(tmp_path, n=1)
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        assert run_script("eval_student", ["--tasks", path, "--out", out, "--policy", "oracle"], monkeypatch) == 0
    assert run_script("compare_runs", [a / "per_task.jsonl", b / "per_task.jsonl", "--boot", 50], monkeypatch) == 0
    with open(a / "per_task.jsonl", "a", encoding="utf-8") as f:      # 发布之后被改过：拒绝
        f.write("\n")
    assert run_script("compare_runs", [a / "per_task.jsonl", b / "per_task.jsonl", "--boot", 50], monkeypatch) != 0


# ---------------------------------------------------------------- 3. 下载：同一个目标文件同一时刻只有一个下载

def test_two_downloads_of_the_same_file_cannot_corrupt_a_published_file(tmp_path):
    dl = _load_script("download_modelscope")
    dest = str(tmp_path / "f.bin")
    good = b"B" * 6
    sha = hashlib.sha256(good).hexdigest()
    paused, resume = threading.Event(), threading.Event()
    requests = []

    class SlowBody(_Body):
        def read(self, n=-1):
            paused.set()
            assert resume.wait(10)
            return super().read(n)

    def opener(req, timeout=None):
        requests.append(threading.current_thread().name)
        return SlowBody(good, 200, {}) if len(requests) == 1 else _Body(good, 200, {})

    errors = []

    def run():
        try:
            dl.download("http://x/f", dest, len(good), sha, opener=opener, sleep=lambda s: None)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    first = threading.Thread(target=run, name="first")
    first.start()
    assert paused.wait(5)                                             # 第一个下载停在读数据上，手里握着暂存文件
    second = threading.Thread(target=run, name="second")
    second.start()
    second.join(0.5)
    assert second.is_alive() and requests == ["first"]                # 第二个在等锁，没有碰暂存文件，也没有发请求
    resume.set()
    first.join(10)
    second.join(10)
    assert not errors and open(dest, "rb").read() == good
    assert requests == ["first"]                                      # 等到锁之后发现文件已经下好：直接返回
    assert [n for n in os.listdir(tmp_path) if n.endswith(".part")] == []


def test_a_part_file_from_another_revision_is_never_resumed(tmp_path):
    dl = _load_script("download_modelscope")
    dest = str(tmp_path / "model.bin")
    new = b"new-content"
    sha = hashlib.sha256(new).hexdigest()
    old_part = dl.part_path(dest, hashlib.sha256(b"old-content").hexdigest())
    with open(old_part, "wb") as f:                                   # 旧版本下到一半留下的
        f.write(b"old-c")
    neighbour = str(tmp_path / "model.bin.extra.0123456789abcdef.part")   # 名字相近的另一个文件的暂存：不能动
    open(neighbour, "wb").close()
    ranges = []

    def opener(req, timeout=None):
        ranges.append(req.headers.get("Range"))
        return _Body(new, 200, {})

    dl.download("http://x/f", dest, len(new), sha, opener=opener, sleep=lambda s: None)
    assert open(dest, "rb").read() == new and ranges == [None]        # 从头下，没有接着旧版本的暂存文件写
    assert not os.path.exists(old_part) and os.path.exists(neighbour)


# ---------------------------------------------------------------- 4. 残缺的商品记录

def test_a_product_with_only_an_id_is_a_service_failure_and_is_not_cached(monkeypatch):
    full = dict(CARD, sku_options={}, attributes={})
    seen = _serve_json(monkeypatch, [[{"product_id": "P1"}], [full]])
    store = HttpProductStore(SearchClient("http://x", retries=0))
    with pytest.raises(SearchServiceError, match="no title"):
        store.get("P1")
    assert store.get("P1") == full and len(seen) == 2                 # 早先：残缺的那份被缓存，第二次不再发请求
    for broken in (dict(CARD, price="9.5"), dict(CARD, price=True), dict(CARD, price=float("nan")), dict(CARD, service="COD"),
                   dict(CARD, title=None), {k: v for k, v in CARD.items() if k != "shop_id"}, dict(CARD, sku_options=[])):
        _serve_json(monkeypatch, [[broken]])
        with pytest.raises(SearchServiceError):
            SearchClient("http://x", retries=0).get_products(["P1"])
    _serve_json(monkeypatch, [[dict(CARD, shop_id=None)]])            # 商品库里确实有一个商品的 shop_id 是空值：合法
    assert SearchClient("http://x", retries=0).get_products(["P1"])[0]["shop_id"] is None
    _serve_json(monkeypatch, [[{"product_id": "P1"}]])
    with pytest.raises(SearchServiceError):
        SearchClient("http://x", retries=0).find_product("mouse")


def test_details_of_a_product_that_was_not_asked_for_are_rejected(monkeypatch):
    _serve_json(monkeypatch, [[{"product_id": "P1", "description": "d", "sku_options": {}, "attributes": {}}]])
    with pytest.raises(SearchServiceError, match="not asked for"):
        SearchClient("http://x", retries=0).view_product_information(["P2"])
    assert SearchClient("http://x", retries=0).view_product_information(["P1"])[0]["product_id"] == "P1"
    _serve_json(monkeypatch, [[{"product_id": "P1", "attributes": "red"}]])
    with pytest.raises(SearchServiceError):
        SearchClient("http://x", retries=0).view_product_information(["P1"])


# ---------------------------------------------------------------- 5. 判分时的短暂故障

def test_a_brief_search_outage_while_judging_is_retried_instead_of_voiding_the_trajectory(monkeypatch):
    mod, _, _, torch, np = _load_shop_reward(monkeypatch)
    fails = {"left": 0, "calls": 0}

    class Flaky(FakeClient):
        def get_products(self, ids):
            fails["calls"] += 1
            if fails["left"] > 0:
                fails["left"] -= 1
                raise SearchServiceError("connection refused")
            return super().get_products(ids)

    monkeypatch.setattr(shopsearch.client, "SearchClient", lambda url, **kw: Flaky(CATALOG))
    waits = []
    monkeypatch.setattr(mod.time, "sleep", waits.append)
    good = play(make_core()[0], PRODUCT_TASK)
    n_turns = len(good)

    def judge(n_fail):
        fails["left"], fails["calls"] = n_fail, 0
        waits.clear()
        data = _Batch(
            {"responses": torch.zeros(1, 2 * n_turns, dtype=torch.long), "prompts": torch.zeros(1, 3, dtype=torch.long),
             "attention_mask": torch.ones(1, 3 + 2 * n_turns, dtype=torch.long)},
            {"extra_info": np.array([rl_bridge.task_to_extra_info(PRODUCT_TASK, 0)], dtype=object),
             "tool_interact_info": np.array([good], dtype=object),
             "verl_tool_metrics": np.array([{"num_turns": n_turns}], dtype=object)})
        manager = mod.ShopRewardManager(tokenizer=None, allow_lexical_similarity=True, judge_retry_waits=[1.0, 2.0])
        return manager(data, return_dict=True)["reward_extra_info"]

    extra = judge(2)                                                  # 前两次查商品失败，第三次好了
    assert extra["infra_failed"] == [0.0] and extra["outcome"] == ["success"] and waits == [1.0, 2.0]
    extra = judge(99)                                                 # 一直不好：等完规定的次数后才作废
    assert extra["infra_failed"] == [1.0] and waits == [1.0, 2.0] and fails["calls"] == 3
    assert "search_service_in_reward" in extra["infra_error"][0]
    extra = judge(0)
    assert extra["infra_failed"] == [0.0] and waits == []


# ---------------------------------------------------------------- 6. HTTP 200 但 step 是坏的

@pytest.mark.parametrize("step", [None, {}, [], "x", {"index": 0}])
def test_a_malformed_step_record_is_an_infrastructure_failure_not_a_crash_in_the_judge(step):
    infos = [{"obs": "", "step": step, "success": True}]
    assert "malformed step" in rl_bridge.infra_failure(infos)
    out = rl_bridge.score_rollout(PRODUCT_TASK, infos, 1, DictProductStore(CATALOG), lambda a, b: 1.0)     # 早先：TypeError
    assert out["infra_failed"] == 1.0 and out["score"] == 0.0


def test_step_records_with_wrong_types_or_the_wrong_turn_are_caught_and_real_ones_pass():
    good = play(make_core()[0], PRODUCT_TASK)
    assert rl_bridge.infra_failure(good) == ""
    assert all(rl_bridge.step_problem(info["step"], i) == "" for i, info in enumerate(good))
    for field, value in (("index", 5), ("index", True), ("kind", "search2"), ("valid", "yes"), ("observation", None),
                         ("new_observed", [1]), ("tool", 3), ("repeat", None)):
        broken = [dict(info, step=dict(info["step"])) for info in good]
        broken[0]["step"][field] = value
        assert "malformed step" in rl_bridge.infra_failure(broken), field
    extra_field = [dict(info, step=dict(info["step"], surprise=1)) for info in good]
    assert rl_bridge.infra_failure(extra_field)
    bad_final = [dict(info) for info in good]
    bad_final[-1]["final"] = "recommend"
    assert "final" in rl_bridge.infra_failure(bad_final)
    # 能过检查的记录一定能还原成步骤
    steps, _, final = rl_bridge.episode_from_tool_info(good, len(good))
    assert all(isinstance(s, StepRecord) for s in steps) and final is not None


# ---------------------------------------------------------------- 7. 模型写出的非法 Unicode

def test_an_unpaired_surrogate_in_a_tool_call_is_the_models_mistake_not_an_infrastructure_failure():
    core, client = make_core()
    action = '<think>x</think>\n<tool_call>\n{"name": "search_products", "arguments": {"q": "\\ud800"}}\n</tool_call>'
    obs, done, valid = core.act("t", action, turn=0)
    assert not obs.get("infra_error") and not done and not valid and client.calls == 0     # 早先：env_exception，整条轨迹作废
    assert obs["step"]["kind"] == "invalid" and "Unicode" in obs["step"]["error"]
    json.dumps(obs, ensure_ascii=False).encode("utf-8")               # 记录本身能写进 UTF-8 的文件、能经 HTTP 传回去
    assert rl_bridge.infra_failure([obs]) == ""
    assert core.sessions["t"].session.calls_used == 1                 # 和别的无效调用一样占一次

    session = ShopSession(FakeClient(CATALOG), DictProductStore(CATALOG))
    for name, args in (("search_products", {"q": "mouse", "shop_id": "\udfff"}), ("search_products", {"\ud800": 1, "q": "mouse"}),
                       ("get_product_detail", {"product_ids": ["\ud83d"]}), ("finish", {"status": "refuse", "product_ids": [],
                                                                                         "explanation": "\ud800"})):
        record = session.step(name, args)
        assert not record.valid and record.arguments is None
        json.dumps(record.to_dict(), ensure_ascii=False).encode("utf-8")
    assert not session.done                                           # 带坏字符的 finish 不算提交
    ok = session.step("search_products", {"q": "mouse 🙂"})           # 成对的代理（正常的表情符号）不受影响
    assert ok.valid


# ---------------------------------------------------------------- 8. 搜索服务过载时不悄悄丢请求

def test_the_search_server_never_discards_overflow_requests_silently():
    source = open(os.path.join(ROOT, "search_service", "FastSearchServer.java"), encoding="utf-8").read()
    body = source.split("static void run(")[1].split("static void loadMetadata")[0]
    code = "\n".join(line for line in body.splitlines() if not line.strip().startswith("//"))
    assert "DiscardPolicy" not in code and "nShedInline" in code      # 队列满了由接收线程当场回答，而不是丢掉
    assert 'o.put("index_id", indexId)' in source


# ---------------------------------------------------------------- 9. 上下文溢出的判定、输出目录

def test_a_generic_string_length_error_is_only_a_context_overflow_when_it_is_about_the_input():
    def body(code, param, message="string too long"):
        return json.dumps({"error": {"code": code, "param": param, "message": message}})

    assert not _is_context_overflow(400, body("string_above_max_length", "request_id"))    # 早先被算成上下文溢出
    assert not _is_context_overflow(400, body("string_above_max_length", None))
    assert _is_context_overflow(400, body("string_above_max_length", "prompt"))
    assert _is_context_overflow(400, body("string_above_max_length", "messages[3].content"))
    assert _is_context_overflow(400, body("context_length_exceeded", None))
    assert _is_context_overflow(400, json.dumps({"object": "error", "code": 400, "param": None,
                                                 "message": "This model's maximum context length is 8192 tokens."}))
    assert not _is_context_overflow(500, body("context_length_exceeded", None))


def test_two_rl_launchers_cannot_both_claim_the_same_output_directory(launcher):
    tmp_path, env, _ = launcher
    results = []

    def run():
        results.append(_run_launcher(tmp_path, env, GROUP="A", OUT="runs/shared"))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    codes = sorted(r.returncode for r in results)
    assert codes[0] == 0 and codes[1] != 0, [r.stdout[-300:] for r in results]
    script = open(os.path.join(ROOT, "rl", "run_rl.sh"), encoding="utf-8").read()
    assert '\nmkdir "$OUT" 2>/dev/null ||' in script and 'mkdir -p "$OUT"' not in script


# ---------------------------------------------------------------- 服务器上第一次加载模型时发现的

def test_hub_kernels_are_switched_off_before_transformers_is_imported():
    """transformers 5.x 默认从 Hugging Face Hub 取加速内核，离线时模型加载直接失败（2026-12-07 在服务器上遇到）。"""
    code = "import os; os.environ.pop('USE_HUB_KERNELS', None); import shopsearch; print(os.environ['USE_HUB_KERNELS'])"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == "NO", out.stderr
    keep = subprocess.run([sys.executable, "-c", "import os, shopsearch; print(os.environ['USE_HUB_KERNELS'])"], cwd=ROOT,
                          env=dict(os.environ, USE_HUB_KERNELS="YES"), capture_output=True, text=True)
    assert keep.stdout.strip() == "YES"                               # 明确设置过的不动
    assert 'export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"' in open(os.path.join(ROOT, "rl", "run_rl.sh"), encoding="utf-8").read()


def test_limit_takes_every_task_type_in_proportion_not_just_the_first_rows():
    """题目文件按题型排：取前 N 行只会取到最前面的一两种题型（服务器上 RL 的 dev 小集合 64 道里 51 道是无解题）。"""
    from shopsearch.pipeline import stratified_head
    items = [("no_solution", i) for i in range(51)] + [("product", i) for i in range(168)] + [("refuse", i) for i in range(32)] \
        + [("shop", i) for i in range(133)] + [("simple", i) for i in range(82)] + [("voucher", i) for i in range(165)]
    picked = stratified_head(items, 64, lambda x: x[0])
    counts = {k: sum(1 for x in picked if x[0] == k) for k in ("no_solution", "product", "refuse", "shop", "simple", "voucher")}
    assert len(picked) == 64 and counts == {"no_solution": 5, "product": 17, "refuse": 3, "shop": 14, "simple": 8, "voucher": 17}
    assert picked == sorted(picked, key=items.index)                  # 保持原来的顺序
    assert all(x[1] < counts[x[0]] for x in picked)                   # 每种题型内取靠前的
    assert stratified_head(items, 64, lambda x: x[0]) == picked       # 不随机
    assert stratified_head(items, 0, lambda x: x[0]) == items and stratified_head(items, 10**6, lambda x: x[0]) == items
    assert len(stratified_head(items, 3, lambda x: x[0])) == 3
