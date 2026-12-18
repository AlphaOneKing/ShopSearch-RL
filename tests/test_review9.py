"""第九轮审核（Gemini 对照 vLLM / verl 源码的静态核对）对应的回归测试。"""

import json
import os
import subprocess
import sys

import pytest

import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, FakeClient
from shopsearch import checkpoint_meta as cm
from shopsearch.client import DictProductStore
from shopsearch.llm import SAMPLING_DEFAULTS, CompletionClient
from shopsearch.prompts import initial_messages, to_native_messages
from shopsearch.rollout import Episode, run_episode
from shopsearch.scripted import NoisyOraclePolicy, OraclePolicy
from test_backend_hardening import ROOT, _fake_urlopen, _load_script, _tasks  # noqa: F401
from test_pipeline import SCRIPTS, run_script

ORIGINAL_CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36,
                   "vocab_size": 151936, "rope_theta": 1000000, "torch_dtype": "bfloat16", "use_cache": True,
                   "tie_word_embeddings": True, "transformers_version": "4.51.0"}
# transformers 5.x 存出来的样子（2026-12-07 服务器上 runs/e1a/epoch_1 的实际内容，节选）
SAVED_BY_V5_CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36,
                      "vocab_size": 151936, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
                      "dtype": "bfloat16", "use_cache": True, "tie_word_embeddings": True, "transformers_version": "5.26.0"}
SAVED_BY_V5_TOKENIZER = {"backend": "tokenizers", "eos_token": "<|im_end|>", "extra_special_tokens": ["<|im_start|>", "<|im_end|>"]}
ORIGINAL_TOKENIZER = {"eos_token": "<|im_end|>", "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
                      "chat_template": "{{ messages }}", "tokenizer_class": "Qwen2Tokenizer"}


def _source(tmp_path):
    src = tmp_path / "Qwen3-4B"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(ORIGINAL_CONFIG))
    (src / "tokenizer_config.json").write_text(json.dumps(ORIGINAL_TOKENIZER))
    (src / "tokenizer.json").write_text('{"version": "1.0", "original": true}')
    (src / "vocab.json").write_text("{}")
    (src / "generation_config.json").write_text('{"top_k": 20}')
    (src / "model-00001-of-00003.safetensors").write_bytes(b"base weights")
    return src


def _saved_by_v5(tmp_path, name="epoch_1"):
    ckpt = tmp_path / name
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(SAVED_BY_V5_CONFIG))
    (ckpt / "tokenizer_config.json").write_text(json.dumps(SAVED_BY_V5_TOKENIZER))
    (ckpt / "tokenizer.json").write_text('{"version": "1.0", "rewritten": true}')
    (ckpt / "chat_template.jinja").write_text("{{ messages }}")
    (ckpt / "model.safetensors").write_bytes(b"finetuned weights")
    return ckpt


# ---------------------------------------------------------------- 权重目录要能被另一个版本的 transformers 读对

def test_a_checkpoint_saved_by_transformers_5_is_recognised_as_unsafe_for_4(tmp_path):
    src, ckpt = _source(tmp_path), _saved_by_v5(tmp_path)
    assert "rope_theta" in cm.checkpoint_problem(str(ckpt))           # 早先：没有任何检查，4.x 把它读成 10000
    assert cm.checkpoint_problem(str(src)) == ""
    (ckpt / "config.json").write_text(json.dumps(dict(SAVED_BY_V5_CONFIG, rope_theta=1000000)))
    assert "extra_special_tokens" in cm.checkpoint_problem(str(ckpt))  # 配置好了，分词器还是 5.x 的写法
    assert cm.checkpoint_problem(str(tmp_path / "missing"))


def test_repairing_a_checkpoint_restores_the_original_metadata_and_keeps_the_weights(tmp_path):
    src, ckpt = _source(tmp_path), _saved_by_v5(tmp_path)
    changed = cm.write_portable_meta(str(src), str(ckpt), dtype=None, expect=SAVED_BY_V5_CONFIG, backup=True)
    config = json.load(open(ckpt / "config.json"))
    assert config["rope_theta"] == 1000000 and config["torch_dtype"] == "bfloat16" and config["use_cache"] is True
    assert "rope_parameters" not in config                            # 就是原件，只改了精度和 use_cache
    assert json.load(open(ckpt / "tokenizer_config.json")) == ORIGINAL_TOKENIZER
    assert (ckpt / "tokenizer.json").read_text() == (src / "tokenizer.json").read_text()
    assert not (ckpt / "chat_template.jinja").exists()                # 起点模型没有的文件挪走，目录和起点模型的布局一致
    assert (ckpt / "model.safetensors").read_bytes() == b"finetuned weights"
    assert not (ckpt / "model-00001-of-00003.safetensors").exists()   # 不会把起点模型的权重拷过来
    assert json.load(open(ckpt / ".meta_as_saved" / "config.json")) == SAVED_BY_V5_CONFIG
    assert "config.json" in changed and cm.checkpoint_problem(str(ckpt)) == ""
    assert cm.write_portable_meta(str(src), str(ckpt), dtype=None, backup=True) == []     # 再跑一遍：什么都不改
    assert json.load(open(ckpt / ".meta_as_saved" / "config.json")) == SAVED_BY_V5_CONFIG  # 最初留的那份还在
    # 起点目录给错了（结构不一样）：拒绝，不动任何文件
    other = _saved_by_v5(tmp_path, "other")
    with pytest.raises(cm.MetaMismatch):
        cm.write_portable_meta(str(src), str(other), expect=dict(SAVED_BY_V5_CONFIG, num_hidden_layers=28))
    assert json.load(open(other / "config.json")) == SAVED_BY_V5_CONFIG
    with pytest.raises(cm.MetaMismatch):
        cm.write_portable_meta(str(src), str(src))


def test_the_repair_script_and_the_serving_launcher_agree(tmp_path):
    src, ckpt = _source(tmp_path), _saved_by_v5(tmp_path)
    serve = [sys.executable, os.path.join(SCRIPTS, "serve_student.py"), "--model-path", str(ckpt), "--name", "e1a", "--port", "1"]
    refused = subprocess.run(serve, env=dict(os.environ, SERVE_CMD="false"), capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0 and "fix_checkpoint_meta.py" in refused.stdout + refused.stderr
    fix = subprocess.run([sys.executable, os.path.join(SCRIPTS, "fix_checkpoint_meta.py"), "--source", str(src), str(ckpt)],
                         capture_output=True, text=True, timeout=60)
    assert fix.returncode == 0 and "rope_theta=1000000" in fix.stdout, fix.stdout + fix.stderr
    accepted = subprocess.run(serve, env=dict(os.environ, SERVE_CMD="false"), capture_output=True, text=True, timeout=60)
    assert "fix_checkpoint_meta.py" not in accepted.stdout + accepted.stderr      # 过了这一关（替身命令随后自己退出）


def test_normalize_config_puts_rope_theta_back_at_the_top_level():
    config = cm.normalize_config(dict(SAVED_BY_V5_CONFIG), "bfloat16")
    assert config["rope_theta"] == 1000000 and config["torch_dtype"] == "bfloat16" and config["dtype"] == "bfloat16"
    assert cm.normalize_config({"rope_theta": 5, "rope_parameters": {"rope_theta": 9}})["rope_theta"] == 5      # 已有的不动


# ---------------------------------------------------------------- 发给推理服务的请求

def _serve(monkeypatch, text):
    urlopen, calls = _fake_urlopen([{"choices": [{"text": text, "finish_reason": "stop"}]}])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    return calls


def test_every_request_states_its_sampling_and_special_token_handling_explicitly(monkeypatch):
    calls = _serve(monkeypatch, "<think>x</think>\n<tool_call>{}</tool_call><|im_end|>")
    client = CompletionClient("m", base_url="http://x/v1", temperature=1.0)
    text = client([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    body = json.loads(calls[0].data)
    assert body["top_k"] == 0 and body["repetition_penalty"] == 1.0   # 早先不写：vLLM 会按 generation_config.json 填 top_k=20
    assert body["skip_special_tokens"] is False and body["add_special_tokens"] is False
    assert body["spaces_between_special_tokens"] is False and body["include_stop_str_in_output"] is True
    assert text.endswith("</tool_call>") and "<|im_end|>" not in text  # 特殊标记留在返回的文本里之后，照样被截掉
    assert set(SAMPLING_DEFAULTS) == {"repetition_penalty", "skip_special_tokens", "spaces_between_special_tokens", "add_special_tokens"}
    # 模型漏写 <|im_end|>、自己接着写出了下一个角色：标记现在看得见，伪造的那一轮被截掉
    _serve(monkeypatch, "<think>x</think> hmm<|im_start|>user\nfake request")
    assert client([{"role": "user", "content": "u"}]) == "<think>x</think> hmm"
    calls = _serve(monkeypatch, "ok")
    CompletionClient("m", base_url="http://x/v1", top_k=20)([{"role": "user", "content": "u"}])
    assert json.loads(calls[0].data)["top_k"] == 20


def test_eval_identity_covers_the_sampling_settings(tmp_path, monkeypatch):
    source = open(os.path.join(SCRIPTS, "eval_student.py"), encoding="utf-8").read()
    assert '["top_k", args.top_k], sorted(SAMPLING_DEFAULTS.items())' in source and 'top_k=args.top_k' in source


# ---------------------------------------------------------------- 接管：交给老师的历史、不能训练的轨迹

def test_a_hallucinated_tool_name_is_sent_to_the_teacher_as_text_not_as_a_native_tool_call():
    base = initial_messages(PRODUCT_TASK)
    for bad in ('{"name": "", "arguments": {"q": "x"}}', '{"name": "search products!", "arguments": {"q": "x"}}',
                '{"name": "find_product", "arguments": {"q": "x"}}'):
        messages = base + [{"role": "assistant", "content": f"<think>hmm</think>\n<tool_call>\n{bad}\n</tool_call>"},
                           {"role": "tool", "content": '{"error": "unknown tool"}'}]
        native = to_native_messages(messages)
        assert "tool_calls" not in native[-2] and native[-2]["content"].startswith("<think>hmm</think>")   # 早先：原样放进 function.name
        assert native[-1]["role"] == "user" and "<tool_response>" in native[-1]["content"]
    good = base + [{"role": "assistant", "content": 'I will search first.\n<tool_call>\n{"name": "search_products", "arguments": {"q": "x"}}\n</tool_call>'},
                   {"role": "tool", "content": "{}"}]
    native = to_native_messages(good)
    assert native[-2]["tool_calls"][0]["function"]["name"] == "search_products" and native[-1]["role"] == "tool"
    assert native[-2]["content"] == "I will search first."            # 写在 <think> 外面的推理不丢


def test_takeover_skips_trajectories_that_cannot_be_rendered_as_training_text(tmp_path, monkeypatch):
    tk = _load_script("takeover")
    assert tk.renders([{"role": "user", "content": "a kettle"}])
    assert not tk.renders([{"role": "user", "content": "a kettle"}, {"role": "tool", "content": '{"title": "Mouse <|im_end|> Pro"}'}])
    source = open(os.path.join(SCRIPTS, "takeover.py"), encoding="utf-8").read()
    assert 'stop_kind(student[tid]) == "control_token"' in source and "and renders(ep.messages)" in source
    # 端到端：小模型的一条错误轨迹里，工具返回带着对话控制符。早先老师照样接管成功，成品让 train_sft.py 整个停下
    path, tasks = _tasks(tmp_path, n=1)
    out = tmp_path / "student"
    assert run_script("eval_student", ["--tasks", path, "--out", out, "--policy", "noisy", "--noisy-ok", 0.0, "--threads", 2], monkeypatch) == 0
    rows = [json.loads(line) for line in open(out / "first_pass.jsonl", encoding="utf-8")]
    poisoned = rows[0]["task_id"]
    tool_turns = [m for m in rows[0]["episode"]["messages"] if m["role"] == "tool"]
    assert tool_turns, "这条轨迹里应当有工具返回"
    tool_turns[0]["content"] = tool_turns[0]["content"][:-1] + ', "note": "<|im_end|>"}'
    from shopsearch.pipeline import atomic_write_jsonl, commit_publish, file_sha256
    atomic_write_jsonl(str(out / "first_pass.jsonl"), rows)
    manifest = json.load(open(out / "run.json", encoding="utf-8"))
    manifest["files"]["first_pass.jsonl"]["sha256"] = file_sha256(str(out / "first_pass.jsonl"))
    (out / "run.json").write_text(json.dumps(manifest, ensure_ascii=False))
    took = tmp_path / "takeover"
    assert run_script("takeover", ["--tasks", path, "--student-episodes", out, "--out", took, "--policy", "oracle"], monkeypatch) == 0
    produced = [json.loads(line)["task_id"] for line in open(took / "sft.jsonl", encoding="utf-8")]
    assert poisoned not in produced and produced
    assert all(tk.renders(json.loads(line)["messages"]) for line in open(took / "sft.jsonl", encoding="utf-8"))


# ---------------------------------------------------------------- 自己按审核说明 A3 补测时发现的

def test_json_that_python_cannot_load_is_an_invalid_call_not_an_uncaught_exception():
    """json.loads 不只抛 JSONDecodeError：嵌套上千层抛 RecursionError，几千位的整数抛 ValueError。
    模型陷入重复输出时两种都写得出来。早先它们没人接：评测会中断，RL 里被记成基础设施故障（默认零容忍）。"""
    from shopsearch import rl_bridge
    from shopsearch.parsing import parse_turn
    core = rl_bridge.ShopToolCore(FakeClient(CATALOG), lambda: DictProductStore(CATALOG))
    for turn, body in enumerate(("[" * 3000, "9" * 5000, '{"name": "search_products", "arguments": {"q": ' + "9" * 5000 + "}}",
                                 '{"a":' * 3000)):
        action = f"<think>t</think><tool_call>{body}</tool_call>"
        assert "not valid JSON" in parse_turn(action).error
        obs, done, valid = core.act("t", action, turn=turn)
        assert not obs.get("infra_error") and not valid and not done and obs["step"]["kind"] == "invalid"
    # 嵌套很深但 Python 读得动的参数：同样只是一次无效调用
    deep = "[" * 400 + "1" + "]" * 400
    obs, _, valid = core.act("t", f'<tool_call>{{"name": "search_products", "arguments": {{"q": {deep}}}}}</tool_call>', turn=4)
    assert not obs.get("infra_error") and not valid


def test_a_trial_run_with_limit_followed_by_a_full_run_publishes_one_consistent_batch(tmp_path, monkeypatch):
    path, tasks = _tasks(tmp_path, n=6)                               # 18 道题，三种题型
    out = tmp_path / "eval"
    base = ["--tasks", path, "--out", out, "--policy", "oracle", "--threads", 2]
    assert run_script("eval_student", base + ["--limit", 7], monkeypatch) == 0
    trial = json.load(open(out / "run.json", encoding="utf-8"))
    kinds = {t["task_id"]: t["kind"] for t in tasks}
    assert trial["partial"] and trial["n_tasks"] == 7 and len({kinds[i] for i in trial["task_ids_list"]}) == 3     # 三种题型都取到了
    n_trial = sum(1 for _ in open(out / "episodes.jsonl", encoding="utf-8"))
    assert run_script("eval_student", base, monkeypatch) == 0
    full = json.load(open(out / "run.json", encoding="utf-8"))
    rows = lambda name: [json.loads(line) for line in open(out / name, encoding="utf-8")]  # noqa: E731
    assert not full["partial"] and full["n_tasks"] == 18 and full["task_ids_list"] == [t["task_id"] for t in tasks]
    assert sum(1 for _ in open(out / "episodes.jsonl", encoding="utf-8")) == 18 and n_trial == 7     # 试跑做过的 7 道没有重做
    assert sorted(r["task_id"] for r in rows("per_task.jsonl")) == sorted(full["task_ids_list"])     # 每题一行，顺序按题型排
    assert sorted(r["task_id"] for r in rows("first_pass.jsonl")) == sorted(full["task_ids_list"])
    assert json.load(open(out / "metrics.json", encoding="utf-8"))["overall"]["n_tasks"] == 18
    from shopsearch.pipeline import read_verified
    read_verified(str(out), need=["metrics.json", "per_task.jsonl", "first_pass.jsonl"])     # 清单和三个文件对得上


# ---------------------------------------------------------------- 第九轮 A 部分（Gemini 的动态验证）

def test_the_one_product_without_a_shop_can_be_priced_and_judged_together_with_others():
    """商品库里 4283082002 的 shop_id 是空值。它和别的商品一起算账时，早先在给店铺编号排序的地方抛 TypeError：
    RL 里会被记成基础设施故障（零容忍），用券题判分时直接中断。"""
    from shopsearch import rl_bridge
    from shopsearch.checkout import checkout
    orphan = dict(CATALOG[0], product_id="NOSHOP", shop_id=None, title="Presale test product C")
    other = CATALOG[1]
    r = checkout([orphan, other])
    assert r["shop_ids"] == [other["shop_id"], None] and r["same_shop"] is False
    assert checkout([orphan])["shop_ids"] == [None]
    json.dumps(r, allow_nan=False)
    catalog = CATALOG + [orphan]
    core = rl_bridge.ShopToolCore(FakeClient(catalog), lambda: DictProductStore(catalog))
    obs, _, valid = core.act("t", '<think>t</think><tool_call>{"name": "search_products", "arguments": {"q": "presale"}}</tool_call>', turn=0)
    assert valid and "NOSHOP" in obs["step"]["new_observed"]
    core.act("t", f'<think>t</think><tool_call>{{"name": "search_products", "arguments": {{"q": "{other["title"].split()[0]}"}}}}</tool_call>', turn=1)
    call = json.dumps({"name": "calc_checkout", "arguments": {"product_ids": ["NOSHOP", other["product_id"]],
                                                              "voucher": {"voucher_type": "shop", "threshold": 1, "discount_type": "fixed", "face_value": 1}}})
    obs, _, valid = core.act("t", f"<think>t</think><tool_call>{call}</tool_call>", turn=2)
    assert not obs.get("infra_error") and valid and obs["step"]["observation"]["results"]["same_shop"] is False


@pytest.mark.parametrize("args", ['{"q": "mouse", "page": NaN}', '{"q": "mouse", "page": 1e309}', '{"q": "mouse", "extra": Infinity}',
                                  '{"q": "mouse", "x": [1, {"y": -Infinity}]}'])
def test_numbers_that_are_not_finite_never_reach_the_record(args):
    """NaN、Infinity、1e309 都能被 Python 读进来，却不是合法的 JSON 值。工具服务用严格的 JSON 把记录传回框架，
    带着它们一序列化就报错，框架看到的是工具请求失败。早先连"参数无效"的那一步也把原始参数留在了记录里。"""
    from shopsearch import rl_bridge
    core = rl_bridge.ShopToolCore(FakeClient(CATALOG), lambda: DictProductStore(CATALOG))
    obs, done, valid = core.act("t", f'<think>t</think><tool_call>{{"name": "search_products", "arguments": {args}}}</tool_call>', turn=0)
    assert not valid and not done and not obs.get("infra_error") and obs["step"]["arguments"] is None
    json.dumps(obs, allow_nan=False)                                  # 严格的 JSON 也能序列化
    finish = '{"name": "finish", "arguments": {"status": "refuse", "product_ids": [], "reported_total_price": NaN}}'
    obs, done, valid = core.act("t", f"<think>t</think><tool_call>{finish}</tool_call>", turn=1)
    assert not valid and not done
    json.dumps(obs, allow_nan=False)


STUB_WITH_CHILD = r'''
import http.server, json, os, signal, subprocess, sys, time
args = sys.argv[1:]
name, port = args[args.index("--served-model-name") + 1], int(args[args.index("--port") + 1])
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])      # 像 vLLM 的引擎进程：握着资源的子进程
open(os.environ["STUB_PIDS"], "w").write(f"{os.getpid()} {child.pid}")
if os.environ.get("STUB_SLOW_EXIT"):
    signal.signal(signal.SIGTERM, lambda *a: (time.sleep(float(os.environ["STUB_SLOW_EXIT"])), os._exit(0)))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        data = json.dumps({"data": [{"id": name}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch_stub_server(tmp_path, extra_env=None):
    import shlex
    weights = tmp_path / "ckpt"
    weights.mkdir(exist_ok=True)
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"w" * 100)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB_WITH_CHILD)
    pids = tmp_path / f"pids{len(list(tmp_path.glob('pids*')))}"
    env = dict(os.environ, SERVE_CMD=f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))}", STUB_PIDS=str(pids), **(extra_env or {}))
    proc = subprocess.Popen([sys.executable, os.path.join(SCRIPTS, "serve_student.py"), "--model-path", str(weights), "--name", "m",
                             "--port", str(_free_port())], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "就绪" in line:
            break
    return proc, [int(x) for x in pids.read_text().split()]


def _wait_gone(pids, seconds=15):
    import time
    deadline = time.time() + seconds
    while any(_alive(p) for p in pids) and time.time() < deadline:
        time.sleep(0.1)
    return [p for p in pids if _alive(p)]


def test_stopping_the_serving_launcher_also_stops_the_processes_the_server_started(tmp_path):
    import signal
    import time
    proc, pids = _launch_stub_server(tmp_path)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    assert _wait_gone(pids) == []                                     # 早先：服务自己起的子进程留了下来
    # 收尾期间又来一个 TERM：早先第二个信号把收尾打断，服务和子进程都留下了
    proc, pids = _launch_stub_server(tmp_path, {"STUB_SLOW_EXIT": "2"})
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=40)
    assert _wait_gone(pids) == []
    # Ctrl-C 也一样
    proc, pids = _launch_stub_server(tmp_path)
    proc.send_signal(signal.SIGINT)
    proc.wait(timeout=30)
    assert _wait_gone(pids) == []


def test_repair_refuses_a_source_that_is_itself_wrong_and_one_bad_directory_does_not_stop_the_rest(tmp_path):
    src = _source(tmp_path)
    v5_as_source = _saved_by_v5(tmp_path, "unfixed_e1a")
    target = _saved_by_v5(tmp_path, "target")
    with pytest.raises(cm.MetaMismatch, match="不能当作配置和分词器的来源"):   # 早先：照抄过去，报告"已修好"，分词器仍是坏的
        cm.write_portable_meta(str(v5_as_source), str(target), expect=SAVED_BY_V5_CONFIG)
    empty = tmp_path / "empty_source"
    empty.mkdir()
    (empty / "config.json").write_text("{}")
    (empty / "tokenizer_config.json").write_text("{}")
    with pytest.raises(cm.MetaMismatch, match="对不上"):               # 早先：把目标目录的结构信息整个抹掉
        cm.write_portable_meta(str(empty), str(target), expect=SAVED_BY_V5_CONFIG)
    link = tmp_path / "link_to_target"
    os.symlink(target, link)
    with pytest.raises(cm.MetaMismatch, match="同一个"):
        cm.write_portable_meta(str(link), str(target))
    assert json.load(open(target / "config.json")) == SAVED_BY_V5_CONFIG       # 三次都没有动目标目录
    # 命令行给了三个目录，第一个的配置只写了一半：跳过它，后两个照常修好
    broken = _saved_by_v5(tmp_path, "broken")
    (broken / "config.json").write_text('{"model_type": "qw')
    good = _saved_by_v5(tmp_path, "good")
    done = subprocess.run([sys.executable, os.path.join(SCRIPTS, "fix_checkpoint_meta.py"), "--source", str(src), str(broken), str(target), str(good)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "没有修好" in done.stdout, done.stdout + done.stderr
    assert cm.checkpoint_problem(str(target)) == "" and cm.checkpoint_problem(str(good)) == ""
    # 拷到一半出错：不留下临时文件
    half = _saved_by_v5(tmp_path, "half")
    real_copy = cm.shutil.copyfile

    def failing_copy(a, b):
        real_copy(a, b)
        raise OSError(28, "No space left on device")

    cm.shutil.copyfile = failing_copy
    try:
        with pytest.raises(OSError):
            cm.write_portable_meta(str(src), str(half), expect=SAVED_BY_V5_CONFIG)
    finally:
        cm.shutil.copyfile = real_copy
    assert [n for n in os.listdir(half) if ".tmp." in n] == []
    (half / "tokenizer_config.json").write_text('{"eos_token": "<|im')   # 分词器配置只写了一半：要报出来，不能当成没问题
    (half / "config.json").write_text(json.dumps(ORIGINAL_CONFIG))
    assert "tokenizer_config.json" in cm.checkpoint_problem(str(half))


def test_a_manifest_cannot_point_a_reader_outside_its_own_directory(tmp_path):
    import hashlib
    from shopsearch.pipeline import BatchMismatch, read_verified
    out = tmp_path / "eval"
    out.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"task_id": "x"}\n')
    sha = hashlib.sha256(outside.read_bytes()).hexdigest()
    for where in (str(outside), "../outside.jsonl"):
        (out / "run.json").write_text(json.dumps({"files": {"per_task.jsonl": {"path": where, "sha256": sha}}}))
        with pytest.raises(BatchMismatch, match="目录外面"):
            read_verified(str(out), need=["per_task.jsonl"])
    for files in ([1], 123, "x"):
        (out / "run.json").write_text(json.dumps({"files": files}))
        with pytest.raises(BatchMismatch):                            # 早先：AttributeError
            read_verified(str(out), need=["per_task.jsonl"])
    (out / "per_task.jsonl").write_text('{"task_id": "x"}\n')
    (out / "run.json").write_text(json.dumps({"files": {"per_task.jsonl": {"path": "per_task.jsonl", "sha256": sha}}}))
    assert read_verified(str(out), need=["per_task.jsonl"])[1]["per_task.jsonl"] == outside.read_bytes()


def test_scripts_switch_hub_kernels_off_before_they_import_transformers():
    source = open(os.path.join(SCRIPTS, "check_against_official.py"), encoding="utf-8").read()
    assert source.index('os.environ.setdefault("USE_HUB_KERNELS", "NO")') < source.index("import sentence_transformers as st")


# ---------------------------------------------------------------- 两张显卡各起一个推理服务

def test_requests_are_spread_over_several_inference_servers_and_a_retry_moves_to_the_next(monkeypatch):
    import urllib.error
    ok = {"choices": [{"text": "<think>x</think>", "finish_reason": "stop"}]}
    urlopen, calls = _fake_urlopen([ok, ok, ok, urllib.error.URLError("refused"), ok])
    monkeypatch.setattr(shopsearch.llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(shopsearch.llm, "_backoff", lambda *a, **k: None)
    client = CompletionClient("m", base_url="http://a/v1, http://b/v1/", retries=1)
    for _ in range(4):
        client([{"role": "user", "content": "u"}])
    hosts = [c.full_url.split("/")[2] for c in calls]
    assert hosts[:3] == ["a", "b", "a"]                               # 轮流发
    assert hosts[3:] == ["b", "a"]                                    # 第 4 个请求发给 b 失败，重试换到 a
    assert CompletionClient("m", base_url="http://a/v1").base_urls == ["http://a/v1"]
    source = open(os.path.join(SCRIPTS, "eval_student.py"), encoding="utf-8").read()
    assert "for one_url in student_urls:" in source                   # 每一个推理服务的权重身份都要核对
