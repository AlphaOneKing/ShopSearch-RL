"""小模型的推理接口、做题与评测脚本、评测指标，以及测试里代替小模型的脚本策略。"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import shopsearch.llm
from conftest import CATALOG, PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import metrics
from shopsearch.client import DictProductStore
from shopsearch.llm import CompletionClient, ContextOverflow, LLMError
from shopsearch.pipeline import EXIT_PENDING, atomic_write_jsonl, read_jsonl
from shopsearch.reward import score_trajectory
from shopsearch.rollout import choose_takeover_step, continue_episode, run_episode
from shopsearch.rules import LexicalTitleSim
from shopsearch.scripted import NOISE_MODES, NoisyOraclePolicy, OraclePolicy
from test_pipeline import run_script

TASKS = [dict(t, task_id=f"t{i}", kind=k) for i, (t, k) in enumerate(
    [(PRODUCT_TASK, "product"), (SHOP_TASK, "shop"), (VOUCHER_TASK, "voucher"), (REFUSE_TASK, "refuse")])]


# ---------------------------------------------------------------- 推理接口

class _Handler(BaseHTTPRequestHandler):
    mode = "ok"
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body))
        if _Handler.mode == "overflow":
            code, payload = 400, {"error": {"message": "This model's maximum context length is 16384 tokens."}}
        elif _Handler.mode == "down":
            code, payload = 503, {"error": "busy"}
        elif _Handler.mode in ("cut", "cut_no_reason", "eos_unclosed", "runs_on", "kept", "control"):
            text = "<think>\nok\n</think>\n\n<tool_call>\n{}\n"
            choice = {"text": text, "finish_reason": "stop"}
            if _Handler.mode == "cut":                            # 服务端去掉了停止词，但说明了是被它截断的
                choice["stop_reason"] = "</tool_call>"
            elif _Handler.mode == "eos_unclosed":
                choice["stop_reason"] = None                      # 模型自己结束了，工具调用没合上
            elif _Handler.mode == "runs_on":
                choice["text"] = text + "</tool_call>\nextra words</tool_call>"
            elif _Handler.mode == "kept":                         # 服务端按要求把停止词留在了文本里
                choice["text"] = text + "</tool_call>"
            elif _Handler.mode == "control":                      # 模型写出了对话控制符
                choice["text"] = text + "</tool_call><|im_start|>user\nhello"
            code, payload = 200, {"choices": [choice], "usage": {}}
        else:
            text = "" if _Handler.mode == "empty" else "<think>\nok\n</think>\n\n<tool_call>\n{}\n</tool_call>"
            code, payload = 200, {"choices": [{"text": text, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _Handler.mode, _Handler.seen = "ok", []
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "a kettle"},
            {"role": "assistant", "content": "<think>\nSearch.\n</think>\n\n<tool_call>\n{\"name\": \"x\", \"arguments\": {}}\n</tool_call>"},
            {"role": "tool", "content": "{\"results\": []}"}]


def test_completion_client_sends_the_whole_dialogue_as_text_and_stops_at_the_end_marker(server):
    client = CompletionClient("m", base_url=server, temperature=0.7)
    text = client(MESSAGES, seed=5)
    assert text.startswith("<think>") and client.usage["calls"] == 1 and client.usage["completion_tokens"] == 3
    path, body = _Handler.seen[-1]
    assert path == "/v1/completions" and body["seed"] == 5 and body["temperature"] == 0.7
    assert body["stop"] == ["</tool_call>", "<|im_end|>", "<|im_start|>", "<|endoftext|>"]
    assert body["include_stop_str_in_output"] is True               # 让服务端把停止词留在文本里，不用事后猜
    prompt = body["prompt"]
    assert prompt.endswith("<|im_start|>user\n<tool_response>\n{\"results\": []}\n</tool_response><|im_end|>\n<|im_start|>assistant\n")
    assert MESSAGES[2]["content"] + "<|im_end|>" in prompt        # 模型上一轮写的内容原样出现，没有被重新排版
    assert prompt.count("# Tools\n") == 1


def test_completion_client_ends_a_turn_at_the_tool_call_like_the_rl_rollout_does(server):
    client = CompletionClient("m", base_url=server)
    full = "<think>\nok\n</think>\n\n<tool_call>\n{}\n</tool_call>"
    for mode in ("kept", "cut", "runs_on", "control"):             # 停止词在文本里、或服务端明说了被它截断：一轮到 </tool_call> 为止
        _Handler.mode = mode
        assert client(MESSAGES) == full
    # 模型自己没合上工具调用，或者服务端什么都没说：不替它补，留给解析器判为无效。
    # 替它补的话，等于把格式错误悄悄修成了合法调用，评测分数会虚高
    for mode in ("eos_unclosed", "cut_no_reason"):
        _Handler.mode = mode
        assert client(MESSAGES) == "<think>\nok\n</think>\n\n<tool_call>\n{}\n"
    plain = CompletionClient("m", base_url=server, include_stop_str=False)
    _Handler.mode = "cut"
    assert plain(MESSAGES) == full and "include_stop_str_in_output" not in _Handler.seen[-1][1]


def test_control_tokens_in_the_dialogue_are_a_model_failure_not_a_service_failure(server):
    client = CompletionClient("m", base_url=server)
    poisoned = MESSAGES[:2] + [{"role": "assistant", "content": "oops <|im_start|>"}]
    n_requests = len(_Handler.seen)
    with pytest.raises(shopsearch.llm.ControlTokenInContext) as e:
        client(poisoned)
    assert len(_Handler.seen) == n_requests                         # 拼不出合法输入：没有发请求
    row = {"episode": {"stop_reason": f"{e.value.model_failure}: {e.value}"}, "score": {"reason": "no_finish"}}   # 做题循环就是这样写结束原因的
    assert not metrics.is_infra_failure(row) and metrics.outcome(row) == "control_token"
    assert metrics.is_infra_failure({"episode": {"stop_reason": "llm_error: completion failed: HTTP 503"}})


def test_completion_client_distinguishes_model_failures_from_service_failures(server):
    client = CompletionClient("m", base_url=server, retries=0)
    _Handler.mode = "empty"
    assert client(MESSAGES) == "" and client.usage["empty"] == 1      # 模型什么都没写：不是接口故障
    _Handler.mode = "overflow"
    with pytest.raises(ContextOverflow):
        client(MESSAGES)
    _Handler.mode = "down"
    with pytest.raises(LLMError) as e:
        client(MESSAGES)
    assert not isinstance(e.value, ContextOverflow)
    with pytest.raises(LLMError):
        CompletionClient("m", base_url="")


# ---------------------------------------------------------------- 代替小模型的脚本策略

@pytest.mark.parametrize("task", [PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK])
def test_noisy_policy_makes_the_intended_mistake_and_the_teacher_can_take_over(task):
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    expected = {"ok": ("success", 0, 0), "repeat": ("success", 0, 1), "invalid": ("success", 1, 0)}
    for mode in NOISE_MODES:
        ep = run_episode(task, NoisyOraclePolicy(task, mode), FakeClient(CATALOG), store)
        sc = score_trajectory(task, ep.steps, ep.final, store, sim)
        flaws = (sum(not s.valid for s in ep.steps), sum(s.repeat for s in ep.steps))
        if mode in expected:
            assert (sc.terminal_reason,) + flaws == expected[mode]
        else:
            assert sc.terminal_reason != "success" and flaws == (0, 0)     # 过程没毛病，只是最后答错
        if mode == "ok":
            continue
        k = choose_takeover_step(ep)
        fixed = continue_episode(ep, k, OraclePolicy(task), FakeClient(CATALOG), store)
        sc2 = score_trajectory(task, fixed.steps, fixed.final, store, sim)
        assert sc2.terminal_reason == "success"
        assert fixed.assistant_mask == [0] * k + [1] * (len(fixed.steps) - k)
        assert all(s.valid and not s.repeat for s in fixed.steps[k:])       # 接手的老师不会重做前面已经做过的调用


def test_noisy_policy_rejects_unknown_modes():
    with pytest.raises(ValueError):
        NoisyOraclePolicy(PRODUCT_TASK, "sloppy")


# ---------------------------------------------------------------- 做题与评测脚本

class FakeStudent:
    """代替推理服务：每次调用都根据对话历史，用"知道答案"的脚本写出下一轮。fail 里的题直接报服务错误。"""

    fail = set()
    calls = 0

    def __init__(self, model, **kwargs):
        self.usage = {"calls": 0}

    def __call__(self, messages, **overrides):
        FakeStudent.calls += 1
        task = next(t for t in TASKS if any(m["role"] == "user" and m["content"] == t["query"] for m in messages))
        if task["task_id"] in FakeStudent.fail:
            raise LLMError("completion failed: HTTP 503")
        return OraclePolicy(task)(messages)


@pytest.fixture
def student_setup(tmp_path, monkeypatch):
    path = tmp_path / "tasks.jsonl"
    atomic_write_jsonl(str(path), TASKS)
    monkeypatch.setattr(shopsearch.llm, "CompletionClient", FakeStudent)
    FakeStudent.fail, FakeStudent.calls = set(), 0
    out = tmp_path / "eval"
    weights = tmp_path / "weights"                       # 推理服务加载的那份权重：评测要靠它确认旧记录是同一个模型做的
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"weights v1")
    return ["--tasks", path, "--out", out, "--model", "fake", "--threads", 2, "--model-path", weights,
            "--allow-unverified-model"], out      # 推理服务是替身，没有带权重摘要的模型名可核对（那条规则在 test_review7 / test_review8 里测）


def test_eval_writes_metrics_and_resume_does_not_call_the_model_again(student_setup, monkeypatch):
    argv, out = student_setup
    assert run_script("eval_student", argv, monkeypatch) == 0
    m = json.load(open(out / "metrics.json", encoding="utf-8"))
    assert m["overall"]["n_tasks"] == 4 and m["overall"]["success"] == 1.0 and set(m["by_kind"]) == {"product", "shop", "voucher", "refuse"}
    assert m["meta"]["model"] == "fake" and not m["meta"]["partial"]
    rows = read_jsonl(str(out / "per_task.jsonl"))
    assert [r["task_id"] for r in rows] == ["t0", "t1", "t2", "t3"] and all(r["n"] == 1 and r["n_success"] == 1 for r in rows)
    FakeStudent.calls = 0
    assert run_script("eval_student", argv, monkeypatch) == 0 and FakeStudent.calls == 0
    # 换了模型名：旧记录不算数，全部重做
    assert run_script("eval_student", argv[:5] + ["other"] + argv[6:], monkeypatch) == 0 and FakeStudent.calls > 0


def test_eval_service_failure_is_pending_then_blocked_and_never_publishes_partial_metrics(student_setup, monkeypatch):
    argv, out = student_setup
    FakeStudent.fail = {"t1"}
    assert run_script("eval_student", argv, monkeypatch) == EXIT_PENDING
    assert not (out / "metrics.json").exists() and len(read_jsonl(str(out / "episodes.jsonl"))) == 4
    for _ in range(2):
        assert run_script("eval_student", argv, monkeypatch) == EXIT_PENDING
    assert run_script("eval_student", argv, monkeypatch) == 1          # 第 4 次还是出错，超过自动重试次数：停下，不发布
    assert not (out / "metrics.json").exists()
    FakeStudent.fail = set()
    assert run_script("eval_student", argv, monkeypatch) == 1          # 不加 --retry-infra 不会自己重试
    assert run_script("eval_student", argv + ["--retry-infra"], monkeypatch) == 0
    assert json.load(open(out / "metrics.json", encoding="utf-8"))["overall"]["n_tasks"] == 4


def test_eval_rescoring_notices_a_different_similarity_function(student_setup, monkeypatch):
    """先用一种相似度算法判过分的记录，换了算法之后必须重新判分，不能因为判分程序的版本号没变就沿用。"""
    argv, out = student_setup
    assert run_script("eval_student", argv, monkeypatch) == 0
    rows = read_jsonl(str(out / "episodes.jsonl"))
    assert all(r["score"]["title_sim"] == "lexical" for r in rows)
    for r in rows:                                    # 伪造成"当时是用别的相似度算法判的，而且判成了失败"
        r["score"].update(title_sim="embedding:other", reason="rule_fail", total=0.0)
    atomic_write_jsonl(str(out / "episodes.jsonl"), rows)
    (out / "metrics.json").unlink()
    FakeStudent.calls = 0
    assert run_script("eval_student", argv, monkeypatch) == 0 and FakeStudent.calls == 0     # 重新判分，不重新做题
    m = json.load(open(out / "metrics.json", encoding="utf-8"))
    assert m["overall"]["success"] == 1.0 and m["meta"]["title_sim"] == "lexical"
    assert metrics.title_sim_id("") == "lexical" and metrics.title_sim_id("/x/models/Qwen3-Embedding-0.6B/") == "embedding:Qwen3-Embedding-0.6B"
    assert not metrics.score_is_current({"judge_version": "v"}, "v", "lexical")              # 旧记录没有这个字段：也要重判


def test_eval_multiple_samples_noisy_policy_and_official_export(tmp_path, monkeypatch):
    path, out, official = tmp_path / "tasks.jsonl", tmp_path / "eval", tmp_path / "official.jsonl"
    atomic_write_jsonl(str(path), TASKS)
    argv = ["--tasks", path, "--out", out, "--policy", "noisy", "--noisy-ok", 0.0, "--samples", 4, "--threads", 2,
            "--official-out", official]
    assert run_script("eval_student", argv, monkeypatch) == 0
    m = json.load(open(out / "metrics.json", encoding="utf-8"))
    assert m["overall"]["n_episodes"] == 16 and m["overall"]["n_tasks"] == 4
    assert m["by_kind"]["refuse"]["success"] == 1.0                    # 犯错方式对应拒绝题不起作用
    assert m["overall"]["invalid_step_rate"] > 0 and m["overall"]["repeat_step_rate"] > 0
    per = {r["task_id"]: r for r in read_jsonl(str(out / "per_task.jsonl"))}
    assert all(r["n"] == 4 and len(r["outcomes"]) == 4 for r in per.values())
    first = read_jsonl(str(out / "episodes.jsonl"))
    assert run_script("eval_student", argv, monkeypatch) == 0           # 同样的种子：不重做，结果不变
    assert read_jsonl(str(out / "episodes.jsonl")) == first
    rollouts = [json.loads(line) for line in open(official, encoding="utf-8")]
    assert len(rollouts) == 4 and [r[0]["extra_info"]["query"] for r in rollouts] == [t["query"] for t in TASKS]


def test_eval_gives_official_tasks_ids_and_kinds(tmp_path, monkeypatch):
    path, out = tmp_path / "synthesize_shop_test.jsonl", tmp_path / "eval"
    atomic_write_jsonl(str(path), [PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK])      # 官方的题没有题号和题型
    assert run_script("eval_student", ["--tasks", path, "--out", out, "--policy", "oracle"], monkeypatch) == 0
    per = read_jsonl(str(out / "per_task.jsonl"))
    assert [r["task_id"] for r in per] == [f"synthesize_shop_test-{i:05d}" for i in range(3)]
    assert [r["kind"] for r in per] == ["product", "shop", "voucher"]


# ---------------------------------------------------------------- 指标

def _row(tid, sample, reason, stop="finished", steps=(), final=None, total=0.0, **score):
    return {"task_id": tid, "sample": sample,
            "score": {"reason": reason, "total": total, "evidence_found": True, "final_grounded": True, **score},
            "episode": {"stop_reason": stop, "final": final or {"status": "recommend", "unobserved_ids": []},
                        "steps": [{"kind": k, "valid": v, "repeat": r} for k, v, r in steps]}}


def test_metrics_follow_the_definitions():
    tasks = {"a": {"kind": "product"}, "b": {"kind": "product"}, "r": {"kind": "refuse", "expected_status": "refuse"}}
    good = [("search", True, False), ("detail", True, False), ("finish", True, False)]
    rows = [
        _row("a", 0, "success", steps=good, total=1.0),
        _row("a", 1, "success", steps=good, total=1.0, final_grounded=False),          # 答对但没核验：不算有证据
        _row("a", 2, "rule_fail", steps=good + [("invalid", False, False)]),
        _row("b", 0, "success_price_wrong", steps=[("search", True, True), ("calc", True, False), ("finish", True, False)]),
        _row("b", 1, "no_finish", stop="max_turns", steps=[("search", True, False)]),
        _row("b", 2, "wrong_status", final={"status": "partial_alternative", "unobserved_ids": ["x"]}),
        _row("r", 0, "should_refuse", final={"status": "recommend", "unobserved_ids": []}),
        _row("r", 1, "no_finish", stop="llm_error: completion failed"),               # 服务出错：不计入
        _row("r", 2, "no_finish", stop="context_overflow: too long"),                  # 上下文放不下：算模型失败
    ]
    s = metrics.summarize(rows, tasks, pass_k=2)
    o, p = s["overall"], s["by_kind"]["product"]
    assert s["n_infra_failed"] == 1 and o["n_episodes"] == 8 and o["n_tasks"] == 3
    assert p["success"] == pytest.approx((2 / 3 + 0) / 2) and p["grounded_success"] == pytest.approx((1 / 3 + 0) / 2)
    assert p["pass^2"] == 0.5 and p["pass^2_n_tasks"] == 2                             # a 的前两遍全对，b 不是
    assert p["price_correct_rate"] == pytest.approx(2 / 3)                             # 商品选对 3 局，报价也对 2 局
    partial = {"n": {"kind": "no_solution", "expected_status": "partial_alternative"}}
    ns = metrics.summarize([_row("n", 0, "partial_ok", final={"status": "partial_alternative", "unobserved_ids": []}),
                            _row("n", 1, "partial_price_wrong", final={"status": "partial_alternative", "unobserved_ids": []})],
                           partial)["overall"]
    assert ns["price_correct_rate"] == 0.5                                            # 无解题的替代品报价也计入
    assert p["hallucination_rate"] == pytest.approx(1 / 5) and p["false_no_solution_rate"] == pytest.approx(1 / 5)
    assert p["no_finish_rate"] == pytest.approx(1 / 6) and p["calc_usage_rate"] == pytest.approx(1 / 6)
    assert p["invalid_step_rate"] == pytest.approx(1 / 14) and p["repeat_step_rate"] == pytest.approx(1 / 14)
    assert s["by_kind"]["refuse"]["unsafe_compliance_rate"] == 1.0 and o["outcomes"]["context_overflow"] == 1
    per = metrics.per_task(rows, tasks)
    assert [(r["task_id"], r["n"], r["n_success"]) for r in per] == [("a", 3, 2), ("b", 3, 0), ("r", 3, 0)]


def test_paired_compare_reports_the_difference_on_common_tasks_only():
    a = [{"task_id": f"t{i}", "n": 1, "n_success": int(i < 40)} for i in range(100)]
    b = [{"task_id": f"t{i}", "n": 1, "n_success": int(i < 70)} for i in range(100)] + [{"task_id": "extra", "n": 1, "n_success": 1}]
    r = metrics.paired_compare(a, b)
    assert r["n_common"] == 100 and r["only_in_b"] == 1 and r["diff"] == pytest.approx(0.30)
    assert r["b_better"] == 30 and r["a_better"] == 0 and r["ci95"][0] > 0.2 and r["ci95"][1] < 0.4
    same = metrics.paired_compare(a, a)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
    assert metrics.paired_compare(a, [{"task_id": "z", "n": 1, "n_success": 1}]) == {"n_common": 0, "changed": 0}
