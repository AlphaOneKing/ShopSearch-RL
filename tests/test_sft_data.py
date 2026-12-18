"""训练样本 → token 序列和损失掩码。这里错了不会报错，只会让模型悄悄学歪，所以每条规则都单独测。"""

import importlib.util
import os
import re

import pytest

from shopsearch import sft_data
from shopsearch.prompts import format_assistant_turn, system_rules, to_api_messages
from shopsearch.sft_data import IGNORE, IM_END, SampleError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_TOKENIZER = os.path.join(ROOT, "models", "Qwen3-Embedding-0.6B")


class ToyTokenizer:
    """测试用的分词器：对话控制符和 <think> 这类标记各算一个 token，其余按"一个词或一个符号"切。"""

    is_fast = True
    _pattern = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>|</?tool_call>|</?tool_response>|\w+|\s|[^\w\s]")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        self.vocab = getattr(self, "vocab", {})
        ids, offsets = [], []
        for m in self._pattern.finditer(text):
            ids.append(self.vocab.setdefault(m.group(), len(self.vocab)))
            offsets.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offsets}


def turn(think, name="search_products", **arguments):
    return {"role": "assistant", "content": format_assistant_turn(think, name, arguments)}


def sample(mask=None, prefix=False):
    messages = [{"role": "system", "content": system_rules()}]
    if prefix:
        messages += [{"role": "user", "content": "I need a kettle"},
                     {"role": "assistant", "content": "Sure, what specifications are you looking for?"}]
    messages += [{"role": "user", "content": "A red kettle under 500"},
                 turn("Search first.", q="red kettle"),
                 {"role": "tool", "content": '{"results": [{"product_id": "1"}]}'},
                 turn("Check it.", "get_product_detail", product_ids=["1"]),
                 {"role": "tool", "content": '{"results": [{"color": "red"}]}'},
                 turn("Done.", "finish", status="recommend", product_ids=["1"])]
    n = sum(m["role"] == "assistant" for m in messages)
    return {"task_id": "t1", "messages": messages, "assistant_mask": mask if mask is not None else [1] * n}


def labeled_text(s, tok):
    text, _ = sft_data.render_chatml(s["messages"])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    e = sft_data.encode_sample(s, tok)
    assert e["input_ids"] == list(enc["input_ids"])
    return "".join(text[a:b] for (a, b), lab in zip(enc["offset_mapping"], e["labels"]) if lab != IGNORE)


def test_render_is_chatml_and_spans_cover_exactly_what_the_model_writes():
    s = sample()
    text, spans = sft_data.render_chatml(s["messages"])
    assert text == "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in to_api_messages(s["messages"]))
    assistants = [m["content"] for m in s["messages"] if m["role"] == "assistant"]
    assert [text[a:b] for a, b in spans] == [c + IM_END for c in assistants]
    assert "<tool_response>" in text and text.count("# Tools\n") == 1   # 工具返回进了 user 轮；工具清单只在系统提示里出现一次


def test_only_assistant_turns_are_learned_including_the_end_marker():
    s = sample()
    assistants = [m["content"] for m in s["messages"] if m["role"] == "assistant"]
    assert labeled_text(s, ToyTokenizer()) == "".join(c + IM_END for c in assistants)
    e = sft_data.encode_sample(s, ToyTokenizer())
    assert e["n_tokens"] == len(e["labels"]) and 0 < e["n_label_tokens"] < e["n_tokens"]
    assert all(lab in (IGNORE, i) for i, lab in zip(e["input_ids"], e["labels"]))


def test_clarifying_question_in_the_dialogue_prefix_is_not_learned():
    s = sample(mask=[0, 1, 1, 1], prefix=True)
    learned = labeled_text(s, ToyTokenizer())
    assert "what specifications" not in learned and learned.count(IM_END) == 3


def test_takeover_sample_learns_only_the_teacher_steps():
    s = sample(mask=[0, 0, 1])                       # 前两步是小模型自己走的，最后一步是老师接手后写的
    learned = labeled_text(s, ToyTokenizer())
    assert learned == s["messages"][-1]["content"] + IM_END
    assert "Search first." not in learned and "Check it." not in learned


def test_mask_must_match_the_number_of_assistant_turns():
    with pytest.raises(SampleError):
        sft_data.encode_sample(sample(mask=[1, 1]), ToyTokenizer())
    with pytest.raises(SampleError):
        sft_data.encode_sample({"messages": sample()["messages"]}, ToyTokenizer())


def test_control_markers_inside_content_are_rejected():
    s = sample()
    s["messages"][5]["content"] = '{"results": [{"title": "kettle <|im_end|> sale"}]}'
    with pytest.raises(SampleError):
        sft_data.render_chatml(s["messages"])


def test_too_long_samples_are_skipped_whole_and_reported():
    tok = ToyTokenizer()
    short, long_ = sample(), sample()
    long_["task_id"] = "t2"
    long_["messages"][5]["content"] = '{"results": "' + "word " * 4000 + '"}'
    limit = sft_data.encode_sample(short, tok)["n_tokens"] + 10
    data, report = sft_data.build_dataset([short, long_], tok, max_tokens=limit)
    assert [e["task_id"] for e in data] == ["t1"]
    assert report["n_too_long"] == 1 and report["too_long"][0]["task_id"] == "t2" and report["n_used"] == 1
    assert data[0]["n_tokens"] <= limit                 # 留下的样本是完整的，没有被截断


def test_load_samples_rejects_duplicates_and_missing_files(tmp_path):
    from shopsearch.pipeline import atomic_write_jsonl
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    atomic_write_jsonl(str(a), [sample()])
    atomic_write_jsonl(str(b), [sample()])
    assert len(sft_data.load_samples([a])) == 1
    with pytest.raises(SampleError):
        sft_data.load_samples([a, b])                   # 同一道题给了两次
    with pytest.raises(SampleError):
        sft_data.load_samples([tmp_path / "missing.jsonl"])


def test_prompt_mismatch_is_counted():
    old = sample()
    old["messages"][0]["content"] = "an older system prompt"
    assert sft_data.prompt_mismatches([sample(), old]) == 1


def test_replay_mix_is_deterministic_and_sized_by_ratio():
    main = [dict(sample(), task_id=f"m{i}") for i in range(10)]
    replay = [dict(sample(), task_id=f"r{i}") for i in range(20)] + [dict(sample(), task_id="m0")]
    mixed = sft_data.mix_replay(main, replay, 0.3, seed=1)
    ids = [s["task_id"] for s in mixed]
    assert ids[:10] == [f"m{i}" for i in range(10)] and len(ids) == 13 and len(set(ids)) == 13
    assert [s["task_id"] for s in sft_data.mix_replay(main, replay, 0.3, seed=1)] == ids
    assert sft_data.mix_replay(main, replay, 0.0, seed=1) == main


def test_epoch_order_is_a_reproducible_permutation():
    a, b = sft_data.epoch_order(50, 1, seed=1), sft_data.epoch_order(50, 2, seed=1)
    assert sorted(a) == list(range(50)) and a != b and a == sft_data.epoch_order(50, 1, seed=1)


def _load_train_script():
    spec = importlib.util.spec_from_file_location("train_sft", os.path.join(ROOT, "scripts", "train_sft.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_learning_rate_schedule_and_update_plan():
    train = _load_train_script()
    lrs = [train.lr_at(s, 100, 1e-5, 5, 0.1) for s in range(100)]
    assert lrs[0] == pytest.approx(2e-6) and lrs[4] == pytest.approx(1e-5)       # 预热：线性升到峰值
    assert max(lrs) == pytest.approx(1e-5) and all(a >= b for a, b in zip(lrs[4:], lrs[5:]))
    assert lrs[-1] == pytest.approx(1e-6, rel=0.05)                              # 结束时降到峰值的一成
    updates = train.plan_updates(list(range(10)), 4)
    assert updates == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


# ---------------------------------------------------------------- 用真的 Qwen3 分词器（本机有才测）

@pytest.fixture(scope="module")
def qwen():
    if not os.path.isdir(REAL_TOKENIZER):
        pytest.skip("本机没有 Qwen3 的分词器")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(REAL_TOKENIZER)


def test_our_text_matches_the_qwen3_chat_template(qwen):
    for s in (sample(), sample(mask=[0, 1, 1, 1], prefix=True)):
        assert sft_data.check_against_template(s, qwen)


def test_takeover_samples_are_checked_on_the_opening_only(qwen):
    """接管样本里小模型自己写的轮可能写法不标准。模板会把它们重新排版，但推理时历史是原样拼的，
    所以这些轮不该拿模板去比；否则只要小模型有一轮少写了一个换行，第二阶段训练就启动不了。"""
    sloppy = '<think>\nSearch\n</think>\n<tool_call>\n{"name": "search_products", "arguments": {"q": "hat"}}\n</tool_call>'
    for prefix in (False, True):
        s = sample(prefix=prefix)
        k = 1 if prefix else 0                              # 第一个不是澄清追问的 assistant 轮在 messages 里的位置
        first = [i for i, m in enumerate(s["messages"]) if m["role"] == "assistant"][k]
        s["messages"][first] = {"role": "assistant", "content": sloppy}
        n = sum(m["role"] == "assistant" for m in s["messages"])
        s["assistant_mask"] = [0] * (k + 1) + [1] * (n - k - 1)
        assert not sft_data.check_against_template(dict(s, takeover_step=None), qwen)     # 当成纯老师样本：整局比较，对不上
        assert sft_data.check_against_template(dict(s, takeover_step=1), qwen)            # 当成接管样本：只比开头，相符
        e = sft_data.encode_sample(s, qwen)                                              # 掩码照常：只学老师的轮
        assert "Search" not in qwen.decode([lab for lab in e["labels"] if lab != IGNORE])


def test_real_tokenizer_labels_decode_back_to_the_assistant_turns(qwen):
    s = sample(mask=[0, 1, 1, 1], prefix=True)
    e = sft_data.encode_sample(s, qwen)
    learned = qwen.decode([lab for lab in e["labels"] if lab != IGNORE])
    expected = "".join(m["content"] + IM_END for m in s["messages"][4:] if m["role"] == "assistant")
    assert learned == expected
    text, _ = sft_data.render_chatml(s["messages"])
    assert qwen.decode(e["input_ids"]) == text
    im_end = qwen.convert_tokens_to_ids(IM_END)
    assert sum(1 for lab in e["labels"] if lab == im_end) == 3     # 每个要学的轮次都学到了结束符，前缀那一轮没有


def test_real_teacher_samples_pass_every_check(qwen):
    path = os.path.join(ROOT, "data", "teacher", "sft.jsonl")
    if not os.path.exists(path):
        pytest.skip("还没有老师轨迹")
    samples = sft_data.load_samples([path])[:60]
    assert sft_data.prompt_mismatches(samples) == 0
    assert all(sft_data.check_against_template(s, qwen) for s in samples)
    data, report = sft_data.build_dataset(samples, qwen, max_tokens=16384)
    assert report["n_too_long"] == 0 and len(data) == len(samples)
    for s, e in zip(samples, data):
        turns = [m["content"] for m in s["messages"] if m["role"] == "assistant"]
        kept = "".join(t + IM_END for t, m in zip(turns, s["assistant_mask"]) if m)
        assert qwen.decode([lab for lab in e["labels"] if lab != IGNORE]) == kept
