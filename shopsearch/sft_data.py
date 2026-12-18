"""把老师轨迹（sft.jsonl 里的一条样本）变成训练用的 token 序列和损失掩码。

一条样本是完整的一局对话。训练时整局对话作为一条序列输入模型，但只有"模型自己该写的部分"计入损失：
  - 系统提示、用户的话、工具返回：不计入（模型推理时是读到它们，不是写出它们）。
  - assistant 轮：由样本里的 assistant_mask 决定。带澄清对话的题，前缀里那句追问标 0；
    接管式纠错的样本，小模型自己走错的那几步标 0，只有老师接手之后的步骤标 1。
  - 计入损失的 assistant 轮，范围是"正文 + 结束符 <|im_end|>"。结束符必须学，否则模型不知道一轮写完该停。

文本的拼法：与 Qwen3 分词器自带的对话模板逐字相同（prompts.to_api_messages 已经保证内容一致，这里再套上
<|im_start|>角色 ... <|im_end|> 的外壳）。不直接调用分词器的模板，是因为要知道每个 assistant 轮在文本里的
起止位置；check_against_template() 用来核对两种拼法确实相同，训练脚本开跑前会核对。

太长的样本整条跳过并报告，不做截断：截掉开头模型就看不到系统提示，截掉结尾就少了最后的提交。
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, Optional

from .pipeline import read_jsonl
from .prompts import system_rules, to_api_messages
from .tools import TOOLS

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
IGNORE = -100                      # PyTorch 交叉熵里"这个位置不算损失"的标记
_RESERVED = (IM_START, IM_END, "<|endoftext|>")
# 结构标签：GCA 不修正这些 token（给它们加负的修正量会破坏输出格式）
STRUCTURAL_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", IM_END)


class SampleError(ValueError):
    """样本本身有问题（掩码和对话对不上、正文里混进了对话控制符等）。"""


def render_chatml(messages: list[dict], tools: Optional[list] = None) -> tuple[str, list[tuple[int, int]]]:
    """返回（整局对话的文本, 每个 assistant 轮在文本里的字符区间）。

    区间是左闭右开的 [start, end)，覆盖这一轮的正文和紧跟的 <|im_end|>，不含后面的换行。
    区间的顺序与 messages 里 assistant 消息的顺序相同，所以能和 assistant_mask 一一对应。
    """
    for m in messages:
        if any(mark in m["content"] for mark in _RESERVED):
            raise SampleError(f"{m['role']} 消息的正文里出现了对话控制符（例如 {IM_END}），会被分词器当成真的轮次边界")
    pieces, spans, pos = [], [], 0
    for m in to_api_messages(messages, tools):
        head = f"{IM_START}{m['role']}\n"
        body = m["content"] + IM_END
        if m["role"] == "assistant":
            spans.append((pos + len(head), pos + len(head) + len(body)))
        piece = head + body + "\n"
        pieces.append(piece)
        pos += len(piece)
    return "".join(pieces), spans


def check_against_template(sample: dict, tokenizer, tools: Optional[list] = None) -> bool:
    """我们拼出的文本，是否与分词器自带的对话模板渲染的结果相符。

    纯老师的样本：整局对话逐字比较。老师每一轮都是标准写法，模板重排之后应当原样不变。
    接管式纠错的样本（takeover_step 不是 None）：只比较开头（到模型写第一轮之前为止）。小模型自己写的那几轮
    留在对话里，写法可能不标准（比如 </think> 后面只有一个换行）；模板会把它们重新排版，而推理和 RL 时
    模型看到的历史是原样拼接的，不经过模板。所以这些轮以我们的原样拼法为准，不拿模板去比。
    """
    tools = TOOLS if tools is None else tools
    messages = sample["messages"]
    if sample.get("takeover_step") is None:
        ours, _ = render_chatml(messages, None if tools is TOOLS else tools)
        return ours == tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    # 开头 = 第一个"不是澄清追问"的 assistant 轮之前
    cut = next((i for i, m in enumerate(messages) if m["role"] == "assistant" and not _is_prefix_turn(messages, i)), len(messages))
    head = messages[:cut]
    ours, _ = render_chatml(head, None if tools is TOOLS else tools)
    theirs = tokenizer.apply_chat_template(head, tools=tools, tokenize=False, add_generation_prompt=True)
    return ours + f"{IM_START}assistant\n" == theirs


def _is_prefix_turn(messages: list[dict], i: int) -> bool:
    """第 i 条 assistant 消息是不是澄清对话里的追问（后面紧跟的是用户的话，而不是工具返回）。"""
    return i + 1 < len(messages) and messages[i + 1]["role"] == "user"


def token_turns(sample: dict, tokenizer, tools: Optional[list] = None) -> dict:
    """把一条样本分词，并标出每个 token 属于"模型写的第几轮"。SFT 的损失掩码和 RL 的逐 token 计算都从这里来。

    返回：
        input_ids      整局对话的 token
        turn_ids       与 input_ids 等长。属于第 k 个计入的 assistant 轮（从 0 数）的 token 标 k，其余标 -1。
                       "计入的轮"指 assistant_mask 为 1 的轮；一轮的范围是正文加结束符 <|im_end|>
        structural     与 input_ids 等长。这个 token 是不是结构标签（STRUCTURAL_TAGS），只对 turn_ids >= 0 的位置有意义
        turn_lengths   每个计入的轮有几个 token
    """
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("需要 fast 分词器（要用到每个 token 在原文里的位置）")
    text, spans = render_chatml(sample["messages"], tools)
    mask = sample.get("assistant_mask")
    if mask is None or len(mask) != len(spans):
        raise SampleError(f"assistant_mask 有 {None if mask is None else len(mask)} 项，对话里有 {len(spans)} 个 assistant 轮")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    turn_ids, structural = [-1] * len(ids), [False] * len(ids)
    keep = [span for span, m in zip(spans, mask) if m]
    lengths = [0] * len(keep)
    k = 0
    for i, (a, b) in enumerate(offsets):
        while k < len(keep) and keep[k][1] <= a:
            k += 1
        if k == len(keep):
            break
        start, end = keep[k]
        if a >= start and b <= end:
            turn_ids[i] = k
            structural[i] = text[a:b] in STRUCTURAL_TAGS
            lengths[k] += 1
        elif a < end and b > start:
            # 一个 token 横跨了"该学"和"不该学"的边界：没法只学半个 token。正常的样本不会出现
            # （assistant 轮以 <think> 开头、以 <|im_end|> 结尾，两者都是单独的 token）。
            raise SampleError(f"第 {i} 个 token {text[a:b]!r} 横跨了 assistant 轮的边界")
    if any(n == 0 for n in lengths):
        raise SampleError("有计入的 assistant 轮，却没有任何 token 落在里面")
    return {"input_ids": ids, "turn_ids": turn_ids, "structural": structural, "turn_lengths": lengths}


def encode_sample(sample: dict, tokenizer, tools: Optional[list] = None) -> dict:
    """一条样本 → {"input_ids", "labels", "n_tokens", "n_label_tokens"}。

    labels 与 input_ids 等长：计入损失的位置是 token 本身的编号，其余位置是 IGNORE。
    （"第 i 个位置预测第 i+1 个 token"的错位由训练脚本处理，这里不做。）
    """
    t = token_turns(sample, tokenizer, tools)
    ids = t["input_ids"]
    labels = [tok if turn >= 0 else IGNORE for tok, turn in zip(ids, t["turn_ids"])]
    return {"input_ids": ids, "labels": labels, "n_tokens": len(ids), "n_label_tokens": sum(t["turn_lengths"])}


def load_samples(paths: Iterable[str]) -> list[dict]:
    """读若干个 sft.jsonl，合在一起。同一道题出现两次时报错（多半是文件给重了）。"""
    samples, seen = [], {}
    for path in paths:
        rows = read_jsonl(str(path))
        if not rows:
            raise SampleError(f"{path} 不存在或是空的")
        for row in rows:
            if "messages" not in row or "assistant_mask" not in row:
                raise SampleError(f"{path} 里有样本缺少 messages 或 assistant_mask")
            tid = row.get("task_id")
            if tid is not None and tid in seen:
                raise SampleError(f"题目 {tid} 同时出现在 {seen[tid]} 和 {path}")
            seen[tid] = str(path)
            samples.append(row)
    return samples


def prompt_mismatches(samples: list[dict], max_tool_calls: int = 12) -> int:
    """有多少条样本的系统提示词和现在代码里的不一样。

    不一样说明这批轨迹是用旧提示词采的；拿它训练，模型学到的提示词就和之后推理、RL 时用的对不上。
    """
    current = system_rules(max_tool_calls)
    return sum(1 for s in samples if s["messages"][0]["role"] != "system" or s["messages"][0]["content"] != current)


def mix_replay(main: list[dict], replay: list[dict], ratio: float, seed: int) -> list[dict]:
    """第二阶段用：在主数据之外，再从第一阶段的样本里抽 ratio × len(main) 条一起训练，防止把第一阶段学到的忘掉。"""
    if not replay or ratio <= 0:
        return list(main)
    have = {s.get("task_id") for s in main}
    pool = sorted((s for s in replay if s.get("task_id") not in have), key=lambda s: str(s.get("task_id")))
    n = min(len(pool), round(ratio * len(main)))
    return list(main) + random.Random(f"replay:{seed}").sample(pool, n)


def build_dataset(samples: list[dict], tokenizer, max_tokens: int, tools: Optional[list] = None) -> tuple[list[dict], dict]:
    """把样本全部编码。返回（编码后的样本, 统计报告）。超过 max_tokens 的整条跳过，记在报告里。"""
    encoded, too_long, lengths = [], [], []
    for s in samples:
        e = encode_sample(s, tokenizer, tools)
        e["task_id"] = s.get("task_id")
        lengths.append(e["n_tokens"])
        if e["n_tokens"] > max_tokens:
            too_long.append({"task_id": e["task_id"], "n_tokens": e["n_tokens"]})
            continue
        if e["n_label_tokens"] == 0:
            continue                     # 没有任何要学的内容（不该出现；出现了也不该占一步训练）
        encoded.append(e)
    ordered = sorted(lengths)

    def pct(p):
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))] if ordered else 0

    report = {
        "n_samples": len(samples), "n_used": len(encoded), "n_too_long": len(too_long), "too_long": too_long[:20],
        "max_tokens": max_tokens,
        "tokens_total": sum(e["n_tokens"] for e in encoded),
        "label_tokens_total": sum(e["n_label_tokens"] for e in encoded),
        "length_median": pct(0.5), "length_p95": pct(0.95), "length_max": ordered[-1] if ordered else 0,
    }
    return encoded, report


def epoch_order(n: int, epoch: int, seed: int) -> list[int]:
    """第 epoch 轮里样本的顺序。只由种子和轮次决定，重跑时完全相同。"""
    order = list(range(n))
    random.Random(f"order:{seed}:{epoch}").shuffle(order)
    return order


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
