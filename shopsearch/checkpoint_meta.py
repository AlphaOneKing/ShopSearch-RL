"""权重目录里除权重之外的文件（模型配置、分词器、生成配置）：直接沿用起点模型目录里的原件。只用标准库。

为什么不让 transformers 重新生成它们：存权重的环境和读权重的环境用的是不同版本的 transformers
（SFT 训练是 5.x；vLLM 0.11.0 和 verl 所在的环境只能是 4.x），而 5.x 写出的文件 4.x 读不对：
  - config.json：5.x 把 rope_theta 挪进了 rope_parameters，顶层不再有 rope_theta。4.x 的 Qwen3 配置不认识
    rope_parameters，rope_theta 悄悄变成默认值 10000（Qwen3 实际是 1000000）。vLLM 读的也是顶层的 rope_theta。
    没有任何报错，模型照样能跑，只是位置编码全错了。
  - tokenizer_config.json：5.x 把 extra_special_tokens 写成列表，4.x 按字典读，加载时直接报错。
这两件事 2026-12-07 都在服务器上实测到了（第一条由 Gemini 审核发现）。
微调不改词表、不改模型结构，这些文件本来就不该变，所以最稳妥的做法是原样拷贝起点模型的，只改配置里的两项：
存盘精度（torch_dtype）和 use_cache。
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

# 起点模型目录里有哪个就拷哪个；目标目录里多出来的同类文件（别的版本写的）会被挪走
META_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
              "added_tokens.json", "chat_template.jinja", "generation_config.json")
# 决定模型结构的配置项：起点目录的配置必须和内存里的模型在这些项上一致，否则说明给错了起点目录
ARCH_KEYS = ("model_type", "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
             "intermediate_size", "head_dim", "tie_word_embeddings", "max_position_embeddings")
BACKUP_DIR = ".meta_as_saved"            # 以点开头：权重摘要（metrics.model_digest）和推理服务都不看它


class MetaMismatch(ValueError):
    pass


def checkpoint_problem(path: str) -> str:
    """这个权重目录在 transformers 4.x（vLLM、verl）下会不会读错。会的话返回一句说明，没问题返回空字符串。
    起推理服务、起 RL 训练之前都先查一遍：这类问题不报错，只会让模型悄悄变差。"""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError) as e:
        return f"读不了 config.json（{e}）"
    rope = config.get("rope_parameters")
    if "rope_theta" not in config and isinstance(rope, dict) and "rope_theta" in rope:
        return ("config.json 是 transformers 5.x 的写法（rope_theta 在 rope_parameters 里，顶层没有）："
                "transformers 4.x 和 vLLM 会把它读成默认值 10000，位置编码全错，而且不报错")
    if not isinstance(config, dict):
        return "config.json 的内容不是一个字典"
    try:
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            tok = json.load(f)
    except FileNotFoundError:
        tok = {}                             # 没有分词器文件不归这里管：这里只认已知会读错的写法
    except (OSError, ValueError) as e:
        return f"读不了 tokenizer_config.json（{e}）：文件不完整或被改坏了"
    if isinstance(tok, dict) and isinstance(tok.get("extra_special_tokens"), list):
        return "tokenizer_config.json 是 transformers 5.x 的写法（extra_special_tokens 是列表）：transformers 4.x 加载分词器时会直接报错"
    return ""


def normalize_config(config: dict, dtype: Optional[str] = None) -> dict:
    """让一份模型配置在 transformers 4.x 和 5.x 下读出来的含义相同。原地修改并返回。"""
    rope = config.get("rope_parameters")
    if "rope_theta" not in config and isinstance(rope, dict) and "rope_theta" in rope:
        config["rope_theta"] = rope["rope_theta"]        # 5.x 的写法：补回顶层，4.x 和 vLLM 读的是这里
    if dtype:
        config["torch_dtype"] = dtype
        if "dtype" in config:
            config["dtype"] = dtype
    config["use_cache"] = True                           # 训练时关掉了，推理要用
    return config


def portable_config(source_dir: str, dtype: Optional[str] = None, expect: Optional[dict] = None) -> dict:
    """起点模型目录里的 config.json 原件，只改存盘精度和 use_cache。expect 是内存里那个模型的配置，用来核对结构一致。"""
    try:
        with open(os.path.join(source_dir, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError) as e:
        raise MetaMismatch(f"读不了 {source_dir} 的 config.json（{e}）")
    if not isinstance(config, dict):
        raise MetaMismatch(f"{source_dir} 的 config.json 不是一个字典")
    if expect is not None:
        # 要保存的模型有的结构项，起点目录的配置里必须也有、而且相同。只比较"两边都有的"是不够的：
        # 起点目录的配置是个空字典时什么都比不出来，结果会把目标目录的结构信息整个抹掉
        missing = [k for k in ARCH_KEYS if k in expect and k not in config]
        differ = [k for k in ARCH_KEYS if k in config and k in expect and config[k] != expect[k]]
        if missing or differ:
            raise MetaMismatch(f"{source_dir} 的配置和要保存的模型对不上（缺少 {missing}，不同 {differ}）。它不是这个模型的起点目录。")
    return normalize_config(config, dtype)


def _write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):              # 中途出错：不留下写了一半的临时文件
            os.remove(tmp)


def _copy_file(src: str, dst: str) -> None:
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_portable_meta(source_dir: str, path: str, dtype: Optional[str] = None, expect: Optional[dict] = None,
                        backup: bool = False) -> list[str]:
    """把 path 这个权重目录里的配置、分词器、生成配置换成起点模型的原件。返回被换掉或挪走的文件名。

    backup=True 时，被换掉的文件先留一份在 path/.meta_as_saved/ 里（修已经存好的权重时用）。
    权重文件本身不动。
    """
    source_dir, path = os.path.abspath(source_dir), os.path.abspath(path)
    if os.path.realpath(source_dir) == os.path.realpath(path):     # 按真实路径比：经过符号链接指回自己也算
        raise MetaMismatch("起点目录和要修的目录是同一个")
    if not os.path.isfile(os.path.join(source_dir, "tokenizer_config.json")):
        raise MetaMismatch(f"{source_dir} 里没有 tokenizer_config.json，不能当作配置和分词器的来源")
    problem = checkpoint_problem(source_dir)
    if problem:
        # 起点目录自己就是有问题的写法（例如拿一份还没修过的权重当起点）：照抄过去等于没修，还会报告"已修好"
        raise MetaMismatch(f"{source_dir} 不能当作配置和分词器的来源：{problem}。先把它修好（用原始模型目录作 --source）。")
    config = portable_config(source_dir, dtype, expect)
    changed = []

    def keep_old(name: str) -> None:
        old = os.path.join(path, name)
        if backup and os.path.exists(old):
            os.makedirs(os.path.join(path, BACKUP_DIR), exist_ok=True)
            kept = os.path.join(path, BACKUP_DIR, name)
            if not os.path.exists(kept):                 # 重复运行时不覆盖最初留下的那一份
                shutil.copyfile(old, kept)

    old_config = None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            old_config = json.load(f)
    except (OSError, ValueError):
        pass
    if dtype is None and isinstance(old_config, dict):   # 没指定精度：沿用这份权重现在标的精度
        kept_dtype = old_config.get("torch_dtype") or old_config.get("dtype")
        if kept_dtype:
            config = normalize_config(config, kept_dtype)
    if old_config != config:
        keep_old("config.json")
        _write_json(os.path.join(path, "config.json"), config)
        changed.append("config.json")
    for name in META_FILES:
        src, dst = os.path.join(source_dir, name), os.path.join(path, name)
        if os.path.isfile(src):
            if not (os.path.isfile(dst) and open(src, "rb").read() == open(dst, "rb").read()):
                keep_old(name)
                _copy_file(src, dst)
                changed.append(name)
        elif os.path.exists(dst):                        # 起点模型没有这个文件：是存盘时那个版本额外写出来的，挪走
            keep_old(name)
            os.remove(dst)
            changed.append(name + "（挪走）")
    return changed
