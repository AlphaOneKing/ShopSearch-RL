"""合并出来的 16 位权重，和训练存下的 32 位分片比数值。删分片之前由 scripts/merge_fsdp_ckpt.sh 调用。

    python3 scripts/checks/check_merged_vs_shards.py <…/global_step_N/actor> <合并结果目录>

做的事（全部通过打印 VALUES_OK 并以 0 退出，否则以 1 退出）：
  1. 把每张卡的分片（model_world_size_N_rank_R.pt）读进来，自己重新拼一遍：切分过的参数沿切分的那一维接起来，
     没切分（每张卡各存一整份）的参数要求各份相同。转成 bfloat16 之后，必须和合并结果里的同名张量逐个数值相同。
  2. 合并结果里没有 NaN / Inf，没有分片里不存在的张量（lm_head.weight 除外，它必须等于词向量）。
  3. 配置文件能被推理服务正确读取（shopsearch.checkpoint_meta.checkpoint_problem）。
拼接的办法和框架的合并工具相同，所以这里查的是"合并结果确实完整、正确地写到了盘上"；rank 的排布本身
是否正确，由一次 actor 不更新的试跑验证过（合并结果和起点模型逐个数值相同，见交接文档第 24 节）。
"""

import glob
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def local(t):
    return t._local_tensor if hasattr(t, "_local_tensor") else t


def rebuild(parts):
    """parts：同一个参数在各 rank 上的那一份。返回拼好的完整张量；拼不出来时返回 None。"""
    first = parts[0]
    placements = getattr(first, "placements", None)
    tensors = [local(p) for p in parts]
    if placements is not None:
        placement = placements[-1]
        if placement.is_replicate():
            return tensors[0] if all(torch.equal(tensors[0], t) for t in tensors[1:]) else None
        if placement.is_shard():
            return torch.cat(tensors, dim=placement.dim)
        return None
    return torch.cat(tensors, dim=0)


def main():
    actor, merged = sys.argv[1], sys.argv[2]
    world = json.load(open(os.path.join(actor, "fsdp_config.json")))["world_size"]
    shards = []
    for rank in range(world):
        path = os.path.join(actor, f"model_world_size_{world}_rank_{rank}.pt")
        shards.append(torch.load(path, map_location="cpu", weights_only=False))
    keys = set(shards[0])
    if any(set(s) != keys for s in shards[1:]):
        print("各 rank 的分片里参数名字不一样")
        sys.exit(1)

    seen, bad, nonfinite = set(), [], []
    tensors = {}
    for f in sorted(glob.glob(os.path.join(merged, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                if not torch.isfinite(t.float()).all():
                    nonfinite.append(k)
                if k in ("lm_head.weight", "model.embed_tokens.weight"):
                    tensors[k] = t
                if k not in keys:
                    continue
                seen.add(k)
                want = rebuild([s[k] for s in shards])
                if want is None or want.shape != t.shape or not torch.equal(want.to(torch.bfloat16), t):
                    bad.append(k)
    problems = []
    if keys - seen:
        problems.append(f"合并结果里缺 {len(keys - seen)} 个张量，例如 {sorted(keys - seen)[0]}")
    if bad:
        problems.append(f"{len(bad)} 个张量和分片重新拼出来的不一样，例如 {bad[0]}")
    if nonfinite:
        problems.append(f"{len(nonfinite)} 个张量里有 NaN 或 Inf，例如 {nonfinite[0]}")
    if "lm_head.weight" in tensors and "lm_head.weight" not in keys:
        if "model.embed_tokens.weight" not in tensors or not torch.equal(tensors["lm_head.weight"], tensors["model.embed_tokens.weight"]):
            problems.append("lm_head.weight 和词向量不相同")
    from shopsearch.checkpoint_meta import checkpoint_problem

    config_problem = checkpoint_problem(merged)
    if config_problem:
        problems.append(f"配置有问题：{config_problem}")
    if problems:
        print("数值核对不通过：" + "；".join(problems))
        sys.exit(1)
    print(f"数值核对通过：{len(seen)} 个张量和分片重新拼出来的逐个数值相同，没有 NaN / Inf")
    print("VALUES_OK")


if __name__ == "__main__":
    main()
