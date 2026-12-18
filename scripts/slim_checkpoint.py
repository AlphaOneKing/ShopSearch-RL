"""把一份 32 位的权重目录另存成 16 位（bfloat16），大小减半。源目录不动、不删。

    python3 scripts/slim_checkpoint.py runs/rl/groupA_seed1/checkpoints/global_step_150/actor/huggingface \\
        --out runs/rl/groupA_seed1/step150_bf16

为什么需要：RL 框架存的是 32 位权重，一份 17GB；数据盘 100GB，一次训练存三四份就满了。评测和推理本来就是按 16 位跑的
（SFT 存的权重也是 16 位），所以转成 16 位不改变评测时实际用的数值精度。

保证：
  - 先写到旁边的临时目录，全部写完、核对过、记下完成标记之后才改名成正式目录；--out 已经存在时不写、不覆盖。
  - 核对：张量的名字、形状、个数和源目录完全一致；每个浮点张量转换前后的相对误差不超过 16 位能表示的精度（约 0.4%）。
  - 配置和分词器文件原样拷贝，只把配置里的精度标成 bfloat16。源目录读得不对（rope_theta 的写法等）时拒绝，见 checkpoint_meta。
  - 不删源目录。确认新目录能评测之后，由人来删。
"""

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.checkpoint_meta import checkpoint_problem, normalize_config  # noqa: E402

CKPT_MARK = "COMPLETE"                       # 和 train_sft.py 的完成标记同一个格式
MAX_REL_ERR = 0.01                           # bfloat16 有 8 位有效数字，舍入的相对误差上限约 0.4%


def convert(src: str, tmp: str) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    shards = sorted(n for n in os.listdir(src) if n.endswith(".safetensors"))
    if not shards:
        raise SystemExit(f"{src} 里没有 .safetensors 权重文件")
    tensors, stats = {}, {"n_tensors": 0, "n_float": 0, "max_rel_err": 0.0, "src_bytes": 0}
    for name in shards:
        stats["src_bytes"] += os.path.getsize(os.path.join(src, name))
        with safe_open(os.path.join(src, name), framework="pt") as f:
            for key in f.keys():
                if key in tensors:
                    raise SystemExit(f"张量 {key} 在多个权重文件里重复出现")
                t = f.get_tensor(key)
                stats["n_tensors"] += 1
                if t.is_floating_point():
                    small = t.to(torch.bfloat16)
                    if not torch.isfinite(t).all() or not torch.isfinite(small).all():
                        raise SystemExit(f"张量 {key} 里有 NaN 或无穷大，不转换")
                    # 相对误差按每个张量里绝对值最大的元素来量：接近 0 的元素相对误差没有意义
                    scale = float(t.abs().max())
                    err = float((small.to(t.dtype) - t).abs().max()) / scale if scale > 0 else 0.0
                    if err > MAX_REL_ERR:
                        raise SystemExit(f"张量 {key} 转成 16 位后误差 {err:.4f} 超过上限 {MAX_REL_ERR}，不转换")
                    stats["max_rel_err"] = max(stats["max_rel_err"], err)
                    stats["n_float"] += 1
                    t = small
                tensors[key] = t
    # 源目录有分片清单（model.safetensors.index.json）时，清单里登记的每个分片、每个张量都必须读到了。
    # 少一个分片文件（没拷全、被误删）的话，上面的循环照样能跑完，转出来的就是一份缺权重、却带着完成标记的目录
    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map") or {}
        missing_files = sorted(set(weight_map.values()) - set(shards))
        missing_keys = sorted(set(weight_map) - set(tensors))
        if missing_files or missing_keys:
            raise SystemExit(f"源目录不完整：清单里登记的分片缺 {missing_files[:3]}，张量缺 {len(missing_keys)} 个（例如 {missing_keys[:3]}）。没有转换。")
        if weight_map and set(tensors) - set(weight_map):
            raise SystemExit(f"源目录里有清单没登记的张量（例如 {sorted(set(tensors) - set(weight_map))[:3]}），不是一份完整一致的权重。没有转换。")
    elif len(shards) > 1:
        raise SystemExit(f"{src} 里有 {len(shards)} 个权重分片，却没有 model.safetensors.index.json，无法确认分片是否齐全。没有转换。")
    save_file(tensors, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
    # 核对：重新打开写好的文件，名字、形状和内存里的一致
    with safe_open(os.path.join(tmp, "model.safetensors"), framework="pt") as f:
        written = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    if written != {k: tuple(v.shape) for k, v in tensors.items()}:
        raise SystemExit("写出的权重文件和源目录的张量对不上")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    if not os.path.isfile(os.path.join(src, "config.json")):
        sys.exit(f"{src} 里没有 config.json，不像是一份权重")
    problem = checkpoint_problem(src)
    if problem:
        sys.exit(f"{src} 不能直接转：{problem}")
    if os.path.lexists(out):
        sys.exit(f"{out} 已经存在，没有写。换一个 --out，或先把它移走。")
    if os.path.commonpath([src, out]) == src:
        sys.exit("--out 不能放在源目录里面")
    tmp = f"{out}.saving.{os.getpid()}.{int(time.time())}"
    os.makedirs(tmp)
    try:
        stats = convert(src, tmp)
        for name in sorted(os.listdir(src)):
            path = os.path.join(src, name)
            if os.path.isfile(path) and not name.endswith(".safetensors") and name not in ("model.safetensors.index.json", CKPT_MARK):
                shutil.copyfile(path, os.path.join(tmp, name))
        with open(os.path.join(tmp, "config.json"), encoding="utf-8") as f:
            config = normalize_config(json.load(f), "bfloat16")
        with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        size = os.path.getsize(os.path.join(tmp, "model.safetensors"))
        with open(os.path.join(tmp, CKPT_MARK), "w", encoding="utf-8") as f:
            json.dump({"dtype": "bfloat16", "files": {"model.safetensors": size}, "converted_from": src}, f)
            f.flush()
            os.fsync(f.fileno())
        if os.path.lexists(out):
            sys.exit(f"{out} 在转换期间出现了，没有覆盖它，这次转换的结果已丢弃。换一个 --out 重跑。")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"{stats['n_tensors']} 个张量（其中浮点 {stats['n_float']} 个），最大相对误差 {stats['max_rel_err']:.5f}；"
          f"{stats['src_bytes'] / 2**30:.1f}GB → {size / 2**30:.1f}GB")
    print(f"新目录：{out}。源目录没有动；确认新目录能评测之后再删源目录。")


if __name__ == "__main__":
    main()
