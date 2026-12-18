"""把已经存好的权重目录里的配置和分词器文件，换成起点模型的原件（只改存盘精度和 use_cache）。权重文件不动。

    python3 scripts/fix_checkpoint_meta.py --source models/Qwen3-4B runs/e1a/epoch_1 runs/e1a/epoch_2 runs/e1a/epoch_3

什么时候要用：权重是 2026-12-07 之前的 train_sft.py 在 transformers 5.x 下存的。那样存出来的目录，在装着
transformers 4.x 的环境（vLLM 0.11.0、verl）里：分词器加载直接报错；模型配置里的 rope_theta 悄悄变成 10000
（应为 1000000），模型能跑，但位置编码是错的。原因和做法见 shopsearch/checkpoint_meta.py。
现在的 train_sft.py 存盘时已经直接这样做了，新存的权重不需要再修。

被换掉的文件会留一份在 <权重目录>/.meta_as_saved/ 里。可以重复运行；已经修好的目录不会再改。
修完之后权重目录的内容摘要会变：在这之前起的推理服务、做的评测都要重来（本来也用不了）。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.checkpoint_meta import MetaMismatch, checkpoint_problem, write_portable_meta  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="起点模型的目录（第一阶段是 models/Qwen3-4B）")
    ap.add_argument("checkpoints", nargs="+")
    args = ap.parse_args()
    bad = 0
    for path in args.checkpoints:
        if not os.path.isfile(os.path.join(path, "config.json")) or not any(n.endswith(".safetensors") for n in os.listdir(path)):
            print(f"{path}：不是一个存好的权重目录，跳过")
            bad += 1
            continue
        # 一个目录出错（配置读不了、起点目录不对、写盘失败）只跳过它自己，后面的目录照常修
        try:
            with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
                current = json.load(f)
            if not isinstance(current, dict):
                raise MetaMismatch("config.json 的内容不是一个字典")
            changed = write_portable_meta(args.source, path, dtype=None, expect=current, backup=True)
            with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
                fixed = json.load(f)
        except (MetaMismatch, OSError, ValueError) as e:
            print(f"{path}：没有修好：{e}")
            bad += 1
            continue
        still = checkpoint_problem(path)
        if still:
            print(f"{path}：改过了，但仍然有问题：{still}")
            bad += 1
            continue
        print(f"{path}：" + ("已是原件，没有改动" if not changed else "换掉了 " + "、".join(changed))
              + f"；rope_theta={fixed.get('rope_theta')}，精度 {fixed.get('torch_dtype')}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
