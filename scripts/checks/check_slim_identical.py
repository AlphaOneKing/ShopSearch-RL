"""核对：slim_checkpoint.py 转出的 16 位目录，和"32 位原件按 16 位加载"是否逐个数值完全相同。

    python3 scripts/checks/check_slim_identical.py <32 位原件目录> <16 位目录>

完全相同时打印 IDENTICAL 并以 0 退出；有任何不同（张量缺失、多出、数值不等、精度不是 bfloat16）以 1 退出。
删 32 位原件之前跑它：通过了，评测和推理用哪一份结果都一样（推理服务本来就把权重按 16 位加载）。
"""

import glob
import os
import sys

import torch
from safetensors import safe_open


def tensors(d):
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                yield k, h.get_tensor(k)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    if not os.path.isfile(os.path.join(dst, "COMPLETE")):
        print(f"{dst} 没有完成标记 COMPLETE")
        sys.exit(1)
    new = dict(tensors(dst))
    n = bad = 0
    seen = set()
    for k, t in tensors(src):
        n += 1
        seen.add(k)
        if k not in new or new[k].dtype != torch.bfloat16 or not torch.equal(t.to(torch.bfloat16), new[k]):
            bad += 1
    extra = len(set(new) - seen)
    print(f"原件 {n} 个张量，新目录 {len(new)} 个；不相同 {bad} 个，新目录多出 {extra} 个")
    if n == 0 or bad or extra:
        print("DIFFERENT")
        sys.exit(1)
    print("IDENTICAL")


if __name__ == "__main__":
    main()
