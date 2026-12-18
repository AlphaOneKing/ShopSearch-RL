"""只读检查：策略是不是真的在更新。不改任何文件。"""
import glob
import json
import math
import sys

sys.path.insert(0, "scripts")
import torch
from safetensors import safe_open

from rl_curve import parse

torch.set_num_threads(4)
RUN = "runs/rl/groupA_seed1"

# ---------- 1. 日志里的趋势 ----------
rows = parse(open(f"{RUN}/train.out", errors="replace"))
print("steps parsed:", len(rows), "last:", rows[-1]["step"])
keys = ["critic/score/mean", "actor/kl_loss", "actor/ppo_kl", "actor/pg_clipfrac", "actor/grad_norm",
        "actor/entropy", "actor/lr", "training/rollout_probs_diff_mean", "num_turns/mean", "response_length/mean"]
print("block      " + "  ".join(k.split("/")[-2][:6] + "/" + k.split("/")[-1][:14] for k in keys))
for lo in range(0, len(rows), 10):
    blk = rows[lo:lo + 10]
    vals = []
    for k in keys:
        xs = [r[k] for r in blk if isinstance(r.get(k), float) and math.isfinite(r[k])]
        vals.append(sum(xs) / len(xs) if xs else float("nan"))
    print(f"{blk[0]['step']:>3}-{blk[-1]['step']:<3}  " + "  ".join(f"{v:.3e}" for v in vals))
lrs = sorted({r.get("actor/lr") for r in rows})
print("distinct lr values:", lrs)
ep = {}
for r in rows:
    ep.setdefault(r.get("training/epoch"), []).append(r["critic/score/mean"])
for e, xs in sorted(ep.items()):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1)) ** 0.5
    print(f"epoch {e}: steps {len(xs)}  mean score {m:.4f}  sd across steps {sd:.4f}  se {sd / len(xs) ** 0.5:.4f}")

# ---------- 2. 轨迹文件长什么样 ----------
with open(f"{RUN}/rollouts/1.jsonl") as f:
    first = json.loads(f.readline())
print("rollout keys:", {k: (type(v).__name__, (v if not isinstance(v, (str, list, dict)) else str(v)[:80])) for k, v in first.items()})

# ---------- 3. 权重对比：第 50 步 vs 起点 ----------
A = safe_open("runs/e1a/epoch_3/model.safetensors", "pt")
shards = [safe_open(p, "pt") for p in sorted(glob.glob(f"{RUN}/checkpoints/global_step_50/actor/huggingface/model-*.safetensors"))]
where = {k: s for s in shards for k in s.keys()}
akeys = set(A.keys())
print("keys: init", len(akeys), "ckpt", len(where), "common", len(akeys & set(where)))
pick = [k for k in sorted(akeys & set(where))
        if any(f"layers.{i}." in k for i in (0, 7, 14, 21, 28, 35)) or "layers." not in k]
tot = dict(n=0, nz=0, flip=0, dd=0.0, w=0.0, qd=0.0, qq=0.0)
print(f"{'tensor':58s} {'dtype':>8s} {'rms|w|':>9s} {'rms d':>9s} {'max d':>9s} {'changed':>8s} {'bf16flip':>8s} {'proj':>6s} {'cos':>6s}")
for k in pick:
    w0 = A.get_tensor(k)
    w1 = where[k].get_tensor(k)
    d0, d1 = str(w0.dtype).replace("torch.", ""), str(w1.dtype).replace("torch.", "")
    w0f, w1f = w0.float(), w1.float()
    d = w1f - w0f
    dq = w1.to(torch.bfloat16).float() - w0f
    n = d.numel()
    dd = float((d.double() ** 2).sum())
    qd = float((dq.double() * d.double()).sum())
    qq = float((dq.double() ** 2).sum())
    ww = float((w0f.double() ** 2).sum())
    nz = int((d != 0).sum())
    fl = int((dq != 0).sum())
    for a, b in zip(("n", "nz", "flip", "dd", "w", "qd", "qq"), (n, nz, fl, dd, ww, qd, qq)):
        tot[a] += b
    short = k.replace("model.", "").replace(".weight", "")
    if any(s in k for s in ("layers.0.", "layers.21.", "layers.35.")) or "layers." not in k:
        print(f"{short:58s} {d0[:4] + '>' + d1[:5]:>8s} {(ww / n) ** .5:9.2e} {(dd / n) ** .5:9.2e} {float(d.abs().max()):9.2e} "
              f"{nz / n:8.3f} {fl / n:8.3f} {qd / dd if dd else float('nan'):6.2f} {qd / (dd * qq) ** .5 if dd and qq else float('nan'):6.2f}")
    del w0, w1, w0f, w1f, d, dq
print("TOTAL tensors", len(pick), "params", tot["n"])
print(f"  changed in fp32: {tot['nz'] / tot['n']:.4f}")
print(f"  rel L2 change  : {(tot['dd'] / tot['w']) ** .5:.3e}   rms delta {(tot['dd'] / tot['n']) ** .5:.3e}")
print(f"  flipped in bf16: {tot['flip'] / tot['n']:.4f}")
print(f"  bf16 projection onto true delta: {tot['qd'] / tot['dd']:.3f}   cosine {tot['qd'] / (tot['dd'] * tot['qq']) ** .5:.3f}")
