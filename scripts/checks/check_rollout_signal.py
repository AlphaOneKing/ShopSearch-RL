"""只读检查：训练采样的轨迹里有没有学习信号、同一批题第二次见到时有没有变好。"""
import collections
import glob
import hashlib
import json
import re
import subprocess

RUN = "runs/rl/groupA_seed1"
out = subprocess.run(f"sed 's/\\x1b\\[[0-9;]*m//g' {RUN}/train.out | grep -oE \"dtype[=:' ]+[a-zA-Z_.]*(float|bf)[a-z0-9]*\" | sort | uniq -c | sort -rn | head -8",
                     shell=True, capture_output=True, text=True).stdout
print("dtype mentions in train.out:\n" + out)

seen = collections.defaultdict(list)          # task -> [(step, [scores], [success])]
per_step = {}
outcomes = collections.defaultdict(collections.Counter)
files = sorted(glob.glob(f"{RUN}/rollouts/*.jsonl"), key=lambda p: int(re.findall(r"(\d+)\.jsonl", p)[0]))
for path in files:
    step = int(re.findall(r"(\d+)\.jsonl", path)[0])
    groups = collections.defaultdict(lambda: ([], [], []))
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            key = hashlib.md5(r["input"].encode()).hexdigest()
            g = groups[key]
            g[0].append(r["score"]); g[1].append(r["success"]); g[2].append(r["outcome"])
    n = sum(len(g[0]) for g in groups.values())
    sizes = collections.Counter(len(g[0]) for g in groups.values())
    signal = sum(1 for g in groups.values() if max(g[0]) - min(g[0]) > 1e-6)
    mixed = sum(1 for g in groups.values() if 0 < sum(g[1]) < len(g[1]))
    per_step[step] = (n, len(groups), dict(sizes), signal, mixed, sum(sum(g[1]) for g in groups.values()) / n)
    for key, g in groups.items():
        seen[key].append((step, g[0], g[1]))
        outcomes[len(seen[key])].update(g[2])

print("step  traj tasks sizes  groups_with_score_spread  groups_mixed_success  success")
for s in sorted(per_step):
    if s <= 3 or s % 10 == 0 or s == max(per_step):
        n, g, sz, sig, mix, suc = per_step[s]
        print(f"{s:>4} {n:>5} {g:>5} {sz}  {sig}/{g}  {mix}/{g}  {suc:.3f}")
tot_g = sum(v[1] for v in per_step.values())
print(f"all steps: groups with score spread {sum(v[3] for v in per_step.values()) / tot_g:.3f}, mixed success {sum(v[4] for v in per_step.values()) / tot_g:.3f}")
for lo in range(1, max(per_step) + 1, 10):
    blk = [per_step[s] for s in range(lo, lo + 10) if s in per_step]
    print(f"steps {lo}-{lo + len(blk) - 1}: success {sum(b[5] * b[0] for b in blk) / sum(b[0] for b in blk):.3f}")

print("distinct tasks:", len(seen), " visits:", collections.Counter(len(v) for v in seen.values()))
first_of_second = min(v[1][0] for v in seen.values() if len(v) > 1)
print("first step where a task repeats:", first_of_second)
pairs = [(sum(v[0][2]) / len(v[0][2]), sum(v[1][2]) / len(v[1][2]), sum(v[0][1]) / len(v[0][1]), sum(v[1][1]) / len(v[1][1]))
         for v in seen.values() if len(v) > 1]
m = len(pairs)


def stat(xs):
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    return mu, sd / len(xs) ** 0.5


print(f"paired tasks: {m}")
print(f"  success  1st visit {sum(p[0] for p in pairs) / m:.4f}  2nd visit {sum(p[1] for p in pairs) / m:.4f}")
d, se = stat([p[1] - p[0] for p in pairs]); print(f"  success diff {d:+.4f} se {se:.4f} z {d / se:.2f}")
print(f"  score    1st visit {sum(p[2] for p in pairs) / m:.4f}  2nd visit {sum(p[3] for p in pairs) / m:.4f}")
d, se = stat([p[3] - p[2] for p in pairs]); print(f"  score diff {d:+.4f} se {se:.4f} z {d / se:.2f}")
up = sum(1 for p in pairs if p[1] > p[0]); down = sum(1 for p in pairs if p[1] < p[0])
print(f"  tasks better {up}  worse {down}  same {m - up - down}")
only_first = [sum(v[0][2]) / len(v[0][2]) for v in seen.values()]
print(f"all tasks, 1st visit success: {sum(only_first) / len(only_first):.4f} (n={len(only_first)})")
for visit in sorted(outcomes):
    c = outcomes[visit]; t = sum(c.values())
    print(f"visit {visit} outcomes:", {k: round(v / t, 3) for k, v in c.most_common()})
