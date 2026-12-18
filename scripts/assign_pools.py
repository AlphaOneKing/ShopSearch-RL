"""分池：把质检通过的训练题分成互不重叠的几个池子，输出每个池子的题号清单。

    python3 assign_pools.py --tasks ../data/tasks/tasks.train.clean.jsonl --out-dir ../data/pools \
        --other ../data/tasks/tasks.dev.clean.jsonl ../data/tasks/tasks.test.clean.jsonl

池子（方案 v1.1 第 3.4 节）：
    teacher     2,400  老师做题，合格的轨迹进 SFT
    rl_direct   1,600  老师不做，直接留给 RL
    new         3,500  小模型试做，用来收集纠错轨迹
    reserve     其余   备用（单品题多造出来的部分等）
每个池子里各题型的占比都按方案的题型配比来（单品 30%、同店 20%、用券 25%、无解 8%、拒答 5%、简单 12%）。

可重复：同样的输入和种子，得到的清单完全相同。输出目录里已经有另一批输入分出来的清单时拒绝覆盖
（老师已经按旧清单开始做题的话，重新分池会打乱"每道题只进一个池子"），确认要重分时加 --force。

检查：各池题号互不重复；各题型的配额是否凑够；训练题与 --other 给的 dev / test 题之间没有共同的目标商品和店铺。

补充老师池：老师做完老师池后合格轨迹不够数时，从备用池再划一批给老师做，其它池子不动：
    python3 assign_pools.py --tasks ../data/tasks/tasks.train.clean.jsonl --out-dir ../data/pools --topup-teacher 130
默认只取非捷径的单品多约束题（--topup-kind / --topup-shortcut 可改）。划出的题记在 pools.json 的 teacher_topup 池里。

第二种用法：SFT 数据定下来之后，生成最终的 RL 候选池（备用池以外的各个池子里没有进入 SFT 的题）：
    python3 assign_pools.py --out-dir ../data/pools --finalize-rl ../data/teacher/sft.jsonl ../data/takeover/sft.jsonl
"""

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.pipeline import (BatchMismatch, fingerprint, load_pool_meta, pool_members,  # noqa: E402
                                 read_jsonl, task_fingerprint)
from shopsearch.taskgen import TASK_MIX  # noqa: E402

POOLS = ("teacher", "rl_direct", "new")


def write_ids(path, ids):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(i + "\n" for i in ids))
    os.replace(tmp, path)


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def targets(task):
    return set(task.get("target_product_ids") or []), set(task.get("target_shop_ids") or [])


def finalize_rl(out_dir, sft_paths, allow_empty=False):
    try:
        meta = load_pool_meta(os.path.join(out_dir, "teacher.ids.txt"))
        fps = meta["task_fps"]
        names = [n for n in meta["members"] if n != "reserve"]    # 三个基本池子，加上补充老师池（如果划过）
        candidates = []
        for pool in names:       # 成员以 pools.json 为准，并核对每个 .ids.txt 副本与它一致
            candidates += pool_members(os.path.join(out_dir, f"{pool}.ids.txt"))
    except BatchMismatch as e:
        sys.exit(str(e))
    in_pools = set(candidates)
    if len(in_pools) != len(candidates):
        sys.exit("池子之间有重复的题号，分池清单已损坏，请重新分池。")
    in_sft = set()
    for path in sft_paths:
        if not os.path.exists(path):
            sys.exit(f"找不到 SFT 文件 {path}。文件不存在时不能当成\"没有题进入 SFT\"来处理。")
        rows = read_jsonl(path)
        if not rows and not allow_empty:
            sys.exit(f"SFT 文件 {path} 是空的。确实没有样本时加 --allow-empty-sft。")
        for row in rows:
            tid = row.get("task_id")
            if tid not in in_pools:
                sys.exit(f"{path} 里的题 {tid} 不在这次分出的池子里（备用池的题不能进 SFT）：SFT 数据和分池清单不是同一批。")
            if "task_fp" not in row:
                sys.exit(f"{path} 里的样本没有题目指纹（旧格式），无法确认它和分池清单是同一批。用现在的脚本重新导出。")
            if row["task_fp"] != fps.get(tid):
                sys.exit(f"{path} 里的题 {tid} 内容和分池时不一样：SFT 数据和分池清单不是同一批。")
            in_sft.add(tid)
    keep = [i for i in candidates if i not in in_sft]
    assert len(set(keep)) == len(keep), "RL 候选池里出现了重复题号"
    write_ids(os.path.join(out_dir, "rl_candidates.ids.txt"), keep)
    print(f"{'、'.join(names)} 共 {len(candidates)} 道题，其中 {len(candidates) - len(keep)} 道已进入 SFT 数据，"
          f"RL 候选池 {len(keep)} 道 → {os.path.join(out_dir, 'rl_candidates.ids.txt')}")


TOPUP = "teacher_topup"


def topup_teacher(args):
    """从备用池划出一批题作为"补充老师池"，其它池子不动。

    用途：老师做完老师池后合格轨迹不够数时，再做一批。备用池的题不能直接进 SFT（生成 RL 候选池时会被拒绝），
    所以要先在 pools.json 里把它们划进一个新池子。--topup-teacher N 的意思是"补充老师池一共 N 道"：
    重跑同一条命令不会多划；N 变大时只在原有成员后面追加。
    """
    meta_path = os.path.join(args.out_dir, "pools.json")
    try:
        meta = load_pool_meta(os.path.join(args.out_dir, "reserve.ids.txt"))
        for name in meta["members"]:          # 每个副本都要和 pools.json 一致，否则说明上一次分池没跑完
            pool_members(os.path.join(args.out_dir, f"{name}.ids.txt"))
    except BatchMismatch as e:
        sys.exit(str(e))
    if not args.tasks or not os.path.exists(args.tasks):
        sys.exit("补充老师池需要 --tasks（分池时用的题目文件）")
    by_id = {t["task_id"]: t for t in read_jsonl(args.tasks)}
    changed = [i for i, fp in meta["task_fps"].items() if i not in by_id or task_fingerprint(by_id[i]) != fp]
    if changed or len(by_id) != len(meta["task_fps"]):
        sys.exit(f"题目文件和分池清单不是同一批（例如 {changed[:3]}），不能在这份清单上补充。")
    rule = {"kind": args.topup_kind, "shortcut": args.topup_shortcut}
    old_rule = (meta.get("topup") or {}).get("rule")
    if old_rule is not None and old_rule != rule:
        sys.exit(f"补充老师池已经按 {old_rule} 划过，这次的条件 {rule} 不一样。同一个池子只用一种条件。")
    members = meta["members"]
    existing = list(members.get(TOPUP, []))
    if args.topup_teacher < len(existing):
        sys.exit(f"补充老师池已经有 {len(existing)} 道，不能缩小到 {args.topup_teacher} 道（其中的题可能已经让老师做过）。")

    def eligible(tid):
        t = by_id[tid]
        if args.topup_kind != "any" and t.get("kind") != args.topup_kind:
            return False
        return args.topup_shortcut == "any" or bool(t.get("shortcut")) == (args.topup_shortcut == "yes")

    need = args.topup_teacher - len(existing)
    pick = [i for i in members["reserve"] if eligible(i)][:need]      # 按备用池里的顺序取，顺序是分池时按种子打乱的
    if len(pick) < need:
        sys.exit(f"备用池里符合条件的题只有 {len(pick)} 道，不够再划 {need} 道。")
    picked = set(pick)
    members[TOPUP] = existing + pick
    members["reserve"] = [i for i in members["reserve"] if i not in picked]
    meta["topup"] = {"rule": rule, "size": len(members[TOPUP])}
    with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(meta_path + ".tmp", meta_path)
    stale = os.path.join(args.out_dir, "rl_candidates.ids.txt")
    if os.path.exists(stale) and pick:
        os.remove(stale)          # 候选池的范围变了，旧清单不再有效
    for name in (TOPUP, "reserve"):
        write_ids(os.path.join(args.out_dir, f"{name}.ids.txt"), members[name])
    print(f"补充老师池：本次从备用池划入 {len(pick)} 道（题型 {args.topup_kind}，捷径题 {args.topup_shortcut}），"
          f"现在共 {len(members[TOPUP])} 道；备用池还剩 {len(members['reserve'])} 道。")
    print(f"清单已写入 {os.path.join(args.out_dir, TOPUP + '.ids.txt')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--other", nargs="*", default=[], help="dev / test 的题目文件，用来检查与训练题是否隔离")
    ap.add_argument("--teacher", type=int, default=2400)
    ap.add_argument("--rl-direct", type=int, default=1600)
    ap.add_argument("--new", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--allow-short", action="store_true", help="某类题不够时按比例缩小各池，而不是报错退出")
    ap.add_argument("--force", action="store_true", help="输出目录里已有另一批输入的分池结果时仍然覆盖")
    ap.add_argument("--finalize-rl", nargs="+", default=None, metavar="SFT_JSONL",
                    help="生成最终的 RL 候选池：三个池子里排除这些 SFT 文件中出现过的题")
    ap.add_argument("--allow-empty-sft", action="store_true", help="--finalize-rl 时允许 SFT 文件是空的")
    ap.add_argument("--topup-teacher", type=int, default=None, metavar="N",
                    help="不重新分池，只从备用池划出题目，让补充老师池（teacher_topup）一共有 N 道。需要 --tasks")
    ap.add_argument("--topup-kind", default="product", help="补充老师池只取这一种题型；any 表示不限")
    ap.add_argument("--topup-shortcut", choices=["no", "yes", "any"], default="no",
                    help="补充老师池是否取捷径题：no 只取非捷径题（默认），yes 只取捷径题，any 不限")
    args = ap.parse_args()

    if args.finalize_rl is not None:
        finalize_rl(args.out_dir, args.finalize_rl, args.allow_empty_sft)
        return
    if args.topup_teacher is not None:
        topup_teacher(args)
        return
    if not args.tasks:
        sys.exit("需要 --tasks")

    for path in [args.tasks] + list(args.other):
        if not os.path.exists(path):
            sys.exit(f"找不到题目文件 {path}")
    tasks = read_jsonl(args.tasks)
    by_id = {t["task_id"]: t for t in tasks}
    if not tasks or len(by_id) != len(tasks):
        sys.exit("题目文件是空的，或者有重复的 task_id")
    sizes = {"teacher": args.teacher, "rl_direct": args.rl_direct, "new": args.new}
    input_fp = fingerprint(sorted((tid, task_fingerprint(t)) for tid, t in by_id.items()), sizes, args.seed, TASK_MIX)

    meta_path = os.path.join(args.out_dir, "pools.json")
    if os.path.exists(meta_path) and not args.force:
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("input_fp") != input_fp:
            sys.exit(f"{args.out_dir} 里已有另一批输入（题目、池子大小或种子不同）分出来的清单。"
                     "重新分池会改变每道题所在的池子；确认要重分时加 --force。")
        if TOPUP in (old.get("members") or {}):
            sys.exit(f"{args.out_dir} 里已经划过补充老师池，重新分池会把它并回备用池。确认要重分时加 --force。")

    # 隔离检查：训练题和 dev / test 题不能有共同的目标商品或店铺
    train_products, train_shops = set(), set()
    for t in tasks:
        p, s = targets(t)
        train_products |= p
        train_shops |= s
    problems = []
    for path in args.other:
        other_products, other_shops = set(), set()
        for t in read_jsonl(path):
            p, s = targets(t)
            other_products |= p
            other_shops |= s
        shared_p, shared_s = train_products & other_products, train_shops & other_shops
        print(f"与 {os.path.basename(path)}：共同的目标商品 {len(shared_p)} 个，共同的店铺 {len(shared_s)} 家")
        if shared_p or shared_s:
            problems.append(path)
    if problems:
        sys.exit("训练题与 dev / test 题没有隔离开，停止分池。")

    by_kind = collections.defaultdict(list)
    for t in tasks:
        by_kind[t.get("kind")].append(t["task_id"])
    unknown = set(by_kind) - {k for k, _ in TASK_MIX}
    if unknown:
        sys.exit(f"题目里有配比表之外的题型：{sorted(map(str, unknown))}")

    pools = {name: [] for name in POOLS + ("reserve",)}
    table, short = [], []
    for kind, share in TASK_MIX:
        ids = sorted(by_kind.get(kind, []))
        random.Random(f"{args.seed}:{kind}").shuffle(ids)
        want = {name: round(sizes[name] * share) for name in POOLS}
        need = sum(want.values())
        scale = 1.0
        if len(ids) < need:
            short.append(f"{kind}: 需要 {need} 道，只有 {len(ids)} 道")
            scale = len(ids) / need
        start = 0
        row = {"kind": kind, "available": len(ids)}
        for name in POOLS:
            n = int(want[name] * scale)
            pools[name] += ids[start : start + n]
            row[name] = n
            start += n
        pools["reserve"] += ids[start:]
        row["reserve"] = len(ids) - start
        table.append(row)
    if short and not args.allow_short:
        print("题目不够：\n  " + "\n  ".join(short))
        sys.exit("没有输出任何清单。补造这几类题，或加 --allow-short 让各池按比例缩小。")

    # 互斥检查
    seen = collections.Counter(i for ids in pools.values() for i in ids)
    dup = [i for i, c in seen.items() if c > 1]
    assert not dup, f"同一道题进了多个池子：{dup[:3]}"
    assert set(seen) == set(by_id), "有题目没有被分到任何池子"

    # pools.json 是唯一的依据：各池成员和每道题的指纹都在这一个文件里，一次性整体替换。
    # 各池的 .ids.txt 是给人看的副本，写在它后面；中途被打断的话副本会和 pools.json 对不上，下游会报错并要求重跑。
    os.makedirs(args.out_dir, exist_ok=True)
    with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"input_fp": input_fp, "tasks": os.path.abspath(args.tasks), "seed": args.seed, "sizes": sizes,
                   "mix": dict(TASK_MIX), "table": table, "short": short, "members": pools,
                   # 每道题分池时的内容指纹。下游（老师采样、生成 RL 候选池）靠它确认拿到的题目和这份清单是同一批
                   "task_fps": {tid: task_fingerprint(t) for tid, t in by_id.items()}},
                  f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(meta_path + ".tmp", meta_path)
    stale = os.path.join(args.out_dir, "rl_candidates.ids.txt")
    if os.path.exists(stale):
        os.remove(stale)          # 重新分池之后，按旧清单生成的 RL 候选池不再有效
    old_topup = os.path.join(args.out_dir, f"{TOPUP}.ids.txt")
    if os.path.exists(old_topup):
        os.remove(old_topup)      # 加了 --force 重新分池：补充老师池已并回各池，旧清单作废
    for name, ids in pools.items():
        write_ids(os.path.join(args.out_dir, f"{name}.ids.txt"), ids)

    print(f"\n{'题型':<12}{'可用':>7}{'老师池':>8}{'直接RL':>8}{'新题池':>8}{'备用':>7}")
    for row in table:
        print(f"{row['kind']:<12}{row['available']:>8}{row['teacher']:>10}{row['rl_direct']:>9}{row['new']:>10}{row['reserve']:>8}")
    print(f"{'合计':<12}{len(tasks):>8}" + "".join(f"{len(pools[n]):>{w}}" for n, w in
                                               (("teacher", 10), ("rl_direct", 9), ("new", 10), ("reserve", 8))))
    if short:
        print("注意，以下题型不够，各池已按比例缩小：\n  " + "\n  ".join(short))
    print(f"清单已写入 {args.out_dir}/")


if __name__ == "__main__":
    main()
