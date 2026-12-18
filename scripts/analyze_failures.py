"""一次评测里做错的题，错在哪。只读，不调用大模型；要搜索服务在运行（用来取商品的完整记录）。

    python3 scripts/analyze_failures.py runs/e1a/eval_dev_epoch3 --tasks data/tasks/tasks.dev.clean.jsonl \\
        --embedding-model models/Qwen3-Embedding-0.6B [--compare runs/rl/groupA_seed1/eval_dev_step150]

读的是评测发布的 first_pass.jsonl（每题第一遍的完整轨迹，先核对清单）。输出三张表：
  1. 每种题型的结果分布：提交了的按判分给的原因（成功、条件不满足、状态判错……），没提交的按结束原因
     （超出调用预算、轮数用完、上下文放不下、输出里混进对话控制符），和 metrics.py 的分类一致。
  2. 单品类的题（单品、简单）里"提交了但条件不满足"的，逐条用判分规则检查提交的商品，统计没满足的是哪一类条件：
     标题、价格、服务、属性和规格。同时看目标商品有没有出现在搜索结果里、有没有被看过详情
     （没搜到是检索的问题；搜到了没选是判断的问题）。
  3. 给了 --compare 时：同样的统计再对另一次评测做一遍，并列出两次之间"由错变对"和"由对变错"的题数（按题型）。
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.metrics import is_infra_failure, is_success, outcome  # noqa: E402
from shopsearch.pipeline import BatchMismatch, jsonl_from_bytes, read_jsonl, read_verified, task_fingerprint  # noqa: E402
from shopsearch.rules import LexicalTitleSim, rule_score  # noqa: E402

PRODUCT_LIKE = ("product", "simple")


def kind_of(task: dict) -> str:
    return task.get("kind") or task.get("task_type") or "?"


def load_first_pass(path: str, tasks: dict) -> dict:
    """题号 → 第一遍的记录。题目内容和评测时不一样的（指纹对不上）不要。"""
    manifest, blobs = read_verified(path, need=["first_pass.jsonl"])
    rows = {}
    for row in jsonl_from_bytes(blobs["first_pass.jsonl"], os.path.join(path, "first_pass.jsonl")):
        tid = row.get("task_id")
        if tid in tasks and row.get("task_fp") == task_fingerprint(tasks[tid]) and not is_infra_failure(row):
            rows.setdefault(tid, row)
    return rows


def analyse(rows: dict, tasks: dict, store, sim) -> tuple[dict, collections.Counter, dict]:
    by_kind = collections.defaultdict(collections.Counter)
    missed = collections.Counter()
    found = {"n": 0, "target_seen": 0, "target_detailed": 0, "final_detailed": 0, "several": 0}
    for tid, row in rows.items():
        task = tasks[tid]
        kind = kind_of(task)
        by_kind[kind][outcome(row) or "?"] += 1
        if kind not in PRODUCT_LIKE or row["score"].get("reason") != "rule_fail" or not isinstance(task.get("reward"), dict):
            continue
        final = row["episode"].get("final") or {}
        pids = final.get("product_ids") or []
        # 和正式判分一个口径：单品类的题只看提交的第一个编号（rules.py 的 evaluate_recommendation），多交的不看也不扣分
        product = store.get(pids[0]) if pids else None
        if product is None:
            missed["没有提交商品，或第一个编号不存在"] += 1
            continue
        found["several"] += len(pids) > 1
        _, total, hit = rule_score(product, task["reward"], sim)
        lost = sorted(k for k in total if hit[k] < total[k])
        for k in lost or ["（规则重算后全部满足，判分依据在别处）"]:
            missed[k] += 1
        seen, detailed = set(), set()
        for st in row["episode"]["steps"]:
            seen.update(st.get("new_observed") or [])
            detailed.update(st.get("new_detailed") or [])
        target = task["reward"].get("product_id")
        found["n"] += 1
        found["target_seen"] += target in seen
        found["target_detailed"] += target in detailed
        found["final_detailed"] += pids[0] in detailed
    return by_kind, missed, found


def report(name: str, rows: dict, tasks: dict, store, sim) -> None:
    by_kind, missed, found = analyse(rows, tasks, store, sim)
    print(f"\n===== {name}（{len(rows)} 道题）")
    print("各题型的结果分布：")
    for kind in sorted(by_kind):
        c = by_kind[kind]
        n = sum(c.values())
        print(f"  {kind:<12}{n:>5} 道：" + "，".join(f"{k} {v}" for k, v in c.most_common()))
    if found["n"] or missed:
        print(f"单品类题里提交了但条件不满足的，没满足的条件（一道题可以有多类）：{dict(missed.most_common())}")
        n = max(1, found["n"])
        print(f"  其中目标商品出现在搜索结果里 {found['target_seen']}/{found['n']}（{found['target_seen'] / n:.0%}），"
              f"看过目标商品的详情 {found['target_detailed']}/{found['n']}（{found['target_detailed'] / n:.0%}），"
              f"提交的商品自己看过详情 {found['final_detailed']}/{found['n']}（{found['final_detailed'] / n:.0%}）"
              + (f"；其中 {found['several']} 道一次交了不止一个商品（判分只看第一个）" if found["several"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("eval_dir")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--compare", default="", help="另一次评测的输出目录：做同样的统计，并列出两次之间变好和变坏的题")
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--embedding-model", default="")
    args = ap.parse_args()
    tasks = {t["task_id"]: t for t in read_jsonl(args.tasks)}
    store = HttpProductStore(SearchClient(args.server))
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
    else:
        sim = LexicalTitleSim()
        print("注意：没有给 --embedding-model，标题相似度用的是词重合度，和判分时的口径不同，只影响'标题'那一类的统计。")
    try:
        a = load_first_pass(args.eval_dir, tasks)
        b = load_first_pass(args.compare, tasks) if args.compare else None
    except BatchMismatch as e:
        sys.exit(f"{e}\n（要用每题第一遍的轨迹 first_pass.jsonl；评测时每题做多遍的话要加 --first-pass yes 才会生成。）")
    if not a:
        sys.exit("没有任何一条记录对得上题目文件（题目文件给错了，或者评测之后题目改过）。")
    if b is not None and not b:
        sys.exit(f"--compare 给的 {args.compare} 里没有任何一条记录对得上题目文件（目录给错了，或者两次评测用的不是同一份题目）。")
    report(args.eval_dir, a, tasks, store, sim)
    if b is not None:
        report(args.compare, b, tasks, store, sim)
        moved = collections.defaultdict(collections.Counter)
        for tid in a.keys() & b.keys():
            x, y = is_success(a[tid]), is_success(b[tid])
            if x != y:
                moved[kind_of(tasks[tid])]["由错变对" if y else "由对变错"] += 1
        print(f"\n===== 两次之间的变化（共同的 {len(a.keys() & b.keys())} 道题；前者 → 后者）")
        for kind in sorted(moved):
            print(f"  {kind:<12}由错变对 {moved[kind]['由错变对']}，由对变错 {moved[kind]['由对变错']}")
        if not moved:
            print("  没有任何一道题的对错发生变化")


if __name__ == "__main__":
    main()
