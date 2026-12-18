"""造题第三步：对改写好的题目做质检，输出通过的题和被拒的题（附原因）。

    python3 qc_tasks.py --tasks ../data/tasks/tasks.train.jsonl --out ../data/tasks/tasks.train.clean.jsonl \
        --embedding-model ../models/Qwen3-Embedding-0.6B [--model deepseek-chat]

检查项（可达性和蓝图级的无解验证已经在 make_blueprints.py 里做过）：
  1. 捷径：用户原话（含历史对话用户轮）搜一次，第一条就合格的单品类题目，记为捷径题（先不删，见第 6 项）。
  2. 无解题改写后复验：用改写后的题干加上强化检索再验证一遍，搜出合格商品的丢弃。
  3. 题干检查（不用大模型）：每个要判分的属性值都要出现在用户原话里；用户原话里不能多出条件里没有的数字。
  4. 反向提取（给了 --model 才做，需要密钥）：大模型只看题干提取条件，价格、服务、商品件数、同店要求对不上的丢弃。
  5. 去重（给了 --embedding-model 才做）：完整用户发言的向量相似度超过 0.88 的只留一条。
  6. 捷径题名额：捷径题在全部单品类题目（单品多约束 + 简单需求）里最多占 --shortcut-share（默认 30%，
     与官方测试集一致）。简单题全部保留，名额不够时删的是单品多约束里的捷径题。保留的题带 "shortcut": true。

续跑和发布：
  - 反向提取的结果逐条存进 <out>.audit_cache.jsonl，每条带输入指纹（用户发言 + 判分条件 + 提示词版本 + 模型）。
    题干或判分条件变了的题会重新审计；没变的直接复用，不重复花钱。
  - 接口报错、或大模型的回复不是预期结构的题，属于"待重试"，既不算通过也不算被拒。
  - 只要还有待重试的题，就不发布新的 clean 文件（原有的 clean 文件保持不变），脚本以退出码 2 结束。
    重跑同一条命令会只补做没完成的题。
  - clean 文件和 rejected 文件都是先写临时文件再整体替换，不会停在写了一半的状态。
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch import qc  # noqa: E402
from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.pipeline import (EXIT_PENDING, FailFast, atomic_write_jsonl, bounded_map,  # noqa: E402
                                 fingerprint, read_jsonl)
from shopsearch.rules import LexicalTitleSim  # noqa: E402

PRODUCT_LIKE = ("product", "simple")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--embedding-model", default="")
    ap.add_argument("--model", default="", help="做反向提取的大模型；不给则跳过这一项")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dedup-threshold", type=float, default=0.88)
    ap.add_argument("--shortcut-share", type=float, default=0.30,
                    help="单品类题目（单品多约束 + 简单需求）里捷径题最多占多少；0 表示单品多约束里的捷径题全部丢弃")
    ap.add_argument("--audit-retries", type=int, default=2, help="大模型回复的结构不对时，当场重试几次")
    ap.add_argument("--unparseable-runs", type=int, default=2,
                    help="同一道题在这么多次运行里回复的结构都不对，就不再重试，把这道题按\"无法审计\"丢弃")
    ap.add_argument("--accept-legacy", action="store_true",
                    help="把审计缓存里没有指纹的旧记录当作有效（只在确认题目没变过时使用）")
    ap.add_argument("--search-only", action="store_true",
                    help="只做检索类检查并把结果存进缓存，不调用大模型，也不发布任何结果文件。"
                         "用来在等接口恢复期间先把最慢的这一段做完")
    args = ap.parse_args()

    if not os.path.exists(args.tasks):
        sys.exit(f"找不到题目文件 {args.tasks}（改写那一步还没有完整跑完）")
    tasks = sorted(read_jsonl(args.tasks), key=lambda t: t["task_id"])   # 固定顺序，去重和名额分配才可重复
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        sys.exit("题目文件是空的，或者有重复的 task_id")
    client = SearchClient(args.server)
    store = HttpProductStore(client)
    sim = LexicalTitleSim()
    embedder = None
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = embedder = EmbeddingTitleSim(args.embedding_model)
    else:
        print("注意：没有给 --embedding-model，捷径与无解复验使用的是词重合度，不是官方口径。")
    reasons = {}                         # task_id → 被拒原因
    counts = collections.Counter()

    # 检索类检查（捷径、无解复验）的结果存进 <out>.search_cache.jsonl。商品库和索引是不变的，
    # 题目内容没变的话结果也不会变。训练部分这一段要跑一个多小时，后面的审计如果因为接口问题没做完，
    # 重跑时不该再等一遍。
    search_cache_path = args.out + ".search_cache.jsonl"
    sim_name = args.embedding_model or "lexical"

    def search_fp(t):
        return fingerprint(qc.user_text(t, strip_external=False), t.get("reward"), t.get("kind"), sim_name,
                           qc.SEARCH_CHECK_VERSION)

    search_cached = {row["fp"]: row for row in read_jsonl(search_cache_path) if row.get("fp")}
    n_search_reused = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fsearch = open(search_cache_path, "a", encoding="utf-8")

    # 1. 捷径标记  2. 无解题改写后复验  3. 不用大模型的题干检查
    for n, t in enumerate(tasks, 1):
        tid = t["task_id"]
        if t.get("kind") in PRODUCT_LIKE or t.get("kind") == "no_solution":
            fp = search_fp(t)
            row = search_cached.get(fp)
            if row is None:
                if t.get("kind") in PRODUCT_LIKE:
                    row = {"task_id": tid, "fp": fp, "shortcut": bool(qc.shortcut(t, client, store, sim))}
                else:
                    v = qc.verify_no_solution(t, client, store, sim)
                    row = {"task_id": tid, "fp": fp, "no_solution": bool(v["no_solution"]), "solutions": v["solutions"][:3]}
                search_cached[fp] = row
                fsearch.write(json.dumps(row, ensure_ascii=False) + "\n")
                fsearch.flush()
            else:
                n_search_reused += 1
            if t.get("kind") in PRODUCT_LIKE:
                t["shortcut"] = row["shortcut"]
            elif not row["no_solution"]:
                reasons[tid] = f"no_solution_broken: 改写后复验搜到合格商品 {row['solutions']}"
                counts["无解题复验失败"] += 1
        if tid not in reasons:
            issues = qc.audit_user_text(t)
            if issues:
                reasons[tid] = "user_text: " + "; ".join(issues[:3])
                counts["题干缺条件或多出数字"] += 1
        if n % 1000 == 0:
            print(f"  检索类检查 {n}/{len(tasks)}", flush=True)
    fsearch.close()
    if n_search_reused:
        print(f"  检索类检查复用了 {n_search_reused} 道题的已有结果")
    if args.search_only:
        print(f"检索类检查完成并已存入 {os.path.basename(search_cache_path)}（没有发布结果文件）。")
        return

    # 4. 反向提取
    pending = {}                          # task_id → 待重试的原因
    if args.model:
        from shopsearch.llm import ChatClient
        chat = ChatClient(args.model, temperature=0.0, max_tokens=1024)
        cache_path = args.out + ".audit_cache.jsonl"

        def audit_fp(t):
            return fingerprint(qc.user_text(t, strip_external=True), t.get("reward"), t.get("task_type"),
                               qc.AUDIT_VERSION, args.model)

        cached = {}                        # 指纹 → 问题列表
        unparseable = collections.Counter()   # 指纹 → 有几次运行回复的结构都不对
        for row in read_jsonl(cache_path):
            if row.get("unparseable"):
                unparseable[row.get("fp")] += 1
                continue
            if row.get("error") is not None or "issues" not in row:
                continue
            if row.get("fp"):
                cached[row["fp"]] = row["issues"]
            elif args.accept_legacy:
                cached["legacy:" + row["task_id"]] = row["issues"]

        def lookup(t):
            fp = audit_fp(t)
            if fp in cached:
                return cached[fp]
            if unparseable[fp] >= args.unparseable_runs:
                # 大模型对这道题的回复一直不是预期结构。再重试下去只会让整批永远做不完，
                # 所以明确把这道题丢弃（记在 rejected 里），而不是无限期地留作待重试。
                return [f"audit reply was not parseable in {unparseable[fp]} runs"]
            return cached.get("legacy:" + t["task_id"])

        eligible = [t for t in tasks if t["task_id"] not in reasons and t.get("expected_status") != "refuse"]
        todo = [t for t in eligible if lookup(t) is None]
        print(f"反向提取：共 {len(eligible)} 题，已缓存 {len(eligible) - len(todo)} 题，本次调用 {len(todo)} 题")

        def audit(t):
            last = None
            for attempt in range(args.audit_retries + 1):
                # 第一次用温度 0；结构不对时稍微提高温度再试，否则会得到一模一样的回复
                out = chat([{"role": "user", "content": qc.backtranslate_prompt(t)}],
                           temperature=0.0 if attempt == 0 else 0.4)
                try:
                    return qc.audit_backtranslation(t, out)
                except qc.UnparseableAudit as e:
                    last = e
                except (TypeError, KeyError, AttributeError, ValueError) as e:
                    # 结构校验没拦住的畸形回复：同样当作"回复有问题"重试，不能让它变成对题目的结论
                    last = qc.UnparseableAudit(f"unexpected structure: {e!r}")
            raise last

        guard = FailFast()
        interrupted = False
        if todo:
            with open(cache_path, "a", encoding="utf-8") as fcache:
                try:
                    for t, issues, err in bounded_map(audit, todo, args.threads):
                        guard.record(err is None)
                        if err is None:
                            cached[audit_fp(t)] = issues
                            fcache.write(json.dumps({"task_id": t["task_id"], "fp": audit_fp(t), "issues": issues},
                                                    ensure_ascii=False) + "\n")
                            fcache.flush()
                        else:
                            pending[t["task_id"]] = repr(err)[:200]
                            if isinstance(err, qc.UnparseableAudit):      # 记一笔：这次运行里它的回复结构不对
                                unparseable[audit_fp(t)] += 1
                                fcache.write(json.dumps({"task_id": t["task_id"], "fp": audit_fp(t), "unparseable": True,
                                                         "detail": str(err)[:200]}, ensure_ascii=False) + "\n")
                                fcache.flush()
                            if guard.should_stop:
                                print(f"前 {guard.failed} 个请求全部失败，停止。多半是密钥、接口地址或模型名不对。")
                                break
                except KeyboardInterrupt:
                    interrupted = True
                    print("\n已中断：不再发新请求，已完成的审计都已存入缓存。")
        for t in eligible:
            issues = lookup(t)
            if issues is None:
                pending.setdefault(t["task_id"], "尚未审计")
                continue
            pending.pop(t["task_id"], None)
            if issues and issues[0].startswith("audit reply was not parseable"):
                reasons[t["task_id"]] = "audit_unparseable: " + issues[0]
                counts["无法审计（回复结构一直不对）"] += 1
            elif issues:
                reasons[t["task_id"]] = "backtranslation: " + "; ".join(issues[:3])
                counts["题干与条件对不上"] += 1
        print("反向提取 token 用量：", chat.usage)

        if pending:
            first = next(iter(pending.values()))
            print(f"还有 {len(pending)} 道题没有完成反向提取（第一条原因：{first}）。")
            print(f"本次不发布新的 {os.path.basename(args.out)}，原有文件保持不变。重跑同一条命令会只补做这些题。")
            atomic_write_jsonl(args.out + ".pending", [{"task_id": k, "reason": v} for k, v in pending.items()])
            sys.exit(EXIT_PENDING)

    # 5. 去重（拼接全部用户轮，避免带历史对话的题只看尾轮被误删）
    if embedder is not None:
        alive = [t for t in tasks if t["task_id"] not in reasons]
        if alive:
            texts = [qc.user_text(t, strip_external=False) for t in alive]
            vectors = embedder.model.encode(texts, batch_size=64, normalize_embeddings=True)
            for i in qc.near_duplicates(vectors, args.dedup_threshold):
                reasons[alive[i]["task_id"]] = "duplicate: 与前面的题干过于相似"
                counts["重复题"] += 1

    # 6. 捷径题名额（放在最后，按其它检查都通过的题来算）
    alive = [t for t in tasks if t["task_id"] not in reasons]
    regular = [t for t in alive if t.get("kind") == "product" and not t.get("shortcut")]
    shortcuts = [t for t in alive if t.get("kind") == "product" and t.get("shortcut")]
    simple = [t for t in alive if t.get("kind") == "simple"]
    simple_sc = sum(1 for t in simple if t.get("shortcut"))
    quota = qc.shortcut_quota(len(regular), args.shortcut_share, len(simple), simple_sc)
    for t in shortcuts[quota:]:
        reasons[t["task_id"]] = "shortcut: 原话搜一次第一条就合格，且超出保留名额"
        counts["捷径题（超出名额）"] += 1
    kept_sc = min(quota, len(shortcuts))
    total_like = len(regular) + len(simple) + kept_sc
    print(f"单品类题目：单品多约束里非捷径 {len(regular)} 道、捷径 {len(shortcuts)} 道（保留 {kept_sc} 道）；"
          f"简单题 {len(simple)} 道（其中捷径 {simple_sc} 道）。"
          f"保留后捷径题占 {(simple_sc + kept_sc) / max(1, total_like):.0%}")

    kept = atomic_write_jsonl(args.out, (t for t in tasks if t["task_id"] not in reasons))
    atomic_write_jsonl(args.out + ".rejected",
                       ({"task_id": t["task_id"], "reason": reasons[t["task_id"]], "query": t["query"]}
                        for t in tasks if t["task_id"] in reasons))
    if os.path.exists(args.out + ".pending"):
        os.remove(args.out + ".pending")
    print(f"{len(tasks)} 道题，通过 {kept}，被拒 {len(reasons)}：{dict(counts)}")


if __name__ == "__main__":
    main()
