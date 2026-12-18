"""把 shopsearch 里移植的判分规则和格式转换器，与官方代码逐条对照。

要在官方仓库根目录下、用官方仓库的 Python 环境运行（需要 pyserini 和已建好的 indexes）：

    cd ShoppingBench
    JAVA_HOME=$(/usr/libexec/java_home) OPENAI_API_KEY=placeholder \
        .venv/bin/python ../scripts/check_against_official.py --project .. [--server http://127.0.0.1:5631]

对照内容：
  A. 单个商品的判定：官方 rule_score_reward 对比 shopsearch.rules.rule_score
  B. 三类题的成功条件：官方 eval_product / eval_shop / eval_voucher 对比 shopsearch.rules.evaluate_recommendation
     （官方一侧读的是经过 shopsearch.official_format 转换后的轨迹，所以同时验证了转换器）
  C. 把标准答案轨迹写成官方格式的文件，直接调用官方的 evaluate()，成功率应为 1.000
  D. tool_call_id 的生成算法
  E. （可选，需要搜索服务）在真实商品库上用 ShopSession 走完整流程并打分

标题相似度：官方用向量模型 Qwen3-Embedding-0.6B。这里两侧都换成同一个词重合度函数，
对照的是除向量模型以外的全部逻辑；向量模型本身不是我们写的代码。
"""

import argparse
import contextlib
import io
import json
import os
import random
import runpy
import sys
import types


def lexical(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / len(x | y) if x and y else 0.0


class FakeSentenceTransformer:
    """替身：encode 原样返回句子，similarity 返回词重合度矩阵。"""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, sentences):
        return list(sentences)

    def similarity(self, a, b):
        s = lexical(a[0], a[1])
        return [[1.0, s], [s, 1.0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Agentic Search 目录（含 shopsearch 包）")
    ap.add_argument("--server", default="", help="搜索服务地址；给了才跑 E 部分")
    ap.add_argument("--tmp", default="/tmp", help="写临时轨迹文件的目录")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedding-model", default="",
                    help="官方向量模型 Qwen3-Embedding-0.6B 的本地目录；给了就用真实模型，不给则两侧都用词重合度替身")
    ap.add_argument("--max-tasks", type=int, default=0, help="每类题最多用多少道（0 表示全部）；真实模型较慢时用")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    real = bool(args.embedding_model)

    # ---- 载入官方代码 ----
    if real:
        # 官方代码写死了从 Hugging Face 按名字加载模型；这里只把这个名字指到本地目录，官方文件本身不改
        # 必须在导入 sentence_transformers / transformers 之前设好：transformers 5.x 在第一次导入时就读这个开关，
        # 而我们的包（会设它）要到后面才导入。原因见 shopsearch/__init__.py
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import sentence_transformers as st
        _RealST = st.SentenceTransformer

        def _local_model(name, *a, **k):
            return _RealST(args.embedding_model if name == "Qwen/Qwen3-Embedding-0.6B" else name, *a, **k)

        st.SentenceTransformer = _local_model
    else:
        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = FakeSentenceTransformer
        sys.modules["sentence_transformers"] = fake
    sys.path.insert(0, os.path.join(os.getcwd(), "src", "agent"))
    official = runpy.run_path(os.path.join("src", "agent", "run_evaluate.py"), run_name="official_eval")
    from rewards.orm import rule_score_reward
    from util.message import generate_tool_call_id as official_tool_call_id
    searcher = official["searcher"]

    # ---- 载入我们的代码 ----
    sys.path.insert(0, os.path.abspath(args.project))
    from shopsearch.official_format import generate_tool_call_id, to_official_rollout, write_official_rollouts
    from shopsearch.rules import evaluate_recommendation, infer_task_type, rule_score
    from shopsearch.tools import StepRecord

    if real:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
        print(f"使用真实向量模型：{args.embedding_model}（设备 {sim.model.device}）")
    else:
        sim = lexical
        print("两侧都使用词重合度替身")

    class LuceneStore:
        def __init__(self):
            self.cache = {}

        def get(self, pid):
            return self.get_many([pid]).get(pid)

        def get_many(self, ids):
            out = {}
            for pid in ids:
                if pid not in self.cache:
                    doc = searcher.doc(pid) if pid else None
                    self.cache[pid] = json.loads(doc.raw())["product"] if doc else None
                if self.cache[pid] is not None:
                    out[pid] = self.cache[pid]
            return out

    store = LuceneStore()

    def load(name):
        with open(os.path.join("data", name), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    tasks = {"product": load("synthesize_product_test.jsonl"), "shop": load("synthesize_shop_test.jsonl"),
             "voucher": load("synthesize_voucher_test.jsonl")}
    if args.max_tasks:
        tasks = {k: rng.sample(v, min(len(v), args.max_tasks)) for k, v in tasks.items()}
    failures = []

    def near(ids, k):
        """用目标商品标题检索到的前 k 个商品编号。"""
        return [h.docid for h in searcher.search(ids, k=k)]

    # ================= A. 单个商品的判定 =================
    n_pairs = n_exact_target = 0
    for task_type, recs in tasks.items():
        for rec in recs:
            items = rec["reward"] if isinstance(rec["reward"], list) else [rec["reward"]]
            for item in items:
                candidates = [item["product_id"]] + near(item["title"][0], 8)
                for pid in dict.fromkeys(candidates):
                    product = store.get(pid)
                    if product is None:
                        continue
                    theirs = rule_score_reward(product, item)
                    ours = rule_score(product, item, sim)
                    n_pairs += 1
                    n_exact_target += pid == item["product_id"]
                    if theirs[0] != ours[0] or dict(theirs[1]) != dict(ours[1]) or dict(theirs[2]) != dict(ours[2]):
                        failures.append(("A", task_type, pid, item["product_id"], theirs, ours))
    print(f"A. 单个商品判定：{n_pairs} 个（商品, 条件）组合，其中目标商品本身 {n_exact_target} 个，"
          f"不一致 {sum(1 for f in failures if f[0] == 'A')}")

    if real:
        pairs = list(sim._vectors)   # 已编码过的标题
        titles = [it["title"][0] for recs in tasks.values() for rec in recs
                  for it in (rec["reward"] if isinstance(rec["reward"], list) else [rec["reward"]])]
        sample = [(rng.choice(pairs), rng.choice(titles)) for _ in range(300)]
        near_titles = []
        for t in rng.sample(titles, min(len(titles), 150)):
            for pid in near(t, 3):
                p = store.get(pid)
                if p:
                    near_titles.append((p["title"], t))
        diffs = [abs(sim.fast(a, b) - sim.exact(a, b)) for a, b in sample + near_titles]
        vals = [sim.fast(a, b) for a, b in near_titles]
        close = sum(1 for v in vals if abs(v - 0.5) < 0.02)
        print(f"   快算法与官方算法的相似度差距：{len(diffs)} 对标题，最大 {max(diffs):.2e}，平均 {sum(diffs) / len(diffs):.2e}")
        print(f"   相近标题里离阈值 0.5 不到 0.02 的：{close}/{len(vals)}；整个 A 部分触发官方算法复核 {sim.n_exact_fallbacks} 次")

    # ================= B. 三类题的成功条件（同时验证转换器） =================
    def official_success(task_type, rec, ids):
        record = StepRecord(0, "finish", {"status": "recommend", "product_ids": ids}, "finish", True)
        output = to_official_rollout(rec["query"], [record])
        from collections import defaultdict
        score = defaultdict(float)
        if task_type == "product":
            official["eval_product"](score, output, rec["reward"])
            return score["rule"] >= 1, score["rule"]
        if task_type == "shop":
            official["eval_shop"](score, output, rec["reward"])
            return score["rule"] >= 1 and score["shop"] >= 1, score["rule"]
        official["eval_voucher"](score, output, rec["reward"], rec["voucher"])
        return score["rule"] >= 1 and score["budget"] >= 1, score["rule"]

    n_cases = n_true = 0
    per_variant = {}
    for task_type, recs in tasks.items():
        for rec in recs:
            assert infer_task_type(rec) == task_type
            items = rec["reward"] if isinstance(rec["reward"], list) else [rec["reward"]]
            target = [it["product_id"] for it in items]
            top = [near(it["title"][0], 3) for it in items]
            variants = {
                "标准答案": target,
                "顺序颠倒": list(reversed(target)),
                "每件取检索第 1 名": [t[0] if t else "none" for t in top],
                "每件取检索第 2 名": [t[1] if len(t) > 1 else "none" for t in top],
                "少最后一件": target[:-1],
                "一件换成检索第 3 名": [top[0][2] if len(top[0]) > 2 else "none"] + target[1:],
                "多一个无关商品": target + [target[0]],
                "空": [],
                "不存在的编号": ["0000000"] * len(target),
            }
            for name, ids in variants.items():
                theirs, their_rule = official_success(task_type, rec, ids)
                ev = evaluate_recommendation(rec, ids, store, sim)
                n_cases += 1
                n_true += bool(theirs)
                st = per_variant.setdefault(name, [0, 0])
                st[0] += 1
                st[1] += bool(theirs)
                if bool(theirs) != bool(ev["success"]) or abs(their_rule - ev["rule"]) > 1e-9:
                    failures.append(("B", task_type, name, ids, (theirs, their_rule), (ev["success"], ev["rule"])))
    print(f"B. 三类题成功条件：{n_cases} 个（题目, 推荐）组合，官方判成功 {n_true} 个，"
          f"不一致 {sum(1 for f in failures if f[0] == 'B')}")
    for name, (n, ok) in per_variant.items():
        print(f"     {name:<14} 官方判成功 {ok}/{n}")

    # ================= C. 标准答案轨迹 → 官方格式文件 → 官方 evaluate() =================
    for task_type, recs in tasks.items():
        rollouts = []
        for rec in recs:
            items = rec["reward"] if isinstance(rec["reward"], list) else [rec["reward"]]
            ids = [it["product_id"] for it in items]
            steps = [
                StepRecord(0, "search_products", {"q": items[0]["title"][0], "page": 1}, "search", True, observation={"results": []}),
                StepRecord(1, "get_product_detail", {"product_ids": ids[:3]}, "detail", True, observation={"results": []}),
                StepRecord(2, "finish", {"status": "recommend", "product_ids": ids}, "finish", True, observation={"status": "finished"}),
            ]
            rollouts.append(to_official_rollout(rec["query"], steps, thinks=["search", "check details", "answer"]))
        path = os.path.join(args.tmp, f"oracle_rollout_{task_type}.jsonl")
        write_official_rollouts(path, rollouts)
        config = {"task": task_type, "rollout_file": path, "synthesize_file": f"data/synthesize_{task_type}_test.jsonl",
                  "model_config": {"model": "oracle"}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            official["evaluate"](config)
        lines = {l.split(" is ")[0]: l.split(" is ")[1] for l in buf.getvalue().splitlines() if " is " in l}
        rate = lines.get("The success rate")
        print(f"C. 官方 evaluate() 读我们转换出的文件（{task_type}，{len(recs)} 题）：成功率 {rate}，"
              f"格式分 {lines.get('The format score')}")
        if rate != "1.000":
            failures.append(("C", task_type, rate))

    # ================= D. tool_call_id =================
    samples = [("find_product", {"q": "red nike shoes", "page": 1}), ("terminate", {"status": "success"}),
               ("view_product_information", {"product_ids": "1,2,3"}), ("recommend_product", {"product_ids": "女 dress"})]
    bad = [s for s in samples if official_tool_call_id(*s) != generate_tool_call_id(*s)]
    print(f"D. tool_call_id：{len(samples)} 个样例，不一致 {len(bad)}")
    failures += [("D", s) for s in bad]

    # ================= E. 在真实商品库上走完整流程 =================
    if args.server:
        from shopsearch.client import HttpProductStore, SearchClient
        from shopsearch.reward import score_trajectory
        from shopsearch.tools import ShopSession

        client = SearchClient(args.server)
        http_store = HttpProductStore(client)
        outcomes = {}
        for task_type, recs in tasks.items():
            for rec in rng.sample(recs, min(len(recs), 20 if real else 60)):
                items = rec["reward"] if isinstance(rec["reward"], list) else [rec["reward"]]
                ids = [it["product_id"] for it in items]
                s = ShopSession(client, http_store)
                seen_all = True
                for it in items:            # 每件商品搜一次：用目标标题的前 8 个词
                    q = " ".join(it["title"][0].split()[:8])
                    r = s.step("search_products", {"q": q})
                    seen_all &= it["product_id"] in s.observed
                if not seen_all:
                    outcomes.setdefault((task_type, "目标商品没搜到，跳过"), []).append(None)
                    continue
                for i in range(0, len(ids), 3):
                    s.step("get_product_detail", {"product_ids": ids[i : i + 3]})
                calc_args = {"product_ids": ids}
                if task_type == "voucher":
                    v = rec["voucher"]
                    calc_args["voucher"] = {k: v[k] for k in ("voucher_type", "threshold", "discount_type", "face_value", "discount", "cap") if v[k] is not None}
                    calc_args["budget"] = v["budget"]
                c = s.step("calc_checkout", calc_args)
                assert c.valid, c.error
                s.step("finish", {"status": "recommend", "product_ids": ids,
                                  "reported_total_price": c.observation["results"]["final_price"]})
                sc = score_trajectory(rec, s.steps, s.final, http_store, sim)
                theirs, _ = official_success(task_type, rec, ids)
                ok = (sc.terminal_reason == "success" and sc.official_success and theirs
                      and abs(sum(sc.shaping)) < 1e-9 and sc.evidence_found and sc.traj_type == "A")
                outcomes.setdefault((task_type, "完整流程得满分" if ok else "异常"), []).append(sc)
                if not ok:
                    failures.append(("E", task_type, rec["query"][:80], sc.terminal_reason, sc.terminal, sc.phi, theirs))
        for (task_type, label), v in sorted(outcomes.items()):
            scs = [x for x in v if x is not None]
            extra = f"，平均总分 {sum(x.total for x in scs) / len(scs):.3f}，平均工具调用 {sum(len(x.phi) - 1 for x in scs) / len(scs):.1f} 次" if scs else ""
            print(f"E. {task_type}: {label} {len(v)} 题{extra}")

    print()
    if failures:
        print(f"共 {len(failures)} 处不一致，前 5 处：")
        for f in failures[:5]:
            print("   ", str(f)[:600])
        sys.exit(1)
    print("全部一致。")


if __name__ == "__main__":
    main()
