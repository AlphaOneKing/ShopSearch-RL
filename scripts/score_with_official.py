"""用官方 run_evaluate.py 给我们导出的官方格式轨迹判分（官方 750 道测试题）。

要在官方仓库根目录下、用官方仓库的 Python 环境运行（需要 pyserini、已建好的 indexes 和向量模型）：

    cd ShoppingBench
    JAVA_HOME=$(/usr/libexec/java_home) OPENAI_API_KEY=placeholder HF_HUB_OFFLINE=1 \
        .venv/bin/python ../scripts/score_with_official.py \
        --embedding-model ../models/Qwen3-Embedding-0.6B \
        ../runs/final/e1a/eval_official ../runs/final/a1_step150/eval_official

每个目录里要有 eval_student.py --official-out 导出的 official_rollouts.jsonl。做两件事：
  1. 按题型拆成三个文件，分别调用官方的 evaluate()，取它打印的成功率（这是和论文同口径的数字）；
  2. 用官方的 eval_product / eval_shop / eval_voucher 逐题算一遍，写到 <目录>/official_script_scores.json，
     供配对比较用；逐题算出的成功率必须和第 1 步官方打印的一致，否则报错。
官方文件本身不改；只把它写死的向量模型名字指到本地目录（做法同 check_against_official.py）。
"""

import argparse
import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
from collections import defaultdict

KINDS = ["product", "shop", "voucher"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="含 official_rollouts.jsonl 的评测目录")
    ap.add_argument("--embedding-model", required=True, help="Qwen3-Embedding-0.6B 的本地目录")
    args = ap.parse_args()

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import sentence_transformers as st
    _RealST = st.SentenceTransformer

    def _local_model(name, *a, **k):
        return _RealST(args.embedding_model if name == "Qwen/Qwen3-Embedding-0.6B" else name, *a, **k)

    st.SentenceTransformer = _local_model
    sys.path.insert(0, os.path.join(os.getcwd(), "src", "agent"))
    with contextlib.redirect_stderr(io.StringIO()):
        official = runpy.run_path(os.path.join("src", "agent", "run_evaluate.py"), run_name="official_eval")

    synth = {}
    for kind in KINDS:
        path = f"data/synthesize_{kind}_test.jsonl"
        rows = [json.loads(l) for l in open(path) if l.strip()]
        synth[kind] = {"path": path, "reward": {r["query"]: r["reward"] for r in rows},
                       "voucher": {r["query"]: r.get("voucher") for r in rows}, "n": len(rows)}

    failed = False
    for d in args.dirs:
        rollouts = [json.loads(l) for l in open(os.path.join(d, "official_rollouts.jsonl")) if l.strip()]
        by_query = {}
        for r in rollouts:
            by_query[r[0]["extra_info"]["query"]] = r
        print(f"\n== {d}（{len(rollouts)} 条轨迹，{len(by_query)} 个不同的问题）")
        out = {"dir": d, "kinds": {}, "per_query": {}}
        total_ok = total_n = 0
        for kind in KINDS:
            mine = [r for q, r in by_query.items() if q in synth[kind]["reward"]]
            with tempfile.NamedTemporaryFile("w", suffix=f"_{kind}.jsonl", delete=False) as f:
                for r in mine:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tmp = f.name
            config = {"task": kind, "rollout_file": tmp, "synthesize_file": synth[kind]["path"],
                      "model_config": {"model": os.path.basename(os.path.dirname(os.path.abspath(d)))}}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                official["evaluate"](config)
            os.unlink(tmp)
            lines = {l.split(" is ")[0]: l.split(" is ")[1] for l in buf.getvalue().splitlines() if " is " in l}
            printed = float(lines["The success rate"])

            # 逐题：和官方 evaluate() 里的成功条件一字不差
            ok = 0
            for r in mine:
                q = r[0]["extra_info"]["query"]
                score = defaultdict(float)
                if kind == "product":
                    official["eval_product"](score, r, synth[kind]["reward"][q])
                    s = score["rule"] >= 1
                elif kind == "shop":
                    official["eval_shop"](score, r, synth[kind]["reward"][q])
                    s = score["rule"] >= 1 and score["shop"] >= 1
                else:
                    official["eval_voucher"](score, r, synth[kind]["reward"][q], synth[kind]["voucher"][q])
                    s = score["rule"] >= 1 and score["budget"] >= 1
                out["per_query"][q] = {"kind": kind, "success": bool(s)}
                ok += bool(s)
            rate = ok / len(mine) if mine else 0.0
            note = ""
            if len(mine) != synth[kind]["n"]:
                note = f"  （注意：只有 {len(mine)} / {synth[kind]['n']} 题有轨迹，官方脚本按 {len(mine)} 题算）"
            if abs(rate - printed) > 0.0006:
                note += f"  !! 逐题结果 {rate:.3f} 和官方打印的 {printed:.3f} 对不上"
                failed = True
            print(f"  {kind:8s} 官方脚本成功率 {printed:.3f}（{ok} / {len(mine)}）"
                  f"  gt {lines.get('The gt rate')}  格式分 {lines.get('The format score')}{note}")
            out["kinds"][kind] = {"n": len(mine), "n_success": ok, "printed_success_rate": printed,
                                  "gt_rate": float(lines["The gt rate"]), "format": float(lines["The format score"])}
            total_ok += ok
            total_n += len(mine)
        print(f"  三类合计 {total_ok} / {total_n} = {total_ok / max(total_n, 1):.3f}")
        out["n"] = total_n
        out["n_success"] = total_ok
        with open(os.path.join(d, "official_script_scores.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
