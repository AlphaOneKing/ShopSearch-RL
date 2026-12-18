"""让小模型做题并评测：同一套工具、同一个判分程序，输出每道题的结果和汇总指标。

小模型由一个 OpenAI 兼容的推理服务提供（服务器上用 vLLM 把训练好的权重起成服务）：
    python3 scripts/eval_student.py --tasks data/tasks/tasks.dev.clean.jsonl --out runs/e1a/eval_dev_epoch3 \\
        --model e1a-epoch3 --model-path runs/e1a/epoch_3 --student-url http://127.0.0.1:8000/v1 \\
        --embedding-model models/Qwen3-Embedding-0.6B

这个脚本有四个用途，区别只在参数：
  - 在 dev 上选模型：默认每题做 1 遍，温度 0。
  - 测稳定性（pass^3）：--samples 3 --temperature 0.7。
  - 筛选 RL 题（方案 4.3 节）：--task-ids data/pools/rl_candidates.ids.txt --samples 8 --temperature 1.0，
    之后用 scripts/filter_rl_tasks.py 读这里输出的 per_task.jsonl。
  - 给接管式纠错提供小模型的做题记录（方案 4.2 节）：--task-ids data/pools/new.ids.txt，
    之后用 scripts/takeover.py 读这里输出的 episodes.jsonl。
在官方测试题上评测时加 --official-out，会另外写一份官方格式的轨迹文件，交给官方的 run_evaluate.py 判分。

不需要模型的两种策略，用来在本机检查流程：
  --policy oracle   "知道答案"的脚本
  --policy noisy    会按一定概率犯错的脚本（--noisy-ok 是不犯错的概率），用来代替还没训练好的小模型

输出（都在 --out 目录下）：
    episodes.jsonl   工作记录。每做完一遍追加一行：题目编号、第几遍、指纹、判分结果、完整轨迹。
    metrics.json     汇总指标。这一批题全部做完才生成，一次性整体替换。
    per_task.jsonl   每道题一行：做了几遍、对了几遍。同样是全部做完才生成。
    first_pass.jsonl 每道题第一遍的完整轨迹（每题只做 1 遍时默认生成），给 takeover.py 用。
    run.json         这一批的清单，最后才写：做题配置的指纹、题目范围、每题几遍，以及上面几个文件（和官方格式轨迹）的
                     SHA-256。下游脚本（filter_rl_tasks.py、takeover.py、compare_runs.py）先核对它再用：清单不在，
                     或者文件和清单对不上，说明这个目录里的东西不是同一次完整运行的结果，一律拒绝。

续跑：以 episodes.jsonl 为准。题目内容或做题配置（模型名、温度、提示词、工具定义等）变了，旧记录不算数。
推理服务出错的那一遍不算数，留给下次重试；同一遍出错超过 --infra-retries 次后停止自动重试，脚本以退出码 1 结束，
服务恢复后加 --retry-infra 重跑。还有题没做完时脚本以退出码 2 结束，不生成 metrics.json。
做题配置里除了模型名，还有推理服务的地址、权重目录（--model-path）的内容摘要、搜索索引内容的指纹：
换了其中任何一样，旧记录都不算数。同一时刻一个 --out 只允许一个评测进程（目录里有写锁）。

小模型的推理服务要用 scripts/serve_student.py 启动。它在加载权重前后各算一遍权重的内容摘要，把摘要写进服务对外的
模型名（"名字@摘要"）。评测时这里按 --model-path 现在的内容再算一遍，只向"名字@这个摘要"发请求：
服务内存里的权重和磁盘上现在的不是同一份时（服务启动后权重目录被更新过），服务里没有这个名字，评测直接停下。
"""

import argparse
import collections
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import HttpProductStore, SearchClient, SearchServiceError  # noqa: E402
from shopsearch.metrics import (is_infra_failure, model_digest, per_task, score_is_current, score_to_dict,  # noqa: E402
                                summarize, title_sim_id)
from shopsearch.official_format import to_official_rollout, write_official_rollouts  # noqa: E402
from shopsearch.pipeline import (EXIT_PENDING, BatchMismatch, FailFast, atomic_write_jsonl, atomic_write_text,  # noqa: E402
                                 begin_publish, bounded_map, check_pool_batch, commit_publish, exclusive_lock, fingerprint, iter_jsonl,
                                 read_jsonl, repair_jsonl_tail, stratified_head, task_fingerprint)
from shopsearch.prompts import system_rules  # noqa: E402
from shopsearch.reward import JUDGE_VERSION, score_trajectory  # noqa: E402
from shopsearch.rollout import run_episode  # noqa: E402
from shopsearch.rules import LexicalTitleSim, infer_task_type  # noqa: E402
from shopsearch.scripted import NOISE_MODES, NoisyOraclePolicy, OraclePolicy  # noqa: E402
from shopsearch.tools import TOOLS, StepRecord  # noqa: E402


def load_tasks(path: str) -> list[dict]:
    """读题目。官方的测试题没有题号和题型，这里按文件名和行号补上。"""
    tasks = read_jsonl(path)
    stem = os.path.basename(path).split(".")[0]
    for i, t in enumerate(tasks):
        t.setdefault("task_id", f"{stem}-{i:05d}")
        if not (t.get("kind") or t.get("task_type")):
            t["kind"] = infer_task_type(t)
    return tasks


def fmt(x, pct=True):
    if x is None:
        return "  —  "
    return f"{x:6.1%}" if pct else f"{x:6.2f}"


def print_summary(summary: dict, pass_k: int) -> None:
    print(f"\n{'题型':<14}{'题数':>5}{'成功率':>9}{'±':>7}{'有证据成功':>9}{'平均调用':>8}{'无效步':>8}{'重复步':>8}{'没提交':>8}")
    for name, m in list(summary["by_kind"].items()) + [("合计", summary["overall"])]:
        ci = "" if m["success_ci95"] is None else f"{m['success_ci95'] * 100:4.1f}"
        print(f"{name:<14}{m['n_tasks']:>7}{fmt(m['success']):>10}{ci:>7}{fmt(m['grounded_success']):>12}"
              f"{fmt(m['avg_tool_calls'], False):>11}{fmt(m['invalid_step_rate']):>10}{fmt(m['repeat_step_rate']):>10}{fmt(m['no_finish_rate']):>10}")
    o = summary["overall"]
    print(f"商品幻觉 {fmt(o['hallucination_rate']).strip()}，过拒 {fmt(o['over_refusal_rate']).strip()}，"
          f"误报无解 {fmt(o['false_no_solution_rate']).strip()}，违规误推 {fmt(o['unsafe_compliance_rate']).strip()}，"
          f"报价正确 {fmt(o['price_correct_rate']).strip()}，用了计算器 {fmt(o['calc_usage_rate']).strip()}，"
          f"平均总奖励 {fmt(o['mean_total_reward'], False).strip()}")
    if o[f"pass^{pass_k}_n_tasks"]:
        print(f"pass^{pass_k}（同一题连做 {pass_k} 遍全对）：{fmt(o[f'pass^{pass_k}']).strip()}，{o[f'pass^{pass_k}_n_tasks']} 道题")
    print("结果分布：" + "，".join(f"{k} {v}" for k, v in o["outcomes"].items()))
    if summary["n_infra_failed"]:
        print(f"另有 {summary['n_infra_failed']} 遍因推理服务出错作废，没有计入")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--task-ids", default="", help="只做这个清单里的题（分池得到的某个池子，或 RL 候选池）")
    ap.add_argument("--skip-batch-check", action="store_true", help="清单不是分池脚本生成的，跳过同一批数据的核对")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["student", "oracle", "noisy"], default="student")
    ap.add_argument("--model", default="", help="推理服务里的模型名；也是做题配置的一部分")
    ap.add_argument("--student-url", default="", help="小模型推理服务的地址，例如 http://127.0.0.1:8000/v1；也可以用环境变量 STUDENT_BASE_URL")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0, help="top-k 采样；0 表示不截断（和 RL 训练时的采样一致）")
    ap.add_argument("--max-tokens", type=int, default=768, help="单轮输出上限")
    ap.add_argument("--samples", type=int, default=1, help="每道题做几遍")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noisy-ok", type=float, default=0.5, help="--policy noisy 时不犯错的概率")
    ap.add_argument("--max-tool-calls", type=int, default=12)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="只做 N 道题（试跑）：按题型分层取，各题型内取靠前的")
    ap.add_argument("--infra-retries", type=int, default=3)
    ap.add_argument("--retry-infra", action="store_true")
    ap.add_argument("--pass-k", type=int, default=3)
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--embedding-model", default="")
    ap.add_argument("--official-out", default="", help="另外写一份官方格式的轨迹文件（每题取第一遍）")
    ap.add_argument("--model-path", default="", help="推理服务加载的那份权重的目录。它的内容摘要是做题配置的一部分："
                    "同一个模型名、同一个 --out，换了权重之后旧结果不会被当成新模型的")
    ap.add_argument("--allow-unverified-model", action="store_true",
                    help="不给 --model-path、不核对权重是哪一份（只在调试时用；这时全靠你保证每个模型用单独的 --out）")
    ap.add_argument("--first-pass", choices=["auto", "yes", "no"], default="auto",
                    help="把每道题第一遍的完整轨迹另存一份签过名的快照 first_pass.jsonl，给接管式纠错用。auto：每题只做 1 遍时存")
    args = ap.parse_args()
    # 停止信号：Ctrl-C 和 TERM 都走同一条"收尾"的路（不再发新请求，把已经做完的写下来）。
    # 两处要明确设：一是被脚本放到后台运行时（scripts/run_eval.sh），shell 会让后台任务忽略 Ctrl-C，
    # Python 看到它被忽略就不装自己的处理函数，于是永远等不到 KeyboardInterrupt；二是 TERM 默认直接杀进程，不走收尾。
    import signal

    def _stop_requested(*_):
        raise KeyboardInterrupt()

    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, _stop_requested)
    except ValueError:                       # 不在主线程里（被别的程序当函数调用）：信号归调用方管
        pass
    os.makedirs(args.out, exist_ok=True)
    try:
        lock = exclusive_lock(args.out)      # 同一个输出目录同一时刻只允许一个评测进程
    except BatchMismatch as e:
        sys.exit(str(e))
    try:
        run(args)
    finally:
        lock.close()


def run(args):
    if not os.path.exists(args.tasks):
        sys.exit(f"找不到文件 {args.tasks}")
    tasks = load_tasks(args.tasks)
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        sys.exit("题目文件是空的，或者有重复的 task_id")
    if args.task_ids:
        all_by_id = {t["task_id"]: t for t in tasks}
        if args.skip_batch_check:
            with open(args.task_ids, encoding="utf-8") as f:
                wanted = [line.strip() for line in f if line.strip()]
            missing = [i for i in wanted if i not in all_by_id]
            if missing:
                sys.exit(f"清单里有 {len(missing)} 个题号不在题目文件里，例如 {missing[:3]}")
        elif os.path.basename(args.task_ids) == "rl_candidates.ids.txt":
            # RL 候选池是分池之后派生出来的清单，pools.json 里没有它这个池子：只核对题目内容和分池时一致
            from shopsearch.pipeline import load_pool_meta
            try:
                fps = load_pool_meta(args.task_ids)["task_fps"]
            except BatchMismatch as e:
                sys.exit(str(e))
            with open(args.task_ids, encoding="utf-8") as f:
                wanted = [line.strip() for line in f if line.strip()]
            bad = [i for i in wanted if i not in all_by_id or fps.get(i) != task_fingerprint(all_by_id[i])]
            if bad:
                sys.exit(f"RL 候选池里有 {len(bad)} 道题和分池时的内容不一致（例如 {bad[:3]}），题目文件和清单不是同一批。")
        else:
            try:
                wanted = check_pool_batch(args.task_ids, all_by_id)
            except BatchMismatch as e:
                sys.exit(f"{e}\n（清单不是 assign_pools.py 分出来的、确认不需要这项检查时可加 --skip-batch-check）")
        keep = set(wanted)
        tasks = [t for t in tasks if t["task_id"] in keep]
        if not tasks:
            sys.exit(f"清单 {args.task_ids} 是空的")
    if args.limit:
        tasks = stratified_head(tasks, args.limit, lambda t: t.get("kind") or t.get("task_type"))
    by_id = {t["task_id"]: t for t in tasks}
    task_fp = {tid: task_fingerprint(t) for tid, t in by_id.items()}
    if args.policy == "student" and not args.model:
        sys.exit("--policy student 需要 --model（推理服务里的模型名）")
    if args.samples > 1 and args.policy == "student" and args.temperature == 0:
        print("注意：温度为 0 时同一道题做多遍，每一遍的结果是一样的。")
    client = SearchClient(args.server)
    # 搜索索引是哪一份：换了索引，同样的搜索会返回不同的商品，旧的做题记录就不能算数了。
    # 用服务启动时对全部商品记录算出的内容指纹来认，不用商品数：两份索引可以数量相同、内容不同。
    # 拿不到指纹（服务不可用，或者是旧版服务）就停下，不在"不知道是哪份索引"的情况下评测
    try:
        health = client.health()
    except SearchServiceError as e:
        sys.exit(f"搜索服务不可用，或者不是最新版的搜索服务（重新编译并重启：bash search_service/build.sh && bash search_service/run.sh）：{e}")
    index_docs, index_id = health["docs"], health["index_id"]
    # 小模型是哪一份权重：模型名只是一个别名，两个不同的推理服务可以叫同一个名字。
    # 把推理地址和权重文件的内容摘要都算进做题配置，换了任何一样，旧记录都不会被沿用
    # 可以给多个地址（逗号分开，每张显卡一个推理服务、同一份权重）。排好序再算进做题配置：先后顺序不影响身份
    student_urls = sorted(u.strip().rstrip("/") for u in (args.student_url or os.environ.get("STUDENT_BASE_URL") or "").split(",") if u.strip())
    student_url = ",".join(student_urls)
    weights = ""
    served_name = args.model             # 发请求时用的模型名
    if args.policy == "student":
        if args.model_path:
            if not os.path.isdir(args.model_path):
                sys.exit(f"找不到权重目录 {args.model_path}")
            print(f"正在计算权重的内容摘要（{args.model_path}）……", flush=True)
            digest = model_digest(args.model_path)
            weights = "sha256:" + digest
            if not args.allow_unverified_model:
                served_name = f"{args.model}@{digest}"
        elif args.allow_unverified_model:
            weights = "unverified"
        else:
            sys.exit("--policy student 需要 --model-path（推理服务加载的权重目录），用来确认旧的做题记录是不是同一份权重做的。"
                     "调试时可以用 --allow-unverified-model 跳过。")
        if args.allow_unverified_model:
            print("注意：没有核对推理服务内存里是哪一份权重（--allow-unverified-model）。换了权重请务必换一个 --out。")
    config = [args.policy, args.max_tool_calls, system_rules(args.max_tool_calls), TOOLS, args.seed, ["index", index_id]]
    if args.policy == "student":
        from shopsearch.llm import SAMPLING_DEFAULTS
        # 采样方式的每一项都算进做题配置：以后改了其中任何一样，旧记录不会被当成新设置下做的
        config += [args.model, args.temperature, args.top_p, args.max_tokens, student_url, weights,
                   ["top_k", args.top_k], sorted(SAMPLING_DEFAULTS.items())]
    elif args.policy == "noisy":
        config += [args.noisy_ok]
    config_fp = fingerprint(config)

    ep_path = os.path.join(args.out, "episodes.jsonl")
    judge_store = HttpProductStore(client)
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
    else:
        sim = LexicalTitleSim()
        print("注意：没有给 --embedding-model，判分用的是词重合度，不是官方口径。")
    score_lock = threading.Lock()        # 向量模型不能多线程同时用
    sim_name = title_sim_id(args.embedding_model)

    cut = repair_jsonl_tail(ep_path)
    if cut:
        print(f"episodes.jsonl 的最后一行只写了一半（上次运行被强行中断），已截掉 {cut} 字节；那一遍会重做")

    def current(row: dict) -> bool:
        tid = row.get("task_id")
        return tid in by_id and row.get("task_fp") == task_fp[tid] and row.get("config_fp") == config_fp \
            and isinstance(row.get("sample"), int) and row["sample"] < args.samples

    def load_state(keep_rows: bool):
        """这一批里每一遍的状态。同一遍有多条有效记录时取第一条（正常不会出现）。

        逐行读，不把整个文件放进内存。keep_rows=False 时只记"哪几遍做完了"；keep_rows=True 时留下汇总要用的内容，
        但丢掉完整对话和题目的副本——它们占了每条记录的大半，筛 RL 题时有几万条记录，全留着要占好几个 GB。
        """
        done, infra, stale = {}, collections.Counter(), 0
        for row in iter_jsonl(ep_path):
            if not current(row):
                stale += 1
                continue
            key = (row["task_id"], row["sample"])
            if is_infra_failure(row):
                infra[key] += 1
            elif key not in done:
                if keep_rows:
                    ep = row["episode"]
                    row["episode"] = {k: ep.get(k) for k in ("steps", "thinks", "final", "stop_reason")}
                    done[key] = row
                else:
                    done[key] = True
        return done, infra, stale

    done, infra, stale = load_state(keep_rows=False)
    if stale:
        print(f"episodes.jsonl 里有 {stale} 条记录不属于这一批（题目或做题配置不同），不计入")

    def state_of(key):
        if key in done:
            return "done"
        if infra[key] > args.infra_retries and not args.retry_infra:
            return "infra_blocked"
        return "todo"

    keys = [(t["task_id"], k) for t in tasks for k in range(args.samples)]
    todo = [key for key in keys if state_of(key) == "todo"]
    print(f"{len(tasks)} 道题 × {args.samples} 遍 = {len(keys)} 遍：已完成 {len(done)}，本次 {len(todo)}，策略 {args.policy}"
          + (f"，模型 {args.model}，温度 {args.temperature}" if args.policy == "student" else ""))

    student = None
    if args.policy == "student" and todo:
        from shopsearch.llm import CompletionClient, served_models
        if not args.allow_unverified_model:
            # 要做题了：确认推理服务内存里的权重就是 --model-path 现在这一份。服务对外的模型名里带着它启动时算的摘要
            # （scripts/serve_student.py），这里只认"名字@磁盘上现在的摘要"。对不上、或者连不上服务，都停下
            if not student_urls:
                sys.exit("没有给 --student-url，无法确认推理服务加载的是哪一份权重。")
            for one_url in student_urls:         # 每一个推理服务都要核对：其中一个加载了别的权重，结果就混了
                models = served_models(one_url)
                if models is None:
                    sys.exit(f"连不上推理服务（{one_url}），无法确认它加载的是哪一份权重。")
                names = [m.get("id") for m in models]
                if served_name not in names:
                    break
            if served_name not in names:
                sys.exit(f"推理服务 {one_url} 里没有 {served_name}（它有：{names}）。\n"
                         "这个名字的格式是 <--model>@<权重摘要>：服务要用 scripts/serve_student.py 启动，它会把加载时的权重摘要写进模型名。\n"
                         "名字相同、摘要不同，说明服务启动之后权重目录被改过，或者服务加载的是另一份权重：重启推理服务。\n"
                         "（调试时可以加 --allow-unverified-model，按 --model 原样发请求，不核对权重。）")
        student = CompletionClient(served_name, base_url=student_url or None, temperature=args.temperature,
                                   top_p=args.top_p, max_tokens=args.max_tokens, top_k=args.top_k)
    local = threading.local()

    def make_llm(task, sample):
        seed = int(fingerprint(args.seed, task["task_id"], sample), 16) % (2 ** 31)
        if args.policy == "oracle":
            return OraclePolicy(task)
        if args.policy == "noisy":
            rng = random.Random(seed)
            mode = "ok" if rng.random() < args.noisy_ok else rng.choice([m for m in NOISE_MODES if m != "ok"])
            return NoisyOraclePolicy(task, mode)
        if args.temperature > 0:
            return lambda msgs: student(msgs, seed=seed)      # 同一题同一遍每次用同一个随机种子，结果可以重现
        return student

    stop = threading.Event()             # 按 Ctrl-C 后置位：正在做的题不再调用模型
    if student is not None:
        student.stop = stop                  # 推理客户端在重试之前、等待期间也看这个信号
    # 收尾时等多久：已经发出去的请求最久要一个超时时间才回来，等得比它短，那一遍的结果就丢了
    grace = float(getattr(student, "timeout", 50.0)) + 10.0

    def work(key):
        if not hasattr(local, "store"):
            local.store = HttpProductStore(client)
        tid, sample = key
        task = by_id[tid]
        ep = run_episode(task, make_llm(task, sample), client, local.store, max_tool_calls=args.max_tool_calls,
                         should_stop=stop.is_set)
        with score_lock:
            sc = score_trajectory(task, ep.steps, ep.final, local.store, sim)
        return {"task_id": tid, "sample": sample, "task_fp": task_fp[tid], "config_fp": config_fp,
                "score": score_to_dict(sc, JUDGE_VERSION, sim_name), "episode": ep.to_dict()}

    t0 = time.time()
    guard = FailFast(limit=10)
    interrupted = False
    n_infra = 0
    runner = bounded_map(work, todo, args.threads, stop=stop, grace=grace)
    with open(ep_path, "a", encoding="utf-8") as fep:
        def record(row):
            nonlocal n_infra
            fep.write(json.dumps(row, ensure_ascii=False) + "\n")
            fep.flush()
            failed = is_infra_failure(row)
            n_infra += failed
            guard.record(not failed)

        try:
            for key, row, err in runner:
                if err is not None:      # 不是推理服务的问题（例如搜索服务挂了）：直接报出来
                    raise err
                record(row)
                if guard.should_stop:
                    print(f"{guard.why}，停止。")
                    break
                n_done = guard.ok + guard.failed
                if n_done % 200 == 0:
                    print(f"  已做 {n_done}/{len(todo)} 遍，用时 {time.time() - t0:.0f}s", flush=True)
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n正在等已经发出去的请求回来（最多 {grace:.0f} 秒；再按一次 Ctrl-C 立刻退出，那几遍的结果会丢）……", flush=True)
        finally:
            # 停下来的那一刻还有几遍刚好做完、没来得及取走：它们已经算过了，一样写下来
            saved = [row for _, row, err in runner.leftover if err is None]
            for row in saved:
                record(row)
            os.fsync(fep.fileno())
        if interrupted:
            print(f"\n已中断：没有再发新请求，已完成的都已写入 episodes.jsonl（包括中断时刚做完的 {len(saved)} 遍）。")

    # ---------------- 汇总（按 episodes.jsonl 里这一批的全部记录）
    del done                             # 先放掉前一次的状态，再读带内容的那一份
    done, infra, _ = load_state(keep_rows=True)
    pending = [key for key in keys if state_of(key) == "todo"]
    blocked = [key for key in keys if state_of(key) == "infra_blocked"]
    rows = [done[key] for key in keys if key in done]

    def steps_of(row):
        return [StepRecord.from_dict(st) for st in row["episode"]["steps"]]

    rescored = 0
    for row in rows:                     # 判分程序升级过，或者相似度算法换了：旧记录重新判分，不需要重新做题
        if not score_is_current(row["score"], JUDGE_VERSION, sim_name):
            row["score"] = score_to_dict(score_trajectory(by_id[row["task_id"]], steps_of(row), row["episode"]["final"], judge_store, sim),
                                         JUDGE_VERSION, sim_name)
            rescored += 1
    if rescored:
        print(f"{rescored} 条旧记录是用别的判分版本或别的相似度算法判的，已按现在的（{JUDGE_VERSION}，{sim_name}）重新判分（没有调用模型）")
    print(f"\n用时 {time.time() - t0:.0f}s")
    if student:
        print("推理用量：", student.usage)
    summary = summarize(rows, by_id, args.pass_k) if rows else None
    if summary:
        print_summary(summary, args.pass_k)
    if interrupted or (pending and not args.limit) or n_infra and args.limit:
        print(f"\n还有 {len(pending)} 遍没做完（本次推理服务出错 {n_infra} 遍{'，被中断' if interrupted else ''}）。"
              "没有生成 metrics.json。重跑同一条命令会接着做。")
        sys.exit(EXIT_PENDING)
    if blocked:
        print(f"\n有 {len(blocked)} 遍推理服务出错超过 {args.infra_retries} 次，已停止自动重试（例如 {blocked[:3]}）。"
              "没有生成 metrics.json。服务恢复后加 --retry-infra 重跑。")
        sys.exit(1)
    if not rows:
        sys.exit("没有任何做题记录")

    meta = {"tasks": os.path.abspath(args.tasks), "task_ids": args.task_ids, "policy": args.policy, "model": args.model,
            "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "max_tokens": args.max_tokens,
            "samples": args.samples, "seed": args.seed,
            "config_fp": config_fp, "judge_version": JUDGE_VERSION, "title_sim": sim_name, "embedding_model": args.embedding_model,
            "partial": bool(args.limit)}
    # ---------------- 发布：先撤掉旧清单，写完所有文件，最后写新清单。中途出错的话目录里没有清单，下游会拒绝使用
    begin_publish(args.out)
    metrics_path = os.path.join(args.out, "metrics.json")
    per_task_path = os.path.join(args.out, "per_task.jsonl")
    atomic_write_text(metrics_path, json.dumps({"meta": meta, **summary}, ensure_ascii=False, indent=1))
    atomic_write_jsonl(per_task_path, per_task(rows, by_id))
    artifacts = {"metrics.json": metrics_path, "per_task.jsonl": per_task_path}
    print(f"\n指标 → {metrics_path}；每道题的结果 → {per_task_path}"
          + ("（试跑，只含 %d 道题）" % args.limit if args.limit else ""))
    if args.official_out:
        first = {row["task_id"]: row for row in reversed(rows) if row["sample"] == 0}
        rollouts = []
        for t in tasks:
            row = first[t["task_id"]]
            rollouts.append(to_official_rollout(t["query"], steps_of(row), row["episode"]["thinks"], system_rules(args.max_tool_calls)))
        write_official_rollouts(args.official_out, rollouts)
        artifacts["official_rollouts"] = os.path.abspath(args.official_out)
        print(f"官方格式的轨迹 → {args.official_out}（{len(rollouts)} 道题，交给官方 run_evaluate.py 判分）")
    want_first = args.first_pass == "yes" or (args.first_pass == "auto" and args.samples == 1)
    if want_first:
        # 每道题第一遍的完整轨迹，单独存成一份、登记进清单。接管式纠错读这一份：episodes.jsonl 是只追加的工作记录，
        # 没有签名，里面还可能留着别的配置的旧记录
        first_path = os.path.join(args.out, "first_pass.jsonl")
        seen = set()

        def first_rows():
            for row in iter_jsonl(ep_path):
                if current(row) and row["sample"] == 0 and not is_infra_failure(row) and row["task_id"] not in seen:
                    seen.add(row["task_id"])
                    yield row

        n_first = atomic_write_jsonl(first_path, first_rows())
        artifacts["first_pass.jsonl"] = first_path
        print(f"每题第一遍的轨迹 → {first_path}（{n_first} 条）")
    info = dict(meta, student_url=student_url, model_path=os.path.abspath(args.model_path) if args.model_path else "",
                weights=weights, served_model=served_name, index_docs=index_docs, index_id=index_id,
                n_tasks=len(tasks), n_episodes=len(rows), task_ids_list=[t["task_id"] for t in tasks],
                tasks_fp=fingerprint([task_fp[t["task_id"]] for t in tasks]), finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    commit_publish(args.out, info, artifacts)
    print(f"清单 → {os.path.join(args.out, 'run.json')}")


if __name__ == "__main__":
    main()
