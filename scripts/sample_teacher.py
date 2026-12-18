"""采老师轨迹：让模型在真实商品库上做题，判分，只留下合格的轨迹作为 SFT 数据。

    export LLM_BASE_URL=https://api.deepseek.com
    export LLM_API_KEY=你的密钥
    python3 sample_teacher.py --tasks ../data/tasks/tasks.train.clean.jsonl --task-ids ../data/pools/teacher.ids.txt \
        --out ../data/teacher --model deepseek-chat --attempts 2 --threads 8 \
        --embedding-model ../models/Qwen3-Embedding-0.6B

--policy oracle 不调用大模型，用"知道答案"的脚本策略空跑整个流程（产出的轨迹不能当训练数据）。

合格标准（方案 v1.1 第 4.1 节）：正常提交；判分为成功（报价正确）、正确拒绝或正确给出替代品；
推荐题要"找到过证据"，而且最终提交的那几件商品本身核验过；没有无效调用和重复调用；
每轮推理非空且不超过 --think-chars 个字符。

输出：
    episodes.jsonl   工作记录。每次尝试追加一行：题目编号、指纹、判分结果、完整轨迹。这是唯一的原始记录。
    sft.jsonl        成品：合格轨迹转成的训练样本，从 episodes.jsonl 生成。只有这一批题全部有了结果
                     （合格、用完尝试次数、或接口多次报错后放弃）才生成，一次性整体替换。
                     还有题没做完时不动这个文件，所以它要么是上一次完整的结果，要么是这一次完整的结果。
                     它丢了的话重跑一次即可恢复，不需要再调用模型。

续跑（以 episodes.jsonl 为准）：
    - 每条记录带题目指纹和采样配置指纹。题目内容或采样配置（策略、模型、提示词、工具定义）变了，旧记录不算数。
    - 是否合格每次都按现在的门槛重新判断，不沿用记录里存的结论：改了 --think-chars 之类的门槛后，
      旧轨迹会按新门槛重新筛。判分程序升级后，旧轨迹会用新版本重新判分。这两种情况都不需要重新调用模型。
    - 已有合格轨迹的题：完成。已用完 --attempts 次有效尝试的题：结束。
    - 接口报错（llm_error）的尝试不算有效尝试，这道题留作待重试。只要还有待重试的题，脚本以退出码 2 结束，
      重跑同一条命令即可。
    - 同一道题接口报错超过 --infra-retries 次后，不再自动重试（免得接口一直不通时白白空转）。
      这些题没有结果，所以不生成 sft.jsonl，原有的 sft.jsonl 保持不变，脚本以退出码 1 结束。
      接口恢复后加 --retry-infra 重跑，会重新尝试这些题；确实要放弃它们时加 --drop-infra-failed。

同一批数据的校验：给了 --task-ids 时，会对照清单旁边的 pools.json，确认每道题的内容和分池时一模一样。
题目文件改过而清单没有重新分的话会报错退出。
"""

import argparse
import collections
import json
import os
import sys
import threading
import types
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.pipeline import Interrupted, Partial  # noqa: E402
from shopsearch.pipeline import (EXIT_PENDING, BatchMismatch, FailFast, atomic_write_jsonl,  # noqa: E402
                                 bounded_map, check_pool_batch, fingerprint, read_jsonl, repair_jsonl_tail, task_fingerprint)
from shopsearch.prompts import from_native_message, system_rules, to_api_messages, to_native_messages  # noqa: E402
from shopsearch.metrics import score_is_current, title_sim_id  # noqa: E402
from shopsearch.reward import JUDGE_VERSION, score_trajectory  # noqa: E402
from shopsearch.rollout import Episode, run_episode, to_sft_sample  # noqa: E402
from shopsearch.rules import LexicalTitleSim  # noqa: E402
from shopsearch.scripted import OraclePolicy  # noqa: E402
from shopsearch.tools import TOOLS  # noqa: E402

GOOD = {"success", "refuse_ok", "partial_ok"}


def is_infra_failure(row: dict) -> bool:
    return str(row["episode"].get("stop_reason", "")).split(":")[0].strip() == "llm_error"


def accept(task: dict, ep, sc, think_chars: int) -> bool:
    is_recommend = task.get("expected_status", "recommend") == "recommend"
    return bool(ep.stop_reason == "finished" and sc.terminal_reason in GOOD
                and (not is_recommend or (sc.evidence_found and sc.final_grounded))
                and all(s.valid and not s.repeat for s in ep.steps)
                and bool(ep.thinks) and all(t.strip() for t in ep.thinks)
                and max((len(t) for t in ep.thinks), default=0) <= think_chars)


def score_record(sc, title_sim: str = "") -> dict:
    return {"total": sc.total, "terminal": sc.terminal, "reason": sc.terminal_reason,
            "step_rewards": sc.step_rewards, "phi": sc.phi, "evidence_found": sc.evidence_found,
            "final_grounded": sc.final_grounded, "traj_type": sc.traj_type, "judge_version": JUDGE_VERSION,
            "title_sim": title_sim}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--task-ids", default="", help="只做这个清单里的题（每行一个 task_id），例如分池得到的老师池")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["api", "oracle"], default="api")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--infra-retries", type=int, default=3, help="同一道题接口报错最多自动重试几次，超过就停止自动重试")
    ap.add_argument("--retry-infra", action="store_true", help="接口恢复后用：重新尝试那些因为接口多次报错而停下的题")
    ap.add_argument("--drop-infra-failed", action="store_true",
                    help="明确放弃那些接口多次报错的题，用其余的题生成 sft.jsonl")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0, metavar="N",
                    help="训练样本文件里正好放 N 条：按题目文件里的顺序取前 N 道合格的题。用于补充老师池凑整数。"
                         "这一批全部做完后合格的不足 N 条时不发布，报错退出")
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--max-tool-calls", type=int, default=12)
    ap.add_argument("--think-chars", type=int, default=1400, help="每轮推理的长度上限，约合 350 tokens")
    ap.add_argument("--embedding-model", default="")
    ap.add_argument("--tool-mode", choices=["native", "text"], default="native",
                    help="native：老师走接口的原生工具调用，结果转成 Qwen3 文本格式（默认）；"
                         "text：把工具清单写进系统提示，要求老师直接输出 Qwen3 文本格式")
    ap.add_argument("--accept-legacy", action="store_true",
                    help="把 episodes.jsonl 里没有指纹的旧记录当作有效（只在确认题目和配置没变过时使用）")
    ap.add_argument("--skip-batch-check", action="store_true",
                    help="不核对 --task-ids 清单与题目文件是否同一批（清单不是 assign_pools.py 分出来的时候才用）")
    args = ap.parse_args()

    for path in (args.tasks, args.task_ids):
        if path and not os.path.exists(path):
            sys.exit(f"找不到文件 {path}")
    tasks = read_jsonl(args.tasks)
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
        else:
            try:
                wanted = check_pool_batch(args.task_ids, all_by_id)
            except BatchMismatch as e:
                sys.exit(f"{e}\n（清单不是 assign_pools.py 分出来的、确认不需要这项检查时可加 --skip-batch-check）")
        if not wanted:
            sys.exit(f"清单 {args.task_ids} 是空的")
        wanted = set(wanted)
        tasks = [t for t in tasks if t["task_id"] in wanted]
    by_id = {t["task_id"]: t for t in tasks}
    task_fp = {tid: task_fingerprint(t) for tid, t in by_id.items()}
    # 采样配置的指纹：换了策略、模型、提示词或工具定义，旧轨迹就不能当成这一批的结果
    config = [args.policy, args.max_tool_calls, system_rules(args.max_tool_calls), TOOLS]
    if args.policy == "api":
        config += [args.model, args.tool_mode, args.temperature]
    config_fp = fingerprint(config)

    os.makedirs(args.out, exist_ok=True)
    ep_path, sft_path = os.path.join(args.out, "episodes.jsonl"), os.path.join(args.out, "sft.jsonl")

    client = SearchClient(args.server)
    judge_store = HttpProductStore(client)
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
    else:
        sim = LexicalTitleSim()
        print("注意：没有给 --embedding-model，判分用的是词重合度，不是官方口径。")
    score_lock = threading.Lock()        # 向量模型不能多线程同时用
    sim_name = title_sim_id(args.embedding_model)

    def current(row: dict) -> bool:
        """这条旧记录是不是这一批的：题目还在、题目内容没变、采样配置没变。"""
        tid = row.get("task_id")
        if tid not in by_id:
            return False
        if "task_fp" not in row:
            return args.accept_legacy
        return row["task_fp"] == task_fp[tid] and row.get("config_fp") == config_fp

    rescored = collections.Counter()

    def judge(row: dict) -> bool:
        """按现在的判分程序和现在的门槛，判断这条记录里的轨迹是否合格。结论写回 row（只在内存里）。"""
        if "_ok" in row:
            return row["_ok"]
        task = by_id[row["task_id"]]
        ep = Episode.from_dict(row["episode"])
        if is_infra_failure(row):
            row["_ok"] = False
            return False
        if not score_is_current(row["score"], JUDGE_VERSION, sim_name):
            with score_lock:           # 判分程序升级过，或者这次用的相似度算法和当时不一样：重新判分
                sc = score_trajectory(task, ep.steps, ep.final, judge_store, sim)
            row["score"] = score_record(sc, sim_name)
            rescored["n"] += 1
        view = types.SimpleNamespace(terminal_reason=row["score"]["reason"],
                                     evidence_found=row["score"].get("evidence_found"),
                                     final_grounded=row["score"].get("final_grounded"))
        row["_ok"] = accept(task, ep, view, args.think_chars)
        return row["_ok"]

    cut = repair_jsonl_tail(ep_path)
    if cut:
        print(f"episodes.jsonl 的最后一行只写了一半（上次运行被强行中断），已截掉 {cut} 字节；那一次尝试会重做")

    def load_state():
        accepted, tried, infra, stale = {}, collections.Counter(), collections.Counter(), 0
        for row in read_jsonl(ep_path):
            if not current(row):
                stale += 1
                continue
            tid = row["task_id"]
            if is_infra_failure(row):
                infra[tid] += 1
            else:
                tried[tid] += 1
                if tid not in accepted and judge(row):
                    accepted[tid] = row
        return accepted, tried, infra, stale

    def publish_sft(accepted):
        rows = []
        for t in tasks:
            if args.max_samples and len(rows) >= args.max_samples:
                break                    # 多出来的合格题不进 SFT，生成 RL 候选池时会留在候选池里
            row = accepted.get(t["task_id"])
            if row is not None:
                sample = to_sft_sample(Episode.from_dict(row["episode"]))
                sample["task_fp"] = task_fp[t["task_id"]]      # 下游靠它确认样本和分池清单是同一批
                rows.append(sample)
        return atomic_write_jsonl(sft_path, rows)

    accepted, tried, infra, stale = load_state()
    if stale:
        print(f"episodes.jsonl 里有 {stale} 条记录不属于这一批（题目或采样配置不同，或题目不在清单里），不计入续跑"
              + ("" if args.accept_legacy else "；没有指纹的旧记录也算在内，确认仍然有效时可加 --accept-legacy"))
    if rescored["n"]:
        print(f"{rescored['n']} 条旧轨迹是用别的判分版本或别的相似度算法判的，已按现在的重新判分（没有调用模型）")

    def state_of(tid):
        if tid in accepted:
            return "accepted"
        if tried[tid] >= args.attempts:
            return "exhausted"
        if infra[tid] > args.infra_retries and not args.retry_infra:
            return "infra_blocked"       # 接口多次报错：没有结果，也不再自动重试
        return "todo"

    todo = [t for t in tasks if state_of(t["task_id"]) == "todo"]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(tasks)} 道题：已合格 {len(accepted)}，已用完尝试 {sum(state_of(t['task_id']) == 'exhausted' for t in tasks)}，"
          f"本次 {len(todo)}，策略 {args.policy}")

    chat = None
    if args.policy == "api":
        from shopsearch.llm import ChatClient
        chat = ChatClient(args.model, temperature=args.temperature, top_p=0.9, max_tokens=768)

    local = threading.local()
    stop = threading.Event()             # 按 Ctrl-C 后置位：正在做的题不再调用模型

    def work(task):
        if not hasattr(local, "store"):
            local.store = HttpProductStore(client)
        tid = task["task_id"]
        rows = []
        try:
            for attempt in range(tried[tid], args.attempts):
                if args.policy == "oracle":
                    llm = OraclePolicy(task)
                elif args.tool_mode == "native":
                    llm = lambda msgs: from_native_message(  # noqa: E731
                        chat.complete(to_native_messages(msgs, args.max_tool_calls), tools=TOOLS))
                else:
                    llm = lambda msgs: chat(to_api_messages(msgs))  # noqa: E731
                ep = run_episode(task, llm, client, local.store, max_tool_calls=args.max_tool_calls, should_stop=stop.is_set)
                with score_lock:
                    sc = score_trajectory(task, ep.steps, ep.final, local.store, sim)
                infra_failed = ep.stop_reason.split(":")[0].strip() == "llm_error"
                ok = (not infra_failed) and accept(task, ep, sc, args.think_chars)
                rows.append({
                    "task_id": tid, "task_fp": task_fp[tid], "config_fp": config_fp, "attempt": attempt, "accepted": ok,
                    "score": score_record(sc, sim_name), "episode": ep.to_dict()})
                if ok or infra_failed:       # 接口报错：这道题先停下，留给下次运行重试
                    break
        except BaseException as e:           # 后一次尝试出了错（搜索服务挂了、被中断）：前几次已经花了钱的记录要一起交回去
            if rows:
                raise Partial(rows, e)
            raise
        return rows

    t0 = time.time()
    guard = FailFast(limit=10)
    interrupted = False
    n_infra = 0
    if chat is not None:
        chat.stop = stop                 # 老师的接口客户端在重试之前、等待期间也看这个信号
    runner = bounded_map(work, todo, args.threads, stop=stop, grace=float(getattr(chat, "timeout", 50.0)) + 10.0)
    with open(ep_path, "a", encoding="utf-8") as fep:
        def record(rows):
            nonlocal n_infra
            for row in rows:
                fep.write(json.dumps(row, ensure_ascii=False) + "\n")
            fep.flush()
            failed = any(is_infra_failure(r) for r in rows)
            n_infra += failed
            guard.record(not failed)

        try:
            for task, rows, err in runner:
                if isinstance(err, Partial):     # 先把已经做完的那几次落盘，再处理它后面出的错
                    record(err.rows)
                    err = err.cause
                if isinstance(err, Interrupted):
                    continue
                if err is not None:      # 不是模型接口的问题（例如搜索服务挂了）：直接报出来
                    raise err
                record(rows)
                if guard.should_stop:
                    print(f"{guard.why}，停止。")
                    break
        except KeyboardInterrupt:
            interrupted = True
        finally:
            # 停下来的那一刻还有几道题刚好做完、没来得及取走：它们已经花了钱，一样写下来
            saved = [rows for _, rows, err in runner.leftover if err is None]
            saved += [err.rows for _, _, err in runner.leftover if isinstance(err, Partial)]
            for rows in saved:
                record(rows)
            os.fsync(fep.fileno())
        if interrupted:
            print(f"\n已中断：没有再发新请求，已完成的尝试都已写入 episodes.jsonl（包括中断时刚做完的 {len(saved)} 道题）。")

    # ---------------- 汇总（按 episodes.jsonl 里这一批的全部记录，不只是本次运行的）
    accepted, tried, infra, _ = load_state()
    by_kind = collections.defaultdict(collections.Counter)
    calls = collections.defaultdict(list)
    for row in read_jsonl(ep_path):
        if not current(row):
            continue
        task = by_id[row["task_id"]]
        kind = task.get("kind") or task.get("task_type")
        ep = row["episode"]
        outcome = row["score"]["reason"] if ep["stop_reason"] == "finished" else ep["stop_reason"].split(":")[0]
        by_kind[kind][f"结果:{outcome}"] += 1
    pending = []
    for t in tasks:
        tid = t["task_id"]
        kind = t.get("kind") or t.get("task_type")
        st = state_of(tid)
        by_kind[kind]["题数"] += 1
        by_kind[kind][st] += 1
        if st == "accepted":
            calls[kind].append(sum(1 for s in accepted[tid]["episode"]["steps"] if s["kind"] != "finish"))
        elif st == "todo":
            pending.append(tid)
    print(f"\n用时 {time.time() - t0:.0f}s")
    for kind in sorted(by_kind):
        c = by_kind[kind]
        cs = sorted(calls[kind])
        steps = f"，合格轨迹的工具调用次数 中位数 {cs[len(cs) // 2]} / 95 分位 {cs[int(0.95 * (len(cs) - 1))]} / 最多 {cs[-1]}" if cs else ""
        print(f"  {kind}: {c['题数']} 题，合格 {c['accepted']}（{c['accepted'] / max(1, c['题数']):.0%}）{steps}")
        print("      " + "，".join(f"{k[3:]} {v}" for k, v in sorted(c.items()) if k.startswith("结果:")))
    if chat:
        print("token 用量：", chat.usage)
    blocked = [t["task_id"] for t in tasks if state_of(t["task_id"]) == "infra_blocked"]
    if interrupted or (pending and not args.limit) or (args.limit and n_infra):
        print(f"还有 {len(pending)} 道题没做完（本次接口报错 {n_infra} 道{'，被中断' if interrupted else ''}）。"
              f"训练样本文件 {os.path.basename(sft_path)} 保持不变。重跑同一条命令会接着做，已完成的不会重复花钱。")
        sys.exit(EXIT_PENDING)
    if blocked and not args.drop_infra_failed:
        # 这些题不是"老师做不出来"，而是根本没拿到模型的回复。把它们当成有了结果去发布，
        # 接口整体不通时就会发布出一个空的训练样本文件，把上一次完整的结果盖掉。
        print(f"有 {len(blocked)} 道题接口报错超过 {args.infra_retries} 次，已停止自动重试（例如 {blocked[:3]}）。")
        print(f"这些题没有结果，所以不生成训练样本，{os.path.basename(sft_path)} 保持不变。")
        print("接口恢复后加 --retry-infra 重跑同一条命令；确实要放弃这些题时加 --drop-infra-failed。")
        sys.exit(1)
    if args.max_samples and not pending and len(accepted) < args.max_samples:
        print(f"这一批题全部做完了，合格 {len(accepted)} 条，不足 --max-samples 要求的 {args.max_samples} 条。"
              f"{os.path.basename(sft_path)} 保持不变。扩大题目清单后重跑。")
        sys.exit(1)
    n_sft = publish_sft(accepted)
    if args.max_samples and len(accepted) > n_sft:
        print(f"合格 {len(accepted)} 条，按 --max-samples 只取题目文件顺序里的前 {n_sft} 条。")
    scope = "试跑，只含目前做完的题" if pending else "这一批题全部有了结果"
    dropped_note = f"；明确放弃了 {len(blocked)} 道接口报错的题" if blocked else ""
    print(f"训练样本 {n_sft} 条 → {sft_path}（{scope}{dropped_note}；从 episodes.jsonl 生成）")


if __name__ == "__main__":
    main()
