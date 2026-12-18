"""接管式纠错（方案 v1.1 第 4.2 节）：小模型做错的题，由老师从出错的地方接手做完，产出第二阶段的训练样本。

前一步：先用 eval_student.py 让第一阶段的小模型在新题池上做一遍，得到它的做题记录。
    python3 scripts/eval_student.py --tasks data/tasks/tasks.train.clean.jsonl --task-ids data/pools/new.ids.txt \\
        --out runs/e1a/new_pool --model e1a --model-path runs/e1a/epoch_N --student-url http://127.0.0.1:8000/v1 \\
        --embedding-model models/Qwen3-Embedding-0.6B
这一步：
    python3 scripts/takeover.py --tasks data/tasks/tasks.train.clean.jsonl --student-episodes runs/e1a/new_pool \\
        --out data/takeover --model deepseek-chat --embedding-model models/Qwen3-Embedding-0.6B

做法：
  1. 从小模型的记录里挑出做错的（没提交，或提交了但判分不是成功）。每道题只看第一遍。
     读的是评测发布的 first_pass.jsonl（每道题第一遍的完整轨迹），它登记在清单 run.json 里，用之前核对 SHA-256，
     并且清单里的每道题都必须有记录。不直接读 episodes.jsonl：那是只追加的工作记录，没有签名，
     同一个目录先后跑过两个模型时，旧模型的记录还留在里面，会把旧模型做错的题拿来给新模型纠错。
  2. 定接管点：有程序能识别的错误（无效调用、重复调用）时，在第一个错误之后接手；没有明显错误但最后答错时，
     在提交之前接手；并且至少给老师留 4 次工具调用（rollout.choose_takeover_step）。
  3. 把到接管点为止的对话原样交给老师，让它接着做完。环境状态靠原样重放小模型的那几步来恢复。
  4. 只留下最后判分通过、而且老师自己的步骤没有毛病的轨迹（标准与第一阶段相同，但只检查老师写的那几步）。

训练样本里，小模型自己走的那几步不计入损失，只有老师接手之后的步骤计入：小模型的错误留在输入里让它看到
"局面已经搞砸了"，但不作为学习目标，否则等于教它再错一次。

输出：
    episodes.jsonl   工作记录，每次接管尝试一行。
    sft.jsonl        成品，全部做完才生成，一次性整体替换。可以和第一阶段的样本一起交给 train_sft.py（--replay）。
续跑、接口报错的处理、退出码都与 sample_teacher.py 相同：还有没做完的以退出码 2 结束，重跑同一条命令即可；
接口多次报错停止重试时以退出码 1 结束，恢复后加 --retry-infra。

--policy oracle 不调用大模型，用"知道答案"的脚本扮演老师，在本机检查流程。
"""

import argparse
import collections
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.metrics import (GOOD, is_infra_failure, is_success, score_is_current, score_to_dict,  # noqa: E402
                                stop_kind, title_sim_id)
from shopsearch.pipeline import (EXIT_PENDING, BatchMismatch, FailFast, atomic_write_jsonl, bounded_map,  # noqa: E402
                                 exclusive_lock, fingerprint, iter_jsonl, jsonl_from_bytes, read_jsonl, read_verified, repair_jsonl_tail, stratified_head,
                                 task_fingerprint)
from shopsearch.pipeline import Interrupted, Partial  # noqa: E402
from shopsearch.prompts import from_native_message, system_rules, to_api_messages, to_native_messages  # noqa: E402
from shopsearch.reward import JUDGE_VERSION, score_trajectory  # noqa: E402
from shopsearch.rollout import Episode, ReplayError, choose_takeover_step, continue_episode, to_sft_sample  # noqa: E402
from shopsearch.rules import LexicalTitleSim  # noqa: E402
from shopsearch.scripted import OraclePolicy  # noqa: E402
from shopsearch.tools import TOOLS  # noqa: E402


def accept(task: dict, ep: Episode, score: dict, think_chars: int) -> bool:
    """接管后的轨迹是否合格。小模型走的那几步允许有错（这正是要纠正的），只检查老师写的部分。"""
    k = ep.takeover_step or 0
    steps, thinks = ep.steps[k:], ep.thinks[k:]
    is_recommend = task.get("expected_status", "recommend") == "recommend"
    return bool(ep.stop_reason == "finished" and score["reason"] in GOOD and renders(ep.messages) and not mentions_takeover(ep)
                and (not is_recommend or (score.get("evidence_found") and score.get("final_grounded")))
                and steps and all(s.valid and not s.repeat for s in steps)
                and len(thinks) == len(steps) and all(t.strip() for t in thinks)
                and max(len(t) for t in thinks) <= think_chars)


# 只给老师看的说明。它们加在老师的系统提示词后面，不出现在训练样本里：样本里的系统提示词仍是标准的那一份。
# 所以老师写的推理里不能提到"前一个助手""审核"之类的字眼（见 mentions_takeover）：那些话在样本里没有来由。
TEACHER_NOTES = {
    "none": "",
    "verify": ("Note for this conversation: you are continuing a conversation that another assistant started. Its earlier reasoning "
               "and conclusions may be wrong. Before you give the final answer, check every requirement of the user yourself against "
               "the tool results (title, attributes, SKU options, price, shop, services). If something does not match or has not "
               "been checked, keep using the tools instead of finishing. Write your reasoning as your own; do not mention this note "
               "or another assistant."),
    "wrong": ("Note for this conversation: you are continuing a conversation that another assistant started. A reviewer has "
              "determined that the final answer it was about to give is NOT correct: it fails at least one of the user's requirements, "
              "or it uses the wrong status. Work out what is wrong by checking the user's requirements against the tool results, "
              "then keep using the tools until you can give a correct final answer. Write your reasoning as your own; do not mention "
              "this note, the reviewer or another assistant."),
}
_TAKEOVER_WORDS = ("previous assistant", "another assistant", "other assistant", "earlier assistant", "reviewer", "this note",
                   "the note", "taking over", "took over", "take over")


def with_note(native_messages: list, note: str) -> list:
    if not note:
        return native_messages
    head = dict(native_messages[0], content=native_messages[0]["content"] + "\n\n" + note)
    return [head] + native_messages[1:]


def mentions_takeover(ep: Episode) -> bool:
    """老师写的推理或最终说明里有没有提到"前一个助手""审核"之类的字眼。"""
    k = ep.takeover_step or 0
    texts = [t for t in ep.thinks[k:]] + [str((ep.final or {}).get("explanation") or "")]
    return any(w in t.lower() for t in texts for w in _TAKEOVER_WORDS)


def renders(messages: list) -> bool:
    """这局对话能不能拼成合法的训练文本（正文里没有对话控制符）。老师自己搜出带控制符的商品时也会不合格。"""
    from shopsearch.sft_data import SampleError, render_chatml
    try:
        render_chatml(messages)
        return True
    except (SampleError, KeyError, TypeError):
        return False


def takeover_reason(ep: Episode, k: int) -> str:
    if k == 0:
        return "从头重做"
    if any((not s.valid) or s.repeat for s in ep.steps[:k]):
        return "明显错误之后"
    return "提交之前"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--student-episodes", required=True,
                    help="eval_student.py 的输出目录（或其中的 episodes.jsonl）。读的是它发布并签过名的 first_pass.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["api", "oracle"], default="api")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--tool-mode", choices=["native", "text"], default="native")
    ap.add_argument("--attempts", type=int, default=2, help="每条做错的轨迹最多让老师接管几次")
    ap.add_argument("--min-remaining", type=int, default=4, help="至少给老师留几次工具调用")
    ap.add_argument("--takeover-point", choices=["auto", "early"], default="auto",
                    help="没有明显错误、只是最后答错的轨迹从哪里接手。auto：提交之前；early：只留小模型的第一步")
    ap.add_argument("--teacher-note", choices=sorted(TEACHER_NOTES), default="none",
                    help="只给老师看的一段说明（加在老师的系统提示词后面，不进训练样本）。none：不加；"
                         "verify：提醒它自己核对每个条件，不要照搬前面的结论；wrong：告诉它前面那个助手要交的答案是错的")
    ap.add_argument("--think-chars", type=int, default=1400)
    ap.add_argument("--max-tool-calls", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=0, help="训练样本最多取多少条（按题目文件顺序取前 N 条合格的）；0 表示全要")
    ap.add_argument("--limit", type=int, default=0, help="只处理 N 条做错的轨迹：按题型分层取，各题型的数量和它在做错的题里的占比成比例")
    ap.add_argument("--infra-retries", type=int, default=3)
    ap.add_argument("--retry-infra", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--server", default="http://127.0.0.1:5631")
    ap.add_argument("--embedding-model", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    try:
        lock = exclusive_lock(args.out)          # 同一个输出目录同一时刻只允许一个进程
    except BatchMismatch as e:
        sys.exit(str(e))
    try:
        run(args)
    finally:
        lock.close()


def run(args):
    for path in (args.tasks, args.student_episodes):
        if not os.path.exists(path):
            sys.exit(f"找不到 {path}")
    by_id = {t["task_id"]: t for t in read_jsonl(args.tasks)}
    task_fp = {tid: task_fingerprint(t) for tid, t in by_id.items()}

    client = SearchClient(args.server)
    judge_store = HttpProductStore(client)
    if args.embedding_model:
        from shopsearch.rules import EmbeddingTitleSim
        sim = EmbeddingTitleSim(args.embedding_model)
    else:
        sim = LexicalTitleSim()
        print("注意：没有给 --embedding-model，判分用的是词重合度，不是官方口径。")
    score_lock = threading.Lock()
    sim_name = title_sim_id(args.embedding_model)

    # ---------------- 1. 小模型的记录：按清单取第一遍，挑出做错的
    # --student-episodes 可以给评测的输出目录，也可以给目录里的 episodes.jsonl（只用来定位目录）。
    # 真正读的是清单里登记、核对过 SHA-256 的 first_pass.jsonl
    student_dir = args.student_episodes if os.path.isdir(args.student_episodes) else os.path.dirname(os.path.abspath(args.student_episodes))
    try:
        manifest, blobs = read_verified(student_dir, need=["first_pass.jsonl"])
    except BatchMismatch as e:
        sys.exit(f"{e}\n（接管要读评测发布的 first_pass.jsonl，也就是每题第一遍的轨迹。评测时每题做多遍的话，要加 --first-pass yes 才会生成它。）")
    # 解析的就是刚才验过签的那份字节，不再按路径重新打开文件（两步之间文件可能被另一次评测换掉）
    first_rows = jsonl_from_bytes(blobs.pop("first_pass.jsonl"), os.path.join(student_dir, "first_pass.jsonl"))
    if manifest.get("policy") == "student" and not manifest.get("model"):
        sys.exit("清单里没有模型名，不像是 eval_student.py 写的。")
    wanted = [tid for tid in manifest.get("task_ids_list") or []]
    unknown = [tid for tid in wanted if tid not in by_id]
    if not wanted or unknown:
        sys.exit(f"小模型那次评测的题目里有 {len(unknown)} 道不在 --tasks 给的题目文件里（例如 {unknown[:3]}），或者清单是空的：两边不是同一批题。")
    student, n_other, n_infra_student = {}, 0, 0
    for row in first_rows:
        tid = row.get("task_id")
        if (tid not in by_id or row.get("task_fp") != task_fp[tid] or row.get("config_fp") != manifest["config_fp"]
                or row.get("sample") != 0):
            n_other += 1                 # 别的做题配置（旧模型）、别的遍、或者题目内容和现在的不一样
            continue
        if is_infra_failure(row):
            n_infra_student += 1
            continue
        student.setdefault(tid, row)
    del first_rows
    missing = [tid for tid in wanted if tid not in student]
    if missing:
        sys.exit(f"清单说这次评测做了 {len(wanted)} 道题，但其中 {len(missing)} 道在 first_pass.jsonl 里找不到当前配置的记录"
                 f"（例如 {missing[:3]}）。多半是题目文件在评测之后改过。重新跑一遍 eval_student.py。")
    student = {tid: student[tid] for tid in wanted}
    print(f"小模型的记录：{manifest.get('policy')} {manifest.get('model') or ''}，{len(wanted)} 道题"
          + ("（试跑，只是一部分题）" if manifest.get("partial") else ""))
    for row in student.values():         # 判分程序升级过的话，先按现在的版本重新判分
        if not score_is_current(row["score"], JUDGE_VERSION, sim_name):
            ep = Episode.from_dict(row["episode"])
            row["score"] = score_to_dict(score_trajectory(by_id[row["task_id"]], ep.steps, ep.final, judge_store, sim),
                                         JUDGE_VERSION, sim_name)
    failed = [tid for tid in by_id if tid in student and not is_success(student[tid])]     # 按题目文件里的顺序
    # 小模型已经把上下文写满的轨迹不接管：老师接着写只会更长，成品超过训练的长度上限会被整条跳过，白花接口费
    overflow = [tid for tid in failed if stop_kind(student[tid]) == "context_overflow"]
    # 对话里出现了对话控制符的（例如某个商品的标题里带 <|im_end|>）也不接管：老师走的是聊天接口，照样能做完，
    # 但成品拼不成合法的训练文本，train_sft.py 读到它会整个停下，白花接口费
    overflow += [tid for tid in failed if stop_kind(student[tid]) == "control_token" or not renders(student[tid]["episode"]["messages"])]
    failed = [tid for tid in failed if tid not in set(overflow)]
    if overflow:
        print(f"其中 {len(overflow)} 道是上下文放不下、或者对话里出现了对话控制符而失败的，不做接管")
    print(f"小模型做了 {len(student)} 道题，做对 {len(student) - len(failed) - len(overflow)}，做错 {len(failed) + len(overflow)}"
          + (f"；另有 {n_other} 条记录对不上题目文件、{n_infra_student} 条是推理服务出错，没有使用" if n_other or n_infra_student else ""))
    if args.limit:
        # 做错的题是按题目文件的顺序排的，而文件按题型排：直接取前 N 条只会取到排在前面的几种题型
        failed = stratified_head(failed, args.limit, lambda tid: by_id[tid].get("kind") or by_id[tid].get("task_type"))
    student_ep = {tid: Episode.from_dict(student[tid]["episode"]) for tid in failed}
    student_fp = {tid: fingerprint(student[tid]["episode"]["messages"]) for tid in failed}
    takeover_at = {tid: choose_takeover_step(student_ep[tid], args.max_tool_calls, args.min_remaining, args.takeover_point)
                   for tid in failed}
    note = TEACHER_NOTES[args.teacher_note]

    config = [args.policy, args.max_tool_calls, system_rules(args.max_tool_calls), TOOLS, args.min_remaining]
    if args.takeover_point != "auto" or note:      # 默认设置下指纹不变，早先的记录仍然认
        config += [args.takeover_point, note]
    if args.policy == "api":
        config += [args.model, args.tool_mode, args.temperature]
    config_fp = fingerprint(config)
    os.makedirs(args.out, exist_ok=True)
    ep_path, sft_path = os.path.join(args.out, "episodes.jsonl"), os.path.join(args.out, "sft.jsonl")

    def current(row: dict) -> bool:
        tid = row.get("task_id")
        return (tid in student_fp and row.get("task_fp") == task_fp[tid] and row.get("student_fp") == student_fp[tid]
                and row.get("config_fp") == config_fp)

    def judged(row: dict) -> bool:
        """按现在的判分程序和门槛，这次接管是否合格。"""
        if "_ok" not in row:
            if row.get("status") != "ok" or is_infra_failure(row):
                row["_ok"] = False
            else:
                ep = Episode.from_dict(row["episode"])
                if not score_is_current(row["score"], JUDGE_VERSION, sim_name):
                    with score_lock:
                        row["score"] = score_to_dict(
                            score_trajectory(by_id[row["task_id"]], ep.steps, ep.final, judge_store, sim), JUDGE_VERSION, sim_name)
                row["_ok"] = accept(by_id[row["task_id"]], ep, row["score"], args.think_chars)
        return row["_ok"]

    cut = repair_jsonl_tail(ep_path)
    if cut:
        print(f"episodes.jsonl 的最后一行只写了一半（上次运行被强行中断），已截掉 {cut} 字节；那一条会重做")

    def load_state():
        accepted, tried, infra, broken = {}, collections.Counter(), collections.Counter(), set()
        for row in iter_jsonl(ep_path):
            if not current(row):
                continue
            tid = row["task_id"]
            if row.get("status") == "replay_failed":
                broken.add(tid)
            elif is_infra_failure(row):
                infra[tid] += 1
            else:
                tried[tid] += 1
                if tid not in accepted and judged(row):
                    accepted[tid] = row
        return accepted, tried, infra, broken

    accepted, tried, infra, broken = load_state()

    def state_of(tid):
        if tid in accepted:
            return "accepted"
        if tid in broken:
            return "replay_failed"           # 环境重放对不上（商品库或索引变了）：这条记录用不了，重试也没用
        if tried[tid] >= args.attempts:
            return "exhausted"
        if infra[tid] > args.infra_retries and not args.retry_infra:
            return "infra_blocked"
        return "todo"

    todo = [tid for tid in failed if state_of(tid) == "todo"]
    print(f"要接管 {len(failed)} 条：已合格 {len(accepted)}，已用完尝试 {sum(state_of(t) == 'exhausted' for t in failed)}，"
          f"本次 {len(todo)}，老师 {args.policy}" + (f"（{args.model}）" if args.policy == "api" else ""))

    chat = None
    if args.policy == "api" and todo:
        from shopsearch.llm import ChatClient
        chat = ChatClient(args.model, temperature=args.temperature, top_p=0.9, max_tokens=768)
    local = threading.local()

    stop = threading.Event()                 # 按 Ctrl-C 后置位：正在做的不再调用模型

    def work(tid):
        if not hasattr(local, "store"):
            local.store = HttpProductStore(client)
        task, k = by_id[tid], takeover_at[tid]
        base = {"task_id": tid, "task_fp": task_fp[tid], "student_fp": student_fp[tid], "config_fp": config_fp, "takeover_step": k}
        rows = []
        try:
            for attempt in range(tried[tid], args.attempts):
                if args.policy == "oracle":
                    teacher = OraclePolicy(task)
                elif args.tool_mode == "native":
                    teacher = lambda msgs: from_native_message(  # noqa: E731
                        chat.complete(with_note(to_native_messages(msgs, args.max_tool_calls), note), tools=TOOLS))
                else:
                    teacher = lambda msgs: chat(with_note(to_api_messages(msgs), note))  # noqa: E731
                try:
                    ep = continue_episode(student_ep[tid], k, teacher, client, local.store, max_tool_calls=args.max_tool_calls,
                                          should_stop=stop.is_set)
                except ReplayError as e:     # 只接这一种。搜索服务出错等别的异常照常往上抛，中断这次运行，修好后重跑
                    rows.append(dict(base, attempt=attempt, status="replay_failed", error=str(e), accepted=False))
                    break
                with score_lock:
                    score = score_to_dict(score_trajectory(task, ep.steps, ep.final, local.store, sim), JUDGE_VERSION, sim_name)
                row = dict(base, attempt=attempt, status="ok", score=score, episode=ep.to_dict())
                row["accepted"] = (not is_infra_failure(row)) and accept(task, ep, score, args.think_chars)
                rows.append(row)
                if row["accepted"] or is_infra_failure(row):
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
        chat.stop = stop                         # 老师的接口客户端在重试之前、等待期间也看这个信号
    grace = float(getattr(chat, "timeout", 50.0)) + 10.0
    runner = bounded_map(work, todo, args.threads, stop=stop, grace=grace)
    with open(ep_path, "a", encoding="utf-8") as fep:
        def record(rows):
            nonlocal n_infra
            for row in rows:
                fep.write(json.dumps(row, ensure_ascii=False) + "\n")
            fep.flush()
            bad = any(r.get("status") == "ok" and is_infra_failure(r) for r in rows)
            n_infra += bad
            guard.record(not bad)

        try:
            for tid, rows, err in runner:
                if isinstance(err, Partial):     # 先把已经做完的那几次落盘，再处理它后面出的错
                    record(err.rows)
                    err = err.cause
                if isinstance(err, Interrupted):
                    continue
                if err is not None:
                    raise err
                record(rows)
                if guard.should_stop:
                    print(f"{guard.why}，停止。")
                    break
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n正在等已经发出去的请求回来（最多 {grace:.0f} 秒；再按一次 Ctrl-C 立刻退出）……", flush=True)
        finally:
            saved = [rows for _, rows, err in runner.leftover if err is None]
            saved += [err.rows for _, _, err in runner.leftover if isinstance(err, Partial)]
            for rows in saved:
                record(rows)
            os.fsync(fep.fileno())
        if interrupted:
            print(f"\n已中断：没有再发新请求，已完成的尝试都已写入 episodes.jsonl（包括中断时刚做完的 {len(saved)} 条）。")

    # ---------------- 汇总
    accepted, tried, infra, broken = load_state()
    states = collections.Counter(state_of(tid) for tid in failed)
    by_kind = collections.defaultdict(collections.Counter)
    by_reason = collections.defaultdict(collections.Counter)
    for tid in failed:
        kind = by_id[tid].get("kind") or by_id[tid].get("task_type")
        reason = takeover_reason(student_ep[tid], takeover_at[tid])
        ok = tid in accepted
        by_kind[kind]["n"] += 1
        by_kind[kind]["ok"] += ok
        by_reason[reason]["n"] += 1
        by_reason[reason]["ok"] += ok
    print(f"\n用时 {time.time() - t0:.0f}s")
    for title, table in (("按题型", by_kind), ("按接管位置", by_reason)):
        print(f"  {title}：" + "，".join(f"{k} {c['ok']}/{c['n']}" for k, c in sorted(table.items())))
    if states["replay_failed"]:
        print(f"  有 {states['replay_failed']} 条记录重放时环境返回对不上，已跳过（商品库或搜索索引和小模型做题时不一样了）")
    if chat:
        print("token 用量：", chat.usage)
    pending = [tid for tid in failed if state_of(tid) == "todo"]
    blocked = [tid for tid in failed if state_of(tid) == "infra_blocked"]
    if interrupted or pending:
        print(f"还有 {len(pending)} 条没做完（本次接口报错 {n_infra} 条{'，被中断' if interrupted else ''}）。"
              f"训练样本文件 {os.path.basename(sft_path)} 保持不变。重跑同一条命令会接着做。")
        sys.exit(EXIT_PENDING)
    if blocked:
        print(f"有 {len(blocked)} 条接口报错超过 {args.infra_retries} 次，已停止自动重试（例如 {blocked[:3]}）。"
              f"{os.path.basename(sft_path)} 保持不变。接口恢复后加 --retry-infra 重跑。")
        sys.exit(1)
    rows = []
    for tid in failed:                       # failed 已经是题目文件里的顺序
        if args.max_samples and len(rows) >= args.max_samples:
            break
        if tid in accepted:
            sample = to_sft_sample(Episode.from_dict(accepted[tid]["episode"]))
            sample["task_fp"] = task_fp[tid]
            rows.append(sample)
    n = atomic_write_jsonl(sft_path, rows)
    note = f"（合格 {len(accepted)} 条，按 --max-samples 取前 {n} 条）" if len(accepted) > n else ""
    print(f"训练样本 {n} 条 → {sft_path}{note}" + ("；只处理了 %d 条做错的轨迹（按题型分层取）" % args.limit if args.limit else ""))


if __name__ == "__main__":
    main()
