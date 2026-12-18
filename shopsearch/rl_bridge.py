"""把我们的环境和判分接到 RL 训练框架（verl-tool）上所需要的全部逻辑。纯 Python，不依赖 verl 和 torch。

verl-tool 一侧的两个文件（rl/verl_tool_ext/ 下的工具和奖励管理器）只是薄薄的外壳，真正的逻辑都在这里，
所以能在本机不装框架的情况下测试，换框架时也只需要重写外壳。

verl-tool 的多轮采样是这样工作的（读自它的 agent_loop/verltool_agent_loop.py，提交 383d4b1）：
  1. 模型续写，写到 "</tool_call>"（配置的动作结束符）就停。
  2. 框架把这一轮的文本发给工具服务，工具服务返回（观察文本, 是否结束, 动作是否有效）。
  3. 框架把 "<|im_end|>\\n<|im_start|>user\\n" + 观察文本 + "<|im_end|>\\n<|im_start|>assistant\\n" 接在后面
     （需要打开 enable_mtrl，角色设为 user），再让模型写下一轮。
  4. 工具说结束、模型没写出动作结束符、或长度用完时，这条轨迹结束。
所以只要观察文本是 "<tool_response>\\n...\\n</tool_response>"，模型在 RL 里看到的对话就和 SFT 训练文本、
评测时的文本逐字相同。

和我们自己的做题循环（rollout.run_episode）有一处不同：模型某一轮没有写出完整的 <tool_call>...</tool_call> 时，
我们的循环会回一条报错让它继续，verl-tool 则直接结束这条轨迹。这里把这种轮记成一次无效调用，轨迹按"没有提交"判分。

框架那一侧有两件事会破坏"一轮只执行一次"和"模型的错才扣分"，这里都要挡住：
  - 框架的工具请求超时后会把同一个请求再发一遍（默认重试 1 次），路由层转发失败也会重发。第一遍可能其实已经执行了，
    只是回复丢了。所以每个请求带上"这是第几轮"（框架那边要打一行补丁，见 rl/install_into_verl_tool.py），
    同一轮再来时原样返回上次的结果，不再执行。
  - 搜索服务出错、请求最终超时，框架都会返回一条"轨迹结束、动作无效"的记录，看起来和模型写错了一模一样。
    这里给这类记录打上 infra_error 标记，判分时整条轨迹标成 infra_failed，不给分也不罚分，由优势估计把它从训练里剔除。
"""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, Optional, Sequence

from .parsing import parse_turn
from .prompts import initial_messages, to_api_messages
from .tools import ShopSession, StepRecord

ACTION_STOP = "</tool_call>"


# ---------------------------------------------------------------- 训练数据的一行

def prompt_messages(task: dict, max_tool_calls: int = 12) -> list[dict]:
    """交给框架的初始对话。工具清单已经拼进系统消息的正文，框架套对话模板时不要再传 tools，
    这样渲染出来的文本和 sft_data.render_chatml 的结果相同。"""
    return to_api_messages(initial_messages(task, max_tool_calls))


def task_to_extra_info(task: dict, index: int = 0) -> dict:
    """题目随每条样本带给工具服务和奖励管理器。整道题存成一个 JSON 字符串：
    题目里的判分条件是嵌套结构，各题的字段不一样，直接存进 parquet 会被强行对齐成同一种结构而走样。"""
    return {"index": index, "task_id": task.get("task_id"), "kind": task.get("kind") or task.get("task_type"),
            "task_json": json.dumps(task, ensure_ascii=False)}


def task_from_extra(extra: dict) -> dict:
    if not extra or "task_json" not in extra:
        raise ValueError("样本的 extra_info 里没有 task_json，不是 export_rl_data.py 导出的数据")
    return json.loads(extra["task_json"])


# ---------------------------------------------------------------- 工具服务一侧

def infra_obs(kind: str, detail: str = "") -> dict:
    """基础设施出错时返回给框架的"观察"：不给模型看任何文字，只带一个结构化的标记。"""
    return {"obs": "", "infra_error": kind, "infra_detail": str(detail)[:300]}


class _Slot:
    """一条轨迹在工具服务里的全部状态。"""

    def __init__(self, session: ShopSession):
        self.session = session
        self.lock = threading.Lock()         # 同一条轨迹的请求一个一个处理
        self.busy = 0                        # 正在处理或排队的请求数；不为 0 时不能回收
        self.close_requested = False         # 忙的时候收到了"轨迹结束"的通知：等最后一个请求处理完再删
        self.last_seen = time.monotonic()
        self.history: dict[int, tuple] = {}  # 轮次 → (动作原文, 当时返回的结果)。条数不会超过一局的轮数上限
        self.failed: Optional[dict] = None   # 出过基础设施错误：这条轨迹到此为止

    @property
    def last_action(self) -> Optional[str]:
        return self.history[max(self.history)][0] if self.history else None

    @property
    def last_result(self) -> Optional[tuple]:
        return self.history[max(self.history)][1] if self.history else None


class ShopToolCore:
    """每条轨迹一个 ShopSession，按轨迹编号保存。verl-tool 的工具类把每次动作转给 act()。

    turn 是框架告诉我们的"这是这条轨迹的第几轮"（从 0 数起）。有了它才能分清"同一个请求被重发"和
    "模型又写了一遍同样的调用"：前者原样返回上次的结果，后者是一次真的重复调用，照常执行、照常记为重复。
    每一轮的请求和结果都留着，所以迟到的重发（后面的轮都执行过了，前面某一轮的请求才又到）也能原样回答，
    不会影响这条轨迹继续往下走。
    不传 turn（框架没打补丁、或者单元测试直接调用）时无法去重，每个请求都执行。

    会话不会无限堆积：轨迹结束后框架会来清理（close）；万一清理请求丢了，空闲超过 idle_ttl 秒的会话会被回收，
    总数到了 max_sessions 时从最久没动的开始回收；全都在忙、一个也回收不了时，新轨迹得到"过载"的故障标记，
    总数不会超过上限。正在处理请求的会话不回收，这时收到的清理通知会记在会话上，等它处理完再删。
    """

    def __init__(self, client, store_factory: Callable[[], object], max_tool_calls: int = 12,
                 idle_ttl: float = 1800.0, max_sessions: int = 4096, clock: Callable[[], float] = time.monotonic):
        self.client = client
        self.store_factory = store_factory
        self.max_tool_calls = max_tool_calls
        self.idle_ttl = idle_ttl
        self.max_sessions = max_sessions
        self.clock = clock
        self.sessions: dict[str, _Slot] = {}
        self._lock = threading.Lock()        # 只护着 sessions 这张表
        self.stats = {"created": 0, "replayed": 0, "infra_errors": 0, "evicted_idle": 0, "evicted_overflow": 0,
                      "closed": 0, "overloaded": 0}

    # ---- 会话表

    def _sweep(self) -> None:
        """调用时必须已经拿到 self._lock。"""
        now = self.clock()
        for tid in [t for t, s in self.sessions.items() if not s.busy and now - s.last_seen > self.idle_ttl]:
            del self.sessions[tid]
            self.stats["evicted_idle"] += 1
        if len(self.sessions) >= self.max_sessions:
            idle = sorted((s.last_seen, t) for t, s in self.sessions.items() if not s.busy)
            for _, tid in idle[: len(self.sessions) - self.max_sessions + 1]:
                del self.sessions[tid]
                self.stats["evicted_overflow"] += 1

    def _acquire(self, trajectory_id: str, turn: Optional[int]):
        """返回这条轨迹的会话；会话丢了返回 "session_lost"，装不下了返回 "overloaded"。"""
        with self._lock:
            slot = self.sessions.get(trajectory_id)
            if slot is None:
                if turn is not None and turn > 0:
                    return "session_lost"    # 不是第一轮却没有会话：服务重启过，或者被回收了
                self._sweep()
                if len(self.sessions) >= self.max_sessions:
                    self.stats["overloaded"] += 1
                    return "overloaded"      # 全都在忙，一个也回收不了
                slot = self.sessions[trajectory_id] = _Slot(
                    ShopSession(self.client, self.store_factory(), max_tool_calls=self.max_tool_calls))
                self.stats["created"] += 1
            slot.busy += 1
            slot.last_seen = self.clock()
            return slot

    def _release(self, trajectory_id: str, slot: _Slot) -> None:
        with self._lock:
            slot.busy -= 1
            slot.last_seen = self.clock()
            if slot.close_requested and not slot.busy and self.sessions.get(trajectory_id) is slot:
                del self.sessions[trajectory_id]
                self.stats["closed"] += 1

    def close(self, trajectory_id: str) -> None:
        """框架通知这条轨迹结束了。正在处理请求时先记下，等最后一个请求处理完再删。"""
        with self._lock:
            slot = self.sessions.get(trajectory_id)
            if slot is None:
                return
            if slot.busy:
                slot.close_requested = True
            else:
                del self.sessions[trajectory_id]
                self.stats["closed"] += 1

    # ---- 执行一轮

    def _fail(self, slot: Optional[_Slot], kind: str, detail: str = "") -> tuple[dict, bool, bool]:
        """slot 不为空时，这条轨迹从此作废；只想拒绝这一个请求、不影响轨迹时传 None。"""
        self.stats["infra_errors"] += 1
        info = infra_obs(kind, detail)
        if slot is not None:
            slot.failed = info
        return info, True, False

    def act(self, trajectory_id: str, action: str, turn: Optional[int] = None) -> tuple[dict, bool, bool]:
        """执行模型写的一轮。返回（观察, 是否结束, 动作是否有效）。

        观察是一个字典：obs 是给模型看的文本，其余字段原样留在框架的交互记录里，奖励管理器靠它们判分。
        带 infra_error 的观察表示这一轮没有正常执行（不是模型的错），这条轨迹到此结束。
        """
        from .client import SearchServiceError

        if turn is not None and (isinstance(turn, bool) or not isinstance(turn, int) or turn < 0):
            return self._fail(None, "bad_turn", f"turn={turn!r}")
        slot = self._acquire(trajectory_id, turn)
        if isinstance(slot, str):
            detail = (f"turn {turn} arrived but there is no session for this trajectory" if slot == "session_lost"
                      else f"{self.max_sessions} sessions are all busy")
            return self._fail(None, slot, detail)
        try:
            with slot.lock:
                session = slot.session
                if turn is not None and turn in slot.history:
                    # 这一轮执行过：同一个请求被重发（不管是紧接着重发，还是隔了几轮才迟到）。原样返回，不再执行。
                    # 先于"轨迹已作废"的检查：作废之前正常执行过的轮，重发时仍然给当时的结果
                    old_action, old_result = slot.history[turn]
                    if action != old_action:
                        # 同一轮来了不一样的内容：只拒绝这个请求，不动这条轨迹（正常的那一路请求还要继续）
                        return self._fail(None, "turn_conflict", f"turn {turn} was already executed with a different action")
                    self.stats["replayed"] += 1
                    return old_result
                if slot.failed is not None:
                    return slot.failed, True, False
                if turn is not None and turn != len(session.steps):
                    if turn < len(session.steps):    # 比已经执行的轮还早、却没有记录：不应该出现，只拒绝这个请求
                        return self._fail(None, "turn_out_of_order", f"got turn {turn}, already at {len(session.steps)}")
                    return self._fail(slot, "turn_out_of_order", f"got turn {turn}, expected {len(session.steps)}")
                if session.done:
                    # 没有轮次编号时走到这里：已经结束的轨迹又来了动作。和结束时是同一个动作就当作重发
                    if slot.last_result is not None and action == slot.last_action:
                        self.stats["replayed"] += 1
                        return slot.last_result
                    return self._fail(slot, "after_done", "an action arrived after the trajectory had ended")
                parsed = parse_turn(action)
                try:
                    record = session.invalid(parsed.error) if parsed.error else session.step(parsed.name, parsed.arguments)
                except SearchServiceError as e:
                    return self._fail(slot, "search_service", str(e))
                done = bool(session.done)
                obs = "" if done else "<tool_response>\n" + session.render(record) + "\n</tool_response>"
                info = {"obs": obs, "step": record.to_dict(), "think": parsed.think}
                if done:
                    info["final"] = session.final
                    info["budget_exceeded"] = bool(session.budget_exceeded)
                result = (info, done, bool(record.valid))
                slot.history[len(session.steps) - 1] = (action, result)
                return result
        finally:
            self._release(trajectory_id, slot)


def tool_failure_record(trajectory_id: str, action: str, kind: str, detail: str = "") -> dict:
    """工具请求彻底失败（回来的不是预期的结构、抛了异常）时，采样循环里用它代替框架的交互记录。
    字段和框架自己的记录对齐（框架后面会读 obs、done、valid_action 等），另带我们的故障标记。"""
    return dict(infra_obs(kind, detail), reward=None, trajectory_id=trajectory_id, action=action, is_last_step=False,
                done=1, valid_action=0, finish=False, invalid_reason=None, processing_time_ms=0.0, success=False)


# ---------------------------------------------------------------- 奖励管理器一侧

def turn_runs(mask: Sequence[int]) -> list[tuple[int, int]]:
    """response_mask 里每一段连续的 1 是模型写的一轮。返回每一轮的 [起, 止) 位置。

    两轮之间一定隔着观察（mask 为 0），所以不需要另外记录每个 token 属于第几轮。
    """
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


_STEP_KINDS = ("search", "detail", "calc", "finish", "invalid")


def step_problem(step, turn: int) -> str:
    """工具服务回来的 step 是不是一条完整、类型正确的步骤记录。有问题返回一句说明，没问题返回空字符串。

    HTTP 200 不代表内容是对的：中间层可能把 step 变成 null、空对象，或者丢字段。这样的记录放过去，
    判分时还原步骤（StepRecord.from_dict）会抛一个不相干的 TypeError，整个训练跟着停。
    """
    if not isinstance(step, dict):
        return f"step is {type(step).__name__}, not an object"
    fields = {"index", "tool", "arguments", "kind", "valid", "error", "repeat", "observation", "new_observed", "new_detailed"}
    if set(step) != fields:
        return f"step has the wrong fields (missing {sorted(fields - set(step))}, unexpected {sorted(set(step) - fields)[:3]})"
    if isinstance(step["index"], bool) or not isinstance(step["index"], int) or step["index"] != turn:
        return f"step index is {step['index']!r}, expected {turn}"
    if step["kind"] not in _STEP_KINDS or not isinstance(step["valid"], bool) or not isinstance(step["repeat"], bool):
        return "step has a malformed kind / valid / repeat"
    if step["valid"] != (step["kind"] != "invalid"):
        return "step kind and valid flag disagree"
    if not (step["tool"] is None or isinstance(step["tool"], str)) or not (step["error"] is None or isinstance(step["error"], str)):
        return "step has a malformed tool / error"
    if not isinstance(step["observation"], dict):
        return "step observation is not an object"
    for key in ("new_observed", "new_detailed"):
        if not isinstance(step[key], list) or not all(isinstance(x, str) for x in step[key]):
            return f"step {key} is not a list of strings"
    return ""


def infra_failure(infos: Optional[Sequence[dict]]) -> str:
    """这条轨迹的交互记录里有没有基础设施出错的痕迹。有就返回原因（字符串），没有返回空字符串。

    三种来源（读自 verl-tool 提交 383d4b1）：
      - 我们的环境自己标的 infra_error（搜索服务出错、会话丢失、轮次对不上）；
      - 工具服务里抛了没接住的异常：框架把它包成 {"obs": "", "error": "Tool processing failed: ..."}，HTTP 状态仍是 200；
      - 请求重试用尽：框架自己造一条记录，success 为 False，观察是 "Tool call timeout ..." 之类的文字。
    另外，凡是框架发给了工具、记录里却没有我们环境写的 step 的，都说明这一轮没有按预期执行，同样算故障；
    有 step 但内容残缺、类型不对、轮次对不上的（见 step_problem）也一样。采样循环在把轨迹交出去之前就用这个函数检查，
    所以这类记录会触发整条重采，到不了判分那一步。
    这些记录在框架看来都是"轨迹结束、动作无效"，和模型写错没有区别，所以必须在判分之前挑出来。
    """
    for i, info in enumerate(infos or []):
        if not isinstance(info, dict):
            return f"turn {i}: interaction record is not a dict"
        if info.get("infra_error"):
            return f"turn {i}: {info['infra_error']}: {info.get('infra_detail') or ''}".rstrip(": ")
        if info.get("error"):
            return f"turn {i}: tool_server: {str(info['error'])[:200]}"
        if info.get("success") is False:
            return f"turn {i}: transport: {str(info.get('obs') or '')[:200]}"
        if "step" not in info:
            return f"turn {i}: no step record: {str(info.get('invalid_reason') or info.get('obs') or '')[:200]}"
        problem = step_problem(info["step"], i)
        if problem:
            return f"turn {i}: malformed step record: {problem}"
        if info.get("final") is not None and not (isinstance(info["final"], dict) and isinstance(info["final"].get("product_ids"), list)
                                                   and isinstance(info["final"].get("status"), str)):
            return f"turn {i}: malformed final answer record"
        if not (info.get("think") is None or isinstance(info["think"], str)):
            return f"turn {i}: malformed think record"
    return ""


def episode_from_tool_info(infos: Optional[Sequence[dict]], n_turns: int) -> tuple[list[StepRecord], list[str], Optional[dict]]:
    """从框架留下的交互记录还原这一局：每一步的记录、每一步的推理、最终提交的内容。

    调用前应当先用 infra_failure() 确认记录里没有故障。
    n_turns 是模型实际写了几轮。比工具执行过的步数多出来的轮（模型最后一轮没写出完整的工具调用，
    或者轮数用完没被执行）各补一条"无效调用"的记录，这样每一轮都有对应的一步。
    """
    steps, thinks, final = [], [], None
    for info in infos or []:
        if not isinstance(info, dict) or "step" not in info:
            continue
        steps.append(StepRecord.from_dict(info["step"]))
        thinks.append(info.get("think") or "")
        if info.get("final") is not None:
            final = info["final"]
    while len(steps) < n_turns:
        steps.append(StepRecord(len(steps), None, None, "invalid", False, error="no complete tool call in this turn"))
        thinks.append("")
    return steps, thinks, final


def place_turn_rewards(mask: Sequence[int], per_turn: Sequence[float]) -> tuple[list[float], bool]:
    """把每一轮的奖励放到那一轮的最后一个 token 上。返回（与 mask 等长的奖励, 轮数是否对得上）。

    轮数对不上（例如回复被截断，后面几轮的 token 没了）时，把总分放在最后一个模型写的 token 上：
    总分仍然正确，GRPO 不受影响；逐轮的功过分配对这条轨迹就不准了，调用方应当同时关掉它的 GCA。
    """
    out = [0.0] * len(mask)
    runs = turn_runs(mask)
    if not runs:
        return out, len(per_turn) == 0
    if len(runs) != len(per_turn):
        out[runs[-1][1] - 1] = float(sum(per_turn))
        return out, False
    for (_, end), r in zip(runs, per_turn):
        out[end - 1] = float(r)
    return out, True


def score_rollout(task: dict, infos: Optional[Sequence[dict]], n_turns: int, store, title_sim, title_sim_name: str = "") -> dict:
    """给一条采样出来的轨迹判分，返回奖励管理器要交给框架的全部内容（都是标量或字符串，每条轨迹一份）。

    verl-tool 默认在采样进程里逐条算奖励，而且只留下一个总分（放在回复的最后一个 token 上）。
    Bi-level GAE 需要每一轮各自的奖励，所以这里把逐轮奖励和 GCA 的标注编码成字符串，随"附带信息"一起传出去，
    由优势估计那一步自己放回 token 上（advantage_torch.shop_advantages）。
    """
    from .advantage import turn_rewards
    from .metrics import GOOD, score_to_dict
    from .reward import JUDGE_VERSION, score_trajectory

    broken = infra_failure(infos)
    if broken:
        # 不是模型的错：不给分也不罚分。infra_failed=1 的轨迹由优势估计剔除（不进组内归一化，也不产生梯度）。
        # 每条轨迹返回的键必须相同，所以其余各项都填 0
        return {
            "score": 0.0, "turn_rewards": json.dumps([0.0] * max(0, int(n_turns))), "gca_info": gca_info({}, aligned=False),
            "terminal": 0.0, "success": 0.0, "grounded_success": 0.0, "finished": 0.0,
            "n_steps": float(n_turns), "n_invalid_steps": 0.0, "n_repeat_steps": 0.0,
            "outcome": "infra_failed", "infra_failed": 1.0, "infra_error": broken,
        }
    steps, _, final = episode_from_tool_info(infos, n_turns)
    score = score_to_dict(score_trajectory(task, steps, final, store, title_sim), JUDGE_VERSION, title_sim_name)
    per_turn = turn_rewards(score)
    finished = final is not None
    success = finished and score["reason"] in GOOD
    recommend = task.get("expected_status", "recommend") == "recommend"
    return {
        "score": float(score["total"]),                  # 这条轨迹的总分；GRPO 只用它
        "turn_rewards": json.dumps(per_turn),            # 每一轮的奖励，加起来等于总分
        "gca_info": gca_info(score),
        "terminal": float(score["terminal"]),
        "success": float(success),
        "grounded_success": float(success and (not recommend or (bool(score.get("evidence_found")) and bool(score.get("final_grounded"))))),
        "finished": float(finished),
        "n_steps": float(len(steps)),
        "n_invalid_steps": float(sum(1 for s in steps if not s.valid)),
        "n_repeat_steps": float(sum(1 for s in steps if s.repeat)),
        "outcome": score["reason"] if finished else "no_finish",
        "infra_failed": 0.0, "infra_error": "",
    }


def gca_info(score: dict, aligned: bool = True) -> str:
    """给优势估计用的每条轨迹的标注，存成 JSON 字符串（每条轨迹的轮数不同，直接存列表会在拼成数组时出错）。"""
    if not aligned:
        return json.dumps({"traj_type": None, "segments": []})
    return json.dumps({"traj_type": score.get("traj_type"), "segments": score.get("segments") or []})
