"""让一个模型在环境里做完一道题（run_episode），以及接管式纠错（continue_episode）。

"模型"在这里就是一个函数：输入消息列表，返回这一轮的文本。老师（API）、小模型（本地推理）
和测试用的脚本策略都是这个接口。

消息列表用 role="tool" 表示工具返回，和 Qwen3 的对话模板一致；调 API 模型时由调用方用
prompts.to_api_messages 转成纯文本形式。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .parsing import parse_turn
from .prompts import initial_messages, tool_message
from .tools import ShopSession, StepRecord

LLM = Callable[[list], str]


class ReplayError(RuntimeError):
    """接管式纠错时，重放小模型的前几步得到的结果和当时记录的不一样（商品库或索引变了），这条记录用不了。
    单独设一个类型，是为了不和搜索服务的临时故障混在一起：那种故障也是 RuntimeError，但重试就能好。"""


@dataclass
class Episode:
    task: dict
    messages: list                              # 完整对话：system, user, (assistant, tool)*, assistant
    steps: list                                 # 每个 assistant 轮对应一条 StepRecord
    thinks: list
    final: Optional[dict]
    stop_reason: str                            # 类别[: 细节]，类别见 _play 的说明
    assistant_mask: list = field(default_factory=list)   # 与 messages 里每个 assistant 轮一一对应（含 dialogue_prefix 中的追问轮，标 0）
    takeover_step: Optional[int] = None         # 接管式纠错：从第几步开始是老师写的

    def to_dict(self) -> dict:
        return {
            "task": self.task, "messages": self.messages, "steps": [s.to_dict() for s in self.steps],
            "thinks": self.thinks, "final": self.final, "stop_reason": self.stop_reason,
            "assistant_mask": self.assistant_mask, "takeover_step": self.takeover_step,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        d = dict(d)
        d["steps"] = [StepRecord.from_dict(s) for s in d["steps"]]
        return cls(**d)


def _play(session: ShopSession, messages: list, steps_done: int, llm: LLM, max_turns: int,
          should_stop: Optional[Callable[[], bool]] = None) -> tuple[list, str]:
    """从当前状态继续，直到提交、次数用完或轮数用完。返回（新增的推理文本, 结束原因）。

    结束原因的开头是它的类别，后面可以跟冒号和细节：
        finished / budget_exceeded / max_turns     正常结束
        context_overflow / control_token           模型自己这一局的失败（上下文写满、写出了对话控制符）
        llm_error                                  模型接口出错，这一局作废，由调用方决定是否重做
    类别按异常的类型定（见 llm.py 里的 model_failure），不看报错文字：报错文字里可能恰好带着别的类别的名字。
    should_stop 返回真时（用户按了 Ctrl-C）不再调用模型，抛 Interrupted，这一局不留记录。
    """
    from .pipeline import Interrupted

    thinks = []
    for _ in range(max_turns):
        if should_stop is not None and should_stop():
            raise Interrupted()
        try:
            text = llm(messages)
        except Interrupted:     # 客户端在重试等待期间看到了停止信号：不算接口出错，这一局不留记录
            raise
        except Exception as e:  # 模型服务出错：这一局作废，由调用方决定是否重采
            return thinks, f"{getattr(e, 'model_failure', None) or 'llm_error'}: {e}"
        messages.append({"role": "assistant", "content": text})
        turn = parse_turn(text)
        thinks.append(turn.think)
        record = session.invalid(turn.error) if turn.error else session.step(turn.name, turn.arguments)
        if session.done:
            return thinks, "budget_exceeded" if session.budget_exceeded else "finished"
        messages.append(tool_message(session.render(record)))
    return thinks, "max_turns"


def stop_kind(stop_reason) -> str:
    """结束原因的类别（冒号之前的部分）。"""
    return str(stop_reason or "").split(":")[0].strip()


def run_episode(task: dict, llm: LLM, client, store, max_tool_calls: int = 12,
                should_stop: Optional[Callable[[], bool]] = None, **session_kwargs) -> Episode:
    session = ShopSession(client, store, max_tool_calls=max_tool_calls, **session_kwargs)
    messages = initial_messages(task, max_tool_calls)
    n_prefix_assistant = sum(1 for m in messages if m["role"] == "assistant")
    # 无效的 finish 也占一次调用，所以轮数上限比工具次数多留几轮即可
    thinks, reason = _play(session, messages, 0, llm, max_turns=max_tool_calls + 3, should_stop=should_stop)
    return Episode(task, messages, session.steps, thinks, session.final, reason,
                   assistant_mask=[0] * n_prefix_assistant + [1] * len(session.steps))


def choose_takeover_step(episode: Episode, max_tool_calls: int = 12, min_remaining: int = 4, point: str = "auto") -> int:
    """决定老师从第几步接手（返回值 k 表示保留小模型的前 k 步）。

    规则：
      - 有程序能识别的错误（无效调用、重复调用）时，在第一个错误之后接手，让老师看到这个错误再纠正。
      - 没有明显错误但最后答错时，看 point：
          "auto"   在提交之前接手，由老师重新决定最后怎么做；
          "early"  只留小模型的第一步（通常是第一次搜索），后面全由老师自己查。
      - 无论哪种情况，都要给老师留至少 min_remaining 次工具调用，否则再往前退。

    为什么要有 "early"（2026-12-07 第一次真实接管的结果）：E1a 的小模型几乎不犯看得出来的错（无效步 0.5%），
    482 条错误轨迹里 474 条都是"过程没毛病、最后选错了商品"。在提交之前接手时，老师看到的是小模型的全部调查和它的结论
    （"这个商品满足所有条件"），283 次里有 266 次第一步就直接提交，255 次交的是同一个错误答案，合格率 4%。
    """
    steps = episode.steps
    k = next((i + 1 for i, s in enumerate(steps) if not s.valid or s.repeat), None)
    if k is None:
        k = next((i for i, s in enumerate(steps) if s.kind == "finish"), len(steps))
        if point == "early":
            k = min(k, 1)
    used_before = sum(1 for s in steps[:k] if s.kind != "finish")
    while k > 0 and max_tool_calls - used_before < min_remaining:
        k -= 1
        used_before = sum(1 for s in steps[:k] if s.kind != "finish")
    return k


def continue_episode(episode: Episode, takeover_step: int, teacher: LLM, client, store,
                     max_tool_calls: int = 12, should_stop: Optional[Callable[[], bool]] = None, **session_kwargs) -> Episode:
    """保留小模型的前 takeover_step 步，之后由老师接着做完。

    做法是把前 k 步的工具调用原样重放一遍来恢复环境状态（商品库是只读的，重放结果相同），
    再让老师从那里继续。返回的 assistant_mask 里，小模型走的那几步是 0，老师的步骤是 1。
    """
    session = ShopSession(client, store, max_tool_calls=max_tool_calls, **session_kwargs)
    messages = initial_messages(episode.task, max_tool_calls)
    n_prefix = len(messages)
    n_prefix_assistant = sum(1 for m in messages if m["role"] == "assistant")
    for old in episode.steps[:takeover_step]:
        new = session.invalid(old.error) if old.tool is None else session.step(old.tool, old.arguments)
        if new.observation != old.observation:
            raise ReplayError(f"replay diverged at step {old.index}")
        if session.done:
            raise ReplayError("takeover_step is after the end of the episode")
    # 小模型原来的发言和工具返回原样保留
    messages += episode.messages[n_prefix : n_prefix + 2 * takeover_step]
    thinks, reason = _play(session, messages, takeover_step, teacher, max_turns=max_tool_calls + 3, should_stop=should_stop)
    mask = [0] * (n_prefix_assistant + takeover_step) + [1] * (len(session.steps) - takeover_step)
    return Episode(episode.task, messages, session.steps, episode.thinks[:takeover_step] + thinks,
                   session.final, reason, assistant_mask=mask, takeover_step=takeover_step)


def to_sft_sample(episode: Episode) -> dict:
    """训练样本：完整对话，加上每个 assistant 轮是否计入损失（含 dialogue_prefix 中的 assistant 轮，均标 0）。"""
    return {"task_id": episode.task.get("task_id"), "messages": episode.messages,
            "assistant_mask": episode.assistant_mask, "takeover_step": episode.takeover_step}
