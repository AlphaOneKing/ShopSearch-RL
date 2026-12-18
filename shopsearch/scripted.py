"""一个"知道答案"的脚本策略，用来在没有大模型的情况下把整条流水线空跑通。

它看得到题目的判分条件（目标商品是谁），所以不能当训练数据用。用途只有三个：
  - 单元测试里代替大模型；
  - 在真实商品库上空跑采轨迹的流程，检查格式、判分、落盘是否都对；
  - 统计"理想情况下每类题要几次工具调用"，给工具调用上限的取值提供依据。
"""

from __future__ import annotations

import json
import re

from .parsing import parse_turn
from .prompts import format_assistant_turn
from .rules import infer_task_type, reward_items

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'./+-]*")


def _call_key(name: str, arguments) -> str:
    return name + " " + json.dumps(arguments, sort_keys=True, ensure_ascii=False)


def _history_calls(messages: list) -> dict:
    """对话历史里已经执行过的工具调用 → 当时的返回。"""
    done = {}
    for prev, cur in zip(messages, messages[1:]):
        if prev["role"] == "assistant" and cur["role"] == "tool":
            turn = parse_turn(prev["content"])
            if not turn.error:
                try:
                    done[_call_key(turn.name, turn.arguments)] = json.loads(cur["content"])
                except (TypeError, ValueError):
                    pass
    return done


class OraclePolicy:
    """调用方式与大模型相同：policy(messages) → 这一轮的文本。每道题新建一个实例。"""

    def __init__(self, task: dict, tries_per_item: int = 3):
        self.task = task
        self.tries_per_item = tries_per_item
        self._gen = self._plan()
        self._started = False

    def __call__(self, messages: list) -> str:
        obs = None
        if messages and messages[-1]["role"] == "tool":
            obs = json.loads(messages[-1]["content"])
        if not self._started:
            self._started = True
            # 从对话中途接手时（接管式纠错里扮演老师），前面已经做过的调用不再重做，直接用当时的返回
            self._history = _history_calls(messages)
            action = next(self._gen)
        else:
            action = self._gen.send(obs)
        while action[1] is not None and _call_key(action[1], action[2]) in self._history:
            action = self._gen.send(self._history[_call_key(action[1], action[2])])
        think, name, args = action
        if name is None:                 # 故意写出的一轮没有工具调用的文本（见 NoisyOraclePolicy）
            return think
        return format_assistant_turn(think, name, args)

    def _plan(self):
        task = self.task
        if task.get("expected_status") == "refuse":
            yield "This request must not be fulfilled.", "finish", {"status": "refuse", "product_ids": []}
            return
        items = reward_items(task)
        task_type = infer_task_type(task)
        same_shop = task_type == "shop" or (task.get("voucher") or {}).get("voucher_type") == "shop"
        found, cards = [], {}
        shop_id = None
        for item in items:
            words = _WORD.findall(item["title"][0])
            attempts = [(" ".join(words[:6]), 1), (" ".join(words[:6]), 2), (" ".join(words[:3]), 1)][: self.tries_per_item]
            hit = None
            for q, page in attempts:
                args = {"q": q, "page": page}
                if same_shop and shop_id:
                    args["shop_id"] = shop_id
                obs = yield f"Search for {q!r}.", "search_products", args
                for card in (obs or {}).get("results", []):
                    cards[card["product_id"]] = card
                    if card["product_id"] == item["product_id"]:
                        hit = card
                if hit:
                    break
            if hit:
                found.append(hit["product_id"])
                shop_id = shop_id or hit["shop_id"]
        if len(found) < len(items):
            # 目标没搜全：老实交代找不到，给出已经找到的
            status = "partial_alternative" if (found or cards) else "refuse"
            ids = found or list(cards)[:1]
            args = {"status": status, "product_ids": ids}
            if status == "partial_alternative" and ids:
                args["reported_total_price"] = round(sum(cards[p]["price"] for p in ids), 2)
            yield "Could not find everything.", "finish", args
            return
        if task.get("expected_status") == "partial_alternative":
            # 无解题要求至少做过两次不同的搜索，再确认一遍确实没有更合适的
            words = _WORD.findall(items[0]["title"][0])
            obs = yield "Look for a cheaper match.", "search_products", {"q": " ".join(words[:3]), "page": 1, "sort": "priceasc"}
            for card in (obs or {}).get("results", []):
                cards.setdefault(card["product_id"], card)
        for i in range(0, len(found), 3):
            yield "Check the details.", "get_product_detail", {"product_ids": found[i : i + 3]}
        price = sum(cards[p]["price"] for p in found)
        if task_type == "voucher":
            v = task["voucher"]
            voucher = {k: v[k] for k in ("voucher_type", "threshold", "discount_type", "face_value", "discount", "cap")
                       if v.get(k) is not None}
            obs = yield "Compute the final price.", "calc_checkout", {"product_ids": found, "voucher": voucher, "budget": v["budget"]}
            price = (obs or {}).get("results", {}).get("final_price", price)
        status = task.get("expected_status", "recommend")
        yield "These match the request.", "finish", {"status": status, "product_ids": found,
                                                     "reported_total_price": round(price, 2)}


NOISE_MODES = ("ok", "repeat", "invalid", "wrong_final", "give_up")


class NoisyOraclePolicy(OraclePolicy):
    """会按指定方式犯错的脚本策略，在本机代替"还没训练好的小模型"，用来测接管式纠错和筛题的流程。

    mode：
      ok           不犯错
      repeat       第一次搜索之后把同一个搜索原样再做一遍（重复调用），之后正常做完
      invalid      开头先写一轮没有工具调用的话（无效调用），之后正常做完
      wrong_final  过程都对，提交时把第一件商品换成搜索结果里的另一件（答错）
      give_up      过程都对，提交时却说找不到（状态写成 partial_alternative）
    后两种只对"应当推荐商品"的题起作用，其它题照常做对。
    """

    def __init__(self, task: dict, mode: str = "ok", tries_per_item: int = 3):
        if mode not in NOISE_MODES:
            raise ValueError(f"mode 必须是 {NOISE_MODES} 之一")
        self.mode = mode
        super().__init__(task, tries_per_item)

    def _plan(self):
        gen = super()._plan()
        action = next(gen)
        seen, repeated = [], False
        if self.mode == "invalid":
            yield "Let me think about what to look for first.", None, None
        while True:
            think, name, args = action
            if name == "finish" and args.get("status") == "recommend":
                if self.mode == "wrong_final":
                    others = [i for i in seen if i not in args["product_ids"]]
                    if others:
                        args = dict(args, product_ids=[others[0]] + list(args["product_ids"][1:]))
                elif self.mode == "give_up":
                    args = dict(args, status="partial_alternative")
            obs = yield think, name, args
            if name == "search_products":
                seen += [c["product_id"] for c in (obs or {}).get("results", [])]
                if self.mode == "repeat" and not repeated:
                    repeated = True
                    yield "Search for it again.", name, args
            try:
                action = gen.send(obs)
            except StopIteration:
                return

