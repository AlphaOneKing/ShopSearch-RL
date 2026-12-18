"""advantage.py 的批量版本，训练时用。一次处理一批轨迹，全部用张量运算。

输入是"压紧"之后的张量：每条轨迹只留模型自己写的 token，靠左对齐，右边补位。形状都是 [轨迹数, 最长长度]：
    values    critic 的估分
    rewards   奖励（每一轮的奖励放在那一轮最后一个 token 上）
    boundary  是不是一轮的最后一个 token
    valid     这个位置是不是真的有 token（补位的地方是 False）

递推的写法和 VAGEN 官方源码的 _variable_clock_gae 相同。结果必须和 advantage.py 的参考实现一致：
    python3 -m shopsearch.advantage_torch
会用随机数据逐条比对，不一致就报错。接进训练框架之前、换了 torch 版本之后都应该跑一次。
"""

from __future__ import annotations

from typing import Optional

import torch

from . import advantage as ref


def variable_clock_gae(values: torch.Tensor, rewards: torch.Tensor, boundary: torch.Tensor, valid: torch.Tensor,
                       gamma_turn: float, lambda_turn: float, lambda_token: float) -> torch.Tensor:
    n_traj, max_len = valid.shape
    adv = torch.zeros_like(values)
    next_value = torch.zeros(n_traj, dtype=values.dtype, device=values.device)
    next_adv = torch.zeros_like(next_value)
    one = torch.ones((), dtype=values.dtype, device=values.device)
    for i in reversed(range(max_len)):
        live = valid[:, i]
        crosses = boundary[:, i]
        gamma = torch.where(crosses, gamma_turn * one, one)
        lam = torch.where(crosses, lambda_turn * one, lambda_token * one)
        delta = rewards[:, i] + gamma * next_value - values[:, i]
        current = delta + gamma * lam * next_adv
        adv[:, i] = torch.where(live, current, torch.zeros_like(current))
        next_value = torch.where(live, values[:, i], next_value)
        next_adv = torch.where(live, current, next_adv)
    return adv


def bi_level_gae(values, rewards, boundary, valid, gamma_turn: float = 1.0, lambda_turn: float = 0.95,
                 lambda_token: float = 1.0, mix: float = 0.75) -> tuple[torch.Tensor, torch.Tensor]:
    """返回（优势, critic 的学习目标），补位的地方都是 0。含义见 advantage.bi_level_gae。"""
    with torch.no_grad():
        two_clock = variable_clock_gae(values, rewards, boundary, valid, gamma_turn, lambda_turn, lambda_token)
        if mix == 1.0:
            adv = two_clock
        else:
            plain = variable_clock_gae(values, rewards, boundary, valid, 1.0, lambda_token, lambda_token)
            adv = plain + mix * (two_clock - plain)
        returns = torch.where(valid, adv + values, torch.zeros_like(adv))
    return adv, returns


def gca_residual(base_adv, turn_ids, valid, segment_coef, structural, alpha: float = 0.04) -> torch.Tensor:
    """GCA 的修正量。segment_coef 是 [轨迹数, 最多轮数]，每条轨迹每一轮的系数已经查好
    （查表、"这条轨迹要不要修正"、"这道题的几条轨迹有没有差别"都在外面做完，不修正的轨迹整行填 0）。
    turn_ids 是每个 token 属于第几轮，补位的地方可以是任意值。"""
    with torch.no_grad():
        coef = torch.gather(segment_coef, 1, turn_ids.clamp(min=0))
        keep = valid & ~structural
        return torch.where(keep, alpha * coef * base_adv.abs(), torch.zeros_like(base_adv))


# ---------------------------------------------------------------- 训练框架里的形状
#
# verl 里每条轨迹是一整行"回复"：模型写的 token 和工具返回的 token 交替出现，response_mask 为 1 的是模型写的。
# 下面几个函数直接吃这种形状（[轨迹数, 回复长度]），内部先把模型写的 token 压紧，算完再放回原位。

def pack_by_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把每一行里 mask 为真的位置靠左压紧。返回（index, valid）：
    index[i, j] 是第 i 行第 j 个模型写的 token 在原行里的位置；valid[i, j] 表示这个位置是不是真的有 token。"""
    mask = mask.bool()
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)       # 为真的排前面，各自保持原来的先后
    counts = mask.sum(dim=1)
    width = int(counts.max()) if mask.numel() else 0
    valid = torch.arange(width, device=mask.device)[None, :] < counts[:, None]
    return order[:, :width], valid


def turn_boundaries(mask: torch.Tensor) -> torch.Tensor:
    """模型写的 token 里，哪些是一轮的最后一个：它后面紧跟着的不是模型写的 token（是工具返回，或者到头了）。"""
    mask = mask.bool()
    following = torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], dim=1)
    return mask & ~following


def turn_index(mask: torch.Tensor) -> torch.Tensor:
    """每个位置属于第几轮（从 0 数）。只对模型写的 token 有意义。"""
    mask = mask.bool()
    before = torch.cat([torch.zeros_like(mask[:, :1]), mask[:, :-1]], dim=1)
    starts = mask & ~before
    return (starts.long().cumsum(dim=1) - 1).clamp(min=0)


def bi_level_gae_masked(token_level_rewards, values, response_mask, gamma_turn: float = 1.0, lambda_turn: float = 0.95,
                        lambda_token: float = 1.0, mix: float = 0.75) -> tuple[torch.Tensor, torch.Tensor]:
    """整行形状的 Bi-level GAE。奖励管理器已经把每一轮的奖励放在那一轮最后一个 token 上。
    返回（优势, critic 的学习目标），形状和输入相同，不是模型写的位置都是 0。"""
    with torch.no_grad():
        mask = response_mask.bool()
        index, valid = pack_by_mask(mask)
        zero = torch.zeros((), dtype=values.dtype, device=values.device)
        v = torch.where(valid, torch.gather(values, 1, index), zero)
        r = torch.where(valid, torch.gather(token_level_rewards.to(values.dtype), 1, index), zero)
        b = torch.gather(turn_boundaries(mask), 1, index) & valid
        adv_packed, ret_packed = bi_level_gae(v, r, b, valid, gamma_turn, lambda_turn, lambda_token, mix)
        adv = torch.zeros_like(values).scatter(1, index, torch.where(valid, adv_packed, zero))
        returns = torch.zeros_like(values).scatter(1, index, torch.where(valid, ret_packed, zero))
        # index 里补位的那些列指向的是"不是模型写的"位置，写进去的是 0，不影响结果；这里再明确清一次
        return adv * mask, returns * mask


def gca_residual_masked(advantages, response_mask, token_ids, segment_coef, structural_ids, alpha: float = 0.04) -> torch.Tensor:
    """整行形状的 GCA 修正量。segment_coef 是 [轨迹数, 最多轮数]，不修正的轨迹整行是 0。
    structural_ids 是结构标签的 token 编号（<think> </think> <tool_call> </tool_call> <|im_end|>）。"""
    with torch.no_grad():
        mask = response_mask.bool()
        turns = turn_index(mask).clamp(max=segment_coef.shape[1] - 1)
        coef = torch.gather(segment_coef.to(advantages.dtype), 1, turns)
        structural = torch.isin(token_ids, torch.as_tensor(list(structural_ids), device=token_ids.device))
        return torch.where(mask & ~structural, alpha * coef * advantages.abs(), torch.zeros_like(advantages))


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """对模型写的 token 上的值做整批标准化（减均值、除以标准差），和 verl 里 GAE 之后的做法相同。"""
    m = mask.to(x.dtype)
    n = m.sum().clamp(min=1.0)
    mean = (x * m).sum() / n
    var = (((x - mean) ** 2) * m).sum() / n
    if int(m.sum()) > 1:
        var = var * n / (n - 1)          # verl 的 masked_var 默认用无偏估计
    return (x - mean) * torch.rsqrt(var + eps) * m


def build_segment_coef(gca_infos, totals, uids, n_turns: int, require_group_variance: bool = True) -> torch.Tensor:
    """每条轨迹每一轮的 GCA 系数，[轨迹数, n_turns]。

    gca_infos   每条轨迹一个 JSON 字符串（rl_bridge.gca_info 的输出）
    totals      每条轨迹的总分；uids 每条轨迹属于哪道题。同一道题的几条轨迹总分完全相同时，这几条都不修正
    """
    import json
    from collections import defaultdict

    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(float(totals[i]))
    coef = torch.zeros(len(gca_infos), max(1, n_turns), dtype=torch.float32)
    for i, raw in enumerate(gca_infos):
        info = json.loads(raw) if isinstance(raw, (str, bytes)) else (raw or {})
        row = ref.GCA_COEF.get(info.get("traj_type") or "")
        if row is None or (require_group_variance and not ref.group_has_variance(groups[uids[i]])):
            continue
        for k, seg in enumerate(info.get("segments") or []):
            if k < coef.shape[1]:
                coef[i, k] = row[ref._SEGMENT_COLUMN[seg]]
    return coef


def rewards_from_turns(response_mask: torch.Tensor, turn_rewards_json, dtype=torch.float32) -> tuple[torch.Tensor, list[bool]]:
    """把奖励管理器传出来的逐轮奖励放回 token 上：每一轮的奖励放在那一轮最后一个模型写的 token 上。
    返回（[轨迹数, 回复长度] 的奖励, 每条轨迹的轮数是否对得上）。对不上的轨迹，总分放在最后一个模型写的 token 上。"""
    import json

    from .rl_bridge import place_turn_rewards

    rows, aligned = [], []
    masks = response_mask.bool().tolist()
    for mask, raw in zip(masks, turn_rewards_json):
        per_turn = json.loads(raw) if isinstance(raw, (str, bytes)) else list(raw)
        row, ok = place_turn_rewards(mask, per_turn)
        rows.append(row)
        aligned.append(ok)
    return torch.tensor(rows, dtype=dtype, device=response_mask.device), aligned


def rows_to_drop(failed: torch.Tensor, uids, max_share: float = 0.0, min_group: int = 2) -> torch.Tensor:
    """这一批里哪些轨迹不参加训练。返回布尔张量，True 表示剔除。

    failed      每条轨迹是否因为基础设施故障而作废（奖励管理器给的 infra_failed）
    min_group   同一道题至少要剩下几条好的轨迹才用。GRPO 要在同一道题的几条轨迹之间比较，只剩一条时没有可比的
                （框架对单条的处理是"优势 = 原始分数"，量纲和别的轨迹不一样）。两组用同一个标准（2），
                这样两组实际拿来训练的题是按同一条规则挑出来的。
    作废的比例超过 max_share 时直接报错停下。默认 0：采样时已经重采过了，还作废说明服务持续不可用。
    """
    failed = failed.bool()
    n = int(failed.numel())
    n_failed = int(failed.sum())
    if n and n_failed / n > max_share:
        raise RuntimeError(f"这一步有 {n_failed}/{n} 条轨迹因为基础设施故障作废，超过了上限 {max_share:.0%}。"
                           "先查搜索服务和工具服务的日志，修好之后再继续训练。")
    drop = failed.clone()
    if min_group > 1 and n_failed:
        healthy = {}
        for i, uid in enumerate(uids):
            healthy[uid] = healthy.get(uid, 0) + (0 if bool(failed[i]) else 1)
        for i, uid in enumerate(uids):
            if healthy[uid] < min_group:
                drop[i] = True
    return drop


def shop_advantages(response_mask, values, token_ids, turn_rewards_json, gca_infos, uids, structural_ids,
                    gamma_turn: float = 1.0, lambda_turn: float = 0.95, lambda_token: float = 1.0, mix: float = 0.75,
                    whiten: bool = True, use_gca: bool = True, gca_alpha: float = 0.04,
                    gca_require_group_variance: bool = True, drop: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """B 组每一步训练用的完整计算：逐轮奖励 → Bi-level GAE → 整批标准化 → GCA 修正。

    返回（actor 用的优势, critic 的学习目标, 统计）。critic 的目标是标准化和 GCA 之前的"优势 + 估分"。
    GCA 的修正量按标准化之后的优势的绝对值来算，加上去之后不再重新标准化（重新减均值会抵消一部分修正）。
    轮数对不上的轨迹不做 GCA。

    drop 里标了 True 的轨迹（基础设施故障作废的）完全不参加：不进标准化的均值方差，不进 GCA 的组内比较，
    优势为 0，critic 的目标等于它自己的估分（误差为 0）。调用方还应当把这些行的 response_mask 清零。
    """
    if drop is not None and bool(drop.any()):
        idx = (~drop.bool()).nonzero(as_tuple=True)[0]
        adv, returns = torch.zeros_like(values), values.clone()
        stats = {"misaligned_trajectories": 0.0, "gca_corrected_trajectories": 0.0, "gca_mean_abs_residual": 0.0}
        if idx.numel():
            pick = idx.tolist()
            sub_adv, sub_ret, stats = shop_advantages(
                response_mask[idx], values[idx], token_ids[idx], [turn_rewards_json[i] for i in pick],
                [gca_infos[i] for i in pick], [uids[i] for i in pick], structural_ids, gamma_turn, lambda_turn,
                lambda_token, mix, whiten, use_gca, gca_alpha, gca_require_group_variance)
            adv[idx], returns[idx] = sub_adv.to(adv.dtype), sub_ret.to(returns.dtype)
        stats["dropped_trajectories"] = float(drop.sum())
        return adv, returns, stats
    rewards, aligned = rewards_from_turns(response_mask, turn_rewards_json, dtype=values.dtype)
    adv, returns = bi_level_gae_masked(rewards, values, response_mask, gamma_turn, lambda_turn, lambda_token, mix)
    mask = response_mask.bool()
    if whiten:
        adv = masked_whiten(adv, mask)
    stats = {"misaligned_trajectories": float(sum(1 for ok in aligned if not ok)), "gca_corrected_trajectories": 0.0,
             "gca_mean_abs_residual": 0.0, "dropped_trajectories": 0.0}
    if use_gca:
        infos = [raw if ok else None for raw, ok in zip(gca_infos, aligned)]
        n_turns = int(turn_index(mask).max()) + 1 if mask.any() else 1
        totals = rewards.sum(dim=1).tolist()
        coef = build_segment_coef(infos, totals, list(uids), n_turns, gca_require_group_variance).to(values.device)
        residual = gca_residual_masked(adv, mask, token_ids, coef, structural_ids, gca_alpha)
        adv = adv + residual
        stats["gca_corrected_trajectories"] = float((coef.abs().sum(dim=1) > 0).sum())
        if mask.any():
            stats["gca_mean_abs_residual"] = float(residual.abs().sum() / mask.sum())
    return adv, returns, stats


def self_check_masked(n_cases: int = 100, seed: int = 0) -> int:
    """整行形状的版本和参考实现逐条比对：随机造"模型写的"和"工具返回的"交替出现的行。"""
    import json

    g = torch.Generator().manual_seed(seed)
    structural_ids = [7, 8]
    n_checked = 0
    for case in range(n_cases):
        rows = []
        for _ in range(int(torch.randint(1, 6, (1,), generator=g))):
            lengths = [int(x) for x in torch.randint(1, 5, (int(torch.randint(1, 6, (1,), generator=g)),), generator=g)]
            per_turn = [float(x) for x in torch.randn(len(lengths), generator=g)]
            mask, rewards, values, tokens = [], [], [], []
            for k, (n, r) in enumerate(zip(lengths, per_turn)):
                mask += [1] * n
                rewards += [0.0] * (n - 1) + [r]
                gap = int(torch.randint(1, 4, (1,), generator=g)) if k < len(lengths) - 1 or bool(torch.rand(1, generator=g) < 0.5) else 0
                mask += [0] * gap
                rewards += [0.0] * gap
            values = [float(x) for x in torch.randn(len(mask), generator=g)]
            tokens = [int(x) for x in torch.randint(0, 12, (len(mask),), generator=g)]
            segs = [("valid_search", "redundant_search", "invalid", "answer")[int(x)]
                    for x in torch.randint(0, 4, (len(lengths),), generator=g)]
            kind = (None, "A", "B1", "B2", "C", "D")[int(torch.randint(0, 6, (1,), generator=g))]
            rows.append((mask, rewards, values, tokens, lengths, per_turn, segs, kind))
        width = max(len(r[0]) for r in rows)

        def pad(k, fill, dtype):
            return torch.tensor([list(r[k]) + [fill] * (width - len(r[k])) for r in rows], dtype=dtype)

        mask, rewards, values, tokens = pad(0, 0, torch.long), pad(1, 0.0, torch.float64), pad(2, 0.0, torch.float64), pad(3, 0, torch.long)
        params = [float(x) for x in torch.rand(4, generator=g)]
        adv, ret = bi_level_gae_masked(rewards, values, mask, *params)
        infos = [json.dumps({"traj_type": r[7], "segments": r[6]}) for r in rows]
        coef = build_segment_coef(infos, [sum(r[5]) for r in rows], list(range(len(rows))), max(len(r[4]) for r in rows),
                                  require_group_variance=False)
        res = gca_residual_masked(adv, mask, tokens, coef.double(), structural_ids, alpha=0.04)
        for i, (m, r, v, t, lengths, per_turn, segs, kind) in enumerate(rows):
            pos = [j for j, x in enumerate(m) if x]
            pr, pb = ref.place_on_tokens(lengths, per_turn)
            want_adv, want_ret = ref.bi_level_gae([v[j] for j in pos], pr, pb, *params)
            turn_ids = [k for k, n in enumerate(lengths) for _ in range(n)]
            want_res = ref.gca_residual(want_adv, turn_ids, segs, kind, [t[j] in structural_ids for j in pos], alpha=0.04)
            for got, want, name in ((adv, want_adv, "优势"), (ret, want_ret, "critic 目标"), (res, want_res, "GCA 修正量")):
                assert torch.allclose(got[i, pos], torch.tensor(want, dtype=torch.float64), atol=1e-9), f"整行形状的{name}和参考实现不一致"
                rest = [j for j in range(width) if j not in pos]
                assert bool((got[i, rest] == 0).all()), f"整行形状的{name}在不是模型写的位置上不是 0"
            n_checked += 1
    return n_checked


def self_check(n_cases: int = 200, seed: int = 0) -> int:
    """用随机数据把批量版本和参考实现逐条比对，返回比对过的轨迹数。不一致时抛 AssertionError。"""
    g = torch.Generator().manual_seed(seed)
    n_checked = 0
    for case in range(n_cases):
        n_traj = int(torch.randint(1, 6, (1,), generator=g))
        trajs = []
        for _ in range(n_traj):
            lengths = [int(x) for x in torch.randint(1, 6, (int(torch.randint(1, 6, (1,), generator=g)),), generator=g)]
            n = sum(lengths)
            per_turn = [float(x) for x in torch.randn(len(lengths), generator=g)]
            r, b = ref.place_on_tokens(lengths, per_turn)
            v = [float(x) for x in torch.randn(n, generator=g)]
            turn_ids = [t for t, k in enumerate(lengths) for _ in range(k)]
            struct = [bool(x) for x in torch.rand(n, generator=g) < 0.2]
            segs = [("valid_search", "redundant_search", "invalid", "answer")[int(x)]
                    for x in torch.randint(0, 4, (len(lengths),), generator=g)]
            kind = (None, "A", "B1", "B2", "C", "D")[int(torch.randint(0, 6, (1,), generator=g))]
            trajs.append((v, r, b, turn_ids, struct, segs, kind))
        params = [float(x) for x in torch.rand(4, generator=g)]
        if case % 3 == 0:
            params[3] = 1.0
        width = max(len(t[0]) for t in trajs)
        n_turns = max(len(t[5]) for t in trajs)

        def pad(rows, fill, dtype):
            return torch.tensor([list(x) + [fill] * (width - len(x)) for x in rows], dtype=dtype)

        values, rewards = pad([t[0] for t in trajs], 0.0, torch.float64), pad([t[1] for t in trajs], 0.0, torch.float64)
        boundary, structural = pad([t[2] for t in trajs], False, torch.bool), pad([t[4] for t in trajs], False, torch.bool)
        valid = pad([[True] * len(t[0]) for t in trajs], False, torch.bool)
        turn_ids = pad([t[3] for t in trajs], 0, torch.long)
        coef = torch.zeros(n_traj, n_turns, dtype=torch.float64)
        for i, t in enumerate(trajs):
            row = ref.GCA_COEF.get(t[6] or "")
            if row is not None:
                for k, seg in enumerate(t[5]):
                    coef[i, k] = row[ref._SEGMENT_COLUMN[seg]]
        adv, ret = bi_level_gae(values, rewards, boundary, valid, *params)
        res = gca_residual(adv, turn_ids, valid, coef, structural, alpha=0.04)
        for i, (v, r, b, tids, struct, segs, kind) in enumerate(trajs):
            want_adv, want_ret = ref.bi_level_gae(v, r, b, *params)
            want_res = ref.gca_residual(want_adv, tids, segs, kind, struct, alpha=0.04)
            n = len(v)
            for got, want, name in ((adv, want_adv, "优势"), (ret, want_ret, "critic 目标"), (res, want_res, "GCA 修正量")):
                assert torch.allclose(got[i, :n], torch.tensor(want, dtype=torch.float64), atol=1e-9), f"{name}和参考实现不一致"
                assert bool((got[i, n:] == 0).all()), f"{name}在补位的地方不是 0"
            n_checked += 1
    return n_checked


if __name__ == "__main__":
    print(f"批量版本与参考实现逐条比对：{self_check()} 条轨迹全部一致")
    print(f"整行形状的版本与参考实现逐条比对：{self_check_masked()} 条轨迹全部一致")
