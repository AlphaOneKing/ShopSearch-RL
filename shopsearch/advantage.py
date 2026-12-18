"""RL 阶段"每个 token 该被加强还是削弱"的计算（方案 v1.1 第 6.2、6.3 节）。纯 Python，不依赖训练框架。

这里是参考实现：一次处理一条轨迹，用普通的列表，写法以"能对着公式手算核对"为先。训练时用的批量版本在
advantage_torch.py，它的结果必须和这里一致（有自检）。换训练框架时这两个文件都不用改。

一条轨迹在这里只看"模型自己写的 token"（动作 token）：系统提示、用户的话、工具返回都不参与。
把这些动作 token 按顺序排成一串，三个等长的列表描述它：
    values[i]    critic 在第 i 个 token 处给出的估分
    rewards[i]   这个 token 上的奖励。环境每一轮给一次奖励，放在那一轮的最后一个 token 上，其余位置是 0
    boundary[i]  第 i 个 token 是不是某一轮的最后一个 token

三种算法，对应配置开关 adv_estimator 的三个取值：
    grpo           不用 critic。同一道题的几条轨迹，各自的总分减平均分再除以标准差，整条轨迹的 token 用同一个数
    gae            普通 GAE：每个 token 都当作一步
    bi_level_gae   Bi-level GAE：一轮之内的 token 之间不打折，只有跨到下一轮时才打折

Bi-level GAE 照 VAGEN 官方源码（mll-lab-nu/VAGEN，vagen/algorithms/bi_level_gae/bi_level_gae.py，2026-12-06 重新对照）
的"一遍扫完"写法：从最后一个 token 往前扫，
    delta_i = r_i + gamma_i × V_{i+1} − V_i
    A_i     = delta_i + gamma_i × lambda_i × A_{i+1}
其中轮内的 token：gamma_i = 1，lambda_i = lambda_token；一轮的最后一个 token：gamma_i = gamma_turn，lambda_i = lambda_turn。
轨迹结束之后的 V 和 A 都是 0。

GCA（Grounded Credit Assignment 的迁移版）在算出来的优势上再加一个修正量，见 gca_residual()。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

# ---------------------------------------------------------------- 奖励怎么放到 token 上


def turn_rewards(score: dict) -> list[float]:
    """判分结果 → 每一轮的环境奖励。过程分每轮一个，终局分加在最后一轮上。各轮之和等于这条轨迹的总分。"""
    steps = list(score["step_rewards"])
    if not steps:
        # 一轮都没有写出来（例如开头就超长）：没有可以放奖励的位置，但总分仍然是终局分。
        # 返回一个元素，保证"各轮之和等于总分"始终成立；放回 token 时因为轮数对不上，会按"对不上"处理
        return [float(score["terminal"])]
    steps[-1] += score["terminal"]
    return steps


def place_on_tokens(turn_lengths: Sequence[int], rewards_per_turn: Sequence[float]) -> tuple[list[float], list[bool]]:
    """每一轮有几个动作 token、每一轮的奖励 → 按 token 排开的 rewards 和 boundary。"""
    if len(turn_lengths) != len(rewards_per_turn):
        raise ValueError(f"有 {len(turn_lengths)} 轮的 token，却有 {len(rewards_per_turn)} 个轮次奖励")
    rewards, boundary = [], []
    for n, r in zip(turn_lengths, rewards_per_turn):
        if n <= 0:
            raise ValueError("每一轮至少要有一个动作 token")
        rewards += [0.0] * (n - 1) + [float(r)]
        boundary += [False] * (n - 1) + [True]
    return rewards, boundary


# ---------------------------------------------------------------- 三种优势估计


def variable_clock_gae(values: Sequence[float], rewards: Sequence[float], boundary: Sequence[bool],
                       gamma_turn: float, lambda_turn: float, lambda_token: float) -> list[float]:
    """一遍扫完的"双时钟"GAE：轮内用 token 的时钟（不打折），跨轮用轮的时钟。"""
    n = len(values)
    if not (len(rewards) == len(boundary) == n):
        raise ValueError("values、rewards、boundary 必须等长")
    adv = [0.0] * n
    next_value, next_adv = 0.0, 0.0
    for i in reversed(range(n)):
        gamma = gamma_turn if boundary[i] else 1.0
        lam = lambda_turn if boundary[i] else lambda_token
        delta = rewards[i] + gamma * next_value - values[i]
        adv[i] = delta + gamma * lam * next_adv
        next_value, next_adv = values[i], adv[i]
    return adv


def bi_level_gae(values: Sequence[float], rewards: Sequence[float], boundary: Sequence[bool],
                 gamma_turn: float = 1.0, lambda_turn: float = 0.95, lambda_token: float = 1.0,
                 mix: float = 0.75) -> tuple[list[float], list[float]]:
    """返回（优势, critic 的学习目标）。

    mix 是官方源码里的 bi_level_mix：最终优势 = 普通版 + mix ×（双时钟版 − 普通版）。
    "普通版"是同一个递推、但跨轮时也按轮内的规则走（gamma = 1，lambda = lambda_token）。mix = 1 就是纯双时钟版。
    critic 的学习目标 = 优势 + 估分，用的是混合之后、加 GCA 之前的优势。
    默认值是本项目的取值（方案 6.3 节）：gamma_turn 取 1.0 而不是源码默认的 0.95，不给模型"少搜几步早点结束"的压力。
    """
    for name, x in (("gamma_turn", gamma_turn), ("lambda_turn", lambda_turn), ("lambda_token", lambda_token), ("mix", mix)):
        if not math.isfinite(x) or not 0.0 <= x <= 1.0:
            raise ValueError(f"{name} 必须在 0 到 1 之间，现在是 {x}")
    two_clock = variable_clock_gae(values, rewards, boundary, gamma_turn, lambda_turn, lambda_token)
    if mix == 1.0:
        adv = two_clock
    else:
        plain = variable_clock_gae(values, rewards, boundary, 1.0, lambda_token, lambda_token)
        adv = [p + mix * (t - p) for p, t in zip(plain, two_clock)]
    return adv, [a + v for a, v in zip(adv, values)]


def token_gae(values: Sequence[float], rewards: Sequence[float], gamma: float = 1.0, lam: float = 0.95) -> tuple[list[float], list[float]]:
    """普通 GAE：每个 token 都算一步，用同一个 gamma 和 lambda。返回（优势, critic 的学习目标）。"""
    everywhere = [True] * len(values)
    adv = variable_clock_gae(values, rewards, everywhere, gamma, lam, lam)
    return adv, [a + v for a, v in zip(adv, values)]


def grpo_advantages(totals: Sequence[float], eps: float = 1e-6) -> list[float]:
    """GRPO：同一道题的几条轨迹，各自的总分减去这几条的平均分，再除以标准差。每条轨迹一个数。

    标准差用样本标准差（除以 n−1）；只有一条轨迹时不做归一化（均值按 0、标准差按 1）。与 verl 的
    compute_grpo_outcome_advantage 一致（2026-12-06 对照 verl-tool 提交 383d4b1 自带的 verl 0.7.0.dev 源码）。
    几条轨迹总分完全相同时，优势全是 0。训练时 A 组直接用 verl 自带的 grpo，这个函数只用于本机核对。
    """
    n = len(totals)
    if n == 0:
        return []
    if n == 1:
        return [float(totals[0])]
    if max(totals) == min(totals):
        return [0.0] * n              # 直接给 0：否则平均数的浮点误差除以很小的 eps 会留下一点非零的残渣
    mean = sum(totals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in totals) / (n - 1))
    return [(x - mean) / (std + eps) for x in totals]


# ---------------------------------------------------------------- GCA

# 轨迹类型 → 三段各自的系数（有效搜索, 多余搜索, 作答）。与 GCA 论文（arXiv:2610.23148）正文 Table 1 逐项一致。
# 类型 C（没找到证据也没答对）整条不修正，所以不在表里。类型 D 没有"有效搜索"这一段，那一格填 0。
GCA_COEF = {
    "A": (0.5, -0.1, 1.0),       # 找到证据，答对
    "B1": (0.5, -0.2, -1.0),     # 找到证据，答错：搜索照样加分，作答扣分
    "B2": (0.5, -0.1, 0.0),      # 找到证据，没提交
    "D": (0.0, -0.2, -0.1),      # 没找到证据却答对（蒙对）
}
# 判分程序给每一步标的分段 → 上表的第几列。无效调用按论文 4.1 节归入"多余搜索"。
_SEGMENT_COLUMN = {"valid_search": 0, "redundant_search": 1, "invalid": 1, "answer": 2}


def group_has_variance(totals: Sequence[float], tol: float = 1e-8) -> bool:
    """同一道题的几条轨迹，总分是不是有差别。完全相同时 GCA 不做修正（论文的规定）。"""
    return len(totals) > 1 and max(totals) - min(totals) > tol


def gca_residual(base_adv: Sequence[float], turn_ids: Sequence[int], segments: Sequence[str],
                 traj_type: Optional[str], structural: Optional[Sequence[bool]] = None,
                 alpha: float = 0.04, group_ok: bool = True) -> list[float]:
    """GCA 的修正量，逐 token。加到 actor 用的优势上；critic 的学习目标不动。

        修正量_i = e_i × alpha × 系数[轨迹类型][这个 token 所在轮的分段] × |base_adv_i|

    base_adv     还没做任何归一化的优势（Bi-level GAE 或 GRPO 算出来的）
    turn_ids     每个动作 token 属于第几轮（从 0 数），与 base_adv 等长
    segments     每一轮的分段，判分结果里的 segments
    traj_type    判分结果里的 traj_type。None（拒绝题、无解题）和 "C" 都不修正
    structural   每个 token 是不是结构标签（<think>、</think>、<tool_call>、</tool_call>、<|im_end|>）。
                 结构标签不修正（e_i = 0）：给它们加负的修正量会破坏输出格式
    group_ok     这道题的几条轨迹总分有差别时才修正，见 group_has_variance()
    alpha        缩放系数。0.04 是本项目自己估的（论文的 0.1 只是单个最关键 token 的上界），冒烟时要调
    """
    n = len(base_adv)
    if len(turn_ids) != n or (structural is not None and len(structural) != n):
        raise ValueError("base_adv、turn_ids、structural 必须等长")
    coef = GCA_COEF.get(traj_type or "")
    if coef is None or not group_ok:
        return [0.0] * n
    out = []
    for i in range(n):
        t = turn_ids[i]
        if not 0 <= t < len(segments):
            raise ValueError(f"第 {i} 个 token 标的是第 {t} 轮，但这条轨迹只有 {len(segments)} 轮")
        if structural is not None and structural[i]:
            out.append(0.0)
        else:
            out.append(alpha * coef[_SEGMENT_COLUMN[segments[t]]] * abs(base_adv[i]))
    return out


def apply_gca(base_adv: Sequence[float], turn_ids: Sequence[int], segments: Sequence[str], traj_type: Optional[str],
              structural: Optional[Sequence[bool]] = None, alpha: float = 0.04, group_ok: bool = True) -> list[float]:
    residual = gca_residual(base_adv, turn_ids, segments, traj_type, structural, alpha, group_ok)
    return [a + r for a, r in zip(base_adv, residual)]
