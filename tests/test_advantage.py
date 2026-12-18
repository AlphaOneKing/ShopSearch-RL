"""优势估计（GRPO、GAE、Bi-level GAE）和 GCA 修正。每条规则都用能手算的小例子核对。"""

import pytest

from conftest import CATALOG, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import advantage as adv
from shopsearch import sft_data
from shopsearch.client import DictProductStore
from shopsearch.metrics import score_to_dict
from shopsearch.reward import JUDGE_VERSION, score_trajectory
from shopsearch.rollout import run_episode, to_sft_sample
from shopsearch.rules import LexicalTitleSim
from shopsearch.scripted import NoisyOraclePolicy
from test_sft_data import ToyTokenizer

approx = pytest.approx


# ---------------------------------------------------------------- 奖励放到 token 上

def test_turn_rewards_add_the_terminal_score_to_the_last_turn_and_sum_to_the_total():
    score = {"step_rewards": [0.1, -0.05, 0.0], "terminal": 1.0}
    assert adv.turn_rewards(score) == approx([0.1, -0.05, 1.0])
    assert sum(adv.turn_rewards(score)) == approx(1.05)
    # 一轮都没写出来：仍然保证"各轮之和等于总分"，不能把终局分丢掉
    assert adv.turn_rewards({"step_rewards": [], "terminal": -0.2}) == [-0.2]


def test_rewards_sit_on_the_last_token_of_each_turn():
    rewards, boundary = adv.place_on_tokens([3, 1, 2], [0.5, -1.0, 2.0])
    assert rewards == [0, 0, 0.5, -1.0, 0, 2.0]
    assert boundary == [False, False, True, True, False, True]
    with pytest.raises(ValueError):
        adv.place_on_tokens([3, 1], [0.5])
    with pytest.raises(ValueError):
        adv.place_on_tokens([3, 0], [0.5, 1.0])


# ---------------------------------------------------------------- Bi-level GAE

def test_two_clock_gae_matches_a_hand_computed_example():
    # 两轮：第一轮 2 个 token，第二轮 1 个 token
    v0, v1, v2 = 0.2, 0.5, 0.4
    r1, r2 = 0.1, 1.0
    g, lam = 0.9, 0.8
    rewards, boundary = adv.place_on_tokens([2, 1], [r1, r2])
    a = adv.variable_clock_gae([v0, v1, v2], rewards, boundary, gamma_turn=g, lambda_turn=lam, lambda_token=1.0)
    a2 = r2 - v2                                   # 最后一个 token：后面没有了
    a1 = (r1 + g * v2 - v1) + g * lam * a2         # 第一轮的最后一个 token：跨轮，用轮的折扣
    a0 = (0 + 1.0 * v1 - v0) + 1.0 * 1.0 * a1      # 轮内的 token：不打折
    assert a == approx([a0, a1, a2])


def test_with_no_discount_the_advantage_is_future_reward_minus_value():
    values = [0.3, -0.1, 0.7, 0.2, 0.0]
    rewards, boundary = adv.place_on_tokens([2, 2, 1], [0.5, -0.2, 1.0])
    a = adv.variable_clock_gae(values, rewards, boundary, 1.0, 1.0, 1.0)
    future = [1.3, 1.3, 0.8, 0.8, 1.0]             # 从这个 token 往后（含本轮）还能拿到的奖励
    assert a == approx([f - v for f, v in zip(future, values)])


def test_how_much_the_model_writes_in_a_turn_does_not_change_the_credit():
    """一轮里写 2 个 token 还是 200 个 token，只要估分相同，这一轮和之前各轮得到的优势都一样。"""
    def run(n_tokens_in_middle_turn):
        lengths = [3, n_tokens_in_middle_turn, 2]
        rewards, boundary = adv.place_on_tokens(lengths, [0.1, 0.2, 1.0])
        values = [0.5] * 3 + [0.6] * n_tokens_in_middle_turn + [0.8] * 2
        a, _ = adv.bi_level_gae(values, rewards, boundary, gamma_turn=0.95, lambda_turn=0.9, lambda_token=1.0, mix=1.0)
        return a[:3], a[3], a[-2:]

    short, long_ = run(2), run(200)
    assert short[0] == approx(long_[0]) and short[1] == approx(long_[1]) and short[2] == approx(long_[2])
    # 同一轮里估分相同的 token，优势也相同：轮级的功过完整传到这一轮的第一个 token
    rewards, boundary = adv.place_on_tokens([4], [1.0])
    a, _ = adv.bi_level_gae([0.3] * 4, rewards, boundary, mix=1.0)
    assert a == approx([0.7] * 4)


def test_with_a_zero_critic_each_turn_gets_its_own_and_discounted_later_rewards():
    rewards, boundary = adv.place_on_tokens([2, 3, 1], [0.1, 0.2, 1.0])
    a, returns = adv.bi_level_gae([0.0] * 6, rewards, boundary, gamma_turn=1.0, lambda_turn=0.5, lambda_token=1.0, mix=1.0)
    turn3, turn2 = 1.0, 0.2 + 0.5 * 1.0
    turn1 = 0.1 + 0.5 * turn2
    assert a == approx([turn1, turn1, turn2, turn2, turn2, turn3]) and returns == approx(a)


def test_mix_interpolates_between_the_plain_and_the_two_clock_estimator():
    values = [0.3, -0.1, 0.7, 0.2, 0.0, 0.4]
    rewards, boundary = adv.place_on_tokens([2, 3, 1], [0.5, -0.2, 1.0])
    kw = dict(gamma_turn=0.9, lambda_turn=0.8, lambda_token=1.0)
    two, _ = adv.bi_level_gae(values, rewards, boundary, mix=1.0, **kw)
    plain, _ = adv.bi_level_gae(values, rewards, boundary, mix=0.0, **kw)
    mixed, returns = adv.bi_level_gae(values, rewards, boundary, mix=0.75, **kw)
    assert two == approx(adv.variable_clock_gae(values, rewards, boundary, 0.9, 0.8, 1.0))
    assert plain == approx(adv.variable_clock_gae(values, rewards, boundary, 1.0, 1.0, 1.0))      # 普通版：跨轮也不打折
    assert mixed == approx([p + 0.75 * (t - p) for p, t in zip(plain, two)])
    assert returns == approx([a + v for a, v in zip(mixed, values)])                              # critic 的目标 = 优势 + 估分
    assert two != approx(plain)


def test_two_clocks_collapse_to_plain_gae_when_turns_are_not_treated_differently():
    """跨轮和轮内用同样的折扣时，双时钟就退化成普通 GAE（方案里提醒过的情况）。"""
    values = [0.3, -0.1, 0.7, 0.2, 0.0]
    rewards, boundary = adv.place_on_tokens([2, 2, 1], [0.5, -0.2, 1.0])
    same, _ = adv.bi_level_gae(values, rewards, boundary, gamma_turn=1.0, lambda_turn=0.95, lambda_token=0.95, mix=1.0)
    token, token_returns = adv.token_gae(values, rewards, gamma=1.0, lam=0.95)
    assert same == approx(token) and token_returns == approx([a + v for a, v in zip(token, values)])


def test_token_gae_matches_the_textbook_recursion():
    values, rewards = [0.5, 0.4, 0.3], [0.0, 0.0, 1.0]
    g, lam = 0.99, 0.9
    d2 = 1.0 - 0.3
    d1 = 0.0 + g * 0.3 - 0.4
    d0 = 0.0 + g * 0.4 - 0.5
    a, _ = adv.token_gae(values, rewards, gamma=g, lam=lam)
    assert a == approx([d0 + g * lam * (d1 + g * lam * d2), d1 + g * lam * d2, d2])


def test_bi_level_gae_rejects_bad_parameters_and_misaligned_inputs():
    with pytest.raises(ValueError):
        adv.bi_level_gae([0.0], [1.0], [True], gamma_turn=1.2)
    with pytest.raises(ValueError):
        adv.bi_level_gae([0.0], [1.0], [True], mix=float("nan"))
    with pytest.raises(ValueError):
        adv.variable_clock_gae([0.0, 0.0], [1.0], [True], 1.0, 1.0, 1.0)


# ---------------------------------------------------------------- GRPO

def test_grpo_advantage_is_the_score_standardised_within_the_group():
    a = adv.grpo_advantages([1.0, 0.0, 0.0, 1.0])
    std = (4 * 0.25 / 3) ** 0.5                     # 样本标准差
    assert a == approx([0.5 / std, -0.5 / std, -0.5 / std, 0.5 / std], rel=1e-4)
    assert sum(a) == approx(0.0, abs=1e-9)
    assert adv.grpo_advantages([0.7, 0.7, 0.7]) == approx([0.0, 0.0, 0.0])      # 几条一样好：没有信号
    assert adv.grpo_advantages([0.7]) == [0.7] and adv.grpo_advantages([]) == []


# ---------------------------------------------------------------- GCA

BASE = [0.4, 0.4, -0.2, -0.2, 0.3, 0.3]
TURNS = [0, 0, 1, 1, 2, 2]


def test_gca_coefficients_follow_the_table():
    segments = ["valid_search", "redundant_search", "answer"]
    expect = {"A": (0.5, -0.1, 1.0), "B1": (0.5, -0.2, -1.0), "B2": (0.5, -0.1, 0.0), "D": (0.0, -0.2, -0.1)}
    for kind, (c_valid, c_redundant, c_answer) in expect.items():
        r = adv.gca_residual(BASE, TURNS, segments, kind, alpha=0.04)
        assert r == approx([0.04 * c_valid * 0.4] * 2 + [0.04 * c_redundant * 0.2] * 2 + [0.04 * c_answer * 0.3] * 2)
    assert adv.GCA_COEF == expect


def test_gca_rewards_the_search_and_blames_the_answer_when_evidence_was_found_but_the_answer_is_wrong():
    segments = ["valid_search", "valid_search", "answer"]
    out = adv.apply_gca(BASE, TURNS, segments, "B1", alpha=0.04)
    assert all(o > b for o, b in zip(out[:4], BASE[:4]))            # 搜索的 token：往上修（哪怕原来的优势是负的）
    assert all(o < b for o, b in zip(out[4:], BASE[4:]))            # 作答的 token：往下修
    assert out[2] == approx(-0.2 + 0.04 * 0.5 * 0.2)


def test_gca_treats_invalid_calls_as_redundant_search():
    r = adv.gca_residual(BASE, TURNS, ["invalid", "valid_search", "answer"], "A", alpha=0.04)
    assert r[:2] == approx([0.04 * -0.1 * 0.4] * 2)


def test_gca_leaves_untouched_what_it_must_not_touch():
    segments = ["valid_search", "redundant_search", "answer"]
    zeros = [0.0] * 6
    assert adv.gca_residual(BASE, TURNS, segments, "C") == zeros                     # 没找到证据也没答对
    assert adv.gca_residual(BASE, TURNS, segments, None) == zeros                    # 拒绝题、无解题
    assert adv.gca_residual(BASE, TURNS, segments, "A", group_ok=False) == zeros     # 这道题的几条轨迹得分完全一样
    structural = [True, False, False, True, False, True]                             # 结构标签不修正
    r = adv.gca_residual(BASE, TURNS, segments, "B1", structural=structural, alpha=0.04)
    assert [x == 0 for x in r] == structural
    assert adv.apply_gca(BASE, TURNS, segments, "C") == BASE
    assert adv.group_has_variance([1.0, 0.0]) and not adv.group_has_variance([0.7, 0.7]) and not adv.group_has_variance([1.0])


def test_gca_checks_alignment():
    with pytest.raises(ValueError):
        adv.gca_residual(BASE, TURNS[:-1], ["answer"] * 3, "A")
    with pytest.raises(ValueError):
        adv.gca_residual(BASE, TURNS, ["answer"] * 2, "A")          # token 标到了第 3 轮，轨迹只有 2 轮


# ---------------------------------------------------------------- 从一局真实的对话走到逐 token 的优势

@pytest.mark.parametrize("task,mode", [(SHOP_TASK, "ok"), (VOUCHER_TASK, "repeat"), (SHOP_TASK, "wrong_final")])
def test_a_real_episode_can_be_turned_into_token_level_advantages(task, mode):
    store = DictProductStore(CATALOG)
    ep = run_episode(task, NoisyOraclePolicy(task, mode), FakeClient(CATALOG), store)
    score = score_to_dict(score_trajectory(task, ep.steps, ep.final, store, LexicalTitleSim()), JUDGE_VERSION)
    layout = sft_data.token_turns(to_sft_sample(ep), ToyTokenizer())
    n_turns = len(ep.steps)
    assert len(layout["turn_lengths"]) == n_turns == len(score["segments"])          # 每一步工具调用对应一轮
    action = [t for t in layout["turn_ids"] if t >= 0]
    assert action == sorted(action) and set(action) == set(range(n_turns))
    per_turn = adv.turn_rewards(score)
    assert sum(per_turn) == approx(score["total"])
    rewards, boundary = adv.place_on_tokens(layout["turn_lengths"], per_turn)
    assert len(rewards) == len(action) and sum(boundary) == n_turns
    structural = [s for s, t in zip(layout["structural"], layout["turn_ids"]) if t >= 0]
    assert sum(structural) == 5 * n_turns        # 每轮正好 5 个结构标签：<think> </think> <tool_call> </tool_call> <|im_end|>
    base, returns = adv.bi_level_gae([0.0] * len(action), rewards, boundary)
    assert base[-1] == approx(per_turn[-1]) and returns == approx(base)
    out = adv.apply_gca(base, action, score["segments"], score["traj_type"], structural)
    changed = [i for i, (a, b) in enumerate(zip(out, base)) if a != b]
    assert all(not structural[i] for i in changed)
    if score["traj_type"] == "A":
        assert changed and all(out[i] > base[i] for i in changed if score["segments"][action[i]] != "redundant_search")
    assert score["traj_type"] == {"ok": "A", "repeat": "A", "wrong_final": "B1"}[mode]


def test_token_turns_skips_turns_that_are_not_the_policys():
    task = dict(SHOP_TASK, dialogue_prefix=[{"role": "user", "content": "I need two things"},
                                            {"role": "assistant", "content": "Sure, which ones?"}])
    store = DictProductStore(CATALOG)
    ep = run_episode(task, NoisyOraclePolicy(task, "ok"), FakeClient(CATALOG), store)
    layout = sft_data.token_turns(to_sft_sample(ep), ToyTokenizer())
    assert len(layout["turn_lengths"]) == len(ep.steps)                              # 澄清对话里的那一轮不算
    assert len(layout["input_ids"]) == len(layout["turn_ids"]) == len(layout["structural"])


def test_batched_version_agrees_with_the_reference():
    pytest.importorskip("torch")
    from shopsearch import advantage_torch
    assert advantage_torch.self_check(n_cases=60) > 60
