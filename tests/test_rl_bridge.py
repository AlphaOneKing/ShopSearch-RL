"""RL 训练框架的对接：工具服务一侧的环境、奖励管理器一侧的判分、把逐轮奖励放回 token。

verl-tool 不在本机安装，这里用一个照着它的采样循环写的小模拟器来驱动我们的代码。最重要的一条检查是：
同一个策略，走"RL 框架的路"和走"我们自己做题循环的路"，每一步的记录、最终判分、模型看到的文本都相同。
"""

import json
import os

import pytest

from conftest import CATALOG, PRODUCT_TASK, REFUSE_TASK, SHOP_TASK, VOUCHER_TASK, FakeClient
from shopsearch import advantage as adv
from shopsearch import rl_bridge
from shopsearch.client import DictProductStore
from shopsearch.llm import CompletionClient
from shopsearch.metrics import score_to_dict
from shopsearch.pipeline import atomic_write_jsonl, read_jsonl
from shopsearch.prompts import initial_messages
from shopsearch.reward import JUDGE_VERSION, score_trajectory
from shopsearch.rollout import run_episode
from shopsearch.rules import LexicalTitleSim
from shopsearch.scripted import NOISE_MODES, NoisyOraclePolicy
from shopsearch.sft_data import IM_END, IM_START
from test_pipeline import run_script
from test_sft_data import REAL_TOKENIZER, ToyTokenizer

STOP = rl_bridge.ACTION_STOP
SEP_BEFORE_OBS = f"{IM_END}\n{IM_START}user\n"                 # verl-tool 在观察前后加的分隔（enable_mtrl，角色 user）
SEP_AFTER_OBS = f"{IM_END}\n{IM_START}assistant\n"


def simulate_verl_tool(task, policy, core, max_turns=16):
    """照 verl-tool 的 VerlToolAgentLoop.run 写的模拟器。返回（response_mask, 交互记录, 模型写了几轮, 每轮开始时的上下文）。"""
    tok = ToyTokenizer()
    prompt = CompletionClient("x", base_url="http://unused").prompt(initial_messages(task))
    context, mask, infos, contexts, messages = prompt, [], [], [], initial_messages(task)
    n_turns = 0
    for step in range(max_turns + 1):
        contexts.append(context)
        text = policy(messages)
        n_turns += 1
        do_action = STOP in text
        action = text.split(STOP)[0] + STOP if do_action else text      # 框架在动作结束符处截断
        context += action
        mask += [1] * len(tok(action)["input_ids"])
        if not (do_action and step != max_turns):
            break
        obs, done, valid = core.act("traj", action, turn=step)          # 打过补丁的框架会带上"第几轮"
        infos.append(dict(obs, done=done, valid_action=valid))
        obs_block = SEP_BEFORE_OBS + obs["obs"] + SEP_AFTER_OBS
        context += obs_block
        mask += [0] * len(tok(obs_block)["input_ids"])
        if done:
            break
        messages.append({"role": "assistant", "content": action})
        messages.append({"role": "tool", "content": obs["obs"][len("<tool_response>\n"): -len("\n</tool_response>")]})
    return mask, infos, n_turns, contexts


def make_core():
    return rl_bridge.ShopToolCore(FakeClient(CATALOG), lambda: DictProductStore(CATALOG))


@pytest.mark.parametrize("task", [PRODUCT_TASK, SHOP_TASK, VOUCHER_TASK, REFUSE_TASK])
@pytest.mark.parametrize("mode", ["ok", "repeat", "wrong_final", "give_up"])
def test_rl_path_and_our_own_rollout_agree_step_by_step(task, mode):
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    ours = run_episode(task, NoisyOraclePolicy(task, mode), FakeClient(CATALOG), store)
    want = score_to_dict(score_trajectory(task, ours.steps, ours.final, store, sim), JUDGE_VERSION)

    mask, infos, n_turns, contexts = simulate_verl_tool(task, NoisyOraclePolicy(task, mode), make_core())
    steps, thinks, final = rl_bridge.episode_from_tool_info(infos, n_turns)
    assert [s.to_dict() for s in steps] == [s.to_dict() for s in ours.steps] and final == ours.final
    assert thinks == ours.thinks
    out = rl_bridge.score_rollout(task, infos, n_turns, store, sim)
    assert out["score"] == pytest.approx(want["total"]) and out["outcome"] == want["reason"]
    assert json.loads(out["turn_rewards"]) == pytest.approx(adv.turn_rewards(want))
    assert json.loads(out["gca_info"]) == {"traj_type": want["traj_type"], "segments": want["segments"]}
    # 模型在 RL 里每一轮开始时看到的文本，和评测时小模型的推理接口拼出来的逐字相同
    client = CompletionClient("x", base_url="http://unused")
    for k, context in enumerate(contexts):
        n_messages = len(initial_messages(task)) + 2 * k
        assert context == client.prompt(ours.messages[:n_messages])
    # 逐轮奖励能放回 token：每一轮一个，放在那一轮最后一个模型写的 token 上
    rewards, aligned = rl_bridge.place_turn_rewards(mask, json.loads(out["turn_rewards"]))
    assert aligned and sum(rewards) == pytest.approx(want["total"])
    runs = rl_bridge.turn_runs(mask)
    assert len(runs) == len(ours.steps) and [rewards[end - 1] for _, end in runs] == pytest.approx(adv.turn_rewards(want))
    assert all(r == 0 for i, r in enumerate(rewards) if i not in {end - 1 for _, end in runs})


def test_a_turn_without_a_complete_tool_call_ends_the_trajectory_as_an_invalid_step():
    """和我们自己的做题循环不同的地方：这种轮在 RL 框架里直接结束轨迹。记成一次无效调用，按没有提交判分。"""
    store, sim = DictProductStore(CATALOG), LexicalTitleSim()
    mask, infos, n_turns, _ = simulate_verl_tool(PRODUCT_TASK, NoisyOraclePolicy(PRODUCT_TASK, "invalid"), make_core())
    assert infos == [] and n_turns == 1
    steps, _, final = rl_bridge.episode_from_tool_info(infos, n_turns)
    assert len(steps) == 1 and steps[0].kind == "invalid" and not steps[0].valid and final is None
    out = rl_bridge.score_rollout(PRODUCT_TASK, infos, n_turns, store, sim)
    assert out["outcome"] == "no_finish" and out["finished"] == 0.0 and out["score"] < 0 and out["n_invalid_steps"] == 1.0
    rewards, aligned = rl_bridge.place_turn_rewards(mask, json.loads(out["turn_rewards"]))
    assert aligned and rewards[-1] == pytest.approx(out["score"])


def test_tool_core_keeps_one_session_per_trajectory_and_ignores_actions_after_the_end():
    core = make_core()
    search = '<think>\nSearch.\n</think>\n\n<tool_call>\n{"name": "search_products", "arguments": {"q": "mouse"}}\n</tool_call>'
    obs_a, done, valid = core.act("a", search)
    assert valid and not done and obs_a["obs"].startswith("<tool_response>\n") and obs_a["obs"].endswith("\n</tool_response>")
    obs_b, _, _ = core.act("b", search)
    assert obs_b["step"]["repeat"] is False                      # 另一条轨迹：不算重复调用
    obs_a2, _, _ = core.act("a", search)
    assert obs_a2["step"]["repeat"] is True                      # 同一条轨迹里再搜一次：重复
    bad, done, valid = core.act("a", "<think>hm</think><tool_call>not json</tool_call>")
    assert not valid and not done and bad["step"]["kind"] == "invalid" and "<tool_response>" in bad["obs"]
    finish = '<think>\nDone.\n</think>\n\n<tool_call>\n{"name": "finish", "arguments": {"status": "refuse", "product_ids": []}}\n</tool_call>'
    end, done, valid = core.act("a", finish)
    assert done and valid and end["obs"] == "" and end["final"]["status"] == "refuse"
    again, done, valid = core.act("a", search)
    assert done and not valid and again["infra_error"] == "after_done"      # 结束之后又来了别的动作：不执行，标成故障
    core.close("a")
    assert set(core.sessions) == {"b"}


def test_turn_runs_and_reward_placement_handle_truncated_trajectories():
    assert rl_bridge.turn_runs([1, 1, 0, 0, 1, 0, 1, 1, 1]) == [(0, 2), (4, 5), (6, 9)]
    assert rl_bridge.turn_runs([0, 0]) == [] and rl_bridge.turn_runs([]) == []
    rewards, aligned = rl_bridge.place_turn_rewards([1, 1, 0, 1, 0], [0.1, 0.9])
    assert aligned and rewards == [0, 0.1, 0, 0.9, 0]
    # 回复被截断：模型写了 3 轮，token 只剩 2 轮。总分放在最后一个模型写的 token 上，并报告对不上
    rewards, aligned = rl_bridge.place_turn_rewards([1, 1, 0, 1, 0], [0.1, 0.2, 0.7])
    assert not aligned and rewards == [0, 0, 0, pytest.approx(1.0), 0]
    assert rl_bridge.place_turn_rewards([0, 0], []) == ([0.0, 0.0], True)
    assert json.loads(rl_bridge.gca_info({"traj_type": "A", "segments": ["answer"]}, aligned=False)) == {"traj_type": None, "segments": []}


def test_task_travels_through_extra_info_unchanged():
    extra = rl_bridge.task_to_extra_info(dict(VOUCHER_TASK, task_id="v1", kind="voucher"), index=7)
    assert extra["index"] == 7 and extra["task_id"] == "v1" and extra["kind"] == "voucher"
    assert rl_bridge.task_from_extra(extra) == dict(VOUCHER_TASK, task_id="v1", kind="voucher")
    with pytest.raises(ValueError):
        rl_bridge.task_from_extra({"index": 0})


def test_export_writes_one_row_per_task_in_list_order(tmp_path, monkeypatch):
    tasks = [dict(t, task_id=f"t{i}", kind=k) for i, (t, k) in enumerate(
        [(PRODUCT_TASK, "product"), (SHOP_TASK, "shop"), (REFUSE_TASK, "refuse")])]
    path, ids, out = tmp_path / "tasks.jsonl", tmp_path / "ids.txt", tmp_path / "train.jsonl"
    atomic_write_jsonl(str(path), tasks)
    ids.write_text("t2\nt0\n")
    argv = ["--tasks", path, "--task-ids", ids, "--skip-batch-check", "--out", out]
    assert run_script("export_rl_data", argv, monkeypatch) == 0
    rows = read_jsonl(str(out))
    assert [r["extra_info"]["task_id"] for r in rows] == ["t2", "t0"] and [r["extra_info"]["index"] for r in rows] == [0, 1]
    assert rl_bridge.task_from_extra(rows[1]["extra_info"]) == tasks[0]
    assert rows[1]["prompt"][0]["role"] == "system" and "# Tools" in rows[1]["prompt"][0]["content"]
    assert rows[1]["prompt"][-1] == {"role": "user", "content": PRODUCT_TASK["query"]}
    ids.write_text("t2\nmissing\n")
    assert run_script("export_rl_data", argv, monkeypatch) != 0
    assert run_script("export_rl_data", ["--tasks", path, "--task-ids", ids, "--out", out], monkeypatch) != 0   # 清单旁边没有分池记录


def test_framework_prompt_equals_the_evaluation_prompt():
    if not os.path.isdir(REAL_TOKENIZER):
        pytest.skip("本机没有 Qwen3 的分词器")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(REAL_TOKENIZER)
    client = CompletionClient("x", base_url="http://unused")
    prefixed = dict(SHOP_TASK, dialogue_prefix=[{"role": "user", "content": "I need two things"},
                                                {"role": "assistant", "content": "Sure, which ones?"}])
    for task in (PRODUCT_TASK, prefixed):
        framework = tok.apply_chat_template(rl_bridge.prompt_messages(task), add_generation_prompt=True, tokenize=False)
        assert framework == client.prompt(initial_messages(task))
    # verl-tool 用对话模板生成观察前后的分隔，这里确认它生成的就是我们假定的那两段
    sep = IM_END + "\n" + tok.apply_chat_template([{"role": "system", "content": "{obs}"}], tokenize=False, add_generation_prompt=True)
    assert sep.replace("system", "user") == SEP_BEFORE_OBS + "{obs}" + SEP_AFTER_OBS


def test_all_noise_modes_are_covered_here():
    assert set(NOISE_MODES) == {"ok", "repeat", "invalid", "wrong_final", "give_up"}


def test_full_advantage_pipeline_on_simulated_rollouts():
    torch = pytest.importorskip("torch")
    from shopsearch import advantage_torch
    assert advantage_torch.self_check_masked(n_cases=30) > 30
