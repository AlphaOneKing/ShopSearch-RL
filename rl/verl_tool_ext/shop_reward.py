"""ShopSearch 的奖励管理器，以及 B 组的优势估计（Bi-level GAE + GCA）。由 rl/install_into_verl_tool.py 复制到
verl_tool/workers/reward_manager/shop_reward.py（verl-tool 会自动导入这个目录里的每个文件）。

配置：
    reward_model.reward_manager=shop_reward
    +reward_model.reward_kwargs.search_url=http://127.0.0.1:5631
    +reward_model.reward_kwargs.embedding_model=/路径/Qwen3-Embedding-0.6B      判分用的官方向量模型
    +reward_model.reward_kwargs.embedding_device=cuda
A 组：algorithm.adv_estimator=shop_grpo。算法就是框架自带的 GRPO（调用的是同一个函数，只用总分），
     外面多一层：先把因为基础设施故障作废的轨迹剔掉。没有作废的轨迹时结果和框架自带的 grpo 完全相同。
B 组：algorithm.adv_estimator=bi_level_gae，critic.enable=True，参数在 +algorithm.bi_level.* 下：
    gamma_turn=1.0  lambda_turn=0.95  lambda_token=1.0  mix=0.75  whiten=true
    use_gca=true  gca_alpha=0.04  gca_require_group_variance=true
两组共用：+algorithm.max_infra_fail_share=0   一步里作废的轨迹超过这个比例就报错停下。默认 0：一条都不容忍。
两组都需要先给框架打补丁（install_into_verl_tool.py 会做）：框架原本不把整批数据传给自定义的优势估计，
拿不到 critic 的估分，也拿不到"哪些轨迹作废了"。

作废的轨迹（工具服务或搜索服务出错，不是模型的错）怎么处理，分三道：
  1. 采样时整条重采（shop_agent_loop.py），所以正常情况下一批里没有作废的轨迹。
     判分发生在采样循环交出轨迹之后，重采管不到它：判分时查商品失败由奖励管理器自己等一等再判（judge_retry_waits，
     默认 3、10、30 秒各一次；判分只读不写，重判是安全的）。
  2. 重采之后仍然作废的，奖励管理器给它 infra_failed=1、总分 0。优势估计看到它，默认直接报错停止训练：
     连重采都救不回来，说明服务持续不可用，继续训练没有意义。
  3. 把上限调成大于 0（例如 0.02）时改为容忍：优势置 0、response_mask 整行清零，它不进组内归一化，
     损失里也没有它；同一道题剩下不到 2 条好轨迹时整题不用（两组规则相同）。这样做是近似的：
     框架按"每个小批有几行"给损失定权重，占位的那一行会让同小批里别的轨迹权重略微偏大，
     框架日志里的平均奖励也会把它按 0 分算进去。所以正式实验用默认的 0，容忍模式只用于调试。

逻辑都在 shopsearch 包里（rl_bridge.score_rollout、advantage_torch.shop_advantages），这个文件只是外壳。
"""

import json
import os
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import torch

_ROOT = os.environ.get("SHOPSEARCH_ROOT")
if _ROOT and _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from verl import DataProto  # noqa: E402
from verl.trainer.ppo.core_algos import register_adv_est  # noqa: E402
from verl.workers.reward_manager import register  # noqa: E402

from shopsearch.advantage_torch import rows_to_drop, shop_advantages  # noqa: E402
from shopsearch.client import SearchServiceError  # noqa: E402
from shopsearch.rl_bridge import infra_obs, score_rollout, task_from_extra  # noqa: E402
from shopsearch.sft_data import STRUCTURAL_TAGS  # noqa: E402

# 结构标签的 token 编号，GCA 不修正它们。奖励管理器初始化时用分词器填好；优势估计和它在同一个进程（训练主进程）里。
STRUCTURAL_IDS: list = []
LAST_ADV_STATS: dict = {}


def _as_list(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


@register("shop_reward")
class ShopRewardManager:
    name = "shop_reward"

    def __init__(self, tokenizer=None, num_examine=0, compute_score=None, reward_fn_key="data_source",
                 search_url="http://127.0.0.1:5631", embedding_model="", embedding_device=None,
                 allow_lexical_similarity=False, judge_retry_waits=(3.0, 10.0, 30.0), **kwargs):
        self.tokenizer = tokenizer
        self.search_url = search_url
        self.embedding_model = embedding_model
        self.embedding_device = embedding_device
        self.allow_lexical = allow_lexical_similarity
        # 判分时查商品失败（搜索服务短暂不可用）先等一等再判，一共等这几次。采样循环的整条重采发生在判分之前，
        # 管不到这里；不重判的话，一批里只要有一条轨迹在判分时碰上一次抖动，零容忍的门槛就会让整个训练停下
        self.judge_retry_waits = tuple(float(x) for x in (judge_retry_waits or ()))
        self._store = self._sim = None                   # 用到时才建：训练主进程里的那一份多数时候只做转发，不需要加载向量模型
        # 框架在采样进程里用线程池同时调用同一个奖励管理器（每条轨迹一次）。这把锁只管"初始化只做一次"。
        # 判分本身不在锁里：商品库和向量模型各自带锁（HttpProductStore、EmbeddingTitleSim），
        # 查商品的网络请求不占着向量模型，一条轨迹查商品慢了不会卡住别的轨迹
        self._lock = threading.Lock()
        if tokenizer is not None and not STRUCTURAL_IDS:
            STRUCTURAL_IDS.extend(int(i) for i in tokenizer.convert_tokens_to_ids(list(STRUCTURAL_TAGS)))

    def _judge(self):
        """调用时必须已经拿到 self._lock。两样东西都建好之后才一起挂到 self 上，别的线程不会看到建了一半的状态。"""
        if self._sim is None:
            from shopsearch.client import HttpProductStore, SearchClient
            from shopsearch.metrics import title_sim_id
            from shopsearch.rules import EmbeddingTitleSim, LexicalTitleSim
            store = HttpProductStore(SearchClient(self.search_url, timeout=20.0, retries=2), cache_size=50_000)
            if self.embedding_model:
                device = self.embedding_device
                if device in (None, "", "auto"):
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                elif str(device).startswith("cuda") and not torch.cuda.is_available():
                    # 框架的奖励进程没有申请显卡，Ray 会把显卡对它隐藏起来
                    print("[shop_reward] 这个进程里看不到显卡，判分用的向量模型改在 CPU 上运行", flush=True)
                    device = "cpu"
                if device == "cpu":
                    # Ray 给只申请 1 个 CPU 的进程设了 OMP_NUM_THREADS=1，向量模型在 CPU 上单线程很慢。机器上核很多，
                    # 这里明确多给几个线程（只影响这个判分进程）
                    torch.set_num_threads(int(os.environ.get("SHOP_REWARD_THREADS", "8")))
                print(f"[shop_reward] 判分用的向量模型放在 {device} 上", flush=True)
                sim = EmbeddingTitleSim(self.embedding_model, device=device, cache_size=50_000)   # 5 万个标题的向量约 200MB
            elif self.allow_lexical:
                sim = LexicalTitleSim()
            else:
                raise ValueError("shop_reward 需要 reward_kwargs.embedding_model（判分用的官方向量模型的路径）。"
                                 "只想冒烟、不在乎判分口径时可以设 reward_kwargs.allow_lexical_similarity=true。")
            self._sim_name = title_sim_id(self.embedding_model)
            self._store, self._sim = store, sim
        return self._store, self._sim

    def _score(self, task, infos, n_turns, store, sim):
        out, error = judge_with_retries(lambda: score_rollout(task, infos, n_turns, store, sim, self._sim_name),
                                        self.judge_retry_waits)
        if out is None:
            # 等了几轮还是查不到：不是模型的错，这条轨迹作废，不能让它带着一个瞎给的分数进训练。
            # 到这一步说明搜索服务持续不可用，后面由优势估计按上限决定停不停（默认一条都不容忍）
            out = score_rollout(task, [infra_obs("search_service_in_reward", str(error))], n_turns, store, sim, self._sim_name)
        return out

    def __call__(self, data: DataProto, return_dict=False):
        if "rm_scores" in data.batch.keys():             # 采样时已经算过：原样转发
            if return_dict:
                keys = data.meta_info.get("reward_extra_keys", [])
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": {k: data.non_tensor_batch[k] for k in keys}}
            return data.batch["rm_scores"]

        responses = data.batch["responses"]
        reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
        attention = data.batch["attention_mask"]
        prompt_length = data.batch["prompts"].shape[-1]
        extra = defaultdict(list)
        infos_all = data.non_tensor_batch.get("tool_interact_info")
        metrics_all = data.non_tensor_batch.get("verl_tool_metrics")
        for i in range(len(data)):
            task = task_from_extra(data.non_tensor_batch["extra_info"][i])
            infos = _as_list(infos_all[i]) if infos_all is not None else []
            m = metrics_all[i] if metrics_all is not None else None
            n_turns = int(m["num_turns"]) if isinstance(m, dict) and "num_turns" in m else len(infos or [])
            with self._lock:
                store, sim = self._judge()
            out = self._score(task, infos, n_turns, store, sim)
            # 框架在采样时只保留这一行的总和，所以总分放在哪个位置都一样；逐轮的奖励走 turn_rewards
            last = max(int(attention[i, prompt_length:].sum().item()) - 1, 0)
            reward_tensor[i, last] = out["score"]
            for k, v in out.items():
                extra[k].append(v)
        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": dict(extra)}
        return reward_tensor


def judge_with_retries(judge, waits=(), sleep=None, log=print):
    """调用 judge()；查商品失败（SearchServiceError）时按 waits 逐次等待后重判。全部失败返回（None, 最后一次的错误）。
    判分只读轨迹记录和商品库，重判不会改变任何状态，可以放心重来。"""
    error = None
    for attempt in range(len(waits) + 1):
        try:
            return judge(), None
        except SearchServiceError as e:
            error = e
            if attempt < len(waits):
                log(f"[shop_reward] 判分时查商品失败（{str(e)[:160]}），{waits[attempt]:.0f} 秒后重判"
                    f"（第 {attempt + 1}/{len(waits)} 次）", flush=True)
                (sleep or time.sleep)(waits[attempt])
    return None, error


def _dropped_rows(data, config, uids, min_group: int) -> torch.Tensor:
    """这一批里要剔除的轨迹，并把它们的 response_mask 整行清零（原地改，后面的 actor、critic 更新都读这一份）。"""
    n = data.batch["response_mask"].shape[0]
    raw = data.non_tensor_batch.get("infra_failed") if data is not None else None
    failed = torch.zeros(n, dtype=torch.bool) if raw is None else torch.tensor([float(x) > 0 for x in _as_list(raw)], dtype=torch.bool)
    limit = float(config.get("max_infra_fail_share", 0.0)) if config is not None else 0.0
    resamples = data.non_tensor_batch.get("shop_resamples")
    n_resampled = int(sum(float(x or 0) > 0 for x in _as_list(resamples))) if resamples is not None else 0
    scores = data.non_tensor_batch.get("score")
    if n_resampled or bool(failed.any()):
        healthy = [float(x) for x, f in zip(_as_list(scores), failed.tolist()) if not f] if scores is not None else []
        mean = f"{sum(healthy) / len(healthy):.4f}" if healthy else "—"
        print(f"[shop] 这一步 {n}条轨迹：重采过 {n_resampled} 条，重采后仍作废 {int(failed.sum())} 条；"
              f"好轨迹的平均总分 {mean}（框架日志里的平均分把作废的按 0 分算在内）", flush=True)
    drop = rows_to_drop(failed, list(uids), max_share=limit, min_group=min_group)
    if bool(drop.any()):
        reasons = _as_list(data.non_tensor_batch.get("infra_error", [""] * n))
        print(f"[shop] 这一步剔除 {int(drop.sum())}/{n} 条轨迹（其中基础设施故障 {int(failed.sum())} 条），例如："
              f"{[r for r, f in zip(reasons, failed.tolist()) if f][:3]}", flush=True)
        data.batch["response_mask"][drop.to(data.batch["response_mask"].device)] = 0
    return drop


@register_adv_est("shop_grpo")
def compute_shop_grpo_advantage(token_level_rewards, response_mask, config=None, index=None, data=None, **kwargs):
    """A 组：框架自带的 GRPO，只是先剔掉作废的轨迹。剩下的轨迹原封不动地交给框架的函数。"""
    from verl.trainer.ppo import core_algos

    if data is None:
        raise ValueError("shop_grpo 需要整批数据：确认已经运行过 rl/install_into_verl_tool.py 给框架打补丁。")
    uids = _as_list(index if index is not None else np.arange(response_mask.shape[0]))
    norm = bool(config.get("norm_adv_by_std_in_grpo", True)) if config is not None else True
    drop = _dropped_rows(data, config, uids, min_group=2).to(response_mask.device)
    if not bool(drop.any()):
        return core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards, response_mask=response_mask, index=index, norm_adv_by_std_in_grpo=norm)
    advantages = torch.zeros_like(token_level_rewards)
    returns = torch.zeros_like(token_level_rewards)
    keep = (~drop).nonzero(as_tuple=True)[0]
    if keep.numel():
        sub_index = np.asarray([uids[i] for i in keep.tolist()], dtype=object)
        # 传进来的 response_mask 是清零之前取出来的同一个张量（原地清零对它也生效），剩下的行没有被动过
        a, r = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards[keep], response_mask=response_mask[keep], index=sub_index,
            norm_adv_by_std_in_grpo=norm)
        advantages[keep], returns[keep] = a, r
    return advantages, returns


@register_adv_est("bi_level_gae")
def compute_bi_level_gae_advantage(token_level_rewards, response_mask, config=None, index=None, data=None, **kwargs):
    """B 组：Bi-level GAE（+ GCA）。返回（actor 用的优势, critic 的学习目标）。"""
    if data is None or "values" not in data.batch.keys():
        raise ValueError("bi_level_gae 需要 critic 的估分：设 critic.enable=True，并确认已经运行过 rl/install_into_verl_tool.py 给框架打补丁。")
    for key in ("turn_rewards", "gca_info"):
        if key not in data.non_tensor_batch:
            raise ValueError(f"样本里没有 {key}：奖励管理器要用 shop_reward。")
    p = (config.get("bi_level", None) if config is not None else None) or {}
    if not STRUCTURAL_IDS and p.get("use_gca", True):
        raise ValueError("结构标签的 token 编号还没有准备好（奖励管理器没有在这个进程里初始化），不能做 GCA。")
    uids = _as_list(index if index is not None else list(range(response_mask.shape[0])))
    full_mask = response_mask.clone()                     # 清零之前的样子：算优势要用完整的掩码
    drop = _dropped_rows(data, config, uids, min_group=2).to(response_mask.device)      # 纳入标准和 A 组相同
    adv, returns, stats = shop_advantages(
        response_mask=full_mask, values=data.batch["values"], token_ids=data.batch["responses"],
        turn_rewards_json=_as_list(data.non_tensor_batch["turn_rewards"]), gca_infos=_as_list(data.non_tensor_batch["gca_info"]),
        uids=uids, structural_ids=STRUCTURAL_IDS,
        gamma_turn=float(p.get("gamma_turn", 1.0)), lambda_turn=float(p.get("lambda_turn", 0.95)),
        lambda_token=float(p.get("lambda_token", 1.0)), mix=float(p.get("mix", 0.75)), whiten=bool(p.get("whiten", True)),
        use_gca=bool(p.get("use_gca", True)), gca_alpha=float(p.get("gca_alpha", 0.04)),
        gca_require_group_variance=bool(p.get("gca_require_group_variance", True)), drop=drop)
    total = token_level_rewards.sum(dim=-1)
    from_turns = torch.tensor([sum(json.loads(x)) for x in _as_list(data.non_tensor_batch["turn_rewards"])],
                              dtype=total.dtype, device=total.device)
    stats["reward_sum_mismatch"] = float((total - from_turns).abs().max())      # 应当是 0：逐轮奖励之和 = 框架记录的总分
    LAST_ADV_STATS.clear()
    LAST_ADV_STATS.update(stats)
    print(f"[bi_level_gae] {stats}", flush=True)
    return adv, returns
