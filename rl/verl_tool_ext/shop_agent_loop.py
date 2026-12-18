"""ShopSearch 的采样循环：在 verl-tool 自带的多轮采样循环外面加两层保护。由 rl/install_into_verl_tool.py 复制到
verl_tool/agent_loop/shop_agent_loop.py。

配置（rl/run_rl.sh 会写好）：
    actor_rollout_ref.rollout.agent.default_agent_loop=shop_agent
    actor_rollout_ref.rollout.agent.agent_loop_config_path=<一个 yaml 文件>，内容是
        - name: shop_agent
          _target_: verl_tool.agent_loop.shop_agent_loop.ShopAgentLoop
    （框架只自动登记它自带的几个采样循环，别的要靠这个文件告诉它类在哪里）

两层保护：
  1. 一次工具请求彻底失败时不让异常往外抛。框架在请求成功返回 JSON 之后就不再重试，接着直接按字段取值；
     工具服务回了一个缺字段的 200 时会在那里抛 KeyError，整条轨迹（连同同一批的其他轨迹）跟着出错。
     这里接住，换成一条带故障标记的交互记录，轨迹正常结束。
  2. 因为基础设施故障而作废的轨迹，整条重新采样（最多 SHOP_TRAJ_RETRIES 次，默认 2）。
     这样进入训练的一批里几乎不会有作废的轨迹。作废的轨迹留在批里占位是有代价的：它虽然不产生梯度，
     但框架按"每个小批有几行"给损失定权重，占位的那一行会让同一个小批里其他轨迹的权重偏大。
     重采之后还作废，说明服务持续不可用，由优势估计那一步按上限决定停不停（默认一条都不容忍）。

逻辑都在 shopsearch.rl_bridge 里，这个文件只是外壳。
"""

import logging
import os
import sys

from .agent_loop import register
from .verltool_agent_loop import VerlToolAgentLoop

_ROOT = os.environ.get("SHOPSEARCH_ROOT")
if _ROOT and _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from shopsearch.rl_bridge import infra_failure, tool_failure_record  # noqa: E402

logger = logging.getLogger(__name__)
TRAJ_RETRIES = int(os.environ.get("SHOP_TRAJ_RETRIES", "2"))


@register("shop_agent")
class ShopAgentLoop(VerlToolAgentLoop):

    async def interact_with_tool_server(self, traj_id, action, do_action, extra_fields=None, is_last_step=False):
        try:
            return await super().interact_with_tool_server(traj_id, action, do_action, extra_fields, is_last_step)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[shop_agent] tool request failed for traj_id={traj_id}: {e!r}")
            return tool_failure_record(traj_id, action, "tool_request", repr(e))

    async def run(self, sampling_params, **kwargs):
        output = None
        for attempt in range(TRAJ_RETRIES + 1):
            output = await super().run(sampling_params, **kwargs)
            broken = infra_failure(output.extra_fields.get("tool_interact_info"))
            if not broken:
                break
            logger.warning(f"[shop_agent] trajectory hit an infrastructure failure ({broken}); "
                           f"{'resampling' if attempt < TRAJ_RETRIES else 'giving up'} (attempt {attempt + 1}/{TRAJ_RETRIES + 1})")
        output.extra_fields["shop_resamples"] = float(attempt)      # 这条轨迹重采了几次，优势估计那一步会汇总打印
        return output
