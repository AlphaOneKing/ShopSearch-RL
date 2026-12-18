"""ShopSearch 的环境，包成 verl-tool 的一个工具。由 rl/install_into_verl_tool.py 复制到
verl_tool/servers/tools/shop_env.py（verl-tool 按这个目录里的文件名找工具）。

启动（框架自带的 finish 工具总是会自动加载，它负责在轨迹结束时通知各工具清理状态；--tool_type 只写 shop_env，
写成 "shop_env,finish" 会被命令行解析器变成元组而启动失败）：
    SHOPSEARCH_ROOT=/项目根目录 SHOP_SEARCH_URL=http://127.0.0.1:5631 \\
        python -m verl_tool.servers.serve --tool_type shop_env --workers_per_tool 8 --host ... --port ...

每条轨迹的环境状态（一个 ShopSession）存在这个进程的内存里。verl-tool 的路由按轨迹编号做一致性哈希，
同一条轨迹的请求总是发到同一个工作进程，所以这样存是安全的；不要打开 --use_ray。
工具服务进程中途重启的话内存里的会话就没了：之后到达的第 1 轮及以后的请求会得到 session_lost，那条轨迹作废，不会悄悄从头开始。

逻辑都在 shopsearch.rl_bridge.ShopToolCore 里，这个文件只是外壳。
"""

import os
import sys

from .base import BaseTool, register_tool

_ROOT = os.environ.get("SHOPSEARCH_ROOT")
if _ROOT and _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from shopsearch.client import HttpProductStore, SearchClient  # noqa: E402
from shopsearch.rl_bridge import ACTION_STOP, ShopToolCore, infra_obs  # noqa: E402


@register_tool
class ShopEnvTool(BaseTool):
    tool_type = "shop_env"

    def __init__(self, num_workers=1, **kwargs):
        super().__init__(num_workers)
        # 搜索请求的总耗时上限（3 次 × 20 秒，加上重试间隔约 1 分钟）要小于框架等工具的时间（run_rl.sh 里设成 120 秒），
        # 否则框架那边已经超时重发了，这边的旧请求还在占着线程
        client = SearchClient(os.environ.get("SHOP_SEARCH_URL", "http://127.0.0.1:5631"),
                              timeout=float(os.environ.get("SHOP_SEARCH_TIMEOUT", "20")), retries=2)
        self.core = ShopToolCore(client, lambda: HttpProductStore(client),
                                 max_tool_calls=int(os.environ.get("SHOP_MAX_TOOL_CALLS", "12")),
                                 idle_ttl=float(os.environ.get("SHOP_SESSION_TTL", "1800")),
                                 max_sessions=int(os.environ.get("SHOP_MAX_SESSIONS", "4096")))
        self._n_requests = 0

    def get_usage_inst(self):
        return "Write a brief reasoning in <think></think>, then exactly one tool call in <tool_call></tool_call>."

    def parse_action(self, action: str):
        return action, ACTION_STOP in action

    def has_env(self, trajectory_id):
        return trajectory_id in self.core.sessions

    def delete_env(self, trajectory_id):
        self.core.close(trajectory_id)

    def get_env_cache_keys(self):
        return list(self.core.sessions.keys())

    def conduct_action(self, trajectory_id, action, extra_field):
        # shop_turn 是框架告诉我们的"第几轮"（install_into_verl_tool.py 打的补丁加的），用来识别被重发的请求。
        # 轨迹结束后不在这里删会话：结束那一轮的请求也可能被重发，要能原样再答一次。删除由框架的清理请求（finish 工具）
        # 或空闲回收来做。任何异常都不往外抛：框架会把它包成一条"动作无效"的记录，和模型写错了分不开。
        turn = (extra_field or {}).get("shop_turn")
        try:
            result = self.core.act(trajectory_id, action, turn=turn)
        except Exception as e:  # noqa: BLE001
            result = (infra_obs("env_exception", repr(e)), True, False)
        self._n_requests += 1
        if self._n_requests % 2000 == 0:
            print(f"[shop_env] 请求 {self._n_requests}，活跃会话 {len(self.core.sessions)}，{self.core.stats}", flush=True)
        return result
