"""核对一个服务的回答是不是我们期望的那个服务给的。启动脚本用：从标准输入读 JSON，合格时退出码 0。

    curl -fsS http://127.0.0.1:5631/health | python3 scripts/check_service.py search [--docs N]
    curl -fsS -X POST .../get_observation -d '...' | python3 scripts/check_service.py tool

只看"回答里有没有某个词"是不够的：{"docs": null} 里也有 docs，{"step": {}} 里也有 step。

search  搜索服务的 /health：服务名对、商品数是正整数、带着索引内容的指纹（index_id，旧版服务没有）；
        给了 --docs / --index-id 时还要正好等于它（确认是同一份索引）。合格时打印"商品数（索引 指纹）"。
tool    工具服务对一条"格式不对的动作"的回答：应当是我们的环境给出的第 0 步无效调用，轨迹没有结束。
"""

import argparse
import json
import sys


def check_search(data, docs=None, index_id=None) -> str:
    if not isinstance(data, dict) or data.get("service") != "shopsearch-fast":
        return "不是 ShopSearch 的搜索服务（或者是没有 /health 接口的旧版）"
    n = data.get("docs")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        return f"商品数不对：{n!r}"
    if docs is not None and n != docs:
        return f"索引里有 {n} 个商品，期望 {docs} 个：不是同一份索引"
    if not isinstance(data.get("index_id"), str) or not data["index_id"]:
        return "回答里没有索引内容的指纹（index_id）：是旧版的搜索服务，先重新编译并重启它"
    if index_id is not None and data["index_id"] != index_id:
        return f"索引内容的指纹是 {data['index_id']}，期望 {index_id}：不是同一份索引"
    return ""


def check_tool(data) -> str:
    try:
        (obs,), (done,), (valid,) = data["observations"], data["dones"], data["valids"]
        step = obs["step"]
    except (KeyError, TypeError, ValueError):
        return "回答的结构不对（应当有各含一项的 observations / dones / valids，观察里有 step）"
    if obs.get("infra_error"):
        return f"环境报告了故障：{obs['infra_error']} {obs.get('infra_detail', '')}"
    if not isinstance(step, dict) or step.get("kind") != "invalid" or step.get("valid") is not False or step.get("index") != 0:
        return f"不是预期的第 0 步无效调用：{str(step)[:120]}"
    if done or valid or not str(obs.get("obs", "")).startswith("<tool_response>"):
        return "轨迹不应当结束，观察应当是一段 <tool_response>"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["search", "tool"])
    ap.add_argument("--docs", type=int, default=None)
    ap.add_argument("--index-id", default=None)
    args = ap.parse_args()
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except ValueError:
        sys.exit(f"回答不是 JSON：{raw[:120]!r}")
    problem = check_search(data, args.docs, args.index_id) if args.kind == "search" else check_tool(data)
    if problem:
        sys.exit(f"{problem}（回答：{raw[:160]!r}）")
    if args.kind == "search":
        print(f"{data['docs']}（索引 {data['index_id']}）")


if __name__ == "__main__":
    main()
