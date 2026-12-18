"""把 ShopSearch 的工具和奖励管理器装进 verl-tool，并给框架打两处补丁。

    python3 rl/install_into_verl_tool.py /路径/verl-tool            安装（可重复运行）
    python3 rl/install_into_verl_tool.py /路径/verl-tool --check    只检查，不改任何文件

做五件事：
  1. 复制 rl/verl_tool_ext/shop_env.py         → verl_tool/servers/tools/
  2. 复制 rl/verl_tool_ext/shop_reward.py      → verl_tool/workers/reward_manager/
  3. 复制 rl/verl_tool_ext/shop_agent_loop.py  → verl_tool/agent_loop/（采样循环：工具请求失败不抛异常、作废的轨迹重采）
  4. 修改 verl/verl/trainer/ppo/ray_trainer.py 的 compute_advantage()：调用我们的两个优势估计（shop_grpo、bi_level_gae）时，
     把整批数据也传进去。框架原本只传奖励和掩码：拿不到 critic 的估分，Bi-level GAE 没法算；也拿不到
     "哪些轨迹因为基础设施故障作废了"，没法把它们从训练里剔除。别的估计方法不受影响。
  5. 修改 verl_tool/agent_loop/verltool_agent_loop.py：每次向工具服务发请求时带上"这是这条轨迹的第几轮"。
     框架的工具请求超时后会原样重发，没有这个编号，工具服务分不清"同一个请求被重发"和"模型又写了一遍同样的调用"，
     重发的请求会被再执行一次（多扣一次调用次数、记成重复调用，甚至把已经提交的轨迹改判）。

写这些代码时对照的是 verl-tool 提交 383d4b1（自带 verl 0.7.0.dev）。版本不同时补丁的位置可能对不上，
脚本会报错停下而不是乱改；这时要对照新版本的源码重新确认插入点。

--check 核对的是补丁的完整内容：每一处补丁的全文必须在目标文件里正好出现一次。只留着标记行、实际代码被改掉的情况会报错。
"""

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COPIES = [("verl_tool_ext/shop_env.py", "verl_tool/servers/tools/shop_env.py"),
          ("verl_tool_ext/shop_reward.py", "verl_tool/workers/reward_manager/shop_reward.py"),
          ("verl_tool_ext/shop_agent_loop.py", "verl_tool/agent_loop/shop_agent_loop.py")]
MARK = "# ShopSearch:"
# 每一处补丁：目标文件、插入点（原文里必须正好出现一次）、插在插入点之前还是之后、补丁全文、早先版本的补丁全文（升级时替换掉）
PATCHES = [
    {
        "target": "verl/verl/trainer/ppo/ray_trainer.py",
        "anchor": "        # calculate advantage estimator\n        advantages, returns = adv_estimator_fn(**adv_kwargs)\n",
        "where": "before",
        "patch": ("        " + MARK + " our estimators need the whole batch (critic values, per-trajectory labels, infra-failure flags)\n"
                  "        if str(getattr(adv_estimator, \"value\", adv_estimator)) in (\"bi_level_gae\", \"shop_grpo\"):\n"
                  "            adv_kwargs[\"data\"] = data\n\n"),
        "old": [("        # ShopSearch: Bi-level GAE needs the critic values and the per-trajectory labels from the reward manager\n"
                 "        if str(getattr(adv_estimator, \"value\", adv_estimator)) == \"bi_level_gae\":\n"
                 "            adv_kwargs[\"data\"] = data\n\n")],
    },
    {
        "target": "verl_tool/agent_loop/verltool_agent_loop.py",
        "anchor": "                extra_fields = kwargs.get(\"extra_info\", {}).copy()\n",
        "where": "after",
        "patch": ("                extra_fields[\"shop_turn\"] = step  " + MARK + " turn index, so the tool server can recognise a retried request\n"),
        "old": [],
    },
    # 下面两处：框架的"分块算对数概率"（use_fused_kernels=True，torch 后端）中间用 32 位算，返回时却转回了输入的精度。
    # 训练时开着 16 位自动混合精度，于是 actor、旧策略、参考策略的对数概率全是 16 位：1.0 附近的最小间隔是 0.0078，
    # PPO 的比值 exp(新 - 旧) 和 KL 项 exp(x) - x - 1 都在这个精度下算，学习率 1e-6 时每步的变化比这个间隔还小，
    # KL 项算出来经常是 0 甚至负数，它的梯度大面积为 0（第十轮审核 Gemini 发现并复现）。
    # 改成保持 32 位返回：16K 个 token 只多占 64KB 显存。不开这个开关时框架本来返回的就是 32 位。
    {
        "target": "verl/verl/utils/experimental/torch_functional.py",
        "anchor": "    return token_log_probs.to(orig_dtype), entropy.to(orig_dtype)\n",
        "where": "replace",
        "patch": "    return token_log_probs, entropy  " + MARK + " keep float32; bf16 log-probs break the PPO ratio and the KL term\n",
        "old": [],
    },
    {
        "target": "verl/verl/utils/experimental/torch_functional.py",
        "anchor": ("        log_probs = hidden_states.new_zeros(T, requires_grad=output_requires_grad)\n"
                   "        entropy = hidden_states.new_zeros(T, requires_grad=output_requires_grad)\n"),
        "where": "replace",
        "patch": ("        " + MARK + " float32 output buffers (see the note on _fused_linear_for_ppo_fwd)\n"
                  "        log_probs = hidden_states.new_zeros(T, dtype=torch.float32, requires_grad=output_requires_grad)\n"
                  "        entropy = hidden_states.new_zeros(T, dtype=torch.float32, requires_grad=output_requires_grad)\n"),
        "old": [],
    },
]


def plan(source: str, p: dict) -> tuple[str, str]:
    """返回（状态, 打好补丁后的全文）。状态：ok 已经打好；todo 需要打；error:... 对不上。"""
    for old in p["old"]:
        if old in source:
            source = source.replace(old, "")
    n_patch, n_anchor = source.count(p["patch"]), source.count(p["anchor"])
    if p["where"] == "replace":
        # 替换型：原文（anchor）换成补丁全文。打好之后原文不应当还在
        if n_patch == 1 and n_anchor == 0:
            return "ok", source
        if n_patch == 0 and n_anchor == 1:
            return "todo", source.replace(p["anchor"], p["patch"])
        return f"error:要替换的原文出现 {n_anchor} 次、补丁出现 {n_patch} 次，应当是其中一个正好 1 次、另一个 0 次", source
    if n_anchor != 1:
        return f"error:插入点出现 {n_anchor} 次，应当正好 1 次", source
    if n_patch == 1:
        pos, a = source.index(p["patch"]), source.index(p["anchor"])
        right_place = pos + len(p["patch"]) == a if p["where"] == "before" else a + len(p["anchor"]) == pos
        return ("ok" if right_place else "error:补丁不在插入点旁边"), source
    if n_patch > 1:
        return f"error:补丁出现了 {n_patch} 次", source
    if MARK in source.replace(p["patch"], "") and p["patch"].split(MARK)[1][:25] in source:
        return "error:找到了补丁的标记行，但补丁内容不完整（被改过）。请把这个文件恢复成原样后重新安装", source
    done = source.replace(p["anchor"], p["patch"] + p["anchor"] if p["where"] == "before" else p["anchor"] + p["patch"])
    return "todo", done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("verl_tool_dir")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.verl_tool_dir)
    for rel in ["verl_tool/servers/tools/base.py", "verl_tool/workers/reward_manager/__init__.py"] + sorted({p["target"] for p in PATCHES}):
        if not os.path.exists(os.path.join(root, rel)):
            sys.exit(f"{root} 不像是 verl-tool 的目录：找不到 {rel}")
    plans = []
    texts = {}                               # 目标文件 → [原文, 打完到目前为止的全文]。同一个文件可以有几处补丁，要接着上一处的结果打
    for p in PATCHES:
        if p["target"] not in texts:
            with open(os.path.join(root, p["target"]), encoding="utf-8") as f:
                original = f.read()
            texts[p["target"]] = [original, original]
        current = texts[p["target"]][1]
        state, patched = plan(current, p)
        if state.startswith("error"):
            sys.exit(f"{p['target']}：{state[6:]}。verl-tool 的版本和写补丁时不同，或者文件被手工改过，"
                     "需要对照源码重新确认。没有修改任何文件。")
        if state == "ok" and patched != current:
            state = "todo"                   # 文件里是早先版本的补丁：要换成现在的
        texts[p["target"]][1] = patched
        plans.append((p, state, patched))
    status = []
    for src, dst in COPIES:
        a, b = os.path.join(HERE, src), os.path.join(root, dst)
        same = os.path.exists(b) and open(a, encoding="utf-8").read() == open(b, encoding="utf-8").read()
        status.append((dst, same))
    if args.check:
        for dst, same in status:
            print(f"{'已是最新' if same else '需要复制'}  {dst}")
        for p, state, _ in plans:
            print(f"{'已打补丁' if state == 'ok' else '需要打补丁'}  {p['target']}")
        sys.exit(0 if all(state == "ok" for _, state, _ in plans) and all(s for _, s in status) else 1)
    for (src, dst), (_, same) in zip(COPIES, status):
        if not same:
            shutil.copyfile(os.path.join(HERE, src), os.path.join(root, dst))
        print(f"{'已是最新' if same else '已复制  '}  {dst}")
    for rel, (original, final) in texts.items():
        if final != original:                # 每个文件只写一次，写的是所有补丁都打完的结果
            target = os.path.join(root, rel)
            with open(target + ".tmp", "w", encoding="utf-8") as f:
                f.write(final)
            os.replace(target + ".tmp", target)
    for p, state, patched in plans:
        print(f"{'已打过补丁' if state == 'ok' else '已打补丁  '}  {p['target']}")
    print("完成。启动训练前设置环境变量 SHOPSEARCH_ROOT 为本项目的根目录。")


if __name__ == "__main__":
    main()
