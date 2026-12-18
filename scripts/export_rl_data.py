"""把题目导出成 RL 训练框架（verl-tool）读取的数据文件。

    python3 scripts/export_rl_data.py --tasks data/tasks/tasks.train.clean.jsonl --task-ids data/pools/rl_train.ids.txt \\
        --out data/rl/train.parquet --tokenizer models/Qwen3-4B
    python3 scripts/export_rl_data.py --tasks data/tasks/tasks.dev.clean.jsonl --out data/rl/dev.parquet --limit 64

每道题一行：
    prompt       初始对话（系统消息 + 澄清对话 + 用户需求）。工具清单已经拼进系统消息的正文，
                 框架套对话模板后得到的文本和 SFT 训练、评测时的开头逐字相同
    extra_info   题号、题型，以及整道题的 JSON 字符串。框架会把它原样带给工具服务和奖励管理器，判分靠它
    data_source、ability、reward_model  框架要求有的字段，这里不用它们的内容

行的顺序就是清单（或题目文件）里的顺序；训练时由框架按随机种子打乱，所以两组用同一个文件、同一个种子，
题目顺序就相同。

给了 --tokenizer 时会做两件事：逐题核对"框架套模板得到的文本"和我们评测时拼的文本是否相同；统计开头的长度，
用来确定训练配置里的 max_prompt_length。
输出 .parquet 需要 pandas 和 pyarrow（服务器上有）；本机想看内容可以把 --out 写成 .jsonl。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.pipeline import BatchMismatch, load_pool_meta, read_jsonl, stratified_head, task_fingerprint  # noqa: E402
from shopsearch.prompts import initial_messages  # noqa: E402
from shopsearch.rl_bridge import prompt_messages, task_to_extra_info  # noqa: E402


def build_rows(tasks: list[dict], max_tool_calls: int = 12, data_source: str = "shopsearch") -> list[dict]:
    return [{"data_source": data_source, "prompt": prompt_messages(t, max_tool_calls), "ability": "shopping",
             "reward_model": {"style": "rule", "ground_truth": ""}, "extra_info": task_to_extra_info(t, i)}
            for i, t in enumerate(tasks)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--task-ids", default="", help="只导出这个清单里的题，并按清单的顺序排")
    ap.add_argument("--skip-batch-check", action="store_true", help="不核对清单和题目文件是不是同一批")
    ap.add_argument("--out", required=True, help=".parquet 或 .jsonl")
    ap.add_argument("--limit", type=int, default=0, help="只导出 N 道题：按题型分层取（各题型的数量和它的占比成比例），题型内取靠前的")
    ap.add_argument("--max-tool-calls", type=int, default=12)
    ap.add_argument("--tokenizer", default="", help="分词器目录：核对文本格式并统计长度")
    args = ap.parse_args()

    if not os.path.exists(args.tasks):
        sys.exit(f"找不到文件 {args.tasks}")
    tasks = read_jsonl(args.tasks)
    by_id = {t["task_id"]: t for t in tasks}
    if len(by_id) != len(tasks):
        sys.exit("题目文件里有重复的 task_id")
    if args.task_ids:
        with open(args.task_ids, encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            sys.exit(f"清单里有 {len(missing)} 个题号不在题目文件里，例如 {missing[:3]}")
        if not args.skip_batch_check:
            try:                                  # RL 的题号清单放在分池目录里，旁边的 pools.json 记着分池时每道题的内容指纹
                fps = load_pool_meta(args.task_ids)["task_fps"]
            except BatchMismatch as e:
                sys.exit(f"{e}\n（清单不在分池目录里、确认不需要这项检查时可加 --skip-batch-check）")
            changed = [i for i in ids if fps.get(i) != task_fingerprint(by_id[i])]
            if changed:
                sys.exit(f"有 {len(changed)} 道题的内容和分池时不一样（例如 {changed[:3]}），题目文件和清单不是同一批。")
        tasks = [by_id[i] for i in ids]
    if args.limit:
        tasks = stratified_head(tasks, args.limit, lambda t: t.get("kind") or t.get("task_type"))
    if not tasks:
        sys.exit("没有要导出的题")
    rows = build_rows(tasks, args.max_tool_calls)

    if args.tokenizer:
        from transformers import AutoTokenizer

        from shopsearch.llm import CompletionClient

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        ours = CompletionClient("check", base_url="http://unused")
        lengths, bad = [], 0
        for task, row in zip(tasks, rows):
            framework = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False)
            bad += framework != ours.prompt(initial_messages(task, args.max_tool_calls))
            lengths.append(len(tok(framework, add_special_tokens=False)["input_ids"]))
        if bad:
            sys.exit(f"有 {bad} 道题，框架套模板得到的开头和评测时拼的开头不一样：训练和评测看到的格式会不一致，不能导出。")
        lengths.sort()
        print(f"文本格式核对：{len(rows)} 道题的开头与评测时逐字相同")
        print(f"开头的长度（tokens）：中位 {lengths[len(lengths) // 2]}，最长 {lengths[-1]}。训练配置里的 max_prompt_length 要不小于最长值")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.out.endswith(".jsonl"):
        with open(args.out + ".tmp", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(args.out + ".tmp", args.out)
    else:
        try:
            import pandas as pd
            import pyarrow  # noqa: F401
        except ImportError:
            sys.exit("写 parquet 需要 pandas 和 pyarrow（pip install pandas pyarrow）。只想看内容时把 --out 写成 .jsonl。")
        pd.DataFrame(rows).to_parquet(args.out + ".tmp", index=False)
        os.replace(args.out + ".tmp", args.out)
    kinds = {}
    for t in tasks:
        k = t.get("kind") or t.get("task_type")
        kinds[k] = kinds.get(k, 0) + 1
    print(f"导出 {len(rows)} 道题 → {args.out}；题型：" + "，".join(f"{k} {v}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    main()
