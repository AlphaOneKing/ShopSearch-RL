"""模仿学习（SFT）：让小模型照着老师做对的轨迹学。第一阶段 E1a 和第二阶段 E1b 都用这个脚本。

第一阶段（方案 v1.1 第 4.1 节），在服务器上：
    python3 scripts/train_sft.py --model models/Qwen3-4B \\
        --train data/teacher/sft.jsonl data/teacher_topup/sft.jsonl --out runs/e1a

第二阶段（第 4.2 节）：从 E1a 的权重接着训，纠错轨迹加 30% 的第一阶段样本回放：
    python3 scripts/train_sft.py --model runs/e1a/epoch_3 --train data/takeover/sft.jsonl \\
        --replay data/teacher/sft.jsonl data/teacher_topup/sft.jsonl --replay-ratio 0.3 --epochs 2 --out runs/e1b

只看数据、不加载模型（本机也能跑）：加 --dry-run。
上服务器后先做显存测试：加 --memory-test，用最长的两条样本做一次更新就退出。
本机自测整条流程：加 --tiny-random-model，用一个随机初始化的极小模型代替真模型。

几个设计上的取舍：
  - 每次只送一条样本（一局完整对话），攒够 --accum 条再更新一次参数。样本长短相差十倍，凑成批要补很多空位，不划算。
  - 损失按 token 平均：一次更新里所有计入损失的 token 权重相同，长轨迹不会被稀释。
  - 权重用 32 位浮点保存和更新，前向和反向用 16 位（autocast）。不能直接用 16 位权重训练：学习率 1e-5 时
    每一步的改动比 16 位浮点能表示的最小间隔还小，大部分参数会原地不动。
  - 只在计入损失的位置上算输出层。输出层是"每个位置 × 15 万词表"的大矩阵，一条 1 万 token 的样本全算要占好几 GB，
    而要学的位置只占一到两成。
  - 显存：4B 模型全参数训练，权重 16GB + 梯度 16GB + AdamW 的两份状态 32GB，共约 64GB，一张 48GB 的卡放不下。
    有两张卡时模型会按层分到两张卡上（--device-map auto）。
  - 不保存优化器状态，不支持从中途续训：整个训练只有几个小时，断了就重跑；每个 epoch 结束会存一份权重。
  - 存下来的权重默认是 16 位（约 8GB）：训练中用的是 32 位，存盘时转成 16 位，和 Qwen3 官方发布的权重一样。
    这样推理服务按默认设置加载就是 16 位，磁盘也省一半。下一阶段训练加载时会再转回 32 位。要原样存 32 位用 --save-dtype float32。
"""

import argparse
import json
import math
import shutil
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.sft_data import (IGNORE, SampleError, build_dataset, check_against_template, epoch_order,  # noqa: E402
                                 file_sha256, load_samples, mix_replay, prompt_mismatches)


def lr_at(step: int, total: int, peak: float, warmup: int, end_ratio: float) -> float:
    """第 step 次更新（从 0 数）用的学习率：先线性升到 peak，再按余弦降到 peak × end_ratio。"""
    if step < warmup:
        return peak * (step + 1) / warmup
    if total <= warmup:
        return peak
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (end_ratio + (1 - end_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def plan_updates(order: list[int], accum: int) -> list[list[int]]:
    """把一个 epoch 的样本顺序切成一次次更新，每次 accum 条（最后一次可以不满）。"""
    return [order[i : i + accum] for i in range(0, len(order), accum)]


def sample_loss(model, input_ids, labels):
    """一条样本上的损失之和（不是平均）与计入损失的 token 数。

    位置 i 的输出预测位置 i+1 的 token，所以取"下一个 token 计入损失"的那些位置的隐状态，只对它们算输出层。
    """
    import torch
    import torch.nn.functional as F

    targets = labels[1:]
    pos = (targets != IGNORE).nonzero(as_tuple=True)[0]
    embed_device = model.get_input_embeddings().weight.device
    hidden = model.base_model(input_ids=input_ids.unsqueeze(0).to(embed_device), use_cache=False).last_hidden_state[0]
    head = model.get_output_embeddings()
    picked = hidden.index_select(0, pos.to(hidden.device)).to(head.weight.device)
    logits = head(picked).float()
    loss = F.cross_entropy(logits, targets[pos].to(logits.device), reduction="sum")
    return loss, int(pos.numel())


CKPT_MARK = "COMPLETE"


def is_complete_checkpoint(path: str) -> bool:
    """这个目录是不是一份完整存好的权重：有完成标记，而且权重文件的大小和标记里记的一致。"""
    try:
        with open(os.path.join(path, CKPT_MARK), encoding="utf-8") as f:
            mark = json.load(f)
        return all(os.path.getsize(os.path.join(path, name)) == size for name, size in mark["files"].items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


class CheckpointExists(RuntimeError):
    """正式路径上已经有东西了。保存从不删除或覆盖已有的目录，由人来决定怎么处理。"""


def save_checkpoint(model, tokenizer, path: str, dtype: str = "bfloat16", source: str = "") -> None:
    """把权重存成推理服务和下一阶段训练都能直接加载的目录。训练中的模型本身不动（仍然是 32 位）。

    source 是起点模型的目录。给了它，配置、分词器、生成配置就直接沿用那里的原件（只改存盘精度和 use_cache），
    不用当前这个版本的 transformers 重新生成：存和读用的 transformers 版本不同，5.x 写出的这些文件 4.x 读不对
    （rope_theta 悄悄变成默认值、分词器加载报错），详见 shopsearch/checkpoint_meta.py。

    dtype="bfloat16" 时逐个张量转成 16 位写出，并把配置里的精度也标成 16 位。共用同一块内存的张量（输入词表和
    输出层绑在一起时）只写一次，加载时会按配置重新绑上。

    先写到旁边的临时目录（每次保存一个独立的名字），全部写完、记下完成标记之后才改名成正式目录。
    存到一半进程被杀（磁盘满、被抢占）时，正式路径上不会出现半成品。
    正式路径上已经有东西时不保存、不删除、不覆盖，直接报错：那可能是一份有用的权重（包括没有完成标记的旧版权重），
    删不删应该由人来定。训练开始前会先检查这一点（见 main），所以正常不会训练了几个小时才在这里报错。
    """
    import shutil

    if os.path.lexists(path):
        raise CheckpointExists(f"{path} 已经存在，没有保存。先把它改名或移走。")
    tmp = f"{path.rstrip('/')}.saving.{os.getpid()}.{int(time.time())}"
    try:
        _write_checkpoint(model, tokenizer, tmp, dtype)
        if source:
            from shopsearch.checkpoint_meta import MetaMismatch, write_portable_meta
            try:
                write_portable_meta(source, tmp, dtype, expect=model.config.to_dict())
            except MetaMismatch as e:
                # 训练开始前已经核对过起点目录（见 main），正常走不到这里。真走到了也不能因此丢掉训练了几个小时的权重：
                # 权重照常发布，配置和分词器留着 transformers 自己写的那一份，事后用 fix_checkpoint_meta.py 修
                print(f"  注意：没能沿用起点目录的配置和分词器（{e}）。权重已保存；"
                      f"用它起推理服务或 RL 之前先运行 scripts/fix_checkpoint_meta.py。", flush=True)
        weights = sorted(n for n in os.listdir(tmp) if n.endswith(".safetensors"))
        if not weights or not os.path.exists(os.path.join(tmp, "config.json")) or not os.path.exists(os.path.join(tmp, "tokenizer_config.json")):
            raise RuntimeError(f"{tmp} 里缺少权重、配置或分词器文件，没有发布")
        with open(os.path.join(tmp, CKPT_MARK), "w", encoding="utf-8") as f:
            json.dump({"dtype": dtype, "files": {n: os.path.getsize(os.path.join(tmp, n)) for n in weights}}, f)
            f.flush()
            os.fsync(f.fileno())
        if os.path.lexists(path):            # 写的这段时间里别人放了东西进来
            raise CheckpointExists(f"{path} 在保存期间出现了，没有覆盖它。新写的权重留在 {tmp}。")
        os.rename(tmp, path)
    except CheckpointExists:
        raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)       # 只清理自己这次写的临时目录
        raise


def lock_output_dir(out: str):
    """同一个输出目录同一时刻只允许一个训练进程写。返回锁文件对象（进程结束时自动释放）；已经被占用时抛 RuntimeError。"""
    import fcntl

    os.makedirs(out, exist_ok=True)
    handle = open(os.path.join(out, ".lock"), "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"{out} 正被另一个进程使用（它拿着 {os.path.join(out, '.lock')} 的锁）。")
    return handle


def planned_checkpoints(out: str, epochs: int, save: str) -> list:
    return [os.path.join(out, f"epoch_{e}") for e in (range(1, epochs + 1) if save == "all" else [epochs])]


def _write_checkpoint(model, tokenizer, path: str, dtype: str) -> None:
    import torch
    from safetensors.torch import save_file

    if dtype == "float32":
        model.save_pretrained(path, safe_serialization=True)
        tokenizer.save_pretrained(path)
        return
    os.makedirs(path, exist_ok=True)
    tensors, seen = {}, set()
    for name, tensor in model.state_dict().items():
        key = (tensor.data_ptr(), tuple(tensor.shape))
        if key in seen:
            continue
        seen.add(key)
        tensors[name] = tensor.detach().to(device="cpu", dtype=torch.bfloat16) if tensor.is_floating_point() else tensor.detach().cpu()
    save_file(tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    from shopsearch.checkpoint_meta import normalize_config
    config = normalize_config(model.config.to_dict(), "bfloat16")    # 没给起点目录时（自测）：至少把 rope_theta 补回顶层
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="起点模型的目录（第一阶段是 Qwen3-4B，第二阶段是第一阶段存下的权重）")
    ap.add_argument("--train", nargs="+", required=True, help="训练样本文件，可以给多个")
    ap.add_argument("--replay", nargs="*", default=[], help="第二阶段：回放用的第一阶段样本文件")
    ap.add_argument("--replay-ratio", type=float, default=0.3, help="回放样本数 = 这个比例 × 主样本数")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-end-ratio", type=float, default=0.1, help="训练结束时学习率降到峰值的多少")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=16, help="攒多少条样本更新一次参数")
    ap.add_argument("--max-tokens", type=int, default=16384, help="上下文上限；更长的样本整条跳过")
    ap.add_argument("--max-skip-share", type=float, default=0.05, help="因为太长被跳过的样本超过这个比例就报错停下")
    ap.add_argument("--max-tool-calls", type=int, default=12, help="只用来核对样本里的系统提示词是不是现在这一版")
    ap.add_argument("--allow-prompt-mismatch", action="store_true", help="样本的系统提示词和当前代码不一致时仍然训练")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device-map", default="auto", help="auto：有多张卡时把模型按层分到各卡；single：全放在一个设备上")
    ap.add_argument("--no-grad-checkpointing", action="store_true", help="关掉梯度检查点（更快，但显存占用大得多）")
    ap.add_argument("--save", choices=["all", "last"], default="all", help="每个 epoch 都存权重，还是只存最后一个")
    ap.add_argument("--save-dtype", choices=["bfloat16", "float32"], default="bfloat16", help="存盘的精度，见文件开头的说明")
    ap.add_argument("--max-memory-gib", default="", help="多卡时每张卡最多放多少 GiB 的权重，用逗号分开，例如 7,9。"
                                                         "显存测试显示第 0 张卡明显更满时，用它给第 0 张卡少分一些")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 条样本（冒烟测试用）")
    ap.add_argument("--log-every", type=int, default=5, help="每多少次更新打印一行")
    ap.add_argument("--dry-run", action="store_true", help="只检查数据并打印统计，不加载模型")
    ap.add_argument("--memory-test", action="store_true",
                    help="显存测试：用最长的两条样本做一次完整的参数更新，打印显存峰值后退出，不保存任何东西")
    ap.add_argument("--tiny-random-model", action="store_true",
                    help="自测用：按 --model 的结构配置造一个随机初始化的极小模型，不读它的权重")
    args = ap.parse_args()

    if not args.tiny_random_model:
        # 起点目录要能当作"配置和分词器的原件"：存权重时会直接沿用它们。它自己就是读不对的写法时（拿一份没修过的
        # 权重接着训练），现在就停下，不要等训练完了存盘时才发现
        from shopsearch.checkpoint_meta import checkpoint_problem
        problem = checkpoint_problem(args.model)
        if problem:
            sys.exit(f"{args.model} 不能当作训练的起点：{problem}。\n"
                     f"先修好它：python3 scripts/fix_checkpoint_meta.py --source <原始模型目录> {args.model}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # ---------------- 数据
    try:
        main_samples = load_samples(args.train)
        replay_samples = load_samples(args.replay) if args.replay else []
    except SampleError as e:
        sys.exit(f"样本文件有问题：{e}")
    if args.limit:
        main_samples = main_samples[: args.limit]
    samples = mix_replay(main_samples, replay_samples, args.replay_ratio, args.seed)
    n_mismatch = prompt_mismatches(samples, args.max_tool_calls)
    if n_mismatch and not args.allow_prompt_mismatch:
        sys.exit(f"有 {n_mismatch} 条样本的系统提示词和当前代码里的不一样（多半是提示词改过之后没有重新采样）。"
                 "确认要用这批样本时加 --allow-prompt-mismatch。")
    if getattr(tokenizer, "chat_template", None):
        probe = samples[:: max(1, len(samples) // 50)][:50]
        bad = sum(1 for s in probe if not check_against_template(s, tokenizer))
        if bad:
            sys.exit(f"抽查 {len(probe)} 条样本，有 {bad} 条按我们的拼法和分词器自带模板渲染出的文本不同。"
                     "模型推理时走的是分词器的模板，两者不同就等于训练和推理看到的格式不一样，不能训练。")
        print(f"文本格式核对：抽查 {len(probe)} 条，与分词器自带的对话模板逐字相同")
    else:
        print("注意：这个分词器没有自带对话模板，无法核对文本格式。")
    try:
        data, report = build_dataset(samples, tokenizer, args.max_tokens)
    except SampleError as e:
        sys.exit(f"样本编码失败：{e}")
    report.update({"n_main": len(main_samples), "n_replay": len(samples) - len(main_samples), "prompt_mismatch": n_mismatch})
    print(f"样本 {report['n_samples']} 条（主数据 {report['n_main']}，回放 {report['n_replay']}），"
          f"可用 {report['n_used']}，超过 {args.max_tokens} tokens 被跳过 {report['n_too_long']}")
    print(f"长度（tokens）：中位 {report['length_median']}，95 分位 {report['length_p95']}，最长 {report['length_max']}")
    print(f"每个 epoch：{report['tokens_total'] / 1e6:.2f} 百万 tokens，其中计入损失 {report['label_tokens_total'] / 1e6:.2f} 百万"
          f"（{report['label_tokens_total'] / max(1, report['tokens_total']):.0%}）")
    if report["n_too_long"] > args.max_skip_share * max(1, report["n_samples"]):
        sys.exit(f"被跳过的样本超过 {args.max_skip_share:.0%}：加大 --max-tokens，或减少单次搜索返回的商品数后重新采样。")
    if not data:
        sys.exit("没有可用的样本")
    n_updates_per_epoch = math.ceil(len(data) / args.accum)
    total_updates = n_updates_per_epoch * args.epochs
    warmup = max(1, round(args.warmup_ratio * total_updates))
    print(f"训练计划：{args.epochs} 个 epoch × {n_updates_per_epoch} 次更新 = {total_updates} 次，"
          f"每次 {args.accum} 条，预热 {warmup} 次，峰值学习率 {args.lr}")
    if args.dry_run:
        print("--dry-run：数据检查完毕，没有加载模型。")
        return

    # ---------------- 模型
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    if args.tiny_random_model:
        config = AutoConfig.from_pretrained(args.model)
        config.hidden_size, config.intermediate_size, config.num_hidden_layers = 64, 128, 2
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 16
        config.max_window_layers = 2
        if getattr(config, "layer_types", None):
            config.layer_types = list(config.layer_types)[:2]
        model = AutoModelForCausalLM.from_config(config).float()
        print("自测模式：随机初始化的极小模型，训练结果没有任何意义，只用来检查流程。")
    else:
        kwargs = {"torch_dtype": torch.float32}
        if cuda and args.device_map == "auto" and torch.cuda.device_count() > 1:
            kwargs["device_map"] = "balanced"         # 需要 accelerate；把各层平均分到所有卡上
            if args.max_memory_gib:
                caps = [x.strip() for x in args.max_memory_gib.split(",") if x.strip()]
                if len(caps) != torch.cuda.device_count():
                    sys.exit(f"--max-memory-gib 给了 {len(caps)} 个数，但有 {torch.cuda.device_count()} 张卡")
                kwargs["max_memory"] = {i: f"{c}GiB" for i, c in enumerate(caps)}
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if not hasattr(model, "hf_device_map"):
        model.to("cuda" if cuda else "cpu")
    n_params = sum(p.numel() for p in model.parameters())
    need_gib = n_params * 4 * 4 / 2**30          # 权重 + 梯度 + AdamW 两份状态，都是 32 位
    print(f"模型参数 {n_params / 1e9:.2f}B；权重、梯度和优化器状态共需约 {need_gib:.0f} GiB，另加前向和反向的中间结果")
    if cuda:
        total_gib = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 2**30
        placed = "按层分到 %d 张卡" % torch.cuda.device_count() if hasattr(model, "hf_device_map") else "全部放在一张卡上"
        print(f"显卡 {torch.cuda.device_count()} 张，共 {total_gib:.0f} GiB，模型{placed}")
        usable = total_gib if hasattr(model, "hf_device_map") else torch.cuda.get_device_properties(0).total_memory / 2**30
        if usable < need_gib * 1.1:
            sys.exit(f"显存不够：能用 {usable:.0f} GiB，至少需要约 {need_gib * 1.1:.0f} GiB。")
    if not args.tiny_random_model and not args.dry_run:
        from shopsearch.checkpoint_meta import MetaMismatch, portable_config
        try:                                 # 存盘时要做的核对，现在先做一遍：对不上就别开始训练
            portable_config(args.model, args.save_dtype, expect=model.config.to_dict())
        except MetaMismatch as e:
            sys.exit(f"起点目录的配置和加载出来的模型对不上，存盘时没法沿用它：{e}")
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        # use_reentrant=False 是 PyTorch 推荐的新写法；旧写法（部分 transformers 版本的默认值）和多卡分层、自动混合精度一起用有隐患
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.999))
    params = decay + no_decay

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if cuda else torch.autocast("cpu", enabled=False)

    # 开跑前的自检：在最短的一条样本上，"只算要学的位置"得到的损失应当和 transformers 自己算的一致
    shortest = min(data, key=lambda e: e["n_tokens"])
    with torch.no_grad(), autocast():
        ids, labels = torch.tensor(shortest["input_ids"]), torch.tensor(shortest["labels"])
        ours, n = sample_loss(model, ids, labels)
        dev = model.get_input_embeddings().weight.device
        ref = model(input_ids=ids.unsqueeze(0).to(dev), labels=labels.unsqueeze(0).to(dev)).loss.float()
    if n != shortest["n_label_tokens"] - (1 if shortest["labels"][0] != IGNORE else 0):
        sys.exit("自检失败：计入损失的 token 数和数据统计对不上")
    if abs(ours.item() / n - ref.item()) > 0.02 * max(1.0, abs(ref.item())):
        sys.exit(f"自检失败：自己算的平均损失 {ours.item() / n:.4f} 和 transformers 算的 {ref.item():.4f} 不一致")
    print(f"自检通过：训练前的平均损失 {ours.item() / n:.4f}（与 transformers 自带算法的结果 {ref.item():.4f} 一致）")

    if args.memory_test:
        longest = sorted(data, key=lambda e: e["n_tokens"])[-2:]
        if cuda:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        t_mem = time.time()
        n_tok = sum(sum(1 for x in e["labels"][1:] if x != IGNORE) for e in longest)
        for e in longest:
            with autocast():
                loss, _ = sample_loss(model, torch.tensor(e["input_ids"]), torch.tensor(e["labels"]))
            (loss / n_tok).backward()
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()                     # 第一次 step 才会分配 AdamW 的两份状态，所以必须真的更新一次
        optimizer.zero_grad(set_to_none=True)
        # 再来一次：这一次反向传播时优化器的状态已经占着显存了，峰值比第一次高，正式训练里每一步都是这种情况
        for e in longest:
            with autocast():
                loss, _ = sample_loss(model, torch.tensor(e["input_ids"]), torch.tensor(e["labels"]))
            (loss / n_tok).backward()
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"显存测试通过：最长的两条样本（{longest[0]['n_tokens']} 和 {longest[1]['n_tokens']} tokens）"
              f"完成了两次更新（第二次时优化器的状态已经在显存里），用时 {time.time() - t_mem:.0f} 秒")
        if cuda:
            for i in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(i).total_memory / 2**30
                print(f"  第 {i} 张卡：峰值 {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GiB / 共 {total:.0f} GiB")
        return

    os.makedirs(args.out, exist_ok=True)
    try:
        out_lock = lock_output_dir(args.out)         # noqa: F841  一直拿到进程结束
    except RuntimeError as e:
        sys.exit(str(e))
    taken = [p for p in planned_checkpoints(args.out, args.epochs, args.save) if os.path.lexists(p)]
    if taken:
        sys.exit(f"这次训练要写的权重目录已经存在：{taken}。保存不会覆盖已有的目录；先把它们改名或移走，或者换一个 --out。")
    # 磁盘：每份权重的大小 = 参数个数 × 每个参数的字节数。放不下就不开跑，免得训练了几个小时最后存不下来
    n_saves = args.epochs if args.save == "all" else 1
    disk_gib = n_saves * n_params * (2 if args.save_dtype == "bfloat16" else 4) / 2**30 * 1.05 + 1
    free_gib = shutil.disk_usage(args.out).free / 2**30
    if free_gib < disk_gib:
        sys.exit(f"磁盘空间不够：要存 {n_saves} 份权重，约需 {disk_gib:.0f} GiB，{args.out} 所在磁盘只剩 {free_gib:.0f} GiB。")
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "data_report": report,
                   "files": {p: file_sha256(p) for p in list(args.train) + list(args.replay)},
                   "n_params": n_params, "total_updates": total_updates, "warmup_updates": warmup,
                   "torch": torch.__version__}, f, ensure_ascii=False, indent=1)
    log = open(os.path.join(args.out, "train_log.jsonl"), "w", encoding="utf-8")     # 不支持续训，每次都是新的一轮

    # ---------------- 训练
    t0, step, seen_tokens = time.time(), 0, 0
    for epoch in range(1, args.epochs + 1):
        epoch_loss, epoch_tokens = 0.0, 0
        for update in plan_updates(epoch_order(len(data), epoch, args.seed), args.accum):
            lr = lr_at(step, total_updates, args.lr, warmup, args.lr_end_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            window_tokens = sum(sum(1 for x in data[i]["labels"][1:] if x != IGNORE) for i in update)
            loss_sum = 0.0
            for i in update:
                e = data[i]
                with autocast():
                    loss, _ = sample_loss(model, torch.tensor(e["input_ids"]), torch.tensor(e["labels"]))
                (loss / window_tokens).backward()          # 这次更新里所有 token 等权
                loss_sum += loss.item()
                seen_tokens += e["n_tokens"]
            if not math.isfinite(loss_sum):
                sys.exit(f"第 {step + 1} 次更新出现了无穷大或 NaN 的损失，停止训练。已保存的权重不受影响。")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            epoch_loss += loss_sum
            epoch_tokens += window_tokens
            row = {"step": step, "epoch": epoch, "loss": loss_sum / window_tokens, "lr": lr, "grad_norm": grad_norm,
                   "elapsed_s": round(time.time() - t0, 1), "tokens_per_s": round(seen_tokens / (time.time() - t0), 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % args.log_every == 0 or step == total_updates:
                remaining = (time.time() - t0) / step * (total_updates - step)
                print(f"  更新 {step}/{total_updates}  epoch {epoch}  损失 {row['loss']:.4f}  学习率 {lr:.2e}  "
                      f"梯度范数 {grad_norm:.2f}  {row['tokens_per_s']:.0f} tokens/s  预计还需 {remaining / 60:.0f} 分钟", flush=True)
        print(f"epoch {epoch} 结束：平均损失 {epoch_loss / max(1, epoch_tokens):.4f}", flush=True)
        if args.save == "all" or epoch == args.epochs:
            ckpt = os.path.join(args.out, f"epoch_{epoch}")
            # 随机小模型（自测）的结构和起点目录不一样，不能沿用起点目录的配置
            save_checkpoint(model, tokenizer, ckpt, args.save_dtype, source="" if args.tiny_random_model else args.model)
            print(f"  权重已保存到 {ckpt}", flush=True)
    log.close()
    print(f"训练完成，用时 {(time.time() - t0) / 60:.0f} 分钟。日志在 {os.path.join(args.out, 'train_log.jsonl')}")


if __name__ == "__main__":
    main()
