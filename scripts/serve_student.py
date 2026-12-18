"""把一份权重起成推理服务（vLLM），并让服务对外的模型名带上这份权重的内容摘要。评测脚本靠这个名字确认
"服务内存里的权重"就是"磁盘上现在这一份"。

    python3 scripts/serve_student.py --model-path runs/e1a/epoch_3 --name e1a-epoch3 --port 8000 -- --max-model-len 8192
    （"--" 后面的参数原样交给 vllm serve）

    python3 scripts/eval_student.py ... --model e1a-epoch3 --model-path runs/e1a/epoch_3 --student-url http://127.0.0.1:8000/v1

为什么需要它：只核对"服务报告的权重路径"是不够的。服务把权重读进内存之后，同一个路径下的文件可以被换掉
（重新训练、覆盖保存），这时服务用的仍是旧权重，评测却会按磁盘上的新权重登记结果。
做法：
  1. 启动服务之前，算一遍权重目录的内容摘要 D（和评测用的是同一个函数 shopsearch.metrics.model_digest）。
  2. 用 "名字@D" 作为服务对外的模型名启动 vLLM。
  3. 服务加载完、开始应答之后，再算一遍摘要。两次不一样，说明加载期间权重目录被改过，内存里是哪一份说不清：
     杀掉服务，退出码 1。两次一样，内存里的就是 D。
评测时按磁盘上现在的内容算摘要 D'，只向 "名字@D'" 发请求。D' ≠ D 时服务里没有这个名字，评测停下。

本脚本一直在前台运行到服务结束；收到 Ctrl-C 或 TERM 时把服务一起停掉。
环境变量 SERVE_CMD 可以换掉启动命令（默认 "vllm serve"），测试时用。
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch import metrics  # noqa: E402
from shopsearch.checkpoint_meta import checkpoint_problem  # noqa: E402


class _Stopped(Exception):
    """收到了 TERM 信号。"""


def fresh_digest(path: str) -> str:
    metrics._MODEL_DIGESTS.pop(os.path.realpath(path), None)      # 不用进程里记着的旧结果：就是要重新读一遍文件
    return metrics.model_digest(path)


def served_ids(port: int, host: str = "127.0.0.1"):
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=5) as r:
            data = json.loads(r.read()).get("data")
        return [m.get("id") for m in data if isinstance(m, dict)]
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True, help="模型的名字，例如 e1a-epoch3。评测时的 --model 给同一个名字")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="等服务开始应答最多多少秒")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help='"--" 之后的参数原样交给 vllm serve')
    args = ap.parse_args()
    if "@" in args.name:
        sys.exit("--name 里不能有 @（它用来分隔名字和权重摘要）")
    if not os.path.isfile(os.path.join(args.model_path, "config.json")):
        sys.exit(f"{args.model_path} 里没有 config.json，不像是一份权重")
    problem = checkpoint_problem(args.model_path)
    if problem:
        sys.exit(f"{args.model_path} 不能直接拿来起推理服务：{problem}。\n"
                 f"先修好它（权重本身不用重训）：python3 scripts/fix_checkpoint_meta.py --source <起点模型目录> {args.model_path}")
    if served_ids(args.port, args.host) is not None:
        sys.exit(f"端口 {args.port} 上已经有一个推理服务在运行。先停掉它，或者换一个 --port。")
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    if any(x == "--served-model-name" or x.startswith("--served-model-name=") for x in extra):
        sys.exit("不要自己给 --served-model-name：对外的模型名由本脚本按权重摘要生成")

    path = os.path.abspath(args.model_path)
    print(f"正在计算权重的内容摘要（{path}）……", flush=True)
    before = fresh_digest(path)
    served = f"{args.name}@{before}"
    cmd = shlex.split(os.environ.get("SERVE_CMD", "vllm serve")) + [
        path, "--served-model-name", served, "--host", args.host, "--port", str(args.port)] + extra
    print("启动：" + " ".join(shlex.quote(c) for c in cmd), flush=True)
    try:
        # 推理服务放在它自己的进程组里：vLLM 会再起子进程（引擎进程握着显存），收尾时要整组一起停。
        # 只停我们直接启动的那一个的话，它异常退出或被强杀时，子进程会留下来继续占着显卡
        proc = subprocess.Popen(cmd, start_new_session=True)
    except OSError as e:
        sys.exit(f"启动不了推理服务（{e}）。确认 vllm 已经安装、在当前环境的 PATH 里。")

    def signal_group(sig) -> bool:
        try:
            os.killpg(proc.pid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def group_alive() -> bool:
        proc.poll()                          # 先收掉已经退出的直接子进程，否则它作为僵尸进程一直"存在"
        return signal_group(0)

    def stop(*_):
        # 收尾期间再来的停止信号不理会：早先第二个 TERM 会在这里面再抛一次异常，把收尾打断，推理服务就留下了
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if signal_group(signal.SIGTERM):
            deadline = time.time() + 30
            while group_alive() and time.time() < deadline:
                time.sleep(0.2)
            if group_alive():
                signal_group(signal.SIGKILL)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    # 信号处理函数里只抛异常，收尾放在下面的 except 里做。直接在处理函数里等子进程退出是不行的：
    # 主流程这时多半正停在 proc.wait() 上，处理函数里再等一次会被它挡住，白等 30 秒
    def on_term(*_):
        raise _Stopped()

    signal.signal(signal.SIGTERM, on_term)
    try:
        deadline = time.time() + args.ready_timeout
        while True:
            if proc.poll() is not None:
                sys.exit(f"推理服务启动失败（退出码 {proc.returncode}）")
            ids = served_ids(args.port, args.host)
            if ids is not None:
                break
            if time.time() > deadline:
                stop()
                sys.exit(f"等了 {args.ready_timeout:.0f} 秒，推理服务还没有开始应答，已停掉")
            time.sleep(2)
        if served not in ids:
            stop()
            sys.exit(f"端口 {args.port} 上的服务里没有 {served}（它有：{ids}）：应答的不是刚启动的这个服务。已停掉。")
        after = fresh_digest(path)
        if after != before:
            stop()
            sys.exit(f"加载期间权重目录被改过（摘要从 {before} 变成 {after}），说不清服务内存里是哪一份。已停掉，重新启动。")
        print(f"推理服务就绪：{served}（http://{args.host}:{args.port}/v1）。\n"
              f"评测时用 --model {args.name} --model-path {args.model_path} --student-url http://{args.host}:{args.port}/v1", flush=True)
        code = proc.wait()
        sys.exit(code)
    except KeyboardInterrupt:
        sys.exit(130)
    except _Stopped:
        sys.exit(143)
    finally:
        stop()                               # 不管从哪条路出去（包括没料到的异常），推理服务和它的子进程都停掉


if __name__ == "__main__":
    main()
