"""数据流水线的公共部件：输入指纹、原子写文件、可中断的并发执行、一批产物的清单。

造题和采样的每一步都要花钱调用大模型，所以都支持中断后续跑。续跑要保证四件事：
  1. 复用的旧结果确实对应现在的输入（指纹）；
  2. 发布出去的文件要么是完整的新版本，要么还是旧版本，不会停在写了一半的状态（原子写）；
  3. 按了 Ctrl-C 之后不再继续发新请求，已经做完的结果也不丢（停止信号 + 收尾）；
  4. 同一批产物（指标、每道题的结果……）要么都是这一次运行的，要么下游拒绝使用（清单 run.json）。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Iterable, Iterator, Optional

EXIT_PENDING = 2     # 还有待重试的条目：本次没有发布新结果，重跑同一条命令即可


def fingerprint(*parts) -> str:
    """把若干个可序列化的对象压成一个短指纹。内容相同则指纹相同，与字典的键顺序无关。"""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


# 做题和判分时会读到的题目字段。题号、质检附带的标记等不在里面。
# task_type 决定按哪种题型判分（rules.infer_task_type），step_budget 决定步数预算（reward.step_budget），
# 这两项早先没有算进指纹：改了它们，判分会变，旧结果却还被当成有效的。
TASK_FP_KEYS = ("query", "dialogue_prefix", "reward", "voucher", "expected_status", "task_type", "step_budget")
TASK_FP_KEYS_V1 = ("query", "dialogue_prefix", "reward", "voucher", "expected_status")


def task_fingerprint(task: dict) -> str:
    """一道题"做题和判分时用到的内容"的指纹。"""
    return fingerprint({k: task.get(k) for k in TASK_FP_KEYS})


def task_fingerprint_v1(task: dict) -> str:
    """旧版指纹（不含 task_type 和 step_budget）。只给 scripts/migrate_task_fp.py 用来核对旧文件。"""
    return fingerprint({k: task.get(k) for k in TASK_FP_KEYS_V1})


def iter_jsonl(path: str) -> Iterator[dict]:
    """逐行读，不把整个文件放进内存。某一行不是合法的 JSON 时报出文件名和行号。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} 第 {n} 行不是合法的 JSON（{e}）。如果是最后一行，多半是上次写到一半被打断，"
                                 "用 pipeline.repair_jsonl_tail() 修复；如果在中间，文件被改坏了。") from e


def read_jsonl(path: str) -> list[dict]:
    return list(iter_jsonl(path))


def stratified_head(items: list, n: int, key: Callable) -> list:
    """从 items 里取 n 个：各类别取多少，按它在全体里的占比分配（最大余数法）；类别内取靠前的；结果保持原来的顺序。
    不随机，同样的输入每次取到的都是同一批。n 不是正数或不小于总数时原样返回。

    题目文件是按题型排的，直接取前 n 行会只取到排在最前面的一两种题型
    （dev 的前 64 道里 51 道是无解题、13 道是单品题，同店、用券、拒绝、简单题一道都没有）。
    """
    if n <= 0 or n >= len(items):
        return list(items)
    groups: dict = {}
    for i, x in enumerate(items):
        groups.setdefault(key(x), []).append(i)
    quota = {k: len(idx) * n / len(items) for k, idx in groups.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(groups, key=lambda k: (take[k] - quota[k], str(k)))[: n - sum(take.values())]:
        take[k] += 1
    return [items[i] for i in sorted(i for k, idx in groups.items() for i in idx[: take[k]])]


def jsonl_from_bytes(data: bytes, label: str = "<bytes>") -> list[dict]:
    """把已经读进内存的一份 JSONL 解析成行。和 read_verified() 配合用：验过签的就是这几个字节，解析的也是这几个字节。"""
    rows = []
    for n, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{label} 第 {n} 行不是合法的 JSON（{e}）") from e
    return rows


def repair_jsonl_tail(path: str) -> int:
    """修复追加日志的末尾：进程在写一行的中途被杀掉时，文件最后会留下半行。

    半行不处理的话有两个后果：续跑时读到它直接报错；更糟的是下一条记录会接在半行后面，拼成中间的一行坏数据。
    做法：最后一行没有换行符时，是完整的 JSON 就补上换行，否则把这半行截掉（那一条本来就没写完，续跑时会重做）。
    返回截掉的字节数。只处理末尾；文件中间的坏行不归这里管，读的时候照常报错。
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "rb+") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return 0
        pos, tail = size, b""
        while pos > 0:                       # 从后往前找最后一个换行符
            step = min(1 << 16, pos)
            pos -= step
            f.seek(pos)
            tail = f.read(step) + tail
            cut = tail.rfind(b"\n")
            if cut >= 0:
                pos, tail = pos + cut + 1, tail[cut + 1:]
                break
        try:
            json.loads(tail.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            f.truncate(pos)
            f.flush()
            os.fsync(f.fileno())
            return len(tail)
        f.seek(size)
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
        return 0


def atomic_write_jsonl(path: str, rows: Iterable[dict]) -> int:
    """先写到同目录的临时文件，写完再一次性替换。中途出错时原文件不变。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return n


class Interrupted(Exception):
    """收到停止信号后放弃了手上这一条：没有结果，不写记录，下次续跑时重做。"""


class Partial(Exception):
    """一道题要试好几次，前几次做完了、后一次出了错（搜索服务挂了、被中断）。
    前几次的记录已经花了钱，不能跟着异常一起丢掉：工作函数把它们装在这个异常里交回，
    写入端先把 rows 落盘，再把 cause 当作原来的异常处理。"""

    def __init__(self, rows: list, cause: BaseException):
        super().__init__(str(cause))
        self.rows, self.cause = rows, cause


class BoundedMap:
    """并发执行 fn(item)，按完成顺序产出 (item, 结果, 异常)。用 bounded_map() 创建。

    同一时刻最多有 window 个任务已提交未取走（默认线程数的 2 倍）。

    停下来的时候（调用方跳出循环、出错或按了 Ctrl-C）：
      1. 置位停止信号 stop。做题循环在每次调用模型之前检查它（rollout._play 的 should_stop），
         所以正在跑的每个线程最多把已经发出去的那一个请求等回来，不会再发新的。
      2. 还没开始的任务全部取消。
      3. 最多等 grace 秒，把这段时间里做完的结果收进 leftover（列表，元素同样是 (item, 结果, 异常)）。
         调用方应当把 leftover 里成功的结果照常落盘——它们已经花了钱。
    不传 stop 时内部自己建一个，行为相同，只是工作函数看不到它，会把手上的那一条做完。

    grace 应当不小于单个请求的超时时间：已经发出去的请求最久要等那么长才回来，等得比它短，那一条的结果就丢了。
    等待期间再按一次 Ctrl-C 会立刻结束等待。
    """

    def __init__(self, fn: Callable, items: Iterable, threads: int, window: int = 0,
                 stop: Optional[threading.Event] = None, grace: float = 60.0):
        self.fn, self.items, self.threads = fn, items, threads
        self.window = window or threads * 2
        self.stop = stop if stop is not None else threading.Event()
        self.grace = grace
        self.leftover: list[tuple] = []

    def __iter__(self) -> Iterator[tuple]:
        it = iter(self.items)
        pool = ThreadPoolExecutor(self.threads)
        running = {}
        try:
            while True:
                while len(running) < self.window and not self.stop.is_set():
                    try:
                        item = next(it)
                    except StopIteration:
                        break
                    running[pool.submit(self.fn, item)] = item
                if not running:
                    return
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    item = running.pop(fut)
                    err = fut.exception()
                    yield item, (None if err else fut.result()), err
        finally:
            self.stop.set()
            for fut in running:
                fut.cancel()
            try:
                wait([f for f in running if not f.cancelled()], timeout=self.grace)
            except KeyboardInterrupt:        # 等收尾的时候又按了一次：不等了
                pass
            for fut, item in running.items():
                if fut.done() and not fut.cancelled():
                    err = fut.exception()
                    if isinstance(err, Partial) and isinstance(err.cause, Interrupted):
                        self.leftover.append((item, err.rows, None))     # 被打断之前已经做完的那几次尝试
                    elif not isinstance(err, Interrupted):
                        self.leftover.append((item, None if err else fut.result(), err))
            pool.shutdown(wait=False, cancel_futures=True)


def bounded_map(fn: Callable, items: Iterable, threads: int, window: int = 0,
                stop: Optional[threading.Event] = None, grace: float = 60.0) -> BoundedMap:
    return BoundedMap(fn, items, threads, window, stop, grace)


class FailFast:
    """接口整体不通时尽早停下，不把整批请求都发出去白白报错。两种情况会停：
      - 一上来就连续失败 limit 次（密钥、地址或模型名不对）；
      - 中途连续失败 streak_limit 次（服务挂了、被限流）。中间只要成功一次就重新数。
    """

    def __init__(self, limit: int = 20, streak_limit: int = 0):
        self.limit = limit
        self.streak_limit = streak_limit or max(50, 5 * limit)
        self.ok = 0
        self.failed = 0
        self.streak = 0

    def record(self, success: bool) -> None:
        if success:
            self.ok += 1
            self.streak = 0
        else:
            self.failed += 1
            self.streak += 1

    @property
    def should_stop(self) -> bool:
        return (self.ok == 0 and self.failed >= self.limit) or self.streak >= self.streak_limit

    @property
    def why(self) -> str:
        if self.ok == 0:
            return f"前 {self.failed} 条全部因为接口报错失败，多半是密钥、接口地址或模型名不对"
        return f"连续 {self.streak} 条因为接口报错失败，多半是服务挂了或被限流"


class BatchMismatch(Exception):
    """下游拿到的文件不是同一批数据（例如题号清单是按旧题目分的）。"""


def load_pool_meta(ids_path: str) -> dict:
    """读取题号清单旁边的 pools.json，并检查它自身是否完好。

    pools.json 是分池的唯一依据：各池的成员和每道题的内容指纹都在这一个文件里，一次性整体替换，
    不会出现"一半是新分的、一半是旧的"。各池的 .ids.txt 只是方便人看的副本。
    """
    meta_path = os.path.join(os.path.dirname(os.path.abspath(ids_path)), "pools.json")
    if not os.path.exists(meta_path):
        raise BatchMismatch(f"{ids_path} 旁边没有 pools.json，无法确认这份清单是按哪一批题目分的")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    fps, members = meta.get("task_fps"), meta.get("members")
    if not isinstance(fps, dict) or not isinstance(members, dict):
        raise BatchMismatch(f"{meta_path} 是旧格式（没有题目指纹或各池成员），请重新分池")
    seen = {}
    for pool, ids in members.items():
        for i in ids:
            if i in seen:
                raise BatchMismatch(f"{meta_path} 里题目 {i} 同时出现在 {seen[i]} 和 {pool} 两个池子里")
            if i not in fps:
                raise BatchMismatch(f"{meta_path} 里题目 {i} 没有指纹记录")
            seen[i] = pool
    return meta


def pool_members(ids_path: str) -> list[str]:
    """某个池子的成员，以 pools.json 为准。ids_path 形如 .../teacher.ids.txt，文件名决定是哪个池子。

    同时核对 .ids.txt 副本与 pools.json 一致：重新分池中途被打断时，副本可能只更新了一部分，
    这时两者对不上，直接报错，不让下游用混合版本的清单。
    """
    meta = load_pool_meta(ids_path)
    pool = os.path.basename(ids_path).split(".")[0]
    if pool not in meta["members"]:
        raise BatchMismatch(f"pools.json 里没有名为 {pool} 的池子（清单文件名应为 <池名>.ids.txt）")
    expected = meta["members"][pool]
    if not os.path.exists(ids_path):
        raise BatchMismatch(f"找不到 {ids_path}")
    with open(ids_path, encoding="utf-8") as f:
        on_disk = [line.strip() for line in f if line.strip()]
    if on_disk != expected:
        raise BatchMismatch(f"{ids_path} 和 pools.json 里 {pool} 池的成员不一致（多半是重新分池中途被打断了）。"
                            "重新运行分池命令，让它完整跑完。")
    return list(expected)


def check_pool_batch(ids_path: str, tasks_by_id: dict) -> list[str]:
    """返回这个池子的成员，并确认其中每道题现在的内容和分池时一模一样；否则抛 BatchMismatch。"""
    ids = pool_members(ids_path)
    fps = load_pool_meta(ids_path)["task_fps"]
    missing = [i for i in ids if i not in tasks_by_id]
    if missing:
        raise BatchMismatch(f"池子里有 {len(missing)} 道题不在题目文件里，例如 {missing[:3]}")
    changed = [i for i in ids if task_fingerprint(tasks_by_id[i]) != fps[i]]
    if changed:
        raise BatchMismatch(f"有 {len(changed)} 道题的内容和分池时不一样了（例如 {changed[:3]}）。"
                            "题目文件和分池清单不是同一批，请重新分池后再用。")
    return ids


# ---------------------------------------------------------------- 输出目录的写锁

def exclusive_lock(out_dir: str):
    """同一个输出目录同一时刻只允许一个进程往里写。返回锁文件对象，用完 close()（进程结束时也会自动释放）。
    已经被别的进程占着时抛 BatchMismatch。

    追加工作记录、发布产物、写清单都假定只有自己在写。两个进程同时写同一个目录的话，
    清单可能给"一半是我的、一半是它的"文件签了名。
    """
    import fcntl

    os.makedirs(out_dir, exist_ok=True)
    handle = open(os.path.join(out_dir, ".lock"), "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise BatchMismatch(f"{out_dir} 正被另一个进程使用（它拿着 {os.path.join(out_dir, '.lock')} 的锁）。"
                            "等它结束，或者换一个输出目录。")
    return handle


# ---------------------------------------------------------------- 一批产物的清单

MANIFEST = "run.json"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def begin_publish(out_dir: str) -> None:
    """开始发布新一批产物之前先撤掉旧清单。这样发布到一半出错时，目录里没有清单，下游一律拒绝，
    不会把"新的指标 + 旧的每题结果"当成同一批来用。"""
    path = os.path.join(out_dir, MANIFEST)
    if os.path.exists(path):
        os.remove(path)


def commit_publish(out_dir: str, info: dict, artifacts: dict) -> dict:
    """发布的最后一步：把这一批每个产物的 SHA-256 记进清单，原子替换。清单在，说明这一批是完整的。

    artifacts: 名字 → 路径。路径在 out_dir 里的记相对路径，否则记绝对路径。
    """
    files = {}
    for name, path in artifacts.items():
        rel = os.path.relpath(path, out_dir)
        files[name] = {"path": path if rel.startswith("..") else rel, "sha256": file_sha256(path)}
    manifest = dict(info, files=files)
    atomic_write_text(os.path.join(out_dir, MANIFEST), json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest


def read_verified(out_dir: str, need: Iterable[str] = ()) -> tuple[dict, dict]:
    """读一批产物的清单和 need 里点名的产物，返回（清单, {名字: 文件内容的字节}）。对不上就抛 BatchMismatch。

    每个文件只读一次：算 SHA-256 的和交给调用方解析的是同一份字节。早先是"按路径算一遍哈希，通过之后再按路径打开来读"，
    两步之间如果有另一次评测发布了新结果，就会出现"验的是旧文件、读的是新文件"。现在读到什么就验什么；
    读的过程中目录被重新发布的话，读到的内容和清单对不上，直接拒绝，重跑下游命令即可。
    """
    path = os.path.join(out_dir, MANIFEST)
    try:
        with open(path, "rb") as f:
            manifest = json.loads(f.read().decode("utf-8"))
    except FileNotFoundError:
        raise BatchMismatch(f"{out_dir} 里没有 {MANIFEST}：这个目录的评测没有完整跑完（或者是旧版脚本的输出），"
                            "也可能正在重新发布。把上一步的命令重跑一遍，它会接着做完并写出清单。")
    except ValueError as e:
        raise BatchMismatch(f"{path} 不是合法的清单（{e}）")
    if not isinstance(manifest, dict):
        raise BatchMismatch(f"{path} 不是合法的清单")
    files = manifest.get("files")
    if files is not None and not isinstance(files, dict):
        raise BatchMismatch(f"{path} 不是合法的清单（files 应当是一个字典）")
    root = os.path.realpath(out_dir)
    blobs = {}
    for name in need:
        entry = (files or {}).get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
            raise BatchMismatch(f"{path} 里没有登记 {name}")
        target = entry["path"] if os.path.isabs(entry["path"]) else os.path.join(out_dir, entry["path"])
        # 下游要读的产物（指标、每题结果、第一遍的轨迹）都在这个目录里面。清单把它指到目录外面（绝对路径或 ../）时不读：
        # 那不是这个目录发布的东西
        if os.path.commonpath([root, os.path.realpath(target)]) != root:
            raise BatchMismatch(f"{path} 把 {name} 指到了目录外面（{entry['path']}），不读取。")
        try:
            with open(target, "rb") as f:
                data = f.read()
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise BatchMismatch(f"{target} 和 {path} 里登记的不是同一份（文件在清单写出之后被改过、来自另一次运行，"
                                "或者这个目录正在重新发布）。等上一步的命令跑完，或者把它重跑一遍。")
        blobs[name] = data
    return manifest, blobs


def load_manifest(out_dir: str, need: Iterable[str] = ()) -> dict:
    """只要清单、不读产物内容时用。要读产物内容的，用 read_verified() 拿它验过的那份字节，不要再按路径打开文件。"""
    return read_verified(out_dir, need)[0]
