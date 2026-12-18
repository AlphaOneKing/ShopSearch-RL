"""从 ModelScope 下载一个模型仓库的全部文件，并按 ModelScope 给出的大小和 SHA-256 逐个校验。

只用标准库，不需要安装 modelscope 包。已经下载且校验通过的文件会跳过。
下载中的文件先放在 .part 里，大小和 SHA-256 都对了才换成正式文件；同一个目标文件同一时刻只有一个下载在进行
（按目标文件加锁，另一个进程或线程会等它结束）；服务器拒绝、磁盘写不进、或者一直没有进展时
会放弃并以退出码 1 结束，不会无限重试。

用法：
    python3 download_modelscope.py --model Qwen/Qwen3-Embedding-0.6B --out ../models/Qwen3-Embedding-0.6B
"""

import argparse
import errno
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.modelscope.cn/api/v1/models"
HEADERS = {"User-Agent": "python-urllib"}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.loads(r.read())


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DownloadError(RuntimeError):
    pass


def _content_range(headers):
    """解析 Content-Range: bytes 起-止/总长 → (起, 止, 总长)。解析不了返回 None。"""
    try:
        unit, _, rest = (headers.get("Content-Range") or "").strip().partition(" ")
        span, _, total = rest.partition("/")
        start, _, end = span.partition("-")
        return (int(start), int(end), int(total)) if unit == "bytes" else None
    except ValueError:
        return None


def part_path(dest, sha=""):
    """dest 的暂存文件。名字里带着目标内容的 SHA-256，所以只会接着写同一份内容。"""
    return f"{dest}.{sha[:16]}.part" if sha else dest + ".part"


def _is_complete(path, size, sha):
    return os.path.isfile(path) and os.path.getsize(path) == size and (not sha or sha256_of(path) == sha)


def download(url, dest, size, sha="", max_stalls=8, opener=urllib.request.urlopen, sleep=time.sleep):
    """下载 url 到 dest。同一个 dest 同一时刻只有一个下载在进行：从续传、校验到换成正式文件，全程拿着这个文件的锁。

    没有锁时，两个下载会共用同一个暂存文件：一个下完、改名发布之后，另一个手里还握着那个文件的写句柄，
    接着往里写，已经发布的正式文件就被改坏了，而两边都以为自己成功了。
    等到锁之后先看一眼 dest：别的下载已经把它下好、校验也对，就直接返回。
    """
    import fcntl

    lock_dir = os.path.join(os.path.dirname(os.path.abspath(dest)), ".download-locks")
    os.makedirs(lock_dir, exist_ok=True)
    with open(os.path.join(lock_dir, os.path.basename(dest) + ".lock"), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)     # 另一个下载在进行时在这里等；锁随文件句柄关闭（包括进程被杀）而释放
        if _is_complete(dest, size, sha):
            return
        _download_locked(url, dest, size, sha, max_stalls, opener, sleep)


def _download_locked(url, dest, size, sha, max_stalls, opener, sleep):
    """下载到暂存文件，核对大小和 SHA-256 之后才换成 dest。断了可以续传。调用时必须已经拿着 dest 的锁。

    什么时候放弃（抛 DownloadError），而不是一直重试下去：
      - 服务器明确说不行（404 之类的 4xx，除了 408 超时和 429 限流）：重试也是一样的结果；
      - 磁盘写不进去（满了、没权限）：同上；
      - 连续 max_stalls 次一个字节都没有新增（网络一直不通，或者服务器一直回空内容）。
    校验放在替换之前：下载到的内容不对时，原来已经在那里的 dest 不会被换掉。

    续传的规矩：
      - 只有服务器明确答应"从我要的位置开始、总长也对"（206，Content-Range 的起点等于已下载的长度，总长等于
        文件大小）才接着写。答得不对的那次回答整个丢掉、一个字节都不写，已下载的部分也丢掉，下一次从头要。
        （早先的做法是把偏移归零后继续把这次的内容当文件开头写进去，拼出一个长度正确、内容错位的文件。）
      - ModelScope 没有给这个文件的 SHA-256 时不续传：没法验证拼起来的内容对不对，每次都从头下一个完整的。
      - 暂存文件的名字里带着这个文件的 SHA-256：仓库更新后（换了 revision，文件内容变了）摘要不同，
        旧版本下到一半的暂存文件不会被接着写成新版本。
    """
    tmp = part_path(dest, sha)
    folder, base = os.path.dirname(os.path.abspath(dest)), os.path.basename(dest)
    stale = re.compile(re.escape(base) + r"(\.[0-9a-f]{16})?\.part")
    for name in os.listdir(folder):          # 这个文件别的版本留下的暂存文件：用不上了（我们拿着它的锁，没有别人在写）
        if stale.fullmatch(name) and name != os.path.basename(tmp):
            os.remove(os.path.join(folder, name))
    os.makedirs(os.path.dirname(os.path.abspath(tmp)), exist_ok=True)
    done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if done > size or (done and not sha):
        os.remove(tmp)
        done = 0
    if not os.path.exists(tmp):
        open(tmp, "wb").close()              # 0 字节的文件不会进下面的循环，也要有一个可以校验和改名的暂存文件
    stalls = restarts = 0
    while done < size:
        before = done
        headers = dict(HEADERS, Range=f"bytes={done}-") if done else dict(HEADERS)
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if done:
                    rng = _content_range(r.headers)
                    if r.status != 206 or rng is None or rng[0] != done or rng[2] != size:
                        # 服务器没有按要求续传：这次回答不可用。丢掉它和已下载的部分，下一次不带 Range 从头要
                        os.remove(tmp)
                        open(tmp, "wb").close()
                        done = 0
                        restarts += 1
                        if restarts > max_stalls:
                            raise DownloadError(f"服务器 {restarts} 次都没有按要求续传，放弃：{url}")
                        print("    server did not honour the Range request; restarting from the beginning", flush=True)
                        continue
                elif r.status == 206:
                    rng = _content_range(r.headers)
                    if rng is None or rng[0] != 0 or rng[2] != size:
                        raise DownloadError(f"没有要求分段，服务器却回了一段对不上的内容（Content-Range: {r.headers.get('Content-Range')}）：{url}")
                try:
                    with open(tmp, "ab" if done else "wb") as f:
                        while done < size:
                            chunk = r.read(min(1 << 20, size - done))
                            if not chunk:
                                break
                            f.write(chunk)
                            done += len(chunk)
                except OSError as e:
                    if e.errno in (errno.ENOSPC, errno.EDQUOT, errno.EACCES, errno.EROFS):
                        raise DownloadError(f"写不进 {tmp}：{e}。磁盘满了或没有权限，重试没有用。")
                    raise
        except DownloadError:
            raise
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code not in (408, 429):
                raise DownloadError(f"服务器拒绝了这个文件（HTTP {e.code}）：{url}")
            print(f"    retry after HTTP {e.code}", flush=True)
        except Exception as e:  # 网络中断：续传
            print(f"    retry after error: {e!r}", flush=True)
        done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if done and not sha and done < size:
            os.remove(tmp)                   # 没有摘要可核对：不把两次请求的内容拼在一起
            open(tmp, "wb").close()
            done = 0
        if done > before:
            stalls = 0
        else:
            stalls += 1
            if stalls >= max_stalls:
                raise DownloadError(f"连续 {stalls} 次没有下载到任何新内容，放弃：{url}")
            sleep(min(60, 3 * stalls))
    if os.path.getsize(tmp) != size:
        got = os.path.getsize(tmp)
        os.remove(tmp)
        raise DownloadError(f"下载到的大小不对（{got}，应为 {size}）：{url}")
    if sha and sha256_of(tmp) != sha:
        os.remove(tmp)
        raise DownloadError(f"下载到的内容和 ModelScope 给出的 SHA-256 不一致，已丢弃：{url}")
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="例如 Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default="master")
    args = ap.parse_args()

    listing = get_json(f"{API}/{args.model}/repo/files?Revision={args.revision}&Recursive=true")
    files = [f for f in listing["Data"]["Files"] if f.get("Type") != "tree"]
    total = sum(f["Size"] for f in files)
    print(f"{args.model}@{args.revision}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)

    bad = []
    for f in sorted(files, key=lambda x: x["Size"]):
        path, size, sha = f["Path"], f["Size"], f.get("Sha256") or ""
        dest = os.path.join(args.out, path)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if not (os.path.exists(dest) and os.path.getsize(dest) == size and (not sha or sha256_of(dest) == sha)):
            t0 = time.time()
            url = f"{API}/{args.model}/repo?Revision={args.revision}&FilePath={urllib.parse.quote(path)}"
            try:
                download(url, dest, size, sha)
            except DownloadError as e:
                print(f"  FAILED {path}: {e}", flush=True)
                bad.append(path)
                continue
            print(f"  downloaded {path} ({size} bytes, {time.time() - t0:.0f}s)", flush=True)
        ok = os.path.getsize(dest) == size and (not sha or sha256_of(dest) == sha)
        print(f"  {'OK ' if ok else 'BAD'} {path}", flush=True)
        if not ok:
            bad.append(path)
    if bad:
        print("校验失败：", bad)
        sys.exit(1)
    print("全部文件的大小和 SHA-256 都与 ModelScope 给出的一致。")


if __name__ == "__main__":
    main()
