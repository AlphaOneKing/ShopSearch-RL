"""搜索服务的 HTTP 客户端，以及按商品编号取完整记录的"商品库"接口。"""

from __future__ import annotations

import http.client
import json
import math
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Iterable, Optional

# 连接层面的故障：连不上、超时、对方中途断开（RemoteDisconnected、IncompleteRead 都是 HTTPException，
# 读响应体时的连接重置是 OSError，它们不会被包成 URLError）。这些都值得重试。
TRANSIENT_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError)


class SearchServiceError(RuntimeError):
    """搜索服务不可用或返回异常。这是基础设施故障，不是模型的错，调用方应重试或中止这一局。"""


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _opt(kind):
    return lambda x: x is None or isinstance(x, kind)


# 每个接口返回的商品里，后面的代码（展示给模型、判分、算价）会直接取用的字段，以及它们应有的类型。
# 整个商品库在搜索服务启动时核对过（FastSearchServer.loadMetadata）：价格都是数字，标题都是字符串，
# 只有 1 个商品的 shop_id 是空值，所以 shop_id 允许为空，别的不允许。
_CARD = {"title": lambda x: isinstance(x, str), "price": _num, "shop_id": _opt(str), "service": lambda x: isinstance(x, list)}
_FIELDS = {
    "/find_product": _CARD,
    "/get_product": dict(_CARD, sku_options=_opt(dict), attributes=_opt(dict)),
    "/view_product_information": {"sku_options": _opt(dict), "attributes": _opt(dict),
                                  "description": _opt(str), "short_description": _opt(str)},
}
_OPTIONAL_KEYS = ("sku_options", "attributes", "description", "short_description")     # 可以整个不出现的字段


def _shape_problem(path: str, data) -> str:
    """回答的形状不对时返回一句说明，没问题返回空字符串。"""
    if not isinstance(data, list):
        return "not a list"
    need = _FIELDS.get(path, {})
    for x in data:
        if not isinstance(x, dict) or not isinstance(x.get("product_id"), str) or not x["product_id"]:
            return "an item without a string product_id"
        for key, ok in need.items():
            if key not in x:
                if key in _OPTIONAL_KEYS:
                    continue
                return f"product {x['product_id']} has no {key}"
            if not ok(x[key]):
                return f"product {x['product_id']} has a malformed {key}"
    return ""


class SearchClient:
    """对应搜索服务的三个接口：/find_product、/view_product_information、/get_product。三个都是只读查询，可以放心重试。"""

    def __init__(self, base_url: str = "http://127.0.0.1:5631", timeout: float = 30.0, retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def _get(self, path: str, params: dict) -> list[dict]:
        """三个接口返回的都是"商品字典的列表"，每个商品都有一个非空字符串的 product_id，以及各接口该有的字段（见 _FIELDS）。
        形状不对（中间的代理回了一个 200 的空对象、列表里混进了空字典、商品只有编号没有价格和标题）按服务故障处理：
        当成"查不到"会让真实存在的商品被记成不存在并一直缓存下去；残缺的商品放给后面的代码，要么在取字段时报一个
        不相干的错，要么被缓存下来、之后一直用这份残缺的数据判分。"""
        url = f"{self.base_url}{path}?{urllib.parse.urlencode(params)}"
        last = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                problem = _shape_problem(path, data)
                if not problem:
                    return data
                last = f"unexpected response shape ({problem}): {str(data)[:200]!r}"
            except (*TRANSIENT_ERRORS, json.JSONDecodeError, UnicodeDecodeError) as e:  # URLError 含 HTTPError
                last = repr(e)
            if attempt < self.retries:
                time.sleep(0.2 * (attempt + 1) * (1 + random.random()))      # 带随机量，多个线程不会同时重试
        raise SearchServiceError(f"GET {path} failed after {self.retries + 1} attempts: {last}")

    def health(self) -> dict:
        """搜索服务的自述（/health）：是不是我们的服务、索引里有多少商品。旧版服务没有这个接口。"""
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except (*TRANSIENT_ERRORS, json.JSONDecodeError, UnicodeDecodeError) as e:
            raise SearchServiceError(f"GET /health failed: {e!r}")
        if not isinstance(data, dict) or data.get("service") != "shopsearch-fast" \
                or isinstance(data.get("docs"), bool) or not isinstance(data.get("docs"), int) or data["docs"] <= 0 \
                or not isinstance(data.get("index_id"), str) or not data["index_id"]:
            raise SearchServiceError(f"{self.base_url} 上的服务没有按预期回答 /health（是旧版搜索服务，或者端口上是别的程序）：{str(data)[:120]!r}")
        return data

    def _only_asked(self, path: str, ids: list, found: list[dict]) -> list[dict]:
        strangers = [p["product_id"] for p in found if p["product_id"] not in set(ids)]
        if strangers:                        # 回来的商品不是我们要的那几个：这个回答不可信
            raise SearchServiceError(f"GET {path} returned products that were not asked for: {strangers[:3]}")
        return found

    def find_product(
        self,
        q: str,
        page: int = 1,
        shop_id: Optional[str] = None,
        price: Optional[str] = None,
        sort: Optional[str] = None,
        service: Optional[str] = None,
    ) -> list[dict]:
        """参数处理与官方 toolkit/find_product.py 一致：空值不传，"default" 去掉。"""
        params: dict = {"q": q, "page": page}
        if shop_id:
            params["shop_id"] = shop_id
        if price:
            params["price"] = price
        if sort and sort != "default":
            params["sort"] = sort
        if service and service != "default":
            service = ",".join(x for x in service.split(",") if x != "default")
            if service:
                params["service"] = service
        return self._get("/find_product", params)

    def view_product_information(self, product_ids: Iterable[str]) -> list[dict]:
        ids = list(product_ids)
        return self._only_asked("/view_product_information", ids,
                                self._get("/view_product_information", {"product_ids": ",".join(ids)}))

    def get_products(self, product_ids: Iterable[str]) -> list[dict]:
        ids = list(product_ids)
        return self._only_asked("/get_product", ids, self._get("/get_product", {"product_ids": ",".join(ids)}))


class DictProductStore:
    """内存里的商品库，单元测试用。"""

    def __init__(self, products: Iterable[dict]):
        self._products = {p["product_id"]: p for p in products}

    def get(self, product_id: str) -> Optional[dict]:
        return self._products.get(product_id)

    def get_many(self, product_ids: Iterable[str]) -> dict[str, dict]:
        return {pid: self._products[pid] for pid in product_ids if pid in self._products}


class HttpProductStore:
    """通过搜索服务的 /get_product 接口取商品，带一个 LRU 缓存。可以多线程共用：锁只护着缓存，
    发 HTTP 请求时不拿锁，所以一个线程的查询慢了不会卡住别的线程。"""

    def __init__(self, client: SearchClient, cache_size: int = 200_000, batch_size: int = 50):
        self.client = client
        self.cache_size = cache_size
        self.batch_size = batch_size
        self._cache: OrderedDict[str, Optional[dict]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, product_id: str) -> Optional[dict]:
        return self.get_many([product_id]).get(product_id)

    def get_many(self, product_ids: Iterable[str]) -> dict[str, dict]:
        ids = list(dict.fromkeys(product_ids))
        # 第一次拿锁时就把缓存里已有的结果（查得到的和确认不存在的）抄一份到本地。返回值只由这份快照和本次新查到的拼成，
        # 不再回头去读共享缓存：发请求期间别的线程可能把刚才命中的条目挤出去，回头读就会把真实存在的商品漏掉
        snapshot: dict[str, Optional[dict]] = {}
        missing = []
        with self._lock:
            for pid in ids:
                if pid in self._cache:
                    snapshot[pid] = self._cache[pid]
                    self._cache.move_to_end(pid)
                elif pid and "," not in pid:     # 编号里带逗号或为空时一定查不到，也不能拼进 URL
                    missing.append(pid)
        fetched: dict[str, Optional[dict]] = {}
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i : i + self.batch_size]
            # 走到这里说明返回的形状已经核对过（见 SearchClient._get），列表里没有的编号才是真的不存在
            found = {p["product_id"]: p for p in self.client.get_products(batch)}
            for pid in batch:
                fetched[pid] = found.get(pid)
        with self._lock:
            self._cache.update(fetched)
            for pid in fetched:
                self._cache.move_to_end(pid)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        snapshot.update(fetched)
        return {pid: snapshot[pid] for pid in ids if snapshot.get(pid) is not None}
