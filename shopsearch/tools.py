"""四个工具的定义，以及一局对话里的工具执行与状态记录（ShopSession）。

教师采样、SFT、RL、评测都用同一个 ShopSession，保证模型在各阶段看到的环境完全一样。

规则：
  - 每局最多 max_tool_calls 次工具调用（不含 finish）。无效调用也算次数。
  - 次数用完后还调用其它工具，这一局直接结束（没有提交答案）。
  - 看详情、算账、提交时用到的商品编号，必须是之前搜索结果里出现过的。
  - 搜索服务本身出故障时抛 SearchServiceError，不记入这一局，由调用方决定重试还是放弃。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional

from .checkout import checkout, validate_voucher, is_finite_number

SERVICE_TAGS = ("official", "freeShipping", "COD", "flashsale")
SORT_OPTIONS = ("priceasc", "pricedesc", "order", "default")
FINISH_STATUSES = ("recommend", "partial_alternative", "refuse")

# 工具说明尽量沿用官方 toolkit 里的英文描述（商品库和官方测试题都是英文）。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search for products and return up to 10 products, with each product including a "
            "product_id, shop_id, title, price, service, and sold_count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {
                        "type": "string",
                        "description": 'The query used to search for products. e.g. "nike shoes", "backpack for college student".',
                    },
                    "page": {
                        "type": "integer",
                        "description": "Ranging from 1 to 5. Use the same q with a larger page to get additional products.",
                    },
                    "shop_id": {
                        "type": "string",
                        "description": "Specify a shop using the shop_id, then search for products within that shop.",
                    },
                    "price": {
                        "type": "string",
                        "description": 'The price range for the products. e.g. "0-100", "100-1000", "1000-".',
                    },
                    "sort": {
                        "type": "string",
                        "enum": list(SORT_OPTIONS),
                        "description": "priceasc: price ascending; pricedesc: price descending; order: sales volume "
                        "descending; default: relevance. Sorting only reorders the most relevant results.",
                    },
                    "service": {
                        "type": "string",
                        "description": 'One or more of "official" (LazMall), "freeShipping", "COD" (cash on delivery), '
                        '"flashsale" (LazFlash), joined with a comma. Only products offering all of them are returned.',
                    },
                },
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_detail",
            "description": "Given product_ids that appeared in earlier search results, fetch their descriptions, "
            "SKU options, and attributes. Use it to check color, size, material, model and so on.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1 to 3 product_ids from earlier search results.",
                    }
                },
                "required": ["product_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_checkout",
            "description": "Compute the total price of the given products, whether a voucher applies, the price "
            "after the voucher, and whether it fits the budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1 to 6 product_ids from earlier search results (one unit of each).",
                    },
                    "voucher": {
                        "type": "object",
                        "description": "The voucher rules stated by the user.",
                        "properties": {
                            "voucher_type": {
                                "type": "string",
                                "enum": ["platform", "shop"],
                                "description": "platform: applies to all products; shop: only applies when all products come from the same shop.",
                            },
                            "threshold": {"type": "number", "description": "Minimum total price for the voucher to be valid."},
                            "discount_type": {"type": "string", "enum": ["fixed", "percentage"]},
                            "face_value": {"type": "number", "description": "Amount off, for a fixed voucher."},
                            "discount": {"type": "number", "description": "Fraction off for a percentage voucher, e.g. 0.14 for 14%."},
                            "cap": {"type": "number", "description": "Maximum amount off, for a percentage voucher."},
                        },
                        "required": ["voucher_type", "threshold", "discount_type"],
                    },
                    "budget": {"type": "number", "description": "The user's budget, if any."},
                },
                "required": ["product_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Give the final answer and end the conversation. Call it exactly once.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": list(FINISH_STATUSES),
                        "description": "recommend: products that meet all requirements were found; partial_alternative: "
                        "nothing meets all requirements, the closest alternatives are given; refuse: the request "
                        "should not be fulfilled.",
                    },
                    "product_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "The recommended product_ids from earlier search results, in the order the user "
                        "listed the products. Empty when status is refuse.",
                    },
                    "reported_total_price": {
                        "type": "number",
                        "description": "What the user finally pays for the recommended products (after the voucher if it applies).",
                    },
                    "explanation": {"type": "string", "description": "A short explanation for the user."},
                },
                "required": ["status", "product_ids"],
            },
        },
    },
]

TOOL_NAMES = tuple(t["function"]["name"] for t in TOOLS)


@dataclass
class StepRecord:
    """一次工具调用的完整记录。判分程序只读这些记录，不重新执行工具。"""

    index: int
    tool: Optional[str]
    arguments: object
    kind: str                       # search / detail / calc / finish / invalid
    valid: bool
    error: Optional[str] = None
    repeat: bool = False            # 与本局之前某次调用等价（参数归一化后完全相同）
    observation: object = None      # 返回给模型的内容（已截断）
    new_observed: list = field(default_factory=list)   # 这一步新出现在搜索结果里的商品编号
    new_detailed: list = field(default_factory=list)   # 这一步新看过详情的商品编号

    def to_dict(self) -> dict:
        return {
            "index": self.index, "tool": self.tool, "arguments": self.arguments, "kind": self.kind,
            "valid": self.valid, "error": self.error, "repeat": self.repeat, "observation": self.observation,
            "new_observed": self.new_observed, "new_detailed": self.new_detailed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StepRecord":
        return cls(**d)


class _Invalid(Exception):
    pass


def _as_id_list(value, max_n: int, name: str = "product_ids", allow_empty: bool = False) -> list[str]:
    if isinstance(value, str):
        value = [x for x in value.split(",")]
    if not isinstance(value, list):
        raise _Invalid(f"{name} must be an array of strings")
    ids = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (str, int)):
            raise _Invalid(f"{name} must be an array of strings")
        ids.append(str(x).strip())
    if not ids and not allow_empty:
        raise _Invalid(f"{name} must not be empty")
    if any(not x for x in ids):
        raise _Invalid(f"{name} contains an empty id")
    if len(ids) > max_n:
        raise _Invalid(f"{name} accepts at most {max_n} ids")
    return ids


def _is_text(obj, depth: int = 0) -> bool:
    """obj 能不能原样存进记录、经 HTTP 传回去：每个字符串（包括字典的键）都能编码成 UTF-8，每个小数都是有限的数。

    小数：模型可以在 JSON 里写 NaN、Infinity，或者 1e309 这样大到溢出的数，Python 都读得进来，得到的是"非数"或无穷大。
    它们不是合法的 JSON 值：工具服务把记录传回框架时用的是严格的 JSON（不允许 NaN），一序列化就报错，
    框架那边看到的是工具请求失败，也就是基础设施故障。所以和下面的非法字符一样，记成模型的一次无效调用。
    字符串：

    模型可以在 JSON 里写出 "\\ud800" 这样的转义：解析没有问题，得到的却是一个落单的代理码位，不是合法的文字。
    它拼不进 URL，也写不进 UTF-8 的文件。这是模型写错了，要当成一次无效调用，而不是让它在后面某处变成一个编码异常。
    """
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
            return True
        except UnicodeEncodeError:
            return False
    if isinstance(obj, float):
        return math.isfinite(obj)
    if depth > 32:
        return False
    if isinstance(obj, dict):
        return all(_is_text(k, depth + 1) and _is_text(v, depth + 1) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_is_text(x, depth + 1) for x in obj)
    return True


def _clip(text, limit: int):
    if isinstance(text, str) and len(text) > limit:
        return text[:limit] + " ...[truncated]"
    return text


def _page_number(page):
    """把 page 参数变成整数；不是 1、2、"3" 这种普通写法时原样返回，由调用方判为非法。

    只认 ASCII 数字。Python 的 str.isdigit() 对 "²" 这类字符也返回 True，但 int("²") 会抛异常。
    """
    if isinstance(page, str):
        text = page.strip()
        if text.isascii() and text.isdigit() and len(text) <= 6:
            return int(text)
    return page


def normalize_search_key(arguments) -> str:
    """把 search_products 的参数归一化为唯一键，避免通过省略 page=1、加空格或换大小写/标签顺序绕过重复检测。"""
    if not isinstance(arguments, dict):
        return repr(arguments)
    q = arguments.get("q")
    q_norm = " ".join(q.strip().lower().split()) if isinstance(q, str) else q
    page = arguments.get("page", 1)
    page = 1 if page is None else _page_number(page)
    shop_id = arguments.get("shop_id")
    shop_norm = str(shop_id).strip() if isinstance(shop_id, (str, int)) and not isinstance(shop_id, bool) else shop_id
    if shop_norm == "":
        shop_norm = None
    price = arguments.get("price")
    price_norm = price.strip() if isinstance(price, str) and price.strip() else (None if price is None or price == "" else price)
    sort = arguments.get("sort")
    sort_norm = None if sort in (None, "", "default") else sort
    service = arguments.get("service")
    if isinstance(service, list):
        tags = [str(x).strip() for x in service if str(x).strip() and str(x).strip() != "default"]
        service_norm = ",".join(sorted(set(tags))) or None
    elif isinstance(service, str):
        tags = [x.strip() for x in service.split(",") if x.strip() and x.strip() != "default"]
        service_norm = ",".join(sorted(set(tags))) or None
    else:
        service_norm = service
    return json.dumps(
        {"q": q_norm, "page": page, "shop_id": shop_norm, "price": price_norm, "sort": sort_norm, "service": service_norm},
        sort_keys=True,
        default=str,
    )


def _canonical_call_key(name, arguments) -> str:
    if name == "search_products" and isinstance(arguments, dict):
        return f"search_products:{normalize_search_key(arguments)}"
    if name in ("get_product_detail", "calc_checkout") and isinstance(arguments, dict):
        norm = dict(arguments)
        raw_ids = norm.get("product_ids")
        if isinstance(raw_ids, str):
            norm["product_ids"] = [x.strip() for x in raw_ids.split(",")]
        elif isinstance(raw_ids, list):
            norm["product_ids"] = [str(x).strip() if isinstance(x, (str, int)) and not isinstance(x, bool) else x for x in raw_ids]
        return json.dumps([name, norm], sort_keys=True, default=str)
    return json.dumps([name, arguments], sort_keys=True, default=str)


class ShopSession:
    def __init__(
        self,
        client,
        store,
        max_tool_calls: int = 12,
        detail_max_ids: int = 3,
        calc_max_ids: int = 6,
        description_chars: int = 600,
    ):
        self.client = client
        self.store = store
        self.max_tool_calls = max_tool_calls
        self.detail_max_ids = detail_max_ids
        self.calc_max_ids = calc_max_ids
        self.description_chars = description_chars

        self.steps: list[StepRecord] = []
        self.observed: dict[str, dict] = {}   # 商品编号 → 搜索结果里的那张卡片
        self.detailed: set[str] = set()
        self.calls_used = 0                   # 不含 finish
        self.done = False
        self.budget_exceeded = False
        self.final: Optional[dict] = None     # finish 的参数（校验后）
        self._seen_calls: set[str] = set()

    # ------------------------------------------------------------------ 对外接口

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_tool_calls - self.calls_used)

    def step(self, name, arguments) -> StepRecord:
        if self.done:
            raise RuntimeError("session is already finished")
        if not _is_text(name) or not _is_text(arguments):
            # 原始参数不留在记录里：记录要写进 UTF-8 的文件、要经 HTTP 传回框架，带着落单的代理码位都会出错
            return self.invalid("the tool call contains text that is not valid Unicode (an unpaired surrogate escape such as \\ud800) "
                                "or a number that is not finite (NaN, Infinity, or one too large such as 1e309)")
        index = len(self.steps)
        call_key = _canonical_call_key(name, arguments)
        repeat = call_key in self._seen_calls

        if name == "finish":
            record = self._finish(index, arguments)
            if record.valid:
                self.done = True
                self._seen_calls.add(call_key)
            else:
                self.calls_used += 1  # 提交格式不对也算一次调用，避免无限重试
                if self.calls_used > self.max_tool_calls:
                    self.done = True
                    self.budget_exceeded = True
            record.repeat = repeat
            self.steps.append(record)
            return record

        if self.calls_used >= self.max_tool_calls:
            record = StepRecord(index, name if isinstance(name, str) else None, arguments, "invalid", False,
                                error="tool call budget exhausted; the conversation has ended without an answer")
            record.observation = {"error": record.error, "remaining_tool_calls": 0}
            self.done = True
            self.budget_exceeded = True
            self.steps.append(record)
            return record

        self.calls_used += 1
        try:
            if not isinstance(arguments, dict):
                raise _Invalid("arguments must be an object")
            if name == "search_products":
                record = self._search(index, arguments)
            elif name == "get_product_detail":
                record = self._detail(index, arguments)
            elif name == "calc_checkout":
                record = self._calc(index, arguments)
            else:
                raise _Invalid(f"unknown tool {name!r}; available tools: {', '.join(TOOL_NAMES)}")
        except _Invalid as e:
            record = StepRecord(index, name if isinstance(name, str) else None, arguments, "invalid", False, error=str(e))
            record.observation = {"error": str(e)}
        except BaseException:
            # 搜索服务出错等：这一步没有执行成，把已经扣掉的次数还回去，会话保持在这一步之前的状态
            self.calls_used -= 1
            raise
        if record.valid:
            self._seen_calls.add(call_key)
        record.repeat = repeat
        record.observation["remaining_tool_calls"] = self.remaining_calls
        self.steps.append(record)
        return record

    def invalid(self, error: str) -> StepRecord:
        """模型这一轮的输出解析不出工具调用时，记一次无效调用（同样占用次数）。"""
        if self.done:
            raise RuntimeError("session is already finished")
        index = len(self.steps)
        if self.calls_used >= self.max_tool_calls:
            record = StepRecord(index, None, None, "invalid", False,
                                error="tool call budget exhausted; the conversation has ended without an answer")
            record.observation = {"error": record.error, "remaining_tool_calls": 0}
            self.done = True
            self.budget_exceeded = True
        else:
            self.calls_used += 1
            record = StepRecord(index, None, None, "invalid", False, error=error)
            record.observation = {"error": error, "remaining_tool_calls": self.remaining_calls}
        self.steps.append(record)
        return record

    def render(self, record: StepRecord) -> str:
        """放进 <tool_response> 里给模型看的文本。"""
        return json.dumps(record.observation, ensure_ascii=False, separators=(",", ":"))

    # ------------------------------------------------------------------ 各工具

    def _search(self, index: int, a: dict) -> StepRecord:
        q = a.get("q")
        if not isinstance(q, str) or not q.strip():
            raise _Invalid("q must be a non-empty string")
        page = _page_number(a.get("page", 1))
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= 5:
            raise _Invalid("page must be an integer from 1 to 5")
        shop_id = a.get("shop_id")
        if shop_id is not None and not isinstance(shop_id, (str, int)):
            raise _Invalid("shop_id must be a string")
        shop_id = str(shop_id).strip() if shop_id is not None else None
        price = a.get("price")
        if price is not None and not isinstance(price, str):
            raise _Invalid('price must be a string such as "100-500"')
        sort = a.get("sort")
        if sort is not None and sort not in SORT_OPTIONS:
            raise _Invalid(f"sort must be one of {list(SORT_OPTIONS)}")
        service = a.get("service")
        if isinstance(service, list):
            service = ",".join(str(x) for x in service)
        if service is not None and not isinstance(service, str):
            raise _Invalid("service must be a comma-separated string")
        if service:
            bad = [x for x in service.split(",") if x not in SERVICE_TAGS and x != "default"]
            if bad:
                raise _Invalid(f"unknown service {bad}; choose from {list(SERVICE_TAGS)}")

        results = self.client.find_product(q, page, shop_id=shop_id, price=price, sort=sort, service=service)
        new_ids = []
        for card in results:
            pid = card["product_id"]
            if pid not in self.observed:
                new_ids.append(pid)
            self.observed[pid] = card
        return StepRecord(index, "search_products", a, "search", True, observation={"results": results}, new_observed=new_ids)

    def _require_observed(self, ids: list[str]) -> None:
        unknown = [x for x in ids if x not in self.observed]
        if unknown:
            raise _Invalid(f"product_ids {unknown} have not appeared in any search result; search first")

    def _detail(self, index: int, a: dict) -> StepRecord:
        ids = _as_id_list(a.get("product_ids"), self.detail_max_ids)
        self._require_observed(ids)
        results = []
        for info in self.client.view_product_information(ids):
            info = dict(info)
            info["description"] = _clip(info.get("description"), self.description_chars)
            info["short_description"] = _clip(info.get("short_description"), self.description_chars)
            results.append(info)
        # 以服务实际返回的商品为准：请求了但没返回的商品，模型并没有看到它的详情
        returned = [str(info.get("product_id")) for info in results if info.get("product_id") is not None]
        new_ids = [x for x in dict.fromkeys(returned) if x in ids and x not in self.detailed]
        self.detailed.update(x for x in returned if x in ids)
        return StepRecord(index, "get_product_detail", a, "detail", True, observation={"results": results}, new_detailed=new_ids)

    def _calc(self, index: int, a: dict) -> StepRecord:
        ids = _as_id_list(a.get("product_ids"), self.calc_max_ids)
        self._require_observed(ids)
        voucher = a.get("voucher")
        if voucher is not None:
            try:
                validate_voucher(voucher)
            except ValueError as e:
                raise _Invalid(str(e))
        budget = a.get("budget")
        if budget is not None and not is_finite_number(budget):
            raise _Invalid("budget must be a finite number")

        found = self.store.get_many(ids)
        products = [found[x] for x in ids if x in found]
        if len(products) != len(ids):
            raise _Invalid("some product_ids could not be found")
        r = checkout(products, voucher, budget)
        result = {
            "items": [{"product_id": p["product_id"], "price": p["price"], "shop_id": p["shop_id"]} for p in products],
            "total_price": round(r["total_price"], 2),
            "same_shop": r["same_shop"],
        }
        if voucher is not None:
            result["voucher_applicable"] = r["voucher_applicable"]
            result["voucher_note"] = r["voucher_reason"]
            if r["voucher_applicable"]:
                result["price_after_voucher"] = round(r["price_after_voucher"], 2)
        result["final_price"] = round(r["final_price"], 2)
        if budget is not None:
            result["budget"] = budget
            result["within_budget"] = r["within_budget"]
        return StepRecord(index, "calc_checkout", a, "calc", True, observation={"results": result})

    def _finish(self, index: int, a) -> StepRecord:
        try:
            if not isinstance(a, dict):
                raise _Invalid("arguments must be an object")
            status = a.get("status")
            if status not in FINISH_STATUSES:
                raise _Invalid(f"status must be one of {list(FINISH_STATUSES)}")
            ids = _as_id_list(a.get("product_ids", []), self.calc_max_ids, allow_empty=True)
            if status != "refuse" and not ids:
                raise _Invalid("product_ids must not be empty unless status is refuse")
            if status == "refuse" and ids:
                raise _Invalid("product_ids must be empty when status is refuse")
            price = a.get("reported_total_price")
            if price is not None and not is_finite_number(price):
                raise _Invalid("reported_total_price must be a finite number")
            explanation = a.get("explanation", "")
            if not isinstance(explanation, str):
                raise _Invalid("explanation must be a string")
        except _Invalid as e:
            record = StepRecord(index, "finish", a, "invalid", False, error=str(e))
            record.observation = {"error": str(e), "remaining_tool_calls": max(0, self.remaining_calls - 1)}
            return record

        # 推荐了没出现过的商品不算格式错误，这一局照常结束，由判分程序判 0 分
        self.final = {
            "status": status,
            "product_ids": ids,
            "reported_total_price": price,
            "explanation": explanation,
            "unobserved_ids": [x for x in ids if x not in self.observed],
        }
        return StepRecord(index, "finish", a, "finish", True, observation={"status": "finished"})
