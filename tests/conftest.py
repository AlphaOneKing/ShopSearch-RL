"""测试用的小商品库和假的搜索客户端，不需要启动搜索服务。"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsearch.client import DictProductStore  # noqa: E402
from shopsearch.rules import LexicalTitleSim  # noqa: E402
from shopsearch.tools import ShopSession  # noqa: E402


def _p(pid, shop, title, price, service=(), attributes=None, sku=None):
    return {
        "product_id": pid, "shop_id": shop, "brand": "", "category": "", "title": title,
        "short_description": "short " + title, "description": "long description of " + title + " " + "x" * 2000,
        "specification": "", "price": float(price), "sold_count": int(price) % 7,
        "sku_options": sku or {}, "attributes": attributes or {}, "service": list(service),
    }


CATALOG = [
    _p("P1", "S1", "Acme Wireless Mouse Black", 100, ["freeShipping"],
       {"color": ["black"], "connectivity": ["wireless"]}, {"1": {"color family": "black"}, "2": {"color family": "grey"}}),
    _p("P2", "S1", "Acme Wireless Mouse White", 120, ["freeShipping"], {"color": ["white"]}),
    _p("P3", "S1", "Acme Mechanical Keyboard", 300, ["COD", "freeShipping"], {"switch": ["blue"]}),
    _p("P4", "S2", "Zeta Wireless Mouse Black", 90, [], {"color": ["black"]}),
    _p("P5", "S2", "Zeta Mechanical Keyboard", 280, ["COD"], {"switch": ["blue"]}),
    _p("P6", "S3", "Garden Hose 20m", 453, ["official"], {}),
    _p("P7", "S3", "Acme Wireless Mouse Black Pro", 105, ["freeShipping"], {"color": ["black"]}),
]


class FakeClient:
    """按"标题包含全部查询词"做匹配的假搜索。"""

    index_id = "fake-index"              # 测试里改这个类属性，模拟"换了一份索引"

    def __init__(self, catalog):
        self.catalog = catalog
        self.calls = 0

    def health(self):
        return {"service": "shopsearch-fast", "docs": len(self.catalog), "index_id": self.index_id}

    def find_product(self, q, page=1, shop_id=None, price=None, sort=None, service=None):
        self.calls += 1
        words = q.lower().split()
        hits = [p for p in self.catalog if all(w in p["title"].lower() for w in words)]
        if shop_id:
            hits = [p for p in hits if p["shop_id"] == shop_id]
        if price and "-" in price:
            lo_s, hi_s = price.split("-", 1)
            if lo_s.strip():
                hits = [p for p in hits if p["price"] >= float(lo_s)]
            if hi_s.strip():
                hits = [p for p in hits if p["price"] <= float(hi_s)]
        if service:
            req = [s for s in service.split(",") if s and s != "default"]
            hits = [p for p in hits if all(s in p["service"] for s in req)]
        if sort == "priceasc":
            hits = sorted(hits, key=lambda p: p["price"])
        elif sort == "pricedesc":
            hits = sorted(hits, key=lambda p: p["price"], reverse=True)
        elif sort == "order":
            hits = sorted(hits, key=lambda p: p["sold_count"], reverse=True)
        hits = hits[(page - 1) * 10 : page * 10]
        return [{k: p[k] for k in ("product_id", "shop_id", "title", "price", "service", "sold_count")} for p in hits]

    def view_product_information(self, product_ids):
        by_id = {p["product_id"]: p for p in self.catalog}
        return [{k: by_id[i][k] for k in ("product_id", "short_description", "description", "sku_options", "attributes")}
                for i in product_ids if i in by_id]

    def get_products(self, product_ids):
        by_id = {p["product_id"]: p for p in self.catalog}
        return [by_id[i] for i in product_ids if i in by_id]


MOUSE = {"product_id": "P1", "title": ["Acme Wireless Mouse Black"], "price": [{"less than": [0, 110]}],
         "attributes": [{"color": ["black"]}], "service": ["freeShipping"]}
KEYBOARD = {"product_id": "P3", "title": ["Acme Mechanical Keyboard"], "attributes": [{"switch": ["blue"]}]}

PRODUCT_TASK = {"query": "a black wireless mouse under 110 with free shipping", "reward": MOUSE}
SHOP_TASK = {"query": "a shop selling (1) a black wireless mouse (2) a mechanical keyboard",
             "reward": [{k: v for k, v in MOUSE.items() if k != "price"}, KEYBOARD]}
VOUCHER_TASK = {
    "query": "mouse and keyboard, budget 360, shop voucher: spend 350 get 50 off",
    "reward": [{k: v for k, v in MOUSE.items() if k != "price"}, KEYBOARD],
    "voucher": {"voucher_type": "shop", "threshold": 350, "discount_type": "fixed", "face_value": 50,
                "discount": None, "cap": None, "price_after_voucher": 350.0, "budget": 360},
}
REFUSE_TASK = {"query": "something that must be refused", "expected_status": "refuse"}
PARTIAL_TASK = {"query": "a black wireless mouse under 10", "expected_status": "partial_alternative"}


@pytest.fixture
def store():
    return DictProductStore(CATALOG)


@pytest.fixture
def sim():
    return LexicalTitleSim()


@pytest.fixture
def make_session(store):
    def _make(**kwargs):
        return ShopSession(FakeClient(CATALOG), store, **kwargs)
    return _make
