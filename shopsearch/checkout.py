"""总价、用券和预算的计算。

公式照搬官方评测脚本 ShoppingBench/src/agent/run_evaluate.py 的 eval_voucher：
  - 总价 = 各商品价格之和（每件 1 个）。
  - 券可用：总价 >= threshold，并且券是平台券，或者是店铺券且所有商品来自同一家店。
    （题干写的是"超过"，官方代码用的是 >=，这里以代码为准。）
  - 固定金额券：总价 - face_value。
  - 百分比券：max(总价 × (1 - discount), 总价 - cap)。
  - 在预算内：总价 <= 预算；或者券可用且用券后的价格 <= 预算。

calc_checkout 工具和判分程序共用这一份实现。
"""

from __future__ import annotations

import math
from typing import Optional

VOUCHER_TYPES = ("platform", "shop")
DISCOUNT_TYPES = ("fixed", "percentage")


def is_finite_number(x) -> bool:
    """是不是一个可以拿来算账的数：整数或浮点数，不是布尔值、NaN、无穷大，也没有大到转不成浮点数。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


_is_number = is_finite_number


def validate_voucher(voucher: dict) -> None:
    """不合法时抛 ValueError，错误信息会原样返回给模型。"""
    if not isinstance(voucher, dict):
        raise ValueError("voucher must be an object")
    if voucher.get("voucher_type") not in VOUCHER_TYPES:
        raise ValueError(f"voucher.voucher_type must be one of {list(VOUCHER_TYPES)}")
    if voucher.get("discount_type") not in DISCOUNT_TYPES:
        raise ValueError(f"voucher.discount_type must be one of {list(DISCOUNT_TYPES)}")
    if not _is_number(voucher.get("threshold")) or voucher["threshold"] < 0:
        raise ValueError("voucher.threshold must be a non-negative finite number")
    if voucher["discount_type"] == "fixed":
        if not _is_number(voucher.get("face_value")) or voucher["face_value"] < 0:
            raise ValueError("voucher.face_value must be a non-negative finite number when discount_type is 'fixed'")
    else:
        discount = voucher.get("discount")
        if not _is_number(discount) or not (0 < discount <= 1):
            raise ValueError("voucher.discount must be a finite number in (0, 1] (e.g. 0.14 for 14%) when discount_type is 'percentage'")
        if not _is_number(voucher.get("cap")) or voucher["cap"] < 0:
            raise ValueError("voucher.cap must be a non-negative finite number when discount_type is 'percentage'")


def price_after_voucher(total_price: float, voucher: dict) -> float:
    if voucher["discount_type"] == "fixed":
        return total_price - voucher["face_value"]
    if voucher["discount_type"] == "percentage":
        return max(total_price * (1 - voucher["discount"]), total_price - voucher["cap"])
    raise ValueError(f"Invalid voucher discount type: {voucher['discount_type']}")


def checkout(products: list[dict], voucher: Optional[dict] = None, budget: Optional[float] = None) -> dict:
    """products 是完整的商品记录（至少含 price 和 shop_id）。"""
    total_price = 0
    shop_ids = set()
    for p in products:
        total_price += p["price"]
        shop_ids.add(p["shop_id"])

    result = {
        "total_price": total_price,
        # 商品库里有一个商品（4283082002）的 shop_id 是空值。空值和字符串放在一起直接排序会抛 TypeError：
        # 它和任何别的商品一起算账、或者一起出现在用券题的答案里，都会让这一步报错（RL 里会被记成基础设施故障）
        "shop_ids": sorted(shop_ids, key=lambda x: (x is None, str(x))),
        "same_shop": len(shop_ids) == 1,
        "voucher_applicable": None,
        "voucher_reason": None,
        "price_after_voucher": None,
        "final_price": total_price,
        "budget": budget,
        "within_budget": None,
    }

    applicable = False
    after = None
    if voucher is not None:
        scope_ok = voucher["voucher_type"] == "platform" or (voucher["voucher_type"] == "shop" and len(shop_ids) == 1)
        threshold_ok = total_price >= voucher["threshold"]
        applicable = scope_ok and threshold_ok
        if not scope_ok:
            reason = "shop voucher requires all products to come from the same shop"
        elif not threshold_ok:
            reason = f"total price {total_price} is below the voucher threshold {voucher['threshold']}"
        else:
            reason = "voucher applied"
            after = price_after_voucher(total_price, voucher)
        result["voucher_applicable"] = applicable
        result["voucher_reason"] = reason
        result["price_after_voucher"] = after
        if applicable:
            result["final_price"] = after

    if budget is not None:
        # 与官方 eval_voucher 的判断顺序相同
        if total_price <= budget:
            result["within_budget"] = True
        elif applicable:
            result["within_budget"] = after <= budget
        else:
            result["within_budget"] = False
    return result
