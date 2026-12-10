"""Payment terms: what the company has agreed to, how consistent it is, and what longer terms would be worth."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_DISCOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*%?\s*[/ ]\s*(\d+)\D+?(\d+)")
_NET = re.compile(r"\b(?:net|n)\s*(\d+)\b")
_IMMEDIATE = ("due on receipt", "upon receipt", "immediate", "cod", "cash", "prepaid", "due upon receipt")
UNKNOWN = "Unknown"


def parse_terms(text) -> tuple[float, float, float]:
    """``(net days, discount per cent, discount days)`` from a payment-terms text.

    ``"Net 30"``, ``"N30"`` and ``"Net 30 Days"`` give ``(30, 0, 0)``; ``"2/10 Net 30"`` and ``"2% 10 Net 30"``
    give ``(30, 2, 10)``; ``"Due on receipt"`` gives ``(0, 0, 0)``. Text that cannot be read gives ``nan`` days.
    """
    t = str(text).strip().lower()
    if t in ("", "nan", "none"):
        return (np.nan, 0.0, 0.0)
    if any(word in t for word in _IMMEDIATE):
        return (0.0, 0.0, 0.0)
    m = _DISCOUNT.search(t)
    if m and float(m.group(1)) <= 10:
        return (float(m.group(3)), float(m.group(1)), float(m.group(2)))
    m = _NET.search(t)
    if m:
        return (float(m.group(1)), 0.0, 0.0)
    m = re.fullmatch(r"(\d+)\s*(?:days?)?", t)
    return (float(m.group(1)), 0.0, 0.0) if m else (np.nan, 0.0, 0.0)


def terms_label(text) -> str:
    """A standard label for a terms text: ``Net 30``, ``2/10 Net 30``, ``Due on receipt`` or ``Unknown``."""
    days, discount, discount_days = parse_terms(text)
    if np.isnan(days):
        return UNKNOWN
    if days == 0:
        return "Due on receipt"
    return f"{discount:g}/{discount_days:g} Net {days:g}" if discount else f"Net {days:g}"


def with_terms(lines: pd.DataFrame) -> pd.DataFrame:
    """``lines`` with ``terms`` (the standard label) and ``terms_days`` (net days) added."""
    if "payment_terms" not in lines.columns:
        raise ValueError("lines has no 'payment_terms' column")
    parsed = {t: parse_terms(t) for t in lines["payment_terms"].unique()}
    out = lines.copy()
    out["terms"] = out["payment_terms"].map(terms_label)
    out["terms_days"] = out["payment_terms"].map(lambda t: parsed[t][0])
    return out


def payment_terms_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """Spend, share of spend, vendors and lines for each standard terms label, longest terms first."""
    t = with_terms(lines)
    out = t.groupby("terms").agg(days=("terms_days", "first"), spend=("amount", "sum"), lines=("amount", "size"),
                                 vendors=("vendor" if "vendor" in t.columns else "vendor_name", "nunique")).reset_index()
    total = float(out["spend"].sum())
    out["share"] = out["spend"] / total if total else 0.0
    return out.sort_values(["days", "terms"], ascending=[False, True], na_position="last").reset_index(drop=True)


def weighted_terms_days(lines: pd.DataFrame) -> float:
    """Spend-weighted average net days over the lines whose terms can be read."""
    t = with_terms(lines)
    t = t[t["terms_days"].notna()]
    return float((t["terms_days"] * t["amount"]).sum() / t["amount"].sum()) if t["amount"].sum() > 0 else float("nan")


def terms_inconsistencies(lines: pd.DataFrame) -> pd.DataFrame:
    """Vendors paid on more than one set of terms (often one vendor set up twice under two spellings).

    Per vendor: the terms in use, the longest net days among them, and the spend paid on anything shorter.
    """
    t = with_terms(lines)
    t = t[t["terms_days"].notna()]
    vendor = "vendor" if "vendor" in t.columns else "vendor_name"
    rows = []
    for name, group in t.groupby(vendor):
        if group["terms_days"].nunique() < 2:
            continue
        longest = float(group["terms_days"].max())
        by_terms = group.groupby("terms")["amount"].sum().sort_values(ascending=False)
        rows.append({vendor: name, "terms_in_use": " | ".join(by_terms.index), "longest_days": longest, "spend": float(group["amount"].sum()),
                     "spend_on_shorter_terms": float(group.loc[group["terms_days"] < longest, "amount"].sum())})
    out = pd.DataFrame(rows, columns=[vendor, "terms_in_use", "longest_days", "spend", "spend_on_shorter_terms"])
    return out.sort_values("spend_on_shorter_terms", ascending=False).reset_index(drop=True)


def terms_opportunity(lines: pd.DataFrame, target_days: float = 45, cost_of_capital: float = 0.08) -> pd.DataFrame:
    """What paying at ``target_days`` instead of sooner would be worth, per vendor.

    For spend on terms shorter than the target: ``spend x (target - days) / 365 x cost of capital``. This is
    an estimate of a financing benefit under those two assumptions, not a price saving, and it ignores early
    payment discounts that would be given up.
    """
    t = with_terms(lines)
    t = t[t["terms_days"].notna() & (t["terms_days"] < target_days)]
    vendor = "vendor" if "vendor" in t.columns else "vendor_name"
    if t.empty:
        return pd.DataFrame(columns=[vendor, "spend_on_short_terms", "average_days", "days_gained", "estimated_value"])
    t = t.assign(_weighted=t["terms_days"] * t["amount"], _value=t["amount"] * (target_days - t["terms_days"]) / 365 * cost_of_capital)
    out = t.groupby(vendor).agg(spend_on_short_terms=("amount", "sum"), _weighted=("_weighted", "sum"), estimated_value=("_value", "sum")).reset_index()
    out["average_days"] = out["_weighted"] / out["spend_on_short_terms"]
    out["days_gained"] = target_days - out["average_days"]
    return out.drop(columns="_weighted")[[vendor, "spend_on_short_terms", "average_days", "days_gained", "estimated_value"]].sort_values(
        "estimated_value", ascending=False).reset_index(drop=True)
