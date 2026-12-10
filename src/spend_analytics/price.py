"""Price variance: the same item bought at different unit prices, and what the gap adds up to.

Lines are compared only when they share an ``item_id`` and a unit of measure and, by default, fall in the
same calendar quarter. Within that, the lines are grouped by vendor (or site or business unit), each group
gets its volume-weighted average price, and that is set against a benchmark: the best group's average price,
or the median line price.

Purchase price variance (PPV) is quantity times the gap to the benchmark, counted only where the group paid
more. It is an estimate of what the benchmark price would have saved on the volumes actually bought. It is
not a saving anyone has made, and not all of it can be had: prices move over time, small lots cost more,
and the cheapest vendor may not be able to supply everything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BENCHMARKS = ("best", "median")
PERIODS = ("quarter", "month", "all")
GROUPINGS = ("vendor", "site", "business_unit", "quarter")


def _priced_lines(lines: pd.DataFrame, unit_ratio: float) -> pd.DataFrame:
    """Lines that can be compared: an item_id, a positive quantity; marks probable unit-of-measure slips."""
    for c in ("item_id", "quantity", "unit_price", "amount"):
        if c not in lines.columns:
            raise ValueError(f"lines has no '{c}' column")
    priced = lines[(lines["item_id"].astype(str) != "") & (lines["quantity"] > 0)].copy()
    if "uom" not in priced.columns:
        priced["uom"] = ""
    if "po_date" in priced.columns:
        priced["quarter"] = priced["po_date"].dt.to_period("Q").astype(str)
    median = priced.groupby(["item_id", "uom"])["unit_price"].transform("median")
    ratio = priced["unit_price"] / median.where(median > 0, np.nan)
    priced["unit_suspect"] = (ratio > unit_ratio) | (ratio < 1 / unit_ratio)
    return priced


def unit_suspects(lines: pd.DataFrame, unit_ratio: float = 3.0) -> pd.DataFrame:
    """Lines priced more than ``unit_ratio`` times above or below their item's median: probably keyed in another
    unit of measure (a case instead of a piece). They are left out of the price comparison and listed here."""
    priced = _priced_lines(lines, unit_ratio)
    return priced[priced["unit_suspect"]].drop(columns=["unit_suspect", "quarter"], errors="ignore")


def price_variance(lines: pd.DataFrame, by: str = "vendor", benchmark: str = "best", period: str = "quarter", min_lines: int = 2,
                   flag_pct: float = 0.05, unit_ratio: float = 3.0) -> pd.DataFrame:
    """Average price paid for each item by each ``by`` group, against the item's benchmark.

    ``by``         ``vendor``, ``site``, ``business_unit`` or ``quarter`` (the same item over time)
    ``benchmark``  ``best``: the lowest group average among groups with at least ``min_lines`` lines (so that
                   one odd line does not set the bar; the lowest of all when no group has that many);
                   ``median``: the median unit price over the lines compared
    ``period``     ``quarter`` (or ``month``): prices are only compared with purchases of the same item in
                   the same calendar quarter, which keeps general price movements out of the variance;
                   ``all``: one benchmark per item for the whole period. Comparing ``by="quarter"`` always
                   uses the whole period.
    ``flag_pct``   a group is flagged when it paid at least this much more than the benchmark overall

    One row per item and group, for groups that could be compared at least once (someone else bought the item
    in the same period): ``lines``, ``quantity``, ``spend``, ``avg_price``, ``benchmark_price`` (what the
    benchmark averaged over the group's own volumes), ``variance_pct``, ``ppv`` (the estimated purchase price
    variance: the excess over the benchmark, summed over the periods where the group paid more, never
    negative), ``compared_spend`` and ``flagged``. Lines with no ``item_id`` and probable unit-of-measure
    slips are left out.
    """
    if benchmark not in BENCHMARKS:
        raise ValueError(f"benchmark must be one of {', '.join(BENCHMARKS)}")
    if period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)}")
    priced = _priced_lines(lines, unit_ratio)
    if by not in priced.columns:
        raise ValueError(f"lines has no '{by}' column to compare prices by")
    priced = priced[~priced["unit_suspect"]]
    if period != "all" and by != "quarter":
        if "po_date" not in priced.columns:
            raise ValueError("comparing within a period needs a 'po_date' column; use period='all'")
        window = priced["quarter"] if period == "quarter" else priced["po_date"].dt.to_period("M").astype(str)
    else:
        window = "all"
    priced = priced.assign(_value=priced["quantity"] * priced["unit_price"], _period=window)
    keys = ["item_id", "uom"]
    cell = keys + ["_period"]
    cells = priced.groupby(cell + [by]).agg(lines=("_value", "size"), quantity=("quantity", "sum"), spend=("_value", "sum")).reset_index()
    cells["avg_price"] = cells["spend"] / cells["quantity"]
    comparable = cells.groupby(cell)[by].transform("size") >= 2
    if benchmark == "best":
        best = cells[cells["lines"] >= min_lines].groupby(cell)["avg_price"].min().rename("_best")
        lowest = cells.groupby(cell)["avg_price"].min().rename("_lowest")
        cells = cells.join(best, on=cell).join(lowest, on=cell)
        reference = cells["_best"].fillna(cells["_lowest"])
    else:
        cells = cells.join(priced.groupby(cell)["unit_price"].median().rename("_median"), on=cell)
        reference = cells["_median"]
    cells["expected"] = cells["quantity"] * reference.where(comparable, cells["avg_price"])
    cells["ppv"] = (cells["spend"] - cells["expected"]).clip(lower=0.0)
    cells["compared_spend"] = cells["spend"].where(comparable, 0.0)
    out = cells.groupby(keys + [by]).agg(lines=("lines", "sum"), quantity=("quantity", "sum"), spend=("spend", "sum"),
                                         expected=("expected", "sum"), ppv=("ppv", "sum"), compared_spend=("compared_spend", "sum")).reset_index()
    out = out[out["compared_spend"] > 0].copy()
    out["avg_price"] = out["spend"] / out["quantity"]
    out["benchmark_price"] = out["expected"] / out["quantity"]
    out["variance_pct"] = out["spend"] / out["expected"] - 1
    out["flagged"] = out["variance_pct"] >= flag_pct
    described = [c for c in ("description", "category", "subcategory") if c in priced.columns]
    if described and len(out):
        for column in described:  # the commonest description and category of each item
            counts = priced.groupby(keys + [column]).size().rename("_n").reset_index()
            commonest = counts.sort_values(keys + ["_n", column], ascending=[True, True, False, True], kind="stable").drop_duplicates(keys)
            out = out.join(commonest.set_index(keys)[column], on=keys)
    else:
        described = []
    front = keys + described + [by, "lines", "quantity", "spend", "avg_price", "benchmark_price", "variance_pct", "ppv", "compared_spend", "flagged"]
    return out[front].sort_values(["ppv", "item_id"], ascending=[False, True], kind="stable").reset_index(drop=True)


def price_variance_items(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per item from the output of ``price_variance``: groups, spend, lowest and highest average price,
    the spread between them and the item's total estimated PPV."""
    if pairs.empty:
        return pd.DataFrame(columns=["item_id", "uom", "groups", "lines", "spend", "lowest_avg_price", "highest_avg_price", "spread_pct",
                                     "flagged_groups", "ppv"])
    keys = [c for c in ("item_id", "uom", "description", "category", "subcategory") if c in pairs.columns]
    by = pairs.groupby(keys, dropna=False)
    out = by.agg(groups=("avg_price", "size"), lines=("lines", "sum"), spend=("spend", "sum"), lowest_avg_price=("avg_price", "min"),
                 highest_avg_price=("avg_price", "max"), flagged_groups=("flagged", "sum"), ppv=("ppv", "sum")).reset_index()
    out["spread_pct"] = out["highest_avg_price"] / out["lowest_avg_price"] - 1
    return out.sort_values("ppv", ascending=False).reset_index(drop=True)


def price_coverage(lines: pd.DataFrame, by: str = "vendor", unit_ratio: float = 3.0) -> dict:
    """How much of the spend the price comparison can see: spend with an item_id, spend on items bought by at
    least two ``by`` groups, and the number of probable unit-of-measure slips set aside."""
    priced = _priced_lines(lines, unit_ratio)
    total = float(lines["amount"].sum())
    clean = priced[~priced["unit_suspect"]]
    groups = clean.groupby(["item_id", "uom"])[by].transform("nunique") if len(clean) else pd.Series(dtype=float)
    comparable = float(clean.loc[groups >= 2, "amount"].sum()) if len(clean) else 0.0
    return {"total_spend": total, "itemised_spend": float(priced["amount"].sum()),
            "itemised_share": float(priced["amount"].sum() / total) if total else 0.0, "comparable_spend": comparable,
            "comparable_share": comparable / total if total else 0.0, "items": int(priced.groupby(["item_id", "uom"]).ngroups),
            "unit_suspect_lines": int(priced["unit_suspect"].sum())}
