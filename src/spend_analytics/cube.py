"""The spend cube and what is read off it: Pareto and tail spend, concentration, and fragmented categories.

Every function takes a table of lines with an ``amount`` column and the dimensions it groups by (for example
``category``, ``subcategory``, ``vendor``, ``business_unit``, ``month``). ``analyze`` produces such a table,
with ``vendor`` holding the cleaned-up vendor rather than the name as typed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DIMENSIONS = ["category", "subcategory", "vendor", "business_unit", "site", "month"]


def _need(lines: pd.DataFrame, columns) -> None:
    missing = [c for c in columns if c not in lines.columns]
    if missing:
        raise ValueError(f"lines has no column(s): {', '.join(missing)}")


def spend_cube(lines: pd.DataFrame, dims=("category", "vendor", "business_unit", "month")) -> pd.DataFrame:
    """Spend and number of lines for every combination of ``dims`` that occurs, with each cell's share of the total.

    The cells always add up to total spend: no line is left out.
    """
    dims = [dims] if isinstance(dims, str) else list(dims)
    _need(lines, dims + ["amount"])
    cube = lines.groupby(dims, sort=True, dropna=False).agg(spend=("amount", "sum"), lines=("amount", "size")).reset_index()
    total = float(lines["amount"].sum())
    cube["share"] = cube["spend"] / total if total else 0.0
    return cube


def pivot(lines: pd.DataFrame, rows: str = "category", columns: str = "business_unit") -> pd.DataFrame:
    """A two-way slice of the cube: spend by ``rows`` and ``columns``, with a ``Total`` row and column, largest rows first."""
    _need(lines, [rows, columns, "amount"])
    table = lines.pivot_table(index=rows, columns=columns, values="amount", aggfunc="sum", fill_value=0.0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    table["Total"] = table.sum(axis=1)
    table.loc["Total"] = table.sum(axis=0)
    table.columns.name = None
    return table


def pareto(lines: pd.DataFrame, by: str = "vendor", share: float = 0.8, second: float = 0.95) -> pd.DataFrame:
    """Entities ranked by spend, with cumulative share and an A/B/C class.

    Class A is the smallest set of top entities whose spend reaches ``share`` of the total (the entity that
    crosses the line is included), B takes it to ``second``, and C is the rest.
    """
    _need(lines, [by, "amount"])
    if not 0 < share <= 1:
        raise ValueError("share must be between 0 and 1")
    table = lines.groupby(by).agg(spend=("amount", "sum"), lines=("amount", "size")).reset_index()
    table = table.sort_values(["spend", by], ascending=[False, True], kind="stable").reset_index(drop=True)
    total = float(table["spend"].sum())
    table["share"] = table["spend"] / total if total else 0.0
    table["cumulative_share"] = table["share"].cumsum()
    before = table["cumulative_share"] - table["share"]
    table["rank"] = np.arange(1, len(table) + 1)
    table["class"] = np.where(before < share - 1e-12, "A", np.where(before < second - 1e-12, "B", "C"))
    return table


def vendors_for_share(lines: pd.DataFrame, share: float = 0.8, by: str = "vendor") -> int:
    """How many of the largest vendors it takes to reach ``share`` of spend."""
    return int((pareto(lines, by, share)["class"] == "A").sum())


def tail_spend(lines: pd.DataFrame, share: float = 0.8, by: str = "vendor") -> dict:
    """The tail: everything outside the vendors that make up ``share`` of spend.

    Returns the number of head and tail vendors, the tail's spend, share of spend, lines and share of lines,
    and the average value of a tail line against a head line.
    """
    table = pareto(lines, by, share)
    tail = table[table["class"] != "A"]
    head = table[table["class"] == "A"]
    total, total_lines = float(table["spend"].sum()), int(table["lines"].sum())
    return {"vendors": int(len(table)), "head_vendors": int(len(head)), "tail_vendors": int(len(tail)),
            "tail_spend": float(tail["spend"].sum()), "tail_share": float(tail["spend"].sum() / total) if total else 0.0,
            "tail_lines": int(tail["lines"].sum()), "tail_line_share": float(tail["lines"].sum() / total_lines) if total_lines else 0.0,
            "tail_average_line": float(tail["spend"].sum() / tail["lines"].sum()) if tail["lines"].sum() else 0.0,
            "head_average_line": float(head["spend"].sum() / head["lines"].sum()) if head["lines"].sum() else 0.0}


def tail_by(lines: pd.DataFrame, dim: str = "category", share: float = 0.8, by: str = "vendor") -> pd.DataFrame:
    """Where the tail sits: per ``dim``, the number of tail vendors, their spend and its share of that group's spend."""
    _need(lines, [dim, by, "amount"])
    classes = pareto(lines, by, share).set_index(by)["class"]
    is_tail = lines[by].map(classes) != "A"
    grouped = lines.assign(_tail=is_tail).groupby(dim)
    out = pd.DataFrame({"spend": grouped["amount"].sum(),
                        "tail_spend": lines[is_tail].groupby(dim)["amount"].sum(),
                        "tail_vendors": lines[is_tail].groupby(dim)[by].nunique(),
                        "tail_lines": lines[is_tail].groupby(dim)["amount"].size()}).fillna(0.0).reset_index()
    out[["tail_vendors", "tail_lines"]] = out[["tail_vendors", "tail_lines"]].astype(int)
    out["tail_share"] = np.where(out["spend"] > 0, out["tail_spend"] / out["spend"].where(out["spend"] > 0, 1.0), 0.0)
    return out.sort_values("tail_spend", ascending=False).reset_index(drop=True)


def hhi(values) -> float:
    """Herfindahl-Hirschman index of a set of amounts, 0 to 10,000 (10,000 means everything is in one place)."""
    v = np.asarray(values, dtype=float)
    total = v.sum()
    return float(((v / total) ** 2).sum() * 10000) if total > 0 else 0.0


def concentration(lines: pd.DataFrame, within: str = "category", by: str = "vendor") -> pd.DataFrame:
    """For each ``within`` group: spend, number of vendors, the largest vendor and its share, the top three's share, and the HHI."""
    _need(lines, [within, by, "amount"])
    rows = []
    for name, group in lines.groupby(within):
        spend = group.groupby(by)["amount"].sum().sort_values(ascending=False)
        total = float(spend.sum())
        rows.append({within: name, "spend": total, "vendors": int(len(spend)), "top_vendor": spend.index[0],
                     "top_share": float(spend.iloc[0] / total) if total else 0.0,
                     "top3_share": float(spend.iloc[:3].sum() / total) if total else 0.0, "hhi": hhi(spend.to_numpy())})
    return pd.DataFrame(rows).sort_values("spend", ascending=False).reset_index(drop=True)


def fragmentation(lines: pd.DataFrame, level=("category", "subcategory"), keep: int = 3, min_outside_share: float = 0.10,
                  by: str = "vendor") -> pd.DataFrame:
    """Categories bought from more vendors than they need: candidates for consolidation.

    For each group: spend, number of vendors, the largest vendor and its share, how many vendors make up 80%,
    the HHI, and the spend that sits outside the ``keep`` largest vendors. A group is a ``candidate`` when it
    has more than ``keep`` vendors and at least ``min_outside_share`` of its spend is outside them.
    """
    level = [level] if isinstance(level, str) else list(level)
    _need(lines, level + [by, "amount"])
    rows = []
    for name, group in lines.groupby(level):
        spend = group.groupby(by)["amount"].sum().sort_values(ascending=False)
        total = float(spend.sum())
        outside = float(spend.iloc[keep:].sum())
        cumulative = (spend.cumsum() - spend) / total if total else spend * 0
        row = dict(zip(level, name if isinstance(name, tuple) else (name,)))
        row.update({"spend": total, "vendors": int(len(spend)), "top_vendor": spend.index[0],
                    "top_share": float(spend.iloc[0] / total) if total else 0.0, "vendors_for_80": int((cumulative < 0.8 - 1e-12).sum()),
                    "hhi": hhi(spend.to_numpy()), "spend_outside_top": outside, "share_outside_top": outside / total if total else 0.0,
                    "vendors_outside_top": int(max(0, len(spend) - keep))})
        row["candidate"] = bool(len(spend) > keep and row["share_outside_top"] >= min_outside_share)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("spend_outside_top", ascending=False).reset_index(drop=True)
