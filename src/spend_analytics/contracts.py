"""Contract compliance: spend in categories that have a contracted vendor but went to someone else.

A contract names a vendor for a category (or one subcategory of it) between two dates. A line is

``on contract``   when it falls in a contracted category on a date a contract is in force, and its vendor
                  holds one of those contracts
``off contract``  when it falls in a contracted category on such a date, and its vendor does not
``check vendor``  as ``off contract``, except that the vendor's name is on the review list as a possible
                  spelling of a contract holder: settle the name before calling the spend off-contract
``no contract``   otherwise

Whether a line is found depends on the two earlier steps: the vendor clean-up has to recognise the contract
holder under all its spellings, and the line has to be in the right category.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .vendors import VendorMatch, normalize_name

ON, OFF, CHECK, NONE = "on contract", "off contract", "check vendor", "no contract"


def contract_status(lines: pd.DataFrame, contracts: pd.DataFrame, match: VendorMatch | None = None) -> pd.DataFrame:
    """For every line: ``contract_status`` and, where a contract is in force, the ``contracted_vendor``.

    ``lines`` needs ``vendor``, ``category``, ``po_date`` (and ``subcategory`` when contracts name one).
    ``contracts`` needs ``category`` and ``vendor_name``; ``subcategory`` (blank means the whole category),
    ``start_date`` and ``end_date`` (blank means open-ended) are optional. With ``match``, contract vendor
    names are resolved through the vendor clean-up, and vendors that its review list pairs with a contract
    holder get ``check vendor`` instead of ``off contract``; without it, names are compared by their
    clean-up key.
    """
    for c in ("vendor", "category", "po_date"):
        if c not in lines.columns:
            raise ValueError(f"lines has no '{c}' column")
    out = pd.DataFrame({"contract_status": NONE, "contracted_vendor": ""}, index=lines.index)
    if contracts is None or len(contracts) == 0:
        return out
    for c in ("category", "vendor_name"):
        if c not in contracts.columns:
            raise ValueError(f"contracts has no '{c}' column")
    if match is not None:
        line_vendor = lines["vendor"].astype(str)
        holder = contracts["vendor_name"].map(match.resolve)
        lookalikes: dict[str, set] = {}
        for a, b in match.review[["vendor_a", "vendor_b"]].itertuples(index=False):
            lookalikes.setdefault(a, set()).add(b)
            lookalikes.setdefault(b, set()).add(a)
    else:
        line_vendor = lines["vendor"].astype(str).map(normalize_name)
        holder = contracts["vendor_name"].astype(str).map(normalize_name)
        lookalikes = {}
    subcategory = lines["subcategory"].astype(str) if "subcategory" in lines.columns else pd.Series("", index=lines.index)
    covered = np.zeros(len(lines), dtype=bool)
    on = np.zeros(len(lines), dtype=bool)
    check = np.zeros(len(lines), dtype=bool)
    names: list[list[str]] = [[] for _ in range(len(lines))]
    dates = lines["po_date"]
    for i, row in enumerate(contracts.itertuples(index=False)):
        scope = np.array(lines["category"].astype(str) == row.category, dtype=bool)  # a fresh, writable array
        sub = getattr(row, "subcategory", "")
        if isinstance(sub, str) and sub != "":
            scope &= (subcategory == sub).to_numpy()
        start, end = getattr(row, "start_date", pd.NaT), getattr(row, "end_date", pd.NaT)
        if not pd.isna(start):
            scope &= (dates >= pd.Timestamp(start)).to_numpy()
        if not pd.isna(end):
            scope &= (dates <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)).to_numpy()
        covered |= scope
        on |= scope & (line_vendor == holder.iloc[i]).to_numpy()
        if lookalikes.get(holder.iloc[i]):
            check |= scope & line_vendor.isin(lookalikes[holder.iloc[i]]).to_numpy()
        for j in np.flatnonzero(scope):
            if row.vendor_name not in names[j]:
                names[j].append(row.vendor_name)
    out["contract_status"] = np.where(on, ON, np.where(check, CHECK, np.where(covered, OFF, NONE)))
    out["contracted_vendor"] = [" / ".join(n) for n in names]
    return out


def compliance_summary(lines: pd.DataFrame, by="category") -> pd.DataFrame:
    """Per ``by`` group that has contracted spend: spend under a contract in force, the part that went to the
    contract holder, the part that did not, the part waiting on a vendor-name check, and the compliance rate
    (on-contract spend over all spend under a contract in force)."""
    by = [by] if isinstance(by, str) else list(by)
    for c in by + ["contract_status", "amount"]:
        if c not in lines.columns:
            raise ValueError(f"lines has no '{c}' column")
    covered = lines[lines["contract_status"] != NONE]
    columns = ["contracted_spend", "on_contract_spend", "off_contract_spend", "check_vendor_spend", "off_contract_lines", "compliance"]
    if covered.empty:
        return pd.DataFrame(columns=by + columns)
    status, amount = covered["contract_status"], covered["amount"]
    grouped = covered.assign(_on=amount.where(status == ON, 0.0), _off=amount.where(status == OFF, 0.0),
                             _check=amount.where(status == CHECK, 0.0), _n=(status == OFF).astype(int)).groupby(by)
    out = grouped.agg(contracted_spend=("amount", "sum"), on_contract_spend=("_on", "sum"), off_contract_spend=("_off", "sum"),
                      check_vendor_spend=("_check", "sum"), off_contract_lines=("_n", "sum")).reset_index()
    out["compliance"] = out["on_contract_spend"] / out["contracted_spend"].where(out["contracted_spend"] > 0, np.nan)
    return out.sort_values("off_contract_spend", ascending=False).reset_index(drop=True)


def off_contract_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """The off-contract lines, largest first, with the vendor that was used and the vendor that holds the contract."""
    cols = [c for c in ("line_id", "po_date", "business_unit", "category", "subcategory", "vendor", "contracted_vendor", "description", "amount",
                        "category_source", "confidence") if c in lines.columns]
    return lines.loc[lines["contract_status"] == OFF, cols].sort_values("amount", ascending=False).reset_index(drop=True)


def off_contract_vendors(lines: pd.DataFrame) -> pd.DataFrame:
    """Who received the off-contract spend: per vendor and category, spend and lines, and who holds the contract."""
    off = lines[lines["contract_status"] == OFF]
    keys = [c for c in ("category", "subcategory", "vendor", "contracted_vendor") if c in off.columns]
    if off.empty:
        return pd.DataFrame(columns=keys + ["off_contract_spend", "lines"])
    out = off.groupby(keys).agg(off_contract_spend=("amount", "sum"), lines=("amount", "size")).reset_index()
    return out.sort_values("off_contract_spend", ascending=False).reset_index(drop=True)
