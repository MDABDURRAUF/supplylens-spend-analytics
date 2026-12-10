"""Purchase-order lines: the expected tables, validation, loading and saving.

Three tables describe the spend:

``lines``      one row per purchase-order or invoice line: who was paid, for what, how much, when (required)
``contracts``  one row per contracted vendor and category: who the company has agreed to buy from (optional)
``truth``      the answer key of a simulated data set: the real vendor, category and injected effects behind
               each line (optional; only the ``evaluate`` module reads it)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LINE_REQUIRED = ["line_id", "po_date", "vendor_name", "description", "quantity", "unit_price"]
LINE_TEXT_OPTIONAL = ["business_unit", "site", "item_id", "uom", "category", "subcategory", "payment_terms"]
LINE_COLUMNS = LINE_REQUIRED + ["amount"] + LINE_TEXT_OPTIONAL
CONTRACT_REQUIRED = ["category", "vendor_name"]
CONTRACT_COLUMNS = ["contract_id", "category", "subcategory", "vendor_name", "start_date", "end_date"]
TRUTH_COLUMNS = ["line_id", "true_vendor_id", "true_vendor", "true_category", "true_subcategory", "true_off_contract",
                 "true_premium_amount", "uom_error", "vague_description"]
UNASSIGNED = "Unassigned"
FILES = {"lines": "po_lines.csv", "contracts": "contracts.csv", "truth": "truth.csv"}


class SchemaError(ValueError):
    """Raised when the tables do not match the expected layout."""


@dataclass
class SpendData:
    """The validated tables. Build one with ``validate_data`` or ``load_data``."""

    lines: pd.DataFrame
    contracts: pd.DataFrame
    truth: pd.DataFrame | None = None
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def months(self) -> pd.DatetimeIndex:
        """Every month with at least one line, in order (each is the first day of the month)."""
        return pd.DatetimeIndex(np.sort(self.lines["month"].unique()))

    @property
    def total_spend(self) -> float:
        """Total spend over all lines."""
        return float(self.lines["amount"].sum())

    @property
    def has_labels(self) -> bool:
        """True when at least some lines carry a category label to learn from."""
        return bool((self.lines["category"] != "").any())

    def key(self) -> tuple:
        """A cheap fingerprint of the data, for caching."""
        ln = self.lines
        return (len(ln), str(ln["po_date"].min()), str(ln["po_date"].max()), round(float(ln["amount"].sum()), 2),
                int(ln["vendor_name"].nunique()), int((ln["category"] != "").sum()), len(self.contracts), self.truth is not None)


def _to_date(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():  # unreadable dates are reported by the caller, with a row count
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(s, errors="coerce")


def _text(s: pd.Series) -> pd.Series:
    """Trimmed text with blanks for missing values (and no 'nan' strings)."""
    out = s.astype("object").where(s.notna(), "").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["nan", "none", "<na>", "nat"]), "")


def validate_data(lines: pd.DataFrame, contracts: pd.DataFrame | None = None, truth: pd.DataFrame | None = None) -> SpendData:
    """Check the tables and return cleaned copies.

    Problems raise a ``SchemaError`` saying how many rows are affected; nothing is dropped silently.
    ``contracts`` may be omitted (then no spend counts as off-contract) and so may ``truth``.

    Adds to ``lines``: ``amount`` when absent (quantity times unit price) and ``month`` (first day of the
    month of ``po_date``). Optional text columns that are absent are added as blanks, except ``business_unit``
    and ``site``, which become ``Unassigned``.
    """
    missing = [c for c in LINE_REQUIRED if c not in lines.columns]
    if missing:
        raise SchemaError(f"Missing required column(s) in lines: {', '.join(missing)}")
    if len(lines) == 0:
        raise SchemaError("The lines table is empty")
    problems = []

    ln = lines.copy()
    for c in ["line_id", "vendor_name", "description"]:
        ln[c] = _text(ln[c])
    for c in LINE_TEXT_OPTIONAL:
        ln[c] = _text(ln[c]) if c in ln.columns else ""
    for c in ("business_unit", "site"):
        ln[c] = ln[c].where(ln[c] != "", UNASSIGNED)
    ln["po_date"] = _to_date(ln["po_date"])
    ln["quantity"] = pd.to_numeric(ln["quantity"], errors="coerce")
    ln["unit_price"] = pd.to_numeric(ln["unit_price"], errors="coerce")
    computed = ln["quantity"] * ln["unit_price"]
    ln["amount"] = pd.to_numeric(ln["amount"], errors="coerce").fillna(computed) if "amount" in ln.columns else computed

    blank_or_dup = (ln["line_id"] == "") | ln["line_id"].duplicated()
    if blank_or_dup.any():
        problems.append(f"{int(blank_or_dup.sum())} blank or duplicate line_id value(s)")
    if ln["po_date"].isna().any():
        problems.append(f"{int(ln['po_date'].isna().sum())} line(s) with an unreadable po_date")
    if (ln["vendor_name"] == "").any():
        problems.append(f"{int((ln['vendor_name'] == '').sum())} line(s) with no vendor_name")
    bad_qty = ln["quantity"].isna() | (ln["quantity"] <= 0)
    if bad_qty.any():
        problems.append(f"{int(bad_qty.sum())} line(s) where quantity is not a number above zero (credit notes are not supported)")
    bad_price = ln["unit_price"].isna() | (ln["unit_price"] < 0)
    if bad_price.any():
        problems.append(f"{int(bad_price.sum())} line(s) where unit_price is not a number, zero or greater")
    bad_amount = ln["amount"].isna() | (ln["amount"] < 0)
    if bad_amount.any() and not (bad_qty.any() or bad_price.any()):
        problems.append(f"{int(bad_amount.sum())} line(s) where amount is not a number, zero or greater")
    orphan = (ln["subcategory"] != "") & (ln["category"] == "")
    if orphan.any():
        problems.append(f"{int(orphan.sum())} line(s) with a subcategory but no category")

    # ---------------------------------------------------------------- contracts
    if contracts is None or len(contracts) == 0:
        con = pd.DataFrame({c: pd.Series(dtype="object") for c in CONTRACT_COLUMNS})
        con["start_date"] = pd.to_datetime(con["start_date"])
        con["end_date"] = pd.to_datetime(con["end_date"])
    else:
        missing = [c for c in CONTRACT_REQUIRED if c not in contracts.columns]
        if missing:
            raise SchemaError(f"Missing required column(s) in contracts: {', '.join(missing)}")
        con = contracts.copy()
        for c in ("category", "vendor_name"):
            con[c] = _text(con[c])
        con["subcategory"] = _text(con["subcategory"]) if "subcategory" in con.columns else ""
        con["contract_id"] = _text(con["contract_id"]) if "contract_id" in con.columns else [f"C-{i + 1:03d}" for i in range(len(con))]
        for c in ("start_date", "end_date"):
            raw = con[c] if c in con.columns else pd.Series([None] * len(con), index=con.index)
            parsed = _to_date(raw)
            unreadable = parsed.isna() & (_text(raw.astype("object")) != "")
            if unreadable.any():
                problems.append(f"{int(unreadable.sum())} contract(s) with an unreadable {c}")
            con[c] = parsed
        if ((con["category"] == "") | (con["vendor_name"] == "")).any():
            problems.append(f"{int(((con['category'] == '') | (con['vendor_name'] == '')).sum())} contract(s) with no category or no vendor_name")
        if (con["end_date"] < con["start_date"]).any():
            problems.append(f"{int((con['end_date'] < con['start_date']).sum())} contract(s) that end before they start")
        con = con[CONTRACT_COLUMNS].reset_index(drop=True)

    # -------------------------------------------------------------------- truth
    tr = None
    if truth is not None and len(truth):
        missing = [c for c in TRUTH_COLUMNS if c not in truth.columns]
        if missing:
            raise SchemaError(f"Missing required column(s) in truth: {', '.join(missing)}")
        tr = truth[TRUTH_COLUMNS].copy()
        for c in ("line_id", "true_vendor_id", "true_vendor", "true_category", "true_subcategory"):
            tr[c] = _text(tr[c])
        for c in ("true_off_contract", "uom_error", "vague_description"):
            tr[c] = pd.to_numeric(tr[c], errors="coerce").fillna(0).astype(int)
        tr["true_premium_amount"] = pd.to_numeric(tr["true_premium_amount"], errors="coerce").fillna(0.0)
        if set(tr["line_id"]) != set(ln["line_id"]) or tr["line_id"].duplicated().any():
            problems.append("truth must have exactly one row for every line_id in lines")

    if problems:
        raise SchemaError("; ".join(problems))
    ln["month"] = ln["po_date"].dt.to_period("M").dt.to_timestamp()
    extra = [c for c in ln.columns if c not in LINE_COLUMNS + ["month"]]
    ln = ln[LINE_COLUMNS + ["month"] + extra].sort_values(["po_date", "line_id"], kind="stable").reset_index(drop=True)
    if tr is not None:
        tr = tr.set_index("line_id").loc[ln["line_id"]].reset_index()
    return SpendData(ln, con, tr)


def load_data(path) -> SpendData:
    """Read a folder holding ``po_lines.csv`` (and optionally ``contracts.csv`` and ``truth.csv``), or one CSV file of lines."""
    path = Path(path)
    if path.is_file():
        return validate_data(pd.read_csv(path, dtype=str, keep_default_na=False))
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is neither a folder nor a CSV file")
    if not (path / FILES["lines"]).exists():
        raise FileNotFoundError(f"{path} has no {FILES['lines']}")
    tables = {name: pd.read_csv(path / file, dtype=str, keep_default_na=False) if (path / file).exists() else None
              for name, file in FILES.items()}
    return validate_data(tables["lines"], tables["contracts"], tables["truth"])


def save_data(data: SpendData, folder) -> Path:
    """Write the tables as CSV files to ``folder`` and return it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data.lines.drop(columns="month").to_csv(folder / FILES["lines"], index=False, date_format="%Y-%m-%d")
    data.contracts.to_csv(folder / FILES["contracts"], index=False, date_format="%Y-%m-%d")
    if data.truth is not None:
        data.truth.to_csv(folder / FILES["truth"], index=False)
    return folder


def extract(data: SpendData, lines: int, seed: int = 0) -> SpendData:
    """A random extract of ``lines`` lines (with the matching truth rows), for a small example file."""
    if lines >= len(data.lines):
        return data
    keep = np.sort(np.random.default_rng(seed).choice(len(data.lines), size=lines, replace=False))
    ln = data.lines.iloc[keep].reset_index(drop=True)
    tr = None if data.truth is None else data.truth.iloc[keep].reset_index(drop=True)
    return SpendData(ln, data.contracts.copy(), tr)
