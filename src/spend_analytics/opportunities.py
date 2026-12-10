"""Opportunities: what the findings could be worth, under stated assumptions.

Every figure here is an **estimate of an opportunity**, not realized savings. Each row says what spend it
applies to and which assumption turns that spend into a number. Change the assumptions and the numbers move
in proportion. The levers overlap (an off-contract line can also be overpriced), so the rows must not be
added up into one total.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .contracts import NONE, OFF
from .cube import fragmentation
from .price import price_variance
from .terms import with_terms

ESTIMATE_NOTE = ("These are estimates of opportunity under the stated assumptions, not realized savings. The levers overlap, so they "
                 "should not be added together, and capturing any of them takes sourcing work that is not costed here.")
LEVERS = ["Price variance", "Off-contract spend", "Vendor consolidation", "Payment terms"]


@dataclass
class Assumptions:
    """The assumptions behind the opportunity estimates. All are judgement calls; set your own.

    ``price_capture``         share of the measured price gap (PPV against the benchmark) assumed closable
    ``price_benchmark``       ``best`` (best vendor's average price) or ``median``
    ``price_period``          ``quarter``, ``month`` or ``all``: the window within which prices are compared
    ``price_flag_pct``        only gaps at least this large count (smaller ones are mostly noise)
    ``contract_saving``       price advantage assumed when off-contract spend moves to the contract holder
    ``consolidation_saving``  price reduction assumed on spend moved from minor vendors to a category's main ones
    ``keep_vendors``          how many vendors per subcategory count as the main ones
    ``target_terms_days``     payment terms the company aims for
    ``cost_of_capital``       annual rate used to value paying later
    """

    price_capture: float = 0.5
    price_benchmark: str = "best"
    price_period: str = "quarter"
    price_flag_pct: float = 0.05
    contract_saving: float = 0.05
    consolidation_saving: float = 0.03
    keep_vendors: int = 3
    target_terms_days: float = 45
    cost_of_capital: float = 0.08

    def check(self) -> "Assumptions":
        """Raise a ``ValueError`` when an assumption is out of range; otherwise return the assumptions."""
        for name in ("price_capture", "contract_saving", "consolidation_saving", "cost_of_capital"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.keep_vendors < 1 or self.target_terms_days < 0:
            raise ValueError("keep_vendors must be at least 1 and target_terms_days zero or more")
        return self


def opportunities(lines: pd.DataFrame, assumptions: Assumptions | None = None) -> pd.DataFrame:
    """Estimated opportunity by lever and category.

    ``lines`` is the enriched table from ``analyze`` (it needs ``vendor``, ``category``, ``subcategory``,
    ``amount``; ``item_id``, ``contract_status`` and ``payment_terms`` switch on the levers that use them).

    * **Price variance**: estimated PPV of the flagged item-vendor pairs against the benchmark, times ``price_capture``.
    * **Off-contract spend**: spend that went past a contract in force, times ``contract_saving``.
    * **Vendor consolidation**: in subcategories with no contract in force and more than ``keep_vendors``
      vendors, the spend outside the largest ``keep_vendors``, times ``consolidation_saving``.
    * **Payment terms**: spend on terms shorter than the target, valued at the cost of capital for the days
      gained. A financing benefit, not a price reduction.

    Columns: ``lever``, ``category``, ``addressable_spend``, ``estimated_opportunity``, ``assumption``.
    """
    a = (assumptions or Assumptions()).check()
    rows = []

    if "item_id" in lines.columns and (lines["item_id"].astype(str) != "").any():
        pairs = price_variance(lines, by="vendor", benchmark=a.price_benchmark, period=a.price_period, flag_pct=a.price_flag_pct)
        above = pairs[pairs["flagged"]] if len(pairs) else pairs
        if len(above):
            reference = "the best vendor's average price" if a.price_benchmark == "best" else "the median price"
            when = {"quarter": " in the same quarter", "month": " in the same month", "all": ""}[a.price_period]
            for category, g in above.groupby("category"):
                rows.append({"lever": LEVERS[0], "category": category, "addressable_spend": float(g["spend"].sum()),
                             "estimated_opportunity": float(g["ppv"].sum() * a.price_capture),
                             "assumption": f"Item-vendor pairs at least {a.price_flag_pct:.0%} above {reference}{when} would have cost "
                                           f"${g['ppv'].sum():,.0f} less at that price; {a.price_capture:.0%} of the gap is assumed closable."})

    if "contract_status" in lines.columns:
        off = lines[lines["contract_status"] == OFF]
        for category, g in off.groupby("category"):
            rows.append({"lever": LEVERS[1], "category": category, "addressable_spend": float(g["amount"].sum()),
                         "estimated_opportunity": float(g["amount"].sum() * a.contract_saving),
                         "assumption": f"Spend that went past a contract in force; the contract price is assumed {a.contract_saving:.0%} lower."})

    free = lines[lines["contract_status"] == NONE] if "contract_status" in lines.columns else lines
    if len(free):
        frag = fragmentation(free, keep=a.keep_vendors)
        frag = frag[frag["candidate"]]
        for category, g in frag.groupby("category"):
            rows.append({"lever": LEVERS[2], "category": category, "addressable_spend": float(g["spend_outside_top"].sum()),
                         "estimated_opportunity": float(g["spend_outside_top"].sum() * a.consolidation_saving),
                         "assumption": f"Spend outside the {a.keep_vendors} largest vendors of {len(g)} fragmented subcategories with no contract; "
                                       f"moving it to them is assumed to cut its price by {a.consolidation_saving:.0%}."})

    if "payment_terms" in lines.columns and (lines["payment_terms"].astype(str) != "").any():
        t = with_terms(lines)
        short = t[t["terms_days"].notna() & (t["terms_days"] < a.target_terms_days)]
        if len(short):
            value = short["amount"] * (a.target_terms_days - short["terms_days"]) / 365 * a.cost_of_capital
            for category, g in short.assign(_value=value).groupby("category"):
                rows.append({"lever": LEVERS[3], "category": category, "addressable_spend": float(g["amount"].sum()),
                             "estimated_opportunity": float(g["_value"].sum()),
                             "assumption": f"Spend paid sooner than net {a.target_terms_days:g}; paying at net {a.target_terms_days:g} is valued "
                                           f"at {a.cost_of_capital:.0%} a year for the days gained. A financing benefit, not a price cut."})
    out = pd.DataFrame(rows, columns=["lever", "category", "addressable_spend", "estimated_opportunity", "assumption"])
    out["lever"] = pd.Categorical(out["lever"], categories=LEVERS, ordered=True)
    out = out.sort_values(["lever", "estimated_opportunity"], ascending=[True, False]).reset_index(drop=True)
    out["lever"] = out["lever"].astype(str)
    return out


def opportunity_totals(table: pd.DataFrame, months: int | None = None) -> pd.DataFrame:
    """One row per lever: addressable spend and estimated opportunity over the period analysed and, given the
    number of ``months`` the data covers, scaled to a year. The levers overlap; there is deliberately no grand total."""
    out = table.groupby("lever", sort=False).agg(addressable_spend=("addressable_spend", "sum"),
                                                 estimated_opportunity=("estimated_opportunity", "sum")).reset_index()
    if months:
        out["estimated_opportunity_per_year"] = out["estimated_opportunity"] * 12 / months
    return out
