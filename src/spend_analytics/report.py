"""The printable output: a spend analysis report as a single HTML file."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

from . import evaluate
from .analysis import SpendAnalysis
from .classify import MODEL_NAME
from .contracts import compliance_summary, off_contract_vendors
from .cube import concentration, fragmentation, pareto, spend_cube, tail_spend
from .opportunities import ESTIMATE_NOTE, Assumptions, opportunities, opportunity_totals
from .price import price_coverage, price_variance
from .terms import payment_terms_summary, terms_inconsistencies, weighted_terms_days
from .vendors import clean_up_summary


def money(x) -> str:
    """A dollar amount without cents, or ``n/a``."""
    return "n/a" if x is None or pd.isna(x) else f"{'-' if x < 0 else ''}${abs(x):,.0f}"


def pct(x, digits: int = 0) -> str:
    """A share as a percentage, or ``n/a``."""
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}%}"


def _num(x, digits: int = 0) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.{digits}f}"


def _price(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"${x:,.2f}"


_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f6f7f9;color:#1c2430}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}
h1{margin:0 0 4px;font-size:26px} h2{margin:34px 0 8px;font-size:19px} p,li{line-height:1.5}
p.note{color:#56627a;font-size:14px;margin:0 0 12px}
.lead{font-size:16px;background:#fff;border:1px solid #dfe3ea;border-left:5px solid #3a6ea5;border-radius:8px;padding:14px 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.kpi{background:#fff;border:1px solid #dfe3ea;border-radius:8px;padding:14px}
.kpi b{display:block;font-size:21px} .kpi span{font-size:13px;color:#56627a}
.scroll{overflow-x:auto;background:#fff;border:1px solid #dfe3ea;border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #edf0f4;vertical-align:top}
th{background:#eef1f6;font-weight:600;white-space:nowrap} td.num{text-align:right;white-space:nowrap}
.caveat{background:#fff8e6;border:1px solid #f0d58a;border-radius:8px;padding:12px 14px;font-size:14px}
.chart{background:#fff;border:1px solid #dfe3ea;border-radius:8px;padding:10px}
@media print{body{background:#fff}}
"""


def _table(df: pd.DataFrame, formats: dict | None = None, empty: str = "Nothing to show.") -> str:
    if df is None or df.empty:
        return f'<p class="note">{escape(empty)}</p>'
    formats = formats or {}
    head = "".join(f"<th>{escape(str(c).replace('_', ' '))}</th>" for c in df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(df.columns, row):
            if c in formats:
                cells.append(f'<td class="num">{escape(formats[c](v))}</td>')
            else:
                cells.append(f"<td>{escape(str(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _kpis(items) -> str:
    return '<div class="kpis">' + "".join(f'<div class="kpi"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for k, v in items) + "</div>"


def _page(title: str, subtitle: str, body: str) -> str:
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{_CSS}</style></head><body><main><h1>{escape(title)}</h1>"
            f'<p class="note">{escape(subtitle)}</p>{body}</main></body></html>')


def _bar_chart(labels, values, width: int = 980, row: int = 26) -> str:
    """A small inline SVG chart of horizontal bars, largest first."""
    labels, values = [str(v) for v in labels], [float(v) for v in values]
    if not values or max(values) <= 0:
        return ""
    left, right, top = 190, 110, 6
    height = top * 2 + row * len(values)
    scale = (width - left - right) / max(values)
    parts = []
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * row
        parts.append(f'<text x="{left - 8}" y="{y + row * 0.62:.1f}" font-size="12" text-anchor="end" fill="#1c2430">{escape(label[:28])}</text>'
                     f'<rect x="{left}" y="{y + 4}" width="{max(1.0, value * scale):.1f}" height="{row - 9}" rx="3" fill="#3a6ea5"/>'
                     f'<text x="{left + value * scale + 6:.1f}" y="{y + row * 0.62:.1f}" font-size="12" fill="#56627a">{money(value)}</text>')
    return f'<div class="chart"><svg viewBox="0 0 {width} {height}" width="100%" role="img">{"".join(parts)}</svg></div>'


def _pareto_chart(cumulative, share: float = 0.8, width: int = 980, height: int = 200) -> str:
    """Cumulative share of spend against vendors ranked by spend, as an inline SVG line."""
    values = [float(v) for v in cumulative]
    if len(values) < 2:
        return ""
    left, right, top, bottom = 40, 12, 10, 24
    x = lambda i: left + (width - left - right) * i / (len(values) - 1)  # noqa: E731
    y = lambda v: top + (height - top - bottom) * (1 - v)  # noqa: E731
    grid = "".join(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#edf0f4"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#56627a">{v:.0%}</text>' for v in (0, 0.25, 0.5, 0.75, 1))
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    cut = next((i for i, v in enumerate(values) if v >= share - 1e-12), len(values) - 1)
    marker = (f'<line x1="{x(cut):.1f}" x2="{x(cut):.1f}" y1="{top}" y2="{height - bottom}" stroke="#d1495b" stroke-dasharray="4 3"/>'
              f'<text x="{x(cut) + 6:.1f}" y="{y(share) + 16:.1f}" font-size="12" fill="#d1495b">{cut + 1} vendors reach {share:.0%}</text>')
    label = f'<text x="{width - right}" y="{height - 6}" font-size="11" text-anchor="end" fill="#56627a">vendors, largest first ({len(values)} in all)</text>'
    return (f'<div class="chart"><svg viewBox="0 0 {width} {height}" width="100%" role="img">{grid}{marker}'
            f'<polyline points="{points}" fill="none" stroke="#3a6ea5" stroke-width="2.5"/>{label}</svg></div>')


def build_report(analysis: SpendAnalysis, assumptions: Assumptions | None = None, note: str = "", top: int = 12) -> str:
    """The spend analysis report as one self-contained HTML page (no scripts, no external files).

    Sections: where the money goes, vendors and tail spend, the vendor names to review, classification and the
    review queue, price variance, off-contract spend, fragmented categories, payment terms, and estimated
    opportunities with the assumption behind each. When the data carries an answer key (simulated data), a
    last section reports how accurate each step was against it.
    """
    lines, data = analysis.lines, analysis.data
    assumptions = (assumptions or Assumptions()).check()
    months = int(lines["month"].nunique())
    total = float(lines["amount"].sum())
    cleanup = clean_up_summary(analysis.vendors)
    tail = tail_spend(lines)
    summary = analysis.classification_summary()
    compliance = compliance_summary(lines, ["category", "subcategory"])
    off_spend = float(compliance["off_contract_spend"].sum()) if len(compliance) else 0.0
    check_spend = float(compliance["check_vendor_spend"].sum()) if len(compliance) else 0.0
    contracted = float(compliance["contracted_spend"].sum()) if len(compliance) else 0.0
    opps = opportunities(lines, assumptions)

    body = [f'<p class="lead">{escape(analysis.headline())} The {tail["head_vendors"]} largest vendors take 80% of spend; the other '
            f'{tail["tail_vendors"]} share {pct(tail["tail_share"])} of it over {pct(tail["tail_line_share"])} of the lines.</p>']
    for extra in analysis.notes:
        body.append(f'<p class="caveat">{escape(extra)}</p>')
    body.append(_kpis([("Total spend", money(total)), ("Lines", f"{len(lines):,}"), ("Vendors after clean-up", f"{cleanup['vendors']:,}"),
                       ("Vendors for 80% of spend", str(tail["head_vendors"])), ("Tail spend", money(tail["tail_spend"])),
                       ("Off-contract spend", money(off_spend)), ("Lines to review", f"{summary['review_lines']:,}")]))

    # ---------------------------------------------------------- where it goes
    by_category = concentration(lines, "category")
    by_category["share"] = by_category["spend"] / total if total else 0.0
    body.append("<h2>Where the money goes</h2>" + _bar_chart(by_category["category"], by_category["spend"]))
    body.append(_table(by_category[["category", "spend", "share", "vendors", "top_vendor", "top_share", "hhi"]],
                       {"spend": money, "share": lambda v: pct(v, 1), "vendors": _num, "top_share": pct, "hhi": _num}))
    by_unit = spend_cube(lines, ["business_unit"]).sort_values("spend", ascending=False)
    body.append('<p class="note">By business unit: ' + escape("; ".join(f"{r.business_unit} {money(r.spend)} ({pct(r.share)})" for r in by_unit.itertuples()))
                + ". HHI is the Herfindahl-Hirschman index of vendor shares within the category, 0 to 10,000.</p>")

    # ----------------------------------------------------------------- vendors
    ranked = pareto(lines)
    body.append("<h2>Vendors and tail spend</h2>" + _pareto_chart(ranked["cumulative_share"]))
    body.append(f'<p>{cleanup["spellings"]:,} vendor names as typed were grouped into {cleanup["vendors"]:,} vendors: {cleanup["by_clean_up_key"]:,} '
                f'spellings matched another after clean-up and {cleanup["by_rule"]:,} by a narrow rule (a one-letter slip, an abbreviation, a '
                f'cut-off name). {tail["tail_vendors"]} tail vendors account for {money(tail["tail_spend"])}, at an average of '
                f'{money(tail["tail_average_line"])} a line against {money(tail["head_average_line"])} for the others.</p>')
    body.append(_table(ranked.head(top)[["rank", "vendor", "spend", "share", "cumulative_share", "lines"]],
                       {"rank": _num, "spend": money, "share": lambda v: pct(v, 1), "cumulative_share": lambda v: pct(v, 1), "lines": _num}))
    review = analysis.vendors.review
    body.append(f"<h2>Vendor names to review ({len(review)} pairs)</h2><p>These pairs look alike but were not merged. Each is either one vendor "
                "keyed two ways or two vendors with similar names; a person has to say which.</p>")
    body.append(_table(review.head(top)[["name_a", "name_b", "similarity", "reason", "combined_spend"]],
                       {"similarity": lambda v: _num(v, 2), "combined_spend": money}, "No doubtful pairs."))

    # ---------------------------------------------------------- classification
    body.append("<h2>Classification and review queue</h2>")
    if summary["model_lines"]:
        body.append(f'<p>{summary["labelled_lines"]:,} lines came with a category. The classifier placed the other {summary["model_lines"]:,}: '
                    f'{summary["auto_accepted_lines"]:,} were accepted at a confidence of at least {summary["threshold"]:.2f} and '
                    f'{summary["review_lines"]:,} ({pct(summary["review_share_of_model_lines"], 1)}) are queued for review, worth '
                    f'{money(summary["review_spend"])}.</p>')
    else:
        body.append(f'<p>{summary["labelled_lines"]:,} lines came with a category; {summary["review_lines"]:,} lines are queued for review.</p>')
    classifier = analysis.classifier
    if classifier is not None and classifier.validation_ is not None:
        split = classifier.split_
        body.append(f'<p>Checked on the {split["validation_lines"]:,} most recent labelled lines (from {split["validation_from"]:%B %Y}), which '
                    "the model was not shown while it was being tested. The labels themselves may contain mistakes.</p>")
        body.append(_table(classifier.validation_[["method", "accuracy", "macro_f1", "category_accuracy"]],
                           {"accuracy": lambda v: pct(v, 1), "macro_f1": lambda v: _num(v, 3), "category_accuracy": lambda v: pct(v, 1)}))
    queue = analysis.review_queue(top)
    body.append(_table(queue[["line_id", "vendor", "description", "amount", "suggested_category", "suggested_subcategory", "confidence"]],
                       {"amount": money, "confidence": lambda v: _num(v, 2)}, "Nothing is waiting for review."))

    # ------------------------------------------------------------------ price
    body.append("<h2>Price variance</h2>")
    if (lines["item_id"] != "").any():
        coverage = price_coverage(lines)
        pairs = price_variance(lines, benchmark=assumptions.price_benchmark, period=assumptions.price_period, flag_pct=assumptions.price_flag_pct)
        flagged = pairs[pairs["flagged"]]
        body.append(f'<p>{pct(coverage["itemised_share"])} of spend carries an item number and can be compared. {len(flagged)} item-vendor pairs '
                    f'paid at least {pct(assumptions.price_flag_pct)} more than the benchmark; at the benchmark price their volumes would have cost '
                    f'an estimated {money(flagged["ppv"].sum())} less. {coverage["unit_suspect_lines"]} lines look like unit-of-measure slips '
                    "and were set aside.</p>")
        body.append(_table(flagged.head(top)[["item_id", "description", "vendor", "lines", "spend", "avg_price", "benchmark_price", "variance_pct", "ppv"]]
                           .rename(columns={"ppv": "estimated_ppv"}),
                           {"lines": _num, "spend": money, "avg_price": _price, "benchmark_price": _price, "variance_pct": lambda v: pct(v, 1),
                            "estimated_ppv": money}, "No pair is far enough above its benchmark to flag."))
    else:
        body.append('<p class="note">No line carries an item_id, so prices cannot be compared.</p>')

    # --------------------------------------------------------------- contracts
    body.append("<h2>Off-contract spend</h2>")
    if len(compliance):
        body.append(f'<p>{money(contracted)} was spent in categories while a contract was in force. {money(off_spend)} of it '
                    f'({pct(off_spend / contracted if contracted else 0)}) went to vendors that do not hold the contract.'
                    + (f' A further {money(check_spend)} went to vendors whose names may be spellings of a contract holder; settle those names first.'
                       if check_spend else "") + "</p>")
        body.append(_table(compliance.head(top), {"contracted_spend": money, "on_contract_spend": money, "off_contract_spend": money,
                                                  "check_vendor_spend": money, "off_contract_lines": _num, "compliance": pct}))
        body.append(_table(off_contract_vendors(lines).head(top), {"off_contract_spend": money, "lines": _num}))
    else:
        body.append('<p class="note">No contracts were supplied, or none was in force for these lines.</p>')

    # ------------------------------------------------------------ fragmentation
    frag = fragmentation(lines, keep=assumptions.keep_vendors)
    body.append(f"<h2>Fragmented categories</h2><p>Subcategories with more than {assumptions.keep_vendors} vendors and at least a tenth of their "
                "spend outside the largest of them.</p>")
    body.append(_table(frag[frag["candidate"]].head(top)[["category", "subcategory", "spend", "vendors", "top_vendor", "top_share", "vendors_for_80",
                                                         "spend_outside_top", "share_outside_top"]],
                       {"spend": money, "vendors": _num, "top_share": pct, "vendors_for_80": _num, "spend_outside_top": money, "share_outside_top": pct},
                       "No subcategory qualifies."))

    # -------------------------------------------------------------------- terms
    if (lines["payment_terms"] != "").any():
        inconsistent = terms_inconsistencies(lines)
        body.append(f"<h2>Payment terms</h2><p>Spend-weighted average terms are {weighted_terms_days(lines):.0f} days. {len(inconsistent)} vendors are "
                    f"paid on more than one set of terms, with {money(inconsistent['spend_on_shorter_terms'].sum())} on the shorter ones.</p>")
        body.append(_table(payment_terms_summary(lines)[["terms", "spend", "share", "vendors", "lines"]],
                           {"spend": money, "share": lambda v: pct(v, 1), "vendors": _num, "lines": _num}))

    # ------------------------------------------------------------ opportunities
    body.append(f'<h2>Estimated opportunities</h2><p class="caveat">{escape(ESTIMATE_NOTE)} Figures cover the {months} months analysed.</p>')
    totals = opportunity_totals(opps, months)
    body.append(_table(totals.rename(columns={"estimated_opportunity": "estimate_for_the_period", "estimated_opportunity_per_year": "estimate_per_year"}),
                       {"addressable_spend": money, "estimate_for_the_period": money, "estimate_per_year": money}, "No opportunity was found."))
    body.append(_table(opps.rename(columns={"estimated_opportunity": "estimate_for_the_period"}),
                       {"addressable_spend": money, "estimate_for_the_period": money}, "No opportunity was found."))

    # -------------------------------------------------------------------- trust
    if data.truth is not None and analysis.classifier is not None:
        s = evaluate.summary(data, analysis)
        body.append("<h2>How far to trust this (measured against the simulation's answer key)</h2><ul>"
                    f"<li>Vendor clean-up: {pct(s['vendor_precision'], 1)} of the pairs of spellings it put together really are one vendor, and it "
                    f"found {pct(s['vendor_recall'], 1)} of the pairs that are (the clean-up key alone finds {pct(s['vendor_recall_key_only'], 1)}). "
                    f"{pct(s['review_pairs_same'])} of the {s['review_pairs']} review pairs are one vendor.</li>"
                    f"<li>Classification of the unlabelled lines: {MODEL_NAME} {pct(s['accuracy'], 1)} accurate (macro F1 {s['macro_f1']:.3f}), "
                    f"keyword rules {pct(s['keyword_accuracy'], 1)}, majority class {pct(s['majority_accuracy'], 1)}. The "
                    f"{pct(s['auto_share'], 1)} accepted automatically are {pct(s['auto_accuracy'], 1)} accurate.</li>"
                    f"<li>Price variance: the flagged pairs account for {pct(s['price_recovered'])} of the injected price premium, and "
                    f"{pct(s['price_not_premium'])} of their estimate is something other than an injected premium.</li>"
                    f"<li>Off-contract spend: {pct(s['off_contract_spend_recall'], 1)} of the truly off-contract spend was found, and "
                    f"{pct(s['off_contract_spend_precision'], 1)} of the flagged spend is truly off-contract.</li></ul>")
    body.append('<h2>How to read this</h2><p class="caveat">Vendor groups and categories are the output of matching rules and a statistical '
                "classifier, and both make mistakes: check the review lists before acting on a figure. Purchase price variance and every opportunity "
                "figure are estimates under the assumptions printed beside them, not realized savings.</p>")
    period = f"{lines['month'].min():%B %Y} to {lines['month'].max():%B %Y}"
    return _page(f"Spend analysis report: {period}", note or "Spend, vendors, categories, price variance and contract compliance.", "".join(body))


def write_html(html: str, path) -> Path:
    """Write a report to ``path`` and return it."""
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path
