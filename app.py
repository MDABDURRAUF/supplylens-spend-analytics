"""SupplyLens Spend Analytics dashboard. Run with:  streamlit run app.py"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

# Let the app run straight from a checkout (for example on Streamlit Community
# Cloud) without the package being installed first.
_SRC = _Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import spend_analytics as sa
from spend_analytics import evaluate as ev
from spend_analytics.contracts import CHECK, NONE, OFF, ON
from spend_analytics.price import BENCHMARKS, GROUPINGS, PERIODS
from spend_analytics.report import money, pct

st.set_page_config(page_title="Spend Analytics", layout="wide")

RED, DARK, AMBER, GREEN, BLUE, GREY = "#d1495b", "#7a1f2b", "#e9a23b", "#2a9d8f", "#3a6ea5", "#9aa5b1"
STATUS_COLORS = {ON: GREEN, OFF: RED, CHECK: AMBER}
PCT = st.column_config.NumberColumn(format="percent")
USD = st.column_config.NumberColumn(format="dollar")
TWO = st.column_config.NumberColumn(format="%.2f")
THREE = st.column_config.NumberColumn(format="%.3f")
SIMULATED = "Simulated data: the company, the vendors, their names and every figure are made up."
PAGES = ["Overview", "Vendors & tail spend", "Classification & review", "Price variance", "Off-contract & opportunities", "Method & limits"]


def show(fig: go.Figure, height: int = 340, **kwargs):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    return st.plotly_chart(fig, width="stretch", **kwargs)


@st.cache_resource(show_spinner="Generating simulated purchase-order lines...")
def sample_data() -> sa.SpendData:
    return sa.generate_sample_data()


@st.cache_resource(max_entries=3, show_spinner="Cleaning up vendor names and classifying lines...")
def run_analysis(key: tuple, _data: sa.SpendData) -> sa.SpendAnalysis:
    return sa.analyze(_data)


@st.cache_data(max_entries=3, show_spinner="Scoring against the simulation's answer key...")
def scorecard(key: tuple, _analysis: sa.SpendAnalysis) -> dict:
    data = _analysis.data
    return {"vendors": ev.vendor_matching(data, _analysis.vendors), "classification": ev.classification(data, _analysis, without_vendor=True),
            "queue": ev.review_queue_quality(data, _analysis), "tradeoff": ev.classification_tradeoff(data, _analysis),
            "price": pd.DataFrame([ev.price_recovery(data, _analysis, "best", "quarter"), ev.price_recovery(data, _analysis, "best", "all")]),
            "contracts": ev.off_contract_recovery(data, _analysis), "review_same": float(ev.review_list_quality(data, _analysis.vendors)["same_vendor"].mean())}


@st.cache_data(max_entries=3, show_spinner=False)
def report_html(key: tuple, _analysis: sa.SpendAnalysis, note: str) -> str:
    return sa.build_report(_analysis, note=note)


def read_upload(lines_file, contracts_file) -> sa.SpendData:
    lines = pd.read_csv(lines_file, dtype=str, keep_default_na=False)
    contracts = pd.read_csv(contracts_file, dtype=str, keep_default_na=False) if contracts_file is not None else None
    return sa.validate_data(lines, contracts)


# ------------------------------------------------------------------- sidebar
st.sidebar.title("Spend Analytics")
st.sidebar.caption("Where the money goes, and where it leaks")
page = st.sidebar.radio("View", PAGES)

source = st.sidebar.radio("Data", ["Built-in sample", "Upload a CSV"], help="The sample is simulated. Your own file stays in this session.")
data, is_sample = sample_data(), True
if source == "Upload a CSV":
    lines_file = st.sidebar.file_uploader("Purchase-order lines (CSV)", type="csv",
                                          help="Required columns: line_id, po_date, vendor_name, description, quantity, unit_price")
    contracts_file = st.sidebar.file_uploader("Contracts (CSV, optional)", type="csv", help="Columns: category, vendor_name; optional subcategory, "
                                              "start_date, end_date")
    if lines_file is None:
        st.sidebar.info("Choose a file of purchase-order lines. Until then the sample is shown.")
    else:
        try:
            data, is_sample = read_upload(lines_file, contracts_file), False
        except (sa.SchemaError, ValueError) as exc:
            st.sidebar.error(f"That file could not be used: {exc}. The sample is shown instead.")
if is_sample:
    st.sidebar.info("Using simulated purchase-order lines.")

analysis = run_analysis(data.key(), data)
all_lines = analysis.lines
units = sorted(all_lines["business_unit"].unique())
unit = st.sidebar.selectbox("Business unit", ["All"] + units, help="Narrow every view to one business unit")
lines = all_lines if unit == "All" else all_lines[all_lines["business_unit"] == unit]
note = SIMULATED if is_sample else ""
st.sidebar.caption(f"{len(all_lines):,} lines, {all_lines['month'].nunique()} months, {all_lines['vendor_name'].nunique():,} vendor names as typed, "
                   f"{len(analysis.vendors.groups):,} vendors after clean-up.")
for extra in analysis.notes:
    st.sidebar.warning(extra)
if lines.empty:
    st.info("No lines for this selection.")
    st.stop()

period = f"{lines['month'].min():%B %Y} to {lines['month'].max():%B %Y}"
months = int(all_lines["month"].nunique())
total = float(lines["amount"].sum())

# ================================================================== OVERVIEW
if page == "Overview":
    st.title(f"Spend overview: {period}")
    tail = sa.tail_spend(lines)
    compliance = sa.compliance_summary(lines)
    st.info((analysis.headline() if unit == "All" else f"{money(total)} of spend on {len(lines):,} lines in {unit}.")
            + f" {tail['head_vendors']} vendors make up 80% of spend; the other {tail['tail_vendors']} share {pct(tail['tail_share'])} of it."
            + (f" {SIMULATED}" if is_sample else ""))
    k = st.columns(6)
    k[0].metric("Total spend", money(total))
    k[1].metric("Lines", f"{len(lines):,}")
    k[2].metric("Vendors", f"{lines['vendor'].nunique():,}", f"{lines['vendor_name'].nunique():,} names as typed", delta_color="off")
    k[3].metric("Vendors for 80% of spend", tail["head_vendors"])
    k[4].metric("Off-contract spend", money(compliance["off_contract_spend"].sum() if len(compliance) else 0))
    k[5].metric("Lines to review", f"{int(lines['needs_review'].sum()):,}", help="Lines whose category the classifier was not sure of")

    left, right = st.columns(2)
    with left:
        st.subheader("Spend by category")
        tree = sa.spend_cube(lines, ["category", "subcategory"])
        fig = px.treemap(tree, path=["category", "subcategory"], values="spend", color="category", color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_traces(texttemplate="%{label}<br>%{percentRoot:.0%}", hovertemplate="%{label}<br>$%{value:,.0f}<extra></extra>")
        show(fig, 380)
    with right:
        st.subheader("Spend by month")
        monthly = sa.spend_cube(lines, ["month", "category"])
        fig = px.bar(monthly, x="month", y="spend", color="category", labels={"month": "", "spend": "Spend"},
                     color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        show(fig, 380)

    st.subheader("Spend cube")
    dims = ["category", "subcategory", "business_unit", "site", "month", "vendor"]
    c = st.columns(3)
    rows = c[0].selectbox("Rows", dims, index=0)
    cols = c[1].selectbox("Columns", [d for d in dims if d != rows], index=1)
    top = c[2].slider("Largest rows and columns to show", 5, 40, 15)
    table = sa.pivot(lines.assign(month=lines["month"].dt.strftime("%Y-%m")), rows, cols)
    body = table.drop(index="Total").drop(columns="Total")
    keep_cols = body.sum(axis=0).sort_values(ascending=False).head(top).index
    keep_cols = sorted(keep_cols) if cols == "month" else list(keep_cols)
    view = body.iloc[:top][keep_cols]
    view = view.sort_index() if rows == "month" else view
    fig = px.imshow(view, aspect="auto", color_continuous_scale="Blues", labels=dict(x="", y="", color="Spend"))
    fig.update_layout(coloraxis_colorbar_title_text="")
    show(fig, max(320, 26 * len(view) + 80))
    st.caption(f"Each cell is spend for one {rows.replace('_', ' ')} and one {cols.replace('_', ' ')}. The full cube (category, vendor, business unit, "
               "month) always adds up to total spend; download it below.")
    st.dataframe(table.reset_index(), hide_index=True, column_config={col: USD for col in table.columns})
    d = st.columns(2)
    d[0].download_button("Spend analysis report (HTML)", report_html(data.key(), analysis, note), "spend_analysis_report.html", "text/html",
                         width="stretch", type="primary")
    d[1].download_button("Spend cube (CSV)", sa.spend_cube(lines).to_csv(index=False), "spend_cube.csv", "text/csv", width="stretch")

# ====================================================================== VENDORS
elif page == "Vendors & tail spend":
    st.title("Vendors and tail spend")
    summary = sa.clean_up_summary(analysis.vendors)
    st.info(f"{summary['spellings']:,} vendor names as typed were grouped into {summary['vendors']:,} vendors. {summary['by_clean_up_key']:,} spellings "
            f"matched another after clean-up (case, punctuation, legal suffixes, branch notes) and {summary['by_rule']:,} by a narrow rule "
            f"(a one-letter slip, an abbreviation, a cut-off name). {summary['review_pairs']} pairs look alike but were left apart for a person "
            "to decide." + (f" {SIMULATED}" if is_sample else ""))
    share = st.slider("Share of spend that defines the head", 0.50, 0.95, 0.80, 0.05)
    ranked = sa.pareto(lines, share=share)
    tail = sa.tail_spend(lines, share)
    k = st.columns(5)
    k[0].metric("Vendors", tail["vendors"])
    k[1].metric(f"Vendors for {share:.0%} of spend", tail["head_vendors"])
    k[2].metric("Tail vendors", tail["tail_vendors"])
    k[3].metric("Tail spend", money(tail["tail_spend"]), f"{tail['tail_share']:.0%} of spend", delta_color="off")
    k[4].metric("Tail share of lines", pct(tail["tail_line_share"]), f"{money(tail['tail_average_line'])} a line", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.subheader("Pareto")
        head = ranked.head(60)
        fig = go.Figure()
        fig.add_bar(x=head["rank"], y=head["spend"], name="Spend", marker_color=[BLUE if c == "A" else GREY for c in head["class"]],
                    customdata=head["vendor"], hovertemplate="%{customdata}<br>$%{y:,.0f}<extra></extra>")
        fig.add_scatter(x=head["rank"], y=head["cumulative_share"], name="Cumulative share", yaxis="y2", line=dict(color=DARK, width=2.5))
        fig.update_layout(yaxis=dict(title="Spend"), yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.02], showgrid=False),
                          xaxis_title="Vendors, largest first (60 shown)", legend=dict(orientation="h", y=-0.25))
        show(fig, 360)
    with right:
        st.subheader("Where the tail sits")
        where = sa.tail_by(lines, "category", share).sort_values("tail_spend")
        fig = px.bar(where, x="tail_spend", y="category", orientation="h", hover_data={"tail_vendors": True, "tail_share": ":.0%"},
                     labels={"tail_spend": "Spend with tail vendors", "category": ""}, color_discrete_sequence=[AMBER])
        show(fig, 360)
    st.caption("Left: blue bars are the head, grey the tail. Right: tail spend by category; hover for the number of tail vendors.")

    st.subheader(f"Names to review ({len(analysis.vendors.review)} pairs)")
    st.caption("Each pair is either one vendor keyed two ways or two vendors with similar names. Download the list, fill in the decision column "
               "with merge or separate, and pass it back with `--decisions` on the command line or `analyze(data, decisions=...)`.")
    st.dataframe(analysis.vendors.review[["name_a", "name_b", "similarity", "reason", "lines_a", "lines_b", "combined_spend"]], hide_index=True,
                 column_config={"similarity": TWO, "combined_spend": USD})
    st.subheader("Vendors after clean-up")
    only_merged = st.checkbox("Only vendors with more than one spelling", value=True)
    groups = analysis.vendors.groups
    st.dataframe(groups[groups["spellings"] > 1] if only_merged else groups, hide_index=True,
                 column_config={"spend": USD, "lowest_confidence": TWO, "other_spellings": st.column_config.TextColumn("Other spellings", width="large")})
    st.subheader("Fragmented categories")
    keep = st.slider("Vendors a subcategory should need", 1, 6, 3)
    frag = sa.fragmentation(lines, keep=keep)
    st.dataframe(frag[frag["candidate"]].drop(columns="candidate"), hide_index=True, column_config={
        "spend": USD, "top_share": PCT, "spend_outside_top": USD, "share_outside_top": PCT, "hhi": st.column_config.NumberColumn("HHI", format="%.0f")})
    st.caption(f"Subcategories with more than {keep} vendors and at least a tenth of their spend outside the largest {keep}. HHI runs from 0 to "
               "10,000; 10,000 means one vendor has everything.")
    d = st.columns(2)
    d[0].download_button("Vendor names and their groups (CSV)", analysis.vendors.names.to_csv(index=False), "vendor_names.csv", "text/csv", width="stretch")
    d[1].download_button("Pairs to review (CSV)", analysis.vendors.review.to_csv(index=False), "vendor_review.csv", "text/csv", width="stretch")

# =============================================================== CLASSIFICATION
elif page == "Classification & review":
    st.title("Classification and review queue")
    model = analysis.classifier
    s = analysis.classification_summary()
    if model is None:
        st.warning("No classifier could be fitted on this data, so there is no confidence to set a threshold on. "
                   "Lines without a keyword hit are queued for review.")
        st.dataframe(analysis.review_queue(500), hide_index=True, column_config={"amount": USD, "confidence": TWO})
        st.stop()
    st.info(f"{s['labelled_lines']:,} lines came with a category. The classifier, fitted on those, placed the other {s['model_lines']:,} from their "
            f"description and vendor. A line is accepted when the model's confidence reaches the threshold; otherwise it waits for a person."
            + (f" {SIMULATED}" if is_sample else ""))
    threshold = st.slider("Review threshold (confidence)", 0.30, 0.95, float(min(0.95, max(0.30, model.threshold_))), 0.05,
                          help=f"Picked on the held-out labelled months: {model.threshold_:.2f}")
    predicted = lines[lines["category_source"] == "model"]
    review = predicted[predicted["confidence"] < threshold]
    k = st.columns(5)
    k[0].metric("Lines with a label", f"{int((lines['category_source'] == 'label').sum()):,}")
    k[1].metric("Classified by the model", f"{len(predicted):,}")
    k[2].metric("Accepted automatically", f"{len(predicted) - len(review):,}", pct(1 - len(review) / len(predicted)) if len(predicted) else None,
                delta_color="off")
    k[3].metric("Queued for review", f"{len(review):,}")
    k[4].metric("Spend in the queue", money(review["amount"].sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Confidence of the model's choices")
        if predicted.empty:
            st.write("Every line in this selection came with a label.")
        else:
            fig = px.histogram(predicted.assign(decision=(predicted["confidence"] < threshold).map({True: "review", False: "accepted"})), x="confidence",
                               color="decision", nbins=40, color_discrete_map={"review": AMBER, "accepted": BLUE}, labels={"confidence": "Confidence"})
            fig.add_vline(x=threshold, line_dash="dash", line_color=DARK)
            fig.update_layout(legend=dict(orientation="h", y=-0.25), yaxis_title="Lines")
            show(fig, 320)
    with right:
        st.subheader("What a threshold buys")
        if model.tradeoff_ is None:
            st.write("Too few labelled months to hold any out.")
        else:
            trade = model.tradeoff_.melt(id_vars="threshold", value_vars=["auto_share", "auto_accuracy"], var_name="measure", value_name="value")
            trade["measure"] = trade["measure"].map({"auto_share": "share accepted automatically", "auto_accuracy": "accuracy of the accepted lines"})
            fig = px.line(trade, x="threshold", y="value", color="measure", markers=True, labels={"threshold": "Review threshold", "value": ""},
                          color_discrete_map={"share accepted automatically": BLUE, "accuracy of the accepted lines": GREEN})
            fig.add_vline(x=threshold, line_dash="dash", line_color=DARK)
            fig.update_yaxes(tickformat=".0%")
            fig.update_layout(legend=dict(orientation="h", y=-0.25))
            show(fig, 320)
    if model.validation_ is not None:
        split = model.split_
        st.caption(f"Right: measured on the {split['validation_lines']:,} most recent labelled lines (from {split['validation_from']:%B %Y}), which "
                   "were held out while the model was tested. The labels themselves can be wrong, which caps the accuracy that can be measured.")
        st.subheader("Accuracy on the held-out labelled months")
        st.dataframe(model.validation_, hide_index=True, column_config={"accuracy": PCT, "macro_f1": THREE, "category_accuracy": PCT, "spend_accuracy": PCT})
    if is_sample and unit == "All":
        card = scorecard(data.key(), analysis)
        st.subheader("Accuracy on the unlabelled lines, against the simulation's answer key")
        st.dataframe(card["classification"], hide_index=True, column_config={"accuracy": PCT, "macro_f1": THREE, "category_accuracy": PCT,
                                                                             "spend_accuracy": PCT})
        row = card["tradeoff"].iloc[(card["tradeoff"]["threshold"] - threshold).abs().argmin()]
        st.caption(f"At a threshold of {row['threshold']:.2f}: {row['auto_share']:.1%} of these lines are accepted automatically and "
                   f"{row['auto_accuracy']:.1%} of those are right; of the lines sent to review, the model's suggestion is right {row['review_accuracy']:.0%} "
                   "of the time. Real descriptions are harder than simulated ones.")
    st.subheader("Review queue, largest amounts first")
    queue = review.sort_values("amount", ascending=False)[["line_id", "po_date", "vendor", "description", "amount", "category", "subcategory",
                                                           "confidence", "second_choice"]]
    st.dataframe(queue.head(500).rename(columns={"category": "suggested category", "subcategory": "suggested subcategory"}), hide_index=True,
                 column_config={"amount": USD, "confidence": TWO, "po_date": st.column_config.DateColumn("Date")})
    st.download_button("Review queue (CSV)", queue.to_csv(index=False), "review_queue.csv", "text/csv", type="primary")

# ======================================================================== PRICE
elif page == "Price variance":
    st.title("Price variance")
    if not (lines["item_id"] != "").any():
        st.info("No line carries an item_id, so prices cannot be compared.")
        st.stop()
    c = st.columns(4)
    by = c[0].selectbox("Compare prices by", GROUPINGS, format_func=lambda v: v.replace("_", " "))
    benchmark = c[1].selectbox("Benchmark", BENCHMARKS, format_func={"best": "best group's average price", "median": "median line price"}.get)
    window = c[2].selectbox("Compare within", PERIODS, format_func={"quarter": "the same quarter", "month": "the same month", "all": "the whole period"}.get,
                            disabled=by == "quarter")
    flag = c[3].slider("Flag gaps of at least", 0.02, 0.25, 0.05, 0.01, format="%.2f")
    pairs = sa.price_variance(lines, by=by, benchmark=benchmark, period=window, flag_pct=flag)
    coverage = sa.price_coverage(lines, by)
    flagged = pairs[pairs["flagged"]]
    st.info(f"{pct(coverage['itemised_share'])} of spend carries an item number and can be compared. {len(flagged)} of {len(pairs)} item-"
            f"{by.replace('_', ' ')} pairs paid at least {flag:.0%} more than the benchmark; at the benchmark price their volumes would have cost an "
            f"estimated {money(flagged['ppv'].sum())} less. That is an estimate of an opportunity, not realized savings." + (f" {SIMULATED}" if is_sample else ""))
    k = st.columns(4)
    k[0].metric("Spend with an item number", money(coverage["itemised_spend"]), f"{coverage['itemised_share']:.0%} of spend", delta_color="off")
    k[1].metric("Pairs flagged", len(flagged))
    k[2].metric("Estimated purchase price variance", money(flagged["ppv"].sum()), help="Excess over the benchmark on the flagged pairs. An estimate.")
    k[3].metric("Lines set aside as unit slips", coverage["unit_suspect_lines"], help="Priced more than 3x above or below the item's median: "
                "probably keyed in another unit of measure")
    if pairs.empty:
        st.info("No item was bought by two groups in the same period, so there is nothing to compare.")
        st.stop()

    left, right = st.columns(2)
    items = sa.price_variance_items(flagged if len(flagged) else pairs)
    with left:
        st.subheader("Items with the largest estimated variance")
        head = items.head(15).iloc[::-1]
        fig = px.bar(head, x="ppv", y=head["item_id"] + "  " + head["description"].str.slice(0, 32), orientation="h", color_discrete_sequence=[RED],
                     labels={"ppv": "Estimated purchase price variance", "y": ""})
        show(fig, 420)
    with right:
        st.subheader("One item, every purchase")
        labels = {r.item_id: f"{r.item_id}  {r.description[:40]}" for r in items.itertuples()}
        item = st.selectbox("Item", list(labels), format_func=labels.get)
        history = lines[lines["item_id"] == item]
        fig = px.scatter(history, x="po_date", y="unit_price", color=by if by != "quarter" else "vendor", size=history["quantity"].clip(lower=1),
                         hover_data={"vendor_name": True, "quantity": True}, labels={"po_date": "", "unit_price": "Unit price"})
        fig.update_layout(legend=dict(orientation="h", y=-0.25))
        show(fig, 360)
    st.caption("Right: each bubble is a purchase, sized by quantity. A gap that persists between colours is a price difference; a step for "
               "everyone at once is the market moving, which comparing within the quarter keeps out of the estimate.")
    st.subheader("Item by " + by.replace("_", " "))
    st.dataframe(pairs.drop(columns=[c for c in ("uom", "category") if c in pairs.columns]), hide_index=True, column_config={
        "spend": USD, "avg_price": TWO, "benchmark_price": TWO, "variance_pct": PCT, "compared_spend": USD,
        "ppv": st.column_config.NumberColumn("Estimated PPV", format="dollar")})
    st.download_button("Price variance (CSV)", pairs.to_csv(index=False), "price_variance.csv", "text/csv", type="primary")

# ==================================================== OFF-CONTRACT & OPPORTUNITIES
elif page == "Off-contract & opportunities":
    st.title("Off-contract spend and estimated opportunities")
    compliance = sa.compliance_summary(lines, ["category", "subcategory"])
    if compliance.empty:
        st.info("No contract was in force for these lines. Supply a contracts file (category, vendor_name, and optionally subcategory, start_date, "
                "end_date) to see spend that went past a contract.")
    else:
        contracted, off = float(compliance["contracted_spend"].sum()), float(compliance["off_contract_spend"].sum())
        check = float(compliance["check_vendor_spend"].sum())
        st.info(f"{money(contracted)} was spent in categories while a contract was in force. {money(off)} of it ({pct(off / contracted)}) went to "
                "vendors that do not hold the contract." + (f" A further {money(check)} went to vendors whose names may be spellings of a contract "
                                                           "holder: settle those on the vendor view first." if check else "")
                + (f" {SIMULATED}" if is_sample else ""))
        k = st.columns(4)
        k[0].metric("Spend under a contract in force", money(contracted))
        k[1].metric("On contract", money(compliance["on_contract_spend"].sum()), f"{compliance['on_contract_spend'].sum() / contracted:.0%}", delta_color="off")
        k[2].metric("Off contract", money(off), f"{off / contracted:.0%}", delta_color="off")
        k[3].metric("Vendor name to check", money(check))
        left, right = st.columns(2)
        covered = lines[lines["contract_status"] != NONE]
        with left:
            st.subheader("By subcategory")
            by_sub = covered.groupby(["subcategory", "contract_status"])["amount"].sum().reset_index()
            fig = px.bar(by_sub, x="amount", y="subcategory", color="contract_status", orientation="h", color_discrete_map=STATUS_COLORS,
                         category_orders={"contract_status": [ON, CHECK, OFF]}, labels={"amount": "Spend while a contract was in force", "subcategory": ""})
            fig.update_yaxes(categoryorder="total ascending")
            fig.update_layout(legend=dict(orientation="h", y=-0.2))
            show(fig, 400)
        with right:
            st.subheader("Off-contract share by business unit")
            by_unit = sa.compliance_summary(all_lines, "business_unit")
            by_unit["off_share"] = by_unit["off_contract_spend"] / by_unit["contracted_spend"]
            fig = px.bar(by_unit.sort_values("off_share"), x="off_share", y="business_unit", orientation="h", color_discrete_sequence=[RED],
                         hover_data={"off_contract_spend": ":,.0f"}, labels={"off_share": "Share of contracted spend bought off-contract", "business_unit": ""})
            fig.update_xaxes(tickformat=".0%")
            show(fig, 400)
        st.subheader("Who received the off-contract spend")
        st.dataframe(sa.off_contract_vendors(lines).head(200), hide_index=True, column_config={"off_contract_spend": USD})
        st.download_button("Off-contract lines (CSV)", sa.off_contract_lines(lines).to_csv(index=False), "off_contract_lines.csv", "text/csv")

    st.subheader("Estimated opportunities")
    st.warning(sa.ESTIMATE_NOTE)
    with st.expander("Assumptions", expanded=True):
        c = st.columns(5)
        assumptions = sa.Assumptions(
            price_capture=c[0].slider("Price gap that can be closed", 0.0, 1.0, 0.5, 0.05),
            contract_saving=c[1].slider("Contract price advantage", 0.0, 0.20, 0.05, 0.01),
            consolidation_saving=c[2].slider("Saving from consolidating", 0.0, 0.15, 0.03, 0.01),
            target_terms_days=c[3].slider("Target payment terms (days)", 15, 90, 45, 5),
            cost_of_capital=c[4].slider("Cost of capital", 0.0, 0.20, 0.08, 0.01))
    table = sa.opportunities(lines, assumptions)
    totals = sa.opportunity_totals(table, months)
    left, right = st.columns(2)
    with left:
        fig = px.bar(table, x="estimated_opportunity", y="lever", color="category", orientation="h", color_discrete_sequence=px.colors.qualitative.Safe,
                     category_orders={"lever": list(totals["lever"])}, labels={"estimated_opportunity": f"Estimated opportunity over {months} months", "lever": ""})
        fig.update_layout(legend=dict(orientation="h", y=-0.25))
        show(fig, 340)
    with right:
        st.dataframe(totals, hide_index=True, column_config={
            "addressable_spend": st.column_config.NumberColumn("Spend it applies to", format="dollar"),
            "estimated_opportunity": st.column_config.NumberColumn(f"Estimate, {months} months", format="dollar"),
            "estimated_opportunity_per_year": st.column_config.NumberColumn("Estimate per year", format="dollar")})
        st.caption("The levers overlap (an off-contract line can also be overpriced), so there is no grand total.")
    st.dataframe(table, hide_index=True, column_config={
        "addressable_spend": st.column_config.NumberColumn("Spend it applies to", format="dollar"),
        "estimated_opportunity": st.column_config.NumberColumn("Estimated opportunity", format="dollar"),
        "assumption": st.column_config.TextColumn("Assumption", width="large")})
    if (lines["payment_terms"] != "").any():
        st.subheader("Payment terms")
        st.caption(f"Spend-weighted average terms: {sa.weighted_terms_days(lines):.0f} days. Vendors paid on more than one set of terms are often "
                   "one vendor set up twice.")
        left, right = st.columns(2)
        left.dataframe(sa.payment_terms_summary(lines)[["terms", "spend", "share", "vendors", "lines"]], hide_index=True,
                       column_config={"spend": USD, "share": PCT})
        right.dataframe(sa.terms_inconsistencies(lines).head(50), hide_index=True, column_config={"spend": USD, "spend_on_shorter_terms": USD})
    st.download_button("Opportunities (CSV)", table.to_csv(index=False), "opportunities.csv", "text/csv", type="primary")

# ================================================================ METHOD & LIMITS
else:
    st.title("Method and limits")
    st.markdown("""
**Vendor clean-up.** Each name is reduced to a clean-up key: lower case, no punctuation, no legal suffix (Inc, LLC, Co ...), no branch
note ("- Plant 2", "(Remit)"), common abbreviations spelled out. Names with the same key are one vendor. Keys that differ only by spacing,
by a one-letter slip, by one abbreviated word, or by being cut off are merged by rule, each with a confidence. Anything else that looks
alike goes to a review list and is **not** merged: two different companies can be one letter apart.

**Classification.** A linear model (logistic regression on TF-IDF features of the description, plus the cleaned-up vendor) learns from
the lines that already have a category. The most recent labelled months are held out to measure accuracy and to pick the confidence
threshold under which a line goes to a person instead of being accepted.

**Spend cube, Pareto and tail.** Spend summed by category, vendor, business unit and month; the cells always add up to total spend. The
tail is everything outside the vendors that make up 80% of spend.

**Price variance.** Purchases of the same item, in the same unit and the same quarter, are compared across vendors (or sites). The
benchmark is the best group's average price or the median line price. Purchase price variance is the excess over the benchmark on the
volumes actually bought, counted where a group paid at least 5% more.

**Off-contract spend.** A line is off-contract when its category had a contract in force on that date and its vendor does not hold it.
Vendors whose names might be spellings of the contract holder are held back as "check vendor".

**Opportunities.** Each figure is the spend a finding applies to times a stated assumption. They are estimates of opportunity, not
realized savings, and they overlap.
""")
    if is_sample:
        card = scorecard(data.key(), analysis)
        st.subheader("How well each step did, against the simulation's answer key")
        st.caption(SIMULATED + " Because the data is simulated, the true vendor, category, contract status and price premium of every line are "
                   "known, so each step can be scored. Simulated data is easier than real data: expect lower figures on your own.")
        st.markdown("**Vendor clean-up** (a pair is two spellings; precision is the share of merged pairs that really are one vendor, recall the "
                    "share of true pairs that were merged)")
        st.dataframe(card["vendors"], hide_index=True, column_config={"pair_precision": THREE, "pair_recall": THREE, "vendors_exact": PCT, "spend_exact": PCT})
        st.caption(f"{card['review_same']:.0%} of the pairs on the review list really are one vendor.")
        st.markdown("**Classification of the unlabelled lines**")
        st.dataframe(card["classification"], hide_index=True, column_config={"accuracy": PCT, "macro_f1": THREE, "category_accuracy": PCT,
                                                                             "spend_accuracy": PCT})
        q = card["queue"]
        st.caption(f"At the threshold in use ({q['threshold']:.2f}), {q['auto_share']:.1%} of lines are accepted automatically at {q['auto_accuracy']:.1%} "
                   f"accuracy; in the review queue the model's suggestion is right {q['review_accuracy']:.0%} of the time.")
        st.markdown("**Price variance against the injected premiums** (flagged pairs only)")
        st.dataframe(card["price"][["benchmark", "period", "injected_premium", "flagged_estimated_ppv", "flagged_recovered_share",
                                    "flagged_not_premium_share", "flag_precision", "flag_recall"]], hide_index=True,
                     column_config={"injected_premium": USD, "flagged_estimated_ppv": USD, "flagged_recovered_share": PCT, "flagged_not_premium_share": PCT,
                                    "flag_precision": PCT, "flag_recall": PCT})
        oc = card["contracts"]
        st.markdown(f"**Off-contract spend.** {oc['spend_recall']:.1%} of the truly off-contract spend was found, and {oc['spend_precision']:.1%} of "
                    f"the flagged spend is truly off-contract. {money(oc['check_vendor_spend'])} was held back for a vendor-name check, of which "
                    f"{pct(oc['check_vendor_truly_off'])} is truly off-contract.")
    st.subheader("Limits")
    st.markdown("""
- The sample is simulated and cleaner than real purchasing data. Accuracy on real data will be lower; measure it on your own labelled lines.
- Vendor matching works on the name alone. It does not use addresses, tax numbers or bank details, cannot tell a parent from its
  subsidiaries, and will merge two different companies whose names differ by one rarely used letter.
- The classifier only knows the categories it was shown, and takes the labels it learns from at face value. Mislabelled lines teach it
  mistakes and also show up as false off-contract spend.
- Prices are compared only where lines share an item number and a unit of measure. Services and free-text lines are not covered.
- Purchase price variance ignores order size, delivery terms and whether the cheapest vendor could have supplied the volume.
- Every opportunity figure rests on an assumption you can change above. None is a realized saving.
- One currency is assumed, and credit notes are not handled.
""")
