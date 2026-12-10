"""Command line.

    spend-analytics sample --out data
    spend-analytics vendors --data data --out vendor_names.csv --review vendor_review.csv
    spend-analytics train --data data --model model.joblib
    spend-analytics classify --data data --model model.joblib --out classified.csv --review review_queue.csv
    spend-analytics cube --data data --by category,business_unit --out cube.csv
    spend-analytics pareto --data data --out pareto.csv
    spend-analytics price --data data --out price_variance.csv
    spend-analytics contracts --data data --out off_contract.csv
    spend-analytics opportunities --data data --out opportunities.csv
    spend-analytics evaluate --data data
    spend-analytics report --data data --out report.html
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import __version__, evaluate
from .analysis import SpendAnalysis, analyze
from .classify import SpendClassifier
from .contracts import compliance_summary, off_contract_lines
from .cube import DIMENSIONS, pareto, spend_cube, tail_spend
from .data import SchemaError, extract, load_data, save_data
from .opportunities import ESTIMATE_NOTE, Assumptions, opportunities, opportunity_totals
from .price import BENCHMARKS, GROUPINGS, PERIODS, price_coverage, price_variance
from .report import build_report, write_html
from .simulate import generate_sample_data
from .vendors import clean_up_summary, match_vendors

PC, PC1, USD, TWO, THREE = "{:.0%}".format, "{:.1%}".format, "${:,.0f}".format, "{:.2f}".format, "{:.3f}".format


def _show(df: pd.DataFrame, formatters: dict | None = None) -> None:
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 60):
        print(df.to_string(index=False, formatters=formatters or {}))


def _decisions(path: str | None) -> pd.DataFrame | None:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path else None


def _analysis(args) -> SpendAnalysis:
    data = load_data(args.data)
    classifier = SpendClassifier.load(args.model) if getattr(args, "model", None) else None
    analysis = analyze(data, classifier=classifier, decisions=_decisions(getattr(args, "decisions", None)),
                       threshold=getattr(args, "threshold", None))
    for extra in analysis.notes:
        print(f"note: {extra}")
    return analysis


def _write(df: pd.DataFrame, path: str | None, limit: int | None = None) -> None:
    if path:
        out = df if not limit else df.head(limit)
        out = out.assign(**{c: out[c].round(4) for c in out.select_dtypes("float").columns})
        out.to_csv(path, index=False, date_format="%Y-%m-%d")
        print(f"\nWrote {path}" + (f" (the first {min(limit, len(df)):,} of {len(df):,} rows)" if limit and limit < len(df) else ""))


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with one sub-command per task."""
    p = argparse.ArgumentParser(prog="spend-analytics", description="Spend analytics on purchase-order lines.")
    p.add_argument("--version", action="version", version=f"spend-analytics {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="write simulated purchase-order lines, contracts and the answer key to a folder of CSV files")
    s.add_argument("--out", default="data", help="folder for po_lines.csv, contracts.csv and truth.csv")
    s.add_argument("--seed", type=int, default=20)
    s.add_argument("--lines", type=int, help="write only a random extract of this many lines (a small file to look at)")

    def common(parser, pipeline: bool = True):
        parser.add_argument("--data", required=True, help="folder with po_lines.csv (contracts.csv and truth.csv optional), or one CSV of lines")
        if pipeline:
            parser.add_argument("--model", help="a classifier saved by 'train'; without it one is fitted on the labelled lines")
            parser.add_argument("--decisions", help="CSV of reviewed vendor pairs: name_a, name_b, decision (merge or separate)")
            parser.add_argument("--threshold", type=float, help="confidence under which a classified line goes to review")

    v = sub.add_parser("vendors", help="group the spellings of each vendor and list doubtful pairs for review")
    common(v, pipeline=False)
    v.add_argument("--decisions", help="CSV of reviewed vendor pairs: name_a, name_b, decision (merge or separate)")
    v.add_argument("--out", help="write one row per vendor name as typed, with the vendor it was assigned to")
    v.add_argument("--review", help="write the pairs to review to this CSV file (fill in the decision column and pass it back)")

    t = sub.add_parser("train", help="fit the classifier on the labelled lines and report how it did on the most recent of them")
    common(t, pipeline=False)
    t.add_argument("--model", default="model.joblib", help="where to save the fitted classifier")
    t.add_argument("--target-accuracy", type=float, default=0.95, help="accuracy wanted on the automatically accepted lines")

    c = sub.add_parser("classify", help="classify the unlabelled lines and queue the uncertain ones for review")
    common(c)
    c.add_argument("--out", help="write every line with its category, where it came from and the confidence")
    c.add_argument("--review", help="write the review queue to this CSV file")
    c.add_argument("--new-only", action="store_true", help="write only the lines that came without a category")
    c.add_argument("--limit", type=int, help="write at most this many rows to each file")

    cu = sub.add_parser("cube", help="spend by any combination of dimensions")
    common(cu)
    cu.add_argument("--by", default="category,business_unit", help=f"comma-separated dimensions from: {', '.join(DIMENSIONS)}")
    cu.add_argument("--out", help="write the cube to this CSV file")

    pa = sub.add_parser("pareto", help="vendors ranked by spend, how many make up 80%, and the tail")
    common(pa)
    pa.add_argument("--by", default="vendor", help="what to rank (default: vendor)")
    pa.add_argument("--share", type=float, default=0.8, help="the share of spend that defines the head (default 0.8)")
    pa.add_argument("--out", help="write the ranking to this CSV file")

    pr = sub.add_parser("price", help="the same item bought at different prices: estimated purchase price variance")
    common(pr)
    pr.add_argument("--by", default="vendor", choices=GROUPINGS)
    pr.add_argument("--benchmark", default="best", choices=BENCHMARKS)
    pr.add_argument("--period", default="quarter", choices=PERIODS, help="compare prices within the same quarter or month, or over the whole period")
    pr.add_argument("--flag", type=float, default=0.05, help="flag groups at least this far above the benchmark (default 0.05)")
    pr.add_argument("--out", help="write one row per item and group to this CSV file")

    co = sub.add_parser("contracts", help="spend that went past a contract in force")
    common(co)
    co.add_argument("--out", help="write the off-contract lines to this CSV file")
    co.add_argument("--limit", type=int, help="write at most this many lines, largest first")

    o = sub.add_parser("opportunities", help="estimated opportunity by lever and category, with the assumption behind each")
    common(o)
    o.add_argument("--price-capture", type=float, default=0.5)
    o.add_argument("--contract-saving", type=float, default=0.05)
    o.add_argument("--consolidation-saving", type=float, default=0.03)
    o.add_argument("--target-terms-days", type=float, default=45)
    o.add_argument("--cost-of-capital", type=float, default=0.08)
    o.add_argument("--out", help="write the table to this CSV file")

    e = sub.add_parser("evaluate", help="score every step against the answer key (simulated data only)")
    common(e)

    r = sub.add_parser("report", help="write the spend analysis report as an HTML page")
    common(r)
    r.add_argument("--out", default="report.html")
    r.add_argument("--note", default="", help="a line to print under the title, for example 'Simulated data'")
    return p


def _train(args) -> None:
    data = load_data(args.data)
    lines = data.lines.assign(vendor=match_vendors(data.lines).assign(data.lines["vendor_name"]))
    model = SpendClassifier(target_accuracy=args.target_accuracy).fit(lines)
    split = model.split_
    print(f"Fitted on {split['train_lines']:,} labelled lines from {split['train_from']:%B %Y} to {split['train_until']:%B %Y}, "
          f"{len(model.classes_)} subcategories.")
    if model.validation_ is not None:
        print(f"Held out while testing: the {split['validation_lines']:,} labelled lines from {split['validation_from']:%B %Y} on.\n")
        _show(model.validation_, {"accuracy": PC1, "macro_f1": THREE, "category_accuracy": PC1, "spend_accuracy": PC1})
        row = model.tradeoff_[model.tradeoff_["threshold"].round(2) == round(model.threshold_, 2)]
        if len(row):
            print(f"\nReview threshold {model.threshold_:.2f}: {row['auto_share'].iloc[0]:.1%} of the held-out lines would be accepted "
                  f"automatically at {row['auto_accuracy'].iloc[0]:.1%} accuracy; the rest go to review.")
    print(f"Saved the classifier to {model.save(args.model)}")


def _evaluate(analysis: SpendAnalysis) -> None:
    data = analysis.data
    print("Vendor clean-up against the true vendors (pairs of spellings):\n")
    _show(evaluate.vendor_matching(data, analysis.vendors), {"pair_precision": THREE, "pair_recall": THREE, "vendors_exact": PC1, "spend_exact": PC1})
    review = evaluate.review_list_quality(data, analysis.vendors)
    print(f"\nReview list: {len(review)} pairs, of which {review['same_vendor'].mean():.0%} are one vendor.")
    print("\nClassification of the unlabelled lines against the true categories:\n")
    _show(evaluate.classification(data, analysis, without_vendor=True), {"accuracy": PC1, "macro_f1": THREE, "category_accuracy": PC1, "spend_accuracy": PC1})
    q = evaluate.review_queue_quality(data, analysis)
    print(f"\nAt the review threshold of {q['threshold']:.2f}: {q['auto_share']:.1%} accepted automatically at {q['auto_accuracy']:.1%} accuracy; "
          f"{q['review_share']:.1%} sent to review, where the suggestion is right {q['review_accuracy']:.0%} of the time. "
          f"{q['vague_share']:.1%} of the lines have a description that says nothing; {q['vague_sent_to_review']:.0%} of those went to review.\n")
    _show(evaluate.classification_tradeoff(data, analysis), {"threshold": TWO, "auto_share": PC1, "auto_accuracy": PC1, "review_share": PC1,
                                                             "review_accuracy": PC1})
    print("\nPrice variance against the injected premiums:\n")
    rows = pd.DataFrame([evaluate.price_recovery(data, analysis, b, per) for b, per in (("best", "quarter"), ("median", "quarter"), ("best", "all"))])
    _show(rows[["benchmark", "period", "injected_premium", "flagged_estimated_ppv", "flagged_recovered_share", "flagged_not_premium_share",
                "estimated_ppv", "recovered_share", "not_premium_share", "flag_precision", "flag_recall"]],
          {"injected_premium": USD, "flagged_estimated_ppv": USD, "estimated_ppv": USD, "flagged_recovered_share": PC, "flagged_not_premium_share": PC,
           "recovered_share": PC, "not_premium_share": PC, "flag_precision": PC1, "flag_recall": PC1})
    oc = evaluate.off_contract_recovery(data, analysis)
    print(f"\nOff-contract spend: {USD(oc['true_spend'])} is truly off-contract and {USD(oc['flagged_spend'])} was flagged. "
          f"{oc['spend_recall']:.1%} of the true spend was found; {oc['spend_precision']:.1%} of the flagged spend is real "
          f"(by lines: recall {oc['line_recall']:.1%}, precision {oc['line_precision']:.1%}).")
    print(f"False alarms: {USD(oc['false_alarm_spend_wrong_category'])} from a wrong category, {USD(oc['false_alarm_spend_vendor'])} from the vendor "
          f"clean-up. Missed: {USD(oc['missed_spend_wrong_category'])} from a wrong category, {USD(oc['missed_spend_vendor'])} from the vendor clean-up.")
    if oc["check_vendor_spend"]:
        print(f"Set aside for a vendor-name check: {USD(oc['check_vendor_spend'])}, of which {oc['check_vendor_truly_off']:.0%} is truly off-contract.")


def main(argv: list[str] | None = None) -> int:
    """Run one command; returns 0 on success and 1 after printing an error."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sample":
            data = generate_sample_data(seed=args.seed)
            full = len(data.lines)
            if args.lines:
                data = extract(data, args.lines, seed=args.seed)
            save_data(data, args.out)
            print(f"Wrote {len(data.lines):,} simulated purchase-order lines" + (f" (an extract of {full:,})" if len(data.lines) < full else "")
                  + f", {len(data.contracts)} contracts and the answer key to {args.out}. Not real data.")
        elif args.command == "vendors":
            data = load_data(args.data)
            match = match_vendors(data.lines, decisions=_decisions(args.decisions))
            s = clean_up_summary(match)
            print(f"{s['spellings']:,} vendor names as typed -> {s['vendors']:,} vendors. {s['by_clean_up_key']:,} spellings matched after clean-up, "
                  f"{s['by_rule']:,} by a rule; {s['review_pairs']} pairs look alike but were left apart for review.\n")
            _show(match.groups.head(12)[["vendor_id", "vendor", "spellings", "lines", "spend", "lowest_confidence", "other_spellings"]],
                  {"spend": USD, "lowest_confidence": TWO})
            if len(match.review):
                print("\nTo review (largest combined spend first):\n")
                _show(match.review.head(10)[["name_a", "name_b", "similarity", "reason", "combined_spend"]], {"similarity": TWO, "combined_spend": USD})
            _write(match.names, args.out)
            _write(match.review, args.review)
        elif args.command == "train":
            _train(args)
        else:
            if args.command == "cube":  # check the request before doing the work
                dims = [d.strip() for d in args.by.split(",") if d.strip()]
                unknown = [d for d in dims if d not in DIMENSIONS]
                if unknown or not dims:
                    raise ValueError(f"'{', '.join(unknown)}' is not a dimension; choose from {', '.join(DIMENSIONS)}")
            elif args.command == "opportunities":
                assumptions = Assumptions(price_capture=args.price_capture, contract_saving=args.contract_saving,
                                          consolidation_saving=args.consolidation_saving, target_terms_days=args.target_terms_days,
                                          cost_of_capital=args.cost_of_capital).check()
            analysis = _analysis(args)
            lines = analysis.lines
            if args.command == "classify":
                s = analysis.classification_summary()
                print(f"{s['labelled_lines']:,} lines came with a category; {s['model_lines']:,} were classified. {s['auto_accepted_lines']:,} accepted"
                      + (f" at a confidence of at least {s['threshold']:.2f}" if s["threshold"] is not None else "")
                      + f", {s['review_lines']:,} queued for review ({USD(s['review_spend'])}, {s['review_spend_share']:.1%} of spend).\n")
                queue = analysis.review_queue()
                _show(queue.head(12)[["line_id", "vendor", "description", "amount", "suggested_subcategory", "confidence"]], {"amount": USD, "confidence": TWO})
                cols = ["line_id", "po_date", "vendor_name", "vendor", "description", "amount", "category", "subcategory", "category_source",
                        "confidence", "needs_review"]
                _write(lines.loc[lines["category_source"] != "label", cols] if args.new_only else lines[cols], args.out, args.limit)
                _write(queue, args.review, args.limit)
            elif args.command == "cube":
                cube = spend_cube(lines, dims)
                print(f"{USD(cube['spend'].sum())} in {len(cube):,} cells by {', '.join(dims)}. Largest cells:\n")
                _show(cube.sort_values("spend", ascending=False).head(15), {"spend": USD, "share": PC1, "month": "{:%Y-%m}".format})
                _write(cube, args.out)
            elif args.command == "pareto":
                table = pareto(lines, args.by, args.share)
                tail = tail_spend(lines, args.share, args.by)
                print(f"{tail['head_vendors']} of {tail['vendors']} {args.by}s make up {args.share:.0%} of spend. The other {tail['tail_vendors']} "
                      f"(the tail) take {tail['tail_share']:.1%} of spend, {USD(tail['tail_spend'])}, over {tail['tail_line_share']:.0%} of the lines "
                      f"at {USD(tail['tail_average_line'])} a line.\n")
                _show(table.head(15), {"spend": USD, "share": PC1, "cumulative_share": PC1})
                _write(table, args.out)
            elif args.command == "price":
                pairs = price_variance(lines, by=args.by, benchmark=args.benchmark, period=args.period, flag_pct=args.flag)
                coverage = price_coverage(lines, args.by)
                flagged = pairs[pairs["flagged"]]
                print(f"{coverage['itemised_share']:.0%} of spend carries an item number. {len(flagged)} of {len(pairs)} item-{args.by} pairs paid at "
                      f"least {args.flag:.0%} above the {args.benchmark} price; estimated purchase price variance on those {USD(flagged['ppv'].sum())} "
                      f"(an estimate of what the benchmark price would have saved, not realized savings). {coverage['unit_suspect_lines']} lines "
                      "look like unit-of-measure slips and were left out.\n")
                _show(flagged.head(15)[["item_id", "description", args.by, "lines", "spend", "avg_price", "benchmark_price", "variance_pct", "ppv"]],
                      {"spend": USD, "avg_price": "{:,.2f}".format, "benchmark_price": "{:,.2f}".format, "variance_pct": PC1, "ppv": USD})
                _write(pairs, args.out)
            elif args.command == "contracts":
                summary = compliance_summary(lines, ["category", "subcategory"])
                off = off_contract_lines(lines)
                if summary.empty:
                    print("No contract was in force for any of these lines.")
                else:
                    print(f"{USD(summary['contracted_spend'].sum())} was spent while a contract was in force; {USD(summary['off_contract_spend'].sum())} "
                          f"of it on {len(off):,} lines went to vendors without the contract, and {USD(summary['check_vendor_spend'].sum())} to vendors "
                          "whose names need checking against the contract holder's.\n")
                    _show(summary, {"contracted_spend": USD, "on_contract_spend": USD, "off_contract_spend": USD, "check_vendor_spend": USD, "compliance": PC})
                _write(off, args.out, args.limit)
            elif args.command == "opportunities":
                table = opportunities(lines, assumptions)
                months = int(lines["month"].nunique())
                print(f"Estimated opportunity over the {months} months analysed. {ESTIMATE_NOTE}\n")
                _show(opportunity_totals(table, months), {"addressable_spend": USD, "estimated_opportunity": USD, "estimated_opportunity_per_year": USD})
                print()
                _show(table[["lever", "category", "addressable_spend", "estimated_opportunity"]], {"addressable_spend": USD, "estimated_opportunity": USD})
                _write(table, args.out)
            elif args.command == "evaluate":
                _evaluate(analysis)
            elif args.command == "report":
                print(f"Wrote {write_html(build_report(analysis, note=args.note), args.out)}")
    except (SchemaError, ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
