"""Scoring the pipeline against the answer key of a simulated data set.

Everything here needs ``data.truth``, which only simulated data has. The questions:

* vendor clean-up: of the pairs of spellings it put together, how many really are one vendor (precision), and
  of the pairs that really are one vendor, how many did it put together (recall), against doing less;
* classification: accuracy and macro F1 on the later, unlabelled months against two baselines, and how
  accurate the automatically accepted lines are for the share sent to review;
* price variance: how much of the injected price premium the estimate accounts for, and how much of the
  estimate is something else;
* off-contract spend: how much of the truly off-contract spend is found, and how much of what is flagged is real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import SpendAnalysis, analyze
from .classify import MODEL_NAME, SpendClassifier, keyword_classify, leaf_label, review_tradeoff, scores
from .contracts import CHECK, OFF
from .data import SpendData
from .price import price_variance
from .simulate import generate_sample_data
from .vendors import VendorMatch, match_vendors


def _need_truth(data: SpendData) -> pd.DataFrame:
    if data.truth is None:
        raise ValueError("This data has no answer key (truth.csv); evaluation against the truth needs simulated data")
    return data.truth


def _pairs(n: pd.Series) -> float:
    return float((n * (n - 1) / 2).sum())


def _pair_scores(names: pd.DataFrame, group: str) -> dict:
    """Pairwise precision and recall of the grouping in column ``group`` against ``true_vendor_id``."""
    predicted = _pairs(names.groupby(group).size())
    actual = _pairs(names.groupby("true_vendor_id").size())
    both = _pairs(names.groupby([group, "true_vendor_id"]).size())
    # A true vendor is recovered exactly when its spellings are one group and that group holds nothing else.
    per_group = names.groupby(group)["true_vendor_id"].nunique()
    per_vendor = names.groupby("true_vendor_id")[group].nunique()
    pure = names[group].map(per_group) == 1
    whole = names["true_vendor_id"].map(per_vendor) == 1
    exact = (pure & whole).groupby(names["true_vendor_id"]).all()
    spend = names.groupby("true_vendor_id")["spend"].sum()
    return {"groups": int(names[group].nunique()), "pair_precision": both / predicted if predicted else np.nan,
            "pair_recall": both / actual if actual else np.nan, "vendors_exact": float(exact.mean()),
            "spend_exact": float(spend[exact[exact].index].sum() / spend.sum())}


def _names_with_truth(data: SpendData, match: VendorMatch) -> pd.DataFrame:
    truth = _need_truth(data)
    pairs = pd.DataFrame({"vendor_name": data.lines["vendor_name"].to_numpy(), "true_vendor_id": truth["true_vendor_id"].to_numpy()})
    true = pairs.groupby("vendor_name")["true_vendor_id"].agg(lambda s: s.mode().iloc[0])
    return match.names.assign(true_vendor_id=match.names["vendor_name"].map(true))


def review_list_quality(data: SpendData, match: VendorMatch | None = None) -> pd.DataFrame:
    """The review list with a ``same_vendor`` column: whether the two names really are one vendor."""
    match = match or match_vendors(data.lines)
    true = _names_with_truth(data, match).set_index("vendor_name")["true_vendor_id"]
    return match.review.assign(same_vendor=match.review["name_a"].map(true).to_numpy() == match.review["name_b"].map(true).to_numpy())


def vendor_matching(data: SpendData, match: VendorMatch | None = None) -> pd.DataFrame:
    """Pairwise precision and recall of the vendor clean-up, step by step, against the true vendors.

    A pair is two different spellings. ``vendors_exact`` is the share of true vendors whose spellings ended up
    as exactly one group with nothing else in it, and ``spend_exact`` the share of spend with those vendors.
    The last row shows what the review list is worth: the result if a reviewer answered every pair correctly.
    """
    match = match or match_vendors(data.lines)
    names = _names_with_truth(data, match)
    names["exact"] = names["vendor_name"]
    names["case"] = names["vendor_name"].str.lower().str.split().str.join(" ")
    rows = [("Exact string match", "exact"), ("Ignoring case and spacing", "case"), ("Clean-up key", "vendor_key"),
            ("Clean-up key + rules (automatic)", "vendor_id")]
    out = [{"method": label, **_pair_scores(names, column)} for label, column in rows]
    review = review_list_quality(data, match)
    if len(review):
        decisions = review[["name_a", "name_b"]].assign(decision=np.where(review["same_vendor"], "merge", "separate"))
        reviewed = _names_with_truth(data, match_vendors(data.lines, match.config, decisions))
        out.append({"method": "... + review list answered correctly", **_pair_scores(reviewed, "vendor_id")})
    return pd.DataFrame(out)


def _model_lines(data: SpendData, analysis: SpendAnalysis) -> pd.DataFrame:
    """The lines the classifier had to classify, with the true label."""
    truth = _need_truth(data).set_index("line_id")
    lines = analysis.lines[analysis.lines["category_source"] == "model"]
    t = truth.loc[lines["line_id"]]
    return lines.assign(true_label=leaf_label(t["true_category"], t["true_subcategory"]).to_numpy(),
                        predicted_label=leaf_label(lines["category"], lines["subcategory"]).to_numpy(),
                        vague_description=t["vague_description"].to_numpy())


def classification(data: SpendData, analysis: SpendAnalysis, without_vendor: bool = False) -> pd.DataFrame:
    """Accuracy, macro F1, category-level accuracy and spend accuracy on the unlabelled later lines, for the
    majority class, the keyword rules and the classifier. ``without_vendor`` adds a row for the same model
    refitted on the description alone, to show what the vendor contributes."""
    lines = _model_lines(data, analysis)
    if lines.empty or analysis.classifier is None:
        raise ValueError("No lines were classified by a model, so there is nothing to score")
    majority = analysis.classifier.majority_
    keyword = keyword_classify(lines["description"], default=majority)["label"]
    rows = [("Majority class", pd.Series(majority, index=lines.index)), ("Keyword rules", keyword)]
    if without_vendor and analysis.classifier.uses_vendor_:
        plain = SpendClassifier(use_vendor=False, threshold=analysis.classifier.threshold_).fit(analysis.lines.assign(
            category=analysis.lines["category_label"], subcategory=analysis.lines["subcategory_label"]))
        rows.append((f"{MODEL_NAME}, description only", plain.predict(lines)["label"]))
    rows.append((MODEL_NAME, lines["predicted_label"]))
    return pd.DataFrame([{"method": name, **scores(lines["true_label"], p, lines["amount"])} for name, p in rows])


def classification_tradeoff(data: SpendData, analysis: SpendAnalysis, thresholds=None) -> pd.DataFrame:
    """Share accepted automatically and its accuracy, by confidence threshold, on the unlabelled later lines."""
    lines = _model_lines(data, analysis)
    return review_tradeoff(lines["true_label"], lines["predicted_label"], lines["confidence"], thresholds)


def review_queue_quality(data: SpendData, analysis: SpendAnalysis) -> dict:
    """At the threshold in use: the share of classified lines accepted automatically and their accuracy, the
    share sent to review and how often the suggestion there is right, and where the uninformative
    descriptions ("misc supplies") ended up."""
    lines = _model_lines(data, analysis)
    correct = (lines["true_label"] == lines["predicted_label"]).to_numpy()
    review = lines["needs_review"].to_numpy()
    vague = lines["vague_description"].to_numpy() == 1
    return {"threshold": analysis.classifier.threshold_, "lines": int(len(lines)), "auto_share": float((~review).mean()),
            "auto_accuracy": float(correct[~review].mean()) if (~review).any() else np.nan, "review_share": float(review.mean()),
            "review_accuracy": float(correct[review].mean()) if review.any() else np.nan,
            "vague_share": float(vague.mean()), "vague_sent_to_review": float(review[vague].mean()) if vague.any() else np.nan,
            "accuracy_excluding_vague": float(correct[~vague].mean())}


def price_recovery(data: SpendData, analysis: SpendAnalysis, benchmark: str = "best", period: str = "quarter") -> dict:
    """How the estimated purchase price variance compares with the premiums injected by the simulation.

    ``injected_premium``        the true excess paid to vendors that charge a premium, on all lines
    ``visible_premium``         the part on lines that carry an item_id (the rest cannot be compared)
    ``estimated_ppv``           the estimate, summed over item-vendor pairs
    ``recovered``               the part of the estimate that sits on pairs with an injected premium, capped
                                at the injected amount of each pair; ``recovered_share`` is that over ``injected_premium``
    ``not_premium``             the rest of the estimate: price drift, market moves, noise, a benchmark set by
                                a slightly cheaper vendor; ``not_premium_share`` is that over ``estimated_ppv``
    ``flag_precision``, ``flag_recall``   of the pairs flagged, the share with an injected premium; of the
                                pairs with an injected premium, the share flagged
    ``flagged_...``             the same amounts counting flagged pairs only, which is what the opportunity
                                estimate uses
    """
    truth = _need_truth(data).set_index("line_id")
    lines = analysis.lines.assign(true_premium=truth.loc[analysis.lines["line_id"], "true_premium_amount"].to_numpy())
    pairs = price_variance(lines, by="vendor", benchmark=benchmark, period=period)
    itemised = lines[lines["item_id"] != ""]
    true_pair = itemised.groupby(["item_id", "uom", "vendor"])["true_premium"].sum().rename("true_premium")
    pairs = pairs.join(true_pair, on=["item_id", "uom", "vendor"])
    pairs["recovered"] = np.minimum(pairs["ppv"], pairs["true_premium"])
    injected = float(lines["true_premium"].sum())
    flagged, has_premium = pairs["flagged"].to_numpy(), (pairs["true_premium"] > 0).to_numpy()
    injected_pairs = int((true_pair > 0).sum())
    out = {"benchmark": benchmark, "period": period, "injected_premium": injected, "visible_premium": float(itemised["true_premium"].sum()),
           "flagged_pairs": int(flagged.sum()), "injected_pairs": injected_pairs,
           "flag_precision": float(has_premium[flagged].mean()) if flagged.any() else np.nan,
           "flag_recall": float((flagged & has_premium).sum() / injected_pairs) if injected_pairs else np.nan}
    for prefix, part in (("", pairs), ("flagged_", pairs[pairs["flagged"]])):
        estimated, recovered = float(part["ppv"].sum()), float(part["recovered"].sum())
        out.update({f"{prefix}estimated_ppv": estimated, f"{prefix}recovered": recovered,
                    f"{prefix}recovered_share": recovered / injected if injected else np.nan,
                    f"{prefix}not_premium": estimated - recovered,
                    f"{prefix}not_premium_share": (estimated - recovered) / estimated if estimated else np.nan})
    return out


def off_contract_recovery(data: SpendData, analysis: SpendAnalysis) -> dict:
    """How much of the truly off-contract spend was found, how much of the flagged spend is real, and why the rest went wrong.

    A miss or a false alarm is put down to the category when the line's final subcategory is not the true one,
    and to the vendor clean-up otherwise (a spelling of the contract holder that was not recognised, or
    another vendor merged into the holder). ``check_vendor_spend`` is the spend set aside because the vendor
    might be a contract holder under another spelling, and ``check_vendor_truly_off`` the share of it that
    really is off-contract.
    """
    truth = _need_truth(data).set_index("line_id").loc[analysis.lines["line_id"]]
    lines = analysis.lines
    actual = truth["true_off_contract"].to_numpy() == 1
    flagged = (lines["contract_status"] == OFF).to_numpy()
    check = (lines["contract_status"] == CHECK).to_numpy()
    amount = lines["amount"].to_numpy()
    wrong_category = (lines["subcategory"].to_numpy() != truth["true_subcategory"].to_numpy())
    missed, false_alarm = actual & ~flagged & ~check, flagged & ~actual
    return {"true_lines": int(actual.sum()), "true_spend": float(amount[actual].sum()), "flagged_lines": int(flagged.sum()),
            "flagged_spend": float(amount[flagged].sum()),
            "line_precision": float((actual & flagged).sum() / flagged.sum()) if flagged.any() else np.nan,
            "line_recall": float((actual & flagged).sum() / actual.sum()) if actual.any() else np.nan,
            "spend_precision": float(amount[actual & flagged].sum() / amount[flagged].sum()) if flagged.any() else np.nan,
            "spend_recall": float(amount[actual & flagged].sum() / amount[actual].sum()) if actual.any() else np.nan,
            "check_vendor_spend": float(amount[check].sum()),
            "check_vendor_truly_off": float(amount[check & actual].sum() / amount[check].sum()) if check.any() else np.nan,
            "missed_spend": float(amount[missed].sum()), "missed_spend_wrong_category": float(amount[missed & wrong_category].sum()),
            "missed_spend_vendor": float(amount[missed & ~wrong_category].sum()),
            "false_alarm_spend": float(amount[false_alarm].sum()), "false_alarm_spend_wrong_category": float(amount[false_alarm & wrong_category].sum()),
            "false_alarm_spend_vendor": float(amount[false_alarm & ~wrong_category].sum())}


def after_review(data: SpendData, analysis: SpendAnalysis) -> SpendAnalysis:
    """The analysis redone as if a reviewer had answered every pair on the vendor review list correctly."""
    review = review_list_quality(data, analysis.vendors)
    decisions = review[["name_a", "name_b"]].assign(decision=np.where(review["same_vendor"], "merge", "separate"))
    return analyze(data, analysis.vendors.config, analysis.classifier, decisions)


def summary(data: SpendData, analysis: SpendAnalysis | None = None) -> dict:
    """The headline numbers of every check in one flat dictionary (used by the seed check and the report)."""
    analysis = analysis or analyze(data)
    if "summary" in analysis._cache:
        return dict(analysis._cache["summary"])
    vm = vendor_matching(data, analysis.vendors).set_index("method")
    auto, key = vm.loc["Clean-up key + rules (automatic)"], vm.loc["Clean-up key"]
    review = review_list_quality(data, analysis.vendors)
    cl = classification(data, analysis).set_index("method")
    rq = review_queue_quality(data, analysis)
    best, whole = price_recovery(data, analysis, "best", "quarter"), price_recovery(data, analysis, "best", "all")
    oc = off_contract_recovery(data, analysis)
    out = {"lines": int(len(data.lines)), "spend": data.total_spend, "spellings": int(len(analysis.vendors.names)),
            "true_vendors": int(data.truth["true_vendor_id"].nunique()), "vendor_groups": int(auto["groups"]),
            "vendor_precision": float(auto["pair_precision"]), "vendor_recall": float(auto["pair_recall"]),
            "vendor_recall_key_only": float(key["pair_recall"]), "vendors_exact": float(auto["vendors_exact"]),
            "review_pairs": int(len(review)), "review_pairs_same": float(review["same_vendor"].mean()) if len(review) else np.nan,
            "accuracy": float(cl.loc[MODEL_NAME, "accuracy"]), "macro_f1": float(cl.loc[MODEL_NAME, "macro_f1"]),
            "keyword_accuracy": float(cl.loc["Keyword rules", "accuracy"]), "keyword_macro_f1": float(cl.loc["Keyword rules", "macro_f1"]),
            "majority_accuracy": float(cl.loc["Majority class", "accuracy"]), "threshold": rq["threshold"],
            "auto_share": rq["auto_share"], "auto_accuracy": rq["auto_accuracy"], "review_accuracy": rq["review_accuracy"],
            "price_recovered": best["flagged_recovered_share"], "price_not_premium": best["flagged_not_premium_share"],
            "price_flag_precision": best["flag_precision"], "price_flag_recall": best["flag_recall"],
            "price_recovered_whole_period": whole["flagged_recovered_share"], "price_not_premium_whole_period": whole["flagged_not_premium_share"],
            "off_contract_spend_recall": oc["spend_recall"], "off_contract_spend_precision": oc["spend_precision"],
            "off_contract_check_vendor_spend": oc["check_vendor_spend"]}
    analysis._cache["summary"] = dict(out)
    return out


def seed_check(seeds=range(1, 11), **sample_options) -> pd.DataFrame:
    """Run the whole pipeline on a freshly simulated data set per seed and collect ``summary`` for each."""
    rows = []
    for seed in seeds:
        data = generate_sample_data(seed=seed, **sample_options)
        rows.append({"seed": seed, **summary(data)})
    return pd.DataFrame(rows)
