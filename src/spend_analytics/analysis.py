"""The pipeline: raw lines in, enriched lines out (cleaned-up vendor, category, review flag, contract status)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .classify import SpendClassifier, keyword_classify, split_label
from .contracts import contract_status
from .data import SpendData
from .vendors import MatchConfig, VendorMatch, clean_up_summary, match_vendors

UNCLASSIFIED = "Unclassified"


@dataclass
class SpendAnalysis:
    """What ``analyze`` returns.

    ``lines`` is the input with these columns added or filled in:

    ``vendor``, ``vendor_id``             the cleaned-up vendor (the name as typed stays in ``vendor_name``)
    ``category``, ``subcategory``         the label where the line had one, the classifier's choice otherwise
    ``category_label``, ``subcategory_label``   the labels exactly as supplied
    ``category_source``                   ``label``, ``model``, ``keyword rules`` or ``none``
    ``confidence``, ``second_choice``     the classifier's confidence and runner-up (model lines only)
    ``needs_review``                      True when the category should be checked by a person
    ``contract_status``, ``contracted_vendor``   see ``contracts.contract_status``
    """

    data: SpendData
    lines: pd.DataFrame
    vendors: VendorMatch
    classifier: SpendClassifier | None
    notes: list[str] = field(default_factory=list)
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def total_spend(self) -> float:
        """Total spend over all lines."""
        return float(self.lines["amount"].sum())

    def review_queue(self, top: int | None = None) -> pd.DataFrame:
        """The lines whose category a person should check, largest amounts first, with the suggestion."""
        cols = ["line_id", "po_date", "vendor", "description", "amount", "category", "subcategory", "confidence", "second_choice", "category_source"]
        queue = self.lines.loc[self.lines["needs_review"], cols].sort_values("amount", ascending=False).reset_index(drop=True)
        queue = queue.rename(columns={"category": "suggested_category", "subcategory": "suggested_subcategory"})
        return queue if top is None else queue.head(top)

    def classification_summary(self) -> dict:
        """How the lines got their category, in lines and in spend."""
        ln = self.lines
        total = float(ln["amount"].sum())
        model = ln["category_source"] == "model"
        review = ln["needs_review"]
        return {"lines": int(len(ln)), "labelled_lines": int((ln["category_source"] == "label").sum()),
                "model_lines": int(model.sum()), "auto_accepted_lines": int((model & ~review).sum()), "review_lines": int(review.sum()),
                "review_share_of_model_lines": float(review[model].mean()) if model.any() else 0.0,
                "review_spend": float(ln.loc[review, "amount"].sum()), "review_spend_share": float(ln.loc[review, "amount"].sum() / total) if total else 0.0,
                "threshold": None if self.classifier is None else self.classifier.threshold_}

    def headline(self) -> str:
        """One sentence on what was analysed."""
        ln, v = self.lines, clean_up_summary(self.vendors)
        months = ln["month"].nunique()
        return (f"${ln['amount'].sum():,.0f} of spend on {len(ln):,} lines over {months} months, {ln['month'].min():%B %Y} to "
                f"{ln['month'].max():%B %Y}: {v['spellings']:,} vendor names cleaned up to {v['vendors']:,} vendors in "
                f"{ln['category'].nunique()} categories.")


def analyze(data: SpendData, match_config: MatchConfig | None = None, classifier: SpendClassifier | None = None,
            decisions: pd.DataFrame | None = None, threshold: float | None = None) -> SpendAnalysis:
    """Run the whole pipeline on validated data.

    1. Vendor clean-up (``match_vendors``; ``decisions`` are reviewed pairs to apply).
    2. Classification: lines with a label keep it; the rest are classified by ``classifier`` (fitted here on
       the labelled lines when not supplied) and flagged for review under its confidence ``threshold``. With
       no labelled lines at all, the built-in keyword rules are used and lines without a keyword hit are
       flagged; the result is rough and says so in ``notes``.
    3. Contract status of every line.
    """
    lines = data.lines.copy()
    notes: list[str] = []
    match = match_vendors(lines, match_config, decisions)
    names = match.names.set_index("vendor_name")
    lines["vendor"] = lines["vendor_name"].map(names["vendor"])
    lines["vendor_id"] = lines["vendor_name"].map(names["vendor_id"])

    lines["category_label"], lines["subcategory_label"] = lines["category"], lines["subcategory"]
    labelled = (lines["category"] != "").to_numpy()
    lines["category_source"] = np.where(labelled, "label", "none")
    lines["confidence"], lines["second_choice"], lines["needs_review"] = np.nan, "", False
    if not labelled.all():
        if classifier is None and labelled.any():
            try:
                classifier = SpendClassifier(threshold=threshold).fit(lines)
            except ValueError as exc:
                notes.append(f"No classifier could be fitted: {exc}.")
        todo = lines.index[~labelled]
        if classifier is not None:
            predicted = classifier.predict(lines.loc[todo], threshold)
            lines.loc[todo, "category"] = predicted["category"].to_numpy()
            lines.loc[todo, "subcategory"] = predicted["subcategory"].to_numpy()
            lines.loc[todo, "confidence"] = predicted["confidence"].to_numpy()
            lines.loc[todo, "second_choice"] = predicted["second_choice"].to_numpy()
            lines.loc[todo, "needs_review"] = predicted["needs_review"].to_numpy()
            lines.loc[todo, "category_source"] = "model"
        else:
            guess = keyword_classify(lines.loc[todo, "description"], default=UNCLASSIFIED)
            parts = split_label(guess["label"])
            lines.loc[todo, "category"] = parts["category"].to_numpy()
            lines.loc[todo, "subcategory"] = parts["subcategory"].to_numpy()
            lines.loc[todo, "needs_review"] = (guess["hits"] == 0).to_numpy()
            lines.loc[todo, "category_source"] = np.where(guess["hits"] > 0, "keyword rules", "none")
            notes.append("There were too few labelled lines to learn from, so unlabelled lines were classified with the built-in example "
                         "keyword rules. Expect many mistakes; label a few hundred lines to do better.")
    status = contract_status(lines, data.contracts, match)
    lines["contract_status"], lines["contracted_vendor"] = status["contract_status"], status["contracted_vendor"]
    return SpendAnalysis(data, lines, match, classifier, notes)
