"""Spend classification: put each line into the category tree from its free-text description.

The classifier is a TF-IDF representation of the description (whole words and letter groups, so that
"brg" and "bearing" or a mistyped word still share features) fed to a linear model: a logistic regression
per subcategory, fitted by stochastic gradient descent. The cleaned-up vendor is added as one more input
when the lines carry it, because who was paid says a lot about what was bought. It learns from lines that
already carry a category and subcategory.

Honest use needs two things, both built in:

* **A split by time.** The most recent labelled months are held out, the model is fitted on the months before
  them, and its accuracy is measured on the held-out months. Only then is it refitted on everything.
* **A review queue.** Every prediction has a confidence. Lines under the threshold are not accepted
  automatically; they go to a person, largest amounts first. The threshold is picked on the held-out months
  as the lowest one at which the accepted lines reach the target accuracy.
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .taxonomy import KEYWORDS, PARENT
from .vendors import normalize_name

SEPARATOR = " > "
MODEL_NAME = "TF-IDF + linear model"
_LONG_NUMBER = re.compile(r"\d{4,}")


def leaf_label(category: pd.Series, subcategory: pd.Series) -> pd.Series:
    """One label per line: ``category > subcategory`` (or just the category when there is no subcategory)."""
    category, subcategory = category.astype(str), subcategory.astype(str)
    return (category + SEPARATOR + subcategory).where(subcategory != "", category)


def split_label(labels: pd.Series) -> pd.DataFrame:
    """The reverse of ``leaf_label``: a table with ``category`` and ``subcategory``."""
    parts = labels.astype(str).str.split(SEPARATOR, n=1, expand=True, regex=False)
    if parts.shape[1] == 1:
        parts[1] = ""
    return pd.DataFrame({"category": parts[0].to_numpy(), "subcategory": parts[1].fillna("").to_numpy()}, index=labels.index)


def clean_text(descriptions: pd.Series) -> pd.Series:
    """Lower-case descriptions with long numbers (order, invoice and quote numbers) replaced by a placeholder."""
    return descriptions.astype(str).str.lower().map(lambda s: _LONG_NUMBER.sub(" 0000 ", s))


def scores(truth: pd.Series, predicted: pd.Series, amount: pd.Series | None = None) -> dict:
    """Accuracy, macro F1 over the labels that occur in ``truth``, accuracy at the category level, and (given
    ``amount``) the share of spend classified correctly."""
    truth, predicted = truth.astype(str).reset_index(drop=True), predicted.astype(str).reset_index(drop=True)
    correct = truth == predicted
    top = truth.str.split(SEPARATOR, regex=False).str[0] == predicted.str.split(SEPARATOR, regex=False).str[0]
    out = {"lines": int(len(truth)), "accuracy": float(correct.mean()) if len(truth) else float("nan"),
           "macro_f1": float(f1_score(truth, predicted, labels=sorted(truth.unique()), average="macro", zero_division=0)) if len(truth) else float("nan"),
           "category_accuracy": float(top.mean()) if len(truth) else float("nan")}
    if amount is not None:
        amount = pd.Series(np.asarray(amount, dtype=float))
        out["spend_accuracy"] = float(amount[correct].sum() / amount.sum()) if amount.sum() > 0 else float("nan")
    return out


def keyword_classify(descriptions: pd.Series, keywords: dict[str, list[str]] | None = None, parent: dict[str, str] | None = None,
                     default: str = "") -> pd.DataFrame:
    """The keyword baseline: each line goes to the subcategory with the most keyword hits.

    Returns ``label`` (``category > subcategory``) and ``hits``. Ties go to the subcategory listed first; a
    line with no hit gets ``default`` and 0 hits. With no arguments the built-in example keywords are used.
    """
    keywords = KEYWORDS if keywords is None else keywords
    parent = PARENT if parent is None else parent
    text = descriptions.astype(str).str.lower()
    names = list(keywords)
    counts = np.zeros((len(text), len(names)), dtype=int)
    for j, name in enumerate(names):
        pattern = r"(?<![a-z0-9])(?:" + "|".join(re.escape(k.lower()) for k in sorted(keywords[name], key=len, reverse=True)) + r")(?![a-z0-9])"
        counts[:, j] = text.str.count(pattern).to_numpy()
    best = counts.argmax(axis=1)
    hits = counts.max(axis=1) if len(names) else np.zeros(len(text), dtype=int)
    labels = np.array([f"{parent[n]}{SEPARATOR}{n}" if n in parent else n for n in names], dtype=object)
    label = np.where(hits > 0, labels[best], default) if len(names) else np.full(len(text), default, dtype=object)
    return pd.DataFrame({"label": label, "hits": hits}, index=descriptions.index)


def review_tradeoff(truth: pd.Series, predicted: pd.Series, confidence: pd.Series, thresholds=None) -> pd.DataFrame:
    """What each confidence threshold would mean: the share of lines accepted automatically and how accurate
    they are, against the share sent to review and how often the model's suggestion there is right."""
    thresholds = np.round(np.arange(0.30, 0.96, 0.05), 2) if thresholds is None else thresholds
    correct = (truth.astype(str).to_numpy() == predicted.astype(str).to_numpy())
    confidence = np.asarray(confidence, dtype=float)
    rows = []
    for t in thresholds:
        auto = confidence >= t
        rows.append({"threshold": float(t), "auto_share": float(auto.mean()), "auto_accuracy": float(correct[auto].mean()) if auto.any() else np.nan,
                     "review_share": float((~auto).mean()), "review_accuracy": float(correct[~auto].mean()) if (~auto).any() else np.nan})
    return pd.DataFrame(rows)


class SpendClassifier:
    """Category and subcategory from the line description, with a confidence and a review threshold.

    ``target_accuracy``    the accuracy the automatically accepted lines should reach on the held-out months;
                           the threshold is the lowest confidence that achieves it
    ``validation_months``  how many of the most recent labelled months are held out to measure accuracy and
                           pick the threshold
    ``threshold``          set a number to skip the search and use it as the review threshold
    ``use_vendor``         also learn from the ``vendor`` column (the cleaned-up vendor) when the lines have one
    ``alpha``, ``epochs``  regularisation strength and passes over the data of the logistic regression

    After ``fit``: ``threshold_`` (the review threshold), ``validation_`` (accuracy on the held-out months
    against the majority-class and keyword baselines), ``tradeoff_`` (accuracy and review share by threshold),
    ``split_`` (the dates used) and ``classes_``.
    """

    def __init__(self, target_accuracy: float = 0.95, validation_months: int = 3, threshold: float | None = None, use_vendor: bool = True,
                 alpha: float = 2e-5, epochs: int = 15):
        self.target_accuracy, self.validation_months, self.threshold = target_accuracy, validation_months, threshold
        self.use_vendor, self.alpha, self.epochs = use_vendor, alpha, epochs

    def _pipeline(self) -> Pipeline:
        steps = [
            ("words", TfidfVectorizer(analyzer="word", token_pattern=r"[a-z0-9][a-z0-9/\.\-]*", ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
            ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, sublinear_tf=True), "text"),
        ]
        if self.uses_vendor_:
            steps.append(("vendor", OneHotEncoder(handle_unknown="ignore"), ["vendor"]))
        model = SGDClassifier(loss="log_loss", alpha=self.alpha, max_iter=self.epochs, tol=None, random_state=0, n_jobs=-1)
        return Pipeline([("features", ColumnTransformer(steps)), ("model", model)])

    def _inputs(self, lines: pd.DataFrame) -> pd.DataFrame:
        """What the model reads: the cleaned description and, when used, the vendor's clean-up key."""
        vendor = lines["vendor"].astype(str).map(normalize_name) if (self.uses_vendor_ and "vendor" in lines.columns) else ""
        return pd.DataFrame({"text": clean_text(lines["description"]), "vendor": vendor}, index=lines.index)

    @staticmethod
    def labelled(lines: pd.DataFrame) -> pd.DataFrame:
        """The lines that carry a category to learn from."""
        return lines[lines["category"].astype(str) != ""]

    def fit(self, lines: pd.DataFrame, until=None) -> "SpendClassifier":
        """Fit on the labelled lines (``description``, ``category``, ``subcategory``, ``po_date``, and ``vendor``
        when present), optionally only those dated up to ``until``. Lines after the training period are never used."""
        for c in ("description", "category", "po_date"):
            if c not in lines.columns:
                raise ValueError(f"lines needs a '{c}' column")
        train = self.labelled(lines)
        if until is not None:
            train = train[train["po_date"] <= pd.Timestamp(until)]
        subcategory = train["subcategory"] if "subcategory" in train.columns else pd.Series("", index=train.index)
        label = leaf_label(train["category"], subcategory)
        if len(train) < 50 or label.nunique() < 2:
            raise ValueError("The classifier needs at least 50 labelled lines in at least two categories")
        self.uses_vendor_ = bool(self.use_vendor and "vendor" in train.columns)
        text = self._inputs(train)
        month = train["po_date"].dt.to_period("M")
        months = np.sort(month.unique())
        self.split_ = {"train_from": train["po_date"].min(), "train_until": train["po_date"].max(), "train_lines": int(len(train)),
                       "validation_from": None, "validation_lines": 0}
        self.validation_, self.tradeoff_ = None, None
        threshold = self.threshold
        if len(months) > self.validation_months >= 1:
            held = month.isin(months[-self.validation_months:]).to_numpy()
            if label[~held].nunique() >= 2 and held.sum() >= 20:
                early = self._pipeline().fit(text[~held], label[~held])
                proba = early.predict_proba(text[held])
                predicted = pd.Series(early.classes_[proba.argmax(axis=1)], index=label[held].index)
                confidence = proba.max(axis=1)
                majority = label[~held].mode().iloc[0]
                keyword = keyword_classify(train.loc[held, "description"], default=majority)["label"]
                amount = train.loc[held, "amount"] if "amount" in train.columns else None
                rows = [("Majority class", pd.Series(majority, index=label[held].index)), ("Keyword rules", keyword), (MODEL_NAME, predicted)]
                self.validation_ = pd.DataFrame([{"method": name, **scores(label[held], p, amount)} for name, p in rows])
                self.tradeoff_ = review_tradeoff(label[held], predicted, confidence)
                self.split_.update(validation_from=train.loc[held, "po_date"].min(), validation_lines=int(held.sum()),
                                   fit_until=train.loc[~held, "po_date"].max())
                if threshold is None:
                    ok = self.tradeoff_[self.tradeoff_["auto_accuracy"] >= self.target_accuracy]
                    threshold = float(ok["threshold"].min()) if len(ok) else float(self.tradeoff_["threshold"].max())
        self.threshold_ = 0.6 if threshold is None else float(threshold)
        self.pipeline_ = self._pipeline().fit(text, label)
        self.classes_ = list(self.pipeline_.classes_)
        self.majority_ = label.mode().iloc[0]
        self.train_ids_ = train["line_id"].tolist() if "line_id" in train.columns else None
        return self

    def predict(self, lines: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        """For each line: the predicted ``category`` and ``subcategory``, the ``confidence`` (the model's
        probability for its choice; zero when neither the description nor the vendor contains anything seen
        in training), the ``second_choice`` and ``needs_review`` (confidence under the threshold)."""
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("Call fit before predict")
        threshold = self.threshold_ if threshold is None else threshold
        if len(lines) == 0:
            return pd.DataFrame(columns=["label", "category", "subcategory", "confidence", "second_choice", "needs_review"])
        features = self.pipeline_[:-1].transform(self._inputs(lines))
        proba = self.pipeline_[-1].predict_proba(features)
        order = np.argsort(-proba, axis=1)[:, :2]
        classes = np.asarray(self.classes_, dtype=object)
        label = pd.Series(classes[order[:, 0]], index=lines.index)
        out = split_label(label)
        out.insert(0, "label", label)
        known = np.asarray((features != 0).sum(axis=1)).ravel() > 0  # nothing the model has seen before: no confidence at all
        out["confidence"] = np.where(known, proba[np.arange(len(proba)), order[:, 0]], 0.0).round(4)
        out["second_choice"] = classes[order[:, 1]]
        out["needs_review"] = out["confidence"] < threshold
        return out

    def save(self, path) -> Path:
        """Save the fitted classifier (a pickle: only load files you created yourself)."""
        path = Path(path)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path) -> "SpendClassifier":
        """Load a classifier written by ``save``."""
        try:
            model = joblib.load(path)
        except FileNotFoundError:
            raise
        except Exception as exc:  # anything that is not a readable pickle
            raise ValueError(f"{path} is not a saved classifier") from exc
        if not isinstance(model, SpendClassifier):
            raise ValueError(f"{path} does not hold a SpendClassifier")
        return model
