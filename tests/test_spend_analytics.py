import numpy as np
import pandas as pd
import pytest

import spend_analytics as sa
from spend_analytics import evaluate as ev
from spend_analytics.classify import MODEL_NAME, scores
from spend_analytics.cli import main
from spend_analytics.contracts import CHECK, NONE, OFF, ON
from spend_analytics.data import extract
from spend_analytics.vendors import edit_distance


@pytest.fixture(scope="module")
def data():
    return sa.generate_sample_data()


@pytest.fixture(scope="module")
def analysis(data):
    return sa.analyze(data)


def po_lines(rows, **defaults):
    """Hand-made lines: each row is a dict; missing fields get simple defaults and a line_id."""
    base = {"po_date": "2025-01-15", "vendor_name": "Vendor A", "description": "widget", "quantity": 1, "unit_price": 100.0, **defaults}
    return pd.DataFrame([{"line_id": f"T{i + 1:03d}", **base, **row} for i, row in enumerate(rows)])


def by_vendor(spend_and_lines, **columns):
    """Lines for the cube functions: ``{vendor: (total spend, number of lines)}`` split evenly."""
    rows = [{"vendor": v, "amount": spend / n, **{k: col[v] for k, col in columns.items()}} for v, (spend, n) in spend_and_lines.items() for _ in range(n)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- data
def test_sample_data_is_reproducible_and_sensible(data):
    again = sa.generate_sample_data()
    for name in ("lines", "contracts", "truth"):
        pd.testing.assert_frame_equal(getattr(data, name), getattr(again, name))
    small = dict(months=3, lines_per_month=150, labelled_months=2)
    assert not sa.generate_sample_data(seed=8, **small).lines.equals(sa.generate_sample_data(seed=9, **small).lines)  # another seed, other data
    ln, truth = data.lines, data.truth
    assert 14_000 < len(ln) < 20_000 and len(data.months) == 24 and ln["line_id"].is_unique
    assert (truth["line_id"] == ln["line_id"]).all()
    assert 250 < truth["true_vendor_id"].nunique() < 450 and ln["vendor_name"].nunique() > 1.8 * truth["true_vendor_id"].nunique()
    assert set(truth["true_category"]) == set(sa.TAXONOMY) and set(truth["true_subcategory"]) == {s for subs in sa.TAXONOMY.values() for s in subs}
    np.testing.assert_allclose(ln["amount"], (ln["quantity"] * ln["unit_price"]).round(2))
    # The first 18 months carry labels, about 3% of them wrong; the last 6 are unlabelled.
    labelled = ln["category"] != ""
    assert (labelled == (ln["month"] < data.months[18])).all() and data.has_labels
    wrong = (ln["subcategory"] != truth["true_subcategory"])[labelled].mean()
    assert 0.015 < wrong < 0.05
    # Every spelling belongs to one true vendor, so the truth about names is unambiguous.
    assert (truth.groupby(ln["vendor_name"])["true_vendor_id"].nunique() == 1).all()
    assert 0.04 < truth["true_off_contract"].mean() < 0.30 and truth["true_premium_amount"].sum() > 100_000
    assert 0.03 < truth["vague_description"].mean() < 0.07 and 3 <= truth["uom_error"].sum() < 60
    assert 10 <= len(data.contracts) <= 20 and data.contracts["end_date"].notna().sum() >= 1
    # Only item-based subcategories carry item numbers, and one line in ten of those is missing its number.
    assert 0.35 < (ln["item_id"] != "").mean() < 0.65


def test_validation_reports_problems():
    good = sa.validate_data(po_lines([{"quantity": 3, "unit_price": 2.5}, {"po_date": "2025-02-03", "business_unit": "Plant"}]))
    assert list(good.lines["amount"]) == [7.5, 100.0] and list(good.lines["business_unit"]) == ["Unassigned", "Plant"]
    assert list(good.lines["month"]) == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")]
    assert good.contracts.empty and good.truth is None and not good.has_labels and good.total_spend == 107.5
    with pytest.raises(sa.SchemaError, match="Missing required column.*unit_price"):
        sa.validate_data(po_lines([{}]).drop(columns="unit_price"))
    bad = po_lines([{}, {"po_date": "not a date"}, {"quantity": -2}, {"vendor_name": " "}, {"unit_price": "abc"}])
    bad.loc[1, "line_id"] = bad.loc[0, "line_id"]
    with pytest.raises(sa.SchemaError) as err:
        sa.validate_data(bad)
    for part in ("1 blank or duplicate line_id", "1 line(s) with an unreadable po_date", "1 line(s) with no vendor_name",
                 "1 line(s) where quantity is not a number above zero", "1 line(s) where unit_price is not a number"):
        assert part in str(err.value)
    with pytest.raises(sa.SchemaError, match="subcategory but no category"):
        sa.validate_data(po_lines([{"subcategory": "Boxes"}]))
    contract = pd.DataFrame([{"category": "Packaging", "vendor_name": "Boxco", "start_date": "2025-06-01", "end_date": "2025-01-01"}])
    with pytest.raises(sa.SchemaError, match="end before they start"):
        sa.validate_data(po_lines([{}]), contract)
    with pytest.raises(sa.SchemaError, match="Missing required column.*vendor_name"):
        sa.validate_data(po_lines([{}]), contract.drop(columns="vendor_name"))


def test_save_and_load_round_trip(tmp_path, data):
    small = extract(data, 400, seed=1)
    assert len(small.lines) == 400 and (small.truth["line_id"] == small.lines["line_id"]).all() and extract(data, 10**6) is data
    loaded = sa.load_data(sa.save_data(small, tmp_path / "d"))
    pd.testing.assert_frame_equal(loaded.lines, small.lines, check_dtype=False)
    pd.testing.assert_frame_equal(loaded.truth, small.truth, check_dtype=False)
    assert len(loaded.contracts) == len(small.contracts) and loaded.contracts["end_date"].isna().sum() == small.contracts["end_date"].isna().sum()
    only_lines = sa.load_data(tmp_path / "d" / "po_lines.csv")  # a single CSV works too
    assert len(only_lines.lines) == 400 and only_lines.contracts.empty and only_lines.truth is None
    with pytest.raises(FileNotFoundError):
        sa.load_data(tmp_path / "nowhere")


# ------------------------------------------------------------------ vendors
def test_normalize_name_by_hand():
    cases = {
        "ACME Supply Co.": "acme supply",
        "Acme Supplies Company, LLC": "acme supply",
        "The ACME SUPPLY CO - Plant 2": "acme supply",
        "Acme Supply (Remit To)": "acme supply",
        "ACME SUPPLY CO #12": "acme supply",
        "Acme Supply c/o AP Dept": "acme supply",
        "  acme   supply,inc ": "acme supply",
        "Smith & Jones Mfg. Inc": "smith jones manufacturing",
        "Smith and Jones Manufacturing, Incorporated": "smith jones manufacturing",
        "A.B.C. Intl Svcs L.L.C.": "abc international service",
        "Café Olé Ltd": "cafe ole",
        "Delta Tools - North West Division": "delta tool",
        "Delta Tools - Fabrication": "delta tool fabrication",  # not a branch note: kept
        "Co-Op Dairy": "co op dairy",
        "LLC": "llc",  # nothing left to strip
    }
    for raw, key in cases.items():
        assert sa.normalize_name(raw) == key, raw


def test_name_similarity_rules_by_hand():
    assert sa.name_similarity("acme supply", "acme supply") == (1.0, "same after clean-up")
    assert sa.name_similarity("north star tool", "northstar tool") == (0.97, "same letters, different spacing")
    assert sa.name_similarity("acme supply", "acme suply") == (0.95, "one-letter difference")
    assert sa.name_similarity("acmee supply", "acme supply") == (0.95, "one-letter difference in the leading word")
    assert sa.name_similarity("bcmee supply", "acmee supply") == (0.88, "leading words differ in the first letter")
    assert sa.name_similarity("acme frt line", "acme freight line") == (0.93, "one word abbreviated")
    assert sa.name_similarity("acme industri", "acme industrial supply") == (0.93, "cut-off or shortened name")
    assert sa.name_similarity("wintergreen logistics", "wyntergrean logistics") == (0.90, "two-letter difference")
    score, reason = sa.name_similarity("acme tooling", "apex supply")
    assert score < 0.6 and reason == "similar name"
    # Same descriptor, different leading word: marked down, so it does not even reach the review list.
    assert sa.name_similarity("harlow industrial supply", "marden industrial supply")[0] < 0.8
    assert edit_distance("abc", "abc") == 0 and edit_distance("abcd", "abdc") == 1 and edit_distance("supply", "suply") == 1
    assert edit_distance("kitten", "sitting") == 3 and edit_distance("a", "abcdefgh") == 3  # capped at limit + 1


VENDOR_LINES = [("Acme Supply Co.", 10), ("ACME SUPPLY COMPANY LLC", 4), ("Acme Suply Co", 1), ("Acme Supply Co - Plant 2", 2), ("ACME SUPPLY C", 1),
                ("Apex Supply Co.", 8), ("Acme Tooling Inc", 5), ("Bolt & Nut Depot", 3), ("Bolt and Nut Depot Inc.", 3),
                ("Zenith Freight Lines", 6), ("Zenith Frt Lines", 2), ("Zenithh Freight Lines", 1), ("Zenyth Freight Lines", 5)]


def vendor_lines():
    return pd.DataFrame([{"vendor_name": name, "amount": 100.0} for name, n in VENDOR_LINES for _ in range(n)])


def test_matching_groups_spellings_and_keeps_different_vendors_apart():
    match = sa.match_vendors(vendor_lines())
    groups = match.groups.set_index("vendor")
    assert set(groups.index) == {"Acme Supply Co.", "Apex Supply Co.", "Acme Tooling Inc", "Bolt & Nut Depot", "Zenith Freight Lines",
                                 "Zenyth Freight Lines"}
    assert groups.loc["Acme Supply Co.", ["spellings", "lines", "spend"]].tolist() == [5, 18, 1800.0]
    assert groups.loc["Zenith Freight Lines", "spellings"] == 3 and groups.loc["Bolt & Nut Depot", "lines"] == 6
    names = match.names.set_index("vendor_name")
    assert names.loc["Acme Supply Co.", ["match_type", "confidence"]].tolist() == ["exact", 1.0]
    assert names.loc["ACME SUPPLY COMPANY LLC", ["match_type", "confidence"]].tolist() == ["same after clean-up", 1.0]
    assert names.loc["Acme Suply Co", ["match_type", "confidence"]].tolist() == ["one-letter difference", 0.95]
    assert names.loc["ACME SUPPLY C", ["match_type", "confidence"]].tolist() == ["cut-off or shortened name", 0.93]
    assert names.loc["Zenith Frt Lines", "match_type"] == "one word abbreviated"
    assert names.loc["Zenithh Freight Lines", "match_type"] == "one-letter difference in the leading word"  # a rare spelling: merged
    # Two spellings one letter apart, both in regular use, may be two vendors: listed for review, not merged.
    assert len(match.review) == 1
    pair = match.review.iloc[0]
    assert {pair["name_a"], pair["name_b"]} == {"Zenith Freight Lines", "Zenyth Freight Lines"} and "both spellings in regular use" in pair["reason"]
    assert pair["combined_spend"] == 1400.0
    # Names that share a word but are clearly different vendors are neither merged nor listed.
    assert names.loc["Apex Supply Co.", "vendor"] == "Apex Supply Co." and names.loc["Acme Tooling Inc", "vendor"] == "Acme Tooling Inc"
    assert sa.clean_up_summary(match) == {"spellings": 13, "vendors": 6, "merged_spellings": 7, "by_clean_up_key": 3, "by_rule": 4,
                                          "vendors_with_variants": 3, "review_pairs": 1}
    # New names are resolved by their clean-up key; an unknown name stays as it is.
    assert match.resolve("ACME SUPPLY, CO") == "Acme Supply Co." and match.resolve("Apex Supply Company") == "Apex Supply Co."
    assert match.resolve("Never Seen Ltd") == "Never Seen Ltd"


def test_review_decisions_are_applied():
    lines = vendor_lines()
    merged = sa.match_vendors(lines, decisions=pd.DataFrame([{"name_a": "Zenith Freight Lines", "name_b": "Zenyth Freight Lines", "decision": "merge"}]))
    assert len(merged.groups) == 5 and merged.review.empty
    assert merged.names.set_index("vendor_name").loc["Zenyth Freight Lines", ["vendor", "match_type"]].tolist() == ["Zenith Freight Lines", "reviewed"]
    apart = sa.match_vendors(lines, decisions=pd.DataFrame([
        {"name_a": "Zenith Freight Lines", "name_b": "Zenyth Freight Lines", "decision": "separate"},
        {"name_a": "Acme Supply Co.", "name_b": "Acme Suply Co", "decision": "separate"}]))
    assert len(apart.groups) == 7 and apart.review.empty  # the typo is now its own vendor, and nothing is left to review
    assert apart.names.set_index("vendor_name").loc["Acme Suply Co", "vendor"] == "Acme Suply Co"
    with pytest.raises(ValueError, match="decisions needs"):
        sa.match_vendors(lines, decisions=pd.DataFrame([{"name_a": "x"}]))
    # A stricter setting sends rule-based merges to review instead.
    strict = sa.match_vendors(lines, sa.MatchConfig(auto_threshold=0.99))
    assert len(strict.groups) > 6 and len(strict.review) > 1


def test_matching_on_the_sample_beats_exact_matching(data, analysis):
    table = ev.vendor_matching(data, analysis.vendors).set_index("method")
    exact, key, auto = table.loc["Exact string match"], table.loc["Clean-up key"], table.loc["Clean-up key + rules (automatic)"]
    reviewed = table.loc["... + review list answered correctly"]
    assert exact["pair_recall"] == 0 and table.loc["Ignoring case and spacing", "pair_precision"] == 1.0 and key["pair_precision"] > 0.98
    assert auto["pair_precision"] > 0.95 and auto["pair_recall"] > 0.8 and auto["pair_recall"] > key["pair_recall"] + 0.25
    assert reviewed["pair_recall"] > 0.97 and reviewed["pair_recall"] > auto["pair_recall"] and reviewed["pair_precision"] > 0.95
    true_vendors = data.truth["true_vendor_id"].nunique()
    assert abs(auto["groups"] - true_vendors) < abs(key["groups"] - true_vendors) < abs(exact["groups"] - true_vendors)
    assert auto["vendors_exact"] > key["vendors_exact"] > exact["vendors_exact"]
    review = ev.review_list_quality(data, analysis.vendors)
    assert 10 < len(review) < 150 and review["same_vendor"].mean() > 0.5  # a short list, mostly real duplicates


# ----------------------------------------------------------- classification
def test_keyword_rules_and_scores_by_hand():
    text = pd.Series(["Hex cap screw M8 with flat washer", "LTL freight 2 pallets", "something else entirely", "COPY PAPER case"])
    out = sa.keyword_classify(text, default="?")
    assert out["label"].tolist() == ["MRO > Fasteners", "Freight & Logistics > LTL", "?", "Office & Admin > Office Supplies"]
    assert out["hits"].tolist() == [2, 1, 0, 1]  # "pallets" is not the keyword "pallet": whole words only
    own = sa.keyword_classify(pd.Series(["apple and pear", "leek", "apple leek"]), {"Fruit": ["apple", "pear"], "Veg": ["leek"]}, parent={})
    assert own["label"].tolist() == ["Fruit", "Veg", "Fruit"]  # a tie goes to the first listed
    s = scores(pd.Series(["a > x", "a > y", "b > z", "b > z"]), pd.Series(["a > x", "a > x", "b > z", "c > w"]), pd.Series([10, 20, 30, 40]))
    assert s["accuracy"] == 0.5 and s["category_accuracy"] == 0.75 and s["spend_accuracy"] == pytest.approx(0.4)
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0 + 2 / 3) / 3)  # over the three labels that occur in the truth
    assert sa.leaf_label(pd.Series(["MRO", "IT"]), pd.Series(["Fasteners", ""])).tolist() == ["MRO > Fasteners", "IT"]
    trade = sa.review_tradeoff(pd.Series(["a", "a", "b", "b"]), pd.Series(["a", "b", "b", "b"]), pd.Series([0.9, 0.4, 0.8, 0.6]), [0.5, 0.85])
    assert trade["auto_share"].tolist() == [0.75, 0.25] and trade["auto_accuracy"].tolist() == [1.0, 1.0]
    assert trade["review_accuracy"].tolist() == [0.0, pytest.approx(2 / 3)]


def dated(lines):
    return lines.assign(po_date=pd.to_datetime(lines["po_date"]))


def small_training_set():
    """Six months of two vendors: a steel mill and a law firm, each with one line a month that says nothing."""
    rows = []
    for m in range(1, 7):
        for k in range(8):
            rows.append({"po_date": f"2025-{m:02d}-{k + 1:02d}", "description": f"hot rolled steel sheet {k} ga", "vendor": "Ironworks",
                         "category": "Raw Materials", "subcategory": "Steel"})
            rows.append({"po_date": f"2025-{m:02d}-{k + 10:02d}", "description": f"legal services contract review {k}", "vendor": "Law Firm",
                         "category": "Professional Services", "subcategory": "Legal"})
        rows.append({"po_date": f"2025-{m:02d}-20", "description": "misc charges", "vendor": "Ironworks", "category": "Raw Materials", "subcategory": "Steel"})
        rows.append({"po_date": f"2025-{m:02d}-21", "description": "misc charges", "vendor": "Law Firm", "category": "Professional Services",
                     "subcategory": "Legal"})
    return dated(po_lines(rows))


def test_classifier_on_a_small_example(tmp_path):
    train = small_training_set()
    automatic = sa.SpendClassifier().fit(train)
    assert automatic.classes_ == ["Professional Services > Legal", "Raw Materials > Steel"] and automatic.uses_vendor_
    assert automatic.split_["validation_lines"] == 54 and automatic.split_["fit_until"] < automatic.split_["validation_from"]  # the last 3 of 6 months
    assert automatic.validation_.set_index("method").loc[MODEL_NAME, "accuracy"] == 1.0
    assert automatic.threshold_ == 0.3  # everything held out was right, so the lowest threshold on the grid already meets the target
    model = sa.SpendClassifier(threshold=0.8).fit(train)
    new = dated(po_lines([{"description": "STEEL SHT 10 GA", "vendor": "Somebody New"}, {"description": "contract review legal", "vendor": "Somebody New"},
                          {"description": "misc charges", "vendor": "Law Firm"}, {"description": "misc charges", "vendor": "Ironworks"},
                          {"description": "zzz qqq", "vendor": "Nobody"}]))
    out = model.predict(new)
    assert out["subcategory"].tolist()[:4] == ["Steel", "Legal", "Legal", "Steel"]  # the two "misc charges" are told apart by the vendor
    assert out["category"].tolist()[:2] == ["Raw Materials", "Professional Services"]
    assert out["confidence"].between(0, 1).all() and out["confidence"].iloc[0] > 0.8 and not out["needs_review"].iloc[0]
    assert out["confidence"].iloc[4] == 0 and bool(out["needs_review"].iloc[4])  # nothing the model has seen: a person should look
    assert model.predict(new, threshold=1.01)["needs_review"].all()  # a threshold nothing can reach
    plain = sa.SpendClassifier(use_vendor=False, threshold=0.8).fit(train)
    assert not plain.uses_vendor_ and plain.threshold_ == 0.8
    without = plain.predict(new)
    assert without["subcategory"].iloc[2] == without["subcategory"].iloc[3]  # without the vendor the two "misc charges" look the same
    again = sa.SpendClassifier.load(model.save(tmp_path / "m.joblib"))
    pd.testing.assert_frame_equal(again.predict(new), out)
    with pytest.raises(ValueError, match="at least 50 labelled lines"):
        sa.SpendClassifier().fit(train.head(30))
    with pytest.raises(RuntimeError, match="fit before predict"):
        sa.SpendClassifier().predict(new)


def test_classifier_beats_the_baselines_on_the_later_period(data, analysis):
    table = ev.classification(data, analysis).set_index("method")
    model, keyword, majority = table.loc[MODEL_NAME], table.loc["Keyword rules"], table.loc["Majority class"]
    assert model["lines"] == (data.lines["category"] == "").sum() > 3000
    assert majority["accuracy"] < 0.10 and majority["macro_f1"] < 0.01
    assert model["accuracy"] > 0.93 and model["accuracy"] > keyword["accuracy"] + 0.15 > majority["accuracy"] + 0.4
    assert model["macro_f1"] > keyword["macro_f1"] + 0.1 and model["category_accuracy"] >= model["accuracy"]
    # The same comparison on the held-out labelled months, which needs no answer key.
    held = analysis.classifier.validation_.set_index("method")
    assert held.loc[MODEL_NAME, "accuracy"] > held.loc["Keyword rules", "accuracy"] + 0.15 > held.loc["Majority class", "accuracy"] + 0.4


def test_classifier_respects_the_time_split(data, analysis):
    lines, model = analysis.lines, analysis.classifier
    dates = lines.set_index("line_id")["po_date"]
    trained = dates[model.train_ids_]
    first_unlabelled = lines.loc[lines["category_label"] == "", "po_date"].min()
    assert trained.max() == model.split_["train_until"] < first_unlabelled  # no later line was trained on
    assert (lines.set_index("line_id").loc[model.train_ids_, "category_label"] != "").all()
    assert model.split_["fit_until"] < model.split_["validation_from"] <= model.split_["train_until"]
    assert model.split_["validation_from"] == pd.Timestamp("2025-10-01")  # the last three labelled months were held out
    # Fitting "until" a date ignores everything after it: later lines can be anything, the model is the same.
    early = lines[lines["po_date"] < "2025-07-01"].tail(5000)
    cutoff = pd.Timestamp("2025-03-31")
    scrambled = early.copy()
    later = scrambled["po_date"] > cutoff
    scrambled.loc[later, "description"] = "changed after the cutoff"
    scrambled.loc[later, ["category", "subcategory"]] = ["IT", "Telecom"]
    a = sa.SpendClassifier().fit(early, until=cutoff)
    b = sa.SpendClassifier().fit(scrambled, until=cutoff)
    assert a.split_["train_until"] <= cutoff and a.train_ids_ == b.train_ids_ and a.threshold_ == b.threshold_
    probe = lines[lines["category_label"] == ""].head(300)
    pd.testing.assert_frame_equal(a.predict(probe), b.predict(probe))


def test_review_queue_holds_the_doubtful_lines(data, analysis):
    quality = ev.review_queue_quality(data, analysis)
    assert quality["auto_accuracy"] > 0.95 and quality["auto_accuracy"] > quality["review_accuracy"] + 0.2
    assert 0 < quality["review_share"] < 0.2 and quality["threshold"] == analysis.classifier.threshold_
    trade = ev.classification_tradeoff(data, analysis)
    assert trade["auto_share"].is_monotonic_decreasing and trade["auto_accuracy"].iloc[-1] >= trade["auto_accuracy"].iloc[0]
    assert trade["review_share"].iloc[-1] > 0.5  # asking for near-certainty sends most lines to a person
    queue, lines = analysis.review_queue(), analysis.lines
    assert len(queue) == lines["needs_review"].sum() == analysis.classification_summary()["review_lines"]
    assert queue["amount"].is_monotonic_decreasing and (queue["category_source"] == "model").all()
    assert (queue["confidence"] < analysis.classifier.threshold_).all() and len(analysis.review_queue(top=5)) == 5
    assert not lines.loc[lines["category_source"] == "label", "needs_review"].any()


# ------------------------------------------------------- cube, Pareto, tail
SPEND = {"A": (500.0, 2), "B": (300.0, 1), "C": (100.0, 2), "D": (60.0, 3), "E": (40.0, 4)}
CATEGORY = {"A": "X", "B": "Y", "C": "X", "D": "Y", "E": "Y"}


def test_pareto_and_tail_by_hand():
    lines = by_vendor(SPEND, category=CATEGORY)
    table = sa.pareto(lines)
    assert table["vendor"].tolist() == list("ABCDE") and table["rank"].tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(table["share"], [0.5, 0.3, 0.1, 0.06, 0.04])
    np.testing.assert_allclose(table["cumulative_share"], [0.5, 0.8, 0.9, 0.96, 1.0])
    assert table["class"].tolist() == ["A", "A", "B", "B", "C"]  # A and B reach 80%; C and D take it to 95%
    assert sa.vendors_for_share(lines) == 2 and sa.vendors_for_share(lines, 0.5) == 1 and sa.vendors_for_share(lines, 0.81) == 3
    assert sa.vendors_for_share(lines, 1.0) == 5
    tail = sa.tail_spend(lines)
    assert (tail["vendors"], tail["head_vendors"], tail["tail_vendors"], tail["tail_lines"]) == (5, 2, 3, 9)
    assert tail["tail_spend"] == pytest.approx(200) and tail["tail_share"] == pytest.approx(0.2) and tail["tail_line_share"] == pytest.approx(0.75)
    assert tail["tail_average_line"] == pytest.approx(200 / 9) and tail["head_average_line"] == pytest.approx(800 / 3)
    where = sa.tail_by(lines, "category").set_index("category")
    assert where.loc["X", ["tail_spend", "tail_vendors", "tail_lines"]].tolist() == [100.0, 1, 2]
    assert where.loc["Y", ["tail_spend", "tail_vendors", "tail_lines"]].tolist() == [100.0, 2, 7]
    assert where.loc["X", "tail_share"] == pytest.approx(100 / 600) and where.loc["Y", "tail_share"] == pytest.approx(100 / 400)
    with pytest.raises(ValueError, match="between 0 and 1"):
        sa.pareto(lines, share=1.5)


def test_concentration_and_fragmentation_by_hand():
    assert sa.hhi([50, 30, 20]) == pytest.approx(3800) and sa.hhi([100]) == 10000 and sa.hhi([]) == 0 and sa.hhi([25] * 4) == pytest.approx(2500)
    lines = by_vendor(SPEND, category=CATEGORY, subcategory={v: "s" for v in SPEND})
    conc = sa.concentration(lines, "category").set_index("category")
    assert conc.loc["X", ["spend", "vendors", "top_vendor"]].tolist() == [600.0, 2, "A"]
    assert conc.loc["X", "top_share"] == pytest.approx(5 / 6) and conc.loc["X", "hhi"] == pytest.approx((25 + 1) / 36 * 10000)
    assert conc.loc["Y", "top_vendor"] == "B" and conc.loc["Y", "top3_share"] == pytest.approx(1.0) and conc.loc["Y", "top_share"] == pytest.approx(0.75)
    one = sa.fragmentation(lines, keep=1).set_index("category")
    # X: A 500, C 100 -> 100 (one sixth) sits outside the largest vendor. Y: B 300, D 60, E 40 -> 100 (a quarter) outside.
    assert one.loc["X", ["vendors", "top_vendor", "vendors_for_80", "spend_outside_top", "vendors_outside_top"]].tolist() == [2, "A", 1, 100.0, 1]
    assert one.loc["Y", ["vendors", "vendors_for_80", "spend_outside_top", "vendors_outside_top"]].tolist() == [3, 2, 100.0, 2]
    assert one.loc["X", "share_outside_top"] == pytest.approx(1 / 6) and one["candidate"].all()
    assert not sa.fragmentation(lines, keep=3)["candidate"].any()  # nobody has more than three vendors
    assert not sa.fragmentation(lines, keep=1, min_outside_share=0.2).set_index("category").loc["X", "candidate"]


def test_cube_reconciles_to_total_spend(analysis):
    lines = analysis.lines
    total = lines["amount"].sum()
    for dims in (["category"], ["category", "subcategory"], ["vendor"], ["category", "vendor", "business_unit", "month"], "site"):
        cube = sa.spend_cube(lines, dims)
        assert cube["spend"].sum() == pytest.approx(total) and cube["lines"].sum() == len(lines) and cube["share"].sum() == pytest.approx(1.0)
    full = sa.spend_cube(lines)  # category x vendor x business unit x month
    assert list(full.columns) == ["category", "vendor", "business_unit", "month", "spend", "lines", "share"] and len(full) > 5000
    one = full[(full["category"] == "MRO") & (full["month"] == pd.Timestamp("2025-03-01"))]
    assert one["spend"].sum() == pytest.approx(lines.loc[(lines["category"] == "MRO") & (lines["month"] == pd.Timestamp("2025-03-01")), "amount"].sum())
    table = sa.pivot(lines, "category", "business_unit")
    assert table.loc["Total", "Total"] == pytest.approx(total) and table["Total"].iloc[:-1].is_monotonic_decreasing
    np.testing.assert_allclose(table.loc["Total"].drop("Total"), lines.groupby("business_unit")["amount"].sum()[table.columns.drop("Total")])
    assert sa.pareto(lines)["spend"].sum() == pytest.approx(total)
    with pytest.raises(ValueError, match="no column"):
        sa.spend_cube(lines, ["category", "colour"])
    tiny = pd.DataFrame({"category": ["a", "a", "b"], "month": ["m1", "m2", "m1"], "amount": [1.0, 2.0, 5.0]})
    assert sa.spend_cube(tiny, "category")[["spend", "lines", "share"]].values.tolist() == [[3.0, 2, 0.375], [5.0, 1, 0.625]]


# ----------------------------------------------------------- price variance
def priced(rows):
    return pd.DataFrame([{"item_id": "I1", "uom": "EA", "po_date": pd.Timestamp("2025-01-10"), "category": "MRO", "subcategory": "Fasteners",
                          "description": "bolt", **r, "amount": r["quantity"] * r["unit_price"]} for r in rows])


def test_price_variance_by_hand():
    lines = priced([
        {"vendor": "V1", "quantity": 10, "unit_price": 10.0}, {"vendor": "V1", "quantity": 10, "unit_price": 10.0},
        {"vendor": "V2", "quantity": 5, "unit_price": 12.0}, {"vendor": "V2", "quantity": 5, "unit_price": 12.0},
        {"vendor": "V3", "quantity": 1, "unit_price": 9.0},                       # one line: not allowed to set the bar
        {"vendor": "V1", "quantity": 1, "unit_price": 120.0},                     # keyed by the dozen: set aside
        {"vendor": "V1", "quantity": 4, "unit_price": 50.0, "item_id": "I2"},     # bought from one vendor only: nothing to compare
        {"vendor": "V9", "quantity": 2, "unit_price": 99.0, "item_id": ""}])      # no item number: left out
    best = sa.price_variance(lines).set_index("vendor")
    assert set(best.index) == {"V1", "V2", "V3"} and (best["item_id"] == "I1").all()
    assert best.loc["V1", ["lines", "quantity", "spend", "avg_price", "benchmark_price"]].tolist() == [2, 20, 200.0, 10.0, 10.0]
    assert best.loc["V2", ["avg_price", "benchmark_price", "ppv", "flagged"]].tolist() == [12.0, 10.0, 20.0, True]
    assert best.loc["V2", "variance_pct"] == pytest.approx(0.20) and best.loc["V3", "variance_pct"] == pytest.approx(-0.10)
    assert best.loc[["V1", "V3"], "ppv"].tolist() == [0.0, 0.0] and not best.loc[["V1", "V3"], "flagged"].any()
    # With one line enough to set the bar, the benchmark is V3's $9.
    loose = sa.price_variance(lines, min_lines=1).set_index("vendor")
    assert loose["ppv"].to_dict() == {"V1": 20.0, "V2": 30.0, "V3": 0.0}
    # Median of the compared line prices (10, 10, 12, 12, 9) is 10.
    median = sa.price_variance(lines, benchmark="median").set_index("vendor")
    assert median["benchmark_price"].tolist() == [10.0] * 3 and median["ppv"].to_dict() == {"V1": 0.0, "V2": 20.0, "V3": 0.0}
    assert not sa.price_variance(lines, flag_pct=0.25)["flagged"].any()
    slips = sa.unit_suspects(lines)
    assert len(slips) == 1 and slips["unit_price"].iloc[0] == 120.0
    items = sa.price_variance_items(sa.price_variance(lines))
    assert items[["item_id", "groups", "lines", "spend", "flagged_groups", "ppv"]].values.tolist() == [["I1", 3, 5, 329.0, 1, 20.0]]
    assert items["spread_pct"].iloc[0] == pytest.approx(12 / 9 - 1)
    cover = sa.price_coverage(lines)
    assert cover["total_spend"] == pytest.approx(847.0) and cover["itemised_spend"] == pytest.approx(649.0) and cover["items"] == 2
    assert cover["comparable_spend"] == pytest.approx(329.0) and cover["unit_suspect_lines"] == 1
    with pytest.raises(ValueError, match="benchmark must be"):
        sa.price_variance(lines, benchmark="lowest")
    assert sa.price_variance(lines[lines["item_id"] == "I2"]).empty


def test_price_variance_keeps_market_moves_out_and_compares_sites():
    q1, q2 = pd.Timestamp("2025-02-01"), pd.Timestamp("2025-05-01")
    lines = priced([{"vendor": "V1", "site": "North", "quantity": 10, "unit_price": 10.0, "po_date": q1},
                    {"vendor": "V2", "site": "South", "quantity": 10, "unit_price": 11.0, "po_date": q1},
                    {"vendor": "V1", "site": "North", "quantity": 10, "unit_price": 20.0, "po_date": q2}])  # the market doubled; only V1 bought
    within = sa.price_variance(lines, min_lines=1).set_index("vendor")
    assert within.loc["V1", ["spend", "ppv", "compared_spend"]].tolist() == [300.0, 0.0, 100.0] and within.loc["V1", "variance_pct"] == pytest.approx(0)
    assert within.loc["V2", ["ppv", "flagged"]].tolist() == [10.0, True] and within.loc["V2", "variance_pct"] == pytest.approx(0.10)
    # One benchmark for the whole period blames V1 for buying after the market moved.
    whole = sa.price_variance(lines, min_lines=1, period="all").set_index("vendor")
    assert whole.loc["V1", ["avg_price", "benchmark_price", "ppv"]].tolist() == [15.0, 11.0, 80.0] and whole.loc["V2", "ppv"] == 0.0
    by_site = sa.price_variance(lines, by="site", min_lines=1).set_index("site")
    assert by_site.loc["South", "ppv"] == 10.0 and by_site.loc["North", "ppv"] == 0.0
    over_time = sa.price_variance(lines, by="quarter", min_lines=1).set_index("quarter")  # the same item over time
    assert over_time.loc["2025Q2", "ppv"] == pytest.approx(10 * (20 - 10.5)) and over_time.loc["2025Q1", "ppv"] == 0.0
    with pytest.raises(ValueError, match="no 'colour' column"):
        sa.price_variance(lines, by="colour")


# ----------------------------------------------------------------- contracts
def test_off_contract_detection_by_hand():
    lines = pd.DataFrame([
        {"line_id": "1", "po_date": "2025-02-15", "category": "Packaging", "subcategory": "Boxes", "vendor": "Other Co", "amount": 10.0},
        {"line_id": "2", "po_date": "2025-03-01", "category": "Packaging", "subcategory": "Boxes", "vendor": "BOXCO INC.", "amount": 20.0},
        {"line_id": "3", "po_date": "2025-04-10", "category": "Packaging", "subcategory": "Boxes", "vendor": "Other Co", "amount": 30.0},
        {"line_id": "4", "po_date": "2025-06-30", "category": "Packaging", "subcategory": "Boxes", "vendor": "Third Ltd", "amount": 40.0},
        {"line_id": "5", "po_date": "2025-07-01", "category": "Packaging", "subcategory": "Boxes", "vendor": "Other Co", "amount": 50.0},
        {"line_id": "6", "po_date": "2025-04-10", "category": "Packaging", "subcategory": "Tape", "vendor": "Other Co", "amount": 60.0},
        {"line_id": "7", "po_date": "2024-01-01", "category": "Freight", "subcategory": "LTL", "vendor": "Haulers LLC", "amount": 70.0},
        {"line_id": "8", "po_date": "2026-01-01", "category": "Freight", "subcategory": "Parcel", "vendor": "Speedy", "amount": 80.0}])
    lines["po_date"] = pd.to_datetime(lines["po_date"])
    contracts = pd.DataFrame([
        {"category": "Packaging", "subcategory": "Boxes", "vendor_name": "Boxco, Inc", "start_date": pd.Timestamp("2025-03-01"), "end_date": pd.Timestamp("2025-06-30")},
        {"category": "Freight", "subcategory": "", "vendor_name": "The Haulers", "start_date": pd.NaT, "end_date": pd.NaT}])  # whole category, open-ended
    status = sa.contract_status(lines, contracts)
    #        before start, holder, other vendor, last day, expired, other subcategory, holder, other vendor
    assert status["contract_status"].tolist() == [NONE, ON, OFF, OFF, NONE, NONE, ON, OFF]
    assert status["contracted_vendor"].tolist() == ["", "Boxco, Inc", "Boxco, Inc", "Boxco, Inc", "", "", "The Haulers", "The Haulers"]
    flagged = lines.join(status)
    summary = sa.compliance_summary(flagged).set_index("category")
    assert summary.loc["Packaging", ["contracted_spend", "on_contract_spend", "off_contract_spend", "off_contract_lines"]].tolist() == [90.0, 20.0, 70.0, 2]
    assert summary.loc["Packaging", "compliance"] == pytest.approx(20 / 90) and summary.loc["Freight", "compliance"] == pytest.approx(70 / 150)
    assert sa.off_contract_lines(flagged)["line_id"].tolist() == ["8", "4", "3"]  # largest first
    vendors = sa.off_contract_vendors(flagged)
    assert vendors[["vendor", "contracted_vendor", "off_contract_spend", "lines"]].values.tolist() == [
        ["Speedy", "The Haulers", 80.0, 1], ["Third Ltd", "Boxco, Inc", 40.0, 1], ["Other Co", "Boxco, Inc", 30.0, 1]]
    assert (sa.contract_status(lines, None)["contract_status"] == NONE).all()
    assert sa.compliance_summary(lines.assign(contract_status=NONE)).empty


def test_contract_holder_is_recognised_through_the_vendor_clean_up():
    raw = po_lines([{"vendor_name": "Boxco Inc"}] * 6 + [{"vendor_name": "BOXCO INCORPORATED - DC"}] * 2 + [{"vendor_name": "Boxxco Inc"}] * 5
                   + [{"vendor_name": "Cartons R Us"}] * 3, category="Packaging", subcategory="Boxes")
    contracts = pd.DataFrame([{"category": "Packaging", "subcategory": "Boxes", "vendor_name": "Boxco, Incorporated"}])
    result = sa.analyze(sa.validate_data(raw, contracts))
    assert result.vendors.resolve("Boxco, Incorporated") == "Boxco Inc" and len(result.vendors.review) == 1
    by_name = result.lines.groupby("vendor_name")["contract_status"].first()
    assert by_name["Boxco Inc"] == ON and by_name["BOXCO INCORPORATED - DC"] == ON and by_name["Cartons R Us"] == OFF
    # "Boxxco" might be the contract holder mistyped or another company: held back until the name is settled.
    assert by_name["Boxxco Inc"] == CHECK
    summary = sa.compliance_summary(result.lines).iloc[0]
    assert summary[["contracted_spend", "on_contract_spend", "off_contract_spend", "check_vendor_spend"]].tolist() == [1600.0, 800.0, 300.0, 500.0]
    decided = pd.DataFrame([{"name_a": "Boxco Inc", "name_b": "Boxxco Inc", "decision": "merge"}])
    merged = sa.analyze(sa.validate_data(raw, contracts), decisions=decided)
    assert (merged.lines["contract_status"] == ON).sum() == 13 and (merged.lines["contract_status"] == CHECK).sum() == 0


# ------------------------------------------------------------ payment terms
def test_payment_terms_by_hand():
    cases = {"Net 30": (30, 0, 0), "NET30": (30, 0, 0), "N45": (45, 0, 0), "Net 30 Days": (30, 0, 0), "2/10 Net 30": (30, 2, 10),
             "2% 10 Net 30": (30, 2, 10), "1.5/15 N60": (60, 1.5, 15), "Due on receipt": (0, 0, 0), "Immediate": (0, 0, 0), "60": (60, 0, 0)}
    for text, expected in cases.items():
        assert sa.parse_terms(text) == expected, text
    assert np.isnan(sa.parse_terms("as agreed")[0]) and np.isnan(sa.parse_terms("")[0])
    assert [sa.terms_label(t) for t in ("N30", "2% 10 Net 30", "DUE ON RECEIPT", "whenever")] == ["Net 30", "2/10 Net 30", "Due on receipt", "Unknown"]
    lines = pd.DataFrame({"vendor": ["A", "A", "B", "C"], "payment_terms": ["Net 30", "N60", "Due on receipt", "NET 30"],
                          "amount": [100.0, 300.0, 200.0, 400.0]})
    summary = sa.payment_terms_summary(lines).set_index("terms")
    assert summary.index.tolist() == ["Net 60", "Net 30", "Due on receipt"]  # longest first
    assert summary.loc["Net 30", ["spend", "lines", "vendors", "share"]].tolist() == [500.0, 2, 2, 0.5]
    assert sa.weighted_terms_days(lines) == pytest.approx((30 * 500 + 60 * 300 + 0 * 200) / 1000)
    odd = sa.terms_inconsistencies(lines)  # vendor A is paid on two sets of terms
    assert odd.values.tolist() == [["A", "Net 60 | Net 30", 60.0, 400.0, 100.0]]
    value = sa.terms_opportunity(lines, target_days=45, cost_of_capital=0.08).set_index("vendor")
    assert value.index.tolist() == ["B", "C", "A"]
    assert value.loc["B", "estimated_value"] == pytest.approx(200 * 45 / 365 * 0.08) and value.loc["C", "estimated_value"] == pytest.approx(400 * 15 / 365 * 0.08)
    assert value.loc["A", ["spend_on_short_terms", "average_days", "days_gained"]].tolist() == [100.0, 30.0, 15.0]
    assert sa.terms_opportunity(lines, target_days=0).empty


# ------------------------------------------------------------ opportunities
def opportunity_lines():
    day = pd.Timestamp("2025-01-10")
    rows = [  # the same item from two vendors in one quarter: V2 pays 12 against V1's 10 on 10 units
        {"category": "MRO", "subcategory": "Fasteners", "vendor": "V1", "item_id": "I1", "quantity": 10, "unit_price": 10.0, "contract_status": NONE},
        {"category": "MRO", "subcategory": "Fasteners", "vendor": "V1", "item_id": "I1", "quantity": 10, "unit_price": 10.0, "contract_status": NONE},
        {"category": "MRO", "subcategory": "Fasteners", "vendor": "V2", "item_id": "I1", "quantity": 5, "unit_price": 12.0, "contract_status": NONE},
        {"category": "MRO", "subcategory": "Fasteners", "vendor": "V2", "item_id": "I1", "quantity": 5, "unit_price": 12.0, "contract_status": NONE},
        # 1,000 past a contract, paid at net 15
        {"category": "Packaging", "subcategory": "Boxes", "vendor": "P1", "quantity": 1, "unit_price": 1000.0, "contract_status": OFF, "payment_terms": "Net 15"},
        {"category": "Packaging", "subcategory": "Boxes", "vendor": "P0", "quantity": 1, "unit_price": 4000.0, "contract_status": ON}]
    # an uncontracted subcategory with five vendors: 100 of 1,000 sits outside the largest three
    rows += [{"category": "Office", "subcategory": "Supplies", "vendor": v, "quantity": 1, "unit_price": p, "contract_status": NONE}
             for v, p in (("W1", 400.0), ("W2", 300.0), ("W3", 200.0), ("W4", 60.0), ("W5", 40.0))]
    lines = pd.DataFrame([{"item_id": "", "uom": "EA", "po_date": day, "description": "x", "payment_terms": "Net 45", **r} for r in rows])
    return lines.assign(amount=lines["quantity"] * lines["unit_price"])


def test_opportunity_estimates_by_hand():
    lines = opportunity_lines()
    table = sa.opportunities(lines).set_index("lever")
    assert table.index.tolist() == ["Price variance", "Off-contract spend", "Vendor consolidation", "Payment terms"]
    assert table.loc["Price variance", ["category", "addressable_spend", "estimated_opportunity"]].tolist() == ["MRO", 120.0, 10.0]  # half of the 20 gap
    assert table.loc["Off-contract spend", ["category", "addressable_spend", "estimated_opportunity"]].tolist() == ["Packaging", 1000.0, 50.0]
    assert table.loc["Vendor consolidation", ["category", "addressable_spend"]].tolist() == ["Office", 100.0]
    assert table.loc["Vendor consolidation", "estimated_opportunity"] == pytest.approx(3.0)
    assert table.loc["Payment terms", "addressable_spend"] == 1000.0
    assert table.loc["Payment terms", "estimated_opportunity"] == pytest.approx(1000 * 30 / 365 * 0.08)
    assert all(("assumed" in text or "valued" in text) for text in table["assumption"]) and "not realized savings" in sa.ESTIMATE_NOTE
    # The estimates move in proportion to the assumptions.
    bold = sa.opportunities(lines, sa.Assumptions(price_capture=1.0, contract_saving=0.10, consolidation_saving=0.06, keep_vendors=2,
                                                 target_terms_days=60, cost_of_capital=0.16)).set_index("lever")
    assert bold.loc["Price variance", "estimated_opportunity"] == 20.0 and bold.loc["Off-contract spend", "estimated_opportunity"] == 100.0
    assert bold.loc["Vendor consolidation", ["addressable_spend", "estimated_opportunity"]].tolist() == [300.0, 18.0]
    terms = bold.loc["Payment terms"]  # now two categories pay sooner than net 60
    assert terms["estimated_opportunity"].sum() == pytest.approx((1000 * 45 + (lines["amount"].sum() - 1000) * 15) / 365 * 0.16)
    totals = sa.opportunity_totals(sa.opportunities(lines), months=6).set_index("lever")
    assert totals.loc["Off-contract spend", ["estimated_opportunity", "estimated_opportunity_per_year"]].tolist() == [50.0, 100.0]
    assert "total" not in " ".join(totals.index).lower()  # the levers overlap: no grand total is offered
    with pytest.raises(ValueError, match="price_capture must be between 0 and 1"):
        sa.opportunities(lines, sa.Assumptions(price_capture=1.5))
    assert sa.opportunities(lines[["category", "subcategory", "vendor", "amount"]])["lever"].tolist() == ["Vendor consolidation"]  # the other levers need more columns


# ------------------------------------------------------------------ pipeline
def test_pipeline_enriches_lines_without_changing_spend(data, analysis):
    lines = analysis.lines
    assert len(lines) == len(data.lines) and lines["amount"].sum() == pytest.approx(data.total_spend) and (lines["line_id"] == data.lines["line_id"]).all()
    labelled = data.lines["category"] != ""
    assert (lines.loc[labelled, "category_source"] == "label").all() and (lines.loc[~labelled, "category_source"] == "model").all()
    assert (lines.loc[labelled, "subcategory"] == data.lines.loc[labelled, "subcategory"]).all()  # labels are kept as supplied
    assert (lines["category"] != "").all() and lines["vendor"].notna().all() and lines["confidence"][~labelled].between(0, 1).all()
    assert lines["vendor"].nunique() == len(analysis.vendors.groups) < lines["vendor_name"].nunique()
    assert set(lines["contract_status"]) == {ON, OFF, CHECK, NONE} and (lines.loc[lines["contract_status"] == NONE, "contracted_vendor"] == "").all()
    np.testing.assert_allclose(analysis.vendors.groups["spend"].sum(), data.total_spend)
    assert analysis.notes == [] and "24 months" in analysis.headline() and "July 2024 to June 2026" in analysis.headline()
    tail = sa.tail_spend(lines)
    assert tail["head_vendors"] < 0.3 * tail["vendors"] and tail["tail_line_share"] > 0.4  # a few vendors carry the spend, many carry the paperwork


def test_without_labels_the_keyword_rules_are_used_and_say_so(data):
    lines = data.lines.tail(600).assign(category="", subcategory="")
    result = sa.analyze(sa.validate_data(lines.drop(columns="month"), data.contracts))
    assert result.classifier is None and len(result.notes) == 1 and "keyword rules" in result.notes[0]
    assert set(result.lines["category_source"]) == {"keyword rules", "none"}
    missed = result.lines["category_source"] == "none"
    assert (result.lines.loc[missed, "category"] == "Unclassified").all() and result.lines.loc[missed, "needs_review"].all()
    assert not result.lines.loc[~missed, "needs_review"].any() and 0.1 < missed.mean() < 0.6
    assert sa.spend_cube(result.lines, ["category"])["spend"].sum() == pytest.approx(lines["amount"].sum())
    with pytest.raises(ValueError, match="no answer key"):
        ev.vendor_matching(result.data)


def test_price_premium_and_off_contract_spend_are_recovered(data, analysis):
    quarter, whole = ev.price_recovery(data, analysis), ev.price_recovery(data, analysis, period="all")
    assert quarter["visible_premium"] < quarter["injected_premium"]  # lines without an item number cannot be compared
    assert quarter["flagged_recovered_share"] > 0.5 and quarter["flagged_not_premium_share"] < 0.15
    assert quarter["flag_precision"] > 0.9 and quarter["flag_recall"] > 0.8
    # One benchmark for the whole period finds more of the premium but also counts price movements as variance.
    assert whole["recovered_share"] > quarter["recovered_share"] and whole["not_premium_share"] > quarter["not_premium_share"] + 0.1
    off = ev.off_contract_recovery(data, analysis)
    assert off["spend_recall"] > 0.9 and off["spend_precision"] > 0.8 and off["line_recall"] > 0.9
    assert off["missed_spend"] == pytest.approx(off["missed_spend_wrong_category"] + off["missed_spend_vendor"])
    assert off["check_vendor_truly_off"] < 0.2  # the spend held back for a name check is nearly all with the contract holder
    reviewed = ev.after_review(data, analysis)
    after = ev.off_contract_recovery(data, reviewed)
    assert after["check_vendor_spend"] < 0.2 * off["check_vendor_spend"] and after["spend_recall"] > 0.9
    assert ev.vendor_matching(data, reviewed.vendors).set_index("method").loc["Clean-up key + rules (automatic)", "pair_recall"] > 0.97
    summary = ev.summary(data, analysis)
    assert summary["vendor_recall"] > summary["vendor_recall_key_only"] and summary["accuracy"] > summary["keyword_accuracy"] > summary["majority_accuracy"]
    assert summary["true_vendors"] == data.truth["true_vendor_id"].nunique() and summary["lines"] == len(data.lines)


# ------------------------------------------------------------ report and CLI
def test_report(data, analysis):
    html = sa.build_report(analysis, note="Simulated data.")
    for needle in ("Spend analysis report: July 2024 to June 2026", "Simulated data.", "Where the money goes", "Vendors and tail spend",
                   "Vendor names to review", "Classification and review queue", "Price variance", "Off-contract spend", "Fragmented categories",
                   "Payment terms", "Estimated opportunities", "not realized savings", "How far to trust this", "<svg", "vendors reach 80%",
                   analysis.vendors.groups["vendor"].iloc[0].replace("&", "&amp;"), f"{len(analysis.vendors.review)} pairs"):
        assert needle in html, needle
    assert "<script" not in html and "http" not in html  # one self-contained file
    plain = sa.analyze(sa.validate_data(data.lines.head(1500).drop(columns=["month", "item_id", "payment_terms"])))
    bare = sa.build_report(plain, sa.Assumptions(keep_vendors=2))
    assert "How far to trust this" not in bare and "No contracts were supplied" in bare and "No line carries an item_id" in bare
    assert "Spend analysis report: July 2024 to" in bare and "Payment terms</h2>" not in bare


def test_cli_end_to_end(tmp_path, capsys):
    folder, model = tmp_path / "data", tmp_path / "m.joblib"
    assert main(["sample", "--out", str(folder), "--lines", "1500"]) == 0
    assert "Not real data" in capsys.readouterr().out and len(pd.read_csv(folder / "po_lines.csv")) == 1500
    assert main(["vendors", "--data", str(folder), "--out", str(tmp_path / "names.csv"), "--review", str(tmp_path / "pairs.csv")]) == 0
    assert "vendor names as typed ->" in capsys.readouterr().out
    names, pairs = pd.read_csv(tmp_path / "names.csv"), pd.read_csv(tmp_path / "pairs.csv")
    assert {"vendor_name", "vendor", "match_type", "confidence"} <= set(names.columns) and {"name_a", "name_b", "decision"} <= set(pairs.columns)
    pairs.head(3).assign(decision="merge").to_csv(tmp_path / "decided.csv", index=False)
    assert main(["train", "--data", str(folder), "--model", str(model)]) == 0
    out = capsys.readouterr().out
    assert MODEL_NAME in out and "Keyword rules" in out and "Review threshold" in out and model.exists()
    common = ["--data", str(folder), "--model", str(model)]
    assert main(["classify", *common, "--out", str(tmp_path / "c.csv"), "--review", str(tmp_path / "q.csv"), "--new-only", "--limit", "50"]) == 0
    classified = pd.read_csv(tmp_path / "c.csv")
    assert "queued for review" in capsys.readouterr().out and len(classified) == 50 and (classified["category_source"] == "model").all()
    assert main(["cube", *common, "--by", "category,business_unit,month", "--out", str(tmp_path / "cube.csv")]) == 0
    assert "cells by category, business_unit, month" in capsys.readouterr().out
    assert pd.read_csv(tmp_path / "cube.csv")["spend"].sum() == pytest.approx(pd.read_csv(folder / "po_lines.csv")["amount"].sum())
    assert main(["pareto", *common, "--out", str(tmp_path / "p.csv")]) == 0
    assert "make up 80% of spend" in capsys.readouterr().out and pd.read_csv(tmp_path / "p.csv")["cumulative_share"].iloc[-1] == pytest.approx(1)
    assert main(["price", *common, "--benchmark", "median", "--period", "all", "--out", str(tmp_path / "pv.csv")]) == 0
    assert "not realized savings" in capsys.readouterr().out and {"ppv", "benchmark_price", "flagged"} <= set(pd.read_csv(tmp_path / "pv.csv").columns)
    assert main(["contracts", *common, "--decisions", str(tmp_path / "decided.csv"), "--out", str(tmp_path / "off.csv")]) == 0
    assert "went to vendors without the contract" in capsys.readouterr().out and len(pd.read_csv(tmp_path / "off.csv")) > 10
    assert main(["opportunities", *common, "--price-capture", "0.3", "--out", str(tmp_path / "o.csv")]) == 0
    assert "not realized savings" in capsys.readouterr().out and set(pd.read_csv(tmp_path / "o.csv")["lever"]) <= set(sa.opportunities.__globals__["LEVERS"])
    assert main(["evaluate", "--data", str(folder)]) == 0  # fits its own classifier
    out = capsys.readouterr().out
    for needle in ("Exact string match", "Clean-up key + rules (automatic)", "Keyword rules", "description only", "accepted automatically",
                   "Price variance against the injected premiums", "Off-contract spend:"):
        assert needle in out, needle
    assert main(["report", *common, "--out", str(tmp_path / "r.html"), "--note", "Simulated."]) == 0
    assert (tmp_path / "r.html").stat().st_size > 15_000 and "Simulated." in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_cli_reports_errors(tmp_path, capsys):
    folder = tmp_path / "data"
    assert main(["sample", "--out", str(folder), "--lines", "600", "--seed", "3"]) == 0
    capsys.readouterr()
    assert main(["cube", "--data", str(folder), "--by", "category,colour"]) == 1 and "'colour' is not a dimension" in capsys.readouterr().err
    assert main(["opportunities", "--data", str(folder), "--contract-saving", "7"]) == 1 and "between 0 and 1" in capsys.readouterr().err
    assert main(["pareto", "--data", str(tmp_path / "missing")]) == 1 and "neither a folder nor a CSV file" in capsys.readouterr().err
    (folder / "truth.csv").unlink()
    assert main(["evaluate", "--data", str(folder)]) == 1 and "no answer key" in capsys.readouterr().err
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "po_lines.csv").write_text("a,b\n1,2\n")
    assert main(["vendors", "--data", str(tmp_path / "bad")]) == 1 and "Missing required column" in capsys.readouterr().err
    assert main(["classify", "--data", str(folder), "--model", str(tmp_path / "bad" / "po_lines.csv")]) == 1
    assert "is not a saved classifier" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["price", "--data", str(folder), "--benchmark", "cheapest"])
