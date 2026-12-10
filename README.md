# SupplyLens Spend Analytics

**Spend analytics on purchase-order lines: where the money goes, who it really goes to, and where it leaks.**

**[Try the live dashboard](https://supplylens-spend-analytics.streamlit.app)** — runs in your browser on simulated data, nothing to install.

![The Spend Analytics dashboard overview, running on the simulated sample data](docs/dashboard.jpg)

Raw purchase-order and invoice lines do not say where a company's money goes. The same vendor is typed five
ways, the description reads "DEEP GRV BALL BRG 6204 P/N BB-4471", and nobody filled in the category. This
package turns those lines into a view that can be acted on, in four steps:

1. **Vendor clean-up.** The spellings of one vendor are grouped, each with a confidence. Pairs that look alike
   but could be two different companies are not merged; they go to a review list.
2. **Classification.** A linear model on TF-IDF features puts each line into a two-level category tree from its
   description and vendor. It is tested on a later period than it was trained on, and lines it is unsure of
   go to a review queue instead of being accepted.
3. **The spend cube.** Category by vendor by business unit by month, with Pareto and tail spend.
4. **The leaks.** The same item bought at different prices, spend that went past a contract, categories bought
   from too many vendors, and inconsistent payment terms, each with an estimate of what it could be worth.

The included data is simulated and the vendor names are invented. Results on it show how well each step works
and where it breaks; they are not findings about any real company. Every figure called an opportunity is an
estimate under stated assumptions, not realized savings.

## What it does

| Question | Where | Function |
|---|---|---|
| Which spellings are one vendor, and which pairs need a person to decide? | **Vendors & tail spend** | `match_vendors`, `normalize_name`, `MatchConfig` |
| What category is this line, and how sure is the classifier? | **Classification & review** | `SpendClassifier`, `analyze`, `SpendAnalysis.review_queue` |
| Where does the money go, by category, vendor, business unit and month? | **Overview** | `spend_cube`, `pivot` |
| How many vendors make up 80% of spend, and what is in the tail? | **Vendors & tail spend** | `pareto`, `vendors_for_share`, `tail_spend`, `tail_by` |
| Which categories are bought from more vendors than they need? | **Vendors & tail spend** | `fragmentation`, `concentration`, `hhi` |
| Where was the same item bought at different prices? | **Price variance** | `price_variance`, `price_variance_items`, `unit_suspects` |
| Which spend went past a contract in force? | **Off-contract & opportunities** | `contract_status`, `compliance_summary`, `off_contract_vendors` |
| What payment terms are in use, and are they consistent? | **Off-contract & opportunities** | `payment_terms_summary`, `terms_inconsistencies` |
| What could it be worth, and under which assumptions? | **Off-contract & opportunities** | `opportunities`, `Assumptions` |
| How accurate is each step, and against what? | **Method & limits** | `evaluate.vendor_matching`, `classification`, `price_recovery`, `off_contract_recovery` |

Outputs: vendor groups and the pairs to review, classified lines and the review queue, the cube, price
variance and off-contract lines as CSV, a single-file HTML spend analysis report, a saved classifier, and a
command line for all of it.

## Results on the simulated data

16,860 purchase-order lines worth $88.9 million over 24 months, July 2024 to June 2026, for an invented
manufacturer: 306 vendors typed 780 different ways, 35 subcategories in 8 categories, 5 business units, 173
items, and 20 contracts covering 14 subcategories. The first 18 months (12,859 lines) carry category labels,
3.2% of them wrong on purpose, as hand coding is. The last 6 months (4,001 lines) are unlabelled.

Because the data is simulated, the true vendor and category of every line are known, and so are the truly
off-contract lines ($7.8 million on 1,711 lines) and the price premiums built into it ($653,000). Each step
is scored against that answer key.

**Vendor clean-up.** A pair is two different spellings. Precision is the share of the pairs put together that
really are one vendor; recall is the share of the true pairs that were put together.

| Method | Vendors found (306 true) | Pair precision | Pair recall | True vendors recovered exactly |
|---|---|---|---|---|
| Exact string match | 780 | | 0.000 | 35% |
| Ignoring case and spacing | 713 | 1.000 | 0.070 | 39% |
| Clean-up key | 489 | 0.994 | 0.464 | 58% |
| **Clean-up key + rules (automatic)** | **338** | **0.986** | **0.899** | **90%** |
| ... + review list answered correctly | 305 | 0.986 | 0.993 | 99% |

- The review list holds 52 pairs, and 38 of them (73%) are one vendor. Answering it takes recall from 0.899 to
  0.993. Without it, 28 vendors stay split over more than one group, and they are large ones: only 88% of
  spend sits with vendors that were recovered exactly.
- Two groups each hold two different vendors. Both are near-twins one letter apart, such as "Wobblegarth
  Technology Solutions" and "Wobblegorth Technology Solutions". In one the rarer twin was taken for a typo;
  in the other a typo of one twin spells the other's name exactly, and no rule on names can undo that.

**Classification** of the 4,001 unlabelled lines, by a model fitted on the 18 labelled months:

| Method | Accuracy | Macro F1 | Category-level accuracy |
|---|---|---|---|
| Majority class | 5.2% | 0.003 | 26.1% |
| Keyword rules | 66.7% | 0.737 | 73.4% |
| TF-IDF + linear model, description only | 93.1% | 0.929 | 94.8% |
| **TF-IDF + linear model, description and vendor** | **98.6%** | **0.983** | **99.5%** |

- The review threshold was picked on the held-out labelled months (October to December 2025, where the model
  scored 95.6% against labels that are themselves about 3% wrong) and came out at 0.30. At that threshold 98.8%
  of the unlabelled lines are accepted automatically and 99.1% of those are right. The other 1.2% (47 lines)
  go to review, where the model's suggestion is right 60% of the time.
- A threshold of 0.60 would send 4.3% to review and leave the accepted lines 99.9% right. None of the 55
  wrong lines had a confidence of 0.90 or more.
- The vendor adds 5.5 points, and that rests on vendors having been seen before. Only 1.8% of the test lines
  come from a vendor with no labelled line; accuracy there is 88.7%, against 98.8% elsewhere. A vendor base
  that turns over faster would look more like the description-only row.
- 3.7% of the test lines have a description that says nothing ("misc supplies"). With the vendor the model
  still gets 82% of them right, but only 19% of them reach the review queue: it is confident on the vendor
  alone, which is right for a steel mill and wrong for a distributor.
- The keyword rules were written by the person who wrote the simulator, so they fit its vocabulary better than
  keywords written blind would fit real descriptions.

**Price variance** against the injected premiums ($652,823 on 792 lines, of which $574,841 on lines that carry
an item number). An item-vendor pair is flagged when it paid at least 5% more than the benchmark.

| Benchmark | Pairs flagged | Estimated variance on them | Injected premium accounted for | Estimate that is not an injected premium | Flag precision | Flag recall |
|---|---|---|---|---|---|---|
| **Best vendor's average, same quarter (default)** | **124** | **$528,822** | **79%** | **3%** | **96.8%** | **92.3%** |
| Median price, same quarter | 110 | $286,968 | 43% | 2% | 99.1% | 83.8% |
| Best vendor's average, whole period | 163 | $798,772 | 85% | 31% | 77.9% | 97.7% |

- The default misses 21% of the injected premium: 12% sits on lines with no item number, 8% is on flagged
  pairs but beyond the estimate (the best price in a quarter is not always the item's underlying price), and
  1% is on pairs that were compared and not flagged.
- One benchmark for the whole period finds more of the premium, but 31% of what it reports is something other
  than a vendor's premium, such as general price drift and market moves. That is why the comparison stays
  inside a quarter.
- All 21 lines keyed in the wrong unit of measure were set aside, and nothing else was.

**Off-contract spend.** 98.2% of the truly off-contract spend was found. Of the $8.55 million flagged, 89.7% is
truly off-contract.

- Every false alarm ($883,000) and every miss ($142,000) traces to a wrong category, and $866,000 of the false
  alarms are lines that were mislabelled in the input: an aluminum purchase coded as steel lands in a
  contracted subcategory and looks off-contract. The labels are taken at face value.
- None traces to the vendor clean-up, because $600,000 paid to vendors whose names look like a contract
  holder's was set aside as "check vendor" instead of being called off-contract. All of it was in fact paid
  to the contract holder.

**The spend picture.** 58 of the 338 vendors make up 80% of spend. The other 280 take 20% of spend over 62%
of the lines, at $1,700 a line against $11,113. With the default assumptions the opportunity estimates for the
24 months are $264,000 on price variance (half of the $529,000 gap), $427,000 on off-contract spend (5% of
it), $551,000 on consolidation (3% of the $18.4 million outside the three largest vendors of uncontracted,
fragmented subcategories) and $264,000 of financing value from payment terms. These four are arithmetic on assumptions.
The simulation has no "true savings" to check them against, they overlap, and they should not be added up.

How much do these figures depend on the simulated base? Running the whole pipeline on 20 simulated bases,
seeds 1 to 20 (`evaluate.seed_check(range(1, 21))`): vendor pair precision averaged 0.981 (lowest 0.943,
highest 1.000) and recall 0.883 (0.831 to 0.928), against 0.470 for the clean-up key alone. Classification
accuracy averaged 98.2% (97.7% to 98.7%) against 65.9% for the keyword rules, and the review threshold came
out at 0.30 in all 20. The flagged price pairs accounted for 70% of the injected premium on average (48% to
81%), with 4% of their estimate not a premium (2% to 13%); with one benchmark for the whole period that 4%
becomes 41%. Off-contract spend recall averaged 96.9% (85.0% to 99.3%) and precision 89.6% (83.5% to 94.6%).
The included base (seed 20) was chosen because none of its figures is far from those averages; its price
figure (79%) is above the average.

These numbers come from simulated data with built-in patterns, so they are easier to reach than on real
purchasing data. Expect lower accuracy on real data, and measure it on your own labelled lines.

## Quick start

```bash
git clone https://github.com/MDABDURRAUF/supplylens-spend-analytics.git
cd supplylens-spend-analytics
pip install -e ".[app,dev]"
streamlit run app.py
```

Command line:

```bash
spend-analytics sample --out data
spend-analytics vendors --data data --out vendor_names.csv --review vendor_review.csv
spend-analytics train --data data --model model.joblib
spend-analytics classify --data data --model model.joblib --out classified.csv --review review_queue.csv
spend-analytics cube --data data --model model.joblib --by category,business_unit --out cube.csv
spend-analytics pareto --data data --model model.joblib --out pareto.csv
spend-analytics price --data data --model model.joblib --out price_variance.csv
spend-analytics contracts --data data --model model.joblib --out off_contract.csv
spend-analytics opportunities --data data --model model.joblib --out opportunities.csv
spend-analytics evaluate --data data --model model.joblib
spend-analytics report --data data --model model.joblib --out report.html
```

`--model` can be left out, in which case a classifier is fitted on the labelled lines each time. To apply
reviewed vendor pairs, fill in the `decision` column of `vendor_review.csv` with `merge` or `separate` and pass
the file back with `--decisions`. `--threshold 0.6` changes the review threshold, `price --by site --benchmark
median --period all` changes the comparison, and `opportunities --price-capture 0.3 --contract-saving 0.04`
changes the assumptions. `evaluate` needs the answer key, so it only works on simulated data. Sample outputs
are in [`examples/`](examples); they were produced from the full simulated set, of which
`examples/sample_data` holds a 1,200-line extract.

Python:

```python
import spend_analytics as sa
from spend_analytics import evaluate

data = sa.load_data("data")                          # or sa.generate_sample_data()
result = sa.analyze(data)                            # vendor clean-up, classification, contract status
print(result.headline())
lines = result.lines                                 # one row per line: vendor, category, needs_review, contract_status

print(sa.clean_up_summary(result.vendors))           # spellings, vendors, pairs left for review
print(result.vendors.review.head())                  # look-alike names that were not merged
print(result.review_queue(top=10))                   # lines whose category a person should check

print(sa.spend_cube(lines, ["category", "business_unit"]).head())
print(sa.tail_spend(lines))                          # vendors for 80% of spend, and the tail
print(sa.price_variance(lines).head())               # item by vendor, against the best price in the same quarter
print(sa.compliance_summary(lines))                  # on- and off-contract spend by category
print(sa.opportunities(lines, sa.Assumptions(price_capture=0.3)))   # estimates, each with its assumption

print(evaluate.vendor_matching(data, result.vendors))   # simulated data only: scored against the answer key
sa.write_html(sa.build_report(result), "report.html")
```

Only load model files you created yourself: a saved classifier is a Python pickle.

## Input data

A folder of CSV files, or a single CSV of lines. Only `po_lines.csv` is required.

| File | Column | Required | Meaning |
|---|---|---|---|
| po_lines | `line_id` | yes | Unique identifier of the line |
| po_lines | `po_date` | yes | Order or invoice date |
| po_lines | `vendor_name` | yes | The vendor as typed |
| po_lines | `description` | yes | Free-text description of what was bought |
| po_lines | `quantity`, `unit_price` | yes | Quantity above zero; price zero or more, in one currency |
| po_lines | `amount` | no | Line value; quantity times unit price when absent |
| po_lines | `business_unit`, `site` | no | Who bought it; `Unassigned` when absent |
| po_lines | `item_id`, `uom` | no | Item number and unit of measure; price variance needs the item number |
| po_lines | `category`, `subcategory` | no | The label where one is known, blank where not; the classifier learns from these |
| po_lines | `payment_terms` | no | Text such as `Net 30`, `N45`, `2/10 Net 30`, `Due on receipt` |
| contracts | `category`, `vendor_name` | yes | The contracted category and the vendor that holds the contract |
| contracts | `subcategory` | no | Blank means the whole category |
| contracts | `start_date`, `end_date` | no | Blank means open-ended |
| truth | `line_id`, `true_vendor_id`, `true_category`, ... | no | The answer key of a simulated set; only `evaluate` reads it |

Files are validated on load; problems are reported with row counts, and nothing is dropped silently. The
classifier needs at least 50 labelled lines in at least two categories and works better with several months
of them. With no labelled lines at all, unlabelled lines are classified by the built-in example keyword
rules, the result says so, and it should be treated as a rough first pass.

## How it works

**Vendor clean-up.** Each name is reduced to a clean-up key: lower case, no punctuation, no bracketed notes,
no branch note after a dash ("- Plant 2"), no trailing legal suffix (Inc, LLC, Co, Ltd ...), common
abbreviations spelled out (Mfg, Intl, Svcs ...) and a few generic plurals made singular. Names with the same
key are one vendor. Keys are then merged by four narrow rules: the same letters with different spacing; one
word with a one-letter slip; one word abbreviated; and one key that is a cut-off start of exactly one other.
Each merge carries a confidence (0.93 to 0.97) and the rule that made it. Two guards keep the rules from
merging different companies: a one-letter difference in the leading word is merged only when one of the two
spellings is rare (at most a quarter of the other's lines), and never when the first letter differs.

**Review list.** Everything else that looks alike is listed and left apart: one-letter differences where
both spellings are in regular use, two-letter differences, cut-off names that fit more than one vendor, and
names whose plain string similarity is at least 0.80. The similarity is marked down when the leading words
differ, because the leading word is usually what tells two vendors apart. Reviewed pairs are fed back as a
table of decisions and no longer appear.

**Classification.** Descriptions are lower-cased, long numbers are replaced by a placeholder, and the text is
turned into TF-IDF features twice: whole words and word pairs, and groups of three and four letters, so that
"brg" and "bearing" or a mistyped word still share features. The cleaned-up vendor is one more input. The
model is a logistic regression per subcategory fitted by stochastic gradient descent (scikit-learn
`SGDClassifier`); the category is the parent of the chosen subcategory. Lines that already carry a label keep
it.

**No leakage.** The classifier is fitted only on labelled lines, which in the sample all predate the lines it
is tested on. Inside the labelled period the last three months are held out: the model is fitted on the months
before them, scored on them against the majority class and the keyword rules, and only then refitted on all
labelled lines. A test checks that changing lines after the cutoff leaves the model untouched.

**Review threshold.** The confidence of a prediction is the model's probability for its choice, and zero when
neither the description nor the vendor contains anything seen in training. The threshold is the lowest value,
from 0.30 up, at which the automatically accepted lines of the held-out months reach 95% accuracy. Lines
under it are queued for a person, largest amounts first, with the model's suggestion and its runner-up.

**Spend cube, Pareto and tail.** Spend and line counts by any combination of category, subcategory, vendor,
business unit, site and month; the cells always add up to total spend. The head is the smallest set of top
vendors that reaches 80% of spend, and the tail is everyone else. Concentration is the largest vendor's share
and the Herfindahl-Hirschman index on a 0 to 10,000 scale. A subcategory counts as fragmented when it has
more than three vendors and at least a tenth of its spend outside the largest three.

**Price variance.** Lines are compared when they share an item number and a unit of measure and fall in the
same calendar quarter. Each vendor's volume-weighted average price for the item in that quarter is set
against the best vendor's average (the lowest among vendors with at least two lines, so that one odd line
does not set the bar) or against the median line price. Purchase price variance is the excess over the
benchmark on the volumes actually bought, summed over the quarters where the vendor paid more. A pair is
flagged, and counted in the opportunity, when it paid at least 5% more overall. Lines priced more than three
times above or below their item's median are set aside as probable unit-of-measure slips. The same comparison
runs by site, by business unit, or over time.

**Off-contract spend.** A line is on contract when its category (or subcategory) had a contract in force on
its date and its vendor holds one; off contract when a contract was in force and the vendor does not hold
one. The contract's vendor name is resolved through the same clean-up as the lines. A vendor that the review
list pairs with a contract holder gets "check vendor" instead of "off contract" until the name is settled.

**Payment terms.** Terms texts are parsed into net days and any early-payment discount. The summary gives
spend by terms, the spend-weighted average days, and vendors paid on more than one set of terms, which after
name clean-up is often one vendor set up twice.

**Opportunities.** Four levers, each the spend it applies to times an assumption: half of the flagged price
gap is closable; off-contract spend would be 5% cheaper on contract; spend outside the three largest vendors
of an uncontracted, fragmented subcategory would be 3% cheaper if consolidated; and paying at net 45 instead
of sooner is worth 8% a year for the days gained. All of these numbers are settings (`Assumptions`), not
measurements. The table states the assumption on every row and offers no grand total, because the levers
overlap.

## Limits

- The sample data is simulated, with patterns that are cleaner than real purchasing data, and the vendor
  names are invented. The vendor rules and the simulator were written by the same person: the simulated
  near-twin vendors differ in the leading word, which is the case the rules guard against.
- Vendor matching works on the name alone. It does not use addresses, tax numbers or bank details, cannot tell
  a parent from its subsidiaries, and merges two different companies when their names differ by one letter and
  one of them is rarely used. The abbreviation list and branch words are English and far from complete.
- The classifier only knows the categories and the wording it has been shown. In the sample, "contract labor
  maintenance technician" first appears in the test months; from the description alone 19 of its 24 lines
  were put under IT services, which has "on site technician", and with the vendor 4 of the 24 still were.
- The classifier leans on the vendor. It is confident about an uninformative description from a known vendor,
  which is wrong whenever that vendor sells across categories, and it does much less well on vendors it has not
  seen. Its confidence is the model's own probability and has not been calibrated.
- Labels are taken at face value. Mislabelled lines teach the classifier mistakes and show up as false
  off-contract spend; in the sample they account for every off-contract false alarm.
- Price variance covers only lines with an item number and a unit of measure, 48% of spend in the sample.
  Services and free-text orders are not compared. Within a quarter, an item bought from one vendor only has
  no benchmark, and the comparison ignores order size, delivery terms and whether the cheapest vendor could
  have supplied the volume.
- Every opportunity figure is an estimate that moves in proportion to its assumption. None is a realized
  saving, none has been checked against an outcome, and the cost of capturing it is not included.
- Contracts are matched by category and date only. Contract prices, volume commitments and items excluded
  from a contract are not modelled.
- One currency is assumed. Credit notes and negative quantities are rejected, not netted.
- The sample has about 17,000 lines. Vendor matching compares every pair of distinct names, which is fine for
  thousands of names and would need blocking for hundreds of thousands.

## Tests

```bash
pytest
```

Twenty-eight tests: name clean-up and the similarity rules checked case by case, matching that merges
spellings without merging different vendors, review decisions, matching against exact-string matching on the
sample, keyword rules and scores by hand, the classifier on a small example and against the majority and
keyword baselines on the later period, the time split, the review queue, Pareto, tail, concentration and
fragmentation by hand, cube totals reconciling to total spend, price variance by hand (including a market
move), off-contract detection by hand, payment terms, opportunity estimates by hand, recovery of the injected
premiums and off-contract spend, validation, the report and the command line.

## Related projects

- [SupplyLens](https://github.com/MDABDURRAUF/supplylens): supply chain disruption analytics on purchase orders
- [SupplyLens Supplier Risk](https://github.com/MDABDURRAUF/supplylens-supplier-risk): supplier risk scores, watchlists and spend at risk
- [SupplyLens SME Sourcing Planner](https://github.com/MDABDURRAUF/supplylens-sme-sourcing): landed-cost sourcing for small businesses
- [SupplyLens Compliance Monitor](https://github.com/MDABDURRAUF/supplylens-compliance-monitor): rule checks on supply chain records, with findings and an audit trail

## Author

Md Abdur Rauf — ORCID [0000-0002-5105-9892](https://orcid.org/0000-0002-5105-9892)

## License

MIT. See [LICENSE](LICENSE).
