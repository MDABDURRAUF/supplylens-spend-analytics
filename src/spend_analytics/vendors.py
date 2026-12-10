"""Vendor name clean-up: group the spellings of one vendor, with a confidence, and list the doubtful pairs for review.

Three steps, from safe to less safe:

1. **Clean-up key.** Case, punctuation, legal suffixes (Inc, LLC, Co ...), branch notes ("- Plant 2",
   "(Remit)") and common abbreviations are removed or spelled out. Names with the same key are one vendor.
2. **Narrow rules, merged automatically.** Two keys are merged when they differ only by spacing, by a
   one-letter slip in one word (in the leading word only if one of the two spellings is rare), by one
   abbreviated word, or when one is a cut-off version of exactly one other name.
3. **Everything else that looks alike goes to a review list** and is *not* merged. A person decides, and
   the decisions can be fed back in.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

LEGAL_SUFFIXES = {"inc", "incorporated", "llc", "lc", "ltd", "limited", "co", "company", "corp", "corporation", "plc", "lp", "llp",
                  "pllc", "pc", "gmbh", "sa", "bv", "nv", "pty", "pte", "srl", "sarl"}
ABBREVIATIONS = {
    "mfg": "manufacturing", "mfr": "manufacturing", "intl": "international", "natl": "national", "svc": "service", "svcs": "service",
    "dist": "distribution", "distr": "distribution", "ind": "industry", "inds": "industry", "indl": "industrial", "tech": "technology",
    "sys": "system", "assoc": "associates", "assocs": "associates", "bros": "brothers", "mgmt": "management", "engrg": "engineering",
    "equip": "equipment", "elec": "electric", "pkg": "packaging", "grp": "group", "ctr": "center", "prod": "product", "prods": "product",
    "whse": "warehouse", "chem": "chemical", "bldg": "building", "maint": "maintenance", "mech": "mechanical", "acctg": "accounting",
    "mktg": "marketing", "trans": "transmission", "amer": "american", "univ": "university", "hosp": "hospital", "lab": "laboratory",
    "labs": "laboratory",
}
SINGULAR = {
    "supplies": "supply", "industries": "industry", "technologies": "technology", "systems": "system", "services": "service",
    "products": "product", "solutions": "solution", "metals": "metal", "plastics": "plastic", "fasteners": "fastener", "tools": "tool",
    "lines": "line", "partners": "partner", "enterprises": "enterprise", "holdings": "holding", "materials": "material",
    "chemicals": "chemical", "controls": "control", "networks": "network", "polymers": "polymer", "alloys": "alloy",
    "laboratories": "laboratory",
}
BRANCH_WORDS = {"east", "west", "north", "south", "central", "hq", "dc", "plant", "branch", "store", "warehouse", "division", "div",
                "remit", "remittance", "to", "ach", "ap", "main", "office", "location", "loc", "dept", "department", "no"}
_PAREN = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_STARRED = re.compile(r"\*[^*]*\*")
_CARE_OF = re.compile(r"\b(c/o|attn:?|attention:?)\b.*$")
_NUMBER_TAG = re.compile(r"(#|\bno\.?\s*)\d+\b")
_DOTTED = re.compile(r"\b(?:[a-z]\.){2,}")
_NOT_WORD = re.compile(r"[^a-z0-9]+")


def normalize_name(name: str) -> str:
    """The clean-up key of a vendor name.

    ``"ACME Supply Co."`` and ``"Acme Supplies Company, LLC (Remit)"`` both give ``"acme supply"``.
    Case, accents, punctuation, bracketed notes, ``c/o`` lines, ``#12``-style tags, branch notes after a
    dash, a leading "the", "and"/"&", and trailing legal suffixes are removed; common abbreviations are
    spelled out and a few generic plurals made singular. A name that would clean down to nothing keeps its
    lower-cased text.
    """
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower().strip()
    original = text
    text = _STARRED.sub(" ", _PAREN.sub(" ", text))
    text = _NUMBER_TAG.sub(" ", _CARE_OF.sub(" ", text))
    text = _DOTTED.sub(lambda m: m.group(0).replace(".", "") + " ", text).replace("&", " and ").replace("'", "")
    segments = re.split(r"\s+[-–/]\s+|\s+-|-\s+", text)
    while len(segments) > 1:  # "Acme Supply - Plant 2": drop trailing segments that only say which branch
        words = _NOT_WORD.sub(" ", segments[-1]).split()
        if all(w in BRANCH_WORDS or w.isdigit() for w in words):
            segments.pop()
        else:
            break
    tokens = _NOT_WORD.sub(" ", " ".join(segments)).split()
    tokens = [SINGULAR.get(t, ABBREVIATIONS.get(t, t)) for t in tokens if t != "and"]
    if tokens and tokens[0] == "the":
        tokens = tokens[1:]
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens) or _NOT_WORD.sub(" ", original).strip() or original


def edit_distance(a: str, b: str, limit: int = 2) -> int:
    """Edits to turn ``a`` into ``b`` (insert, delete, replace, or swap two neighbours), capped at ``limit + 1``."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2, previous = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            if previous2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return min(previous[-1], limit + 1)


def _is_abbreviation(short: str, long: str) -> bool:
    """True when ``short`` could be ``long`` with letters left out: same first letter, letters in order."""
    if len(short) < 3 or len(short) >= len(long) or short[0] != long[0]:
        return False
    if short.endswith("s") and len(short) >= 4 and not long.endswith("s"):  # "solns" for "solution(s)"
        short = short[:-1]
    position = 0
    for ch in short:
        position = long.find(ch, position) + 1
        if position == 0:
            return False
    return True


def name_similarity(a: str, b: str) -> tuple[float, str]:
    """How alike two clean-up keys are, from 0 to 1, and the reason in words.

    Rules, strongest first: the same key (1.0); the same letters with different spacing (0.97); the same
    words but one with a one-letter slip (0.95; 0.88 when the slip is the first letter of the name, which is
    rarely mistyped); the same words but one abbreviated, the leading word identical (0.93); one key a
    cut-off start of the other (0.93); a two-letter slip in a long word (0.90). Anything else scores its
    plain string similarity, marked down when the leading words are not close and capped at 0.89, so it can
    never be merged without review.
    """
    if a == b:
        return 1.0, "same after clean-up"
    if a.replace(" ", "") == b.replace(" ", ""):
        return 0.97, "same letters, different spacing"
    ta, tb = a.split(), b.split()
    if len(ta) == len(tb):
        different = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
        if len(different) == 1:
            i = different[0]
            x, y = ta[i], tb[i]
            longest = max(len(x), len(y))
            d = edit_distance(x, y)
            if d == 1 and longest >= 5:
                if i > 0:
                    return 0.95, "one-letter difference"
                if x[0] != y[0]:
                    return 0.88, "leading words differ in the first letter"
                return 0.95, "one-letter difference in the leading word"
            if i > 0 and (_is_abbreviation(x, y) or _is_abbreviation(y, x)):
                return 0.93, "one word abbreviated"
            if d == 2 and longest >= 9:
                return 0.90, "two-letter difference"
    short, long = (a, b) if len(a) < len(b) else (b, a)
    if long.startswith(short):
        return 0.93, "cut-off or shortened name"
    score = SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()
    lead_a, lead_b = ta[0], tb[0]
    if not (lead_a.startswith(lead_b) or lead_b.startswith(lead_a) or edit_distance(lead_a, lead_b) <= 2):
        score *= 0.85  # the leading word is what tells two vendors apart
    return min(0.89, score), "similar name"


@dataclass
class MatchConfig:
    """Settings of the vendor clean-up.

    ``auto_threshold``     similarity at or above which two names are merged without asking
    ``review_threshold``   similarity at or above which an unmerged pair is listed for review
    ``rare_share``         a one-letter difference in the leading word is merged automatically only when the
                           rarer spelling has at most this share of the lines of the commoner one (or at most
                           ``rare_lines`` lines); two spellings both in regular use may be two vendors, so
                           they go to review
    ``min_prefix_chars``   a cut-off name must be at least this long, and at least ``min_prefix_share`` of
                           the full name, to be merged automatically (and match exactly one vendor)
    """

    auto_threshold: float = 0.92
    review_threshold: float = 0.80
    rare_share: float = 0.25
    rare_lines: int = 2
    min_prefix_chars: int = 10
    min_prefix_share: float = 0.5


class _Groups:
    """Union-find over keys, refusing merges that would join a pair a reviewer said to keep apart."""

    def __init__(self, keys, apart=()):
        self.parent = {k: k for k in keys}
        self.apart = [(a, b) for a, b in apart if a in self.parent and b in self.parent]

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        for x, y in self.apart:
            rx, ry = self.find(x), self.find(y)
            if {rx, ry} == {ra, rb}:
                return False
        self.parent[rb] = ra
        return True


@dataclass
class VendorMatch:
    """The result of the clean-up.

    ``names``   one row per spelling: its key, the vendor it was assigned to, how it was matched, a confidence
    ``groups``  one row per vendor: its display name, number of spellings, lines and spend
    ``review``  pairs that look alike but were not merged, largest combined spend first
    """

    names: pd.DataFrame
    groups: pd.DataFrame
    review: pd.DataFrame
    config: MatchConfig

    def assign(self, vendor_names: pd.Series) -> pd.Series:
        """The vendor (display name) for each raw name; a name not seen before is matched by its clean-up key."""
        by_name = self.names.set_index("vendor_name")["vendor"]
        out = vendor_names.map(by_name)
        if out.isna().any():
            by_key = self.names.drop_duplicates("vendor_key").set_index("vendor_key")["vendor"]
            keys = vendor_names[out.isna()].map(normalize_name)
            out = out.where(out.notna(), keys.map(by_key).fillna(vendor_names[out.isna()]))
        return out

    def resolve(self, name: str) -> str:
        """The vendor a single name belongs to (for example the vendor named on a contract)."""
        return str(self.assign(pd.Series([name])).iloc[0])


def _candidate_pairs(keys: list[str], floor: float = 0.35) -> set[tuple[int, int]]:
    """Index pairs of keys worth scoring: those sharing enough letter groups, plus every key that starts another."""
    pairs: set[tuple[int, int]] = set()
    if len(keys) < 2:
        return pairs
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True).fit_transform(keys)
    for start in range(0, len(keys), 500):
        block = (matrix[start:start + 500] @ matrix.T).toarray()
        rows, cols = np.nonzero(block >= floor)
        pairs.update((int(r) + start, int(c)) for r, c in zip(rows, cols) if r + start < c)
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    for position, i in enumerate(order):
        for j in order[position + 1:]:
            if not keys[j].startswith(keys[i]):
                break
            pairs.add((min(i, j), max(i, j)))
    return pairs


def match_vendors(lines: pd.DataFrame, config: MatchConfig | None = None, decisions: pd.DataFrame | None = None) -> VendorMatch:
    """Group the vendor names in ``lines`` (columns ``vendor_name`` and ``amount``).

    ``decisions`` is an optional table of reviewed pairs with columns ``name_a``, ``name_b`` and
    ``decision``: ``merge`` forces the two names into one vendor, anything else (``separate``) keeps them
    apart whatever the rules say. A reviewed pair no longer appears in the review list.
    """
    config = config or MatchConfig()
    for c in ("vendor_name", "amount"):
        if c not in lines.columns:
            raise ValueError(f"lines needs a '{c}' column")
    stats = lines.groupby("vendor_name", sort=False).agg(lines=("amount", "size"), spend=("amount", "sum")).reset_index()
    stats["vendor_key"] = stats["vendor_name"].map(normalize_name)
    by_key = stats.groupby("vendor_key").agg(lines=("lines", "sum"), spend=("spend", "sum"))
    keys = sorted(by_key.index)
    key_lines = by_key["lines"].to_dict()

    merge, apart, decided = [], [], set()
    if decisions is not None and len(decisions):
        for c in ("name_a", "name_b", "decision"):
            if c not in decisions.columns:
                raise ValueError(f"decisions needs a '{c}' column")
        for a, b, d in decisions[["name_a", "name_b", "decision"]].itertuples(index=False):
            ka, kb = normalize_name(a), normalize_name(b)
            decided.add(frozenset((ka, kb)))
            (merge if str(d).strip().lower() == "merge" else apart).append((ka, kb))
    groups = _Groups(keys, apart)
    link: dict[str, tuple[float, str]] = {}  # key -> (confidence, how) of the best link that attached it

    def join(a: str, b: str, score: float, how: str) -> bool:
        if not groups.union(a, b):
            return False
        for k in (a, b):
            if score > link.get(k, (0.0, ""))[0]:
                link[k] = (score, how)
        return True

    for ka, kb in merge:
        if ka in groups.parent and kb in groups.parent:
            join(ka, kb, 1.0, "reviewed")

    scored = []
    for i, j in _candidate_pairs(keys):
        a, b = keys[i], keys[j]
        if frozenset((a, b)) in decided:
            continue
        score, how = name_similarity(a, b)
        if score >= config.review_threshold:
            scored.append((score, how, a, b))
    scored.sort(key=lambda s: (-s[0], s[2], s[3]))

    held = []  # pairs not merged automatically
    prefix_pairs = []
    for score, how, a, b in scored:
        if score < config.auto_threshold:
            held.append((score, how, a, b))
        elif how == "one-letter difference in the leading word":
            low, high = sorted((key_lines[a], key_lines[b]))
            if low <= max(config.rare_lines, config.rare_share * high):
                if not join(a, b, score, how):
                    held.append((score, how, a, b))
            else:
                held.append((score, "one-letter difference in the leading word, both spellings in regular use", a, b))
        elif how == "cut-off or shortened name":
            prefix_pairs.append((score, how, a, b))
        elif not join(a, b, score, how):
            held.append((score, how, a, b))
    # A cut-off name is merged only when it is long enough and points at exactly one vendor.
    targets: dict[str, set] = {}
    for _, _, a, b in prefix_pairs:
        short, long = (a, b) if len(a) < len(b) else (b, a)
        targets.setdefault(short, set()).add(groups.find(long))
    for score, how, a, b in prefix_pairs:
        short, long = (a, b) if len(a) < len(b) else (b, a)
        unique = len(targets[short] - {groups.find(short)}) <= 1
        if unique and len(short) >= config.min_prefix_chars and len(short) >= config.min_prefix_share * len(long):
            if not join(a, b, score, how):
                held.append((score, how, a, b))
        else:
            held.append((score, how if unique else "cut-off name that fits more than one vendor", a, b))

    # ------------------------------------------------------------------ results
    # A vendor is shown under its commonest spelling: the most used name of its most used key.
    stats["root"] = stats["vendor_key"].map(groups.find)
    stats["key_lines"] = stats["vendor_key"].map(key_lines)
    stats = stats.sort_values(["lines", "spend", "vendor_name"], ascending=[False, False, True], kind="stable")
    leader = stats.sort_values(["root", "key_lines", "vendor_key", "lines", "spend", "vendor_name"],
                               ascending=[True, False, True, False, False, True], kind="stable").drop_duplicates("root").set_index("root")
    display = leader["vendor_name"].to_dict()
    stats["vendor"] = stats["root"].map(display)
    stats["main_key"] = stats["root"].map(leader["vendor_key"])
    exact = stats["vendor_name"] == stats["vendor"]
    same_key = stats["vendor_key"] == stats["main_key"]
    how = stats["vendor_key"].map(lambda k: link.get(k, (1.0, "same after clean-up"))[1])
    conf = stats["vendor_key"].map(lambda k: link.get(k, (1.0, ""))[0])
    stats["match_type"] = np.where(exact, "exact", np.where(same_key, "same after clean-up", how))
    stats["confidence"] = np.where(same_key, 1.0, conf).round(2)
    totals = stats.groupby("vendor").agg(spellings=("vendor_name", "size"), lines=("lines", "sum"), spend=("spend", "sum"),
                                         lowest_confidence=("confidence", "min"),
                                         other_spellings=("vendor_name", lambda s: " | ".join(list(s)[1:6])))
    totals = totals.sort_values("spend", ascending=False).reset_index()
    totals.insert(0, "vendor_id", [f"VG-{i + 1:04d}" for i in range(len(totals))])
    names = stats.merge(totals[["vendor", "vendor_id"]], on="vendor")[
        ["vendor_name", "vendor_key", "vendor_id", "vendor", "match_type", "confidence", "lines", "spend"]]
    names = names.sort_values(["vendor_id", "lines"], ascending=[True, False], kind="stable").reset_index(drop=True)

    first_name = stats.drop_duplicates("vendor_key").set_index("vendor_key")["vendor_name"]
    group_spend = totals.set_index("vendor")["spend"].to_dict()
    rows, seen = [], {frozenset((groups.find(a), groups.find(b))) for a, b in groups.apart}  # pairs a reviewer kept apart stay settled
    for score, how_text, a, b in held:
        ra, rb = groups.find(a), groups.find(b)
        if ra == rb or frozenset((ra, rb)) in seen:
            continue
        seen.add(frozenset((ra, rb)))
        rows.append({"name_a": first_name[a], "name_b": first_name[b], "vendor_a": display[ra], "vendor_b": display[rb],
                     "similarity": round(score, 2), "reason": how_text, "lines_a": int(key_lines[a]), "lines_b": int(key_lines[b]),
                     "combined_spend": float(group_spend[display[ra]] + group_spend[display[rb]]), "decision": ""})
    review = pd.DataFrame(rows, columns=["name_a", "name_b", "vendor_a", "vendor_b", "similarity", "reason", "lines_a", "lines_b",
                                         "combined_spend", "decision"])
    review = review.sort_values(["combined_spend", "similarity"], ascending=False, kind="stable").reset_index(drop=True)
    return VendorMatch(names, totals, review, config)


def clean_up_summary(match: VendorMatch) -> dict:
    """Counts for a headline: spellings, vendors after clean-up, how many were merged and how, pairs to review."""
    n = match.names
    return {"spellings": int(len(n)), "vendors": int(len(match.groups)), "merged_spellings": int(len(n) - len(match.groups)),
            "by_clean_up_key": int((n["match_type"] == "same after clean-up").sum()),
            "by_rule": int((~n["match_type"].isin(["exact", "same after clean-up"])).sum()),
            "vendors_with_variants": int((match.groups["spellings"] > 1).sum()), "review_pairs": int(len(match.review))}
