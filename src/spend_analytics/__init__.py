"""SupplyLens Spend Analytics: where the money goes, and where it leaks."""

__version__ = "0.1.0"

from . import evaluate  # noqa: E402
from .analysis import SpendAnalysis, analyze  # noqa: E402
from .classify import SpendClassifier, keyword_classify, leaf_label, review_tradeoff  # noqa: E402
from .contracts import compliance_summary, contract_status, off_contract_lines, off_contract_vendors  # noqa: E402
from .cube import (DIMENSIONS, concentration, fragmentation, hhi, pareto, pivot, spend_cube, tail_by, tail_spend,  # noqa: E402
                   vendors_for_share)
from .data import SchemaError, SpendData, load_data, save_data, validate_data  # noqa: E402
from .opportunities import ESTIMATE_NOTE, Assumptions, opportunities, opportunity_totals  # noqa: E402
from .price import price_coverage, price_variance, price_variance_items, unit_suspects  # noqa: E402
from .report import build_report, write_html  # noqa: E402
from .simulate import generate_sample_data  # noqa: E402
from .taxonomy import KEYWORDS, TAXONOMY  # noqa: E402
from .terms import (parse_terms, payment_terms_summary, terms_inconsistencies, terms_label, terms_opportunity,  # noqa: E402
                    weighted_terms_days)
from .vendors import MatchConfig, VendorMatch, clean_up_summary, match_vendors, name_similarity, normalize_name  # noqa: E402

__all__ = [
    "Assumptions", "DIMENSIONS", "ESTIMATE_NOTE", "KEYWORDS", "MatchConfig", "SchemaError", "SpendAnalysis", "SpendClassifier", "SpendData",
    "TAXONOMY", "VendorMatch", "analyze", "build_report", "clean_up_summary", "compliance_summary", "concentration", "contract_status",
    "evaluate", "fragmentation", "generate_sample_data", "hhi", "keyword_classify", "leaf_label", "load_data", "match_vendors",
    "name_similarity", "normalize_name", "off_contract_lines", "off_contract_vendors", "opportunities", "opportunity_totals", "pareto",
    "parse_terms", "payment_terms_summary", "pivot", "price_coverage", "price_variance", "price_variance_items", "review_tradeoff",
    "save_data", "spend_cube", "tail_by", "tail_spend", "terms_inconsistencies", "terms_label", "terms_opportunity", "unit_suspects",
    "validate_data", "vendors_for_share", "weighted_terms_days", "write_html",
]
