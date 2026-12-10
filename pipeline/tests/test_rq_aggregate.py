"""Dataset-level RQ2 tables, coverage and "beyond pattern".

All expected values are worked out by hand in the comments; none is computed
with the code under test.
"""
import pytest

from odpstats.forms import (
    BREAKDOWN,
    FORMS,
    PARTNER_RULES,
    copied_verbatim_table,
    forms_table,
    forms_tables,
    imports_table,
    occurrences_table,
    unit_column,
)
from odpstats.rq_stats import beyond_pattern_table, coverage_table


def unit(onto, entity, *forms, pattern="p1", ds="github", named=None, copied=0):
    """A row of rq2_entity_forms.csv: ``forms`` under the every_form partner rule,
    ``named`` (default: the same) under named_only."""
    row = {"dataset": ds, "ontology": onto, "pattern": pattern, "entity": entity,
           "copied_verbatim_only": copied}
    named = forms if named is None else named
    for f in FORMS + BREAKDOWN:
        row[unit_column(f, "every_form")] = int(f in forms)
        row[unit_column(f, "named_only")] = int(f in named)
    return row


UNITS = [
    unit("A", "a1", "subclass_of_pattern"),
    unit("A", "a2"),
    unit("A", "a3", "subclass_of_pattern", "in_restriction"),
    # a3 belongs to a second reused pattern too: still one unit of A
    unit("A", "a3", "subclass_of_pattern", "in_restriction", pattern="p2"),
    unit("A", "a4", "used_as_property"),
    unit("B", "b1", "used_as_property"),
    unit("B", "b2"),
    unit("C", "c1"),
]


def rows_by_form(table):
    return {r["form"]: r for r in table if r["dataset"] == "github"}


def test_forms_table_counts_each_reused_entity_once_per_ontology():
    t = rows_by_form(forms_table(UNITS))
    # 7 units: A has a1..a4, B has b1, b2, C has c1
    assert {r["n_units"] for r in t.values()} == {7}
    assert {r["n_ontologies"] for r in t.values()} == {3}
    assert t["subclass_of_pattern"]["n_units_with_form"] == 2


def test_forms_table_micro_macro_median_and_spread():
    t = rows_by_form(forms_table(UNITS))
    sub = t["subclass_of_pattern"]
    # micro 2/7; per ontology A 2/4=50, B 0, C 0 -> mean 16.67, median 0
    assert (sub["micro_pct"], sub["macro_pct"], sub["median_pct"],
            sub["n_ontologies_with_form"]) == (28.57, 16.67, 0.0, 1)
    prop = t["used_as_property"]
    # A 1/4=25, B 1/2=50, C 0 -> mean 25, median 25
    assert (prop["micro_pct"], prop["macro_pct"], prop["median_pct"],
            prop["n_ontologies_with_form"]) == (28.57, 25.0, 25.0, 2)


def test_forms_table_derived_rows_any_structural_and_direct_only():
    t = rows_by_form(forms_table(UNITS))
    anys, only = t["any_structural"], t["direct_only"]
    # structural: a1 a3 a4 b1 = 4/7; A 75, B 50, C 0
    assert (anys["n_units_with_form"], anys["micro_pct"], anys["macro_pct"],
            anys["median_pct"]) == (4, 57.14, 41.67, 50.0)
    # direct only: a2 b2 c1 = 3/7; A 25, B 50, C 100
    assert (only["n_units_with_form"], only["micro_pct"], only["macro_pct"],
            only["median_pct"], only["n_ontologies_with_form"]) == (3, 42.86, 58.33, 50.0, 3)


def test_forms_table_largest_single_ontology_share():
    t = rows_by_form(forms_table(UNITS))
    assert (t["any_structural"]["largest_ontology"],
            t["any_structural"]["largest_ontology_n_units"],
            t["any_structural"]["largest_ontology_share_pct"]) == ("A", 3, 75.0)
    # ties go to the smallest ontology id, so the table is deterministic
    assert (t["used_as_property"]["largest_ontology"],
            t["used_as_property"]["largest_ontology_share_pct"]) == ("A", 50.0)
    eq = t["equivalence"]
    assert (eq["n_units_with_form"], eq["largest_ontology"],
            eq["largest_ontology_share_pct"]) == (0, "", 0.0)


def test_forms_table_keeps_datasets_apart():
    units = UNITS + [unit("Z", "z1", "equivalence", ds="noOBO")]
    t = forms_table(units)
    z = {r["form"]: r for r in t if r["dataset"] == "noOBO"}
    assert z["equivalence"]["micro_pct"] == 100.0
    assert rows_by_form(t)["equivalence"]["micro_pct"] == 0.0


def test_unit_columns_name_the_form_and_the_partner_rule():
    assert PARTNER_RULES == ("every_form", "named_only")
    assert unit_column("in_restriction", "named_only") == "in_restriction__named_only"


# A and B as above under every_form; under named_only, a2 and b2 also sit in
# axioms made of pattern IRIs only (a2 copied verbatim from the pattern).
RULES_UNITS = [
    unit("A", "a1", "subclass_of_pattern"),
    unit("A", "a2", named=("in_restriction",), copied=1),
    unit("A", "a3", "in_restriction"),
    unit("B", "b1", "used_as_property"),
    unit("B", "b2", named=("equivalence",)),
    unit("C", "c1"),
]


def test_forms_table_reads_the_partner_rule_it_is_given():
    every = rows_by_form(forms_table(RULES_UNITS, partner_rule="every_form"))
    named = rows_by_form(forms_table(RULES_UNITS, partner_rule="named_only"))
    # in_restriction: every_form a3 = 1/6; named_only a2, a3 = 2/6
    assert (every["in_restriction"]["n_units_with_form"],
            named["in_restriction"]["n_units_with_form"]) == (1, 2)
    assert {r["partner_rule"] for r in every.values()} == {"every_form"}
    # any structural: every_form a1 a3 b1 = 3/6 = 50 %; named_only adds a2 b2 = 5/6
    assert (every["any_structural"]["micro_pct"], named["any_structural"]["micro_pct"]) == (
        50.0, 83.33)
    assert (every["direct_only"]["n_units_with_form"],
            named["direct_only"]["n_units_with_form"]) == (3, 1)


def test_forms_tables_label_the_primary_variant_and_the_appendix_one():
    rows = forms_tables(RULES_UNITS, primary="every_form")
    variant = {(r["partner_rule"], r["form"]): r["variant"] for r in rows}
    assert variant[("every_form", "in_restriction")] == "primary"
    assert variant[("named_only", "in_restriction")] == "appendix"
    # the primary rows come first
    assert rows[0]["partner_rule"] == "every_form"

    flipped = forms_tables(RULES_UNITS, primary="named_only")
    assert flipped[0]["partner_rule"] == "named_only"
    assert {r["variant"] for r in flipped if r["partner_rule"] == "every_form"} == {"appendix"}


def test_forms_tables_reject_an_unknown_rule():
    with pytest.raises(ValueError):
        forms_tables(RULES_UNITS, primary="sometimes")


def test_copied_verbatim_table_splits_what_the_partner_rule_removes():
    (r,) = copied_verbatim_table(RULES_UNITS)
    # 6 units. named_only gives a form to a1 a2 a3 b1 b2 (5), every_form to
    # a1 a3 b1 (3): the rule removes a2 and b2; a2 only from a verbatim copy.
    assert (r["n_units"], r["n_units_any_form_named_only"], r["n_units_any_form_every_form"],
            r["n_units_removed_by_partner_rule"], r["n_units_copied_verbatim_only"]) == (
        6, 5, 3, 2, 1)
    assert (r["pct_units_removed_by_partner_rule"], r["pct_units_copied_verbatim_only"]) == (
        33.33, 16.67)
    # per ontology: A 1/3, B 0, C 0 -> macro 11.11, median 0
    assert (r["macro_pct_copied_verbatim_only"], r["median_pct_copied_verbatim_only"],
            r["n_ontologies_with_copied_verbatim_only"]) == (11.11, 0.0, 1)


PAIRS = [
    {"dataset": "github", "ontology": "A", "pattern": "p1", "n_reused": 3,
     "imports_pattern": 1, "pattern_has_iri": 1},
    {"dataset": "github", "ontology": "A", "pattern": "p2", "n_reused": 1,
     "imports_pattern": 0, "pattern_has_iri": 1},
    {"dataset": "github", "ontology": "B", "pattern": "p1", "n_reused": 2,
     "imports_pattern": 0, "pattern_has_iri": 1},
    # attached but not reused, although imported: evidence, not reuse
    {"dataset": "github", "ontology": "B", "pattern": "p3", "n_reused": 0,
     "imports_pattern": 1, "pattern_has_iri": 1},
    {"dataset": "github", "ontology": "C", "pattern": "p4", "n_reused": 1,
     "imports_pattern": 0, "pattern_has_iri": 0},
]
PER_ONTO = [
    {"dataset": "github", "ontology": "A", "n_imports": 2, "imports_library_namespace": 1},
    {"dataset": "github", "ontology": "B", "n_imports": 1, "imports_library_namespace": 1},
    {"dataset": "github", "ontology": "C", "n_imports": 0, "imports_library_namespace": 0},
]


def test_imports_table_is_counted_per_reused_pair():
    (r,) = imports_table(PAIRS, PER_ONTO)
    assert (r["n_reused_pairs"], r["n_reused_pairs_importing_pattern"],
            r["pct_reused_pairs_importing_pattern"],
            r["n_reused_pairs_pattern_without_iri"]) == (4, 1, 25.0, 1)
    assert (r["n_ontologies"], r["n_ontologies_importing_a_reused_pattern"],
            r["pct_ontologies_importing_a_reused_pattern"]) == (3, 1, 33.33)
    assert (r["n_unreused_pairs"], r["n_unreused_pairs_importing_pattern"]) == (1, 1)
    assert (r["n_ontologies_with_any_import"],
            r["n_ontologies_importing_library_namespace"]) == (2, 2)


def test_occurrences_table_sums_once_per_ontology_counts():
    per_onto = [
        {"dataset": "OBO", "ontology": "x", "occ_direct": 2, "occ_in_restriction": 6,
         "occ_subclass_of_pattern": 2},
        {"dataset": "OBO", "ontology": "y", "occ_direct": 1, "occ_in_restriction": 3,
         "occ_subclass_of_pattern": 0},
    ]
    (r,) = occurrences_table(per_onto)
    # total 2+6+2+1+3 = 14
    assert (r["total"], r["in_restriction"], r["in_restriction_pct"],
            r["direct_pct"], r["used_as_property"]) == (14, 9, 64.29, 21.43, 0)


def test_coverage_table_over_reused_pairs_only():
    pairs = [
        {"dataset": "github", "ontology": "A", "pattern": "p1", "n_reused": 2,
         "n_pattern_entities": 8, "coverage_pct": 25.0, "complete": 0},
        {"dataset": "github", "ontology": "A", "pattern": "p2", "n_reused": 4,
         "n_pattern_entities": 4, "coverage_pct": 100.0, "complete": 1},
        {"dataset": "github", "ontology": "B", "pattern": "p1", "n_reused": 1,
         "n_pattern_entities": 8, "coverage_pct": 12.5, "complete": 0},
        {"dataset": "github", "ontology": "B", "pattern": "p9", "n_reused": 0,
         "n_pattern_entities": 5, "coverage_pct": 0.0, "complete": 0},
    ]
    (r,) = coverage_table(pairs)
    assert (r["n_reused_pairs"], r["mean_coverage_pct"], r["median_coverage_pct"],
            r["n_complete_pairs"], r["median_n_reused_entities"]) == (3, 45.83, 25.0, 1, 2)


def test_beyond_pattern_per_ontology_mean_median_and_pooled():
    per_onto = [
        # 10 entities, 2 from reused patterns -> 80 % beyond
        {"dataset": "github", "ontology": "A", "n_entities": 10,
         "n_reused_entities": 2, "n_own_entities": 8, "beyond_pattern_pct": 80.0,
         "n_C": 5, "n_OP": 3, "n_DP": 2, "added_C": 4, "added_OP": 2, "added_DP": 2},
        # 100 entities, 50 reused -> 50 %
        {"dataset": "github", "ontology": "B", "n_entities": 100,
         "n_reused_entities": 50, "n_own_entities": 50, "beyond_pattern_pct": 50.0,
         "n_C": 60, "n_OP": 30, "n_DP": 10, "added_C": 30, "added_OP": 15, "added_DP": 5},
    ]
    (r,) = beyond_pattern_table(per_onto)
    # mean (80+50)/2 = 65; pooled (8+50)/(10+100) = 52.73
    assert (r["n_ontologies"], r["mean_beyond_pattern_pct"],
            r["median_beyond_pattern_pct"], r["pooled_beyond_pattern_pct"]) == (
        2, 65.0, 65.0, 52.73)
    # the v1.x declared-kind measure: (8 + 50) / (10 + 100) declared C/OP/DP
    assert r["pooled_declared_added_pct"] == pytest.approx(52.73)
    assert (r["mean_n_C"], r["mean_added_C"]) == (32.5, 17.0)
