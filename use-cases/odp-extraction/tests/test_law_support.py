"""Ławrynowicz et al.'s minimum support, as the paper states it (review C-1).

SWJ 9(4) 2018, p.13: "a minimal support of 4 forests (i.e., 1% of 331
non-empty forests)".  The rule is 1% of the non-empty forests of the fit
population; 4 is what it gave on the paper's corpus (7 on v1.4.0).  The size
cap of 12 is an implementation guard, reported whenever it binds.  An absolute
support (4) is only a labelled sensitivity row.
"""
import json
import subprocess
import sys

import pytest

from conftest import USECASE
from test_make_gt import _write

from extractbench.lawrynowicz.support import min_support_from_rule

RUNNER = USECASE / "tools" / "run_method_eval.py"
PFX = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""


@pytest.mark.parametrize("n_nonempty, n_empty, want", [
    (331, 0, 4),        # the paper's corpus: "4 forests (i.e., 1% of 331)"
    (668, 17, 7),       # v1.4.0: 685 forests, 668 non-empty
    (700, 0, 7),
    (701, 3, 8),
    (200, 50, 2),
])
def test_support_is_one_percent_of_the_non_empty_forests_rounded_up(
        n_nonempty, n_empty, want):
    forests = [[object()]] * n_nonempty + [[]] * n_empty
    got = min_support_from_rule(forests, pct=1.0)
    assert got == {"support_rule": "pct", "support_pct": 1.0,
                   "n_forests": n_nonempty + n_empty,
                   "n_nonempty_forests": n_nonempty, "min_support": want}


def test_a_rule_support_below_two_is_refused():
    # 99 non-empty forests give 1: every subtree of every axiom would be
    # "frequent", and a pattern seen in one ontology is no regularity.
    with pytest.raises(ValueError, match="--law-min-support"):
        min_support_from_rule([[object()]] * 99, pct=1.0)


def test_an_absolute_support_is_taken_as_given():
    got = min_support_from_rule([[object()]] * 5 + [[]], pct=1.0, absolute=4)
    assert got == {"support_rule": "absolute", "support_pct": None,
                   "n_forests": 6, "n_nonempty_forests": 5, "min_support": 4}


# ------------------------------------------------------- the runner end to end
def _mini_corpus(tmp_path):
    root = tmp_path / "mini"
    for i in range(3):          # three ontologies with axioms
        _write(root / f"o{i}" / f"o{i}.ttl", PFX + f"""
<http://ex.org/o{i}#A> a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty <http://ex.org/o{i}#p> ;
    owl:someValuesFrom <http://ex.org/o{i}#B> ] .
<http://ex.org/o{i}#B> a owl:Class ; rdfs:subClassOf <http://ex.org/o{i}#C> .
<http://ex.org/o{i}#C> a owl:Class .
<http://ex.org/o{i}#p> a owl:ObjectProperty .
""")
    _write(root / "o3" / "o3.ttl",          # one with no axiom: empty forest
           PFX + "<http://ex.org/o3#D> a owl:Class .\n")
    return root


def _run(tmp_path, root, *extra):
    return subprocess.run(
        [sys.executable, str(RUNNER), "--corpus", str(root),
         "--out", str(tmp_path / "out"), "--methods", "law_ap", "law_cfp",
         *extra], capture_output=True, text=True)


def test_the_runner_records_the_rule_and_the_support_it_gave(tmp_path):
    r = _run(tmp_path, _mini_corpus(tmp_path), "--law-min-support-pct", "50")
    assert r.returncode == 0, r.stdout + r.stderr
    st = json.loads((tmp_path / "out" / "lawrynowicz_mining_stats.json")
                    .read_text(encoding="utf-8"))
    assert (st["support_rule"], st["support_pct"], st["n_forests"],
            st["n_nonempty_forests"], st["min_support"]) == ("pct", 50.0, 4,
                                                             3, 2)
    assert st["max_size"] == 12
    assert st["hit_max_size"] == 0 and st["cap_binds"] is False


def test_the_default_rule_refuses_a_population_too_small_for_it(tmp_path):
    r = _run(tmp_path, _mini_corpus(tmp_path))
    assert r.returncode != 0
    assert "--law-min-support" in r.stdout + r.stderr


def test_an_absolute_support_is_a_labelled_sensitivity_row(tmp_path):
    r = _run(tmp_path, _mini_corpus(tmp_path), "--law-min-support", "2",
             "--row-suffix", ":support2")
    assert r.returncode == 0, r.stdout + r.stderr
    st = json.loads((tmp_path / "out" / "lawrynowicz_mining_stats.json")
                    .read_text(encoding="utf-8"))
    assert (st["support_rule"], st["min_support"]) == ("absolute", 2)
    preds = [json.loads(l) for l in (tmp_path / "out" / "predictions.jsonl")
             .read_text(encoding="utf-8").splitlines() if l.strip()]
    assert preds and {p["method"] for p in preds} == {"law_ap:support2",
                                                      "law_cfp:support2"}


def test_a_binding_size_cap_is_reported(tmp_path):
    # With a cap of 2 the shared SubClassOf/some tree is still frequent at
    # size 2, so the cap binds and the run says so.
    r = _run(tmp_path, _mini_corpus(tmp_path), "--law-min-support", "2",
             "--law-max-size", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    st = json.loads((tmp_path / "out" / "lawrynowicz_mining_stats.json")
                    .read_text(encoding="utf-8"))
    assert st["hit_max_size"] > 0 and st["cap_binds"] is True
    assert "size cap" in r.stdout
