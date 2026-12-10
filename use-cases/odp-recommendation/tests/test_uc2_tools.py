"""tools/make_stats.py and tools/make_table.py on a synthetic grouped-results tree."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from conftest import UC


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, UC / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SCORES = {   # backend -> (map, p@1) for ontologies whose truth has DUL / has not
    "random": ((0.1, 0.0), (0.1, 0.0)),
    "doc2vec": ((0.2, 0.0), (0.3, 1.0)),
    "embed_item": ((0.3, 0.0), (0.3, 0.0)),
    "popularity": ((0.9, 1.0), (0.4, 0.0)),
    "embed_knn": ((0.9, 1.0), (0.6, 1.0)),
    "cf_jaccard": ((0.9, 1.0), (0.8, 1.0)),
}


# backend -> top-10 list of ontology i (both repeats): Doc2Vec never lists DUL,
# random lists it for every 4th ontology, popularity always first
TOPS = {"doc2vec": lambda i: "x;y", "random": lambda i: "x;dul" if i % 4 == 0 else "x;y",
        "popularity": lambda i: "dul;x"}


def _write_tree(root: Path, dataset: str, n: int, views=("all", "nodul"),
                masks=("query", "none"), scores=None) -> None:
    for view in views:
        for mask in masks:
            d = root / dataset / view / mask
            d.mkdir(parents=True, exist_ok=True)
            for b, (dul, nodul) in (scores or SCORES).items():
                per = []
                for i in range(n):
                    has_dul = i % 2 == 0
                    m, p1 = dul if has_dul else nodul
                    top = TOPS.get(b, lambda i: "x;dul")(i)
                    per.append({"ontology": f"{dataset}_{i:02d}", "group": f"g{i // 2}",
                                "truth": "dul;x" if has_dul else "x",
                                "map": m, "precision@1": p1, "recall@10": m,
                                "ndcg@10": m, "mrr": m, "map_by_repeat": [m, m],
                                "top_by_repeat": [top, top]})
                summary = {"n_ontologies": n, "n_groups": n // 2, "mask": mask,
                           "mean_map": sum(r["map"] for r in per) / n,
                           "mean_precision@1": sum(r["precision@1"] for r in per) / n,
                           "map_by_repeat": [sum(r["map"] for r in per) / n] * 2}
                (d / f"{b}.json").write_text(json.dumps(
                    {"summary": summary, "per_ontology": per, "backend": b,
                     "information": {"random": "none", "doc2vec": "documentation",
                                     "embed_item": "documentation"}.get(b, "reuse_matrix"),
                     "view": view, "mask": mask,
                     "catalog": ["x", "y"] if view == "nodul" else ["dul", "x", "y"]}),
                    encoding="utf-8")
        (root / dataset / "run.json").write_text(json.dumps(
            {"release_version": "v9.9.9", "dataset": dataset}), encoding="utf-8")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture()
def stats(tmp_path):
    res = tmp_path / "results"
    _write_tree(res, "github", 24)
    _write_tree(res, "noOBO", 8, views=("all",), masks=("query",))
    out = tmp_path / "stats"
    _load("make_stats").main(["--results", str(res), "--out-dir", str(out),
                              "--n-boot", "500"])
    return out


def test_headline_has_cluster_and_ontology_intervals(stats):
    rows = _rows(stats / "reco_headline.csv")
    cf = [r for r in rows if r["dataset"] == "github" and r["view"] == "all"
          and r["mask"] == "query" and r["recommender"] == "cf_jaccard"][0]
    assert int(cf["n"]) == 24 and int(cf["n_groups"]) == 12
    assert float(cf["map"]) == pytest.approx(0.85)
    assert float(cf["cluster_ci_lo"]) <= 0.85 <= float(cf["cluster_ci_hi"])
    assert float(cf["p_at_1"]) == pytest.approx(1.0)
    assert {r["dataset"] for r in rows} == {"github", "noOBO"}
    assert len(rows) == 6 * 4 + 6            # github 2 views x 2 masks, noOBO 1 x 1


def test_paired_tests_report_both_tests_with_holm(stats):
    rows = _rows(stats / "reco_paired_tests.csv")
    fam = [r for r in rows if (r["dataset"], r["view"], r["mask"]) == ("github", "all", "query")]
    assert len(fam) >= 5
    for r in fam:
        assert float(r["p_sign_groups_holm"]) >= float(r["p_sign_groups"]) - 1e-12
        expect = (float(r["ci_lo"]) > 0 or float(r["ci_hi"]) < 0) \
            and float(r["p_sign_groups_holm"]) < 0.05
        assert r["both_tests_holm"] == ("yes" if expect else "no")
        assert r["direction"] == ("a>b" if float(r["ci_lo"]) > 0 else "")
    cf_pop = [r for r in fam if (r["method_a"], r["method_b"]) == ("cf_jaccard", "popularity")][0]
    # CF wins on the 12 no-DUL ontologies (6 groups) and ties on the DUL ones
    assert cf_pop["group_win_loss_tie"] == "12/0/0"
    assert float(cf_pop["mean_delta"]) == pytest.approx(0.2)


def test_paired_tests_say_which_way_a_verdict_goes(tmp_path):
    # Doc2Vec below random everywhere: a significant LOSS, reported as a<b
    scores = dict(SCORES, doc2vec=((0.0, 0.0), (0.0, 0.0)))
    res = tmp_path / "results"
    _write_tree(res, "github", 24, views=("all",), masks=("query",), scores=scores)
    out = tmp_path / "stats"
    _load("make_stats").main(["--results", str(res), "--out-dir", str(out),
                              "--n-boot", "500"])
    rows = _rows(out / "reco_paired_tests.csv")
    d2v = [r for r in rows if (r["method_a"], r["method_b"]) == ("doc2vec", "random")][0]
    assert float(d2v["mean_delta"]) == pytest.approx(-0.1)
    assert d2v["group_win_loss_tie"] == "0/12/0"
    assert d2v["direction"] == "a<b"
    assert d2v["both_tests_holm"] == "yes" and d2v["verdict"] == "a<b"
    for r in rows:
        if r["both_tests_holm"] == "yes":
            assert r["direction"] in ("a>b", "a<b")


def test_dul_split_is_descriptive(stats):
    # D-1: the strata are defined by the truth, so the split carries no test and
    # no verdict, only means; the no-DUL view is in the paired tests, not here
    rows = _rows(stats / "reco_dul_split.csv")
    assert rows and not {"p_sign_groups", "p_sign_groups_holm", "both_tests_holm", "verdict",
                         "direction", "ci_lo", "holm_family_size"} & set(rows[0])
    assert {r["subset"] for r in rows} == {"truth_with_dul", "truth_without_dul"}
    got = {(r["dataset"], r["mask"], r["subset"], r["recommender"]): r for r in rows}
    assert float(got[("github", "query", "truth_with_dul", "popularity")]["map"]) == pytest.approx(0.9)
    assert float(got[("github", "query", "truth_without_dul", "popularity")]["map"]) == pytest.approx(0.4)
    assert float(got[("github", "query", "truth_without_dul", "cf_jaccard")]["map"]) == pytest.approx(0.8)
    assert int(got[("github", "query", "truth_with_dul", "cf_jaccard")]["n"]) == 12
    assert int(got[("github", "query", "truth_with_dul", "cf_jaccard")]["n_groups"]) == 12


def test_share_of_top10_lists_with_dul(stats):
    rows = _rows(stats / "reco_dul_rank.csv")
    got = {(r["dataset"], r["view"], r["mask"], r["recommender"]): r for r in rows}
    d2v = got[("github", "all", "query", "doc2vec")]
    rnd = got[("github", "all", "query", "random")]
    pop = got[("github", "all", "query", "popularity")]
    assert int(d2v["n_lists_dul_truth"]) == 24          # 12 DUL-truth ontologies x 2 repeats
    assert float(d2v["share_dul_truth_lists_with_dul"]) == 0.0
    assert float(rnd["share_dul_truth_lists_with_dul"]) == pytest.approx(0.5)
    assert float(rnd["share_lists_with_dul"]) == pytest.approx(0.25)
    assert float(pop["share_lists_dul_first"]) == pytest.approx(1.0)
    assert not any(r["view"] == "nodul" for r in rows)  # DUL is not in that catalogue


def test_every_family_has_the_fixed_comparisons_of_the_protocol(stats):
    mod = _load("make_stats")
    want = [c[0] for c in mod.FAMILIES["protocol"]]
    assert len(want) == 10 and "popularity vs embedding retrieval" in want
    assert not any("random" in c and "CF" in c for c in want)     # D-7: no CF vs random
    fams: dict = {}
    for r in _rows(stats / "reco_paired_tests.csv"):
        fams.setdefault((r["dataset"], r["view"], r["mask"]), []).append(r)
    assert len(fams) == 4 + 1
    for key, fam in fams.items():
        assert sorted(r["comparison"] for r in fam) == sorted(want), key
        assert {r["holm_family_size"] for r in fam} == {"10"}, key


def test_the_family_without_popularity_vs_retrieval_differs_by_that_row_only(stats, tmp_path):
    out9 = tmp_path / "stats9"
    _load("make_stats").main(["--results", str(tmp_path / "results"), "--out-dir", str(out9),
                              "--n-boot", "500", "--family", "without-popularity-vs-retrieval"])

    def key(r):
        return (r["dataset"], r["view"], r["mask"], r["comparison"])
    a = {key(r): r for r in _rows(stats / "reco_paired_tests.csv")}
    b = {key(r): r for r in _rows(out9 / "reco_paired_tests.csv")}
    assert not set(b) - set(a)
    assert {k[3] for k in set(a) - set(b)} == {"popularity vs embedding retrieval"}
    assert len(set(a) - set(b)) == 5                    # one row in each of the 5 families
    holm_cols = {"p_sign_groups_holm", "p_sign_ontologies_holm", "holm_family_size",
                 "both_tests_holm", "verdict", "best_possible_p_holm", "can_reach_alpha"}
    for k, rb in b.items():
        assert rb["holm_family_size"] == "9"
        assert {c: v for c, v in a[k].items() if c not in holm_cols} == \
            {c: v for c, v in rb.items() if c not in holm_cols}


def test_a_missing_backend_fails_instead_of_shrinking_the_family(tmp_path):
    res = tmp_path / "results"
    _write_tree(res, "github", 24, views=("all",), masks=("query",))
    (res / "github" / "all" / "query" / "doc2vec.json").unlink()
    mod = _load("make_stats")
    out = tmp_path / "s"
    with pytest.raises(SystemExit) as e:
        mod.main(["--results", str(res), "--out-dir", str(out), "--n-boot", "200"])
    assert "doc2vec" in str(e.value) and "github/all/query" in str(e.value)
    assert not (out / "reco_paired_tests.csv").exists()
    mod.main(["--results", str(res), "--out-dir", str(out), "--n-boot", "200",
              "--allow-missing"])
    rows = _rows(out / "reco_paired_tests.csv")
    assert len(rows) == 10 and {r["holm_family_size"] for r in rows} == {"10"}
    miss = [r for r in rows if "doc2vec" in (r["method_a"], r["method_b"])]
    assert len(miss) == 4
    for r in miss:
        assert r["verdict"] == "missing" and r["both_tests_holm"] == "no"
        assert float(r["p_sign_groups"]) == 1.0 and float(r["p_sign_groups_holm"]) == 1.0


def test_every_verdict_is_on_the_group_unit(stats):
    # D-2: the verdict is the group sign test (Holm) and the cluster CI pointing
    # the same way; the ontology-level numbers are a contrast, never a verdict
    rows = _rows(stats / "reco_paired_tests.csv")
    assert "both_tests_ontology_holm" not in rows[0] and "direction_ontology" not in rows[0]
    assert "p_sign_ontologies" in rows[0]
    for r in rows:
        expect = (r["direction"] if r["direction"] and float(r["p_sign_groups_holm"]) < 0.05
                  else "not shown")
        assert r["verdict"] == expect
        assert (r["both_tests_holm"] == "yes") == (r["verdict"] in ("a>b", "a<b"))


def test_power_statement(stats):
    mod = _load("make_stats")
    # the best two-sided sign-test p with g non-tied groups is 2^(1-g); Holm
    # multiplies the smallest p of a family of m by m
    assert mod.min_nontied_groups(10, 0.05) == 9 and mod.min_nontied_groups(9, 0.05) == 9
    assert mod.min_nontied_groups(1, 0.05) == 6
    got = {(r["dataset"], r["view"], r["mask"]): r for r in _rows(stats / "reco_power.csv")}
    gh = got[("github", "all", "query")]
    assert int(gh["n_groups"]) == 12 and int(gh["holm_family_size"]) == 10
    assert int(gh["min_nontied_groups"]) == 9 and gh["any_comparison_can_pass"] == "yes"
    pr = got[("noOBO", "all", "query")]
    assert int(pr["n_groups"]) == 4 and pr["any_comparison_can_pass"] == "no"
    assert "9 non-tied groups" in pr["statement"]
    for r in _rows(stats / "reco_paired_tests.csv"):
        w, l, _t = map(int, r["group_win_loss_tie"].split("/"))
        assert int(r["n_nontied_groups"]) == w + l
        assert r["can_reach_alpha"] == ("yes" if w + l >= 9 else "no")
        assert float(r["best_possible_p_holm"]) == pytest.approx(
            min(1.0, 10 * 2.0 ** (1 - (w + l))), abs=1e-4)


def test_holm_adjusts_the_exact_group_p_not_a_rounded_one():
    # 42 group wins and 20 losses: p = 0.0071487. Third-smallest after three
    # tiny p of a family of 10, Holm multiplies it by 7: 0.05004, not shown.
    # Rounded to 0.0071 first, it would pass (0.0497).
    from recobench.stats import sign_test_p
    mod = _load("make_stats")
    n = 62
    a = [{"ontology": f"o{i}", "group": f"g{i}", "map": 1.0 if i < 42 else 0.0}
         for i in range(n)]
    b = [{"ontology": f"o{i}", "group": f"g{i}", "map": 0.0 if i < 42 else 1.0}
         for i in range(n)]
    row = mod._paired_row(a, b, 500, 0, 0.05)
    assert row["direction"] == "a>b"
    tiny = dict(row, p_sign_groups=1e-9, p_sign_ontologies=1e-9)
    null = dict(row, p_sign_groups=1.0, p_sign_ontologies=1.0, direction="")
    fam = [dict(tiny), dict(tiny), dict(tiny), row] + [dict(null) for _ in range(6)]
    mod._apply_holm(fam, 0.05)
    assert row["verdict"] == "not shown" and row["both_tests_holm"] == "no"
    assert float(row["p_sign_groups_holm"]) == pytest.approx(7 * sign_test_p(42, 20),
                                                             abs=1e-6)
    assert float(row["p_sign_groups_holm"]) >= 0.05
    assert fam[0]["verdict"] == "a>b"


def test_p_values_are_written_with_six_decimals(stats):
    for r in _rows(stats / "reco_paired_tests.csv"):
        for c in ("p_sign_groups", "p_sign_groups_holm", "p_sign_ontologies",
                  "p_sign_ontologies_holm"):
            assert len(r[c].split(".")[-1]) <= 6, (c, r[c])


def test_table_for_both_datasets(stats, tmp_path):
    out = tmp_path / "table"
    _load("make_table").main(["--stats-dir", str(stats), "--out-dir", str(out)])
    tex = (out / "table_uc2.tex").read_text(encoding="utf-8")
    md = (out / "table_uc2.md").read_text(encoding="utf-8")
    assert "$n = 24$" in tex and "$n = 8$" in tex       # n from the data
    assert "12 groups" in tex and "4 groups" in tex
    for heading in ("No information", "Pattern documentation only",
                    "With the ODP-Reuse reuse matrix"):
        assert heading in tex and heading in md
    assert "0.850" in tex                               # CF (Jaccard) GitHub MAP
    assert tex.index("Random ranking") < tex.index("Doc2Vec") < tex.index("Popularity prior")


def test_hashed_copy_of_a_grouped_result_tree(tmp_path):
    src = tmp_path / "plain" / "github"
    d = src / "all" / "query"
    d.mkdir(parents=True)
    (d / "cf_jaccard.json").write_text(json.dumps({
        "summary": {"mean_map": 0.5}, "catalog": ["agentrole", "dul"],
        "per_ontology": [{"ontology": "acme_repo_one", "group": "acme/repo",
                          "truth": "agentrole;dul", "map": 0.5,
                          "top_by_repeat": ["dul;agentrole", "agentrole;dul"]}]}),
        encoding="utf-8")
    (src / "run.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "hashed"
    mod = _load("hash_reco_results")
    mod.main(["--in-dir", str(src), "--out-dir", str(out)])
    got = json.loads((out / "all" / "query" / "cf_jaccard.json").read_text(encoding="utf-8"))
    text = json.dumps(got)
    for plain in ("acme", "agentrole", "dul"):
        assert plain not in text, plain
    row = got["per_ontology"][0]
    h = mod.hash_id
    assert row["truth"] == f"{h('agentrole')};{h('dul')}"
    assert row["top_by_repeat"][0] == f"{h('dul')};{h('agentrole')}"
    assert row["group"] == h("acme/repo")
    assert got["catalog"] == [h("agentrole"), h("dul")]
    assert row["map"] == 0.5
    assert not (out / "run.json").exists()       # run records are not copied
