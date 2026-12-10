"""tools/score_uc1.py: every Table 8 number from per-ontology outputs.

Three ontologies with hand-made clusterings.  Universe order a..f.
  g1 (GitHub)  GT {A: a,b,c}
  g2 (GitHub)  GT {A: a,b,c ; B: d,e}; its run failed (parse error)
  n1 (P&R)     GT {C: p,q}
ARI values used below, by hand:
  [A,A,A,N,N,N] vs [0,0,0,1,1,1]      -> 1
  [A,A,A,N,N,N] vs [0,1,0,1,0,1]      -> (2 - 36/15) / (6 - 36/15) = -1/9
  [A,A,A,N,N,N] vs [0,0,0,1,1,2]      -> (4 - 24/15) / (5 - 24/15) = 12/17
"""
import csv
import json
import subprocess
import sys

import pytest

from conftest import USECASE, REPO

sys.path.insert(0, str(REPO / "pipeline"))
from build_release import hash_iri  # noqa: E402

from extractbench import provenance as P  # noqa: E402

SCORER = USECASE / "tools" / "score_uc1.py"
G1 = [f"http://ex.org/g1#{c}" for c in "abcdef"]
G2 = [f"http://ex.org/g2#{c}" for c in "abcdef"]
N1 = [f"http://ex.org/n1#{c}" for c in "pqrs"]
N2 = [f"http://ex.org/n2#{c}" for c in "xyz"]
CONSISTENT = {"tool": "make_gt.py", "consistent_with_view": True, "refused": "",
              "n_mismatches": 0, "n_hosts_without_gt": 0}


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_gt(tmp_path, meta=None, extra_hosts=(), name="gt"):
    """The frozen ground truth as make_gt.py writes it.  ``meta``: keys that
    override a consistent gt_meta.json; ``False`` writes none."""
    gt = tmp_path / name
    hosts = [("github", "g1", G1), ("github", "g2", G2), ("noOBO", "n1", N1),
             *extra_hosts]
    _jsonl(gt / "gt_hosts.jsonl", [
        {"dataset": d, "ontology_id": o, "entities": e, "n_entities": len(e)}
        for d, o, e in hosts])
    _jsonl(gt / "gt_instances.jsonl", [
        {"dataset": "github", "ontology_id": "g1", "pattern": "A",
         "entities": G1[:3]},
        {"dataset": "github", "ontology_id": "g2", "pattern": "A",
         "entities": G2[:3]},
        {"dataset": "github", "ontology_id": "g2", "pattern": "B",
         "entities": G2[3:5]},
        {"dataset": "noOBO", "ontology_id": "n1", "pattern": "C",
         "entities": N1[:2]}])
    if meta is not False:
        (gt / "gt_meta.json").write_text(
            json.dumps({**CONSISTENT, **(meta or {})}), encoding="utf-8")
    return gt


def make_groups(tmp_path, one_repo=False, fmt="uc2", missing=(),
                name="groups.csv"):
    """Repository groups.  ``uc2``: the frozen file of the recommendation use
    case (groups/v2.0.0/groups.csv: dataset, ontology_id, base_group, group);
    ``uc1``: the file older make_gt.py versions wrote (with group_source)."""
    rows = [("github", "g1", "x/one"),
            ("github", "g2", "x/one" if one_repo else "x/two"),
            ("noOBO", "n1", "fam1")]
    path = tmp_path / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if fmt == "uc2":
            w.writerow(["dataset", "ontology_id", "base_group", "group"])
            for d, o, g in rows:
                if o not in missing:
                    w.writerow([d, o, g, g])
        else:
            w.writerow(["dataset", "ontology_id", "group", "group_source"])
            for d, o, g in rows:
                if o not in missing:
                    w.writerow([d, o, f"{d}:{g}", "download_log"])
    return path


def cand(config, sil, labels):
    return {"config": config, "silhouette": sil, "labels": labels}


def make_run(tmp_path, name="run", hashed=False):
    h = (lambda e: hash_iri(e)) if hashed else (lambda e: e)
    recs = [
        {"dataset": "github", "ontology_id": "g1", "error": "",
         "entities": [h(e) for e in G1],
         "embedders": {
             "owl2vec": {"error": "", "clusterers": {
                 "kmeans": [cand("kmeans_k2", .9, [0, 0, 0, 1, 1, 1]),
                            cand("kmeans_k3", .1, [0, 1, 2, 0, 1, 2])],
                 "hdbscan": [cand("hdbscan_mcs2", .5, [0, 0, 0, -1, -1, -1])]}},
             "rdf2vec": {"error": "", "clusterers": {
                 "kmeans": [cand("kmeans_k2", .7, [0, 1, 0, 1, 0, 1]),
                            cand("kmeans_k3", .2, [0, 0, 0, 1, 1, 2])],
                 "hdbscan": []}}}},
        {"dataset": "github", "ontology_id": "g2", "error": "parse_error: x",
         "entities": [], "embedders": {}},
        {"dataset": "noOBO", "ontology_id": "n1", "error": "",
         "entities": [h(e) for e in N1],
         "embedders": {
             "owl2vec": {"error": "", "clusterers": {
                 "kmeans": [cand("kmeans_k2", .3, [0, 0, 1, 1])],
                 "hdbscan": []}},
             "rdf2vec": {"error": "", "clusterers": {"kmeans": [],
                                                     "hdbscan": []}}}},
    ]
    run = tmp_path / name
    for i, r in enumerate(recs):
        p = run / "onto" / r["dataset"] / f"{i:04d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r), encoding="utf-8")
    return run


def make_methods(tmp_path, hashed=False):
    h = (lambda e: hash_iri(e)) if hashed else (lambda e: e)
    p = tmp_path / ("methods_h.jsonl" if hashed else "methods.jsonl")
    _jsonl(p, [
        {"dataset": "github", "ontology": "g1", "method": "connected_components",
         "clusters": [[h(e) for e in G1[:3]], [h(e) for e in G1[3:]]]},
        {"dataset": "github", "ontology": "g1", "method": "namespace",
         "clusters": [[h(e) for e in G1]]},
        {"dataset": "github", "ontology": "g1", "method": "all_in_one",
         "clusters": [[h(e) for e in G1]]}])
    return p


def scorer_cmd(tmp_path, gt, out="out", runs=(), methods=(), groups=None,
               extra=()):
    cmd = [sys.executable, str(SCORER), "--gt", str(gt), "--out",
           str(tmp_path / out), "--reps", "5", "--n-boot", "2000"]
    for v, r in runs:
        cmd += ["--run", f"{v}={r}"]
    for v, m in methods:
        cmd += ["--methods", f"{v}={m}"]
    for g in ([groups] if isinstance(groups, (str, type(tmp_path))) else
              list(groups or ())):
        cmd += ["--groups", str(g)]
    return cmd + list(extra)


def run_scorer(tmp_path, gt, **kw):
    return subprocess.run(scorer_cmd(tmp_path, gt, **kw), capture_output=True,
                          text=True)


def score(tmp_path, gt, out="out", runs=(), methods=(), groups=None, extra=()):
    r = run_scorer(tmp_path, gt, out=out, runs=runs, methods=methods,
                   groups=groups, extra=extra)
    assert r.returncode == 0, r.stdout + r.stderr
    return tmp_path / out


def per_onto(out):
    rows = list(csv.DictReader((out / "per_ontology.csv").open(encoding="utf-8")))
    return {(r["variant"], r["view"], r["ontology_id"], r["row"]): r for r in rows}


@pytest.fixture
def scored(tmp_path):
    gt = make_gt(tmp_path)
    out = score(tmp_path, gt, runs=[("plain", make_run(tmp_path))],
                methods=[("plain", make_methods(tmp_path))],
                groups=make_groups(tmp_path))
    return tmp_path, gt, out


def test_silhouette_selects_the_unsupervised_configuration(scored):
    _t, _g, out = scored
    p = per_onto(out)
    r = p[("plain", "all", "g1", "owl2vec+kmeans")]
    assert r["config"] == "kmeans_k2" and float(r["ari"]) == pytest.approx(1.0)
    r = p[("plain", "all", "g1", "rdf2vec+kmeans")]
    assert r["config"] == "kmeans_k2" and float(r["ari"]) == pytest.approx(-1 / 9)
    # HDBSCAN noise is the "none" block: {a,b,c} + noise reproduces the GT.
    assert float(p[("plain", "all", "g1", "owl2vec+hdbscan")]["ari"]) == \
        pytest.approx(1.0)


def test_oracle_takes_the_best_grid_configuration_per_metric(scored):
    _t, _g, out = scored
    r = per_onto(out)[("plain", "all", "g1", "rdf2vec+kmeans:oracle")]
    assert float(r["ari"]) == pytest.approx(12 / 17)


def test_failed_and_empty_runs_abstain_but_stay_in_the_population(scored):
    _t, _g, out = scored
    p = per_onto(out)
    r = p[("plain", "all", "g2", "owl2vec+kmeans")]
    assert r["abstained"] == "1" and float(r["ari"]) == 0.0
    assert p[("plain", "all", "g1", "rdf2vec+hdbscan")]["abstained"] == "1"
    summ = {(r["variant"], r["dataset"], r["view"], r["row"], r["metric"]): r
            for r in csv.DictReader((out / "summary.csv").open(encoding="utf-8"))}
    s = summ[("plain", "github", "all", "owl2vec+kmeans", "ari")]
    assert s["n"] == "2" and float(s["mean"]) == pytest.approx(0.5)


def test_degenerate_partitions_and_reference_methods(scored):
    _t, _g, out = scored
    p = per_onto(out)
    for o in ("g1", "g2", "n1"):
        assert float(p[("plain", "all", o, "one_cluster")]["ari"]) == 0.0
        assert float(p[("plain", "all", o, "singletons")]["ari"]) == 0.0
    # one cluster vs {a,b,c}: P = 3/6, R = 1 -> F1 = 2/3
    assert float(p[("plain", "all", "g1", "one_cluster")]["mf1_legacy"]) == \
        pytest.approx(2 / 3)
    assert float(p[("plain", "all", "g1", "connected_components")]["ari"]) == \
        pytest.approx(1.0)
    assert float(p[("plain", "all", "g1", "namespace")]["ari"]) == 0.0
    assert p[("plain", "all", "g2", "connected_components")]["abstained"] == "1"


def test_ge3_view_keeps_only_instances_of_three_or_more(scored):
    _t, _g, out = scored
    p = per_onto(out)
    assert ("plain", "ge3", "n1", "one_cluster") not in p
    assert p[("plain", "ge3", "g2", "one_cluster")]["n_gt"] == "1"
    assert p[("plain", "all", "g2", "one_cluster")]["n_gt"] == "2"


def test_random_nulls_match_k_and_cluster_sizes(scored):
    _t, _g, out = scored
    p = per_onto(out)
    assert p[("plain", "all", "g1", "owl2vec+kmeans:random_k")]["n_pred"] == "2"
    rs = p[("plain", "all", "g1", "owl2vec+hdbscan:random_sizes")]
    assert rs["n_pred"] == "1"
    assert float(p[("plain", "all", "g1", "owl2vec+kmeans:grid_null")]["ari"]) \
        <= 1.0


def test_hashed_run_is_aligned_through_the_iri_hash(tmp_path):
    gt = make_gt(tmp_path)
    out = score(tmp_path, gt,
                runs=[("plain", make_run(tmp_path, "rp")),
                      ("hashed", make_run(tmp_path, "rh", hashed=True))],
                methods=[("plain", make_methods(tmp_path)),
                         ("hashed", make_methods(tmp_path, hashed=True))])
    p = per_onto(out)
    keys = [k for k in p if k[0] == "plain"]
    assert keys
    for k in keys:
        h = p[("hashed",) + k[1:]]
        for m in ("ari", "ceaf_f1", "mf1_legacy", "mf1_penalised", "abstained"):
            assert h[m] == p[k][m], (k, m)


@pytest.mark.parametrize("fmt", ["uc2", "uc1"])
def test_group_bootstrap_resamples_repositories(tmp_path, fmt):
    gt = make_gt(tmp_path)
    out = score(tmp_path, gt, runs=[("plain", make_run(tmp_path))],
                groups=make_groups(tmp_path, one_repo=True, fmt=fmt))
    summ = {(r["dataset"], r["view"], r["row"], r["metric"]): r
            for r in csv.DictReader((out / "summary.csv").open(encoding="utf-8"))}
    s = summ[("github", "all", "owl2vec+kmeans", "ari")]
    # g1 = 1, g2 = 0, both in one repository: every group resample is the
    # same pair -> the interval collapses to the mean; per-ontology it does not.
    assert s["n_groups"] == "1"
    assert (float(s["gci_lo"]), float(s["gci_hi"])) == pytest.approx((0.5, 0.5))
    assert (float(s["ci_lo"]), float(s["ci_hi"])) == pytest.approx((0.0, 1.0))


def test_paired_differences_and_holm(scored):
    _t, _g, out = scored
    rows = list(csv.DictReader((out / "paired.csv").open(encoding="utf-8")))
    r = next(x for x in rows if x["variant"] == "plain" and x["dataset"] ==
             "github" and x["view"] == "all" and x["metric"] == "ari"
             and x["a"] == "owl2vec+kmeans" and x["b"] == "one_cluster")
    assert r["n"] == "2" and float(r["mean_delta"]) == pytest.approx(0.5)
    assert r["wins"] == "1" and r["ties"] == "1" and r["losses"] == "0"
    assert float(r["p_holm"]) >= float(r["p_sign"])


def test_oracle_table_reports_the_gap_to_silhouette_selection(scored):
    _t, _g, out = scored
    rows = list(csv.DictReader((out / "oracle.csv").open(encoding="utf-8")))
    r = next(x for x in rows if x["variant"] == "plain" and x["dataset"] ==
             "github" and x["view"] == "all" and x["config"] ==
             "rdf2vec+kmeans" and x["metric"] == "ari")
    # g1: unsup -1/9, oracle 12/17; g2 abstains (0, 0).
    assert float(r["unsup"]) == pytest.approx((-1 / 9) / 2)
    assert float(r["oracle"]) == pytest.approx((12 / 17) / 2)
    assert float(r["gap"]) == pytest.approx((12 / 17 + 1 / 9) / 2)
    assert {x["config"] for x in rows} == {
        "owl2vec+kmeans", "owl2vec+hdbscan", "rdf2vec+kmeans", "rdf2vec+hdbscan"}


def test_scores_are_reproducible_byte_for_byte(tmp_path):
    gt = make_gt(tmp_path)
    run = make_run(tmp_path)
    groups = make_groups(tmp_path)
    a = score(tmp_path, gt, "a", runs=[("plain", run)], groups=groups)
    b = score(tmp_path, gt, "b", runs=[("plain", run)], groups=groups,
              extra=["--workers", "2"])
    for f in ("per_ontology.csv", "summary.csv", "paired.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_writes_a_latex_table_per_variant_and_view(scored):
    _t, _g, out = scored
    tex = (out / "table8_plain_all.tex").read_text(encoding="utf-8")
    assert "OWL2Vec" in tex and "Singletons" in tex and "0.500" in tex
    assert (out / "table8_plain_ge3.tex").is_file()


def write_methods(path, recs, hashed=False):
    """A predictions.jsonl from (dataset, ontology, method, clusters) with
    the clusters in plain IRIs; ``hashed`` maps them as the twin does."""
    h = hash_iri if hashed else (lambda e: e)
    _jsonl(path, [{"dataset": d, "ontology": o, "method": m,
                   "clusters": [[h(e) for e in c] for c in cl]}
                  for d, o, m, cl in recs])
    return path


def _meta(out):
    return json.loads((out / "score_meta.json").read_text(encoding="utf-8"))


def _csv(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------- C-3: the ground truth
def test_a_ground_truth_inconsistent_with_the_release_is_refused(tmp_path):
    gt = make_gt(tmp_path, meta={"consistent_with_view": False,
                                 "n_mismatches": 2})
    run = make_run(tmp_path)
    r = run_scorer(tmp_path, gt, runs=[("plain", run)])
    assert r.returncode != 0
    assert "consistent_with_view" in r.stdout + r.stderr
    assert not (tmp_path / "out" / "per_ontology.csv").exists()
    out = score(tmp_path, gt, "preview", runs=[("plain", run)],
                extra=["--allow-inconsistent-gt"])
    meta = _meta(out)
    assert meta["gt"]["consistent"] is False
    assert meta["gt"]["allow_inconsistent_gt"] is True


def test_a_ground_truth_without_its_meta_is_refused(tmp_path):
    gt = make_gt(tmp_path, meta=False)
    r = run_scorer(tmp_path, gt, runs=[("plain", make_run(tmp_path))])
    assert r.returncode != 0 and "gt_meta.json" in r.stdout + r.stderr


def test_a_ground_truth_refused_for_machine_paths_is_never_scored(tmp_path):
    gt = make_gt(tmp_path, meta={"consistent_with_view": False,
                                 "refused": "machine_path_iris"})
    r = run_scorer(tmp_path, gt, runs=[("plain", make_run(tmp_path))],
                   extra=["--allow-inconsistent-gt"])
    assert r.returncode != 0 and "machine_path_iris" in r.stdout + r.stderr


def test_hosts_without_ground_truth_are_refused_and_counted(tmp_path):
    # n2 has a universe and no instance: the release and the ground truth
    # were built from different code or files.  Rebuild, never score around.
    gt = make_gt(tmp_path, extra_hosts=[("noOBO", "n2", N2)])
    run = make_run(tmp_path)
    r = run_scorer(tmp_path, gt, runs=[("plain", run)])
    text = r.stdout + r.stderr
    assert r.returncode != 0 and "noOBO/n2" in text and "rebuild" in text
    out = score(tmp_path, gt, "preview", runs=[("plain", run)],
                extra=["--allow-inconsistent-gt"])
    meta = _meta(out)
    assert meta["n_hosts_without_gt"] == 1
    assert meta["hosts_without_gt"] == ["noOBO/n2"]
    assert not any(k[2] == "n2" for k in per_onto(out))


def test_a_consistent_ground_truth_has_no_host_without_gt(scored):
    _t, _g, out = scored
    meta = _meta(out)
    assert meta["n_hosts_without_gt"] == 0 and meta["gt"]["consistent"] is True


# ------------------------------------------------- C-5: UC2's groups
def test_a_scored_ontology_without_a_group_is_refused(tmp_path):
    gt = make_gt(tmp_path)
    r = run_scorer(tmp_path, gt, runs=[("plain", make_run(tmp_path))],
                   groups=make_groups(tmp_path, missing=("n1",)))
    assert r.returncode != 0 and "noOBO/n1" in r.stdout + r.stderr


def test_a_groups_file_without_a_dataset_column_needs_a_dataset_prefix(
        tmp_path):
    gt = make_gt(tmp_path)
    run = make_run(tmp_path)
    gh, pr = tmp_path / "gh.csv", tmp_path / "pr.csv"
    gh.write_text("ontology_id,base_group,group\n"
                  "g1,x/one,x/one\ng2,x/one,x/one\n", encoding="utf-8")
    pr.write_text("ontology_id,base_group,group\nn1,fam1,fam1\n",
                  encoding="utf-8")
    r = run_scorer(tmp_path, gt, runs=[("plain", run)], groups=[gh, pr])
    assert r.returncode != 0 and "DATASET=" in r.stdout + r.stderr
    out = score(tmp_path, gt, "ok", runs=[("plain", run)],
                groups=[f"github={gh}", f"noOBO={pr}"])
    summ = {(x["dataset"], x["view"], x["row"], x["metric"]): x
            for x in _csv(out / "summary.csv")}
    assert summ[("github", "all", "owl2vec+kmeans", "ari")]["n_groups"] == "1"
    assert summ[("noOBO", "all", "owl2vec+kmeans", "ari")]["n_groups"] == "1"


def _per_rows(values, ds="github", view="all", variant="plain"):
    """per_ontology rows from {row: {ontology_id: value of every metric}}."""
    return [{"variant": variant, "dataset": ds, "view": view, "row": row,
             "ontology_id": o, "ari": v, "ceaf_f1": v, "mf1_legacy": v,
             "mf1_penalised": v, "abstained": 0}
            for row, vals in values.items() for o, v in vals.items()]


def test_paired_decides_by_groups_with_holm_as_uc2_does():
    import score_uc1
    ids = [f"o{i:02d}" for i in range(14)]
    per = _per_rows({"owl2vec+kmeans": dict.fromkeys(ids, 1.0),
                     "one_cluster": dict.fromkeys(ids, 0.0)})
    groups = {("github", o): f"r{i % 12}" for i, o in enumerate(ids)}
    r = next(x for x in score_uc1.paired(per, groups, 500)
             if x["metric"] == "ari")
    assert (r["a"], r["b"], r["family"]) == ("owl2vec+kmeans", "one_cluster",
                                             "main")
    assert r["n"] == 14 and r["n_groups"] == 12
    assert (r["g_wins"], r["g_losses"], r["g_ties"]) == (12, 0, 0)
    assert r["p_sign"] == pytest.approx(2 / 2 ** 14)
    assert r["p_group"] == pytest.approx(2 / 2 ** 12)
    assert r["p_holm_group"] == pytest.approx(r["p_group"])   # family of one
    assert r["direction"] == "a>b" and r["verdict"] == "a>b"


def test_a_difference_carried_by_one_repository_gets_no_verdict():
    import score_uc1
    ids = [f"o{i:02d}" for i in range(14)]
    per = _per_rows({
        "owl2vec+kmeans": {o: (1.0 if i < 12 else 0.0) for i, o in enumerate(ids)},
        "singletons": {o: (0.0 if i < 12 else 0.5) for i, o in enumerate(ids)}})
    groups = {("github", o): ("big" if i < 12 else f"s{i}")
              for i, o in enumerate(ids)}
    r = next(x for x in score_uc1.paired(per, groups, 500)
             if x["metric"] == "ari")
    # 12 of 14 ontologies win (p = 0.013), but they are one repository:
    # one group wins and two lose.
    assert r["p_sign"] == pytest.approx(2 * (1 + 14 + 91) / 2 ** 14)
    assert (r["g_wins"], r["g_losses"], r["p_group"]) == (1, 2, 1.0)
    assert r["verdict"] == ""


# ------------------------------------------------- extra finding 3
def test_method_versus_method_comparisons_are_in_the_holm_family(scored):
    from extractbench import stats
    _t, _g, out = scored
    rows = [x for x in _csv(out / "paired.csv")
            if (x["variant"], x["dataset"], x["view"], x["metric"])
            == ("plain", "github", "all", "ari")]
    fam = [x for x in rows if x["family"] == "main"]
    pairs = {(x["a"], x["b"]) for x in fam}
    for ab in [("asprino_cc", "law_ap"), ("asprino_cc", "law_cfp"),
               ("law_ap", "law_cfp"), ("asprino_cc", "connected_components"),
               ("law_ap", "connected_components"),
               ("law_cfp", "connected_components")]:
        assert ab in pairs, ab
    for e in ("owl2vec+kmeans", "owl2vec+hdbscan", "rdf2vec+kmeans",
              "rdf2vec+hdbscan"):
        for m in ("asprino_cc", "law_ap", "law_cfp", "connected_components"):
            assert (e, m) in pairs, (e, m)
    # one Holm adjustment over the whole family, on the group sign test
    assert [float(x["p_holm_group"]) for x in fam] == pytest.approx(
        stats.holm([float(x["p_group"]) for x in fam]))
    # OWL2Vec*-style K-Means and HDBSCAN tie at 0.5: the first in grid order
    assert {x["best_embedding"] for x in rows} == {"owl2vec+kmeans"}


# ------------------------------------------------- C-1: support-4 rows
def test_support_sensitivity_rows_are_scored_beside_the_published_rule(
        tmp_path):
    gt = make_gt(tmp_path)
    main = write_methods(tmp_path / "m.jsonl", [
        ("github", "g1", "law_ap", [G1[:2]]),
        ("github", "g1", "law_cfp", [G1[:3]])])
    sens = write_methods(tmp_path / "m4.jsonl", [
        ("github", "g1", "law_ap:support4", [G1[:3]]),
        ("github", "g1", "law_cfp:support4", [G1[:3]])])
    run = make_run(tmp_path)
    out = score(tmp_path, gt, runs=[("plain", run)],
                methods=[("plain", main), ("plain", sens)],
                groups=make_groups(tmp_path))
    p = per_onto(out)
    assert float(p[("plain", "all", "g1", "law_ap:support4")]["ari"]) == \
        pytest.approx(1.0)
    assert p[("plain", "all", "g2", "law_ap:support4")]["abstained"] == "1"
    rows = _csv(out / "paired.csv")
    assert {(x["a"], x["b"]) for x in rows if x["family"] == "sensitivity"} \
        == {("law_ap:support4", "law_ap"), ("law_cfp:support4", "law_cfp")}
    assert not any("support4" in x["a"] + x["b"] for x in rows
                   if x["family"] == "main")
    summ = {(x["dataset"], x["view"], x["row"], x["metric"]) for x in
            _csv(out / "summary.csv")}
    assert ("github", "all", "law_ap:support4", "ari") in summ
    assert "support4" not in (out / "table8_plain_all.tex").read_text(
        encoding="utf-8")
    # one prediction given twice is refused, never silently replaced
    r = run_scorer(tmp_path, gt, out="dup", runs=[("plain", run)],
                   methods=[("plain", main), ("plain", main)])
    assert r.returncode != 0 and "twice" in r.stdout + r.stderr


# ------------------------------------------------- C-2: plain minus hashed
def test_plain_minus_hashed_is_reported_per_method(tmp_path):
    from extractbench import stats
    gt = make_gt(tmp_path)
    rh = make_run(tmp_path, "rh", hashed=True)
    # on the twin, OWL2Vec*-style K-Means picks a worse partition of g1
    f = rh / "onto" / "github" / "0000.json"
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["embedders"]["owl2vec"]["clusterers"]["kmeans"][0]["labels"] = \
        [0, 1, 0, 1, 0, 1]
    f.write_text(json.dumps(rec), encoding="utf-8")
    out = score(tmp_path, gt,
                runs=[("plain", make_run(tmp_path, "rp")), ("hashed", rh)],
                methods=[("plain", make_methods(tmp_path)),
                         ("hashed", make_methods(tmp_path, hashed=True))],
                groups=make_groups(tmp_path))
    rows = {(x["dataset"], x["view"], x["metric"], x["row"]): x
            for x in _csv(out / "plain_minus_hashed.csv")}
    r = rows[("github", "all", "ari", "owl2vec+kmeans")]
    # g1: 1 - (-1/9); g2 abstains in both runs
    assert float(r["mean_delta"]) == pytest.approx((1 + 1 / 9) / 2)
    assert (r["family"], r["n"], r["n_groups"]) == ("leakage", "2", "2")
    assert float(rows[("github", "all", "ari", "rdf2vec+kmeans")]
                 ["mean_delta"]) == 0.0
    fam = [x for k, x in rows.items()
           if k[:3] == ("github", "all", "ari") and x["family"] == "leakage"]
    assert {x["row"] for x in fam} == {
        f"{e}{s}" for e in ("owl2vec+kmeans", "owl2vec+hdbscan",
                            "rdf2vec+kmeans", "rdf2vec+hdbscan")
        for s in ("", ":oracle")}
    assert [float(x["p_holm_group"]) for x in fam] == pytest.approx(
        stats.holm([float(x["p_group"]) for x in fam]))
    for m in ("connected_components", "namespace", "asprino_cc", "law_ap",
              "law_cfp"):
        assert rows[("github", "all", "ari", m)]["family"] == ""
    assert "construction" in rows[("github", "all", "ari", "namespace")][
        "expected"]


# ------------------------------------------------- extra finding 4
def test_twin_check_compares_the_predictions_through_the_hash(tmp_path):
    gt = make_gt(tmp_path)
    recs = [("github", "g1", "connected_components", [G1[:3], G1[3:]]),
            ("github", "g1", "law_ap", [G1[:3]]),
            ("github", "g1", "namespace", [G1[:3], G1[3:]]),
            ("noOBO", "n1", "law_ap", [N1[:2]])]
    mp = write_methods(tmp_path / "mp.jsonl", recs)
    twin = [(d, o, m, [G1] if m == "namespace" else cl)
            for d, o, m, cl in recs if o != "n1"]
    twin.append(("noOBO", "n1", "law_ap", [N1[:1]]))           # differs
    mh = write_methods(tmp_path / "mh.jsonl", twin, hashed=True)
    r = run_scorer(tmp_path, gt,
                   runs=[("plain", make_run(tmp_path, "rp")),
                         ("hashed", make_run(tmp_path, "rh", hashed=True))],
                   methods=[("plain", mp), ("hashed", mh)],
                   groups=make_groups(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WARNING" in r.stdout and "twin" in r.stdout
    out = tmp_path / "out"
    tc = {(x["dataset"], x["method"]): x for x in _csv(out / "twin_check.csv")}
    assert tc[("github", "connected_components")]["n_identical"] == "1"
    assert tc[("github", "law_ap")]["n_identical"] == "1"
    x = tc[("noOBO", "law_ap")]
    assert (x["n_both"], x["n_different"], x["different"]) == ("1", "1", "n1")
    assert x["expected"] == "identical"
    ns = tc[("github", "namespace")]
    assert ns["n_different"] == "1" and "construction" in ns["expected"]
    diffs = {(d["dataset"], d["ontology_id"], d["method"])
             for d in _csv(out / "twin_check_differences.csv")}
    assert diffs == {("noOBO", "n1", "law_ap"), ("github", "g1", "namespace")}
    assert _meta(out)["twin_check"]["n_unexpected_differences"] == 1


# ------------------------------------------------- C-7 item 3
def test_namespace_grouping_on_the_twin_is_reported(tmp_path):
    gt = make_gt(tmp_path)
    mp = write_methods(tmp_path / "mp.jsonl", [
        ("github", "g1", "namespace", [G1[:3], G1[3:]]),
        ("noOBO", "n1", "namespace", [N1[:2], N1[2:]])])
    # twin: g1's IRIs are all hashed (one namespace left); n1 keeps two
    mh = write_methods(tmp_path / "mh.jsonl", [
        ("github", "g1", "namespace", [G1]),
        ("noOBO", "n1", "namespace", [N1[:2], N1[2:]])], hashed=True)
    out = score(tmp_path, gt,
                runs=[("plain", make_run(tmp_path, "rp")),
                      ("hashed", make_run(tmp_path, "rh", hashed=True))],
                methods=[("plain", mp), ("hashed", mh)],
                groups=make_groups(tmp_path))
    rows = {(x["dataset"], x["view"]): x
            for x in _csv(out / "namespace_twin.csv")}
    g = rows[("github", "all")]
    assert g["n_hosts"] == "2" and float(g["mean_ari_plain"]) == \
        pytest.approx(0.5)
    assert float(g["mean_ari_hashed"]) == 0.0
    assert g["n_hashed_readable_namespaces"] == "0"
    n = rows[("noOBO", "all")]
    assert n["n_hashed_readable_namespaces"] == "1"
    assert n["n_hashed_ari_nonzero"] == "1"
    assert float(n["mean_ari_hashed"]) == pytest.approx(1.0)


# ------------------------------------------------- C-4: path-free metadata
def test_score_meta_is_path_free_and_records_inputs_and_code(tmp_path):
    gt = make_gt(tmp_path)
    archive = tmp_path / "uc1_raw.tar.gz"
    archive.write_bytes(b"stand-in for the raw-output archive")
    out = score(tmp_path, gt, runs=[("plain", make_run(tmp_path))],
                methods=[("plain", make_methods(tmp_path))],
                groups=make_groups(tmp_path),
                extra=["--raw-archive", str(archive)])
    meta = _meta(out)
    assert P.absolute_paths_in(meta) == []
    assert {"commit", "dirty", "code_sha256"} <= set(meta["code"])
    assert meta["gt"]["files"]["gt_instances.jsonl"] == \
        P.sha256_file(gt / "gt_instances.jsonl")
    assert meta["gt"]["files"]["gt_meta.json"] == \
        P.sha256_file(gt / "gt_meta.json")
    assert meta["runs"]["plain"]["n_files"] == 3
    assert len(meta["runs"]["plain"]["sha256"]) == 64
    assert meta["methods"]["plain"] == [P.file_ref(tmp_path / "methods.jsonl")]
    assert meta["groups"] == [P.file_ref(tmp_path / "groups.csv")]
    assert meta["raw_archive"] == P.file_ref(archive)
    assert meta["argv"][0] == "score_uc1.py"
