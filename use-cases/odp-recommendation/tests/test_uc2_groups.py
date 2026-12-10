"""Cross-validation groups: repositories (or families) merged with near-duplicates."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from recobench import groups
from recobench.core import Ontology


def _csv(path: Path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_repo_map_is_read_and_lower_cased(mini):
    g = groups.read_groups_csv(mini["groups"], ids=["acme_repo_one", "beta_proj_three"])
    assert g == {"acme_repo_one": "acme/repo", "beta_proj_three": "beta/proj"}


def test_owner_and_repo_columns_are_combined(tmp_path):
    p = _csv(tmp_path / "prov.csv", ["ontology_id", "owner", "repo"],
             [["a", "Owner", "Repo"], ["b", "owner", "other"]])
    assert groups.read_groups_csv(p) == {"a": "owner/repo", "b": "owner/other"}


def test_repository_column_is_preferred(tmp_path):
    p = _csv(tmp_path / "prov.csv", ["ontology_id", "repository", "family"],
             [["a", "x/y", "fam"]])
    assert groups.read_groups_csv(p) == {"a": "x/y"}
    assert groups.read_groups_csv(p, group_col="family") == {"a": "fam"}


def test_missing_ids_fail_unless_singletons_are_allowed(tmp_path):
    p = _csv(tmp_path / "g.csv", ["ontology_id", "repo"], [["a", "r"]])
    with pytest.raises(ValueError, match="b"):
        groups.read_groups_csv(p, ids=["a", "b"])
    g = groups.read_groups_csv(p, ids=["a", "b"], missing="singleton")
    assert g["b"] == "singleton:b"


def _ont(name, ents, toks):
    return Ontology(name=name, owl_path=Path(name), gt_stems={"x"},
                    tokens=set(toks), entities=frozenset(ents))


def test_near_duplicates_by_entity_or_token_jaccard():
    onts = [
        _ont("a", {f"e{i}" for i in range(20)}, {"t1", "t2"}),
        _ont("b", {f"e{i}" for i in range(19)}, {"t3"}),          # 19/20 = 0.95
        _ont("c", {"x1", "x2"}, {f"w{i}" for i in range(10)}),
        _ont("d", {"y1"}, {f"w{i}" for i in range(10)} | {"extra"}),  # 10/11
        _ont("e", {"z"}, {"q"}),
    ]
    pairs = groups.near_duplicate_pairs(onts, threshold=0.9)
    found = {(p.a, p.b) for p in pairs}
    assert found == {("a", "b"), ("c", "d")}
    ab = next(p for p in pairs if (p.a, p.b) == ("a", "b"))
    assert ab.entity_jaccard == pytest.approx(0.95)


def test_merge_joins_groups_linked_by_a_cross_group_near_duplicate():
    base = {"a": "r1", "b": "r1", "c": "r2", "d": "r3", "e": "r4"}
    pairs = [groups.NearDup("b", "c", 0.95, 0.1), groups.NearDup("a", "b", 1.0, 1.0)]
    merged = groups.merge_groups(base, pairs)
    assert merged["a"] == merged["b"] == merged["c"]
    assert len({merged["d"], merged["e"], merged["a"]}) == 3
    rep = groups.group_report(base, merged, pairs)
    assert rep["n_base_groups"] == 4
    assert rep["n_groups"] == 3
    assert rep["n_near_duplicate_pairs"] == 2
    assert rep["n_pairs_within_group"] == 1
    assert rep["n_pairs_across_groups"] == 1
    assert rep["n_base_groups_merged"] == 2          # r1 and r2 became one group


def test_merged_key_is_deterministic():
    base = {"a": "zz", "b": "aa"}
    merged = groups.merge_groups(base, [groups.NearDup("a", "b", 1.0, 1.0)])
    assert merged == {"a": "aa", "b": "aa"}


# --- frozen groups for a release (tools/build_groups.py) ------------------------

def test_a_groups_file_with_a_dataset_column_is_read_for_one_dataset(tmp_path):
    # provenance.csv covers every dataset; an id is looked up in its own dataset
    p = _csv(tmp_path / "prov.csv", ["dataset", "ontology_id", "repository"],
             [["github", "a", "Owner/Repo"], ["noOBO", "a", "other/thing"],
              ["github", "b", "x/y"]])
    assert groups.read_groups_csv(p, dataset="github") == {"a": "owner/repo", "b": "x/y"}
    assert groups.read_groups_csv(p, dataset="noOBO") == {"a": "other/thing"}


def _load_tool(name: str):
    import importlib.util
    from conftest import UC
    spec = importlib.util.spec_from_file_location(name, UC / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NOOBO = {   # id -> (family, body, ontology IRI, truth)
    "fam_a_one": ("fam_a", "<http://fa.org/one#Car> a owl:Class ; rdfs:subClassOf dul:Agent .",
                  "http://fa.org/one", {"DUL": 1}),
    "fam_a_two": ("fam_a", "<http://fa.org/two#Bus> a owl:Class ; rdfs:subClassOf bag:Bag .",
                  "http://fa.org/two", {"bag": 1}),
    "lone_three": ("own:lone_three", "<http://lo.org/three#Ship> a owl:Class ; "
                   "rdfs:subClassOf dul:Event .", "http://lo.org/three", {"DUL": 1}),
}


def _release_with_both_datasets(mini: dict) -> dict:
    """The miniature release plus three Paper & Repository ontologies, a
    provenance.csv (GitHub repositories) and a family file (Paper & Repository)."""
    from conftest import ttl, sha256_bytes
    rel, corpus = mini["release"], mini["corpus"]
    man = rel / "MANIFEST.csv"
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    pairs = []
    for oid, (_fam, body, iri, truth) in NOOBO.items():
        d = corpus / "noOBO" / oid
        d.mkdir(parents=True)
        data = ttl(body + "\n", iri).encode("utf-8")
        (d / f"{oid}.ttl").write_bytes(data)
        rows.append({"ontology_id": oid, "dataset": "noOBO", "path": f"noOBO/{oid}/{oid}.ttl",
                     "content_sha256": sha256_bytes(data), "drop_reason": ""})
        for stem, n in truth.items():
            pairs.append({"ontology_id": oid, "pattern": stem, "n_reused_entities": n})
    with man.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _csv(rel / "views" / "noOBO-reuse" / "pairs.csv",
         ["ontology_id", "pattern", "n_reused_entities"],
         [[p["ontology_id"], p["pattern"], p["n_reused_entities"]] for p in pairs])
    repo = {"acme_repo_one": "Acme/Repo", "acme_repo_two": "Acme/Repo2",
            "beta_proj_three": "beta/proj", "gamma_x_four": "gamma/x",
            "delta_y_five": "delta/y", "eps_z_six": "eps/z"}
    _csv(rel / "provenance.csv", ["dataset", "ontology_id", "source_kind", "repository"],
         [["github", oid, "github", r] for oid, r in repo.items()]
         + [["noOBO", oid, "paper", ""] for oid in NOOBO])
    fam = _csv(mini["root"] / "families.csv", ["ontology_id", "family", "basis"],
               [[oid, f, "test"] for oid, (f, *_rest) in NOOBO.items()])
    return {**mini, "families": fam}


def _build(m: dict, out: Path, *extra: str) -> int:
    return _load_tool("build_groups").main([
        "--release", str(m["release"]), "--corpus", str(m["corpus"]),
        "--families", str(m["families"]), "--cache-dir", str(m["root"] / "gcache"),
        "--out", str(out), *extra])


def test_build_groups_writes_the_frozen_groups_of_both_datasets(mini):
    m = _release_with_both_datasets(mini)
    out = m["root"] / "groups_out"
    assert _build(m, out) == 0
    with (out / "groups.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["dataset", "ontology_id", "base_group", "group"]
    got = {(r["dataset"], r["ontology_id"]): (r["base_group"], r["group"]) for r in rows}
    # gated ids only (eps_z_six is dropped by the gate), both datasets
    assert {k for k in got if k[0] == "github"} == {
        ("github", i) for i in ("acme_repo_one", "acme_repo_two", "beta_proj_three",
                                "delta_y_five", "gamma_x_four")}
    assert {k[1] for k in got if k[0] == "noOBO"} == set(NOOBO)
    # GitHub: repositories from provenance.csv, merged by the near-duplicate pair
    assert got[("github", "acme_repo_one")] == ("acme/repo", "acme/repo")
    assert got[("github", "acme_repo_two")] == ("acme/repo2", "acme/repo")
    assert got[("github", "beta_proj_three")] == ("beta/proj", "beta/proj")
    # Paper & Repository: the curated families
    assert got[("noOBO", "fam_a_one")][1] == got[("noOBO", "fam_a_two")][1] == "fam_a"
    assert got[("noOBO", "lone_three")][1] == "own:lone_three"
    # rows in code-point order of (dataset, ontology_id)
    assert [(r["dataset"], r["ontology_id"]) for r in rows] == sorted(got)
    nd = list(csv.DictReader((out / "near_duplicates.csv").open(encoding="utf-8")))
    assert [(r["dataset"], r["a"], r["b"]) for r in nd] == [
        ("github", "acme_repo_one", "acme_repo_two")]
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["datasets"]["github"]["n_ontologies"] == 5
    assert summ["datasets"]["github"]["n_base_groups"] == 5
    assert summ["datasets"]["github"]["n_groups"] == 4
    assert summ["datasets"]["noOBO"]["n_groups"] == 2
    assert summ["near_dup_threshold"] == 0.9
    assert summ["parser"]
    # path-free: no location of this machine in the published files
    for f in ("groups.csv", "near_duplicates.csv", "summary.json"):
        text = (out / f).read_text(encoding="utf-8")
        assert str(m["root"]) not in text and m["root"].as_posix() not in text, f


def test_build_groups_is_deterministic(mini):
    m = _release_with_both_datasets(mini)
    a, b = m["root"] / "a", m["root"] / "b"
    assert _build(m, a) == 0 and _build(m, b) == 0
    for f in ("groups.csv", "near_duplicates.csv", "summary.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
        # the same bytes on every platform: LF line ends, never the OS's
        assert b"\r" not in (a / f).read_bytes(), f


def test_build_groups_fails_when_a_gated_ontology_has_no_group(mini):
    m = _release_with_both_datasets(mini)
    prov = m["release"] / "provenance.csv"
    rows = [r for r in csv.DictReader(prov.open(encoding="utf-8"))
            if r["ontology_id"] != "delta_y_five"]
    _csv(prov, list(rows[0]), [list(r.values()) for r in rows])
    with pytest.raises((ValueError, SystemExit), match="delta_y_five"):
        _build(m, m["root"] / "out")


def test_frozen_groups_are_read_back_and_checked_against_the_data():
    base = {"a": "r1", "b": "r2", "c": "r3"}
    pairs = [groups.NearDup("a", "b", 0.95, 0.1)]
    merged = groups.merge_groups(base, pairs)
    groups.check_frozen(base, merged, pairs)                       # consistent
    stale = {"a": "r1", "b": "r2", "c": "r3"}                      # pair not merged
    with pytest.raises(ValueError, match="stale"):
        groups.check_frozen(base, stale, pairs)
    over = {"a": "r1", "b": "r1", "c": "r1"}                       # merges no pair justifies
    with pytest.raises(ValueError, match="stale"):
        groups.check_frozen(base, over, pairs)


def test_read_frozen_groups(tmp_path):
    p = _csv(tmp_path / "groups.csv", ["dataset", "ontology_id", "base_group", "group"],
             [["github", "a", "r1", "r1"], ["github", "b", "r2", "r1"],
              ["noOBO", "c", "fam", "fam"]])
    base, merged = groups.read_frozen_groups(p, dataset="github", ids=["a", "b"])
    assert base == {"a": "r1", "b": "r2"} and merged == {"a": "r1", "b": "r1"}
    with pytest.raises(ValueError, match="x"):
        groups.read_frozen_groups(p, dataset="github", ids=["a", "b", "x"])
    assert groups.read_frozen_groups(tmp_path / "groups.csv", dataset="noOBO",
                                     ids=["c"])[1] == {"c": "fam"}
    plain = _csv(tmp_path / "prov.csv", ["ontology_id", "repository"], [["a", "r"]])
    assert groups.is_frozen_groups_file(p) and not groups.is_frozen_groups_file(plain)
