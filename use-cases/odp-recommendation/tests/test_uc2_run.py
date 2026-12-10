"""End-to-end: the release-based grouped benchmark CLI on the miniature release."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import UC, build_mini
from recobench.core import Ontology
from recobench.run import restrict_view, view_catalog


def _cli(mini: dict, out: Path, *extra: str, hashseed: str = "123") -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "recobench.run",
           "--release", str(mini["release"]), "--corpus", str(mini["corpus"]),
           "--dataset", "github", "--library", f"odpa={mini['library'] / 'odpa'}",
           "--search-set", str(mini["search_set"]), "--groups", str(mini["groups"]),
           "--k", "2", "--repeats", "2", "--masks", "query,none",
           "--views", "all,content,nodul",
           "--backends", "random,popularity,cf_jaccard,doc2vec",
           "--doc2vec-epochs", "5",
           "--cache-dir", str(mini["root"] / "cache"), "--out", str(out), *extra]
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    return subprocess.run(cmd, cwd=str(UC), env=env, capture_output=True, text=True,
                          timeout=600)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    mini = build_mini(tmp_path_factory.mktemp("mini"))
    out1 = mini["root"] / "out1"
    p1 = _cli(mini, out1, hashseed="123")
    assert p1.returncode == 0, p1.stderr[-3000:]
    folds = out1 / "github" / "folds_v9.9.9.csv"
    out2 = mini["root"] / "out2"
    p2 = _cli(mini, out2, "--folds", str(folds), hashseed="random")
    assert p2.returncode == 0, p2.stderr[-3000:]
    return {"mini": mini, "out1": out1 / "github", "out2": out2 / "github"}


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def test_run_record(ran):
    rj = _json(ran["out1"] / "run.json")
    assert rj["release_version"] == "v9.9.9"
    assert rj["release_version_source"] == "archive.json"
    assert rj["archive_json_release_tag"] == "v9.9.9"
    assert rj["dataset"] == "github"
    assert rj["n_ontologies"] == 5                 # eps_z_six is not gated
    assert rj["catalog"] == ["agentrole", "bag", "dul", "trajectory"]
    assert rj["pythonhashseed"] == "0"             # re-launched with a fixed seed
    assert rj["groups"]["n_base_groups"] == 5
    assert rj["groups"]["n_near_duplicate_pairs"] == 1
    assert rj["groups"]["n_groups"] == 4
    assert rj["folds"]["source"] == "written"
    assert rj["mask"]["n_terms_masked"] > 0
    assert rj["library"]["n_files"] == 5 and rj["library"]["digest"]
    for k in ("python", "numpy", "rdflib", "gensim"):
        assert k in rj["versions"]
    assert _json(ran["out2"] / "run.json")["folds"]["source"] == "read"


def test_the_mask_is_built_from_the_patterns_own_iris(ran):
    # extra finding 5: no library domain is masked wholesale; the vocabulary of
    # every attached pattern file of the population is (the truth is computed
    # from those files, whatever file documents the stem), and the gate's
    # pattern catalogue supplies the patterns' ontology IRIs
    m = _json(ran["out1"] / "run.json")["mask"]
    assert m["blanket_namespaces"] == []
    with (ran["out1"] / "groups.csv").open(encoding="utf-8", newline="") as fh:
        ids = {r["ontology_id"] for r in csv.DictReader(fh)}
    corpus = ran["mini"]["corpus"] / "github"
    n_att = sum(1 for i in ids if (corpus / i / "patterns").is_dir()
                for p in (corpus / i / "patterns").iterdir() if p.is_file())
    assert m["n_attached_files"] == n_att > 0
    assert m["n_catalogue_iris"] > 0
    assert m["n_iris"] > 0 and m["n_namespaces"] > 0


def test_the_run_names_the_frozen_protocol(ran):
    # PROTOCOL.md freezes the analysis before the v2.0.0 run; every run record
    # names the version of it the run was made under (sha256 of its LF text,
    # the form git stores, so a CRLF checkout gives the same value)
    import hashlib
    rj = _json(ran["out1"] / "run.json")
    assert rj["protocol"]["file"] == "use-cases/odp-recommendation/PROTOCOL.md"
    assert rj["protocol"]["frozen_file"] == "use-cases/odp-recommendation/PROTOCOL.sha256"
    assert rj["protocol"]["sha256"] == hashlib.sha256(
        (UC / "PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_protocol_hash_ignores_the_checkouts_line_ends(tmp_path):
    import hashlib
    from recobench.run import protocol_sha256
    lf, crlf = tmp_path / "lf.md", tmp_path / "crlf.md"
    lf.write_bytes(b"# P\n\nrule\n")
    crlf.write_bytes(b"# P\r\n\r\nrule\r\n")
    assert protocol_sha256(lf) == protocol_sha256(crlf) == hashlib.sha256(
        b"# P\n\nrule\n").hexdigest()


def test_a_protocol_that_differs_from_its_frozen_value_is_refused(tmp_path):
    from recobench.run import check_protocol, protocol_sha256
    p, frozen = tmp_path / "PROTOCOL.md", tmp_path / "PROTOCOL.sha256"
    p.write_bytes(b"# P\n\nrule\n")
    frozen.write_bytes(f"{protocol_sha256(p)}  PROTOCOL.md\n".encode())
    assert check_protocol(p, frozen)["sha256"] == protocol_sha256(p)
    p.write_bytes(b"# P\n\nanother rule\n")                 # edited after freezing
    with pytest.raises(ValueError, match="frozen"):
        check_protocol(p, frozen)
    frozen.write_bytes(b"not a sha256\n")
    with pytest.raises(ValueError, match="PROTOCOL.sha256"):
        check_protocol(p, frozen)
    frozen.unlink()
    with pytest.raises(ValueError, match="PROTOCOL.sha256"):
        check_protocol(p, frozen)


def test_the_published_protocol_matches_its_frozen_value():
    # PROTOCOL.md is frozen: an edit must come with a deliberate update of
    # PROTOCOL.sha256 (and a deviation note in PROTOCOL.md), never silently
    from recobench.run import check_protocol, protocol_sha256
    rec = check_protocol()
    assert rec["sha256"] == protocol_sha256(UC / "PROTOCOL.md")
    assert (UC / "PROTOCOL.sha256").read_bytes() == \
        f"{rec['sha256']}  PROTOCOL.md\n".encode()          # sha256sum format, LF


def test_the_driver_refuses_to_run_under_a_changed_protocol(tmp_path, monkeypatch):
    # refused before any work: nothing is read, nothing is written
    from recobench import run as R
    p, frozen = tmp_path / "PROTOCOL.md", tmp_path / "PROTOCOL.sha256"
    p.write_bytes(b"# P\n")
    frozen.write_bytes(b"0" * 64 + b"  PROTOCOL.md\n")
    monkeypatch.setattr(R, "PROTOCOL", p)
    monkeypatch.setattr(R, "PROTOCOL_FROZEN", frozen)
    out = tmp_path / "out"
    rc = R.release_main(["--release", str(tmp_path / "nothing"), "--corpus", str(tmp_path),
                         "--dataset", "github", "--groups", str(tmp_path / "g.csv"),
                         "--library", f"odpa={tmp_path}", "--out", str(out)])
    assert rc == 2
    assert not out.exists()


def test_an_explicit_release_label_names_the_results(tmp_path):
    # archive.json names the last published release until the new DOI exists:
    # the v2.0.0 run states its label, and its record keeps both values
    mini = build_mini(tmp_path)
    out = tmp_path / "out"
    p = _cli(mini, out, "--release-version", "v2.0.0", "--backends", "random",
             "--views", "all", "--masks", "query")
    assert p.returncode == 0, p.stderr[-3000:]
    d = out / "github"
    rj = _json(d / "run.json")
    assert rj["release_version"] == "v2.0.0"
    assert rj["release_version_source"] == "--release-version"
    assert rj["archive_json_release_tag"] == "v9.9.9"
    assert (d / "folds_v2.0.0.csv").is_file()
    assert not (d / "folds_v9.9.9.csv").exists()
    assert rj["folds"]["path"].endswith("folds_v2.0.0.csv")
    assert _json(d / "all" / "query" / "random.json")["release_version"] == "v2.0.0"


@pytest.mark.parametrize("label", ["2.0.0", "v2.0", "v2.0.0/../x", "v2.0.0 final", ""])
def test_a_release_label_that_is_not_a_version_tag_is_refused(tmp_path, label):
    # the label names the fold file and every result: a version tag or nothing
    # (a pre-release suffix such as v2.0.0-candidate is a version tag)
    from recobench import run as R
    out = tmp_path / "out"
    rc = R.release_main(["--release", str(tmp_path / "nothing"), "--corpus", str(tmp_path),
                         "--dataset", "github", "--groups", str(tmp_path / "g.csv"),
                         "--library", f"odpa={tmp_path}", "--out", str(out),
                         "--release-version", label])
    assert rc == 2
    assert not out.exists()
    assert R.release_label_ok("v2.0.0") and R.release_label_ok("v2.0.0-candidate")


def test_folds_keep_near_duplicates_together(ran):
    with (ran["out1"] / "folds_v9.9.9.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10                         # 5 ontologies x 2 repeats
    for rep in ("0", "1"):
        fold = {r["ontology_id"]: r["fold"] for r in rows if r["repeat"] == rep}
        assert fold["acme_repo_one"] == fold["acme_repo_two"]
    nd = list(csv.DictReader((ran["out1"] / "near_duplicates.csv").open(encoding="utf-8")))
    assert {nd[0]["a"], nd[0]["b"]} == {"acme_repo_one", "acme_repo_two"}


def test_pattern_map_uses_the_declaring_library_file(ran):
    rows = {r["stem"]: r for r in csv.DictReader(
        (ran["out1"] / "pattern_map.csv").open(encoding="utf-8"))}
    assert rows["agentrole"]["files"].startswith("odpa|AgentRole/agentrole.owl|")
    assert int(rows["agentrole"]["n_attached_misfiled"]) >= 1
    assert rows["dul"]["content_odp"] == "no"
    assert rows["bag"]["content_odp"] == "yes"


def test_views_and_masks_are_written(ran):
    out = ran["out1"]
    for view, n in (("all", 5), ("content", 3), ("nodul", 3)):
        for mask in ("query", "none"):
            for b in ("random", "popularity", "cf_jaccard", "doc2vec"):
                d = _json(out / view / mask / f"{b}.json")
                assert d["summary"]["n_ontologies"] == n, (view, mask, b)
                assert d["summary"]["mask"] == mask
                assert all(r["group"] for r in d["per_ontology"])
    pop = _json(out / "all" / "query" / "popularity.json")
    assert pop["information"] == "reuse_matrix"
    assert _json(out / "all" / "query" / "doc2vec.json")["information"] == "documentation"
    assert _json(out / "all" / "query" / "random.json")["information"] == "none"


def test_results_do_not_depend_on_the_callers_hash_seed(ran):
    for rel in ("all/query/cf_jaccard.json", "all/query/doc2vec.json",
                "content/none/random.json", "nodul/query/popularity.json"):
        a, b = _json(ran["out1"] / rel), _json(ran["out2"] / rel)
        assert a["per_ontology"] == b["per_ontology"], rel
        untimed = (lambda d: {k: v for k, v in d.items() if k != "seconds"})
        assert untimed(a["summary"]) == untimed(b["summary"]), rel


def test_a_fold_file_for_another_population_is_refused(tmp_path):
    mini = build_mini(tmp_path)
    bad = tmp_path / "folds_bad.csv"
    bad.write_text("ontology_id,group,repeat,fold\nsomething_else,g,0,0\n", encoding="utf-8")
    p = _cli(mini, tmp_path / "out", "--folds", str(bad), "--backends", "random")
    assert p.returncode != 0
    assert "does not match the population" in p.stderr


def _o(name, gt):
    return Ontology(name=name, owl_path=None, gt_stems=set(gt))


def test_view_catalog_and_restriction():
    content = {"dul": False, "bag": True, "agentrole": True, "iolite": False}
    cat = ["agentrole", "bag", "dul", "iolite"]
    assert view_catalog("all", cat, content) == cat
    assert view_catalog("content", cat, content) == ["agentrole", "bag"]
    assert view_catalog("nodul", cat, content) == ["agentrole", "bag", "iolite"]
    onts = [_o("a", {"dul"}), _o("b", {"dul", "bag"}), _o("c", {"iolite"})]
    got = restrict_view(onts, {"agentrole", "bag"})
    assert [(o.name, o.gt_stems) for o in got] == [("b", {"bag"})]
    assert onts[1].gt_stems == {"dul", "bag"}       # the input is not modified
    with pytest.raises(ValueError):
        view_catalog("nonsense", cat, content)


def _frozen(path: Path, merged_two: bool) -> Path:
    rows = [("acme_repo_one", "acme/repo", "acme/repo"),
            ("acme_repo_two", "acme/repo2", "acme/repo" if merged_two else "acme/repo2"),
            ("beta_proj_three", "beta/proj", "beta/proj"),
            ("delta_y_five", "delta/y", "delta/y"),
            ("gamma_x_four", "gamma/x", "gamma/x")]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "ontology_id", "base_group", "group"])
        w.writerow(["noOBO", "acme_repo_one", "other", "other"])   # another dataset
        for oid, base, grp in rows:
            w.writerow(["github", oid, base, grp])
    return path


def test_frozen_groups_are_used_as_published(tmp_path):
    mini = build_mini(tmp_path)
    frozen = _frozen(tmp_path / "groups.csv", merged_two=True)
    out = tmp_path / "out"
    p = _cli(mini, out, "--groups", str(frozen), "--backends", "random",
             "--views", "all", "--masks", "query")
    assert p.returncode == 0, p.stderr[-3000:]
    rj = _json(out / "github" / "run.json")
    assert rj["groups"]["source"] == "frozen"
    assert rj["groups"]["n_groups"] == 4
    got = {r["ontology_id"]: r["group"] for r in csv.DictReader(
        (out / "github" / "groups.csv").open(encoding="utf-8"))}
    assert got["acme_repo_two"] == "acme/repo" and got["beta_proj_three"] == "beta/proj"


def test_stale_frozen_groups_are_refused(tmp_path):
    # acme_repo_one and acme_repo_two are near-duplicates: groups that keep them
    # apart were not built from this data
    mini = build_mini(tmp_path)
    frozen = _frozen(tmp_path / "groups.csv", merged_two=False)
    p = _cli(mini, tmp_path / "out", "--groups", str(frozen), "--backends", "random",
             "--views", "all", "--masks", "query")
    assert p.returncode != 0
    assert "stale" in p.stderr


def _strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)
    else:
        yield str(x)


def test_the_run_record_names_no_location_of_this_machine(ran):
    root = ran["mini"]["root"]
    home = Path.home()
    for f in ("run.json", "pattern_map.csv", "groups.csv", "near_duplicates.csv"):
        raw = (ran["out1"] / f).read_text(encoding="utf-8")
        text = "\n".join(_strings(json.loads(raw))) if f.endswith(".json") else raw
        for where in (str(root), root.as_posix(), str(home), home.as_posix()):
            assert where.lower() not in text.lower(), (f, where)
