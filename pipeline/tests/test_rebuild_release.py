"""Tests for rebuild_release: re-gate an archived corpus for a major version.

A gate change is a major version: every ontology of the archive is gated again
with the new gate, in the order the release was built (a copy published later is
a duplicate of the copy published first), and every table of the release is
written again by the writers the harvest releases use. What changed, and why,
goes to changes/v<version>.csv.
"""
import csv
import hashlib
import json
from pathlib import Path

import pytest

import build_manifest
import merge_harvest as mh
import rebuild_release as rr

MCOLS = build_manifest.CSV_COLUMNS
OWL = ("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
       "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
       "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n")
P = "http://odp.org/p"
Q = "http://odp.org/q"
PATTERN = OWL + f"<{P}> a owl:Ontology .\n<{P}#A> a owl:Class .\n<{P}#B> a owl:Class .\n"
OTHER = OWL + f"<{Q}> a owl:Ontology .\n<{Q}#C> a owl:Class .\n"
# a pattern whose only entity besides its own is a datatype in a range position
DATED = OWL + (f"<{Q}> a owl:Ontology .\n<{Q}#when> a owl:DatatypeProperty ;"
               " rdfs:range xsd:dateTime .\n")


def onto(iri, *classes, extra=""):
    return OWL + f"<{iri}> a owl:Ontology .\n" + "".join(
        f"<{c}> a owl:Class .\n" for c in classes) + extra


def put(corpus: Path, oid: str, text: str, patterns: dict | None = None, ds="github") -> Path:
    d = corpus / ds / oid
    (d / "patterns").mkdir(parents=True)
    (d / f"{oid}.ttl").write_text(text, encoding="utf-8")
    for name, body in (patterns if patterns is not None else {"p": PATTERN}).items():
        (d / "patterns" / f"{name}.ttl").write_text(body, encoding="utf-8")
    return d


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_rows(path: Path, rows, cols=MCOLS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def by_id(rows):
    return {r["ontology_id"]: r for r in rows}


# ------------------------------------------------------------ the analysis

def test_every_ontology_of_the_corpus_is_analysed_and_cached(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", f"{P}#A", "http://ex.org/a#X"))
    put(corpus, "n", onto("http://ex.org/n", "http://ex.org/n#Y"), ds="noOBO")

    got = rr.analyse_corpus(corpus, tmp_path / "cache")

    assert sorted(got) == [("github", "a"), ("noOBO", "n")]
    a = got[("github", "a")]
    assert a["path"] == "github/a/a.ttl" and a["parsed"] == "ok"
    assert a["n_gt_patterns"] == "1" and a["n_own_entities"] == "1"

    # a second run reads the cache and parses nothing
    monkeypatch.setattr(rr, "analyse_ontology", lambda *a, **k: pytest.fail("re-analysed"))
    assert rr.analyse_corpus(corpus, tmp_path / "cache") == got


def test_an_analysis_that_raises_is_a_parse_failure_as_in_build_manifest(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", "http://ex.org/a#X"))

    def boom(*_a, **_k):
        raise ValueError("broken")
    monkeypatch.setattr(rr, "analyse_ontology", boom)

    got = rr.analyse_corpus(corpus, tmp_path / "cache")

    a = got[("github", "a")]
    assert (a["parsed"], a["drop_reason"], a["path"]) == ("ValueError", "G1_parse:ValueError", "github/a")


@pytest.mark.parametrize("how", ["raised", "parse failure", "pattern failure"])
def test_a_file_too_large_for_the_memory_stays_pending(tmp_path, monkeypatch, how):
    # parse_graph reports a MemoryError as a parse failure; neither is a verdict
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", "http://ex.org/a#X"))
    real = rr.analyse_ontology

    def short_of_memory(d, ds, **kw):
        if how == "raised":
            raise MemoryError()
        rec = real(d, ds, **kw)
        if how == "parse failure":
            rec.parsed, rec.drop_reason = "MemoryError", "G1_parse:MemoryError"
        else:
            rec.pattern_errors.append("p.ttl: MemoryError: ")
        return rec
    monkeypatch.setattr(rr, "analyse_ontology", short_of_memory)

    assert rr.analyse_corpus(corpus, tmp_path / "cache") == {}
    assert rr.pending(corpus, tmp_path / "cache") == [("github", "a")]


def test_large_files_can_be_left_for_later_and_are_reported(tmp_path):
    corpus = tmp_path / "corpus"
    put(corpus, "small", onto("http://ex.org/s", f"{P}#A", "http://ex.org/s#X"))
    put(corpus, "big", onto("http://ex.org/b", f"{P}#A", *[f"http://ex.org/b#X{i}" for i in range(400)]))

    # the watchdog has tests of its own: off here, whatever this machine has free
    got = rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.01, skip_big=True, min_free_gb=0)

    assert sorted(got) == [("github", "small")]
    assert rr.pending(corpus, tmp_path / "cache") == [("github", "big")]
    got = rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.01, only=["github/big"],
                            min_free_gb=0)
    assert sorted(got) == [("github", "big"), ("github", "small")]
    assert rr.pending(corpus, tmp_path / "cache") == []


def test_the_pairs_of_a_large_file_are_cached_with_its_analysis(tmp_path):
    corpus = tmp_path / "corpus"
    put(corpus, "big", onto("http://ex.org/b", f"{P}#A", f"{P}#B", "http://ex.org/b#X"))

    rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.0001, min_free_gb=0)

    pairs = rr.cached_pairs(tmp_path / "cache")
    assert [(p["pattern"], p["complete_reuse"]) for p in pairs[("github", "big")]] == [("p", 1)]


# --------------------------------------------------- gating in build order

def row(oid, sha_, ds="github", **kw):
    base = {c: "" for c in MCOLS}
    base.update({"ontology_id": oid, "dataset": ds, "path": f"{ds}/{oid}/{oid}.ttl",
                 "content_sha256": sha_, "n_pattern_files": "1", "parsed": "ok",
                 "n_triples": "10", "n_entities_narrow": "2", "n_entities_wide": "2",
                 "n_own_entities": "1", "n_gt_patterns": "1", "n_complete_patterns": "0",
                 "max_reuse_pct": "50.0", "n_label_confirmed": "0", "n_label_entities": "0",
                 "stage_reached": "has_gt", "drop_reason": "", "n_pattern_errors": "0"})
    base.update(kw)
    return base


def test_a_copy_published_later_stays_the_duplicate(tmp_path):
    # v1.2.0 published "old"; v1.3.0 added "Anew", an identical file sorting first.
    rows = {("github", "old"): row("old", "S"), ("github", "Anew"): row("Anew", "S")}
    versions = [("1.3.0", {("github", "Anew")})]

    gated, steps = rr.gate_in_build_order(rows, versions)

    assert gated[("github", "old")]["drop_reason"] == ""
    assert gated[("github", "Anew")]["drop_reason"] == "G3_duplicate:of(old)"
    assert steps == [("base", 1), ("1.3.0", 1)]


def test_the_manifest_keeps_the_previous_order_and_drops_removed_rows():
    previous = [row("b", "1"), row("x", "2"), row("a", "3"), row("n", "4", ds="noOBO")]
    gated = {("github", "a"): row("a", "3"), ("github", "b"): row("b", "1"),
             ("noOBO", "n"): row("n", "4", ds="noOBO"), ("github", "c"): row("c", "5")}

    out = rr.manifest_rows(previous, gated)

    assert [(r["dataset"], r["ontology_id"]) for r in out] == [
        ("github", "b"), ("github", "a"), ("github", "c"), ("noOBO", "n")]


def test_excluded_owners_rows_are_the_only_ones_allowed_to_disappear():
    previous = [row("alice_repo_x", "1"), row("bob_repo_y", "2"), row("carol_z", "3")]
    present = {("github", "carol_z")}

    removed = rr.removed_rows(previous, present, excluded_owners={"alice", "Bob"})
    assert removed == {("github", "alice_repo_x"): "excluded owner",
                       ("github", "bob_repo_y"): "excluded owner"}
    with pytest.raises(SystemExit, match="carol_z"):
        rr.removed_rows(previous, set(), excluded_owners={"alice", "bob"})


# ------------------------------------------------- the release, end to end

@pytest.fixture
def previous(tmp_path):
    """A v1.x release of five ontologies, its archive, and the v2 archive.

    keep     reuses p                                     -> unchanged
    copy     declares p's ontology IRI                    -> G2(a)
    dated    shares only xsd:dateTime with q              -> G5 (built-ins)
    swapped  its "q" file was a stand-in, now the real q  -> new pair (attachment)
    alice_x  an excluded owner's file, kept before        -> removed
    dup      a copy of alice_x, its duplicate before      -> kept now (order effect)
    """
    old, new, rel = tmp_path / "v1-corpus", tmp_path / "v2-corpus", tmp_path / "v1-release"
    files = {
        "keep": (onto("http://ex.org/keep", f"{P}#A", "http://ex.org/keep#K"), {"p": PATTERN}),
        "copy": (onto(P, f"{P}#A", "http://ex.org/copy#K"), {"p": PATTERN}),
        "dated": (onto("http://ex.org/dated", "http://ex.org/dated#K",
                       extra="<http://ex.org/dated#at> a owl:DatatypeProperty ;"
                             " rdfs:range xsd:dateTime .\n"), {"q": DATED}),
        "swapped": (onto("http://ex.org/sw", f"{Q}#C", "http://ex.org/sw#K"), {"q": PATTERN}),
        "alice_x": (onto("http://ex.org/al", f"{P}#A", "http://ex.org/al#K"), {"p": PATTERN}),
        "dup": (onto("http://ex.org/al", f"{P}#A", "http://ex.org/al#K"), {"p": PATTERN}),
    }
    for oid, (text, pats) in files.items():
        put(old, oid, text, pats)
        if oid != "alice_x":
            put(new, oid, text, {"q": OTHER} if oid == "swapped" else pats)
    h = {oid: sha(old / "github" / oid / f"{oid}.ttl") for oid in files}
    prev_rows = [
        row("alice_x", h["alice_x"], n_entities_wide="2", n_entities_narrow="2"),
        row("copy", h["copy"], n_entities_wide="2", n_entities_narrow="2"),
        row("dated", h["dated"], n_entities_wide="3", n_entities_narrow="2", n_own_entities="2",
            max_reuse_pct="50.0"),
        row("dup", h["dup"], duplicate_of="alice_x", drop_reason="G3_duplicate:of(alice_x)",
            stage_reached="parsed"),
        row("keep", h["keep"]),
        row("swapped", h["swapped"], n_gt_patterns="0", max_reuse_pct="0.0",
            drop_reason="G5_has_gt:no_pattern_overlap", stage_reached="substantive"),
    ]
    write_rows(rel / "MANIFEST.csv", prev_rows)
    (rel / "additions").mkdir()
    write_rows(rel / "additions" / "v1.3.0.csv", [prev_rows[3]])

    def pair(oid, pattern, n_pat, n_re, complete):
        return {"ontology_id": oid, "ontology_dir": f"../../corpus/github/{oid}",
                "pattern": pattern, "pattern_file": f"../../corpus/github/{oid}/patterns/{pattern}.ttl",
                "n_pattern_entities": n_pat, "n_reused_entities": n_re,
                "coverage_pct": round(100.0 * n_re / n_pat, 2), "complete_reuse": complete,
                "n_label_entities": 0}
    kept_rows = [r for r in prev_rows if not r["drop_reason"]]
    pairs = {"alice_x": [pair("alice_x", "p", 2, 1, 0)], "copy": [pair("copy", "p", 2, 1, 0)],
             "dated": [pair("dated", "q", 2, 1, 0)], "keep": [pair("keep", "p", 2, 1, 0)]}
    for level in ("reuse", "complete"):
        v = rel / "views" / f"github-{level}"
        prs = [p for r in kept_rows for p in pairs[r["ontology_id"]]] if level == "reuse" else []
        ont = kept_rows if level == "reuse" else []
        write_rows(v / "pairs.csv", prs, list(pair("x", "p", 1, 1, 1)))
        write_rows(v / "ontologies.csv", ont)
    return tmp_path, old, new, rel


def rebuild(tmp_path, old, new, rel, *extra):
    owners = tmp_path / "owners.csv"
    owners.write_text("owner,reason\nalice,test\n", encoding="utf-8")
    return rr.main(["--corpus", str(new), "--previous", str(rel), "--previous-corpus", str(old),
                    "--version", "2.0.0", "--work", str(tmp_path / "work"),
                    "--out", str(tmp_path / "v2"), "--excluded-owners", str(owners), *extra])


def test_the_manifest_is_the_new_gates_verdict_on_the_new_archive(previous):
    tmp_path, old, new, rel = previous

    assert rebuild(tmp_path, old, new, rel) == 0

    man = mh.read_csv(tmp_path / "v2" / "MANIFEST.csv")
    assert [r["ontology_id"] for r in man] == ["copy", "dated", "dup", "keep", "swapped"]
    v = {r["ontology_id"]: r["drop_reason"] for r in man}
    assert v["copy"] == "G2_pattern_copy:declares_pattern_iri(p)"
    assert v["dated"] == "G5_has_gt:no_pattern_overlap"
    assert v["dup"] == "" and v["keep"] == "" and v["swapped"] == ""
    assert by_id(man)["keep"]["path"] == "github/keep/keep.ttl"


def test_the_tables_are_those_the_harvest_writers_would_write(previous):
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)
    out = tmp_path / "v2"

    for view in ("github-reuse", "github-complete"):
        before = {f.name: f.read_bytes() for f in (out / "views" / view).iterdir()}
        mh.rewrite_view(out / "views" / view)
        assert {f.name: f.read_bytes() for f in (out / "views" / view).iterdir()} == before
    reuse = mh.read_csv(out / "views" / "github-reuse" / "pairs.csv")
    assert [(p["ontology_id"], p["pattern"]) for p in reuse] == [
        ("dup", "p"), ("keep", "p"), ("swapped", "q")]
    assert reuse[0]["pattern_file"] == "../../corpus/github/dup/patterns/p.ttl"
    stats = by_id([{**r, "ontology_id": r["dataset"]} for r in mh.read_csv(out / "dataset_statistics.csv")])
    assert stats["github-reuse"]["n_pairs"] == "3"
    gs = (out / "gate_summary.csv").read_bytes()
    mh.write_gate_summary(mh.read_csv(out / "MANIFEST.csv"), tmp_path)
    assert (tmp_path / "gate_summary.csv").read_bytes() == gs
    for f in ("MANIFEST.csv", "views/github-reuse/pairs.csv", "gate_summary.md",
              "changes/v2.0.0.csv", "audit/removed_G2_pattern_copy.csv"):
        assert b"\r\n" not in (out / f).read_bytes(), f


def test_every_removal_is_reverified_from_the_files(previous):
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)

    audit = tmp_path / "v2" / "audit"
    g2 = mh.read_csv(audit / "removed_G2_pattern_copy.csv")
    g5 = mh.read_csv(audit / "removed_G5_has_gt.csv")
    assert [(r["ontology_id"], r["verified"]) for r in g5] == [("dated", "ok")]
    assert [r["ontology_id"] for r in g2] == ["copy"]
    summary = {r["rule"]: r for r in mh.read_csv(audit / "audit_summary.csv")}
    assert summary["G5_has_gt"]["n_removed"] == "1"
    before = {f.name: f.read_bytes() for f in audit.iterdir()}
    mh.append_audit(audit, {})          # the harvest writer recomputes the same summary
    assert {f.name: f.read_bytes() for f in audit.iterdir()} == before


def test_an_audit_error_names_the_file_by_its_place_in_the_corpus(tmp_path, monkeypatch):
    # what an unreadable pattern file raises: an OSError quotes the path as a repr
    d = tmp_path / "corpus" / "github" / "o"
    (d / "patterns").mkdir(parents=True)

    def raising(rule, d, r, keeper_dir, min_own_entities):
        raise PermissionError(13, "Permission denied", str(Path(d) / "patterns" / "x.owl"))
    monkeypatch.setattr(rr, "reverify", raising)
    r = row("o", "S", drop_reason="G2_pattern_copy:identical_file", stage_reached="parsed")

    key, reason, verified, ev = rr._verify(("G2_pattern_copy", str(d), r, None, 1))

    assert (key, verified) == (("github", "o"), "DISPUTED")
    assert ev["evidence"].startswith("audit error: PermissionError")
    assert "github/o/patterns/x.owl" in ev["evidence"]
    for spelling in (str(tmp_path), tmp_path.as_posix(), str(tmp_path).replace("\\", "\\\\")):
        assert spelling not in ev["evidence"], ev["evidence"]


def test_the_previous_versions_additions_stay_as_history(previous):
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)

    assert (tmp_path / "v2" / "additions" / "v1.3.0.csv").read_bytes() == \
        (rel / "additions" / "v1.3.0.csv").read_bytes()
    assert not (tmp_path / "v2" / "additions" / "v2.0.0.csv").exists()


def test_changes_list_each_changed_ontology_with_its_cause(previous):
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)

    ch = by_id(mh.read_csv(tmp_path / "v2" / "changes" / "v2.0.0.csv"))

    assert sorted(ch) == ["alice_x", "copy", "dated", "dup", "swapped"]   # "keep" is unchanged
    assert (ch["alice_x"]["old_verdict"], ch["alice_x"]["new_verdict"]) == ("KEPT", "")
    assert ch["alice_x"]["cause"] == "excluded owner"
    assert (ch["copy"]["new_verdict"], ch["copy"]["cause"]) == ("G2", "G2(a)")
    assert (ch["dated"]["old_verdict"], ch["dated"]["new_verdict"]) == ("KEPT", "G5")
    assert ch["dated"]["cause"] == "built-ins"
    assert (ch["swapped"]["old_verdict"], ch["swapped"]["new_verdict"]) == ("G5", "KEPT")
    assert ch["swapped"]["cause"] == "attachment"
    assert ch["swapped"]["pairs_added"] == "q"
    assert (ch["dup"]["old_verdict"], ch["dup"]["new_verdict"]) == ("G3", "KEPT")
    assert ch["dup"]["cause"] == "order effect"


def test_a_summary_records_the_counts_and_the_inputs(previous):
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)

    s = json.loads((tmp_path / "work" / "v2.0.0-summary.json").read_text(encoding="utf-8"))
    assert s["version"] == "2.0.0"
    assert s["gate"]["github"]["kept_reuse"] == 3
    assert s["changes"]["by_cause"]["attachment"] == 1
    assert s["build_order"] == [["base", 4], ["1.3.0", 1]]
    assert set(s["inputs"]) >= {"pipeline/odpqual/gate.py", "pipeline/odpqual/entities.py",
                                "pipeline/odpqual/pattern_catalogue.csv"}


def test_a_summary_records_the_build_environment(previous):
    # what parses (G1) depends on the parser under rdflib as well as on rdflib:
    # libexpat 2.11.0 and later accept names that earlier versions reject
    import importlib.util
    import platform
    import pyexpat

    import pyparsing
    import rdflib
    tmp_path, old, new, rel = previous
    rebuild(tmp_path, old, new, rel)

    s = json.loads((tmp_path / "work" / "v2.0.0-summary.json").read_text(encoding="utf-8"))
    env = s["environment"]
    assert env["python"] == platform.python_version()
    assert env["rdflib"] == rdflib.__version__
    assert env["pyparsing"] == pyparsing.__version__
    assert env["libexpat"] == pyexpat.EXPAT_VERSION
    assert (env["html5rdf"] is None) == (importlib.util.find_spec("html5rdf") is None)
    assert env["system"] == platform.system()


def test_rows_not_yet_analysed_stop_the_rebuild(previous):
    tmp_path, old, new, rel = previous
    # "keep" is the largest file here; leave it for later
    big = (new / "github" / "keep" / "keep.ttl")
    big.write_text(big.read_text(encoding="utf-8") + "# padding\n" * 4000, encoding="utf-8")

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel, "--big-mb", "0.02", "--skip-big")
    assert not (tmp_path / "v2" / "MANIFEST.csv").exists()


def test_a_named_ontology_can_keep_its_previous_row_and_says_so(previous, monkeypatch):
    tmp_path, old, new, rel = previous
    real = rr.analyse_ontology

    def no_room_for_keep(d, ds, **kw):
        if d.name == "keep":
            raise MemoryError()
        return real(d, ds, **kw)
    monkeypatch.setattr(rr, "analyse_ontology", no_room_for_keep)

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel)
    assert rebuild(tmp_path, old, new, rel, "--carry-forward", "github/keep") == 0

    keep = by_id(mh.read_csv(tmp_path / "v2" / "MANIFEST.csv"))["keep"]
    prev = by_id(mh.read_csv(rel / "MANIFEST.csv"))["keep"]
    assert {c: keep[c] for c in MCOLS if c != "path"} == {c: prev[c] for c in MCOLS if c != "path"}
    assert keep["path"] == "github/keep/keep.ttl"
    ch = by_id(mh.read_csv(tmp_path / "v2" / "changes" / "v2.0.0.csv"))
    assert ch["keep"]["cause"] == "not re-gated"
    assert ch["keep"]["old_verdict"] == ch["keep"]["new_verdict"] == "KEPT"
    reuse = mh.read_csv(tmp_path / "v2" / "views" / "github-reuse" / "pairs.csv")
    assert ("keep", "p") in [(p["ontology_id"], p["pattern"]) for p in reuse]
    s = json.loads((tmp_path / "work" / "v2.0.0-summary.json").read_text(encoding="utf-8"))
    assert s["carried_forward"] == ["github/keep"]


def test_a_carried_row_must_still_describe_the_archived_file(previous):
    tmp_path, old, new, rel = previous
    f = new / "github" / "keep" / "keep.ttl"
    f.write_text(f.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel, "--big-mb", "0.0001", "--skip-big",
                "--carry-forward", *[f"github/{o}" for o in ("copy", "dated", "dup", "keep", "swapped")])


# ------------------------------------------- a file restored to its first bytes
#
# The archive keeps the bytes it was given. The one sanctioned change is
# restoring the bytes first retrieved from the source where the archive held a
# copy the harvesting pipeline had re-serialised. --restored names each such
# file with both hashes; any other file whose hash differs still stops the
# rebuild, and changes/ lists every restored file, whether or not its verdict
# changed.

def restore(new: Path, oid: str, tmp_path: Path, *, previous_sha: str | None = None) -> Path:
    f = new / "github" / oid / f"{oid}.ttl"
    before = sha(f)
    f.write_text(f.read_text(encoding="utf-8") + "# as first retrieved\n", encoding="utf-8")
    listing = tmp_path / "restored.csv"
    write_rows(listing, [{"dataset": "github", "ontology_id": oid,
                          "path": f"github/{oid}/{oid}.ttl",
                          "previous_sha256": previous_sha or before, "sha256": sha(f),
                          "format": "Turtle"}],
               ["dataset", "ontology_id", "path", "previous_sha256", "sha256", "format"])
    return listing


def test_a_restored_file_is_gated_and_listed_with_its_cause(previous):
    tmp_path, old, new, rel = previous
    listing = restore(new, "keep", tmp_path)

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel)
    assert rebuild(tmp_path, old, new, rel, "--restored", str(listing)) == 0

    keep = by_id(mh.read_csv(tmp_path / "v2" / "MANIFEST.csv"))["keep"]
    assert keep["content_sha256"] == sha(new / "github" / "keep" / "keep.ttl")
    ch = by_id(mh.read_csv(tmp_path / "v2" / "changes" / "v2.0.0.csv"))
    assert ch["keep"]["cause"] == "original bytes restored"
    assert ch["keep"]["old_verdict"] == ch["keep"]["new_verdict"] == "KEPT"
    assert ch["keep"]["pairs_removed"] == ch["keep"]["pairs_added"] == ""


def test_a_restored_file_must_be_listed_with_the_hash_the_release_recorded(previous):
    tmp_path, old, new, rel = previous
    listing = restore(new, "keep", tmp_path, previous_sha="0" * 64)

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel, "--restored", str(listing))
    assert not (tmp_path / "v2" / "MANIFEST.csv").exists()


def test_a_restored_file_cannot_keep_its_previous_row(previous):
    tmp_path, old, new, rel = previous
    listing = restore(new, "keep", tmp_path)

    with pytest.raises(SystemExit, match="github/keep"):
        rebuild(tmp_path, old, new, rel, "--restored", str(listing), "--carry-forward", "github/keep")


def test_a_restored_file_whose_verdict_changed_for_another_reason_has_both_causes():
    previous = [row("e", "OLD", n_gt_patterns="0", max_reuse_pct="0.0",
                    drop_reason="G5_has_gt:no_pattern_overlap", stage_reached="substantive"),
                row("g", "G-OLD", n_own_entities="0", drop_reason="G4_substantive:own_entities=0<1",
                    stage_reached="parsed")]
    new = [g2a("e", "NEW"), row("g", "G-NEW", n_own_entities="0",
                                drop_reason="G4_substantive:own_entities=0<1", stage_reached="parsed")]

    got = rr.change_rows(previous, {mh.key(r): r for r in new}, {}, {}, {}, {}, {},
                         restored={("github", "e"), ("github", "g")})

    assert {r["ontology_id"]: r["cause"] for r in got} == {
        "e": "G2(a); original bytes restored", "g": "original bytes restored"}
    assert {r["ontology_id"]: (r["old_verdict"], r["new_verdict"]) for r in got} == {
        "e": ("G5", "G2"), "g": ("G4", "G4")}


@pytest.mark.parametrize("touched, cause", [
    (set(), "original bytes restored"),                       # only its own file changed
    ({("github", "t")}, "attachment; original bytes restored"),  # its patterns did too
])
def test_a_change_on_the_restored_bytes_is_judged_against_the_previous_files(touched, cause):
    k = ("github", "t")
    previous = [row("t", "OLD")]
    new = {k: row("t", "NEW", n_gt_patterns="0", max_reuse_pct="0.0",
                  drop_reason="G5_has_gt:no_pattern_overlap", stage_reached="substantive")}
    p = [{"pattern": "p", "complete_reuse": 0}]
    on_previous_files = {k: row("t", "OLD")}

    got = rr.change_rows(previous, new, {}, {k: p}, {}, on_previous_files, {k: p},
                         restored={k}, touched=touched)

    assert [(r["ontology_id"], r["cause"]) for r in got] == [("t", cause)]


@pytest.mark.parametrize("patterns", [
    {"p": PATTERN},                                       # partial reuse
    {"p": PATTERN, "q": OTHER},                           # one pattern without overlap
    {"p": PATTERN, "e": OWL},                             # a pattern without entities
    {"p": PATTERN, "bad": "this is not turtle"},          # a pattern that does not parse
    {"p": PATTERN, "q": DATED},                           # overlap only on a built-in
])
def test_pairs_from_the_analysis_equal_build_release_pair_rows(tmp_path, patterns):
    corpus = tmp_path / "corpus"
    d = put(corpus, "o", onto("http://ex.org/o", f"{P}#A", f"{P}#B", f"{Q}#C",
                              extra="<http://ex.org/o#at> a owl:DatatypeProperty ;"
                                    " rdfs:range xsd:dateTime .\n"), patterns)

    rec = rr.analyse_ontology(d, "github")

    assert rr.pairs_from_record(rec, d, "github") == rr.view_pairs(d, "github")


def test_two_pattern_files_with_one_stem_fall_back_to_pair_rows(tmp_path):
    corpus = tmp_path / "corpus"
    d = put(corpus, "o", onto("http://ex.org/o", f"{P}#A", f"{Q}#C"), {"p": PATTERN})
    (d / "patterns" / "p.owl").write_text(
        '<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        ' xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Class rdf:about="http://odp.org/q#C"/>'
        "</rdf:RDF>", encoding="utf-8")

    rec = rr.analyse_ontology(d, "github")
    assert rr.pairs_from_record(rec, d, "github") is None

    got = rr.analyse_corpus(corpus, tmp_path / "cache")
    assert got[("github", "o")]["n_gt_patterns"] == "1"     # the record kept one of the two
    assert len(rr.cached_pairs(tmp_path / "cache")[("github", "o")]) == 2


def test_a_change_the_previous_gate_does_not_give_back_is_unexplained(previous):
    tmp_path, old, new, rel = previous
    # the previous release says "keep" had no ground truth, but its unchanged
    # files give one under the previous gate's counting too
    rows = mh.read_csv(rel / "MANIFEST.csv")
    for r in rows:
        if r["ontology_id"] == "keep":
            r.update(n_gt_patterns="0", max_reuse_pct="0.0", stage_reached="substantive",
                     drop_reason="G5_has_gt:no_pattern_overlap")
    write_rows(rel / "MANIFEST.csv", rows)

    rebuild(tmp_path, old, new, rel)

    ch = by_id(mh.read_csv(tmp_path / "v2" / "changes" / "v2.0.0.csv"))
    assert (ch["keep"]["old_verdict"], ch["keep"]["new_verdict"]) == ("G5", "KEPT")
    assert ch["keep"]["cause"] == "unexplained"
    assert ch["dated"]["cause"] == "built-ins"          # the previous counting gives it back
    s = json.loads((tmp_path / "work" / "v2.0.0-summary.json").read_text(encoding="utf-8"))
    assert s["unexplained"] == ["github/keep"]


def test_a_carried_removal_keeps_its_previous_audit_row_with_the_corpus_path(previous, monkeypatch):
    tmp_path, old, new, rel = previous
    write_rows(rel / "audit" / "removed_G5_has_gt.csv",
               [{"dataset": "github", "ontology_id": "swapped", "evidence": "0 overlap across 1 pattern file(s)",
                 "verified": "ok", "drop_reason": "G5_has_gt:no_pattern_overlap", "n_entities_wide": "2",
                 "n_own_entities": "2", "n_pattern_files": "1",
                 "path": r"C:\machine\release-iri\corpus\github\swapped\swapped.ttl"}],
               ["dataset", "evidence", "ontology_id", "verified", "drop_reason", "n_entities_wide",
                "n_own_entities", "n_pattern_files", "path"])
    real = rr.analyse_ontology

    def no_room_for_swapped(d, ds, **kw):
        if d.name == "swapped" and "v2-corpus" in str(d):
            raise MemoryError()
        return real(d, ds, **kw)
    monkeypatch.setattr(rr, "analyse_ontology", no_room_for_swapped)

    assert rebuild(tmp_path, old, new, rel, "--carry-forward", "github/swapped") == 0

    g5 = by_id(mh.read_csv(tmp_path / "v2" / "audit" / "removed_G5_has_gt.csv"))
    assert g5["swapped"]["path"] == "github/swapped/swapped.ttl"
    assert g5["swapped"]["verified"] == "ok"


# ------------------------------------------------- order effects, precisely
#
# G2 is tested before G3, so an ontology that is now a pattern copy leaves its
# duplicate group because of its own files, not because another ontology
# changed; and one that passes G2 only with its new pattern files is a G3
# duplicate of the copy published first as a matter of course. An "order
# effect" is a change of G3 status that the ontology's own files do not explain.

def g2a(oid, sha_, **kw):
    return row(oid, sha_, drop_reason="G2_pattern_copy:declares_pattern_iri(p)",
               self_match_reason="declares_pattern_iri", stage_reached="parsed", **kw)


def g3(oid, sha_, of, **kw):
    return row(oid, sha_, duplicate_of=of, drop_reason=f"G3_duplicate:of({of})",
               stage_reached="parsed", **kw)


def causes(previous, new, cf=None, legacy=None):
    ch = rr.change_rows(previous, {mh.key(r): r for r in new}, {}, {}, {}, cf or {}, {},
                        legacy, {})
    return {r["ontology_id"]: r["cause"] for r in ch}


def test_a_duplicate_that_is_now_a_pattern_copy_changed_because_of_g2a_alone():
    previous = [row("k", "S"), g3("d", "S", of="k")]
    new = [g2a("k", "S"), g2a("d", "S")]

    assert causes(previous, new) == {"k": "G2(a)", "d": "G2(a)"}


def test_a_copy_that_passes_g2_with_its_new_pattern_files_is_a_duplicate_by_attachment():
    previous = [row("k", "S"), row("d", "S", drop_reason="G2_pattern_copy:identical_entities(q)",
                                     self_match_reason="identical_entities", stage_reached="parsed")]
    new = [row("k", "S"), g3("d", "S", of="k")]
    on_previous_files = {("github", "d"): previous[1]}

    assert causes(previous, new, cf=on_previous_files) == {"d": "attachment"}


def test_a_duplicate_whose_original_left_and_whose_count_changed_has_both_causes():
    previous = [row("k", "S"), g3("d", "S", of="k")]
    new = [row("d", "S", n_gt_patterns="0", max_reuse_pct="0.0",
               drop_reason="G5_has_gt:no_pattern_overlap", stage_reached="substantive")]
    legacy = {("github", "d"): row("d", "S")}

    got = rr.change_rows(previous, {mh.key(r): r for r in new}, {("github", "k"): "excluded owner"},
                         {}, {}, {}, {}, legacy, {})

    assert {r["ontology_id"]: r["cause"] for r in got} == {
        "k": "excluded owner", "d": "built-ins; order effect"}


def test_duplicates_that_now_point_at_another_original_are_counted():
    previous = [row("k", "S"), g3("d1", "S", of="k"), g3("d2", "S", of="k"), g3("e", "T", of="f"),
                row("f", "T")]
    new = {mh.key(r): r for r in [row("d1", "S"), g3("d2", "S", of="d1"), g3("e", "T", of="f"),
                                  row("f", "T")]}

    assert rr.g3_original_changed(previous, new) == [("github", "d2")]


# ------------------------------------------------ the cache and the gate

def test_a_cache_written_by_another_gate_is_not_used(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", f"{P}#A", "http://ex.org/a#X"))
    rr.analyse_corpus(corpus, tmp_path / "cache")

    monkeypatch.setattr(rr, "gate_fingerprint", lambda: {"pipeline/odpqual/gate.py": "other"})
    with pytest.raises(SystemExit, match="another gate"):
        rr.analyse_corpus(corpus, tmp_path / "cache")


def test_a_cache_of_the_previous_gates_counting_is_kept_apart(tmp_path):
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", f"{P}#A", "http://ex.org/a#X"))
    rr.analyse_corpus(corpus, tmp_path / "cache", legacy=True)

    with pytest.raises(SystemExit, match="another gate"):
        rr.analyse_corpus(corpus, tmp_path / "cache")


def test_the_code_is_identified_by_its_bytes_as_git_stores_them(tmp_path):
    # a Windows checkout (core.autocrlf) ends its lines with CRLF where git and a
    # Linux checkout have LF: one commit must give one digest in gate.json and in
    # the summary's inputs, whatever machine checked it out
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"x = 1\ny = 2\n")
    crlf.write_bytes(b"x = 1\r\ny = 2\r\n")

    assert rr.file_sha(crlf) == rr.file_sha(lf) == hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()


def test_a_cache_that_records_no_gate_is_not_used(tmp_path):
    corpus = tmp_path / "corpus"
    put(corpus, "a", onto("http://ex.org/a", f"{P}#A", "http://ex.org/a#X"))
    rr.analyse_corpus(corpus, tmp_path / "cache")
    (tmp_path / "cache" / "gate.json").unlink()

    with pytest.raises(SystemExit, match="records no gate"):
        rr.analyse_corpus(corpus, tmp_path / "cache")


# ------------------------------------------------- memory: never take the machine down
#
# A carried ontology is carried because this machine cannot hold it: parsing
# it anyway is what must not happen. A large file is analysed in a process of
# its own under a watchdog: when the machine's available memory falls below
# --min-free-gb the process is stopped and the row stays pending.

def test_a_carried_ontology_is_never_analysed(previous, monkeypatch):
    tmp_path, old, new, rel = previous
    real = rr.analyse_ontology

    def watch(d, ds, **kw):
        if d.name == "keep" and "v2-corpus" in str(d):
            pytest.fail("a carried ontology was analysed")
        return real(d, ds, **kw)
    monkeypatch.setattr(rr, "analyse_ontology", watch)

    assert rebuild(tmp_path, old, new, rel, "--carry-forward", "github/keep") == 0


def big_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    put(corpus, "big", onto("http://ex.org/b", f"{P}#A", *[f"http://ex.org/b#X{i}" for i in range(400)]))
    return corpus


def test_a_large_file_is_not_started_without_enough_free_memory(tmp_path, monkeypatch):
    corpus = big_corpus(tmp_path)
    monkeypatch.setattr(rr, "available_bytes", lambda: 0)

    got = rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.01, min_free_gb=1.0)

    assert got == {}
    assert rr.pending(corpus, tmp_path / "cache") == [("github", "big")]


def test_a_large_file_is_stopped_when_memory_runs_low(tmp_path, monkeypatch):
    corpus = big_corpus(tmp_path)
    readings = iter([8 * 2**30])                       # enough to start, then none
    monkeypatch.setattr(rr, "available_bytes", lambda: next(readings, 0))

    got = rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.01, min_free_gb=1.0)

    assert got == {}
    assert rr.pending(corpus, tmp_path / "cache") == [("github", "big")]


def test_a_large_file_is_analysed_in_a_process_of_its_own(tmp_path, monkeypatch):
    corpus = big_corpus(tmp_path)
    monkeypatch.setattr(rr, "available_bytes", lambda: 64 * 2**30)
    monkeypatch.setattr(rr, "analyse_ontology", lambda *a, **k: pytest.fail("analysed in-process"))

    got = rr.analyse_corpus(corpus, tmp_path / "cache", big_mb=0.01, min_free_gb=1.0)

    assert got[("github", "big")]["n_own_entities"] == "400"
