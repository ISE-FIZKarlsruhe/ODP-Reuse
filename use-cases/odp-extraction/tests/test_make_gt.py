"""tools/make_gt.py: frozen UC1 ground truth from a release.

The fixture is a two-ontology miniature release.  Every expected entity set is
derived by hand from the Turtle below under the WIDE definition (declared
classes and properties, subClassOf objects, domain/range objects).
"""
import csv
import hashlib
import json
import subprocess
import sys

from conftest import USECASE

EX = "http://example.org/o1#"
EX2 = "http://example.org/o2#"
DUL = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#"
PC = "http://example.org/pc#"
PFX = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

O1 = PFX + f"""
<{EX}Student> a owl:Class ; rdfs:subClassOf <{DUL}Agent> ; rdfs:label "Student" .
<{EX}Course> a owl:Class .
<{EX}attends> a owl:ObjectProperty ; rdfs:domain <{EX}Student> ; rdfs:range <{EX}Course> .
<{DUL}Role> a owl:Class .
"""
PA = PFX + f"""
<{DUL}Agent> a owl:Class . <{DUL}Role> a owl:Class .
<{DUL}Person> a owl:Class ; rdfs:subClassOf <{DUL}Agent> .
<{DUL}classifies> a owl:ObjectProperty .
"""
PB = PFX + "<http://example.org/other#Thing1> a owl:Class .\n"
O2 = PFX + f"""
<{EX2}Wheel> a owl:Class ; rdfs:subClassOf <{PC}Part> .
<{PC}Part> a owl:Class . <{PC}partOf> a owl:ObjectProperty .
"""
PCP = PFX + f"<{PC}Part> a owl:Class . <{PC}partOf> a owl:ObjectProperty .\n"

O1_ENTS = sorted([f"{EX}Course", f"{EX}Student", f"{EX}attends",
                  f"{DUL}Agent", f"{DUL}Role"])
O2_ENTS = sorted([f"{EX2}Wheel", f"{PC}Part", f"{PC}partOf"])

PAIR_COLS = ["ontology_id", "ontology_dir", "pattern", "pattern_file",
             "n_pattern_entities", "n_reused_entities", "coverage_pct",
             "complete_reuse", "n_label_entities"]


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_release(tmp_path, n_reused_o1=2, sha_o1=None, o1_text=O1, n_o1=5):
    corpus = tmp_path / "corpus"
    f1 = _write(corpus / "github" / "alice_repo_o1" / "alice_repo_o1.ttl", o1_text)
    _write(corpus / "github" / "alice_repo_o1" / "patterns" / "agentrole.ttl", PA)
    _write(corpus / "github" / "alice_repo_o1" / "patterns" / "other.ttl", PB)
    f2 = _write(corpus / "noOBO" / "o2" / "o2.ttl", O2)
    _write(corpus / "noOBO" / "o2" / "patterns" / "partof.ttl", PCP)
    rel = tmp_path / "release"
    rel.mkdir()
    with (rel / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "dataset", "content_sha256",
                    "n_entities_wide", "drop_reason"])
        w.writerow(["alice_repo_o1", "github", sha_o1 or _sha(f1), n_o1, ""])
        w.writerow(["o2", "noOBO", _sha(f2), 3, ""])
        w.writerow(["dropped_one", "github", "x", 0, "G1_parse:BadSyntax"])
    for view, rows in (
            ("github-reuse", [["alice_repo_o1", "../../corpus/github/alice_repo_o1",
                               "agentrole",
                               "../../corpus/github/alice_repo_o1/patterns/agentrole.ttl",
                               4, n_reused_o1, 50.0, 0, 0]]),
            ("noOBO-reuse", [["o2", "../../corpus/noOBO/o2", "partof",
                              "../../corpus/noOBO/o2/patterns/partof.ttl",
                              2, 2, 100.0, 1, 0]])):
        p = rel / "views" / view / "pairs.csv"
        p.parent.mkdir(parents=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(PAIR_COLS)
            w.writerows(rows)
    log = _write(tmp_path / "download_log.csv",
                 "pattern_label,pattern_iri,match_label,sanitized_label,url\n"
                 "AgentRole,http://x,alice/repo,alice_repo_o1,https://x\n")
    return rel, corpus, log


def run_make_gt(rel, corpus, out, *extra):
    return subprocess.run(
        [sys.executable, str(USECASE / "tools" / "make_gt.py"),
         "--release", str(rel), "--corpus-root", str(corpus),
         "--out", str(out), *extra],
        capture_output=True, text=True)


def _jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_writes_one_line_per_pair_with_the_reused_iris(tmp_path):
    rel, corpus, _ = make_release(tmp_path)
    r = run_make_gt(rel, corpus, tmp_path / "gt")
    assert r.returncode == 0, r.stderr
    rows = _jsonl(tmp_path / "gt" / "gt_instances.jsonl")
    assert [(x["dataset"], x["ontology_id"], x["pattern"]) for x in rows] == [
        ("github", "alice_repo_o1", "agentrole"), ("noOBO", "o2", "partof")]
    assert rows[0]["entities"] == [f"{DUL}Agent", f"{DUL}Role"]
    assert rows[0]["n_pattern_entities"] == 4
    assert rows[0]["complete_reuse"] == 0
    assert rows[1]["entities"] == [f"{PC}Part", f"{PC}partOf"]
    assert rows[1]["complete_reuse"] == 1


def test_writes_each_host_universe_and_its_size(tmp_path):
    rel, corpus, _ = make_release(tmp_path)
    assert run_make_gt(rel, corpus, tmp_path / "gt").returncode == 0
    hosts = {h["ontology_id"]: h for h in _jsonl(tmp_path / "gt" / "gt_hosts.jsonl")}
    assert set(hosts) == {"alice_repo_o1", "o2"}
    assert hosts["alice_repo_o1"]["entities"] == O1_ENTS
    assert hosts["alice_repo_o1"]["n_gt"] == 1
    assert hosts["o2"]["entities"] == O2_ENTS
    assert hosts["o2"]["main_file"] == "noOBO/o2/o2.ttl"


def test_count_mismatch_with_the_view_fails_and_is_recorded(tmp_path):
    rel, corpus, _ = make_release(tmp_path, n_reused_o1=3)
    r = run_make_gt(rel, corpus, tmp_path / "gt")
    assert r.returncode == 1
    mm = list(csv.DictReader((tmp_path / "gt" / "gt_mismatches.csv").open(
        encoding="utf-8")))
    assert [(m["ontology_id"], m["pattern"], m["kind"], m["view_n"],
             m["computed_n"]) for m in mm] == [
        ("alice_repo_o1", "agentrole", "count", "3", "2")]


def test_count_mismatch_can_be_downgraded_to_a_warning(tmp_path):
    rel, corpus, _ = make_release(tmp_path, n_reused_o1=3)
    r = run_make_gt(rel, corpus, tmp_path / "gt", "--on-mismatch", "warn")
    assert r.returncode == 0
    meta = json.loads((tmp_path / "gt" / "gt_meta.json").read_text())
    assert meta["n_mismatches"] == 1 and meta["consistent_with_view"] is False


def test_main_file_hash_is_checked_against_the_manifest(tmp_path):
    rel, corpus, _ = make_release(tmp_path, sha_o1="0" * 64)
    r = run_make_gt(rel, corpus, tmp_path / "gt", "--on-mismatch", "warn")
    assert r.returncode == 0
    hosts = {h["ontology_id"]: h for h in _jsonl(tmp_path / "gt" / "gt_hosts.jsonl")}
    assert hosts["alice_repo_o1"]["sha256_ok"] is False
    assert hosts["o2"]["sha256_ok"] is True
    meta = json.loads((tmp_path / "gt" / "gt_meta.json").read_text())
    assert meta["n_sha256_mismatch"] == 1


def test_repository_groups_are_not_frozen_here(tmp_path):
    # Review C-5: UC1 uses UC2's repository groups (provenance.csv and
    # noOBO_families.csv, merged by near-duplicates), read by score_uc1.py.
    # The harvest download_log.csv files are in neither the repository nor
    # the release, so make_gt no longer reads them or writes groups.csv.
    rel, corpus, log = make_release(tmp_path)
    r = run_make_gt(rel, corpus, tmp_path / "gt", "--repo-map", str(log))
    assert r.returncode == 2 and "--repo-map" in r.stderr
    assert run_make_gt(rel, corpus, tmp_path / "gt").returncode == 0
    assert not (tmp_path / "gt" / "groups.csv").exists()


def test_a_linked_corpus_root_is_used_as_given(tmp_path):
    from conftest import dir_link
    rel, corpus, _log = make_release(tmp_path)
    short = dir_link(tmp_path / "short", corpus)
    r = run_make_gt(rel, short, tmp_path / "gt")
    assert r.returncode == 0, r.stdout + r.stderr
    hosts = _jsonl(tmp_path / "gt" / "gt_hosts.jsonl")
    assert [h["main_file"] for h in hosts] == [
        "github/alice_repo_o1/alice_repo_o1.ttl", "noOBO/o2/o2.ttl"]
    meta = json.loads((tmp_path / "gt" / "gt_meta.json").read_text())
    assert meta["corpus_root"] == "short"            # by name, never the path


# ------------------------------------------- path-free metadata (review C-4)
def test_gt_meta_is_path_free_and_records_the_code_state(tmp_path):
    from extractbench.provenance import absolute_paths_in
    rel, corpus, _ = make_release(tmp_path)
    assert run_make_gt(rel, corpus, tmp_path / "gt").returncode == 0
    meta = json.loads((tmp_path / "gt" / "gt_meta.json").read_text())
    assert absolute_paths_in(meta) == []
    assert str(tmp_path) not in json.dumps(meta)
    assert meta["release"] == "release"
    assert meta["manifest"] == {"name": "MANIFEST.csv",
                                "sha256": _sha(rel / "MANIFEST.csv")}
    code = meta["code"]
    assert len(code["commit"]) == 40 and isinstance(code["dirty"], bool)
    assert len(code["code_sha256"]["sha256"]) == 64
    assert meta["n_hosts_without_gt"] == 0


def test_mismatch_details_carry_no_machine_path(tmp_path):
    import shutil
    rel, corpus, _ = make_release(tmp_path)
    shutil.rmtree(corpus / "noOBO" / "o2")
    r = run_make_gt(rel, corpus, tmp_path / "gt", "--on-mismatch", "warn")
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "gt" / "gt_mismatches.csv").read_text(encoding="utf-8")
    assert "no_ontology_dir" in text and "noOBO/o2" in text
    assert str(tmp_path) not in text and str(tmp_path.as_posix()) not in text


def test_ids_restrict_the_population(tmp_path):
    rel, corpus, _ = make_release(tmp_path)
    ids = _write(tmp_path / "ids.txt", "noOBO/o2\n")
    r = run_make_gt(rel, corpus, tmp_path / "gt", "--ids", str(ids))
    assert r.returncode == 0, r.stderr
    hosts = _jsonl(tmp_path / "gt" / "gt_hosts.jsonl")
    assert [(h["dataset"], h["ontology_id"]) for h in hosts] == [("noOBO", "o2")]
    meta = json.loads((tmp_path / "gt" / "gt_meta.json").read_text())
    assert meta["ids"] == {"name": "ids.txt", "sha256": _sha(ids)}
    assert meta["n_ontologies"] == {"github": 0, "noOBO": 1}


# ------------------------------- machine paths in ground-truth IRIs (C-7 item 4)
# A relative IRI (here <#Local>) is resolved against the location the parser is
# given.  Until odpqual resolves it against a fixed, machine-independent base,
# that location is the file's absolute path and the IRI carries the machine
# path (a user name under C:\\Users\\<name>).  make_gt must refuse such a
# ground truth and accept the same file once the base is fixed.
O1_REL = O1 + "<#Local> a owl:Class .\n"


def _parse_with(base_of):
    """A stand-in for odpqual.entities.parse_graph that resolves relative IRIs
    against ``base_of(path, name)``."""
    from pathlib import Path

    from rdflib import Graph

    def parse_graph(path, name=None):
        g = Graph()
        g.parse(str(path), format="turtle", publicID=base_of(Path(path), name))
        return g, ""
    return parse_graph


def _make_gt_in_process(monkeypatch, rel, corpus, out, base_of):
    import make_gt
    import odpqual.gate as gate
    monkeypatch.setattr(gate, "parse_graph", _parse_with(base_of))
    return make_gt.main(["--release", str(rel), "--corpus-root", str(corpus),
                         "--out", str(out)])


def test_a_relative_iri_resolved_against_the_file_path_is_refused(
        tmp_path, monkeypatch, capsys):
    rel, corpus, _ = make_release(tmp_path, o1_text=O1_REL, n_o1=6)
    out = tmp_path / "gt"
    rc = _make_gt_in_process(monkeypatch, rel, corpus, out,
                             lambda p, name: p.resolve().as_uri())
    assert rc == 1
    assert not (out / "gt_hosts.jsonl").exists()
    assert not (out / "gt_instances.jsonl").exists()
    meta = json.loads((out / "gt_meta.json").read_text())
    assert meta["refused"] == "machine_path_iris"
    assert meta["n_machine_path_iris"] == 1
    assert meta["consistent_with_view"] is False
    report = (out / "gt_machine_paths.csv").read_text(encoding="utf-8")
    printed = capsys.readouterr()
    for text in (report, printed.out + printed.err, json.dumps(meta)):
        assert str(tmp_path.as_posix()).lower() not in text.lower()
    assert "alice_repo_o1" in report and "#Local" in report


def test_a_stale_ground_truth_is_removed_when_refused(tmp_path, monkeypatch):
    rel, corpus, _ = make_release(tmp_path, o1_text=O1_REL, n_o1=6)
    out = tmp_path / "gt"
    _write(out / "gt_hosts.jsonl", "{}\n")
    _write(out / "gt_instances.jsonl", "{}\n")
    rc = _make_gt_in_process(monkeypatch, rel, corpus, out,
                             lambda p, name: p.resolve().as_uri())
    assert rc == 1 and not (out / "gt_hosts.jsonl").exists()
    assert not (out / "gt_instances.jsonl").exists()


def test_a_relative_iri_resolved_against_a_fixed_base_is_accepted(
        tmp_path, monkeypatch):
    # odpqual's base since 10 Dec (CORPUS_BASE), and two other fixed bases
    for i, base in enumerate(("file:///odp-reuse/corpus/", "file:///corpus/",
                              "urn:x-odp-reuse:")):
        rel, corpus, _ = make_release(tmp_path / f"b{i}", o1_text=O1_REL,
                                      n_o1=6)
        out = tmp_path / f"b{i}" / "gt"
        rc = _make_gt_in_process(monkeypatch, rel, corpus, out,
                                 lambda p, name, b=base: b + name)
        assert rc == 0, base
        hosts = {h["ontology_id"]: h for h in _jsonl(out / "gt_hosts.jsonl")}
        assert base + "github/alice_repo_o1/alice_repo_o1.ttl#Local" in \
            hosts["alice_repo_o1"]["entities"]


def test_the_installed_odpqual_either_fixes_the_base_or_is_refused(tmp_path):
    # Runs make_gt with the real odpqual.  Agent G is moving odpqual to a fixed
    # base; until that lands the GT is refused, afterwards it is accepted.
    # Either way no machine path may reach a written file.
    from odpqual.entities import parse_graph

    from extractbench.provenance import machine_path_iris
    rel, corpus, _ = make_release(tmp_path, o1_text=O1_REL, n_o1=6)
    host = corpus / "github" / "alice_repo_o1" / "alice_repo_o1.ttl"
    g, _err = parse_graph(host, name="github/alice_repo_o1/alice_repo_o1.ttl")
    local = next(str(s) for s in g.subjects() if str(s).endswith("#Local"))
    fixed = not machine_path_iris([local], roots=[corpus])
    print("installed odpqual resolves <#Local> to", local if fixed else
          "the file path (machine path)")
    r = run_make_gt(rel, corpus, tmp_path / "gt")
    out = tmp_path / "gt"
    for f in out.iterdir():
        assert str(tmp_path.as_posix()).lower() not in \
            f.read_text(encoding="utf-8").lower(), f.name
    if fixed:
        assert r.returncode == 0, ("fixed base", local, r.stdout + r.stderr)
    else:
        assert r.returncode == 1, ("file-path base", r.stdout + r.stderr)
        assert json.loads((out / "gt_meta.json").read_text())["refused"] == \
            "machine_path_iris"
