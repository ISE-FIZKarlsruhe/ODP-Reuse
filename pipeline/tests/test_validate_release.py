"""release-iri/validate_release.py, run as it ships: copied into a small release
root and executed there.

Check 6: the kept set of MANIFEST.csv must match the views in both directions.
Check 7: corpus-hashed/ must hold exactly the corpus's files -- every RDF file
of corpus/ hashed to its .nt, listed in hash_failures.csv, or left out under its
licence and listed in licence_exclusions.csv, and nothing else (an ontology
removed from the release, e.g. an excluded owner's, must not stay in the twin).
A failure is a file the gate could not parse; the main file of an ontology whose
licence allows no adaptations is left out (decision D5), and every row of
licence_exclusions.csv is such a file, with D5's reason and licence;
dropped_statements.csv is written as hash_corpus.py writes it; the twin is
finished (its side files there, no journal, no *.part file); and its README.md
records the versions it was built with, as hash_corpus.py does from v2.0.0 on
(a twin without them was hashed before decisions D2 and D4).
Check 8: provenance.csv has one row per MANIFEST.csv row, and evidence/ describes
only released rows and pairs, with their released verdicts.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

VALIDATOR = Path(__file__).resolve().parents[2] / "release-iri" / "validate_release.py"


def write_csv(path: Path, rows: list[dict], eol: str = "\n") -> None:
    """A table as the release writes it: UTF-8, LF line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator=eol)
        w.writeheader()
        w.writerows(rows)


def touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# the sentence of the twin's README.md in which hash_corpus.py records the
# versions it hashed with (wrapped, as it writes it): from v2.0.0 on, the code
# that also leaves out the statements of decisions D2 and D4
BUILT = ("**Reproducing it.** This tree was built with Python 3.11.18, rdflib\n7.6.0, "
         "pyparsing 3.0.9 and libexpat 2.9.0\n(`pyexpat.EXPAT_VERSION`), without html5rdf.\n")


@pytest.fixture
def release(tmp_path: Path) -> Path:
    """Two kept GitHub ontologies (a, b) with one pattern each, one dropped (c),
    the plain corpus and its hashed twin."""
    root = tmp_path / "release"
    root.mkdir()
    shutil.copy(VALIDATOR, root / "validate_release.py")
    write_csv(root / "MANIFEST.csv", [
        {"ontology_id": "a", "dataset": "github", "drop_reason": ""},
        {"ontology_id": "b", "dataset": "github", "drop_reason": ""},
        {"ontology_id": "c", "dataset": "github", "drop_reason": "G4_substantive:own_entities=0<1"},
    ])
    view = root / "views" / "github-reuse"
    write_csv(view / "pairs.csv", [
        {"ontology_id": o, "ontology_dir": f"../../corpus/github/{o}", "pattern": "p",
         "pattern_file": f"../../corpus/github/{o}/patterns/p.owl", "complete_reuse": "0"}
        for o in ("a", "b")])
    write_csv(view / "ontologies.csv", [{"ontology_id": o, "dataset": "github"} for o in ("a", "b")])
    write_csv(view / "statistics.csv", [{"n_ontologies": 2, "n_pairs": 2, "n_complete_pairs": 0}])
    for rel in ("a/a.owl", "a/patterns/p.owl", "b/b.ttl", "b/patterns/p.owl", "c/c.owl"):
        touch(root / "corpus" / "github" / rel)
        touch(root / "corpus-hashed" / "github" / Path(rel).with_suffix(".nt"))
    # the side files hash_corpus.py writes at the end of every run
    touch(root / "corpus-hashed" / "format_map.csv", "file_hashed,file_plain\n")
    touch(root / "corpus-hashed" / "README.md", f"# corpus-hashed\n\n{BUILT}")
    return root


def run(root: Path) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-I", str(root / "validate_release.py")],
                       capture_output=True, text=True, cwd=root)
    return p.returncode, p.stdout + p.stderr


def test_the_release_copy_is_the_one_write_release_readme_writes():
    # write_release_readme.py writes release-iri/validate_release.py from its
    # VALIDATOR string on every harvest, so the two must not drift apart
    import write_release_readme
    copy = VALIDATOR.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert write_release_readme.VALIDATOR == copy


def test_a_consistent_release_passes(release):
    code, out = run(release)
    assert code == 0, out


def test_a_twin_holding_an_ontology_the_corpus_does_not_have_fails(release):
    touch(release / "corpus-hashed" / "github" / "ebrahimnorouzi_x" / "ebrahimnorouzi_x.nt")
    code, out = run(release)
    assert code == 1, out
    assert "github/ebrahimnorouzi_x/ebrahimnorouzi_x.nt" in out


def test_a_twin_missing_an_ontology_fails(release):
    shutil.rmtree(release / "corpus-hashed" / "github" / "c")
    code, out = run(release)
    assert code == 1, out
    assert "github/c/c.owl" in out


def test_a_twin_missing_a_pattern_file_fails(release):
    (release / "corpus-hashed" / "github" / "a" / "patterns" / "p.nt").unlink()
    code, out = run(release)
    assert code == 1, out
    assert "github/a/patterns/p.owl" in out


def test_a_file_that_could_not_be_hashed_is_accounted_for_by_hash_failures(release):
    shutil.rmtree(release / "corpus-hashed" / "github" / "c")
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/c/c.owl", "reason": "parse_error", "detail": "BadSyntax"}])
    code, out = run(release)
    assert code == 0, out
    assert "1 file(s) could not be hashed" in out


@pytest.mark.parametrize("junk, nt", [("github/zz/zz.owl", None),
                                      ("corpus/github/c/c.owl", "github/c/c.nt")])
def test_a_hash_failure_row_that_names_no_file_of_the_corpus_fails(release, junk, nt):
    # hash_failures.csv names files relative to corpus/; a row for no such file
    # (a file the corpus lacks, or a path with another root) is not a failure
    if nt:
        (release / "corpus-hashed" / nt).unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": junk, "reason": "parse_error", "detail": "x"}])
    code, out = run(release)
    assert code == 1, out
    assert "hash_failures.csv" in out and junk in out and "no RDF file of corpus/" in out


def test_a_file_the_gate_parsed_cannot_be_a_hash_failure(release):
    # the gate read it, so it is parseable and the twin must hold it: a failure
    # row would hide a lost file (the v2.0.0 build lost a kept ontology's
    # N3-only Turtle file, github/Llambi_Web_Semantica_FredText2, this way)
    rows = list(csv.DictReader((release / "MANIFEST.csv").open(encoding="utf-8", newline="")))
    files = {"a": "github/a/a.owl", "b": "github/b/b.ttl", "c": "github/c/c.owl"}
    for r in rows:
        r["path"], r["parsed"] = files[r["ontology_id"]], "ok"
    write_csv(release / "MANIFEST.csv", rows)
    (release / "corpus-hashed" / "github" / "b" / "b.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/b/b.ttl", "reason": "parse_error", "detail": "BadSyntax"}])
    code, out = run(release)
    assert code == 1, out
    assert "the gate parsed" in out and "github/b/b.ttl" in out


def test_side_files_of_the_twin_are_not_taken_for_hashed_files(release):
    touch(release / "corpus-hashed" / "format_map.csv", "file_hashed,file_plain\n")
    touch(release / "corpus-hashed" / "README.md", f"# corpus-hashed\n\n{BUILT}")
    code, out = run(release)
    assert code == 0, out


def test_an_ontology_kept_in_the_manifest_but_in_no_view_fails(release):
    rows = list(csv.DictReader((release / "MANIFEST.csv").open(encoding="utf-8", newline="")))
    rows.append({"ontology_id": "d", "dataset": "github", "drop_reason": ""})
    write_csv(release / "MANIFEST.csv", rows)
    touch(release / "corpus" / "github" / "d" / "d.owl")
    touch(release / "corpus-hashed" / "github" / "d" / "d.nt")
    code, out = run(release)
    assert code == 1, out
    assert "kept in MANIFEST.csv but appear in no view" in out


# ---- check 7: files left out of the twin under their licence

# the reasons of licence_exclusions.csv, as pipeline/publish_harvest.py words them
RECORDED = "the licence allows no adaptations, and hashing adapts the file"
STATED = "the file's own licence statement allows no adaptations, and hashing adapts the file"
EXCLUDED = [{"path": "github/c/c.owl", "licence": "CC-BY-ND-3.0", "reason": RECORDED}]
NC_ND = "http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0"
MAIN_FILES = {"a": "github/a/a.owl", "b": "github/b/b.ttl", "c": "github/c/c.owl"}


def write_provenance(release: Path, **by_id) -> None:
    """provenance.csv with license_spdx and license_in_file per ontology (MIT
    and none unless given)."""
    write_csv(release / "provenance.csv", [
        {"dataset": "github", "ontology_id": o, "license_spdx": "MIT", "license_in_file": "",
         **by_id.get(o, {})} for o in "abc"])


def licences(release: Path, **by_id) -> None:
    """MANIFEST.csv with each ontology's main file, and provenance.csv with
    license_spdx and license_in_file per ontology (MIT unless given)."""
    rows = list(csv.DictReader((release / "MANIFEST.csv").open(encoding="utf-8", newline="")))
    for r in rows:
        r.update({"path": MAIN_FILES[r["ontology_id"]], "parsed": "ok"})
    write_csv(release / "MANIFEST.csv", rows)
    write_provenance(release, **by_id)


ND = {"license_spdx": "CC-BY-ND-3.0"}


def test_a_file_left_out_of_the_twin_under_its_licence_is_accounted_for(release):
    licences(release, c=ND)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 0, out
    assert "1 file(s) left out under their licence" in out


def test_a_licence_exclusion_does_not_excuse_another_missing_file(release):
    licences(release, c=ND)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    (release / "corpus-hashed" / "github" / "b" / "b.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 1, out
    assert "github/b/b.ttl" in out


def test_a_licence_exclusion_the_twin_still_holds_fails(release):
    licences(release, c=ND)
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 1, out
    assert "licence_exclusions.csv" in out and "github/c/c.owl" in out


def test_a_licence_exclusion_of_a_file_the_corpus_lacks_fails(release):
    licences(release, c=ND)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv",
              [*EXCLUDED, {**EXCLUDED[0], "path": "github/zz/zz.owl"}])
    code, out = run(release)
    assert code == 1, out
    assert "github/zz/zz.owl" in out and "not in corpus/" in out


# ---- check 7: decision D5, a main file whose licence allows no adaptations

@pytest.mark.parametrize("lic", [{"license_spdx": "CC-BY-ND-3.0"},
                                 {"license_spdx": "CC-BY-4.0", "license_in_file": NC_ND}])
def test_a_main_file_whose_licence_allows_no_adaptations_must_be_left_out(release, lic):
    # D5: the recorded licence or the file's own licence statement decides
    licences(release, c=lic)
    code, out = run(release)
    assert code == 1, out
    assert "allows no adaptations" in out and "github/c/c.owl" in out


def test_a_main_file_left_out_under_its_licence_statement_passes(release):
    licences(release, c={"license_spdx": "CC-BY-4.0", "license_in_file": NC_ND})
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv",
              [{"path": "github/c/c.owl", "licence": NC_ND, "reason": STATED}])
    code, out = run(release)
    assert code == 0, out


def test_the_pattern_files_of_a_folder_left_out_under_its_licence_stay_hashed(release):
    # D5: the pattern files of such a folder are copies of ODPs and stay hashed
    licences(release, a={"license_spdx": "CC-BY-ND-3.0"})
    (release / "corpus-hashed" / "github" / "a" / "a.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv",
              [{"path": "github/a/a.owl", "licence": "CC-BY-ND-3.0", "reason": RECORDED}])
    code, out = run(release)
    assert code == 0, out


# Decision D5 the other way round: every row of licence_exclusions.csv names a
# file D5 leaves out, with the reason and the licence publish_harvest.py's
# licence_exclusions gives it (and hash_corpus.py copies, without the white
# space around): the recorded licence (license_spdx) when it allows no
# adaptations, else the file's own statement (license_in_file).

@pytest.mark.parametrize("row", [
    {"path": "github/b/b.ttl", "licence": "MIT", "reason": RECORDED},           # an MIT file
    {"path": "github/c/patterns/p.owl", "licence": "CC-BY-ND-3.0",              # D5 hashes the
     "reason": RECORDED},                                                       # pattern files
])
def test_a_licence_exclusion_of_a_file_d5_does_not_leave_out_fails(release, row):
    # review-code-r2 D5x: the file is then missing from the twin without notice
    licences(release, c=ND)
    touch(release / "corpus" / row["path"])         # c's pattern file is new here
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    (release / "corpus-hashed" / PurePosixPath(row["path"]).with_suffix(".nt")).unlink(
        missing_ok=True)
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", [*EXCLUDED, row])
    code, out = run(release)
    assert code == 1, out
    assert "licence_exclusions.csv" in out and row["path"] in out and "D5" in out
    assert "github/c/c.owl" not in out


@pytest.mark.parametrize("lic, row", [
    (ND, {"reason": "because"}),                                    # review-code-r2 D5y
    (ND, {"reason": STATED}),                                       # not the recorded licence's
    ({**ND, "license_in_file": "CC-BY-ND-3.0"}, {"reason": STATED}),  # both: the recorded one
    ({"license_spdx": "CC-BY-4.0", "license_in_file": NC_ND},       # the own statement's
     {"licence": NC_ND, "reason": RECORDED}),
])
def test_a_licence_exclusion_with_another_reason_than_d5s_fails(release, lic, row):
    licences(release, c=lic)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", [{**EXCLUDED[0], **row}])
    code, out = run(release)
    assert code == 1, out
    assert "licence_exclusions.csv" in out and "github/c/c.owl" in out and "reason" in out


@pytest.mark.parametrize("lic, row", [
    (ND, {"licence": "MIT"}),                                       # review-code-r2 D5z
    (ND, {"licence": ""}),
    (ND, {"licence": "cc-by-nd-3.0"}),             # another letter case (review-code-r3 V21)
    ({"license_spdx": "CC-BY-4.0", "license_in_file": NC_ND},       # the statement, not
     {"licence": "CC-BY-4.0", "reason": STATED}),                   # the recorded licence
    ({**ND, "license_in_file": NC_ND}, {"licence": NC_ND}),           # both: the recorded one
])
def test_a_licence_exclusion_with_another_licence_than_d5s_fails(release, lic, row):
    licences(release, c=lic)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", [{**EXCLUDED[0], **row}])
    code, out = run(release)
    assert code == 1, out
    assert "licence_exclusions.csv" in out and "github/c/c.owl" in out and "licence" in out


@pytest.mark.parametrize("lic, row", [
    ({**ND, "license_in_file": "CC-BY-ND-3.0"}, {}),     # both allow none: the recorded licence
    ({**ND, "license_in_file": NC_ND}, {}),
    ({"license_spdx": "CC-BY-4.0", "license_in_file": NC_ND}, {"licence": NC_ND, "reason": STATED}),
    ({"license_spdx": "NONE", "license_in_file": f"  {NC_ND} "},   # hash_corpus.py strips it
     {"licence": NC_ND, "reason": STATED}),
    ({"license_spdx": " CC-BY-ND-3.0"}, {}),
])
def test_a_licence_exclusion_as_d5_gives_it_passes(release, lic, row):
    licences(release, c=lic)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", [{**EXCLUDED[0], **row}])
    code, out = run(release)
    assert code == 0, out


def test_without_provenance_the_licence_exclusions_are_not_checked_against_d5(release):
    # a copy without provenance.csv cannot tell which files D5 leaves out
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv",
              [{**EXCLUDED[0], "licence": "MIT", "reason": "because"}])
    code, out = run(release)
    assert code == 0, out
    warned = [ln for ln in out.splitlines()
              if ln.startswith("[WARN]") and "licence_exclusions.csv" in ln]
    assert warned and "D5" in warned[0] and "provenance.csv" in warned[0], out


def validator_module():
    """release-iri/validate_release.py, imported (its main() does not run)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_release_copy", VALIDATOR)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


def test_the_validators_d5_reasons_are_publish_harvests():
    # the validator needs only the standard library, so it holds copies
    import publish_harvest
    copy = validator_module()
    assert copy.NO_ADAPTATIONS == publish_harvest.NO_ADAPTATIONS == RECORDED
    assert copy.NO_ADAPTATIONS_IN_FILE == publish_harvest.NO_ADAPTATIONS_IN_FILE == STATED


def test_the_validators_licence_rule_decides_like_publish_harvest():
    # the validator needs only the standard library, so it holds a copy of
    # publish_harvest.RX_NO_ADAPTATIONS; on every licence of the release, the
    # copy must decide as publish_harvest.no_adaptations does
    import importlib.util

    import publish_harvest
    prov = VALIDATOR.parent / "provenance.csv"
    if not prov.is_file():
        pytest.skip("release not checked out")
    spec = importlib.util.spec_from_file_location("validate_release_copy", VALIDATOR)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    with prov.open(encoding="utf-8", newline="") as fh:
        values = {r[c] for r in csv.DictReader(fh) for c in ("license_spdx", "license_in_file")}
    decided = {v: copy.no_adaptations(v) for v in values}
    assert decided == {v: publish_harvest.no_adaptations(v) for v in values}
    assert decided["CC-BY-ND-3.0"] and decided[NC_ND] and not decided["CC-BY-4.0"]


# ---- check 8: provenance.csv and evidence/ against MANIFEST.csv and the views

def provenance(ids):
    return [{"dataset": "github", "ontology_id": o, "source_kind": "github",
             "license_spdx": "MIT"} for o in ids]


def test_a_provenance_row_for_every_manifest_row_passes(release):
    write_csv(release / "provenance.csv", provenance("abc"))
    code, out = run(release)
    assert code == 0, out
    assert "provenance.csv: 3 rows" in out


@pytest.mark.parametrize("ids, named", [("ab", "github/c"), ("abcx", "github/x"),
                                        ("abcc", "github/c")])
def test_provenance_ids_that_differ_from_the_manifest_fail(release, ids, named):
    write_csv(release / "provenance.csv", provenance(ids))
    code, out = run(release)
    assert code == 1, out
    assert "provenance.csv" in out and named in out


def evidence(release: Path) -> Path:
    ev = release / "evidence"
    write_csv(ev / "ontology_flags.csv", [
        {"dataset": "github", "ontology_id": o, "verdict": "KEPT", "status": "parsed"}
        for o in "ab"])
    write_csv(ev / "pairs_evidence.csv", [
        {"dataset": "github", "ontology_id": o, "pattern": "p", "evidence": "iri"} for o in "ab"])
    write_csv(ev / "imports.csv", [
        {"dataset": "github", "ontology_id": "c", "verdict": "G4_substantive",
         "imported_iri": "http://ex.org/p"}])
    return ev


def test_evidence_about_released_rows_and_pairs_passes(release):
    evidence(release)
    code, out = run(release)
    assert code == 0, out
    assert "evidence/" in out


def test_evidence_about_an_ontology_the_release_does_not_have_fails(release):
    ev = evidence(release)
    write_csv(ev / "imports.csv", [{"dataset": "github", "ontology_id": "x",
                                    "verdict": "KEPT", "imported_iri": "http://ex.org/p"}])
    code, out = run(release)
    assert code == 1, out
    assert "evidence/imports.csv" in out and "github/x" in out


def test_evidence_for_a_pair_no_view_releases_fails(release):
    ev = evidence(release)
    write_csv(ev / "pairs_evidence.csv", [{"dataset": "github", "ontology_id": "a",
                                           "pattern": "q", "evidence": "iri"}])
    code, out = run(release)
    assert code == 1, out
    assert "evidence/pairs_evidence.csv" in out and "github/a" in out


def test_evidence_that_gives_a_row_another_verdict_fails(release):
    ev = evidence(release)
    write_csv(ev / "ontology_flags.csv", [{"dataset": "github", "ontology_id": "a",
                                           "verdict": "G5_has_gt", "status": "parsed"}])
    code, out = run(release)
    assert code == 1, out
    assert "evidence/ontology_flags.csv" in out and "verdict" in out


# ---- check 7, the converse: a file the gate could not parse is not in the twin

def gate_rows(release: Path, **by_id) -> None:
    """Rewrite MANIFEST.csv with these columns set per ontology id."""
    rows = list(csv.DictReader((release / "MANIFEST.csv").open(encoding="utf-8", newline="")))
    for r in rows:
        r.update({"path": "", "parsed": "ok", "n_pattern_errors": "0", "pattern_errors": ""})
        r.update(by_id.get(r["ontology_id"], {}))
    write_csv(release / "MANIFEST.csv", rows)


G1_C = {"drop_reason": "G1_parse:SAXParseException", "parsed": "SAXParseException",
        "path": "github/c/c.owl"}


def test_a_file_the_gate_could_not_parse_but_the_twin_holds_fails(release):
    # the v2.0.0 server twin hashed github/nakamura196_portal_pro_NHK, which the
    # gate (libexpat before 2.11) could not parse
    gate_rows(release, c=G1_C)
    code, out = run(release)
    assert code == 1, out
    assert "could not parse" in out and "github/c/c.owl" in out


def test_a_file_the_gate_could_not_parse_is_accounted_for_by_hash_failures(release):
    gate_rows(release, c=G1_C)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/c/c.owl", "reason": "parse_error", "detail": "SAXParseException"}])
    code, out = run(release)
    assert code == 0, out


FAILED_C = [{"file": "github/c/c.owl", "reason": "parse_error", "detail": "SAXParseException"}]


def test_a_file_listed_as_a_failure_must_not_be_in_the_twin(release):
    # a twin must not both hash a file and list it as a failure
    write_csv(release / "corpus-hashed" / "hash_failures.csv", FAILED_C)
    code, out = run(release)
    assert code == 1, out
    assert "hash_failures.csv" in out and "github/c/c.owl" in out


def test_a_file_the_gate_could_not_parse_listed_and_still_hashed_fails(release):
    # the proof of 14 Dec 2026: NHK's row added to the server twin's
    # hash_failures.csv while its .nt stayed in the twin passed the validator
    gate_rows(release, c=G1_C)
    write_csv(release / "corpus-hashed" / "hash_failures.csv", FAILED_C)
    code, out = run(release)
    assert code == 1, out
    assert "hashed too" in out and "github/c/c.owl" in out


def test_a_file_the_gate_could_not_parse_may_be_left_out_under_its_licence(release):
    gate_rows(release, c=G1_C)
    write_provenance(release, c=ND)
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 0, out


@pytest.mark.parametrize("parsed, path", [("NoOntologyFile", "github/c"),
                                          ("SizeLimitExceeded", "github/c/c.owl")])
def test_a_g1_row_that_names_no_parse_failure_is_not_checked(release, parsed, path):
    gate_rows(release, c={"drop_reason": f"G1_parse:{parsed}", "parsed": parsed, "path": path})
    code, out = run(release)
    assert code == 0, out


def test_a_pattern_file_the_gate_could_not_parse_but_the_twin_holds_fails(release):
    gate_rows(release, a={"path": "github/a/a.owl", "n_pattern_errors": "1",
                          "pattern_errors": "p.owl: SAXParseException: p.owl:1:0: syntax error"})
    code, out = run(release)
    assert code == 1, out
    assert "could not parse" in out and "github/a/patterns/p.owl" in out

    (release / "corpus-hashed" / "github" / "a" / "patterns" / "p.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/a/patterns/p.owl", "reason": "parse_error", "detail": "x"}])
    code, out = run(release)
    assert code == 0, out


def test_a_pattern_file_the_gate_parsed_cannot_be_a_hash_failure(release):
    # a's folder passed G1 and its pattern_errors names no file, so the gate
    # parsed patterns/p.owl: listing it as a failure hides a lost file
    gate_rows(release)
    (release / "corpus-hashed" / "github" / "a" / "patterns" / "p.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/a/patterns/p.owl", "reason": "parse_error", "detail": "x"}])
    code, out = run(release)
    assert code == 1, out
    assert "the gate parsed" in out and "github/a/patterns/p.owl" in out


def test_a_pattern_file_of_a_folder_g1_removes_may_be_a_hash_failure(release):
    # the gate reads no pattern file of a folder it removes at G1
    gate_rows(release, c=G1_C)
    touch(release / "corpus" / "github" / "c" / "patterns" / "r.owl")
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/c/c.owl", "reason": "parse_error", "detail": "x"},
               {"file": "github/c/patterns/r.owl", "reason": "parse_error", "detail": "x"}])
    code, out = run(release)
    assert code == 0, out


def test_a_cut_pattern_errors_column_names_too_few_files_to_judge_the_rest(release):
    # pattern_errors is cut at 1000 characters: with fewer names than
    # n_pattern_errors, which pattern files the gate parsed is not known
    gate_rows(release, a={"n_pattern_errors": "2", "pattern_errors": "q.owl: ParserError: x"})
    (release / "corpus-hashed" / "github" / "a" / "patterns" / "p.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/a/patterns/p.owl", "reason": "parse_error", "detail": "x"}])
    code, out = run(release)
    assert code == 0, out


# ---- check 7: dropped_statements.csv, the statements the twin leaves out

DROPPED = [{"file": "github/a/a.owl", "reason": "cpann", "statements": "3"},
           {"file": "github/b/b.ttl", "reason": "not_rdf", "statements": "2"}]


def test_statements_left_out_of_hashed_files_are_accounted_for(release):
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", DROPPED)
    code, out = run(release)
    assert code == 0, out
    assert "5 statement(s)" in out and "dropped_statements.csv" in out


@pytest.mark.parametrize("row, named", [
    ({"file": "github/zz/zz.owl", "reason": "cpann", "statements": "1"}, "github/zz/zz.owl"),
    ({"file": "github/a/a.owl", "reason": "other", "statements": "1"}, "other"),
    ({"file": "github/a/a.owl", "reason": "cpann", "statements": "0"}, "github/a/a.owl"),
    ({"file": "github/a/a.owl", "reason": "cpann", "statements": "3"}, "github/a/a.owl"),
])
def test_a_dropped_statements_row_the_twin_cannot_have_fails(release, row, named):
    # a file with no .nt, a reason the twin does not give, no statement, or a
    # second row for one (file, reason)
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", DROPPED + [row])
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.csv" in out and named in out


def test_a_dropped_statements_row_with_backslashes_fails(release):
    # the CONTRACT: plain paths relative to the corpus, with forward slashes
    write_csv(release / "corpus-hashed" / "dropped_statements.csv",
              [{**DROPPED[0], "file": "github\\a\\a.owl"}, DROPPED[1]])
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.csv" in out and "backslash" in out


def test_a_dropped_statements_file_with_crlf_line_ends_fails(release):
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", DROPPED, eol="\r\n")
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.csv" in out and "CRLF" in out


@pytest.mark.parametrize("rows", [
    [DROPPED[1], DROPPED[0]],
    [{"file": "github/a/a.owl", "reason": "not_rdf", "statements": "1"}, DROPPED[0]],
])
def test_dropped_statements_rows_out_of_the_twins_order_fail(release, rows):
    # one row per (file, reason), in the twin's order, then by reason
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", rows)
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.csv" in out and "the twin's order" in out


@pytest.mark.parametrize("folder", ["Z", "a-b"])
def test_the_twins_order_compares_path_components_as_strings(release, folder):
    # POSIX's order on every OS: "Z" before "a" (Windows sorts a first), and
    # github/a/ before github/a-b/ (as whole strings, "-" sorts before "/")
    touch(release / "corpus" / "github" / folder / f"{folder}.owl")
    touch(release / "corpus-hashed" / "github" / folder / f"{folder}.nt")
    other = {"file": f"github/{folder}/{folder}.owl", "reason": "cpann", "statements": "1"}
    rows = [other, DROPPED[0]] if folder == "Z" else [DROPPED[0], other]
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", rows)
    code, out = run(release)
    assert code == 0, out

    write_csv(release / "corpus-hashed" / "dropped_statements.csv", rows[::-1])
    code, out = run(release)
    assert code == 1, out
    assert "the twin's order" in out


def test_a_file_with_dropped_statements_must_be_in_the_twin(release):
    (release / "corpus-hashed" / "github" / "a" / "a.nt").unlink()
    write_csv(release / "corpus-hashed" / "hash_failures.csv",
              [{"file": "github/a/a.owl", "reason": "parse_error", "detail": "x"}])
    write_csv(release / "corpus-hashed" / "dropped_statements.csv", DROPPED)
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.csv" in out and "github/a/a.owl" in out


# A finished twin: hash_corpus.py writes format_map.csv and README.md at the end
# of every run, and a run killed or still going leaves its walk's journal and
# the *.part files it writes before moving them into place.

@pytest.mark.parametrize("name", ["format_map.csv", "README.md"])
def test_the_twin_must_hold_the_side_files_every_run_writes(release, name):
    (release / "corpus-hashed" / name).unlink()
    code, out = run(release)
    assert code == 1, out
    assert f"corpus-hashed/{name}" in out


def test_a_twin_that_holds_its_walks_journal_is_unfinished(release):
    touch(release / "corpus-hashed" / "dropped_statements.journal",
          "file,reason,statements\n")
    code, out = run(release)
    assert code == 1, out
    assert "dropped_statements.journal" in out


@pytest.mark.parametrize("name", ["github/a/a.nt.part", "hash_failures.csv.part"])
def test_a_twin_that_holds_part_files_is_unfinished(release, name):
    touch(release / "corpus-hashed" / name)
    code, out = run(release)
    assert code == 1, out
    assert name in out and ".part" in out
    # one problem, one message: a hashed file's .part has no source either
    assert "no source in corpus/" not in out


# The twin's README.md records the versions it was built with: hash_corpus.py
# writes that sentence from v2.0.0 on, the code that also leaves out the
# statements of decisions D2 (an IRI of CPANN) and D4 (not RDF). A twin hashed
# before keeps them (review-gate-ci's wrong twin s4), and its README records
# rdflib's version only.

@pytest.mark.parametrize("text", [
    "# corpus-hashed\n\nThis tree was built with rdflib 7.6.0.\n",     # a twin up to v1.4.0
    "# corpus-hashed\n",
])
def test_a_twin_whose_readme_records_no_build_environment_fails(release, text):
    (release / "corpus-hashed" / "README.md").write_text(text, encoding="utf-8")
    code, out = run(release)
    assert code == 1, out
    assert "corpus-hashed/README.md" in out and "D2" in out and "D4" in out


@pytest.mark.parametrize("html5rdf", ["", "1.2.1"])
def test_the_readme_hash_corpus_writes_records_the_build_environment(release, html5rdf):
    # merge_hashed (publish-release.yml) writes the merged twin's README with
    # hash_corpus.readme too, so the quarterly run of the validator passes
    import hash_corpus
    env = {"python": "3.11.18", "rdflib": "7.6.0", "pyparsing": "3.0.9", "libexpat": "2.9.0",
           "html5rdf": html5rdf}
    text = hash_corpus.readme("corpus-hashed", "corpus", n_hashed=5, n_files=5, n_statements=5,
                              n_failed=0, excluded=[], dropped={}, n_odp=0, largest=1, env=env)
    (release / "corpus-hashed" / "README.md").write_text(text, encoding="utf-8", newline="\n")
    code, out = run(release)
    assert code == 0, out


def test_the_validators_build_sentence_is_publish_harvests():
    # a copy of publish_harvest.RX_BUILT, which readme_environment and
    # merge_hashed read the same sentence with
    import publish_harvest
    copy = validator_module()
    assert copy.RX_BUILT.pattern == publish_harvest.RX_BUILT.pattern
    assert copy.RX_BUILT.flags == publish_harvest.RX_BUILT.flags
