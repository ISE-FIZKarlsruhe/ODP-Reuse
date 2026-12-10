"""release-iri/validate_release.py, run as it ships: copied into a small release
root and executed there.

Check 6: the kept set of MANIFEST.csv must match the views in both directions.
Check 7: corpus-hashed/ must hold exactly the corpus's files -- every RDF file
of corpus/ hashed to its .nt, listed in hash_failures.csv, or left out under its
licence and listed in licence_exclusions.csv, and nothing else (an ontology
removed from the release, e.g. an excluded owner's, must not stay in the twin).
Check 8: provenance.csv has one row per MANIFEST.csv row, and evidence/ describes
only released rows and pairs, with their released verdicts.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

VALIDATOR = Path(__file__).resolve().parents[2] / "release-iri" / "validate_release.py"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
    touch(release / "corpus-hashed" / "README.md", "# corpus-hashed\n")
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

EXCLUDED = [{"path": "github/c/c.owl", "licence": "CC-BY-ND-3.0",
             "reason": "no derivatives: hashing would modify the file"}]


def test_a_file_left_out_of_the_twin_under_its_licence_is_accounted_for(release):
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 0, out
    assert "1 file(s) left out under their licence" in out


def test_a_licence_exclusion_does_not_excuse_another_missing_file(release):
    (release / "corpus-hashed" / "github" / "c" / "c.nt").unlink()
    (release / "corpus-hashed" / "github" / "b" / "b.nt").unlink()
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 1, out
    assert "github/b/b.ttl" in out


def test_a_licence_exclusion_the_twin_still_holds_fails(release):
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv", EXCLUDED)
    code, out = run(release)
    assert code == 1, out
    assert "licence_exclusions.csv" in out and "github/c/c.owl" in out


def test_a_licence_exclusion_of_a_file_the_corpus_lacks_fails(release):
    write_csv(release / "corpus-hashed" / "licence_exclusions.csv",
              [{**EXCLUDED[0], "path": "github/zz/zz.owl"}])
    code, out = run(release)
    assert code == 1, out
    assert "github/zz/zz.owl" in out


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
