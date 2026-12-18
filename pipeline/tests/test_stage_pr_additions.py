"""stage_pr_additions.py: Paper & Repository ontologies added to a release from a
reviewed list of downloads.

The quarterly harvest finds GitHub files by code search; a Paper & Repository
ontology is found by reading papers. To add such ontologies to a published
release (v2.1.0 adds those of the WOP 2025 and 2026 proceedings), each one is
listed with a commit-pinned download URL, the sha256 of the reviewed file, and
the pattern files its paper names. The stage writes them in the layout
build_manifest.py and merge_harvest.py read, and refuses anything that is not
exactly what was reviewed.
"""
import csv
import hashlib
from pathlib import Path

import pytest

import build_provenance as bp
import stage_pr_additions as st

COLUMNS = ["dataset", "ontology_id", "url", "sha256", "patterns", "pattern_sha256", "paper"]
ONTO = (b"@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        b"<http://ex.org/ti-dul> a owl:Ontology .\n")
PAT = (b'<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
       b' xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
       b'<owl:Ontology rdf:about="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"/>\n</rdf:RDF>\n')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / "ti-dul.ttl").write_bytes(ONTO)
    (d / "DUL.owl").write_bytes(PAT)
    (d / "notes.txt").write_bytes(ONTO)
    return d


def row(src: Path, **kw) -> dict:
    r = {"dataset": "noOBO", "ontology_id": "TIpatternDUL", "url": (src / "ti-dul.ttl").as_uri(),
         "sha256": sha(ONTO), "patterns": f"DUL={(src / 'DUL.owl').as_uri()}",
         "pattern_sha256": sha(PAT), "paper": "WOP 2025, CEUR Vol-4093, paper 8"}
    r.update(kw)
    return r


def stage(tmp_path: Path, rows, *extra) -> int:
    listed = tmp_path / "list.csv"
    with listed.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return st.main(["--list", str(listed), "--root", str(tmp_path / "root"), *extra])


def test_a_listed_ontology_and_its_patterns_are_staged_in_the_gate_layout(tmp_path, src):
    assert stage(tmp_path, [row(src)]) == 0

    d = tmp_path / "root" / "noOBO" / "TIpatternDUL"
    assert (d / "TIpatternDUL.ttl").read_bytes() == ONTO
    assert (d / "patterns" / "DUL.owl").read_bytes() == PAT
    assert sorted(p.name for p in d.rglob("*") if p.is_file()) == ["DUL.owl", "TIpatternDUL.ttl"]


def test_an_ontology_whose_paper_names_no_listed_pattern_gets_an_empty_patterns_folder(tmp_path, src):
    assert stage(tmp_path, [row(src, patterns="", pattern_sha256="")]) == 0

    d = tmp_path / "root" / "noOBO" / "TIpatternDUL"
    assert (d / "patterns").is_dir() and not any((d / "patterns").iterdir())


def test_bytes_that_differ_from_the_reviewed_file_stop_the_stage_and_leave_nothing(tmp_path, src):
    assert stage(tmp_path, [row(src, sha256="0" * 64)]) == 1

    assert not (tmp_path / "root" / "noOBO" / "TIpatternDUL").exists()


def test_a_pattern_that_differs_from_the_reviewed_file_stops_the_stage_and_leaves_nothing(tmp_path, src):
    assert stage(tmp_path, [row(src, pattern_sha256="0" * 64)]) == 1

    assert not (tmp_path / "root" / "noOBO" / "TIpatternDUL").exists()


@pytest.mark.parametrize("field", ["sha256", "pattern_sha256"])
def test_every_file_needs_the_hash_of_the_reviewed_file(tmp_path, src, field):
    assert stage(tmp_path, [row(src, **{field: ""})]) == 1


def test_one_failed_row_stages_nothing_at_all(tmp_path, src):
    # a version adds the whole list or nothing: a half-staged list would be
    # gated, merged and published without the ontology that failed
    good = row(src, ontology_id="TIpattern")
    assert stage(tmp_path, [good, row(src, sha256="0" * 64)]) == 1

    assert not (tmp_path / "root" / "noOBO" / "TIpattern").exists()


def test_ids_that_differ_only_in_letter_case_are_refused(tmp_path, src):
    # one folder on Windows and macOS
    assert stage(tmp_path, [row(src, ontology_id="PEO"), row(src, ontology_id="peo")]) == 1


@pytest.mark.parametrize("oid", ["../x", "a/b", "a\\b", "", ".", "x y"])
def test_an_id_that_is_not_a_plain_folder_name_is_refused(tmp_path, src, oid):
    assert stage(tmp_path, [row(src, ontology_id=oid)]) == 1


def test_github_rows_are_left_to_the_harvest(tmp_path, src):
    assert stage(tmp_path, [row(src, dataset="github")]) == 1


def test_a_file_that_is_not_an_rdf_file_by_its_name_is_refused(tmp_path, src):
    assert stage(tmp_path, [row(src, url=(src / "notes.txt").as_uri(), sha256=sha(ONTO))]) == 1


def test_a_folder_already_staged_is_not_overwritten(tmp_path, src):
    (tmp_path / "root" / "noOBO" / "TIpatternDUL").mkdir(parents=True)

    assert stage(tmp_path, [row(src)]) == 1


def test_the_snapshot_dates_each_download_for_build_provenance(tmp_path, src):
    snap = tmp_path / "pr-snapshot.zip"
    assert stage(tmp_path, [row(src)], "--snapshot", str(snap)) == 0

    idx = bp.snapshot_index(snap, {"TIpatternDUL": len(ONTO)})
    assert set(idx["TIpatternDUL"]["shas"]) == {sha(ONTO)}      # pattern files are not members
    assert idx["TIpatternDUL"]["date"] >= "2026-01-01"
