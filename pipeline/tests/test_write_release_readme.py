"""write_release_readme regenerates the release README from the release's tables.

The merge job runs it in CI, where the hashed corpus (a Zenodo-only file tree)
is absent. Without it the README's paragraph about `corpus-hashed/` would claim
0 files, so --keep-hashed-note keeps the paragraph already there.
"""
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

import write_release_readme as wrr

RELEASE = Path(__file__).resolve().parents[2] / "release-iri"
TABLES = ["MANIFEST.csv", "README.md", "dataset_statistics.csv", "gate_summary.csv",
          "validate_release.py", "zenodo.json"]
# the records of the versions that built the release (parser_note): evidence/'s
# summary and rebuild_release.py's, once one is installed
RECORDS = ["evidence/summary.json", "v*-summary.json", "changes/v*-summary.json"]


def norm(p: Path) -> str:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.mark.skipif(not (RELEASE / "MANIFEST.csv").is_file(), reason="release not checked out")
def test_regenerating_without_the_hashed_corpus_keeps_the_readme(tmp_path):
    for f in TABLES:
        shutil.copy(RELEASE / f, tmp_path / f)
    for pattern in RECORDS:
        for p in RELEASE.glob(pattern):
            (tmp_path / p.relative_to(RELEASE)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, tmp_path / p.relative_to(RELEASE))

    wrr.main(["--release", str(tmp_path), "--keep-hashed-note"])

    for f in ("README.md", "zenodo.json", "validate_release.py"):
        assert norm(tmp_path / f) == norm(RELEASE / f), f


def test_every_file_it_writes_ends_its_lines_with_lf_on_every_os(tmp_path):
    wrr.main(["--release", str(tmp_path)])

    for f in ("README.md", "zenodo.json", "validate_release.py"):
        assert b"\r\n" not in (tmp_path / f).read_bytes(), f


# ---- the README's text

def twin(release: Path, files: list[str], dropped: list[list[str]] | None = None) -> None:
    """corpus-hashed/ with these (empty) hashed files and, when given, this
    dropped_statements.csv (file, reason, statements)."""
    for f in files:
        p = release / "corpus-hashed" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")
    if dropped is not None:
        with (release / "corpus-hashed" / "dropped_statements.csv").open(
                "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["file", "reason", "statements"])
            w.writerows(dropped)


def paragraph(release: Path, start: str) -> str:
    """The README paragraph that starts with ``start``, its lines joined."""
    text = (release / "README.md").read_text(encoding="utf-8")
    found = [p for p in text.split("\n\n") if p.startswith(start)]
    assert len(found) == 1, f"{len(found)} paragraph(s) start with {start!r}"
    return " ".join(found[0].split())


def test_the_twin_paragraph_says_what_is_hashed_kept_and_left_out(tmp_path):
    twin(tmp_path, ["github/a/a.nt", "github/a/patterns/p.nt", "github/b/b.nt"],
         [["github/a/a.owl", "cpann", "3"], ["github/a/patterns/p.owl", "cpann", "4"],
          ["github/b/b.ttl", "not_rdf", "2"]])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert note.startswith(wrr.HASHED_NOTE_START)
    assert note.endswith("`MANIFEST.csv`.")    # one line: --keep-hashed-note keeps a line
    for s in ("3 files", "every identifier", "the datatype of a literal",
              "Literal text is not hashed", "CPANN", "7 statements in 2 files",
              "RDF does not allow", "2 statements in 1 file",
              "`corpus-hashed/dropped_statements.csv`"):
        assert s in note, s
    assert "same content" not in note          # statements are left out


def test_the_twin_paragraph_says_rdflib_normalises_typed_literals(tmp_path):
    # rdflib writes a literal of a datatype it knows in its normalised form
    # ("1"^^xsd:boolean as "true"), so literal text is not kept as it is
    twin(tmp_path, ["github/a/a.nt"])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "Literal text is not hashed" in note
    assert "normalised form" in note
    assert "kept as it is" not in note


COMMENT = "<http://www.w3.org/2000/01/rdf-schema#comment>"


def test_the_twin_paragraph_counts_the_files_whose_literal_text_names_odp(tmp_path):
    # no identifier of the twin names an ODP namespace, but literal text can;
    # the count is read from the .nt files (hash_corpus.scan_nt), in any case
    twin(tmp_path, ["github/a/a.nt", "github/b/b.nt", "github/a/patterns/p.nt"])
    hashed = tmp_path / "corpus-hashed" / "github"
    (hashed / "a" / "a.nt").write_text(
        f'<http://www.mydata.org/x> {COMMENT} "see OntologyDesignPatterns.org" .\n',
        encoding="utf-8", newline="\n")
    (hashed / "b" / "b.nt").write_text(
        f'<http://www.mydata.org/y> {COMMENT} "a label" .\n', encoding="utf-8", newline="\n")
    (hashed / "a" / "patterns" / "p.nt").write_text(
        f'_:b1 {COMMENT} "http://www.ontologydesignpatterns.org/cp/owl/x.owl" .\n',
        encoding="utf-8", newline="\n")
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "literal text in 2 files still mentions ontologydesignpatterns.org" in note


def long_path(p: Path) -> str:
    """``p`` as open() needs it when it may be over 260 characters: on Windows
    through the extended-length prefix."""
    s = os.path.abspath(p)
    return "\\\\?\\" + s if sys.platform == "win32" else s


def test_the_twin_paragraph_counts_files_whose_path_is_over_260_characters(tmp_path):
    # v1.3.0's and v1.4.0's harvests added ontology ids of ~90 characters, so a
    # corpus-hashed/ path can pass 260 characters; a plain walk on Windows
    # skips a directory whose path does, and the files in it, without a word
    twin(tmp_path, ["github/a/a.nt"])
    ident = "x" * 120
    deep = tmp_path / "corpus-hashed" / "github" / ident / ident / f"{ident}.nt"
    assert len(os.path.abspath(deep.parent)) > 260
    os.makedirs(long_path(deep.parent))
    with open(long_path(deep), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f'<http://www.mydata.org/x> {COMMENT} "see ontologydesignpatterns.org" .\n')
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "2 files with every" in note
    assert "literal text in 1 file still mentions ontologydesignpatterns.org" in note


def test_the_twin_paragraph_says_when_no_literal_text_names_odp(tmp_path):
    twin(tmp_path, ["github/a/a.nt"])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "no literal text mentions ontologydesignpatterns.org" in note
    assert "still may" not in note


RECORDED = "the licence allows no adaptations, and hashing adapts the file"
STATED = "the file's own licence statement allows no adaptations, and hashing adapts the file"
NC_ND = "http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0"


def exclusions(release: Path, rows: list[list[str]]) -> None:
    """corpus-hashed/licence_exclusions.csv with these rows (path, licence, reason)."""
    with (release / "corpus-hashed" / "licence_exclusions.csv").open(
            "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["path", "licence", "reason"])
        w.writerows(rows)


def test_the_twin_paragraph_counts_the_files_left_out_per_reason(tmp_path):
    # decision D5: a file is left out of the twin when its recorded licence or
    # its own licence statement allows no adaptations; licence_exclusions.csv
    # gives the licence and the reason of each, and the paragraph says them in
    # the words of the twin's own README (hash_corpus.licence_name)
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, [["github/f/f.owl", NC_ND, STATED],
                          ["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED],
                          ["github/y/y.ttl", "CC-BY-ND-3.0", RECORDED]])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert (" 3 files of `corpus/` are not in it (`corpus-hashed/licence_exclusions.csv`): 2 "
            "under CC BY-ND 3.0 by their recorded licence and 1 whose own licence statement is "
            "CC BY-NC-ND 3.0; hashing adapts a file, and these licences allow no adaptations. "
            ) in note, note
    for raw in (RECORDED, STATED, NC_ND, "`CC-BY-ND-3.0`"):     # no raw reason or licence value
        assert raw not in note, raw


def test_the_twin_paragraph_on_v2_0_0s_files_left_out(tmp_path):
    # the 15 rows of v2.0.0's licence_exclusions.csv: 13 by the recorded
    # CC BY-ND 3.0, 2 fair-workflows files by their own CC BY-NC-ND 3.0 statement
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, [[f"github/f{i}/f{i}.owl", NC_ND, STATED] for i in (1, 2)]
               + [[f"github/o{i}/o{i}.ttl", "CC-BY-ND-3.0", RECORDED] for i in range(13)])
    wrr.main(["--release", str(tmp_path)])

    assert (" 15 files of `corpus/` are not in it (`corpus-hashed/licence_exclusions.csv`): 13 "
            "under CC BY-ND 3.0 by their recorded licence and 2 whose own licence statement is "
            "CC BY-NC-ND 3.0; hashing adapts a file, and these licences allow no adaptations. "
            ) in wrr.existing_hashed_note(tmp_path / "README.md")


def test_the_twin_paragraph_on_one_file_left_out(tmp_path):
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, [["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED]])
    wrr.main(["--release", str(tmp_path)])

    assert (" 1 file of `corpus/` is not in it (`corpus-hashed/licence_exclusions.csv`): 1 under "
            "CC BY-ND 3.0 by its recorded licence; hashing adapts a file, and this licence allows "
            "no adaptations. ") in wrr.existing_hashed_note(tmp_path / "README.md")


@pytest.mark.parametrize("rows", [
    [["github/f/f.owl", NC_ND, STATED], ["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED],
     ["github/y/y.ttl", "CC-BY-ND-3.0", RECORDED]],
    [["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED], ["github/z/z.ttl", "CC-BY-NC-ND-4.0", RECORDED]],
    [["github/f/f.owl", NC_ND, STATED], ["github/g/g.owl", "MIT", "another reason"]],
    [["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED], ["github/z/z.ttl", "CC-BY-NC-ND-4.0", RECORDED],
     ["github/f/f.owl", NC_ND, STATED]],                    # three clauses: "a, b and c"
])
def test_the_twin_paragraph_names_the_files_left_out_as_the_twins_readme_does(tmp_path, rows):
    # the same groups, numbers and licence names as the twin's own README.md
    # (hash_corpus.licence_left_out), in the same order
    import hash_corpus
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, rows)
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    listed = note.split("(`corpus-hashed/licence_exclusions.csv`): ", 1)[1].split(
        "; hashing adapts a file", 1)[0]
    own = " ".join(hash_corpus.licence_left_out(
        [dict(zip(["path", "licence", "reason"], r)) for r in rows], "corpus").split())
    assert f"hashing adapts a file: {listed}. " in own, (listed, own)


def test_three_clauses_are_listed_with_commas_and_one_and(tmp_path):
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, [["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED],
                          ["github/z/z.ttl", "CC-BY-NC-ND-4.0", RECORDED],
                          ["github/f/f.owl", NC_ND, STATED]])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    listed = note.split("(`corpus-hashed/licence_exclusions.csv`): ", 1)[1].split(
        "; hashing adapts a file", 1)[0]
    assert listed.count(", ") == 1 and listed.count(" and ") == 1, listed


def test_one_licence_under_both_reasons_is_this_licence(tmp_path):
    # the same licence recorded for one file and stated in another is one licence
    twin(tmp_path, ["github/a/a.nt"])
    exclusions(tmp_path, [["github/x/x.ttl", "CC-BY-ND-3.0", RECORDED],
                          ["github/y/y.ttl", "CC-BY-ND-3.0", STATED]])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "hashing adapts a file, and this licence allows no adaptations." in note, note


def test_the_twin_paragraph_names_no_licence_exclusions_the_twin_lacks(tmp_path):
    twin(tmp_path, ["github/a/a.nt"])
    wrr.main(["--release", str(tmp_path)])

    assert "licence_exclusions.csv" not in wrr.existing_hashed_note(tmp_path / "README.md")


def test_the_twin_paragraph_names_no_dropped_statements_file_the_twin_lacks(tmp_path):
    # hash_corpus.py writes dropped_statements.csv only when it leaves a statement out
    twin(tmp_path, ["github/a/a.nt"])
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert "CPANN" in note and "Literal text is not hashed" in note
    assert "dropped_statements.csv" not in note


# ---- Parser version: which versions built what, only as a record in the release gives them

# the records as the tools write them: rebuild_release.py's summary and
# evidence/summary.json hold verify_reproduction.build_environment() (libexpat
# as pyexpat names it, html5rdf None when it is not installed); the twin's
# README holds the sentence hash_corpus.readme writes
PINNED = {"python": "3.11.18", "rdflib": "7.6.0", "pyparsing": "3.0.9",
          "libexpat": "expat_2.9.0", "html5rdf": None, "system": "Linux"}
LAPTOP = {"python": "3.11.0", "rdflib": "7.6.0", "pyparsing": "3.3.2",
          "libexpat": "expat_2.4.7", "html5rdf": "1.2.1", "system": "Windows"}
# "Python", as the records name it: none of them says which implementation ran
D1_TEXT = ("Python 3.11.18, libexpat 2.9.0, rdflib 7.6.0 and pyparsing 3.0.9, "
           "without html5rdf")
LAPTOP_TEXT = ("Python 3.11.0, libexpat 2.4.7, rdflib 7.6.0, pyparsing 3.3.2 and "
               "html5rdf 1.2.1")
TABLES_BUILT = ("`pipeline/rebuild_release.py` rebuilt v2.0.0's `MANIFEST.csv`, `views/`, "
                "`dataset_statistics.csv`, `gate_summary.csv`/`.md`, `audit/` and "
                "`changes/v2.0.0.csv` with ")
EVIDENCE_BUILT = "`pipeline/evidence_imports.py` recomputed `evidence/` with "
EVIDENCE_RECORD = " (its `summary.json` records them)"
# the twin's versions are said in the twin's own paragraph, which
# --keep-hashed-note keeps when the twin is absent (review-code-r3: in the
# Parser version paragraph they were lost at the next run without the twin)
TWIN_BUILT = "`pipeline/hash_corpus.py` built it with "
TWIN_RECORD = " (its `README.md` records them)."
BEFORE = "decides which element names are well-formed. "
REST = ("The minor versions after ", " gate and hash their additions with the Python, "
        "rdflib and pyparsing the workflows pin, and stop if libexpat is 2.11.0 or later or "
        "html5rdf is installed (`pipeline/publish_harvest.py environment`)", "libexpat 2.11.0",
        "XML 1.0 (Fifth Edition)", "`github/nakamura196_portal_pro_NHK`", "869 triples",
        "G4 instead of G1", "423 and 1,659 instead of 424 and 1,658",
        '`python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"`')


def rebuild_summary(release: Path, env: dict, where: str = "changes",
                    version: str = "2.0.0") -> None:
    """rebuild_release.py's v<version>-summary.json, installed in changes/ or at the top."""
    folder = release / where
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"v{version}-summary.json").write_text(
        json.dumps({"version": version, "environment": env}), encoding="utf-8")


def evidence_summary(release: Path, env: dict | None) -> None:
    """evidence/summary.json as evidence_imports.py writes it; with ``env`` None,
    as it was written before it recorded one (9 Dec 2026)."""
    (release / "evidence").mkdir(parents=True, exist_ok=True)
    summary = {"rows": {"github|KEPT": 1}, "replication": {}, "catalogue": {}, "seconds": 1.0}
    if env is not None:
        summary["environment"] = env
    (release / "evidence" / "summary.json").write_text(json.dumps(summary, indent=1),
                                                       encoding="utf-8")


def write_twin_readme(release: Path, env: dict | None) -> None:
    """corpus-hashed/README.md whose build sentence (wrapped, as hash_corpus.readme
    writes it) records ``env``; none with ``env`` None."""
    if env is None:
        built = "This tree was built with rdflib 7.6.0."        # a twin up to v1.4.0
    else:
        h5 = f"with html5rdf {env['html5rdf']} installed" if env["html5rdf"] else "without html5rdf"
        built = (f"This tree was built with Python {env['python']}, rdflib\n{env['rdflib']}, "
                 f"pyparsing {env['pyparsing']} and libexpat "
                 f"{env['libexpat'].removeprefix('expat_')}\n(`pyexpat.EXPAT_VERSION`), {h5}.")
    (release / "corpus-hashed" / "README.md").write_text(f"# corpus-hashed\n\n{built}\n",
                                                         encoding="utf-8")


def twin_readme(release: Path, env: dict | None) -> None:
    """corpus-hashed/ with one file and a README.md recording ``env`` (write_twin_readme)."""
    twin(release, ["github/a/a.nt"])
    write_twin_readme(release, env)


def versions_sentence(release: Path) -> str:
    """What the Parser version paragraph says about versions: the text between
    its opening and its sentence on the minor versions."""
    para = paragraph(release, "**Parser version.**")
    for s in REST:
        assert s in para, s                    # the rest of the paragraph stays as it was
    return para.split(BEFORE, 1)[1].split(REST[0], 1)[0]


def test_a_minor_version_comes_from_a_harvest_or_a_review_of_papers(tmp_path):
    # v2.1.0 adds the ontologies of workshop papers (add-paper-repository.yml),
    # not of a GitHub harvest: the Versions section names both sources
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "- A **minor** version")
    assert "a scheduled GitHub harvest or a review of papers and repositories found" in para
    assert "`additions/v<version>.csv`" in para
    assert "new GitHub ontologies" not in para


def test_a_minor_version_says_that_it_does_not_extend_the_evidence(tmp_path):
    # evidence/ needs the Manchester and IS-ODP libraries, which the workflows
    # lack, so a minor version leaves it as the last major version built it
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "- A **minor** version")
    assert ("`evidence/` is not extended: it describes the ontologies of the last "
            "major version") in para


def test_the_readme_names_both_workflows_that_build_a_minor_version(tmp_path):
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "Major versions are built by")
    for s in ("`.github/workflows/harvest.yml` (a GitHub harvest)",
              "`add-paper-repository.yml` (a reviewed list of ontologies, which "
              "`pipeline/stage_pr_additions.py` downloads)", "then `publish-release.yml` run"):
        assert s in para, s


def test_without_a_record_the_readme_claims_no_versions(tmp_path):
    # the pins of decision D1 are a plan, not a record: with nothing in the
    # release saying which versions built it, the README names none
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == ""
    para = paragraph(tmp_path, "**Parser version.**")
    assert "The minor versions after v2.0.0 gate" in para
    for s in ("3.11.18", "rebuild_release.py", "evidence_imports.py", "hash_corpus.py"):
        assert s not in para, s


@pytest.mark.parametrize("where", ["", "changes"])
def test_the_table_versions_come_from_the_rebuild_summary_the_release_holds(tmp_path, where):
    rebuild_summary(tmp_path, {**PINNED, "python": "3.11.17", "libexpat": "expat_2.8.1"}, where)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == (
        f"{TABLES_BUILT}Python 3.11.17, libexpat 2.8.1, rdflib 7.6.0 and pyparsing 3.0.9, "
        "without html5rdf. ")
    # the version by name: "after it" could be read as the twin or a README
    assert "The minor versions after v2.0.0 gate" in paragraph(tmp_path, "**Parser version.**")


def test_the_minor_versions_sentence_names_the_version_whose_tables_were_rebuilt(tmp_path):
    rebuild_summary(tmp_path, PINNED, version="2.0.0")
    rebuild_summary(tmp_path, PINNED, version="3.0.0")
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "**Parser version.**")
    assert "rebuilt v3.0.0's `MANIFEST.csv`" in para and "`changes/v3.0.0.csv`" in para
    assert "The minor versions after v3.0.0 gate" in para


def test_html5rdf_is_named_with_the_other_versions(tmp_path):
    # "with CPython ..., with html5rdf 1.2.1" said "with" twice
    rebuild_summary(tmp_path, LAPTOP)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == f"{TABLES_BUILT}{LAPTOP_TEXT}. "


@pytest.mark.parametrize("env, claim", [
    (PINNED, "the same versions"),
    ({**PINNED, "libexpat": "2.9.0", "html5rdf": ""}, "the same versions"),   # as normalised
    (LAPTOP, LAPTOP_TEXT),
])
def test_the_evidence_versions_come_from_its_summary(tmp_path, env, claim):
    rebuild_summary(tmp_path, PINNED)
    evidence_summary(tmp_path, env)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == (
        f"{TABLES_BUILT}{D1_TEXT}; {EVIDENCE_BUILT}{claim}{EVIDENCE_RECORD}. ")


def test_evidence_whose_summary_records_no_environment_gets_no_claim(tmp_path):
    # evidence/summary.json as evidence_imports.py wrote it before it recorded one
    rebuild_summary(tmp_path, PINNED)
    evidence_summary(tmp_path, None)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == f"{TABLES_BUILT}{D1_TEXT}. "


def test_the_evidence_versions_stand_alone_without_a_rebuild_summary(tmp_path):
    evidence_summary(tmp_path, PINNED)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == f"{EVIDENCE_BUILT}{D1_TEXT}{EVIDENCE_RECORD}. "
    assert "The minor versions after v2.0.0 gate" in paragraph(tmp_path, "**Parser version.**")


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("hashed", ["absent", "no README.md"])
def test_no_readable_twin_readme_no_claim_about_the_twin(tmp_path, hashed, keep):
    # CI regenerates the README with --keep-hashed-note and no twin; a twin
    # without its README records nothing either
    rebuild_summary(tmp_path, PINNED)
    evidence_summary(tmp_path, PINNED)
    if hashed == "no README.md":
        twin(tmp_path, ["github/a/a.nt"])
    wrr.main(["--release", str(tmp_path), *(["--keep-hashed-note"] if keep else [])])

    sentence = versions_sentence(tmp_path)
    assert sentence == (f"{TABLES_BUILT}{D1_TEXT}; {EVIDENCE_BUILT}the same versions"
                        f"{EVIDENCE_RECORD}. ")
    assert "twin" not in sentence
    assert TWIN_BUILT not in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_a_twin_readme_that_cannot_be_read_gets_no_claim(tmp_path):
    # "readable": a README.md that is not UTF-8 records nothing this generator can read
    rebuild_summary(tmp_path, PINNED)
    twin(tmp_path, ["github/a/a.nt"])
    (tmp_path / "corpus-hashed" / "README.md").write_bytes(
        b"# corpus-hashed\n\nThis tree was built with Python 3.11.18 \xff\xfe\n")
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == f"{TABLES_BUILT}{D1_TEXT}. "
    assert TWIN_BUILT not in wrr.existing_hashed_note(tmp_path / "README.md")


@pytest.mark.parametrize("env, versions", [
    (PINNED, D1_TEXT),                      # named even when the tables' are the same
    ({**PINNED, "libexpat": "2.11.0"}, "Python 3.11.18, libexpat 2.11.0, rdflib 7.6.0 and "
                                       "pyparsing 3.0.9, without html5rdf"),
    (LAPTOP, LAPTOP_TEXT),
])
def test_the_twin_paragraph_names_the_versions_its_readme_records(tmp_path, env, versions):
    rebuild_summary(tmp_path, PINNED)
    evidence_summary(tmp_path, PINNED)
    twin_readme(tmp_path, env)
    wrr.main(["--release", str(tmp_path)])

    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert f" {TWIN_BUILT}{versions}{TWIN_RECORD} " in note, note
    # and the Parser version paragraph names only the tables' and evidence/'s
    assert versions_sentence(tmp_path) == (
        f"{TABLES_BUILT}{D1_TEXT}; {EVIDENCE_BUILT}the same versions{EVIDENCE_RECORD}. ")


def test_a_twin_readme_that_records_no_versions_gets_no_claim(tmp_path):
    # a twin README without the build sentence (hashed by code before v2.0.0)
    twin_readme(tmp_path, None)
    wrr.main(["--release", str(tmp_path)])

    assert TWIN_BUILT not in (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "hash_corpus.py" not in versions_sentence(tmp_path)


def test_keep_hashed_note_keeps_the_twins_versions(tmp_path):
    # review-code-r3: a full run (publish-release.yml, or the laptop with the twin)
    # wrote the twin's versions into Parser version, and the next run without the
    # twin (harvest.yml, --keep-hashed-note) dropped them, so the README changed
    rebuild_summary(tmp_path, PINNED)
    evidence_summary(tmp_path, PINNED)
    twin_readme(tmp_path, PINNED)
    wrr.main(["--release", str(tmp_path)])
    full = (tmp_path / "README.md").read_text(encoding="utf-8")
    shutil.rmtree(tmp_path / "corpus-hashed")

    wrr.main(["--release", str(tmp_path), "--keep-hashed-note"])

    assert TWIN_BUILT in full
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == full


@pytest.mark.parametrize("env", [{}, {"python": "3.11.18"}, {**PINNED, "rdflib": ""},
                                 {**PINNED, "libexpat": None}])
def test_an_empty_or_partial_record_is_no_record(tmp_path, env):
    # review-code-r3 P20: {} gave "with CPython , libexpat , rdflib and pyparsing ,"
    rebuild_summary(tmp_path, env)
    evidence_summary(tmp_path, env)
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == ""


@pytest.mark.parametrize("where", ["evidence/summary.json", "changes/v2.0.0-summary.json",
                                   "v2.0.0-summary.json"])
def test_a_summary_that_is_not_a_json_object_is_no_record(tmp_path, where):
    # review-code-r3 P18: valid JSON that is not an object has no "environment"
    p = tmp_path / where
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("[1, 2]", encoding="utf-8")
    wrr.main(["--release", str(tmp_path)])

    assert versions_sentence(tmp_path) == ""


SUMMARIES = {"no summary": None, "summary": PINNED}
EVIDENCE = {"no evidence/": "absent", "unrecorded": None, "same": PINNED, "other": LAPTOP}
TWINS = {"no twin": "absent", "no README.md": "bare", "unrecorded": None, "same": PINNED,
         "other": {**PINNED, "libexpat": "2.11.0"}}


@pytest.mark.parametrize("s", SUMMARIES)
@pytest.mark.parametrize("e", EVIDENCE)
@pytest.mark.parametrize("t", TWINS)
def test_the_versions_sentence_reads_well_in_every_combination(tmp_path, s, e, t):
    if SUMMARIES[s]:
        rebuild_summary(tmp_path, SUMMARIES[s])
    if EVIDENCE[e] != "absent":
        evidence_summary(tmp_path, EVIDENCE[e])
    if TWINS[t] == "bare":
        twin(tmp_path, ["github/a/a.nt"])
    elif TWINS[t] != "absent":
        twin_readme(tmp_path, TWINS[t])
    wrr.main(["--release", str(tmp_path)])

    sentence = versions_sentence(tmp_path)
    # a claim for each record, and none without one; the twin's in its own paragraph
    assert ("rebuild_release.py" in sentence) == bool(SUMMARIES[s])
    assert ("evidence_imports.py" in sentence) == isinstance(EVIDENCE[e], dict)
    assert "hash_corpus.py" not in sentence
    note = wrr.existing_hashed_note(tmp_path / "README.md")
    assert (TWIN_BUILT in note) == isinstance(TWINS[t], dict), note
    assert sentence == "" or sentence.endswith(". ") and sentence[0] == "`"
    for bad in (";,", ",;", "; ;", ", ,", ",.", ";.", "..", "  ", ", and .", "and and",
                "CPython", " , "):
        assert bad not in sentence, (bad, sentence)
    # the first versions are named; "the same versions" and "them" refer back to them
    first = re.search(r" with (Python|the same versions|them)\b", sentence)
    assert first is None or first.group(1) == "Python", sentence
    assert ("with them" not in sentence
            or sentence.index("with the same versions") < sentence.index("with them")), sentence
    assert ", with html5rdf" not in sentence, sentence
    para = paragraph(tmp_path, "**Parser version.**")
    assert "The minor versions after v2.0.0 gate" in para and "after it" not in para


def test_the_reproduction_steps_ask_for_a_libexpat_older_than_2_11(tmp_path):
    wrr.main(["--release", str(tmp_path)])

    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    block = text.split("## Reproducing this release", 1)[1].split("```bash", 1)[1].split("```", 1)[0]
    head = block.split("pip install -r pipeline/requirements-reproduce.txt", 1)[0]
    assert "a Python whose libexpat is older than 2.11.0, such as CPython 3.11.18" in head
    assert 'python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"' in head


def test_the_licence_section_states_the_rule_that_leaves_files_out_of_the_twin(tmp_path):
    # decision D5: the recorded licence or the file's own licence statement
    wrr.main(["--release", str(tmp_path)])

    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    section = " ".join(text.split("## Licence and citation", 1)[1].split())
    assert ("A file whose recorded licence (`provenance.csv`, column `license_spdx`) or own "
            "licence statement (`license_in_file`) allows no adaptations") in section
    assert "`corpus-hashed/licence_exclusions.csv` lists each one" in section


def test_the_zenodo_description_states_the_rule_that_leaves_files_out_of_the_twin(tmp_path):
    # It said "files whose licence allows no adaptations (CC BY-ND) are in the
    # corpus but not in the twin"; under decision D5 v2.0.0 also leaves out 2
    # files of a CC BY 4.0 repository for their own CC BY-NC-ND statement. The
    # sentence gives no count, which a later version would change.
    wrr.main(["--release", str(tmp_path)])

    text = json.loads((tmp_path / "zenodo.json").read_text(encoding="utf-8"))["description"]
    paragraph = " ".join(text.split("The twin's copies are adaptations", 1)[1]
                         .split("\n\n", 1)[0].split())
    assert ("a file whose recorded licence or own licence statement (both in provenance.csv) "
            "allows no adaptations, such as CC BY-ND or CC BY-NC-ND, is in the corpus but not in "
            "the twin (corpus-hashed/licence_exclusions.csv lists each one, with its licence and "
            "the reason).") in paragraph, paragraph
    assert not any(ch.isdigit() for ch in paragraph), paragraph


def test_determinism_is_claimed_for_the_rows_of_the_manifest(tmp_path):
    # build_manifest.py writes name order, the release keeps the previous order
    # and appends; verify_reproduction.py compare ignores the order of the rows
    wrr.main(["--release", str(tmp_path)])

    text = " ".join((tmp_path / "README.md").read_text(encoding="utf-8").split())
    assert "the same files in the same environment" in text
    assert ("give the same rows of `MANIFEST.csv` (`verify_reproduction.py compare` ignores "
            "their order)") in text


# ---- What G1 removes: counted from MANIFEST.csv, and from the twin when it is here

NHK = "nakamura196_portal_pro_NHK"
G1_SAX = {"parsed": "SAXParseException", "drop_reason": "G1_parse:SAXParseException"}
MAIN_FAILS = {   # ontology id -> (file, first bytes): one G1 file per kind
    "a": ("a.owl", '<?xml version="1.0"?>\n<!-- made by hand -->\n'
                   '<Ontology xmlns="http://www.w3.org/2002/07/owl#" ontologyIRI="http://x/a">'),
    NHK: (f"{NHK}.rdf", '<?xml version="1.0"?>\n<rdf:RDF '
                        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'),
    "e": ("e.owl", "Prefix(:=<http://x/e#>)\nOntology(<http://x/e>)"),
    "f": ("f.ttl", "Prefix: : <http://x/f#>\nOntology: <http://x/f>"),
    "g": ("g.xml", '<catalog xmlns="urn:oasis:names:tc:entity:xmlns:xml:catalog">'),
    "h": ("h.owl", '```xml\n<?xml version="1.0"?>\n<rdf:RDF>'),
    "i": ("i.xml", '{ "body": "<?xml version=\\"1.0\\"?>" }'),
    "j": ("j.ttl", "# a comment\n@prefix x: <http://x/j#> .\nx:a x:b"),
    "k": ("k.owl", "This XML file does not appear to have any style information"),
    "n": ("n.ttl", "<http://x/n> <http://x/p> <http://x/o"),
}
PATTERN_FAILS = {  # file -> first bytes: one named in pattern_errors, one in a G1 folder
    "github/c/patterns/q.owl": "Ontology(<http://x/q>)",
    "github/a/patterns/p.owl": "<!DOCTYPE html>\n<html><body>Not found</body></html>",
}


def manifest(release: Path, rows: list[dict]) -> None:
    cols = ["ontology_id", "dataset", "path", "parsed", "drop_reason", "n_pattern_errors",
            "pattern_errors"]
    release.mkdir(parents=True, exist_ok=True)
    with (release / "MANIFEST.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, cols, lineterminator="\n")
        w.writeheader()
        w.writerows({"n_pattern_errors": "0", "pattern_errors": "", **r} for r in rows)


def g1_release(release: Path) -> None:
    """MANIFEST.csv: the G1 files of MAIN_FAILS, a folder with no RDF file (b), a
    kept ontology one of whose pattern files does not parse (c), and a G4 row (d)."""
    manifest(release, [
        *({"ontology_id": o, "dataset": "github", "path": f"github/{o}/{f}", **G1_SAX}
          for o, (f, _) in MAIN_FAILS.items()),
        {"ontology_id": "b", "dataset": "github", "path": "github/b", "parsed": "NoOntologyFile",
         "drop_reason": "G1_parse:NoOntologyFile"},
        {"ontology_id": "c", "dataset": "github", "path": "github/c/c.owl", "parsed": "ok",
         "drop_reason": "", "n_pattern_errors": "1",
         "pattern_errors": "q.owl: ParserError: github/c/patterns/q.owl:1:0: syntax error"},
        {"ontology_id": "d", "dataset": "github", "path": "github/d/d.ttl", "parsed": "ok",
         "drop_reason": "G4_substantive:own_entities=0<1"}])


def test_the_readme_counts_what_g1_removes_from_the_manifest(tmp_path):
    g1_release(tmp_path)
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "**What G1 removes.**")
    for s in ("in this version 11 folders, 10 whose file does not parse and 1 with no RDF "
              "file", "`NoOntologyFile`", "(OWL/XML, functional or Manchester syntax)",
              "not RDF", "Markdown or JSON wrapper", "malformed RDF", "`error_detail`",
              f"`github/{NHK}`", "`pattern_errors` (1 file in this version)",
              "reads no pattern file of a folder G1 removes"):
        assert s in para, s
    for s in ("395", "396", "425", "372"):          # no count of v2.0.0 written in
        assert s not in para, s


def test_the_g1_paragraph_names_nhk_only_while_g1_removes_it(tmp_path):
    g1_release(tmp_path)
    rows = list(csv.DictReader((tmp_path / "MANIFEST.csv").open(encoding="utf-8", newline="")))
    for r in rows:
        if r["ontology_id"] == NHK:          # as with libexpat 2.11.0
            r.update(parsed="ok", drop_reason="G4_substantive:own_entities=0<1")
    manifest(tmp_path, rows)
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "**What G1 removes.**")
    assert NHK not in para
    assert "9 whose file does not parse" in para


def test_the_g1_paragraph_counts_files_above_the_size_limit(tmp_path):
    manifest(tmp_path, [{"ontology_id": "z", "dataset": "noOBO", "path": "noOBO/z/z.owl",
                         "parsed": "SizeLimitExceeded",
                         "drop_reason": "G1_parse:SizeLimitExceeded(>100MB)"}])
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, "**What G1 removes.**")
    assert "1 folder, 0 whose file does not parse, 0 with no RDF file and 1 whose file" in para
    assert "`SizeLimitExceeded`" in para


def failures_release(release: Path) -> None:
    """g1_release, with corpus/ (first bytes only) and a twin: hash_failures.csv
    lists every file that does not parse but one, which licence_exclusions.csv
    leaves out with a parseable one (d)."""
    g1_release(release)
    files = {f"github/{o}/{f}": text for o, (f, text) in MAIN_FAILS.items()}
    files.update(PATTERN_FAILS)
    files.update({"github/c/c.owl": "<rdf:RDF/>", "github/d/d.ttl": "@prefix x: <y> ."})
    for f, text in files.items():
        p = release / "corpus" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    twin(release, ["github/c/c.nt"])
    write_twin_readme(release, PINNED)         # as every twin from v2.0.0 on has
    with (release / "corpus-hashed" / "hash_failures.csv").open(
            "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "reason", "detail"])
        w.writerows([f, "parse_error", "x"] for f in sorted(files, key=lambda f: f.split("/"))
                    if f not in ("github/c/c.owl", "github/d/d.ttl", "github/e/e.owl"))
    with (release / "corpus-hashed" / "licence_exclusions.csv").open(
            "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["path", "licence", "reason"])
        w.writerows([["github/d/d.ttl", "CC-BY-ND-3.0", RECORDED],
                     ["github/e/e.owl", NC_ND, STATED]])


def test_the_readme_counts_and_sorts_the_files_that_do_not_parse(tmp_path):
    failures_release(tmp_path)
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, wrr.FAILURES_NOTE_START)
    for s in ("12 files of `corpus/` do not parse, 10 ontology files and 2 pattern files",
              "1 in folders past G1, which name them in `pattern_errors`",
              "1 in folders G1 removes, whose pattern files the gate does not read",
              "`corpus-hashed/hash_failures.csv` lists them, apart from 1 file left out of "
              "the twin for its licence",
              "By their first bytes, 4 are OWL ontologies in a syntax rdflib does not read, "
              "OWL/XML (1), functional syntax (2) or Manchester syntax (1); 3 are not RDF; 2 "
              "are RDF inside Markdown or JSON wrappers; and 3 are malformed RDF."):
        assert s in para, s


@pytest.mark.parametrize("head, kind", [
    ('﻿<?xml version="1.0"?>\n<Ontology xmlns="http://www.w3.org/2002/07/owl#"/>',
     "owl/xml"),
    ("﻿Prefix(:=<http://x/e#>)", "functional"),
    ("﻿@prefix x: <http://x/j#> .\nx:a x:b", "malformed"),
])
def test_a_byte_order_mark_does_not_hide_what_a_file_is(head, kind):
    assert wrr.failure_class(head.encode("utf-8")) == kind


def test_the_paragraph_on_files_that_do_not_parse_needs_the_twin(tmp_path):
    g1_release(tmp_path)
    wrr.main(["--release", str(tmp_path)])

    assert wrr.FAILURES_NOTE_START not in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_without_corpus_the_files_that_do_not_parse_are_counted_not_sorted(tmp_path):
    failures_release(tmp_path)
    shutil.rmtree(tmp_path / "corpus")
    wrr.main(["--release", str(tmp_path)])

    para = paragraph(tmp_path, wrr.FAILURES_NOTE_START)
    assert "12 files of `corpus/` do not parse" in para
    assert "By their first bytes" not in para


def test_keep_hashed_note_keeps_the_paragraph_on_files_that_do_not_parse(tmp_path):
    # harvest.yml regenerates the README without the twin (--keep-hashed-note);
    # the counts that need the twin and the corpus stay as the last full run wrote them
    failures_release(tmp_path)
    wrr.main(["--release", str(tmp_path)])
    before = paragraph(tmp_path, wrr.FAILURES_NOTE_START)
    full = (tmp_path / "README.md").read_text(encoding="utf-8")
    shutil.rmtree(tmp_path / "corpus-hashed")
    shutil.rmtree(tmp_path / "corpus")

    wrr.main(["--release", str(tmp_path), "--keep-hashed-note"])

    assert paragraph(tmp_path, wrr.FAILURES_NOTE_START) == before
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == full
