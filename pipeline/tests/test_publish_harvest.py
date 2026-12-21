"""publish_harvest: turn a merged harvest into a new, fully recorded version.

It runs unattended, so it carries the checks a reviewer would have made: the
update only adds (every released row, pair and audit record is still there,
unchanged, and every new row is one the merge said it added), every added file
matches the hash the gate recorded, and the version, changelog and history are
written from the same numbers.
"""
import csv
import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

import build_manifest
import publish_harvest as ph
import zenodo_publish

COLS = build_manifest.CSV_COLUMNS
PAIR_COLS = ["ontology_id", "ontology_dir", "pattern", "pattern_file", "n_pattern_entities",
             "n_reused_entities", "coverage_pct", "complete_reuse", "n_label_entities"]


def write(path: Path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mrow(oid, **kw):
    r = {c: "" for c in COLS}
    r.update({"ontology_id": oid, "dataset": "github", "content_sha256": "s-" + oid,
              "n_gt_patterns": "1"}, **kw)
    return r


def pair(oid, pattern="p"):
    return {"ontology_id": oid, "ontology_dir": f"../../corpus/github/{oid}", "pattern": pattern,
            "pattern_file": f"../../corpus/github/{oid}/patterns/{pattern}.owl",
            "n_pattern_entities": "2", "n_reused_entities": "1", "coverage_pct": "50.0",
            "complete_reuse": "0", "n_label_entities": "0"}


def release(root: Path, rows, pairs, audit=()):
    write(root / "MANIFEST.csv", rows, COLS)
    write(root / "views" / "github-reuse" / "pairs.csv", pairs, PAIR_COLS)
    write(root / "audit" / "removed_G5_has_gt.csv", list(audit),
          ["dataset", "ontology_id", "verified"])
    return root


# ------------------------------------------------------------ additive check

@pytest.fixture
def old(tmp_path):
    return release(tmp_path / "old", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x")],
                   [pair("a")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])


def test_an_update_that_only_adds_passes(tmp_path, old):
    new = release(tmp_path / "new", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x"), mrow("c")],
                  [pair("a"), pair("c")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])

    assert ph.check_additive(old, new, {("github", "c")}) == []


def test_recomputed_view_statistics_may_change(tmp_path, old):
    # statistics.csv and top_patterns.csv are summaries recomputed from the
    # tables; adding ontologies changes them by design.
    for d, n in ((old, "1"), (tmp_path / "new", "2")):
        write(d / "views" / "github-reuse" / "statistics.csv", [{"n_ontologies": n}], ["n_ontologies"])
        write(d / "views" / "github-reuse" / "top_patterns.csv",
              [{"rank": "1", "pattern": "p", "n_ontologies": n}], ["rank", "pattern", "n_ontologies"])
    new = release(tmp_path / "new", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x"), mrow("c")],
                  [pair("a"), pair("c")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])

    assert ph.check_additive(old, new, {("github", "c")}) == []


def test_a_changed_release_row_is_refused(tmp_path, old):
    new = release(tmp_path / "new", [mrow("a", n_gt_patterns="2"), mrow("b", drop_reason="G5_has_gt:x")],
                  [pair("a")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])

    problems = ph.check_additive(old, new, set())

    assert any("MANIFEST.csv" in p and "github/a" in p for p in problems)


def test_a_removed_pair_or_audit_record_is_refused(tmp_path, old):
    new = release(tmp_path / "new", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x")], [], [])

    problems = ph.check_additive(old, new, set())

    assert any("pairs.csv" in p for p in problems)
    assert any("removed_G5_has_gt.csv" in p for p in problems)


def test_ids_differing_only_in_letter_case_are_refused(tmp_path, old):
    # Harvest run 42415403905 was merged before merge_harvest.py checked this
    # and added three such ids; an archive with both directories cannot be
    # unpacked on Windows or macOS.
    new = release(tmp_path / "new", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x"), mrow("A")],
                  [pair("a")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])

    problems = ph.check_additive(old, new, {("github", "A")})

    assert any("letter case" in p and "github/A" in p for p in problems)


def test_rows_the_merge_did_not_report_are_refused(tmp_path, old):
    new = release(tmp_path / "new", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x"), mrow("c")],
                  [pair("a"), pair("c")], [{"dataset": "github", "ontology_id": "b", "verified": "ok"}])

    problems = ph.check_additive(old, new, set())

    assert any("github/c" in p for p in problems)


# ----------------------------------------------------------------- versions

def test_a_harvest_is_a_minor_version():
    assert ph.next_minor("1.2.0") == "1.3.0"
    assert ph.next_minor("1.9.4") == "1.10.0"


def test_citation_gets_the_version_and_date():
    text = "cff-version: 1.2.0\nversion: 1.2.0\ndate-released: '2026-08-05'\nurl: x\n"

    out = ph.set_citation(text, "1.3.0", "2026-12-01")

    assert "version: 1.3.0\n" in out and "date-released: '2026-12-01'\n" in out
    assert out.startswith("cff-version: 1.2.0\n")


VIEW_STATS = [{"dataset": v, "n_ontologies": n, "n_pairs": p} for v, n, p in (
    ("github-reuse", "522", "771"), ("github-complete", "40", "106"),
    ("noOBO-reuse", "51", "90"), ("noOBO-complete", "6", "16"),
    ("OBO-reuse", "8", "758"), ("OBO-complete", "8", "758"))]


def history_release(root: Path):
    write(root / "MANIFEST.csv", [mrow("a"), mrow("b", drop_reason="G5_has_gt:x"), mrow("c")], COLS)
    write(root / "dataset_statistics.csv", VIEW_STATS, ["dataset", "n_ontologies", "n_pairs"])
    return root


def test_a_history_row_records_the_version_and_what_it_added(tmp_path):
    rel = history_release(tmp_path / "rel")
    prev = {"version": "1.2.0", "github-reuse_ontologies": "442", "github-reuse_pairs": "669"}

    row = ph.history_row(rel, version="1.3.0", date="2026-12-01", tag="v1.3.0",
                         record="99", doi="10.5281/zenodo.99", previous=prev,
                         added=[mrow("c"), mrow("d", drop_reason="G4_substantive:x")],
                         harvest_run="https://run/1")

    assert (row["discovered"], row["kept"]) == (3, 2)
    assert (row["github-reuse_ontologies"], row["github-reuse_pairs"]) == (522, 771)
    assert (row["added_ontologies"], row["added_kept"], row["added_pairs"]) == (2, 1, 102)
    assert row["doi"] == "10.5281/zenodo.99"


def test_the_changelog_entry_states_what_was_added_and_that_nothing_was_removed():
    row = {"version": "1.3.0", "date": "2026-12-01", "doi": "10.5281/zenodo.99",
           "harvest_run": "https://run/1", "added_ontologies": 828, "added_kept": 80,
           "added_pairs": 102, "github-reuse_ontologies": 522, "github-reuse_pairs": 771}
    prev = {"github-reuse_ontologies": "442", "github-reuse_pairs": "669"}

    entry = ph.changelog_entry(row, prev)

    assert entry.startswith("## v1.3.0 — 2026-12-01\n")
    assert "+80 ontologies" in entry and "+102 ontology–pattern pairs" in entry
    assert "| `github-reuse` | 442 → 522 (+80) | 669 → 771 (+102) |" in entry
    assert "No ontology, file or verdict of an earlier version was removed or changed" in entry
    assert "[10.5281/zenodo.99](https://doi.org/10.5281/zenodo.99)" in entry
    assert "additions/v1.3.0.csv" in entry


def test_without_an_origin_a_version_comes_from_the_harvest_of_its_date():
    row = {"version": "1.3.0", "date": "2026-12-01", "doi": "10.5281/zenodo.99",
           "harvest_run": "https://run/1", "added_ontologies": 828, "added_kept": 80,
           "added_pairs": 102}

    assert "from the harvest of 2026-12-01 ([workflow run](https://run/1))" in ph.changelog_entry(row, {})
    assert "to the corpus from the harvest of 2026-12-01 (https://run/1)" in ph.release_notes(row)


ORIGIN = "the review of the WOP 2025 and 2026 proceedings (Paper & Repository)"


def test_a_version_from_another_source_names_that_source_and_no_harvest(tmp_path):
    # v2.1.0 adds Paper & Repository ontologies found by reading papers, not a harvest
    rel = history_release(tmp_path / "rel")
    prev = {"version": "2.0.0", "github-reuse_ontologies": "442", "github-reuse_pairs": "669"}

    row = ph.history_row(rel, version="2.1.0", date="2026-12-20", tag="v2.1.0", record="99",
                         doi="10.5281/zenodo.99", previous=prev, added=[mrow("c")],
                         harvest_run="https://run/1", origin=ORIGIN)
    entry = ph.changelog_entry(row, prev, origin=ORIGIN)
    notes = ph.release_notes(row, origin=ORIGIN)

    assert row["summary"].endswith(f"from {ORIGIN}")
    assert f"from {ORIGIN} ([workflow run](https://run/1))" in entry
    assert f"to the corpus from {ORIGIN} (https://run/1)" in notes
    assert "harvest" not in row["summary"] + entry + notes


def test_one_ontology_and_one_pair_are_counted_in_the_singular():
    row = {"version": "2.1.0", "date": "2026-12-20", "doi": "10.5281/zenodo.99",
           "harvest_run": "https://run/1", "added_ontologies": 12, "added_kept": 1,
           "added_pairs": 1}

    entry = ph.changelog_entry(row, {})
    notes = ph.release_notes(row)

    assert "**+1 ontology · +1 ontology–pattern pair**" in entry
    assert "12 ontologies were added to the corpus; 1 passes the quality gate and the other 11" in entry
    assert "adds 12 ontologies to the corpus" in notes and "; 1 passes the quality gate" in notes


def test_a_new_entry_goes_above_the_older_ones(tmp_path):
    p = tmp_path / "CHANGELOG.md"
    p.write_text("# Changelog\n\nIntro.\n\n## v1.2.0 — 2026-08-05\n\nOld.\n", encoding="utf-8")

    ph.prepend_changelog(p, "## v1.3.0 — 2026-12-01\n\nNew.\n")

    text = p.read_text(encoding="utf-8")
    assert text.index("## v1.3.0") < text.index("## v1.2.0")
    assert text.startswith("# Changelog\n\nIntro.\n\n## v1.3.0")


def test_recording_a_version_writes_every_record_from_the_same_numbers(tmp_path):
    rel = history_release(tmp_path / "rel")
    prev = {c: "" for c in ph.HISTORY_COLUMNS}
    prev.update({"version": "1.2.0", "date": "2026-08-05", "github-reuse_ontologies": "442",
                 "github-reuse_pairs": "669"})
    write(rel / "history.csv", [prev], ph.HISTORY_COLUMNS)
    added = write(tmp_path / "added.csv", [mrow("c")], COLS) or tmp_path / "added.csv"
    (tmp_path / "draft.json").write_text(json.dumps(
        {"draft_id": 99, "doi": "10.5281/zenodo.99", "concept": 17751740}), encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text("version: 1.2.0\ndate-released: '2026-08-05'\n",
                                           encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\nIntro.\n\n## v1.2.0 — x\n", encoding="utf-8")
    args = ["--release", str(rel), "--version", "1.3.0", "--date", "2026-12-01",
            "--added", str(added), "--harvest-run", "https://run/1"]

    assert ph.main(["notes", *args, "--out", str(tmp_path / "notes.txt")]) == 0
    assert ph.main(["record", *args, "--citation", str(tmp_path / "CITATION.cff"),
                    "--changelog", str(tmp_path / "CHANGELOG.md"),
                    "--draft", str(tmp_path / "draft.json"),
                    "--notes-out", str(tmp_path / "release-notes.md")]) == 0

    last = ph.read_csv(rel / "history.csv")[-1]
    assert (last["version"], last["doi"], last["github-reuse_pairs"]) == ("1.3.0", "10.5281/zenodo.99", "771")
    assert json.loads((rel / "archive.json").read_text(encoding="utf-8"))["release_tag"] == "v1.3.0"
    assert ph.read_csv(rel / "additions" / "v1.3.0.csv")[0]["ontology_id"] == "c"
    assert "version: 1.3.0" in (tmp_path / "CITATION.cff").read_text(encoding="utf-8")
    assert "## v1.3.0 — 2026-12-01" in (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    assert (tmp_path / "release-notes.md").read_text(encoding="utf-8").startswith("## v1.3.0")
    assert "adds 1 ontology to the corpus" in (tmp_path / "notes.txt").read_text(encoding="utf-8")


def test_notes_and_record_take_the_origin_written_next_to_the_added_list(tmp_path):
    # the workflow that merged the additions writes origin.txt beside added.csv, so
    # publish-release.yml passes nothing new and a harvest's version reads as before
    rel = history_release(tmp_path / "rel")
    prev = {c: "" for c in ph.HISTORY_COLUMNS}
    prev.update({"version": "2.0.0", "date": "2026-12-16", "github-reuse_ontologies": "442",
                 "github-reuse_pairs": "669"})
    write(rel / "history.csv", [prev], ph.HISTORY_COLUMNS)
    merge = tmp_path / "merge"
    added = write(merge / "added.csv", [mrow("c")], COLS) or merge / "added.csv"
    (merge / "origin.txt").write_text(ORIGIN + "\n", encoding="utf-8")
    (tmp_path / "draft.json").write_text(json.dumps(
        {"draft_id": 99, "doi": "10.5281/zenodo.99", "concept": 17751740}), encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text("version: 2.0.0\ndate-released: '2026-12-16'\n",
                                           encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\nIntro.\n\n## v2.0.0 — x\n", encoding="utf-8")
    args = ["--release", str(rel), "--version", "2.1.0", "--date", "2026-12-20",
            "--added", str(added), "--harvest-run", "https://run/1"]

    assert ph.main(["notes", *args, "--out", str(tmp_path / "notes.txt")]) == 0
    assert ph.main(["record", *args, "--citation", str(tmp_path / "CITATION.cff"),
                    "--changelog", str(tmp_path / "CHANGELOG.md"),
                    "--draft", str(tmp_path / "draft.json"),
                    "--notes-out", str(tmp_path / "release-notes.md")]) == 0

    notes = (tmp_path / "notes.txt").read_text(encoding="utf-8")
    entry = (tmp_path / "release-notes.md").read_text(encoding="utf-8")
    summary = ph.read_csv(rel / "history.csv")[-1]["summary"]
    assert f"from {ORIGIN}" in notes and f"from {ORIGIN}" in entry and f"from {ORIGIN}" in summary
    assert "harvest" not in notes + entry + summary


def test_an_origin_given_on_the_command_line_wins_over_the_file(tmp_path, capsys):
    rel = history_release(tmp_path / "rel")
    write(rel / "history.csv", [{c: "" for c in ph.HISTORY_COLUMNS}], ph.HISTORY_COLUMNS)
    added = write(tmp_path / "added.csv", [mrow("c")], COLS) or tmp_path / "added.csv"
    (tmp_path / "origin.txt").write_text("the file's origin\n", encoding="utf-8")

    assert ph.main(["notes", "--release", str(rel), "--version", "2.1.0", "--date", "2026-12-20",
                    "--added", str(added), "--origin", "the argument's origin",
                    "--out", str(tmp_path / "notes.txt")]) == 0

    assert "from the argument's origin" in (tmp_path / "notes.txt").read_text(encoding="utf-8")


def test_every_file_the_commands_write_ends_its_lines_with_lf(tmp_path, monkeypatch):
    # the release's files end their lines with LF on every OS, so that a
    # version recorded on Windows shows added lines only
    rel = history_release(tmp_path / "rel")
    prev = {c: "" for c in ph.HISTORY_COLUMNS}
    prev.update({"version": "1.2.0", "date": "2026-08-05", "github-reuse_ontologies": "442",
                 "github-reuse_pairs": "669"})
    write(rel / "history.csv", [prev], ph.HISTORY_COLUMNS)
    added = tmp_path / "added.csv"
    write(added, [mrow("c", path="github/c/c.owl")], COLS)
    (tmp_path / "draft.json").write_text(json.dumps({"draft_id": 99, "doi": "10.5281/zenodo.99"}),
                                         encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text("version: 1.2.0\ndate-released: 'x'\n", encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG_WITH_NOTE, encoding="utf-8")
    provenance = tmp_path / "provenance.csv"
    write(provenance, [prov("c", "CC-BY-ND-3.0")], list(prov("c", "")))
    summary = tmp_path / "summary.md"
    args = ["--release", str(rel), "--version", "1.3.0", "--date", "2026-12-01",
            "--added", str(added), "--harvest-run", "https://run/1",
            "--changelog", str(tmp_path / "CHANGELOG.md")]
    monkeypatch.setattr(ph, "build_environment", lambda: dict(PINNED))

    assert ph.main(["notes", *args, "--out", str(tmp_path / "notes.txt")]) == 0
    assert ph.main(["record", *args, "--citation", str(tmp_path / "CITATION.cff"),
                    "--draft", str(tmp_path / "draft.json"),
                    "--notes-out", str(tmp_path / "release-notes.md")]) == 0
    assert ph.main(["environment", "--summary", str(summary)]) == 0
    assert ph.main(["exclusions", "--added", str(added), "--provenance", str(provenance),
                    "--out", str(tmp_path / "ex.csv"), "--summary", str(summary)]) == 0

    written = [tmp_path / n for n in ("notes.txt", "release-notes.md", "CITATION.cff",
                                      "CHANGELOG.md", "summary.md", "ex.csv")]
    written += [rel / "history.csv", rel / "archive.json", rel / "additions" / "v1.3.0.csv"]
    for f in written:
        data = f.read_bytes()
        assert b"\n" in data and b"\r\n" not in data, f.name


# ------------------------------------------------- corrections to released rows
#
# A correction to a released row (v1.2.0 shipped 7 garbled pattern_errors
# values) is made on main by hand and published with the next version. It must
# be stated: a "## Unreleased" section of CHANGELOG.md becomes part of that
# version's entry, and a released row that differs from the previous tag
# without such a section stops the publication.

CHANGELOG_WITH_NOTE = ("# Changelog\n\nIntro.\n\n## Unreleased\n\n"
                       "Corrected `n_pattern_errors` of 7 rows.\n\n## v1.2.0 — x\n\nOld.\n")


def test_unreleased_notes_are_split_from_the_changelog():
    rest, note = ph.split_unreleased(CHANGELOG_WITH_NOTE)

    assert note == "Corrected `n_pattern_errors` of 7 rows."
    assert rest == "# Changelog\n\nIntro.\n\n## v1.2.0 — x\n\nOld.\n"
    assert ph.split_unreleased(rest) == (rest, "")


def test_recording_a_version_moves_the_unreleased_notes_into_it(tmp_path):
    rel = history_release(tmp_path / "rel")
    prev = {c: "" for c in ph.HISTORY_COLUMNS}
    prev.update({"version": "1.2.0", "date": "2026-08-05", "github-reuse_ontologies": "442",
                 "github-reuse_pairs": "669"})
    write(rel / "history.csv", [prev], ph.HISTORY_COLUMNS)
    write(tmp_path / "added.csv", [mrow("c")], COLS)
    (tmp_path / "draft.json").write_text(json.dumps({"draft_id": 99, "doi": "10.5281/zenodo.99"}),
                                         encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text("version: 1.2.0\ndate-released: 'x'\n", encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG_WITH_NOTE, encoding="utf-8")
    args = ["--release", str(rel), "--version", "1.3.0", "--date", "2026-12-01",
            "--added", str(tmp_path / "added.csv"), "--harvest-run", "https://run/1"]

    assert ph.main(["notes", *args, "--changelog", str(changelog),
                    "--out", str(tmp_path / "notes.txt")]) == 0
    assert ph.main(["record", *args, "--citation", str(tmp_path / "CITATION.cff"),
                    "--changelog", str(changelog), "--draft", str(tmp_path / "draft.json"),
                    "--notes-out", str(tmp_path / "release-notes.md")]) == 0

    text = changelog.read_text(encoding="utf-8")
    assert "## Unreleased" not in text
    assert text.index("## v1.3.0") < text.index("Corrected `n_pattern_errors`") < text.index("## v1.2.0")
    assert text.count("Corrected `n_pattern_errors`") == 1
    assert "Corrected `n_pattern_errors`" in (tmp_path / "release-notes.md").read_text(encoding="utf-8")
    assert "Corrected `n_pattern_errors`" in (tmp_path / "notes.txt").read_text(encoding="utf-8")


def test_a_released_row_changed_since_the_tag_needs_an_unreleased_note(tmp_path):
    tag = tmp_path / "tag.csv"
    write(tag, [mrow("a", n_pattern_errors="240"), mrow("b")], COLS)
    now = tmp_path / "now.csv"
    write(now, [mrow("a", n_pattern_errors="1"), mrow("b"), mrow("c")], COLS)

    assert ph.released_changes(tag, now) == [(("github", "a"), ["n_pattern_errors"])]

    plain, noted = tmp_path / "plain.md", tmp_path / "noted.md"
    plain.write_text("# Changelog\n\n## v1.2.0 — x\n", encoding="utf-8")
    noted.write_text(CHANGELOG_WITH_NOTE, encoding="utf-8")
    cli = ["corrections", "--tag-manifest", str(tag), "--manifest", str(now), "--changelog"]
    assert ph.main([*cli, str(plain)]) == 1
    assert ph.main([*cli, str(noted)]) == 0


def test_an_unchanged_release_needs_no_note(tmp_path):
    tag = tmp_path / "tag.csv"
    write(tag, [mrow("a")], COLS)
    plain = tmp_path / "plain.md"
    plain.write_text("# Changelog\n", encoding="utf-8")

    assert ph.main(["corrections", "--tag-manifest", str(tag), "--manifest", str(tag),
                    "--changelog", str(plain)]) == 0


# ------------------------------------------------------------------ corpus

def onto_dir(root: Path, oid: str, body: bytes) -> Path:
    d = root / "github" / oid
    (d / "patterns").mkdir(parents=True)
    (d / f"{oid}.owl").write_bytes(body)
    (d / "patterns" / "p.owl").write_bytes(b"pattern")
    return d


def test_added_files_must_match_the_recorded_hash_and_be_new(tmp_path):
    adds, corpus = tmp_path / "adds", tmp_path / "corpus"
    onto_dir(adds, "c", b"C")
    onto_dir(adds, "d", b"D")
    onto_dir(corpus, "d", b"old D")
    rows = [mrow("c", content_sha256=hashlib.sha256(b"C").hexdigest()),
            mrow("d", content_sha256=hashlib.sha256(b"D").hexdigest()),
            mrow("e", content_sha256="whatever")]

    problems = ph.add_files(adds, corpus, rows)

    assert any("github/d" in p and "already" in p for p in problems)
    assert any("github/e" in p and "missing" in p for p in problems)
    assert not (corpus / "github" / "c").exists()      # nothing copied when anything is wrong


def test_added_files_are_copied_into_the_corpus(tmp_path):
    adds, corpus = tmp_path / "adds", tmp_path / "corpus"
    onto_dir(adds, "c", b"C")
    (corpus / "github").mkdir(parents=True)

    assert ph.add_files(adds, corpus, [mrow("c", content_sha256=hashlib.sha256(b"C").hexdigest())]) == []

    assert (corpus / "github" / "c" / "patterns" / "p.owl").read_bytes() == b"pattern"


def test_zip_tree_writes_the_layout_the_archive_uses(tmp_path):
    root = tmp_path / "corpus"
    onto_dir(root, "c", b"C")

    ph.zip_tree(root, "corpus", tmp_path / "corpus.zip")

    names = zipfile.ZipFile(tmp_path / "corpus.zip").namelist()
    assert names == ["corpus/", "corpus/github/", "corpus/github/c/", "corpus/github/c/c.owl",
                     "corpus/github/c/patterns/", "corpus/github/c/patterns/p.owl"]


# --------------------------------------------------------- the real release

REL = Path(__file__).resolve().parents[2] / "release-iri"


PENDING = "TODO"     # a version being prepared: its Zenodo draft, and so its DOI, do not exist yet


@pytest.mark.skipif(not (REL / "history.csv").is_file(), reason="release not checked out")
def test_the_recorded_history_matches_the_current_release():
    history = ph.read_csv(REL / "history.csv")
    last = history[-1]
    archive = json.loads((REL / "archive.json").read_text(encoding="utf-8"))
    rows = ph.read_csv(REL / "MANIFEST.csv")

    if any(PENDING in last[c] for c in ("date", "zenodo_record", "doi")):
        # A major version is written down by hand before its Zenodo draft
        # exists: archive.json still names the version before it, and
        # release.yml refuses the tag until both are filled in.
        assert last["tag"] == f"v{last['version']}" != archive["release_tag"]
        assert history[-2]["tag"] == archive["release_tag"]
        assert history[-2]["zenodo_record"] == archive["zenodo_record"]
    else:
        assert last["tag"] == archive["release_tag"]
        assert last["zenodo_record"] == archive["zenodo_record"]
    assert int(last["discovered"]) == len(rows)
    assert int(last["kept"]) == sum(1 for r in rows if not r["drop_reason"])
    for s in ph.read_csv(REL / "dataset_statistics.csv"):
        assert int(last[f"{s['dataset']}_ontologies"]) == int(s["n_ontologies"])
        assert int(last[f"{s['dataset']}_pairs"]) == int(s["n_pairs"])


# ------------------------------------------------------- the build environment
#
# Decision D1 (14 Dec 2026): every gate, audit and twin step runs with a
# libexpat before 2.11.0. From 2.11.0 on, libexpat reads RDF/XML names (XML 1.0
# Fifth Edition) that earlier versions reject, so one file of v2.0.0 (NHK) would
# parse and no longer be G1. With html5rdf importable, rdflib rewrites rdf:HTML
# literals, so the twin's bytes differ. CI pins python-version 3.11.18, which
# bundles libexpat 2.9.0, records the versions in the job summary and stops
# before it gates or hashes in another environment.

REPO = Path(__file__).resolve().parents[2]
PINNED = {"python": "3.11.18", "rdflib": "7.6.0", "pyparsing": "3.0.9", "libexpat": "2.9.0",
          "html5rdf": ""}


def test_a_libexpat_from_2_11_on_is_refused():
    for version, refused in (("2.4.7", False), ("2.9.0", False), ("2.10.9", False),
                             ("2.11.0", True), ("2.11.1", True), ("3.0.0", True)):
        problems = ph.environment_problems({**PINNED, "libexpat": version})
        assert bool(problems) == refused, version
    (problem,) = ph.environment_problems({**PINNED, "libexpat": "2.11.0"})
    assert "libexpat 2.11.0" in problem and "3.11.18" in problem


def test_a_libexpat_version_that_is_not_three_numbers_is_refused():
    # () >= (2, 11, 0) is False: a version the guard could not read passed it
    for version in ("", "2.9", "unknown", "2.9.x", "2.9.0.1"):
        problems = ph.environment_problems({**PINNED, "libexpat": version})

        assert len(problems) == 1, version
        assert f"libexpat {version!r}" in problems[0] and "three numbers" in problems[0]


def test_another_python_than_the_pinned_one_is_a_warning_not_an_error(tmp_path, monkeypatch, capsys):
    # the twin's README records the Python version and merge-hashed merges only
    # twins that record the same one, so a person should know; the gate and the
    # twin do not depend on it beyond libexpat, which is checked on its own
    env = {**PINNED, "python": "3.11.0"}

    assert ph.environment_problems(env) == []
    (warning,) = ph.environment_warnings(env)
    assert "Python 3.11.0" in warning and "3.11.18" in warning
    assert ph.environment_warnings(PINNED) == []

    summary = tmp_path / "summary.md"
    monkeypatch.setattr(ph, "build_environment", lambda: dict(env))
    capsys.readouterr()

    assert ph.main(["environment", "--summary", str(summary)]) == 0

    out = capsys.readouterr().out
    assert out.count("::warning::") == 1 and "::error::" not in out
    assert warning in summary.read_text(encoding="utf-8")


def test_an_importable_html5rdf_is_refused():
    (problem,) = ph.environment_problems({**PINNED, "html5rdf": "1.2.1"})

    assert "html5rdf 1.2.1" in problem and "rdf:HTML" in problem


def test_the_installed_rdflib_and_pyparsing_are_the_pinned_ones():
    pins = ph.read_pins(REPO / "pipeline" / "requirements-reproduce.txt")

    assert pins == {"rdflib": "7.6.0", "pyparsing": "3.0.9"}
    assert ph.environment_problems(PINNED, pins) == []
    (problem,) = ph.environment_problems({**PINNED, "rdflib": "7.5.0"}, pins)
    assert "rdflib 7.5.0" in problem and "7.6.0" in problem


def test_the_environment_record_is_this_pythons():
    import platform
    import pyexpat

    import rdflib

    env = ph.build_environment()

    assert env["python"] == platform.python_version()
    assert env["libexpat"] == pyexpat.EXPAT_VERSION.removeprefix("expat_")
    assert env["rdflib"] == rdflib.__version__


def test_the_environment_command_records_the_versions_and_stops_another_environment(
        tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(ph, "build_environment", lambda: dict(PINNED))
    pins = str(REPO / "pipeline" / "requirements-reproduce.txt")

    assert ph.main(["environment", "--pins", pins, "--summary", str(summary)]) == 0

    text = summary.read_text(encoding="utf-8")
    for s in ("Python 3.11.18", "libexpat 2.9.0", "rdflib 7.6.0", "pyparsing 3.0.9",
              "html5rdf: not importable"):
        assert s in text, s
    capsys.readouterr()
    monkeypatch.setattr(ph, "build_environment",
                        lambda: {**PINNED, "libexpat": "2.11.0", "html5rdf": "1.2.1"})

    assert ph.main(["environment", "--pins", pins, "--summary", str(summary)]) == 1

    assert capsys.readouterr().out.count("::error::") == 2
    assert "libexpat 2.11.0" in summary.read_text(encoding="utf-8")


# ------------------------------------------- additions a licence keeps out of the twin
#
# Hashing adapts a file. A file whose licence allows no adaptations (CC BY-ND,
# CC BY-NC-ND) stays in the corpus unchanged and is left out of the twin, which
# lists it in licence_exclusions.csv. An addition's licence is known at publish
# time from the provenance.csv the harvest built (build_provenance.py
# --harvest-added). Decision D5 (14 Dec 2026, a conservative rule): a file is
# left out when its recorded licence (license_spdx: its repository's, or else
# the one the file states) OR its own licence statement (license_in_file)
# allows no adaptations. On v2.0.0 that is 15 files: the 13 CC BY-ND 3.0 files
# and the two fair-workflows files that state CC BY-NC-ND 3.0 in a repository
# under CC BY 4.0. An addition whose licence is not known there stops the
# publication rather than have a no-derivatives file hashed.

def prov(oid, spdx, source="github_repository", in_file=""):
    return {"dataset": "github", "ontology_id": oid, "license_spdx": spdx,
            "license_source": source, "license_in_file": in_file}


def added_row(oid, name=None):
    return mrow(oid, path=f"github/{oid}/{name or oid + '.owl'}")


def test_no_derivatives_is_read_from_spdx_ids_urls_and_names():
    for value in ("CC-BY-ND-3.0", "CC-BY-NC-ND-4.0", "CC-BY-NC-ND-3.0-IGO",
                  "https://creativecommons.org/licenses/by-nd/4.0/",
                  "http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0",
                  "Creative Commons Attribution-NoDerivatives 4.0 International",
                  "http://creativecommons.org/licenses/by-nd-nc/1.0/"):
        assert ph.no_adaptations(value), value
    for value in ("CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC0-1.0",
                  "GPL-3.0", "Apache-2.0", "NONE", "NOASSERTION", "",
                  "https://creativecommons.org/licenses/by-nc/4.0/"):
        assert not ph.no_adaptations(value), value


def test_an_addition_whose_licence_allows_no_adaptations_is_left_out_of_the_twin():
    added = [added_row("b"), added_row("a", "a.ttl"), added_row("Q"), added_row("d"),
             added_row("e")]
    provenance = [prov("a", "CC-BY-ND-3.0", "file_header", "CC-BY-ND-3.0"),
                  prov("b", "CC-BY-NC-ND-4.0"), prov("Q", "CC-BY-4.0"),
                  prov("d", "NONE", "none_found"),
                  prov("e", "NOASSERTION", "github_repository_unrecognised")]

    rows, problems = ph.licence_exclusions(added, provenance)

    assert problems == []
    assert rows == [   # the twin's order: path components compared as strings
        {"path": "github/a/a.ttl", "licence": "CC-BY-ND-3.0",
         "reason": "the licence allows no adaptations, and hashing adapts the file"},
        {"path": "github/b/b.owl", "licence": "CC-BY-NC-ND-4.0",
         "reason": "the licence allows no adaptations, and hashing adapts the file"}]


STATED_ND = "http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0"
IN_FILE = "the file's own licence statement allows no adaptations, and hashing adapts the file"


def test_a_file_whose_own_statement_allows_no_adaptations_is_left_out_too():
    # license_spdx is the repository's licence when it has one. Two files of
    # v2.0.0 (github/fair-workflows_openpredict_plex_tbox_0.1.1 and 0.1.2) state
    # CC BY-NC-ND 3.0 in a repository under CC BY 4.0: the file's own statement
    # decides (D5), and the row gives that statement as recorded
    added = [added_row("a"), added_row("b"), added_row("c"), added_row("d")]
    provenance = [prov("a", "CC-BY-4.0", in_file=STATED_ND),
                  prov("b", "CC-BY-4.0", in_file="CC-BY-4.0"),
                  prov("c", "MIT", in_file=""),                  # an empty column states nothing
                  prov("d", "NONE", "none_found", in_file=" ")]

    assert ph.NO_ADAPTATIONS_IN_FILE == IN_FILE
    assert ph.licence_exclusions(added, provenance) == (
        [{"path": "github/a/a.owl", "licence": STATED_ND, "reason": IN_FILE}], [])


def test_a_file_both_licences_leave_out_is_listed_once_with_its_recorded_licence():
    added = [added_row("a"), added_row("b")]
    provenance = [prov("a", "CC-BY-ND-3.0", "file_header", "CC-BY-ND-3.0"),
                  prov("b", "CC-BY-NC-ND-4.0", in_file=STATED_ND)]

    rows, problems = ph.licence_exclusions(added, provenance)

    assert problems == []
    assert rows == [{"path": "github/a/a.owl", "licence": "CC-BY-ND-3.0", "reason": ph.NO_ADAPTATIONS},
                    {"path": "github/b/b.owl", "licence": "CC-BY-NC-ND-4.0", "reason": ph.NO_ADAPTATIONS}]


def test_the_rows_of_both_kinds_follow_the_twins_order():
    # path components compared as strings, as hash_corpus.rdf_files lists
    # files: "Q" before "a", and "d" before "d-x" although "-" sorts before "/"
    added = [added_row("d-x"), added_row("a"), added_row("Q"), added_row("d"), added_row("m")]
    provenance = [prov("d-x", "CC-BY-ND-3.0"), prov("a", "Apache-2.0", in_file=STATED_ND),
                  prov("Q", "CC-BY-NC-ND-4.0"), prov("d", "MIT", in_file="CC BY-ND 4.0"),
                  prov("m", "MIT")]

    rows, problems = ph.licence_exclusions(added, provenance)

    assert problems == []
    assert [(r["path"], r["reason"]) for r in rows] == [
        ("github/Q/Q.owl", ph.NO_ADAPTATIONS), ("github/a/a.owl", IN_FILE),
        ("github/d/d.owl", IN_FILE), ("github/d-x/d-x.owl", ph.NO_ADAPTATIONS)]


def test_an_unknown_licence_stops_the_publication_whatever_the_file_states():
    added = [added_row("a"), added_row("b")]
    provenance = [prov("a", "", in_file=STATED_ND),
                  prov("b", "NOASSERTION", "github_repository_not_fetched", in_file=STATED_ND)]

    rows, problems = ph.licence_exclusions(added, provenance)

    assert [p.split(":")[0] for p in problems] == ["github/a", "github/b"]
    assert rows == []


def test_an_addition_whose_licence_is_not_known_stops_the_publication():
    added = [added_row("a"), added_row("b"), added_row("c")]
    provenance = [prov("a", "NOASSERTION", "github_repository_not_fetched"), prov("b", "")]

    rows, problems = ph.licence_exclusions(added, provenance)

    assert len(problems) == 3
    assert [p.split(":")[0] for p in problems] == ["github/a", "github/b", "github/c"]
    assert "github_repository_not_fetched" in problems[0]


def test_an_addition_without_a_file_needs_no_licence():
    no_file = mrow("a", path="github/a", content_sha256="", drop_reason="G1_parse:no_file")

    assert ph.licence_exclusions([no_file], []) == ([], [])


def test_the_exclusions_command_writes_the_list_hash_corpus_reads(tmp_path, capsys):
    import hash_corpus

    added, provenance, out = tmp_path / "added.csv", tmp_path / "provenance.csv", tmp_path / "ex.csv"
    write(added, [added_row("b"), added_row("a")], COLS)
    write(provenance, [prov("a", "CC-BY-ND-3.0"), prov("b", "MIT")], list(prov("a", "")))
    cli = ["exclusions", "--added", str(added), "--provenance", str(provenance), "--out", str(out)]

    assert ph.main(cli) == 0

    data = out.read_bytes()
    assert data.startswith(b"path,licence,reason\n") and b"\r\n" not in data
    assert hash_corpus.read_exclusions(out) == [
        {"path": "github/a/a.owl", "licence": "CC-BY-ND-3.0",
         "reason": "the licence allows no adaptations, and hashing adapts the file"}]
    out.unlink()
    write(provenance, [prov("a", "CC-BY-ND-3.0")], list(prov("a", "")))
    capsys.readouterr()

    assert ph.main(cli) == 1                              # b's licence is not known

    assert not out.exists()
    assert "::error::github/b" in capsys.readouterr().out


def test_the_exclusions_command_lists_a_file_left_out_for_its_own_statement(tmp_path, capsys):
    added, provenance = tmp_path / "added.csv", tmp_path / "provenance.csv"
    out, summary = tmp_path / "ex.csv", tmp_path / "summary.md"
    write(added, [added_row("a"), added_row("b"), added_row("c")], COLS)
    write(provenance, [prov("a", "CC-BY-4.0", in_file=STATED_ND), prov("b", "MIT"),
                       prov("c", "CC-BY-ND-3.0")], list(prov("a", "")))

    assert ph.main(["exclusions", "--added", str(added), "--provenance", str(provenance),
                    "--out", str(out), "--summary", str(summary)]) == 0

    assert out.read_bytes() == (
        b"path,licence,reason\n"
        b"github/a/a.owl,http://rdflicense.appspot.com/rdflicense/cc-by-nc-nd3.0,"
        b"\"the file's own licence statement allows no adaptations, and hashing adapts the file\"\n"
        b"github/c/c.owl,CC-BY-ND-3.0,"
        b"\"the licence allows no adaptations, and hashing adapts the file\"\n")
    assert "::warning::" not in capsys.readouterr().out   # the rule now covers such a file
    text = summary.read_text(encoding="utf-8")
    assert "2 of 3 " in text and "github/b/b.owl" not in text
    assert f"`github/a/a.owl`: {STATED_ND}, the file's own statement" in text
    assert "`github/c/c.owl`: CC-BY-ND-3.0\n" in text


def test_the_exclusions_command_takes_a_release_manifest(tmp_path):
    # the server lists v2.0.0's exclusions with this command, its additions
    # being every row of release-iri/MANIFEST.csv: merge_harvest.py's added.csv
    # has MANIFEST.csv's columns, and a row without a file has nothing to hash
    manifest, provenance, out = tmp_path / "MANIFEST.csv", tmp_path / "provenance.csv", tmp_path / "ex.csv"
    write(manifest, [added_row("b"), mrow("n", path="github/n", content_sha256=""),
                     added_row("a"), mrow("o", dataset="OBO", path="OBO/o/o.owl")], COLS)
    write(provenance, [prov("a", "CC-BY-ND-3.0"), prov("b", "MIT", in_file=STATED_ND),
                       {**prov("o", "CC-BY-4.0", "file_header", "CC-BY-4.0"), "dataset": "OBO"}],
          list(prov("a", "")))

    assert ph.main(["exclusions", "--added", str(manifest), "--provenance", str(provenance),
                    "--out", str(out)]) == 0

    assert [(r["path"], r["reason"]) for r in hc.read_exclusions(out)] == [
        ("github/a/a.owl", ph.NO_ADAPTATIONS), ("github/b/b.owl", IN_FILE)]


def test_an_addition_whose_licence_was_not_determined_is_hashed_and_named(tmp_path, capsys):
    # build_provenance.py records NOASSERTION when it cannot determine the
    # licence: the repository's licence is one GitHub does not recognise, the
    # file states one that maps to no SPDX id, or the repository is gone. The
    # rule cannot tell whether such a licence allows adaptations; the file is
    # hashed, as v2.0.0 hashes such files, and named for a person to look at.
    added, provenance = tmp_path / "added.csv", tmp_path / "provenance.csv"
    out, summary = tmp_path / "ex.csv", tmp_path / "summary.md"
    write(added, [added_row(o) for o in ("a", "b", "c", "d", "e")], COLS)
    write(provenance, [prov("a", "NOASSERTION", "github_repository_unrecognised"),
                       prov("b", "NOASSERTION", "file_header", in_file="Private"),
                       prov("c", "NONE", "none_found"),
                       prov("d", "NOASSERTION", "file_header", in_file=STATED_ND),   # left out
                       prov("e", "MIT")], list(prov("a", "")))

    assert ph.main(["exclusions", "--added", str(added), "--provenance", str(provenance),
                    "--out", str(out), "--summary", str(summary)]) == 0

    assert [r["path"] for r in hc.read_exclusions(out)] == ["github/d/d.owl"]
    warnings = [line for line in capsys.readouterr().out.splitlines() if "::warning::" in line]
    assert len(warnings) == 1
    assert warnings[0].startswith("::warning::2 file(s)") and "NOASSERTION" in warnings[0]
    text = summary.read_text(encoding="utf-8")
    assert "`github/a/a.owl`: github_repository_unrecognised" in text
    assert "`github/b/b.owl`: file_header, the file states Private" in text
    for other in ("github/c/c.owl", "github/e/e.owl"):
        assert other not in text


# ------------------------------------------------ merging the twin of the additions
#
# The quarterly additions are hashed on their own (hash_corpus.py on the added
# files) and merged into the archived twin. The merged twin must be the twin of
# the merged corpus: the files of both, each side table (format_map.csv,
# hash_failures.csv, licence_exclusions.csv, dropped_statements.csv) holding
# the rows of both in the twin's order -- path components compared as strings,
# as hash_corpus.rdf_files lists files -- and a README whose counts describe
# the whole tree. The README records the environment the files were built in
# (D1), so twins built in other environments are not merged.

import hash_corpus as hc  # noqa: E402
from build_release import longpath  # noqa: E402

TTL = ("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
       "<http://ex.org/{0}> a owl:Ontology .\n<http://ex.org/{0}#X> a owl:Class .\n")
CPANN_TTL = ("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
             "@prefix cp: <http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#> .\n"
             '<http://ex.org/{0}> a owl:Ontology ; cp:hasIntent "to model roles" .\n'
             "<http://ex.org/{0}#X> a owl:Class ;\n"
             '  <http://www.w3.org/2000/01/rdf-schema#comment> "see OntologyDesignPatterns.org" .\n')
NOT_RDF_TTL = ("@prefix ex: <http://ex.org/o#> .\n@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
               'ex:A a ex:B .\n"2026-05-22"^^xsd:date a xsd:date .\n')
BROKEN_XML = ('<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
              '<rdf:Description rdf:about="x">\n</rdf:RDF>\n')
OLD = {"OBO/o/o.ttl": TTL.format("o"),
       "github/a/a.ttl": TTL.format("a"),
       "github/a/patterns/p.ttl": CPANN_TTL.format("p"),      # cpann, and ODP named in a literal
       "github/c/c.owl": BROKEN_XML,                          # cannot be parsed
       "github/d/d.ttl": NOT_RDF_TTL,                         # not_rdf
       "github/nd/nd.ttl": TTL.format("nd")}                  # left out for its licence
NEW = {"github/Q/Q.ttl": CPANN_TTL.format("Q"),               # upper case: before a
       "github/b/b.owl": BROKEN_XML,
       "github/b/patterns/p.ttl": TTL.format("bp"),
       "github/d-x/d-x.ttl": NOT_RDF_TTL,     # "-" sorts before "/", but "d" before "d-x"
       "github/nd2/nd2.ttl": TTL.format("nd2"),
       "noOBO/n/n.ttl": TTL.format("n")}
EX_OLD = [{"path": "github/nd/nd.ttl", "licence": "CC-BY-ND-3.0", "reason": ph.NO_ADAPTATIONS}]
EX_NEW = [{"path": "github/nd2/nd2.ttl", "licence": "CC-BY-NC-ND-4.0", "reason": ph.NO_ADAPTATIONS}]


@pytest.fixture
def any_environment(monkeypatch):
    # hash_corpus.main() refuses an environment with html5rdf, which the
    # Python running these tests may have
    monkeypatch.setattr(hc, "environment_problems", lambda: [])


def twin(root: Path, files: dict, excluded: list, monkeypatch) -> Path:
    """hash_corpus.py's twin of ``files`` (root/corpus -> root/corpus-hashed)."""
    import sys
    corpus = root / "corpus"
    for rel, text in files.items():
        f = corpus.joinpath(*rel.split("/"))
        os.makedirs(longpath(f.parent), exist_ok=True)       # paths past 260 characters too
        with open(longpath(f), "w", encoding="utf-8") as fh:
            fh.write(text)
    ex = root / "exclude.csv"
    write(ex, excluded, ph.EXCLUSION_COLUMNS)
    monkeypatch.setattr(sys, "argv", ["hash_corpus.py", "--corpus", str(corpus),
                                      "--out", str(root / "corpus-hashed"), "--exclude", str(ex)])
    hc.main()
    return root / "corpus-hashed"


def tree(root: Path) -> dict:
    base = Path(longpath(root))     # a plain walk misses paths past 260 characters on Windows
    return {p.relative_to(base).as_posix(): p.read_bytes()
            for p in sorted(base.rglob("*")) if p.is_file()}


def test_merging_the_twin_of_the_additions_gives_the_twin_of_the_whole_corpus(
        tmp_path, monkeypatch, any_environment):
    old = twin(tmp_path / "old", OLD, EX_OLD, monkeypatch)
    new = twin(tmp_path / "new", NEW, EX_NEW, monkeypatch)
    whole = twin(tmp_path / "whole", {**OLD, **NEW}, EX_OLD + EX_NEW, monkeypatch)
    before = tree(old)
    for name in ("format_map.csv", "hash_failures.csv", "licence_exclusions.csv",
                 "dropped_statements.csv"):
        assert name in before and name in tree(new), name

    ph.merge_hashed(new, old)

    after = tree(old)
    assert after == tree(whole)
    assert after["README.md"] != before["README.md"]
    for name in ("format_map.csv", "hash_failures.csv", "dropped_statements.csv"):
        kept = after[name].decode("utf-8").splitlines()
        assert all(line in kept for line in before[name].decode("utf-8").splitlines()), name


PATH_COLUMNS = {"format_map.csv": ("file_hashed", "file_plain"), "hash_failures.csv": ("file",),
                "licence_exclusions.csv": ("path",), "dropped_statements.csv": ("file",)}


def windows_style(root: Path) -> None:
    """Rewrite a twin's side tables as a twin written on Windows by other code
    holds them (the archived format_map.csv up to v1.4.0 did): backslashes in
    the columns that name a file, CRLF line ends."""
    for name, cols in PATH_COLUMNS.items():
        with (root / name).open(encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            header, rows = rd.fieldnames, list(rd)
        for r in rows:
            for c in cols:
                r[c] = r[c].replace("/", "\\")
        with (root / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, header, lineterminator="\r\n")
            w.writeheader()
            w.writerows(rows)


@pytest.mark.parametrize("rewritten", [("old",), ("new",), ("old", "new")])
def test_the_merged_side_tables_name_files_with_forward_slashes(
        tmp_path, monkeypatch, any_environment, rewritten):
    # release-iri/validate_release.py reads a backslash as a slash, so it
    # would not notice a merge that kept them
    twins = {"old": twin(tmp_path / "old", OLD, EX_OLD, monkeypatch),
             "new": twin(tmp_path / "new", NEW, EX_NEW, monkeypatch)}
    whole = twin(tmp_path / "whole", {**OLD, **NEW}, EX_OLD + EX_NEW, monkeypatch)
    for which in rewritten:
        windows_style(twins[which])
        assert b"\\" in (twins[which] / "format_map.csv").read_bytes()

    ph.merge_hashed(twins["new"], twins["old"])

    merged = tree(twins["old"])
    assert merged == tree(whole)
    for name in PATH_COLUMNS:
        assert b"\\" not in merged[name] and b"\r\n" not in merged[name], name


def test_the_environment_a_twin_records_is_read_back():
    for html5rdf in ("", "1.2.1"):
        env = {**PINNED, "html5rdf": html5rdf}
        text = hc.readme("corpus-hashed", "corpus", n_hashed=1, n_files=1, n_statements=1,
                         n_failed=0, excluded=[], dropped={}, n_odp=0, largest=1, env=env)

        assert ph.readme_environment(text) == env
    assert ph.readme_environment("# corpus-hashed\n\nThis tree was built with rdflib 7.6.0.\n") is None


def test_twins_built_in_other_environments_are_not_merged(tmp_path, monkeypatch, any_environment):
    old = twin(tmp_path / "old", OLD, EX_OLD, monkeypatch)
    real = hc.build_environment()
    monkeypatch.setattr(hc, "build_environment", lambda: {**real, "libexpat": "2.11.0"})
    new = twin(tmp_path / "new", NEW, EX_NEW, monkeypatch)
    before = tree(old)

    with pytest.raises(ph.TwinMergeError, match="libexpat 2.11.0"):
        ph.merge_hashed(new, old)

    assert tree(old) == before


def test_a_twin_that_does_not_record_its_environment_is_not_merged(
        tmp_path, monkeypatch, any_environment):
    # the twins up to v1.4.0 recorded rdflib's version only
    old = twin(tmp_path / "old", OLD, EX_OLD, monkeypatch)
    new = twin(tmp_path / "new", NEW, EX_NEW, monkeypatch)
    (old / "README.md").write_text("# corpus-hashed\n\nThis tree was built with rdflib 7.6.0.\n",
                                   encoding="utf-8")
    before = tree(old)

    with pytest.raises(ph.TwinMergeError, match="environment"):
        ph.merge_hashed(new, old)

    assert tree(old) == before


# Windows without LongPathsEnabled (this laptop): pathlib's is_file() and
# exists() are False for a path of 260 characters or more, so a plain walk left
# such files out of the merge, its clash check and the README's counts without
# an error. corpus-hashed/<source>/<id>/<id>.nt repeats the corpus's longest
# ids (about 100 characters) and gets that long; CI merges on Linux.
LONG = "l" * 110


def test_a_twin_with_paths_past_260_characters_is_merged_whole(tmp_path, monkeypatch,
                                                                any_environment):
    added = {**NEW, f"github/{LONG}/{LONG}.ttl": CPANN_TTL.format("long"),
             f"github/{LONG}/patterns/p.ttl": TTL.format("lp")}
    old = twin(tmp_path / "old", OLD, EX_OLD, monkeypatch)
    new = twin(tmp_path / "new", added, EX_NEW, monkeypatch)
    whole = twin(tmp_path / "whole", {**OLD, **added}, EX_OLD + EX_NEW, monkeypatch)
    assert len(str((old / "github" / LONG / f"{LONG}.nt").absolute())) >= 260
    assert f"github/{LONG}/{LONG}.nt" in tree(whole)

    ph.merge_hashed(new, old)

    assert tree(old) == tree(whole)


def test_a_long_path_already_in_the_twin_is_refused(tmp_path, monkeypatch, any_environment):
    old = twin(tmp_path / "old", {**OLD, f"github/{LONG}/{LONG}.ttl": TTL.format("long")},
               EX_OLD, monkeypatch)
    new = twin(tmp_path / "new", {**NEW, f"github/{LONG}/{LONG}.ttl": TTL.format("long2")},
               EX_NEW, monkeypatch)
    before = tree(old)

    with pytest.raises(ph.TwinMergeError, match=f"in the archived twin already: github/{LONG}/"):
        ph.merge_hashed(new, old)

    assert tree(old) == before


def test_zip_tree_packs_files_past_260_characters(tmp_path):
    # the same walk: zip_tree left such a file out of the archive, no error
    root = tmp_path / "corpus-hashed"
    names = ("README.md", f"github/{LONG}/{LONG}.nt")
    for rel in names:
        f = root.joinpath(*rel.split("/"))
        os.makedirs(longpath(f.parent), exist_ok=True)
        with open(longpath(f), "w", encoding="utf-8") as fh:
            fh.write(rel)
    assert len(str(root.joinpath(*names[1].split("/")).absolute())) >= 260

    ph.zip_tree(root, "corpus-hashed", tmp_path / "t.zip")

    with zipfile.ZipFile(tmp_path / "t.zip") as zf:
        assert zf.namelist() == ["corpus-hashed/", "corpus-hashed/README.md", "corpus-hashed/github/",
                                 f"corpus-hashed/github/{LONG}/", f"corpus-hashed/{names[1]}"]
        assert zf.read(f"corpus-hashed/{names[1]}") == names[1].encode("utf-8")


def test_a_file_already_in_the_twin_is_refused_before_anything_is_written(
        tmp_path, monkeypatch, capsys, any_environment):
    old = twin(tmp_path / "old", OLD, EX_OLD, monkeypatch)
    new = twin(tmp_path / "new", {**NEW, "github/a/a.ttl": TTL.format("a2")}, EX_NEW, monkeypatch)
    before = tree(old)
    capsys.readouterr()

    assert ph.main(["merge-hashed", "--new", str(new), "--into", str(old)]) == 1

    out = capsys.readouterr().out
    assert "::error::" in out and "github/a/a.nt" in out
    assert tree(old) == before
    with pytest.raises(ph.TwinMergeError, match="github/a/a"):
        ph.merge_hashed(new, old)


def fake_record(wrong_md5=()):
    """A Zenodo record with corpus.zip and corpus-hashed.zip for fetch(): its
    ``get`` and the calls made to it."""
    zips = {}
    for key in ph.ARCHIVE_FILES:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"{key[:-4]}/a.txt", "a")
        zips[key] = buf.getvalue()
    calls = []

    class Answer:
        status_code = 200

        def __init__(self, meta=None, body=b""):
            self.meta, self.body = meta, body

        def raise_for_status(self):
            pass

        def json(self):
            return self.meta

        def iter_content(self, n):
            yield self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def get(url, **kw):
        calls.append((url, kw))
        if url.endswith("/api/records/42"):
            return Answer(meta={"files": [
                {"key": k, "links": {"self": f"https://zenodo.example/files/{k}"},
                 "checksum": "md5:" + ("0" * 32 if k in wrong_md5 else hashlib.md5(b).hexdigest())}
                for k, b in zips.items()]})
        return Answer(body=zips[url.rsplit("/", 1)[1]])

    return get, calls


def test_fetch_names_the_client(tmp_path):
    # the archived corpus is read anonymously from Zenodo, which may block generic
    # User-Agents such as python-requests' default (see test_zenodo_publish.py)
    get, calls = fake_record()

    got = ph.fetch("42", tmp_path / "out", get=get)

    assert sorted(got) == sorted(ph.ARCHIVE_FILES)
    assert (tmp_path / "out" / "corpus-hashed" / "a.txt").is_file()
    agents = [kw.get("headers", {}).get("User-Agent", "") for _, kw in calls]
    assert len(agents) == 3
    assert all(a.startswith("ODP-Reuse-release/") for a in agents), agents
    assert set(agents) == {zenodo_publish.USER_AGENT}


def test_fetch_stops_on_a_wrong_md5(tmp_path):
    # a corrupted or substituted archive is never unpacked
    get, calls = fake_record(wrong_md5=("corpus.zip",))

    with pytest.raises(ValueError, match="md5"):
        ph.fetch("42", tmp_path / "out", get=get)

    assert not (tmp_path / "out" / "corpus").exists()
    assert {kw.get("headers", {}).get("User-Agent") for _, kw in calls} == {zenodo_publish.USER_AGENT}



class _Answer:
    def __init__(self, status=200, meta=None):
        self.status_code, self.meta, self.text = status, meta or {}, ""

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.meta


def test_record_files_retries_a_flaky_zenodo():
    # a connection error and a 503 are retried (10 s, then 30 s), then the answer counts
    import requests
    answers = [requests.ConnectionError("x"), _Answer(503),
               _Answer(200, {"files": [{"key": "corpus.zip", "size": 5}]})]
    slept = []

    def get(url, **kw):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    assert ph.record_files("42", get, sleep=slept.append) == {
        "corpus.zip": {"size": 5, "md5": "", "url": ""}}
    assert slept == [10, 30]


def test_record_files_does_not_retry_a_missing_record():
    import requests
    calls = []

    def get(url, **kw):
        calls.append(url)
        return _Answer(404)

    with pytest.raises(requests.HTTPError):
        ph.record_files("42", get, sleep=lambda s: None)
    assert len(calls) == 1
