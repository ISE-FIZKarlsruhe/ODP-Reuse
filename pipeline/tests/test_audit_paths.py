"""An audit row never names a file by its absolute location.

When a re-check raises, audit_filters.py and merge_harvest.py write the exception
into the row's evidence ("audit error: ..."). An OSError quotes the file's path,
as a repr, so on Windows with its backslashes doubled. The audit tables are
published, and from v2.0.0 on every other path in them is relative to the
corpus (<dataset>/<ontology_id>/<file>), so the error must be too.
"""
import csv
import sys
from pathlib import Path

import pytest

import audit_filters
import merge_harvest

COLUMNS = ["ontology_id", "dataset", "path", "drop_reason", "duplicate_of",
           "n_entities_wide", "n_pattern_files", "n_own_entities", "self_match_reason"]


def g2_row() -> dict:
    return {"ontology_id": "o", "dataset": "github", "path": "github/o/o.ttl",
            "drop_reason": "G2_pattern_copy:identical_file", "duplicate_of": "",
            "n_entities_wide": "2", "n_pattern_files": "1", "n_own_entities": "0",
            "self_match_reason": "identical_file"}


def corpus(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "root"
    d = root / "github_dataset" / "o"
    (d / "patterns").mkdir(parents=True)
    (d / "o.ttl").write_text("<http://ex.org/a> a <http://ex.org/B> .\n", encoding="utf-8")
    return root, d


def raising(rule, d, r, keeper_dir, min_own_entities):
    # what an unreadable pattern file raises: the path is quoted as a repr
    raise PermissionError(13, "Permission denied", str(Path(d) / "patterns" / "x.owl"))


def no_machine_path(text: str, tmp_path: Path) -> None:
    for spelling in (str(tmp_path), tmp_path.as_posix(), str(tmp_path).replace("\\", "\\\\")):
        assert spelling not in text, text
    assert "github_dataset" not in text, text


def test_an_audit_error_names_the_file_by_its_place_in_the_corpus(tmp_path, monkeypatch):
    root, _ = corpus(tmp_path)
    man = tmp_path / "MANIFEST.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerow(g2_row())
    out = tmp_path / "audit"
    monkeypatch.setattr(audit_filters, "verify_removal", raising)
    monkeypatch.setattr(sys, "argv", ["audit_filters.py", "--manifest", str(man),
                                      "--data-root", str(root), "--out", str(out)])

    audit_filters.main()

    with (out / "removed_G2_pattern_copy.csv").open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert row["verified"] == "DISPUTED"
    assert row["evidence"].startswith("audit error: PermissionError")
    assert "github/o/patterns/x.owl" in row["evidence"]
    no_machine_path(row["evidence"], tmp_path)


def test_a_harvest_audit_error_names_the_file_by_its_place_in_the_corpus(tmp_path, monkeypatch):
    root, _ = corpus(tmp_path)
    monkeypatch.setattr(audit_filters, "verify_removal", raising)

    out = merge_harvest.audit_additions([g2_row()], [], root)

    row = out["G2_pattern_copy"][0]
    assert row["verified"] == "DISPUTED"
    assert "github/o/patterns/x.owl" in row["evidence"]
    no_machine_path(row["evidence"], tmp_path)


# ---- the last resort, as parse_graph_format's: a location relative_location
# cannot foresee (another checkout, a resolved link) is not published either

@pytest.mark.parametrize("where, shown", [
    ("/elsewhere/github_dataset/o/patterns/x.owl", "github/o/patterns/x.owl"),
    ("D:\\elsewhere\\github_dataset\\o\\patterns\\x.owl", "github/o/patterns/x.owl"),
    ("\\\\example\\share\\github_dataset\\o\\o.ttl", "github/o/o.ttl"),
    ("/some where/github_dataset/o/patterns/x.owl", "github/o/patterns/x.owl"),
    ("/elsewhere/github_dataset/o", "github/o"),
])
def test_an_audit_error_quoting_the_folder_under_another_root_names_its_place(
        tmp_path, where, shown):
    _, d = corpus(tmp_path)

    ev = audit_filters.audit_error(PermissionError(13, "Permission denied", where), d, "github/o")

    assert ev == f"audit error: PermissionError: [Errno 13] Permission denied: '{shown}'"


@pytest.mark.parametrize("exc", [
    RuntimeError("dictionary changed size during iteration"),
    FileNotFoundError(2, "No such file or directory", "patterns/x.owl"),
])
def test_an_audit_error_without_a_machine_path_is_kept(tmp_path, exc):
    _, d = corpus(tmp_path)

    assert audit_filters.audit_error(exc, d, "github/o") == \
        f"audit error: {type(exc).__name__}: {exc}"


def test_an_audit_error_keeps_the_part_the_last_resort_reads(tmp_path):
    # its first 2000 characters, as parse_graph_format's: that bounds its time
    _, d = corpus(tmp_path)

    ev = audit_filters.audit_error(RuntimeError("x" * 3000), d, "github/o")

    assert ev == "audit error: " + ("RuntimeError: " + "x" * 3000)[:2000]
