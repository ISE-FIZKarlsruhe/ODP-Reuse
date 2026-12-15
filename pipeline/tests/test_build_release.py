"""build_release.py, run as a script: the tables and views it writes.

The release's files end their lines with LF: rebuild_release.py and
merge_harvest.py write every view with eol "\\n". build_release.main wrote
them with eol None, which gave the CSV files CRLF on every OS and README.md
and statistics.md the line end of the OS that ran it.
"""
import csv
import sys
from pathlib import Path

import build_release

PATTERN = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
<http://ex.org/p#A> a owl:Class .
<http://ex.org/p#B> a owl:Class .
"""
ONTOLOGY = PATTERN + "<http://ex.org/o#C> a owl:Class .\n"


def manifest(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["ontology_id", "dataset", "drop_reason", "n_pattern_files",
                                "n_entities_wide", "n_gt_patterns", "n_complete_patterns"],
                           lineterminator="\n")
        w.writeheader()
        w.writerow({"ontology_id": "o", "dataset": "github", "drop_reason": "",
                    "n_pattern_files": 1, "n_entities_wide": 3, "n_gt_patterns": 1,
                    "n_complete_patterns": 1})
    return path


def test_main_writes_every_table_and_view_with_lf(tmp_path, monkeypatch):
    onto = tmp_path / "data" / "github_dataset" / "o"
    (onto / "patterns").mkdir(parents=True)
    (onto / "o.ttl").write_text(ONTOLOGY, encoding="utf-8")
    (onto / "patterns" / "p.ttl").write_text(PATTERN, encoding="utf-8")
    out = tmp_path / "release"
    monkeypatch.setattr(sys, "argv", [
        "build_release.py", "--manifest", str(manifest(tmp_path / "MANIFEST.csv")),
        "--data-root", str(tmp_path / "data"), "--out", str(out),
        "--sources", "github", "--no-copy"])

    build_release.main()

    written = [out / "dataset_statistics.csv"] + sorted((out / "views").rglob("*.*"))
    assert {p.name for p in written} >= {"dataset_statistics.csv", "README.md", "statistics.md",
                                         "pairs.csv", "ontologies.csv", "statistics.csv",
                                         "top_patterns.csv"}
    assert all(b"\n" in p.read_bytes() for p in written)
    assert [p.relative_to(out).as_posix() for p in written if b"\r\n" in p.read_bytes()] == []
    pair, = csv.DictReader((out / "views" / "github-complete" / "pairs.csv")
                           .open(encoding="utf-8", newline=""))
    assert (pair["ontology_id"], pair["pattern"], pair["complete_reuse"]) == ("o", "p", "1")
