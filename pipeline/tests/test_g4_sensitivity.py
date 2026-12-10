"""g4_sensitivity.py prices the G4 threshold on any release, not on one release.

The released threshold is 1 own entity. The script checks that it can rebuild
the released kept count from MANIFEST.csv before it reports anything; the count
comes from the release's gate_summary.csv, not from a number written in the
code (v1.2.0's 501 made the script stop on every later release). Without
--pairs it scores the thresholds the release views cover (T >= 1); the band
file lists the kept ontologies that a threshold of 10 would drop.
"""
import csv
import sys

import pytest

import g4_sensitivity as g4

MANIFEST_COLUMNS = ["ontology_id", "dataset", "drop_reason", "n_own_entities", "n_entities_wide",
                    "n_gt_patterns", "n_complete_patterns"]
PAIR_COLUMNS = ["ontology_id", "ontology_dir", "pattern", "pattern_file", "n_pattern_entities",
                "n_reused_entities", "coverage_pct", "complete_reuse", "n_label_entities"]
SUMMARY_COLUMNS = ["dataset", "discovered", "dropped_G1_parse", "dropped_G2_pattern_copy",
                   "dropped_G3_duplicate", "dropped_G4_substantive", "dropped_G5_has_gt",
                   "dropped_G6_complete_reuse", "kept_reuse", "kept_complete_reuse"]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def m(oid, ds, drop, own, wide, gt, complete=0):
    return {"ontology_id": oid, "dataset": ds, "drop_reason": drop, "n_own_entities": own,
            "n_entities_wide": wide, "n_gt_patterns": gt, "n_complete_patterns": complete}


def release(tmp_path, kept_in_summary=3):
    rel = tmp_path / "release-iri"
    write_csv(rel / "MANIFEST.csv", MANIFEST_COLUMNS, [
        m("small", "github", "", 3, 5, 1),
        m("large", "github", "", 40, 60, 2, 1),
        m("paper", "noOBO", "", 12, 20, 1),
        m("stub", "github", "G4_substantive:own_entities=0<1", 0, 9, 1),
        m("copy", "github", "G2_pattern_copy:identical_file", 0, 9, 1),
        m("apart", "github", "G5_has_gt:no_pattern_overlap", 7, 7, 0),
    ])
    write_csv(rel / "gate_summary.csv", SUMMARY_COLUMNS, [
        {"dataset": "github", "discovered": 5, "kept_reuse": kept_in_summary - 1},
        {"dataset": "noOBO", "discovered": 1, "kept_reuse": 1},
    ])
    write_csv(rel / "views" / "github-reuse" / "pairs.csv", PAIR_COLUMNS, [
        {"ontology_id": "small", "pattern": "agentrole", "n_reused_entities": 2, "coverage_pct": 50.0},
        {"ontology_id": "large", "pattern": "agentrole", "n_reused_entities": 4, "coverage_pct": 100.0},
        {"ontology_id": "large", "pattern": "situation", "n_reused_entities": 1, "coverage_pct": 10.0},
    ])
    write_csv(rel / "views" / "noOBO-reuse" / "pairs.csv", PAIR_COLUMNS, [
        {"ontology_id": "paper", "pattern": "partof", "n_reused_entities": 2, "coverage_pct": 40.0},
    ])
    write_csv(rel / "views" / "OBO-reuse" / "pairs.csv", PAIR_COLUMNS, [])
    return rel


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["g4_sensitivity.py", *map(str, args)])
    g4.main()


def read(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def by_threshold(out):
    return {int(r["threshold"]): r for r in read(out / "g4_threshold_sensitivity.csv")}


def test_the_released_kept_count_comes_from_the_release_not_from_the_code(tmp_path, monkeypatch):
    rel = release(tmp_path)
    run(monkeypatch, "--manifest", rel / "MANIFEST.csv", "--out", tmp_path / "out")
    curve = by_threshold(tmp_path / "out")
    assert curve[1]["kept"] == "3"
    assert curve[1]["delta_vs_shipped"] == "0"
    assert curve[10]["kept"] == "2" and curve[10]["delta_vs_shipped"] == "-1"


def test_a_manifest_that_does_not_rebuild_its_gate_summary_fails_loudly(tmp_path, monkeypatch):
    rel = release(tmp_path, kept_in_summary=4)
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "--manifest", rel / "MANIFEST.csv", "--out", tmp_path / "out")
    assert "gate_summary.csv" in str(stop.value)
    assert not (tmp_path / "out" / "g4_threshold_sensitivity.csv").exists()


def test_without_pairs_the_release_views_score_the_thresholds_they_cover(tmp_path, monkeypatch):
    rel = release(tmp_path)
    run(monkeypatch, "--manifest", rel / "MANIFEST.csv", "--out", tmp_path / "out")
    curve = by_threshold(tmp_path / "out")
    assert curve[1]["pairs"] == "4"
    assert curve[1]["github_pairs"] == "3" and curve[1]["noOBO_pairs"] == "1"
    assert curve[1]["github_mean_patterns_per_onto"] == "1.5"
    assert curve[10]["pairs"] == "3"
    # T = 0 readmits ontologies the views do not hold: no pair count is claimed
    assert curve[0]["kept"] == "4"
    assert curve[0]["pairs"] == ""


def test_the_band_lists_the_kept_ontologies_a_threshold_of_ten_would_drop(tmp_path, monkeypatch):
    rel = release(tmp_path)
    run(monkeypatch, "--manifest", rel / "MANIFEST.csv", "--out", tmp_path / "out")
    band = read(tmp_path / "out" / "g4_band_1_to_9.csv")
    assert [r["ontology_id"] for r in band] == ["small"]
