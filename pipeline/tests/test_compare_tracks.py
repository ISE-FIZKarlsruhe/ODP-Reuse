"""compare_tracks.py names the use cases as the paper and the repository do.

UC1 is pattern extraction (use-cases/odp-extraction) and UC2 is pattern
recommendation (use-cases/odp-recommendation). Up to v1.4.0 the script had the
two swapped, in its keys and in the report's headings.
"""
import csv
import sys

import compare_tracks as ct

EXTRACTION_COLUMNS = ["dataset", "method", "clusterer", "oracle_f1", "unsup_f1"]
RECO_COLUMNS = ["recommender", "mean_map", "n_ontologies", "mean_n_truth"]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def tracks_in(tmp_path):
    """TRACKS with every use-case input moved under tmp_path, whatever its key."""
    out = {}
    for track, entries in ct.TRACKS.items():
        out[track] = dict(entries)
        for key, value in entries.items():
            if "odp-extraction" in str(value):
                path = tmp_path / track / "extraction.csv"
                write_csv(path, EXTRACTION_COLUMNS, [
                    {"dataset": "github", "method": "owl2vec", "clusterer": "kmeans",
                     "oracle_f1": 0.5, "unsup_f1": 0.3}])
                out[track][key] = path
            elif "odp-recommendation" in str(value):
                folder = tmp_path / track / "reco"
                write_csv(folder / "github" / "comparison.csv", RECO_COLUMNS, [
                    {"recommender": "popularity", "mean_map": 0.4, "n_ontologies": 9,
                     "mean_n_truth": 1.5}])
                out[track][key] = folder
    return out


def section(report, heading):
    start = report.index(heading)
    end = report.find("\n## ", start + len(heading))
    return report[start:end if end >= 0 else len(report)]


def test_uc1_is_extraction_and_uc2_is_recommendation(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "TRACKS", tracks_in(tmp_path))
    monkeypatch.setattr(sys, "argv", ["compare_tracks.py", "--out", str(tmp_path / "out")])
    ct.main()
    report = (tmp_path / "out" / "COMPARISON.md").read_text(encoding="utf-8")
    uc1 = section(report, "## UC1")
    uc2 = section(report, "## UC2")
    assert "extraction" in uc1.splitlines()[0] and "OWL2Vec*" in uc1
    assert "recommendation" in uc2.splitlines()[0] and "popularity" in uc2
    assert report.index("## UC1") < report.index("## UC2")


def test_the_keys_name_the_use_case_folders_the_way_the_paper_numbers_them():
    for track in ct.TRACKS.values():
        assert "odp-extraction" in str(track["uc1"])
        assert "odp-recommendation" in str(track["uc2"])
