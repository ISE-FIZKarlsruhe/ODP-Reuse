"""check_repo_claims.py checks a manuscript kept outside the repository.

The revised paper is not under paper-*/ in the repository; --paper takes its
folder wherever it is. A path it cites that a clone would not have is still a
failure, and the sources are named relative to the paper's own folder.
"""
import sys

import pytest

import check_repo_claims as crc


def run(monkeypatch, capsys, paper):
    monkeypatch.setattr(sys, "argv", ["check_repo_claims.py", "--paper", str(paper)])
    with pytest.raises(SystemExit) as stop:
        crc.main()
    return stop.value.code, capsys.readouterr().out


def write_paper(folder, body):
    (folder / "sections").mkdir(parents=True)
    (folder / "sections" / "availability.tex").write_text(body, encoding="utf-8")
    return folder


def test_a_paper_outside_the_repository_is_checked(tmp_path, monkeypatch, capsys):
    paper = write_paper(tmp_path / "revised",
                        r"The checker is \texttt{pipeline/check\_repo\_claims.py}." "\n")
    code, out = run(monkeypatch, capsys, paper)
    assert code == 0
    assert "1 distinct paths cited by revised" in out


def test_a_missing_path_in_an_outside_paper_fails_and_names_its_source(tmp_path, monkeypatch, capsys):
    paper = write_paper(tmp_path / "revised",
                        r"See \texttt{pipeline/out/no\_such\_table\_anywhere.csv}." "\n")
    code, out = run(monkeypatch, capsys, paper)
    assert code == 1
    assert "pipeline/out/no_such_table_anywhere.csv" in out
    assert "cited by revised/sections/availability.tex" in out


# ----------------------------------------------------------------------
# what a clone gets of the v2.0.0 results: .gitignore decides it
# ----------------------------------------------------------------------

def test_the_final_rq_run_is_committed_file_by_file():
    # pipeline/out/** is ignored wholesale; the merged final RQ run of v2.0.0
    # (pipeline/run_rq_stats.py --rows-from ... --out pipeline/out/rq_v2.0.0)
    # is re-included by the names the script writes, and nothing else is.
    import run_rq_stats

    ignored = [n for n in run_rq_stats.OUTPUT_FILES
               if crc.git_ignored(f"pipeline/out/rq_v2.0.0/{n}")]
    assert ignored == []
    assert crc.git_ignored("pipeline/out/rq_v2.0.0/scratch.csv")
    assert crc.git_ignored("pipeline/out/rq_gh_pr/pairs.csv")


@pytest.mark.parametrize("rel", [
    "use-cases/odp-recommendation/results_v2.0.0/github/run.json",
    "use-cases/odp-recommendation/results_v2.0.0/github/folds_v2.0.0.csv",
    "use-cases/odp-recommendation/results_v2.0.0/github/all/query/popularity.json",
    "use-cases/odp-recommendation/results_v2.0.0/stats/reco_headline_github.csv",
    "use-cases/odp-extraction/benchmark/uc1/v2.0.0/gt_hosts.jsonl",
    "use-cases/odp-extraction/stats/uc1-v200/summary.csv",
])
def test_the_use_case_results_of_v2_are_committed(rel):
    assert not crc.git_ignored(rel)


@pytest.mark.parametrize("rel", [
    "use-cases/odp-recommendation/results_v2.0.0/github/.cache/embeddings.npy",
    "use-cases/odp-recommendation/results_v2.0.0/github/run.log",
    "use-cases/odp-extraction/results/uc1-v2.0.0-raw.tar.gz",
    "use-cases/odp-extraction/results/uc1-v200-hashed/run_meta.json",
])
def test_caches_logs_and_raw_runs_of_the_use_cases_are_not(rel):
    assert crc.git_ignored(rel)
