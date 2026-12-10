"""Population and ground truth come only from the release (MANIFEST + views)."""
from __future__ import annotations

import csv

import pytest

from recobench import release


def test_gated_ids_are_the_manifest_rows_without_drop_reason_sorted_as_strings(mini):
    ids = release.gated_ids(mini["release"], "github")
    assert ids == ["acme_repo_one", "acme_repo_two", "beta_proj_three",
                   "delta_y_five", "gamma_x_four"]
    assert "eps_z_six" not in ids                     # dropped by the gate


def test_sort_order_is_platform_independent_codepoint_order(tmp_path, mini):
    # Windows' Path ordering is case-insensitive; the protocol must not be.
    man = mini["release"] / "MANIFEST.csv"
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    rows[0]["ontology_id"] = "Zeta_upper"            # upper case sorts first
    with man.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ids = release.gated_ids(mini["release"], "github")
    assert ids[0] == "Zeta_upper"


def test_truth_keeps_only_pairs_with_reused_entities_and_lowercases_stems(mini):
    truth = release.read_truth(mini["release"], "github")
    assert truth["gamma_x_four"] == {"bag", "dul"}    # agentrole has n_reused 0
    assert truth["beta_proj_three"] == {"agentrole"}
    assert "eps_z_six" not in truth


def test_release_version_comes_from_archive_json(mini):
    assert release.release_version(mini["release"]) == "v9.9.9"


def test_load_release_builds_one_record_per_gated_ontology(mini):
    onts = release.load_release(mini["release"], mini["corpus"], "github",
                                extractor=None)
    assert [o.name for o in onts] == release.gated_ids(mini["release"], "github")
    o = {o.name: o for o in onts}["gamma_x_four"]
    assert o.gt_stems == {"bag", "dul"}
    assert o.owl_path.name == "gamma_x_four.ttl"
    assert len(o.sha256) == 64


def test_load_release_checks_the_expected_count(mini):
    with pytest.raises(ValueError, match="expected 7"):
        release.load_release(mini["release"], mini["corpus"], "github",
                             extractor=None, expect_n=7)


def test_load_release_fails_when_a_gated_ontology_has_no_truth(mini):
    pairs = mini["release"] / "views" / "github-reuse" / "pairs.csv"
    rows = [r for r in csv.DictReader(pairs.open(encoding="utf-8"))
            if r["ontology_id"] != "delta_y_five"]
    with pairs.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="delta_y_five"):
        release.load_release(mini["release"], mini["corpus"], "github",
                             extractor=None)


def test_load_release_fails_when_the_corpus_lacks_a_gated_ontology(mini):
    import shutil
    shutil.rmtree(mini["corpus"] / "github" / "delta_y_five")
    with pytest.raises(FileNotFoundError, match="delta_y_five"):
        release.load_release(mini["release"], mini["corpus"], "github",
                             extractor=None)


def test_load_release_can_verify_content_hashes(mini):
    f = mini["corpus"] / "github" / "delta_y_five" / "delta_y_five.ttl"
    f.write_text(f.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        release.load_release(mini["release"], mini["corpus"], "github",
                             extractor=None, verify_sha=True)
