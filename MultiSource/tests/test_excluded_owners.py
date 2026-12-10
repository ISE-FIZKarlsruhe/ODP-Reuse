"""Candidates from excluded GitHub owners are not harvested.

v1.3.0 and v1.4.0 added 15 files from the first author's own account
(ebrahimnorouzi: pizza test ontologies and ODPGen output); four of them were
among the 45 complete reusers. MultiSource/excluded_owners.csv lists the owners
whose files the harvester skips, each with its reason.
"""
import csv

import build_github_dataset as bgd


def test_github_owner_is_read_from_blob_and_raw_urls():
    assert bgd.github_owner(
        "https://github.com/ebrahimnorouzi/ODPGen/blob/43ab279/data/ground_truth/x.owl") == "ebrahimnorouzi"
    assert bgd.github_owner(
        "https://raw.githubusercontent.com/SofiBar/repo/main/onto.ttl") == "SofiBar"
    assert bgd.github_owner("http://www.github.com/a-b/c/blob/x/o.owl") == "a-b"


def test_a_url_outside_github_has_no_owner():
    assert bgd.github_owner("https://example.org/ebrahimnorouzi/x.owl") is None
    assert bgd.github_owner("https://gist.github.com/ebrahimnorouzi/abc") is None
    assert bgd.github_owner("") is None


def test_the_excluded_owners_file_lists_the_first_authors_account():
    owners = bgd.load_excluded_owners()

    assert owners == {"ebrahimnorouzi": "files from the first author's own GitHub account "
                                        "(test and generated ontologies)"}


def run(tmp_path, monkeypatch, urls):
    calls = []

    def fake_download(url, out_path):
        calls.append(url)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<rdf/>", encoding="utf-8")
        return True, "downloaded (6 bytes)", str(out_path)

    disc = tmp_path / "results.csv"
    with disc.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "pattern_label", "pattern_iri", "match_label",
                                           "url", "details", "pattern_set"])
        w.writeheader()
        for u in urls:
            owner, repo = u.split("/")[3:5]
            w.writerow({"source": "github", "pattern_label": "agentrole",
                        "pattern_iri": "http://odp.org/agentrole.owl",
                        "match_label": f"{owner}/{repo}", "url": u, "details": "",
                        "pattern_set": "release"})
    (tmp_path / "lib").mkdir()
    monkeypatch.setattr(bgd, "download_file", fake_download)
    monkeypatch.setattr(bgd.time, "sleep", lambda s: None)
    out = tmp_path / "github_dataset"
    monkeypatch.setattr(bgd.sys, "argv", ["bgd", "--csv", str(disc), "--patterns-repo",
                                          str(tmp_path / "lib"), "--out-dir", str(out)])
    bgd.main()
    return calls, out


def test_a_candidate_from_an_excluded_owner_is_skipped_and_logged(tmp_path, monkeypatch, capsys):
    mine = "https://github.com/ebrahimnorouzi/pizza-ontology/blob/d77d9f6/pizza.owl"
    other = "https://github.com/someone/onto/blob/abc/onto.owl"

    calls, out = run(tmp_path, monkeypatch, [mine, other])

    assert calls == [other]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["someone_onto_onto"]
    err = capsys.readouterr().err
    assert "excluded owner ebrahimnorouzi" in err and mine in err


def test_the_owner_is_compared_without_letter_case(tmp_path, monkeypatch):
    calls, _ = run(tmp_path, monkeypatch,
                   ["https://github.com/EbrahimNorouzi/pizza-ontology/blob/d77d9f6/pizza.owl"])

    assert calls == []


def test_an_excluded_owners_file_can_be_given(tmp_path):
    f = tmp_path / "owners.csv"
    f.write_text("owner,reason\nSomeOne,test files\n", encoding="utf-8")

    assert bgd.load_excluded_owners(f) == {"someone": "test files"}


# ------------------------------------------- existing rows from excluded owners

def mrow(oid, ds="github"):
    return {"dataset": ds, "ontology_id": oid}


def test_existing_rows_from_an_excluded_owner_are_found_by_id_prefix():
    rows = [mrow("ebrahimnorouzi_pizza-ontology_pizza"), mrow("EbrahimNorouzi_ODPGen_x"),
            mrow("ebrahimnorouzix_repo_file"), mrow("someone_ebrahimnorouzi_x"),
            mrow("ebrahimnorouzi_paper_onto", ds="noOBO")]

    found = bgd.rows_from_excluded_owners(rows, {"ebrahimnorouzi": "reason"})

    assert [r["ontology_id"] for r in found] == ["ebrahimnorouzi_pizza-ontology_pizza",
                                                 "EbrahimNorouzi_ODPGen_x"]


def test_existing_rows_default_to_the_owners_file():
    found = bgd.rows_from_excluded_owners([mrow("ebrahimnorouzi_ontoboard_pizza"), mrow("x_y_z")])

    assert [r["ontology_id"] for r in found] == ["ebrahimnorouzi_ontoboard_pizza"]
