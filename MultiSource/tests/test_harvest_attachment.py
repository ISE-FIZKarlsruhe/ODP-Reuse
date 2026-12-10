"""The harvester attaches the library file that declares the searched IRI.

End to end through build_github_dataset.main(): up to v1.4.0 it attached the
shortest library file whose text mentions the IRI, so AgentRole/ex1.owl (an
example importing agentrole.owl) was saved as patterns/agentrole.owl and
Bag/bag.owl as patterns/cpannotationschema.owl.
"""
import csv

import build_github_dataset as bgd
from test_pattern_files import (AGENTROLE, BAG, COLLECTIONENTITY, CPANN, EX1, OBJECTROLE,
                                put, rdfxml)

ONTO = "https://github.com/someone/repo/blob/abc/o.owl"


def library(root):
    put(root, "AgentRole/agentrole.owl", rdfxml(AGENTROLE, imports=[OBJECTROLE, CPANN]))
    put(root, "AgentRole/ex1.owl", rdfxml(EX1, imports=[CPANN, OBJECTROLE, AGENTROLE]))
    put(root, "Bag/bag.owl", rdfxml(BAG, imports=[COLLECTIONENTITY, CPANN]))
    put(root, "CollectionEntity/collectionentity.owl", rdfxml(COLLECTIONENTITY, imports=[CPANN]))
    put(root, "Place/cpannotationschema.owl", rdfxml(CPANN))
    return root


def harvest(tmp_path, monkeypatch, rows):
    def fake_download(url, out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<rdf/>", encoding="utf-8")
        return True, "downloaded (6 bytes)", str(out_path)

    disc = tmp_path / "results.csv"
    with disc.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "pattern_label", "pattern_iri", "match_label",
                                           "url", "details", "pattern_set"])
        w.writeheader()
        w.writerows({"source": "github", "match_label": "someone/repo", "url": ONTO,
                     "details": "o.owl", "pattern_set": "release", **r} for r in rows)
    monkeypatch.setattr(bgd, "download_file", fake_download)
    monkeypatch.setattr(bgd.time, "sleep", lambda s: None)
    lib = library(tmp_path / "patterns-repository")
    out = tmp_path / "github_dataset"
    monkeypatch.setattr(bgd.sys, "argv", ["bgd", "--csv", str(disc), "--patterns-repo", str(lib),
                                          "--out-dir", str(out)])
    bgd.main()
    log = list(csv.DictReader((out / "download_log.csv").open(encoding="utf-8")))
    return lib, out / "someone_repo_o" / "patterns", log


def test_agentrole_gets_agentrole_owl_not_the_example_that_imports_it(tmp_path, monkeypatch):
    lib, pats, _ = harvest(tmp_path, monkeypatch,
                           [{"pattern_label": "agentrole", "pattern_iri": AGENTROLE}])

    assert (pats / "agentrole.owl").read_bytes() == (lib / "AgentRole" / "agentrole.owl").read_bytes()


def test_collectionentity_and_cpannotationschema_are_not_bag(tmp_path, monkeypatch):
    lib, pats, _ = harvest(tmp_path, monkeypatch, [
        {"pattern_label": "collectionentity", "pattern_iri": COLLECTIONENTITY},
        {"pattern_label": "cpannotationschema", "pattern_iri": CPANN},
    ])

    assert (pats / "collectionentity.owl").read_bytes() == \
        (lib / "CollectionEntity" / "collectionentity.owl").read_bytes()
    assert (pats / "cpannotationschema.owl").read_bytes() == \
        (lib / "Place" / "cpannotationschema.owl").read_bytes()


def test_an_iri_no_library_file_declares_attaches_nothing_and_says_so(tmp_path, monkeypatch, capsys):
    # objectrole.owl is imported by two library files but is not in this library
    _lib, pats, log = harvest(tmp_path, monkeypatch,
                              [{"pattern_label": "objectrole", "pattern_iri": OBJECTROLE}])

    assert list(pats.iterdir()) == []
    assert log[0]["pattern_files_copied"] == "0"
    assert "pattern_not_found_in_repo" in log[0]["message"]
    assert OBJECTROLE in capsys.readouterr().err
