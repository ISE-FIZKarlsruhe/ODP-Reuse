"""Tests for build_github_dataset's work per discovery row.

The release's discovery file has 4,828 GitHub rows but 2,881 distinct files and
67 distinct pattern IRIs: an ontology that reuses three patterns appears three
times. Downloading it once and indexing the pattern repository once keeps the
quarterly harvest inside GitHub's 6-hour job limit without changing its output.
"""
import csv

import build_github_dataset as bgd

ONTO = "https://github.com/a/b/blob/x/o.owl"


def discovery(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "pattern_label", "pattern_iri", "match_label",
                                           "url", "details", "pattern_set"])
        w.writeheader()
        w.writerows({"source": "github", "match_label": "a/b", "details": "o.owl",
                     "pattern_set": "release", **r} for r in rows)
    return path


def declaring(iri):
    """A pattern file: the harvester attaches the file that declares the IRI."""
    return ('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:owl="http://www.w3.org/2002/07/owl#">'
            f'<owl:Ontology rdf:about="{iri}"/></rdf:RDF>')


def patterns_repo(root):
    (root / "AgentRole").mkdir(parents=True)
    (root / "AgentRole" / "agentrole.owl").write_text(declaring("http://odp.org/agentrole.owl"),
                                                      encoding="utf-8")
    (root / "TimeInterval").mkdir()
    (root / "TimeInterval" / "timeinterval.owl").write_text(declaring("http://odp.org/timeinterval.owl"),
                                                            encoding="utf-8")
    return root


def run(tmp_path, monkeypatch, rows):
    calls = []

    def fake_download(url, out_path):
        calls.append(url)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<rdf/>", encoding="utf-8")
        return True, "downloaded (6 bytes)", str(out_path)

    monkeypatch.setattr(bgd, "download_file", fake_download)
    monkeypatch.setattr(bgd.time, "sleep", lambda s: None)
    out = tmp_path / "github_dataset"
    monkeypatch.setattr(bgd.sys, "argv", [
        "bgd", "--csv", str(discovery(tmp_path / "results.csv", rows)),
        "--patterns-repo", str(patterns_repo(tmp_path / "repo")), "--out-dir", str(out)])
    bgd.main()
    log = list(csv.DictReader((out / "download_log.csv").open(encoding="utf-8")))
    return calls, out, log


def test_an_ontology_found_for_several_patterns_is_downloaded_once(tmp_path, monkeypatch):
    calls, out, log = run(tmp_path, monkeypatch, [
        {"pattern_label": "agentrole", "pattern_iri": "http://odp.org/agentrole.owl", "url": ONTO},
        {"pattern_label": "timeinterval", "pattern_iri": "http://odp.org/timeinterval.owl", "url": ONTO},
    ])

    assert calls == [ONTO]
    pats = sorted(p.name for p in (out / "a_b_o" / "patterns").iterdir())
    assert pats == ["agentrole.owl", "timeinterval.owl"]
    assert [r["status"] for r in log] == ["ok", "ok"]
    assert [r["pattern_files_copied"] for r in log] == ["1", "1"]


def test_the_pattern_repository_is_read_once_per_run(tmp_path, monkeypatch):
    reads = []
    real = bgd.build_library_index
    monkeypatch.setattr(bgd, "build_library_index", lambda repos: reads.append(repos) or real(repos))

    run(tmp_path, monkeypatch, [
        {"pattern_label": "agentrole", "pattern_iri": "http://odp.org/agentrole.owl", "url": ONTO},
        {"pattern_label": "timeinterval", "pattern_iri": "http://odp.org/timeinterval.owl",
         "url": "https://github.com/c/d/blob/x/p.owl"},
    ])

    assert len(reads) == 1


def test_a_failed_download_is_retried_by_the_next_row(tmp_path, monkeypatch):
    attempts = []

    def flaky(url, out_path):
        attempts.append(url)
        if len(attempts) == 1:
            return False, "503 Service Unavailable", None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<rdf/>", encoding="utf-8")
        return True, "downloaded", str(out_path)

    monkeypatch.setattr(bgd, "download_file", flaky)
    monkeypatch.setattr(bgd.time, "sleep", lambda s: None)
    out = tmp_path / "ds"
    monkeypatch.setattr(bgd.sys, "argv", [
        "bgd", "--csv", str(discovery(tmp_path / "r.csv", [
            {"pattern_label": "agentrole", "pattern_iri": "http://odp.org/agentrole.owl", "url": ONTO},
            {"pattern_label": "timeinterval", "pattern_iri": "http://odp.org/timeinterval.owl", "url": ONTO},
        ])), "--patterns-repo", str(patterns_repo(tmp_path / "repo")), "--out-dir", str(out)])

    bgd.main()

    assert attempts == [ONTO, ONTO]


# ---------------------------------------------- one label, two pattern IRIs
#
# A pattern file is saved as patterns/<label><suffix>. The finder can search two
# IRIs under one label (v2.0.0: "sensing", as .../patterns/sensing and
# .../sensing.owl), and a quarterly harvest searches ODPA HEAD, where such pairs
# can resolve to different files. Up to v2.0.0 the second copy overwrote the
# first without a word. Now the first keeps the label's name and a different
# file is kept beside it, named after its IRI: <label>-<8 hex of sha256 of the
# normalised IRI><suffix>.

SENSING_A = "https://w3id.org/smartenvironment/patterns/sensing.owl"
SENSING_B = "https://w3id.org/smartenvironment/patterns/sensing"


def iri_tag(iri):
    import hashlib
    from pattern_files import norm_iri
    return hashlib.sha256(norm_iri(iri).encode("utf-8")).hexdigest()[:8]


def attach_run(tmp_path, monkeypatch, files, rows):
    """Run the harvester on one host with a library of ``files`` {path: text}."""
    def fake_download(url, out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<rdf/>", encoding="utf-8")
        return True, "downloaded (6 bytes)", str(out_path)

    lib = tmp_path / "repo"
    for rel, text in files.items():
        (lib / rel).parent.mkdir(parents=True, exist_ok=True)
        (lib / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(bgd, "download_file", fake_download)
    monkeypatch.setattr(bgd.time, "sleep", lambda s: None)
    out = tmp_path / "github_dataset"
    monkeypatch.setattr(bgd.sys, "argv", [
        "bgd", "--csv", str(discovery(tmp_path / "results.csv", [{"url": ONTO, **r} for r in rows])),
        "--patterns-repo", str(lib), "--out-dir", str(out)])
    bgd.main()
    log = list(csv.DictReader((out / "download_log.csv").open(encoding="utf-8")))
    return lib, out / "a_b_o" / "patterns", log


def test_two_iris_of_one_label_that_resolve_to_different_files_are_both_kept(tmp_path, monkeypatch):
    lib, pats, log = attach_run(tmp_path, monkeypatch, {
        "Sensing/sensing.owl": declaring(SENSING_A),
        "SmartEnv/sensing.owl": declaring(SENSING_B),
    }, [{"pattern_label": "sensing", "pattern_iri": SENSING_A},
        {"pattern_label": "sensing", "pattern_iri": SENSING_B}])

    second = f"sensing-{iri_tag(SENSING_B)}.owl"
    assert sorted(p.name for p in pats.iterdir()) == sorted(["sensing.owl", second])
    assert (pats / "sensing.owl").read_bytes() == (lib / "Sensing" / "sensing.owl").read_bytes()
    assert (pats / second).read_bytes() == (lib / "SmartEnv" / "sensing.owl").read_bytes()
    assert [r["pattern_files_copied"] for r in log] == ["1", "1"]
    assert "label_collision" not in log[0]["message"]
    assert "label_collision" in log[1]["message"] and second in log[1]["message"]


def test_two_iris_of_one_label_that_resolve_to_one_file_attach_it_once(tmp_path, monkeypatch):
    both = declaring(SENSING_A).replace(
        "/></rdf:RDF>", f'><owl:versionIRI rdf:resource="{SENSING_B}"/></owl:Ontology></rdf:RDF>')
    _lib, pats, log = attach_run(tmp_path, monkeypatch, {"Sensing/sensing.owl": both}, [
        {"pattern_label": "sensing", "pattern_iri": SENSING_A},
        {"pattern_label": "sensing", "pattern_iri": SENSING_B}])

    assert [p.name for p in pats.iterdir()] == ["sensing.owl"]
    assert [r["pattern_files_copied"] for r in log] == ["1", "1"]
    assert not any("label_collision" in r["message"] for r in log)


def test_labels_that_differ_only_in_case_never_overwrite_each_other(tmp_path, monkeypatch):
    # Sensing.owl and sensing.owl are one file on Windows and macOS
    lib, pats, _log = attach_run(tmp_path, monkeypatch, {
        "Sensing/sensing.owl": declaring(SENSING_A),
        "SmartEnv/sensing.owl": declaring(SENSING_B),
    }, [{"pattern_label": "Sensing", "pattern_iri": SENSING_A},
        {"pattern_label": "sensing", "pattern_iri": SENSING_B}])

    names = sorted(p.name for p in pats.iterdir())
    assert names == sorted(["Sensing.owl", f"sensing-{iri_tag(SENSING_B)}.owl"])
    assert {(pats / n).read_bytes() for n in names} == {
        (lib / "Sensing" / "sensing.owl").read_bytes(), (lib / "SmartEnv" / "sensing.owl").read_bytes()}
