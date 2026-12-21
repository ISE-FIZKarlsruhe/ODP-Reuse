"""The viewer's graphs: from a parsed corpus file to an ontoink graph."""
import re
from pathlib import Path

import pytest
from rdflib import Graph

from odpqual import entities

TURTLE = """@prefix ex: <http://ex.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a owl:Class . ex:B a owl:Class ; rdfs:subClassOf ex:A .
"""


def test_parse_graph_format_names_the_syntax_that_worked(tmp_path):
    f = tmp_path / "x.owl"                       # a Turtle file with an RDF/XML extension
    f.write_text(TURTLE, encoding="utf-8")
    g, fmt, err = entities.parse_graph_format(f)
    assert (fmt, err) == ("turtle", "") and len(g) == 3
    g2, err2 = entities.parse_graph(f)
    assert err2 == "" and len(g2) == len(g)


def test_parse_graph_format_reports_a_failure(tmp_path):
    f = tmp_path / "bad.ttl"
    f.write_text("this is not RDF", encoding="utf-8")
    g, fmt, err = entities.parse_graph_format(f)
    assert g is None and fmt == "" and err


def test_drawn_iris_cover_nodes_edges_and_expression_members():
    import site_graphs
    graph = {"nodes": [{"data": {"id": "http://ex.org/A", "iri": "http://ex.org/A"}},
                       {"data": {"id": "lit_0f", "iri": ""}},
                       {"data": {"id": "expr_1a", "iri": "",
                                 "members": ["http://ex.org/B", "http://ex.org/p"]}}],
             "edges": [{"data": {"id": "e1", "iri": "http://ex.org/q"}}]}
    assert site_graphs.drawn_iris(graph) == {"http://ex.org/A", "http://ex.org/B",
                                             "http://ex.org/p", "http://ex.org/q"}


def test_not_drawn_reasons():
    import site_graphs
    g = Graph().parse(data="""@prefix ex: <http://ex.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        ex:X a owl:Class .
        ex:Y a owl:Class .
        ex:A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p ; owl:someValuesFrom ex:Y ] .
        ex:Z rdfs:label "z" .""", format="turtle")
    assert site_graphs.not_drawn_reason(g, "http://ex.org/X") == "declared_only"
    assert site_graphs.not_drawn_reason(g, "http://ex.org/Y") == "in_class_expression"
    assert site_graphs.not_drawn_reason(g, "http://ex.org/Z") == "declared_only"     # annotated only


def test_graph_json_builds_without_reasoning(tmp_path):
    import site_graphs
    g = site_graphs.graph_json(TURTLE, tmp_path)
    assert g["nodes"] and g["viewDefault"] == site_graphs.VIEW_DEFAULT
    assert not set(site_graphs.DROP_KEYS) & set(g)


# ---------------------------------------------------------------- D5: corpus.zip

import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import zipfile  # noqa: E402

import publish_harvest as ph  # noqa: E402
import site_graphs as sg  # noqa: E402
import zenodo_publish  # noqa: E402

RECORD = "25396759"


def zip_bytes(name="corpus/github/o1/o1.ttl", text="@prefix ex: <http://ex.org/> . ex:a ex:b ex:c ."):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


class _Resp:
    def __init__(self, status=200, meta=None, body=b""):
        self.status_code, self.meta, self.body, self.text = status, meta, body, ""

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.meta

    def iter_content(self, n):
        for i in range(0, len(self.body), 7):          # several chunks
            yield self.body[i:i + 7]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_zenodo(body, md5=None, size=None, key="corpus.zip", files=True):
    """A Zenodo record holding ``body`` as ``key``: its ``get`` and the calls made."""
    calls = []

    def get(url, **kw):
        calls.append((url, kw))
        if url.endswith(f"/api/records/{RECORD}"):
            meta = {}
            if files:
                meta["files"] = [{
                    "key": key, "size": len(body) if size is None else size,
                    "checksum": "" if md5 == "" else "md5:" + (md5 or hashlib.md5(body).hexdigest()),
                    "links": {"self": f"https://zenodo.example/records/{RECORD}/files/{key}/content"}}]
            return _Resp(meta=meta)
        return _Resp(body=body)

    return get, calls


def release(tmp_path):
    rel = tmp_path / "rel"
    rel.mkdir(exist_ok=True)
    (rel / "archive.json").write_text(json.dumps({"zenodo_record": RECORD, "release_tag": "v9.9.9"}),
                                      encoding="utf-8")
    return rel


def test_fetch_is_unchanged_by_the_refactor(tmp_path, monkeypatch):
    # publish_harvest.fetch downloads through download_checked: same files, no part file left
    zips = {k: zip_bytes(f"{k[:-4]}/a.txt", "a") for k in ph.ARCHIVE_FILES}
    used = []
    real = ph.download_checked
    monkeypatch.setattr(ph, "download_checked", lambda *a, **kw: (used.append(a[0]), real(*a, **kw))[1])

    def get(url, **kw):
        if url.endswith("/api/records/42"):
            return _Resp(meta={"files": [
                {"key": k, "links": {"self": f"https://zenodo.example/files/{k}"},
                 "checksum": "md5:" + hashlib.md5(b).hexdigest()} for k, b in zips.items()]})
        return _Resp(body=zips[url.rsplit("/", 1)[1]])

    got = ph.fetch("42", tmp_path / "out", get=get)
    assert sorted(got) == sorted(ph.ARCHIVE_FILES) and len(used) == 2
    assert (tmp_path / "out" / "corpus-hashed" / "a.txt").is_file()
    assert not list((tmp_path / "out").glob("*.part"))


def test_a_record_without_corpus_zip_stops_the_build(tmp_path):
    for get, _calls in (fake_zenodo(b"x", key="other.zip"), fake_zenodo(b"x", files=False)):
        with pytest.raises(FileNotFoundError, match=RECORD):
            sg.ensure_corpus_zip(release(tmp_path), tmp_path / "cache", get=get)


def test_a_record_without_a_checksum_is_refused(tmp_path):
    get, calls = fake_zenodo(zip_bytes(), md5="")
    with pytest.raises(ValueError, match="checksum"):
        sg.ensure_corpus_zip(release(tmp_path), tmp_path / "cache", get=get)
    assert len(calls) == 1                                # nothing was downloaded


def test_a_wrong_md5_leaves_no_zip_behind(tmp_path):
    get, _ = fake_zenodo(zip_bytes(), md5="0" * 32)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="md5"):
        sg.ensure_corpus_zip(release(tmp_path), cache, get=get)
    assert not list(cache.glob("corpus-*.zip")) and not list(cache.glob("*.part"))


def test_a_wrong_size_stops_the_build(tmp_path):
    body = zip_bytes()
    get, _ = fake_zenodo(body, size=len(body) + 1)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="size"):
        sg.ensure_corpus_zip(release(tmp_path), cache, get=get)
    assert not list(cache.glob("corpus-*")) if cache.exists() else True


def test_a_cached_zip_of_another_release_is_not_used(tmp_path):
    body, cache = zip_bytes(), tmp_path / "cache"
    cache.mkdir()
    (cache / f"corpus-{'1' * 32}.zip").write_bytes(b"an older release")
    get, calls = fake_zenodo(body)
    got = sg.ensure_corpus_zip(release(tmp_path), cache, get=get)
    assert got == cache / f"corpus-{hashlib.md5(body).hexdigest()}.zip" and got.read_bytes() == body
    assert len(calls) == 2                                # the record, then the download


def test_the_cached_zip_is_reused(tmp_path):
    body, cache = zip_bytes(), tmp_path / "cache"
    cache.mkdir()
    md5 = hashlib.md5(body).hexdigest()
    (cache / f"corpus-{md5}.zip").write_bytes(body)
    get, calls = fake_zenodo(body)
    assert sg.ensure_corpus_zip(release(tmp_path), cache, get=get) == cache / f"corpus-{md5}.zip"
    assert len(calls) == 1 and calls[0][0].endswith(f"/api/records/{RECORD}")


def test_a_damaged_cached_zip_is_downloaded_again(tmp_path):
    body, cache = zip_bytes(), tmp_path / "cache"
    cache.mkdir()
    md5 = hashlib.md5(body).hexdigest()
    (cache / f"corpus-{md5}.zip").write_bytes(b"cut short")
    get, calls = fake_zenodo(body)
    assert sg.ensure_corpus_zip(release(tmp_path), cache, get=get).read_bytes() == body
    assert len(calls) == 2


def test_requests_name_the_client(tmp_path, monkeypatch):
    body = zip_bytes()
    get, calls = fake_zenodo(body)
    sg.ensure_corpus_zip(release(tmp_path), tmp_path / "cache", get=get)
    assert {kw["headers"]["User-Agent"] for _, kw in calls} == {zenodo_publish.USER_AGENT}
    calls.clear()
    monkeypatch.setattr("requests.get", get)
    assert sg.main(["md5", "--release", str(release(tmp_path)), "--user-agent", "site-build/1.0"]) == 0
    assert calls and {kw["headers"]["User-Agent"] for _, kw in calls} == {"site-build/1.0"}


def test_md5_command_prints_the_checksum(tmp_path, monkeypatch, capsys):
    body = zip_bytes()
    get, _ = fake_zenodo(body)
    monkeypatch.setattr("requests.get", get)
    assert sg.main(["md5", "--release", str(release(tmp_path))]) == 0
    assert capsys.readouterr().out.strip() == f"md5={hashlib.md5(body).hexdigest()}"


# ---------------------------------------------------------------- D7: the build

import copy  # noqa: E402


def test_canonical_graph_does_not_depend_on_order():
    # ontoink's lists follow Python's set order, and its edge ids a counter over that order
    g1 = {"nodes": [{"data": {"id": "http://x/B", "characteristics": ["inverse", "functional"],
                              "labels": [{"value": "b", "lang": "en"}, {"value": "be", "lang": "fr"}]}},
                    {"data": {"id": "http://x/A", "members": ["http://x/C", "http://x/B"]}}],
          "edges": [{"data": {"id": "e_7", "source": "http://x/A", "target": "http://x/B", "iri": "http://x/p"}},
                    {"data": {"id": "e_3", "source": "http://x/A", "target": "http://x/A", "iri": "http://x/q"}},
                    {"data": {"id": "r_9", "source": "http://x/B", "target": "http://x/A", "iri": ""}}],
          "metrics": {"orphanClasses": ["http://x/B", "http://x/A"]},
          "smells": [{"kind": "k", "entities": [{"iri": "http://x/B"}, {"iri": "http://x/A"}]}],
          "edgeStyles": {"dash": {"line-dash-pattern": [6, 3]}}, "rawTtl": "x"}
    g2 = copy.deepcopy(g1)
    for k in ("nodes", "edges"):
        g2[k].reverse()
    g2["nodes"][0]["data"]["members"].reverse()
    g2["metrics"]["orphanClasses"].reverse()
    g2["smells"][0]["entities"].reverse()
    for e, new in zip(g2["edges"], ("r_0", "e_1", "e_2")):
        e["data"]["id"] = new
    c1, c2 = sg.canonical_graph(g1), sg.canonical_graph(g2)
    assert json.dumps(c1, sort_keys=True) == json.dumps(c2, sort_keys=True)
    assert [n["data"]["id"] for n in c1["nodes"]] == ["http://x/A", "http://x/B"]
    assert [e["data"]["id"] for e in c1["edges"]] == ["e_0", "e_1", "r_2"]     # one counter, as ontoink's
    assert c1["edgeStyles"]["dash"]["line-dash-pattern"] == [6, 3]            # numbers keep their order


def test_graph_json_drops_samples_that_depend_on_set_order(tmp_path):
    # ontoink cuts these lists to their first 5 or 10 items in set order: their
    # content changes from one process to the next, so the build leaves them out
    pytest.importorskip("ontoink")
    g = sg.graph_json(TURTLE, tmp_path)
    assert "smells" not in g
    assert not set(g.get("metrics", {})) & set(sg.METRIC_SAMPLES)
    assert "maxHierarchyDepth" in sg.METRIC_SAMPLES        # 9 in one process, 8 in another


def test_graph_json_invents_no_prefixes(tmp_path):
    # rdflib's qname() names an undeclared namespace ns1, ns2, ... in the order ontoink
    # asks; the labels then changed between processes
    pytest.importorskip("ontoink")
    g = sg.graph_json(TURTLE + "<http://pgxo.example/Facta+> a <http://www.w3.org/2002/07/owl#Class> .\n"
                      "<http://other.example/ns/X> a <http://www.w3.org/2002/07/owl#Class> .\n", tmp_path)
    labels = {n["data"]["id"]: n["data"]["label"] for n in g["nodes"]}
    assert labels["http://pgxo.example/Facta+"] == "Facta+" and labels["http://other.example/ns/X"] == "X"
    assert not [k for k in g.get("namespaces", {}) if re.fullmatch(r"ns\d+", k)]


import csv  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

_P = ("@prefix owl: <http://www.w3.org/2002/07/owl#> . "
      "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
_DULNS = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#"
FIX_DUL = _P + f"""@prefix dul: <{_DULNS}> .
<http://www.ontologydesignpatterns.org/ont/dul/DUL.owl> a owl:Ontology .
dul:Agent a owl:Class . dul:Person a owl:Class ; rdfs:subClassOf dul:Agent .
dul:Event a owl:Class . dul:hasParticipant a owl:ObjectProperty .
"""
FIX_CHS = _P + """@prefix chs: <http://example.org/chs#> .
<http://example.org/chs> a owl:Ontology . chs:Survey a owl:Class . chs:surveys a owl:ObjectProperty .
"""
FIX_FILES = {
    "github/g1/g1.ttl": _P + f"""@prefix dul: <{_DULNS}> . @prefix ex: <http://ex.org/g1#> .
<http://ex.org/g1> a owl:Ontology .
ex:Meeting a owl:Class ; rdfs:subClassOf dul:Event ,
    [ a owl:Restriction ; owl:onProperty dul:hasParticipant ; owl:someValuesFrom dul:Person ] .
dul:Event a owl:Class . dul:Person a owl:Class . dul:hasParticipant a owl:ObjectProperty .
""",
    "github/g1/patterns/DUL.owl": FIX_DUL,
    # Turtle in a file named .owl; an email in a literal and a mailto: IRI
    "github/g2/g2.owl": _P + """@prefix chs: <http://example.org/chs#> . @prefix ex: <http://ex.org/g2#> .
@prefix dc: <http://purl.org/dc/elements/1.1/> . @prefix foaf: <http://xmlns.com/foaf/0.1/> .
<http://ex.org/g2> a owl:Ontology ; dc:creator "Jane Doe <jane.doe@uni.example>" ;
    foaf:maker <mailto:jane@uni.example> .
chs:Survey a owl:Class . ex:Visit a owl:Class ; rdfs:subClassOf chs:Survey .
""",
    "github/g2/patterns/culturalheritagesurvey.owl.owl": FIX_CHS,
    # an IRI with a Windows path: RDF/XML takes it, Turtle cannot hold it
    "github/g3/g3.rdf": """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
  <owl:Class rdf:about="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Event"/>
  <owl:Class rdf:about="file:///C:\\work\\g3#Gathering">
    <rdfs:subClassOf rdf:resource="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Event"/>
  </owl:Class>
</rdf:RDF>
""",
    "github/g3/patterns/DUL.owl": FIX_DUL,
    "github/g4/g4.ttl": _P + f"""@prefix dul: <{_DULNS}> . dul:Event a owl:Class .
<http://ex.org/g4#E> a owl:Class ; rdfs:subClassOf dul:Event .
""",
    "github/g4/patterns/DUL.owl": FIX_DUL,
    "noOBO/p1/p1.ttl": _P + f"""@prefix dul: <{_DULNS}> . @prefix ex: <http://ex.org/p1#> .
<http://ex.org/p1> a owl:Ontology ; owl:imports <http://www.ontologydesignpatterns.org/ont/dul/DUL.owl> .
ex:Thing a owl:Class ; rdfs:subClassOf dul:Agent . dul:Agent a owl:Class . dul:hasParticipant a owl:ObjectProperty .
""",
    "noOBO/p1/patterns/DUL.owl": FIX_DUL,
}
# (dataset, id, main file, licence, pairs: (pattern, n_pattern_entities, n_reused, coverage))
FIX_HOSTS = [("github", "g1", "github/g1/g1.ttl", "MIT", [("DUL", 4, 3, "75.0")]),
             ("github", "g2", "github/g2/g2.owl", "NONE", [("culturalheritagesurvey.owl", 2, 1, "50.0")]),
             ("github", "g3", "github/g3/g3.rdf", "NOASSERTION", [("DUL", 4, 1, "25.0")]),
             ("github", "g4", "github/g4/g4.ttl", "CC-BY-ND-3.0", [("DUL", 4, 1, "25.0")]),
             ("noOBO", "p1", "noOBO/p1/p1.ttl", "CC-BY-4.0", [("DUL", 4, 2, "50.0")])]


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


FIX_EMAIL_HOST = ("github", "g5", "github/g5/g5.ttl", "MIT", [("DUL", 4, 1, "25.0")])
FIX_EMAIL_FILES = {
    # an email inside an IRI that is not mailto: (a namespace on someone's address)
    "github/g5/g5.ttl": _P + f"""@prefix dul: <{_DULNS}> . dul:Event a owl:Class .
<http://jane.doe@uni.example/ns#Thing> a owl:Class ; rdfs:subClassOf dul:Event .
""",
    "github/g5/patterns/DUL.owl": FIX_DUL,
}


def synthetic(tmp_path, wrong=None, email_iri=False):
    """A release folder, its corpus.zip and a docs folder with the patterns' Turtle.
    ``wrong``: (ontology_id, pattern, n) puts a wrong n_reused_entities in the views;
    ``email_iri`` adds a host whose IRI holds an email address."""
    hosts = FIX_HOSTS + ([FIX_EMAIL_HOST] if email_iri else [])
    files = dict(FIX_FILES, **(FIX_EMAIL_FILES if email_iri else {}))
    rel, out = tmp_path / "rel", tmp_path / "out"
    (rel / "archive.json").parent.mkdir(parents=True, exist_ok=True)
    (rel / "archive.json").write_text(json.dumps({"zenodo_record": RECORD, "release_tag": "v9.9.9"}),
                                      encoding="utf-8")
    manifest = [{"ontology_id": o, "dataset": ds, "path": path, "content_sha256": "c" * 64,
                 "n_triples": "10", "n_entities_wide": "3", "drop_reason": ""} for ds, o, path, _l, _p in hosts]
    manifest += [{"ontology_id": "cl", "dataset": "OBO", "path": "OBO/cl/cl.owl", "content_sha256": "d" * 64,
                  "n_triples": "9", "n_entities_wide": "9", "drop_reason": ""},
                 {"ontology_id": "gx", "dataset": "github", "path": "github/gx/gx.ttl", "content_sha256": "e" * 64,
                  "n_triples": "1", "n_entities_wide": "1", "drop_reason": "G2_pattern_copy"}]
    _write_csv(rel / "MANIFEST.csv", manifest)
    _write_csv(rel / "provenance.csv", [
        {"dataset": ds, "ontology_id": o, "repository": f"owner/{o}" if ds == "github" else "",
         "source_url": f"https://example.org/{o}", "license_spdx": lic, "license_in_file": ""}
        for ds, o, _path, lic, _p in hosts])
    for ds in ("github", "noOBO"):
        rows = [{"ontology_id": o, "ontology_dir": f"{ds}/{o}", "pattern": p, "pattern_file": "",
                 "n_pattern_entities": str(npe),
                 "n_reused_entities": str(wrong[2] if wrong and wrong[:2] == (o, p) else nr),
                 "coverage_pct": cov, "complete_reuse": "0", "n_label_entities": "0"}
                for d, o, _path, _l, pairs in hosts if d == ds for p, npe, nr, cov in pairs]
        _write_csv(rel / "views" / f"{ds}-reuse" / "pairs.csv", rows)
    _write_csv(rel / "evidence" / "pairs_evidence.csv",
               [{"pattern": "DUL", "file_ontology_iri": "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"}])
    _write_csv(rel / "evidence" / "catalogue.csv",
               [{"library": "ODPA", "iris": "ontologydesignpatterns.org/ont/dul/DUL.owl"}])   # norm_iri form
    zp = tmp_path / "corpus.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for name, text in files.items():
            zf.writestr("corpus/" + name, text)
    (out / "patterns").mkdir(parents=True)
    (out / "patterns" / "DUL.ttl").write_text(FIX_DUL, encoding="utf-8")
    (out / "patterns" / "culturalheritagesurvey.owl.ttl").write_text(FIX_CHS, encoding="utf-8")
    return rel, zp, out


def built(tmp_path, **kw):
    pytest.importorskip("ontoink")
    rel, zp, out = synthetic(tmp_path, kw.pop("wrong", None), kw.pop("email_iri", False))
    report = sg.build(rel, zp, out, tmp_path / "work", **kw)
    return report, json.loads((out / "data" / "viewer.json").read_text(encoding="utf-8")), out


def test_build_writes_one_graph_per_host_and_pattern(tmp_path):
    report, viewer, out = built(tmp_path)
    graphs = sorted(p.relative_to(out / "graphs").as_posix() for p in (out / "graphs").rglob("*.json"))
    assert graphs == ["hosts/github/g1.json", "hosts/github/g2.json", "hosts/noOBO/p1.json",
                      "patterns/DUL.json", "patterns/culturalheritagesurvey.owl.json"]
    assert set(viewer["ontologies"]) == {"github/g1", "github/g2", "github/g3", "github/g4", "noOBO/p1"}
    assert (report["hosts"], report["graphs"]) == (5, 3) and viewer["report"] == report
    assert viewer["version"] == "9.9.9" and viewer["emails_removed"] is True
    g2 = viewer["ontologies"]["github/g2"]
    assert (g2["format"], g2["licence"], g2["repository"]) == ("turtle", "no licence found", "owner/g2")
    assert viewer["patterns"]["DUL"] == {"library": "ODP portal (ODPA)", "entities": 4, "github": 3, "noOBO": 1,
                                         "graph": "graphs/patterns/DUL.json"}


def test_reused_iris_match_the_release_counts(tmp_path):
    _r, viewer, _o = built(tmp_path)
    (p,) = viewer["ontologies"]["github/g1"]["patterns"]
    assert p["iris"] == sorted(_DULNS + n for n in ("Event", "Person", "hasParticipant"))
    assert (p["pattern"], p["coverage_pct"], p["complete"]) == ("DUL", 75.0, False)
    with pytest.raises(SystemExit, match=r"github/g1.*DUL"):
        built(tmp_path / "again", wrong=("g1", "DUL", 2))


def test_imports_flag_comes_from_the_host_file(tmp_path):
    _r, viewer, _o = built(tmp_path)
    assert viewer["ontologies"]["noOBO/p1"]["patterns"][0]["imports"] is True
    assert viewer["ontologies"]["github/g1"]["patterns"][0]["imports"] is False


def test_a_licence_without_adaptations_is_left_out_with_its_reason(tmp_path):
    report, viewer, _o = built(tmp_path)
    g4 = viewer["ontologies"]["github/g4"]
    assert g4["graph"] is None and "no adaptations" in g4["left_out"]
    assert {"key": "github/g4", "reason": g4["left_out"]} in report["left_out"]


def test_a_file_that_cannot_be_turtle_is_listed_with_its_reason(tmp_path):
    report, viewer, _o = built(tmp_path)
    g3 = viewer["ontologies"]["github/g3"]
    assert g3["graph"] is None and g3["left_out"].startswith("turtle:")
    # a reason a reader can use: the cause in words, not an exception quoting the IRI
    assert "backslash" in g3["left_out"] and "\\" not in g3["left_out"] and len(g3["left_out"]) < 160
    assert g3["patterns"][0]["iris"] == [_DULNS + "Event"]            # its counts are still checked


def test_every_reused_iri_is_drawn_or_listed(tmp_path, monkeypatch):
    _r, viewer, out = built(tmp_path)
    for key, o in viewer["ontologies"].items():
        if not o["graph"]:
            continue
        drawn = sg.drawn_iris(json.loads((out / o["graph"]).read_text(encoding="utf-8")))
        for p in o["patterns"]:
            listed = {nd["iri"] for nd in p["not_drawn"]}
            assert set(p["iris"]) <= drawn | listed, key
            assert {nd["reason"] for nd in p["not_drawn"]} <= {"in_class_expression", "declared_only"}, key
    real = sg.drawn_iris
    monkeypatch.setattr(sg, "drawn_iris", lambda g: real(g) - {"http://example.org/chs#Survey"})
    with pytest.raises(SystemExit, match=r"github/g2.*chs#Survey"):
        built(tmp_path / "again")


def test_a_dotted_pattern_stem_keeps_its_name(tmp_path):
    _r, viewer, out = built(tmp_path)
    entry = viewer["patterns"]["culturalheritagesurvey.owl"]
    assert entry["graph"] == "graphs/patterns/culturalheritagesurvey.owl.json"
    assert (out / entry["graph"]).is_file()


def test_output_is_deterministic(tmp_path):
    # a second build in another process, with another hash seed, gives the same bytes
    built(tmp_path / "a")
    rel, zp, out = synthetic(tmp_path / "b")
    env = dict(os.environ, PYTHONHASHSEED="123")
    r = subprocess.run([sys.executable, "-I", str(Path(sg.__file__)), "build", "--release", str(rel),
                        "--zip", str(zp), "--out", str(out), "--work", str(tmp_path / "b" / "work")],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    a, b = tmp_path / "a" / "out", out
    files = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_no_email_in_any_written_file(tmp_path):
    from site_rdf import EMAIL
    _r, _v, out = built(tmp_path)
    written = list((out / "graphs").rglob("*.json")) + [out / "data" / "viewer.json"]
    for f in written:
        text = f.read_text(encoding="utf-8")
        assert not EMAIL.search(text) and "mailto:" not in text.lower(), f.name
    assert "Jane Doe" in (out / "graphs" / "hosts" / "github" / "g2.json").read_text(encoding="utf-8")


def test_size_limits_stop_the_build(tmp_path):
    with pytest.raises(SystemExit, match="8,000|1,000|limit"):
        built(tmp_path, max_file=1000)
    with pytest.raises(SystemExit, match="limit"):
        built(tmp_path / "again", max_total=5000)


def test_a_new_libexpat_stops_the_build(tmp_path, monkeypatch):
    import pyexpat
    monkeypatch.setattr(pyexpat, "EXPAT_VERSION", "expat_2.11.1")
    with pytest.raises(SystemExit, match="libexpat"):
        built(tmp_path)


def test_not_drawn_reasons_cover_property_axioms_and_annotations():
    # an alignment file: the reused property occurs only in a sub-property axiom
    g = Graph().parse(data="""@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix ex: <http://ex.org/> .
ex:hasDataValue a owl:DatatypeProperty , owl:AnnotationProperty .
ex:value rdfs:subPropertyOf ex:hasDataValue .
ex:p a owl:ObjectProperty ; rdfs:label "p" ; rdfs:range ex:A .
ex:q a owl:ObjectProperty ; rdfs:label "q" .
ex:C a owl:Class ; rdfs:subClassOf ex:D .
""", format="turtle")
    assert sg.not_drawn_reason(g, "http://ex.org/hasDataValue") == "property_axioms_only"
    assert sg.not_drawn_reason(g, "http://ex.org/p") == "property_axioms_only"     # a range, no domain
    assert sg.not_drawn_reason(g, "http://ex.org/q") == "declared_only"            # declared and labelled
    assert sg.not_drawn_reason(g, "http://ex.org/D") == "other"


def test_every_unexplained_iri_is_reported_before_the_build_stops(tmp_path, monkeypatch):
    real = sg.drawn_iris
    gone = {"http://example.org/chs#Survey", _DULNS + "Event"}
    monkeypatch.setattr(sg, "drawn_iris", lambda g: real(g) - gone)
    with pytest.raises(SystemExit) as stop:
        built(tmp_path)
    message = str(stop.value)
    assert "2 reused IRIs are neither drawn nor explained" in message
    assert "github/g1" in message and "github/g2" in message


def test_large_graphs_open_without_folded_tiles(tmp_path):
    # ontoink lays out graphs of 500+ nodes with Stratified, which folds subtrees into
    # tiles (display: none) below a 9 px readability floor: a highlight could not show them
    assert sg.VIEW_DEFAULT["layout"]["params"]["stratified"]["floor"] == 0
    pytest.importorskip("ontoink")
    assert sg.graph_json(TURTLE, tmp_path)["viewDefault"] == sg.VIEW_DEFAULT


def test_an_iri_holding_an_email_address_is_left_out(tmp_path):
    from site_rdf import EMAIL
    report, viewer, out = built(tmp_path, email_iri=True)
    g5 = viewer["ontologies"]["github/g5"]
    assert g5["graph"] is None and g5["left_out"] == "an IRI contains an email address"
    assert {"key": "github/g5", "reason": g5["left_out"]} in report["left_out"]
    for f in list((out / "graphs").rglob("*.json")) + [out / "data" / "viewer.json"]:
        assert not EMAIL.search(f.read_text(encoding="utf-8")), f.name


def test_hierarchy_depth_is_the_longest_named_subclass_chain(tmp_path):
    # ontoink's own value follows set order (9 in one process, 8 in another), and
    # without one its stats card prints 0
    g = Graph().parse(data="""@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix ex: <http://ex.org/> .
ex:A rdfs:subClassOf ex:B . ex:B rdfs:subClassOf ex:C . ex:D rdfs:subClassOf ex:C .
ex:E rdfs:subClassOf ex:F . ex:F rdfs:subClassOf ex:E .
ex:G rdfs:subClassOf [ rdfs:subClassOf ex:H ] .""", format="turtle")
    assert sg.hierarchy_depth(g) == 2
    assert sg.hierarchy_depth(Graph()) == 0
    pytest.importorskip("ontoink")
    assert sg.graph_json(TURTLE, tmp_path, hierarchy_depth=2)["metrics"]["maxHierarchyDepth"] == 2


def test_metadata_names_no_blank_node(tmp_path):
    # a creator described by a blank node came out as rdflib's random id ("n3fa2...b34")
    pytest.importorskip("ontoink")
    g = sg.graph_json("""@prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix dcterms: <http://purl.org/dc/terms/> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> .
<http://ex.org/onto> a owl:Ontology ; dcterms:title "T" ; dcterms:creator [ a foaf:Agent ; foaf:name "A Group" ] .
<http://ex.org/A> a owl:Class .
""", tmp_path)
    meta = g.get("ontologyMetadata", {})
    assert meta.get("title") == "T"
    assert not re.search(r"\b[nN][0-9a-f]{32}b\d+\b", json.dumps(meta))
