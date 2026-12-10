"""Pattern library: mask, stem -> genuine file, pattern documents, categories."""
from __future__ import annotations

from recobench import library


def _index(mini, tmp_path):
    return library.index_library({"odpa": mini["library"] / "odpa"},
                                 cache_path=tmp_path / "libcache.json")


def test_index_reads_declared_iris_and_entities(mini, tmp_path):
    files = _index(mini, tmp_path)
    by_rel = {f.relpath: f for f in files}
    ar = by_rel["AgentRole/agentrole.owl"]
    assert ar.declared_iris == ("http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl",)
    assert "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#Agent" in ar.entities
    assert "AgentRole/AgentRole.md" not in by_rel          # only RDF files


def test_index_is_cached_by_content_hash(mini, tmp_path):
    files = _index(mini, tmp_path)
    assert (tmp_path / "libcache.json").is_file()
    again = _index(mini, tmp_path)
    assert [(f.relpath, f.sha256, f.entities) for f in files] == \
        [(f.relpath, f.sha256, f.entities) for f in again]


def test_index_cache_is_dropped_when_the_parser_changes(mini, tmp_path, monkeypatch):
    import json
    _index(mini, tmp_path)
    blob = json.loads((tmp_path / "libcache.json").read_text(encoding="utf-8"))
    assert blob["parser"] == library.parser_fingerprint()
    # poison one cached entry: a parser change must re-parse, not reuse it
    sha = next(iter(blob["entries"]))
    blob["entries"][sha]["entities"] = ["http://poisoned.example/x"]
    (tmp_path / "libcache.json").write_text(json.dumps(blob), encoding="utf-8")
    library._PARSED_BY_SHA.clear()
    poisoned = _index(mini, tmp_path)
    assert any("http://poisoned.example/x" in f.entities for f in poisoned)
    library._PARSED_BY_SHA.clear()
    monkeypatch.setattr(library, "parser_fingerprint", lambda: "another-parser")
    fresh = _index(mini, tmp_path)
    assert not any("http://poisoned.example/x" in f.entities for f in fresh)


def test_mask_covers_library_entities_and_their_namespaces_only(mini, tmp_path):
    mask = library.pattern_mask(_index(mini, tmp_path))
    assert mask("http://w3id.org/daselab/onto/trajectory#Fix")       # entity IRI
    assert mask("http://w3id.org/daselab/onto/trajectory#Unseen")    # namespace
    assert not mask("http://acme.org/one#Robot")
    # DUL.owl uses xsd:string as a range; built-ins are never pattern vocabulary
    assert not mask("http://www.w3.org/2001/XMLSchema#string")
    # a library's whole domain is not pattern vocabulary: it also holds ontologies
    # that are not patterns (Framester, dilemmas ... on ontologydesignpatterns.org)
    assert not mask("http://www.ontologydesignpatterns.org/anything")
    assert not mask("http://www.ontologydesignpatterns.org/ont/framester/framester.owl#Frame")
    assert mask.namespaces and not set(mask.namespaces) & {
        library.mask_form(n) for n in library.GATE_NAMESPACES}


def test_gate_namespaces_are_imported_from_the_gate():
    from odpqual import gate
    assert library.GATE_NAMESPACES == gate.PATTERN_LIBRARY_NAMESPACES
    assert "http://www.hsu-ifa.de/ontologies/" in library.GATE_NAMESPACES
    assert not any("hsu-hh.de" in n for n in library.GATE_NAMESPACES)


def test_mask_is_scheme_www_and_host_case_insensitive(mini, tmp_path):
    # the gate's norm_iri ignores scheme, a leading www. and host case; so does
    # the mask, for pattern vocabulary only
    mask = library.pattern_mask(_index(mini, tmp_path))
    ar = "ontologydesignpatterns.org/cp/owl/agentrole.owl"
    for variant in (f"http://www.{ar}#Agent", f"https://{ar}#Agent",
                    f"http://WWW.OntologyDesignPatterns.org/cp/owl/agentrole.owl#Role",
                    f"https://www.{ar}#NotInTheFile"):
        assert mask(variant), variant
    assert not mask("http://www.ontologydesignpatterns.org/cp/owl/AGENTROLE.owl#Agent")


def test_mask_covers_the_gates_pattern_catalogue(mini, tmp_path):
    # d0 is a pattern only as an attached Paper & Repository file: it is in the
    # gate's catalogue but in none of the libraries
    files = _index(mini, tmp_path)
    d0 = "http://www.ontologydesignpatterns.org/ont/d0.owl"
    assert not library.pattern_mask(files)(d0 + "#Activity")
    assert library.pattern_mask(files, catalogue_iris=[d0])(d0 + "#Activity")
    assert d0 in library.catalogue_iris()           # the gate's own catalogue
    assert all(i.startswith(("http://", "https://")) for i in library.catalogue_iris())


def test_a_host_in_a_library_domain_keeps_its_own_vocabulary(mini, tmp_path):
    # extra finding 5: Framester, dilemmas, dulplus ... declare their own IRI on
    # ontologydesignpatterns.org; only the pattern terms they use are masked
    from conftest import ttl
    from recobench.features import extract_features
    host = tmp_path / "coredilemma.ttl"
    host.write_text(ttl(
        "<http://www.ontologydesignpatterns.org/ont/dilemmas/coredilemma.owl#Dilemma>"
        " a owl:Class ; rdfs:subClassOf ar:Agent ; rdfs:label 'moral dilemma' .",
        "http://www.ontologydesignpatterns.org/ont/dilemmas/coredilemma.owl"),
        encoding="utf-8")
    f = extract_features(host, library.pattern_mask(_index(mini, tmp_path)))
    assert {"dilemma", "moral"} <= f.tokens_masked
    assert "agent" in f.tokens_raw and "agent" not in f.tokens_masked
    assert f.n_terms_masked == 1


def test_sanitize_label_matches_the_builder():
    assert library.sanitize_label("culturalheritagesurvey.owl") == "culturalheritagesurvey.owl"
    assert library.sanitize_label("a b/c") == "a_b_c"


def test_canonical_iris_from_search_sets(mini):
    canon = library.canonical_iris([mini["search_set"]])
    assert canon["agentrole"] == {"http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"}
    assert "dul" in canon                                  # keys are lower-cased


def test_resolution_takes_the_file_whose_ontology_iri_is_the_pattern_iri(mini, tmp_path):
    files = _index(mini, tmp_path)
    canon = library.canonical_iris([mini["search_set"]])
    attached = {"agentrole": [mini["corpus"] / "github" / "beta_proj_three"
                              / "patterns" / "agentrole.owl"]}
    res = library.resolve_stem("github", "agentrole", files, canon, attached, pages={})
    assert res.source == "library"
    assert [f.relpath for f in res.files] == ["AgentRole/agentrole.owl"]
    # the attached copy is ex1.owl and must be reported as misfiled
    assert res.n_attached_misfiled == 1


def test_resolution_prefers_the_copy_in_the_patterns_own_folder(mini, tmp_path):
    lib = mini["library"] / "odpa"
    (lib / "TaskExecution").mkdir()
    (lib / "TaskExecution" / "agentrole.owl").write_text(
        (lib / "AgentRole" / "agentrole.owl").read_text(encoding="utf-8")
        + "\n<http://x.org/extra> a <http://www.w3.org/2002/07/owl#Class> .\n",
        encoding="utf-8")
    files = _index(mini, tmp_path)
    canon = library.canonical_iris([mini["search_set"]])
    res = library.resolve_stem("github", "agentrole", files, canon, {}, pages={})
    assert [f.relpath for f in res.files] == ["AgentRole/agentrole.owl"]
    assert res.n_library_copies == 2


def test_one_document_rule_for_both_datasets(mini, tmp_path):
    # D-5: a stem's document is the library file that declares the pattern's
    # IRI, else the attached file. A Paper & Repository stem has no searched
    # IRI: its IRI is the one its attached files declare, never its label
    from conftest import ttl
    files = _index(mini, tmp_path)
    att = mini["corpus"] / "github" / "delta_y_five" / "patterns" / "trajectory.owl"
    res = library.resolve_stem("noOBO", "trajectory", files, {}, {"trajectory": [att]},
                               pages={})
    assert res.source == "library" and res.verified
    assert [(f.library, f.relpath) for f in res.files] == [("odpa", "Trajectory/trajectory.owl")]
    assert res.canonical_iris == ["http://w3id.org/daselab/onto/trajectory"]
    assert res.iri_basis == "declared by the attached files"
    assert res.n_attached == 1 and res.n_attached_misfiled == 0
    # the same stem with a searched IRI resolves to the same file
    canon = library.canonical_iris([mini["search_set"]])
    gh = library.resolve_stem("github", "trajectory", files, canon, {"trajectory": [att]},
                              pages={})
    assert gh.files == res.files and gh.iri_basis == "searched"
    # an IRI that no library file declares: the attached file is the document
    own = tmp_path / "actorODP.owl"
    own.write_text(ttl("<http://w3id.org/CEON/ontology/actorODP/Actor> a owl:Class .",
                       "http://w3id.org/CEON/ontology/actorODP/"), encoding="utf-8")
    res2 = library.resolve_stem("noOBO", "actorODP", files, {}, {"actorodp": [own]},
                                pages={})
    assert res2.source == "attached" and res2.verified
    # a label never decides: a file named agentrole.owl that declares ex1.owl
    # is documented by the library's ex1.owl
    bad = mini["corpus"] / "github" / "beta_proj_three" / "patterns" / "agentrole.owl"
    res3 = library.resolve_stem("noOBO", "agentrole", files, {}, {"agentrole": [bad]},
                                pages={})
    assert [f.relpath for f in res3.files] == ["AgentRole/ex1.owl"]
    # an attached file that declares no ontology IRI is a document, unverified
    anon = tmp_path / "anon.owl"
    anon.write_text("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                    "<http://x.org/anon#A> a owl:Class .\n", encoding="utf-8")
    res4 = library.resolve_stem("noOBO", "anon", files, {}, {"anon": [anon]}, pages={})
    assert res4.source == "attached" and not res4.verified
    assert res4.iri_basis == ""


def test_the_pattern_map_records_where_the_iri_came_from(mini, tmp_path):
    files = _index(mini, tmp_path)
    att = mini["corpus"] / "github" / "delta_y_five" / "patterns" / "trajectory.owl"
    res = library.resolve_stem("noOBO", "trajectory", files, {}, {"trajectory": [att]},
                               pages={})
    p = tmp_path / "map.csv"
    library.write_pattern_map(p, [res])
    back = library.read_pattern_map(p)[0]
    assert back.iri_basis == "declared by the attached files"
    assert back.canonical_iris == ["http://w3id.org/daselab/onto/trajectory"]


def test_name_verification_ignores_pattern_and_odp_suffixes():
    assert library.name_matches("timeindexedsituationPattern",
                                "http://www.ontologydesignpatterns.org/cp/owl/timeindexedsituation.owl")
    assert library.name_matches("actorODP", "http://w3id.org/CEON/ontology/actorODP/")
    assert not library.name_matches("agentrole",
                                    "http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl")


def test_odpa_page_is_parsed(mini):
    page = library.parse_odpa_page(
        (mini["library"] / "odpa" / "AgentRole" / "AgentRole.md").read_text(encoding="utf-8"))
    assert page.building_blocks == ["http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"]
    assert page.content_op
    assert "roles they play" in page.text
    assert "which agent does play this role" in page.text


def test_pattern_document_combines_owl_file_and_odpa_page(mini, tmp_path):
    files = _index(mini, tmp_path)
    pages = library.index_odpa_pages(mini["library"] / "odpa")
    canon = library.canonical_iris([mini["search_set"]])
    res = library.resolve_stem("github", "agentrole", files, canon, {}, pages=pages)
    assert res.page == "AgentRole/AgentRole.md"
    doc = library.pattern_document(res, {"odpa": mini["library"] / "odpa"})
    toks = set(doc.split())
    assert {"agent", "role", "intent", "competency"} - toks == {"intent", "competency"}
    assert "roles" in toks or "role" in toks
    assert "play" in toks                                    # from the page text


def test_categories_follow_the_library(mini, tmp_path):
    cat = library.categorize
    assert cat("http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl", None)[1] is True
    assert cat("http://www.ontologydesignpatterns.org/ont/dul/DUL.owl", None)[1] is False
    assert cat("http://www.ontologydesignpatterns.org/ont/dul/IOLite.owl", None)[1] is False
    assert cat("http://www.ontologydesignpatterns.org/ont/d0.owl", None)[1] is False
    assert cat("http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl", None)[1] is False
    assert cat("http://www.w3.org/ns/ssn/", None)[1] is False
    page = library.OdpaPage(["http://w3id.org/daselab/onto/trajectory"], "x", True)
    assert cat("http://w3id.org/daselab/onto/trajectory", page)[1] is True
    assert cat("http://w3id.org/CEON/ontology/actorODP/", None)[0] == "external_odp"


def test_pattern_map_round_trip(mini, tmp_path):
    files = _index(mini, tmp_path)
    canon = library.canonical_iris([mini["search_set"]])
    res = [library.resolve_stem("github", s, files, canon, {}, pages={})
           for s in ("agentrole", "dul")]
    p = tmp_path / "map.csv"
    library.write_pattern_map(p, res)
    back = library.read_pattern_map(p)
    assert [(r.dataset, r.stem, [f.relpath for f in r.files], r.content_odp)
            for r in back] == \
        [(r.dataset, r.stem, [f.relpath for f in r.files], r.content_odp) for r in res]


def test_a_chooser_decides_between_declaring_copies(mini, tmp_path):
    # a second file declaring the agentrole IRI, on a shorter path
    copy = mini["library"] / "odpa" / "Copies" / "agentrole.owl"
    copy.parent.mkdir(parents=True)
    copy.write_text((mini["library"] / "odpa" / "AgentRole" / "agentrole.owl")
                    .read_text(encoding="utf-8"), encoding="utf-8")
    files = _index(mini, tmp_path)
    canon = library.canonical_iris([mini["search_set"]])
    own = library.resolve_stem("github", "agentrole", files, canon, {}, pages={})
    assert own.files[0].relpath == "AgentRole/agentrole.owl"
    picked = library.resolve_stem("github", "agentrole", files, canon, {}, pages={},
                                  choose=lambda iri, label: ("odpa", "Copies/agentrole.owl"))
    assert picked.files[0].relpath == "Copies/agentrole.owl"
    assert picked.n_library_copies == 2
    # a chooser that finds nothing leaves the library's own rule in charge
    none = library.resolve_stem("github", "agentrole", files, canon, {}, pages={},
                                choose=lambda iri, label: None)
    assert none.files[0].relpath == "AgentRole/agentrole.owl"


def test_the_release_builders_rule_is_used_when_available(mini, tmp_path):
    if library.pattern_files_module() is None:
        import pytest
        pytest.skip("MultiSource/pattern_files.py is not present")
    choose = library.builder_chooser({"odpa": mini["library"] / "odpa"},
                                     cache_path=tmp_path / "declared.json")
    agentrole = "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"
    assert choose(agentrole, "agentrole") == ("odpa", "AgentRole/agentrole.owl")
    assert choose("http://example.org/nothing-declares-this", "x") is None
    assert (tmp_path / "declared.json").is_file()
    again = library.builder_chooser({"odpa": mini["library"] / "odpa"},
                                    cache_path=tmp_path / "declared.json")
    assert again(agentrole, "agentrole") == ("odpa", "AgentRole/agentrole.owl")


def test_mask_includes_attached_pattern_files_outside_the_libraries(mini, tmp_path):
    from conftest import ttl
    extra = tmp_path / "object.ttl"
    extra.write_text(ttl("<http://example.net/smartenv/object#Thing> a owl:Class .\n",
                         "http://example.net/smartenv/object"), encoding="utf-8")
    files = _index(mini, tmp_path)
    assert not library.pattern_mask(files)("http://example.net/smartenv/object#Other")
    mask = library.pattern_mask(files, extra_files=[extra])
    assert mask("http://example.net/smartenv/object#Other")
    assert mask("http://example.net/smartenv/object#Thing")
    assert not mask("http://acme.org/one#Robot")


def test_without_canonical_iris_the_page_is_found_from_the_verified_file(mini, tmp_path):
    # Paper & Repository stems have no searched IRI: the ODPA page is found from
    # the ontology IRI their attached file declares, by the rule GitHub stems use
    files = _index(mini, tmp_path)
    pages = library.index_odpa_pages(mini["library"] / "odpa")
    good = mini["library"] / "odpa" / "AgentRole" / "agentrole.owl"
    res = library.resolve_stem("noOBO", "agentrole", files, {}, {"agentrole": [good]},
                               pages=pages)
    assert res.source == "library" and res.verified          # D-5: the library copy
    assert res.page == "AgentRole/AgentRole.md"
    assert res.category == "odpa_cp"
    bad = mini["corpus"] / "github" / "beta_proj_three" / "patterns" / "agentrole.owl"
    res2 = library.resolve_stem("noOBO", "agentrole", files, {}, {"agentrole": [bad]},
                                pages=pages)
    # ex1.owl is no building block of the page; as for every library file, the
    # page of its own folder, named after the stem, is the fallback
    assert res2.files[0].relpath == "AgentRole/ex1.owl"
    assert res2.page == "AgentRole/AgentRole.md"
    canon = {"agentrole": {"http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl"}}
    assert library.resolve_stem("github", "agentrole", files, canon, {},
                                pages=pages).page == res2.page   # one rule


def test_library_files_are_ordered_by_their_path_strings(tmp_path):
    # run.json's library digest hashes the files in this order. Path objects
    # sort case-folded on Windows and per path component everywhere, so a
    # Linux run would record another digest for the same files; the plain
    # (library, relpath) string order is the same on every platform.
    root = tmp_path / "lib"
    for rel in ("a/z.ttl", "a-c.ttl", "B/y.ttl"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        name = rel.replace("/", "_").replace("-", "_").replace(".ttl", "")
        p.write_text("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                     f"<http://example.org/{name}> a owl:Ontology .\n", encoding="utf-8")
    files = library.index_library({"lib": root})
    assert [f.relpath for f in files] == ["B/y.ttl", "a-c.ttl", "a/z.ttl"]


def test_the_library_digest_hashes_library_path_and_content_in_that_order(tmp_path):
    import hashlib
    root = tmp_path / "lib"
    root.mkdir()
    for name in ("one", "Two"):
        (root / f"{name}.ttl").write_text(
            "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
            f"<http://example.org/{name}> a owl:Ontology .\n", encoding="utf-8")
    files = library.index_library({"lib": root})
    want = "\n".join(f"lib|{f.relpath}|{hashlib.sha256((root / f.relpath).read_bytes()).hexdigest()}"
                     for f in files)
    assert [f.relpath for f in files] == ["Two.ttl", "one.ttl"]
    assert library.library_digest(files) == hashlib.sha256(want.encode()).hexdigest()
