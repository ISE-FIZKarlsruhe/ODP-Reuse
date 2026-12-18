"""build_provenance.py: where every released ontology file came from, and under which licence.

Review item M11. A GitHub row's source is the download that wrote its file: the
original build's download log for the 1,887 ids of v1.0.0-v1.2.0, the log of
the monthly harvest run that added it otherwise (those logs live in GitHub
Actions artifacts that expire in 2027). Several URLs can write one folder
(one per pattern the file matched, or two files with the same name); the
builder kept the last, and the logged byte count says which. A Paper & Repo or
DOS-DP row has no download record: its source is the IRI the file declares.
The licence is the repository's (GitHub API, one cached call per repository),
else the one the file declares in its header.
"""
import csv
import json
import zipfile
from pathlib import Path

import pytest

import build_provenance as bp

ORIG_URL1 = "https://github.com/acme/onto-repo/blob/1111111111111111111111111111111111111111/src/thing.owl"
ORIG_URL2 = "https://github.com/acme/onto-repo/blob/2222222222222222222222222222222222222222/docs/My%20Thing/thing.owl"
HARV_URL = "https://github.com/beta/models/blob/3333333333333333333333333333333333333333/a/b/model.ttl"
FAIL_URL = "https://github.com/gamma/gone/blob/4444444444444444444444444444444444444444/x.owl"
RDF = ('<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
       'xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:dcterms="http://purl.org/dc/terms/">\n'
       '<owl:Ontology rdf:about="{iri}">{extra}</owl:Ontology>\n</rdf:RDF>\n')
LOG_COLUMNS = ["pattern_label", "pattern_iri", "match_label", "sanitized_label", "url", "saved_as",
               "pattern_files_copied", "status", "message"]


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def log_row(oid, repo, url, size=None, status="ok", message=None):
    msg = message or (f"downloaded ({size} bytes)" if size is not None else "404 Not Found")
    return ["agentrole", "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl", repo, oid, url,
            "", 1, status, msg]


@pytest.fixture()
def fx(tmp_path):
    corpus, release = tmp_path / "corpus", tmp_path / "release"
    texts = {
        ("github", "acme_onto-repo_thing", "owl"): RDF.format(iri="http://ex.org/thing", extra=""),
        ("github", "beta_models_model", "ttl"): "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                                                 "<http://ex.org/model> a owl:Ontology .\n",
        ("github", "acme_onto-repo_changed", "owl"): RDF.format(iri="http://ex.org/changed", extra=""),
        ("noOBO", "BCI", "owl"): RDF.format(
            iri="https://w3id.org/BCI-ontology",
            extra='<owl:versionIRI rdf:resource="https://w3id.org/BCI-ontology/2.0"/>'
                  '<dcterms:license rdf:resource="https://creativecommons.org/licenses/by/4.0/legalcode"/>'),
    }
    texts[("noOBO", "MONaction", "owl")] = (       # file named unlike its folder; IRI from xml:base
        '<?xml version="1.0"?>\n<rdf:RDF xmlns="http://www.w3.org/2002/07/owl#" xml:base="https://w3id.org/MON/action.owl"'
        ' xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n<Ontology rdf:about=""/>\n</rdf:RDF>\n')
    texts[("noOBO", "CEONactor", "owl")] = RDF.format(iri="http://w3id.org/CEON/ontology/actor", extra="")
    names = {"MONaction": "action"}
    rows = []
    for (ds, oid, ext), text in texts.items():
        d = corpus / ds / oid
        d.mkdir(parents=True)
        f = d / f"{names.get(oid, oid)}.{ext}"
        f.write_text(text, encoding="utf-8", newline="\n")
        rows.append({"ontology_id": oid, "dataset": ds, "content_sha256": bp.sha256_file(f),
                     "parsed": "ok", "declared_iris": ""})
    (corpus / "github" / "gamma_gone_x").mkdir(parents=True)
    rows.append({"ontology_id": "gamma_gone_x", "dataset": "github", "content_sha256": "",
                 "parsed": "NoOntologyFile", "declared_iris": ""})
    write_csv(release / "MANIFEST.csv", list(rows[0]), [list(r.values()) for r in rows])
    write_csv(release / "additions" / "v1.3.0.csv", ["ontology_id", "dataset"],
              [["beta_models_model", "github"], ["gamma_gone_x", "github"]])
    size = lambda ds, oid, ext: (corpus / ds / oid / f"{oid}.{ext}").stat().st_size  # noqa: E731
    write_csv(tmp_path / "orig_log.csv", LOG_COLUMNS, [
        log_row("acme_onto-repo_thing", "acme/onto-repo", ORIG_URL1, 99999),
        log_row("acme_onto-repo_thing", "acme/onto-repo", ORIG_URL2, size("github", "acme_onto-repo_thing", "owl")),
        log_row("acme_onto-repo_thing", "acme/onto-repo", ORIG_URL2,
                message="already downloaded this run | downloaded (12 bytes)"),
        log_row("acme_onto-repo_changed", "acme/onto-repo",
                "https://github.com/acme/onto-repo/blob/5555555555555555555555555555555555555555/changed.owl", 7),
    ])
    harvest = tmp_path / "harvest-1"
    write_csv(harvest / "github_dataset" / "download_log.csv", LOG_COLUMNS, [
        log_row("beta_models_model", "beta/models", HARV_URL, size("github", "beta_models_model", "ttl")),
        log_row("gamma_gone_x", "gamma/gone", FAIL_URL, status="error"),
    ])
    write_csv(harvest / "out" / "MANIFEST.csv", ["ontology_id", "dataset", "content_sha256"],
              [["beta_models_model", "github", rows[1]["content_sha256"]]])
    snapshot = tmp_path / "github_dataset.zip"
    with zipfile.ZipFile(snapshot, "w") as z:
        z.write(corpus / "github" / "acme_onto-repo_thing" / "acme_onto-repo_thing.owl",
                "github_dataset/acme_onto-repo_thing/acme_onto-repo_thing.owl")
    # the Paper & Repo collection, whose members keep the dates the files were saved
    # on, then a later snapshot holding the files converted since
    collected, later = tmp_path / "pr_collected.zip", tmp_path / "pr_later.zip"

    def member(z, name, date, path=None, text=None):
        z.writestr(zipfile.ZipInfo(name, date), path.read_bytes() if path else text)

    with zipfile.ZipFile(collected, "w") as z:
        member(z, "Ontologies_reusingODPs/BCI/BCI.owl", (2025, 9, 28, 17, 14, 0), corpus / "noOBO" / "BCI" / "BCI.owl")
        member(z, "Ontologies_reusingODPs/MONaction/action.owl", (2025, 10, 9, 8, 0, 0),
               corpus / "noOBO" / "MONaction" / "action.owl")
        member(z, "Ontologies_reusingODPs/MONaction/patterns/DUL.owl", (2025, 10, 30, 9, 0, 0), text="<rdf:RDF/>")
        member(z, "Ontologies_reusingODPs/CEONactor/CEONactor.ttl", (2025, 10, 10, 18, 42, 0),
               text="<http://w3id.org/CEON/ontology/actor> a <x> .")
    with zipfile.ZipFile(later, "w") as z:
        member(z, "Ontologies_reusingODPs/notOBO/CEONactor/CEONactor.owl", (2025, 11, 25, 10, 0, 0),
               corpus / "noOBO" / "CEONactor" / "CEONactor.owl")
    cache = tmp_path / "licences.json"
    cache.write_text(json.dumps({"acme/onto-repo": {"status": 200, "full_name": "acme/onto-repo",
                                                    "license_spdx": "MIT"},
                                 "beta/models": {"status": 200, "full_name": "beta/models",
                                                 "license_spdx": None},
                                 "gamma/gone": {"status": 404}}), encoding="utf-8")
    return {"tmp": tmp_path, "corpus": corpus, "release": release, "harvest": harvest,
            "snapshot": snapshot, "pr": [collected, later], "cache": cache}


def run(fx, *extra) -> dict:
    out = fx["tmp"] / "provenance.csv"
    rc = bp.main(["--release", str(fx["release"]), "--corpus", str(fx["corpus"]),
                  "--original-log", str(fx["tmp"] / "orig_log.csv"), "--original-date", "2025-10-30",
                  "--original-snapshot", str(fx["snapshot"]),
                  "--pr-snapshot", str(fx["pr"][0]), "--pr-snapshot", str(fx["pr"][1]),
                  "--harvest", "v1.3.0", "42466505380", "2026-11-08", str(fx["harvest"]),
                  "--licence-cache", str(fx["cache"]), "--out", str(out), *extra])
    assert rc == 0
    with out.open(encoding="utf-8", newline="") as fh:
        return {(r["dataset"], r["ontology_id"]): r for r in csv.DictReader(fh)}


def test_every_manifest_row_gets_exactly_one_row_with_the_required_columns(fx):
    rows = run(fx)

    assert len(rows) == 7
    for col in ("dataset", "ontology_id", "source_kind", "repository", "source_url", "commit_sha",
                "path_in_repo", "retrieved_at", "harvest_run", "license_spdx", "license_source"):
        assert col in next(iter(rows.values()))


def test_the_download_whose_byte_count_matches_the_archived_file_is_the_source(fx):
    r = run(fx)[("github", "acme_onto-repo_thing")]

    assert r["source_kind"] == "github_search_original"
    assert r["repository"] == "acme/onto-repo"
    assert r["source_url"] == ORIG_URL2          # commit-pinned blob URL
    assert r["commit_sha"] == "2" * 40
    assert r["path_in_repo"] == "docs/My Thing/thing.owl"
    assert r["retrieved_at"] == "2025-10-30"
    assert r["harvest_run"] == ""
    assert r["content_check"] == "sha256"        # identical to the snapshot member too


def test_a_file_changed_after_its_download_is_marked_modified(fx):
    r = run(fx)[("github", "acme_onto-repo_changed")]

    assert r["source_url"].endswith("/changed.owl")
    assert r["content_check"] == "modified"


def test_a_harvest_row_comes_from_the_run_that_added_it(fx):
    r = run(fx)[("github", "beta_models_model")]

    assert r["source_kind"] == "github_search_harvest"
    assert r["harvest_run"] == "42466505380"
    assert r["retrieved_at"] == "2026-11-08"
    assert r["source_url"] == HARV_URL
    assert r["path_in_repo"] == "a/b/model.ttl"
    assert r["content_check"] == "sha256"        # the harvest's manifest hashed the same bytes


def test_a_failed_download_keeps_its_source_and_says_so(fx):
    r = run(fx)[("github", "gamma_gone_x")]

    assert r["source_url"] == FAIL_URL
    assert r["source_basis"] == "download_log_failed"
    assert r["content_check"] == "no_file"


def test_the_repository_licence_comes_first_then_the_files_own(fx):
    rows = run(fx)

    assert (rows[("github", "acme_onto-repo_thing")]["license_spdx"],
            rows[("github", "acme_onto-repo_thing")]["license_source"]) == ("MIT", "github_repository")
    # no repository licence, no statement in the file
    assert rows[("github", "beta_models_model")]["license_spdx"] == "NONE"
    assert rows[("github", "gamma_gone_x")]["license_source"] == "github_repository_unavailable"


def test_the_files_own_licence_stays_visible_when_the_repositorys_wins(fx):
    f = fx["corpus"] / "github" / "acme_onto-repo_changed" / "acme_onto-repo_changed.owl"
    f.write_text(RDF.format(iri="http://ex.org/changed", extra='<dcterms:license rdf:resource='
                            '"http://creativecommons.org/licenses/by-sa/4.0/"/>'), encoding="utf-8")
    r = run(fx)[("github", "acme_onto-repo_changed")]

    assert (r["license_spdx"], r["license_source"], r["license_in_file"]) == (
        "MIT", "github_repository", "CC-BY-SA-4.0")


def test_a_licence_url_that_maps_to_no_spdx_id_is_kept_as_given(fx):
    f = fx["corpus"] / "noOBO" / "BCI" / "BCI.owl"
    f.write_text(RDF.format(iri="https://w3id.org/BCI-ontology", extra='<dcterms:license rdf:resource='
                            '"https://example.org/our-terms"/>'), encoding="utf-8")
    r = run(fx)[("noOBO", "BCI")]

    assert (r["license_spdx"], r["license_source"], r["license_in_file"]) == (
        "NOASSERTION", "file_header", "https://example.org/our-terms")
    # and a file that states nothing leaves the column empty
    assert run(fx)[("github", "acme_onto-repo_thing")]["license_in_file"] == ""


def test_a_paper_and_repo_row_is_sourced_from_the_iri_it_declares(fx):
    r = run(fx)[("noOBO", "BCI")]

    assert r["source_kind"] == "paper_and_repository"
    assert r["source_url"] == "https://w3id.org/BCI-ontology/2.0"     # the version IRI first
    assert r["source_basis"] == "version_iri"
    assert r["repository"] == ""
    assert (r["license_spdx"], r["license_source"]) == ("CC-BY-4.0", "file_header")
    # saved with these bytes on the day its collection member was written
    assert (r["content_check"], r["retrieved_at"]) == ("sha256", "2025-09-28")


PR_URL = ("https://raw.githubusercontent.com/acme/pr-onto/"
          "6666666666666666666666666666666666666666/ontologies/bci%20v2.owl")


def listed_downloads(fx, rows):
    p = fx["tmp"] / "pr_additions.csv"
    write_csv(p, ["dataset", "ontology_id", "url", "sha256"], rows)
    return p


def test_a_paper_and_repo_row_added_from_a_download_list_is_sourced_from_that_download(fx):
    # stage_pr_additions.py fetched it from this commit-pinned URL: that is where the
    # file came from, whatever IRI it declares (example.org, say)
    sha = bp.sha256_file(fx["corpus"] / "noOBO" / "BCI" / "BCI.owl")
    listed = listed_downloads(fx, [["noOBO", "BCI", PR_URL, sha]])
    rows = run(fx, "--pr-sources", str(listed))
    r = rows[("noOBO", "BCI")]

    assert (r["source_url"], r["source_basis"]) == (PR_URL, "download_list")
    assert (r["repository"], r["commit_sha"], r["path_in_repo"]) == (
        "acme/pr-onto", "6" * 40, "ontologies/bci v2.owl")
    assert r["source_kind"] == "paper_and_repository"
    # the licence is the one the file states, as for every Paper & Repository row
    assert (r["license_spdx"], r["license_source"]) == ("CC-BY-4.0", "file_header")
    # an unlisted row keeps the IRI it declares
    assert rows[("noOBO", "MONaction")]["source_basis"] == "ontology_iri"


def test_a_listed_download_with_the_reviewed_bytes_is_checked_by_its_listed_sha256(fx):
    # CEONactor's file differs from the collection's (it is marked modified without
    # the list); the list records the hash of the file that was reviewed and staged
    sha = bp.sha256_file(fx["corpus"] / "noOBO" / "CEONactor" / "CEONactor.owl")
    listed = listed_downloads(fx, [["noOBO", "CEONactor", PR_URL, sha]])
    r = run(fx, "--pr-sources", str(listed))[("noOBO", "CEONactor")]

    assert r["content_check"] == "sha256"


def test_a_listed_download_whose_bytes_are_not_the_reviewed_ones_is_marked_modified(fx):
    # BCI's bytes are in the collection, but not the bytes the list says were reviewed
    listed = listed_downloads(fx, [["noOBO", "BCI", PR_URL, "0" * 64]])
    r = run(fx, "--pr-sources", str(listed))[("noOBO", "BCI")]

    assert r["content_check"] == "modified"


def test_a_paper_and_repo_file_named_unlike_its_folder_is_still_found_in_the_collection(fx):
    r = run(fx)[("noOBO", "MONaction")]

    assert (r["content_check"], r["retrieved_at"]) == ("sha256", "2025-10-09")
    assert (r["source_url"], r["source_basis"]) == ("https://w3id.org/MON/action.owl", "ontology_iri")


def test_a_paper_and_repo_file_changed_after_its_collection_is_marked_modified(fx):
    # collected as CEONactor.ttl on 2025-10-10, released as the RDF/XML conversion of
    # a later snapshot, whose member dates record its reorganisation, not a retrieval
    r = run(fx)[("noOBO", "CEONactor")]

    assert (r["content_check"], r["retrieved_at"]) == ("modified", "2025-10-10")


@pytest.mark.parametrize("text, iri", [
    ('<rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"><Ontology rdf:about="http://a.org/x"/>', "http://a.org/x"),
    ('<rdf:RDF xml:base="http://a.org/y.owl"><owl:Ontology rdf:about=""/>', "http://a.org/y.owl"),
    ('<rdf:RDF xml:base="http://a.org/z"><owl:Ontology rdf:about="#"/>', "http://a.org/z"),
    ('<rdf:Description rdf:about="http://a.org/d">\n <rdf:type rdf:resource='
     '"http://www.w3.org/2002/07/owl#Ontology"/>', "http://a.org/d"),
    ('<http://a.org/t> a owl:Ontology .', "http://a.org/t"),
    ('<owl:Ontology rdf:about="urn:x"/><owl:Ontology rdf:about="http://a.org/second"/>', "http://a.org/second"),
    ('<owl:Class rdf:about="http://a.org/C"/>', ""),
])
def test_the_declared_ontology_iri_is_read_from_the_header(text, iri):
    assert bp.ontology_iri_in_text(text) == iri


def test_licences_are_fetched_once_per_repository_and_cached(fx, monkeypatch):
    fx["cache"].write_text("{}", encoding="utf-8")
    calls = []

    def fake(repo):
        calls.append(repo)
        return {"status": 200, "full_name": repo, "license_spdx": "Apache-2.0"}

    monkeypatch.setattr(bp, "fetch_repository", fake)
    rows = run(fx, "--fetch-licences")

    assert sorted(calls) == ["acme/onto-repo", "beta/models", "gamma/gone"]
    assert rows[("github", "acme_onto-repo_changed")]["license_spdx"] == "Apache-2.0"
    assert set(json.loads(fx["cache"].read_text(encoding="utf-8"))) == set(calls)
    calls.clear()
    run(fx, "--fetch-licences")
    assert calls == []


def test_without_fetching_an_uncached_repository_is_not_asserted(fx):
    fx["cache"].write_text("{}", encoding="utf-8")
    r = run(fx)[("github", "acme_onto-repo_thing")]

    assert (r["license_spdx"], r["license_source"]) == ("NOASSERTION", "github_repository_not_fetched")


@pytest.mark.parametrize("url, spdx", [
    ("https://creativecommons.org/licenses/by/4.0/legalcode", "CC-BY-4.0"),
    ("http://creativecommons.org/licenses/by-sa/3.0/", "CC-BY-SA-3.0"),
    ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0-1.0"),
    ("https://opensource.org/licenses/MIT", "MIT"),
    ("http://www.apache.org/licenses/LICENSE-2.0", "Apache-2.0"),
    ("https://w3id.org/italia/controlled-vocabulary/licences/A21_CCBY40", "CC-BY-4.0"),
    ("https://spdx.org/licenses/CC-BY-4.0", "CC-BY-4.0"),
    ("https://example.org/our-terms", ""),
    # licences named rather than linked (guards added with the literal support)
    ("CC BY-NC-SA 4.0", "CC-BY-NC-SA-4.0"),
    ("Creative Commons Attribution-NonCommercial-ShareAlike 4.0", "CC-BY-NC-SA-4.0"),
    ("MIT License", "MIT"),
    ("Apache License, Version 2.0", "Apache-2.0"),
    ("CC0", "CC0-1.0"),
    ("https://example.org/submit", ""),                    # "mit" inside an unknown URL names nothing
    ("Copyright 2020 by ACME, all rights reserved", ""),
])
def test_licence_urls_map_to_spdx(url, spdx):
    assert bp.spdx_of(url) == spdx


def test_a_licence_is_read_from_the_header_only_as_a_licence_statement():
    rdfxml = '<dcterms:license rdf:resource="http://creativecommons.org/licenses/by/3.0/"/>'
    turtle = "<http://ex.org/o> <http://purl.org/dc/terms/license> <https://creativecommons.org/licenses/by-sa/4.0/> ."
    mention = "rdfs:seeAlso <https://creativecommons.org/licenses/by/4.0/>"

    assert bp.licence_in_text(rdfxml) == ("CC-BY-3.0", "http://creativecommons.org/licenses/by/3.0/")
    assert bp.licence_in_text(turtle)[0] == "CC-BY-SA-4.0"
    assert bp.licence_in_text(mention) == ("", "")


CC_BY = "https://creativecommons.org/licenses/by/4.0/"


@pytest.mark.parametrize("text, expected", [
    # RDF/XML, the value as element text, typed or not
    (f"<dcterms:license>{CC_BY}</dcterms:license>", ("CC-BY-4.0", CC_BY)),
    ('<dct:license rdf:datatype="http://www.w3.org/2001/XMLSchema#anyURI">http://opensource.org/licenses/MIT'
     "</dct:license>", ("MIT", "http://opensource.org/licenses/MIT")),
    # Turtle, a literal after a prefixed or a full predicate
    (f'dcterms:license "{CC_BY}"^^xsd:anyURI ;', ("CC-BY-4.0", CC_BY)),
    (f'<http://purl.org/dc/terms/license> "{CC_BY}"^^xsd:string ;', ("CC-BY-4.0", CC_BY)),
    # OWL/XML annotations, full or abbreviated property
    ('<Annotation>\n  <AnnotationProperty IRI="http://creativecommons.org/ns#license"/>\n'
     f"  <Literal>{CC_BY}</Literal>\n</Annotation>", ("CC-BY-4.0", CC_BY)),
    ('<Annotation><AnnotationProperty abbreviatedIRI="dcterms:license"/>'
     f'<Literal datatypeIRI="http://www.w3.org/2001/XMLSchema#anyURI">{CC_BY}</Literal></Annotation>',
     ("CC-BY-4.0", CC_BY)),
    # functional syntax, and the OMG specification-metadata page for MIT
    ('Annotation(sm:license "http://www.omg.org/techprocess/ab/SpecificationMetadata/MITLicense"^^xsd:anyURI)',
     ("MIT", "http://www.omg.org/techprocess/ab/SpecificationMetadata/MITLicense")),
    # a licence named, not linked
    ("<term:license>CC BY-SA 4.0</term:license>", ("CC-BY-SA-4.0", "CC BY-SA 4.0")),
    ('dct:license "Creative Commons Attribution 4.0 International" .', ("CC-BY-4.0",
                                                                         "Creative Commons Attribution 4.0 International")),
    # declaring the property is no statement
    ("dcterms:license a owl:AnnotationProperty .", ("", "")),
    ('<owl:AnnotationProperty rdf:about="http://purl.org/dc/terms/license"/>', ("", "")),
    ('<Declaration>\n  <AnnotationProperty IRI="http://purl.org/dc/terms/license"/>\n</Declaration>', ("", "")),
])
def test_a_licence_given_as_a_literal_is_read_too(text, expected):
    # 275 v1.4.0 headers state their licence as a literal: CEON, kg4cut, MachPP, ...
    assert bp.licence_in_text(text) == expected


def test_the_builders_folder_name_explains_ids_a_naive_mapping_misses():
    # 175 of the 1,887 original ids: the URL's file name holds characters the
    # builder replaces (%20, %3C, an apostrophe), so owner_repo + Path(url).stem misses them
    url = "https://github.com/taurenshaman/semantic-web/blob/0/x/Innovation-ISO%2037120%20Themes.owl"

    assert bp.builder_id("taurenshaman/semantic-web", url) == \
        "taurenshaman_semantic-web_Innovation-ISO_2037120_20Themes"


FOLDER_CASES = [
    ("taurenshaman/semantic-web", "https://github.com/t/s/blob/0/x/Innovation-ISO%2037120%20Themes.owl"),
    ("acme/onto-repo", "https://github.com/acme/onto-repo/blob/0/docs/My%20Thing/thing.owl"),
    ("o'brien/a b", "https://raw.githubusercontent.com/o/a/0/dir/%3Cx%3E.ttl?raw=true"),
    ("__x__/.y.", "https://github.com/x/y/blob/0/dir/"),
    ("", "https://github.com/x/y/blob/0/no-extension"),
    ("\u00fcber/repo", "https://github.com/u/r/blob/0/caf\u00e9.rdf"),
]


@pytest.mark.parametrize("label, url", FOLDER_CASES)
def test_the_folder_name_is_the_builders_own(label, url, monkeypatch):
    # sanitize_label is copied so that this script does not need requests; guard the copy
    pytest.importorskip("requests")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "MultiSource"))
    import build_github_dataset as bgd

    assert bp.sanitize_label(label) == bgd.sanitize_label(label)
    assert bp.builder_id(label, url) == f"{bgd.sanitize_label(label)}_{bgd.url_filename_stem(url)}"
