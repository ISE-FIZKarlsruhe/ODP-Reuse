"""Tests for pattern_files: which library file is a searched pattern's file.

Up to v1.4.0 the harvester attached the shortest-path library file whose TEXT
CONTAINED the searched IRI. A file that imports or mentions a pattern then stood
in for it: the ODPA example AgentRole/ex1.owl, which imports agentrole.owl, was
attached as "agentrole", and Bag/bag.owl, which imports collectionentity.owl and
the annotation schema, as "collectionentity" and "cpannotationschema". 284 of the
893 released GitHub pairs of v1.4.0 were measured on such a substitute. A
pattern's file is the file that DECLARES the IRI as its ontology IRI.
"""
from pathlib import Path

import pytest

import pattern_files as pf

ODP = "http://www.ontologydesignpatterns.org"
AGENTROLE = f"{ODP}/cp/owl/agentrole.owl"
OBJECTROLE = f"{ODP}/cp/owl/objectrole.owl"
BAG = f"{ODP}/cp/owl/bag.owl"
COLLECTIONENTITY = f"{ODP}/cp/owl/collectionentity.owl"
CPANN = f"{ODP}/schemas/cpannotationschema.owl"
EX1 = f"{ODP}/cp/examples/agentrole/ex1.owl"
GEOI = "http://aurioldegbelo.github.io/geoi"
FUN = "http://example.org/odp/functional"


def rdfxml(iri: str, *, imports=(), comment: str = "", version: str = "") -> str:
    """An RDF/XML pattern file declaring ``iri``, as the ODPA files are written."""
    imp = "".join(f'\n    <owl:imports rdf:resource="{i}"/>' for i in imports)
    ver = f'\n    <owl:versionIRI rdf:resource="{version}"/>' if version else ""
    com = f"\n    <rdfs:comment>{comment}</rdfs:comment>" if comment else ""
    return f'''<?xml version="1.0"?>
<rdf:RDF xmlns="{iri}#"
    xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
    xmlns:owl="http://www.w3.org/2002/07/owl#"
    xml:base="{iri}">
  <owl:Ontology rdf:about="">{imp}{ver}{com}
  </owl:Ontology>
  <owl:Class rdf:about="{iri}#Thing1"/>
</rdf:RDF>
'''


OWL_XML = f'''<?xml version="1.0"?>
<!DOCTYPE Ontology [
    <!ENTITY xsd "http://www.w3.org/2001/XMLSchema#" >
]>
<Ontology xmlns="http://www.w3.org/2002/07/owl#"
     xml:base="{GEOI}"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
     ontologyIRI="{GEOI}">
    <Prefix name="" IRI="{GEOI}#"/>
    <Declaration>
        <Class IRI="#Observation"/>
    </Declaration>
    <SubClassOf>
        <Class IRI="#Observation"/>
        <Class IRI="#Observation"/>
    </SubClassOf>
</Ontology>
'''

FUNCTIONAL = f'''Prefix(:=<{FUN}#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)

Ontology(<{FUN}>
Declaration(Class(:Thing2))
)
'''

TURTLE = '''@prefix owl: <http://www.w3.org/2002/07/owl#> .
<https://w3id.org/hacid/onto/data/> a owl:Ontology ;
    owl:versionIRI <https://w3id.org/hacid/onto/data/1.0> .
<https://w3id.org/hacid/onto/data/Dataset> a owl:Class .
'''

HTML = f'''<!DOCTYPE html><html><body>
<p>The Agent Role pattern lives at <a href="{AGENTROLE}">{AGENTROLE}</a>.</p>
</body></html>
'''


def put(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def library(tmp_path):
    """A small ODPA-like library with the substitutes the old rule chose."""
    lib = tmp_path / "patterns-repository"
    put(lib, "AgentRole/agentrole.owl", rdfxml(AGENTROLE, imports=[OBJECTROLE, CPANN]))
    # shorter path than agentrole.owl, imports agentrole and objectrole
    put(lib, "AgentRole/ex1.owl", rdfxml(EX1, imports=[CPANN, OBJECTROLE, AGENTROLE]))
    put(lib, "AgentRole/DUL.owl", HTML)
    put(lib, "Bag/bag.owl", rdfxml(BAG, imports=[COLLECTIONENTITY, CPANN]))
    put(lib, "CollectionEntity/collectionentity.owl", rdfxml(COLLECTIONENTITY, imports=[CPANN]))
    put(lib, "Place/cpannotationschema.owl", rdfxml(CPANN))
    put(lib, "Situation/cpannotationschema.owl", rdfxml(CPANN))
    put(lib, "Auriol_Degbelo/geoi-20200810.owl", OWL_XML)
    put(lib, "Functional/functional.owl", FUNCTIONAL)
    put(lib, "HACID/data.ttl", TURTLE)
    put(lib, "AgentRole/AgentRole.md", f"See {AGENTROLE}")
    return lib


@pytest.fixture
def index(library):
    return pf.build_library_index([library])


def rel(path: Path | None, library: Path) -> str | None:
    return None if path is None else path.relative_to(library).as_posix()


# ------------------------------------------------------------ the defect cases

def test_ex1_which_imports_agentrole_is_never_chosen_for_agentrole(index, library):
    chosen = pf.select_pattern_file(index, AGENTROLE, "agentrole")

    assert rel(chosen, library) == "AgentRole/agentrole.owl"


def test_bag_is_never_chosen_for_collectionentity(index, library):
    chosen = pf.select_pattern_file(index, COLLECTIONENTITY, "collectionentity")

    assert rel(chosen, library) == "CollectionEntity/collectionentity.owl"


def test_cpannotationschema_resolves_to_cpannotationschema_owl_not_bag(index, library):
    chosen = pf.select_pattern_file(index, CPANN, "cpannotationschema")

    # two identical copies declare it; neither folder is named after the label,
    # so the shorter path wins
    assert rel(chosen, library) == "Place/cpannotationschema.owl"


def test_an_iri_that_files_only_import_resolves_to_no_file(index):
    # objectrole.owl is imported by agentrole.owl and ex1.owl but declared by none
    assert pf.select_pattern_file(index, OBJECTROLE, "objectrole") is None


def test_an_iri_no_file_declares_gives_none(index):
    assert pf.select_pattern_file(index, f"{ODP}/cp/owl/nosuchpattern.owl", "nosuchpattern") is None


def test_a_mentioning_html_page_is_not_a_pattern_file(index, library):
    files = {rel(p, library) for paths in index.values() for p in paths}

    assert "AgentRole/DUL.owl" not in files
    assert "AgentRole/AgentRole.md" not in files


# ---------------------------------------------------- how declarations are read

def test_an_owl_xml_file_resolves_by_regex(index, library):
    chosen = pf.select_pattern_file(index, GEOI, "geoi")

    assert rel(chosen, library) == "Auriol_Degbelo/geoi-20200810.owl"


def test_a_functional_syntax_file_resolves_by_regex(index, library):
    chosen = pf.select_pattern_file(index, FUN, "functional")

    assert rel(chosen, library) == "Functional/functional.owl"


def test_a_turtle_ontology_iri_and_its_version_iri_both_resolve(index, library):
    assert rel(pf.select_pattern_file(index, "https://w3id.org/hacid/onto/data/", "data"),
               library) == "HACID/data.ttl"
    assert rel(pf.select_pattern_file(index, "https://w3id.org/hacid/onto/data/1.0", "1.0"),
               library) == "HACID/data.ttl"


def test_the_searched_iri_is_matched_after_normalisation(index, library):
    # scheme, a leading www., host case and a trailing '#' or '/' are ignored
    for variant in ("https://ontologydesignpatterns.org/cp/owl/agentrole.owl#",
                    "http://WWW.OntologyDesignPatterns.org/cp/owl/agentrole.owl/"):
        assert rel(pf.select_pattern_file(index, variant, "agentrole"),
                   library) == "AgentRole/agentrole.owl"


def test_norm_iri():
    assert pf.norm_iri("https://www.OntologyDesignPatterns.org/cp/owl/x.owl#") == \
        "ontologydesignpatterns.org/cp/owl/x.owl"
    assert pf.norm_iri(" http://w3id.org/hacid/onto/data/ ") == "w3id.org/hacid/onto/data"
    # the path keeps its case
    assert pf.norm_iri("http://example.org/A/B") != pf.norm_iri("http://example.org/a/b")


# ------------------------------------------------------- choosing among copies

def test_a_parsable_copy_is_preferred_to_an_unparsable_one(tmp_path):
    lib = tmp_path / "lib"
    put(lib, "G/geoi.owl", OWL_XML)                      # shorter, rdflib cannot read it
    put(lib, "Longer_folder/geoi.owl", rdfxml(GEOI))
    index = pf.build_library_index([lib])

    assert rel(pf.select_pattern_file(index, GEOI, "geoi"), lib) == "Longer_folder/geoi.owl"


def test_a_copy_in_the_folder_named_after_the_label_is_preferred(tmp_path):
    lib = tmp_path / "lib"
    put(lib, "Collection/collectionentity.owl", rdfxml(COLLECTIONENTITY))     # shorter
    put(lib, "CollectionEntity/collectionentity.owl", rdfxml(COLLECTIONENTITY))
    index = pf.build_library_index([lib])

    chosen = pf.select_pattern_file(index, COLLECTIONENTITY, "collectionentity")

    assert rel(chosen, lib) == "CollectionEntity/collectionentity.owl"


def test_several_libraries_are_indexed_together(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    put(a, "AgentRole/agentrole.owl", rdfxml(AGENTROLE))
    put(b, "Bag/bag.owl", rdfxml(BAG))

    index = pf.build_library_index([a, b])

    assert pf.select_pattern_file(index, AGENTROLE, "agentrole") == a / "AgentRole" / "agentrole.owl"
    assert pf.select_pattern_file(index, BAG, "bag") == b / "Bag" / "bag.owl"


# ------------------------------------------- the gate's pattern-IRI catalogue
#
# G2(a) drops an ontology whose own IRI is a pattern's ontology IRI. The gate
# reads the pattern IRIs from a committed catalogue: every IRI a library file
# declares, and every IRI a pattern file attached to a Paper & Repository or
# DOS-DP entry of the corpus declares (Paper & Repo patterns come from papers,
# not from a library). GitHub attachments are not read: they are copies of
# library files, taken from the library's HEAD by each quarterly harvest, so
# reading them would let a harvest change the pinned catalogue.

ISODP = "http://www.hsu-ifa.de/ontologies/VDI3682"
SSN = "http://www.w3.org/ns/ssn/"
DOSDP = '''<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Ontology rdf:about="urn:unnamed:ontology#ont1"/>
</rdf:RDF>
'''


@pytest.fixture
def sources(tmp_path, library):
    isodp = tmp_path / "isodp"
    put(isodp, "VDI 3682/VDI3682.owl", rdfxml(ISODP))
    dosdp = tmp_path / "dos-dp"
    put(dosdp, "abnormalAbsence.owl", DOSDP)
    corpus = tmp_path / "corpus"
    put(corpus, "noOBO/ssnPattern/patterns/ssn.owl", rdfxml(SSN))
    put(corpus, "noOBO/agentrolePattern/patterns/agentrole.owl", rdfxml(AGENTROLE))
    put(corpus, "github/a_b_c/patterns/agentrole.owl", rdfxml(AGENTROLE))
    put(corpus, "github/ebrahimnorouzi_x_y/patterns/mine.owl", rdfxml("http://example.org/mine"))
    put(corpus, "github/a_b_c/a_b_c.owl", rdfxml("http://example.org/host"))
    return {"ODPA": library, "ISODP": isodp, "DOSDP": dosdp}, corpus


def by_iri(rows):
    return {r["norm_iri"]: r for r in rows}


def test_the_catalogue_lists_what_each_library_file_declares(sources):
    libraries, _ = sources

    cat = by_iri(pf.build_catalogue(libraries))

    agentrole = cat["ontologydesignpatterns.org/cp/owl/agentrole.owl"]
    assert (agentrole["iri"], agentrole["pattern"], agentrole["source"], agentrole["file"]) == \
        (AGENTROLE, "agentrole", "ODPA", "ODPA/AgentRole/agentrole.owl")
    assert cat["hsu-ifa.de/ontologies/VDI3682"]["file"] == "ISODP/VDI 3682/VDI3682.owl"
    # the example is a library file; the version IRI is an IRI of the pattern
    assert "ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl" in cat
    assert cat["w3id.org/hacid/onto/data/1.0"]["pattern"] == "data"
    # read by regex: OWL/XML and functional syntax
    assert "aurioldegbelo.github.io/geoi" in cat
    assert "example.org/odp/functional" in cat


def test_a_file_that_declares_no_web_iri_adds_nothing(sources):
    libraries, _ = sources

    cat = by_iri(pf.build_catalogue(libraries))

    # the HTML page, the markdown file and the DOS-DP urn: IRI
    assert not any(r["file"].endswith(("DUL.owl", ".md", "abnormalAbsence.owl")) for r in cat.values())
    assert not any(k.startswith("urn:") for k in cat)
    # imported only, never declared
    assert "ontologydesignpatterns.org/cp/owl/objectrole.owl" not in cat


def test_attached_pattern_files_of_the_corpus_are_added(sources):
    libraries, corpus = sources

    cat = by_iri(pf.build_catalogue(libraries, corpus=corpus))

    ssn = cat["w3.org/ns/ssn"]
    assert (ssn["pattern"], ssn["source"], ssn["file"]) == \
        ("ssn", "attached", "corpus/noOBO/ssnPattern/patterns/ssn.owl")
    # a host ontology is not a pattern
    assert "example.org/host" not in cat


def test_a_library_file_represents_an_iri_before_an_attached_copy(sources):
    libraries, corpus = sources

    agentrole = by_iri(pf.build_catalogue(libraries, corpus=corpus))[
        "ontologydesignpatterns.org/cp/owl/agentrole.owl"]

    assert agentrole["source"] == "ODPA"
    # library files only: the attached copies are not counted (a harvest adds them)
    assert agentrole["n_library_files"] == 1
    cpann = by_iri(pf.build_catalogue(libraries, corpus=corpus))[
        "ontologydesignpatterns.org/schemas/cpannotationschema.owl"]
    assert cpann["n_library_files"] == 2
    assert by_iri(pf.build_catalogue(libraries, corpus=corpus))["w3.org/ns/ssn"]["n_library_files"] == 0


def test_github_attachments_are_not_read(sources):
    libraries, corpus = sources
    # a pattern added to the library after the pinned commit, attached by a
    # later harvest from the library's HEAD
    put(corpus, "github/c_d_e/patterns/newpattern.owl", rdfxml("http://example.org/odp/newpattern"))

    cat = by_iri(pf.build_catalogue(libraries, corpus=corpus))

    assert "example.org/odp/newpattern" not in cat


def test_a_harvest_changes_no_catalogue_row(sources):
    libraries, corpus = sources
    before = pf.build_catalogue(libraries, corpus=corpus)
    for i in range(3):
        put(corpus, f"github/h{i}_r_o/patterns/agentrole.owl", rdfxml(AGENTROLE))
        put(corpus, f"github/h{i}_r_o/patterns/bag.owl", rdfxml(BAG))

    assert pf.build_catalogue(libraries, corpus=corpus) == before


def test_attached_files_of_excluded_owners_are_not_sources(sources):
    libraries, corpus = sources

    cat = by_iri(pf.build_catalogue(libraries, corpus=corpus, excluded_owners={"ebrahimnorouzi"}))

    assert "example.org/mine" not in cat


def test_the_catalogue_csv_holds_relative_paths_only(sources, tmp_path):
    libraries, corpus = sources
    out = tmp_path / "out" / "pattern_catalogue.csv"

    n = pf.write_catalogue(pf.build_catalogue(libraries, corpus=corpus), out)

    raw = out.read_bytes()
    text = raw.decode("utf-8")
    assert text.splitlines()[0] == "norm_iri,iri,pattern,source,file,n_library_files"
    assert n == len(text.splitlines()) - 1
    assert b"\r\n" not in raw
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    keys = [line.split(",", 1)[0] for line in text.splitlines()[1:]]
    assert keys == sorted(keys)


# ------------------------------------------------ the catalogue's pinned sources
#
# The catalogue is part of the gate: it is regenerated only for a major version,
# from pinned sources. Next to it, pattern_catalogue_sources.csv records each
# source's version (a library's commit, or what is known of an unversioned
# copy) and a digest of the files read, so a regeneration can be checked.

def git_checkout(root: Path, sha: str, packed: bool = False) -> Path:
    """Make ``root`` look like a git clone whose HEAD is ``sha`` (text files only)."""
    g = root / ".git"
    g.mkdir(parents=True, exist_ok=True)
    (g / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    if packed:
        (g / "packed-refs").write_text(f"# pack-refs\n{sha} refs/heads/master\n", encoding="utf-8")
    else:
        (g / "refs" / "heads").mkdir(parents=True, exist_ok=True)
        (g / "refs" / "heads" / "master").write_text(sha + "\n", encoding="utf-8")
    return root


def test_a_git_clones_head_commit_is_read_from_its_text_files(tmp_path):
    a = git_checkout(tmp_path / "a", "a5b202164f0fdce41b14d48c99b59ded8d82f1f0")
    b = git_checkout(tmp_path / "b", "bab4d8293991cd5d0e0043f357abaeb8f119ece7", packed=True)

    assert pf.git_head(a) == "a5b202164f0fdce41b14d48c99b59ded8d82f1f0"
    assert pf.git_head(b) == "bab4d8293991cd5d0e0043f357abaeb8f119ece7"
    assert pf.git_head(tmp_path) == ""


def test_the_sources_record_pins_every_source(sources):
    libraries, corpus = sources
    git_checkout(libraries["ISODP"], "a5b202164f0fdce41b14d48c99b59ded8d82f1f0")
    rows = pf.build_catalogue(libraries, corpus=corpus)

    src = {r["source"]: r for r in pf.catalogue_sources(
        libraries, corpus, rows, versions={"ODPA": "commit bab4d82", "DOSDP": "retrieved 2026-07-29"})}

    assert list(src) == ["ODPA", "ISODP", "DOSDP", "attached"]
    assert src["ODPA"]["version"] == "commit bab4d82"                 # given
    assert src["ISODP"]["version"] == "commit a5b202164f0fdce41b14d48c99b59ded8d82f1f0"  # read
    assert src["attached"]["version"] == ""                          # nothing known: the CLI refuses
    # files read: the library files with a pattern suffix; the attached files of
    # the Paper & Repository and DOS-DP entries, never the GitHub ones
    assert src["ODPA"]["n_files"] == 10
    assert src["attached"]["n_files"] == 2
    assert src["attached"]["files"] == "corpus/noOBO, corpus/OBO"
    assert {s: src[s]["n_iris"] for s in src} == {"ODPA": 9, "ISODP": 1, "DOSDP": 0, "attached": 1}
    assert all(len(r["files_sha256"]) == 64 for r in src.values())


def test_the_files_digest_depends_on_the_files_not_on_where_they_are(sources, tmp_path):
    import shutil
    libraries, corpus = sources
    rows = pf.build_catalogue(libraries, corpus=corpus)
    moved = tmp_path / "elsewhere" / "isodp"
    shutil.copytree(libraries["ISODP"], moved)

    def digest(libs):
        return {r["source"]: r["files_sha256"] for r in pf.catalogue_sources(libs, corpus, rows)}

    assert digest(libraries)["ISODP"] == digest({**libraries, "ISODP": moved})["ISODP"]
    put(moved, "VDI 3682/VDI3682.owl", rdfxml(ISODP, comment="changed"))
    assert digest(libraries)["ISODP"] != digest({**libraries, "ISODP": moved})["ISODP"]


def test_the_catalogue_command_writes_the_sources_and_needs_a_version_for_each(sources, tmp_path, capsys):
    libraries, corpus = sources
    out = tmp_path / "out" / "pattern_catalogue.csv"
    args = ["catalogue", "--corpus", str(corpus), "--out", str(out)]
    for name, d in libraries.items():
        args += ["--library", f"{name}={d}"]

    with pytest.raises(SystemExit):
        pf.main(args)                                   # no version for any source
    assert not out.exists()

    for name in libraries:
        args += ["--version", f"{name}=retrieved 2026-07-29"]
    args += ["--version", "attached=corpus v2.0.0"]
    assert pf.main(args) == 0

    side = out.with_name("pattern_catalogue_sources.csv")
    raw = side.read_bytes()
    text = raw.decode("utf-8")
    assert text.splitlines()[0] == "source,version,files,n_files,files_sha256,n_iris"
    assert b"\r\n" not in raw
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    assert "attached,corpus v2.0.0,\"corpus/noOBO, corpus/OBO\",2," in text
