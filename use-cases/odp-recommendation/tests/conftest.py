"""Shared fixtures for the UC2 (pattern recommendation) test suite.

Run from the repository root:

    python -m pytest use-cases/odp-recommendation/tests -q

The fixtures build a miniature release (MANIFEST.csv + views), a miniature
corpus and a miniature pattern library in a temporary directory, so no test
touches the real data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
UC = HERE.parent                     # use-cases/odp-recommendation
REPO = UC.parent.parent              # repository root
for p in (UC, REPO / "pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


PREFIXES = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dul: <http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#> .
@prefix ar: <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl#> .
@prefix bag: <http://www.ontologydesignpatterns.org/cp/owl/bag.owl#> .
@prefix tr: <http://w3id.org/daselab/onto/trajectory#> .
"""


def ttl(body: str, onto_iri: str) -> str:
    return PREFIXES + f"<{onto_iri}> a owl:Ontology .\n" + body


# --- pattern library ---------------------------------------------------------
LIB_FILES = {
    # the genuine agentrole pattern
    "odpa/AgentRole/agentrole.owl": ttl(
        """ar:Agent a owl:Class ; rdfs:label "agent" .
ar:Role a owl:Class ; rdfs:label "role" .
ar:hasRole a owl:ObjectProperty ; rdfs:domain ar:Agent ; rdfs:range ar:Role .
""", "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl"),
    # an example that merely MENTIONS the agentrole IRI (the old builder's
    # shortest-path pick); it declares a different ontology IRI
    "odpa/AgentRole/ex1.owl": ttl(
        """<http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl>
    owl:imports <http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl> .
<http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl#Teacher>
    a owl:Class ; rdfs:subClassOf ar:Role .
""", "http://www.ontologydesignpatterns.org/cp/examples/agentrole/ex1.owl"),
    "odpa/AgentRole/AgentRole.md": None,      # written separately (markdown)
    "odpa/Bag/bag.owl": ttl(
        """bag:Bag a owl:Class ; rdfs:label "bag" .
bag:Item a owl:Class .
bag:hasItem a owl:ObjectProperty ; rdfs:domain bag:Bag ; rdfs:range bag:Item .
""", "http://www.ontologydesignpatterns.org/cp/owl/bag.owl"),
    "odpa/ContentOPs/DUL.owl": ttl(
        """dul:Agent a owl:Class ; rdfs:label "Agent" .
dul:Event a owl:Class ; rdfs:label "Event" .
dul:hasParticipant a owl:ObjectProperty ; rdfs:range xsd:string .
""", "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"),
    "odpa/Trajectory/trajectory.owl": ttl(
        """tr:Fix a owl:Class ; rdfs:label "fix" .
tr:Segment a owl:Class .
""", "http://w3id.org/daselab/onto/trajectory"),
}

AGENTROLE_MD = """#  General description

|  |  |
| --- | --- |
|  Name: |  agent role |
|  Intent: |  To represent agents and the roles they play. |
|  Competency Questions: | <li> which agent does play this role?</li> |
|  Reusable OWL Building Block: | [http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl](http://ontologydesignpatterns.org/wiki/index.php?title=x) (1355) |

#  Elements

_The __AgentRole__ Content OP locally defines the following ontology elements:_
"""

# --- corpus ------------------------------------------------------------------
# id -> (dataset, file name, body, ontology IRI, gated?, truth stems)
CORPUS = {
    "acme_repo_one": ("github", "ttl", """
<http://acme.org/one#Robot> a owl:Class ; rdfs:subClassOf dul:Agent ;
    rdfs:label "Robot" .
<http://acme.org/one#hasSerial> a owl:DatatypeProperty ; rdfs:range xsd:integer .
""", "http://acme.org/one", True, {"DUL": 2}),
    "acme_repo_two": ("github", "ttl", """
<http://acme.org/one#Robot> a owl:Class ; rdfs:subClassOf dul:Agent ;
    rdfs:label "Robot" .
<http://acme.org/one#hasSerial> a owl:DatatypeProperty ; rdfs:range xsd:integer .
""", "http://acme.org/two", True, {"DUL": 2}),
    "beta_proj_three": ("github", "ttl", """
<http://beta.org/three#Worker> a owl:Class ; rdfs:subClassOf ar:Agent ;
    rdfs:label "Worker" .
<http://beta.org/three#plays> a owl:ObjectProperty ; rdfs:range ar:Role .
""", "http://beta.org/three", True, {"agentrole": 2}),
    "gamma_x_four": ("github", "ttl", """
<http://gamma.org/four#Basket> a owl:Class ; rdfs:subClassOf bag:Bag .
<http://gamma.org/four#Event> a owl:Class ; rdfs:subClassOf dul:Event .
""", "http://gamma.org/four", True, {"bag": 1, "DUL": 1, "agentrole": 0}),
    "delta_y_five": ("github", "ttl", """
<http://delta.org/five#GpsFix> a owl:Class ; rdfs:subClassOf tr:Fix .
""", "http://delta.org/five", True, {"trajectory": 1}),
    "eps_z_six": ("github", "ttl", """
<http://eps.org/six#Thing> a owl:Class .
""", "http://eps.org/six", False, {}),
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture()
def mini(tmp_path: Path) -> dict:
    """A miniature release + corpus + library. Returns a dict of paths."""
    return build_mini(tmp_path)


def build_mini(tmp_path: Path) -> dict:
    """Write the miniature release, corpus, library, search set and repo map."""
    lib = tmp_path / "library"
    for rel, body in LIB_FILES.items():
        f = lib / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(AGENTROLE_MD if body is None else body, encoding="utf-8")

    release = tmp_path / "release"
    corpus = tmp_path / "corpus"
    (release / "views" / "github-reuse").mkdir(parents=True)
    (release / "views" / "noOBO-reuse").mkdir(parents=True)
    (release / "archive.json").write_text(
        json.dumps({"release_tag": "v9.9.9"}), encoding="utf-8")
    manifest_rows, pair_rows = [], []
    for oid, (ds, ext, body, iri, gated, truth) in CORPUS.items():
        d = corpus / ds / oid
        (d / "patterns").mkdir(parents=True)
        data = ttl(body, iri).encode("utf-8")
        (d / f"{oid}.{ext}").write_bytes(data)
        # the attached pattern files: agentrole is MISFILED (a copy of ex1.owl)
        for stem in truth:
            src = {"DUL": "odpa/ContentOPs/DUL.owl",
                   "agentrole": "odpa/AgentRole/ex1.owl",
                   "bag": "odpa/Bag/bag.owl",
                   "trajectory": "odpa/Trajectory/trajectory.owl"}[stem]
            (d / "patterns" / f"{stem}.owl").write_text(
                LIB_FILES[src], encoding="utf-8")
        manifest_rows.append({
            "ontology_id": oid, "dataset": ds, "path": str(d),
            "content_sha256": sha256_bytes(data),
            "drop_reason": "" if gated else "G5_has_gt:no_pattern_overlap"})
        if gated:
            for stem, n in truth.items():
                pair_rows.append({
                    "ontology_id": oid, "ontology_dir": f"../../corpus/{ds}/{oid}",
                    "pattern": stem,
                    "pattern_file": f"../../corpus/{ds}/{oid}/patterns/{stem}.owl",
                    "n_pattern_entities": 3, "n_reused_entities": n,
                    "coverage_pct": 0, "complete_reuse": 0, "n_label_entities": 0})
    with (release / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    with (release / "views" / "github-reuse" / "pairs.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pair_rows[0]))
        w.writeheader()
        w.writerows(pair_rows)
    with (release / "views" / "noOBO-reuse" / "pairs.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pair_rows[0]))
        w.writeheader()

    search = tmp_path / "search_set.csv"
    with search.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "pattern_label", "pattern_iri", "match_label", "url"])
        w.writerow(["github", "DUL", "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl", "acme/repo", "u"])
        w.writerow(["github", "agentrole", "http://www.ontologydesignpatterns.org/cp/owl/agentrole.owl", "beta/proj", "u"])
        w.writerow(["github", "bag", "http://www.ontologydesignpatterns.org/cp/owl/bag.owl", "gamma/x", "u"])
        w.writerow(["github", "trajectory", "http://w3id.org/daselab/onto/trajectory", "delta/y", "u"])

    groups = tmp_path / "repo_map.csv"
    with groups.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "repo", "source", "url"])
        for oid, repo in [("acme_repo_one", "Acme/Repo"), ("acme_repo_two", "Acme/Repo2"),
                          ("beta_proj_three", "beta/proj"), ("gamma_x_four", "gamma/x"),
                          ("delta_y_five", "delta/y"), ("eps_z_six", "eps/z")]:
            w.writerow([oid, repo, "test", "u"])

    return {"root": tmp_path, "release": release, "corpus": corpus,
            "library": lib, "search_set": search, "groups": groups}
