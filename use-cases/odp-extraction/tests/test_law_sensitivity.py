"""tools/law_sensitivity.py: what the literals and the entity names do to the
Lawrynowicz et al. rows of UC1.

UNIT FIXTURES
    Three one-axiom Turtle ontologies: an existential restriction, a
    cardinality restriction and a literal hasValue filler.  The expected trees
    are written by hand as canonical forms, ``(label, sorted children)`` with
    ``label = (node type, name)``.

END-TO-END FIXTURE
    104 hosts (the paper's 1% rule needs more than 100 non-empty forests: the
    support is 2), 96 in ``github`` and 8 in ``noOBO``, in repository groups of
    four consecutive hosts.  Host i states, with S the shared namespace and H
    its own:

      every host    S:Agent SubClassOf S:hasRole some S:Role        (shared)
                    H:Local SubClassOf H:Top                        (own names)
      i % 2 == 0    S:Thing2 SubClassOf S:Top2                      (shared)
      i % 4 == 0    H:Local SubClassOf S:hasPart min 1              (a literal)

    Ground truth of every host: one instance {S:Agent, S:hasRole, S:Role}.
    The run's outputs are made by the real tools: run_method_eval.py (a
    subprocess), pack_uc1.py and score_uc1.py.

    By hand: as run there are two axiom patterns (the whole Agent axiom and
    the whole Thing2 axiom; the cardinality axiom is dropped, the Local axiom
    names are in one host each); with literals a third,
    ``SubClassOf(minCardinality(1, S:hasPart))``, which adds the block
    {H:Local, S:hasPart} on the 26 hosts with i % 4 == 0.  ARI of law_ap, with
    the instance {Agent, hasRole, Role} and one "no pattern" block:

      i odd        5 entities, blocks {A,hR,R}                      -> 1
      i % 4 == 2   7 entities, blocks {A,hR,R} {Thing2,Top2}        -> 10/17
      i % 4 == 0   8 entities, the same blocks                      -> 5/9
                   with literals, also {Local,hasPart}              -> 75/187

    Reading back only the Agent pattern gives ARI 1 everywhere; only the
    Thing2 pattern gives no block on odd hosts (ARI 0), 2/37 on i % 4 == 2
    and -2/33 on i % 4 == 0.
"""
import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from types import SimpleNamespace

import pytest
from rdflib import Graph

from conftest import USECASE

import law_sensitivity as LS  # noqa: E402
from extractbench import provenance as P  # noqa: E402
from extractbench import stats as S  # noqa: E402

EX = "http://ex.org/t#"
OWL_NS = "http://www.w3.org/2002/07/owl#"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"
PFX = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dc: <http://purl.org/dc/elements/1.1/> .
@prefix ex: <http://ex.org/t#> .
"""
SOME = """
ex:C a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty ex:r ; owl:someValuesFrom ex:D ] .
ex:r a owl:ObjectProperty .
"""
CARDINALITY = """
ex:A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty ex:p ; owl:minCardinality "1"^^xsd:nonNegativeInteger ] .
ex:p a owl:ObjectProperty .
"""
HAS_VALUE = """
ex:B a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty ex:q ; owl:hasValue "red" ] .
ex:q a owl:DatatypeProperty .
"""
ANNOTATED = """
<http://ex.org/t> a owl:Ontology ; dc:title "toy" ; owl:versionInfo "1" ;
    rdfs:seeAlso ex:C .
ex:C rdfs:label "c" ; rdfs:comment "an annotated class" ; rdfs:seeAlso ex:D .
"""


def _leaf(typ, name):
    return ((typ, name), ())


def _sub(*kids):
    return (("CC", "SubClassOf"), tuple(sorted(kids)))


T_SOME = _sub(_leaf("LHS", EX + "C"),
              (("CC", "someValuesFrom"),
               (_leaf("C", EX + "D"), _leaf("OP", EX + "r"))))
T_CARDINALITY = _sub(_leaf("LHS", EX + "A"),
                     (("CC", "minCardinality"),
                      (_leaf("N", "1"), _leaf("OP", EX + "p"))))
T_HAS_VALUE = _sub(_leaf("LHS", EX + "B"),
                   (("CC", "value"),
                    (_leaf("DP", EX + "q"), _leaf("LIT", "red"))))


def _forests(turtle):
    g = Graph().parse(data=PFX + turtle, format="turtle")
    return LS.encode_host(g)["forests"]


def _trees(forest):
    return sorted(LS.tree_bag(forest).elements())


# ------------------------------------------------------------ the forests
def test_an_existential_axiom_is_encoded_with_and_without_literals():
    f = _forests(SOME)
    assert _trees(f["as_run"]) == [T_SOME]
    assert _trees(f["literals"]) == [T_SOME]


def test_a_cardinality_restriction_is_encoded_only_when_literals_are_kept():
    # strip_annotations removes the triple that holds the number, and a
    # restriction with a property and nothing else has no encoding
    f = _forests(CARDINALITY)
    assert _trees(f["as_run"]) == []
    assert _trees(f["literals"]) == [T_CARDINALITY]


def test_a_literal_hasvalue_filler_is_encoded_only_when_literals_are_kept():
    f = _forests(HAS_VALUE)
    assert _trees(f["as_run"]) == []
    assert _trees(f["literals"]) == [T_HAS_VALUE]


def test_annotations_and_the_ontology_header_change_no_forest():
    # the parsed graph keeps them too; no class expression reads them, so the
    # forest is the one of the stripped graph with only its literals back
    f = _forests(SOME + CARDINALITY + HAS_VALUE + ANNOTATED)
    assert _trees(f["as_run"]) == [T_SOME]
    assert _trees(f["literals"]) == sorted([T_SOME, T_CARDINALITY, T_HAS_VALUE])
    assert LS.tree_bag(f["literals"]) == LS.tree_bag(f["literal_rule_only"])


def test_a_class_that_is_the_ontology_node_is_what_the_parsed_graph_adds():
    # strip_annotations drops every triple of an owl:Ontology node, axioms
    # included; the parsed graph keeps them.  The host check counts this.
    f = _forests("ex:O a owl:Ontology , owl:Class ; rdfs:subClassOf ex:D .\n")
    tree = _sub(_leaf("LHS", EX + "O"), _leaf("C", EX + "D"))
    assert _trees(f["as_run"]) == [] == _trees(f["literal_rule_only"])
    assert _trees(f["literals"]) == [tree]


def test_the_triples_strip_annotations_removes_are_counted_by_rule():
    g = Graph().parse(data=PFX + SOME + CARDINALITY + HAS_VALUE + ANNOTATED,
                      format="turtle")
    t = LS.encode_host(g)["triples"]
    # header: type, dc:title, versionInfo, seeAlso; class C: label, comment,
    # seeAlso; the cardinality and the hasValue literal
    assert t["parsed"] == len(g)
    assert t["removed"] == 4 + 3 + 2
    assert t["annotation_predicate"] == 3 + 3      # header 3, class C 3
    assert t["literal_object"] == 2 + 2 + 2
    assert t["ontology_header"] == 4
    assert t["literal_object_only"] == 2           # the two the encoder reads


def test_the_entity_universe_is_the_runs():
    g = Graph().parse(data=PFX + SOME + CARDINALITY + ANNOTATED,
                      format="turtle")
    assert LS.encode_host(g)["entities"] == [EX + c for c in "ACDpr"]


# ------------------------------------------------------------ the names
def _pattern(canon):
    return SimpleNamespace(canon=canon)


P_RHS = _pattern(_sub(_leaf("LHS", EX + "A"),
                      (("CC", "someValuesFrom"),
                       (_leaf("C", EX + "Role"), _leaf("OP", EX + "hasRole")))))
P_LHS = _pattern(_sub(_leaf("LHS", EX + "A")))
P_NONE = _pattern(_sub((("CC", "someValuesFrom"),
                        ((("CC", "unionOf"), ()),))))
P_THING = _pattern(_sub(_leaf("C", OWL_NS + "Thing")))
P_LHS_THING = _pattern(_sub(_leaf("LHS", EX + "B"),
                            _leaf("C", OWL_NS + "Thing")))
P_DATATYPE = _pattern(_sub((("CC", "allValuesFrom"),
                            (_leaf("D", XSD_NS + "string"),))))
P_INDIVIDUAL = _pattern(_sub((("CC", "value"), (_leaf("I", EX + "red"),))))
PATTERNS = [P_RHS, P_LHS, P_NONE, P_THING, P_LHS_THING, P_DATATYPE,
            P_INDIVIDUAL]


def test_names_of_a_pattern_by_side():
    assert LS.names_of(P_RHS.canon) == ({EX + "A"},
                                        {EX + "Role", EX + "hasRole"})
    assert LS.names_of(P_LHS.canon) == ({EX + "A"}, set())
    assert LS.names_of(P_NONE.canon) == (set(), set())
    # a datatype is no entity type of the encoder; an individual is
    assert LS.names_of(P_DATATYPE.canon) == (set(), set())
    assert LS.names_of(P_INDIVIDUAL.canon) == (set(), {EX + "red"})
    assert LS.names_of(P_THING.canon) == (set(), {OWL_NS + "Thing"})


def test_patterns_are_split_by_the_ground_truth_entities_they_name():
    # Role on the right-hand side of P_RHS, B on the left-hand side of
    # P_LHS_THING; owl:Thing is no entity, whatever the set says
    gt = {EX + "Role", EX + "B", OWL_NS + "Thing"}
    naming, rest = LS.split_by_names(PATTERNS, gt)
    assert naming == [P_RHS, P_LHS_THING]
    assert rest == [P_LHS, P_NONE, P_THING, P_DATATYPE, P_INDIVIDUAL]
    assert LS.split_by_names(PATTERNS, set()) == ([], PATTERNS)


def test_name_counts_with_and_without_vocabulary_terms():
    got = LS.name_counts(PATTERNS, {EX + "Role", EX + "B"})
    assert got == {
        "n_patterns": 7,
        # any IRI at a class, property or individual node
        "n_rhs_named": 4,          # P_RHS, P_THING, P_LHS_THING, P_INDIVIDUAL
        "n_lhs_named_only": 1,     # P_LHS
        "n_unnamed": 2,            # P_NONE, P_DATATYPE
        # owl:Thing is no entity of the benchmark
        "n_rhs_entity": 2,         # P_RHS, P_INDIVIDUAL
        "n_lhs_entity_only": 2,    # P_LHS, P_LHS_THING
        "n_no_entity": 3,          # P_NONE, P_THING, P_DATATYPE
        "n_rhs_names": 4,          # Role, hasRole, owl:Thing, red
        "n_rhs_names_vocabulary": 1,
        "n_rhs_names_gt": 1,       # Role
    }
    assert LS.vocabulary_terms(PATTERNS) == {OWL_NS + "Thing": 2}


# ------------------------------------------------------------ paired differences
GROUPS = {("github", "o1"): "g1", ("github", "o2"): "g1",
          ("github", "o3"): "g2", ("github", "o4"): "g3",
          ("github", "o5"): "g4", ("github", "o6"): "g5"}


def test_paired_difference_on_a_hand_computed_example():
    # d = a - b:  o1 +0.3, o2 -0.1 (group g1: mean +0.1, a win), o3 +0.2 (win),
    # o4 +0.1 (win), o5 0 (tie), o6 -0.4 (loss).  Exact two-sided sign test
    # over the 4 untied groups, 1 loss: 2 * (C(4,0) + C(4,1)) / 2**4 = 0.625.
    a = {"o1": 0.5, "o2": 0.1, "o3": 0.4, "o4": 0.3, "o5": 0.25, "o6": 0.1}
    b = {"o1": 0.2, "o2": 0.2, "o3": 0.2, "o4": 0.2, "o5": 0.25, "o6": 0.5}
    got = LS.paired_difference(a, b, "github", GROUPS, n_boot=500, seed=7)
    assert got["n"] == 6 and got["n_groups"] == 5
    assert got["mean_a"] == pytest.approx(1.65 / 6)
    assert got["mean_b"] == pytest.approx(1.55 / 6)
    assert got["mean_delta"] == pytest.approx(0.1 / 6)
    assert (got["n_changed"], got["wins"], got["losses"], got["ties"]) == (
        5, 3, 2, 1)
    assert (got["g_wins"], got["g_losses"], got["g_ties"]) == (3, 1, 1)
    assert got["p_group"] == pytest.approx(0.625)
    # the interval is the benchmark's group bootstrap with the seed given
    keys = sorted(a)
    lo, hi = S.boot_ci([a[o] - b[o] for o in keys], n_boot=500, seed=7,
                       groups=[GROUPS[("github", o)] for o in keys])
    assert (got["gci_lo"], got["gci_hi"]) == (lo, hi)
    assert lo < got["mean_delta"] < hi


def test_paired_difference_of_a_constant_shift_has_a_point_interval():
    # every ontology loses 0.25: every resample of the groups has that mean
    a = {o: 0.25 for _d, o in GROUPS}
    b = {o: 0.5 for _d, o in GROUPS}
    got = LS.paired_difference(a, b, "github", GROUPS, n_boot=200, seed=1)
    assert got["mean_delta"] == pytest.approx(-0.25)
    assert got["gci_lo"] == pytest.approx(-0.25)
    assert got["gci_hi"] == pytest.approx(-0.25)
    assert (got["n_changed"], got["g_wins"], got["g_losses"]) == (6, 0, 5)
    assert got["p_group"] == pytest.approx(2 / 2 ** 5)


def test_paired_difference_refuses_two_different_populations():
    with pytest.raises(SystemExit, match="same ontologies"):
        LS.paired_difference({"o1": 1.0}, {"o2": 1.0}, "github", GROUPS,
                             n_boot=10, seed=0)


# ------------------------------------------------------------ small parts
def test_blocks_are_compared_as_a_multiset_whatever_their_order():
    assert LS.canonical_blocks([{"b", "a"}, ["c"]]) == [["a", "b"], ["c"]]
    assert LS.canonical_blocks({1: {"c"}, 0: {"a", "b"}}) == [["a", "b"], ["c"]]
    # the same block twice is two blocks: the matched F1 counts both
    assert LS.canonical_blocks([["a"], ["a"]]) != LS.canonical_blocks([["a"]])


def test_a_main_file_is_read_from_the_zip_and_checked_against_the_run(tmp_path):
    data = (PFX + SOME).encode("utf-8")
    z = tmp_path / "corpus.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("corpus/github/o1/o1.ttl", data)
    rec = {"main_file": "github/o1/o1.ttl",
           "main_sha256": hashlib.sha256(data).hexdigest()}
    with zipfile.ZipFile(z) as zf:
        assert LS.read_main_file(zf, ("github", "o1"), rec) == data
        with pytest.raises(SystemExit, match="sha256"):
            LS.read_main_file(zf, ("github", "o1"),
                              {**rec, "main_sha256": "0" * 64})
        with pytest.raises(SystemExit, match="not in the corpus zip"):
            LS.read_main_file(zf, ("github", "o2"),
                              {**rec, "main_file": "github/o2/o2.ttl"})


# ------------------------------------------------------------ end to end
N_HOSTS, N_GITHUB = 104, 96
SHARED = "http://ex.org/shared#"
RUNNER = USECASE / "tools" / "run_method_eval.py"
ARI_ODD, ARI_2, ARI_0, ARI_0_LIT = 1.0, 10 / 17, 5 / 9, 75 / 187
MEAN_RUN = (2 * ARI_ODD + ARI_2 + ARI_0) / 4
MEAN_LIT = (2 * ARI_ODD + ARI_2 + ARI_0_LIT) / 4
MEAN_THING2 = (2 / 37 - 2 / 33) / 4


def _ids(i):
    return ("github" if i < N_GITHUB else "noOBO"), f"o{i:03d}"


def _host(i):
    h = f"http://ex.org/h{i:03d}#"
    text = f"""@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
<{SHARED}Agent> a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty <{SHARED}hasRole> ; owl:someValuesFrom <{SHARED}Role> ] .
<{SHARED}Role> a owl:Class .
<{SHARED}hasRole> a owl:ObjectProperty .
<{h}Local> a owl:Class ; rdfs:subClassOf <{h}Top> ; rdfs:label "local" .
<{h}Top> a owl:Class .
"""
    if i % 2 == 0:
        text += (f"<{SHARED}Thing2> a owl:Class ; "
                 f"rdfs:subClassOf <{SHARED}Top2> .\n"
                 f"<{SHARED}Top2> a owl:Class .\n")
    if i % 4 == 0:
        text += f"""<{h}Local> rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty <{SHARED}hasPart> ;
    owl:minCardinality "1"^^xsd:nonNegativeInteger ] .
<{SHARED}hasPart> a owl:ObjectProperty .
"""
    return text.encode("utf-8")


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")


def _run_tree(path, hosts, fmap):
    for n, (ds, oid, sha, ents) in enumerate(hosts):
        (path / "onto" / ds).mkdir(parents=True, exist_ok=True)
        (path / "onto" / ds / f"{n:04d}.json").write_text(json.dumps({
            "schema": 1, "dataset": ds, "ontology_id": oid,
            "main_file": f"{ds}/{oid}/{oid}.ttl", "main_sha256": sha,
            "entities": [fmap(e) for e in ents], "embedders": {},
            "error": ""}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """The inputs of the tool for the 104-host corpus (module docstring)."""
    import pack_uc1
    import score_uc1
    from odpqual.entities import (collect_entities, parse_graph,
                                  strip_annotations)
    tmp = tmp_path_factory.mktemp("law")
    corpus = tmp / "corpus"
    hosts = []
    with zipfile.ZipFile(tmp / "corpus-test.zip", "w") as zf:
        for i in range(N_HOSTS):
            ds, oid = _ids(i)
            f = corpus / ds / oid / f"{oid}.ttl"
            f.parent.mkdir(parents=True)
            f.write_bytes(_host(i))
            zf.writestr(f"corpus/{ds}/{oid}/{oid}.ttl", _host(i))
            g, err = parse_graph(f, name=f"{ds}/{oid}/{oid}.ttl")
            assert g is not None, err
            hosts.append((ds, oid, hashlib.sha256(_host(i)).hexdigest(),
                          collect_entities(strip_annotations(g)[0], wide=True)))
    with (tmp / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "dataset", "drop_reason"])
        w.writerows([oid, ds, ""] for ds, oid, _s, _e in hosts)
    with (tmp / "groups.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["dataset", "ontology_id", "base_group", "group"])
        w.writerows([*_ids(i), f"r{i // 4}", f"r{i // 4}"]
                    for i in range(N_HOSTS))
    gt = tmp / "gt"
    _jsonl(gt / "gt_hosts.jsonl", [
        {"dataset": ds, "ontology_id": oid, "entities": e, "n_entities": len(e)}
        for ds, oid, _s, e in hosts])
    _jsonl(gt / "gt_instances.jsonl", [
        {"dataset": ds, "ontology_id": oid, "pattern": "agentrole",
         "entities": [SHARED + n for n in ("Agent", "Role", "hasRole")]}
        for ds, oid, _s, _e in hosts])
    (gt / "gt_meta.json").write_text(json.dumps(
        {"tool": "make_gt.py", "consistent_with_view": True, "refused": "",
         "n_mismatches": 0, "n_hosts_without_gt": 0}), encoding="utf-8")

    # the run: the published methods on the plain corpus, as the release ran
    plain = tmp / "methods-plain"
    r = subprocess.run(
        [sys.executable, str(RUNNER), "--manifest", str(tmp / "MANIFEST.csv"),
         "--data-root", str(corpus), "--corpus-layout", "release",
         "--datasets", "github", "noOBO", "--subset", "reuse",
         "--emit-predictions", "--corpus-name", "plain", "--methods",
         "connected_components", "law_ap", "law_cfp", "--out", str(plain)],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    # the twin: the same predictions under the corpus's IRI hash
    fmap = score_uc1.iri_mapper("hashed")
    hashed = tmp / "methods-hashed"
    rows = [json.loads(l) for l in (plain / "predictions.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    _jsonl(hashed / "predictions.jsonl", [
        {**r_, "corpus": "hashed",
         "clusters": [sorted(fmap(e) for e in c) for c in r_["clusters"]]}
        for r_ in rows])
    for name in ("run_meta.json", "lawrynowicz_mining_stats.json"):
        (hashed / name).write_bytes((plain / name).read_bytes())
    run_p = _run_tree(tmp / "run-plain", hosts, lambda e: e)
    run_h = _run_tree(tmp / "run-hashed", hosts, fmap)
    raw = tmp / "uc1-test-raw.tar.gz"
    assert pack_uc1.main(["--out", str(raw), "--run", f"plain={run_p}",
                          "--run", f"hashed={run_h}", "--methods",
                          f"plain={plain}", "--methods",
                          f"hashed={hashed}"]) == 0
    scores = tmp / "scores"
    assert score_uc1.main([
        "--gt", str(gt), "--groups", str(tmp / "groups.csv"),
        "--run", f"plain={run_p}", "--run", f"hashed={run_h}",
        "--methods", f"plain={plain / 'predictions.jsonl'}",
        "--methods", f"hashed={hashed / 'predictions.jsonl'}",
        "--raw-archive", str(raw), "--out", str(scores),
        "--n-boot", "200", "--reps", "1"]) == 0
    return SimpleNamespace(tmp=tmp, zip=tmp / "corpus-test.zip", raw=raw,
                           gt=gt, scores=scores, groups=tmp / "groups.csv")


def _argv(rel, out, **over):
    a = {"corpus-zip": rel.zip, "raw": rel.raw, "gt": rel.gt,
         "scores": rel.scores, "groups": rel.groups, "out": out,
         "n-boot": 200, **over}
    return [x for k, v in a.items() for x in (f"--{k}", str(v))]


def _csv(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _one(rows, **where):
    hit = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(hit) == 1, (where, len(hit))
    return hit[0]


@pytest.fixture(scope="module")
def outputs(release):
    out = release.tmp / "out"
    assert LS.main(_argv(release, out)) == 0
    return out


def test_the_run_is_replicated_before_anything_is_reported(outputs):
    meta = json.loads((outputs / "law_sensitivity_meta.json")
                      .read_text(encoding="utf-8"))
    rep = meta["replication"]
    assert rep["ok"] is True
    assert rep["mining_statistics_equal"] is True
    assert (rep["n_predictions"], rep["n_block_sets_identical"]) == (208, 208)
    assert rep["ari_max_abs_diff"] == 0.0
    assert rep["n_ari_compared"] == 2 * 2 * N_HOSTS    # rows x variants x hosts
    assert meta["twin_check"]["law_rows_identical"] is True
    assert meta["population"] == {"n_hosts": N_HOSTS,
                                  "n_hosts_by_dataset": {"github": N_GITHUB,
                                                         "noOBO": 8},
                                  "n_main_files_sha256_checked": N_HOSTS}


def test_mining_statistics_and_forests_of_both_variants(outputs):
    meta = json.loads((outputs / "law_sensitivity_meta.json")
                      .read_text(encoding="utf-8"))
    run, lit = meta["mining"]["as_run"], meta["mining"]["literals"]
    assert (run["n_forests"], run["n_nonempty_forests"], run["min_support"],
            run["support_rule"]) == (N_HOSTS, N_HOSTS, 2, "pct")
    assert (run["n_axiom_trees"], lit["n_axiom_trees"]) == (260, 286)
    assert (run["n_axiom_patterns"], lit["n_axiom_patterns"]) == (2, 3)
    assert run["cap_binds"] is False and lit["cap_binds"] is False
    f = meta["forests"]
    assert (f["n_hosts_forest_differs"], f["n_trees_in_both"],
            f["n_trees_only_as_run"], f["n_trees_only_literals"]) == (
                26, 260, 0, 26)
    assert f["n_hosts_same_forest_literal_rule_only"] == N_HOSTS
    assert (f["as_run"]["n_trees_with_cardinality"],
            f["literals"]["n_trees_with_cardinality"]) == (0, 26)
    # per host: 1 label, and on every fourth the cardinality
    assert f["triples"]["literal_object"] == N_HOSTS + 26
    assert f["triples"]["literal_object_only"] == 26


def test_literals_table_by_hand(outputs):
    rows = _csv(outputs / "law_literals.csv")
    assert {r["view"] for r in rows} == {"all"}
    for ds, n, groups in (("github", N_GITHUB, 24), ("noOBO", 8, 2)):
        r = _one(rows, dataset=ds, metric="ari", a="law_ap:literals",
                 b="law_ap")
        assert (int(r["n"]), int(r["n_groups"])) == (n, groups)
        assert float(r["mean_b"]) == pytest.approx(MEAN_RUN)
        assert float(r["mean_a"]) == pytest.approx(MEAN_LIT)
        assert float(r["mean_delta"]) == pytest.approx(-65 / 1683)
        # every group holds one host that changes: the same mean everywhere
        assert float(r["gci_lo"]) == pytest.approx(-65 / 1683)
        assert float(r["gci_hi"]) == pytest.approx(-65 / 1683)
        assert (int(r["n_changed"]), int(r["wins"]), int(r["losses"]),
                int(r["ties"])) == (n // 4, 0, n // 4, n - n // 4)
        assert (int(r["g_wins"]), int(r["g_losses"]), int(r["g_ties"])) == (
            0, groups, 0)
        assert float(r["p_group"]) == pytest.approx(2 / 2 ** groups)
        # no class frame pattern anywhere: one transaction per pattern
        r = _one(rows, dataset=ds, metric="ari", a="law_cfp:literals",
                 b="law_cfp")
        assert (float(r["mean_delta"]), int(r["n_changed"])) == (0.0, 0)
        assert float(r["p_group"]) == 1.0
        r = _one(rows, dataset=ds, metric="mf1_penalised",
                 a="law_ap:literals", b="law_ap")
        assert int(r["n_changed"]) == n // 4
    assert len(rows) == 2 * 6


def test_the_as_run_row_against_connected_components_is_the_scorers(
        release, outputs):
    # same data, same seed: the scorer's own paired.csv row, bit for bit
    ours = _csv(outputs / "law_literals.csv")
    theirs = _csv(release.scores / "paired.csv")
    for ds in ("github", "noOBO"):
        a = _one(ours, dataset=ds, metric="ari", a="law_ap",
                 b="connected_components")
        b = _one(theirs, variant="hashed", dataset=ds, view="all",
                 metric="ari", a="law_ap", b="connected_components")
        for col in ("n", "mean_delta", "wins", "losses", "ties", "n_groups",
                    "gci_lo", "gci_hi", "g_wins", "g_losses", "g_ties",
                    "p_group"):
            assert a[col] == b[col], (ds, col)
        lit = _one(ours, dataset=ds, metric="ari", a="law_ap:literals",
                   b="connected_components")
        assert float(lit["mean_delta"]) == pytest.approx(
            float(a["mean_delta"]) - 65 / 1683)


def test_names_table_by_hand(release, outputs):
    rows = _csv(outputs / "law_names.csv")
    summary = _csv(release.scores / "summary.csv")
    assert len(rows) == 2 * 3
    for ds, n in (("github", N_GITHUB), ("noOBO", 8)):
        r = _one(rows, dataset=ds, subset="all_patterns")
        assert r["split_uses_gt"] == "0"
        assert (int(r["n_patterns"]), int(r["n_rhs_named"]),
                int(r["n_lhs_named_only"]), int(r["n_unnamed"])) == (2, 2, 0, 0)
        assert (int(r["n_rhs_entity"]), int(r["n_lhs_entity_only"]),
                int(r["n_no_entity"])) == (2, 0, 0)
        # hasRole, Role, Top2; the first two are ground-truth entities
        assert (int(r["n_rhs_names"]), int(r["n_rhs_names_vocabulary"]),
                int(r["n_rhs_names_gt"])) == (3, 0, 2)
        assert (int(r["n"]), int(r["n_no_block"])) == (n, 0)
        assert float(r["mean_ari"]) == pytest.approx(MEAN_RUN)
        # the scorer's summary row of law_ap, interval included
        s = _one(summary, variant="hashed", dataset=ds, view="all",
                 row="law_ap", metric="ari")
        assert (r["mean_ari"], r["gci_lo"], r["gci_hi"], r["n_groups"]) == (
            s["mean"], s["gci_lo"], s["gci_hi"], s["n_groups"])

        r = _one(rows, dataset=ds, subset="naming_gt_entity")
        assert (r["split_uses_gt"], int(r["n_patterns"])) == ("1", 1)
        assert (float(r["mean_ari"]), float(r["gci_lo"]),
                float(r["gci_hi"]), int(r["n_no_block"])) == (1.0, 1.0, 1.0, 0)

        r = _one(rows, dataset=ds, subset="naming_no_gt_entity")
        assert (r["split_uses_gt"], int(r["n_patterns"])) == ("1", 1)
        assert int(r["n_rhs_names_gt"]) == 0
        assert float(r["mean_ari"]) == pytest.approx(MEAN_THING2)
        assert int(r["n_no_block"]) == n // 2


def test_outputs_name_no_path_and_are_the_same_bytes_on_a_second_run(
        release, outputs):
    again = release.tmp / "out2"
    assert LS.main(_argv(release, again)) == 0
    names = ["law_literals.csv", "law_names.csv", "law_sensitivity_meta.json"]
    assert sorted(p.name for p in outputs.iterdir()) == names
    for name in names:
        data = (outputs / name).read_bytes()
        assert data == (again / name).read_bytes(), name
        assert b"\r" not in data, name
        for part in (str(release.tmp), release.tmp.as_posix()):
            assert part.encode("utf-8") not in data, name
    meta = json.loads((outputs / "law_sensitivity_meta.json")
                      .read_text(encoding="utf-8"))
    assert P.absolute_paths_in(meta) == []
    assert meta["inputs"]["corpus_zip"] == P.file_ref(release.zip)
    assert meta["inputs"]["raw_archive"] == {**P.file_ref(release.raw),
                                             "as_scored": True}
    assert meta["inputs"]["groups"] == {**P.file_ref(release.groups),
                                        "as_scored": True}
    assert meta["n_boot"] == 200
    assert isinstance(meta["code"]["dirty"], bool)


def test_the_script_pins_the_environment_and_writes_the_same_tables(
        release, outputs):
    # run as the README runs it: the tool re-executes itself pinned
    out = release.tmp / "out-script"
    r = subprocess.run([sys.executable, str(USECASE / "tools" /
                                            "law_sensitivity.py"),
                        *_argv(release, out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for name in ("law_literals.csv", "law_names.csv"):
        assert (out / name).read_bytes() == (outputs / name).read_bytes(), name
    meta = json.loads((out / "law_sensitivity_meta.json")
                      .read_text(encoding="utf-8"))
    assert meta["env"] == {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    assert meta["hash_randomization"] == 0
    assert str(release.tmp) not in r.stdout + r.stderr


# ---- the replication check is fatal
def _retar(src, dst, edit):
    """A copy of the archive with ``edit(name, bytes) -> bytes`` applied."""
    with tarfile.open(src, "r:gz") as tin, tarfile.open(dst, "w:gz") as tout:
        for m in tin.getmembers():
            data = edit(m.name, tin.extractfile(m).read())
            ti = tarfile.TarInfo(m.name)
            ti.size = len(data)
            tout.addfile(ti, io.BytesIO(data))
    return dst


def test_a_corpus_file_that_is_not_the_runs_is_fatal(release, tmp_path):
    z = tmp_path / "corpus-test.zip"
    with zipfile.ZipFile(release.zip) as zin, zipfile.ZipFile(z, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            zout.writestr(name, data + b"\n# edited\n"
                          if name.endswith("o050.ttl") else data)
    with pytest.raises(SystemExit, match="github/o050.*sha256"):
        LS.main(_argv(release, tmp_path / "out", **{"corpus-zip": z}))
    assert not (tmp_path / "out").exists()


def test_an_archived_block_that_is_not_reproduced_is_fatal(release, tmp_path):
    def edit(name, data):
        if not name.endswith("methods-plain/predictions.jsonl"):
            return data
        rows = [json.loads(l) for l in data.decode("utf-8").splitlines()]
        row = next(r for r in rows if r["method"] == "law_ap")
        row["clusters"][0] = row["clusters"][0][:-1]
        return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
    raw = _retar(release.raw, tmp_path / "uc1-test-raw.tar.gz", edit)
    with pytest.raises(SystemExit, match="block"):
        LS.main(_argv(release, tmp_path / "out", raw=raw))
    assert not (tmp_path / "out").exists()


def test_archived_mining_statistics_that_are_not_reproduced_are_fatal(
        release, tmp_path):
    def edit(name, data):
        if not name.endswith("methods-plain/lawrynowicz_mining_stats.json"):
            return data
        return json.dumps({**json.loads(data), "n_axiom_patterns": 99}
                          ).encode("utf-8")
    raw = _retar(release.raw, tmp_path / "uc1-test-raw.tar.gz", edit)
    with pytest.raises(SystemExit, match="mining statistics.*n_axiom_patterns"):
        LS.main(_argv(release, tmp_path / "out", raw=raw))


def _edited_scores(release, tmp_path, name, edit):
    """A copy of the score tables with ``edit(text) -> text`` on one file."""
    scores = tmp_path / "scores"
    scores.mkdir()
    for f in release.scores.iterdir():
        data = f.read_bytes()
        if f.name == name:
            data = edit(data.decode("utf-8")).encode("utf-8")
        (scores / f.name).write_bytes(data)
    return scores


def test_a_committed_ari_that_is_not_reproduced_is_fatal(release, tmp_path):
    def edit(text):
        lines = text.splitlines(keepends=True)
        i = next(n for n, l in enumerate(lines)
                 if l.startswith("plain,github,all,o003,law_ap,"))
        cells = lines[i].split(",")
        cells[5] = "0.5"
        lines[i] = ",".join(cells)
        return "".join(lines)
    scores = _edited_scores(release, tmp_path, "per_ontology.csv", edit)
    with pytest.raises(SystemExit, match="ARI"):
        LS.main(_argv(release, tmp_path / "out", scores=scores))
    assert not (tmp_path / "out").exists()


def test_law_rows_that_differ_on_the_twin_are_fatal(release, tmp_path):
    def edit(text):
        return text.replace("github,law_ap,identical,96,96,0,",
                            "github,law_ap,identical,96,95,1,")
    scores = _edited_scores(release, tmp_path, "twin_check.csv", edit)
    with pytest.raises(SystemExit, match="twin"):
        LS.main(_argv(release, tmp_path / "out", scores=scores))


# ------------------------------------------------- review of 22 December 2026
def test_the_meta_file_ends_with_a_newline(outputs):
    assert (outputs / "law_sensitivity_meta.json").read_bytes().endswith(b"}\n")


def test_an_input_other_than_the_scored_one_stops_the_tool(release, tmp_path):
    # the same groups, but not the bytes score_meta.json records: the intervals
    # and sign tests would rest on another file, so nothing may be written
    other = tmp_path / "groups.csv"
    other.write_bytes(release.groups.read_bytes() + b"\n")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        LS.main(_argv(release, out, groups=other))
    assert not out.exists() or not any(out.iterdir())
