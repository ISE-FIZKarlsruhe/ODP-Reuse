#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
law_sensitivity.py -- what the literals and the entity names do to the
Lawrynowicz et al. rows of UC1.

``run_method_eval.py`` fits the re-implementation of Lawrynowicz et al.
(``extractbench/lawrynowicz/``) once over the UC1 population and reads the
mined patterns back per ontology (rows ``law_ap`` and ``law_cfp``).  Two
properties of that fit decide how the rows are read.  This tool measures both
from a release's own files, with the benchmark's own code: the loader, the
forest, the fit and the read-back of the run, the scorer's metrics and its
statistics.  Nothing is re-implemented here.

A. LITERALS  (law_literals.csv)
    The run builds the axiom forests from ``strip_annotations(graph)``
    (pipeline/odpqual/entities.py), which removes every triple whose object
    is a literal.  The number of a cardinality restriction, a literal
    ``hasValue`` filler, a literal ``oneOf`` member and the facets of a
    datatype restriction are such triples, so an axiom that needs one is
    dropped or encoded without that part.  The variant ``:literals`` builds
    the forests from the graph as parsed and changes nothing else: the same
    entity universe, the paper's 1% support rule, sigma_CF and the size cap.

    The parsed graph also keeps what else strip_annotations removes: triples
    with an annotation predicate, and every triple of an owl:Ontology node.
    No class expression reads either, unless a class is also declared as the
    ontology.  The tool checks that per ontology: the forest from the parsed
    graph must equal the forest from the stripped graph with only its
    literal-object triples back (``forests`` in the meta file counts the
    ontologies where it does, and the triples under each rule).

    Per dataset and metric (ARI, penalised matched F1) the table gives
    a - b for ``law_ap:literals`` - ``law_ap`` and ``law_cfp:literals`` -
    ``law_cfp``, and for the ARI ``law_ap`` and ``law_ap:literals`` against
    connected components.

B. NAMES  (law_names.csv)
    The mined patterns keep entity names (IRIs) and support is counted in
    ontologies, so a pattern that names an entity several ontologies reuse can
    be frequent for that reason; the IRI-hashed twin keeps equal IRIs equal
    across files, so it does not remove this.  The tool counts the axiom
    patterns of the as-run fit by the names they carry, splits them into those
    that name at least one entity of a ground-truth instance of some ontology
    of the population and the rest, and reads each subset back on its own.
    THE SPLIT USES THE GROUND TRUTH: it is a diagnostic of where the row's
    score comes from, not a method (column ``split_uses_gt``).

THE RUN IS REPLICATED FIRST, AND A FAILURE IS FATAL
    Every ontology's main file is read from the corpus zip into memory and
    its SHA-256 must be the one of the run record in the raw archive.  Fitted
    as the run did, the tool must then reproduce the archived mining
    statistics, every archived ``law_ap`` and ``law_cfp`` prediction of the
    plain run (the same blocks, any order) and the committed per-ontology ARI
    of both rows on both corpora (maximum absolute difference 0).  Otherwise
    it stops and writes nothing.  The Lawrynowicz rows must be identical on
    the plain corpus and the twin (``twin_check.csv``), which is what lets
    the fit on the plain corpus stand for both.

Inputs
    --corpus-zip FILE   the release's corpus zip
                        (``corpus/<dataset>/<ontology_id>/<file>``)
    --raw FILE          the raw UC1 outputs of the release (pack_uc1.py):
                        run records, archived predictions, mining statistics
    --gt DIR            the frozen ground truth (default: v2.1.0)
    --scores DIR        the committed score tables: per_ontology.csv,
                        twin_check.csv and score_meta.json (default: v2.1.0)
    --groups FILE       the repository groups of the recommendation use case
    Both archives hold third-party files: they are read as data (zipfile,
    tarfile, the RDF parser).  odpqual's parser reads a path, so each main
    file is written to a private temporary folder for the parse and removed.

Statistics (extractbench/stats.py, as score_uc1.py applies them)
    Means over ontologies.  Intervals: 95% percentile bootstrap, whole
    repository groups resampled (--n-boot, default 10,000).  Tests: the exact
    two-sided sign test over groups, each voting with the sign of its mean
    difference; unadjusted, these are sensitivity rows.  Seeds are
    score_uc1.py's (``nulls.stable_seed``) for the headline corpus, with this
    tool's row names, so a row that also exists in summary.csv or paired.csv
    (``law_ap``; ``law_ap`` - ``connected_components``) is reproduced with its
    interval.  All numbers are for the view ``all`` (every instance).

Outputs (--out, default stats/uc1-v210)
    law_literals.csv, law_names.csv and law_sensitivity_meta.json (inputs by
    file name and SHA-256, the replication check, the mining statistics and
    forests of both variants, the seed scheme, the columns, the code state;
    no path, no time).  Two runs on the same inputs and code write the same
    bytes.

Usage (about four minutes for v2.1.0)
-----
    python -I tools/law_sensitivity.py \
        --corpus-zip corpus-9b038eeccc25fca8d93ab9b8647843a0.zip \
        --raw uc1-v2.1.0-raw.tar.gz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
for _p in (_USECASE, _REPO / "pipeline", _USECASE / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# The fit is replicated in the run's environment: a fixed PYTHONHASHSEED and
# one BLAS/OpenMP thread, set before anything heavy is imported
# (extractbench/runenv.py).  Importing this module stays side-effect free.
from extractbench import provenance as P  # noqa: E402
from extractbench.runenv import (interpreter_flags, pinned_env,  # noqa: E402
                                 reexec_if_unpinned)

if __name__ == "__main__":
    _rc = reexec_if_unpinned()
    if _rc is not None:
        sys.exit(_rc)

logging.getLogger("rdflib").setLevel(logging.ERROR)

import numpy as np  # noqa: E402
from rdflib import Literal, OWL, RDF  # noqa: E402

import score_uc1  # noqa: E402
from extractbench import metrics as M  # noqa: E402
from extractbench import nulls  # noqa: E402
from extractbench import stats as S  # noqa: E402
from extractbench.lawrynowicz import extract as law_extract, fit_corpus  # noqa: E402
from extractbench.lawrynowicz.axiom_trees import (ENTITY_TYPES, T_F,  # noqa: E402
                                                  T_LHS, T_LIT, T_N)
from extractbench.lawrynowicz.method import (DEFAULT_SIGMA_CF, Fitted,  # noqa: E402
                                             _clusters_for)
from extractbench.lawrynowicz.support import min_support_from_rule  # noqa: E402
from extractbench.lawrynowicz.treemine import (DEFAULT_MAX_SIZE,  # noqa: E402
                                               canon_labels, is_axiom_pattern,
                                               mine)
from odpqual.entities import (collect_entities, is_annotation_predicate,  # noqa: E402
                              is_builtin, parse_graph, strip_annotations)
from run_method_eval import law_forest  # noqa: E402

AS_RUN, LITERALS, LITERAL_RULE_ONLY = "as_run", "literals", "literal_rule_only"
ROWS = (("law_ap", "axiom_pattern"), ("law_cfp", "class_frame"))
SUFFIX = ":literals"                 # labels the variant's rows, as ":support4"
REFERENCE = "connected_components"
VARIANTS = ("plain", "hashed")       # the corpora of the committed score tables
VARIANT = "hashed"                   # the headline corpus: its rows are the
                                     # reference and its name is in every seed
VIEW = "all"                         # every ground-truth instance
METRICS = ("ari", "mf1_penalised")
SUPPORT_PCT = 1.0                    # the paper's rule, the run's setting
SUBSETS = ("all_patterns", "naming_gt_entity", "naming_no_gt_entity")
RHS_TYPES = ENTITY_TYPES - {T_LHS}   # class, property and individual nodes
TREE_NODES = (("n_trees_with_cardinality", T_N), ("n_trees_with_literal", T_LIT),
              ("n_trees_with_facet", T_F))
TRIPLE_KEYS = ("parsed", "removed", "annotation_predicate", "literal_object",
               "ontology_header", "literal_object_only")
NAME_COLS = ["n_patterns", "n_rhs_named", "n_lhs_named_only", "n_unnamed",
             "n_rhs_entity", "n_lhs_entity_only", "n_no_entity", "n_rhs_names",
             "n_rhs_names_vocabulary", "n_rhs_names_gt"]
PAIR_COLS = ["n", "mean_a", "mean_b", "mean_delta", "n_groups", "gci_lo",
             "gci_hi", "n_changed", "wins", "losses", "ties", "g_wins",
             "g_losses", "g_ties", "p_group"]
LITERALS_COLS = ["dataset", "view", "metric", "a", "b", *PAIR_COLS]
NAMES_COLS = ["dataset", "view", "subset", "split_uses_gt", *NAME_COLS, "n",
              "n_groups", "mean_ari", "gci_lo", "gci_hi", "n_no_block"]
COLUMNS = {
    "law_literals.csv": {
        "dataset, view": "the portion of the population; view 'all' = every "
                         "ground-truth instance",
        "metric": "ari or mf1_penalised (extractbench.metrics)",
        "a, b": "the rows compared, a - b: law_ap and law_cfp as run; with "
                "':literals', the same fit with the forests built from the "
                "parsed graph; connected_components is the committed row of "
                "the headline corpus",
        "n, mean_a, mean_b, mean_delta": "ontologies, the mean of each row "
                                         "and of a - b over them",
        "n_groups, gci_lo, gci_hi": "repository groups and the 95% bootstrap "
                                    "interval of mean_delta over them",
        "n_changed, wins, losses, ties": "ontologies with a - b not 0, above "
                                         "0, below 0 and equal to 0",
        "g_wins, g_losses, g_ties, p_group": "groups by the sign of their "
                                             "mean difference, and the exact "
                                             "two-sided sign test over them "
                                             "(unadjusted)",
    },
    "law_names.csv": {
        "subset": "all_patterns = the axiom patterns of the as-run fit "
                  "(the law_ap row); naming_gt_entity = those naming at "
                  "least one entity of a ground-truth instance of some "
                  "ontology of the population; naming_no_gt_entity = the rest",
        "split_uses_gt": "1 where the subset is defined by the ground truth: "
                         "a diagnostic, not a method",
        "n_patterns": "axiom patterns in the subset (the same on every "
                      "dataset: the fit is over the whole population)",
        "n_rhs_named, n_lhs_named_only, n_unnamed":
            "patterns with an IRI at a right-hand-side class, property or "
            "individual node; only at the left-hand-side node; at neither",
        "n_rhs_entity, n_lhs_entity_only, n_no_entity":
            "the same three counts when IRIs of the OWL, RDF, RDFS and XSD "
            "vocabularies are not counted: they are no entities of the "
            "benchmark (meta: names.vocabulary_terms)",
        "n_rhs_names, n_rhs_names_vocabulary, n_rhs_names_gt":
            "distinct IRIs at right-hand-side class, property or individual "
            "nodes; how many are vocabulary terms; how many are entities of "
            "a ground-truth instance",
        "n, n_groups, mean_ari, gci_lo, gci_hi":
            "ontologies, repository groups, the mean ARI of the subset read "
            "back on its own and its 95% bootstrap interval over groups",
        "n_no_block": "ontologies where the subset predicts no block",
    },
}


def fatal(message: str):
    """Stop: a check the numbers rest on failed, and nothing is written."""
    raise SystemExit(f"[FATAL] {message}")


# ---------------------------------------------------------------- forests
def encode_host(graph) -> dict:
    """The run's entity universe and the axiom forests of one parsed ontology.

    ``forests``:
      as_run             from ``strip_annotations(graph)``, as
                         run_method_eval.py builds it
      literals           from the graph as parsed
      literal_rule_only  from the stripped graph with only those triples back
                         that it lost for their literal object alone (no
                         annotation predicate, no owl:Ontology subject): the
                         check that nothing else the parsed graph keeps
                         reaches a forest
    ``triples``: what strip_annotations removes, rule by rule; a triple can
    fall under several rules, ``literal_object_only`` under that one alone.
    """
    stripped, removed = strip_annotations(graph)
    entities = collect_entities(stripped, wide=True)
    forests = {AS_RUN: law_forest(stripped), LITERALS: law_forest(graph)}
    headers = set(graph.subjects(RDF.type, OWL.Ontology))
    triples = dict.fromkeys(TRIPLE_KEYS, 0)
    triples.update(parsed=len(graph), removed=removed)
    under_a_rule = 0
    for s, p, o in graph:
        ann, lit, head = (is_annotation_predicate(p), isinstance(o, Literal),
                          s in headers)
        triples["annotation_predicate"] += ann
        triples["literal_object"] += lit
        triples["ontology_header"] += head
        under_a_rule += ann or lit or head
        if lit and not ann and not head:
            triples["literal_object_only"] += 1
            stripped.add((s, p, o))
    if under_a_rule != removed:
        fatal(f"strip_annotations removed {removed} triples, and "
              f"{under_a_rule} fall under its three rules (annotation "
              f"predicate, literal object, owl:Ontology subject): its rules "
              f"are no longer the ones this tool counts")
    forests[LITERAL_RULE_ONLY] = law_forest(stripped)
    return {"entities": entities, "forests": forests, "triples": triples}


def tree_bag(forest) -> Counter:
    """A forest as a multiset of whole trees: canonical forms, so neither the
    order of the trees nor that of a node's children matters."""
    return Counter(ft.canon(frozenset(range(ft.n))) for ft in forest)


def fit(forests: dict) -> tuple[Fitted, dict]:
    """The run's fit (run_method_eval.py, stage 2) over ``forests``, and its
    mining statistics as the run records them, without the timing."""
    try:
        support = min_support_from_rule(list(forests.values()), pct=SUPPORT_PCT)
    except ValueError as exc:
        fatal(str(exc))
    fitted = fit_corpus(forests, min_support=support["min_support"],
                        sigma_cf=DEFAULT_SIGMA_CF, support_unit="forest",
                        max_size=DEFAULT_MAX_SIZE, pre_encoded=True)
    stats = {**support, **dict(fitted.stats)}
    stats["cap_binds"] = bool(stats.get("hit_max_size"))
    stats["n_axiom_trees"] = sum(len(f) for f in forests.values())
    return fitted, stats


# ---------------------------------------------------------------- names
def names_of(canon) -> tuple[set[str], set[str]]:
    """(left-hand-side names, right-hand-side names) of a pattern: the IRIs at
    its LHS node, and at its class, property and individual nodes.  These are
    the encoder's entity types; a datatype, a literal, a cardinality and a
    facet are none."""
    labels = canon_labels(canon)
    return ({n for t, n in labels if t == T_LHS},
            {n for t, n in labels if t in RHS_TYPES})


def _entities(names) -> set[str]:
    """``names`` without the terms of the OWL, RDF, RDFS and XSD vocabularies
    (owl:Thing, ...), which are no entities of the benchmark."""
    return {n for n in names if not is_builtin(n)}


def split_by_names(patterns, gt_entities) -> tuple[list, list]:
    """(the patterns naming at least one of ``gt_entities``, the rest), each
    in the order given.  The name can be on either side of the axiom."""
    naming, rest = [], []
    for p in patterns:
        lhs, rhs = names_of(p.canon)
        (naming if _entities(lhs | rhs) & gt_entities else rest).append(p)
    return naming, rest


def name_counts(patterns, gt_entities) -> dict:
    """The NAME_COLS of a set of patterns (COLUMNS says what each counts)."""
    out = dict.fromkeys(NAME_COLS, 0)
    out["n_patterns"] = len(patterns)
    rhs_names: set[str] = set()
    for p in patterns:
        lhs, rhs = names_of(p.canon)
        rhs_names |= rhs
        out["n_rhs_named" if rhs else
            "n_lhs_named_only" if lhs else "n_unnamed"] += 1
        lhs, rhs = _entities(lhs), _entities(rhs)
        out["n_rhs_entity" if rhs else
            "n_lhs_entity_only" if lhs else "n_no_entity"] += 1
    out["n_rhs_names"] = len(rhs_names)
    out["n_rhs_names_vocabulary"] = len(rhs_names) - len(_entities(rhs_names))
    out["n_rhs_names_gt"] = len(_entities(rhs_names) & gt_entities)
    return out


def vocabulary_terms(patterns) -> dict[str, int]:
    """{vocabulary term at an entity node: number of patterns that name it}."""
    count: Counter = Counter()
    for p in patterns:
        lhs, rhs = names_of(p.canon)
        count.update(n for n in lhs | rhs if is_builtin(n))
    return dict(sorted(count.items()))


def read_back(patterns, forest_list, names, entities) -> dict:
    """{ontology: law_ap blocks} when only ``patterns`` are read back: the
    run's read-back (``_clusters_for``, then ``extract`` on the ontology's
    entity universe) over a part of the mined catalogue."""
    part = Fitted()
    for fid, name in enumerate(names):
        part.clusters[name] = _clusters_for(patterns, forest_list, fid, name,
                                            DEFAULT_SIGMA_CF)
    return {name: canonical_blocks(law_extract(part, name, entities[name],
                                               "axiom_pattern"))
            for name in names}


# ---------------------------------------------------------------- statistics
def canonical_blocks(clusters) -> list[list[str]]:
    """The blocks of a prediction in one fixed order: sorted members, sorted
    blocks.  The fit orders its patterns by the order of an rdflib store, which
    is not the same on every run; no reported number may depend on it.  The
    same block twice stays two blocks: the matched F1 counts both."""
    vals = clusters.values() if isinstance(clusters, Mapping) else clusters
    return sorted(sorted(c) for c in vals)


def paired_difference(a: dict, b: dict, dataset: str, groups: dict,
                      n_boot: int, seed: int) -> dict:
    """The PAIR_COLS of a - b, two {ontology_id: value} over the same
    ontologies: the scorer's paired statistics (``score_uc1.compare``), the
    two means, and how many ontologies change."""
    if not a or set(a) != set(b):
        fatal("a paired difference needs the same ontologies on both sides "
              f"({len(set(a) ^ set(b))} are on one side only)")
    st = score_uc1.compare(a, b, dataset, groups, n_boot, seed)
    keys = sorted(a)
    out = {**st, "mean_a": float(np.mean([a[o] for o in keys])),
           "mean_b": float(np.mean([b[o] for o in keys])),
           "n_changed": st["wins"] + st["losses"]}
    return {c: out[c] for c in PAIR_COLS}


def mean_interval(values: dict, dataset: str, groups: dict, n_boot: int,
                  seed: int) -> dict:
    """Mean of {ontology_id: value} with its group bootstrap interval, as
    ``score_uc1.summarise`` computes them."""
    keys = sorted(values)
    x = [values[o] for o in keys]
    grp = [groups.get((dataset, o), f"{dataset}:{o}") for o in keys]
    lo, hi = S.boot_ci(x, n_boot=n_boot, seed=seed, groups=grp)
    return {"n": len(x), "n_groups": len(set(grp)), "mean": float(np.mean(x)),
            "gci_lo": lo, "gci_hi": hi}


# ---------------------------------------------------------------- inputs
def read_main_file(zf: zipfile.ZipFile, key: tuple[str, str],
                   record: dict) -> bytes:
    """An ontology's main file, read from the corpus zip into memory.  Its
    bytes must be the ones the run read (the run record's SHA-256)."""
    ds, oid = key
    member = None
    for name in (record["main_file"], "corpus/" + record["main_file"]):
        try:
            zf.getinfo(name)
        except KeyError:
            continue
        member = name
        break
    if member is None:
        fatal(f"{ds}/{oid}: {record['main_file']} is not in the corpus zip")
    data = zf.read(member)
    if hashlib.sha256(data).hexdigest() != record["main_sha256"]:
        fatal(f"{ds}/{oid}: the sha256 of {member} in the corpus zip is not "
              f"the one of the run record: not the file the run read")
    return data


def parse_host(data: bytes, name: str, workdir: Path):
    """The graph of ``data``, parsed by odpqual as the run parsed the file.

    ``parse_graph`` reads a path, so the bytes go to a file of ``workdir`` (a
    private temporary folder) with the file's own suffix, which selects the
    syntax.  Relative IRIs resolve against the fixed base of ``name``
    (``<dataset>/<ontology_id>/<file>``), wherever the file lies.
    """
    path = workdir / ("host" + PurePosixPath(name).suffix)
    path.write_bytes(data)
    graph, err = parse_graph(path, name=name)
    if graph is None:
        fatal(f"{name}: the main file does not parse ({err})")
    return graph


def read_archive(raw: Path) -> dict:
    """What the run left in the raw archive (pack_uc1.py), read in memory.

    ``records``  {(dataset, ontology_id): main file and SHA-256} of the plain
                 run_uc1.py tree
    ``order``    the ontologies in the order run_method_eval.py fitted them
    ``blocks``   {(dataset, ontology_id): {row: blocks}}, the archived
                 law_ap and law_cfp predictions of the plain run
    ``mining``   its lawrynowicz_mining_stats.json
    """
    rows = {row for row, _g in ROWS}
    with tarfile.open(raw, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}

        def load(name: str) -> bytes:
            return tf.extractfile(members[name]).read()

        metas = [n for n in members
                 if n.count("/") == 1 and n.endswith("/pack_meta.json")]
        if len(metas) != 1:
            fatal(f"{raw.name} is no pack_uc1.py archive: it holds "
                  f"{len(metas)} pack_meta.json")
        pack = json.loads(load(metas[0]))
        root = pack["archive_root"]
        plain = {kind: [i["name"] for i in pack["inputs"]
                        if i["kind"] == kind and i["variant"] == "plain"]
                 for kind in ("run", "methods")}
        # the run itself: a sensitivity run labels its rows with a suffix
        runs = []
        for name in plain["methods"]:
            stats = f"{root}/{name}/lawrynowicz_mining_stats.json"
            if stats in members:
                mining = json.loads(load(stats))
                if not mining.get("row_suffix"):
                    runs.append((name, mining))
        if len(plain["run"]) != 1 or len(runs) != 1:
            fatal(f"{raw.name}: expected one run_uc1.py tree and one "
                  f"Lawrynowicz run of the plain corpus, found "
                  f"{len(plain['run'])} and {len(runs)}")
        methods, mining = runs[0]
        records = {}
        prefix = f"{root}/{plain['run'][0]}/onto/"
        for name in members:
            if name.startswith(prefix) and name.endswith(".json"):
                d = json.loads(load(name))
                records[(d["dataset"], d["ontology_id"])] = {
                    "main_file": d["main_file"],
                    "main_sha256": d["main_sha256"]}
        order: list[tuple[str, str]] = []
        blocks: dict = {}
        for line in load(f"{root}/{methods}/predictions.jsonl").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["dataset"], r["ontology"])
            if key not in blocks:
                blocks[key] = {}
                order.append(key)
            if r["method"] in rows:
                blocks[key][r["method"]] = r["clusters"]
    return {"records": records, "order": order, "blocks": blocks,
            "mining": mining}


def read_scores(path: Path) -> dict:
    """{(variant, dataset, row): {ontology_id: line}} of per_ontology.csv for
    the Lawrynowicz rows and the reference row, view VIEW."""
    wanted = {row for row, _g in ROWS} | {REFERENCE}
    out: dict = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["view"] == VIEW and r["row"] in wanted:
                out[(r["variant"], r["dataset"], r["row"])][r["ontology_id"]] = r
    return out


def read_twin_check(path: Path, n_hosts: dict) -> dict:
    """The Lawrynowicz rows of twin_check.csv.  They are identical on both
    corpora when every ontology has both predictions and none differs."""
    cols = ("n_both", "n_identical", "n_different", "n_only_plain",
            "n_only_hashed")
    rows = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] in {row for row, _g in ROWS}:
                rows[f"{r['dataset']}/{r['method']}"] = {
                    c: int(r[c]) for c in cols}
    same = all(rows.get(f"{ds}/{row}") == dict(zip(cols, (n, n, 0, 0, 0)))
               for ds, n in n_hosts.items() for row, _g in ROWS)
    return {"law_rows_identical": same, "rows": dict(sorted(rows.items()))}


def as_scored(scores: Path, raw: Path, gt: Path, group_refs: list) -> dict:
    """Whether the raw archive, the ground truth and the groups are the files
    the committed scores were computed from (score_meta.json); None where
    score_meta.json does not say."""
    path = scores / "score_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    arch = (meta.get("raw_archive") or {}).get("sha256")
    files = (meta.get("gt") or {}).get("files") or {}
    return {
        "raw_archive": (arch == P.sha256_file(raw)) if arch else None,
        "gt": (all(files.get(f) == P.sha256_file(gt / f) for f in GT_FILES)
               if files else None),
        "groups": ((meta.get("groups") or None) == group_refs
                   if meta.get("groups") else None)}


GT_FILES = ("gt_hosts.jsonl", "gt_instances.jsonl")


# ---------------------------------------------------------------- checks
def replicate(archive: dict, keys: list, fitted: Fitted, mining: dict,
              entities: dict, scored: dict, committed: dict) -> dict:
    """The replication check; fatal unless the run is reproduced.

    ``scored``: {row: {(dataset, ontology_id): scores}} of the as-run fit."""
    compared = sorted(k for k in archive["mining"]
                      if k not in ("fit_seconds", "row_suffix"))
    off = [k for k in compared if mining.get(k) != archive["mining"][k]]
    if off:
        fatal("the archived mining statistics are not reproduced: "
              + "; ".join(f"{k} (archived {archive['mining'][k]!r}, here "
                          f"{mining.get(k)!r})" for k in off))
    different = []
    for ds, oid in keys:
        for row, granularity in ROWS:
            here = canonical_blocks(law_extract(
                fitted, f"{ds}/{oid}", entities[f"{ds}/{oid}"], granularity))
            if here != canonical_blocks(archive["blocks"][(ds, oid)][row]):
                different.append(f"{ds}/{oid} {row}")
    n_pred = len(keys) * len(ROWS)
    if different:
        fatal(f"{len(different)} of {n_pred} archived predictions are not "
              f"reproduced, block for block (first: {different[0]})")
    worst = dict.fromkeys(METRICS, 0.0)
    n_values = 0
    for variant in VARIANTS:
        for row, _g in ROWS:
            for ds in sorted({k[0] for k in keys}):
                ref = committed.get((variant, ds, row), {})
                here = {o: s for (d, o), s in scored[row].items() if d == ds}
                if set(ref) != set(here):
                    fatal(f"per_ontology.csv has not the run's ontologies "
                          f"for {variant}/{ds}/{row} ({len(ref)} against "
                          f"{len(here)})")
                for o, s in here.items():
                    for m in METRICS:
                        worst[m] = max(worst[m], abs(s[m] - float(ref[o][m])))
                n_values += len(here)
    if worst["ari"] > 0:
        fatal(f"the committed per-ontology ARI of the Lawrynowicz rows is "
              f"not reproduced: maximum absolute difference {worst['ari']!r}")
    return {"ok": True, "mining_statistics_equal": True,
            "mining_statistics_compared": compared,
            "n_predictions": n_pred, "n_block_sets_identical": n_pred,
            "n_ari_compared": n_values, "ari_max_abs_diff": worst["ari"],
            "mf1_penalised_max_abs_diff": worst["mf1_penalised"]}


# ---------------------------------------------------------------- main
def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _code_state() -> dict:
    """Commit, dirty flag and a digest of the code that ran: the files
    provenance.py lists for a UC1 tool, for this tool and those it imports."""
    files: set = set()
    for tool in ("law_sensitivity.py", "run_method_eval.py",
                 "run_extraction_eval.py", "score_uc1.py"):
        files |= set(P.uc1_code_files(_REPO, tool))
    return {**P.git_state(_REPO),
            "code_sha256": P.code_digest(sorted(files), _REPO)}


def _versions() -> dict:
    import rdflib
    import scipy
    import sklearn
    return {"python": platform.python_version(), "rdflib": rdflib.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-zip", type=Path, required=True,
                    help="the release's corpus zip")
    ap.add_argument("--raw", type=Path, required=True,
                    help="the raw UC1 outputs of the release, "
                         "uc1-<version>-raw.tar.gz (pack_uc1.py)")
    ap.add_argument("--gt", type=Path,
                    default=_USECASE / "benchmark" / "uc1" / "v2.1.0",
                    help="the frozen ground truth (default: "
                         "benchmark/uc1/v2.1.0)")
    ap.add_argument("--scores", type=Path,
                    default=_USECASE / "stats" / "uc1-v210",
                    help="the committed score tables (default: "
                         "stats/uc1-v210)")
    ap.add_argument("--groups", type=Path,
                    default=_USECASE.parent / "odp-recommendation" / "groups"
                    / "v2.1.0" / "groups.csv",
                    help="UC2's groups (default: ../odp-recommendation/"
                         "groups/v2.1.0/groups.csv)")
    ap.add_argument("--out", type=Path,
                    default=_USECASE / "stats" / "uc1-v210",
                    help="default: stats/uc1-v210")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    # absolute, links not followed (run_method_eval.py says why)
    for name in ("corpus_zip", "raw", "gt", "scores", "groups", "out"):
        setattr(args, name, Path(os.path.abspath(getattr(args, name))))
    for name in ("corpus_zip", "raw", "groups"):
        if not getattr(args, name).is_file():
            ap.error(f"--{name.replace('_', '-')}: no such file: "
                     f"{getattr(args, name).name}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()

    # ---------------- the population: the run's, in the run's order ----
    hosts = score_uc1.load_gt(args.gt)
    groups, group_refs = score_uc1.load_groups([str(args.groups)])
    archive = read_archive(args.raw)
    keys = archive["order"]
    datasets = sorted({ds for ds, _o in keys})
    n_hosts = {ds: sum(1 for k in keys if k[0] == ds) for ds in datasets}
    rows = {row for row, _g in ROWS}
    for what, missing in (
            ("a run record", [k for k in keys if k not in archive["records"]]),
            ("an archived law_ap and law_cfp prediction",
             [k for k in keys if set(archive["blocks"][k]) != rows]),
            ("a ground-truth instance",
             [k for k in keys if not hosts.get(k, {}).get("gt")]),
            ("a repository group", [k for k in keys if k not in groups])):
        if missing:
            fatal(f"{len(missing)} ontologies of the run have not {what} "
                  f"(first: {'/'.join(missing[0])})")
    extra = sorted(set(hosts) - set(keys))
    if extra:
        fatal(f"{len(extra)} hosts of the ground truth are not in the run "
              f"(first: {'/'.join(extra[0])})")
    twin = read_twin_check(args.scores / "twin_check.csv", n_hosts)
    if not twin["law_rows_identical"]:
        fatal("twin_check.csv does not show the Lawrynowicz rows identical "
              "on the plain corpus and the twin for every ontology: the fit "
              "on the plain corpus cannot stand for both")
    committed = read_scores(args.scores / "per_ontology.csv")
    print(f"population: {len(keys)} ontologies ("
          + ", ".join(f"{ds} {n}" for ds, n in n_hosts.items())
          + f"), fitted in the run's order; main files from "
          f"{args.corpus_zip.name}", flush=True)

    # ---------------- parse every main file once, encode three ways ----
    forests = {AS_RUN: {}, LITERALS: {}}
    entities: dict[str, list[str]] = {}
    triples = dict.fromkeys(TRIPLE_KEYS, 0)
    trees = {v: dict.fromkeys([k for k, _t in TREE_NODES], 0)
             for v in (AS_RUN, LITERALS)}
    diff = dict.fromkeys(["n_hosts_forest_differs", "n_trees_in_both",
                          "n_trees_only_as_run", "n_trees_only_literals",
                          "n_hosts_same_forest_literal_rule_only"], 0)
    with zipfile.ZipFile(args.corpus_zip) as zf, \
            tempfile.TemporaryDirectory(prefix="law_sensitivity_") as tmp:
        for i, (ds, oid) in enumerate(keys, 1):
            rec = archive["records"][(ds, oid)]
            name = f"{ds}/{oid}/{PurePosixPath(rec['main_file']).name}"
            if name != rec["main_file"]:
                fatal(f"{ds}/{oid}: the run record names {rec['main_file']}, "
                      f"not a file of the ontology's folder")
            host = encode_host(parse_host(read_main_file(zf, (ds, oid), rec),
                                          name, Path(tmp)))
            entities[f"{ds}/{oid}"] = host["entities"]
            for v in (AS_RUN, LITERALS):
                forests[v][f"{ds}/{oid}"] = host["forests"][v]
                for col, node in TREE_NODES:
                    trees[v][col] += sum(
                        1 for ft in host["forests"][v]
                        if any(t == node for t, _n in ft.labels))
            for k in TRIPLE_KEYS:
                triples[k] += host["triples"][k]
            bags = {v: tree_bag(f) for v, f in host["forests"].items()}
            both = sum((bags[AS_RUN] & bags[LITERALS]).values())
            diff["n_hosts_forest_differs"] += bags[AS_RUN] != bags[LITERALS]
            diff["n_trees_in_both"] += both
            diff["n_trees_only_as_run"] += len(host["forests"][AS_RUN]) - both
            diff["n_trees_only_literals"] += (len(host["forests"][LITERALS])
                                              - both)
            diff["n_hosts_same_forest_literal_rule_only"] += (
                bags[LITERALS] == bags[LITERAL_RULE_ONLY])
            if i % 100 == 0 or i == len(keys):
                print(f"  parsed and encoded {i}/{len(keys)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- fit both variants as the run fitted --------------
    fitted, mining = {}, {}
    for v in (AS_RUN, LITERALS):
        fitted[v], mining[v] = fit(forests[v])
        st = mining[v]
        print(f"[{v}] {st['n_axiom_trees']} axiom trees; support "
              f"{st['min_support']} ({st['support_pct']}% of "
              f"{st['n_nonempty_forests']} non-empty forests of "
              f"{st['n_forests']}); {st['n_frequent']} frequent, "
              f"{st['n_maximal']} maximal subtrees, "
              f"{st['n_axiom_patterns']} axiom patterns; the size cap of "
              f"{st['max_size']} binds on {st['hit_max_size']}", flush=True)

    def score(blocks, key):
        return M.score_partition(
            hosts[key]["entities"], blocks,
            {p: set(e) for p, e in hosts[key]["gt"].items()})

    scored: dict = {}
    for v, suffix in ((AS_RUN, ""), (LITERALS, SUFFIX)):
        for row, granularity in ROWS:
            scored[row + suffix] = {
                (ds, oid): score(canonical_blocks(law_extract(
                    fitted[v], f"{ds}/{oid}", entities[f"{ds}/{oid}"],
                    granularity)), (ds, oid))
                for ds, oid in keys}

    # ---------------- the run is reproduced, or nothing is written -----
    replication = replicate(archive, keys, fitted[AS_RUN], mining[AS_RUN],
                            entities, scored, committed)
    print(f"replication: mining statistics equal; "
          f"{replication['n_block_sets_identical']} of "
          f"{replication['n_predictions']} archived predictions identical; "
          f"per-ontology ARI max abs diff {replication['ari_max_abs_diff']} "
          f"over {replication['n_ari_compared']} committed values", flush=True)
    if replication["mf1_penalised_max_abs_diff"] > 0:
        fatal(f"the committed penalised matched F1 differs by up to "
              f"{replication['mf1_penalised_max_abs_diff']!r}")

    def values(row, ds, metric):
        return {o: s[metric] for (d, o), s in scored[row].items() if d == ds}

    # ---------------- A. literals --------------------------------------
    reference = {ds: {o: float(r["ari"]) for o, r in
                      committed[(VARIANT, ds, REFERENCE)].items()}
                 for ds in datasets}
    literal_rows = []
    for ds in datasets:
        pairs = [(m, row + SUFFIX, row) for m in METRICS for row, _g in ROWS]
        pairs[len(ROWS):len(ROWS)] = [("ari", "law_ap", REFERENCE),
                                      ("ari", "law_ap" + SUFFIX, REFERENCE)]
        for metric, a, b in pairs:
            vb = reference[ds] if b == REFERENCE else values(b, ds, metric)
            literal_rows.append({
                "dataset": ds, "view": VIEW, "metric": metric, "a": a, "b": b,
                **paired_difference(
                    values(a, ds, metric), vb, ds, groups, args.n_boot,
                    nulls.stable_seed("paired", VARIANT, ds, VIEW, metric,
                                      a, b))})

    # ---------------- B. names ------------------------------------------
    names = list(forests[AS_RUN])
    forest_list = [forests[AS_RUN][n] for n in names]
    patterns, _stats = mine(forest_list, mining[AS_RUN]["min_support"],
                            "forest", max_size=DEFAULT_MAX_SIZE)
    patterns = [p for p in patterns if is_axiom_pattern(p.canon)]
    if len(patterns) != mining[AS_RUN]["n_axiom_patterns"]:
        fatal(f"mining the as-run forests again gave {len(patterns)} axiom "
              f"patterns, the fit {mining[AS_RUN]['n_axiom_patterns']}")
    gt_entities = {e for k in keys for ents in hosts[k]["gt"].values()
                   for e in ents}
    naming, rest = split_by_names(patterns, gt_entities)
    name_rows = []
    all_patterns_diff = 0.0
    for subset, part in zip(SUBSETS, (patterns, naming, rest)):
        blocks = read_back(part, forest_list, names, entities)
        part_scores = {(ds, oid): score(blocks[f"{ds}/{oid}"], (ds, oid))
                       for ds, oid in keys}
        if subset == SUBSETS[0]:
            all_patterns_diff = max(
                abs(s["ari"] - scored["law_ap"][k]["ari"])
                for k, s in part_scores.items())
            if all_patterns_diff > 0:
                fatal("reading all axiom patterns back does not give the "
                      "law_ap row: maximum absolute ARI difference "
                      f"{all_patterns_diff!r}")
        row = "law_ap" if subset == SUBSETS[0] else f"law_ap:{subset}"
        counts = name_counts(part, gt_entities)
        for ds in datasets:
            ari = {o: s["ari"] for (d, o), s in part_scores.items() if d == ds}
            mi = mean_interval(ari, ds, groups, args.n_boot,
                               nulls.stable_seed("boot", VARIANT, ds, VIEW,
                                                 row, "ari"))
            name_rows.append({
                "dataset": ds, "view": VIEW, "subset": subset,
                "split_uses_gt": int(subset != SUBSETS[0]), **counts,
                "n": mi["n"], "n_groups": mi["n_groups"],
                "mean_ari": mi["mean"], "gci_lo": mi["gci_lo"],
                "gci_hi": mi["gci_hi"],
                "n_no_block": sum(1 for (d, _o), s in part_scores.items()
                                  if d == ds and s["n_pred"] == 0)})
    name_rows.sort(key=lambda r: (r["dataset"], SUBSETS.index(r["subset"])))

    # ---------------- outputs -------------------------------------------
    same = as_scored(args.scores, args.raw, args.gt, group_refs)
    for what, ok in same.items():
        if ok is False:
            fatal(f"{what}: not the file score_meta.json records")
    ref_cc = [abs(float(committed[("plain", ds, REFERENCE)][o]["ari"]) - x)
              for ds in datasets for o, x in reference[ds].items()]
    meta = {
        "tool": "law_sensitivity.py",
        "inputs": {
            "corpus_zip": P.file_ref(args.corpus_zip),
            "raw_archive": {**P.file_ref(args.raw),
                            "as_scored": same["raw_archive"]},
            "gt": {"dir": args.gt.name,
                   "files": {f: P.sha256_file(args.gt / f) for f in GT_FILES},
                   "as_scored": same["gt"]},
            "groups": {**P.file_ref(args.groups), "as_scored": same["groups"]},
            "per_ontology": P.file_ref(args.scores / "per_ontology.csv"),
            "twin_check": P.file_ref(args.scores / "twin_check.csv")},
        "population": {"n_hosts": len(keys), "n_hosts_by_dataset": n_hosts,
                       "n_main_files_sha256_checked": len(keys)},
        "settings": {
            "corpus": "plain", "view": VIEW, "reference_variant": VARIANT,
            "support_rule_pct": SUPPORT_PCT, "sigma_cf": DEFAULT_SIGMA_CF,
            "max_size": DEFAULT_MAX_SIZE, "support_unit": "forest",
            "fit_order": "the run's (order of the archived predictions)",
            "entity_universe": "collect_entities(strip_annotations(graph)), "
                               "for both variants"},
        "n_boot": args.n_boot,
        "seeds": {
            "scheme": "extractbench.nulls.stable_seed, with the parts "
                      "score_uc1.py gives a row of the headline corpus",
            "law_literals.csv": ["paired", VARIANT, "<dataset>", VIEW,
                                 "<metric>", "<a>", "<b>"],
            "law_names.csv": ["boot", VARIANT, "<dataset>", VIEW,
                              "law_ap | law_ap:<subset>", "ari"]},
        "replication": replication,
        "twin_check": {
            **twin,
            "says": "the Lawrynowicz predictions are identical on the plain "
                    "corpus and the IRI-hashed twin for every ontology; the "
                    "committed per-ontology ARI of both rows was compared on "
                    "both corpora (replication.n_ari_compared)",
            "reference_ari_plain_vs_hashed_max_abs_diff": max(ref_cc),
            "literals_variant": "fitted on the plain corpus only"},
        "forests": {
            AS_RUN: {"graph": "strip_annotations(parsed graph), as "
                              "run_method_eval.py",
                     "n_axiom_trees": mining[AS_RUN]["n_axiom_trees"],
                     **trees[AS_RUN]},
            LITERALS: {"graph": "the parsed graph: nothing removed",
                       "n_axiom_trees": mining[LITERALS]["n_axiom_trees"],
                       **trees[LITERALS]},
            **diff,
            "literal_rule_only": "the stripped graph with the "
                                 "literal_object_only triples back",
            "triples": triples},
        "mining": mining,
        "names": {
            "diagnostic": "the split uses the ground truth: it shows where "
                          "the law_ap score comes from and is not a method",
            "n_gt_entities": len(gt_entities),
            "n_axiom_patterns": len(patterns),
            "all_patterns_vs_law_ap_ari_max_abs_diff": all_patterns_diff,
            "vocabulary_terms": vocabulary_terms(patterns)},
        "columns": COLUMNS,
        "code": _code_state(),
        "versions": _versions(),
        "env": pinned_env(), **interpreter_flags(),
    }
    paths = P.absolute_paths_in(meta)
    if paths:
        fatal(f"the meta file would name a local path: {paths[0][:80]}")
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "law_literals.csv", literal_rows, LITERALS_COLS)
    _write_csv(args.out / "law_names.csv", name_rows, NAMES_COLS)
    (args.out / "law_sensitivity_meta.json").write_bytes(
        (json.dumps(meta, indent=2) + "\n").encode("utf-8"))

    for r in literal_rows:
        print(f"A  {r['dataset']:7s} {r['metric']:13s} {r['a']} - {r['b']}: "
              f"{r['mean_a']:.4f} - {r['mean_b']:.4f} = {r['mean_delta']:+.4f} "
              f"[{r['gci_lo']:+.4f}, {r['gci_hi']:+.4f}]; changed on "
              f"{r['n_changed']} of {r['n']}; groups {r['g_wins']}/"
              f"{r['g_losses']}/{r['g_ties']}, p {r['p_group']:.3g}",
              flush=True)
    for r in name_rows:
        print(f"B  {r['dataset']:7s} {r['subset']:20s} {r['n_patterns']:4d} "
              f"patterns: ARI {r['mean_ari']:.4f} [{r['gci_lo']:.4f}, "
              f"{r['gci_hi']:.4f}]; no block on {r['n_no_block']} of "
              f"{r['n']}", flush=True)
    print(f"[OK] law_literals.csv, law_names.csv, law_sensitivity_meta.json "
          f"-> {args.out.name} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
