"""
RQ1-RQ3 measures over the quality-gated corpus, read from the release layout.

The population is defined by MANIFEST.csv (rows with an empty ``drop_reason``)
and the files by the release corpus: ``<corpus>/<dataset>/<ontology_id>/``
holding the ontology file and ``patterns/*``, exactly as inside ``corpus.zip``.
The ontology file is the one the MANIFEST row names (``path``, relative to the
corpus root from v2.0.0 on). A manifest row that cannot be analysed is never
dropped silently: it is returned in ``skipped`` with a reason.

Row-level outputs (one function, ``analyse``)
    pairs      one row per attached (ontology, pattern file): the views' reuse
               measures (n_reused = the views' n_reused_entities, coverage_pct)
               plus whether the host imports the pattern.
    per_onto   one row per ontology: entity counts, "beyond pattern", imports,
               and the v1.x role counts recounted once per ontology (occ_*).
    units      one row per (ontology, pattern, reused entity) with the RQ2 forms
               of that entity in the host under both partner rules, and the
               copied_verbatim_only flag (odpstats.forms).
    skipped    manifest rows not analysed, with the reason.

Dataset tables are built from those rows (rq1, rq1_top_patterns,
coverage_table, beyond_pattern_table here; the RQ2 tables in odpstats.forms;
RQ3 in odpstats.owlapi), so partial runs can be merged and tables rebuilt
without re-parsing.

RQ1  Extent of reuse: ontologies and distinct patterns with any reuse and with
     complete reuse, thresholds, mean patterns per ontology, top patterns.
RQ2  Forms of reuse, in one unit (the reused entity); see odpstats.forms.
RQ3  Sources of complexity, from OWL API construct sets; see odpstats.owlapi.
Coverage and beyond pattern: coverage_table, beyond_pattern_table.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, URIRef

from odpqual.entities import collect_entities, parse_graph, strip_annotations
from odpqual.gate import PATTERN_LIBRARY_NAMESPACES, main_ontology_file, pattern_files

from .forms import (
    ANONYMOUS_ONTOLOGY_PREFIX,
    BREAKDOWN,
    FORMS,
    LEGACY_ROLES,
    PARTNER_RULES,
    axiom_keys,
    entity_form_variants,
    graph_iris,
    imported_iris,
    imports_pattern,
    ontology_iris,
    unit_column,
)

THRESHOLDS = (10, 30, 50, 70, 90, 100)

# Windows without long-path support cannot open paths of 260 characters or
# more: Path.is_file() is simply False there, which used to drop ontologies
# without a trace. Such paths are now reported as "path_too_long".
MAX_PATH = 260

# Skips that follow from an option the user chose; every other skip of a
# gated row is unexpected and makes the run fail (exit status 2).
EXPECTED_SKIPS = frozenset({"size_limit"})


class Skip(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reuse_roles(g: Graph, host_ents: set[str],
                pattern_ents: set[str]) -> Counter:
    """The v1.x role counter: occurrences of the roles reused entities play.

    v1.x called it once per (ontology, pattern) pair and summed, which counted a
    host triple once for every pattern containing the IRI (the DOS-DP
    inflation). ``analyse`` now calls it once per ontology with ``p_union``;
    the result is kept only for the "what changed" table
    (forms.occurrences_table). ``direct`` counts entities, the other roles
    count triples: a mixed unit.
    """
    roles: Counter = Counter()
    reused = host_ents & pattern_ents
    if not reused:
        return roles
    roles["direct"] = len(reused)

    for s, o in g.subject_objects(RDFS.subClassOf):
        ss, os_ = str(s), str(o)
        if os_ in pattern_ents and ss not in pattern_ents:
            roles["subclass_of_pattern"] += 1
        if ss in pattern_ents and os_ not in pattern_ents:
            roles["superclass_of_pattern"] += 1
    for s, o in g.subject_objects(RDFS.subPropertyOf):
        ss, os_ = str(s), str(o)
        if os_ in pattern_ents and ss not in pattern_ents:
            roles["subproperty_of_pattern"] += 1
        if ss in pattern_ents and os_ not in pattern_ents:
            roles["superproperty_of_pattern"] += 1
    for _s, p, _o in g:
        if isinstance(p, URIRef) and str(p) in pattern_ents:
            roles["used_as_property"] += 1
    for pred in (OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass,
                 OWL.onProperty, OWL.hasValue):
        for o in g.objects(None, pred):
            if isinstance(o, URIRef) and str(o) in pattern_ents:
                roles["in_restriction"] += 1
    for pred in (OWL.equivalentClass, OWL.equivalentProperty, OWL.sameAs):
        for s, o in g.subject_objects(pred):
            if str(s) in pattern_ents or str(o) in pattern_ents:
                roles["equivalence"] += 1
    return roles


def entity_kinds(g: Graph) -> dict[str, set[str]]:
    """Split declared entities into classes / object props / datatype props."""
    out = {"C": set(), "OP": set(), "DP": set()}
    for t, key in ((OWL.Class, "C"), (RDFS.Class, "C"),
                   (OWL.ObjectProperty, "OP"), (OWL.DatatypeProperty, "DP")):
        for s, _, _ in g.triples((None, RDF.type, t)):
            if isinstance(s, URIRef):
                out[key].add(str(s))
    return out


# ----------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------

def select_rows(manifest: Path, population: str = "gated",
                datasets: list[str] | None = None,
                ontologies: list[str] | None = None) -> list[dict]:
    """Manifest rows to analyse.

    population="gated"  rows with an empty drop_reason (the paper's population)
    population="all"    every row whose file parsed (no G1_parse drop)
    """
    with Path(manifest).open(encoding="utf-8") as fh:
        allrows = list(csv.DictReader(fh))
    if population == "gated":
        rows = [r for r in allrows if not r["drop_reason"]]
    elif population == "all":
        rows = [r for r in allrows if not r["drop_reason"].startswith("G1_parse")]
    else:
        raise ValueError(f"unknown population {population!r}")
    if datasets:
        rows = [r for r in rows if r["dataset"] in set(datasets)]
    if ontologies:
        rows = [r for r in rows if r["ontology_id"] in set(ontologies)]
    return rows


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def manifest_main_file(corpus: Path, ds: str, oid: str, path: str) -> Path | None:
    """The main file a MANIFEST row names: its ``path`` when that is
    ``<dataset>/<ontology_id>/<file>``, relative to the corpus root (the
    release MANIFEST from v2.0.0 on), else None. v1.x manifests held the build
    machine's folder instead; for them the gate's folder rule applies
    (``odpqual.gate.main_ontology_file``: the file named after the folder,
    else the largest RDF file)."""
    p = str(path or "").replace("\\", "/")
    prefix = f"{ds}/{oid}/"
    name = p[len(prefix):] if p.startswith(prefix) else ""
    if not name or "/" in name:
        return None
    return Path(corpus) / ds / oid / name


def analyse_one(corpus: Path, ds: str, oid: str, drop_reason: str = "",
                strip_annots: bool = True, max_mb: float = 0.0,
                approved_labels: set[tuple[str, str, str]] | None = None,
                manifest_path: str = ""
                ) -> tuple[list[dict], dict, list[dict]]:
    """Pairs, per-ontology row and RQ2 units of one ontology. Raises Skip.

    The main file is the one the MANIFEST row names (``manifest_path``, see
    ``manifest_main_file``); a named file the corpus lacks is a skip
    (``missing_file``), never replaced by another file of the folder."""
    onto_dir = Path(corpus) / ds / oid
    where = f"{ds}/{oid}"                 # skip details name no local paths
    if len(str(onto_dir)) >= MAX_PATH:
        raise Skip("path_too_long", f"{where} ({len(str(onto_dir))} characters here)")
    if not onto_dir.is_dir():
        raise Skip("missing_dir", where)
    main = manifest_main_file(corpus, ds, oid, manifest_path)
    if main is None:
        main = main_ontology_file(onto_dir)
        if main is None:
            raise Skip("no_main_file", where)
    if len(str(main)) >= MAX_PATH:
        raise Skip("path_too_long", f"{where}/{main.name} ({len(str(main))} characters here)")
    if not main.is_file():
        raise Skip("missing_file", f"{where}/{main.name}")
    size = main.stat().st_size
    if max_mb > 0 and size > max_mb * 1024 * 1024:
        raise Skip("size_limit", f"{size} bytes > {max_mb} MB")
    raw, err = parse_graph(main)
    if raw is None:
        raise Skip("parse_error", err)

    # owl:imports must be read before stripping: strip_annotations drops every
    # triple whose subject is the owl:Ontology node.
    host_imports = imported_iris(raw)
    g = strip_annotations(raw)[0] if strip_annots else raw
    del raw
    host = set(collect_entities(g, wide=True))
    hk = entity_kinds(g)

    pairs: list[dict] = []
    p_union: set[str] = set()
    reused_sets: dict[str, set[str]] = {}
    pattern_iris: set[str] = set()       # every IRI of the reused patterns (RQ2 rule)
    pattern_axioms: set[str] = set()     # their top-level axioms (copied verbatim)
    n_pattern_errors = 0
    n_attached = 0
    for pf in pattern_files(onto_dir):
        n_attached += 1
        if len(str(pf)) >= MAX_PATH:
            n_pattern_errors += 1
            continue
        praw, _perr = parse_graph(pf)
        if praw is None:
            n_pattern_errors += 1
            continue
        piris = ontology_iris(praw)
        pg = strip_annotations(praw)[0] if strip_annots else praw
        del praw
        pents = set(collect_entities(pg, wide=True))
        if not pents:
            continue
        inter = host & pents
        # Human-confirmed label matches extend this pair only. Same call and
        # same guards as odpqual/gate.py, so the two agree by construction.
        n_label_extra = 0
        if approved_labels and (ds, oid, pf.stem) in approved_labels:
            from odpqual.gtmodes import gt_by_label
            extra = gt_by_label(g, host, pg) - inter
            if extra:
                n_label_extra = len(extra)
                pents = pents | extra
                inter = inter | extra
        cov = 100.0 * len(inter) / len(pents)
        pk = entity_kinds(pg)
        named = sorted(i for i in piris if not i.startswith(ANONYMOUS_ONTOLOGY_PREFIX))
        if inter:
            p_union |= pents
            reused_sets[pf.stem] = inter
            pattern_iris |= graph_iris(pg)
            pattern_axioms |= axiom_keys(pg)
        pairs.append({
            "dataset": ds, "ontology": oid, "pattern": pf.stem,
            "pattern_file": _rel(pf, Path(corpus)),
            "pattern_sha256": sha256_file(pf),
            "gate_passed": int(not drop_reason), "drop_reason": drop_reason,
            "n_pattern_entities": len(pents), "n_reused": len(inter),
            "n_label_confirmed": n_label_extra,
            "coverage_pct": round(cov, 2), "complete": int(cov >= 100.0),
            "imports_pattern": int(imports_pattern(host_imports, piris)),
            "pattern_has_iri": int(bool(named)),
            "pattern_ontology_iri": named[0] if named else "",
            "n_pattern_C": len(pk["C"]), "n_pattern_OP": len(pk["OP"]),
            "n_pattern_DP": len(pk["DP"]),
        })

    # RQ2, once per ontology against the union of its reused patterns, under
    # both partner rules (odpstats.forms).
    reused_entities = host & p_union
    variants = (entity_form_variants(g, reused_entities, p_union, pattern_iris,
                                     pattern_axioms) if reused_entities else {})
    occ = reuse_roles(g, host, p_union) if p_union else Counter()
    in_patterns = Counter(e for s in reused_sets.values() for e in s)
    units = []
    for stem in sorted(reused_sets):
        for e in sorted(reused_sets[stem]):
            v = variants.get(e, {})
            row = {"dataset": ds, "ontology": oid, "pattern": stem, "entity": e,
                   "n_reused_patterns": in_patterns[e]}
            for rule in PARTNER_RULES:
                fs = v.get(rule, set())
                row.update({unit_column(f, rule): int(f in fs) for f in FORMS + BREAKDOWN})
            row["copied_verbatim_only"] = int(bool(v.get("copied_verbatim_only")))
            units.append(row)

    n_own = len(host - p_union)
    onto_row = {
        "dataset": ds, "ontology": oid,
        "gate_passed": int(not drop_reason), "drop_reason": drop_reason,
        "main_file": _rel(main, Path(corpus)), "main_sha256": sha256_file(main),
        "n_entities": len(host), "n_reused_entities": len(reused_entities),
        "n_own_entities": n_own,
        "beyond_pattern_pct": round(100.0 * n_own / len(host), 2) if host else 0.0,
        "n_patterns_attached": n_attached, "n_patterns_reused": len(reused_sets),
        "n_pattern_errors": n_pattern_errors,
        "n_imports": len(host_imports),
        "imports_library_namespace": int(any(
            i.startswith(PATTERN_LIBRARY_NAMESPACES) for i in host_imports)),
        "n_C": len(hk["C"]), "n_OP": len(hk["OP"]), "n_DP": len(hk["DP"]),
        "added_C": len(hk["C"] - p_union),
        "added_OP": len(hk["OP"] - p_union),
        "added_DP": len(hk["DP"] - p_union),
        **{f"occ_{r}": occ.get(r, 0) for r in LEGACY_ROLES},
    }
    return pairs, onto_row, units


def analyse(manifest: Path, corpus: Path, population: str = "gated",
            datasets: list[str] | None = None, ontologies: list[str] | None = None,
            strip_annots: bool = True, max_mb: float = 0.0,
            approved_labels: set[tuple[str, str, str]] | None = None,
            progress=print) -> dict:
    """Parse every selected ontology once and return the row-level outputs.

    Each row's files are ``<corpus>/<dataset>/<ontology_id>/``: the main file
    the MANIFEST names (``path``; ``manifest_main_file``) and ``patterns/*``.
    A row that cannot be analysed goes to ``skipped`` with its reason:
    missing_dir, missing_file (the named main file is not in the corpus),
    no_main_file, path_too_long (260 characters or more), parse_error, or
    size_limit (only with ``max_mb``; the one expected reason).

    ``approved_labels`` holds (dataset, ontology, pattern) triples whose
    label-only matches a human adjudicated as genuine reuse; for those pairs the
    reused set is the union of IRI- and label-matched entities, exactly as in
    odpqual/gate.py. Omit it for the IRI track.
    """
    rows = select_rows(manifest, population, datasets, ontologies)
    out: dict = {"pairs": [], "per_onto": [], "units": [], "skipped": [],
                 "considered": dict(Counter(r["dataset"] for r in rows))}
    for i, r in enumerate(rows, 1):
        ds, oid = r["dataset"], r["ontology_id"]
        try:
            pairs, onto, units = analyse_one(corpus, ds, oid, r["drop_reason"],
                                             strip_annots, max_mb, approved_labels,
                                             manifest_path=r.get("path", ""))
        except Skip as exc:
            out["skipped"].append({"dataset": ds, "ontology": oid,
                                   "reason": exc.reason, "detail": exc.detail})
            if progress:
                progress(f"  [skip] {ds}/{oid}: {exc.reason} {exc.detail[:120]}")
            continue
        out["pairs"] += pairs
        out["per_onto"].append(onto)
        out["units"] += units
        if progress and (i % 50 == 0 or i == len(rows)):
            progress(f"  analysed {i}/{len(rows)}")
    return out


def unexpected_skips(skipped: list[dict]) -> list[dict]:
    return [s for s in skipped if s["reason"] not in EXPECTED_SKIPS]


# ----------------------------------------------------------------------
# CSV io
# ----------------------------------------------------------------------

# Columns that hold text even when they look numeric (ids, hashes, paths).
TEXT_COLUMNS = frozenset({
    "dataset", "ontology", "pattern", "entity", "drop_reason", "pattern_file",
    "pattern_sha256", "pattern_ontology_iri", "main_file", "main_sha256",
    "reason", "detail", "form", "unit", "largest_ontology", "path", "sha256",
    "role", "status", "error", "measured_as",
})


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """Write rows (an empty list still gets a header when ``columns`` is given)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = columns or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _coerce(v: str):
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def read_csv(path: Path) -> list[dict]:
    """Read a row-level CSV written by this module, restoring numbers."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k: (v if k in TEXT_COLUMNS else _coerce(v)) for k, v in r.items()}
                for r in csv.DictReader(fh)]


# ----------------------------------------------------------------------
# dataset tables
# ----------------------------------------------------------------------

def rq1(pairs, per_onto) -> list[dict]:
    out = []
    by_ds = defaultdict(list)
    for p in pairs:
        by_ds[p["dataset"]].append(p)
    onto_by_ds = defaultdict(list)
    for o in per_onto:
        onto_by_ds[o["dataset"]].append(o)

    for ds, ps in sorted(by_ds.items()):
        ontos = onto_by_ds[ds]
        reusing = {p["ontology"] for p in ps if p["n_reused"] > 0}
        complete = {p["ontology"] for p in ps if p["complete"]}
        gated = [p for p in ps if p.get("gate_passed")]
        row = {
            "dataset": ds,
            "onto_analysed": len(ontos),
            "onto_gate_passed": sum(1 for o in ontos if o.get("gate_passed")),
            "onto_reuse_gated": len({p["ontology"] for p in gated
                                     if p["n_reused"] > 0}),
            "onto_complete_gated": len({p["ontology"] for p in gated
                                        if p["complete"]}),
            "onto_reuse": len(reusing),
            "patterns_reuse": len({p["pattern"] for p in ps if p["n_reused"] > 0}),
            "onto_complete": len(complete),
            "patterns_complete": len({p["pattern"] for p in ps if p["complete"]}),
            "mean_patterns_per_onto": round(
                sum(o["n_patterns_reused"] for o in ontos) / max(len(ontos), 1), 2),
        }
        for t in THRESHOLDS:
            n = len({p["ontology"] for p in ps if p["coverage_pct"] >= t})
            row[f"ge_{t}pct"] = n
            row[f"ge_{t}pct_share"] = round(100.0 * n / max(len(ontos), 1), 2)
        out.append(row)
    return out


def rq1_top_patterns(pairs, k: int = 10) -> list[dict]:
    out = []
    by_ds = defaultdict(Counter)
    for p in pairs:
        if p["n_reused"] > 0:
            by_ds[p["dataset"]][p["pattern"]] += 1
    for ds, c in sorted(by_ds.items()):
        for rank, (pat, n) in enumerate(c.most_common(k), 1):
            out.append({"dataset": ds, "rank": rank, "pattern": pat,
                        "n_ontologies": n})
    return out


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def coverage_table(pairs: list[dict]) -> list[dict]:
    """Coverage of a pattern by an ontology. Unit: reused (ontology, pattern) pair.

    coverage_pct = 100 * n_reused / n_pattern_entities, the views'
    ``coverage_pct`` (``n_reused`` is the views' ``n_reused_entities``: the WIDE
    entities the pattern and the ontology share). Columns, per dataset:
    n_reused_pairs; mean_coverage_pct and median_coverage_pct over those pairs;
    n_complete_pairs (coverage 100, i.e. the pattern is contained in the host)
    and pct_complete_pairs; mean_n_reused_entities and median_n_reused_entities.
    """
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        if int(p["n_reused"]) > 0:
            by_ds[p["dataset"]].append(p)
    out = []
    for ds in sorted(by_ds):
        ps = by_ds[ds]
        cov = [float(p["coverage_pct"]) for p in ps]
        nre = [int(p["n_reused"]) for p in ps]
        n_complete = sum(1 for p in ps if int(p["complete"]))
        out.append({
            "dataset": ds, "unit": "reused pair",
            "n_reused_pairs": len(ps),
            "mean_coverage_pct": round(sum(cov) / len(cov), 2),
            "median_coverage_pct": round(_median(cov), 2),
            "n_complete_pairs": n_complete,
            "pct_complete_pairs": round(100.0 * n_complete / len(ps), 2),
            "mean_n_reused_entities": round(sum(nre) / len(nre), 2),
            "median_n_reused_entities": _median(nre),
        })
    return out


def beyond_pattern_table(per_onto: list[dict]) -> list[dict]:
    """How much of an ontology its reused patterns do not account for.
    Unit: ontology. A size measure, not a complexity measure.

    Per ontology (``per_ontology.csv``): n_entities = |H|, the host's WIDE
    entity set; n_reused_entities = |H ∩ P_o| with P_o the union of its reused
    patterns' entity sets (the union of its views' reused-entity sets);
    n_own_entities = |H − P_o| (the MANIFEST's n_own_entities);
    beyond_pattern_pct = 100 * n_own_entities / n_entities.

    Columns, per dataset:
    mean_beyond_pattern_pct     mean of the per-ontology shares (each ontology
                                counts once; this is what "x % of an ontology's
                                entities" means)
    median_beyond_pattern_pct   their median
    pooled_beyond_pattern_pct   100 * Σ n_own_entities / Σ n_entities (large
                                ontologies weigh more)
    mean_n_entities, mean_n_reused_entities, mean_n_own_entities
    v1.x decomposition by declared kind (the paper's "33.9 classes ... of which
    31.3"): mean_n_C / OP / DP = IRIs typed owl:Class or rdfs:Class,
    owl:ObjectProperty, owl:DatatypeProperty in the host; mean_added_* = those
    not in P_o; pooled_declared_added_pct = 100 * Σ added / Σ declared, the
    v1.x "Beyond pattern" column (91.60 % on v1.2.0 GitHub).
    """
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for o in per_onto:
        by_ds[o["dataset"]].append(o)
    kinds = ("n_C", "n_OP", "n_DP", "added_C", "added_OP", "added_DP")
    out = []
    for ds in sorted(by_ds):
        os_ = by_ds[ds]
        n = len(os_)
        shares = [float(o["beyond_pattern_pct"]) for o in os_]
        n_ent = sum(int(o["n_entities"]) for o in os_)
        n_own = sum(int(o["n_own_entities"]) for o in os_)
        declared = sum(int(o["n_C"]) + int(o["n_OP"]) + int(o["n_DP"]) for o in os_)
        added = sum(int(o["added_C"]) + int(o["added_OP"]) + int(o["added_DP"])
                    for o in os_)
        out.append({
            "dataset": ds, "unit": "ontology", "n_ontologies": n,
            "mean_beyond_pattern_pct": round(sum(shares) / n, 2),
            "median_beyond_pattern_pct": round(_median(shares), 2),
            "pooled_beyond_pattern_pct": round(100.0 * n_own / n_ent, 2) if n_ent else 0.0,
            "mean_n_entities": round(n_ent / n, 2),
            "mean_n_reused_entities": round(
                sum(int(o["n_reused_entities"]) for o in os_) / n, 2),
            "mean_n_own_entities": round(n_own / n, 2),
            **{f"mean_{k}": round(sum(int(o[k]) for o in os_) / n, 2) for k in kinds},
            "pooled_declared_added_pct": round(100.0 * added / declared, 2)
            if declared else 0.0,
        })
    return out
