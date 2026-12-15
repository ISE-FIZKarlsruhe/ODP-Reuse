#!/usr/bin/env python3
"""
evidence_imports.py -- owl:imports and full-library matches, recorded as evidence.

Review item M5. The quality gate decides which ontology reuses which pattern;
this script measures two further signals and writes them beside the release,
keyed like its tables. Neither changes a verdict: an owl:imports statement is
not an entity the ontology shares with the pattern (G5 counts shared entity
IRIs), and a pattern the ontology was not found for is not its ground truth.

  imports       the IRIs an ontology declares with owl:imports, read from the
                graph as parsed (strip_annotations drops the owl:Ontology
                header and its imports), matched with the catalogue below after
                norm_iri (scheme, "www.", host case and a trailing "#" or "/"
                ignored; the path keeps its case).
  full library  every LIBRARY pattern the ontology shares an entity with in the
                pattern's OWN namespace: its ontology IRI followed by "#" or "/"
                (countingas.owl#CountingAs, not the situation.owl# entities
                countingas mostly consists of); only if it has none there,
                patternstats' own_ns (the modal namespace of the classes and
                properties it declares, never a vocabulary root such as
                OWL-Time), unless that is another pattern's IRI. Attached-only
                patterns get no fallback and make no full-library pair.
                Threshold: one such entity, as G5 needs one shared entity. The
                gate's own test (any shared entity) would pair an ontology with
                every pattern that mentions a DUL class.

The catalogue: one entry per library file chosen for an IRI by the harvester's
rule (MultiSource/pattern_files.py: the file DECLARES the IRI), plus the
attached pattern files of the analysed rows that declare an IRI no library file
declares (Paper & Repo patterns, IOLite, d0, ...). A file with no web IRI (every
DOS-DP file declares urn:unnamed:ontology#ont1) is no entry. Entity sets are the
gate's: WIDE, after strip_annotations, built-ins (xsd:, rdf:, rdfs:, owl:) excluded.

Outputs in --out: imports.csv, fulllib_pairs.csv, pairs_evidence.csv (keyed like
views/<dataset>-reuse/pairs.csv: one row per released pair; the entity counts are
blank where the ontology is larger than --max-mb and only its header is read),
ontology_flags.csv, catalogue.csv and summary.json, whose "replication" block
compares n_entities_wide, n_gt_patterns and the released pairs' n_reused_entities
with what this script recomputes, and lists released pairs whose pattern file the
corpus lacks, and whose "environment" records the Python, rdflib, pyparsing,
libexpat and html5rdf it ran with (verify_reproduction.build_environment, the
record rebuild_release.py writes for the tables).

    python pipeline/evidence_imports.py --corpus <root>/corpus --manifest release-iri/MANIFEST.csv \\
        --views release-iri/views --library ODPA=<patterns-repository> --library MANCHESTER=<dir> \\
        --library ISODP=<dir> --label-iris <discovery results.csv> [...] --out release-iri/evidence
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "MultiSource"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_provenance import builder_id, sanitize_label  # noqa: E402  (the GitHub builder's naming)
from odpqual.entities import (CORPUS_BASE, collect_entities,  # noqa: E402
                              declared_ontology_iris, parse_graph, relative_location,
                              strip_annotations)
from odpqual.gate import (is_web_iri, main_ontology_file, norm_iri,  # noqa: E402
                          pattern_files, sha256)
from pattern_files import (build_library_index, derive_label,  # noqa: E402
                           read_declared_iris, select_pattern_file)
from patternstats.extract import _own_namespace  # noqa: E402  (the cache's own_ns rule)
from patternstats.vocab import namespace_of  # noqa: E402
from verify_reproduction import build_environment  # noqa: E402  (rebuild_release.py's record)

logging.getLogger("rdflib").setLevel(logging.ERROR)   # ill-typed literals: a traceback each, no entity
RX_IMPORT = re.compile(r'owl:imports\s+(?:rdf:resource\s*=\s*"([^"]+)"|<([^>]+)>)'
                       r'|<Import>\s*([^<\s]+)\s*</Import>', re.I)
RX_DUL_FAMILY = re.compile(r"ontologydesignpatterns\.org/ont/(dul/)?(dul|iolite|d0)\.owl$")
COLUMNS = {
    "imports": ["dataset", "ontology_id", "verdict", "imported_iri", "match", "pattern_identity",
                "pattern_iri", "pattern_library", "pattern_category", "is_attached",
                "is_released_pair", "n_overlap_wide", "n_overlap_own_ns", "ontology_is_pattern_copy"],
    "fulllib_pairs": ["dataset", "ontology_id", "verdict", "pattern_identity", "library", "pattern_iri",
                      "pattern_category", "n_pattern_entities", "n_overlap_wide", "n_overlap_own_ns",
                      "complete", "imported", "kind"],
    "pairs_evidence": ["dataset", "ontology_id", "pattern", "file_ontology_iri", "label_iri",
                       "label_matches_file", "imported", "n_reused_entities", "n_reused_own_ns", "evidence"],
    "ontology_flags": ["dataset", "ontology_id", "verdict", "status", "n_entities_wide",
                       "manifest_n_entities_wide", "n_gt_patterns", "manifest_n_gt_patterns", "n_imports",
                       "imports_pattern", "imports_attached_pattern", "declares_pattern_iri",
                       "byte_identical_to_library", "identical_wide_set_to_library",
                       "n_lib_patterns_strict", "n_fulllib_pairs"],
    "catalogue": ["pattern_identity", "library", "pattern_iri", "iris", "category", "file",
                  "n_entities", "n_own_entities"],
}


def read_rdf(path) -> dict:
    """What the gate reads from a file: declared IRIs (with version IRIs) and
    owl:imports before stripping, the WIDE entity set after it; and patternstats'
    own_ns (modal namespace of the declared classes and properties, unless a
    catalogued vocabulary root, else the ontology IRI + "#"), the fallback below."""
    from rdflib import OWL, RDF, RDFS, URIRef
    g, _err = parse_graph(Path(path))
    if g is None:
        return {"status": "parse_error", "declared": [], "versions": [], "imports": [], "entities": set(),
                "fallback_ns": ""}
    typed = {str(s) for t in (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
             for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    onto = sorted(str(s) for s in g.subjects(RDF.type, OWL.Ontology) if isinstance(s, URIRef))
    return {"status": "ok", "declared": declared_ontology_iris(g),
            "versions": declared_ontology_iris(g, with_versions=True),
            "imports": sorted({str(o) for o in g.objects(None, OWL.imports) if isinstance(o, URIRef)}),
            "entities": set(collect_entities(strip_annotations(g)[0], wide=True)),
            "fallback_ns": _own_namespace(typed, onto)[0]}


def read_ontology(task: tuple) -> dict:
    dataset, oid, d, max_mb = task
    d = Path(d)
    main = main_ontology_file(d) if d.is_dir() else None
    out = {"dataset": dataset, "ontology_id": oid, "status": "no_ontology_file", "sha": "",
           "declared": [], "imports": [], "entities": set(),
           "attached": [(pf.stem, pf.name, sha256(pf), str(pf)) for pf in pattern_files(d)] if d.is_dir() else []}
    if main is None:
        return out
    out["sha"] = sha256(main)
    if max_mb and main.stat().st_size > max_mb * 1048576:     # imports from the header only
        with main.open("rb") as fh:
            text = fh.read(8 << 20).decode("utf-8", "ignore")
        out.update(status="header_scan", imports=sorted({next(x for x in m if x) for m in RX_IMPORT.findall(text)}))
        return out
    # an IRI written relative to the file resolves against the fixed base of its place in the
    # corpus (odpqual.entities.CORPUS_BASE + <dataset>/<id>/<file>): name it by that place
    info = read_rdf(main)
    info["imports"] = sorted({corpus_place(relative_location(i, main, f"{dataset}/{oid}/{main.name}"))
                              for i in info["imports"]})
    out.update(info)
    return out


def corpus_place(iri: str) -> str:
    """``<dataset>/<id>/<path>`` for an IRI resolved against the corpus's fixed base, else the IRI."""
    return iri[len(CORPUS_BASE):] if iri.startswith(CORPUS_BASE) else iri


def own_entities(entities, own_iris, other_iris, fallback_ns: str = "") -> set:
    """The entities in a pattern's own namespace (all IRIs normalised); see the module doc."""
    prefixes = tuple(i + s for i in own_iris for s in ("#", "/"))
    own = {e for e in entities if norm_iri(e).startswith(prefixes)} if prefixes else set()
    if own or not fallback_ns or norm_iri(fallback_ns) in other_iris:
        return own
    return {e for e in entities if norm_iri(namespace_of(e)) == norm_iri(fallback_ns)}


def library(identity: str) -> bool:
    """A catalogued library pattern: not an attached-only identity, not a file without one."""
    return bool(identity) and not identity.startswith("ATTACHED|")


def category(library: str, iri: str) -> str:
    n = norm_iri(iri).lower()
    if RX_DUL_FAMILY.search(n):
        return "DUL-family"
    if "cpannotationschema" in n:
        return "annotation-schema"
    if library == "ATTACHED":
        return "attached-only"
    if "ontologydesignpatterns.org/cp/owl/" in n:
        return "content"
    return "example" if "ontologydesignpatterns.org/cp/examples/" in n else "other"


def catalogue(libraries: dict, attached: dict) -> tuple[dict, dict, set]:
    """({identity: record}, {norm IRI: identity}, sha256 of every declaring library file)."""
    roots = {name: Path(root) for name, root in libraries.items()}
    index = build_library_index(roots.values())
    reps = defaultdict(set)
    for n in sorted(index):
        reps[select_pattern_file(index, n, derive_label(n))].add(n)
    idents, by_norm = {}, {}
    for rep, norms in sorted(reps.items(), key=lambda kv: kv[0].as_posix()):
        lib = next(name for name, root in roots.items() if root in rep.parents)
        raw = [i for i in read_declared_iris(rep)[0] if norm_iri(i) in norms]
        key = f"{lib}|{min(norms, key=lambda n: (len(n), n))}"
        info = read_rdf(rep)
        idents[key] = {"library": lib, "norms": set(norms), "raw": set(raw), "entities": info["entities"],
                       "fallback": info["fallback_ns"], "iri": min(raw, key=lambda i: (len(i), i)) if raw else "",
                       "file": f"{lib}/{rep.relative_to(roots[lib]).as_posix()}"}
        by_norm.update({n: key for n in norms})
    for sha, info in sorted(attached.items(), key=lambda kv: kv[1]["path"]):
        webs = [i for i in info["versions"] if is_web_iri(i)]
        hit = next((by_norm[norm_iri(i)] for i in webs if norm_iri(i) in by_norm), "")
        if not hit and webs:                       # a pattern no library file declares
            hit = "ATTACHED|" + min((norm_iri(i) for i in webs), key=lambda n: (len(n), n))
            rec = idents.setdefault(hit, {"library": "ATTACHED", "norms": set(), "raw": set(), "entities": set(),
                                          "fallback": "", "iri": min(webs, key=lambda i: (len(i), i)),
                                          "file": info["path"]})
            rec["norms"] |= {norm_iri(i) for i in webs}
            rec["raw"] |= set(webs)
            rec["entities"] |= info["entities"]    # union over the copies found
            by_norm.update({norm_iri(i): hit for i in webs if norm_iri(i) not in by_norm})
        info["identity"] = hit
    all_norms = set(by_norm)
    for rec in idents.values():
        rec["own"] = own_entities(rec["entities"], rec["norms"], all_norms - rec["norms"], rec["fallback"])
        rec["category"] = category(rec["library"], rec["iri"])
    shas = {sha256(p) for ps in index.values() for p in ps}
    return idents, by_norm, shas


def read_label_iris(paths) -> dict:
    """The searched IRIs, under (ontology id, attached stem) and under the stem
    alone. The stem is the builder's sanitize_label of the pattern label, the id
    the folder it wrote the hit to (builder_id); several IRIs can share a label."""
    out = defaultdict(set)
    for p in paths:
        with Path(p).open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                iri = (r.get("pattern_iri") or "").strip()
                if iri:
                    stem = sanitize_label(r.get("pattern_label") or derive_label(iri))
                    out[stem].add(iri)
                    out[(builder_id(r.get("match_label") or "", r.get("url") or ""), stem)].add(iri)
    return out


def searched_iris(labels: dict, dataset: str, oid: str, stem: str) -> set:
    """The IRIs a GitHub row was found for under ``stem`` (every IRI searched under
    the label if no label source names the row); none for Paper & Repo and DOS-DP,
    whose patterns were attached by hand."""
    if dataset != "github":
        return set()
    return labels.get((oid, stem)) or labels.get(stem, set())


def run_map(fn, tasks, workers):
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks, chunksize=4))


def evaluate(a) -> dict:
    t0 = time.time()
    with a.manifest.open(encoding="utf-8", newline="") as fh:
        man = {(r["dataset"], r["ontology_id"]): r for r in csv.DictReader(fh)}
    verdict = {k: r["drop_reason"].split(":", 1)[0] or "KEPT" for k, r in man.items()}
    keep = None if a.verdicts == "all" else set(a.verdicts.split(","))
    tasks = [(ds, oid, str(a.corpus / ds / oid), a.max_mb) for (ds, oid) in sorted(man)
             if keep is None or verdict[(ds, oid)] in keep]
    results = run_map(read_ontology, tasks, a.workers)
    paths = {}                                    # every row's attached files, as the gate's catalogue reads them
    for ds, oid in sorted(man):
        d = a.corpus / ds / oid
        for pf in pattern_files(d) if d.is_dir() else ():
            paths.setdefault(sha256(pf), str(pf))
    infos = run_map(read_rdf, list(paths.values()), a.workers)
    attached = {sha: {**info, "path": "corpus/" + Path(p).relative_to(a.corpus).as_posix()}
                for (sha, p), info in zip(paths.items(), infos)}
    idents, by_norm, lib_shas = catalogue(dict(s.split("=", 1) for s in a.library), attached)
    all_norms = set(by_norm)
    own_index, by_set = defaultdict(list), {frozenset(r["entities"]): k for k, r in idents.items() if r["entities"]}
    for k, rec in idents.items():
        for e in rec["own"] if library(k) else ():     # full-library matches: library patterns only
            own_index[e].append(k)
    labels = read_label_iris(a.label_iris)
    released = defaultdict(dict)                  # (dataset, id) -> {file name: released pair row}
    for ds in sorted({ds for ds, _ in man}):
        p = a.views / f"{ds}-reuse" / "pairs.csv"
        if p.is_file():
            for r in csv.DictReader(p.open(encoding="utf-8", newline="")):
                released[(ds, r["ontology_id"])][Path(r["pattern_file"]).name] = r
    tables = {name: [] for name in COLUMNS}
    tables["catalogue"] = [{"pattern_identity": k, "library": r["library"], "pattern_iri": r["iri"],
                            "iris": ";".join(sorted(r["norms"])), "category": r["category"], "file": r["file"],
                            "n_entities": len(r["entities"]), "n_own_entities": len(r["own"])}
                           for k, r in sorted(idents.items())]
    rep = {"n_entities_wide_mismatch": [], "n_gt_patterns_mismatch": [], "pair_n_reused_mismatch": [],
           "label_matches_file_false": [], "pairs_without_pattern_file": [], "compared": 0, "pairs_compared": 0}
    for res in results:
        key, ents = (res["dataset"], res["ontology_id"]), res["entities"]
        base = {"dataset": key[0], "ontology_id": key[1], "verdict": verdict[key]}
        ok = res["status"] == "ok"
        att = [(stem, name, attached.get(sha)) for stem, name, sha, _p in res["attached"]]
        att = [(s, n, i) for s, n, i in att if i is not None]
        att_ids = {i["identity"] for _s, _n, i in att} - {""}
        att_norms = {norm_iri(x) for _s, _n, i in att for x in i["versions"] if is_web_iri(x)}
        label_norms = {norm_iri(x) for s, _n, _i in att for x in searched_iris(labels, *key, s)}
        pair_ids = {i["identity"] for _s, n, i in att if n in released.get(key, {})} - {""}
        imported = {norm_iri(i) for i in res["imports"]}
        declares = any(is_web_iri(i) and (norm_iri(i) in all_norms or norm_iri(i) in att_norms)
                       for i in res["declared"])
        copy = declares or res["sha"] in lib_shas or (ok and frozenset(ents) in by_set)
        for i in res["imports"]:
            k = by_norm.get(norm_iri(i), "")
            rec = idents.get(k, {})
            tables["imports"].append({**base, "imported_iri": i, "pattern_identity": k,
                                      "match": ("exact" if i in rec["raw"] else "normalised") if k else "",
                                      "pattern_iri": rec.get("iri", ""), "pattern_library": rec.get("library", ""),
                                      "pattern_category": rec.get("category", ""),
                                      "is_attached": int(k in att_ids or norm_iri(i) in att_norms) if k else "",
                                      "is_released_pair": int(k in pair_ids) if k else "",
                                      "n_overlap_wide": len(ents & rec["entities"]) if k and ok else "",
                                      "n_overlap_own_ns": len(ents & rec["own"]) if k and ok else "",
                                      "ontology_is_pattern_copy": int(copy)})
        strict = sorted({k for e in ents for k in own_index.get(e, ())})
        extras = [k for k in strict if k not in att_ids]
        for k in extras:
            rec = idents[k]
            tables["fulllib_pairs"].append({**base, "pattern_identity": k, "library": rec["library"],
                                            "pattern_iri": rec["iri"], "pattern_category": rec["category"],
                                            "n_pattern_entities": len(rec["entities"]),
                                            "n_overlap_wide": len(ents & rec["entities"]),
                                            "n_overlap_own_ns": len(ents & rec["own"]),
                                            "complete": int(rec["entities"] <= ents),
                                            "imported": int(bool(rec["norms"] & imported)),
                                            "kind": "repair" if rec["norms"] & label_norms else "new"})
        by_stem = {s: i["entities"] for s, _n, i in sorted(att, key=lambda x: x[1]) if i["entities"]}
        n_gt = sum(1 for e in by_stem.values() if ents & e)
        m = man[key]
        if ok:
            rep["compared"] += 1
            if str(len(ents)) != m["n_entities_wide"]:
                rep["n_entities_wide_mismatch"].append("/".join(key))
            # a G2 row leaves the gate before its overlaps are counted
            if not m.get("self_match_reason") and str(n_gt) != m["n_gt_patterns"]:
                rep["n_gt_patterns_mismatch"].append("/".join(key))
        tables["ontology_flags"].append({
            **base, "status": res["status"], "n_entities_wide": len(ents) if ok else "",
            "manifest_n_entities_wide": m["n_entities_wide"], "n_gt_patterns": n_gt if ok else "",
            "manifest_n_gt_patterns": m["n_gt_patterns"], "n_imports": len(res["imports"]),
            "imports_pattern": int(bool(imported & all_norms)),
            "imports_attached_pattern": int(bool(imported & att_norms)),
            "declares_pattern_iri": int(declares), "byte_identical_to_library": int(res["sha"] in lib_shas),
            "identical_wide_set_to_library": int(ok and frozenset(ents) in by_set),
            "n_lib_patterns_strict": len(strict) if ok else "", "n_fulllib_pairs": len(extras) if ok else ""})
        for name, pr in sorted(released.get(key, {}).items()):
            pair = f"{key[0]}/{key[1]}/{pr['pattern']}"
            info = next((i for _s, n, i in att if n == name), None)
            if info is None:
                rep["pairs_without_pattern_file"].append(pair)
                continue
            norms = {norm_iri(x) for x in info["versions"] if is_web_iri(x)}
            lab = searched_iris(labels, *key, pr["pattern"])
            match = int(bool(norms & {norm_iri(x) for x in lab})) if lab else ""
            imp = bool((norms | {norm_iri(x) for x in lab}) & imported)
            n_reused = n_own = ""                     # a header-scanned ontology has no entity set
            if ok:
                n_reused = len(ents & info["entities"])
                n_own = len(ents & own_entities(info["entities"], norms, all_norms - norms,
                                                info["fallback_ns"] if library(info["identity"]) else ""))
                rep["pairs_compared"] += 1
                if str(n_reused) != pr["n_reused_entities"]:
                    rep["pair_n_reused_mismatch"].append(pair)
            if match == 0:
                rep["label_matches_file_false"].append(pair)
            tables["pairs_evidence"].append({
                "dataset": key[0], "ontology_id": key[1], "pattern": pr["pattern"],
                "file_ontology_iri": next((x for x in info["declared"] if is_web_iri(x)), ""),
                "label_iri": ";".join(sorted(lab)), "label_matches_file": match, "imported": int(imp),
                "n_reused_entities": n_reused, "n_reused_own_ns": n_own,
                "evidence": "iri+imports" if imp else "iri"})
    counts = Counter(f"{r['dataset']}|{r['verdict']}" for r in tables["ontology_flags"])
    # rdflib, pyparsing and the libexpat beneath rdflib decide what a file parses
    # to: the versions, recorded as rebuild_release.py records the tables' (the
    # release README states them from this record, write_release_readme.parser_note)
    summary = {"rows": dict(sorted(counts.items())), "replication": rep,
               "catalogue": {"identities": len(idents), "iris": len(by_norm),
                             "by_library": dict(sorted(Counter(r["library"] for r in idents.values()).items()))},
               "seconds": round(time.time() - t0, 1), "environment": build_environment()}
    return {"tables": tables, "summary": summary}


def read_summary(out) -> dict:
    return json.loads((Path(out) / "summary.json").read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="root with <dataset>/<ontology_id>/ folders")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--library", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--views", type=Path, required=True, help="folder with <dataset>-reuse/pairs.csv")
    ap.add_argument("--label-iris", type=Path, nargs="*", default=[],
                    help="CSVs with pattern_iri (and pattern_label): the searched IRIs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verdicts", default="KEPT,G5_has_gt", help='comma-separated, or "all"')
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-mb", type=float, default=50.0, help="larger files: imports from the header only")
    a = ap.parse_args(argv)
    res = evaluate(a)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in res["tables"].items():
        with (a.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS[name], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    (a.out / "summary.json").write_text(json.dumps(res["summary"], indent=1) + "\n", encoding="utf-8",
                                        newline="\n")
    s = res["summary"]
    print(json.dumps({"rows": s["rows"], "catalogue": s["catalogue"], "seconds": s["seconds"],
                      **{k: (len(v) if isinstance(v, list) else v) for k, v in s["replication"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
