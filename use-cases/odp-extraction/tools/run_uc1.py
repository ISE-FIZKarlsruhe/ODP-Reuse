#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_uc1.py -- the UC1 embedding baselines, sharded, resumable and deterministic.

For every ontology of the population this writes one JSON file holding the
host's entity universe and, for each embedder (OWL2Vec*-style and
RDF2Vec-style structural walks) and each clusterer, the labels of EVERY
configuration of the grid (K-Means k = 2..10, HDBSCAN min_cluster_size in
{2, 3, 5}) with its silhouette.  Nothing is scored here: ``score_uc1.py``
selects by silhouette (the unsupervised regime), takes the per-ontology best
(the oracle), draws the random nulls and computes every metric from these
files, so no number needs a re-embedding.

DETERMINISM
    * the runner re-executes itself with PYTHONHASHSEED=0 and one BLAS/OpenMP
      thread (``extractbench/runenv.py``) whatever the caller's environment;
    * the embedders get ``canonical.embedder_input``: entity-to-entity triples
      in the corpus variant's canonical order with every term replaced by an
      opaque token, so neither rdflib's hash-ordered store nor any IRI string
      reaches them, and the ``labels`` argument is always ``{}``.  One order
      per variant: sorted IRIs on the plain corpus; on the hashed twin, every
      IRI the twin leaves readable (annotation namespaces) is placed where its
      hash sorts, so no namespace reaches the embedders through the order;
    * seeds are the vendored ones (walks 42, Word2Vec 42 with one worker,
      K-Means random_state 42).

SHARDING AND RESUMING
    ``--workers N`` runs a local process pool; ``--shard i --n-shards N`` runs
    a fixed slice (ontologies ordered by decreasing entity count, dealt
    round-robin), e.g. on several machines.  An ontology whose output file
    exists is skipped, so an interrupted run is continued by re-running the
    same command; add ``--retry-errors`` to re-run those whose output records
    a failure.  Output files are written atomically.  Give ``--corpus-root``
    as a short link on Windows: it is made absolute but never resolved.

Usage
-----
    python tools/run_uc1.py --population benchmark/uc1/v2.0.0/gt_hosts.jsonl \
        --corpus-root C:/odp200/hashed --variant hashed \
        --out results/uc1-v200-hashed --workers 8
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
for _p in (_USECASE, _REPO / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extractbench import provenance as P  # noqa: E402
from extractbench.runenv import (interpreter_flags, pinned_env,  # noqa: E402
                                 reexec_if_unpinned)

SCHEMA = 1
CLUSTERERS = ("kmeans", "hdbscan")
TOKEN_ORDER = {"plain": "sorted IRIs",
               "hashed": "sorted IRIs, a readable (protected) IRI placed by "
                         "its twin hash"}
DEFAULT_MAX_ENTITIES = 5000      # embedding-stage limit; never binds on UC1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_embedders() -> dict:
    from extractbench import owl2vec, rdf2vec
    return {"owl2vec": owl2vec.embed, "rdf2vec": rdf2vec.embed}


def process_ontology(task: dict, corpus_root: Path, variant: str,
                     embedders: dict | None = None,
                     clusterers=CLUSTERERS,
                     max_entities: int = DEFAULT_MAX_ENTITIES) -> dict:
    """Embed and cluster one ontology; return its output record."""
    import logging

    import numpy as np

    logging.getLogger("rdflib").setLevel(logging.ERROR)
    from extractbench import canonical
    from extractbench.evaluate import CLUSTERERS as CANDIDATES
    from odpqual.entities import collect_entities, parse_graph, strip_annotations
    from odpqual.gate import main_ontology_file

    corpus_root = Path(corpus_root)
    embedders = default_embedders() if embedders is None else embedders
    ds, oid = task["dataset"], task["ontology_id"]
    rec = {"schema": SCHEMA, "dataset": ds, "ontology_id": oid,
           "variant": variant, "main_file": "", "main_sha256": "",
           "n_triples": 0, "n_triples_embedded": 0, "entities": [],
           "embedders": {}, "error": "", "timing": {}}
    t0 = time.time()
    onto_dir = corpus_root / ds / oid
    main_f = main_ontology_file(onto_dir) if onto_dir.is_dir() else None
    if main_f is None:
        rec["error"] = "no_ontology_file"
        return rec
    rec["main_file"] = main_f.relative_to(corpus_root).as_posix()
    rec["main_sha256"] = _sha256(main_f)
    # The gate's name for the file (analyse_ontology): odpqual resolves a
    # relative IRI against a base built from it, so the universe is the one
    # make_gt froze, on any machine and under any corpus root.
    g, err = parse_graph(main_f, name=f"{ds}/{oid}/{main_f.name}")
    if g is None:
        rec["error"] = f"parse_error: {err}"
        return rec
    g, _ = strip_annotations(g)
    rec["n_triples"] = len(g)
    # The corpus variant's canonical token order (canonical.py): sorted IRIs
    # on the plain corpus; on the twin, the order the IRIs would have if the
    # twin had hashed the namespaces it leaves readable.
    key = canonical.order_key(variant)
    entities = canonical.canonical_entities(collect_entities(g, wide=True), key)
    rec["entities"] = entities
    if not entities:
        rec["error"] = "no_entities"
        return rec
    if max_entities and len(entities) > max_entities:
        rec["error"] = f"too_many_entities: {len(entities)}>{max_entities}"
        return rec
    triples, tokens = canonical.embedder_input(g, entities, order_key=key)
    del g
    rec["n_triples_embedded"] = len(triples)
    rec["timing"]["load"] = round(time.time() - t0, 3)
    index = list(range(len(entities)))
    for name, embed in embedders.items():
        te = time.time()
        try:
            emb = embed(triples, tokens, {})
        except MemoryError:
            rec["embedders"][name] = {"error": "out_of_memory", "clusterers": {}}
            continue
        except Exception as exc:  # noqa: BLE001 -- recorded, never silent
            rec["embedders"][name] = {"error": f"{type(exc).__name__}: {exc}",
                                      "clusterers": {}}
            continue
        emb = np.nan_to_num(np.asarray(emb, dtype=np.float32))
        rec["timing"][f"embed_{name}"] = round(time.time() - te, 3)
        entry = {"error": "", "clusterers": {}}
        for cl in clusterers:
            tc = time.time()
            cands = []
            for config, clusters, sil in CANDIDATES[cl](emb, index):
                lab = [-1] * len(entities)
                for cid, members in clusters.items():
                    for m in members:
                        lab[m] = int(cid)
                cands.append({"config": config, "silhouette": float(sil),
                              "labels": lab})
            entry["clusterers"][cl] = cands
            rec["timing"][f"{name}_{cl}"] = round(time.time() - tc, 3)
        rec["embedders"][name] = entry
    rec["timing"]["total"] = round(time.time() - t0, 3)
    return rec


def output_path(out: Path, task: dict) -> Path:
    key = hashlib.sha1(task["ontology_id"].encode("utf-8")).hexdigest()[:16]
    return out / "onto" / task["dataset"] / f"{key}.json"


def _write_atomic(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _done(path: Path, retry_errors: bool = False) -> bool:
    """An output exists (and, with ``retry_errors``, records no failure)."""
    if not path.is_file():
        return False
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if retry_errors and (rec.get("error") or any(
            e.get("error") for e in rec.get("embedders", {}).values())):
        return False
    return True


def _peak_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        return -1.0


def work(task: dict, corpus_root: str, variant: str, out: str,
         max_entities: int) -> dict:
    rec = process_ontology(task, Path(corpus_root), variant,
                           max_entities=max_entities)
    rec["timing"]["peak_mb_process"] = _peak_mb()
    _write_atomic(output_path(Path(out), task), rec)
    return {"dataset": task["dataset"], "ontology_id": task["ontology_id"],
            "error": rec["error"],
            "embed_errors": {k: v["error"] for k, v in rec["embedders"].items()
                             if v.get("error")},
            "seconds": rec["timing"].get("total", 0.0),
            "n_entities": len(rec["entities"]),
            "peak_mb": rec["timing"]["peak_mb_process"]}


def load_population(path: Path, datasets: list[str]) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
    else:                                   # a MANIFEST.csv: the kept rows
        with path.open(encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if not r.get("drop_reason")]
    out = []
    for r in rows:
        if datasets and r["dataset"] not in datasets:
            continue
        n = r.get("n_entities", r.get("n_entities_wide", 0)) or 0
        out.append({"dataset": r["dataset"], "ontology_id": r["ontology_id"],
                    "n_entities": int(n)})
    return out


def _versions() -> dict:
    import gensim
    import numpy
    import rdflib
    import scipy
    import sklearn
    return {"python": platform.python_version(), "rdflib": rdflib.__version__,
            "gensim": gensim.__version__, "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__}


def main(argv=None) -> int:
    rc = reexec_if_unpinned()
    if rc is not None:
        return rc
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population", type=Path, required=True,
                    help="gt_hosts.jsonl from make_gt.py, or a MANIFEST.csv")
    ap.add_argument("--corpus-root", type=Path, required=True,
                    help="<root>/<dataset>/<ontology_id>/; a short path")
    ap.add_argument("--variant", choices=("plain", "hashed"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=["github", "noOBO"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", type=Path, default=None,
                    help="only these ontologies: a file of 'dataset/ontology_id' "
                         "lines")
    ap.add_argument("--max-entities", type=int, default=DEFAULT_MAX_ENTITIES)
    ap.add_argument("--retry-errors", action="store_true",
                    help="also re-run ontologies whose output records an "
                         "error (e.g. memory taken by another job)")
    args = ap.parse_args(argv)
    # Absolute and normalised, but links are NOT followed: on Windows the
    # corpus is reached through a short link (C:/tmp/...) because paths past
    # 260 characters are skipped, and resolving the link walks the long path.
    for a in ("population", "corpus_root", "out", "ids"):
        v = getattr(args, a)
        if isinstance(v, Path):
            setattr(args, a, Path(os.path.abspath(v)))
    if not 0 <= args.shard < args.n_shards:
        ap.error("--shard must be in [0, --n-shards)")

    tasks = load_population(args.population, args.datasets)
    tasks.sort(key=lambda t: (-t["n_entities"], t["dataset"], t["ontology_id"]))
    if args.ids:
        keep = {l.strip() for l in args.ids.read_text(encoding="utf-8").splitlines()
                if l.strip()}
        tasks = [t for t in tasks if f"{t['dataset']}/{t['ontology_id']}" in keep]
    tasks = [t for i, t in enumerate(tasks) if i % args.n_shards == args.shard]
    if args.limit:
        tasks = tasks[:args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks
            if not _done(output_path(args.out, t), args.retry_errors)]
    print(f"{len(tasks)} ontologies in this shard, {len(tasks) - len(todo)} "
          f"already done, {len(todo)} to run with {args.workers} worker(s)",
          flush=True)

    t0 = time.time()
    statuses: list[dict] = []
    common = (str(args.corpus_root), args.variant, str(args.out),
              args.max_entities)

    def report(st: dict) -> None:
        statuses.append(st)
        n = len(statuses)
        if n % 10 == 0 or n == len(todo) or st["error"] or st["embed_errors"]:
            el = time.time() - t0
            extra = f" [{st['error'] or st['embed_errors']}]" \
                if st["error"] or st["embed_errors"] else ""
            print(f"[{n}/{len(todo)}] {el:7.0f}s  {st['dataset']}/"
                  f"{st['ontology_id'][:50]} ({st['n_entities']} ents, "
                  f"{st['seconds']:.1f}s){extra}", flush=True)

    if args.workers <= 1:
        for t in todo:
            report(work(t, *common))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers,
                                 max_tasks_per_child=50) as pool:
            futs = [pool.submit(work, t, *common) for t in todo]
            for f in as_completed(futs):
                report(f.result())

    # Archived with the raw outputs (review C-4): inputs by name and SHA-256,
    # the code by commit, dirty flag and digest -- never a local path.
    code = P.code_state(_REPO, "run_uc1.py")
    meta = {
        "tool": "run_uc1.py", "schema": SCHEMA, "variant": args.variant,
        "token_order": TOKEN_ORDER[args.variant],
        "corpus_root": args.corpus_root.name,
        "population": P.file_ref(args.population),
        "population_sha256": _sha256(args.population),
        "ids": P.file_ref(args.ids) if args.ids else None,
        "datasets": args.datasets, "shard": args.shard,
        "n_shards": args.n_shards, "workers": args.workers,
        "code": code, "git_commit": code["commit"], "versions": _versions(),
        "env": pinned_env(), **interpreter_flags(),
        "argv": P.sanitize_argv(["run_uc1.py", *sys.argv[1:]], _REPO),
        "n_tasks": len(tasks), "n_already_done": len(tasks) - len(todo),
        "n_processed": len(statuses),
        "n_errors": sum(1 for s in statuses if s["error"]),
        "n_embed_errors": sum(1 for s in statuses if s["embed_errors"]),
        "errors": [s for s in statuses if s["error"] or s["embed_errors"]],
        "wall_seconds": round(time.time() - t0, 1),
        "sum_ontology_seconds": round(sum(s["seconds"] for s in statuses), 1),
        "max_peak_mb_per_process": max((s["peak_mb"] for s in statuses),
                                       default=-1.0),
    }
    name = ("run_meta.json" if args.n_shards == 1
            else f"run_meta_shard{args.shard}of{args.n_shards}.json")
    (args.out / name).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] {meta['n_processed']} processed in {meta['wall_seconds']}s "
          f"({meta['n_errors']} errors) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
