"""
recobench.run
=============

Driver for the ODP recommendation benchmark (use case 2).

Release mode (default; uc2.md section 8)
----------------------------------------
Everything the benchmark scores comes from a published release:

* population: the gated ontologies of ``--dataset`` in ``MANIFEST.csv``;
* ground truth: ``views/<dataset>-reuse/pairs.csv`` (pairs with
  ``n_reused_entities > 0``); the catalogue is every released stem;
* ontology files: ``--corpus`` (the release's corpus); file names, which carry
  owner and repository names, are never features.

Pattern documents (Doc2Vec, embedding retrieval) come from the file that
declares the searched pattern IRI as its ontology IRI, in the pattern libraries
(``--library name=path``), chosen by the release builder's rule
(``MultiSource/pattern_files.py``) when it is present; stems with no library
file use the attached files whose ontology IRI matches the stem. The ODPA
submission page's text is added where one exists.

Cross-validation: groups (``--groups``: repository for GitHub, project family
for Paper & Repository) merged by near-duplicates (entity-set or token-bag
Jaccard >= ``--near-dup-threshold``), grouped 5-fold CV repeated 5 times, the
fold file written once (``folds_<release>.csv``) and read by every later run.

What each recommender sees, per masking mode (``--masks``):

  backend      test ontology        training ontologies      reuse matrix  pattern docs
  random       nothing              nothing                  no            no
  popularity   nothing              their reuse pairs        yes           no
  cf_jaccard   token bag            token bags + pairs       yes           no
  embed_knn    text                 texts + pairs            yes           no
  doc2vec      text                 texts (unlabelled)       no            yes
  embed_item   text                 nothing                  no            yes

  query (headline): the test ontology's tokens/text are masked -- every term
        whose IRI is pattern vocabulary is removed together with its label and
        comment words; training ontologies are unmasked. Pattern vocabulary is
        decided by the patterns' own IRIs, never the host's: the entity IRIs of
        every library file and of every pattern file attached to the
        population, and the namespaces (<iri>#, <iri>/) of the ontology IRIs
        those files declare and of the gate's pattern catalogue. No library
        domain is masked wholesale, and a host's own namespace never is: a term
        there is masked only when it is itself a pattern entity.
  none: nothing is masked (sensitivity check).
  both: test and training ontologies are masked (stricter check).

Views (``--views``): ``all`` (every released stem), ``content`` (content ODPs
only: the pattern map's ``content_odp`` column, from the library's own
categories), ``nodul`` (the DUL stem removed). A view keeps the ontologies with
at least one stem left, on both sides of the split, and the same folds.

Outputs under ``<out>/<dataset>/``:
  run.json, pattern_map.csv, groups.csv, near_duplicates.csv,
  folds_<release>.csv (unless --folds names another file),
  <view>/<mask>/<backend>.json   {summary, per_ontology}: per-ontology metrics
                                 are means over the repeats.

The run re-launches itself with PYTHONHASHSEED=0 when the caller's seed differs.

The frozen protocol: before any work, a release-mode run checks that
``PROTOCOL.md`` still has the sha256 frozen in ``PROTOCOL.sha256`` (of its text
with LF line ends) and stops otherwise; ``run.json`` records it (``protocol``).

The release label (``<release>`` above, ``release_version`` in every output) is
``--release-version`` when given (a version tag such as ``v2.0.0``, or
``v2.0.0-candidate`` for a preview), else ``release_tag`` of the release's
``archive.json``. ``archive.json`` changes only once the release's DOI exists,
so the run before it passes the label; ``run.json`` records the label, its
source (``release_version_source``) and ``archive_json_release_tag``.

Usage (PowerShell; one dataset per call):
  python -m recobench.run --release ..\\..\\release-iri --corpus C:\\tmp\\v140\\corpus `
      --dataset github --groups repo_map.csv --library odpa=C:\\tmp\\odpa `
      --search-set ..\\..\\MultiSource\\report\\github.csv --out C:\\tmp\\uc2_dev\\run

Legacy mode (``--legacy-loader``): the pre-v2 driver over harvest folders
(single split or leave-one-out); kept only to reproduce old numbers.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from .core import (
    load_approved_labels,
    DEFAULT_DATASETS, load_dataset, catalog_from, split_train_test,
    evaluate_recommender, evaluate_loo, write_result, write_comparison, Split,
    Ontology,
)
from .baselines import (
    RandomRecommender, PopularityRecommender, OntologyKNNRecommender,
)
from .content import (
    EmbeddingItemRecommender, EmbeddingOntologyKNN, Doc2VecRecommender,
    get_embedder,
)

log = logging.getLogger("recobench.run")
_USECASE = Path(__file__).resolve().parent.parent
_REPO = _USECASE.parent.parent
# The analysis protocol, frozen before the v2.0.0 run, and its frozen sha256
# (sha256sum format, of the LF text). Release mode refuses to run when they differ.
PROTOCOL = _USECASE / "PROTOCOL.md"
PROTOCOL_FROZEN = _USECASE / "PROTOCOL.sha256"

BACKENDS = ("random", "popularity", "cf_jaccard", "doc2vec", "embed_item", "embed_knn")
INFORMATION = {"random": "none", "popularity": "reuse_matrix",
               "cf_jaccard": "reuse_matrix", "embed_knn": "reuse_matrix",
               "doc2vec": "documentation", "embed_item": "documentation"}
SEES = {
    "random": "catalogue only",
    "popularity": "training reuse pairs",
    "cf_jaccard": "test token bag; training token bags and reuse pairs",
    "embed_knn": "test text; training texts and reuse pairs",
    "doc2vec": "test text; training texts (unlabelled); pattern documents",
    "embed_item": "test text; pattern documents",
}
_PARALLEL = {"cf_jaccard", "doc2vec", "embed_knn"}
VIEWS = ("all", "content", "nodul")
DUL_STEM = "dul"


# ----------------------------------------------------------------------
# views
# ----------------------------------------------------------------------

def view_catalog(view: str, catalog: list[str], content: dict[str, bool]) -> list[str]:
    """The stems a view recommends and scores."""
    if view == "all":
        return list(catalog)
    if view == "content":
        return [s for s in catalog if content.get(s, True)]
    if view == "nodul":
        return [s for s in catalog if s != DUL_STEM]
    raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")


def restrict_view(onts: list[Ontology], keep: set[str]) -> list[Ontology]:
    """Copies of the ontologies with truth restricted to ``keep``; ontologies
    left without truth are dropped (they are neither trained on nor tested)."""
    out = []
    for o in onts:
        gt = set(o.gt_stems) & set(keep)
        if gt:
            out.append(replace(o, gt_stems=gt))
    return out


# ----------------------------------------------------------------------
# backends (module level, so worker processes can rebuild them)
# ----------------------------------------------------------------------

def make_backend(name: str, rep: int, opts: dict):
    if name == "random":
        return RandomRecommender(seed=rep)
    if name == "popularity":
        return PopularityRecommender()
    if name == "cf_jaccard":
        return OntologyKNNRecommender(k=opts["knn_k"])
    if name == "doc2vec":
        return Doc2VecRecommender(epochs=opts["doc2vec_epochs"], seed=1 + rep,
                                  pattern_docs=opts["pattern_docs"], fallback_seed=rep)
    if name == "embed_item":
        return EmbeddingItemRecommender(
            opts["embspec"], pattern_docs=opts["pattern_docs"], label="embed_item",
            embedder=get_embedder(opts["embspec"], opts.get("emb_cache")),
            fallback_seed=rep)
    if name == "embed_knn":
        return EmbeddingOntologyKNN(
            opts["embspec"], k=opts["knn_k"],
            embedder=get_embedder(opts["embspec"], opts.get("emb_cache")))
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")


# ----------------------------------------------------------------------
# provenance helpers
# ----------------------------------------------------------------------

def _versions() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("numpy", "rdflib", "gensim", "scipy", "sentence-transformers", "torch"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(_REPO), *a], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    try:
        sha = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain", "--", str(_USECASE)))
        return {"sha": sha or "unknown", "use_case_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"sha": "unknown", "use_case_dirty": None}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protocol_sha256(path) -> str:
    """SHA-256 of a text file with LF line ends: the form git stores, so a CRLF
    checkout (git on Windows) and an LF checkout give the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_protocol(protocol=None, frozen=None) -> dict:
    """The record of the frozen protocol a run is made under.

    Raises ValueError when ``PROTOCOL.md`` differs from the value frozen in
    ``PROTOCOL.sha256``, when either file is missing, or when the frozen value
    is not a sha256. A change of the protocol after freezing is a deviation:
    note it in PROTOCOL.md (with its date and reason) and update
    PROTOCOL.sha256 deliberately; the run records the new value.
    """
    protocol = Path(protocol or PROTOCOL)
    frozen = Path(frozen or PROTOCOL_FROZEN)
    if not protocol.is_file():
        raise ValueError(f"{protocol.name} is missing: a run needs the frozen protocol")
    try:
        words = frozen.read_bytes().decode("utf-8", "replace").split()
    except OSError:
        raise ValueError(f"{frozen.name} is missing: it holds the frozen sha256 of "
                         f"{protocol.name}") from None
    want = words[0].lower() if words else ""
    if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
        raise ValueError(f"{frozen.name} holds no sha256 (expected one line "
                         f"'<sha256>  {protocol.name}')")
    got = protocol_sha256(protocol)
    if got != want:
        raise ValueError(
            f"{protocol.name} differs from its frozen value: sha256 {got} (LF text) is "
            f"not {want} ({frozen.name}). The protocol was frozen before the v2.0.0 "
            f"run, so a change is a deviation: note it in {protocol.name} and update "
            f"{frozen.name} deliberately before running")
    return {"file": _portable(protocol), "sha256": got, "frozen_file": _portable(frozen),
            "hash_of": "the file's text with LF line ends"}


# A release label names the fold file and every result: v<major>.<minor>.<patch>,
# optionally with a pre-release suffix (v2.0.0-candidate for a preview run).
_RELEASE_LABEL = re.compile(r"v\d+\.\d+\.\d+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?")


def release_label_ok(label: str) -> bool:
    return bool(_RELEASE_LABEL.fullmatch(label or ""))


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def _portable(path) -> str:
    """A location fit for a published record: relative to the repository when
    inside it, else the last path component only (never a machine's absolute
    path, which can carry a user name)."""
    p = Path(str(path))
    try:
        rp = p.resolve()
    except OSError:
        return p.name
    try:
        return rp.relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        return rp.name


def _path_like(s: str) -> bool:
    return ("/" in s or "\\" in s) and "://" not in s and not s.startswith("-")


def portable_argv(argv: list[str]) -> list[str]:
    """``argv`` with every path (also the path of ``name=path``) made portable."""
    out = []
    for a in argv:
        if "=" in a and not a.startswith("-"):
            name, val = a.split("=", 1)
            if _path_like(val):
                out.append(f"{name}={_portable(val)}")
                continue
        out.append(_portable(a) if _path_like(a) else a)
    return out


def parse_libraries(specs: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--library expects name=path, got {spec!r}")
        name, path = spec.split("=", 1)
        roots[name.strip()] = Path(path.strip())
    if not roots:
        raise SystemExit("at least one --library name=path is required")
    return roots


def attached_files(corpus_root: Path, ids: list[str]) -> dict[str, list[Path]]:
    """lower(stem) -> the pattern files attached to the gated ontologies."""
    from .library import RDF_SUFFIXES
    out: dict[str, list[Path]] = {}
    for oid in sorted(ids):
        pdir = corpus_root / oid / "patterns"
        if not pdir.is_dir():
            continue
        for p in sorted(pdir.iterdir()):
            if p.is_file() and p.suffix.lower() in RDF_SUFFIXES:
                out.setdefault(p.stem.lower(), []).append(p)
    return out


def population_pattern_files(corpus_root: Path, ids: list[str]) -> list[Path]:
    """Every pattern file attached to the gated ontologies: the files their
    ground truth is computed from, whatever file documents the stem."""
    return sorted({p for ps in attached_files(corpus_root, ids).values() for p in ps})


def resolve_patterns(dataset: str, catalog: list[str], roots: dict[str, Path],
                     files, corpus_root: Path, ids: list[str],
                     search_sets: list[str], cache_dir: Path,
                     pattern_map: str | None = None):
    """(resolutions, how) for every catalogue stem."""
    from . import library as L
    if pattern_map:
        res = {r.stem.lower(): r for r in L.read_pattern_map(pattern_map)
               if r.dataset == dataset}
        lost = [s for s in catalog if s not in res]
        if lost:
            raise SystemExit(f"--pattern-map {pattern_map} has no row for {lost[:10]}")
        for r in res.values():
            for f in r.files:
                base = corpus_root if f.library == "corpus" else roots[f.library]
                got = _sha256_file(base / f.relpath)
                if got != f.sha256:
                    raise SystemExit(f"{f.library}/{f.relpath}: sha256 {got} differs "
                                     f"from the pattern map ({f.sha256})")
        return [res[s] for s in catalog], "read"
    canon = L.canonical_iris(search_sets or [])
    attached = attached_files(corpus_root, ids)
    pages = L.index_odpa_pages(roots["odpa"]) if "odpa" in roots else {}
    choose = L.builder_chooser(roots, cache_path=cache_dir / "declared_iris.json")
    out = [L.resolve_stem(dataset, s, files, canon, attached, pages,
                          corpus_root=corpus_root, choose=choose) for s in catalog]
    return out, ("resolved with MultiSource/pattern_files.py" if choose
                 else "resolved with recobench.library")


# ----------------------------------------------------------------------
# release mode
# ----------------------------------------------------------------------

def _release_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m recobench.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy-loader", action="store_true",
                    help="run the pre-v2 driver instead (see --legacy-loader --help)")
    ap.add_argument("--release", required=True, help="release directory (MANIFEST.csv, views/)")
    ap.add_argument("--release-version", default=None, metavar="TAG",
                    help="the label of the results and of the fold file, e.g. v2.0.0 "
                         "(default: release_tag of the release's archive.json, which "
                         "names the last published release until the new DOI exists); "
                         "run.json records both and which one was used")
    ap.add_argument("--corpus", required=True, help="corpus directory (<dataset>/<id>/...)")
    ap.add_argument("--dataset", required=True, choices=("github", "noOBO"))
    ap.add_argument("--expect-n", type=int, default=None,
                    help="fail unless the release has exactly this many gated ontologies")
    ap.add_argument("--verify-sha", action="store_true",
                    help="check every ontology file against MANIFEST content_sha256")
    ap.add_argument("--library", action="append", default=[], metavar="NAME=PATH",
                    help="a pattern library checkout (repeat); 'odpa' also supplies "
                         "the submission pages")
    ap.add_argument("--search-set", action="append", default=[],
                    help="CSV with pattern_label,pattern_iri (repeat): the searched IRIs")
    ap.add_argument("--pattern-map", default=None,
                    help="read this stem->file map instead of resolving the stems")
    ap.add_argument("--groups", required=True,
                    help="frozen groups of the release (tools/build_groups.py: dataset, "
                         "ontology_id, base_group, group), or a CSV ontology_id -> "
                         "repository/family whose groups are merged at run time")
    ap.add_argument("--group-col", default=None)
    ap.add_argument("--missing-groups", choices=("error", "singleton"), default="error")
    ap.add_argument("--near-dup-threshold", type=float, default=0.9,
                    help="Jaccard threshold for merging groups (>1 disables)")
    ap.add_argument("--folds", default=None,
                    help="fold file: read if it exists, else written there "
                         "(default <out>/<dataset>/folds_<release>.csv)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--masks", default="query,none")
    ap.add_argument("--views", default="all")
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--cache-dir", default=None, help="default <out>/.cache")
    ap.add_argument("--out", default=str(_USECASE / "results_reco" / "grouped"))
    ap.add_argument("--embspec", default="st:all-MiniLM-L6-v2")
    ap.add_argument("--doc2vec-epochs", type=int, default=40)
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--log-level", default="INFO")
    return ap


def release_main(argv: list[str]) -> int:
    from . import library as L
    from .features import FeatureCache
    from .groups import (check_frozen, group_report, is_frozen_groups_file, merge_groups,
                         near_duplicate_pairs, read_frozen_groups, read_groups_csv,
                         write_groups, write_pairs)
    from .protocol import (MASK_MODES, evaluate_folds, grouped_kfold, read_folds,
                           validate_folds, write_folds)
    from .release import load_release, release_version

    args = _release_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    masks = [m.strip() for m in args.masks.split(",") if m.strip()]
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for m in masks:
        if m not in MASK_MODES:
            raise SystemExit(f"--masks: {m!r} is not one of {MASK_MODES}")
    for v in views:
        if v not in VIEWS:
            raise SystemExit(f"--views: {v!r} is not one of {VIEWS}")
    for b in backends:
        if b not in BACKENDS:
            raise SystemExit(f"--backends: {b!r} is not one of {BACKENDS}")
    if args.release_version is not None and not release_label_ok(args.release_version):
        msg = (f"--release-version {args.release_version!r} is not a version tag "
               "(v<major>.<minor>.<patch>, optionally -<suffix>, e.g. v2.0.0)")
        log.error("%s", msg)
        print(f"error: {msg}", file=sys.stderr)
        return 2
    # the frozen protocol first: a run under a changed protocol does no work
    try:
        protocol = check_protocol()
    except ValueError as e:
        log.error("%s", e)
        print(f"error: {e}", file=sys.stderr)
        return 2

    t0 = time.time()
    timings: dict[str, float] = {}
    archive_tag = release_version(args.release)
    version = args.release_version or archive_tag
    version_source = "--release-version" if args.release_version else "archive.json"
    if version != archive_tag:
        log.warning("results are labelled %s (%s); the release's archive.json names %s",
                    version, version_source, archive_tag)
    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir) if args.cache_dir else Path(args.out) / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    corpus_root = Path(args.corpus) / args.dataset

    # pattern libraries
    roots = parse_libraries(args.library)
    files = L.index_library(roots, cache_path=cache / "library_index.json")
    lib_digest = L.library_digest(files)
    timings["library"] = round(time.time() - t0, 1)

    # population and truth (identity only), then the stems' files
    bare = load_release(args.release, args.corpus, args.dataset,
                        expect_n=args.expect_n, verify_sha=args.verify_sha)
    ids = [o.name for o in bare]
    catalog = sorted(set().union(*(o.gt_stems for o in bare)))
    resolutions, how = resolve_patterns(args.dataset, catalog, roots, files, corpus_root,
                                        ids, args.search_set, cache, args.pattern_map)
    L.write_pattern_map(out / "pattern_map.csv", resolutions)
    content = {r.stem.lower(): r.content_odp for r in resolutions}
    pages_root = roots.get("odpa")
    docs = {r.stem.lower(): L.pattern_document(r, roots, corpus_root=corpus_root,
                                               pages_root=pages_root)
            for r in resolutions}
    timings["patterns"] = round(time.time() - t0, 1)

    # features with the pattern-vocabulary mask: the patterns' own IRIs
    att_files = population_pattern_files(corpus_root, ids)
    L.parse_cached(att_files, cache / f"attached_index_{args.dataset}.json")
    cat_iris = L.catalogue_iris()
    mask = L.pattern_mask(files, extra_files=att_files, catalogue_iris=cat_iris)
    fc = FeatureCache(cache / f"features_{args.dataset}.json", mask)
    onts = load_release(args.release, args.corpus, args.dataset, extractor=fc,
                        expect_n=args.expect_n)
    fc.save()
    timings["features"] = round(time.time() - t0, 1)

    # groups, near-duplicates, folds
    pairs = near_duplicate_pairs(onts, args.near_dup_threshold) \
        if args.near_dup_threshold <= 1 else []
    if is_frozen_groups_file(args.groups):
        # the published groups of the release: used as they are, after checking
        # that the current data gives exactly them
        try:
            base, merged = read_frozen_groups(args.groups, args.dataset, ids)
            check_frozen(base, merged, pairs)
        except ValueError as e:
            log.error("%s", e)
            print(f"error: {e}", file=sys.stderr)
            return 2
        gsource = "frozen"
    else:
        base = read_groups_csv(args.groups, ids=ids, group_col=args.group_col,
                               missing=args.missing_groups, dataset=args.dataset)
        merged = merge_groups(base, pairs)
        gsource = "merged at run time"
    write_groups(out / "groups.csv", base, merged)
    write_pairs(out / "near_duplicates.csv", pairs, base)
    greport = group_report(base, merged, pairs)
    greport.update({"source": gsource, "file": _portable(args.groups),
                    "sha256": _sha256_file(Path(args.groups)),
                    "near_dup_threshold": args.near_dup_threshold})
    folds_path = Path(args.folds) if args.folds else out / f"folds_{version}.csv"
    if folds_path.is_file():
        rows, fsource = read_folds(folds_path), "read"
    else:
        rows, fsource = grouped_kfold(ids, merged, k=args.k, repeats=args.repeats,
                                      seed=args.seed), "written"
        write_folds(folds_path, rows)
    try:
        validate_folds(rows, ids)
    except ValueError as e:
        log.error("%s: %s", folds_path, e)
        print(f"error: {folds_path}: {e}", file=sys.stderr)
        return 2
    timings["groups_folds"] = round(time.time() - t0, 1)

    # the recommenders never need entity sets: keep worker payloads small
    lean = [replace(o, entities=frozenset()) for o in onts]
    opts = {"knn_k": args.knn_k, "doc2vec_epochs": args.doc2vec_epochs,
            "embspec": args.embspec, "pattern_docs": docs, "emb_cache": None}
    if {"embed_item", "embed_knn"} & set(backends):
        opts["emb_cache"] = str(cache / f"emb_{_slug(args.embspec)}.npz")
        emb = get_embedder(args.embspec, opts["emb_cache"])
        texts = sorted({o.text or "" for o in lean} | {o.text_masked or "" for o in lean}
                       | set(docs.values()))
        emb.embed(texts)
        emb.save()
        timings["embeddings"] = round(time.time() - t0, 1)

    results = []
    for view in views:
        vcat = view_catalog(view, catalog, content)
        vonts = restrict_view(lean, set(vcat))
        vids = {o.name for o in vonts}
        vrows = [r for r in rows if r.ontology_id in vids]
        for mmode in masks:
            for b in backends:
                t1 = time.time()
                make = functools.partial(make_backend, b, opts=opts)
                nj = args.n_jobs if b in _PARALLEL else 1
                agg, per = evaluate_folds(make, vonts, vrows, vcat, mask=mmode,
                                          top_n=args.top_n, n_jobs=nj)
                agg.update({"recommender": b, "view": view, "dataset": args.dataset,
                            "information": INFORMATION[b],
                            "uses_reuse_matrix": INFORMATION[b] == "reuse_matrix",
                            "n_catalog": len(vcat),
                            "seconds": round(time.time() - t1, 1)})
                d = out / view / mmode
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{b}.json").write_text(json.dumps(
                    {"summary": agg, "per_ontology": per, "backend": b,
                     "information": INFORMATION[b], "sees": SEES[b], "view": view,
                     "mask": mmode, "catalog": vcat, "release_version": version},
                    indent=1), encoding="utf-8")
                results.append({k: agg.get(k) for k in (
                    "view", "mask", "recommender", "n_ontologies", "n_groups",
                    "mean_map", "mean_precision@1", "seconds")})
                log.info("%s %s/%s %-11s n=%d groups=%d MAP=%.3f P@1=%.3f (%.0fs)",
                         args.dataset, view, mmode, b, agg["n_ontologies"],
                         agg["n_groups"], agg.get("mean_map", 0),
                         agg.get("mean_precision@1", 0), agg["seconds"])

    n_terms = sum(o.n_terms for o in onts)
    n_masked = sum(o.n_terms_masked for o in onts)
    run = {
        "protocol": protocol,
        "release_version": version, "release_version_source": version_source,
        "archive_json_release_tag": archive_tag, "release": _portable(args.release),
        "manifest_sha256": _sha256_file(Path(args.release) / "MANIFEST.csv"),
        "corpus": _portable(args.corpus), "verify_sha": bool(args.verify_sha),
        "dataset": args.dataset,
        "n_ontologies": len(onts), "n_pairs": sum(len(o.gt_stems) for o in onts),
        "catalog": catalog,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "argv": portable_argv(argv), "versions": _versions(), "git": _git(),
        "embspec": args.embspec if {"embed_item", "embed_knn"} & set(backends) else None,
        "library": {"roots": {k: _portable(v) for k, v in roots.items()},
                    "n_files": len(files), "digest": lib_digest,
                    "per_library": {lib: sum(1 for f in files if f.library == lib)
                                    for lib in sorted(roots)}},
        "pattern_map": {"how": how, "sha256": _sha256_file(out / "pattern_map.csv"),
                        "n_stems": len(resolutions),
                        "by_source": {s: sum(1 for r in resolutions if r.source == s)
                                      for s in ("library", "attached", "none")},
                        "n_content": sum(1 for r in resolutions if r.content_odp)},
        "mask": {"rule": "entity IRIs of the library and attached pattern files; "
                         "namespaces <iri>#, <iri>/ of their declared ontology IRIs "
                         "and of the gate's pattern catalogue; compared without "
                         "scheme, www. and host case; a host's own namespace is "
                         "masked only for exact pattern entity IRIs",
                 "blanket_namespaces": [],
                 "digest": mask.digest(), "n_entries": len(mask),
                 "n_iris": len(mask.iris), "n_namespaces": len(mask.namespaces),
                 "n_attached_files": len(att_files),
                 "n_catalogue_iris": len(cat_iris),
                 "catalogue_sha256": _sha256_file(Path(L.odpqual_gate().PATTERN_CATALOGUE_CSV)),
                 "n_terms": n_terms, "n_terms_masked": n_masked,
                 "share_masked": round(n_masked / n_terms, 4) if n_terms else 0.0,
                 "n_empty_after_mask": sum(1 for o in onts if not o.tokens_masked)},
        "groups": greport,
        "folds": {"path": _portable(folds_path), "source": fsource,
                  "sha256": _sha256_file(folds_path), "k": args.k,
                  "repeats": args.repeats, "seed": args.seed},
        "sees": SEES, "information": INFORMATION,
        "results": results, "timings": timings,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
    log.info("wrote %s (%.0fs)", out / "run.json", time.time() - t0)
    return 0


def _reexec_with_fixed_hashseed(argv: list[str]) -> int:
    env = dict(os.environ, PYTHONHASHSEED="0")
    env["PYTHONPATH"] = str(_USECASE) + (os.pathsep + env["PYTHONPATH"]
                                         if env.get("PYTHONPATH") else "")
    return subprocess.call([sys.executable, "-m", "recobench.run", *argv], env=env)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--legacy-loader" in argv:
        return legacy_main([a for a in argv if a != "--legacy-loader"])
    if os.environ.get("PYTHONHASHSEED") != "0" and not any(
            a in ("-h", "--help") for a in argv):
        return _reexec_with_fixed_hashseed(argv)
    return release_main(argv)


_LEGACY_DOC = """recobench.run --legacy-loader: the pre-v2 driver.

Runs the backends over a harvest folder (leave-one-out or one 70/30 split) with
the regex ground truth, optionally filtered post hoc by a MANIFEST. Superseded
by the release mode; kept only to reproduce numbers reported before v2.0.0.
"""


# ----------------------------------------------------------------------
# ODPReco FIXED catalog (for the fixed-vs-dataset embedding comparison)
# ----------------------------------------------------------------------

def load_fixed_catalog(odpreco_dir: Path, map_path: Path
                       ) -> tuple[dict[str, str], dict[str, str]]:
    """Return (item_docs, item_to_stem) for ODPReco's fixed 73-ODP catalog.

    item id = ODP display name (e.g. 'AgentRole'); doc = its odps_description.txt
    line; stem = the GT stem it maps to via pattern_catalog_map.json (or None).
    Lets EmbeddingItemRecommender run the SAME model over the fixed catalog.
    """
    res = odpreco_dir / "resources"
    names_raw = (res / "odp_list").read_text(encoding="utf-8",
                                             errors="ignore").splitlines()
    descs = (res / "odps_description.txt").read_text(encoding="utf-8",
                                                     errors="ignore").splitlines()
    names = []
    for ln in names_raw:
        ln = ln.strip()
        if not ln:
            continue
        nm = ln.split("ODP", 1)[0].strip()
        names.append(nm or ln)
    item_docs: dict[str, str] = {}
    for i, nm in enumerate(names):
        d = descs[i] if i < len(descs) else ""
        item_docs[nm] = f"{nm}. {d}".strip()

    # map ODP display name -> GT stem via pattern_catalog_map.json (invert it)
    mp = json.loads(map_path.read_text(encoding="utf-8"))
    stem_to_odp = {k.lower(): v for k, v in mp.get("mapped", {}).items()
                   if not k.startswith("_") and v}

    def norm(n: str) -> str:
        import re
        return re.sub(r"[^a-z0-9]+", "", re.sub(r"\bodp\b", " ", n.lower()))

    odp_norm_to_stem: dict[str, str] = {}
    for stem, odp in stem_to_odp.items():
        odp_norm_to_stem[norm(odp)] = stem
    item_to_stem: dict[str, str] = {}
    for nm in item_docs:
        item_to_stem[nm] = odp_norm_to_stem.get(norm(nm))   # may be None
    return item_docs, item_to_stem


# ----------------------------------------------------------------------
# Ingest the Java ODPReco Mode-A result (if present) as an external row
# ----------------------------------------------------------------------

def ingest_odpreco_modeA(results_dir: Path) -> dict | None:
    """Convert run_odpreco_eval.py's result.json into a comparison row, if any."""
    f = results_dir / "result.json"
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    s = d.get("summary", {})
    return {
        "recommender": "ODPReco_jar_modeA(fixed catalog)",
        "uses_dataset": False,
        "n_ontologies": s.get("n_ontologies", 0),
        "mean_precision@1": "", "mean_precision@5": "",
        "mean_recall@5": "", "mean_recall@10": "",
        "mean_map": s.get("mean_macro_entity_f1", ""),  # not directly MAP; noted
        "mean_mrr": "", "_note": "entity-F1 metric, not ranking MAP; see README",
    }


# ----------------------------------------------------------------------
# Roster
# ----------------------------------------------------------------------

def build_roster(args, catalog):
    """List of (factory, heavy) where heavy backends may be sampled for LLM."""
    roster = [
        (lambda: RandomRecommender(), False),
        (lambda: PopularityRecommender(), False),
        (lambda: OntologyKNNRecommender(k=args.knn_k), False),
        (lambda: Doc2VecRecommender(epochs=args.doc2vec_epochs), False),
        (lambda: EmbeddingOntologyKNN(args.embspec, k=args.knn_k), False),
        (lambda: EmbeddingItemRecommender(
            args.embspec, label=f"embed_item_datasetcatalog[{args.embspec}]"), False),
    ]
    # fixed-vs-dataset catalog comparison (same embedding model)
    if args.fixed_catalog:
        try:
            fdocs, fmap = load_fixed_catalog(
                Path(args.odpreco_dir), Path(args.map))
            roster.append((lambda: EmbeddingItemRecommender(
                args.embspec, item_docs=fdocs, item_to_stem=fmap,
                label=f"embed_item_FIXEDcatalog[{args.embspec}]"), False))
        except Exception as e:
            log.warning("could not build fixed catalog: %s", e)
    return roster


def legacy_main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=_LEGACY_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DEFAULT_DATASETS), default="noOBO")
    ap.add_argument("--no-require-overlap", action="store_true",
                    help="reproduce the older ground truth, which counted a "
                         "pattern as reused whenever its file was present in "
                         "patterns/ regardless of entity overlap")
    ap.add_argument("--approved-labels", default=None,
                    help="CSV of human-adjudicated label matches. Supplying it "
                         "selects the iri+label ground truth; omitting it keeps "
                         "the exact-IRI track. Results should be written to "
                         "separate --out directories for the two tracks.")
    ap.add_argument("--ontologies-dir", default=None)
    ap.add_argument("--protocol", choices=("loo", "split"), default="loo")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--doc2vec-epochs", type=int, default=40)
    ap.add_argument("--embspec", default="st:all-MiniLM-L6-v2",
                    help="embedding backend: st:<model> or ollama:<model>")
    ap.add_argument("--fixed-catalog", action="store_true",
                    help="also run the embedding model over ODPReco's fixed catalog")
    ap.add_argument("--odpreco-dir", default=str(_USECASE.parent / "ODPReco"))
    ap.add_argument("--map", default=str(_USECASE / "pattern_catalog_map.json"))
    ap.add_argument("--with-llm", action="store_true",
                    help="also run Qwen rerank + generative (split protocol, sampled)")
    ap.add_argument("--llm-model", default="qwen2.5:7b-instruct")
    ap.add_argument("--llm-sample", type=int, default=20,
                    help="evaluate LLM backends on at most N test ontologies")
    ap.add_argument("--out", default=str(_USECASE / "results_reco"))
    ap.add_argument("--manifest", default=None,
                    help="MANIFEST.csv; restricts the population to "
                         "gate-passing ontologies of the chosen dataset. "
                         "Omit to run over the raw harvest (not what the "
                         "paper reports).")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    root = Path(args.ontologies_dir) if args.ontologies_dir \
        else DEFAULT_DATASETS[args.dataset]
    onts = load_dataset(root, limit=args.limit, approved_labels=load_approved_labels(getattr(args,'approved_labels',None)),
                        require_overlap=not getattr(args,'no_require_overlap',False))

    # Restrict to the quality-gated population, if a manifest is supplied.
    # Without this the benchmark runs over the RAW harvest, which includes
    # unparseable files, byte-identical duplicates (a direct train/test leak
    # for a similarity-based recommender) and pattern copies whose token bag
    # *is* the pattern being predicted. The paper reports the gated figure, so
    # the gated population is what it must be computed on.
    mf = getattr(args, "manifest", None)
    if mf:
        import csv as _csv
        with open(mf, encoding="utf-8", newline="") as fh:
            keep = {r["ontology_id"] for r in _csv.DictReader(fh)
                    if r["dataset"] == args.dataset and not r["drop_reason"]}
        before = len(onts)
        onts = [o for o in onts if o.name in keep]
        log.info("manifest filter: %d -> %d ontologies (gate-passing only)",
                 before, len(onts))

    catalog = catalog_from(onts)
    out_dir = Path(args.out) / args.dataset
    log.info("dataset=%s ontologies=%d catalog=%d protocol=%s",
             args.dataset, len(onts), len(catalog), args.protocol)

    aggs: list[dict] = []
    roster = build_roster(args, catalog)

    for factory, _heavy in roster:
        name = factory().name
        log.info("running %s ...", name)
        try:
            if args.protocol == "loo":
                agg, per = evaluate_loo(factory, onts, catalog, top_n=args.top_n)
            else:
                sp = split_train_test(onts, args.test_frac, args.seed)
                agg, per = evaluate_recommender(factory(), sp, catalog,
                                                top_n=args.top_n)
            write_result(out_dir, name.replace("/", "_").replace(":", "_"),
                         agg, per)
            aggs.append(agg)
            log.info("  %s: MAP=%.3f R@10=%.3f hit@5=%.3f", name,
                     agg.get("mean_map", 0), agg.get("mean_recall@10", 0),
                     agg.get("mean_hits@5", 0))
        except Exception as e:
            log.warning("  %s FAILED: %s", name, e)

    # LLM backends: split protocol, on a sample of the test set (CPU cost)
    if args.with_llm:
        from .llm import LLMRerankRecommender, LLMGenerativeRecommender
        sp = split_train_test(onts, args.test_frac, args.seed)
        sp_sample = Split(train=sp.train, test=sp.test[: args.llm_sample])
        # rerank a STRONG shortlist (embedding ontology-kNN CF), not the weak
        # item retriever, so the LLM adds precision on good candidates.
        base = EmbeddingOntologyKNN(args.embspec, k=args.knn_k)
        for rec in (LLMRerankRecommender(base, model=args.llm_model),
                    LLMGenerativeRecommender(model=args.llm_model)):
            log.info("running %s on %d test ontologies ...", rec.name,
                     len(sp_sample.test))
            try:
                agg, per = evaluate_recommender(rec, sp_sample, catalog,
                                                top_n=args.top_n)
                agg["recommender"] = rec.name + f" (n={len(sp_sample.test)})"
                write_result(out_dir, rec.name.replace("/", "_").replace(":", "_"),
                             agg, per)
                aggs.append(agg)
                log.info("  %s: MAP=%.3f R@10=%.3f", rec.name,
                         agg.get("mean_map", 0), agg.get("mean_recall@10", 0))
            except Exception as e:
                log.warning("  %s FAILED: %s", rec.name, e)

    # external: Java ODPReco Mode A, if its results are present
    ext = ingest_odpreco_modeA(_USECASE / "results" / f"results_{args.dataset}")
    if ext:
        aggs.append(ext)

    path = write_comparison(out_dir, aggs)
    log.info("wrote comparison -> %s", path)
    print(f"\nComparison written to {path}\n")
    return 0




if __name__ == "__main__":
    raise SystemExit(main())
