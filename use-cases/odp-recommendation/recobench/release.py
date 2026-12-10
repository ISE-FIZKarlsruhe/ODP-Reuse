"""
recobench.release
=================

Population and ground truth for UC2, read from a published release and nothing
else.

* The population of a dataset is the set of MANIFEST rows of that dataset with
  an empty ``drop_reason`` (the gated ontologies).
* The ground truth of an ontology is the set of patterns it reuses according
  to ``views/<dataset>-reuse/pairs.csv`` (rows with ``n_reused_entities > 0``),
  keyed by the lower-cased pattern stem.
* The ontology's own file is located in ``<corpus>/<dataset>/<ontology_id>/``
  with the same rule the gate uses (``<dirname>.<ext>``, else the largest RDF
  file), so features are computed on exactly the file the gate analysed.

There is deliberately no regex ground truth and no namespace rule here: the
harness scores recommenders against the released pairs, so its numbers and the
release cannot drift apart. Ontologies are ordered by plain code-point order of
their identifiers, which is the same on every operating system.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

from .core import Ontology

log = logging.getLogger("recobench.release")

RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def release_version(release_dir: Path | str) -> str:
    """The release tag (``archive.json``), e.g. ``v1.4.0``; ``unknown`` if absent."""
    p = Path(release_dir) / "archive.json"
    if p.is_file():
        try:
            tag = json.loads(p.read_text(encoding="utf-8")).get("release_tag")
            if tag:
                return str(tag)
        except (ValueError, OSError):
            pass
    return "unknown"


def gated_rows(release_dir: Path | str, dataset: str) -> list[dict]:
    """MANIFEST rows of ``dataset`` that passed the gate, in code-point order."""
    rows = [r for r in _read_csv(Path(release_dir) / "MANIFEST.csv")
            if r.get("dataset") == dataset and not (r.get("drop_reason") or "").strip()]
    rows.sort(key=lambda r: r["ontology_id"])
    return rows


def gated_ids(release_dir: Path | str, dataset: str) -> list[str]:
    return [r["ontology_id"] for r in gated_rows(release_dir, dataset)]


def read_truth(release_dir: Path | str, dataset: str) -> dict[str, set[str]]:
    """ontology_id -> lower-cased stems of the patterns it reuses (released pairs)."""
    path = Path(release_dir) / "views" / f"{dataset}-reuse" / "pairs.csv"
    truth: dict[str, set[str]] = {}
    for r in _read_csv(path):
        oid = r.get("ontology_id") or r.get("ontology")
        n = r.get("n_reused_entities", r.get("n_reused", "0")) or "0"
        if oid and int(float(n)) > 0:
            truth.setdefault(oid, set()).add(r["pattern"].strip().lower())
    return truth


def main_ontology_file(onto_dir: Path) -> Path | None:
    """The ontology's own file: ``<dirname>.<ext>``, else the largest RDF file.

    Same rule as ``pipeline/odpqual/gate.py::main_ontology_file``.
    """
    if not onto_dir.is_dir():
        return None
    cands = [p for p in onto_dir.iterdir()
             if p.is_file() and p.suffix.lower() in RDF_SUFFIXES]
    if not cands:
        return None
    exact = [p for p in cands if p.stem == onto_dir.name]
    if exact:
        return sorted(exact, key=lambda p: RDF_SUFFIXES.index(p.suffix.lower()))[0]
    return max(cands, key=lambda p: p.stat().st_size)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_release(release_dir: Path | str, corpus_dir: Path | str, dataset: str,
                 extractor: Callable | None = None, expect_n: int | None = None,
                 verify_sha: bool = False) -> list[Ontology]:
    """One ``Ontology`` per gated ontology of ``dataset``, with released truth.

    ``extractor(owl_path, sha256) -> features.Features`` fills the token bags
    and texts (raw and pattern-masked) and the entity set; pass ``None`` to
    load identity and truth only.
    ``expect_n`` asserts the population size (e.g. 634 for v1.4.0 GitHub).
    ``verify_sha`` checks every file against MANIFEST ``content_sha256``.
    """
    release_dir, corpus_dir = Path(release_dir), Path(corpus_dir)
    rows = gated_rows(release_dir, dataset)
    truth = read_truth(release_dir, dataset)

    ids = [r["ontology_id"] for r in rows]
    no_truth = [i for i in ids if not truth.get(i)]
    not_gated = sorted(set(truth) - set(ids))
    if no_truth or not_gated:
        raise ValueError(
            f"release {release_dir} is inconsistent for {dataset}: "
            f"gated without reuse pairs: {no_truth[:10]}; "
            f"pairs for ontologies that are not gated: {not_gated[:10]}")
    if expect_n is not None and len(ids) != expect_n:
        raise ValueError(f"{dataset}: expected {expect_n} gated ontologies, "
                         f"the release has {len(ids)}")

    out: list[Ontology] = []
    missing: list[str] = []
    for r in rows:
        oid = r["ontology_id"]
        owl = main_ontology_file(corpus_dir / dataset / oid)
        if owl is None:
            missing.append(oid)
            continue
        sha = sha256_file(owl)
        want = (r.get("content_sha256") or "").strip()
        if verify_sha and want and sha != want:
            raise ValueError(f"{oid}: sha256 of {owl} is {sha}, MANIFEST says {want}")
        o = Ontology(name=oid, owl_path=owl, gt_stems=set(truth[oid]), sha256=sha)
        if extractor is not None:
            f = extractor(owl, sha)
            o.text, o.tokens = f.text_raw, set(f.tokens_raw)
            o.text_masked, o.tokens_masked = f.text_masked, set(f.tokens_masked)
            o.entities = frozenset(f.entities)
            o.n_terms, o.n_terms_masked = f.n_terms, f.n_terms_masked
        out.append(o)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} gated {dataset} ontologies are missing from "
            f"{corpus_dir / dataset}: {missing[:10]}")
    log.info("release %s %s: %d gated ontologies, %d reuse pairs",
             release_version(release_dir), dataset, len(out),
             sum(len(o.gt_stems) for o in out))
    return out
