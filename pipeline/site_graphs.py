"""The graph viewer's files: ontoink graphs of the reused patterns and of the
kept GitHub and Paper & Repository ontologies, built in the Pages workflow
from the release's corpus.zip on Zenodo.

This module grows in steps (plan Part D): the graph helpers first, then the
download of corpus.zip, then the build of docs/graphs/ and docs/data/viewer.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

# run as a script (python -I pipeline/site_graphs.py), its siblings are imported by name
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Graphs open without namespace grouping or dimming: grouped or parked nodes
# are out of ontoink's core, so a highlight could not find them.
# Graphs of 500+ nodes open in ontoink's Stratified layout, which folds subtrees
# into tiles (display: none) below a 9 px readability floor; floor 0 turns folding off.
VIEW_DEFAULT = {"ontoink_view": 1, "group": False, "level": 6,
                "layout": {"params": {"stratified": {"floor": 0}}}}
# Keys the viewer does not use (no shapes, and no reasoning at build time), and
# ontoink's quality samples: it cuts them to their first 5 or 10 items in set
# order, so their content changes from one process to the next.
DROP_KEYS = ("shacl", "shapeTtl", "inferred", "smells")
# and metrics whose value follows set order (maxHierarchyDepth: 9 in one process, 8 in another)
METRIC_SAMPLES = ("missingLabels", "orphanClasses", "shaclUncoveredClasses", "maxHierarchyDepth")
NON_IRI_IDS = ("lit_", "expr_", "bn_")
# rdflib's random blank-node ids, which ontoink writes for a creator given as a blank node
BNODE_ID = re.compile(r"^[nN][0-9a-f]{32}b\d+$")


def _qname_without_new_prefixes(self, uri):
    """rdflib's NamespaceManager.qname, but with the prefixes the Turtle declares
    only: rdflib names an undeclared namespace ns1, ns2, ... in the order it is
    asked, which inside ontoink is set order, so labels changed between processes.
    An IRI without a declared prefix raises, and ontoink falls back to its local name."""
    prefix, _namespace, name = self.compute_qname(uri, generate=False)
    return f"{prefix}:{name}" if prefix else name


def hierarchy_depth(g: Graph) -> int:
    """The longest chain of rdfs:subClassOf statements between named classes, in
    statements: ontoink's maxHierarchyDepth, computed so that it does not depend on
    set order (memoised, a cycle cut where it closes, classes taken in sorted order)."""
    parents: dict[str, set[str]] = defaultdict(set)
    for s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            parents[str(s)].add(str(o))
    memo: dict[str, int] = {}
    on_path: set[str] = set()

    def depth(c: str) -> int:
        if c not in parents or c in on_path:
            return 0
        if c not in memo:
            on_path.add(c)
            memo[c] = 1 + max(depth(p) for p in sorted(parents[c]))
            on_path.discard(c)
        return memo[c]
    return max((depth(c) for c in sorted(parents)), default=0)


def graph_json(turtle: str, work: Path, hierarchy_depth: int | None = None) -> dict:
    """The ontoink graph of ``turtle``, built without reasoning: OWL-RL would
    add inferred triples the file does not hold (and took 23 s for DUL).
    ``hierarchy_depth`` replaces ontoink's set-order value (hierarchy_depth())."""
    os.environ["ONTOINK_REASONER"] = "none"
    from ontoink.ttl_parser import parse_ttl_to_cytoscape
    from rdflib.namespace import NamespaceManager
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    src = work / "graph.ttl"
    src.write_text(turtle, encoding="utf-8")
    original = NamespaceManager.qname
    NamespaceManager.qname = _qname_without_new_prefixes
    try:
        g = parse_ttl_to_cytoscape(str(src))
    finally:
        NamespaceManager.qname = original
    for k in DROP_KEYS:
        g.pop(k, None)
    for k in METRIC_SAMPLES:
        (g.get("metrics") or {}).pop(k, None)
    if hierarchy_depth is not None and isinstance(g.get("metrics"), dict):
        g["metrics"]["maxHierarchyDepth"] = hierarchy_depth
    meta = g.get("ontologyMetadata")
    if isinstance(meta, dict):       # a random id names nothing and changes with every parse
        for k, v in list(meta.items()):
            if isinstance(v, list):
                meta[k] = [x for x in v if not (isinstance(x, str) and BNODE_ID.match(x))]
            elif isinstance(v, str) and BNODE_ID.match(v):
                meta[k] = ""
    g["viewDefault"] = dict(VIEW_DEFAULT)
    return g


_EDGE_ID = re.compile(r"^(.*)_(\d+)$")
# style definitions hold lists that are values (a dash pattern): they keep their order
_KEEP_ORDER = ("edgeStyles", "nodeStyles")


def _sorted_lists(x):
    """``x`` with every list of strings sorted and every list of objects sorted
    by their JSON; lists of numbers keep their order."""
    if isinstance(x, dict):
        return {k: _sorted_lists(v) for k, v in x.items()}
    if isinstance(x, list):
        items = [_sorted_lists(v) for v in x]
        if items and all(isinstance(v, str) for v in items):
            return sorted(items)
        if items and all(isinstance(v, dict) for v in items):
            return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False))
        return items
    return x


def canonical_graph(graph: dict) -> dict:
    """ontoink's graph in a canonical order, so the same triples give the same bytes.

    ontoink's lists follow Python's set order (it changes with every process)
    and its edge ids are one counter over that order. Here nodes are sorted by
    id (an IRI or a content hash), edges by what they join and are renumbered
    with the same counter and prefixes, and lists without a meaningful order
    are sorted. No edge id is referenced outside the edges."""
    out = {k: (v if k in _KEEP_ORDER else _sorted_lists(v))
           for k, v in graph.items() if k not in ("nodes", "edges")}
    nodes = [dict(n, data=_sorted_lists(n.get("data", {}))) for n in graph.get("nodes", [])]
    out["nodes"] = sorted(nodes, key=lambda n: (str(n["data"].get("id", "")),
                                                json.dumps(n, sort_keys=True, ensure_ascii=False)))
    edges = [dict(e, data=_sorted_lists(e.get("data", {}))) for e in graph.get("edges", [])]

    def key(e):
        d = {k: v for k, v in e["data"].items() if k != "id"}
        return (str(d.get("source", "")), str(d.get("target", "")), str(d.get("iri", "")),
                str(d.get("label", "")), json.dumps(d, sort_keys=True, ensure_ascii=False))
    edges.sort(key=key)
    for i, e in enumerate(edges):
        m = _EDGE_ID.match(str(e["data"].get("id", "")))
        if m:
            e["data"]["id"] = f"{m[1]}_{i}"
    out["edges"] = edges
    return out


def drawn_iris(graph: dict) -> set[str]:
    """The IRIs a highlight can reach in an ontoink graph: node IRIs, edge
    predicates, and the IRIs an expression node lists in ``members``."""
    out: set[str] = set()
    for n in graph.get("nodes", []):
        d = n.get("data", {})
        for v in (d.get("id", ""), d.get("iri", "")):
            if v and not v.startswith(NON_IRI_IDS):
                out.add(v)
        out.update(d.get("members") or [])
    for e in graph.get("edges", []):
        iri = e.get("data", {}).get("iri", "")
        if iri:
            out.add(iri)
    return out


# statements about a property that ontoink does not draw as edges between nodes
PROPERTY_AXIOMS = {RDFS.subPropertyOf, OWL.equivalentProperty, OWL.inverseOf, OWL.propertyDisjointWith,
                   RDFS.domain, RDFS.range, OWL.propertyChainAxiom}


def not_drawn_reason(g: Graph, iri: str) -> str:
    """Why a reused entity has no place in the drawing:

    * ``declared_only``: only its own declarations and annotations (rdf:type,
      or a literal value such as a label);
    * ``in_class_expression``: every other statement naming it has a
      blank-node subject or object;
    * ``property_axioms_only``: every other statement is about properties
      (sub-, super-, equivalent or inverse properties, domain, range) or inside
      a class expression;
    * ``other``: anything else (the build stops on it)."""
    u = URIRef(iri)
    naming = (set(g.triples((u, None, None))) | set(g.triples((None, None, u)))
              | set(g.triples((None, u, None))))
    own = {t for t in naming if t[0] == u and (t[1] == RDF.type or isinstance(t[2], Literal))}
    rest = naming - own
    if not rest:
        return "declared_only" if own else "other"
    if all(isinstance(s, BNode) or isinstance(o, BNode) for s, _p, o in rest):
        return "in_class_expression"
    if all(isinstance(s, BNode) or isinstance(o, BNode) or p in PROPERTY_AXIOMS for s, p, o in rest):
        return "property_axioms_only"
    return "other"


# ---------------------------------------------------------------- corpus.zip

CORPUS_KEY = "corpus.zip"


def record_files(record: str, get=None, headers: dict | None = None) -> dict[str, dict]:
    """The files of a Zenodo record: key -> size, md5 and url
    (``publish_harvest.record_files``, which retries a flaky Zenodo)."""
    from publish_harvest import record_files as files
    return files(record, get=get, headers=headers)


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_entry(release: Path, get=None, headers: dict | None = None) -> tuple[str, dict]:
    """(record id, its corpus.zip entry) for the release's record in
    ``archive.json``. An entry the build could not check is refused: no
    corpus.zip, no md5 checksum, no download link."""
    meta = json.loads((Path(release) / "archive.json").read_text(encoding="utf-8"))
    record = str(meta.get("zenodo_record") or "")
    if not record:
        raise FileNotFoundError(f"{Path(release) / 'archive.json'} names no zenodo_record")
    entry = record_files(record, get=get, headers=headers).get(CORPUS_KEY)
    if entry is None:
        raise FileNotFoundError(f"Zenodo record {record} has no {CORPUS_KEY}")
    if not entry.get("md5"):
        raise ValueError(f"Zenodo record {record}: {CORPUS_KEY} has no md5 checksum")
    if not entry.get("url"):
        raise ValueError(f"Zenodo record {record}: {CORPUS_KEY} has no download link")
    return record, entry


def ensure_corpus_zip(release: Path, cache: Path, get=None, headers: dict | None = None) -> Path:
    """The release's corpus.zip as ``cache/corpus-<md5>.zip``: downloaded and
    checked (md5, size) unless a file of that name already holds those bytes.
    A zip of another release has another name, so it is never used."""
    import requests
    from publish_harvest import download_checked
    from zenodo_publish import HEADERS
    _record, entry = corpus_entry(release, get=get, headers=headers)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"corpus-{entry['md5']}.zip"
    if dest.is_file() and file_md5(dest) == entry["md5"]:
        return dest
    download_checked(entry["url"], dest, entry["md5"], get or requests.get, headers or HEADERS,
                     size=entry["size"] or None)
    return dest


# ---------------------------------------------------------------- the build

HOST_SOURCES = ("github", "noOBO")              # DOS-DP ontologies are not drawn
NOT_DRAWN_OK = ("in_class_expression", "declared_only", "property_axioms_only")
NO_ADAPTATIONS_REASON = "the licence allows no adaptations"
NO_COPY_REASON = "no copy of it on this site can be drawn"     # a pattern without docs/patterns/<stem>.ttl


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _num(v) -> int:
    try:
        return int(float(v or 0))
    except ValueError:
        return 0


def pattern_entities(views: dict[str, list[dict]]) -> dict[str, int]:
    """Pattern -> its entity count as the constellation shows it (gen_site.
    pattern_denominators): the most common n_pattern_entities of its rows in the
    GitHub and Paper & Repository views; a tie goes to the count met first, GitHub
    rows first, in file order (Counter.most_common). Not imported from gen_site:
    the Pages workflow rebuilds the viewer's files only when this module changes,
    and a test holds the two rules equal."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for ds in HOST_SOURCES:
        for r in views[ds]:
            counts[r["pattern"]][_num(r["n_pattern_entities"])] += 1
    return {p: c.most_common(1)[0][0] for p, c in counts.items()}


def host_entries(release: Path) -> tuple[list[dict], list[dict]]:
    """The kept GitHub and Paper & Repository files, with what the index shows
    of them (provenance: source_url, repository, licence label; MANIFEST:
    entities, triples), and those left out because their licence allows no
    adaptations (publish_harvest.no_adaptations, the twin's rule), with the reason."""
    from publish_harvest import no_adaptations
    from site_stats import licence_label
    release = Path(release)
    prov = {(r["dataset"], r["ontology_id"]): r for r in read_csv(release / "provenance.csv")}
    entries, left = [], []
    for m in read_csv(release / "MANIFEST.csv"):
        if m.get("drop_reason") or m["dataset"] not in HOST_SOURCES:
            continue
        pv = prov.get((m["dataset"], m["ontology_id"]), {})
        e = {"key": f"{m['dataset']}/{m['ontology_id']}", "dataset": m["dataset"], "id": m["ontology_id"],
             "path": m["path"].replace("\\", "/"), "source_url": pv.get("source_url", ""),
             "repository": pv.get("repository", ""), "licence": licence_label(pv.get("license_spdx", "")),
             "entities": _num(m.get("n_entities_wide")), "triples": _num(m.get("n_triples"))}
        if no_adaptations(pv.get("license_spdx", "")) or no_adaptations(pv.get("license_in_file", "")):
            left.append(dict(e, reason=NO_ADAPTATIONS_REASON))
        else:
            entries.append(e)
    return sorted(entries, key=lambda e: e["key"]), sorted(left, key=lambda e: e["key"])


def extract_hosts(zip_path: Path, entries: list[dict], work: Path) -> Path:
    """Unpack only the members under ``corpus/<dataset>/<ontology_id>/`` of the
    given entries into ``work``; returns ``work/corpus``. The zip is data from
    outside: a member that would leave ``work`` stops the build."""
    work = Path(work)
    root = work / "corpus"
    if root.exists():
        shutil.rmtree(root)
    want = tuple(f"corpus/{e['dataset']}/{e['id']}/" for e in entries)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not name.startswith(want):
                continue
            parts = PurePosixPath(name).parts
            if ".." in parts or name.startswith("/") or ":" in name or "\\" in name:
                raise SystemExit(f"corpus.zip: unsafe member name {name!r}")
            dest = work.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as fh:
                shutil.copyfileobj(src, fh)
    return root


def reuse_sets(corpus: Path, entry: dict) -> tuple[dict[str, list[str]], dict[str, bool]]:
    """Pattern -> sorted reused IRIs and pattern -> whether the host imports the
    pattern's ontology, from the release's own function (odpstats.rq_stats.
    analyse_one), so the definition is the release's by construction."""
    from odpstats.rq_stats import Skip, analyse_one
    try:
        pairs, _row, units = analyse_one(Path(corpus), entry["dataset"], entry["id"],
                                         manifest_path=entry["path"])
    except Skip as exc:
        raise SystemExit(f"{entry['key']}: the release's analysis skipped a kept file: {exc}")
    iris: dict[str, list[str]] = defaultdict(list)
    for u in units:
        iris[u["pattern"]].append(u["entity"])
    return ({k: sorted(v) for k, v in iris.items()},
            {p["pattern"]: bool(int(p["imports_pattern"])) for p in pairs})


def check_expat() -> None:
    """Kept files must parse as they did in the gate: libexpat < 2.11 (one
    kept file parses only with 2.11 or later), as publish_harvest requires."""
    import pyexpat
    from publish_harvest import EXPAT_LIMIT, _expat_numbers
    v = _expat_numbers(pyexpat.EXPAT_VERSION.replace("expat_", ""))
    if v is None or v >= EXPAT_LIMIT:
        raise SystemExit(f"libexpat {pyexpat.EXPAT_VERSION}: the site build needs libexpat < "
                         f"{'.'.join(map(str, EXPAT_LIMIT))} (Python 3.11.18 bundles 2.9.0)")


def dump(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _short(exc: Exception) -> str:
    return " ".join(f"{type(exc).__name__}: {exc}".split())[:300]


def _turtle_reason(exc: Exception) -> str:
    """Why a file cannot be written as Turtle, in words a reader of the page can
    use; rdflib's message quotes the IRI, which may be a path on its author's disk."""
    text = str(exc)
    if "\\" in text and "valid URI" in text:
        return "turtle: an IRI contains a backslash (a Windows file path), which Turtle cannot write"
    if "valid URI" in text:
        return "turtle: an IRI holds characters that Turtle cannot write"
    return "turtle: " + _short(exc)[:140]


# UC1's rule for a file: IRI that carries a machine path, copied from
# use-cases/odp-extraction/extractbench/provenance.py (_TOP, _FILE_LOCAL, _FILE_URI;
# machine_path_iris without corpus roots). Site code does not import the use case,
# and the graphs' cache key in pages.yml lists pipeline files only: a change to UC1's
# file would not rebuild the graphs. A test holds the copies equal to UC1's.
_TOP = r"(?:home|users|root|tmp|mnt|var|opt|srv|media|private|runner|workspace|[a-z])"
# a file: IRI whose path starts like a local absolute path: a drive letter, a home or
# temp directory. file:///odp-reuse/..., the fixed base odpqual resolves relative IRIs to, passes.
_FILE_LOCAL = re.compile(r"(?i)^file:(?://[^/]*)?/+(?:[a-z](?::|%3a|\|)|"
                         + _TOP + r"/)")
_FILE_URI = re.compile(r"(?i)file:[^\s\"'<>(){}\[\],;]*")
MACHINE_PATH_IRI = "an IRI is a file: IRI that carries a local path"
MACHINE_PATH_TEXT = "a literal or an IRI holds a file: IRI that carries a local path"
MACHINE_PATH_PUBLISHED = "a file: IRI that carries a local path would be published"


def machine_path_iris(iris) -> list[str]:
    """The file: IRIs among ``iris`` that carry a local path, in their order. Such a
    path can name the account of the file's author."""
    return [str(i) for i in iris if _FILE_LOCAL.search(str(i))]


def machine_paths_in(text: str) -> list[str]:
    """The file: IRIs written anywhere in ``text`` that carry a local path (file: IRIs
    only: UC1's machine_paths_in also flags bare absolute paths)."""
    return machine_path_iris(_FILE_URI.findall(text))


def graph_iris(g: Graph) -> set[str]:
    """Every IRI of ``g``: subjects, predicates, objects and literal datatypes."""
    out: set[str] = set()
    for s, p, o in g:
        for t in (s, p, o, o.datatype if isinstance(o, Literal) else None):
            if isinstance(t, URIRef):
                out.add(str(t))
    return out


def _drawing(g: Graph, work: Path) -> tuple[dict | None, str]:
    """The canonical ontoink graph of a host or a pattern, or None and why it
    cannot be drawn: Turtle that cannot be written or read back whole, an email
    address in an IRI, a file: IRI that carries a local path, or a failure inside
    ontoink."""
    import site_rdf
    try:
        ttl = site_rdf.canonical_turtle(g)
        back = len(Graph().parse(data=ttl, format="turtle"))      # Turtle that reads back
    except Exception as exc:  # noqa: BLE001 - listed with its reason
        return None, _turtle_reason(exc)
    if back != len(g):                  # and holds every triple written
        return None, f"turtle: reads back as {back:,} triples, not {len(g):,}"
    if site_rdf.EMAIL.search(ttl):      # literals are scrubbed: the address is in an IRI
        return None, "an IRI contains an email address"
    if machine_path_iris(graph_iris(g)):      # UC1's rule, applied to every IRI (UC1 checks entities only)
        return None, MACHINE_PATH_IRI
    if machine_paths_in(ttl):           # the drawing holds the Turtle whole: write() would refuse it
        return None, MACHINE_PATH_TEXT
    try:
        return canonical_graph(graph_json(ttl, work, hierarchy_depth(g))), ""
    except Exception as exc:  # noqa: BLE001 - listed with its reason
        return None, "ontoink: " + _short(exc)


STAGING = ".graphs-staging"      # out/<STAGING>/: the new graphs and index until the build succeeds


def build(release: Path, zip_path: Path, out: Path, work: Path,
          max_total: int = 400_000_000, max_file: int = 8_000_000) -> dict:
    """Write ``out/graphs/hosts/<dataset>/<id>.json``, ``out/graphs/patterns/<stem>.json``
    and ``out/data/viewer.json``; returns the report.

    Stops (SystemExit) on: libexpat >= 2.11; a kept file or a vendored pattern's
    Turtle that does not parse; a pair whose reused-IRI count is not the release's
    n_reused_entities; a reused IRI neither drawn nor explained; a size limit; an
    email address or a file: IRI that carries a local path in a file to be written.
    A host or pattern that cannot be written as Turtle, holds such an address or
    IRI, or that ontoink cannot read is left out with its reason (_drawing).
    ``zip_path`` must be verified already (ensure_corpus_zip).

    Everything is written to ``out/.graphs-staging/`` and moved into place only
    when the build has succeeded: a build that stops leaves the previous graphs
    and index as they were (or none), never an index beside a partial graph tree."""
    check_expat()
    out = Path(out)
    stage = out / STAGING
    if stage.exists():                  # left by a build that was killed, or could not remove it
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        report = _build(Path(release), zip_path, out, stage, Path(work), max_total, max_file)
        _swap_in(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


# On Windows another process (an indexer, an antivirus) can hold a file or folder just
# written for a moment, and a rename fails with PermissionError (WinError 5)
RENAME_TRIES, RENAME_WAIT = 5, 0.2


def _retried(move):
    """``move()``'s result, tried again on PermissionError: RENAME_TRIES times in
    all, RENAME_WAIT seconds apart. The last failure is raised."""
    for i in range(RENAME_TRIES):
        try:
            return move()
        except PermissionError:
            if i == RENAME_TRIES - 1:
                raise
            time.sleep(RENAME_WAIT)


def _swap_in(stage: Path, out: Path) -> None:
    """Move the staged graphs and index into ``out``. The old index goes first and
    the new one comes last, so no index ever stands beside graphs it was not built with."""
    index, graphs = out / "data" / "viewer.json", out / "graphs"
    _retried(lambda: index.unlink(missing_ok=True))
    if graphs.exists():
        _retried(lambda: graphs.rename(stage / "old"))      # removed with the staging folder
    if (stage / "graphs").exists():
        _retried(lambda: (stage / "graphs").rename(graphs))
    index.parent.mkdir(parents=True, exist_ok=True)
    _retried(lambda: (stage / "data" / "viewer.json").replace(index))
    # the new set is in place: a staging folder that cannot be removed now (a Windows
    # lock) does not fail the build, and the next build removes it first
    shutil.rmtree(stage, ignore_errors=True)


def _build(release: Path, zip_path: Path, out: Path, stage: Path, work: Path,
           max_total: int, max_file: int) -> dict:
    """build() itself: reads the patterns' Turtle from ``out`` and writes the
    graphs and the index to ``stage``, in the layout they have in ``out``."""
    from rdflib import Graph

    import site_rdf
    import site_stats
    from odpqual.entities import parse_graph_format
    work.mkdir(parents=True, exist_ok=True)
    entries, licence_left = host_entries(release)
    views = {ds: read_csv(release / "views" / f"{ds}-reuse" / "pairs.csv") for ds in HOST_SOURCES}
    rows_of: dict[str, list[dict]] = defaultdict(list)
    for ds in HOST_SOURCES:
        for r in views[ds]:
            rows_of[f"{ds}/{r['ontology_id']}"].append(r)
    corpus = extract_hosts(zip_path, entries, work)
    total = 0

    def write(rel: str, obj) -> None:
        nonlocal total
        data = dump(obj)
        text = data.decode("utf-8")
        if site_rdf.EMAIL.search(text):          # the last guards before publishing
            raise SystemExit(f"{rel}: an email address would be published")
        if machine_paths_in(text):               # not quoted: the IRI names a third party's disk
            raise SystemExit(f"{rel}: {MACHINE_PATH_PUBLISHED}")
        if len(data) > max_file:
            raise SystemExit(f"{rel}: {len(data):,} bytes, over the per-file limit of {max_file:,}")
        total += len(data)
        if total > max_total:
            raise SystemExit(f"graphs: {total:,} bytes, over the total limit of {max_total:,}")
        f = stage / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)

    def shown(e: dict) -> dict:
        return {k: e[k] for k in ("dataset", "id", "source_url", "repository", "licence", "entities", "triples")}

    ontologies, left_out, unexplained = {}, [], []
    n_iris = n_not_drawn = n_some = n_none = 0
    for e in licence_left:
        ontologies[e["key"]] = dict(shown(e), format="", graph=None, left_out=e["reason"], patterns=[])
        left_out.append({"key": e["key"], "reason": e["reason"]})
    for e in entries:
        key = e["key"]
        sets, imports = reuse_sets(corpus, e)
        rows = sorted(rows_of.get(key, []), key=lambda r: r["pattern"])
        want = {r["pattern"]: _num(r["n_reused_entities"]) for r in rows}
        for pat in sorted(set(want) | set(sets)):
            got = len(sets.get(pat, []))
            if got != want.get(pat, 0):
                raise SystemExit(f"{key} {pat}: {got} reused IRIs here, {want.get(pat, 0)} in the release "
                                 "(n_reused_entities)")
        g, fmt, err = parse_graph_format(corpus / e["path"], name=e["path"])
        if g is None:
            raise SystemExit(f"{key}: a kept file that does not parse: {err}")
        site_rdf.scrub_emails(g)
        site_rdf.rename_bad_prefixes(g)
        graph, reason = _drawing(g, work / "g")
        drawn = drawn_iris(graph) if graph else set()
        patterns = []
        for r in rows:
            pat, iris, nd = r["pattern"], sets.get(r["pattern"], []), []
            for iri in (iris if graph else []):
                if iri in drawn:
                    continue
                why = not_drawn_reason(g, iri)
                if why not in NOT_DRAWN_OK:
                    unexplained.append(f"{key}: {iri} (pattern {pat})")
                nd.append({"iri": iri, "reason": why})
            n_iris += len(iris)
            n_not_drawn += len(nd)
            patterns.append({"pattern": pat, "coverage_pct": float(r.get("coverage_pct") or 0),
                             "complete": str(r.get("complete_reuse", "")).strip().lower() in ("1", "true"),
                             "imports": bool(imports.get(pat)), "iris": iris, "not_drawn": nd})
        rel = f"graphs/hosts/{e['dataset']}/{e['id']}.json" if graph else None
        if graph:
            write(rel, graph)
            reused = {i for p in patterns for i in p["iris"]}
            missed = {nd["iri"] for p in patterns for nd in p["not_drawn"]}
            n_some += bool(missed)                      # at least one reused IRI not drawn
            n_none += bool(reused) and missed == reused  # none drawn
        else:
            left_out.append({"key": key, "reason": reason})
        ontologies[key] = dict(shown(e), format=fmt, graph=rel, left_out=reason, patterns=patterns)

    if unexplained:      # every host checked first, so one run names them all
        raise SystemExit(f"{len(unexplained)} reused IRIs are neither drawn nor explained:\n  "
                         + "\n  ".join(unexplained[:50])
                         + (f"\n  ... and {len(unexplained) - 50} more" if len(unexplained) > 50 else ""))
    libraries = site_stats.pattern_libraries(read_csv(release / "evidence" / "pairs_evidence.csv"),
                                             read_csv(release / "evidence" / "catalogue.csv"))
    stems = sorted({r["pattern"] for ds in HOST_SOURCES for r in views[ds]})
    entities = pattern_entities(views)
    patterns_index = {}
    for stem in stems:
        users = {ds: len({r["ontology_id"] for r in views[ds] if r["pattern"] == stem}) for ds in HOST_SOURCES}
        n_ent = entities[stem]
        # without a Turtle copy, the site has no copy of the pattern at all, or an RDF/XML
        # copy that gen_site.ship_patterns could not read or write as Turtle
        src, rel, reason = out / "patterns" / f"{stem}.ttl", None, NO_COPY_REASON
        if src.is_file():
            try:
                pg = Graph().parse(src, format="turtle")
            except Exception as exc:  # noqa: BLE001 - one line, as for a kept file
                raise SystemExit(f"pattern/{stem}: {src.name} does not parse: {_short(exc)}")
            site_rdf.scrub_emails(pg)
            site_rdf.rename_bad_prefixes(pg)
            graph, reason = _drawing(pg, work / "g")
            if graph:
                rel = f"graphs/patterns/{stem}.json"
                write(rel, graph)
        if not rel:
            left_out.append({"key": f"pattern/{stem}", "reason": reason})
        # left_out: '' when drawn, else the reason, which the viewer shows as it does for an ontology
        patterns_index[stem] = {"library": libraries.get(stem, site_stats.NOT_CATALOGUED), "entities": n_ent,
                                "github": users["github"], "noOBO": users["noOBO"], "graph": rel,
                                "left_out": reason}

    report = {"hosts": len(entries) + len(licence_left),
              "graphs": sum(1 for o in ontologies.values() if o["graph"]),
              "pattern_graphs": sum(1 for p in patterns_index.values() if p["graph"]),
              "left_out": sorted(left_out, key=lambda r: r["key"]),
              "iris": n_iris, "not_drawn": n_not_drawn,
              # drawn ontologies with at least one reused IRI not drawn, and with none drawn
              "graphs_some_not_drawn": n_some, "graphs_none_drawn": n_none, "bytes": total}
    viewer = {"version": site_stats.release_version(release), "emails_removed": True,
              "ontologies": dict(sorted(ontologies.items())), "patterns": patterns_index, "report": report}
    index = dump(viewer)
    if site_rdf.EMAIL.search(index.decode("utf-8")):
        raise SystemExit("data/viewer.json: an email address would be published (a reused IRI holds one)")
    if machine_paths_in(index.decode("utf-8")):
        raise SystemExit(f"data/viewer.json: {MACHINE_PATH_PUBLISHED}")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    (stage / "data" / "viewer.json").write_bytes(index)
    return report


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("md5", help="print md5=<hex> of the release's corpus.zip (for $GITHUB_OUTPUT)")
    m.add_argument("--release", type=Path, default=Path("release-iri"))
    m.add_argument("--user-agent", default=None,
                   help="User-Agent for Zenodo (default: this project's client, as CI sends it)")
    bd = sub.add_parser("build", help="build docs/graphs/ and docs/data/viewer.json")
    bd.add_argument("--release", type=Path, default=Path("release-iri"))
    src = bd.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", type=Path, help="folder for corpus-<md5>.zip (downloaded and checked)")
    src.add_argument("--zip", type=Path, help="a corpus.zip already on disk (local runs, tests)")
    bd.add_argument("--out", type=Path, default=Path("docs"))
    bd.add_argument("--work", type=Path, default=Path(".cache/site-graphs"))
    bd.add_argument("--user-agent", default=None,
                    help="User-Agent for Zenodo (default: this project's client, as CI sends it)")
    a = ap.parse_args(argv)
    headers = {"User-Agent": a.user_agent} if a.user_agent else None
    if a.cmd == "md5":
        _record, entry = corpus_entry(a.release, headers=headers)
        print(f"md5={entry['md5']}")
    elif a.cmd == "build":
        os.environ["ONTOINK_REASONER"] = "none"
        zp = a.zip or ensure_corpus_zip(a.release, a.cache, headers=headers)
        report = build(a.release, zp, a.out, a.work)
        print(f"[OK] {report['graphs']} of {report['hosts']} ontologies drawn, "
              f"{report['pattern_graphs']} patterns; {report['iris']:,} reused IRIs, "
              f"{report['not_drawn']:,} not drawn (with their reason); {report['bytes']:,} bytes")
        print(f"     not drawn: some reused IRIs in {report['graphs_some_not_drawn']} of the "
              f"{report['graphs']} drawn ontologies, all of them in {report['graphs_none_drawn']}")
        for r in report["left_out"]:
            print(f"     left out: {r['key']}: {r['reason']}")
        if (a.out / STAGING).exists():      # the new set is in place; the folder may hold the old one
            print(f"     note: {(a.out / STAGING).as_posix()} could not be removed; the next build removes it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
