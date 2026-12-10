#!/usr/bin/env python3
"""
pattern_files.py -- which library file is a searched pattern's file.

The harvester searches GitHub for a pattern's IRI and attaches "the pattern's
file" to every ontology it finds. Up to v1.4.0 that file was the shortest-path
library file whose TEXT CONTAINED the IRI, so a file that imports or mentions a
pattern could stand in for it: the ODPA example AgentRole/ex1.owl, which imports
agentrole.owl, was attached as "agentrole", Bag/bag.owl as "collectionentity" and
"cpannotationschema" (it imports both), and 284 of the 893 released GitHub pairs
of v1.4.0 were measured on such a substitute.

The rule here: a pattern's file is a library file that DECLARES the searched IRI
as its ontology IRI -- the subject of ``rdf:type owl:Ontology``, or that
subject's ``owl:versionIRI`` -- compared after normalisation (``norm_iri``:
scheme, a leading ``www.``, host case and a trailing ``#`` or ``/`` ignored).

  * RDF/XML and Turtle are read with rdflib, trying formats in the order
    ``pipeline/odpqual/entities.py::parse_graph`` uses, so "rdflib can parse it"
    means what it means to the quality gate.
  * A file rdflib cannot read is matched by regex: OWL/XML (the ``ontologyIRI``
    attribute of the ``Ontology`` element) and OWL functional syntax
    (``Ontology(<...>``). Such a file is still attached when it is the pattern's
    only file; the gate then records it as unparsable, which is the truth.
  * Several files declaring the IRI (18 identical copies of
    cpannotationschema.owl, say): prefer one rdflib can parse, then one whose
    folder is named after the pattern label, then the shortest path.
  * No file declares the IRI: nothing is attached.

Only files with the suffixes the gate reads from ``patterns/`` are indexed, so
every attached file is one the gate sees.

The same reading of declarations builds the quality gate's pattern-IRI catalogue,
``pipeline/odpqual/pattern_catalogue.csv``: every IRI that a file of a pattern
library, or a pattern file attached to a Paper & Repository or DOS-DP entry of
the corpus, declares as its ontology IRI (rule G2(a) of the gate drops an
ontology that declares one of them as its own). The catalogue belongs to the
gate and is regenerated only for a major version, from pinned sources:
GitHub attachments are not read (each quarterly harvest copies them from the
library's HEAD), ``n_library_files`` counts library files only, and
``pattern_catalogue_sources.csv`` beside it records each source's version and a
digest of the files read.

Command line:

    # a CSV of what the old rule and this rule choose for a search set
    python pattern_files.py compare --library ../odpa/patterns-repository \\
        --iris report/retrieved_patterns.csv --out choices.csv

    # the gate's catalogue and its sources (a version for every source: a
    # library's commit is read from its .git when it is a clone)
    python pattern_files.py catalogue --library ODPA=../odpa/patterns-repository \\
        --library MANCHESTER=../manchester --library DOSDP=../dos-dp \\
        --library ISODP=../Industrial-Standard-Ontology-Design-Patterns \\
        --version "ODPA=commit <sha>" --version "MANCHESTER=<what is known>" \\
        --version "DOSDP=<what is known>" --version "attached=corpus v<version>" \\
        --corpus ../corpus --out ../pipeline/odpqual/pattern_catalogue.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import sys
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

# The suffixes pipeline/odpqual/gate.py reads from an ontology's patterns/ folder.
PATTERN_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")

RX_OWLXML_ONTOLOGY = re.compile(r"<(?:[\w.\-]+:)?Ontology\b([^>]*)>", re.S)
RX_OWLXML_ATTR = re.compile(r"""\b(?:[\w.\-]+:)?(ontologyIRI|versionIRI)\s*=\s*["']([^"']+)["']""")
RX_FUNCTIONAL = re.compile(r"\bOntology\(\s*<([^>\s]+)>(?:\s*<([^>\s]+)>)?")


def norm_iri(iri: str) -> str:
    """Scheme-, ``www.``-, host-case- and trailing-``#``/``/``-insensitive form."""
    s = (iri or "").strip()
    s = re.sub(r"^https?://", "", s, flags=re.I)
    host, sep, rest = s.partition("/")
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    return (host + sep + rest).rstrip("#/")


def _is_web_iri(iri: str) -> bool:
    return iri.lower().startswith(("http://", "https://"))


def _rdflib_formats(path: Path) -> tuple[str, ...]:
    # Same order as odpqual.entities.parse_graph.
    return {
        ".ttl": ("turtle", "xml", "n3"),
        ".n3": ("n3", "turtle", "xml"),
        ".nt": ("nt", "turtle"),
        ".trig": ("trig", "turtle"),
        ".jsonld": ("json-ld",),
    }.get(path.suffix.lower(), ("xml", "turtle", "n3", "nt"))


def _rdflib_declared(path: Path) -> Optional[list[str]]:
    """Ontology IRIs and their version IRIs, or None if rdflib cannot parse it."""
    from rdflib import OWL, RDF, Graph, URIRef
    logging.getLogger("rdflib").setLevel(logging.ERROR)
    for fmt in _rdflib_formats(path):
        g = Graph()
        try:
            with warnings.catch_warnings():
                # rdflib's own n3 parser trips its Dataset.default_context deprecation
                warnings.simplefilter("ignore", DeprecationWarning)
                g.parse(path.as_posix(), format=fmt)
        except Exception:  # noqa: BLE001 - any parser failure means "try the next format"
            continue
        out = []
        for s in g.subjects(RDF.type, OWL.Ontology):
            if isinstance(s, URIRef):
                out.append(str(s))
                out += [str(v) for v in g.objects(s, OWL.versionIRI) if isinstance(v, URIRef)]
        return out
    return None


def _regex_declared(text: str) -> list[str]:
    """OWL/XML and functional-syntax ontology (and version) IRIs."""
    out = []
    for attrs in RX_OWLXML_ONTOLOGY.findall(text):
        out += [v for _k, v in RX_OWLXML_ATTR.findall(attrs)]
    for iri, version in RX_FUNCTIONAL.findall(text):
        out += [iri] + ([version] if version else [])
    return out


@lru_cache(maxsize=None)
def read_declared_iris(path: Path) -> tuple[tuple[str, ...], bool]:
    """(the IRIs ``path`` declares as its ontology, whether rdflib parsed it).

    Only http(s) IRIs are returned: a ``file:`` or ``urn:`` IRI (every DOS-DP
    file declares ``urn:unnamed:ontology#ont1``) is not one a search can name.
    """
    path = Path(path)
    iris = _rdflib_declared(path)
    parsed = iris is not None
    if not iris:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        iris = (iris or []) + _regex_declared(text)
    seen: dict[str, None] = {}
    for i in iris:
        i = i.strip()
        if _is_web_iri(i):
            seen.setdefault(i, None)
    return tuple(seen), parsed


def build_library_index(library_dirs: Iterable) -> dict[str, list[Path]]:
    """{normalised declared IRI: [library files declaring it]} over the libraries.

    ``.git`` folders are skipped. Paths are ``<library dir>/<relative path>``.
    """
    index: dict[str, list[Path]] = {}
    for root in library_dirs:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if ".git" in p.relative_to(root).parts:
                continue
            if not (p.is_file() and p.suffix.lower() in PATTERN_SUFFIXES):
                continue
            for iri in read_declared_iris(p)[0]:
                paths = index.setdefault(norm_iri(iri), [])
                if p not in paths:
                    paths.append(p)
    return index


def _label_key(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", (s or "").casefold())


def select_pattern_file(index: dict[str, list[Path]], pattern_iri: str,
                        label: str) -> Optional[Path]:
    """The library file to attach for ``pattern_iri``, or None if no file declares it.

    Among several files declaring the IRI: one rdflib can parse, then one whose
    folder is named after ``label`` (case and punctuation ignored, so "agentrole"
    matches AgentRole/), then the shortest path.
    """
    cands = index.get(norm_iri(pattern_iri), [])
    if not cands:
        return None
    lab = _label_key(label)

    def key(p: Path):
        return (not read_declared_iris(p)[1],
                not (lab and _label_key(p.parent.name) == lab),
                len(p.as_posix()), p.as_posix())

    return min(cands, key=key)


# ------------------------------------------------------- the gate's catalogue

CATALOGUE_COLUMNS = ("norm_iri", "iri", "pattern", "source", "file", "n_library_files")
SOURCES_COLUMNS = ("source", "version", "files", "n_files", "files_sha256", "n_iris")

# The corpus portions whose attached pattern files the catalogue reads: Paper &
# Repository (patterns from papers, in no library) and DOS-DP. A GitHub
# attachment is a copy of a library file that each quarterly harvest takes from
# the library's HEAD: reading them would let a harvest change the catalogue,
# which is pinned with the gate. The gate still reads a host's OWN attachments
# (gate.pattern_declared), so a host declaring the IRI of a pattern added to the
# library later is still caught.
ATTACHED_DATASETS = ("noOBO", "OBO")


def _catalogue_files(libraries: dict, corpus: Optional[Path],
                     excluded_owners: Iterable[str],
                     datasets: Iterable[str] = ATTACHED_DATASETS) -> list[tuple[int, str, str, Path]]:
    """(priority, source, relative name, path) of every file the catalogue reads:
    library files first, then the pattern files attached in ``datasets``."""
    files = []
    for lib, root in libraries.items():
        root = Path(root)
        for p in sorted(root.rglob("*")):
            if ".git" in p.relative_to(root).parts:
                continue
            if p.is_file() and p.suffix.lower() in PATTERN_SUFFIXES:
                files.append((0, lib, f"{lib}/{p.relative_to(root).as_posix()}", p))
    if corpus is not None:
        corpus = Path(corpus)
        excluded = {o.casefold() for o in excluded_owners}
        for ds in datasets:
            for pdir in sorted((corpus / ds).glob("*/patterns")):
                oid = pdir.parent.name
                if not pdir.is_dir() or (ds == "github" and oid.split("_", 1)[0].casefold() in excluded):
                    continue
                for p in sorted(pdir.iterdir()):
                    if p.is_file() and p.suffix.lower() in PATTERN_SUFFIXES:
                        files.append((1, "attached", f"corpus/{p.relative_to(corpus).as_posix()}", p))
    return files


def build_catalogue(libraries: dict, corpus: Optional[Path] = None,
                    excluded_owners: Iterable[str] = (),
                    datasets: Iterable[str] = ATTACHED_DATASETS) -> list[dict]:
    """One row per normalised IRI that a pattern file declares as its ontology IRI.

    ``libraries`` maps a library name to its directory. ``corpus`` is a corpus
    root with ``<dataset>/<ontology_id>/patterns/`` folders; the files attached
    in ``datasets`` are read too (Paper & Repo patterns come from papers, not
    from a library; see ATTACHED_DATASETS), except those of GitHub owners in
    ``excluded_owners`` should ``datasets`` name github. A row names one file
    declaring the IRI (a library file before an attached copy, then one rdflib
    can parse, then the shortest path); ``pattern`` is that file's stem and
    ``n_library_files`` counts the library files declaring the IRI (0 for a
    pattern that only an attached file declares). Paths are relative.
    """
    by_content: dict[str, tuple[tuple[str, ...], bool]] = {}
    entries: dict[str, dict] = {}
    for prio, source, name, p in _catalogue_files(libraries, corpus, excluded_owners, datasets):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h not in by_content:            # 5,600 attachments, ~150 distinct files
            by_content[h] = read_declared_iris(p)
        iris, parsed = by_content[h]
        for iri in iris:
            e = entries.setdefault(norm_iri(iri), {"spellings": Counter(), "files": {}})
            e["spellings"][iri] += 1
            e["files"][name] = (prio, not parsed, len(name), name, source, p.stem)
    rows = []
    for n in sorted(entries):
        e = entries[n]
        _prio, _unparsed, _len, name, source, stem = min(e["files"].values())
        iri = min(e["spellings"].items(), key=lambda kv: (-kv[1], kv[0]))[0]
        rows.append({"norm_iri": n, "iri": iri, "pattern": stem, "source": source,
                     "file": name,
                     "n_library_files": sum(1 for f in e["files"].values() if f[0] == 0)})
    return rows


def git_head(root) -> str:
    """The commit a git clone's HEAD points at, read from its .git text files
    (nothing is run); "" when ``root`` is not a clone."""
    g = Path(root) / ".git"
    try:
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not head.startswith("ref: "):
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else ""
    ref = head[5:].strip()
    try:
        return (g / ref).read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        for line in (g / "packed-refs").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    except OSError:
        pass
    return ""


def catalogue_sources(libraries: dict, corpus: Optional[Path], rows: list[dict],
                      versions: Optional[dict] = None, excluded_owners: Iterable[str] = (),
                      datasets: Iterable[str] = ATTACHED_DATASETS) -> list[dict]:
    """One row per source of the catalogue ``rows`` (each library, then
    "attached" when a corpus is read): its ``version`` (``versions[source]``,
    else the commit of a git clone, else ""), the prefix of the catalogue's
    ``file`` column its files lie under, how many files were read, the sha256 of
    their sorted "<name>\\t<sha256>" lines (names relative, so the digest does
    not depend on where the files are) and how many IRIs it names."""
    versions = versions or {}
    datasets = tuple(datasets)
    read: dict[str, list[tuple[str, Path]]] = {}
    for _prio, source, name, p in _catalogue_files(libraries, corpus, excluded_owners, datasets):
        read.setdefault(source, []).append((name, p))
    n_iris = Counter(r["source"] for r in rows)
    out = []
    for source in list(libraries) + (["attached"] if corpus is not None else []):
        h = hashlib.sha256()
        items = sorted(read.get(source, []))
        for name, p in items:
            h.update(f"{name}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode("utf-8"))
        version = versions.get(source, "")
        if not version and source in libraries and git_head(libraries[source]):
            version = f"commit {git_head(libraries[source])}"
        out.append({"source": source, "version": version,
                    "files": source if source in libraries
                    else ", ".join(f"corpus/{d}" for d in datasets),
                    "n_files": len(items), "files_sha256": h.hexdigest(),
                    "n_iris": n_iris.get(source, 0)})
    return out


def write_sources(rows: list[dict], out: Path) -> int:
    """Write the sources CSV (LF line endings, in the order given)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SOURCES_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_catalogue(rows: list[dict], out: Path) -> int:
    """Write the catalogue CSV (LF line endings, sorted by norm_iri); return its row count."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CATALOGUE_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["norm_iri"]))
    return len(rows)


# ------------------------------------------------------------------ comparison

def old_rule_choice(texts: list[tuple[Path, str]], pattern_iri: str) -> Optional[Path]:
    """The v1.4.0 rule, for comparison only: shortest .owl/.ttl path whose text
    contains the IRI (build_github_dataset.py up to v1.4.0, lines 88-91, 176-178)."""
    hits = [p for p, t in texts if pattern_iri and pattern_iri in t]
    return sorted(hits, key=lambda p: (len(str(p)), p.name))[0] if hits else None


def read_texts(root: Path) -> list[tuple[Path, str]]:
    out = []
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in (".owl", ".ttl"):
            try:
                out.append((p, p.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                pass
    return out


def derive_label(iri: str) -> str:
    """The pattern label the finder gives an IRI (odp_multi_source_finder.py)."""
    last = iri.rstrip("/").split("/")[-1]
    return re.sub(r"\.owl$", "", last, flags=re.I)


def read_iris(path: Path) -> list[str]:
    """The pattern_iri column of a search-set CSV (retrieved_patterns.csv or
    pattern_sets.csv), in file order."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return [r["pattern_iri"].strip() for r in csv.DictReader(fh) if r.get("pattern_iri", "").strip()]


def compare(library: Path, iris: list[str], out: Path) -> dict:
    index = build_library_index([library])
    texts = read_texts(library)
    rows, none = [], 0
    for iri in iris:
        label = derive_label(iri)
        old = old_rule_choice(texts, iri)
        new = select_pattern_file(index, iri, label)
        cands = index.get(norm_iri(iri), [])
        none += new is None
        rel = (lambda p: "" if p is None else p.relative_to(library).as_posix())
        rows.append({
            "pattern_iri": iri, "label": label,
            "old_file": rel(old), "new_file": rel(new),
            "same": int(old is not None and new is not None and old == new),
            "n_declaring_files": len(cands),
            "new_file_parses": "" if new is None else int(read_declared_iris(new)[1]),
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["pattern_iri"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return {"iris": len(rows), "resolve_to_no_file": none,
            "changed": sum(1 for r in rows if r["old_file"] != r["new_file"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="old vs new attachment for a search set")
    c.add_argument("--library", required=True, type=Path)
    c.add_argument("--iris", required=True, type=Path, nargs="+",
                   help="search-set CSVs with a pattern_iri column")
    c.add_argument("--out", required=True, type=Path)
    k = sub.add_parser("catalogue", help="the quality gate's pattern-IRI catalogue")
    k.add_argument("--library", required=True, action="append", metavar="NAME=DIR",
                   help="a pattern library; repeat for each")
    k.add_argument("--corpus", type=Path, default=None,
                   help="corpus root with <dataset>/<id>/patterns/ folders")
    k.add_argument("--attached-datasets", nargs="+", default=list(ATTACHED_DATASETS),
                   help="corpus portions whose attached files are read (default: %(default)s)")
    k.add_argument("--excluded-owners", type=Path, default=None,
                   help="CSV with an owner column (excluded_owners.csv); only "
                        "matters if --attached-datasets names github")
    k.add_argument("--version", action="append", default=[], metavar="NAME=TEXT",
                   help="what pins a source: 'commit <sha>', a retrieval date ... "
                        "(a git clone's commit is read when not given); every "
                        "source needs one, 'attached' included")
    k.add_argument("--out", required=True, type=Path)
    k.add_argument("--sources-out", type=Path, default=None,
                   help="default: <out>'s folder, pattern_catalogue_sources.csv")
    a = ap.parse_args(argv)
    if a.cmd == "catalogue":
        libraries = {n: Path(d) for n, d in (s.split("=", 1) for s in a.library)}
        owners = []
        if a.excluded_owners:
            with a.excluded_owners.open(encoding="utf-8", newline="") as fh:
                owners = [r["owner"].strip() for r in csv.DictReader(fh) if r.get("owner", "").strip()]
        rows = build_catalogue(libraries, a.corpus, owners, a.attached_datasets)
        versions = dict(s.split("=", 1) for s in a.version)
        sources = catalogue_sources(libraries, a.corpus, rows, versions, owners, a.attached_datasets)
        unpinned = [s["source"] for s in sources if not s["version"].strip()]
        if unpinned:
            raise SystemExit("no version for " + ", ".join(unpinned)
                             + ": give --version NAME=TEXT (nothing written)")
        side = a.sources_out or a.out.with_name("pattern_catalogue_sources.csv")
        print(f"{write_catalogue(rows, a.out)} IRIs -> {a.out}")
        print(f"{write_sources(sources, side)} sources -> {side}")
        print(dict(Counter(r["source"] for r in rows)))
        return 0
    iris: dict[str, None] = {}
    for f in a.iris:
        for i in read_iris(f):
            iris.setdefault(i, None)
    print(compare(a.library, list(iris), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
