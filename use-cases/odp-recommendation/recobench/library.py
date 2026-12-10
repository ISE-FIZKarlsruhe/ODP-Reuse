"""
recobench.library
=================

The pattern libraries, as UC2 needs them:

* ``index_library``  -- every RDF file of every library with its declared
  ``owl:Ontology`` IRIs, its gate WIDE entity set and its documentation tokens
  (cached by content hash, so a re-run does not re-parse ~700 files).
* ``pattern_mask``   -- the pattern vocabulary to mask in ontology features:
  the entity IRIs of all library files and attached pattern files, and the
  namespaces of the patterns' own ontology IRIs (the files' declared IRIs and
  the gate's pattern catalogue). Never a library's whole domain: the gate's
  ``PATTERN_LIBRARY_NAMESPACES`` also hold ontologies that are not patterns
  (Framester, dilemmas ... on ontologydesignpatterns.org), whose hosts would
  lose their own vocabulary.
* ``resolve_stem``   -- which file documents a released pattern stem, by one
  rule for both datasets (review D-5): the library file that declares the
  pattern's IRI as its ontology IRI (any library; the release builder's
  ``select_pattern_file`` decides between copies), otherwise the attached
  file. The pattern's IRI is the searched IRI (the harvest search sets, GitHub)
  or, for a stem nobody searched (the curated Paper & Repository patterns), the
  ontology IRI its attached files declare -- never its label, and never a file
  that merely mentions the IRI (the v1.4.0 GitHub builder attached the
  shortest-path file whose text contained it, so ``agentrole.owl`` in many
  corpus folders was really the ODPA example ``ex1.owl``).
* ``pattern_document`` -- the text of that file (labels, comments, local
  names, annotation literals) plus the ODPA submission page (intent,
  competency questions, consequences, scenarios, elements) when there is one.
* ``categorize``     -- content ODP or not, from the library's own scheme:
  ODPA puts content patterns under ``/cp/owl/`` and the reference ontologies
  they are extracted from (DUL, DOLCE-Zero, IOLite ...) under ``/ont/``,
  annotation schemas under ``/schemas/``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .core import _localname, tokenize
from .features import (PatternMask, is_builtin, mask_form,  # noqa: F401 (re-exported)
                       odpqual_entities, parser_fingerprint)

log = logging.getLogger("recobench.library")

RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt")
MAX_FILE_BYTES = 30_000_000



def odpqual_gate():
    """The gate module (``pipeline/odpqual/gate.py``)."""
    odpqual_entities()                     # puts pipeline/ on sys.path if needed
    from odpqual import gate  # type: ignore
    return gate


# The gate's namespaces of the four pattern libraries, imported, not copied (a
# copy here kept the IS-ODP namespace of v1.4.0, hsu-hh.de, after the gate had
# corrected it). Diagnostics only: the mask never uses a whole library domain.
GATE_NAMESPACES: tuple[str, ...] = tuple(odpqual_gate().PATTERN_LIBRARY_NAMESPACES)

# Declared ontology IRIs too generic to serve as a pattern namespace.
_GENERIC_NAMESPACES = {"http://purl.obolibrary.org/obo", "http://www.w3.org",
                       "http://example.org", "http://www.semanticweb.org"}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def sanitize_label(label: str) -> str:
    """Exactly MultiSource/build_github_dataset.py::sanitize_label."""
    s = (label or "").strip().replace("/", "_").replace("\\", "_")
    s = re.sub(r"[^A-Za-z0-9._+\-]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_.")
    return s or "unknown"


def norm_iri(iri: str) -> str:
    """Scheme-, www- and trailing-separator-insensitive form of an IRI."""
    s = (iri or "").strip().rstrip("/#")
    s = re.sub(r"^https?://", "", s, flags=re.I)
    s = re.sub(r"^www\.", "", s, flags=re.I)
    return s.lower()


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _strip_suffixes(s: str) -> str:
    for suf in ("pattern", "odp"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[: -len(suf)]
    return s


def name_matches(stem: str, iri: str) -> bool:
    """Does the last segment of ``iri`` name the pattern ``stem``? A diagnostic
    only: ``resolve_stem`` decides by declared IRI, never by a name (D-5)."""
    seg = re.split(r"[/#]", (iri or "").strip().rstrip("/#"))[-1]
    seg = re.sub(r"\.(owl|ttl|rdf|xml)$", "", seg, flags=re.I)
    a, b = _norm_name(stem), _norm_name(seg)
    if not a or not b:
        return False
    return a == b or _strip_suffixes(a) == _strip_suffixes(b)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# library index
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class LibraryFile:
    library: str
    relpath: str
    sha256: str
    declared_iris: tuple
    entities: frozenset
    tokens: frozenset
    parsed: bool = True

    @property
    def folder(self) -> str:
        parts = self.relpath.split("/")
        return parts[-2] if len(parts) > 1 else ""


def _parse_file(path: Path) -> dict:
    """declared IRIs, WIDE entities (no built-ins) and documentation tokens."""
    ents = odpqual_entities()
    from rdflib import Literal, URIRef
    g, err = ents.parse_graph(path)
    if g is None:
        return {"declared": [], "entities": [], "tokens": [], "parsed": False}
    declared = ents.declared_ontology_iris(g)
    toks: set[str] = set()
    for s, p, o in g:
        if isinstance(s, URIRef) and not is_builtin(str(s)):
            toks |= tokenize(_localname(str(s)))
        if isinstance(o, Literal):
            toks |= tokenize(str(o))
        elif isinstance(o, URIRef) and not is_builtin(str(o)) \
                and not ents.is_annotation_predicate(p):
            toks |= tokenize(_localname(str(o)))
    stripped, _ = ents.strip_annotations(g)
    entities = sorted(e for e in ents.collect_entities(stripped, wide=True)
                      if not is_builtin(e))
    return {"declared": declared, "entities": entities, "tokens": sorted(toks),
            "parsed": True}


_PARSED_BY_SHA: dict[str, dict] = {}


def parsed_file(path: Path | str) -> tuple[str, dict]:
    """(sha256, parse result) of a file, parsed once per content hash per process."""
    p = Path(path)
    sha = _sha256(p)
    d = _PARSED_BY_SHA.get(sha)
    if d is None:
        d = _PARSED_BY_SHA[sha] = _parse_file(p)
    return sha, d


def parse_cached(paths: Iterable[Path | str], cache_path: Path | str | None = None
                 ) -> list[tuple[str, dict]]:
    """``parsed_file`` for many files (the attached pattern files of a
    population), the parse results kept by content hash in ``cache_path`` with
    the parser fingerprint, as ``index_library`` keeps its own."""
    parser = parser_fingerprint()
    cpath = Path(cache_path) if cache_path else None
    stored: dict[str, dict] = {}
    if cpath and cpath.is_file():
        try:
            blob = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(blob, dict) and blob.get("parser") == parser:
                stored = blob.get("entries", {})
        except (ValueError, OSError):
            stored = {}
    for sha, d in stored.items():
        _PARSED_BY_SHA.setdefault(sha, d)
    out = [parsed_file(p) for p in paths]
    new = {sha: d for sha, d in out if sha not in stored}
    if cpath and new:
        stored.update(new)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps({"parser": parser, "entries": stored}), encoding="utf-8")
        tmp.replace(cpath)
    return out


def index_library(roots: dict[str, Path | str], cache_path: Path | str | None = None
                  ) -> list[LibraryFile]:
    """All RDF files of all libraries, sorted by (library, relpath).

    The cache maps content hashes to parse results and records the parser
    fingerprint (``features.parser_fingerprint``); a cache written by another
    parser or extractor is ignored, not reused.
    """
    cache: dict[str, dict] = {}
    parser = parser_fingerprint()
    cpath = Path(cache_path) if cache_path else None
    if cpath and cpath.is_file():
        try:
            blob = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(blob, dict) and blob.get("parser") == parser:
                cache = blob.get("entries", {})
        except (ValueError, OSError):
            cache = {}
    dirty = False
    out: list[LibraryFile] = []
    for lib in sorted(roots):
        root = Path(roots[lib])
        if not root.is_dir():
            raise FileNotFoundError(f"pattern library {lib}: {root} is not a directory")
        # ordered by the relpath string (code points), the same on every
        # platform: Path objects sort case-folded on Windows and per component
        paths = sorted((p for p in root.rglob("*")
                        if p.is_file() and p.suffix.lower() in RDF_SUFFIXES
                        and ".git" not in p.relative_to(root).parts),
                       key=lambda p: p.relative_to(root).as_posix())
        for p in paths:
            if p.stat().st_size > MAX_FILE_BYTES:
                log.warning("skipping large library file %s", p)
                continue
            sha = _sha256(p)
            d = cache.get(sha)
            if d is None:
                d = _parse_file(p)
                cache[sha] = d
                dirty = True
            _PARSED_BY_SHA.setdefault(sha, d)
            out.append(LibraryFile(lib, p.relative_to(root).as_posix(), sha,
                                   tuple(d["declared"]), frozenset(d["entities"]),
                                   frozenset(d["tokens"]), d["parsed"]))
    if cpath and dirty:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps({"parser": parser, "entries": cache}), encoding="utf-8")
        tmp.replace(cpath)
    log.info("pattern libraries %s: %d RDF files", sorted(roots), len(out))
    return out


def library_digest(files: Iterable[LibraryFile]) -> str:
    """SHA-256 of the "<library>|<relpath>|<sha256>" lines of ``files`` in
    ``index_library`` order: identifies the exact library files of a run."""
    return hashlib.sha256("\n".join(f"{f.library}|{f.relpath}|{f.sha256}"
                                    for f in files).encode()).hexdigest()


def catalogue_iris(path: Path | str | None = None) -> list[str]:
    """The pattern ontology IRIs of the gate's catalogue (``iri`` column of
    ``odpqual.gate.PATTERN_CATALOGUE_CSV``, or of ``path``): every IRI a pattern
    file of the four libraries or an attached pattern file declares."""
    p = Path(path) if path else Path(odpqual_gate().PATTERN_CATALOGUE_CSV)
    with p.open(encoding="utf-8", newline="") as fh:
        return sorted({(r.get("iri") or "").strip() for r in csv.DictReader(fh)} - {""})


def _usable_ontology_iri(iri: str) -> bool:
    base = iri.strip().rstrip("#/")
    return (bool(base) and base not in _GENERIC_NAMESPACES
            and base.lower().startswith(("http://", "https://")))


def pattern_mask(files: Iterable[LibraryFile],
                 extra_files: Iterable[Path | str] = (),
                 catalogue_iris: Iterable[str] = (),
                 extra_namespaces: Iterable[str] = ()) -> PatternMask:
    """The pattern vocabulary: by the patterns' own IRIs, never the host's.

    * the entity IRIs (WIDE, no built-ins) of every library file and of every
      file in ``extra_files`` (the pattern files attached in the corpus);
    * the namespaces ``<iri>#`` and ``<iri>/`` of every ontology IRI those files
      declare and of ``catalogue_iris`` (the gate's catalogue, ``catalogue_iris()``),
      except generic ones (``http://purl.obolibrary.org/obo`` ...);
    * ``extra_namespaces``, empty in the protocol (kept for experiments).

    Web IRIs only: an IRI resolved against a file's own location (``file:``) is
    no pattern vocabulary. Compared in ``mask_form``; ``extract_features`` never
    masks a host's own namespace wholesale.
    """
    onto_iris: list[str] = []
    iris: set[str] = set()
    for f in files:
        onto_iris += [d for d in f.declared_iris if _usable_ontology_iri(d)]
        iris |= f.entities
    for path in extra_files:
        _sha, d = parsed_file(path)
        onto_iris += [x for x in d["declared"] if _usable_ontology_iri(x)]
        iris |= set(d["entities"])
    onto_iris += [c for c in catalogue_iris if _usable_ontology_iri(c)]
    iris = {i for i in iris if i.lower().startswith(("http://", "https://"))}
    return PatternMask.from_ontology_iris(onto_iris, namespaces=extra_namespaces,
                                          iris=iris)


def pattern_files_module():
    """``MultiSource/pattern_files.py``: the rule the release builder attaches
    pattern files by (from v2.0.0), or None where that file is absent."""
    here = Path(__file__).resolve().parents[3] / "MultiSource"
    if not (here / "pattern_files.py").is_file():
        return None
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import pattern_files  # noqa: PLC0415
    return pattern_files


def builder_chooser(roots: dict[str, Path | str], cache_path: Path | str | None = None
                    ) -> Callable[[str, str], tuple[str, str] | None] | None:
    """``choose(pattern_iri, label) -> (library, relpath) | None`` by the release
    builder's rule (``pattern_files.select_pattern_file``) over ``roots``.

    The declared IRIs of every library file (``pattern_files.read_declared_iris``)
    are cached by content hash in ``cache_path``, so the libraries are parsed
    once, not on every run. None if the builder's module is absent.
    """
    pf = pattern_files_module()
    if pf is None:
        return None
    cpath = Path(cache_path) if cache_path else None
    cache: dict = {}
    if cpath and cpath.is_file():
        try:
            cache = json.loads(cpath.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cache = {}
    dirty = False
    index: dict[str, list[Path]] = {}
    where: dict[Path, tuple[str, str]] = {}
    for lib in sorted(roots):
        root = Path(roots[lib])
        for p in sorted(root.rglob("*")):
            if ".git" in p.relative_to(root).parts:
                continue
            if not (p.is_file() and p.suffix.lower() in pf.PATTERN_SUFFIXES):
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            sha = _sha256(p)
            hit = cache.get(sha)
            if hit is None:
                iris, _parsed = pf.read_declared_iris(p)
                hit = cache[sha] = list(iris)
                dirty = True
            where[p] = (lib, p.relative_to(root).as_posix())
            for iri in hit:
                paths = index.setdefault(pf.norm_iri(iri), [])
                if p not in paths:
                    paths.append(p)
    if cpath and dirty:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cpath)

    def choose(iri: str, label: str) -> tuple[str, str] | None:
        hit = pf.select_pattern_file(index, iri, label)
        return where.get(hit) if hit is not None else None
    return choose


def canonical_iris(search_sets: Iterable[Path | str]) -> dict[str, set[str]]:
    """lower(sanitize_label(pattern_label)) -> searched pattern IRIs."""
    out: dict[str, set[str]] = {}
    for p in search_sets:
        with Path(p).open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                lab, iri = (r.get("pattern_label") or "").strip(), \
                           (r.get("pattern_iri") or "").strip()
                if lab and iri:
                    out.setdefault(sanitize_label(lab).lower(), set()).add(iri)
    return out


# ----------------------------------------------------------------------
# ODPA submission pages
# ----------------------------------------------------------------------

@dataclass
class OdpaPage:
    building_blocks: list
    text: str
    content_op: bool


_DOC_FIELDS = ("Name", "Also Known As", "Intent", "Domains", "Competency Questions",
               "Solution description", "Consequences", "Scenarios", "Known Uses")
_RE_FIELD = re.compile(r"^\|\s*([A-Za-z ]+?):\s*\|(.*)\|\s*$")
_RE_BB = re.compile(r"\[(https?://[^\]\s]+)\]")


def _strip_markup(s: str) -> str:
    s = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", s)      # links / images -> text
    s = re.sub(r"<[^>]+>", " ", s)                         # html tags
    s = s.replace("\\_", "_").replace("__", "").replace("|", " ")
    return " ".join(s.split())


def parse_odpa_page(md: str) -> OdpaPage:
    bbs: list[str] = []
    parts: list[str] = []
    in_elements = False
    for line in md.splitlines():
        m = _RE_FIELD.match(line.strip())
        if m:
            name, value = m.group(1).strip(), m.group(2)
            if name == "Reusable OWL Building Block":
                bbs += [u.replace("\\_", "_") for u in _RE_BB.findall(value)]
            elif name in _DOC_FIELDS:
                parts.append(_strip_markup(value))
            continue
        if line.startswith("#"):
            in_elements = "Elements" in line
            continue
        if in_elements and line.strip():
            parts.append(_strip_markup(line))
    text = " ".join(p for p in parts if p)
    return OdpaPage(bbs, text, "Content OP locally defines" in md)


def index_odpa_pages(root: Path | str) -> dict[str, OdpaPage]:
    """relpath -> page, for every submission page of an ODPA library checkout."""
    root = Path(root)
    out: dict[str, OdpaPage] = {}
    for p in sorted(root.rglob("*.md")):
        try:
            md = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "General description" not in md:
            continue
        out[p.relative_to(root).as_posix()] = parse_odpa_page(md)
    return out


# ----------------------------------------------------------------------
# stem -> file resolution
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class ResolvedFile:
    library: str            # a library name, or "corpus" for an attached file
    relpath: str
    sha256: str
    declared_iri: str = ""


@dataclass
class PatternResolution:
    dataset: str
    stem: str
    canonical_iris: list
    source: str                     # library | attached | none
    verified: bool
    files: list = field(default_factory=list)
    n_library_copies: int = 0
    n_attached: int = 0
    n_attached_misfiled: int = 0
    page: str = ""
    category: str = ""
    content_odp: bool = True
    basis: str = ""
    iri_basis: str = ""             # searched | declared by the attached files | ""


def categorize(iri: str | None, page: OdpaPage | None) -> tuple[str, bool, str]:
    """(category, is a content ODP, basis) from the library's own scheme."""
    n = norm_iri(iri or "")
    if n.startswith("ontologydesignpatterns.org/cp/owl/"):
        return ("odpa_cp", True, "ODPA content-pattern namespace /cp/owl/")
    if n.startswith("ontologydesignpatterns.org/ont/"):
        return ("odpa_reference_ontology", False,
                "ODPA /ont/: reference ontologies (DUL, DOLCE-Zero, IOLite ...) "
                "that content patterns are extracted from")
    if n.startswith("ontologydesignpatterns.org/schemas/"):
        return ("odpa_annotation_schema", False, "ODPA /schemas/: annotation schema")
    if n.startswith("ontologydesignpatterns.org/"):
        return ("odpa_other", False,
                "ODPA namespace outside /cp/owl/ (examples, ontologies built from CPs)")
    if n.startswith("w3.org/ns/"):
        return ("standard_ontology", False, "W3C standard ontology, not a pattern")
    if page is not None and page.content_op:
        return ("odpa_listed_cp", True, "ODPA submission page declares a Content OP")
    if not n:
        return ("unresolved", True, "no pattern file found; kept as content")
    return ("external_odp", True,
            "pattern outside the ODPA namespace, curated or harvested as an ODP")


def _attached_info(path_str: str) -> tuple[str, tuple]:
    sha, d = parsed_file(path_str)
    return sha, tuple(d["declared"])


def _primary(hits: list[LibraryFile], stem: str) -> LibraryFile:
    s = _norm_name(stem)

    def rank(f: LibraryFile):
        folder = _norm_name(f.folder)
        return (0 if folder in (s, _strip_suffixes(s)) else 1,
                0 if _norm_name(Path(f.relpath).stem) == s else 1,
                len(f.relpath), f.relpath)
    return sorted(hits, key=rank)[0]


def resolve_stem(dataset: str, stem: str, files: list[LibraryFile],
                 canon: dict[str, set[str]], attached: dict[str, list[Path]],
                 pages: dict[str, OdpaPage], corpus_root: Path | None = None,
                 choose: Callable[[str, str], tuple[str, str] | None] | None = None
                 ) -> PatternResolution:
    """Which file documents ``stem``: the library file that declares the
    pattern's IRI, otherwise the attached file (one rule for both datasets).

    The pattern's IRI is the searched IRI (``canon``) or, for a stem without
    one, the ontology IRI its attached files declare (``iri_basis`` says which).
    ``choose(pattern_iri, label) -> (library, relpath) | None`` lets the release
    builder's own rule (``builder_chooser``) pick among several library files
    declaring the pattern IRI; without it, or when it picks nothing this index
    holds, the copy in the pattern's own folder, then the shortest path, wins.
    """
    iris = sorted(canon.get(stem.lower(), set()))
    iri_basis = "searched" if iris else ""

    att_paths = attached.get(stem) or attached.get(stem.lower()) or []
    att: dict[str, tuple[Path, tuple]] = {}
    for p in att_paths:
        sha, declared = _attached_info(str(p))
        att.setdefault(sha, (Path(p), declared))
    if not iris:
        # nobody searched this pattern: it is the ontology its attached files
        # declare (the files its truth is computed from), whatever their name
        iris = sorted({d for _p, decl in att.values() for d in decl
                       if d.strip().lower().startswith(("http://", "https://"))})
        iri_basis = "declared by the attached files" if iris else ""
    niris = {norm_iri(i) for i in iris}

    def att_ok(declared: tuple) -> bool:
        return any(norm_iri(d) in niris for d in declared)

    misfiled = sum(1 for _p, decl in att.values() if not att_ok(decl))

    def rel(p: Path) -> str:
        if corpus_root is not None:
            try:
                return p.relative_to(corpus_root).as_posix()
            except ValueError:
                pass
        return p.as_posix()

    lib_hits = [f for f in files
                if niris and any(norm_iri(d) in niris for d in f.declared_iris)]
    res = PatternResolution(dataset, stem, iris, "none", False,
                            n_library_copies=len(lib_hits), n_attached=len(att),
                            n_attached_misfiled=misfiled, iri_basis=iri_basis)
    if lib_hits:
        f = None
        if choose is not None:
            by_key = {(h.library, h.relpath): h for h in lib_hits}
            for iri in iris:
                c = choose(iri, stem)
                if c is not None and tuple(c) in by_key:
                    f = by_key[tuple(c)]
                    break
        if f is None:
            f = _primary(lib_hits, stem)
        res.source, res.verified = "library", True
        res.files = [ResolvedFile(f.library, f.relpath, f.sha256,
                                  f.declared_iris[0] if f.declared_iris else "")]
    elif att:
        good = [(s, v) for s, v in sorted(att.items()) if att_ok(v[1])]
        use = good or sorted(att.items())
        res.source, res.verified = "attached", bool(good)
        res.files = [ResolvedFile("corpus", rel(p), s, decl[0] if decl else "")
                     for s, (p, decl) in use]

    # the ODPA submission page: by building-block IRI (the pattern's IRIs),
    # else the page in the library file's own folder named after the stem
    page_rel = ""
    page_iris = niris
    if page_iris:
        for rp, pg in sorted(pages.items()):
            if any(norm_iri(b) in page_iris for b in pg.building_blocks):
                page_rel = rp
                break
    if not page_rel and res.source == "library":
        lf = res.files[0]
        folder = lf.relpath.split("/")[0] if "/" in lf.relpath else ""
        cand = f"{folder}/{folder}.md"
        if folder and cand in pages and _norm_name(folder) in (
                _norm_name(stem), _strip_suffixes(_norm_name(stem))):
            page_rel = cand
    res.page = page_rel
    iri_for_cat = (res.files[0].declared_iri if res.files and res.files[0].declared_iri
                   else (iris[0] if iris else ""))
    res.category, res.content_odp, res.basis = categorize(
        iri_for_cat, pages.get(page_rel) if page_rel else None)
    return res


# ----------------------------------------------------------------------
# documents
# ----------------------------------------------------------------------

def _file_tokens(path_str: str) -> frozenset:
    return frozenset(parsed_file(path_str)[1]["tokens"])


def pattern_document(res: PatternResolution, roots: dict[str, Path | str],
                     corpus_root: Path | str | None = None,
                     pages_root: Path | str | None = None) -> str:
    """Documentation text of a resolved stem: file tokens + ODPA page words."""
    words = set(tokenize(res.stem))
    for f in res.files:
        if f.library == "corpus":
            base = Path(corpus_root) if corpus_root else Path(".")
            p = base / f.relpath if not Path(f.relpath).is_absolute() else Path(f.relpath)
        else:
            p = Path(roots[f.library]) / f.relpath
        words |= _file_tokens(str(p))
    if res.page:
        root = Path(pages_root) if pages_root else Path(roots.get("odpa", "."))
        md = (root / res.page).read_text(encoding="utf-8", errors="ignore")
        words |= tokenize(parse_odpa_page(md).text)
    return " ".join(sorted(words)) if words else res.stem


# ----------------------------------------------------------------------
# the stored map
# ----------------------------------------------------------------------

MAP_COLUMNS = ["dataset", "stem", "canonical_iris", "source", "verified", "files",
               "declared_iri", "n_library_copies", "n_attached", "n_attached_misfiled",
               "page", "category", "content_odp", "basis", "iri_basis"]


def write_pattern_map(path: Path | str, resolutions: Iterable[PatternResolution]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MAP_COLUMNS)
        w.writeheader()
        for r in resolutions:
            w.writerow({
                "dataset": r.dataset, "stem": r.stem,
                "canonical_iris": " ".join(r.canonical_iris),
                "source": r.source, "verified": "yes" if r.verified else "no",
                "files": ";".join(f"{f.library}|{f.relpath}|{f.sha256}" for f in r.files),
                "declared_iri": r.files[0].declared_iri if r.files else "",
                "n_library_copies": r.n_library_copies, "n_attached": r.n_attached,
                "n_attached_misfiled": r.n_attached_misfiled, "page": r.page,
                "category": r.category, "content_odp": "yes" if r.content_odp else "no",
                "basis": r.basis, "iri_basis": r.iri_basis})


def read_pattern_map(path: Path | str) -> list[PatternResolution]:
    out = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            files = []
            for item in filter(None, (r.get("files") or "").split(";")):
                lib, rel, sha = item.split("|")
                files.append(ResolvedFile(lib, rel, sha, ""))
            if files:
                files[0] = ResolvedFile(files[0].library, files[0].relpath,
                                        files[0].sha256, r.get("declared_iri", ""))
            out.append(PatternResolution(
                r["dataset"], r["stem"],
                (r.get("canonical_iris") or "").split(), r["source"],
                r["verified"] == "yes", files, int(r["n_library_copies"] or 0),
                int(r["n_attached"] or 0), int(r["n_attached_misfiled"] or 0),
                r.get("page", ""), r.get("category", ""),
                r.get("content_odp", "yes") == "yes", r.get("basis", ""),
                r.get("iri_basis", "")))
    return out
