"""
recobench.features
==================

What a recommender sees of an ontology, computed from the parsed RDF graph.

Terms
    Every IRI the file uses in a modelling position: subjects, predicates and
    objects of its triples, except the objects of annotation predicates
    (``rdfs:seeAlso``, ``dcterms:license`` ...) and the built-in vocabulary of
    the ``rdf:``, ``rdfs:``, ``owl:`` and ``xsd:`` namespaces. Turtle prefixed
    names and RDF/XML entity references are therefore seen exactly like full
    IRIs (the regex extractor used before this module missed both).

Tokens of a term
    The camelCase/snake_case split of its local name, plus the words of its
    labels and comments (``rdfs:label``, ``rdfs:comment``, ``skos:*Label``,
    ``skos:definition``, ``dc(terms):title/description``). The file name is not
    a feature: GitHub file names carry owner and repository names.

Masking
    ``tokens_masked`` / ``text_masked`` drop every term that is pattern
    vocabulary (``PatternMask``: the entity IRIs of the pattern files and the
    namespaces of the patterns' own ontology IRIs, see
    ``recobench.library.pattern_mask``), together with that term's labels and
    comments. A pattern IRI is the very thing the ground truth is computed
    from, so the masked features answer "which patterns would you recommend to
    an ontology that has not reused any yet?" IRIs are compared in
    ``mask_form`` (scheme, a leading ``www.`` and host case ignored). The
    host's own namespace (its declared ontology IRI + ``#`` or ``/``) is never
    masked wholesale: a term there is masked only when it is itself a pattern
    entity IRI, so a host whose IRI lies inside a pattern namespace keeps its
    own vocabulary.

Entities
    The gate's WIDE entity set (``pipeline/odpqual/entities.py``) without the
    built-in IRIs. Used only to find near-duplicates, never as a feature.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .core import _localname, tokenize

log = logging.getLogger("recobench.features")

BUILTIN_NAMESPACES: tuple[str, ...] = (
    "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/XML/1998/namespace",
)

_TEXT_PREDICATES = frozenset({
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2000/01/rdf-schema#comment",
    "http://www.w3.org/2004/02/skos/core#prefLabel",
    "http://www.w3.org/2004/02/skos/core#altLabel",
    "http://www.w3.org/2004/02/skos/core#definition",
    "http://purl.org/dc/elements/1.1/title",
    "http://purl.org/dc/elements/1.1/description",
    "http://purl.org/dc/terms/title",
    "http://purl.org/dc/terms/description",
})


def odpqual_entities():
    """The gate's entity module (``pipeline/odpqual/entities.py``)."""
    try:
        from odpqual import entities  # type: ignore
    except ImportError:
        pipeline = Path(__file__).resolve().parents[3] / "pipeline"
        if str(pipeline) not in sys.path:
            sys.path.insert(0, str(pipeline))
        from odpqual import entities  # type: ignore
    return entities


def is_builtin(iri: str) -> bool:
    return iri.startswith(BUILTIN_NAMESPACES)


# Bump when extract_features / the library parse change what they return.
# 3: IRIs compared in mask_form; the host's own namespace is not masked wholesale.
EXTRACTOR_VERSION = "3"


def parser_fingerprint() -> str:
    """Identifies the code that turns a file into features: this module's
    extractor version and the gate's parser (``odpqual/entities.py``, whose
    ``parse_graph`` decides, e.g., the base relative IRIs resolve against).
    Caches keyed by content hash store it and are dropped when it changes.
    The source is hashed with LF line ends, so a CRLF checkout (git on Windows)
    and an LF checkout of the same parser give the same fingerprint."""
    h = hashlib.sha256(f"recobench.features/{EXTRACTOR_VERSION}".encode())
    src = Path(odpqual_entities().__file__)
    try:
        h.update(src.read_bytes().replace(b"\r\n", b"\n"))
    except OSError:
        h.update(b"?")
    return h.hexdigest()[:16]


def _names_of(path: Path) -> frozenset[str]:
    p = Path(path)
    return frozenset({p.name.lower(), p.stem.lower()})


def local_tokens(iri: str, own_names: frozenset[str] = frozenset()) -> set[str]:
    """Tokens of an IRI's local name, except when that local name is the file's
    own name: an IRI written relative to the document (Turtle ``<>``,
    ``rdf:about=""`` without ``xml:base``) resolves to the file's location, and
    on GitHub the file name carries the owner and repository."""
    from urllib.parse import unquote
    ln = _localname(iri)
    if own_names and unquote(ln).lower() in own_names:
        return set()
    return set(tokenize(ln))


# ----------------------------------------------------------------------
# The pattern-vocabulary mask
# ----------------------------------------------------------------------

_RE_WEB = re.compile(r"^(https?)://([^/#?]*)(.*)$", re.I | re.S)


def mask_form(iri: str) -> str:
    """The form IRIs are compared in by the mask: scheme dropped, host
    lower-cased without a leading ``www.``; path, separators and case kept
    (as the gate's ``norm_iri``, which also drops a trailing ``#``/``/``).
    Non-web IRIs (``urn:``, ``file:``) are returned as they are."""
    s = (iri or "").strip()
    m = _RE_WEB.match(s)
    if not m:
        return s
    host = m.group(2).lower()
    if host.startswith("www."):
        host = host[4:]
    return host + m.group(3)


def own_namespaces(ontology_iris: Iterable[str]) -> tuple[str, ...]:
    """The namespaces of an ontology's own IRIs, in mask_form: ``<iri>``,
    ``<iri>#...`` and ``<iri>/...``."""
    out: set[str] = set()
    for iri in ontology_iris:
        base = mask_form(str(iri)).rstrip("#/")
        if base:
            out |= {base + "#", base + "/"}
    return tuple(sorted(out))


class PatternMask:
    """Predicate over IRIs: is this IRI pattern vocabulary?

    True for an IRI in ``iris`` (entity IRIs of pattern files) or one that
    starts with a namespace in ``namespaces``; both compared in ``mask_form``.
    """

    def __init__(self, namespaces: Iterable[str] = (), iris: Iterable[str] = ()):
        self.namespaces: tuple[str, ...] = tuple(sorted({mask_form(n) for n in namespaces
                                                         if n}))
        self.iris: frozenset[str] = frozenset(mask_form(i) for i in iris if i)

    def is_entity(self, iri: str) -> bool:
        """Is ``iri`` itself a pattern entity IRI (not merely in a namespace)?"""
        return mask_form(iri) in self.iris

    def __call__(self, iri: str) -> bool:
        f = mask_form(iri)
        return f in self.iris or (bool(self.namespaces) and f.startswith(self.namespaces))

    @classmethod
    def empty(cls) -> "PatternMask":
        return cls()

    @classmethod
    def from_ontology_iris(cls, ontology_iris: Iterable[str],
                           namespaces: Iterable[str] = (),
                           iris: Iterable[str] = ()) -> "PatternMask":
        """Namespaces ``<iri>#`` and ``<iri>/`` for every pattern ontology IRI."""
        ns, ii = set(namespaces), set(iris)
        for iri in ontology_iris:
            base = iri.strip().rstrip("#/")
            if not base or base.startswith("file:"):
                continue
            ns |= {base + "#", base + "/"}
            ii |= {base, base + "#", base + "/"}
        return cls(ns, ii)

    def to_json(self) -> dict:
        return {"namespaces": list(self.namespaces), "iris": sorted(self.iris)}

    @classmethod
    def from_json(cls, d: dict) -> "PatternMask":
        return cls(d.get("namespaces", ()), d.get("iris", ()))

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(self.to_json(), sort_keys=True).encode("utf-8"))
        return h.hexdigest()[:16]

    def __len__(self) -> int:
        return len(self.namespaces) + len(self.iris)


# ----------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------

@dataclass
class Features:
    tokens_raw: frozenset
    tokens_masked: frozenset
    text_raw: str
    text_masked: str
    entities: frozenset
    n_terms: int = 0
    n_terms_masked: int = 0
    parsed: bool = True
    error: str = ""

    def to_json(self) -> dict:
        return {"tokens_raw": sorted(self.tokens_raw),
                "tokens_masked": sorted(self.tokens_masked),
                "entities": sorted(self.entities),
                "n_terms": self.n_terms, "n_terms_masked": self.n_terms_masked,
                "parsed": self.parsed, "error": self.error}

    @classmethod
    def from_json(cls, d: dict) -> "Features":
        raw, msk = frozenset(d["tokens_raw"]), frozenset(d["tokens_masked"])
        return cls(raw, msk, " ".join(sorted(raw)), " ".join(sorted(msk)),
                   frozenset(d["entities"]), d.get("n_terms", 0),
                   d.get("n_terms_masked", 0), d.get("parsed", True),
                   d.get("error", ""))


_RE_IRI = re.compile(r'(?:rdf:about|rdf:ID|rdf:resource)\s*=\s*"([^"]+)"|<(https?://[^>\s]+)>')
_RE_LIT = re.compile(r"<(?:rdfs:label|rdfs:comment)[^>]*>([^<]{1,300})<", re.I)


def _regex_fallback(path: Path, mask: PatternMask, error: str) -> Features:
    """For a file rdflib cannot parse (none of the gated ones): IRIs and labels
    from the raw text, without the file name."""
    blob = path.read_bytes()[:8_000_000].decode("utf-8", "ignore")
    own = _names_of(path)
    raw, msk, n, nm = set(), set(), 0, 0
    for m in _RE_IRI.finditer(blob):
        iri = m.group(1) or m.group(2)
        if not iri or is_builtin(iri):
            continue
        t = local_tokens(iri, own)
        raw |= t
        n += 1
        if mask(iri):
            nm += 1
        else:
            msk |= t
    for m in _RE_LIT.finditer(blob):
        raw |= tokenize(m.group(1))
        msk |= tokenize(m.group(1))
    return Features(frozenset(raw), frozenset(msk), " ".join(sorted(raw)),
                    " ".join(sorted(msk)), frozenset(), n, nm, False, error)


def extract_features(path: Path, mask: PatternMask) -> Features:
    ents = odpqual_entities()
    from rdflib import Literal, URIRef

    g, err = ents.parse_graph(path)
    if g is None:
        log.warning("cannot parse %s (%s); regex fallback", path, err)
        return _regex_fallback(Path(path), mask, err)

    texts: dict[str, list[str]] = defaultdict(list)
    terms: set[str] = set()
    for s, p, o in g:
        s_iri = str(s) if isinstance(s, URIRef) else None
        if s_iri:
            terms.add(s_iri)
        if isinstance(o, Literal):
            if s_iri and str(p) in _TEXT_PREDICATES:
                texts[s_iri].append(str(o))
            if not ents.is_annotation_predicate(p):
                terms.add(str(p))
            continue
        if ents.is_annotation_predicate(p):
            continue                       # rdfs:seeAlso <x>, dcterms:license <y>
        terms.add(str(p))
        if isinstance(o, URIRef):
            terms.add(str(o))

    raw: set[str] = set()
    msk: set[str] = set()
    own = _names_of(path)
    own_ns = own_namespaces(ents.declared_ontology_iris(g))
    n = nm = 0
    for t in terms:
        if is_builtin(t):
            continue
        toks = local_tokens(t, own)
        for lit in texts.get(t, ()):
            toks |= tokenize(lit)
        n += 1
        raw |= toks
        masked = mask(t)
        if masked and own_ns and mask_form(t).startswith(own_ns) and not mask.is_entity(t):
            masked = False             # the host's own term, not a pattern entity
        if masked:
            nm += 1
        else:
            msk |= toks

    stripped, _ = ents.strip_annotations(g)
    entity_set = frozenset(e for e in ents.collect_entities(stripped, wide=True)
                           if not is_builtin(e))
    return Features(frozenset(raw), frozenset(msk), " ".join(sorted(raw)),
                    " ".join(sorted(msk)), entity_set, n, nm, True, "")


class FeatureCache:
    """Features keyed by the file's content hash, invalidated by a new mask."""

    def __init__(self, path: Path | str | None, mask: PatternMask):
        self.path = Path(path) if path else None
        self.mask = mask
        self.key = mask.digest()
        self.parser = parser_fingerprint()
        self._d: dict[str, dict] = {}
        self._dirty = False
        if self.path and self.path.is_file():
            try:
                blob = json.loads(self.path.read_text(encoding="utf-8"))
                if blob.get("mask_digest") == self.key and \
                        blob.get("parser") == self.parser:
                    self._d = blob.get("entries", {})
            except (ValueError, OSError):
                self._d = {}

    def __contains__(self, sha: str) -> bool:
        return sha in self._d

    def get(self, path: Path, sha: str) -> Features:
        hit = self._d.get(sha)
        if hit is not None:
            return Features.from_json(hit)
        f = extract_features(Path(path), self.mask)
        self._d[sha] = f.to_json()
        self._dirty = True
        return f

    __call__ = lambda self, path, sha: self.get(path, sha)  # noqa: E731

    def save(self) -> None:
        if self.path and self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"mask_digest": self.key, "parser": self.parser,
                                       "entries": self._d}), encoding="utf-8")
            tmp.replace(self.path)
            self._dirty = False
