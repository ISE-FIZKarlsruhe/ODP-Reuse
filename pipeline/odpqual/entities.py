"""
Entity collection and annotation preprocessing.

The entity-set definitions here are deliberately byte-compatible with
PatternMiner's ``rq_0_cache/build_cache.py::_collect_entities`` so that ontology
and entity counts reconcile across the two papers. Two sets are defined:

NARROW
    IRIs that are *declared* as owl:Class / rdfs:Class / owl:ObjectProperty /
    owl:DatatypeProperty, plus any subject of rdfs:subClassOf.

WIDE   (the authoritative set; PatternMiner's clean run used ODP_WIDE_ENTITIES=1)
    NARROW plus IRIs that occur only in a class/property/individual *position*:
    subClassOf objects, equivalentClass/disjointWith on either side, restriction
    fillers (someValuesFrom / allValuesFrom / onClass / onProperty), rdfs:domain
    and rdfs:range, intersectionOf / unionOf members, and owl:NamedIndividual.

BUILT-INS ARE NOT ENTITIES   (from v2.0.0)
    No IRI of the xsd:, rdf:, rdfs: or owl: vocabularies (``BUILTIN_NAMESPACES``)
    is an entity, in either set. Up to v1.4.0 only owl:Thing and owl:Nothing were
    removed (and only from WIDE), so a datatype in a range position --
    xsd:integer, xsd:dateTime -- was an "entity" that a host could share with a
    pattern: 36 kept GitHub ontologies and 1 Paper & Repo ontology of v1.4.0
    passed G5 on datatypes alone. Every rule reading an entity set (G2(c), G4,
    G5, complete reuse) and every n_* count therefore excludes them. This is the
    one point where the sets are no longer byte-compatible with PatternMiner's.

ANNOTATION PREPROCESSING
    PatternMiner filters annotation vocabularies on the *pattern* side
    (``patternminer/patterns/canonical.py``) but not on the *host ontology*
    side, so dcterms/skos/dc edges become random-walk edges and KGE training
    triples for the host but not for the pattern. That asymmetry biases every
    host-vs-pattern comparison. ``strip_annotations`` removes those triples so
    both sides are treated identically. It is applied before entity collection
    and before any graph is handed to an embedder.
"""

from __future__ import annotations

import warnings

from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, URIRef
from rdflib.collection import Collection

# Namespaces whose triples carry metadata, not modelling content. Mirrors
# PatternMiner's ANNOTATION_NAMESPACES (SKOS / DC / DCTERMS / DCAM / CPANN) and
# adds the vocabularies actually observed in this corpus.
ANNOTATION_NAMESPACES: tuple[str, ...] = (
    "http://www.w3.org/2004/02/skos/core#",
    "http://purl.org/dc/elements/1.1/",
    "http://purl.org/dc/terms/",
    "http://purl.org/dc/dcam/",
    "http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#",
    "http://purl.org/vocab/vann/",
    "http://xmlns.com/foaf/0.1/",
    "http://creativecommons.org/ns#",
    "http://purl.org/pav/",
    "http://www.w3.org/ns/prov#",
    "http://schema.org/",
    "http://rdfs.org/ns/void#",
)

# Individual annotation predicates outside those namespaces.
ANNOTATION_PREDICATES: frozenset[URIRef] = frozenset({
    RDFS.comment, RDFS.label, RDFS.seeAlso, RDFS.isDefinedBy,
    OWL.versionInfo, OWL.priorVersion, OWL.backwardCompatibleWith,
    OWL.incompatibleWith, OWL.deprecated,
    URIRef("http://www.w3.org/2002/07/owl#annotatedSource"),
    URIRef("http://www.w3.org/2002/07/owl#annotatedProperty"),
    URIRef("http://www.w3.org/2002/07/owl#annotatedTarget"),
})

DECLARED_TYPES = (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty)

# The language's own vocabularies: their IRIs are never entities (module doc).
BUILTIN_NAMESPACES: tuple[str, ...] = (
    "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2002/07/owl#",
)


def is_builtin(iri: str) -> bool:
    """True for an IRI of the xsd:, rdf:, rdfs: or owl: vocabulary."""
    return str(iri).startswith(BUILTIN_NAMESPACES)


def is_annotation_predicate(p: URIRef) -> bool:
    if p in ANNOTATION_PREDICATES:
        return True
    ps = str(p)
    return any(ps.startswith(ns) for ns in ANNOTATION_NAMESPACES)


def strip_annotations(g: Graph) -> tuple[Graph, int]:
    """Return (filtered copy of g, number of triples removed).

    Removes any triple whose predicate is an annotation predicate, and any
    triple whose object is a Literal (literals cannot be entities and are not
    used by the structural embedders). owl:Ontology header triples are dropped
    too: they describe the file, not the modelling.
    """
    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)

    removed = 0
    ontology_nodes = {s for s in g.subjects(RDF.type, OWL.Ontology)}
    for s, p, o in g:
        if is_annotation_predicate(p) or isinstance(o, Literal) or s in ontology_nodes:
            removed += 1
            continue
        out.add((s, p, o))
    return out, removed


def collect_entities(g: Graph, wide: bool = True) -> list[str]:
    """Entity IRIs of ``g``, built-ins excluded. See module docstring for
    NARROW vs WIDE."""
    ents: set[str] = set()

    for t in DECLARED_TYPES:
        for s, _, _ in g.triples((None, RDF.type, t)):
            if isinstance(s, URIRef):
                ents.add(str(s))
    for s, _, _ in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, URIRef):
            ents.add(str(s))

    if not wide:
        return sorted(e for e in ents if not is_builtin(e))

    for _s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(o, URIRef):
            ents.add(str(o))
    for p in (OWL.equivalentClass, OWL.disjointWith):
        for s, o in g.subject_objects(p):
            if isinstance(s, URIRef):
                ents.add(str(s))
            if isinstance(o, URIRef):
                ents.add(str(o))
    for p in (OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass, OWL.onProperty,
              RDFS.domain, RDFS.range):
        for o in g.objects(None, p):
            if isinstance(o, URIRef):
                ents.add(str(o))
    for p in (OWL.intersectionOf, OWL.unionOf):
        for lst in g.objects(None, p):
            try:
                for member in Collection(g, lst):
                    if isinstance(member, URIRef):
                        ents.add(str(member))
            except Exception:  # noqa: BLE001 - malformed collections are common
                pass
    for s, _, _ in g.triples((None, RDF.type, OWL.NamedIndividual)):
        if isinstance(s, URIRef):
            ents.add(str(s))

    # owl:Thing and owl:Nothing are built-ins like the rest
    return sorted(e for e in ents if not is_builtin(e))


def declared_ontology_iris(g: Graph, with_versions: bool = False) -> list[str]:
    """IRIs declared as owl:Ontology, and with ``with_versions`` their
    owl:versionIRI too (used by the pattern-copy test G2(a)).

    Read them from the graph as parsed: ``strip_annotations`` removes the
    owl:Ontology header, so a stripped graph declares nothing.
    """
    out: set[str] = set()
    for s in g.subjects(RDF.type, OWL.Ontology):
        if isinstance(s, URIRef):
            out.add(str(s))
            if with_versions:
                out.update(str(v) for v in g.objects(s, OWL.versionIRI)
                           if isinstance(v, URIRef))
    return sorted(out)


_RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")


def _spellings(path) -> list[str]:
    """Ways a message or a resolved IRI can write ``path``'s absolute location:
    the file URI rdflib builds (percent-encoded), unquoted, and the plain path;
    each for the path made absolute as given and without its ".." folders.

    rdflib opens the file at its URI resolved against the working folder's,
    which drops them, and quotes that URI: the harvest workflows gate from
    pipeline/ on ../harvest/<dataset>/..., and the message names
    .../harvest/<dataset>/..., not .../pipeline/../harvest/<dataset>/...
    (v2.1.0 published the runner's path that way)."""
    import os
    from pathlib import Path
    from urllib.parse import unquote
    out = set()
    for a in (Path(path).absolute(), Path(os.path.abspath(path))):
        uri = a.as_uri()
        out |= {uri, unquote(uri), "file://" + a.as_posix(), a.as_posix(), str(a)}
        try:
            from rdflib.util import _iri2uri
            out.add(_iri2uri(uri))
        except Exception:  # noqa: BLE001 - a private helper; the other spellings remain
            pass
    return sorted((s for s in out if s), key=len, reverse=True)


def relative_location(text: str, path, name: str | None = None) -> str:
    """``text`` with ``path``'s absolute location replaced by ``name`` (default:
    the file name) and its folder's location by ``name``'s folder.

    Parser messages quote the file's URI (``file:///C:/Users/...``), and an IRI
    written relative to the file (``rdf:about=""`` without ``xml:base``)
    resolves to it; neither should publish the machine's path.
    """
    from pathlib import Path
    if not text:
        return text
    p = Path(path)
    name = name or p.name
    for s in _spellings(p):
        text = text.replace(s, name)
    folder = name.rsplit("/", 1)[0] + "/" if "/" in name else ""
    for s in _spellings(p.parent):
        text = text.replace(s + "/", folder).replace(s + "\\", folder)
    return text


def hide_machine_location(text: str, path, name: str | None = None, *,
                          below: bool = False) -> str:
    """The last resort for a parser message, after relative_location: any file:
    URI or absolute path (POSIX, Windows drive or UNC) in ``text`` that ends in
    ``path``'s file name is replaced by ``name`` (default: the file name),
    whatever folders it names before. relative_location replaces the spellings
    it can foresee; a message that quotes the file another way (another root, a
    resolved link, other quoting) must not publish the machine's path either.
    With ``below``, ``path`` is a folder, and a location that goes on below it
    is replaced too: its part up to the first folder of that name becomes
    ``name``, and the rest is kept.
    The fixed bases (file:///odp-reuse/...) and relative file: URIs
    (file:./..., file:../..., file:<folder>/..., file://./...) are no
    machine's. A drive letter counts only with a slash or backslash after its
    colon. The rest of the message is kept.

    Left as they are: a POSIX path with a space or a quote in it, unless it
    is quoted ('...' or "...") and holds no quote of that kind; a file: URI
    with a space in it; a file name in other letter case. A quote right
    after a letter, digit or underscore (a bytes repr, b'...') starts no
    quoted path. Call it on a short message: its time can grow with the
    square of the length."""
    import re
    from pathlib import Path
    from urllib.parse import quote
    if not text:
        return text
    p = Path(path)
    name = name or p.name
    tail = "|".join(re.escape(t) for t in sorted({p.name, quote(p.name)}, key=len, reverse=True))
    start = r"(?<![^\s'\"(\[<=,;])"         # at the start, or after a space, quote or bracket
    # the name, whole; a folder's can be followed by the path below it
    end = r"(?![\w%~+-]|\.\w)" if below else r"(?![\w%~+/\\-]|\.\w)"
    location = re.compile(
        r"(?:(?<!\w)(?i:file):(?=[\\/]|[A-Za-z]:[\\/])(?!///odp-reuse/|//\.\.?/)"
        r"[^\s'\"<>]*?"                                                 # an absolute file: URI
        # drive or UNC; a long path (\\?\) also as repr writes it, every backslash doubled
        r"|" + start + r"(?:\\\\(?:\\\\)?\?\\(?:\\)?(?i:unc)\\(?:\\)?"
        r"|(?:\\\\(?:\\\\)?\?\\(?:\\)?)?(?:[A-Za-z]:(?=[\\/])|\\\\))"
        r"[^:*?\"<>|\r\n]*?"
        r"|" + start + r"(?:/[^\s'\"<>]*?)?"                            # POSIX
        r"|(?<=')(?<!\w')/[^'<>\r\n]*?"                                 # POSIX in quotes (not b''):
        r"|(?<=\")(?<!\w\")/[^\"<>\r\n]*?"                              # spaces too, to that quote
        r")[\\/](?:" + tail + r")" + end)                              # then the name
    return location.sub(lambda _m: name, text)


# ---- a fixed base for relative IRIs
#
# rdflib resolves an IRI written relative to its file ("#x", "x", "../x",
# rdf:about="") against the file's location. That was the absolute path of the
# machine that parsed it (file:///C:/Users/..., file:///home/runner/...), so one
# file gave other entity IRIs, another hashed twin and another ground truth on
# every machine and in every folder. Every corpus and library file is parsed
# against a base built from its place in the release layout alone:
#
#     file:///odp-reuse/corpus/<dataset>/<ontology_id>/[patterns/]<file>
#     file:///odp-reuse/libraries/<library>/<path in the library>
#
# * A file: URI, as the resolved IRIs were before: every test of the scheme
#   (G2(a) and the pattern catalogue read http(s) IRIs only) treats them as
#   before, and no reader mistakes them for web IRIs.
# * Hierarchical: "#x", "x" and "../x" resolve relative to the file's position
#   exactly as against the real path (a reference climbing above the corpus
#   root stops at the base's root instead of in the machine's folders).
# * The tail is percent-encoded as pathlib's as_uri() encodes a path, so an IRI
#   resolved against the base differs from the old one by its prefix only.
CORPUS_BASE = "file:///odp-reuse/corpus/"
LIBRARY_BASE = "file:///odp-reuse/libraries/"
# build_manifest.py reads the GitHub portion from github_dataset/ and the gate
# names it github/, as the release corpus does
DATASET_FOLDERS = {"github_dataset": "github"}


def base_iri(name: str, root: str = CORPUS_BASE) -> str:
    """The fixed base IRI of the file at ``name``: its path relative to the
    corpus root (``root`` CORPUS_BASE) or to a library's folder named after
    the library (LIBRARY_BASE), with forward slashes."""
    from urllib.parse import quote
    return root + quote(str(name).replace("\\", "/").lstrip("/"), safe="/")


def corpus_name(path) -> str:
    """``<dataset>/<ontology_id>/<file>``, or ``.../patterns/<file>`` for a
    pattern file: the place of ``path`` in a corpus of the release layout, read
    from its last components (build_manifest's github_dataset/ is github/)."""
    from pathlib import Path
    p = Path(path).absolute()
    parts = p.parts[1:] if p.anchor else p.parts
    n = 4 if len(parts) >= 2 and parts[-2] == "patterns" else 3
    tail = list(parts[-n:])
    if len(tail) == n:
        tail[0] = DATASET_FOLDERS.get(tail[0], tail[0])
    return "/".join(tail)


def parse_graph(path, name: str | None = None,
                base: str | None = None) -> tuple[Graph | None, str]:
    """``(graph, error)`` of parse_graph_format, without the format: the gate's
    parser (see there)."""
    g, _fmt, err = parse_graph_format(path, name, base)
    return g, err


def parse_graph_format(path, name: str | None = None,
                       base: str | None = None) -> tuple[Graph | None, str, str]:
    """Parse an RDF file, trying formats in turn; ``(graph, format, "")`` with
    the rdflib format that succeeded (a file's extension misstates its syntax
    for some files), or ``(None, "", error)``.

    ``error`` is ``"ExceptionType: message"`` for the format that got furthest.

    The exception MESSAGE is preserved, not just the type. A bare
    ``"BadSyntax"`` tells a user nothing actionable about a file that failed to
    parse; the message names the line and the offending token. Callers that want
    only the type can split on the first ``": "``. The message names the file
    ``name`` (the gate passes ``<dataset>/<ontology_id>/<file>``; default: the
    file name), never by its absolute location (``relative_location``, then
    ``hide_machine_location``).

    Relative IRIs resolve against ``base``; by default the fixed base of the
    file's place in the corpus, ``base_iri(name)`` when ``name`` is given, else
    ``base_iri(corpus_name(path))``. A library file passes
    ``base_iri("<library>/<path>", LIBRARY_BASE)``.
    """
    from pathlib import Path
    p = Path(path)
    public = base or base_iri(name if name else corpus_name(p))
    suffix = p.suffix.lower()
    order = {
        ".ttl": ("turtle", "xml", "n3"),
        ".n3": ("n3", "turtle", "xml"),
        ".nt": ("nt", "turtle"),
        ".trig": ("trig", "turtle"),
        ".jsonld": ("json-ld",),
    }.get(suffix, ("xml", "turtle", "n3", "nt"))

    # Report the error from the format matching the file's own extension -- that
    # is the informative one. Later fallback formats fail for uninteresting
    # reasons ("not well-formed XML" on a Turtle file).
    first_error = ""
    for i, fmt in enumerate(order):
        g = Graph()
        try:
            with warnings.catch_warnings():
                # rdflib's own n3 parser trips its Dataset.default_context deprecation
                warnings.simplefilter("ignore", DeprecationWarning)
                # publicID sets the base; the parser still names the file by
                # its location in a message, which relative_location replaces
                g.parse(p.as_posix(), format=fmt, publicID=public)
            return g, fmt, ""
        except Exception as exc:  # noqa: BLE001
            msg = relative_location(" ".join(str(exc).split()), p, name)
            # then the last resort, on the part of the message that can be kept:
            # it becomes error_detail, pattern_errors and the audit's evidence
            msg = hide_machine_location(msg[:2000], p, name)[:300]
            err = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
            if i == 0:
                first_error = err
    return None, "", first_error or "ParseError: no format succeeded"
