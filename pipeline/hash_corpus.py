"""Build the IRI-anonymised twin of a release corpus: ``corpus`` -> ``corpus-hashed``.

Why this is not ``build_release.py --hash``
-------------------------------------------
``--hash`` builds the hashed sibling of every *view*. A view is CSV only, so it
is cheap. The corpus is a different problem: some of its files are far too
large to parse into an rdflib ``Graph`` on an ordinary machine. In v2.0.0 it
holds 10,216 RDF files, about 3.1 GiB; seven OBO ontologies are single
RDF/XML files of 60 to 400 MiB, and ``noOBO/cco/cco.owl`` is 1.1 GiB. A twin
that skipped them would drop most of a portion the paper reports results for.

How the memory problem goes away
--------------------------------
The hash is a pure function of a single IRI string, so **no IRI's output
depends on any other term or statement**. The rewrite is therefore
context-free and the whole job streams: this module parses with a
write-through store whose ``add`` serialises the hashed statement and
immediately forgets it. No intermediate graph is built. The one thing a file's
store keeps is the number it gave each blank node (below): about 0.2 KB per
distinct blank node, 0.5 GiB for the 2.4 million of noOBO/cco. Only a file
that rdflib's N3 parser alone reads is parsed in memory, as that parser cannot
write into a store that is not context-aware (hash_one, capped at 64 MiB).

What is written, and what is left out
-------------------------------------
Every IRI -- subject, predicate, object, and the datatype of a literal -- is
replaced by ``hash_iri`` unless it is in a protected vocabulary
(protected_prefixes: rdf:, rdfs:, owl:, xsd:, xml: and the annotation
namespaces odpqual strips). Literal text is kept as rdflib read it, which for a
datatype rdflib knows is rdflib's normalised form (not XSD's canonical form).
HashingSink leaves out, and counts per file:

* ``cpann``: every statement that uses an IRI of CPANN, the annotation schema
  of ontologydesignpatterns.org, as a term or as a literal's datatype
  (decision D2 of 14 Dec 2026). CPANN is a protected namespace, so the twins
  built before D2 kept those IRIs readable: in 42 kept ontologies of v2.0.0
  an identifier still named ontologydesignpatterns.org.
* ``not_rdf``: every statement RDF does not allow -- a subject that is not an
  IRI or a blank node, a predicate that is not an IRI, an object that is not
  an IRI, a blank node or a literal. rdflib's Turtle and N3 parsers accept
  them, and no N-Triples parser reads them back (decision D4; 183 such
  statements in one file of v2.0.0).

``dropped_statements.csv`` in the twin's root lists them (file,reason,
statements; one row per file and reason with statements > 0, in the twin's
order and then by reason), written only when there is one. While a walk runs,
the rows of each file it hashes go to ``dropped_statements.journal`` (the same
columns, LF), appended and flushed before the file's ``.nt`` is moved into
place. A resumed walk cannot recount a file it skips: it takes that file's
rows from the dropped_statements.csv it finds and then from the journal, whose
rows for a file replace the list's, so a killed walk loses no count (a last
line of the journal that the kill cut is ignored). The file a walk writes
holds rows for the files of its own list only; then the walk deletes the
journal, so a finished twin holds neither it nor a ``*.part`` file. The server
builds the twin in parts and merges the parts' files before the resumed run
over the whole corpus (g_server_tools merge-twin); the result is the file one
process writes.

One twin on every machine
-------------------------
Hashing the same corpus twice gives byte-identical files on any machine with
the same environment, which the README records:

* rdflib decides the order of the statements and the normalised form of
  literals; libexpat decides which RDF/XML names are well-formed (from 2.11.0
  it reads a file of v2.0.0 that earlier versions reject; decision D1 pins a
  version before 2.11); with html5rdf importable rdflib rewrites rdf:HTML
  literals, and before Python 3.11 it parses dates with isodate. main()
  refuses to run in each of these three cases (environment_problems);
* an IRI written relative to its file resolves against the file's fixed base,
  ``file:///odp-reuse/corpus/<dataset>/<id>/<file>`` (odpqual.entities.base_iri),
  never against the folder the corpus sits in. Up to v2.0.0's candidate it
  resolved against the file's absolute path, so the v1.4.0 twin was built
  against three bases (the authors' machine and two runner folders);
* blank nodes are numbered per file in order of first appearance, ``_:b1``,
  ``_:b2``, ...; rdflib mints random labels on every parse;
* format_map.csv, hash_failures.csv, dropped_statements.csv,
  licence_exclusions.csv and README.md end their lines with LF, as the release
  tables do;
* the side files list the files in the order of their path's components
  compared as strings (rdf_files), POSIX's order, on Windows too, which sorts
  paths without regard to case.

Files a licence keeps out
-------------------------
Hashing adapts a file. ``--exclude`` names corpus files whose licence allows no
adaptations (CSV: path,licence,reason): they are not hashed, and
licence_exclusions.csv lists them, so that a validator can tell a deliberate
exclusion from a lost file. The plain corpus holds them unchanged.

``--self-test`` checks the streaming transform against an in-memory one written
out separately (self_test), with the same rules, rather than asking the reader
to trust it; it hashes into a temporary folder.

Output format
-------------
Every hashed file is written as N-Triples (``.nt``), one statement per line; a
statement the file repeats is written each time. Re-serialising RDF/XML
requires the whole graph in memory, which is the very thing being avoided, and
N-Triples is the format a detection experiment wants anyway -- line-oriented and
streamable. The plain corpus keeps the original serialisations.
``format_map.csv`` records the original extension and size of every file the
walk tried, those that failed included (they have no ``.nt``;
hash_failures.csv lists them). After the walk, the ``*.part`` files of a run
that was killed and the folders left without a file (hash_one makes a file's
folder before parsing it) are removed. The side files are written to a
``.part`` file and then moved into place, so a kill leaves the earlier ones.

Usage
-----
    python pipeline/hash_corpus.py --corpus release-iri/corpus
    python pipeline/hash_corpus.py --corpus release-iri/corpus --self-test
    python pipeline/hash_corpus.py --corpus release-iri/corpus --limit 20
    python pipeline/hash_corpus.py --corpus release-iri/corpus --exclude licence_exclusions.csv

The walk is resumable: a file whose output already exists is skipped, so an
interrupted run continues where it stopped, with the counts of the files it
had hashed (dropped_statements.journal, above). ``--force`` re-does everything
and takes no count from an old journal, but appends to it: if it is killed
too, the resumed walk still has the counts of the files it did not reach.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_release import HASH_PREFIX, hash_iri, hash_protected, hash_token, longpath  # noqa: E402
from odpqual.entities import CORPUS_BASE, base_iri, corpus_name  # noqa: E402

RDF_EXT = (".owl", ".ttl", ".rdf", ".xml", ".nt", ".n3", ".trig", ".jsonld")
EOL = "\n"          # the side files end lines with LF, as the release tables do
EXCLUSION_COLUMNS = ["path", "licence", "reason"]
# CPANN, the annotation schema of ontologydesignpatterns.org: a statement that
# uses one of its IRIs anywhere is left out of the twin (decision D2)
CPANN = "http://www.ontologydesignpatterns.org/schemas/cpannotationschema.owl#"
# the statements left out, per file and reason (cpann, not_rdf: HashingSink)
DROPPED_FILE = "dropped_statements.csv"
DROPPED_COLUMNS = ["file", "reason", "statements"]
# the same rows, appended file by file while a walk runs (Journal)
JOURNAL_FILE = "dropped_statements.journal"
# literal text is kept: the README counts the files that still name the ODP portal
ODP_DOMAIN = b"ontologydesignpatterns.org"
# the README's names of the vocabularies left readable (protected_prefixes)
VOCABULARY_NAMES = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "RDF",
    "http://www.w3.org/2000/01/rdf-schema#": "RDFS",
    "http://www.w3.org/2002/07/owl#": "OWL",
    "http://www.w3.org/2001/XMLSchema#": "XSD",
    "http://www.w3.org/XML/1998/namespace": "XML",
    "http://www.w3.org/2004/02/skos/core#": "SKOS",
    "http://purl.org/dc/elements/1.1/": "DC",
    "http://purl.org/dc/terms/": "DCTERMS",
    "http://purl.org/dc/dcam/": "DCAM",
    "http://purl.org/vocab/vann/": "VANN",
    "http://xmlns.com/foaf/0.1/": "FOAF",
    "http://creativecommons.org/ns#": "Creative Commons rights (cc:)",
    "http://purl.org/pav/": "PAV",
    "http://www.w3.org/ns/prov#": "PROV",
    "http://schema.org/": "schema.org",
    "http://rdfs.org/ns/void#": "VoID",
}
# The share-alike and copyleft licence families of the release's hashed files
# (release-iri/provenance.csv, license_spdx; v2.0.0). test_hash_corpus checks
# the list against provenance.csv, so that a new family cannot go unnamed.
COPYLEFT_FAMILIES = ("CC BY-SA", "CC BY-NC-SA", "GPL", "AGPL", "LGPL", "EUPL", "EPL")
# The reasons of licence_exclusions.csv (decision D5, 14 Dec 2026), as
# publish_harvest writes them (NO_ADAPTATIONS, NO_ADAPTATIONS_IN_FILE): a file
# is left out when its recorded licence (provenance.csv license_spdx) or its own
# licence statement (license_in_file) allows no adaptations. The README counts
# the files of each.
EXCLUDED_BY_LICENCE = "the licence allows no adaptations, and hashing adapts the file"
EXCLUDED_BY_STATEMENT = ("the file's own licence statement allows no adaptations, and hashing "
                         "adapts the file")
# Decision D1 (14 Dec 2026): every twin step runs with a libexpat before this
# version, which reads RDF/XML names that earlier ones reject (environment_
# problems). publish_harvest.EXPAT_LIMIT is the same (test_hash_corpus).
EXPAT_LIMIT = (2, 11, 0)
# a Creative Commons licence as an SPDX id (CC-BY-ND-3.0), a creativecommons.org
# URL (.../licenses/by-nd/3.0/) or an rdflicense URL (.../rdflicense/cc-by-nd3.0)
RX_CC_LICENCE = re.compile(
    r"(?:^|[/_ -])(?:cc[-_ ]?)?(by(?:[-_](?:nc|nd|sa))*)[-_/ ]?(\d\.\d)(?![\d.])", re.I)

# Format preference per extension, mirroring odpqual.entities.parse_graph so a
# file that parses during the audit also parses here.
FORMAT_ORDER = {
    ".ttl": ("turtle", "xml", "n3"),
    ".n3": ("n3", "turtle", "xml"),
    ".nt": ("nt", "turtle"),
    ".trig": ("trig", "turtle"),
    ".jsonld": ("json-ld",),
}
DEFAULT_ORDER = ("xml", "turtle", "n3", "nt")


def environment_problems(version_info=None, html5rdf_found: bool | None = None,
                         expat_version: str | None = None) -> list[str]:
    """Why this Python would write other bytes than the environment the README
    records; empty if nothing. main() refuses to run otherwise.

    * html5rdf importable: rdflib then rewrites every rdf:HTML literal it reads
      (7 files of v2.0.0 differ);
    * Python before 3.11: rdflib then parses dates with isodate instead of
      datetime.fromisoformat (1 file of v2.0.0 differs);
    * libexpat 2.11.0 or later (EXPAT_LIMIT, decision D1): it reads RDF/XML
      names that earlier versions reject, so a file the release records as G1
      (NHK) is hashed; a version (pyexpat.EXPAT_VERSION) that does not give
      three numbers cannot be compared, and is refused too.

    The arguments stand for this Python's values, for tests.
    """
    import importlib.util
    import pyexpat
    version = tuple(sys.version_info if version_info is None else version_info)[:3]
    found = (importlib.util.find_spec("html5rdf") is not None
             if html5rdf_found is None else html5rdf_found)
    expat = pyexpat.EXPAT_VERSION if expat_version is None else expat_version
    problems = []
    if found:
        problems.append("html5rdf can be imported: rdflib then rewrites rdf:HTML literals, "
                        "so the twin would not be the documented one. Use an environment "
                        "with pipeline/requirements-reproduce.txt only.")
    if version < (3, 11):
        problems.append(f"Python {'.'.join(map(str, version))} is older than 3.11: rdflib "
                        "then parses dates with isodate and writes other literals. Use "
                        "Python 3.11 or later.")
    m = re.fullmatch(r"(?:expat_)?(\d+)\.(\d+)\.(\d+)", expat)
    limit = ".".join(map(str, EXPAT_LIMIT))
    if m is None:
        problems.append(f"libexpat version {expat!r} does not give three numbers, so it cannot "
                        f"be told from {limit} or later, which reads RDF/XML names that earlier "
                        "versions reject (decision D1). Use the pinned environment: Python "
                        "3.11.18 with libexpat 2.9.0.")
    elif tuple(map(int, m.groups())) >= EXPAT_LIMIT:
        problems.append(f"libexpat {'.'.join(m.groups())} is {limit} or later: it reads RDF/XML "
                        "names (XML 1.0 Fifth Edition) that earlier versions reject, so a file "
                        "the release records as G1 would be hashed (decision D1). Use the "
                        "pinned environment: Python 3.11.18 with libexpat 2.9.0.")
    return problems


def protected_prefixes() -> tuple[str, ...]:
    """IRI prefixes left intact: rdf:, rdfs:, owl:, xsd:, xml: and every
    annotation namespace odpqual strips (build_release.hash_protected), so that
    the gate strips a statement of a hashed file by its predicate as it strips
    it from the plain original. CPANN is one of them, but the twin leaves out
    every statement that uses a CPANN IRI (HashingSink), so none is written."""
    return hash_protected()


def make_sink_class():
    """Build the write-through Store class (imports rdflib lazily)."""
    from rdflib import BNode, Literal, URIRef
    from rdflib.plugins.serializers.nt import _nt_row
    from rdflib.store import Store

    PROTECTED = protected_prefixes()

    class HashingSink(Store):
        """A store that hashes each incoming triple, writes it, and forgets it
        -- or leaves it out and counts it, by reason (``_reason``).

        ``rdflib``'s parsers push triples in as they are recognised, so overriding
        ``add`` turns a parse into a streaming transform. Nothing is retained:
        there is no triple index and no IRI table, because the hash needs no
        context to be consistent.
        """

        context_aware = False
        formula_aware = False
        transaction_aware = False
        graph_aware = False

        def __init__(self, out=None, configuration=None, identifier=None):
            super().__init__(configuration)
            self._out = out
            self.n_triples = 0
            # The parser's blank node -> its number in order of first
            # appearance. rdflib mints a random label on every parse; a number
            # makes the output the same bytes on every run.
            self._bnodes: dict = {}
            # The Turtle/N3 parser resolves `@prefix` declarations *through the
            # store*, so stubbing these out makes every prefixed name fail with
            # "Prefix ... not bound" -- silently turning valid Turtle into a
            # parse error. Bindings are per-document and few, so holding them
            # costs nothing and does not affect the streaming guarantee. They are
            # kept unhashed: N-Triples output carries full IRIs, so a binding
            # never reaches the output.
            self._ns: dict[str, str] = {}
            self._pfx: dict[str, str] = {}
            # the statements left out, by reason
            self.dropped: Counter = Counter()

        # -- the transform -------------------------------------------------
        @staticmethod
        def _reason(s, p, o) -> str:
            """Why the statement is left out, or "" to write it.

            ``not_rdf``: RDF allows an IRI or a blank node as subject, an IRI
            as predicate, and an IRI, a blank node or a literal as object.
            rdflib's Turtle and N3 parsers accept more (a literal as subject,
            a blank node or a literal as predicate, N3 variables and
            formulas), and no N-Triples parser reads such a line back.
            ``cpann``: the statement uses an IRI of CPANN (D2) as a term or as
            its literal's datatype.
            """
            if not (isinstance(s, (URIRef, BNode)) and isinstance(p, URIRef)
                    and isinstance(o, (URIRef, BNode, Literal))):
                return "not_rdf"
            # str.startswith: rdflib's own Identifier.startswith compares with
            # str(prefix), so it is False for every tuple of prefixes
            if (str.startswith(p, CPANN)
                    or isinstance(s, URIRef) and str.startswith(s, CPANN)
                    or isinstance(o, URIRef) and str.startswith(o, CPANN)
                    or isinstance(o, Literal) and o.datatype is not None
                    and str.startswith(o.datatype, CPANN)):
                return "cpann"
            return ""

        def _term(self, t):
            if isinstance(t, URIRef):
                s = str(t)
                if s.startswith(PROTECTED):
                    return t
                return URIRef(hash_iri(s, HASH_PREFIX))
            if isinstance(t, BNode):
                n = self._bnodes.get(t)
                if n is None:
                    n = self._bnodes[t] = len(self._bnodes) + 1
                return BNode(f"b{n}")
            # A literal keeps the lexical form rdflib read; its datatype is an
            # IRI like any other. rdflib converts no literal of a datatype it
            # does not know, so the form under the hashed IRI is the same.
            dt = t.datatype
            if dt is not None and not str.startswith(dt, PROTECTED):
                return Literal(str(t), datatype=URIRef(hash_iri(dt, HASH_PREFIX)))
            return t

        def add(self, triple, context=None, quoted=False):
            s, p, o = triple
            # decided before any term is mapped, so that a blank node only a
            # left-out statement uses takes no number
            reason = self._reason(s, p, o)
            if reason:
                self.dropped[reason] += 1
                return
            self._out.write(_nt_row((self._term(s), self._term(p),
                                     self._term(o))))
            self.n_triples += 1

        # -- Store API the parsers touch -----------------------------------
        def __len__(self, context=None):
            return self.n_triples

        def triples(self, triple_pattern, context=None):
            return iter(())

        def bind(self, prefix, namespace, *args, **kwargs):
            self._ns[prefix] = namespace
            self._pfx[str(namespace)] = prefix

        def namespace(self, prefix):
            return self._ns.get(prefix)

        def prefix(self, namespace):
            return self._pfx.get(str(namespace))

        def namespaces(self):
            return iter(self._ns.items())

        def remove(self, triple, context=None):
            return None

    return HashingSink


def ordered_graph():
    """(an in-memory graph, the list of (triple, context id) its parser added,
    in order). rdflib's memory store returns a graph's triples from a set; the
    list gives them back in the order of the file."""
    from rdflib import Graph
    from rdflib.plugins.stores.memory import Memory

    class OrderedMemory(Memory):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.added: list = []

        def add(self, triple, context, quoted=False):
            super().add(triple, context, quoted)
            if not quoted:                   # an N3 formula's triples are not the graph's
                self.added.append((triple, getattr(context, "identifier", context)))

    store = OrderedMemory()
    return Graph(store=store), store.added


def keep_written(tmp: Path, dst: Path, sink, dropped, before_replace) -> tuple[int, str]:
    """hash_one's end for a file written whole: its counts first (``dropped``,
    then ``before_replace``), then its ``.nt`` moved into place."""
    if dropped is not None:
        dropped.update(sink.dropped)
    if before_replace is not None:
        before_replace()
    Path(longpath(tmp)).replace(longpath(dst))
    return sink.n_triples, ""


def hash_one(src: Path, dst: Path, sink_cls,
             max_inmemory_mb: float = 64.0, name: str | None = None,
             dropped=None, before_replace=None) -> tuple[int, str]:
    """Stream-hash ``src`` into ``dst``. Returns ``(n_triples, error)``.

    ``max_inmemory_mb`` bounds the non-streaming fallback described at the end of
    this function: files above it are reported as failures rather than risking the
    memory blow-up the streaming design exists to avoid.

    ``name`` is the file's path relative to the corpus root; relative IRIs
    resolve against its fixed base (odpqual.entities.base_iri), the base the
    gate uses. Default: read from ``src`` (odpqual.entities.corpus_name).

    ``dropped``, a ``collections.Counter``, receives the number of statements
    the written file leaves out, by reason (HashingSink); the parses that
    failed before it add nothing. ``before_replace``, if given, is called
    without arguments once the file is written and ``dropped`` updated, and
    before the ``.nt`` is moved into place: main() journals the counts there,
    so that no ``.nt`` is in place whose counts are not on disk. A file that
    fails never calls it. What it raises, or moving the file raises, reaches
    the caller: it is not a parse failure.
    """
    from rdflib import Graph

    order = FORMAT_ORDER.get(src.suffix.lower(), DEFAULT_ORDER)
    public = base_iri(name or corpus_name(src))
    first_error = ""
    # Via longpath: some GitHub-derived ids are ~140 characters (percent-encoded
    # Cyrillic repository names) and the layout repeats the id, so a plain mkdir
    # dies with WinError 206 well before the file is ever opened.
    Path(longpath(dst.parent)).mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    for i, fmt in enumerate(order):
        try:
            # Read through a file object with an explicit publicID rather than a
            # path string. `longpath()`'s \\?\ prefix makes rdflib treat the
            # source as a URL and fail with URLError, while a bare path breaks on
            # the ~100-character ontology ids the release layout repeats twice.
            # A handle sidesteps both, and publicID gives the file the fixed
            # base odpqual.parse_graph gives it.
            # newline="" so the \n that _nt_row already emits is not translated
            # to \r\n on Windows: N-Triples lines end with LF.
            with open(longpath(tmp), "w", encoding="utf-8", newline="") as fh, \
                    open(longpath(src), "rb") as inp:
                sink = sink_cls(out=fh)
                Graph(store=sink).parse(source=inp, format=fmt, publicID=public)
        except Exception as exc:  # noqa: BLE001
            if i == 0:
                # whole: the caller replaces the machine's path, then cuts
                # (cut_detail)
                msg = " ".join(str(exc).split())
                first_error = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
            try:
                Path(longpath(tmp)).unlink()
            except OSError:
                pass
            continue
        return keep_written(tmp, dst, sink, dropped, before_replace)

    # Streaming failed in every format. Before giving up, try the audit's own
    # parser into an ordinary in-memory graph.
    #
    # rdflib's N3 parser refuses a non-context-aware store ("Cannot parse N3 into
    # non-context-aware store"), and a write-through sink is necessarily not one.
    # So a Turtle-suffixed file that only parses as N3 -- one using `=` for
    # owl:sameAs, say -- fails here while `odpqual.parse_graph` reads it fine.
    # That is a disagreement between the hashed corpus and the gate, which is
    # exactly what must not happen: the gate would admit the ontology and the
    # hashed twin would be missing it.
    #
    # Falling back in memory is safe precisely where it is needed: the streaming
    # path exists for the files of 60 MiB to 1.1 GiB (seven OBO ontologies and
    # noOBO's cco), which are RDF/XML and never reach this branch. The cap keeps
    # it that way.
    #
    # The formats are parse_graph's (FORMAT_ORDER mirrors it), read as the
    # streaming path reads: from a handle, with the same publicID. parse_graph
    # itself opens p.as_posix(), which rdflib cannot open through the \\?\
    # prefix the walk passes on Windows, so calling it lost every such file.
    #
    # The triples are written in the order the parser added them: a graph
    # iterates over a set, whose order follows the random blank-node labels, so
    # `for triple in g` gave other bytes on every run. A statement the file
    # repeats is written each time, as the streaming path writes it.
    if src.stat().st_size <= max_inmemory_mb * 1024 * 1024:
        import warnings
        for fmt in order:
            g, added = ordered_graph()           # in memory: context-aware
            try:
                with warnings.catch_warnings(), open(longpath(src), "rb") as inp:
                    # as parse_graph: rdflib's n3 parser trips its own
                    # Dataset.default_context deprecation
                    warnings.simplefilter("ignore", DeprecationWarning)
                    g.parse(source=inp, format=fmt, publicID=public)
            except Exception:  # noqa: BLE001
                continue
            try:
                with open(longpath(tmp), "w", encoding="utf-8", newline="") as fh:
                    sink = sink_cls(out=fh)      # the same term transform
                    for triple, ctx in added:
                        if ctx == g.identifier and triple in g:
                            sink.add(triple)
            except Exception as exc:  # noqa: BLE001
                return 0, f"in-memory fallback failed: {type(exc).__name__}"
            return keep_written(tmp, dst, sink, dropped, before_replace)

    return 0, first_error or "parse failed in every format"


def self_test(corpus: Path, sink_cls, n: int = 6) -> bool:
    """Assert the streaming transform matches the in-memory one, triple for triple.

    The reference builds a graph, maps every term, and re-serialises, as
    ``build_release.hash_dataset`` did before it called hash_one; the sink maps
    each term as it streams past. Both leave out the same statements (cpann,
    not_rdf), each written out on its own. The claim that the two agree is
    worth checking rather than asserting, because everything downstream of the
    hashed corpus depends on it. The hashed files go to a temporary folder.
    """
    from rdflib import BNode, Graph, Literal, URIRef
    from rdflib.compare import isomorphic

    from odpqual.entities import parse_graph

    protected = protected_prefixes()

    def kept(s, p, o) -> bool:
        """The statements the twin keeps, written out apart from the sink's
        rule: RDF statements only, and none that uses a CPANN IRI as a term or
        a datatype."""
        if not (isinstance(s, (URIRef, BNode)) and isinstance(p, URIRef)
                and isinstance(o, (URIRef, BNode, Literal))):
            return False
        iris = [str(t) for t in (s, p, o) if isinstance(t, URIRef)]
        if isinstance(o, Literal) and o.datatype is not None:
            iris.append(str(o.datatype))
        return not any(i.startswith(CPANN) for i in iris)

    def reference(g: Graph) -> set:
        """The in-memory transform, transcribed from build_release.hash_dataset
        as it was before hash_one replaced it, with the statements left out."""
        imap: dict = {}
        bmap: dict = {}

        def m(t):
            if isinstance(t, URIRef):
                s = str(t)
                if s.startswith(protected):
                    return t
                if t not in imap:
                    imap[t] = URIRef(hash_iri(s))
                return imap[t]
            if isinstance(t, BNode):
                if t not in bmap:
                    bmap[t] = BNode(f"b{hash_token(str(t))}")
                return bmap[t]
            if t.datatype is not None and not str(t.datatype).startswith(protected):
                return Literal(str(t), datatype=m(t.datatype))
            return t

        return {(m(s), m(p), m(o)) for s, p, o in g if kept(s, p, o)}

    # in the twin's order (rdf_files), so that every OS draws the same sample
    cands = [p for p in rdf_files(corpus) if 2_000 < p.stat().st_size < 3_000_000]
    if not cands:
        print("[!!] self-test: no suitably sized file found")
        return False
    step = max(1, len(cands) // n)
    sample = cands[::step][:n]

    import tempfile
    # The hashed files go to a folder of their own. Written beside the corpus
    # file, as <stem>.selftest.nt, an interrupted self-test left a file that a
    # later walk hashed as one of the corpus (RDF_EXT includes .nt).
    scratch = tempfile.TemporaryDirectory(prefix="hash_corpus-self-test-")

    ok = True
    n_compared = 0
    for k, src in enumerate(sample):
        # The gate's own reader: it tries the formats in turn, as hash_one does,
        # so a Turtle file named .rdf is read here too.
        g, perr = parse_graph(src)
        if g is None:
            print(f"  !!  {src.name:<44} reference parse failed: "
                  f"{perr.split(':')[0]} -- cannot compare")
            ok = False
            continue
        want = reference(g)

        out = Path(scratch.name) / f"{k}.nt"
        got_n, err = hash_one(src, out, sink_cls)
        if err:
            print(f"[!!] self-test parse failed: {src.name}: {err}")
            ok = False
            continue
        back = Graph()
        back.parse(out.as_posix(), format="nt")
        got = set(back)

        # Blank-node labels differ by construction: the reference hashes the
        # random labels rdflib mints on every parse, the sink numbers blank
        # nodes in order of first appearance, so set equality is the wrong
        # criterion. Ground triples (no blank node) must match exactly; the
        # whole graph must be isomorphic.
        ground_w = {t for t in want if not any(isinstance(x, BNode) for x in t)}
        ground_g = {t for t in got if not any(isinstance(x, BNode) for x in t)}
        gw, gg = Graph(), Graph()
        for t in want:
            gw.add(t)
        for t in got:
            gg.add(t)

        exact = ground_w == ground_g
        iso = isomorphic(gw, gg)
        same = exact and iso
        ok &= same
        n_compared += 1
        n_bn = len(want) - len(ground_w)
        print(f"  {'OK ' if same else '!! '} {src.name:<44} "
              f"{len(want):>6} triples ({n_bn:>4} touch a bnode)  "
              f"ground-exact={'y' if exact else 'N'} isomorphic={'y' if iso else 'N'}"
              + ("" if same else
                 f"   MISMATCH: {len(ground_w - ground_g)} missing, "
                 f"{len(ground_g - ground_w)} extra"))

    scratch.cleanup()
    if n_compared == 0:
        print("  !! nothing was actually compared -- the pass would be vacuous")
        return False
    print(f"  ({n_compared} files compared)")
    return ok


def rdf_files(base: Path) -> list[Path]:
    """The RDF files below ``base`` in the twin's order: by the components of
    their path relative to ``base``, compared as strings. That is POSIX's own
    order; Windows sorts paths without regard to case, so sorting the paths
    themselves gave the side files' rows another order there."""
    return sorted((p for p in base.rglob("*")
                   if p.is_file() and p.suffix.lower() in RDF_EXT),
                  key=lambda p: p.relative_to(base).parts)


def prune_empty_dirs(root: Path) -> int:
    """Remove every directory below ``root`` that holds no file, deepest
    first, and return how many; never ``root`` itself. hash_one makes a file's
    folder before it parses the file, so a file that failed leaves one."""
    import os
    top = longpath(root)
    n = 0
    for dirpath, _dirs, _files in os.walk(top, topdown=False):
        if dirpath != top and not os.listdir(dirpath):
            os.rmdir(dirpath)
            n += 1
    return n


def scan_nt(nt: Path) -> tuple[int, bool]:
    """(statements, mentions) of an output file: its lines -- the sink writes
    one N-Triples line per statement, each ending with a line feed -- and
    whether its text mentions ontologydesignpatterns.org, in any letter case.
    The walk reads every file of the tree with this, hashed afresh or resumed,
    so that its README describes the whole twin."""
    n = 0
    found = False
    keep = len(ODP_DOMAIN) - 1
    tail = b""
    with open(longpath(nt), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            n += chunk.count(b"\n")
            if not found:
                window = tail + chunk.lower()
                found = ODP_DOMAIN in window
                tail = window[-keep:]
    return n, found


def human_size(n: int) -> str:
    """``n`` bytes in binary units with one decimal: 1.1 GiB, 397.0 MiB, 512 B."""
    if n < 1024:
        return f"{n} B"
    size = float(n)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        size /= 1024
        if size < 1024 or unit == "TiB":
            break
    return f"{size:.1f} {unit}"


def build_environment() -> dict:
    """The versions the README records: Python, rdflib, pyparsing, libexpat
    (pyexpat.EXPAT_VERSION, the library rdflib's RDF/XML parser runs on) and
    html5rdf ("" when it cannot be imported)."""
    import importlib.metadata
    import importlib.util
    import platform
    import pyexpat

    import rdflib
    try:
        import pyparsing
        pp = pyparsing.__version__
    except ImportError:
        pp = "(not installed)"
    h5 = ""
    if importlib.util.find_spec("html5rdf") is not None:
        try:
            h5 = importlib.metadata.version("html5rdf")
        except importlib.metadata.PackageNotFoundError:
            h5 = "(version unknown)"
    return {"python": platform.python_version(), "rdflib": rdflib.__version__,
            "pyparsing": pp, "libexpat": pyexpat.EXPAT_VERSION.removeprefix("expat_"),
            "html5rdf": h5}


def map_row(src: Path, rel: Path) -> dict:
    """format_map.csv's row for ``src`` at ``rel`` in the corpus. Paths are
    relative to the corpus, with forward slashes (as in MANIFEST.csv)."""
    return {"file_hashed": rel.with_suffix(".nt").as_posix(),
            "file_plain": rel.as_posix(),
            "original_format": src.suffix.lower().lstrip("."),
            "bytes_plain": src.stat().st_size}


def failure_row(src: Path, rel: Path, err: str) -> dict:
    """hash_failures.csv's row, of the twin and of a hashed view: the parser's
    message names the file by its place in the corpus, never by the machine's
    path. hash_one opens the file as longpath(src), with the long-path prefix
    on Windows, so that spelling, the plain one and ``src`` itself are all
    replaced. Then the last resort, as parse_graph_format's
    (hide_machine_location), on the first 2000 characters: the file's location
    quoted another way (another root, a resolved link) is replaced too. Only
    then is the message cut (cut_detail)."""
    from odpqual.entities import hide_machine_location, relative_location
    name = rel.as_posix()
    prefix = "\\\\?\\"
    opened = longpath(src)
    for s in (opened, str(src)):
        plain = s[len(prefix):] if s.startswith(prefix) else s
        for p in (Path(s), Path(plain)):
            err = relative_location(err, p, name)
    err = hide_machine_location(err[:2000], src, name)
    return {"file": name, "reason": "parse_error", "detail": cut_detail(err)}


def cut_detail(err: str, limit: int = 300) -> str:
    """``err`` ("Kind: message") with its message cut to ``limit`` characters.

    Cut only once the machine's path in it is replaced: a message cut first was
    cut at another place under every root, so two builds of one corpus gave
    other hash_failures.csv bytes, and under a deep root (the ~100-character
    ids repeat in the path) the cut went through the path and left part of it.
    """
    kind, sep, msg = err.partition(": ")
    return kind + sep + msg[:limit] if sep else err[:limit]


def read_exclusions(path: Path) -> list[dict]:
    """The files --exclude names: path (relative to the corpus, forward
    slashes), licence and reason, in the order given."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = [{c: (r.get(c) or "").strip() for c in EXCLUSION_COLUMNS}
                for r in csv.DictReader(fh)]
    for r in rows:
        r["path"] = r["path"].replace("\\", "/")
    return [r for r in rows if r["path"]]


def dropped_rows(name: str, counts) -> list[dict]:
    """dropped_statements.csv's rows for the file at ``name`` (relative to the
    corpus, forward slashes): one per reason with statements left out, by
    reason."""
    return [{"file": name, "reason": r, "statements": int(n)}
            for r, n in sorted(counts.items()) if n > 0]


def read_dropped(path: Path) -> dict[str, list[dict]]:
    """The rows of an existing dropped_statements.csv, by file. A resumed walk
    cannot recount the files it skips and takes their rows from here."""
    out: dict[str, list[dict]] = {}
    if not Path(longpath(path)).is_file():
        return out
    with open(longpath(path), encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["file"], []).append(
                {"file": r["file"], "reason": r["reason"], "statements": int(r["statements"])})
    return {f: sorted(rs, key=lambda r: r["reason"]) for f, rs in out.items()}


def read_journal(path: Path) -> tuple[dict[str, list[dict]], int]:
    """The rows of dropped_statements.journal by file, and the length in bytes
    of its complete lines (main truncates the journal to it before appending).

    The rows of one file are appended together, sorted by reason (Journal), so
    a row that names another file, or a reason not after the one before it,
    begins a file's rows anew: a file hashed again after a kill has its last
    rows. A last line without its line feed is a write that a kill cut, and is
    ignored; any other line that is not a row stops the walk."""
    import io
    p = Path(longpath(path))
    if not p.is_file():
        return {}, 0
    data = p.read_bytes()
    size = data.rfind(b"\n") + 1
    rd = csv.reader(io.StringIO(data[:size].decode("utf-8"), newline=""))
    header = next(rd, None)
    if header is not None and header != DROPPED_COLUMNS:
        sys.exit(f"{path.name}: its first line is not {','.join(DROPPED_COLUMNS)}, so it is "
                 "not a journal of hash_corpus.py. Delete it and hash again with --force.")
    out: dict[str, list[dict]] = {}
    last = ("", "")
    for r in rd:
        if len(r) != 3 or not r[0] or not r[1] or not re.fullmatch(r"[0-9]+", r[2]) \
                or int(r[2]) == 0:
            sys.exit(f"{path.name}, line {rd.line_num}: {','.join(r)!r} is not a row "
                     f"{','.join(DROPPED_COLUMNS)}, and only the last line can be cut by a "
                     "kill. Delete the journal and hash again with --force.")
        f, reason, n = r
        if f != last[0] or reason <= last[1]:
            out[f] = []
        out[f].append({"file": f, "reason": reason, "statements": int(n)})
        last = (f, reason)
    return out, size


class Journal:
    """dropped_statements.journal: the rows of each file a walk hashes
    afresh, appended in one write and flushed before the file's ``.nt`` is
    moved into place (hash_one's before_replace). Flushed, not synced: it
    survives a killed process, not a crash of the machine."""

    def __init__(self, path: Path):
        self.path = path
        self._fh = None

    def add(self, rows: list[dict]) -> None:
        if not rows:
            return
        import io
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator=EOL)
        if self._fh is None:
            p = Path(longpath(self.path))
            fresh = not p.is_file() or p.stat().st_size == 0
            self._fh = open(longpath(self.path), "a", encoding="utf-8", newline="")
            if fresh:
                w.writerow(DROPPED_COLUMNS)
        w.writerows([r["file"], r["reason"], r["statements"]] for r in rows)
        self._fh.write(buf.getvalue())
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def remove_part_files(root: Path) -> int:
    """Remove every ``*.part`` file below ``root`` and return how many: the
    files hash_one and write_rows were writing when a run was killed. A
    finished twin holds none."""
    import os
    n = 0
    for dirpath, _dirs, files in os.walk(longpath(root)):
        for f in files:
            if f.endswith(".part"):
                os.remove(os.path.join(dirpath, f))
                n += 1
    return n


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    """A side file of the twin, with LF line endings like the release tables,
    written to ``<name>.part`` and then moved into place: a run killed
    meanwhile leaves the earlier file whole, and a resumed walk reads
    dropped_statements.csv."""
    part = path.with_name(path.name + ".part")
    with part.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, columns, lineterminator=EOL)
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def count(n: int, noun: str) -> str:
    """``n`` and ``noun``, plural unless ``n`` is 1: "1 file", "9 statements"."""
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def wrap(text: str) -> str:
    """A paragraph of the README, wrapped for a reader of the raw file."""
    return textwrap.fill(text, width=79, break_long_words=False, break_on_hyphens=False)


def licence_name(licence: str) -> str:
    """A licence as a reader names it: a Creative Commons licence by its short
    name, "CC BY-ND 3.0", however it is written (RX_CC_LICENCE); any other as
    recorded, in backticks."""
    text = " ".join(licence.split())
    m = RX_CC_LICENCE.search(text)
    if m:
        return f"CC {m.group(1).upper().replace('_', '-')} {m.group(2)}"
    return f"`{text}`"


def licence_left_out(excluded: list[dict], corpus: str) -> str:
    """The README's paragraph on the files left out for their licence: how
    many, then how many by reason (recorded licence, own licence statement,
    any other wording) and licence (licence_name), each group in name order."""
    groups: dict[str, Counter] = {EXCLUDED_BY_LICENCE: Counter(), EXCLUDED_BY_STATEMENT: Counter(),
                                  "": Counter()}
    for r in excluded:
        groups[r["reason"] if r["reason"] in groups else ""][licence_name(r["licence"])] += 1
    clauses = []
    for reason, names in groups.items():
        for name, n in sorted(names.items()):
            if reason == EXCLUDED_BY_LICENCE:
                clauses.append(f"{n:,} under {name} by {'its' if n == 1 else 'their'} "
                               "recorded licence")
            elif reason == EXCLUDED_BY_STATEMENT:
                clauses.append(f"{n:,} whose own licence statement is {name}")
            else:
                clauses.append(f"{n:,} under {name}")
    terms = [t for t, used in (("the recorded licence", groups[EXCLUDED_BY_LICENCE]),
                               ("the own licence statement", groups[EXCLUDED_BY_STATEMENT]))
             if used]
    if len(terms) == 2:
        where = ("The recorded licence is the column `license_spdx` of `../provenance.csv`, the "
                 "own licence statement its column `license_in_file`. ")
    elif terms:
        column = "license_spdx" if groups[EXCLUDED_BY_LICENCE] else "license_in_file"
        where = (f"{terms[0][0].upper()}{terms[0][1:]} is the column `{column}` of "
                 "`../provenance.csv`. ")
    else:
        where = ""
    n = len(excluded)
    listed = ", ".join(clauses[:-1]) + " and " + clauses[-1] if len(clauses) > 1 else clauses[0]
    # the reasons the rows give: "their licence" alone read as the recorded one,
    # which for a file left out for its own statement allows adaptations
    pron = "its" if n == 1 else "their"
    why = (f"{pron} licence" if groups[""] or not terms
           else " or ".join(f"{pron} {t.removeprefix('the ')}" for t in terms))
    return wrap(
        f"**Left out for their licence.** {count(n, 'file')} of `../{corpus}` "
        f"{'is' if n == 1 else 'are'} not here, because {why} "
        f"allows no adaptations and hashing adapts a file: {listed}. {where}"
        f"`licence_exclusions.csv` lists each one (path, licence, reason); the plain files are "
        f"in `../{corpus}`, unchanged, and the pattern files attached to them are hashed here as "
        "usual.")


def readme(name: str, corpus: str, *, n_hashed: int, n_files: int, n_statements: int,
           n_failed: int, excluded: list[dict], dropped: dict, n_odp: int, largest: int,
           env: dict) -> str:
    """The twin's README.md: the same text for the same corpus and environment.

    ``dropped`` maps a reason (HashingSink) to (statements, files) left out;
    ``n_odp`` counts the files whose text mentions ontologydesignpatterns.org
    (scan_nt); ``largest`` is the byte size of the largest plain file hashed;
    ``env`` is build_environment()'s record.
    """
    left_out = "" if not excluded else f"\n{licence_left_out(excluded, corpus)}\n"
    readable = "\n".join(
        f"- {VOCABULARY_NAMES[ns]}: `{ns}`" if ns in VOCABULARY_NAMES else f"- `{ns}`"
        for ns in protected_prefixes() if ns != CPANN)
    n_cp, f_cp = dropped.get("cpann", (0, 0))
    n_nr, f_nr = dropped.get("not_rdf", (0, 0))
    n_dropped = n_cp + n_nr
    counted = (f"This tree leaves out {count(n_cp, 'statement')} of the first kind in "
               f"{count(f_cp, 'file')} and\n{n_nr:,} of the second in {count(f_nr, 'file')}; "
               f"`{DROPPED_FILE}` lists\nthem per file and reason." if n_dropped else
               f"No file of this tree has either kind, so there is no `{DROPPED_FILE}`.")
    families = ", ".join(COPYLEFT_FAMILIES[:-1]) + " and " + COPYLEFT_FAMILIES[-1]
    if env["html5rdf"]:
        built = f"with html5rdf {env['html5rdf']} installed"
        same = "With the same versions, html5rdf included,"
    else:
        built = "without html5rdf"
        same = "With the same versions and without html5rdf,"
    # a folder without this tree: run next to an unpacked twin, the command
    # resumed it, hashed nothing and reproduced nothing
    if excluded:
        where = (f"in a folder that holds `{corpus}` and a copy of this tree's "
                 f"`licence_exclusions.csv` but no `{name}`")
        command = (f"python pipeline/hash_corpus.py --corpus {corpus} --out {name} "
                   "--exclude licence_exclusions.csv")
    else:
        where = f"in a folder that holds `{corpus}` but no `{name}`"
        command = f"python pipeline/hash_corpus.py --corpus {corpus} --out {name}"
    # every RDF file of the corpus is rewritten, could not be parsed (both in
    # format_map.csv) or is left out for its licence (--exclude names RDF files
    # of the corpus only), so the last line accounts for all of them
    total = n_files + len(excluded)
    n_out = total - n_hashed
    if n_out > 0:
        held = (f"{n_hashed:,} of its {count(total, 'RDF file')} as N-Triples, with every "
                f"identifier hashed; the last line says why the other "
                f"{'is' if n_out == 1 else f'{n_out:,} are'} not here.")
    else:
        held = "its RDF files as N-Triples, with every identifier hashed."
    intro = wrap(f"IRI-anonymised twin of [`{corpus}`](../{corpus}): {held} Literal text is "
                 "kept, and two kinds of statement are left out (below).")

    def be(n: int) -> str:
        return "is" if n == 1 else "are"
    others = []
    if n_failed:
        others.append(f"{n_failed:,} could not be parsed (see `hash_failures.csv`)")
    if excluded:
        others.append(f"{len(excluded):,} {be(len(excluded))} left out for "
                      f"{'its' if len(excluded) == 1 else 'their'} licence "
                      "(see `licence_exclusions.csv`)")
    files = (f"Files: {n_hashed:,} of the {count(total, 'RDF file')} of `../{corpus}` "
             f"{be(n_hashed)} rewritten here" + ("; " + ", and ".join(others) if others else "")
             + f". Statements: {n_statements:,} {be(n_statements)} written (lines; a statement "
             f"repeated in a file is written each time), and {n_dropped:,} {be(n_dropped)} left "
             "out" + (f" (see `{DROPPED_FILE}`)" if n_dropped else "") + ".")
    reproduce = wrap(
        f"{same} hashing the same corpus again gives byte-identical files on any machine: "
        f"{where}, run `{command}` (`pipeline/` of the source repository). The command resumes "
        f"an existing `{name}`: it hashes only the files that have no `.nt` there (`--force` "
        "hashes every file again). This README quotes "
        "the two folder names, in its title and its links, so its own bytes depend on them "
        "too. The files' bytes depend on the versions: rdflib's parsers decide the order of "
        "the statements (hence the blank-node numbers) and the normalised form of literals; "
        "libexpat decides which RDF/XML names are well-formed, so another version can parse a "
        "file this one rejects, or the reverse; with html5rdf installed, rdflib rewrites "
        "rdf:HTML literals; before Python 3.11, rdflib parses dates through isodate, which "
        "writes some of them differently. pyparsing, which rdflib uses for SPARQL, is "
        "recorded because the release pins it with rdflib. The CSV files and this README end "
        "their lines with LF.")
    return f"""\
# {name}

{intro}

## What differs from the plain corpus

**Identifiers.** Every IRI, as subject, predicate or object and as the datatype
of a literal, is replaced by `{HASH_PREFIX}` + the SHA-1 of
the IRI's UTF-8 bytes in URL-safe base64 without `=` padding, 27 characters
(`build_release.hash_iri`, `pipeline/build_release.py`), so an entity reused by
two ontologies keeps one identifier. Only the IRIs of these vocabularies are
left as they are:

{readable}

RDF, RDFS, OWL, XSD and XML are the language's own vocabularies, so the files
keep their RDF and OWL meaning. The others are the annotation vocabularies of
the quality gate (`pipeline/odpqual/entities.py`): they stay readable, so that
the gate strips a statement whose predicate is in one of them from a file here
as from its plain original. Blank nodes are numbered per file in order of
first appearance (`_:b1`, `_:b2`, ...).

**Left out.** Two kinds of statement are not written. First, every statement
that uses an IRI of CPANN, the annotation schema of ontologydesignpatterns.org
(`{CPANN}`),
as subject, predicate or object or as the datatype of a literal (reason
`cpann`). Second, every statement that RDF does not allow but rdflib's Turtle
and N3 parsers accept: a literal as subject, a predicate that is not an IRI,
or an N3 variable or formula as a term (reason `not_rdf`).
{counted}

**Literals.** Literal text is not hashed. rdflib writes a literal of a datatype
it knows in rdflib's normalised form, which is not XSD's canonical form, so its
lexical form here can differ from the source's:
`"2021-04-03T14:11:01Z"^^xsd:dateTime` is written
`"2021-04-03T14:11:01+00:00"^^xsd:dateTime`, and `"1.0E-5"^^xsd:float` is
written `"1e-05"^^xsd:float`. A literal of a hashed datatype keeps the lexical
form rdflib read.

## Why an anonymised twin exists

A detection method evaluated on the plain corpus can cheat: it can recognise
`ontologydesignpatterns.org` namespaces instead of learning structure. Here no
identifier names an ODP namespace: every IRI outside the vocabularies above is
hashed, and the statements that use CPANN are left out. Literal text is kept,
though, and in {count(n_odp, 'file')} of this tree it still mentions
ontologydesignpatterns.org (in any letter case); since no vocabulary above is
an ODP one and every other IRI is hashed, each such mention is inside a
literal. An evaluation that must exclude such hints should drop literals
first: `odpqual.entities.strip_annotations` drops every statement with a
literal object. Use this form to **evaluate** detection methods and the plain
form to **inspect** or **curate**.

## Things to know before using it

**Serialisation.** Every `.nt` file is N-Triples, one statement per line,
whatever the original serialisation was. Hashing streams: each statement is
written as the parser reads it, without building the file's graph in memory as
re-serialising RDF/XML would (the plain files hashed here are up to
{human_size(largest)}); only a file that only rdflib's N3 parser reads, which
does not stream, is read into memory first. `format_map.csv` gives the
original extension and byte size of every file of `../{corpus}` not left out
for its licence, those that could not be parsed included: they have no `.nt`
here, and `hash_failures.csv` lists them.

**Paths are not hashed.** Directory and file names still carry ontology ids, so
this tree aligns with `../{corpus}`, `../MANIFEST.csv` and the view tables.
The anonymisation covers identifiers *inside* the files. If an experiment must
not see ontology identity either, read through `format_map.csv` and rename.

**Relative IRIs.** An IRI written relative to its file (`#x`, `x`, `../x`,
`rdf:about=""`) is resolved against the file's fixed base,
`{CORPUS_BASE}<dataset>/<id>/<file>`, as the quality gate resolves it, and
then hashed; never against the folder the corpus was unpacked to.

**Reproducing it.** This tree was built with Python {env["python"]}, rdflib
{env["rdflib"]}, pyparsing {env["pyparsing"]} and libexpat {env["libexpat"]}
(`pyexpat.EXPAT_VERSION`), {built}.
{reproduce}

## Licences

Every `.nt` file here is a hashed copy of a third-party file, that is, an
adaptation, and stays under its own licence (`../provenance.csv`, column
`license_spdx`, and THIRD_PARTY.md in the source repository). Files under a
share-alike or copyleft licence -- in this release
{families} --
are adaptations under those same licences.
{left_out}
{files}
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True,
                    help="the plain corpus directory, e.g. release-iri/corpus")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <corpus>-hashed)")
    ap.add_argument("--force", action="store_true",
                    help="re-hash files whose output already exists")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N files (smoke test)")
    ap.add_argument("--self-test", action="store_true",
                    help="check the streaming transform against the in-memory one and exit")
    ap.add_argument("--exclude", type=Path, default=None,
                    help="CSV (path,licence,reason; paths relative to the corpus, forward "
                         "slashes) of files left out of the twin because their licence "
                         "allows no adaptations; written to licence_exclusions.csv")
    args = ap.parse_args()

    problems = environment_problems()
    if problems:
        sys.exit("hash_corpus.py does not run in this environment:\n  "
                 + "\n  ".join(problems))
    corpus: Path = args.corpus
    if not corpus.is_dir():
        sys.exit(f"not a directory: {corpus}")
    out: Path = args.out or corpus.parent / f"{corpus.name}-hashed"

    sink_cls = make_sink_class()

    if args.self_test:
        print(f"== self-test: streaming vs in-memory transform ({corpus}) ==")
        ok = self_test(corpus, sink_cls)
        print("  ->", "identical on every sampled file" if ok else "DIVERGENCE")
        sys.exit(0 if ok else 1)

    # Enumerate through the \\?\ prefix. A bare rglob calls is_file() on paths
    # past MAX_PATH; pathlib swallows the resulting OSError and returns False, so
    # 13 files -- the longest GitHub-derived ids -- were dropped from the work
    # list with no error, and a coverage check that enumerated the same way
    # confirmed itself. Both sides must use the prefix or neither is trustworthy.
    base = Path(longpath(corpus))
    cands = rdf_files(base)
    if args.limit:
        cands = cands[:args.limit]
    excluded = read_exclusions(args.exclude) if args.exclude else []
    names = {p.relative_to(base).as_posix() for p in cands}
    unknown = [r["path"] for r in excluded if r["path"] not in names]
    if unknown:
        sys.exit(f"--exclude names {len(unknown)} file(s) that are not RDF files of "
                 f"{corpus}: {', '.join(unknown[:10])}")
    skip = {r["path"] for r in excluded}
    total_bytes = sum(p.stat().st_size for p in cands)
    print(f"== hash_corpus: {len(cands):,} RDF files, "
          f"{total_bytes / 2**30:.2f} GiB, {len(skip)} excluded -> {out}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    failures: list[dict] = []
    fmt_rows: list[dict] = []
    drop_rows: list[dict] = []
    # The counts of the files a resumed walk skips: dropped_statements.csv's
    # rows, and then the journal's, which replace a file's listed rows (the
    # files an interrupted run hashed). --force recounts every file and takes
    # no row, but keeps the journal and appends to it: killed in turn, it
    # leaves .nt files of the earlier run, whose rows are only there.
    journal = Journal(out / JOURNAL_FILE)
    journaled, size = read_journal(journal.path)
    if Path(longpath(journal.path)).is_file() \
            and Path(longpath(journal.path)).stat().st_size > size:
        import os
        os.truncate(longpath(journal.path), size)          # the line a kill cut
    if args.force:
        listed = {}
    else:
        listed = read_dropped(out / DROPPED_FILE)
        listed.update(journaled)
        if journaled:
            print(f"[..] {JOURNAL_FILE}: the rows of {len(journaled):,} file(s) an interrupted "
                  "run hashed", flush=True)
    n_done = n_skip = n_triples = n_odp = largest = 0
    t0 = time.time()
    todo = [p for p in cands if p.relative_to(base).as_posix() not in skip]

    for src in (p for p in cands if p.relative_to(base).as_posix() in skip):
        stale = out / src.relative_to(base).with_suffix(".nt")
        if Path(longpath(stale)).exists():      # hashed by an earlier run
            Path(longpath(stale)).unlink()
            print(f"[--] removed {stale.relative_to(out).as_posix()}: now excluded", flush=True)

    try:
        for i, src in enumerate(todo, 1):
            rel = src.relative_to(base)   # base is the \?\-prefixed corpus
            dst = out / rel.with_suffix(".nt")
            fmt_rows.append(map_row(src, rel))

            if not args.force and Path(longpath(dst)).exists():
                n_skip += 1
                n, mentions = scan_nt(dst)
                n_triples += n
                n_odp += mentions
                largest = max(largest, src.stat().st_size)
                drop_rows += listed.get(rel.as_posix(), [])
            else:
                counts: Counter = Counter()
                name = rel.as_posix()
                # the counts reach the journal before the .nt is in place
                n, err = hash_one(src, dst, sink_cls, name=name, dropped=counts,
                                  before_replace=lambda: journal.add(dropped_rows(name, counts)))
                if err:
                    failures.append(failure_row(src, rel, err))
                else:
                    n_done += 1
                    n_triples += n
                    n_odp += scan_nt(dst)[1]
                    largest = max(largest, src.stat().st_size)
                    mine = dropped_rows(name, counts)
                    if mine:
                        print(f"[left out] {name}: " + ", ".join(
                            f"{r['reason']} {r['statements']}" for r in mine), flush=True)
                    drop_rows += mine

            if i % 200 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[..] {i:>5}/{len(todo)}  hashed={n_done} resumed={n_skip} "
                      f"failed={len(failures)}  {n_triples:,} triples  "
                      f"{el / 60:.1f} min", flush=True)
    finally:
        journal.close()

    n_parts = remove_part_files(out)
    if n_parts:
        print(f"[--] removed {n_parts} *.part file(s) of a run that was killed", flush=True)
    n_pruned = prune_empty_dirs(out)
    if n_pruned:
        print(f"[--] removed {n_pruned} folder(s) without a file (files that failed)", flush=True)

    write_rows(out / "format_map.csv", fmt_rows,
               ["file_hashed", "file_plain", "original_format", "bytes_plain"])
    if failures:
        write_rows(out / "hash_failures.csv", failures, ["file", "reason", "detail"])
    if excluded:
        write_rows(out / "licence_exclusions.csv", excluded, EXCLUSION_COLUMNS)
    if drop_rows:
        write_rows(out / DROPPED_FILE, drop_rows, DROPPED_COLUMNS)
    elif (out / DROPPED_FILE).exists():       # an earlier run's, for other files
        (out / DROPPED_FILE).unlink()

    by_reason: Counter = Counter()
    files_by_reason: Counter = Counter()
    for r in drop_rows:
        by_reason[r["reason"]] += r["statements"]
        files_by_reason[r["reason"]] += 1          # one row per (file, reason)
    part = out / "README.md.part"
    part.write_text(
        readme(out.name, corpus.name, n_hashed=n_done + n_skip, n_files=len(todo),
               n_statements=n_triples, n_failed=len(failures), excluded=excluded,
               dropped={r: (by_reason[r], files_by_reason[r]) for r in by_reason},
               n_odp=n_odp, largest=largest, env=build_environment()),
        encoding="utf-8", newline=EOL)
    part.replace(out / "README.md")
    # the list holds every count now; a kill before this line leaves both
    if Path(longpath(journal.path)).exists():
        Path(longpath(journal.path)).unlink()

    why = ", ".join(f"{r} {n:,}" for r, n in sorted(by_reason.items()))
    el = (time.time() - t0) / 60
    print(f"[OK] {out.name}: {n_done} hashed, {n_skip} resumed, "
          f"{len(failures)} failures, {n_triples:,} triples, "
          f"{sum(by_reason.values()):,} statements left out" + (f" ({why})" if why else "")
          + f", {el:.1f} min")


if __name__ == "__main__":
    main()
