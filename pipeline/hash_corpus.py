"""Build the IRI-anonymised twin of a release corpus: ``corpus`` -> ``corpus-hashed``.

Why this is not ``build_release.py --hash``
-------------------------------------------
``--hash`` builds the hashed sibling of every *view*. A view is CSV only, so it
is cheap and ``hash_dataset`` handles it well. The corpus is a different problem:
6,345 RDF files and 2.7 GiB, in which seven of the eight OBO ontologies -- that
is, essentially the whole OBO portion the paper reports per-portion results for
-- are single files between 60 MiB and 400 MiB, with ``noOBO/cco/cco.owl`` at
1.1 GiB. Parsing those into an rdflib ``Graph`` needs far more memory than is
available, so ``hash_dataset``'s ``--hash-max-mb`` escape hatch would silently
drop a reported portion from the release. A hashed corpus missing its OBO
portion is not a usable twin of the plain one.

How the memory problem goes away
--------------------------------
The hash is a pure function of a single IRI string, so **no IRI's output
depends on any other term or triple**. The rewrite is therefore context-free
and the whole job streams: this module parses with a write-through store whose
``add`` serialises the hashed triple and immediately forgets it. No
intermediate graph is ever built. The one thing a file's store keeps is the
number it gave each blank node (below): about 0.2 KB per distinct blank node,
0.5 GiB for the 2.4 million of noOBO/cco.

One twin on every machine
-------------------------
Hashing the same corpus twice, on any machine, gives byte-identical files (with
the same rdflib, whose parser decides the order of the triples and the normal
form of literals; the README records its version):

* an IRI written relative to its file resolves against the file's fixed base,
  ``file:///odp-reuse/corpus/<dataset>/<id>/<file>`` (odpqual.entities.base_iri),
  never against the folder the corpus sits in. Up to v2.0.0's candidate it
  resolved against the file's absolute path, so the v1.4.0 twin was built
  against three bases (the authors' machine and two runner folders);
* blank nodes are numbered per file in order of first appearance, ``_:b1``,
  ``_:b2``, ...; rdflib mints random labels on every parse;
* format_map.csv, hash_failures.csv, licence_exclusions.csv and README.md end
  their lines with LF, as the release tables do;
* format_map.csv and hash_failures.csv list the files in the order of their
  path's components compared as strings (rdf_files), POSIX's order, on Windows
  too, which sorts paths without regard to case.

Files a licence keeps out
-------------------------
Hashing adapts a file. ``--exclude`` names corpus files whose licence allows no
adaptations (CSV: path,licence,reason): they are not hashed, and
licence_exclusions.csv lists them, so that a validator can tell a deliberate
exclusion from a lost file. The plain corpus holds them unchanged.

Because the rewrite is term-wise identical to ``hash_dataset``'s, the two
produce the same set of triples for the same input; ``--self-test`` asserts that
against the in-memory implementation rather than asking the reader to trust it.

Output format
-------------
Every hashed file is written as N-Triples (``.nt``). Re-serialising RDF/XML
requires the whole graph in memory, which is the very thing being avoided, and
N-Triples is the format a detection experiment wants anyway -- line-oriented and
streamable. The plain corpus keeps the original serialisations, so nothing is
lost. ``format_map.csv`` records the original extension for every file.

Usage
-----
    python pipeline/hash_corpus.py --corpus release-iri/corpus
    python pipeline/hash_corpus.py --corpus release-iri/corpus --self-test
    python pipeline/hash_corpus.py --corpus release-iri/corpus --limit 20
    python pipeline/hash_corpus.py --corpus release-iri/corpus --exclude licence_exclusions.csv

The walk is resumable: a file whose output already exists is skipped, so an
interrupted run continues where it stopped. ``--force`` re-does everything.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_release import HASH_PREFIX, hash_iri, hash_protected, hash_token, longpath  # noqa: E402
from odpqual.entities import CORPUS_BASE, base_iri, corpus_name  # noqa: E402

RDF_EXT = (".owl", ".ttl", ".rdf", ".xml", ".nt", ".n3", ".trig", ".jsonld")
EOL = "\n"          # the side files end lines with LF, as the release tables do
EXCLUSION_COLUMNS = ["path", "licence", "reason"]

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


def protected_prefixes() -> tuple[str, ...]:
    """IRI prefixes left intact: rdf:, rdfs:, owl:, xsd:, xml: and every
    annotation namespace odpqual strips (build_release.hash_protected), so that
    the gate's annotation stripping removes the same triples from a hashed file
    as from its plain original."""
    return hash_protected()


def make_sink_class():
    """Build the write-through Store class (imports rdflib lazily)."""
    from rdflib import BNode, URIRef
    from rdflib.plugins.serializers.nt import _nt_row
    from rdflib.store import Store

    PROTECTED = protected_prefixes()

    class HashingSink(Store):
        """A store that hashes each incoming triple, writes it, and forgets it.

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

        # -- the transform -------------------------------------------------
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
            return t  # Literals pass through, exactly as hash_dataset does.

        def add(self, triple, context=None, quoted=False):
            s, p, o = triple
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


def hash_one(src: Path, dst: Path, sink_cls,
             max_inmemory_mb: float = 64.0, name: str | None = None) -> tuple[int, str]:
    """Stream-hash ``src`` into ``dst``. Returns ``(n_triples, error)``.

    ``max_inmemory_mb`` bounds the non-streaming fallback described at the end of
    this function: files above it are reported as failures rather than risking the
    memory blow-up the streaming design exists to avoid.

    ``name`` is the file's path relative to the corpus root; relative IRIs
    resolve against its fixed base (odpqual.entities.base_iri), the base the
    gate uses. Default: read from ``src`` (odpqual.entities.corpus_name).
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
                n = sink.n_triples
            Path(longpath(tmp)).replace(longpath(dst))
            return n, ""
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
    # path exists for the multi-hundred-megabyte OBO files, which are RDF/XML and
    # never reach this branch. The cap keeps it that way.
    #
    # The formats are parse_graph's (FORMAT_ORDER mirrors it), read as the
    # streaming path reads: from a handle, with the same publicID. parse_graph
    # itself opens p.as_posix(), which rdflib cannot open through the \\?\
    # prefix the walk passes on Windows, so calling it lost every such file.
    #
    # The triples are written in the order the parser added them: a graph
    # iterates over a set, whose order follows the random blank-node labels, so
    # `for triple in g` gave other bytes on every run.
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
                    seen: set = set()
                    for triple, ctx in added:
                        if ctx == g.identifier and triple not in seen and triple in g:
                            seen.add(triple)
                            sink.add(triple)
                    n = sink.n_triples
                Path(longpath(tmp)).replace(longpath(dst))
                return n, ""
            except Exception as exc:  # noqa: BLE001
                return 0, f"in-memory fallback failed: {type(exc).__name__}"

    return 0, first_error or "parse failed in every format"


def self_test(corpus: Path, sink_cls, n: int = 6) -> bool:
    """Assert the streaming transform matches the in-memory one, triple for triple.

    ``hash_dataset`` builds a graph, maps every term, and re-serialises. This
    module maps each term as it streams past. The claim that the two agree is
    worth checking rather than asserting, because everything downstream of the
    hashed corpus depends on it.
    """
    from rdflib import BNode, Graph, URIRef
    from rdflib.compare import isomorphic

    from odpqual.entities import parse_graph

    protected = protected_prefixes()

    def reference(g: Graph) -> set:
        """The in-memory transform, transcribed from build_release.hash_dataset."""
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
            return t

        return {(m(s), m(p), m(o)) for s, p, o in g}

    cands = [p for p in sorted(corpus.rglob("*"))
             if p.is_file() and p.suffix.lower() in RDF_EXT
             and 2_000 < p.stat().st_size < 3_000_000]
    if not cands:
        print("[!!] self-test: no suitably sized file found")
        return False
    step = max(1, len(cands) // n)
    sample = cands[::step][:n]

    ok = True
    n_compared = 0
    for src in sample:
        # The gate's own reader: it tries the formats in turn, as hash_one does,
        # so a Turtle file named .rdf is read here too.
        g, perr = parse_graph(src)
        if g is None:
            print(f"  !!  {src.name:<44} reference parse failed: "
                  f"{perr.split(':')[0]} -- cannot compare")
            ok = False
            continue
        want = reference(g)

        out = src.parent / (src.stem + ".selftest.nt")
        got_n, err = hash_one(src, out, sink_cls)
        if err:
            print(f"[!!] self-test parse failed: {src.name}: {err}")
            ok = False
            continue
        back = Graph()
        back.parse(out.as_posix(), format="nt")
        got = set(back)
        try:
            out.unlink()
        except OSError:
            pass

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


def count_triples(nt: Path) -> int:
    """The triples of an output file: the sink writes one N-Triples line per
    triple, each ending with a line feed. A resumed walk counts the files it
    skips with this, so that its README describes the whole twin."""
    n = 0
    with open(longpath(nt), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return n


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
    replaced; only then is the message cut (cut_detail)."""
    from odpqual.entities import relative_location
    name = rel.as_posix()
    prefix = "\\\\?\\"
    opened = longpath(src)
    for s in (opened, str(src)):
        plain = s[len(prefix):] if s.startswith(prefix) else s
        for p in (Path(s), Path(plain)):
            err = relative_location(err, p, name)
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


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    """A side file of the twin, with LF line endings like the release tables."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, columns, lineterminator=EOL)
        w.writeheader()
        w.writerows(rows)


def readme(name: str, corpus: str, n_hashed: int, n_files: int, n_triples: int,
           n_failed: int, excluded: list[dict]) -> str:
    """The twin's README.md: the same text for the same corpus, on any machine."""
    import rdflib

    licences = sorted({r["licence"] for r in excluded})
    left_out = "" if not excluded else f"""
**Left out for their licence.** {len(excluded)} file(s) of `../{corpus}` are not
here: their licence ({", ".join(licences)}) allows no adaptations, and hashing
adapts a file. `licence_exclusions.csv` lists each one (path, licence, reason);
the plain files are in `../{corpus}`, unchanged, and the pattern files attached
to them are hashed here as usual.
"""
    return f"""\
# {name}

IRI-anonymised twin of [`{corpus}`](../{corpus}). **Same content, same
reuse relations** -- only identifiers differ.

Every IRI is replaced by `{HASH_PREFIX}` + URL-safe base64 of its SHA-1, the same
function `build_release.py` uses for the hashed views, so all parts of the
release interoperate: an entity reused by two ontologies keeps one identifier
here too. RDF, RDFS, OWL and XSD IRIs are left intact so the files stay valid
OWL, and so are the annotation vocabularies the quality gate strips (SKOS, DC,
DCTERMS, CPANN, VANN, FOAF, ...; `pipeline/odpqual/entities.py`), so that
stripping them removes the same triples here as from the plain corpus.
Blank nodes are numbered per file in order of first appearance (`_:b1`,
`_:b2`, ...). Literals are untouched.

## Why an anonymised twin exists

A detection method evaluated on the plain corpus can cheat: it can recognise
`ontologydesignpatterns.org` namespace prefixes instead of learning structure.
Here that shortcut is gone, so a score reflects structural and semantic signal.
Use this form to **evaluate** detection methods and the plain form to **inspect**
or **curate**.

## Things to know before using it

**Serialisation.** Every file is N-Triples, whatever the original was. The
transform streams -- it never holds a whole graph -- because the OBO portion
includes single files up to 1.1 GiB that do not fit in memory as an rdflib graph.
Re-serialising RDF/XML would require exactly the graph being avoided.
`format_map.csv` gives the original extension and byte size for every file.

**Paths are not hashed.** Directory and file names still carry ontology ids, so
this tree aligns with `../{corpus}`, `../MANIFEST.csv` and the view tables.
The anonymisation covers identifiers *inside* the files. If an experiment must
not see ontology identity either, read through `format_map.csv` and rename.

**Relative IRIs.** An IRI written relative to its file (`#x`, `x`, `../x`,
`rdf:about=""`) is resolved against the file's fixed base,
`{CORPUS_BASE}<dataset>/<id>/<file>`, as the quality gate resolves it, and then
hashed; never against the folder the corpus was unpacked to.

**Reproducing it.** Hashing the same corpus again, on any machine, gives
byte-identical files with the same rdflib, whose parser decides the order of the
triples (hence the blank-node numbers) and the normal form of literals. This
tree was built with rdflib {rdflib.__version__}. The CSV files and this README end
their lines with LF.

## Licences

Every file here is a hashed copy of a third-party file, that is, an adaptation,
and stays under its own licence (`../provenance.csv`, column `license_spdx`, and
THIRD_PARTY.md in the source repository). Files under a share-alike licence
(CC BY-SA, CC BY-NC-SA) or a GPL-family licence (GPL, AGPL, LGPL) are
adaptations under those same licences.
{left_out}
Files: {n_hashed} of {n_files} rewritten, {n_triples:,} triples\
{f", {n_failed} could not be parsed (see `hash_failures.csv`)" if n_failed else ""}\
{f", {len(excluded)} left out for their licence (see `licence_exclusions.csv`)" if excluded else ""}.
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
    n_done = n_skip = n_triples = 0
    t0 = time.time()
    todo = [p for p in cands if p.relative_to(base).as_posix() not in skip]

    for src in (p for p in cands if p.relative_to(base).as_posix() in skip):
        stale = out / src.relative_to(base).with_suffix(".nt")
        if Path(longpath(stale)).exists():      # hashed by an earlier run
            Path(longpath(stale)).unlink()
            print(f"[--] removed {stale.relative_to(out).as_posix()}: now excluded", flush=True)

    for i, src in enumerate(todo, 1):
        rel = src.relative_to(base)   # base is the \?\-prefixed corpus
        dst = out / rel.with_suffix(".nt")
        fmt_rows.append(map_row(src, rel))

        if not args.force and Path(longpath(dst)).exists():
            n_skip += 1
            n_triples += count_triples(dst)
        else:
            n, err = hash_one(src, dst, sink_cls, name=rel.as_posix())
            if err:
                failures.append(failure_row(src, rel, err))
            else:
                n_done += 1
                n_triples += n

        if i % 200 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"[..] {i:>5}/{len(todo)}  hashed={n_done} resumed={n_skip} "
                  f"failed={len(failures)}  {n_triples:,} triples  "
                  f"{el / 60:.1f} min", flush=True)

    write_rows(out / "format_map.csv", fmt_rows,
               ["file_hashed", "file_plain", "original_format", "bytes_plain"])
    if failures:
        write_rows(out / "hash_failures.csv", failures, ["file", "reason", "detail"])
    if excluded:
        write_rows(out / "licence_exclusions.csv", excluded, EXCLUSION_COLUMNS)

    (out / "README.md").write_text(readme(out.name, corpus.name, n_done + n_skip, len(todo),
                                          n_triples, len(failures), excluded),
                                   encoding="utf-8", newline=EOL)

    el = (time.time() - t0) / 60
    print(f"[OK] {out.name}: {n_done} hashed, {n_skip} resumed, "
          f"{len(failures)} failures, {n_triples:,} triples, {el:.1f} min")


if __name__ == "__main__":
    main()
