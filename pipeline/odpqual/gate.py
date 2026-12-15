"""
The quality gate.

Each rule below has a stated justification, because the gate is the paper's
methodological contribution and not merely data hygiene. The gate is applied in
order; the first failing rule is recorded as ``drop_reason`` and later rules are
not evaluated (so counts partition cleanly).

  G1  PARSEABLE
      The ontology file must parse as RDF.
      Justification: an unparseable file cannot be analysed at all. 234 of 1,784
      audited GitHub files fail here. Excluding them is forced, not a choice.

  G2  NOT A PATTERN COPY  (the decisive rule)
      The ontology must not itself be a pattern. It fails if
        (a) an IRI it declares as owl:Ontology is the ontology IRI of a
            pattern: one listed in pattern_catalogue.csv (every IRI that a file
            of the four libraries, or a pattern file attached to a Paper &
            Repository or DOS-DP entry, declares as its ontology or version
            IRI; regenerated only with the gate, from the pinned sources that
            pattern_catalogue_sources.csv records) or one that its own pattern
            files declare, or
        (b) its file is byte-identical to one of its own pattern files, or
        (c) its WIDE entity set equals a pattern's WIDE entity set.
      Tested in that order; the first that holds is recorded:
      G2_pattern_copy:declares_pattern_iri(<pattern>), :identical_file,
      :identical_entities(<pattern>).
      Justification: a 100%-exact-IRI-match criterion is tautological on such
      files -- the "reuse" is the file being a copy of the pattern. On the
      previously published complete-reuse set of 49 ontologies, the namespace
      form of (a) flagged 14 and (b) 6, 16 distinct once combined with G3
      duplicates. Without this rule the benchmark measures file duplication,
      not reuse.

      Measured strictly: (a) tests the IRI the file declares as owl:Ontology, not
      any IRI it mentions, and tests equality with a pattern's IRI after
      normalisation (scheme, a leading "www.", host case and a trailing "#" or
      "/" ignored), never a namespace prefix. Testing "any rdf:about containing
      a pattern namespace" over-counts to 27/49, because it also flags
      ontologies that legitimately REFERENCE pattern classes -- which is the
      reuse being studied -- and a namespace also holds ontologies that are not
      patterns (Framester on ontologydesignpatterns.org). The declared IRIs are
      read before strip_annotations, which removes the owl:Ontology header; up
      to v1.4.0 they were read after it, so (a) never fired.

  G3  NOT A DUPLICATE
      Among files with identical content hashes, one representative is kept
      (lexicographically smallest id); the rest are dropped as duplicates.
      Justification: 233 of 1,862 GitHub files (12.5%) are byte-identical
      copies from forks and mirrors. Duplicates inflate every count and leak
      across any train/test split.

  G4  SUBSTANTIVE
      The ontology must contribute at least ``min_own_entities`` entities that
      are not supplied by its patterns.
      Justification: 626 of 1,784 GitHub files have (near-)empty entity sets --
      configs, metadata stubs, alignment files. They are not ontologies in the
      sense the study is about, and they cannot exhibit reuse.

  G5  HAS GROUND TRUTH
      At least one pattern must have a non-empty entity intersection with the
      ontology. Built-ins (xsd:, rdf:, rdfs:, owl:) are not entities
      (entities.py), so a shared datatype is not an intersection.
      Justification: required for any evaluation; an ontology with no pattern
      overlap carries no reuse signal and no ground truth to score against.

  G6  COMPLETE REUSE  (only for the complete-reuse variant)
      At least one pattern must have *all* of its entities present in the
      ontology, evaluated only on pairs that already passed G1-G5.
      Justification: this is the original complete-reuse criterion, but now
      computed after pattern copies and duplicates have been removed, so it can
      no longer be satisfied by a file being a copy of the pattern.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePath

from .entities import (
    collect_entities,
    declared_ontology_iris,
    parse_graph,
    relative_location,
    strip_annotations,
)

# Namespaces of the four integrated pattern libraries. No gate rule reads them:
# G2(a) compares exact ontology IRIs with PATTERN_CATALOGUE_CSV, because a
# namespace also holds ontologies that are not patterns (Framester and others
# on ontologydesignpatterns.org). odpstats.rq_stats reports imports into them.
PATTERN_LIBRARY_NAMESPACES: tuple[str, ...] = (
    "http://www.ontologydesignpatterns.org/",
    "http://ontologydesignpatterns.org/",
    "https://www.ontologydesignpatterns.org/",
    "https://ontologydesignpatterns.org/",
    "http://www.gong.manchester.ac.uk/odp/",
    "http://purl.obolibrary.org/obo/dosdp/",
    "http://www.hsu-ifa.de/ontologies/",     # IS-ODP (up to v1.4.0 wrongly hsu-hh.de/aut/)
)

# Every IRI that a pattern file declares as its ontology IRI (or version IRI):
# the files of the four libraries and the pattern files attached to the Paper &
# Repository and DOS-DP entries (GitHub attachments are library copies that each
# harvest takes from the library's HEAD, so they are not read). Generated by
# MultiSource/pattern_files.py catalogue, which writes the sources' versions and
# file digests to pattern_catalogue_sources.csv beside it. G2(a) reads two
# columns, norm_iri and pattern; the others document the row.
PATTERN_CATALOGUE_CSV = Path(__file__).resolve().with_name("pattern_catalogue.csv")

RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")

# Rules, in evaluation order. Used to keep report ordering stable.
RULES = ("G1_parse", "G2_pattern_copy", "G3_duplicate", "G4_substantive",
         "G5_has_gt", "G6_complete_reuse")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_web_iri(iri: str) -> bool:
    return str(iri).lower().startswith(("http://", "https://"))


def norm_iri(iri: str) -> str:
    """Scheme-, ``www.``-, host-case- and trailing-``#``/``/``-insensitive form
    of an IRI; the path keeps its case. Same as MultiSource/pattern_files.py."""
    s = (iri or "").strip()
    s = re.sub(r"^https?://", "", s, flags=re.I)
    host, sep, rest = s.partition("/")
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    return (host + sep + rest).rstrip("#/")


@lru_cache(maxsize=None)
def _read_catalogue(path: str) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["norm_iri"]: r["pattern"] for r in csv.DictReader(fh)}


def load_pattern_catalogue(path: Path | None = None) -> dict[str, str]:
    """{normalised pattern ontology IRI: pattern name} from the catalogue CSV
    (default PATTERN_CATALOGUE_CSV). Read once per path; do not modify it."""
    return _read_catalogue(str(path or PATTERN_CATALOGUE_CSV))


def in_pattern_library(iri: str, catalogue: dict[str, str] | None = None) -> bool:
    """True when ``iri`` is, after normalisation, a pattern's ontology IRI.

    Exact membership in the catalogue, never a namespace prefix: an entity
    (``agentrole.owl#Agent``) or another ontology in a library's namespace is
    not a pattern.
    """
    cat = load_pattern_catalogue() if catalogue is None else catalogue
    return is_web_iri(iri) and norm_iri(iri) in cat


def pattern_declared(iris, attached: dict[str, str],
                     catalogue: dict[str, str]) -> str:
    """The pattern whose ontology IRI is one of ``iris``, or "".

    ``iris`` are the IRIs an ontology declares as owl:Ontology; ``attached``
    maps the normalised IRIs its own pattern files declare to their stems and
    ``catalogue`` those of every known pattern (load_pattern_catalogue). An
    attached pattern names the match before the catalogue does.
    """
    for i in sorted(iris):
        if not is_web_iri(i):
            continue
        n = norm_iri(i)
        if n in attached:
            return attached[n]
        if n in catalogue:
            return catalogue[n]
    return ""


@dataclass
class OntologyRecord:
    """One row of MANIFEST.csv."""
    ontology_id: str
    dataset: str
    path: str
    content_sha256: str = ""
    n_pattern_files: int = 0

    parsed: str = ""                     # "ok" or the exception TYPE (short)
    error_detail: str = ""               # the exact exception message, verbatim
    n_triples: int = 0
    n_triples_annotation: int = 0        # removed by strip_annotations
    n_entities_narrow: int = 0
    n_entities_wide: int = 0
    declared_iris: str = ""

    self_match_reason: str = ""          # "" | declares_pattern_iri | identical_file | identical_entities
    duplicate_of: str = ""

    n_own_entities: int = 0              # WIDE entities not supplied by any pattern
    n_gt_patterns: int = 0               # patterns with non-empty overlap
    n_complete_patterns: int = 0         # patterns fully contained
    max_reuse_pct: float = 0.0           # best per-pattern coverage, 0-100

    n_label_confirmed: int = 0        # patterns extended by adjudicated labels
    n_label_entities: int = 0         # entities added by those labels

    stage_reached: str = "discovered"
    drop_reason: str = ""

    pattern_errors: list[str] = field(default_factory=list, repr=False)

    patterns: dict[str, set[str]] = field(default_factory=dict, repr=False)
    entities: set[str] = field(default_factory=set, repr=False)

    def csv_row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("patterns", "entities", "pattern_errors")}
        # pattern-level parse failures, verbatim, semicolon separated
        d["n_pattern_errors"] = len(self.pattern_errors)
        d["pattern_errors"] = " ; ".join(self.pattern_errors)[:1000]
        return d


def name_order(p: PurePath) -> tuple[str, str]:
    """The order of the files of one folder, the same on every OS: Windows'
    pathlib order (names compared case-insensitively, by ``str.lower``), ties
    broken by the name. Sorting the paths themselves compares them
    case-sensitively on POSIX, and a folder lists its entries in its file
    system's order, so the release built on Windows and a rebuild on Linux
    ordered pairs.csv rows differently."""
    return p.name.lower(), p.name


def main_ontology_file(onto_dir: Path) -> Path | None:
    """The ontology's own file: prefer <dirname>.<ext> (by RDF_SUFFIXES), else
    the largest RDF file; a tie goes to the first in name_order."""
    cands = sorted((p for p in onto_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in RDF_SUFFIXES), key=name_order)
    if not cands:
        return None
    exact = [p for p in cands if p.stem == onto_dir.name]
    if exact:
        return min(exact, key=lambda p: RDF_SUFFIXES.index(p.suffix.lower()))
    return max(cands, key=lambda p: p.stat().st_size)


def pattern_files(onto_dir: Path) -> list[Path]:
    """The RDF files of ``onto_dir``/patterns, in name_order."""
    pdir = onto_dir / "patterns"
    if not pdir.is_dir():
        return []
    return sorted((p for p in pdir.iterdir()
                   if p.is_file() and p.suffix.lower() in RDF_SUFFIXES), key=name_order)


def _add_pattern_iris(attached: dict[str, str], pattern_graph, stem: str) -> None:
    """Record the web IRIs a parsed (unstripped) pattern declares, under its stem."""
    for i in declared_ontology_iris(pattern_graph, with_versions=True):
        if is_web_iri(i):
            attached.setdefault(norm_iri(i), stem)


def pattern_copy_by_iri(onto_dir: Path, catalogue: dict[str, str] | None = None
                        ) -> tuple[str, list[str]]:
    """G2(a) from the files alone, for re-checks such as audit_filters.py.

    Returns (the pattern whose ontology IRI the ontology declares, or "";
    the IRIs the ontology declares as owl:Ontology). ``catalogue`` as in
    analyse_ontology (None reads PATTERN_CATALOGUE_CSV).
    """
    main = main_ontology_file(onto_dir)
    g = parse_graph(main)[0] if main is not None else None
    if g is None:
        return "", []
    iris = declared_ontology_iris(g)
    attached: dict[str, str] = {}
    for pf in pattern_files(onto_dir):
        pg = parse_graph(pf)[0]
        if pg is not None:
            _add_pattern_iris(attached, pg, pf.stem)
    cat = load_pattern_catalogue() if catalogue is None else catalogue
    return pattern_declared(iris, attached, cat), iris


def analyse_ontology(onto_dir: Path, dataset: str,
                     strip_annots: bool = True,
                     max_mb: float = 0.0,
                     approved_labels: set[tuple[str, str]] | None = None,
                     pattern_catalogue: dict[str, str] | None = None,
                     ) -> OntologyRecord:
    """Parse one ontology and its patterns; fill everything except G3.

    ``approved_labels`` holds (dataset, ontology, pattern) triples whose
    label-only matches a human adjudicated as genuine reuse. When supplied, the
    ground truth for those pairs is the union of IRI-matched and label-matched
    entities; every other pair stays exact-IRI. Unadjudicated label matches are
    never admitted -- only 21.5% of them proved genuine, so accepting them
    wholesale would corrupt the ground truth rather than extend it.

    ``pattern_catalogue`` maps the normalised ontology IRIs of known patterns to
    their names, for G2(a); None reads PATTERN_CATALOGUE_CSV.
    """
    catalogue = load_pattern_catalogue() if pattern_catalogue is None else pattern_catalogue
    # Paths are relative to the corpus root (release-iri/corpus/<dataset>/...),
    # so no row names the machine the gate ran on.
    where = f"{dataset}/{onto_dir.name}"
    rec = OntologyRecord(ontology_id=onto_dir.name, dataset=dataset, path=where)

    main = main_ontology_file(onto_dir)
    if main is None:
        rec.parsed = "NoOntologyFile"
        rec.drop_reason = "G1_parse:NoOntologyFile"
        return rec
    rec.path = f"{where}/{main.name}"

    rec.content_sha256 = sha256(main)
    pats = pattern_files(onto_dir)
    rec.n_pattern_files = len(pats)

    if max_mb > 0 and main.stat().st_size > max_mb * 1024 * 1024:
        rec.parsed = "SizeLimitExceeded"
        rec.drop_reason = f"G1_parse:SizeLimitExceeded(>{max_mb}MB)"
        return rec

    # ---- G1 parse. The exact exception message is kept in error_detail; the
    # short type goes in parsed/drop_reason so the summary tallies stay readable.
    g, err = parse_graph(main, name=rec.path)
    if g is None:
        short = err.split(":", 1)[0]
        rec.parsed = short
        rec.error_detail = err
        rec.drop_reason = f"G1_parse:{short}"
        return rec
    rec.parsed = "ok"
    rec.n_triples = len(g)
    # Read before stripping: strip_annotations removes the owl:Ontology header
    # (up to v1.4.0 this ran after it, so G2(a) never fired). An IRI written
    # relative to the file (rdf:about="") resolves against the file's fixed
    # base (entities.base_iri), file:///odp-reuse/corpus/<dataset>/<id>/<file>,
    # never against the folder the gate runs in; relative_location is a guard.
    iris = declared_ontology_iris(g)
    rec.declared_iris = ";".join(relative_location(i, main, rec.path) for i in iris[:5])
    if strip_annots:
        g, removed = strip_annotations(g)
        rec.n_triples_annotation = removed

    rec.n_entities_narrow = len(collect_entities(g, wide=False))
    ents = set(collect_entities(g, wide=True))
    rec.entities = ents
    rec.n_entities_wide = len(ents)

    # ---- parse patterns: their own IRIs (for G2(a)) and entity sets
    main_hash = rec.content_sha256
    identical_file = False
    attached: dict[str, str] = {}        # normalised declared IRI -> pattern stem
    for pf in pats:
        identical_file = identical_file or sha256(pf) == main_hash
        pg, _perr = parse_graph(pf, name=f"{where}/patterns/{pf.name}")
        if pg is None:
            # An unparseable PATTERN file is not fatal for the ontology, but it
            # must not vanish: it means one candidate pattern could not be
            # checked, which affects G5/G6. Recorded verbatim.
            rec.pattern_errors.append(f"{pf.name}: {_perr}")
            continue
        _add_pattern_iris(attached, pg, pf.stem)
        if strip_annots:
            pg, _ = strip_annotations(pg)
        pents = set(collect_entities(pg, wide=True))
        if pents:
            rec.patterns[pf.stem] = pents

    # ---- G2 (a) the ontology's own IRI is a pattern's ontology IRI
    hit = pattern_declared(iris, attached, catalogue)
    if hit:
        rec.self_match_reason = "declares_pattern_iri"
        rec.drop_reason = f"G2_pattern_copy:declares_pattern_iri({hit})"
        return rec

    # ---- G2 (b) byte-identical to one of its pattern files
    if identical_file:
        rec.self_match_reason = "identical_file"
        rec.drop_reason = "G2_pattern_copy:identical_file"
        return rec

    # ---- G2 (c) entity sets identical to a pattern
    for stem, pents in rec.patterns.items():
        if pents == ents and ents:
            rec.self_match_reason = "identical_entities"
            rec.drop_reason = f"G2_pattern_copy:identical_entities({stem})"
            return rec

    # ---- reuse measures (needed by G4/G5/G6)
    supplied = set().union(*rec.patterns.values()) if rec.patterns else set()
    rec.n_own_entities = len(ents - supplied)

    # Human-confirmed label matches extend the ground truth for those pairs only.
    label_extra: dict[str, set[str]] = {}
    if approved_labels:
        from .gtmodes import gt_by_label
        for stem in rec.patterns:
            if (dataset, onto_dir.name, stem) not in approved_labels:
                continue
            pf = next((f for f in pats if f.stem == stem), None)
            if pf is None:
                continue
            pg, _ = parse_graph(pf)
            if pg is None:
                continue
            extra = gt_by_label(g, ents, pg) - (ents & rec.patterns[stem])
            if extra:
                label_extra[stem] = extra
                rec.patterns[stem] = rec.patterns[stem] | extra
        rec.n_label_confirmed = len(label_extra)
        rec.n_label_entities = sum(len(v) for v in label_extra.values())

    overlaps = {s: len(ents & p) for s, p in rec.patterns.items()}
    rec.n_gt_patterns = sum(1 for v in overlaps.values() if v > 0)
    rec.n_complete_patterns = sum(
        1 for s, p in rec.patterns.items() if p and p <= ents
    )
    rec.max_reuse_pct = round(max(
        (100.0 * len(ents & p) / len(p) for p in rec.patterns.values() if p),
        default=0.0), 2)
    return rec


def apply_gate(records: list[OntologyRecord],
               min_own_entities: int = 1) -> list[OntologyRecord]:
    """Apply G3-G6 across the whole collection and set stage_reached."""
    # ---- G3 duplicates: group by content hash, keep the smallest id
    by_hash: dict[str, list[OntologyRecord]] = {}
    for r in records:
        if r.drop_reason or not r.content_sha256:
            continue
        by_hash.setdefault(r.content_sha256, []).append(r)
    for _h, group in by_hash.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda r: r.ontology_id)
        keeper = group[0]
        for dup in group[1:]:
            dup.duplicate_of = keeper.ontology_id
            dup.drop_reason = f"G3_duplicate:of({keeper.ontology_id})"

    for r in records:
        # stage: how far did it get?
        if r.drop_reason.startswith("G1"):
            r.stage_reached = "discovered"
            continue
        r.stage_reached = "parsed"
        if r.drop_reason.startswith(("G2", "G3")):
            continue

        # ---- G4 substantive
        if r.n_own_entities < min_own_entities:
            r.drop_reason = (f"G4_substantive:own_entities="
                             f"{r.n_own_entities}<{min_own_entities}")
            continue
        r.stage_reached = "substantive"

        # ---- G5 has ground truth
        if r.n_gt_patterns == 0:
            r.drop_reason = "G5_has_gt:no_pattern_overlap"
            continue
        r.stage_reached = "has_gt"

        # ---- G6 complete reuse (variant membership, not a drop for the full set)
        if r.n_complete_patterns > 0:
            r.stage_reached = "complete_reuse"

    return records


def gate_summary(records: list[OntologyRecord]) -> dict:
    """Per-rule attrition counts, in rule order."""
    total = len(records)
    counts = {r: 0 for r in RULES}
    for rec in records:
        if rec.drop_reason:
            rule = rec.drop_reason.split(":", 1)[0]
            if rule in counts:
                counts[rule] += 1
    kept = sum(1 for r in records if not r.drop_reason)
    complete = sum(1 for r in records
                   if not r.drop_reason and r.n_complete_patterns > 0)
    return {
        "discovered": total,
        **{f"dropped_{k}": v for k, v in counts.items()},
        "kept_reuse": kept,
        "kept_complete_reuse": complete,
    }
