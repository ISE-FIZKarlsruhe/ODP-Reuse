"""
RQ2: the forms in which an ontology reuses pattern entities, in one unit.

Unit
    A *reused entity* of one ontology: an IRI in ``host ∩ P_o``, where ``host``
    is the ontology's WIDE entity set and ``P_o`` (``p_union``) is the union of
    the WIDE entity sets of the patterns it reuses (patterns with a non-empty
    overlap). These are exactly the entities counted by the views'
    ``n_reused_entities``, deduplicated across the ontology's patterns. An entity
    shared by several reused patterns is one unit, not one per pattern.

Forms (detected once per ontology, in the annotation-stripped host graph)
    Every unit occurs in the host by definition (that is what makes it reused:
    the old "direct" role), so "direct" is not a form here. A unit ``e`` takes
    a form when a host triple puts it in that position:

    subclass_of_pattern        ``s rdfs:subClassOf e``, ``s`` not in ``p_union``
    superclass_of_pattern      ``e rdfs:subClassOf o``, ``o`` not in ``p_union``
                               (``o`` may be a class expression; see the breakdown)
    subproperty_of_pattern     ``s rdfs:subPropertyOf e``, ``s`` not in ``p_union``
    superproperty_of_pattern   ``e rdfs:subPropertyOf o``, ``o`` not in ``p_union``
    used_as_property           ``e`` is the predicate of a host triple
    in_restriction             ``e`` is the IRI object of ``owl:someValuesFrom``,
                               ``allValuesFrom``, ``onClass``, ``onProperty`` or
                               ``hasValue``
    equivalence                ``e`` is either side of ``owl:equivalentClass`` or
                               ``owl:equivalentProperty``. ``owl:sameAs`` is not
                               a form (review B-2): it relates individuals, and in
                               the v1.4.0 preview it gave one unit in the whole
                               corpus, whose partner was itself a pattern IRI.

    Breakdown (a subset of superclass_of_pattern, not an eighth form)
    superclass_of_pattern_anonymous
                               the superclass is a blank node (a class expression).

    "direct only" (no structural form) and "any structural form" are derived per
    unit by the aggregation code.

Partner rules (``PARTNER_RULES``; both are always computed, per unit)
    A *top-level axiom* is a triple with a named subject together with the
    blank-node tree below its object, or a blank-node tree that is the object of
    no triple (a GCI); every host triple belongs to exactly one (``_Axioms``).
    Its *signature* is the set of IRIs it holds, xsd:/rdf:/rdfs:/owl: built-ins
    excluded. *Pattern IRIs* are ``p_union`` plus every other IRI of the reused
    patterns' stripped graphs (individuals, predicates of assertions).

    every_form   (``DEFAULT_PARTNER_RULE``; the authors' decision of 10 Dec. 2026)
                 A trigger counts only when the top-level axiom holding it names
                 at least one IRI that is not a pattern IRI. An axiom made of
                 pattern IRIs only is pattern content -- copied, merged or
                 re-stated -- and not a way the host builds on the pattern,
                 whatever the form (review B-2, B-3 and extra finding 1).
    named_only   The v1.4.0-preview rule: only the named partner of a sub-/
                 superclass or sub-/superproperty axiom is tested (against
                 ``p_union``); class expressions, restrictions, equivalences and
                 predicate use count wherever they occur. Kept for an appendix.

    Every unit's every_form forms are a subset of its named_only forms.
    ``run_rq_stats.py --partner-rule`` picks the variant reported as primary;
    the other is written beside it and labelled "appendix".

Copied verbatim (evidence of copy-style reuse, not a form)
    ``copied_verbatim_only``: the unit takes at least one form under named_only,
    and every top-level axiom that gives it one is identical to an axiom of a
    reused pattern (``axiom_keys``: blank nodes replaced by their content, RDF
    lists compared as sets except ``owl:propertyChainAxiom``, symmetric
    predicates in a fixed order). Such a unit has no form under every_form.

Imports (an ontology-level form, reported per pair, never mixed with the above)
    A pair (ontology, pattern) *imports the pattern* when one of the host's
    ``owl:imports`` objects equals one of the pattern file's ontology IRIs
    (``owl:Ontology`` subjects and ``owl:versionIRI`` objects) after
    ``norm_iri``. Both sides must be read from the *unstripped* graph:
    ``strip_annotations`` drops every triple whose subject is the ontology node,
    which removes ``owl:imports`` and the pattern's own IRI.
"""

from __future__ import annotations

from collections import defaultdict

from rdflib import OWL, RDF, RDFS, BNode, Graph, URIRef

from odpqual.entities import is_builtin

FORMS: tuple[str, ...] = (
    "subclass_of_pattern",
    "superclass_of_pattern",
    "subproperty_of_pattern",
    "superproperty_of_pattern",
    "used_as_property",
    "in_restriction",
    "equivalence",
)
BREAKDOWN: tuple[str, ...] = ("superclass_of_pattern_anonymous",)

RESTRICTION_PREDICATES = (OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass,
                          OWL.onProperty, OWL.hasValue)
# owl:sameAs is not an equivalence form (review B-2): it relates individuals,
# and in the v1.4.0 preview it gave one unit, whose partner was a pattern IRI.
EQUIVALENCE_PREDICATES = (OWL.equivalentClass, OWL.equivalentProperty)

# The two partner rules (module docstring). Both are always computed; the
# authors decided (10 Dec. 2026) that every_form is the primary one.
PARTNER_RULES: tuple[str, ...] = ("every_form", "named_only")
DEFAULT_PARTNER_RULE = "every_form"


def unit_column(form: str, rule: str) -> str:
    """Column of rq2_entity_forms.csv holding 0/1 for ``form`` under ``rule``."""
    return f"{form}__{rule}"


def check_partner_rule(rule: str) -> str:
    if rule not in PARTNER_RULES:
        raise ValueError(f"partner_rule must be one of {PARTNER_RULES}, not {rule!r}")
    return rule

# The OWL API writes this IRI for an ontology that has none (every DOS-DP fill
# file carries it). It names no ontology, so it can never be imported.
ANONYMOUS_ONTOLOGY_PREFIX = "urn:unnamed:"


# ----------------------------------------------------------------------
# axioms: where a triple sits, which IRIs it holds, and when two are equal
# ----------------------------------------------------------------------

# Predicates whose two sides can be swapped without changing the axiom, and the
# one list predicate whose order matters (every other RDF list in OWL is a set).
SYMMETRIC_PREDICATES = frozenset({
    OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith, OWL.sameAs,
    OWL.differentFrom, OWL.propertyDisjointWith, OWL.inverseOf})
ORDERED_LIST_PREDICATES = frozenset({OWL.propertyChainAxiom})
_MAX_DEPTH = 64          # deeper blank-node trees are cut (never seen in the corpus)
_MEMO_LIMIT = 200_000    # bounds the per-graph caches on the DOS-DP giants


class _Axioms:
    """The top-level axioms of one annotation-stripped graph.

    A *top-level axiom* is a triple with a named (IRI) subject together with
    the blank-node tree below its object, or a blank-node tree whose root is
    the object of no triple (a GCI, an anonymous individual, an
    owl:AllDisjointClasses node). Every triple of the graph belongs to exactly
    one of them (``top``). Its *signature* is the set of IRIs it holds, in any
    position, minus the xsd:/rdf:/rdfs:/owl: built-ins. Its *key* is a text that
    two graphs give the same axiom: blank-node labels are replaced by their
    content, RDF lists are compared as sets (except owl:propertyChainAxiom), and
    the sides of a symmetric predicate are put in a fixed order.
    """

    def __init__(self, g: Graph):
        self.g = g
        self._sig: dict = {}
        self._key: dict = {}

    def top(self, s, p, o) -> tuple:
        if not isinstance(s, BNode):
            return ("T", s, p, o)
        cur, seen = s, {s}
        while True:
            parents = list(self.g.subject_predicates(cur))
            if not parents:
                return ("R", cur)
            if len(parents) > 1:          # malformed: a shared blank node
                parents.sort(key=lambda sp: (isinstance(sp[0], BNode), str(sp[0]), str(sp[1])))
            x, q = parents[0]
            if not isinstance(x, BNode):
                return ("T", x, q, cur)
            if x in seen:                 # a cycle of blank nodes: no root above
                return ("R", cur)
            seen.add(x)
            cur = x

    def signature(self, top: tuple) -> frozenset[str]:
        if top[0] == "T" and not isinstance(top[3], BNode):
            return frozenset(str(x) for x in top[1:] if isinstance(x, URIRef)
                             and not is_builtin(x))
        hit = self._sig.get(top)
        if hit is None:
            out: set[str] = set()
            stack = list(top[1:])
            seen: set = set()
            while stack:
                n = stack.pop()
                if isinstance(n, URIRef):
                    if not is_builtin(n):
                        out.add(str(n))
                elif isinstance(n, BNode) and n not in seen:
                    seen.add(n)
                    for p, o in self.g.predicate_objects(n):
                        stack.append(p)
                        stack.append(o)
            hit = frozenset(out)
            if len(self._sig) >= _MEMO_LIMIT:
                self._sig.clear()
            self._sig[top] = hit
        return hit

    def key(self, top: tuple) -> str:
        hit = self._key.get(top)
        if hit is None:
            if top[0] == "T":
                _t, s, p, o = top
                a = self._canon(s, False, 0, frozenset())
                b = self._canon(o, p in ORDERED_LIST_PREDICATES, 0, frozenset())
                if p in SYMMETRIC_PREDICATES and b < a:
                    a, b = b, a
                hit = f"{a} <{p}> {b}"
            else:
                hit = "GCI " + self._canon(top[1], False, 0, frozenset())
            if len(self._key) >= _MEMO_LIMIT:
                self._key.clear()
            self._key[top] = hit
        return hit

    def _list(self, node) -> list | None:
        if self.g.value(node, RDF.first) is None:
            return None
        out, cur, seen = [], node, set()
        while cur is not None and cur != RDF.nil and cur not in seen:
            seen.add(cur)
            first = self.g.value(cur, RDF.first)
            if first is None:
                break
            out.append(first)
            cur = self.g.value(cur, RDF.rest)
        return out

    def _canon(self, node, ordered: bool, depth: int, path: frozenset) -> str:
        if isinstance(node, URIRef):
            return f"<{node}>"
        if not isinstance(node, BNode):
            return node.n3() if hasattr(node, "n3") else repr(node)
        if node in path or depth > _MAX_DEPTH:
            return "[...]"
        path = path | {node}
        members = self._list(node)
        if members is not None:
            parts = [self._canon(m, False, depth + 1, path) for m in members]
            return "(" + " ".join(parts if ordered else sorted(parts)) + ")"
        parts = sorted(
            f"<{p}>=" + self._canon(o, p in ORDERED_LIST_PREDICATES, depth + 1, path)
            for p, o in self.g.predicate_objects(node))
        return "[" + ";".join(parts) + "]"


def graph_iris(g: Graph) -> set[str]:
    """Every IRI of ``g`` in any position, built-ins excluded. Applied to the
    reused patterns' stripped graphs, these are the *pattern IRIs* of the
    every_form partner rule (module docstring)."""
    out: set[str] = set()
    for triple in g:
        for x in triple:
            if isinstance(x, URIRef) and not is_builtin(x):
                out.add(str(x))
    return out


def axiom_keys(g: Graph) -> set[str]:
    """Keys of every top-level axiom of ``g`` (see ``_Axioms``). Applied to a
    reused pattern's stripped graph, they let ``entity_form_variants`` tell a
    host axiom copied verbatim from the pattern."""
    ax = _Axioms(g)
    keys: set[str] = set()
    roots: set = set()
    for s, p, o in g:
        if not isinstance(s, BNode):
            keys.add(ax.key(("T", s, p, o)))
        elif s not in roots and next(iter(g.subject_predicates(s)), None) is None:
            roots.add(s)
            keys.add(ax.key(("R", s)))
    return keys


# ----------------------------------------------------------------------
# forms
# ----------------------------------------------------------------------

def entity_form_variants(g: Graph, reused: set[str], p_union: set[str],
                         pattern_iris: set[str] | None = None,
                         pattern_axioms: set[str] | None = None) -> dict[str, dict]:
    """The forms of every unit under both partner rules, in one pass over ``g``.

    ``g`` is the annotation-stripped host graph, ``reused`` its units, ``p_union``
    the union of its reused patterns' entity sets. ``pattern_iris`` adds the other
    IRIs of those patterns' stripped graphs (individuals, predicates of
    assertions); ``pattern_axioms`` is the union of their ``axiom_keys``.

    Returns, for every unit with a form under ``named_only``::

        {"every_form": set of forms, "named_only": set of forms,
         "copied_verbatim_only": bool}

    every_form ⊆ named_only for every unit. ``copied_verbatim_only`` is True when
    every axiom that gives the unit a form under ``named_only`` is equal to an
    axiom of a reused pattern (``axiom_keys``): the unit takes its forms only
    from copied pattern text. It is False when ``pattern_axioms`` is not given.
    Units with no form under either rule are absent.
    """
    known = set(p_union) | set(pattern_iris or ())
    ax = _Axioms(g)
    named: dict[str, set[str]] = defaultdict(set)
    every: dict[str, set[str]] = defaultdict(set)
    not_copied: set[str] = set()

    def consider(e: str, form: str, triple: tuple) -> bool:
        """Record one named_only trigger; True when (e, form) is settled."""
        named[e].add(form)
        if form in every[e]:
            return True
        top = ax.top(*triple)
        if ax.signature(top) - known:            # a non-pattern, non-built-in IRI
            every[e].add(form)
            not_copied.add(e)
            return True
        if e not in not_copied and (pattern_axioms is None
                                    or ax.key(top) not in pattern_axioms):
            not_copied.add(e)
        return False

    for pred, down, up, anon in ((RDFS.subClassOf, "subclass_of_pattern",
                                  "superclass_of_pattern", "superclass_of_pattern_anonymous"),
                                 (RDFS.subPropertyOf, "subproperty_of_pattern",
                                  "superproperty_of_pattern", None)):
        for s, o in g.subject_objects(pred):
            ss, os_ = str(s), str(o)
            if isinstance(o, URIRef) and os_ in reused and ss not in p_union:
                consider(os_, down, (s, pred, o))
            if isinstance(s, URIRef) and ss in reused and os_ not in p_union:
                consider(ss, up, (s, pred, o))
                if anon and isinstance(o, BNode):
                    consider(ss, anon, (s, pred, o))
    for p in set(g.predicates()):
        if isinstance(p, URIRef) and str(p) in reused:
            for s, o in g.subject_objects(p):
                if consider(str(p), "used_as_property", (s, p, o)):
                    break
    for pred in RESTRICTION_PREDICATES:
        for r, o in g.subject_objects(pred):
            if isinstance(o, URIRef) and str(o) in reused:
                consider(str(o), "in_restriction", (r, pred, o))
    for pred in EQUIVALENCE_PREDICATES:
        for s, o in g.subject_objects(pred):
            for x in (s, o):
                if isinstance(x, URIRef) and str(x) in reused:
                    consider(str(x), "equivalence", (s, pred, o))

    return {e: {"every_form": set(every.get(e, ())), "named_only": set(fs),
                "copied_verbatim_only": e not in not_copied}
            for e, fs in named.items()}


def entity_forms(g: Graph, reused: set[str], p_union: set[str],
                 partner_rule: str = DEFAULT_PARTNER_RULE,
                 pattern_iris: set[str] | None = None) -> dict[str, set[str]]:
    """Map each unit in ``reused`` that takes a structural form under
    ``partner_rule`` ("every_form" or "named_only") to its forms.

    One pass over the host graph ``g`` (annotation-stripped). Units with no
    structural form are absent from the result.
    """
    check_partner_rule(partner_rule)
    v = entity_form_variants(g, reused, p_union, pattern_iris)
    return {e: d[partner_rule] for e, d in v.items() if d[partner_rule]}


def norm_iri(iri: str) -> str:
    """Normalise an ontology IRI for import matching.

    http and https are the same; so are a host with and without ``www.``, a
    trailing ``#`` or ``/``, and a trailing ``.owl`` (ODP IRIs are published
    both ways). Nothing else is relaxed: a prefix of a pattern IRI is a
    different IRI.
    """
    s = iri.strip()
    if s.lower().startswith("https://"):
        s = "http://" + s[len("https://"):]
    if s.lower().startswith("http://www."):
        s = "http://" + s[len("http://www."):]
    s = s.rstrip("#/")
    if s.lower().endswith(".owl"):
        s = s[:-4]
    return s.rstrip("#/")


def ontology_iris(raw: Graph) -> set[str]:
    """IRIs a file declares for itself: ``owl:Ontology`` subjects and
    ``owl:versionIRI`` objects. ``raw`` must be the unstripped graph."""
    out = {str(s) for s in raw.subjects(RDF.type, OWL.Ontology)
           if isinstance(s, URIRef)}
    out |= {str(o) for o in raw.objects(None, OWL.versionIRI)
            if isinstance(o, URIRef)}
    return out


def imported_iris(raw: Graph) -> set[str]:
    """Objects of ``owl:imports`` in the unstripped graph."""
    return {str(o) for o in raw.objects(None, OWL.imports) if isinstance(o, URIRef)}


def imports_pattern(host_imports: set[str], pattern_iris: set[str]) -> bool:
    """True when a host import names the pattern (see ``norm_iri``)."""
    named = {norm_iri(i) for i in pattern_iris
             if not i.startswith(ANONYMOUS_ONTOLOGY_PREFIX)}
    return bool(named & {norm_iri(i) for i in host_imports})


# ----------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------

# Rows of the forms table: the seven forms, the breakdown, then two rows derived
# per unit. "direct_only" is the complement of "any_structural".
TABLE_FORMS: tuple[str, ...] = FORMS + BREAKDOWN + ("any_structural", "direct_only")


def _pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def forms_table(units: list[dict], partner_rule: str = DEFAULT_PARTNER_RULE) -> list[dict]:
    """RQ2 forms table under one partner rule. Unit: a reused entity of one ontology.

    ``units`` are rows of ``rq2_entity_forms.csv`` (one per ontology, pattern,
    entity, with 0/1 per form and partner rule, ``unit_column``). A unit
    appearing under several patterns of the same ontology is counted once.
    Columns, per dataset and form:

    partner_rule              the rule whose unit columns were read (module docstring)
    n_ontologies              ontologies with at least one unit
    n_units                   reused-entity units in the dataset
    n_units_with_form         units taking the form
    micro_pct                 100 * n_units_with_form / n_units: what a randomly
                              chosen reused entity does
    macro_pct                 mean over ontologies of the per-ontology share
                              (units of o with the form / units of o): what a
                              randomly chosen ontology does
    median_pct                median of the same per-ontology shares
    n_ontologies_with_form    ontologies where at least one unit takes the form
    largest_ontology          the ontology contributing most units with the
                              form (ties: smallest id); "" when none does
    largest_ontology_n_units  its number of units with the form
    largest_ontology_share_pct  100 * largest_ontology_n_units / n_units_with_form:
                              the concentration statistic (replaces v1.x's
                              rq2_concentration.py paragraph)
    """
    check_partner_rule(partner_rule)
    seen: dict[tuple[str, str, str], dict] = {}
    for u in units:
        key = (u["dataset"], u["ontology"], u["entity"])
        seen.setdefault(key, u)

    # dataset -> ontology -> Counter over TABLE_FORMS, plus unit totals
    per: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(
        lambda: defaultdict(int)))
    for (ds, onto, _e), u in seen.items():
        c = per[ds][onto]
        c["_units"] += 1
        any_structural = False
        for f in FORMS + BREAKDOWN:
            if int(u.get(unit_column(f, partner_rule), 0) or 0):
                c[f] += 1
                any_structural = any_structural or f in FORMS
        c["any_structural"] += int(any_structural)
        c["direct_only"] += int(not any_structural)

    out = []
    for ds in sorted(per):
        ontos = per[ds]
        n_units = sum(c["_units"] for c in ontos.values())
        for f in TABLE_FORMS:
            counts = {o: c[f] for o, c in ontos.items()}
            n_with = sum(counts.values())
            shares = [100.0 * c[f] / c["_units"] for c in ontos.values() if c["_units"]]
            top_n = max(counts.values(), default=0)
            top = min((o for o, n in counts.items() if n == top_n), default="") \
                if top_n else ""
            out.append({
                "dataset": ds, "partner_rule": partner_rule, "form": f,
                "unit": "reused entity",
                "n_ontologies": len(ontos), "n_units": n_units,
                "n_units_with_form": n_with,
                "micro_pct": _pct(n_with, n_units),
                "macro_pct": round(sum(shares) / len(shares), 2) if shares else 0.0,
                "median_pct": round(_median(shares), 2),
                "n_ontologies_with_form": sum(1 for n in counts.values() if n),
                "largest_ontology": top,
                "largest_ontology_n_units": top_n,
                "largest_ontology_share_pct": _pct(top_n, n_with),
            })
    return out


def forms_tables(units: list[dict], primary: str = DEFAULT_PARTNER_RULE) -> list[dict]:
    """``rq2_forms.csv``: ``forms_table`` under both partner rules, the primary
    rule's rows first. Each row adds ``variant``: "primary" for the rule chosen
    with ``run_rq_stats.py --partner-rule`` (default every_form), "appendix" for
    the other one."""
    check_partner_rule(primary)
    out = []
    for rule in (primary,) + tuple(r for r in PARTNER_RULES if r != primary):
        for row in forms_table(units, rule):
            out.append({**row, "variant": "primary" if rule == primary else "appendix"})
    return out


def _any_form(u: dict, rule: str) -> bool:
    return any(int(u.get(unit_column(f, rule), 0) or 0) for f in FORMS)


def copied_verbatim_table(units: list[dict]) -> list[dict]:
    """What the every_form partner rule removes, and how much of it is copied
    pattern text. Unit: a reused entity of one ontology (deduplicated across
    patterns, as in ``forms_table``). Columns, per dataset:

    n_units                                  reused entities
    n_units_any_form_named_only              units with a structural form under named_only
    n_units_any_form_every_form              units with a structural form under every_form
    n_units_removed_by_partner_rule          units with a form under named_only and none
                                             under every_form: all their forms come
                                             from axioms made of pattern IRIs only
    pct_units_removed_by_partner_rule        100 * that / n_units
    n_units_copied_verbatim_only             units whose every named_only form comes
                                             from an axiom identical to an axiom of a
                                             reused pattern (``copied_verbatim_only``;
                                             a subset of the removed units)
    pct_units_copied_verbatim_only           100 * that / n_units (micro)
    macro_pct_copied_verbatim_only           mean over ontologies of the per-ontology share
    median_pct_copied_verbatim_only          median of the same shares
    n_ontologies_with_copied_verbatim_only   ontologies with at least one such unit
    """
    seen: dict[tuple[str, str, str], dict] = {}
    for u in units:
        seen.setdefault((u["dataset"], u["ontology"], u["entity"]), u)
    per: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for (ds, onto, _e), u in seen.items():
        per[ds][onto].append(u)
    out = []
    for ds in sorted(per):
        allu = [u for us in per[ds].values() for u in us]
        n = len(allu)
        named = sum(1 for u in allu if _any_form(u, "named_only"))
        every = sum(1 for u in allu if _any_form(u, "every_form"))
        removed = sum(1 for u in allu
                      if _any_form(u, "named_only") and not _any_form(u, "every_form"))
        copied = [int(u.get("copied_verbatim_only", 0) or 0) for u in allu]
        shares = [100.0 * sum(int(u.get("copied_verbatim_only", 0) or 0) for u in us) / len(us)
                  for us in per[ds].values() if us]
        out.append({
            "dataset": ds, "unit": "reused entity", "n_units": n,
            "n_units_any_form_named_only": named,
            "n_units_any_form_every_form": every,
            "n_units_removed_by_partner_rule": removed,
            "pct_units_removed_by_partner_rule": _pct(removed, n),
            "n_units_copied_verbatim_only": sum(copied),
            "pct_units_copied_verbatim_only": _pct(sum(copied), n),
            "macro_pct_copied_verbatim_only": round(sum(shares) / len(shares), 2)
            if shares else 0.0,
            "median_pct_copied_verbatim_only": round(_median(shares), 2),
            "n_ontologies_with_copied_verbatim_only": sum(
                1 for us in per[ds].values()
                if any(int(u.get("copied_verbatim_only", 0) or 0) for u in us)),
        })
    return out


def imports_table(pairs: list[dict], per_onto: list[dict]) -> list[dict]:
    """``owl:imports`` of a pattern's ontology IRI. Unit: (ontology, pattern) pair.

    An ontology-level form, so it is reported here and never as a share of
    reused entities. Columns, per dataset:

    n_reused_pairs                        pairs with at least one reused entity
    n_reused_pairs_importing_pattern      of those, pairs whose host imports the
                                          pattern's ontology IRI (forms.imports_pattern)
    pct_reused_pairs_importing_pattern    the share
    n_reused_pairs_pattern_without_iri    reused pairs whose pattern file names no
                                          ontology IRI, so cannot be imported
                                          (all DOS-DP fills)
    n_ontologies                          ontologies analysed
    n_ontologies_importing_a_reused_pattern   ontologies with at least one such pair
    pct_ontologies_importing_a_reused_pattern the share
    n_unreused_pairs                      attached pairs with no reused entity
    n_unreused_pairs_importing_pattern    of those, pairs whose host imports the
                                          pattern: evidence of reuse that the entity
                                          overlap does not see (not counted as reuse)
    n_ontologies_with_any_import          ontologies with any owl:imports
    n_ontologies_importing_library_namespace  ontologies importing any IRI in a
                                          pattern-library namespace (gate.PATTERN_LIBRARY_NAMESPACES)
    """
    by_ds_pairs: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_ds_pairs[p["dataset"]].append(p)
    by_ds_onto: dict[str, list[dict]] = defaultdict(list)
    for o in per_onto:
        by_ds_onto[o["dataset"]].append(o)

    out = []
    for ds in sorted(set(by_ds_pairs) | set(by_ds_onto)):
        ps = by_ds_pairs[ds]
        reused = [p for p in ps if int(p["n_reused"]) > 0]
        unreused = [p for p in ps if int(p["n_reused"]) == 0]
        imp = [p for p in reused if int(p["imports_pattern"])]
        ontos = by_ds_onto[ds]
        n_onto = len(ontos)
        onto_imp = {p["ontology"] for p in imp}
        out.append({
            "dataset": ds, "unit": "reused pair",
            "n_reused_pairs": len(reused),
            "n_reused_pairs_importing_pattern": len(imp),
            "pct_reused_pairs_importing_pattern": _pct(len(imp), len(reused)),
            "n_reused_pairs_pattern_without_iri": sum(
                1 for p in reused if not int(p["pattern_has_iri"])),
            "n_ontologies": n_onto,
            "n_ontologies_importing_a_reused_pattern": len(onto_imp),
            "pct_ontologies_importing_a_reused_pattern": _pct(len(onto_imp), n_onto),
            "n_unreused_pairs": len(unreused),
            "n_unreused_pairs_importing_pattern": sum(
                1 for p in unreused if int(p["imports_pattern"])),
            "n_ontologies_with_any_import": sum(
                1 for o in ontos if int(o["n_imports"]) > 0),
            "n_ontologies_importing_library_namespace": sum(
                1 for o in ontos if int(o["imports_library_namespace"])),
        })
    return out


# The eight roles of v1.x, for the comparison table only.
LEGACY_ROLES: tuple[str, ...] = ("direct",) + FORMS


def occurrences_table(per_onto: list[dict]) -> list[dict]:
    """v1.x role counts, recounted once per ontology. For "what changed" only.

    Unit: the v1.x mixed unit (``direct`` = reused entities; every other role =
    host triples in that position), counted with ``rq_stats.reuse_roles`` once
    per ontology against ``p_union`` instead of once per (ontology, pattern)
    pair. This removes the DOS-DP double counting (a host restriction on a
    relation shared by k templates was counted k times) but keeps v1.x's mixed
    unit, so its shares must not be compared across roles. Columns: ``total``,
    then the count and ``<role>_pct`` of each role.
    """
    by_ds: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for o in per_onto:
        c = by_ds[o["dataset"]]
        for r in LEGACY_ROLES:
            c[r] += int(o.get(f"occ_{r}", 0) or 0)
    out = []
    for ds in sorted(by_ds):
        c = by_ds[ds]
        total = sum(c[r] for r in LEGACY_ROLES)
        row = {"dataset": ds,
               "unit": "v1.x mixed (direct=entities, others=triples), once per ontology",
               "total": total}
        for r in LEGACY_ROLES:
            row[r] = c[r]
            row[f"{r}_pct"] = _pct(c[r], total)
        out.append(row)
    return out

