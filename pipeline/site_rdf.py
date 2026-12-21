"""RDF helpers for what the documentation site publishes.

The site ships Turtle twins of the reused patterns (docs/patterns/*.ttl) and,
from the graph viewer on, Turtle of the kept ontologies inside the viewer's
graph files. Both are regenerated on every build, so they must not change
when the triples do not.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import NamespaceManager

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_REMOVED = "[email removed]"

# Turtle 1.1 PN_PREFIX: a letter first, no "." last (e.g. "DUL." is not a prefix name)
_BASE = ("A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF"
         "\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD")
_CHARS = _BASE + "_\\-0-9\u00B7\u0300-\u036F\u203F-\u2040"
PN_PREFIX = re.compile(f"[{_BASE}](?:[{_CHARS}.]*[{_CHARS}])?")


def _refine(color: dict, out_e: dict, in_e: dict) -> dict:
    """Colour refinement (Weisfeiler-Lehman): a blank node's colour becomes a hash
    of its colour and of what it links to and from, until the partition is stable."""
    def c(term) -> str:
        return "_:" + color[term] if isinstance(term, BNode) else term.n3()
    k = len(set(color.values()))
    while True:
        new = {b: hashlib.sha256(json.dumps(
                   [color[b], sorted(p.n3() + " " + c(o) for p, o in out_e[b]),
                    sorted(c(s) + " " + p.n3() for s, p in in_e[b])]).encode("utf-8")).hexdigest()
               for b in color}
        n = len(set(new.values()))
        color = new
        if n == k:
            return color
        k = n


def bnode_labels(g: Graph) -> dict:
    """A label for every blank node of ``g`` that depends on the triples alone.

    Colour refinement tells almost all blank nodes apart; nodes it cannot tell
    apart are individualised one at a time (and the colours refined again). Two
    such nodes are, as far as refinement sees, interchangeable, so the choice
    does not change the Turtle written. Polynomial, unlike the exact search of
    rdflib.compare, which ran for more than ten minutes on a 1,565-triple file."""
    out_e, in_e = defaultdict(list), defaultdict(list)
    for s, p, o in g:
        if isinstance(s, BNode):
            out_e[s].append((p, o))
        if isinstance(o, BNode):
            in_e[o].append((s, p))
    color = _refine({b: "" for b in set(out_e) | set(in_e)}, out_e, in_e)
    while True:
        groups = defaultdict(list)
        for b, col in color.items():
            groups[col].append(b)
        tied = sorted(col for col, bs in groups.items() if len(bs) > 1)
        if not tied:
            return {b: "b" + col[:24] for b, col in color.items()}
        pick = min(groups[tied[0]], key=str)
        color[pick] = hashlib.sha256((tied[0] + "*").encode("utf-8")).hexdigest()
        color = _refine(color, out_e, in_e)


def canonical_turtle(g: Graph) -> str:
    """Turtle of ``g`` with blank-node labels that depend on the triples alone.

    rdflib names blank nodes afresh on every parse, and the Turtle serialiser
    orders inline blank nodes by those names, so the same file gave different
    bytes on every regeneration (21 of the 58 vendored patterns changed each
    time, with no change in content). Relabelling the blank nodes (bnode_labels)
    makes the output a function of the triples alone. The graph's prefix
    bindings are kept.
    """
    labels = bnode_labels(g)
    out = Graph(bind_namespaces="none")
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns, override=True)
    def term(t):
        return BNode(labels[t]) if isinstance(t, BNode) else t
    # in a fixed order: the writer sorts objects, but "64"^^xsd:long and 64 compare
    # equal, and equals keep the order they were added in
    for triple in sorted(((term(s), p, term(o)) for s, p, o in g),
                         key=lambda tr: tuple(x.n3() for x in tr)):
        out.add(triple)
    # rdflib's writer names the namespaces of the predicates it shortens ns1, ns2, ...
    # in the order it meets them; naming them first, in sorted order, fixes the numbers
    nm = out.namespace_manager
    for iri in sorted({p for _s, p, _o in out if isinstance(p, URIRef)}):
        try:
            nm.compute_qname(iri, generate=True)
        except Exception:  # noqa: BLE001 - an IRI rdflib cannot shorten stays whole
            pass
    return out.serialize(format="turtle")


def _is_mailto(term) -> bool:
    return isinstance(term, URIRef) and str(term).lower().startswith("mailto:")


def scrub_emails(g: Graph) -> int:
    """Remove email addresses from ``g`` in place; names stay.

    Every triple with a ``mailto:`` IRI in any position is dropped, and each
    email inside a literal becomes "[email removed]", keeping the literal's
    language or datatype. Returns the number of triples dropped or changed."""
    changed = 0
    for s, p, o in list(g):
        if _is_mailto(s) or _is_mailto(p) or _is_mailto(o):
            g.remove((s, p, o))
            changed += 1
        elif isinstance(o, Literal) and EMAIL.search(str(o)):
            g.remove((s, p, o))
            g.add((s, p, Literal(EMAIL.sub(EMAIL_REMOVED, str(o)), lang=o.language, datatype=o.datatype)))
            changed += 1
    return changed


def _legal_prefix(name: str, taken: set[str]) -> str:
    """``name`` made a Turtle prefix name: illegal characters dropped, a
    number added when the result is taken."""
    keep = re.sub(f"[^{_CHARS}.]", "", name)
    keep = re.sub(f"^[^{_BASE}]+", "", keep).rstrip(".")
    base = keep if keep and PN_PREFIX.fullmatch(keep) else "ns"
    new, i = base, 1
    while new in taken:
        new, i = f"{base}{i}", i + 1
    return new


def rename_bad_prefixes(g: Graph) -> list[str]:
    """Rebind the prefixes of ``g`` that are not Turtle prefix names (rdflib
    writes "@prefix DUL.: <...>", which no Turtle parser reads back) to legal
    names. The IRIs do not change. Returns the old names."""
    pairs = list(g.namespaces())
    bad = [p for p, _ns in pairs if p and not PN_PREFIX.fullmatch(p)]
    if not bad:
        return []
    taken = {p for p, _ns in pairs if p not in bad}
    fresh = []
    for p, ns in pairs:
        if p in bad:
            p = _legal_prefix(p, taken)
            taken.add(p)
        fresh.append((p, ns))
    g.namespace_manager = NamespaceManager(g, bind_namespaces="none")
    for p, ns in fresh:
        g.bind(p, ns, override=True, replace=True)
    return bad
