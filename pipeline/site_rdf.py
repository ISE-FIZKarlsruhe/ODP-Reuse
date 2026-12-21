"""RDF helpers for what the documentation site publishes.

The site ships Turtle twins of the reused patterns (docs/patterns/*.ttl) and,
from the graph viewer on, Turtle of the kept ontologies inside the viewer's
graph files. Both are regenerated on every build, so they must not change
when the triples do not.
"""
from __future__ import annotations

from rdflib import Graph
from rdflib.compare import to_canonical_graph


def canonical_turtle(g: Graph) -> str:
    """Turtle of ``g`` with canonical blank-node labels.

    rdflib names blank nodes afresh on every parse, and the Turtle serialiser
    orders inline blank nodes by those names, so the same file gave different
    bytes on every regeneration (21 of the 58 vendored patterns changed each
    time, with no change in content). Relabelling the blank nodes canonically
    (rdflib.compare) makes the output a function of the triples alone. The
    graph's prefix bindings are kept.
    """
    out = Graph(bind_namespaces="none")
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns, override=True)
    for triple in to_canonical_graph(g):
        out.add(triple)
    return out.serialize(format="turtle")
