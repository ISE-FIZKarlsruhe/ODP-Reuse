"""The graph the UC1 embedders see: canonical order, opaque tokens.

WHY CANONICAL ORDER
    rdflib's in-memory store iterates triples out of hash-ordered containers, so
    the order of ``for s, p, o in graph`` -- and with it every adjacency list,
    every random walk and every embedding -- changes with ``PYTHONHASHSEED``.
    That, not gensim's ``hashfxn``, is why the published UC1 run drifted per
    ontology (tests/test_determinism.py pins both facts).  Ordering the input
    canonically fixes it without touching the vendored embedders, which only
    iterate whatever they are given.

WHY OPAQUE TOKENS
    The embedders must never read a label or a namespace string.  The vendored
    adapters treat each IRI as an atomic Word2Vec token, so they do not today;
    replacing every term by an opaque token makes that a property of the input
    rather than of the adapter: the i-th entity becomes ``e<i>`` and the j-th
    predicate ``p<j>``.  The renaming is a bijection, so the walks and the
    embeddings are those of the ordered IRI graph.

ONE CANONICAL ORDER PER CORPUS VARIANT (review C-2, C-7)
    Everything the embedders receive is a function of the token numbering: the
    walks start from the tokens in order and the triples are sorted by
    (subject token, predicate rank, object token).  The numbering is the order
    of ``canonical_entities(entities, order_key(variant))``:

    ``plain``   the sorted IRIs.  Entities of one namespace get consecutive
                tokens, so this order can carry namespace information to the
                embedders; plain minus hashed is reported as the test of that
                order-borne leakage, and plain is never averaged into the
                headline.
    ``hashed``  the IRI-hashed twin.  The twin leaves the language
                vocabularies and the annotation namespaces readable
                (``hash_corpus.protected_prefixes``: dcterms, skos, foaf, prov,
                schema, ...).  Sorted as strings, those readable entities would
                sit together, grouped by namespace; so each IRI the twin left
                readable is placed where its hash (``build_release.hash_iri``)
                sorts, i.e. exactly as if the twin had hashed it.  The input is
                then identical to that of a fully hashed graph, and no
                namespace reaches the embedders, not even through the order.

    One order per corpus and no repeated-order runs: the order noise is
    independent across ontologies and is inside the bootstrap intervals.

WHAT IS KEPT
    Only triples whose subject and object are both entities: the vendored
    walks discard every other triple (literals, blank nodes, ``rdf:type
    owl:Class``), so dropping them here changes nothing the embedders compute.
"""

from __future__ import annotations

from rdflib import URIRef

VARIANTS = ("plain", "hashed")


def order_key(variant: str):
    """The sort key that gives ``variant``'s canonical token order."""
    if variant == "plain":
        return None
    if variant != "hashed":
        raise ValueError(f"unknown corpus variant {variant!r}; "
                         f"expected one of {VARIANTS}")
    from build_release import hash_iri          # the twin's own hash
    from hash_corpus import protected_prefixes  # what the twin leaves readable
    protected = protected_prefixes()

    def key(iri: str) -> str:
        return hash_iri(iri) if iri.startswith(protected) else iri
    return key


def canonical_entities(entities, key=None) -> list[str]:
    """``entities`` in canonical token order (ties broken by the IRI)."""
    if key is None:
        return sorted(entities)
    return sorted(entities, key=lambda e: (key(e), e))


def embedder_input(graph, entities: list[str], order_key=None
                   ) -> tuple[list[tuple[URIRef, URIRef, URIRef]], list[URIRef]]:
    """(triples, tokens): ``tokens[i]`` = ``e<i>`` stands for ``entities[i]``.

    The token numbering is the order of ``entities`` as given (pass them
    through ``canonical_entities``).  Triples are sorted by (subject token,
    predicate rank, object token), predicates ranked by ``order_key`` (default:
    the IRI), so the input depends on the numbering and the key only.
    """
    index = {e: i for i, e in enumerate(entities)}
    kept = {(index[str(s)], str(p), index[str(o)]) for s, p, o in graph
            if isinstance(s, URIRef) and isinstance(o, URIRef)
            and str(s) in index and str(o) in index}
    preds = sorted({p for _s, p, _o in kept},
                   key=(lambda p: (order_key(p), p)) if order_key else None)
    rank = {p: j for j, p in enumerate(preds)}
    tokens = [URIRef(f"e{i}") for i in range(len(entities))]
    ordered = sorted((s, rank[p], o) for s, p, o in kept)
    triples = [(tokens[s], URIRef(f"p{j}"), tokens[o]) for s, j, o in ordered]
    return triples, tokens
