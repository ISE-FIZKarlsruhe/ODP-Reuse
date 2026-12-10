"""
recobench.content
==================

Content / embedding recommender backends (Thread 2 core + Thread 1 method):

  * EmbeddingItemRecommender  -- embed the test ontology and each catalog item's
                                 DOCUMENT, recommend by cosine. Catalog-swappable:
                                 with the dataset catalog each item IS a pattern
                                 stem; with ODPReco's FIXED 73-ODP catalog each
                                 item is an ODP (doc = its odps_description.txt
                                 text) that projects to a GT stem via the map.
                                 -> this single backend yields the fixed-vs-dataset
                                 catalog comparison for an LLM-embedding method.
  * EmbeddingOntologyKNN      -- collaborative filtering where ontology-ontology
                                 similarity is cosine of sentence embeddings
                                 (usually stronger than the Jaccard kNN baseline).
  * Doc2VecRecommender        -- a FAITHFUL but correct re-implementation of
                                 ODPReco's "Doc2Vec content similarity" idea using
                                 gensim, trained on the multi-line ontology+pattern
                                 corpus (ODPReco fits on 1-line corpora -> noise;
                                 this is the controlled, fixed dependency).

Embeddings come from an open-source model via one of two providers:
  - 'st:<model>'      sentence-transformers (default 'all-MiniLM-L6-v2'), CPU.
  - 'ollama:<model>'  local Ollama embeddings (e.g. 'embeddinggemma').
Both are cached per process. Heavy deps are imported lazily.
"""
from __future__ import annotations

import contextlib
import hashlib
import logging
import zlib
from pathlib import Path

import numpy as np

from .baselines import random_ranking, rank_from_neighbours
from .core import Ontology, Recommender, pattern_popularity, tokenize, _localname

log = logging.getLogger("recobench.content")


# ----------------------------------------------------------------------
# Embedding providers
# ----------------------------------------------------------------------

_EMBEDDERS: dict[str, "Embedder"] = {}


def get_embedder(spec: str = "st:all-MiniLM-L6-v2",
                 cache_path: Path | str | None = None) -> "Embedder":
    """One shared Embedder per spec and process, so the 25 folds of a run
    embed each text once (and, with ``cache_path``, once across runs)."""
    e = _EMBEDDERS.get(spec)
    if e is None:
        e = _EMBEDDERS[spec] = Embedder(spec, cache_path=cache_path)
    elif cache_path and e.cache_path is None:
        e.attach_cache(cache_path)
    return e


class Embedder:
    """Unified text->vector with an in-process cache. spec = 'st:model' or
    'ollama:model'. Default sentence-transformers all-MiniLM-L6-v2 (CPU, fast).
    With ``cache_path`` vectors are also kept on disk, keyed by SHA-1 of text."""

    def __init__(self, spec: str = "st:all-MiniLM-L6-v2",
                 cache_path: Path | str | None = None):
        self.spec = spec
        self.kind, self.model_name = spec.split(":", 1)
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        self.cache_path = None
        self._disk: dict[str, np.ndarray] = {}
        self._disk_dirty = False
        if cache_path:
            self.attach_cache(cache_path)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def attach_cache(self, cache_path: Path | str) -> None:
        self.cache_path = Path(cache_path)
        if self.cache_path.is_file():
            with np.load(self.cache_path) as z:
                self._disk = {k: z[k] for k in z.files}

    def save(self) -> None:
        if self.cache_path and self._disk_dirty:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npz")
            np.savez(tmp, **self._disk)
            tmp.replace(self.cache_path)
            self._disk_dirty = False

    def _ensure(self):
        if self._model is not None or self.kind == "ollama":
            return
        from sentence_transformers import SentenceTransformer
        log.info("loading sentence-transformer %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)

    def _embed_one_ollama(self, text: str) -> np.ndarray:
        import ollama
        r = ollama.embeddings(model=self.model_name, prompt=text[:8000])
        return np.asarray(r["embedding"], dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._disk:
            for t in texts:
                if t not in self._cache:
                    hit = self._disk.get(self._key(t))
                    if hit is not None:
                        self._cache[t] = hit
        todo = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if todo and self.cache_path is not None:
            log.info("embedding %d new texts with %s", len(todo), self.spec)
        if todo:
            if self.kind == "st":
                self._ensure()
                vecs = self._model.encode(todo, normalize_embeddings=True,
                                          show_progress_bar=False,
                                          batch_size=64)
                for t, v in zip(todo, vecs):
                    self._cache[t] = np.asarray(v, dtype=np.float32)
            else:  # ollama
                for t in todo:
                    v = self._embed_one_ollama(t)
                    n = np.linalg.norm(v)
                    self._cache[t] = v / n if n else v
            if self.cache_path is not None:
                for t in todo:
                    self._disk[self._key(t)] = self._cache[t]
                self._disk_dirty = True
        mat = np.vstack([self._cache[t] for t in texts])
        return mat


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """rows of a (n,d) vs rows of b (m,d), assuming both L2-normalised -> (n,m)."""
    return a @ b.T


# ----------------------------------------------------------------------
# Pattern documents (the dataset-derived item catalog)
# ----------------------------------------------------------------------

def build_pattern_docs(train: list[Ontology], max_files_per_stem: int = 6
                       ) -> dict[str, str]:
    """{stem: document text} aggregated from TRAIN ontologies' pattern files.

    A pattern's document = its stem words + labels/comments/local-names read
    from a few example pattern OWL files (rdflib). This is what the embedding
    item-retriever matches the ontology against. Falls back to stem words only.
    """
    from collections import defaultdict
    try:
        from rdflib import Graph, RDFS, URIRef
    except Exception:
        Graph = None

    files_by_stem: dict[str, list[Path]] = defaultdict(list)
    for o in train:
        pdir = o.owl_path.parent / "patterns"
        if not pdir.is_dir():
            continue
        for f in pdir.iterdir():
            if f.is_file() and f.suffix.lower() in (".owl", ".ttl", ".rdf", ".xml"):
                stem = f.stem.strip().lower()
                if len(files_by_stem[stem]) < max_files_per_stem:
                    files_by_stem[stem].append(f)

    docs: dict[str, str] = {}
    for stem, files in files_by_stem.items():
        words = set(tokenize(stem))
        if Graph is not None:
            for f in files:
                g = Graph()
                ok = False
                for fmt in ((("turtle",) if f.suffix.lower() == ".ttl"
                             else ("xml",)) + ("xml", "turtle")):
                    try:
                        g.parse(str(f), format=fmt); ok = True; break
                    except Exception:
                        continue
                if not ok:
                    continue
                for _s, _p, o_ in g.triples((None, RDFS.label, None)):
                    words |= tokenize(str(o_))
                for _s, _p, o_ in g.triples((None, RDFS.comment, None)):
                    words |= tokenize(str(o_))
                for s_ in set(g.subjects()):
                    if isinstance(s_, URIRef):
                        words |= tokenize(_localname(str(s_)))
        docs[stem] = " ".join(sorted(words)) if words else stem
    return docs


# ----------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------

class EmbeddingItemRecommender(Recommender):
    """Embed ontology vs each catalog item's document; rank by cosine.

    ``pattern_docs`` (stem -> documentation text, see recobench.library) makes
    this a documentation-only recommender over the dataset catalogue: it never
    sees the reuse matrix. Without it, the legacy behaviour applies (documents
    built from the training ontologies' attached ``patterns/`` files).
    item_docs / item_to_stem override the dataset catalog -> lets the SAME model
    run over ODPReco's FIXED catalog (pass the 73 ODP descriptions + the map).
    """
    uses_dataset = True
    information = "documentation"

    def __init__(self, embspec: str = "st:all-MiniLM-L6-v2",
                 item_docs: dict[str, str] | None = None,
                 item_to_stem: dict[str, str] | None = None,
                 label: str | None = None,
                 pattern_docs: dict[str, str] | None = None,
                 embedder=None, fallback_seed: int = 0):
        self.emb = embedder if embedder is not None else get_embedder(embspec)
        self.fallback_seed = fallback_seed
        self._fixed_docs = item_docs
        self._fixed_map = item_to_stem
        self._pattern_docs = pattern_docs
        self.name = label or f"embed_item[{embspec}]"
        if item_docs is not None or pattern_docs is not None:
            self.uses_dataset = False  # fixed catalog / documentation only

    def fit(self, train, catalog):
        self.catalog = list(catalog)
        if self._fixed_docs is not None:
            self.items = list(self._fixed_docs.keys())
            self.item_to_stem = dict(self._fixed_map or {})
            docs = [self._fixed_docs[i] for i in self.items]
        elif self._pattern_docs is not None:
            self.items = sorted(catalog)
            self.item_to_stem = {s: s for s in self.items}
            docs = [self._pattern_docs.get(s) or s for s in self.items]
        else:
            pdocs = build_pattern_docs(train)
            self.items = [s for s in catalog if s in pdocs] or list(catalog)
            self.item_to_stem = {s: s for s in self.items}
            docs = [pdocs.get(s, s) for s in self.items]
        self.item_mat = self.emb.embed(docs)

    def recommend(self, onto: Ontology, top_n: int = 10):
        text = onto.text or ""
        if not text.strip():
            # an empty (e.g. fully masked) text matches no document; a sentence
            # model would still embed it close to the shortest documents.
            # No evidence: the random baseline's ranking for this repeat
            # (``fallback_seed``), as Doc2Vec does
            stems = {self.item_to_stem.get(i) for i in self.items}
            return random_ranking([s for s in stems if s], self.fallback_seed,
                                  onto.name)[:top_n]
        q = self.emb.embed([text])
        sims = _cos(q, self.item_mat)[0]
        order = np.argsort(-sims, kind="stable")
        out, seen = [], set()
        for idx in order:
            stem = self.item_to_stem.get(self.items[idx])
            if stem and stem not in seen:
                seen.add(stem)
                out.append(stem)
            if len(out) >= top_n:
                break
        return out


class EmbeddingOntologyKNN(Recommender):
    """CF with embedding-cosine ontology similarity (vs the Jaccard baseline).

    Scoring is shared with the Jaccard CF (``baselines.rank_from_neighbours``),
    including the 0.01 x popularity tie-breaker that fills the ranking, so the
    two CF rows differ only in how similarity is measured.
    """
    name = "embed_ontology_knn_cf"
    uses_dataset = True
    information = "reuse_matrix"

    def __init__(self, embspec: str = "st:all-MiniLM-L6-v2", k: int = 15,
                 embedder=None, pop_weight: float = 0.01):
        self.emb = embedder if embedder is not None else get_embedder(embspec)
        self.k = k
        self.pop_weight = pop_weight

    def fit(self, train, catalog):
        self.catalog = list(catalog)
        self._catset = set(catalog)
        self.train = sorted(train, key=lambda o: o.name)
        self.train_mat = self.emb.embed([o.text or "" for o in self.train])
        self.pop = pattern_popularity(self.train)
        self._maxpop = max(self.pop.values()) if self.pop else 1

    def recommend(self, onto: Ontology, top_n: int = 10):
        text = onto.text or ""
        if not text.strip():
            # an empty (e.g. fully masked) text is similar to nothing, as an
            # empty bag is for the Jaccard CF: no neighbours, so the popularity
            # tie-breaker alone ranks (a sentence model would embed "" close
            # to the shortest training texts and vote for their patterns)
            neighbours = []
        else:
            q = self.emb.embed([text])
            sims = _cos(q, self.train_mat)[0]
            order = np.argsort(-sims, kind="stable")[: self.k]
            neighbours = [(float(sims[i]), self.train[i]) for i in order
                          if float(sims[i]) > 0]
        return rank_from_neighbours(neighbours, self.catalog, self._catset,
                                    self.pop, self._maxpop, self.pop_weight, top_n)


def _crc32_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


@contextlib.contextmanager
def _deterministic_inference():
    """gensim's infer_vector seeds its starting vector with Python's salted
    ``hash()``; swap in CRC-32 so inference does not depend on PYTHONHASHSEED."""
    import functools
    from gensim.models import doc2vec as _d2v
    from gensim.models.keyedvectors import pseudorandom_weak_vector as _prv
    old = _d2v.pseudorandom_weak_vector
    _d2v.pseudorandom_weak_vector = functools.partial(_prv, hashfxn=_crc32_hash)
    try:
        yield
    finally:
        _d2v.pseudorandom_weak_vector = old


class Doc2VecRecommender(Recommender):
    """ODPReco-style content similarity done correctly (gensim Doc2Vec).

    Trains one Doc2Vec model on the multi-line corpus of TRAIN ontology docs +
    pattern docs, infers a vector for the test ontology, ranks pattern docs by
    cosine. With ``pattern_docs`` (recobench.library) the pattern documents are
    the patterns' own documentation and the recommender never sees the reuse
    matrix; the training ontologies contribute unlabelled text only.
    Deterministic: words in sorted order, CRC-32 hashing, one worker.

    What it is trained on: PV-DM (``dm=1``, ``window=5``) over the texts of the
    TRAINING folds (unlabelled) plus the pattern documents, each document being
    its token SET in alphabetical order -- the context window sees alphabetical
    neighbours, not word order. An empty query text gets the random baseline's
    ranking for the repeat (``fallback_seed``).
    """
    name = "doc2vec"
    uses_dataset = True
    information = "documentation"

    def __init__(self, vector_size: int = 100, epochs: int = 40, seed: int = 1,
                 pattern_docs: dict[str, str] | None = None, fallback_seed: int = 0):
        self.vector_size = vector_size
        self.epochs = epochs
        self.seed = seed
        self.fallback_seed = fallback_seed
        self._pattern_docs = pattern_docs
        if pattern_docs is not None:
            self.uses_dataset = False

    def fit(self, train, catalog):
        # gensim<4.3.3 imports triu/tril from scipy.linalg, removed in scipy>=1.13.
        import scipy.linalg as _sla
        if not hasattr(_sla, "triu"):
            _sla.triu = np.triu
        if not hasattr(_sla, "tril"):
            _sla.tril = np.tril
        from gensim.models.doc2vec import Doc2Vec, TaggedDocument
        self.catalog = list(catalog)
        if self._pattern_docs is not None:
            pdocs = self._pattern_docs
            self.stems = sorted(catalog)
        else:
            pdocs = build_pattern_docs(train)
            self.stems = [s for s in catalog if s in pdocs] or list(catalog)
        docs = []
        for o in sorted(train, key=lambda o: o.name):
            docs.append(TaggedDocument(sorted(tokenize(o.text or "")),
                                       [f"O::{o.name}"]))
        for s in self.stems:
            docs.append(TaggedDocument(sorted(tokenize(pdocs.get(s) or s)),
                                       [f"P::{s}"]))
        self.model = Doc2Vec(docs, vector_size=self.vector_size,
                             min_count=1, epochs=self.epochs, workers=1,
                             seed=self.seed, dm=1, window=5,
                             hashfxn=_crc32_hash)
        self.pat_vecs = {}
        for s in self.stems:
            tag = f"P::{s}"
            if tag in self.model.dv:
                v = self.model.dv[tag]
                n = np.linalg.norm(v)
                self.pat_vecs[s] = v / n if n else v

    def recommend(self, onto: Ontology, top_n: int = 10):
        toks = sorted(tokenize(onto.text or ""))
        if not toks or not self.pat_vecs:
            # no text, no evidence: the random baseline's ranking for this repeat
            return random_ranking(self.stems, self.fallback_seed, onto.name)[:top_n]
        with _deterministic_inference():
            q = self.model.infer_vector(toks, epochs=self.epochs)
        n = np.linalg.norm(q)
        q = q / n if n else q
        scored = sorted(self.pat_vecs.items(),
                        key=lambda kv: (-float(q @ kv[1]), kv[0]))
        return [s for s, _ in scored[:top_n]]
