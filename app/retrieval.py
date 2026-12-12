"""Hybrid retrieval over the catalog: BM25 (lexical) + embeddings (semantic), fused with RRF.

BM25 catches exact skill names ("Java 8", "SQL Server"); embeddings catch paraphrase
("people who talk to customers" -> customer service simulations). Either one alone works,
so the service still runs if the embedding endpoint is down.
"""
from __future__ import annotations

import logging
import re
import threading
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi

from . import config, llm
from .catalog import Assessment, Catalog

log = logging.getLogger(__name__)

STOPWORDS = set("""a an and are as at be by for from has have i in is it of on or our that the this to
we with who will would you your need needs want looking hire hiring role candidate candidates test tests
assessment assessments someone person people job position""".split())
RRF_K = 60


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\+\#\.]*", text.lower())
    return [t.rstrip(".") for t in tokens if t.rstrip(".") and t not in STOPWORDS]


class Retriever:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.items = catalog.items
        self.bm25 = BM25Okapi([tokenize(a.search_text()) for a in self.items])
        self.collection = None
        threading.Thread(target=self._build_index, daemon=True).start()

    # ---- embeddings (Chroma, embedded/ephemeral; vectors come from text-embedding-3-small) -------------
    def _build_index(self) -> None:
        """Runs in a background thread at startup. Until it finishes (or if it fails) search is BM25-only."""
        try:
            import chromadb
            from chromadb.config import Settings

            docs = [a.search_text()[:2000] for a in self.items]
            vectors = []
            for i in range(0, len(docs), 128):
                vectors.extend(llm.embed(docs[i:i + 128], timeout=60))
            client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
            collection = client.get_or_create_collection(
                "shl_catalog",
                metadata={"embedding_model": config.EMBEDDING_MODEL,
                          "embedding_dimensions": config.EMBEDDING_DIMENSIONS, "hnsw:space": "cosine"},
                embedding_function=None,
            )
            collection.add(ids=[str(i) for i in range(len(docs))], embeddings=vectors, documents=docs)
            self.collection = collection
            log.info("chroma index ready (%d vectors)", len(docs))
        except Exception as exc:  # noqa: BLE001 - the service must stay up without vectors
            log.warning("vector index unavailable, using BM25 only: %s", exc)

    @property
    def has_embeddings(self) -> bool:
        return self.collection is not None

    # ---- search -----------------------------------------------------------------------
    def bm25_ranking(self, query: str) -> list[int]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(-scores)
        return [int(i) for i in order if scores[i] > 0]

    def bm25_best_score(self, query: str) -> float:
        tokens = tokenize(query)
        return float(self.bm25.get_scores(tokens).max()) if tokens else 0.0

    def search(self, queries: list[str], top_k: int = 30, timeout: float = 6.0) -> list[Assessment]:
        """Reciprocal-rank fusion across every query and both retrievers."""
        queries = [q.strip() for q in queries if q and q.strip()][:6]
        if not queries:
            return []
        fused: dict[int, float] = defaultdict(float)
        for q in queries:
            for rank, idx in enumerate(self.bm25_ranking(q)[:50]):
                fused[idx] += 1.0 / (RRF_K + rank)
        if self.collection is not None and timeout > 1:
            try:
                qvecs = llm.embed(queries, timeout=timeout)
                result = self.collection.query(query_embeddings=qvecs, n_results=50)
                for ids in result["ids"]:
                    for rank, idx in enumerate(ids):
                        fused[int(idx)] += 1.0 / (RRF_K + rank)
            except Exception as exc:  # noqa: BLE001
                log.warning("vector search failed, BM25 only: %s", exc)
        order = sorted(fused, key=lambda i: -fused[i])
        return [self.items[i] for i in order[:top_k]]


def apply_constraints(items: list[Assessment], constraints: dict) -> list[Assessment]:
    """Hard filters the user stated explicitly. Unknown values are kept, not dropped."""
    max_minutes = constraints.get("max_duration_minutes")
    remote = constraints.get("remote_required")
    adaptive = constraints.get("adaptive_required")
    language = (constraints.get("language") or "").strip().lower()
    excluded = set(constraints.get("exclude_types") or [])
    out = []
    for a in items:
        if isinstance(max_minutes, (int, float)) and a.duration_minutes and a.duration_minutes > max_minutes:
            continue
        if remote is True and not a.remote:
            continue
        if adaptive is True and not a.adaptive:
            continue
        if language and a.languages and not any(language in l.lower() for l in a.languages):
            continue
        if excluded and a.type_codes and set(a.type_codes) <= excluded:
            continue
        out.append(a)
    return out
