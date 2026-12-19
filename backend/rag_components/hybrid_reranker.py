from collections import Counter
import math
import re
import time
from typing import Any

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class HybridReranker:
    """Two-stage retriever: Hybrid (Dense Bi-Encoder + BM25 via RRF) followed by Cross-Encoder reranking."""

    def __init__(
        self,
        vectorstore: Any,
        reranker_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
        cross_encoder: Any | None = None,
    ) -> None:
        self.vectorstore = vectorstore
        self.reranker_model = reranker_model
        self.rrf_k = rrf_k

        raw = vectorstore._collection.get(include=["documents", "metadatas"])
        raw_docs = (raw or {}).get("documents") or []
        raw_metas = (raw or {}).get("metadatas") or []

        self.documents: list[Document] = [
            Document(page_content=text or "", metadata=dict(meta or {}))
            for text, meta in zip(raw_docs, raw_metas)
        ]

        # Build lightweight in-memory Okapi BM25 index (no extra dependencies)
        self.doc_tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        df: Counter[str] = Counter()
        for doc in self.documents:
            tokens = re.findall(r"[a-z0-9]+", doc.page_content.lower())
            tf = Counter(tokens)
            self.doc_tf.append(tf)
            self.doc_len.append(len(tokens))
            df.update(tf.keys())

        n_docs = len(self.documents)
        self.avgdl = (sum(self.doc_len) / n_docs) if n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        if cross_encoder is not None:
            self.cross_encoder = cross_encoder
        elif reranker_model:
            self.cross_encoder = CrossEncoder(reranker_model)
        else:
            self.cross_encoder = None

    def retrieve_hybrid_with_scores(
        self,
        query: str,
        candidate_k: int = 40,
        query_vector: list[float] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve candidate_k chunks using Dense + BM25 fused via RRF alongside fusion scores."""
        if not self.documents:
            if query_vector is not None and hasattr(self.vectorstore, "similarity_search_by_vector"):
                docs = self.vectorstore.similarity_search_by_vector(query_vector, k=candidate_k)
            else:
                docs = self.vectorstore.similarity_search(query, k=candidate_k)
            return [(d, round(1.0 / (self.rrf_k + i), 6)) for i, d in enumerate(docs, start=1)]

        fetch_k = min(candidate_k, len(self.documents))
        if query_vector is not None and hasattr(self.vectorstore, "similarity_search_by_vector"):
            dense_docs = self.vectorstore.similarity_search_by_vector(query_vector, k=fetch_k)
        else:
            dense_docs = self.vectorstore.similarity_search(query, k=fetch_k)

        # Score all corpus docs with Okapi BM25 (k1=1.5, b=0.75)
        q_tokens = re.findall(r"[a-z0-9]+", query.lower())
        bm25_scores: list[tuple[float, int]] = []
        for idx, (tf, dl) in enumerate(zip(self.doc_tf, self.doc_len)):
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq:
                    idf = self.idf.get(term, 0.0)
                    score += idf * (freq * 2.5) / (freq + 1.5 * (0.25 + 0.75 * dl / self.avgdl))
            if score > 0.0:
                bm25_scores.append((score, idx))
        bm25_scores.sort(key=lambda x: x[0], reverse=True)
        sparse_docs = [self.documents[idx] for _s, idx in bm25_scores[:fetch_k]]

        # Fuse dense and sparse rankings with RRF
        fused: dict[tuple[Any, Any, str], list[Any]] = {}
        for rank, doc in enumerate(dense_docs, start=1):
            key = (doc.metadata.get("page"), doc.metadata.get("start_index"), doc.page_content)
            entry = fused.setdefault(key, [0.0, doc])
            entry[0] += 1.0 / (self.rrf_k + rank)

        for rank, doc in enumerate(sparse_docs, start=1):
            key = (doc.metadata.get("page"), doc.metadata.get("start_index"), doc.page_content)
            entry = fused.setdefault(key, [0.0, doc])
            entry[0] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(fused.values(), key=lambda x: x[0], reverse=True)
        return [(doc, float(score)) for score, doc in ranked[:candidate_k]]

    def retrieve_hybrid(
        self,
        query: str,
        candidate_k: int = 40,
        query_vector: list[float] | None = None,
    ) -> list[Document]:
        """Retrieve candidate_k chunks using Dense + BM25 fused via Reciprocal Rank Fusion."""
        return [doc for doc, _score in self.retrieve_hybrid_with_scores(query, candidate_k=candidate_k, query_vector=query_vector)]

    def rerank(self, query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
        """Score candidate documents with the Cross-Encoder and keep the top_k best."""
        if not documents or self.cross_encoder is None:
            return documents[:top_k]

        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, documents), key=lambda item: float(item[0]), reverse=True)
        return [doc for _score, doc in ranked[:top_k]]

    def retrieve_dense_and_rerank(self, query: str, candidate_k: int = 30, top_k: int = 5) -> list[Document]:
        """Retrieve candidate_k dense Bi-Encoder chunks (no BM25), then cross-encoder rerank to top_k."""
        fetch_k = min(candidate_k, len(self.documents)) if self.documents else candidate_k
        candidates = self.vectorstore.similarity_search(query, k=fetch_k)
        return self.rerank(query, candidates, top_k=top_k)

    def retrieve_and_rerank(self, query: str, candidate_k: int = 40, top_k: int = 5) -> list[Document]:
        """Run hybrid retrieval for candidate_k chunks, then cross-encoder rerank to top_k."""
        candidates = self.retrieve_hybrid(query, candidate_k=candidate_k)
        return self.rerank(query, candidates, top_k=top_k)

    def retrieve_with_timings(
        self,
        query: str,
        retrieval_mode: str = "hybrid_rerank",
        candidate_k: int = 30,
        top_k: int = 5,
    ) -> tuple[list[Document], dict[str, float]]:
        """Execute retrieval and return documents alongside embed/retrieve/rerank durations and score spread."""
        embed_fn = getattr(self.vectorstore, "_embedding_function", None)
        query_vec: list[float] | None = None
        embed_ms = 0.0
        if embed_fn is not None and hasattr(embed_fn, "embed_query") and hasattr(self.vectorstore, "similarity_search_by_vector"):
            t_emb = time.perf_counter()
            query_vec = embed_fn.embed_query(query)
            embed_ms = round((time.perf_counter() - t_emb) * 1000, 2)

        t_ret = time.perf_counter()
        scored_candidates: list[tuple[Document, float]] = []
        if retrieval_mode in ("dense", "bi_encoder", "dense_rerank"):
            fetch_k = (
                top_k
                if retrieval_mode in ("dense", "bi_encoder")
                else (min(candidate_k, len(self.documents)) if self.documents else candidate_k)
            )
            candidates = (
                self.vectorstore.similarity_search_by_vector(query_vec, k=fetch_k)
                if query_vec is not None
                else self.vectorstore.similarity_search(query, k=fetch_k)
            )
            scored_candidates = [(d, round(1.0 / rank, 6)) for rank, d in enumerate(candidates, start=1)]
        else:
            cand_limit = top_k if retrieval_mode == "hybrid" else candidate_k
            scored_candidates = self.retrieve_hybrid_with_scores(query, candidate_k=cand_limit, query_vector=query_vec)
            candidates = [doc for doc, _score in scored_candidates]
        retrieve_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        rerank_ms = 0.0
        final_scores: list[float]
        if retrieval_mode in ("dense_rerank", "hybrid_rerank") and candidates and self.cross_encoder is not None:
            t_rr = time.perf_counter()
            raw_scores = self.cross_encoder.predict([(query, d.page_content) for d in candidates])
            ranked = sorted(zip(raw_scores, candidates), key=lambda item: float(item[0]), reverse=True)[:top_k]
            docs = [doc for _score, doc in ranked]
            final_scores = [float(score) for score, _doc in ranked]
            rerank_ms = round((time.perf_counter() - t_rr) * 1000, 2)
        else:
            kept = scored_candidates[:top_k]
            docs = [doc for doc, _score in kept]
            final_scores = [score for _doc, score in kept]

        top_score = round(max(final_scores), 4) if final_scores else 0.0
        min_score = round(min(final_scores), 4) if final_scores else 0.0
        return docs, {
            "embed_ms": embed_ms,
            "retrieve_ms": retrieve_ms,
            "rerank_ms": rerank_ms,
            "top_score": top_score,
            "min_score": min_score,
            "score_spread": round(top_score - min_score, 4),
        }
