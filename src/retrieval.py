# src/retrieval.py
import re
import time
from typing import Dict, List, Tuple
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from src.embeddings import CHUNKS_PATH, EMBED_MODEL_NAME, FAISS_INDEX_PATH, load_chunks

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> List[str]:
    """Alphanumeric tokenizer so tokens like '70b', '8(5)', or 'dlg' split cleanly."""
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(
        self,
        chunks_path: str = CHUNKS_PATH,
        index_path: str = FAISS_INDEX_PATH,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
    ):
        self.chunks: List[Dict] = load_chunks(chunks_path)
        self.index = faiss.read_index(index_path)

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"Index size ({self.index.ntotal}) != chunk count ({len(self.chunks)}). "
                "Rebuild FAISS index with `python -m src.embeddings`."
            )

        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.embed_model = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(rerank_model_name)

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_vec = self.embed_model.encode(
            [BGE_QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32)

        scores, indices = self.index.search(q_vec, top_k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def retrieve_baseline(self, query: str, top_k: int = 5) -> Dict:
        """Experiment A: Pure dense vector search."""
        t0 = time.perf_counter()
        dense_hits = self._dense_search(query, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        results = []
        for rank, (idx, score) in enumerate(dense_hits, start=1):
            chunk = self.chunks[idx]
            results.append({
                "rank": rank,
                "score": round(score, 4),
                "chunk_id": chunk["chunk_id"],
                "doc_name": chunk["doc_name"],
                "page": chunk["page"],
                "text": chunk["text"],
            })

        return {
            "strategy": "baseline",
            "results": results,
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": 0.0,
        }

    def retrieve_hybrid_rerank(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        rerank_pool: int = 15,
        rrf_k: int = 60,
    ) -> Dict:
        """Experiment B: Dense + BM25 fused via RRF, then Cross-Encoder reranked."""
        t0 = time.perf_counter()
        dense_hits = self._dense_search(query, top_k=candidate_k)
        bm25_hits = self._bm25_search(query, top_k=candidate_k)

        rrf_scores: Dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        top_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:rerank_pool]
        retrieval_ms = (time.perf_counter() - t0) * 1000

        if not top_candidates:
            return {
                "strategy": "hybrid_rerank",
                "results": [],
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": 0.0,
            }

        t1 = time.perf_counter()
        pairs = [(query, self.chunks[idx]["text"]) for idx, _ in top_candidates]
        rerank_scores = self.reranker.predict(pairs, show_progress_bar=False)
        rerank_ms = (time.perf_counter() - t1) * 1000

        rescored = sorted(
            zip(top_candidates, rerank_scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:top_k]

        results = []
        for rank, ((idx, rrf_score), ce_score) in enumerate(rescored, start=1):
            chunk = self.chunks[idx]
            results.append({
                "rank": rank,
                "score": round(float(ce_score), 4),
                "rrf_score": round(float(rrf_score), 5),
                "chunk_id": chunk["chunk_id"],
                "doc_name": chunk["doc_name"],
                "page": chunk["page"],
                "text": chunk["text"],
            })

        return {
            "strategy": "hybrid_rerank",
            "results": results,
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }

    def retrieve(self, query: str, strategy: str = "hybrid_rerank", top_k: int = 5) -> Dict:
        if strategy == "baseline":
            return self.retrieve_baseline(query, top_k=top_k)
        if strategy == "hybrid_rerank":
            return self.retrieve_hybrid_rerank(query, top_k=top_k)
        raise ValueError(f"Unknown retrieval strategy: {strategy}")


if __name__ == "__main__":
    retriever = Retriever()
    test_queries = [
        "Within how many hours must cyber security incidents be reported to CERT-In?",
        "What is the penalty for failing to take reasonable security safeguards under section 8(5) of DPDP Act?",
        "What is the cap on Default Loss Guarantee (DLG) in RBI Digital Lending Directions?",
        "Who won the 2024 ICC T20 Cricket World Cup?",
    ]

    for q in test_queries:
        print(f"\n=== QUERY: {q} ===")
        for strat in ("baseline", "hybrid_rerank"):
            out = retriever.retrieve(q, strategy=strat, top_k=3)
            print(f"[{strat}] retrieval={out['retrieval_ms']}ms | rerank={out['rerank_ms']}ms")
            for r in out["results"]:
                snippet = r["text"].replace("\n", " ")[:95]
                print(f"  #{r['rank']} score={r['score']:>7} | {r['chunk_id']} | {snippet}...")