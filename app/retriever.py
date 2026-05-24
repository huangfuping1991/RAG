from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import Settings
from app.schemas import Chunk, RetrievedChunk, SearchRequest
from app.storage import load_chunks, load_pickle, load_vectors
from app.tokenizer import tokenize_zh


@dataclass
class KnowledgeIndex:
    chunks: list[Chunk]
    bm25: object
    vectors: np.ndarray


class HybridRetriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.index = self._load_index(settings.knowledge_dir)
        self.encoder = SentenceTransformer(settings.embedding_model)

    def _load_index(self, knowledge_dir: Path) -> KnowledgeIndex:
        chunks = load_chunks(knowledge_dir / "chunks.jsonl")
        bm25 = load_pickle(knowledge_dir / "bm25.pkl")
        vectors = load_vectors(knowledge_dir / "vectors.npy")
        return KnowledgeIndex(chunks=chunks, bm25=bm25, vectors=vectors)

    def search(self, req: SearchRequest) -> list[RetrievedChunk]:
        candidates = self._metadata_filter(req)
        if not candidates:
            return []

        query_tokens = tokenize_zh(req.query)
        bm25_all = np.asarray(self.index.bm25.get_scores(query_tokens), dtype=np.float32)

        query_vec = self.encoder.encode([req.query], normalize_embeddings=True)
        query_vec = np.asarray(query_vec[0], dtype=np.float32)
        vector_all = self.index.vectors @ query_vec

        bm25_scores = normalize_scores(bm25_all)
        vector_scores = normalize_scores(vector_all)

        scored: list[RetrievedChunk] = []
        for i in candidates:
            score = (
                self.settings.bm25_weight * float(bm25_scores[i])
                + self.settings.vector_weight * float(vector_scores[i])
            )
            scored.append(
                RetrievedChunk(
                    chunk=self.index.chunks[i],
                    score=score,
                    bm25_score=float(bm25_scores[i]),
                    vector_score=float(vector_scores[i]),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return self._rerank(req.query, scored[: max(req.top_k * 3, req.top_k)])

    def _metadata_filter(self, req: SearchRequest) -> list[int]:
        result = []
        for i, chunk in enumerate(self.index.chunks):
            if req.fund_code and chunk.fund_code != req.fund_code:
                continue
            if req.fund_name and chunk.fund_name and req.fund_name not in chunk.fund_name:
                continue
            if req.doc_type and chunk.doc_type != req.doc_type:
                continue
            result.append(i)
        return result

    def _rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Rule-based rerank placeholder.

        Replace this with a Cross-Encoder model in production. The rules below
        prioritize fee/redemption/investment chapters for common fund questions.
        """
        keywords = {
            "赎回": ["赎回", "费用", "费率", "申购与赎回"],
            "申购": ["申购", "费用", "费率", "申购与赎回"],
            "费": ["费用", "费率", "管理费", "托管费"],
            "投资": ["投资范围", "基金的投资", "投资策略"],
            "风险": ["风险", "风险等级", "风险收益特征"],
        }

        for item in candidates:
            path = " ".join(item.chunk.section_path)
            bonus = 0.0
            for q_word, section_words in keywords.items():
                if q_word in query and any(word in path or word in item.chunk.text[:120] for word in section_words):
                    bonus += 0.08
            item.score += bonus

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[: self.settings.top_k]


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    min_score = float(scores.min())
    max_score = float(scores.max())
    if max_score - min_score < 1e-6:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - min_score) / (max_score - min_score)
