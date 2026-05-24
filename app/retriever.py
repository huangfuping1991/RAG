from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.schemas import Chunk, QueryAnalysis, RetrievedChunk, SearchRequest
from app.storage import load_chunks, load_pickle, load_vectors
from app.tokenizer import tokenize_zh


@dataclass
class KnowledgeIndex:
    chunks: list[Chunk]
    bm25: object
    vectors: np.ndarray


class HybridRetriever:
    """BM25 + 向量 + rerank 的混合检索器。

    BM25 擅长精确词，比如基金代码、章节标题；向量检索擅长同义表达；
    Cross-Encoder rerank 负责把“看起来相关”的片段再精排一次。
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.index = self._load_index(settings.knowledge_dir)
        # sentence-transformers 依赖 torch / transformers / scipy，启动时才导入，
        # 这样 `/analyze` 等轻量功能不会被大模型依赖拖慢或阻断。
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(settings.embedding_model)
        self.reranker = self._load_reranker()
        self.embedding_memory: dict[str, np.ndarray] = {}

    def _load_index(self, knowledge_dir: Path) -> KnowledgeIndex:
        chunks = load_chunks(knowledge_dir / "chunks.jsonl")
        bm25 = load_pickle(knowledge_dir / "bm25.pkl")
        vectors = load_vectors(knowledge_dir / "vectors.npy")
        return KnowledgeIndex(chunks=chunks, bm25=bm25, vectors=vectors)

    def _load_reranker(self) -> Any | None:
        if not self.settings.enable_cross_encoder:
            return None
        try:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(self.settings.rerank_model)
        except Exception as exc:
            print(f"[rerank] Cross-Encoder 加载失败，使用规则兜底：{exc}")
            return None

    def search(self, req: SearchRequest, analysis: QueryAnalysis | None = None) -> list[RetrievedChunk]:
        query = analysis.rewritten_query if analysis else req.query
        candidates = self._metadata_filter(req, analysis)
        if not candidates:
            return []

        bm25_all = np.asarray(self.index.bm25.get_scores(tokenize_zh(query)), dtype=np.float32)
        query_vec = self._embed_query(query)
        vector_all = self.index.vectors @ query_vec

        bm25_scores = normalize_scores(bm25_all)
        vector_scores = normalize_scores(vector_all)

        scored = []
        for i in candidates:
            chunk = self.index.chunks[i]
            score = (
                self.settings.bm25_weight * float(bm25_scores[i])
                + self.settings.vector_weight * float(vector_scores[i])
                + self._metadata_bonus(chunk, analysis)
            )
            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    bm25_score=float(bm25_scores[i]),
                    vector_score=float(vector_scores[i]),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        pool = scored[: max(req.top_k * 4, req.top_k)]
        return self._rerank(query, pool, analysis, req.top_k)

    def _embed_query(self, query: str) -> np.ndarray:
        if query in self.embedding_memory:
            return self.embedding_memory[query]
        vector = self.encoder.encode([query], normalize_embeddings=True)
        vector = np.asarray(vector[0], dtype=np.float32)
        self.embedding_memory[query] = vector
        return vector

    def _metadata_filter(self, req: SearchRequest, analysis: QueryAnalysis | None) -> list[int]:
        fund_code = req.fund_code or (analysis.fund_code if analysis else None)
        fund_name = req.fund_name or (analysis.fund_name if analysis else None)
        doc_type = req.doc_type or (analysis.doc_type_hint if analysis else None)

        result = []
        for i, chunk in enumerate(self.index.chunks):
            if fund_code and chunk.fund_code != fund_code:
                continue
            if fund_name and chunk.fund_name and fund_name not in chunk.fund_name:
                continue
            # 文档类型只作为强提示，不作为绝对过滤；否则用户问题稍微泛化就可能无结果。
            if doc_type and chunk.doc_type != doc_type:
                continue
            result.append(i)

        if result:
            return result

        # 如果强过滤无结果，就退回到基金过滤，保证系统尽量有答案。
        fallback = []
        for i, chunk in enumerate(self.index.chunks):
            if fund_code and chunk.fund_code != fund_code:
                continue
            fallback.append(i)
        return fallback or list(range(len(self.index.chunks)))

    def _metadata_bonus(self, chunk: Chunk, analysis: QueryAnalysis | None) -> float:
        if not analysis:
            return 0.0
        bonus = 0.0
        if analysis.doc_type_hint and chunk.doc_type == analysis.doc_type_hint:
            bonus += 0.08
        if analysis.time_hint == "latest" and chunk.is_latest:
            bonus += 0.03
        if chunk.content_type == "table" and analysis.question_type in {"fee", "holding", "performance"}:
            bonus += 0.04
        bonus += max(0, 100 - chunk.doc_priority) / 1000
        return bonus

    def _rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        analysis: QueryAnalysis | None,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if self.reranker is not None:
            pairs = [(query, item.chunk.text) for item in candidates]
            scores = self.reranker.predict(pairs)
            for item, score in zip(candidates, scores, strict=False):
                item.rerank_score = float(score)
                item.score = 0.6 * item.score + 0.4 * float(score)
        else:
            self._rule_rerank(candidates, query, analysis)

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[:top_k]

    def _rule_rerank(self, candidates: list[RetrievedChunk], query: str, analysis: QueryAnalysis | None) -> None:
        keywords = {
            "fee": ["赎回", "申购", "费率", "费用", "销售服务费", "管理费", "托管费"],
            "investment_scope": ["投资范围", "基金的投资", "投资策略", "投资限制"],
            "risk": ["风险", "风险收益特征", "风险提示"],
            "fund_manager": ["基金经理", "任职", "简介"],
            "holding": ["资产组合", "前十大", "持仓", "股票投资"],
            "performance": ["净值表现", "增长率", "业绩比较基准"],
        }
        q_type = analysis.question_type if analysis else "general"
        words = keywords.get(q_type, [])
        for item in candidates:
            haystack = " ".join(item.chunk.section_path) + "\n" + item.chunk.text[:300]
            bonus = sum(0.05 for word in words if word in haystack)
            if any(word in query for word in words):
                bonus += 0.03
            item.rerank_score = bonus
            item.score += bonus


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    min_score = float(scores.min())
    max_score = float(scores.max())
    if max_score - min_score < 1e-6:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - min_score) / (max_score - min_score)
