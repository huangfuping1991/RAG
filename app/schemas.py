from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


QuestionType = Literal[
    "fee",
    "risk",
    "investment_scope",
    "fund_manager",
    "holding",
    "performance",
    "realtime_nav",
    "account",
    "trade_status",
    "general",
]

RouteType = Literal["rag", "tool", "hybrid"]


class Chunk(BaseModel):
    """知识库里最小的可检索单元。

    可以把 chunk 理解成“带身份证的知识片段”。正文是 text，其他字段是 metadata，
    用来告诉系统这段话来自哪只基金、哪份文件、哪一页、哪个章节。
    """

    id: str
    text: str
    fund_code: str | None = None
    fund_name: str | None = None
    doc_type: str | None = None
    doc_priority: int = 50
    chapter_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    effective_date: str | None = None
    announcement_date: str | None = None
    report_period: str | None = None
    version: str | None = None
    is_latest: bool = True
    business_scene: str = "fund"
    answerable_by: str = "rag"
    source_file: str
    content_type: str = "text"


class QueryAnalysis(BaseModel):
    """查询理解结果。

    RAG 不应该拿到用户问题就直接搜。金融场景里，先判断用户在问什么，
    再决定走 RAG、走工具接口，还是两者都走。
    """

    original_query: str
    rewritten_query: str
    question_type: QuestionType = "general"
    route: RouteType = "rag"
    fund_code: str | None = None
    fund_name: str | None = None
    doc_type_hint: str | None = None
    time_hint: str | None = None
    need_rag: bool = True
    need_tool: bool = False
    slots: dict[str, str] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str
    fund_code: str | None = None
    fund_name: str | None = None
    doc_type: str | None = None
    top_k: int = 8


class ChatRequest(SearchRequest):
    user_id: str | None = None
    stream: bool = True


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0


class ToolResult(BaseModel):
    name: str
    data: dict[str, Any]
    message: str

