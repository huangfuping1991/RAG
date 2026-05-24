from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    text: str
    fund_code: Optional[str] = None
    fund_name: Optional[str] = None
    doc_type: Optional[str] = None
    chapter_title: Optional[str] = None
    section_path: List[str] = Field(default_factory=list)
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    effective_date: Optional[str] = None
    announcement_date: Optional[str] = None
    version: Optional[str] = None
    source_file: str
    content_type: str = "text"


class SearchRequest(BaseModel):
    query: str
    fund_code: Optional[str] = None
    fund_name: Optional[str] = None
    doc_type: Optional[str] = None
    top_k: int = 8


class ChatRequest(SearchRequest):
    user_id: Optional[str] = None
    stream: bool = True


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
