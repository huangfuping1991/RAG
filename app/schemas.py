from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    text: str
    fund_code: str | None = None
    fund_name: str | None = None
    doc_type: str | None = None
    chapter_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    effective_date: str | None = None
    announcement_date: str | None = None
    version: str | None = None
    source_file: str
    content_type: str = "text"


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

