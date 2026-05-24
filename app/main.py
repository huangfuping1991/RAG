from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.cache import MultiLevelCache
from app.config import get_settings
from app.llm import QwenClient
from app.prompt import build_messages
from app.query_understanding import analyze_query
from app.retriever import HybridRetriever
from app.schemas import ChatRequest, QueryAnalysis, SearchRequest
from app.tools import run_mock_tool

app = FastAPI(title="Financial RAG Enhanced Demo", version="0.2.0")

settings = get_settings()
retriever: HybridRetriever | None = None
llm = QwenClient(settings)
cache = MultiLevelCache(settings)


@app.on_event("startup")
def startup() -> None:
    global retriever
    retriever = HybridRetriever(settings)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "0.2.0"}


@app.post("/analyze")
async def analyze(req: SearchRequest) -> dict:
    analysis = await cached_analysis(req)
    return analysis.model_dump()


@app.post("/search")
async def search(req: SearchRequest) -> dict:
    if retriever is None:
        raise RuntimeError("retriever is not initialized")

    analysis = await cached_analysis(req)
    results = retriever.search(req, analysis)
    return {
        "query": req.query,
        "analysis": analysis.model_dump(),
        "results": [serialize_result(item) for item in results],
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(_sse_answer(req), media_type="text/event-stream")


async def _sse_answer(req: ChatRequest) -> AsyncIterator[str]:
    if retriever is None:
        yield sse("error", {"message": "retriever is not initialized"})
        return

    cached_answer = await cache.get_json("final_answer", req.model_dump())
    if cached_answer:
        yield sse("cache", {"hit": True})
        yield sse("analysis", cached_answer["analysis"])
        yield sse("sources", cached_answer.get("sources", []))
        yield sse("delta", {"text": cached_answer["answer"]})
        yield sse("done", {})
        return

    analysis = await cached_analysis(req)
    yield sse("analysis", analysis.model_dump())
    yield sse("route", {"route": analysis.route, "need_rag": analysis.need_rag, "need_tool": analysis.need_tool})

    tool_result = await run_mock_tool(analysis) if analysis.need_tool else None
    if tool_result:
        yield sse("tool_result", tool_result.model_dump())

    results = retriever.search(req, analysis) if analysis.need_rag else []
    sources = [serialize_source(item) for item in results]
    yield sse("sources", {"items": sources})

    if analysis.need_rag and not results and not tool_result:
        answer = "当前资料无法确认。建议核对基金代码、产品名称或补充相关文档后再查询。"
        yield sse("delta", {"text": answer})
        yield sse("done", {})
        return

    messages = build_messages(req.query, analysis, results, tool_result)
    answer_parts: list[str] = []
    async for delta in llm.stream_chat(messages):
        answer_parts.append(delta)
        yield sse("delta", {"text": delta})

    answer = "".join(answer_parts)
    await cache.set_json(
        "final_answer",
        req.model_dump(),
        {"analysis": analysis.model_dump(), "sources": sources, "answer": answer},
    )
    yield sse("done", {})


async def cached_analysis(req: SearchRequest) -> QueryAnalysis:
    payload = req.model_dump()
    cached = await cache.get_json("analysis", payload)
    if cached:
        return QueryAnalysis.model_validate(cached)

    analysis = analyze_query(req.query, req.fund_code, req.fund_name)
    if req.doc_type:
        analysis.doc_type_hint = req.doc_type
    await cache.set_json("analysis", payload, analysis.model_dump())
    return analysis


def serialize_result(item) -> dict:
    return {
        "score": item.score,
        "bm25_score": item.bm25_score,
        "vector_score": item.vector_score,
        "rerank_score": item.rerank_score,
        "chunk": item.chunk.model_dump(),
    }


def serialize_source(item) -> dict:
    chunk = item.chunk
    return {
        "chunk_id": chunk.id,
        "source_file": chunk.source_file,
        "section_path": chunk.section_path,
        "page": chunk.page_start,
        "doc_type": chunk.doc_type,
        "score": item.score,
    }


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

