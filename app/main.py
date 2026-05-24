from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.cache import AnswerCache
from app.config import get_settings
from app.llm import QwenClient
from app.prompt import build_messages
from app.retriever import HybridRetriever
from app.schemas import ChatRequest, SearchRequest

app = FastAPI(title="Financial RAG Demo", version="0.1.0")

settings = get_settings()
retriever: HybridRetriever | None = None
llm = QwenClient(settings)
cache = AnswerCache(settings)


@app.on_event("startup")
def startup() -> None:
    global retriever
    retriever = HybridRetriever(settings)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    if retriever is None:
        raise RuntimeError("retriever is not initialized")
    results = retriever.search(req)
    return {
        "query": req.query,
        "results": [
            {
                "score": item.score,
                "bm25_score": item.bm25_score,
                "vector_score": item.vector_score,
                "chunk": item.chunk.model_dump(),
            }
            for item in results
        ],
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(_sse_answer(req), media_type="text/event-stream")


async def _sse_answer(req: ChatRequest) -> AsyncIterator[str]:
    if retriever is None:
        yield sse("error", {"message": "retriever is not initialized"})
        return

    cached = await cache.get(req)
    if cached:
        yield sse("cache", {"hit": True})
        yield sse("delta", {"text": cached})
        yield sse("done", {})
        return

    results = retriever.search(req)
    yield sse(
        "sources",
        {
            "items": [
                {
                    "source_file": item.chunk.source_file,
                    "section_path": item.chunk.section_path,
                    "page": item.chunk.page_start,
                    "score": item.score,
                }
                for item in results
            ]
        },
    )

    if not results:
        answer = "当前资料无法确认。建议核对基金代码、产品名称或补充相关文档后再查询。"
        yield sse("delta", {"text": answer})
        yield sse("done", {})
        return

    messages = build_messages(req.query, results)
    answer_parts: list[str] = []
    async for delta in llm.stream_chat(messages):
        answer_parts.append(delta)
        yield sse("delta", {"text": delta})

    await cache.set(req, "".join(answer_parts))
    yield sse("done", {})


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
