from __future__ import annotations

import hashlib

from redis.asyncio import Redis

from app.config import Settings
from app.schemas import ChatRequest


class AnswerCache:
    def __init__(self, settings: Settings):
        self.redis = Redis.from_url(settings.redis_url, decode_responses=True)

    def make_key(self, req: ChatRequest) -> str:
        raw = f"{req.fund_code}:{req.fund_name}:{req.doc_type}:{req.query}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"rag:answer:{digest}"

    async def get(self, req: ChatRequest) -> str | None:
        try:
            return await self.redis.get(self.make_key(req))
        except Exception:
            return None

    async def set(self, req: ChatRequest, answer: str, ttl: int = 3600) -> None:
        try:
            await self.redis.set(self.make_key(req), answer, ex=ttl)
        except Exception:
            return
