from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from redis.asyncio import Redis

from app.config import Settings


class MultiLevelCache:
    """Redis + 内存的多级缓存。

    初学者可以这样理解：Redis 是“外部共享缓存”，内存字典是“本进程小抄”。
    如果你电脑没有启动 Redis，代码不会崩，而是自动使用内存缓存。
    """

    def __init__(self, settings: Settings):
        self.ttl = settings.cache_ttl_seconds
        self.memory: dict[str, tuple[float, str]] = {}
        self.redis = Redis.from_url(settings.redis_url, decode_responses=True)

    def make_key(self, namespace: str, payload: Any) -> str:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"rag:{namespace}:{digest}"

    async def get_json(self, namespace: str, payload: Any) -> Any | None:
        key = self.make_key(namespace, payload)
        value = await self._get_raw(key)
        if value is None:
            return None
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None

    async def set_json(self, namespace: str, payload: Any, value: Any) -> None:
        key = self.make_key(namespace, payload)
        raw = json.dumps(value, ensure_ascii=False, default=str)
        await self._set_raw(key, raw)

    async def _get_raw(self, key: str) -> str | None:
        now = time.time()
        item = self.memory.get(key)
        if item and item[0] > now:
            return item[1]

        try:
            value = await self.redis.get(key)
        except Exception:
            return None
        if value is not None:
            self.memory[key] = (now + self.ttl, value)
        return value

    async def _set_raw(self, key: str, value: str) -> None:
        expires_at = time.time() + self.ttl
        self.memory[key] = (expires_at, value)
        try:
            await self.redis.set(key, value, ex=self.ttl)
        except Exception:
            return

