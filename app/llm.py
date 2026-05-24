from __future__ import annotations

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.config import Settings


class QwenClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(api_key=settings.qwen_api_key, base_url=settings.qwen_base_url)

    async def stream_chat(self, messages: list[dict]) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.settings.qwen_model,
            messages=messages,
            temperature=0.2,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
