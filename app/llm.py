from __future__ import annotations

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.config import Settings


class QwenClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(api_key=settings.qwen_api_key, base_url=settings.qwen_base_url)

    async def stream_chat(self, messages: list[dict]) -> AsyncIterator[str]:
        if not self.settings.qwen_api_key:
            yield "当前未配置 Qwen API Key，已完成检索和上下文组装。请在 `.env` 中配置 QWEN_API_KEY 后获取模型生成答案。"
            return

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
