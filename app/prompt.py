from __future__ import annotations

from app.schemas import RetrievedChunk


SYSTEM_PROMPT = """你是银行金融垂域智能问答助手。
你必须遵守以下规则：
1. 只能基于给定资料回答，不要编造。
2. 如果资料不足，明确说明“当前资料无法确认”。
3. 不承诺收益，不做具体买卖建议。
4. 涉及净值、收益率、账户余额、交易状态等实时信息时，说明需要查询业务接口。
5. 回答要包含依据来源，尽量给出文档、章节和页码。
"""


def build_context(results: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, item in enumerate(results, start=1):
        chunk = item.chunk
        source = (
            f"来源{idx}: {chunk.source_file}; "
            f"章节: {' > '.join(chunk.section_path) or chunk.chapter_title or '未知'}; "
            f"页码: {chunk.page_start}; "
            f"版本: {chunk.version or '未知'}"
        )
        blocks.append(f"{source}\n内容:\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_messages(query: str, results: list[RetrievedChunk]) -> list[dict]:
    context = build_context(results)
    user_prompt = f"""请回答用户问题。

用户问题：
{query}

可用资料：
{context}

请按“结论 / 依据 / 风险提示”的结构输出。
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
