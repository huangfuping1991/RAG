from __future__ import annotations

import json

from app.schemas import QueryAnalysis, RetrievedChunk, ToolResult


SYSTEM_PROMPT = """你是银行金融垂域智能问答助手。
你必须遵守：
1. 只能基于给定资料和工具结果回答，不要编造。
2. 找不到依据时，说“当前资料无法确认”。
3. 不承诺收益，不做具体买卖建议。
4. 实时净值、账户、交易状态必须以工具结果为准。
5. 回答要给出来源，尽量包含文档、章节和页码。
"""


TEMPLATES = {
    "fee": "请按“结论 / 适用条件 / 依据 / 风险提示”回答，费率问题必须说明份额类别、持有期限或金额区间。",
    "risk": "请按“风险结论 / 风险收益特征 / 依据 / 风险提示”回答，不要淡化风险。",
    "investment_scope": "请按“投资范围 / 主要限制 / 依据 / 风险提示”回答。",
    "fund_manager": "请按“基金经理 / 任职信息 / 依据”回答。",
    "holding": "请按“持仓或资产组合 / 报告期 / 依据 / 风险提示”回答。",
    "performance": "请按“业绩表现 / 比较基准 / 依据 / 风险提示”回答。",
    "realtime_nav": "请结合工具结果回答，并说明该数据来自模拟实时接口；文档资料只用于补充说明。",
    "general": "请按“结论 / 依据 / 风险提示”的结构回答。",
}


def build_context(results: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, item in enumerate(results, start=1):
        chunk = item.chunk
        section = " > ".join(chunk.section_path) or chunk.chapter_title or "未知章节"
        source = (
            f"来源{idx}: {chunk.source_file}; "
            f"章节: {section}; "
            f"页码: {chunk.page_start}; "
            f"文档类型: {chunk.doc_type or '未知'}; "
            f"版本: {chunk.version or '未知'}; "
            f"检索分: {item.score:.4f}"
        )
        blocks.append(f"{source}\n内容:\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_messages(
    query: str,
    analysis: QueryAnalysis,
    results: list[RetrievedChunk],
    tool_result: ToolResult | None = None,
) -> list[dict]:
    context = build_context(results)
    tool_text = json.dumps(tool_result.model_dump(), ensure_ascii=False, indent=2) if tool_result else "无"
    style = TEMPLATES.get(analysis.question_type, TEMPLATES["general"])

    user_prompt = f"""用户原始问题：
{query}

查询理解结果：
{json.dumps(analysis.model_dump(), ensure_ascii=False, indent=2)}

工具结果：
{tool_text}

可用文档资料：
{context or "无"}

回答要求：
{style}
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
