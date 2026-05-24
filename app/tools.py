from __future__ import annotations

from datetime import date

from app.schemas import QueryAnalysis, ToolResult


async def run_mock_tool(analysis: QueryAnalysis) -> ToolResult | None:
    """模拟银行业务接口。

    真实项目会调行情、账户、交易系统。这里用 mock 数据表达“路由能力”，
    面试或学习时可以讲清楚：实时数据不能只靠 RAG。
    """

    code = analysis.fund_code or "022717"
    if analysis.question_type == "realtime_nav":
        return ToolResult(
            name="mock_market_nav",
            data={
                "fund_code": code,
                "nav_date": str(date.today()),
                "unit_nav": "1.0233",
                "daily_change": "+0.42%",
                "source": "mock 行情接口",
            },
            message="该问题涉及实时净值，已模拟调用行情接口。",
        )
    if analysis.question_type == "account":
        return ToolResult(
            name="mock_account_position",
            data={"fund_code": code, "shares": "1,000.00", "available_shares": "1,000.00"},
            message="该问题涉及个人账户，已模拟调用账户接口。",
        )
    if analysis.question_type == "trade_status":
        return ToolResult(
            name="mock_trade_status",
            data={"fund_code": code, "status": "已确认", "confirm_date": str(date.today())},
            message="该问题涉及交易状态，已模拟调用交易接口。",
        )
    return None

