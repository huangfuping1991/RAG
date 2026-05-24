from __future__ import annotations

import re

from app.schemas import QueryAnalysis, QuestionType


QUESTION_KEYWORDS: list[tuple[QuestionType, list[str]]] = [
    ("realtime_nav", ["最新净值", "单位净值", "累计净值", "今天净值", "净值多少", "涨跌幅"]),
    ("account", ["账户", "余额", "持仓份额", "我的基金", "我买了"]),
    ("trade_status", ["交易状态", "确认了吗", "到账", "赎回到账", "申购确认"]),
    ("fee", ["手续费", "申购费", "赎回费", "费率", "管理费", "托管费", "销售服务费"]),
    ("holding", ["持仓", "前十大", "资产组合", "股票投资", "债券投资"]),
    ("investment_scope", ["投资范围", "投资什么", "能不能买", "股票比例", "投资限制"]),
    ("risk", ["风险", "风险等级", "风险收益特征", "亏损", "适合什么人"]),
    ("fund_manager", ["基金经理", "经理是谁", "管理人", "任职"]),
    ("performance", ["收益", "业绩", "增长率", "回报", "表现"]),
]


REWRITE_TERMS = {
    "手续费": "申购费 赎回费 管理费 托管费 销售服务费",
    "风险高不高": "风险收益特征 风险等级 风险提示",
    "能不能买股票": "投资范围 股票投资比例 投资限制",
    "买了什么": "基金资产组合 前十大持仓 股票投资 债券投资",
    "经理是谁": "基金经理 任职日期 证券从业年限",
}


def analyze_query(query: str, fund_code: str | None = None, fund_name: str | None = None) -> QueryAnalysis:
    """把一句自然语言问题变成结构化信息。

    真实银行项目里可能会用模型做意图识别；这里先用规则实现，
    好处是稳定、透明，也方便你理解每一步为什么这么判断。
    """

    text = query.strip()
    code = fund_code or _find_fund_code(text)
    detected_name = fund_name or _find_fund_name(text)
    question_type = _detect_question_type(text)
    time_hint = _detect_time_hint(text)
    rewritten = rewrite_query(text, question_type)

    need_tool = question_type in {"realtime_nav", "account", "trade_status"}
    need_rag = question_type not in {"account", "trade_status"}
    route = "hybrid" if need_tool and need_rag else "tool" if need_tool else "rag"
    doc_type_hint = _doc_type_hint(question_type)

    reasons = []
    if code:
        reasons.append(f"识别到基金代码 {code}")
    if question_type != "general":
        reasons.append(f"识别到问题类型 {question_type}")
    if need_tool:
        reasons.append("问题涉及实时或账户数据，需要工具接口")
    if need_rag:
        reasons.append("问题需要查询文档依据")

    slots = {}
    if code:
        slots["fund_code"] = code
    if detected_name:
        slots["fund_name"] = detected_name
    if time_hint:
        slots["time_hint"] = time_hint

    return QueryAnalysis(
        original_query=text,
        rewritten_query=rewritten,
        question_type=question_type,
        route=route,
        fund_code=code,
        fund_name=detected_name,
        doc_type_hint=doc_type_hint,
        time_hint=time_hint,
        need_rag=need_rag,
        need_tool=need_tool,
        slots=slots,
        reasons=reasons,
    )


def rewrite_query(query: str, question_type: QuestionType) -> str:
    expanded = query
    for casual_word, formal_terms in REWRITE_TERMS.items():
        if casual_word in query:
            expanded = f"{expanded} {formal_terms}"

    type_terms = {
        "fee": "费用与税收 申购与赎回 费率",
        "risk": "风险收益特征 风险提示",
        "investment_scope": "基金的投资 投资范围 投资限制",
        "fund_manager": "基金经理 简介 任职日期",
        "holding": "投资组合 基金资产组合 前十大持仓",
        "performance": "基金净值表现 业绩比较基准 收益率",
    }
    if question_type in type_terms:
        expanded = f"{expanded} {type_terms[question_type]}"
    return expanded


def _find_fund_code(query: str) -> str | None:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", query)
    return match.group(1) if match else None


def _find_fund_name(query: str) -> str | None:
    match = re.search(r"([\u4e00-\u9fffA-Za-z0-9]+基金)", query)
    return match.group(1) if match else None


def _detect_question_type(query: str) -> QuestionType:
    for question_type, keywords in QUESTION_KEYWORDS:
        if any(keyword in query for keyword in keywords):
            return question_type
    return "general"


def _detect_time_hint(query: str) -> str | None:
    if "最新" in query or "当前" in query or "今天" in query:
        return "latest"
    match = re.search(r"(20\d{2})\s*年?\s*第?([1-4])\s*季度", query)
    if match:
        return f"{match.group(1)}Q{match.group(2)}"
    return None


def _doc_type_hint(question_type: QuestionType) -> str | None:
    if question_type in {"holding", "performance"}:
        return "quarterly_report"
    if question_type in {"fee", "risk", "investment_scope"}:
        return "prospectus"
    return None

