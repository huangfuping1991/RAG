from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.schemas import Chunk


DOC_TYPE_MAP = {
    "基金合同": "fund_contract",
    "招募说明书": "prospectus",
    "产品资料概要": "product_summary",
    "季度报告": "quarterly_report",
    "年度报告": "annual_report",
    "公告": "announcement",
    "定期报告": "periodic_report",
}

DOC_PRIORITY = {
    "fund_contract": 10,
    "prospectus": 20,
    "product_summary": 30,
    "announcement": 40,
    "quarterly_report": 50,
    "annual_report": 55,
    "periodic_report": 60,
}


def build_chunks(pdf_path: Path, pages: list[dict]) -> list[Chunk]:
    """把 PDF 页面块变成知识库 chunk。

    这里的核心思想是：普通段落可以按长度切，但表格尽量整块保留。
    金融费率表、持仓表如果被切断，后续检索和生成很容易答错。
    """

    filename = pdf_path.name
    fund_code = infer_fund_code(filename)
    fund_name = infer_fund_name(filename)
    doc_type = infer_doc_type(filename)
    doc_date = infer_date(filename)
    report_period = infer_report_period(filename)

    chunks: list[Chunk] = []
    section_path: list[str] = []
    idx = 0

    for page in pages:
        page_no = page["page"]
        for block in page["blocks"]:
            text = block["text"].strip()
            if not text:
                continue

            if block["type"] == "title":
                section_path = update_section_path(section_path, text)
                continue

            content_type = "table" if block["type"] == "table" or is_table_like(text) else "text"
            pieces = [text] if content_type == "table" else split_long_text(text)

            for piece in pieces:
                idx += 1
                chunks.append(
                    Chunk(
                        id=make_chunk_id(filename, page_no, idx, piece),
                        text=piece,
                        fund_code=fund_code,
                        fund_name=fund_name,
                        doc_type=doc_type,
                        doc_priority=DOC_PRIORITY.get(doc_type or "", 99),
                        chapter_title=section_path[-1] if section_path else None,
                        section_path=section_path.copy(),
                        page_start=page_no,
                        page_end=page_no,
                        effective_date=doc_date,
                        announcement_date=doc_date,
                        report_period=report_period,
                        version=doc_date,
                        is_latest=True,
                        business_scene="fund",
                        answerable_by="rag",
                        source_file=str(pdf_path),
                        content_type=content_type,
                    )
                )

    return chunks


def update_section_path(section_path: list[str], title: str) -> list[str]:
    if title.startswith("第") and ("章" in title or "节" in title):
        return [title]
    if re.match(r"^[一二三四五六七八九十]+、", title):
        return [title]
    number_match = re.match(r"^(\d+(?:\.\d+)+)\s+", title)
    if number_match:
        level = number_match.group(1).count(".")
        return section_path[: max(level - 1, 0)] + [title]
    return section_path[:1] + [title]


def infer_fund_code(filename: str) -> str | None:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", filename)
    return match.group(1) if match else None


def infer_doc_type(filename: str) -> str | None:
    for keyword, doc_type in DOC_TYPE_MAP.items():
        if keyword in filename:
            return doc_type
    return None


def infer_fund_name(filename: str) -> str | None:
    stem = Path(filename).stem
    stem = re.sub(r"^\d{6}[_-]?", "", stem)
    stem = re.sub(r"_?20\d{6}$", "", stem)
    stem = re.sub(r"\d{4}年第\d季度报告", "", stem)
    for keyword in DOC_TYPE_MAP:
        stem = stem.replace(keyword, "")
    return stem.strip("_- ") or None


def infer_date(filename: str) -> str | None:
    match = re.search(r"(20\d{2})[-_.年]?(\d{2})[-_.月]?(\d{2})", filename)
    if not match:
        return None
    return "-".join(match.groups())


def infer_report_period(filename: str) -> str | None:
    match = re.search(r"(20\d{2})年第([1-4])季度", filename)
    if match:
        return f"{match.group(1)}Q{match.group(2)}"
    return None


def is_table_like(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    if text.count("|") >= 6:
        return True
    separator_hits = sum(1 for line in lines if re.search(r"\s{2,}", line))
    keyword_hits = sum(1 for line in lines if any(k in line for k in ["费率", "金额", "期限", "份额", "比例", "项目"]))
    return separator_hits >= 2 or keyword_hits >= 2


def split_long_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}|(?<=。)\s*", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for paragraph in paragraphs:
        if len(buf) + len(paragraph) <= max_chars:
            buf = f"{buf}\n{paragraph}".strip()
            continue
        if buf:
            chunks.append(buf)
        prefix = buf[-overlap:] if overlap and buf else ""
        buf = f"{prefix}\n{paragraph}".strip()

    if buf:
        chunks.append(buf)
    return chunks


def make_chunk_id(source_file: str, page: int, idx: int, text: str) -> str:
    digest = hashlib.sha1(f"{source_file}:{page}:{idx}:{text[:80]}".encode("utf-8")).hexdigest()
    return digest[:16]

