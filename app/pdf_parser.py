from __future__ import annotations

import re
from pathlib import Path

import fitz


TITLE_PATTERN = re.compile(
    r"^(第[一二三四五六七八九十百]+[章节]|[一二三四五六七八九十]+、|\d+(?:\.\d+)+\s+).{2,80}$"
)


def parse_pdf(pdf_path: Path) -> list[dict]:
    """解析 PDF，并保留页码、标题、段落和表格线索。

    PyMuPDF 的表格能力不是专门的金融 PDF 表格引擎，但作为 demo 足够表达：
    1. 先提取页面上的表格；
    2. 再提取普通文本；
    3. 后续 chunker 会把表格整体保留下来，避免表头和表体被切开。
    """

    # 用 bytes 打开 PDF，是为了兼容 Windows 中文路径。
    doc = fitz.open(stream=pdf_path.read_bytes(), filetype="pdf")
    pages: list[dict] = []

    for page_idx, page in enumerate(doc, start=1):
        table_blocks = extract_tables(page)
        text_blocks = extract_text_blocks(page)
        pages.append({"page": page_idx, "blocks": table_blocks + text_blocks})

    return pages


def extract_tables(page: fitz.Page) -> list[dict]:
    blocks: list[dict] = []
    try:
        tables = page.find_tables()
    except Exception:
        return blocks

    for table in tables:
        rows = table.extract()
        markdown = table_to_markdown(rows)
        if markdown:
            blocks.append({"type": "table", "text": markdown})
    return blocks


def table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows = []
    for row in rows:
        cleaned = [clean_line(cell or "") for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if not cleaned_rows:
        return ""

    # Markdown 表格可读性好，也方便大模型理解“列”的含义。
    header = cleaned_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in cleaned_rows[1:]:
        row = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(row[: len(header)]) + " |")
    return "\n".join(lines)


def extract_text_blocks(page: fitz.Page) -> list[dict]:
    raw = page.get_text("text")
    lines = [clean_line(line) for line in raw.splitlines()]
    lines = [line for line in lines if not looks_like_header_or_footer(line)]

    blocks: list[dict] = []
    current: list[str] = []
    for line in lines:
        if is_title(line):
            if current:
                blocks.append({"type": "paragraph", "text": "\n".join(current)})
                current = []
            blocks.append({"type": "title", "text": line})
        else:
            current.append(line)

    if current:
        blocks.append({"type": "paragraph", "text": "\n".join(current)})
    return blocks


def clean_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    line = line.replace("\u3000", " ")
    return line


def looks_like_header_or_footer(line: str) -> bool:
    if not line:
        return True
    if re.fullmatch(r"[-—_ ]*\d+[-—_ ]*", line):
        return True
    if re.fullmatch(r"\d+\s*/\s*\d+", line):
        return True
    if line in {"基金合同", "招募说明书", "产品资料概要"}:
        return True
    return False


def is_title(line: str) -> bool:
    if len(line) > 90:
        return False
    if re.fullmatch(r"20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日", line):
        return False
    if re.fullmatch(r"\d+(\.\d+)?%?", line):
        return False
    return bool(TITLE_PATTERN.match(line))

