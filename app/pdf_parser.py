from __future__ import annotations

import re
from pathlib import Path

import fitz


TITLE_PATTERN = re.compile(
    r"^(第[一二三四五六七八九十百]+[章节]|[一二三四五六七八九十]+、|\d+(\.\d+)+\s+).{2,60}$"
)


def clean_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    line = re.sub(r"^\d+\s*/\s*\d+$", "", line)
    return line


def looks_like_header_or_footer(line: str) -> bool:
    if not line:
        return True
    if re.fullmatch(r"[-—_ ]*\d+[-—_ ]*", line):
        return True
    if "基金合同" in line and len(line) < 12:
        return True
    if "招募说明书" in line and len(line) < 16:
        return True
    return False


def is_title(line: str) -> bool:
    if len(line) > 80:
        return False
    if re.fullmatch(r"20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日", line):
        return False
    return bool(TITLE_PATTERN.match(line))


def parse_pdf(pdf_path: Path) -> list[dict]:
    """Parse a PDF into page-level blocks.

    The parser keeps page numbers and coarse title signals. In a production
    system, this is where table extraction and OCR fallback would be plugged in.
    """
    doc = fitz.open(stream=pdf_path.read_bytes(), filetype="pdf")
    pages: list[dict] = []

    for page_idx, page in enumerate(doc, start=1):
        raw = page.get_text("text")
        lines = [clean_line(line) for line in raw.splitlines()]
        lines = [line for line in lines if not looks_like_header_or_footer(line)]

        blocks = []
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

        pages.append({"page": page_idx, "blocks": blocks})

    return pages
