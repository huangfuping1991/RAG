from __future__ import annotations

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.chunker import build_chunks
from app.pdf_parser import parse_pdf


KEYWORDS = ["赎回费", "申购费", "投资范围", "风险收益特征", "基金经理", "基金资产组合"]


def inspect(input_dir: Path, pattern: str) -> None:
    paths = sorted(input_dir.glob(pattern))
    print("matched:", [p.name for p in paths])

    for path in paths:
        pages = parse_pdf(path)
        chunks = build_chunks(path, pages)

        print(f"\nFILE {path.name}")
        print("pages", len(pages), "chunks", len(chunks))
        print("doc_types", sorted({str(chunk.doc_type) for chunk in chunks}))
        print(
            "content_types",
            {
                content_type: sum(1 for chunk in chunks if chunk.content_type == content_type)
                for content_type in sorted({chunk.content_type for chunk in chunks})
            },
        )

        print("sample_sections")
        seen: set[str] = set()
        for chunk in chunks:
            section = " > ".join(chunk.section_path)
            if section and section not in seen:
                seen.add(section)
                print(chunk.page_start, section)
            if len(seen) >= 10:
                break

        print("keyword_hits")
        for keyword in KEYWORDS:
            hits = [
                chunk
                for chunk in chunks
                if keyword in chunk.text or keyword in " ".join(chunk.section_path)
            ]
            preview = hits[0].text[:180].replace("\n", " ") if hits else ""
            print(keyword, len(hits), preview)


if __name__ == "__main__":
    inspect(Path.home() / "Downloads", "022717_*.pdf")
