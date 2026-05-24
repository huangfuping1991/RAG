from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app.chunker import build_chunks
from app.config import get_settings
from app.pdf_parser import parse_pdf
from app.storage import save_chunks, save_pickle, save_vectors
from app.tokenizer import tokenize_zh


def ingest(input_dir: Path) -> None:
    """把 PDF 目录入库。

    入库会生成三类文件：
    - chunks.jsonl：文本和 metadata；
    - bm25.pkl：关键词检索索引；
    - vectors.npy：向量检索索引。
    """

    settings = get_settings()
    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")

    all_chunks = []
    for pdf_path in pdf_files:
        pages = parse_pdf(pdf_path)
        chunks = build_chunks(pdf_path, pages)
        all_chunks.extend(chunks)
        print(f"parsed {pdf_path.name}: {len(chunks)} chunks")

    texts = [chunk.text for chunk in all_chunks]
    tokenized = [tokenize_zh(text) for text in texts]
    bm25 = BM25Okapi(tokenized)

    # 延迟导入，避免只做 PDF 检查时也加载大模型依赖。
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(settings.embedding_model)
    vectors = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    vectors = np.asarray(vectors, dtype=np.float32)

    out_dir = settings.knowledge_dir
    save_chunks(all_chunks, out_dir / "chunks.jsonl")
    save_pickle(bm25, out_dir / "bm25.pkl")
    save_vectors(vectors, out_dir / "vectors.npy")
    print(f"saved {len(all_chunks)} chunks to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="PDF directory")
    args = parser.parse_args()
    ingest(args.input)


if __name__ == "__main__":
    main()
