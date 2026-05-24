from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.query_understanding import analyze_query
from app.retriever import HybridRetriever
from app.schemas import SearchRequest
from app.storage import ensure_dir


def load_questions(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(questions_path: Path, badcase_path: Path) -> None:
    """计算 Recall@K 和 MRR。

    每条问题里可以写 expected_keywords、expected_doc_type、expected_section_keywords。
    只要 Top-K 结果命中这些期望，就算召回成功。
    """

    settings = get_settings()
    retriever = HybridRetriever(settings)
    questions = load_questions(questions_path)
    badcases = []
    hit3 = hit5 = 0
    mrr_total = 0.0

    for item in questions:
        req = SearchRequest(
            query=item["query"],
            fund_code=item.get("fund_code"),
            fund_name=item.get("fund_name"),
            top_k=max(8, item.get("top_k", 8)),
        )
        analysis = analyze_query(req.query, req.fund_code, req.fund_name)
        results = retriever.search(req, analysis)
        ranks = [idx + 1 for idx, result in enumerate(results) if is_expected(result.chunk, item)]
        first_rank = ranks[0] if ranks else None

        if first_rank and first_rank <= 3:
            hit3 += 1
        if first_rank and first_rank <= 5:
            hit5 += 1
        if first_rank:
            mrr_total += 1 / first_rank
        else:
            badcases.append(
                {
                    "query": item["query"],
                    "analysis": analysis.model_dump(),
                    "expected": item,
                    "top_results": [r.chunk.model_dump() | {"score": r.score} for r in results[:5]],
                }
            )

    total = len(questions) or 1
    metrics = {
        "total": len(questions),
        "recall@3": round(hit3 / total, 4),
        "recall@5": round(hit5 / total, 4),
        "mrr": round(mrr_total / total, 4),
        "badcase_count": len(badcases),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    ensure_dir(badcase_path.parent)
    with badcase_path.open("w", encoding="utf-8") as f:
        for badcase in badcases:
            f.write(json.dumps(badcase, ensure_ascii=False) + "\n")
    print(f"badcases saved to {badcase_path}")


def is_expected(chunk, item: dict) -> bool:
    if item.get("expected_doc_type") and chunk.doc_type != item["expected_doc_type"]:
        return False
    expected_keywords = item.get("expected_keywords", [])
    if expected_keywords and not any(keyword in chunk.text for keyword in expected_keywords):
        return False
    section_keywords = item.get("expected_section_keywords", [])
    section = " ".join(chunk.section_path)
    if section_keywords and not any(keyword in section for keyword in section_keywords):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--badcases", default=Path("eval/badcases.jsonl"), type=Path)
    args = parser.parse_args()
    evaluate(args.questions, args.badcases)


if __name__ == "__main__":
    main()

