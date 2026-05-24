from __future__ import annotations

import re


def tokenize_zh(text: str) -> list[str]:
    """Lightweight Chinese tokenizer for BM25.

    It keeps fund codes and English words intact, and uses overlapping Chinese
    bigrams so the example can run without an external segmentation service.
    """
    text = text.lower()
    tokens = re.findall(r"\d{6}|[a-zA-Z][a-zA-Z0-9_]+|\d+\.\d+%?|\d+%?|[\u4e00-\u9fff]", text)

    merged: list[str] = []
    chinese_buf = ""
    for token in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]", token):
            chinese_buf += token
            continue
        if chinese_buf:
            merged.extend(chinese_ngrams(chinese_buf))
            chinese_buf = ""
        merged.append(token)

    if chinese_buf:
        merged.extend(chinese_ngrams(chinese_buf))
    return merged


def chinese_ngrams(text: str) -> list[str]:
    if len(text) <= 2:
        return [text]
    return [text[i : i + 2] for i in range(len(text) - 1)]
