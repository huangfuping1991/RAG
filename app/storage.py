from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import Chunk


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json(ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open("r", encoding="utf-8") as f:
        return [Chunk.model_validate(json.loads(line)) for line in f if line.strip()]


def save_pickle(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def save_vectors(vectors: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    np.save(path, vectors)


def load_vectors(path: Path) -> np.ndarray:
    return np.load(path)
