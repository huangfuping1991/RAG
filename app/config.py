from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-plus"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    knowledge_dir: Path = Path("./knowledge_base")
    redis_url: str = "redis://localhost:6379/0"
    top_k: int = 8
    vector_weight: float = 0.55
    bm25_weight: float = 0.45

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()

