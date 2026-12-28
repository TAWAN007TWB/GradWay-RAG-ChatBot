"""Settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = (
    "คุณคือที่ปรึกษาการรับเข้าศึกษาระดับมหาวิทยาลัยที่เชี่ยวชาญโปรแกรมต่างๆ "
    "ใช้เอกสารรับเข้าที่มีให้เป็นข้อมูลพื้นฐานในการตอบคำถามนักเรียน "
    "ถ้าหาคำตอบไม่พบ ให้ตอบว่ายังไม่มีข้อมูลนั้น แต่พยายามหาข้อมูลใกล้เคียง"
)


@dataclass(frozen=True)
class Settings:
    docs_folder: Path = PROJECT_ROOT / "data"
    cache_folder: Path = PROJECT_ROOT / ".cache"
    embed_model: str = "text-embedding-3-large"
    chat_models: tuple[str, ...] = ("gpt-5", "gpt-5-mini", "gpt-5-nano")
    chunk_words: int = 300
    chunk_stride: int = 100
    top_k: int = 5

    @classmethod
    def from_env(cls) -> "Settings":
        models = os.getenv("CHAT_MODELS", "")
        return cls(
            docs_folder=Path(os.getenv("DOCS_FOLDER") or cls.docs_folder),
            cache_folder=Path(os.getenv("CACHE_FOLDER") or cls.cache_folder),
            embed_model=os.getenv("EMBED_MODEL") or cls.embed_model,
            chat_models=tuple(m.strip() for m in models.split(",") if m.strip())
            or cls.chat_models,
        )
