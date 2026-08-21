from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(override=True)


@dataclass(frozen=True)
class RagConfig:
    source_dir: Path
    index_dir: Path
    manifest_dir: Path
    top_k: int = 5
    min_score: float = 0.05
    max_pdf_pages: int = 8
    deepseek_model: str = "deepseek-v4-flash"

    @classmethod
    def from_env(cls) -> "RagConfig":
        demo_root = Path(__file__).resolve().parents[2]
        langgraph_demo_root = Path(__file__).resolve().parents[3]
        storage_root = Path(__file__).resolve().parent / "storage"
        return cls(
            source_dir=Path(os.getenv("RAG_SOURCE_DIR", langgraph_demo_root / "resource")),
            index_dir=Path(os.getenv("RAG_INDEX_DIR", storage_root / "indexes")),
            manifest_dir=Path(os.getenv("RAG_MANIFEST_DIR", storage_root / "manifests")),
            top_k=int(os.getenv("RAG_TOP_K", "5")),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.05")),
            max_pdf_pages=int(os.getenv("RAG_MAX_PDF_PAGES", "8")),
            deepseek_model=os.getenv("DEEPSEEK_LLM_MODEL", "deepseek-v4-flash"),
        )


def deepseek_api_key() -> str:
    return os.getenv("DEEPSEEK_API_KEY", "")
