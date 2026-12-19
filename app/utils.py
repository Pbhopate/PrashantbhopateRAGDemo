"""Shared helpers: project paths, config loading, embeddings factory, markdown tables."""
import re
from pathlib import Path
from typing import List

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path=None) -> dict:
    path = Path(config_path) if config_path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p) -> Path:
    """Resolve a config path relative to the project root (not the current folder)."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()


def vectorstore_path(config: dict, model_name: str, strategy: str) -> Path:
    """Each (embedding model, chunking strategy) pair gets its own index folder,
    so experiments never overwrite each other."""
    base = resolve_path(config["vectordb"]["persist_directory"])
    return base / f"{slugify(model_name)}__{strategy}"


def get_embeddings(model_name: str, normalize: bool = True):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:  # older installs
        from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": normalize},
    )


def md_table(headers: List[str], rows: List[List]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)
