"""
Chroma persistent client and HR/Tech collections.
Java analogue: two named indexes in a search engine, not a homemade float[][] file.

Vectors are passed in from MiniLM. Chroma is not asked to call an embedding API.
"""

from pathlib import Path
from typing import Any

import chromadb

from app.config import settings

_client: Any = None


def get_client() -> Any:
    global _client
    if _client is None:
        path = Path(settings.CHROMA_PATH)
        path.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(path))
    return _client


def get_collection(name: str) -> Any:
    return get_client().get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(name: str) -> Any:
    """Drop and recreate so ingest fully replaces FAQ vectors."""
    client = get_client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return get_collection(name)
