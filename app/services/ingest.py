"""
Rebuild HR and Tech Chroma collections from FAQ files.
Same Q/A chunking as AgentMesh; storage is Chroma instead of NumPy .npz.
Java analogue: a batch job that reindexes two search collections.
"""

import re
from pathlib import Path

from app.config import settings
from app.services.chroma_store import reset_collection
from app.services.embeddings import embed_texts


def load_faq_chunks(faq_path: str) -> list[dict]:
    path = Path(faq_path)
    raw = path.read_text(encoding="utf-8").strip()
    blocks = re.split(r"\n\s*\n", raw)
    chunks = []
    for i, block in enumerate(blocks):
        text = " ".join(block.split())
        if not text or text.startswith("#") or not text.upper().startswith("Q:"):
            continue
        chunks.append(
            {
                "text": text,
                "metadata": {"source": path.name, "chunk_id": i},
            }
        )
    if not chunks:
        raise ValueError(f"No FAQ chunks found in {path}")
    return chunks


def build_collection(faq_path: str, collection_name: str, team: str) -> dict:
    chunks = load_faq_chunks(faq_path)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    collection = reset_collection(collection_name)
    collection.add(
        ids=[f"{team}-{chunk['metadata']['chunk_id']}" for chunk in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "source": chunk["metadata"]["source"],
                "chunk_id": int(chunk["metadata"]["chunk_id"]),
                "team": team,
            }
            for chunk in chunks
        ],
    )
    return {
        "chunk_count": len(chunks),
        "collection": collection_name,
        "store": "chroma",
    }


def build_all_indexes() -> dict:
    """Rebuild both specialist Chroma collections."""
    hr = build_collection(settings.HR_FAQ_PATH, settings.HR_COLLECTION, "hr")
    tech = build_collection(settings.TECH_FAQ_PATH, settings.TECH_COLLECTION, "tech")
    return {"hr": hr, "tech": tech, "store": "chroma"}
