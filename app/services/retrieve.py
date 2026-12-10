"""
Nearest-neighbor search over one Chroma collection (HR or Tech).
Java analogue: collection.search(queryVector, k) on a named index.

Chroma cosine distance is 1 - cosine similarity. We convert to 0..1 relevance.
"""

from app.config import settings
from app.services.chroma_store import get_collection
from app.services.embeddings import embed_query


def retrieve(question: str, collection_name: str, top_k: int | None = None) -> list[dict]:
    collection = get_collection(collection_name)
    if collection.count() == 0:
        from app.services.ingest import build_all_indexes

        build_all_indexes()
        collection = get_collection(collection_name)

    k = min(top_k or settings.TOP_K, max(collection.count(), 1))
    query_vec = embed_query(question)
    raw = collection.query(
        query_embeddings=[query_vec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]
    if not documents:
        return []

    results = []
    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        # cosine space: distance 0 = identical, 2 = opposite; clamp to 0..1 match
        relevance = max(0.0, min(1.0, 1.0 - float(distance)))
        results.append(
            {
                "text": str(text),
                "metadata": {
                    "source": str(meta.get("source", collection_name)),
                    "chunk_id": int(meta.get("chunk_id", 0)),
                    "team": str(meta.get("team", "")),
                    "store": "chroma",
                },
                "relevance": round(relevance, 4),
            }
        )
    return results
