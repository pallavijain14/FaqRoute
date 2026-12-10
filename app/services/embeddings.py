"""
Local MiniLM encoder shared by ingest and retrieve.
Java analogue: a singleton EmbeddingClient bean.
This is not the chat LLM. Chat is Groq Qwen via ChatOpenAI.
"""

from sentence_transformers import SentenceTransformer

from app.config import settings

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    return embed_texts([question])[0]
