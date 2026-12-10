"""
Tech RAG agent — searches only the tech_faqs Chroma collection.
Triggered when the routing function sees intent 'tech'.
"""

from app.agents.rag_base import RagAgent
from app.config import settings

tech_rag_agent = RagAgent(
    name="tech_rag",
    collection_name=settings.TECH_COLLECTION,
)
