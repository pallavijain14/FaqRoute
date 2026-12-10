"""
HR RAG agent — searches only the hr_faqs Chroma collection.
Triggered when the routing function sees intent 'hr'.
"""

from app.agents.rag_base import RagAgent
from app.config import settings

hr_rag_agent = RagAgent(
    name="hr_rag",
    collection_name=settings.HR_COLLECTION,
)
