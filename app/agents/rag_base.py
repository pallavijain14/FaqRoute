"""
Shared RAG specialist: retrieve from one Chroma collection, then ask the LLM.
HR and Tech agents only pass different collection names.
Java analogue: an abstract service with two subclasses.
"""

from app.services.llm import answer_from_chunks
from app.services.retrieve import retrieve


class RagAgent:
    def __init__(self, name: str, collection_name: str):
        self.name = name
        self.collection_name = collection_name

    async def answer(self, question: str) -> tuple[str, list[dict], object]:
        chunks = retrieve(question, self.collection_name)
        passages = [chunk["text"] for chunk in chunks]
        text, usage = await answer_from_chunks(question, passages)
        return text, chunks, usage
