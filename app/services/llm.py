"""
Classify and RAG answer helpers.
ChatOpenAI (base_url = Groq) is what sends the HTTP call.
Function names stay the same so orchestrator nodes do not change.
Java analogue: services still call classify() / answer(); the client is ChatOpenAI.
"""

import json
from types import SimpleNamespace

from app.services.langchain_chains import classify_prompt, llm, rag_prompt


def _usage_from_message(message) -> object:
    """Map ChatOpenAI usage_metadata to prompt_tokens / completion_tokens."""
    meta = getattr(message, "usage_metadata", None) or {}
    prompt = meta.get("input_tokens", 0) or 0
    completion = meta.get("output_tokens", 0) or 0
    total = meta.get("total_tokens", None)
    if total is None:
        total = prompt + completion
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )


def _parse_intent(raw: str) -> str:
    text = (raw or "{}").strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        intent = str(json.loads(text).get("intent", "other")).lower().strip()
    except json.JSONDecodeError:
        intent = "other"
    if intent not in {"hr", "tech", "other"}:
        intent = "other"
    return intent


async def classify_intent(question: str) -> tuple[str, object]:
    """Orchestrator: classify prompt → ChatOpenAI → Groq. Returns (intent, usage)."""
    message = await (classify_prompt | llm).ainvoke({"question": question})
    intent = _parse_intent(getattr(message, "content", "") or "")
    return intent, _usage_from_message(message)


async def answer_from_chunks(question: str, passages: list[str]) -> tuple[str, object]:
    """Specialist RAG: RAG prompt → ChatOpenAI → Groq. Returns (answer, usage)."""
    numbered = "\n\n".join(
        f"Passage {i}:\n{text}" for i, text in enumerate(passages, start=1)
    )
    message = await (rag_prompt | llm).ainvoke(
        {"question": question, "passages": numbered}
    )
    text = (getattr(message, "content", "") or "").strip()
    return text, _usage_from_message(message)
