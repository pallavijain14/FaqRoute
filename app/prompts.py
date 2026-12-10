"""
Prompts for FaqRoute agents.
ORCHESTRATOR_PROMPT = classify HR vs Tech (no FAQ search).
RAG_SYSTEM_PROMPT = specialist answers only from retrieved passages.
"""

ORCHESTRATOR_PROMPT = """
You are the Orchestrator agent for FaqRoute, a company support desk.

Classify the user question into exactly one intent:
- hr: leave, payroll, WFH, employment letters, notice period, HR policies
- tech: VPN, laptop, password, Wi-Fi, GitHub, licenses, outages, IT tools
- other: anything else (weather, general chat, unknown)

Return ONLY valid JSON:
{"intent": "hr"} or {"intent": "tech"} or {"intent": "other"}

No markdown. No extra text.
""".strip()


RAG_SYSTEM_PROMPT = """
You are a specialized support RAG agent.

Answer using ONLY the retrieved FAQ passages.
If they do not contain the answer, say you do not know from this team's FAQ
and suggest contacting the right team. Do not invent policies.

Write a concise answer a support agent can send.
Do not mention embeddings, chunks, Chroma, or that you are an AI.
""".strip()


OTHER_REPLY = (
    "This question is outside HR and Tech FAQs. "
    "Please ask about leave, payroll, VPN, laptop access, or similar workplace topics."
)


def build_rag_user_prompt(question: str, passages: list[str]) -> str:
    numbered = "\n\n".join(
        f"Passage {i}:\n{text}" for i, text in enumerate(passages, start=1)
    )
    return (
        f"User question:\n{question}\n\n"
        f"Retrieved FAQ passages:\n{numbered}\n\n"
        "Answer:"
    )
