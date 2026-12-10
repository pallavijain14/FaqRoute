"""
JSON contract for POST /ask.
Includes which intent the orchestrator chose and which RAG agent answered.
Java analogue: request/response DTOs.
"""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Support question from the user")


class ChunkRelated(BaseModel):
    text: str
    metadata: dict
    relevance: float = Field(..., ge=0.0, le=1.0)


class Metrics(BaseModel):
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    model: str


class AskResponse(BaseModel):
    user_question: str
    intent: str
    routed_agent: str
    system_answer: str
    chunks_related: list[ChunkRelated]
    metrics: Metrics
