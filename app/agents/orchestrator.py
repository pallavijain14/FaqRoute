"""
FaqRoute orchestrator.

Graph (LangGraph runs this state machine; it does not pick HR vs Tech itself):
  START → classify → routing function
                → hr_rag  → END
                → tech_rag → END
                → other   → END

classify_node labels intent via ChatOpenAI → Groq.
route_after_classify is the routing function (if/else on intent).
Java analogue: a workflow engine plus a switch in the gateway.
"""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.hr_rag import hr_rag_agent
from app.agents.tech_rag import tech_rag_agent
from app.prompts import OTHER_REPLY
from app.services.llm import classify_intent
from app.services.metrics import merge_usage


class MeshState(TypedDict, total=False):
    question: str
    intent: str
    routed_agent: str
    system_answer: str
    chunks_related: list
    usage: Any


async def classify_node(state: MeshState) -> dict:
    """Node 1: ChatOpenAI classifies hr | tech | other."""
    intent, classify_usage = await classify_intent(state["question"])
    return {"intent": intent, "usage": classify_usage}


def route_after_classify(state: MeshState) -> str:
    """Routing function: which specialist node runs next."""
    if state.get("intent") == "hr":
        return "hr_rag"
    if state.get("intent") == "tech":
        return "tech_rag"
    return "other"


async def hr_rag_node(state: MeshState) -> dict:
    answer, chunks, rag_usage = await hr_rag_agent.answer(state["question"])
    return {
        "routed_agent": hr_rag_agent.name,
        "system_answer": answer,
        "chunks_related": chunks,
        "usage": merge_usage(state.get("usage"), rag_usage),
    }


async def tech_rag_node(state: MeshState) -> dict:
    answer, chunks, rag_usage = await tech_rag_agent.answer(state["question"])
    return {
        "routed_agent": tech_rag_agent.name,
        "system_answer": answer,
        "chunks_related": chunks,
        "usage": merge_usage(state.get("usage"), rag_usage),
    }


async def other_node(state: MeshState) -> dict:
    return {
        "routed_agent": "orchestrator",
        "system_answer": OTHER_REPLY,
        "chunks_related": [],
    }


def build_graph():
    graph = StateGraph(MeshState)
    graph.add_node("classify", classify_node)
    graph.add_node("hr_rag", hr_rag_node)
    graph.add_node("tech_rag", tech_rag_node)
    graph.add_node("other", other_node)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "hr_rag": "hr_rag",
            "tech_rag": "tech_rag",
            "other": "other",
        },
    )
    graph.add_edge("hr_rag", END)
    graph.add_edge("tech_rag", END)
    graph.add_edge("other", END)
    return graph.compile()


mesh_graph = build_graph()


async def handle_question(question: str) -> dict:
    """Same return shape as AgentMesh so main.py stays thin."""
    result = await mesh_graph.ainvoke({"question": question})
    return {
        "intent": result["intent"],
        "routed_agent": result["routed_agent"],
        "system_answer": result["system_answer"],
        "chunks_related": result.get("chunks_related") or [],
        "usage": result.get("usage"),
    }
