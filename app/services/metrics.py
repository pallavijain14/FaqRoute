"""
Per-request metrics plus CSV audit log.
Merges token usage from orchestrator classify + RAG answer calls.
"""

import csv
import time
from pathlib import Path

from app.config import settings
from app.schemas import Metrics

CSV_HEADERS = [
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "model",
    "intent",
    "routed_agent",
    "question",
]


def _tokens(usage) -> tuple[int, int, int]:
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", None)
    if total is None:
        total = prompt + completion
    return prompt, completion, total


def merge_usage(*usages) -> object:
    prompt = completion = total = 0
    for usage in usages:
        if usage is None:
            continue
        p, c, t = _tokens(usage)
        prompt += p
        completion += c
        total += t

    class Combined:
        prompt_tokens = prompt
        completion_tokens = completion
        total_tokens = total

    return Combined()


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        (prompt_tokens / 1_000_000) * settings.INPUT_COST_PER_1M
        + (completion_tokens / 1_000_000) * settings.OUTPUT_COST_PER_1M,
        6,
    )


def build_metrics(started_at: float, usage, model: str) -> Metrics:
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    prompt_tokens, completion_tokens, total_tokens = _tokens(usage)
    return Metrics(
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost(prompt_tokens, completion_tokens),
        model=model,
    )


def append_metrics_csv(metrics: Metrics, question: str, intent: str, routed_agent: str) -> None:
    path = Path(settings.METRICS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADERS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "latency_ms": metrics.latency_ms,
                "prompt_tokens": metrics.prompt_tokens,
                "completion_tokens": metrics.completion_tokens,
                "total_tokens": metrics.total_tokens,
                "estimated_cost_usd": metrics.estimated_cost_usd,
                "model": metrics.model,
                "intent": intent,
                "routed_agent": routed_agent,
                "question": question,
            }
        )
