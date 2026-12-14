"""
FaqRoute evaluation.

Two checks over evaluation/eval_set.json (30 labelled questions):

1. Retrieval (offline, no API key calls): for every HR/Tech question, search the
   correct Chroma collection and report hit@1, hit@3 and MRR against the
   expected FAQ chunk.
2. Classification (needs the Groq key in .env; use --with-llm): run the
   orchestrator's classify step and report accuracy for hr / tech / other.

Run from the project root with the venv active:

    python evaluation/run_eval.py              # retrieval only
    python evaluation/run_eval.py --with-llm   # retrieval + classification

Results are also written to evaluation/results.json.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services.retrieve import retrieve  # noqa: E402

EVAL_SET = ROOT / "evaluation" / "eval_set.json"
RESULTS = ROOT / "evaluation" / "results.json"
COLLECTIONS = {"hr": settings.HR_COLLECTION, "tech": settings.TECH_COLLECTION}
K = 3


def load_cases() -> list[dict]:
    return json.loads(EVAL_SET.read_text(encoding="utf-8"))


def find_rank(passages: list[dict], expected_chunk: str) -> int | None:
    """1-based rank of the expected FAQ chunk, or None if it was not retrieved."""
    prefix = f"Q: {expected_chunk}"
    for rank, passage in enumerate(passages, start=1):
        if passage["text"].startswith(prefix):
            return rank
    return None


def evaluate_retrieval(cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        if case["intent"] not in COLLECTIONS:
            continue
        passages = retrieve(case["question"], COLLECTIONS[case["intent"]], top_k=K)
        rank = find_rank(passages, case["expected_chunk"])
        rows.append({**case, "rank": rank})

    def summarize(subset: list[dict]) -> dict:
        n = len(subset)
        if n == 0:
            return {"questions": 0}
        return {
            "questions": n,
            "hit_at_1": round(sum(r["rank"] == 1 for r in subset) / n, 3),
            f"hit_at_{K}": round(sum(r["rank"] is not None for r in subset) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in subset if r["rank"]) / n, 3),
        }

    return {
        "overall": summarize(rows),
        "hr": summarize([r for r in rows if r["intent"] == "hr"]),
        "tech": summarize([r for r in rows if r["intent"] == "tech"]),
        "misses": [
            {"question": r["question"], "expected": r["expected_chunk"], "rank": r["rank"]}
            for r in rows
            if r["rank"] != 1
        ],
    }


async def evaluate_classification(cases: list[dict]) -> dict:
    from app.services.llm import classify_intent

    rows = []
    for case in cases:
        predicted, _usage = await classify_intent(case["question"])
        rows.append({**case, "predicted": predicted})
        await asyncio.sleep(0.5)  # stay under free-tier rate limits

    correct = sum(r["predicted"] == r["intent"] for r in rows)
    per_intent = {}
    for label in ("hr", "tech", "other"):
        subset = [r for r in rows if r["intent"] == label]
        per_intent[label] = {
            "questions": len(subset),
            "accuracy": round(
                sum(r["predicted"] == label for r in subset) / max(len(subset), 1), 3
            ),
        }
    confusion = Counter((r["intent"], r["predicted"]) for r in rows)
    return {
        "accuracy": round(correct / len(rows), 3),
        "per_intent": per_intent,
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        "errors": [
            {"question": r["question"], "expected": r["intent"], "predicted": r["predicted"]}
            for r in rows
            if r["predicted"] != r["intent"]
        ],
    }


def print_report(report: dict) -> None:
    print("\n=== Retrieval (correct collection, top-%d) ===" % K)
    for name in ("overall", "hr", "tech"):
        print(f"{name:8s} {report['retrieval'][name]}")
    for miss in report["retrieval"]["misses"]:
        print(f"  not rank 1: {miss['question']!r} expected {miss['expected']!r} rank={miss['rank']}")

    if "classification" in report:
        c = report["classification"]
        print("\n=== Classification (orchestrator) ===")
        print(f"accuracy {c['accuracy']}  per intent {c['per_intent']}")
        print(f"confusion {c['confusion']}")
        for err in c["errors"]:
            print(f"  wrong: {err['question']!r} expected {err['expected']} got {err['predicted']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FaqRoute retrieval and routing.")
    parser.add_argument("--with-llm", action="store_true", help="also run LLM classification")
    args = parser.parse_args()

    cases = load_cases()
    started = time.perf_counter()
    report = {
        "dataset_size": len(cases),
        "model": settings.OPENAI_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "top_k": K,
        "retrieval": evaluate_retrieval(cases),
    }
    if args.with_llm:
        report["classification"] = asyncio.run(evaluate_classification(cases))
    report["seconds"] = round(time.perf_counter() - started, 1)

    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nSaved {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
