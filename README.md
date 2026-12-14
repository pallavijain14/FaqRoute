# FaqRoute

# faqroute.ai — Multi-agent HR / Tech desk with Chroma

Same support-desk flow as AgentMesh. The difference is the **vector store**: FAQ embeddings live in **Chroma collections** (`hr_faqs`, `tech_faqs`), not NumPy `.npz` files.

An **orchestrator** classifies the question as **HR**, **Tech**, or **other**. A **routing function** then dispatches to the HR retriever, the Tech retriever, or a fixed rejection (no search). **ChatOpenAI** sends classify and answer requests to **Groq** (`qwen/qwen3.8-27b`). Retrieval uses local **`sentence-transformers/all-MiniLM-L6-v2`**.

FaqRoute is **not a general chatbot**. HR questions search `data/hr_faqs.txt` via the `hr_faqs` collection. Tech questions search `data/tech_faqs.txt` via `tech_faqs`. Out-of-scope questions are not sent to Chroma.

LangGraph and LangChain are **libraries**: LangGraph runs the state machine; LangChain holds prompt templates. They do not classify, route, or call Groq by themselves.

## Features

- `GET /` — dark-blue UI (orchestrator → route → specialist RAG)
- `GET /health` — liveness check
- `POST /ingest` — rebuild HR and Tech Chroma collections
- `POST /ask` — classify, route, then answer:
  - `user_question`
  - `intent` (`hr` | `tech` | `other`)
  - `routed_agent` (`hr_rag` | `tech_rag` | `orchestrator`)
  - `system_answer`
  - `chunks_related` (empty when intent is `other`)
  - `metrics` (latency, tokens, estimated USD cost, model)
- Chat model: Groq **Qwen 3.8 27B** via ChatOpenAI
- Embeddings: **all-MiniLM-L6-v2** (local)
- Store: Chroma persist dir `data/chroma/`
- Each `/ask` appends a row to `metrics/metrics.csv`

## AgentMesh vs FaqRoute

| | AgentMesh | FaqRoute |
| --- | --- | --- |
| Routing | Orchestrator + `route_after_classify` | Same |
| LLM | ChatOpenAI → Groq Qwen 3.8 27B | Same |
| Embeddings | MiniLM-L6-v2 | Same |
| Vector store | NumPy `.npz` + cosine in Python | **Chroma** collections |

## Learning notes

If you are coming from Java/Spring, read [LEARNING.md](LEARNING.md).

## Requirements

- Python 3.10+
- Windows (PowerShell examples)
- Groq API key for the chat LLM (free tier)
- No extra key for embeddings or Chroma (both local)

## Setup

1. Open the project root: `FaqRoute`

2. Create and activate a venv:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Copy env settings and add your key:

```powershell
Copy-Item .env.example .env
```

## Steps to get a Groq API key

1. Create a free account at https://console.groq.com
2. Open https://console.groq.com/keys and create a key
3. Put it in `.env` as `OPENAI_API_KEY=gsk_...`

Env names stay `OPENAI_*` because ChatOpenAI talks to Groq’s OpenAI-compatible API.

## Run

From `FaqRoute`, with the venv active:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8003
```

- UI: http://127.0.0.1:8003/
- API docs: http://127.0.0.1:8003/docs
- Health: http://127.0.0.1:8003/health

On PowerShell use `curl.exe` (plain `curl` is `Invoke-WebRequest`).

## Endpoints and examples

### Build Chroma collections

```powershell
curl.exe -X POST http://127.0.0.1:8003/ingest
```

Example:

```json
{
  "hr": { "chunk_count": 7, "collection": "hr_faqs", "store": "chroma" },
  "tech": { "chunk_count": 7, "collection": "tech_faqs", "store": "chroma" },
  "store": "chroma"
}
```

### Ask (Tech)

```powershell
curl.exe -X POST http://127.0.0.1:8003/ask -H "Content-Type: application/json" -d "{\"question\": \"How do I connect to the company VPN?\"}"
```

Expect `intent: tech` and `routed_agent: tech_rag`. Chunks come from the `tech_faqs` collection.

### Ask (HR)

```powershell
curl.exe -X POST http://127.0.0.1:8003/ask -H "Content-Type: application/json" -d "{\"question\": \"How many leave days do I get per year?\"}"
```

Expect `intent: hr` and `routed_agent: hr_rag`.

### Ask (other)

```powershell
curl.exe -X POST http://127.0.0.1:8003/ask -H "Content-Type: application/json" -d "{\"question\": \"What is the weather in India?\"}"
```

Expect `intent: other`, `routed_agent: orchestrator`, and empty `chunks_related` (Chroma is not queried).

## Environment variables

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Groq API key (`gsk_...`) |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` |
| `OPENAI_MODEL` | Chat model: `qwen/qwen3.8-27b` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `TOP_K` | FAQ chunks sent to the specialist |
| `CHROMA_PATH` | Persist directory (`data/chroma`) |
| `HR_COLLECTION` / `TECH_COLLECTION` | Collection names |
| `INPUT_COST_PER_1M` / `OUTPUT_COST_PER_1M` | USD rates for cost estimate |

Do not commit `.env`. `.env.example` is the shareable template.

## Evaluation

`evaluation/eval_set.json` has 30 labelled questions (12 HR, 12 Tech, 6 out of scope), written as paraphrases of the FAQ entries rather than copies.

```powershell
python evaluation/run_eval.py              # retrieval only (local, no LLM calls)
python evaluation/run_eval.py --with-llm   # also checks the orchestrator's hr/tech/other classification
```

- **Retrieval:** hit@1, hit@3 and MRR for the expected FAQ chunk in the correct Chroma collection.
- **Classification:** accuracy per intent plus a confusion summary and the list of wrong labels.
- Output is saved to `evaluation/results.json`.

Note: the question set is small and self-written, so treat the numbers as a regression check, not a benchmark.

## Known limitations

- Only two specialists (HR and Tech). Other topics are declined.
- Classification is an LLM call; a mis-label can send the question to the wrong collection.
- First ingest downloads MiniLM and needs internet.
- No caller authentication on the API.

## Troubleshooting

- Activate `.venv` before running uvicorn.
- Changing `.env` does not always reload; restart uvicorn.
- PowerShell: use `curl.exe`, not `curl`.
- After editing FAQ files, call `POST /ingest` again (rebuilds Chroma collections).
- `ERR_CONNECTION_REFUSED` on 8003 means uvicorn is not running.
