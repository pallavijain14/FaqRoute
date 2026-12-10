# FaqRoute learning notes (Java → Python)

Personal study notes. Safe to commit: no API keys.

FaqRoute (`faqroute.ai`) is AgentMesh with a **Chroma vector store** instead of NumPy `.npz`.

---

## Who does what (say this in interviews)

| Step | What actually does it | Library (not the actor) |
| --- | --- | --- |
| Classify HR / Tech / other | `classify_node` → classify prompt → **ChatOpenAI** HTTP client | LangChain holds the prompt template |
| Pick HR vs Tech vs reject | **`route_after_classify`** (if/else on `intent`) | LangGraph runs the state machine |
| Search FAQ | MiniLM embed question + **Chroma `collection.query`** | chromadb |
| Write the answer | RAG prompt → **ChatOpenAI** → Groq | LangChain template |
| Chat model | Groq **Qwen 3.8 27B** | — |
| Embedding model | **all-MiniLM-L6-v2** (local) | sentence-transformers |

Do **not** say “LangGraph routes it” or “LangChain calls Groq.”

---

## AgentMesh vs FaqRoute

| | AgentMesh | FaqRoute |
| --- | --- | --- |
| Pattern | Orchestrator + 2 RAG agents | Same |
| Knowledge | Two FAQ files | Same files |
| Vector store | `hr_index.npz` / `tech_index.npz` | Chroma collections `hr_faqs` / `tech_faqs` |
| Similarity | Python `embeddings @ query` | Chroma cosine (`hnsw:space=cosine`) |

Java analogue: you replaced a serialized `float[][]` file with a small search engine (two named indexes).

---

## Flow

```text
Question
    → Orchestrator          ChatOpenAI → Groq → { "intent": "tech" }
    → Routing function      if tech → tech_rag
    → Tech RAG              MiniLM + Chroma tech_faqs → passages
    → Answer                ChatOpenAI → Groq, grounded in those passages
```

Weather / `other`: routing function goes to `other_node`. **Chroma is not queried.**

---

## File map

| File | Role | Java analogue |
| --- | --- | --- |
| `app/main.py` | HTTP controller | `@RestController` |
| `app/agents/orchestrator.py` | Classify node + routing function | Workflow + switch |
| `app/agents/rag_base.py` | Retrieve + LLM | Abstract service |
| `app/services/chroma_store.py` | PersistentClient, collections | Search engine client |
| `app/services/ingest.py` | Chunk FAQs, MiniLM, `collection.add` | Reindex job |
| `app/services/retrieve.py` | `collection.query` | `findNearest(q, k)` |
| `app/services/langchain_chains.py` | Prompts + ChatOpenAI(Groq) | Prompt + RestClient |
| `data/chroma/` | On-disk Chroma data | Index directory (git-ignored) |

---

## Chunking (unchanged)

One blank-line `Q:` / `A:` block = one chunk. Ingest writes those cards into Chroma. The user question does **not** rebuild the collection; it only queries it. After you edit a FAQ file, click **Rebuild indexes**.

---

## Suggested questions

- HR: `How many leave days do I get per year?` → `hr_rag` → `hr_faqs` collection
- Tech: `How do I connect to the company VPN?` → `tech_rag` → `tech_faqs` collection
- Other: `What is the weather in India?` → `orchestrator`, no chunks
