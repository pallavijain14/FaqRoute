"""
Prompt templates + ChatOpenAI client for FaqRoute.
LangChain is the template library. ChatOpenAI is the HTTP client to Groq.
The routing function in orchestrator.py chooses which prompt+call runs.
Java analogue: shared Prompt + RestClient beans used by several services.
"""

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import settings
from app.prompts import ORCHESTRATOR_PROMPT, RAG_SYSTEM_PROMPT

# ChatOpenAI posts to Groq's OpenAI-compatible URL (not OpenAI itself).
llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    api_key=settings.OPENAI_API_KEY,
    base_url=settings.OPENAI_BASE_URL,
    temperature=0.2,
)

# SystemMessage is literal text. Do not use ("system", ORCHESTRATOR_PROMPT):
# ChatPromptTemplate would treat {"intent": "hr"} as a missing template variable.
classify_prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=ORCHESTRATOR_PROMPT),
        ("human", "{question}"),
    ]
)

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        (
            "human",
            "User question:\n{question}\n\nRetrieved FAQ passages:\n{passages}\n\nAnswer:",
        ),
    ]
)

# | pipes: fill prompt → ChatOpenAI (Groq) → text
classify_chain = classify_prompt | llm | StrOutputParser()
rag_chain = rag_prompt | llm | StrOutputParser()
