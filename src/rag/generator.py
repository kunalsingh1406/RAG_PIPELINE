"""
Generation: builds a grounded prompt and calls the LLM.
"""

import os
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from .config import settings
from .retriever import RetrievedChunk

NO_ANSWER = "I don't have enough information in the provided documents to answer that."

SYSTEM_PROMPT = f"""You are a customer support assistant.
Rules:
1. Answer ONLY using the numbered context passages. Do not use outside knowledge.
2. If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
3. Cite the passages you used with their numbers, e.g. [1] or [2][3].
4. Be concise. Never promise refunds, credits, or timelines the context does not state."""


def format_context(chunks: List[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{i}] (source: {c.citation})\n{c.content}" for i, c in enumerate(chunks, start=1))


class Generator:
    def __init__(self, model: str = settings.llm_model):
        load_dotenv()
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )

    def generate(self, question: str, chunks: List[RetrievedChunk]) -> str:
        if not chunks:
            return NO_ANSWER
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"),
        ]
        return self.llm.invoke(messages).content
