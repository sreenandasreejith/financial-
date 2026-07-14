"""
LLM Layer.

Calls a Llama / GPT-OSS model hosted on Groq Cloud to generate a grounded,
evidence-based answer from retrieved document chunks.

Get a free Groq API key at https://console.groq.com/keys
"""
from typing import Dict, List

from groq import Groq

from backend.config import GROQ_API_KEY, GROQ_MODEL

SYSTEM_PROMPT = """You are a financial document assistant. You answer questions about
credit card statements, invoices, receipts, and expense reports using ONLY the
provided context chunks extracted from the user's document.

Rules:
- Base your answer strictly on the given context. Do not invent amounts, dates, or merchants.
- If the context does not contain enough information to answer, say so clearly instead of guessing.
- When you state a fact (amount, date, merchant, fee), mention which chunk it came from,
  e.g. "(source: chunk 2)".
- Be concise and clear, as if explaining a charge to a non-expert user.
"""


def _build_context_block(chunks: List[Dict]) -> str:
    lines = []
    for i, c in enumerate(chunks):
        lines.append(f"[chunk {i} | source: {c.get('source')}]\n{c.get('text')}")
    return "\n\n".join(lines)


def generate_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Generate a grounded answer to `question` using `retrieved_chunks` as context.

    Args:
        question: The user's natural language question.
        retrieved_chunks: Output of VectorStore.query() - list of dicts with 'text', 'source', etc.

    Returns:
        The model's answer as a string.
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file. "
            "Get a free key at https://console.groq.com/keys"
        )

    if not retrieved_chunks:
        return "I couldn't find any relevant information in the uploaded document to answer that."

    context_block = _build_context_block(retrieved_chunks)
    user_prompt = f"""Context from the document:
{context_block}

Question: {question}

Answer the question using only the context above."""

    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=600,
    )
    return response.choices[0].message.content.strip()
