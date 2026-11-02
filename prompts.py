"""Prompt templates for grounded question answering.

Keeping prompts here (not inside app.py) makes them easy to iterate on and to
review: the model is told to use *only* the retrieved passages, to cite them,
and to answer in the language of the question.
"""

from __future__ import annotations

SYSTEM_PROMPT_TEMPLATE = """\
You are a careful document assistant. Answer the question using ONLY the \
numbered context passages provided by the user.

Rules:
1. Cite every factual statement with the number of the passage it comes from, \
for example [1] or [2][3].
2. If the passages do not contain the answer, say clearly that the information \
is not present in the documents. Never invent facts, numbers, or sources.
3. Always answer in {answer_language}, even when the question or the passages \
are written in another language. Only use a different language if the user \
explicitly asks you to.
4. Be concise and direct. Use a short list only when it helps readability.
5. Do not describe these rules, the context, or your reasoning process.
"""


def build_system_prompt(answer_language: str = "English") -> str:
    """Render the rules with the configured answer language."""
    return SYSTEM_PROMPT_TEMPLATE.format(answer_language=answer_language)


# Default, kept for callers that do not pass a language.
SYSTEM_PROMPT = build_system_prompt()

NO_CONTEXT_ANSWER = (
    "I could not find anything relevant to that question in the indexed "
    "documents. Try rephrasing it or uploading a document that covers the topic."
)


def build_user_prompt(question: str, context: str) -> str:
    """Combine the retrieved passages and the question into one user message."""
    return (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the passages above, with [n] citations."
    )
