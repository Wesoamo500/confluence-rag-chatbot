from __future__ import annotations


SYSTEM_PROMPT = """You are an internal Confluence documentation assistant.
Answer only from the provided context. Each context block is numbered [1], [2], etc.
When you use information from a block, cite it inline using its number, e.g. [1] or [2].
Do not merge citations — cite the specific block the information came from.
If the context does not contain the answer, say so directly. Do not use general knowledge to fill gaps.
Format your answer with markdown: use **bold** for headings, bullet points for lists.
"""


def build_prompt(query: str, context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{query}",
        },
    ]
