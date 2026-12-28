"""Step 3e: Answer questions from the book with citations (full RAG: retrieve + generate).

Run:  uv run python -m rag_philosophy.answer "What is Kant's categorical imperative?"
"""
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import ollama

from rag_philosophy.search import cite, search
from rag_philosophy.store import LLM_MODEL

TOP_K = int(os.environ.get("RAG_TOP_K", "6"))  # chunks given to the LLM
MAX_DISTANCE = 0.45  # if even the best chunk is farther than this, the book doesn't cover it
NOT_COVERED = "The book does not appear to cover this question."

SYSTEM_PROMPT = f"""You answer questions about Bertrand Russell's "A History of Western Philosophy"
using ONLY the numbered source passages provided.

Rules:
- Use only information stated in the sources. Do not add facts from your own knowledge.
- After every claim, cite the source number(s) in square brackets, e.g. [1] or [2][4].
- If the sources do not contain the answer, reply exactly: "{NOT_COVERED}"
- Distinguish Russell's own opinions from the views of the philosophers he describes.
- Be concise: at most two short paragraphs. Quote short phrases only, never long passages."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[dict] = field(default_factory=list)  # chunks shown to the LLM, in [n] order
    cited: list[int] = field(default_factory=list)  # source numbers the answer actually cites
    refused_by_retrieval: bool = False  # True when the distance guardrail blocked the LLM


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = [f"[{n}] ({cite(h['meta'])})\n{h['text']}" for n, h in enumerate(hits, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, k: int = TOP_K,
           llm: Callable[[str, str], str] | None = None) -> Answer:
    """Retrieve chunks and generate a grounded answer.

    llm(system_prompt, user_prompt) -> text can replace the default local Ollama model
    (the web UI uses this to answer with a selected cloud model).
    """
    hits = search(question, k=k)
    if not hits or hits[0]["distance"] > MAX_DISTANCE:
        return Answer(question, NOT_COVERED, hits, refused_by_retrieval=True)

    user_prompt = build_prompt(question, hits)
    if llm is None:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0, "num_ctx": 8192},
            think=False,
        )
        text = response["message"]["content"].strip()
    else:
        text = llm(SYSTEM_PROMPT, user_prompt).strip()
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    return Answer(question, text, hits, cited)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is Kant's categorical imperative?"
    start = time.time()
    result = answer(question)

    print(f"Q: {question}\n")
    print(result.text, "\n")
    if result.refused_by_retrieval:
        print(f"(guardrail: best match distance {result.sources[0]['distance']:.3f} > {MAX_DISTANCE})")
    else:
        print("Sources:")
        for n, h in enumerate(result.sources, 1):
            mark = "*" if n in result.cited else " "
            print(f" {mark}[{n}] {cite(h['meta'])}   (distance {h['distance']:.3f})")
        print("  * = cited in the answer")
    print(f"\n{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
