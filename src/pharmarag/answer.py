"""Answer questions from retrieved label chunks, with numbered citations.

RAG in one line: retrieve the most relevant chunks, put them in the prompt as
numbered sources, and tell the model to answer ONLY from them and cite [n].
We then map each [n] back to "Drug, Section" so every claim is traceable.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

DEFAULT_MODEL = "gemini-4-hydrogen"
NOT_FOUND = "NOT_IN_LABELS"
DISCLAIMER = "Not medical advice. Ask a doctor or pharmacist about your own medicines."

SYSTEM_PROMPT = f"""You answer questions about prescription drugs using ONLY the numbered
FDA label excerpts provided. Rules:
- Every sentence must end with at least one citation like [1] or [2][3].
- Use only facts stated in the excerpts. Do not use outside knowledge.
- If the excerpts do not answer the question, reply with exactly: {NOT_FOUND}
- Do not give personal dosing advice. Keep the answer under 120 words."""

CITATION_RE = re.compile(r"\[(\d+)\]")


def load_env(path: Path = Path(".env")) -> None:
    """Tiny .env reader (KEY=value lines), so we don't need python-dotenv."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("No API key. Add GEMINI_API_KEY=... to your .env file.")
    return key


def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{i}] {c['drug']} ({c['generic_name']}), {c['section']}:\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return f"Excerpts:\n\n{sources}\n\nQuestion: {question}\nAnswer:"


def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Return (valid citation numbers in order of first use, invalid numbers)."""
    valid, invalid = [], []
    for m in CITATION_RE.finditer(text):
        n = int(m.group(1))
        target = valid if 1 <= n <= n_sources else invalid
        if n not in target:
            target.append(n)
    return valid, invalid


def make_gemini(model: str | None = None) -> Callable[[str, str], str]:
    """Return a function (system, prompt) -> text. Imported lazily so tests need no SDK."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=get_api_key())
    model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL

    def generate(system: str, prompt: str) -> str:
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0),
        )
        return (resp.text or "").strip()

    return generate


def answer(question: str, chunks: list[dict], generate: Callable[[str, str], str]) -> dict:
    """Ask the LLM and return the answer, its cited sources, and warnings."""
    text = generate(SYSTEM_PROMPT, build_prompt(question, chunks))
    if NOT_FOUND in text:
        return {"answer": "The retrieved FDA label excerpts do not answer this question.",
                "found": False, "sources": [], "warnings": []}
    valid, invalid = parse_citations(text, len(chunks))
    warnings = []
    if not valid:
        warnings.append("Answer has no citations; treat it as unverified.")
    if invalid:
        warnings.append(f"Answer cites sources that do not exist: {invalid}")
    sources = [{"n": n, "drug": chunks[n - 1]["drug"], "section": chunks[n - 1]["section"],
                "chunk_id": chunks[n - 1].get("chunk_id", "")} for n in valid]
    return {"answer": text, "found": True, "sources": sources, "warnings": warnings}


def ask_question(question: str, searcher, generate: Callable[[str, str], str],
                 mode: str = "rerank", k: int = 5) -> tuple[dict, list[dict]]:
    """Full pipeline: retrieve top-k chunks, then answer from them. Used by the CLI and the app."""
    top = [searcher.chunks[i] for i, _ in searcher.search(question, mode, k)]
    return answer(question, top, generate), top


def format_answer(result: dict) -> str:
    lines = [result["answer"], ""]
    if result["sources"]:
        lines.append("Sources:")
        lines += [f"  [{s['n']}] {s['drug']}, {s['section']}" for s in result["sources"]]
        lines.append("")
    lines += [f"Warning: {w}" for w in result["warnings"]]
    lines.append(DISCLAIMER)
    return "\n".join(lines)
