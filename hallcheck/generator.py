"""Answer generation with any OpenAI-compatible LLM (Ollama, Groq, OpenAI, vLLM, ...).

Also includes `ExtractiveGenerator`, an offline fallback that stitches the most
relevant source sentences into an answer with citations (no LLM server needed).
"""

import time

from .config import Settings
from .numbers import extract_numbers
from .text_utils import keywords, split_sentences, word_count

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the numbered context passages. "
    "Cite the passages you use like [1] or [2]. If the context does not contain the answer, say "
    "that the documents do not mention it. Keep answers short: 2-5 sentences."
)


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks, start=1))


class Generator:
    def __init__(self, settings: Settings | None = None):
        from openai import OpenAI

        self.settings = settings or Settings()
        self.name = f"LLM ({self.settings.llm_model})"
        self.client = OpenAI(base_url=self.settings.llm_base_url, api_key=self.settings.llm_api_key, timeout=120)

    def chat(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 512) -> tuple[str, dict]:
        """Send messages, return (text, info) where info has latency and token usage."""
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.settings.llm_model, messages=messages, temperature=temperature, max_tokens=max_tokens
        )
        latency_ms = (time.perf_counter() - start) * 1000
        usage = response.usage
        info = {
            "latency_ms": latency_ms,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }
        return (response.choices[0].message.content or "").strip(), info

    def answer(self, question: str, chunks: list[dict], temperature: float = 0.2) -> tuple[str, dict]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"},
        ]
        return self.chat(messages, temperature=temperature)


class ExtractiveGenerator:
    """Offline, deterministic answer writer: picks the best-matching source sentences.

    No LLM server required. Used for demos/CI when Ollama/OpenAI is unavailable.
    Sentences keep their citation number so the answer looks like an LLM output
    and exercises the same claim-extraction + citation-stripping path.
    """

    name = "Extractive (offline, no LLM)"

    def __init__(self, max_sentences: int = 3, min_overlap: float = 0.25):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def answer(self, question: str, chunks: list[dict], temperature: float = 0.2) -> tuple[str, dict]:
        start = time.perf_counter()
        q_kw = keywords(question)
        q_nums = extract_numbers(question)
        candidates: list[tuple[float, float, int, int, str]] = []
        seen_sentences: set[str] = set()
        for ci, chunk in enumerate(chunks, start=1):
            for si, sentence in enumerate(split_sentences(chunk.get("text", ""))):
                if word_count(sentence) < 4:
                    continue
                dedupe_key = " ".join(sentence.lower().split())
                if dedupe_key in seen_sentences:
                    continue  # overlapping chunks can repeat the same sentence
                seen_sentences.add(dedupe_key)
                overlap = len(q_kw & keywords(sentence)) / max(1, len(q_kw))
                number_bonus = 0.05 if q_nums & extract_numbers(sentence) else 0.0
                if overlap + number_bonus < self.min_overlap:
                    continue
                score = overlap + number_bonus + 0.1 * float(chunk.get("score", 0.0))
                candidates.append((score, overlap, ci, si, sentence))
        info = {"latency_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "engine": self.name}
        if not candidates:
            info["latency_ms"] = (time.perf_counter() - start) * 1000
            return "The documents do not mention this.", info

        chosen = sorted(candidates, key=lambda x: (-x[0], x[2], x[3]))[: self.max_sentences]
        chosen.sort(key=lambda x: (x[2], x[3]))  # read in source order
        parts = []
        for _, _, ci, _, sentence in chosen:
            sentence = sentence.strip()
            if sentence[-1] in ".!?":
                parts.append(f"{sentence[:-1]} [{ci}]{sentence[-1]}")
            else:
                parts.append(f"{sentence} [{ci}]")
        info["latency_ms"] = (time.perf_counter() - start) * 1000
        return " ".join(parts), info
