"""Answer generation with any OpenAI-compatible LLM (Ollama, Groq, OpenAI, vLLM, ...).

Also includes `ExtractiveGenerator`, an offline fallback that stitches the most
relevant source sentences into an answer with citations (no LLM server needed).
"""

import re
import threading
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

    def chat(self, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1500) -> tuple[str, dict]:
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
        text, info = self.chat(messages, temperature=temperature)
        if not text:
            raise RuntimeError("The AI model returned an empty answer.")
        # Some models write bold text and citations like 【1†source】. Tidy both so claims read cleanly.
        text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text).replace("**", "")
        return text, info


class LocalGenerator:
    """Writes answers with a small open model running in this process.

    No API, key or separate server. The weights are downloaded once, then read from disk.
    """

    PROMPT = (
        "Answer the question using only the text you are given. Write 1 to 3 short, complete sentences. "
        "If the text does not contain the answer, say that the documents do not mention it."
    )

    def __init__(self, model_name: str, device: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.device = torch, device
        self.name = model_name.split("/")[-1]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # bfloat16 halves the memory, which matters on small GPUs and free servers.
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device=device, dtype=torch.bfloat16).eval()
        self._lock = threading.Lock()  # one answer at a time when visitors share the model

    def answer(self, question: str, chunks: list[dict], temperature: float = 0.0) -> tuple[str, dict]:
        start = time.perf_counter()
        context = "\n\n".join(c["text"] for c in chunks)
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.PROMPT},
                {"role": "user", "content": f"Text:\n{context}\n\nQuestion: {question}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        used = inputs["input_ids"].shape[1]
        with self._lock, self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        text = self.tokenizer.decode(output[0][used:], skip_special_tokens=True).replace("**", "").strip()
        if not text:
            raise RuntimeError("The AI model returned an empty answer.")
        info = {
            "latency_ms": (time.perf_counter() - start) * 1000,
            "prompt_tokens": used,
            "completion_tokens": output.shape[1] - used,
        }
        return text, info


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
