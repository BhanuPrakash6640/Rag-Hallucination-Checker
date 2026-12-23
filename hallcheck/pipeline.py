"""Glue: retrieve -> generate -> check."""

import time

from .config import Settings
from .verifier import HallucinationChecker


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        checker: HallucinationChecker | None = None,
        retriever=None,
        generator=None,
    ):
        """All collaborators are injectable so the pipeline can be tested without models."""
        from .generator import Generator
        from .retriever import Retriever

        self.settings = settings or Settings()
        self.retriever = retriever if retriever is not None else Retriever(self.settings).load()
        self.generator = generator if generator is not None else Generator(self.settings)
        self.checker = checker or HallucinationChecker.from_settings(self.settings)

    def ask(self, question: str, checker: HallucinationChecker | None = None) -> dict:
        t0 = time.perf_counter()
        chunks = self.retriever.search(question)
        t1 = time.perf_counter()
        answer, info = self.generator.answer(question, chunks)
        t2 = time.perf_counter()
        active_checker = checker or self.checker
        check = active_checker.check(answer, chunks)

        top_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
        return {
            "question": question,
            "answer": answer,
            "chunks": chunks,
            "check": check,
            "engine": getattr(self.generator, "name", type(self.generator).__name__),
            "retrieval": {
                "top_score": round(top_score, 4),
                "low_confidence": bool(chunks) and top_score < self.settings.min_retrieval_score,
                "min_score": self.settings.min_retrieval_score,
            },
            "timing_ms": {
                "retrieval": (t1 - t0) * 1000,
                "generation": info.get("latency_ms", (t2 - t1) * 1000),
                "checking": check.latency_ms,
            },
        }
