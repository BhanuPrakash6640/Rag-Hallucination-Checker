"""Tests for the pipeline, offline generator, document manager and evaluation helpers."""

import math

from evaluate import run_numbers, summarize
from hallcheck.claims import extract_claims
from hallcheck.config import Settings
from hallcheck.generator import ExtractiveGenerator
from hallcheck.loader import list_documents, save_document
from hallcheck.metrics import auroc, bootstrap_ci
from hallcheck.pipeline import RAGPipeline
from hallcheck.verifier import SUPPORTED, UNSUPPORTED, HallucinationChecker


class EntailAll:
    """Tiny scorer stub: every claim is entailed by every window."""

    def predict(self, pairs):
        return [{"entailment": 0.99, "contradiction": 0.005, "neutral": 0.005} for _ in pairs]


class DummyRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=None):
        return self.chunks


class DummyGenerator:
    name = "dummy"

    def answer(self, question, chunks, temperature=0.2):
        return "Employees receive 10 days of sick leave per year.", {
            "latency_ms": 12.0, "prompt_tokens": 3, "completion_tokens": 4,
        }


# ---------------- checker risk floor
def test_missing_number_claim_gets_max_risk_so_tuned_thresholds_keep_it():
    checker = HallucinationChecker(EntailAll())
    result = checker.check("Employees receive 12 days of sick leave per year.", ["Employees receive 10 days of sick leave per year."])
    claim = result.claims[0]
    assert claim.verdict == UNSUPPORTED and claim.missing_numbers == ["12"]
    assert claim.risk == 1.0
    assert result.risk_score >= 0.9945  # even the strictest tuned threshold still flags it


def test_supported_claim_keeps_low_risk():
    checker = HallucinationChecker(EntailAll())
    result = checker.check("Employees receive 10 days of sick leave per year.", ["Employees receive 10 days of sick leave per year."])
    assert result.claims[0].verdict == SUPPORTED
    assert math.isclose(result.claims[0].risk, 0.01, abs_tol=1e-4)


# ---------------- offline extractive generator
CHUNKS = [
    {"source": "leave.md", "text": "Full-time employees receive 18 days of paid leave per calendar year. Employees receive 10 days of sick leave per year.", "score": 0.55},
    {"source": "remote.md", "text": "Employees work from the office 3 days a week.", "score": 0.31},
]


def test_extractive_generator_picks_relevant_sentence_with_citation():
    gen = ExtractiveGenerator(max_sentences=2)
    answer, info = gen.answer("How many paid leave days do I get?", CHUNKS)
    assert "18 days of paid leave" in answer and "[1]" in answer
    assert info["prompt_tokens"] == 0 and info["completion_tokens"] == 0 and info["latency_ms"] >= 0


def test_extractive_answer_passes_the_checker_after_citation_stripping():
    gen = ExtractiveGenerator()
    answer, _ = gen.answer("How many paid leave days do I get?", CHUNKS)
    result = HallucinationChecker(EntailAll()).check(answer, CHUNKS)
    assert result.claims and all(c.verdict == SUPPORTED for c in result.claims)
    assert not result.hallucinated


def test_extractive_generator_deduplicates_sentences_from_overlapping_chunks():
    duplicated = [
        {"source": "a.md", "text": "Employees receive 10 days of sick leave per year.", "score": 0.6},
        {"source": "b.md", "text": "Employees receive 10 days of sick leave per year.", "score": 0.5},
    ]
    answer, _ = ExtractiveGenerator().answer("How many days of sick leave do employees receive?", duplicated)
    assert answer.count("sick leave") == 1


def test_extractive_generator_abstains_when_nothing_matches():
    answer, _ = ExtractiveGenerator().answer("What is the weather on Mars?", CHUNKS)
    assert "do not mention" in answer
    assert extract_claims(answer)[0].skipped


# ---------------- pipeline wiring
def test_pipeline_ask_with_injected_parts_and_low_retrieval_flag():
    settings = Settings()
    settings.min_retrieval_score = 0.25
    pipeline = RAGPipeline(
        settings=settings,
        checker=HallucinationChecker(EntailAll()),
        retriever=DummyRetriever(CHUNKS),
        generator=DummyGenerator(),
    )
    out = pipeline.ask("How many sick leave days?")
    assert out["engine"] == "dummy"
    assert out["answer"].startswith("Employees receive 10 days")
    assert set(out["timing_ms"]) == {"retrieval", "generation", "checking"}
    assert out["check"].claims[0].verdict == SUPPORTED
    assert out["retrieval"]["top_score"] == 0.55
    assert out["retrieval"]["low_confidence"] is False

    low = RAGPipeline(
        settings=settings,
        checker=HallucinationChecker(EntailAll()),
        retriever=DummyRetriever([{**CHUNKS[0], "score": 0.1}]),
        generator=DummyGenerator(),
    ).ask("How many sick leave days?")
    assert low["retrieval"]["low_confidence"] is True


def test_pipeline_accepts_checker_override_per_call():
    settings = Settings()
    pipeline = RAGPipeline(
        settings=settings,
        checker=HallucinationChecker(EntailAll(), entail_threshold=0.5),
        retriever=DummyRetriever(CHUNKS),
        generator=DummyGenerator(),
    )
    strict = HallucinationChecker(EntailAll(), entail_threshold=0.999)
    out = pipeline.ask("How many sick leave days?", checker=strict)
    assert out["check"].claims[0].verdict == UNSUPPORTED


# ---------------- documents manager
def test_save_and_list_documents(tmp_path):
    docs_dir = tmp_path / "docs"
    saved = save_document(str(docs_dir), "../notes.md", b"Employees get 10 days of sick leave.")
    assert saved.parent == docs_dir and saved.name == "notes.md"
    save_document(str(docs_dir), "policy.txt", b"Remote work policy.")
    assert [d["source"] for d in list_documents(str(docs_dir))] == ["notes.md", "policy.txt"]


def test_save_document_rejects_bad_type_or_empty(tmp_path):
    for name, data in [("evil.exe", b"x"), ("empty.md", b""), ("", b"x")]:
        try:
            save_document(str(tmp_path), name, data)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {name!r}")
    assert list_documents(str(tmp_path)) == []


# ---------------- evaluation helpers
def test_auroc_handles_ties_with_half_credit():
    assert auroc([True, False], [0.5, 0.5]) == 0.5
    assert auroc([True, True, False, False], [0.9, 0.4, 0.4, 0.1]) == 0.875
    assert math.isnan(auroc([True, True], [0.2, 0.3]))


def test_bootstrap_ci_is_deterministic_and_bounded():
    y = [True, True, False, False, True, False, False, False, True, True]
    p = [True, False, True, False, True, False, False, False, True, False]
    s = [0.9, 0.6, 0.4, 0.1, 0.8, 0.2, 0.3, 0.05, 0.7, 0.55]
    a = bootstrap_ci(y, p, s, n_boot=200, seed=7)
    b = bootstrap_ci(y, p, s, n_boot=200, seed=7)
    assert a == b
    for key in ("f1_ci95", "auroc_ci95"):
        lo, hi = a[key]
        assert 0.0 <= lo <= hi <= 1.0
    assert bootstrap_ci([], [])["f1_ci95"][0] != bootstrap_ci([], [])["f1_ci95"][0]  # NaN


def test_number_only_baseline_runner_and_summary_baselines():
    examples = [
        {"id": "1", "task": "QA", "model": "m", "label": True, "spans": ["12 days"],
         "response": "Employees receive 12 days of sick leave.", "evidence": "Employees receive 10 days of sick leave."},
        {"id": "2", "task": "QA", "model": "m", "label": False, "spans": [],
         "response": "Employees receive 10 days of sick leave.", "evidence": "Employees receive 10 days of sick leave."},
    ]
    rows = run_numbers(examples)
    assert [r["pred"] for r in rows] == [True, False]
    assert rows[0]["risk"] == 1.0 and rows[1]["risk"] == 0.0
    assert rows[0]["flagged"] == ["Employees receive 12 days of sick leave."]

    summary = summarize(rows)
    assert summary["all_positive_f1"] == 2 * 0.5 / 1.5
    assert summary["majority_accuracy"] == 0.5


# ---------- uploaded documents ----------
def test_reflow_joins_wrapped_pdf_lines_but_keeps_headings_and_lists():
    from hallcheck.loader import reflow_lines

    text = (
        "Leave policy\n"
        "Full-time employees receive eighteen days of paid leave in every\n"
        "calendar year. Unused days do not carry over to the follow-\n"
        "ing year.\n"
        "- Sick leave is ten days\n"
        "- Travel is booked early"
    )
    assert reflow_lines(text).splitlines() == [
        "Leave policy",
        "Full-time employees receive eighteen days of paid leave in every calendar year. "
        "Unused days do not carry over to the following year.",
        "- Sick leave is ten days",
        "- Travel is booked early",
    ]


def test_read_document_reads_docx_and_explains_bad_files():
    import io
    import zipfile

    import pytest

    from hallcheck.loader import read_document

    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml = (
        f'<w:document xmlns:w="{ns}"><w:body><w:p><w:r><w:t>Rent is </w:t></w:r><w:r><w:t>500.</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Due monthly.</w:t></w:r></w:p></w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("word/document.xml", xml)
    assert read_document("lease.docx", buffer.getvalue()) == "Rent is 500.\nDue monthly."

    for name, data in [("a.docx", b"junk"), ("a.pdf", b"junk"), ("a.txt", b"  "), ("a.exe", b"x")]:
        with pytest.raises(ValueError):
            read_document(name, data)


def test_web_app_makes_no_api_calls():
    from pathlib import Path

    source = (Path(__file__).parent.parent / "app.py").read_text(encoding="utf-8")
    assert "LocalGenerator" in source
    for name in ("openai", "llm_base_url", "llm_api_key"):
        assert name not in source
