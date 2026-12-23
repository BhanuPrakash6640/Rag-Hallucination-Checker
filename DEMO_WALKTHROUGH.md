# RAG Hallucination Checker — Demo Walkthrough & Visual Guide

This document presents a visual walkthrough of the **RAG Hallucination Checker** interactive web application ([Streamlit](http://localhost:8501)), illustrating its dual modes of operation: independent answer verification and real-time end-to-end RAG verification.

> **Note:** the web app has since been redesigned as a single page where visitors add their own documents. The screenshots and layout described below show the earlier version. The checking steps are the same.

---

## 1. Mode 1: Check Any Answer (Stand-alone Claim Verification)

In this mode, users can paste arbitrary source context alongside an AI-generated answer. The system executes without requiring an LLM server, operating solely on the local NLI model and deterministic rule checkers.

![Tab 1: Check Any Answer](docs/screenshots/01_check_any_answer.png)

### Key Functionalities Demonstrated:
1. **Granular Claim Splitting:**
   - The generated response is parsed into individual atomic claims rather than evaluated holistically.
2. **Color-Coded Verdict Badges:**
   - **`✅ Supported` (Green):** Confirmed by the NLI model against the top-ranked 2-sentence source window.
   - **`❌ Contradicted` (Red):** Direct logical contradiction detected against source policy statements.
   - **`⚠️ Not in sources` (Yellow):** Information unsupported or containing unmatched numerical entities (e.g., unmatched count of days).
3. **Interactive Metric Cards:**
   - Overall response verdict, ratio of supported claims, calibrated continuous risk score, and execution latency.
4. **Diagnostic Evidence Expanders:**
   - Each claim expands to display exact entailment/contradiction probabilities and the closest retrieved evidence snippet.

---

## 2. Mode 2: Ask the Documents (Full End-to-End RAG Pipeline)

In this mode, the application functions as a full RAG system over company policy files (`data/docs`), integrating dense vector retrieval, local LLM generation, and automated claim-by-claim verification. The **Answer engine** selector offers *Auto* (LLM with automatic offline extractive fallback), *LLM only*, and *Offline extractive (no LLM)*. When the best retrieved chunk's similarity is below `MIN_RETRIEVAL_SCORE` (default 0.25), the UI shows a low-retrieval-confidence warning.

![Tab 2: Ask the Documents](docs/screenshots/02_ask_documents.png)

### Execution Flow:
1. **Dense Retrieval:**
   - User queries are encoded using `sentence-transformers/all-MiniLM-L6-v2` and searched across FAISS vector indexes.
2. **Local Generation:**
   - Context-grounded generation is performed using `llama3.2:3b` hosted locally on Ollama (or any OpenAI-compatible LLM set in `.env`). If the LLM is unreachable, Auto mode falls back to the deterministic extractive answerer, which selects the most relevant source sentences and keeps citation markers like `[1]`.
3. **Live Verification:**
   - Every generated sentence is verified against retrieved source passages in real time before presentation.
4. **Latency Profiling:**
   - Explicit timing breakdown displays the exact latency for retrieval (~30 ms), generation (~2,000 ms), and checking (~350 ms).

---

## 3. Sidebar Configuration Controls

The sidebar enables real-time tuning and model experimentation:
- **NLI Model Selector:** Seamlessly switch between `cross-encoder/nli-deberta-v3-xsmall`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, and `DeBERTa-v3-large`.
- **Support / Contradiction Threshold Sliders:** Adjust the probabilities required to accept a claim as supported or contradicted.
- **Rule Checkers:** Toggle deterministic number validation and compound sentence segmentation.
- **Index Status:** Shows the number of indexed chunks, source files, and embed model from `data/index/chunks.json`.
- **Documents Tab:** List files in `data/docs`, upload new `.txt`/`.md`/`.pdf` documents, and rebuild the FAISS index from the browser. The pipeline cache is cleared automatically after a rebuild.
- **Report Export:** Download any claim-level check as JSON (`to_dict()`), including verdicts, probabilities, evidence, missing numbers and reasons.

