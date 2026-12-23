# RAG Hallucination Checker

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.4-green.svg)](https://pytorch.org/)

**Is the AI's answer true?** Add your documents and ask a question. A small AI model answers, then every claim in the answer is checked against what your documents really say.

Everything runs locally: the search, the AI that answers and the checker. The web app uses no API, no key and no outside AI service.

![Checking a wrong answer: one claim is supported and two are contradicted, each numbered to match a sentence in the document](docs/screenshots/01_check_any_answer.png)

Each claim is marked **supported**, **contradicted** or **not in your documents**, and its number points to the matching sentence. Here the policy gives 10 days of sick leave and no carry-over, so both mistakes are caught.

### Ask a question

![Asking a question: the AI's answer has two claims and both are supported by the document](docs/screenshots/02_ask_documents.png)

You can also paste an answer from any other AI and check that. More detail is in the [demo walkthrough](DEMO_WALKTHROUGH.md).

### How it works

```
Question ──► search your documents ──► local AI writes an answer ──► checker ──► verdict for each claim
              (MiniLM + FAISS)          (Qwen2.5-0.5B)                 1. split the answer into claims
                                                                       2. pick the best evidence sentences
                                                                       3. NLI model: supported or contradicted?
                                                                       4. check that the numbers match
```

---

## 1. Setup

You need **Python 3.10 or newer**.

```bash
# get into the project folder
cd rag-hallucination-checker

# create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env      # Windows   (Mac/Linux: cp .env.example .env)
```

**The web app needs no API, key or server.** The AI that writes answers (`Qwen2.5-0.5B-Instruct`) and the models that search and check all run inside the app. Change the writer with `LOCAL_LLM` in `.env`.

The command-line `ask.py` and the optional LLM judge in `evaluate.py` can use an LLM server instead:

- **Ollama (free, offline, default):** install from https://ollama.com, then run `ollama pull llama3.2:3b`. No changes to `.env` needed.
- **Groq (free tier, very fast):** get a key at https://console.groq.com and fill in Option B in `.env`.
- **OpenAI:** fill in Option C in `.env`.

The first run downloads the answer model (~1 GB), the NLI model (~700 MB) and the embedding model (~90 MB) from Hugging Face. After that they load from disk.

## 2. Run it

```bash
python -m pytest              # 30 quick tests, no downloads needed
python build_index.py         # index the sample documents in data/docs
streamlit run app.py          # open the demo in your browser
python ask.py "How many paid leave days do I get?"   # or use the terminal
```

The web app is one page:
1. **Add your documents:** upload PDF, Word, `.txt` or `.md` files, or paste text. They stay in memory for your browser session, are not saved to disk, and are not shared with other visitors. A set of sample HR policies is there for a quick try.
2. **Ask a question:** a small AI model inside the app answers from your documents. You can also paste an answer from another AI and check that.
3. **Read the result:** each claim is marked as supported, contradicted or not in your documents, and numbered to match the sentence in your document that it was compared to.

On Windows, `start.bat` starts the app and opens the browser.

`build_index.py` and `ask.py` still work on a folder: `python build_index.py --docs your_folder`.

## 3. Benchmark

We use **RAGTruth**, a public dataset of ~18,000 LLM answers where humans marked every hallucinated span.

```bash
git clone https://github.com/ParticleMedia/RAGTruth.git data/RAGTruth

# the checker: 300 test answers, threshold tuned on 300 train answers
python evaluate.py --method checker --limit 300 --tune 300

# rule-only ablation: flag claims whose numbers are absent from the source (no ML model)
python evaluate.py --method numbers --limit 300

# try a faster or a stronger NLI model
python evaluate.py --method checker --limit 300 --tune 300 --nli-model cross-encoder/nli-deberta-v3-xsmall
python evaluate.py --method checker --limit 300 --tune 300 --nli-model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli

# baseline: LLM-as-judge (uses the LLM in .env). Prices are USD per 1M tokens, e.g. for gpt-4o-mini:
python evaluate.py --method judge --limit 300 --price-in 0.15 --price-out 0.60
```

Each run prints precision, recall, F1, AUROC, a 95% bootstrap confidence interval for F1/AUROC, trivial reference baselines (all-positive F1 and majority-class accuracy), per-task scores (QA / Summary / Data2txt), latency (mean, p50, p95), and for the judge, cost per 1,000 answers. Full results are saved in `results/`.

Results on 300 test answers:

| Method | F1 | AUROC | Latency p50 | Cost / 1k answers |
|---|---|---|---|---|
| Number check only (no model) | 0.421 | 0.622 | 5 ms | $0 |
| Checker, DeBERTa-xsmall | 0.586 | 0.733 | 225 ms | $0 |
| Checker, DeBERTa-base | 0.599 | 0.730 | 349 ms | $0 |
| Checker, DeBERTa-large | 0.600 | 0.755 | 905 ms | $0 |
| LLM judge (llama3.2:3b via Ollama) | 0.000 | 0.500 | 1185 ms | $0 |

> **Fair-comparison note:** the LLM-judge row is an underpowered local baseline — llama3.2:3b predicted "not hallucinated" for all 300 answers (5 replies failed to parse and were counted as negative), so its accuracy of 0.69 is just the majority class. It does **not** mean LLM judges are useless; rerun with a stronger model (`LLM_MODEL`, `--price-in`, `--price-out`) for a fair accuracy/cost comparison. Also note the 300-answer test sample has a 31% hallucination base rate, so an always-positive classifier already gets F1 = 0.47.

#### Per-Task Performance Breakdown (Tuned Checker)

| Task | Examples | Base Model F1 (AUROC) | Large Model F1 (AUROC) | xsmall Model F1 (AUROC) |
|---|---|---|---|---|
| **Data2txt** | 84 | 0.761 (0.517) | 0.752 (0.546) | 0.746 (0.572) |
| **QA** | 102 | 0.478 (0.772) | 0.478 (0.787) | 0.417 (0.736) |
| **Summary** | 114 | 0.433 (0.653) | 0.440 (0.687) | 0.440 (0.669) |

*Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), CUDA 12.4, Intel Core i5-12450H.*

A finding reproduced by `python evaluate.py --method numbers --limit 300` (saved in `results/numbers_*.json`): **the number check alone** (no ML model at all) flags answers with **70.0% precision at 30.1% recall** (F1 0.421, AUROC 0.622, p50 4.7 ms) on the same 300-answer test sample whose hallucination rate is 31%. Cheap rules catch a meaningful share of hallucinations. (The checker now gives missing-number claims risk = 1.0 so a rule violation is never lost when a tuned threshold is applied; the saved results in `results/` with timestamps from 29 Oct predate that small fix.)

## 4. Error analysis

Analysis of answers from the checker benchmark runs (`results/*_rows.jsonl`) where predictions diverged from ground truth reveals three recurring error patterns:

1. **Structured Data Format Mismatch (False Positives on Data2txt)**:
   In tabular-to-text tasks (e.g., example IDs 8215, 6238, 5850, 6930), the source facts exist as flattened key-value strings (e.g., `hours: Monday: 7:0-22:0`, `attributes: DogsAllowed: False`). The generated answers paraphrase these into fluent, conversational sentences ("The business operates from 7:00 AM to 10:00 PM from Monday to Thursday"). Because the off-the-shelf NLI models were pretrained on natural prose pairs (MNLI/FEVER), they struggle to confirm entailment from raw key-value snippets, predicting neutral/contradiction and assigning near-maximum risk scores (>0.99) to completely factual descriptions.

2. **Context Fragmentation & Multi-Hop Synthesis (False Positives on Summary & QA)**:
   The checker uses sliding 2-sentence windows to keep inference fast and within the NLI model's token limits. When a response sentence synthesizes facts distributed across separate paragraphs in the source document (e.g., ID 4524 combining the distinct sentencing durations of two separate co-defendants), no individual 2-sentence window contains both supporting facts simultaneously. Consequently, the claim receives a low entailment score and is flagged as unsupported.

3. **Threshold Calibration Trade-offs & Fine-Grained Entity Hallucinations (False Negatives)**:
   To combat high false-positive rates on structured data, threshold tuning shifts the decision boundary upward (from 0.50 to ~0.985–0.995). While this improves overall precision, it turns subtle hallucinations with intermediate risk scores (0.80–0.95) into false negatives (e.g., ID 46, ID 12917, ID 14290). Furthermore, when an answer is predominantly truthful but contains an ungrounded entity embedded in a sub-clause (e.g., ID 4347 attributing a real bill to an unmentioned governor), the NLI model is dominated by the strong global topical overlap and fails to isolate the fine-grained hallucinated detail.

## 5. Project structure

```
hallcheck/
  config.py      all settings (read from .env)
  loader.py      read .txt/.md/.pdf/.docx files, cut into overlapping chunks, save uploads
  retriever.py   sentence embeddings + FAISS search
  generator.py   answer writing: local model for the app, quoting fallback, optional LLM server
  claims.py      STEP 1: split answer into claims, skip filler and "I don't know"
  nli.py         STEP 2: NLI model wrapper (entailment / contradiction / neutral)
  numbers.py     STEP 3: catch numbers/dates that are not in the sources
  verifier.py    the checker: evidence ranking + verdict logic (missing-number claims get risk 1.0)
  judge.py       LLM-as-judge baseline
  metrics.py     precision / recall / F1 / AUROC / bootstrap CI written out by hand
  pipeline.py    retrieve -> generate -> check (dependencies injectable for tests)
app.py           the web app (Streamlit)
ask.py           terminal demo
build_index.py   build the search index
evaluate.py      RAGTruth benchmark: checker, number-only ablation, LLM judge
tests/           unit tests with fake NLI/generator stubs (run in under a second)
results/         saved benchmark reports + per-answer JSONL rows
data/docs/       sample company policy documents (fictional company)
```

## 6. Design decisions

- **Claim-level, not answer-level.** One wrong sentence in a correct answer is the most common failure. Checking claims shows exactly which part is wrong.
- **NLI model instead of an LLM judge.** A DeBERTa NLI model has ~0.2B parameters versus 8B+ for an LLM. It runs locally, costs nothing per call, and returns probabilities you can threshold.
- **Evidence windows + keyword ranking.** NLI models read ~512 tokens. Instead of feeding whole documents, we slide a 2-sentence window over the passages, rank windows by keyword and number overlap, and score only the top 6 per claim. This is the main speed trick.
- **Separate number check.** NLI models often say "February 7, 2022" is entailed by "February 7, 1945". A simple rule fixes that.
- **Skipping abstentions.** "The documents don't mention this" is the correct behaviour, not a hallucination.
- **Threshold tuned on train, reported on test.** Never tune on the test set.

## 7. Known limitations

- Claims that combine facts from two far-apart sentences may be marked unsupported.
- Correct arithmetic ("18 + 10 = 28 days in total") is flagged by the number check because 28 is not in the source.
- Rule-based claim splitting can miss pronouns ("It costs Rs. 500"). `claims.llm_extract_claims` is a more accurate, slower alternative.
- The answer model is small, so it can be wrong. The checker is there to catch that, but it makes mistakes too (see the benchmark).
- Scanned PDFs need OCR first.
- English only. Hindi/Telugu would need a multilingual NLI model such as `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`.

## 8. Ideas to go further

1. Fine-tune the NLI model on RAGTruth's training split and compare to the off-the-shelf model.
2. Report span-level scores (which exact words are hallucinated), not just answer-level.
3. Detect retrieval failures: the UI already warns when the best matching chunk scores below `MIN_RETRIEVAL_SCORE`; next step is to make the checker abstain or retry retrieval automatically.
4. Auto-fix: regenerate only the unsupported sentences.
5. Wrap the checker in a FastAPI endpoint so any chatbot can call it.
