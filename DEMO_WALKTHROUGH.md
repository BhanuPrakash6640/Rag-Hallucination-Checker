# Demo walkthrough

Start the app with `streamlit run app.py` (or `start.bat` on Windows) and open http://localhost:8501. Both screenshots use the sample HR policies in `data/docs`, for a fictional company.

## 1. Ask a question

Turn on **Use the sample HR policies**, or upload your own PDF, Word, `.txt` or `.md` files. Type a question and press **Ask**.

![Asking a question](docs/screenshots/02_ask_documents.png)

1. The question is matched to passages in the documents using MiniLM embeddings and FAISS.
2. `Qwen2.5-0.5B-Instruct`, running inside the app, writes a short answer from those passages.
3. The answer is split into claims, and each one is checked against the passages.

If the answer model cannot load, the app shows the matching passage with the relevant sentences highlighted instead.

## 2. Check another AI's answer

Open **Check another AI's answer**, paste any text and press **Check answer**. The sample answer has two mistakes.

![Checking an answer from another AI](docs/screenshots/01_check_any_answer.png)

| Claim | Verdict | What the policy says |
|---|---|---|
| You get 18 paid leave days per year. | Supported | 18 days of paid leave per calendar year |
| Unused days carry over to next year. | Contradicted | Unused paid leave does not carry over |
| You also get 12 days of sick leave. | Contradicted | 10 days of sick leave per year |

## Reading the result

- **Green, solid underline:** the documents support the claim.
- **Red, wavy underline:** the documents say something different.
- **Yellow, dashed underline:** nothing in the documents backs it up.
- **Numbers** link each claim to the sentence it was compared with.
- **Download report** saves every claim, score and piece of evidence as JSON.

## Settings

- **Who writes the answers:** the AI model inside the app, or no AI and just the matching passage.
- **Checking model:** a smaller, faster NLI model or the default one.
- **Certainty sliders:** how sure the model must be before a claim is called supported or contradicted.
- **Number check and sentence splitting:** both can be turned off.
