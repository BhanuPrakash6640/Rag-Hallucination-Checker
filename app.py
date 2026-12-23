"""Web app.  Run:  streamlit run app.py

Visitors bring their own documents. Everything they add stays in their browser
session's memory: nothing is written to disk or shared between visitors.
"""

import copy
import hashlib
import html
import json

import streamlit as st

from hallcheck.config import Settings
from hallcheck.loader import load_documents, read_document
from hallcheck.verifier import CONTRADICTED, SKIPPED, SUPPORTED, UNSUPPORTED, HallucinationChecker

st.set_page_config(page_title="RAG Hallucination Checker", page_icon="🔎", layout="wide")

LABELS = {
    SUPPORTED: "Supported",
    CONTRADICTED: "Contradicted",
    UNSUPPORTED: "Not in your documents",
    SKIPPED: "Not a factual claim",
}
ASK, CHECK = "Ask a question", "Check an answer I have"
ENGINE_AUTO, ENGINE_LLM, ENGINE_OFFLINE = "Automatic", "AI model only", "Quote my documents (offline)"
SAMPLE_QUESTION = "How many paid leave days do I get, and do unused days carry over?"
SAMPLE_ANSWER = (
    "You get 18 paid leave days per year, and unused days carry over to next year. "
    "You also get 12 days of sick leave."
)

CSS = """
<style>
[data-testid="stMain"] {overflow-x: hidden;}
[data-testid="stHeader"] {background: transparent;}
.stApp {background: #EDF1F7;}
.block-container {max-width: 1200px; padding-top: 0; padding-bottom: 5rem;}

/* top band */
.band {background: #17213A; color: #fff; margin: -1rem calc(50% - 50vw) 1.2rem; padding: 3rem calc(50vw - 50%) 3.2rem;}
.band .row {display: grid; grid-template-columns: minmax(0, 6fr) minmax(0, 5fr); gap: 3.5rem; align-items: center;}
.band .title {font-size: 2.9rem; font-weight: 700; letter-spacing: -.035em; line-height: 1.06; margin: 0; padding: 0; color: #fff;}
.band p {color: #C6D0E4; font-size: 1.08rem; line-height: 1.55; margin: 1rem 0 0; max-width: 46ch;}
.band.small {padding-top: 1.5rem; padding-bottom: 1.5rem;}
.band.small .title {font-size: 1.5rem; letter-spacing: -.02em;}
.sheet {background: #fff; color: #17213A; border-radius: 3px; padding: 1.4rem 1.5rem 1.3rem;}
.sheet .said {font-size: 1.2rem; line-height: 1.95;}
.sheet .note {border-left: 3px solid #BE2B37; padding-left: .8rem; margin-top: .8rem; font-size: .95rem; line-height: 1.5;}
.sheet .note b {color: #A61F2B; display: block;}

/* the two work panels and the result */
.st-key-docs, .st-key-task, .st-key-result {background: #fff; border-radius: 6px; padding: 1.5rem 1.6rem 1.6rem;}
.st-key-docs h3, .st-key-task h3 {font-size: 1.3rem; letter-spacing: -.015em; padding-top: 0;}
.st-key-docs [data-testid="stFileUploaderDropzone"] {border: 1.5px dashed #8FA0BF; min-height: 7rem;}
.st-key-task [data-testid="stFormSubmitButton"] button {padding: .6rem 1.4rem; font-weight: 600;}
.ready {color: #17623F; font-weight: 600; font-size: .95rem; padding-bottom: 1rem;}

/* result */
.verdict {font-size: 1.9rem; font-weight: 700; letter-spacing: -.025em; line-height: 1.2;}
.meta {color: #46536E; font-size: .92rem; margin-top: .25rem;}
.bar {display: flex; gap: 4px; height: 12px; margin: 1.1rem 0 .6rem;}
.bar i {display: block; border-radius: 2px;}
.bar .b-supported {background: #1D7A50;} .bar .b-contradicted {background: #BE2B37;} .bar .b-unsupported {background: #E0A21B;}
.key {display: flex; flex-wrap: wrap; gap: .3rem 1.4rem; font-size: .92rem; margin-bottom: .6rem;}
.answer {font-size: 1.25rem; line-height: 2.05; max-width: 62ch; padding-bottom: 1.4rem;}
.part-title {font-weight: 600; font-size: 1.05rem; margin: .8rem 0 .5rem;}
.mark {padding: .12em .12em; text-decoration-thickness: 2px; text-underline-offset: .3em;
       -webkit-box-decoration-break: clone; box-decoration-break: clone;}
.mark.supported {text-decoration: underline solid #1D7A50;}
.mark.contradicted {background: #FCE1E1; text-decoration: underline wavy #BE2B37;}
.mark.unsupported {background: #FFEFC4; text-decoration: underline dashed #946000;}
.mark.skipped {color: #5A6680;}
.claim {padding: 1rem 0 1.1rem; border-bottom: 1px solid #D5DCE8;}
.claim:last-child {border-bottom: 0;}
.claim .tag {font-weight: 600; font-size: .92rem;}
.t-supported {color: #17623F;} .t-contradicted {color: #A61F2B;} .t-unsupported {color: #7A4F00;} .t-skipped {color: #5A6680;}
.claim .text {font-weight: 600; font-size: 1.05rem; margin-top: .1rem;}
.claim .why {color: #46536E; font-size: .95rem; margin-top: .2rem;}
.claim .quote {background: #EDF1F7; padding: .7rem .9rem; margin-top: .6rem; font-size: .97rem; line-height: 1.55; border-radius: 3px;}
.claim .file {display: block; color: #46536E; font-size: .87rem; margin-top: .35rem; overflow-wrap: anywhere;}

@media (max-width: 800px) {
  .band {padding-top: 3.2rem; padding-bottom: 2rem;}
  .band .row {grid-template-columns: 1fr; gap: 1.6rem;}
  .band .title {font-size: 2.1rem;}
  .verdict {font-size: 1.5rem;}
  .answer {font-size: 1.12rem;}
}
</style>
"""

HERO = """
<div class="band"><div class="row">
<div><h1 class="title">Is the AI's answer true?</h1>
<p>Add your documents, then paste an answer from any AI or ask a question. You see which parts your
documents support, and which parts were made up.</p></div>
<div class="sheet" role="img" aria-label="Example of a checked answer. One claim is supported and one is contradicted.">
<div class="said"><span class="mark supported">You get 18 days of paid leave.</span>
<span class="mark contradicted">Unused days carry over to next year.</span></div>
<div class="note"><b>Contradicted</b>The leave policy says: Unused paid leave does not carry over to the next year.</div>
</div></div></div>
"""
HERO_SMALL = '<div class="band small"><h1 class="title">Is the AI\'s answer true?</h1></div>'


# ---------------------------------------------------------------- models (shared, hold no user data)
@st.cache_resource(show_spinner="Loading the checking model. The first run downloads it, which can take a few minutes.")
def get_checker(model_name: str) -> HallucinationChecker:
    settings = Settings()
    settings.nli_model = model_name
    return HallucinationChecker.from_settings(settings)


@st.cache_resource(show_spinner="Loading the search model...")
def get_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


# ---------------------------------------------------------------- this visitor's documents
def collect_documents(uploads, pasted: str, use_samples: bool) -> tuple[list[dict], list[tuple[str, str]]]:
    """Return (documents, problems) from everything the visitor has added."""
    parsed = st.session_state.setdefault("parsed", {})
    documents, problems, current = [], [], {}
    for upload in uploads:
        data = upload.getvalue()
        key = (upload.name, hashlib.sha256(data).hexdigest())
        if key in current:
            continue  # the same file added twice
        if key not in parsed:
            try:
                parsed[key] = ("ok", read_document(upload.name, data))
            except ValueError as e:
                parsed[key] = ("error", str(e))
        current[key] = parsed[key]
        status, value = parsed[key]
        if status == "ok":
            documents.append({"source": upload.name, "text": value})
        else:
            problems.append((upload.name, value))
    st.session_state["parsed"] = current  # forget files the visitor removed
    if pasted.strip():
        documents.append({"source": "Pasted text", "text": pasted})
    if use_samples:
        documents.extend(load_documents("data/docs"))
    return documents, problems


def fingerprint(documents: list[dict]) -> str:
    return hashlib.sha256(json.dumps(documents, sort_keys=True).encode()).hexdigest()


def get_retriever(documents: list[dict], signature: str):
    """Build the search index once per set of documents and keep it in this session only."""
    from hallcheck.retriever import Retriever

    cached = st.session_state.get("index")
    if cached and cached[0] == signature:
        return cached[1]
    settings = Settings()
    retriever = Retriever(settings)
    retriever._model = get_embedder(settings.embed_model)
    retriever.build_from_documents(documents)
    st.session_state["index"] = (signature, retriever)
    return retriever


def relevant_passages(answer: str, retriever, split_compound: bool) -> list[dict]:
    """Passages related to the answer's claims.

    Checking against every file would let a wrong number pass because the same
    number appears somewhere unrelated.
    """
    from hallcheck.claims import extract_claims

    found = {}
    for claim in extract_claims(answer, split_compound):
        if not claim.skipped:
            for chunk in retriever.search(claim.text):
                found[chunk["id"]] = chunk
    return [found[i] for i in sorted(found)]


def ask(question: str, engine: str, retriever, checker) -> dict:
    from hallcheck.generator import ExtractiveGenerator, Generator
    from hallcheck.pipeline import RAGPipeline

    def run(generator):
        return RAGPipeline(Settings(), checker=checker, retriever=retriever, generator=generator).ask(question)

    if engine == ENGINE_OFFLINE:
        return run(ExtractiveGenerator())
    try:
        return run(Generator(Settings()))
    except Exception as e:
        if engine == ENGINE_LLM:
            raise RuntimeError(
                f"The AI model did not respond. Start it, or check the LLM settings in .env. Details: {e}"
            ) from e
        out = run(ExtractiveGenerator())
        out["fell_back"] = True
        return out


# ---------------------------------------------------------------- results
def headline(result) -> str:
    total, counts = len(result.checked), result.counts()
    if total == 0:
        return "There are no factual claims to check in this answer"
    if counts[SUPPORTED] == total:
        return {1: "Your documents support this claim", 2: "Your documents support both claims"}.get(
            total, f"Your documents support all {total} claims"
        )
    bad = total - counts[SUPPORTED]
    return f"{bad} of {total} claim{'s' if total != 1 else ''} {'needs' if bad == 1 else 'need'} a second look"


def claim_html(claim) -> str:
    esc = html.escape
    body = f'<div class="tag t-{claim.verdict}">{LABELS[claim.verdict]}</div><div class="text">{esc(claim.claim)}</div>'
    if claim.verdict != SKIPPED:
        if claim.missing_numbers:
            body += f'<div class="why">{esc(", ".join(claim.missing_numbers))} is not in the matching passages.</div>'
        elif claim.verdict == CONTRADICTED:
            body += '<div class="why">Your documents say something different.</div>'
        elif claim.verdict == UNSUPPORTED:
            body += '<div class="why">Nothing in your documents backs this up. This is the closest passage.</div>'
        if claim.evidence:
            source = f'<span class="file">{esc(claim.evidence_source)}</span>' if claim.evidence_source else ""
            body += f'<div class="quote">{esc(claim.evidence)}{source}</div>'
    return f'<div class="claim">{body}</div>'


def summary_html(result) -> str:
    """A bar split by verdict, with a count for each."""
    counts = result.counts()
    shown = [v for v in (CONTRADICTED, UNSUPPORTED, SUPPORTED) if counts[v]]
    bar = "".join(f'<i class="b-{v}" style="flex:{counts[v]}"></i>' for v in shown)
    key = "".join(f'<span class="t-{v}"><b>{counts[v]}</b> {LABELS[v].lower()}</span>' for v in shown)
    return f'<div class="bar" aria-hidden="true">{bar}</div><div class="key">{key}</div>' if shown else ""


def show_result(saved: dict) -> None:
    result, out = saved["check"], saved.get("rag")
    quoted = bool(out) and "offline" in out["engine"]
    if quoted:
        # A quote always matches its own source, so a "supported" verdict would mean nothing here.
        title = "Closest match in your documents" if result.checked else "Your documents do not mention this"
        note = "These sentences are quoted from your files. No AI wrote an answer, so there was nothing to fact-check."
        summary = f'<div class="verdict" role="status">{title}</div><div class="meta">{note}</div>'
    else:
        writer = f"Answer written by {html.escape(out['engine'])}. " if out else ""
        summary = (
            f'<div class="verdict" role="status">{headline(result)}</div>'
            f'<div class="meta">{writer}Checked in {result.latency_ms:,.0f} ms.</div>' + summary_html(result)
        )
    st.markdown(summary, unsafe_allow_html=True)
    if out and result.checked and out["retrieval"]["low_confidence"]:
        st.caption("This is a weak match, so read the passage to make sure it answers your question.")
    if quoted:
        for claim in result.checked:
            source = f'<span class="file">{html.escape(claim.evidence_source)}</span>' if claim.evidence_source else ""
            st.markdown(
                f'<div class="claim"><div class="text">{html.escape(claim.claim)}</div>{source}</div>',
                unsafe_allow_html=True,
            )
        with st.expander("Full passages"):
            for chunk in out["chunks"]:
                st.text(f"{chunk['source']}\n{chunk['text']}")
        return

    answer_col, claims_col = st.columns(2, gap="large")
    with answer_col:
        marked = " ".join(f'<span class="mark {c.verdict}">{html.escape(c.claim)}</span>' for c in result.claims)
        st.markdown(f'<div class="part-title">The answer</div><div class="answer">{marked}</div>', unsafe_allow_html=True)
        if out:
            with st.expander("Passages used to write the answer"):
                for i, chunk in enumerate(out["chunks"], 1):
                    st.markdown(f"**[{i}]**")
                    st.text(f"{chunk['source']}\n{chunk['text']}")
        st.download_button(
            "Download report", json.dumps(result.to_dict(), indent=2), "hallucination_check.json", "application/json"
        )
    with claims_col:
        order = {CONTRADICTED: 0, UNSUPPORTED: 1, SUPPORTED: 2, SKIPPED: 3}
        claims = sorted(result.claims, key=lambda c: order[c.verdict])  # problems first
        st.markdown(
            '<div class="part-title">What your documents say</div>' + "".join(claim_html(c) for c in claims),
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------- question or answer?
_ASKING = set(
    """what when where who whom whose which why how is are was were do does did can could will would should
    may must has have had am tell explain describe list show give summarise summarize compare find""".split()
)


def looks_like_an_answer(text: str) -> bool:
    """True when someone has pasted a statement into the question box."""
    words = text.lower().split()
    return "?" not in text and len(words) >= 7 and words[0].strip("\"',.") not in _ASKING and text.strip()[-1] in ".!"


def move_to_check(text: str, answer_key: str) -> None:
    st.session_state["mode"] = CHECK
    st.session_state[answer_key] = text


# ---------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)
defaults = Settings()

hero = st.empty()
hero.markdown(HERO_SMALL if st.session_state.get("result") else HERO, unsafe_allow_html=True)

docs_col, task_col = st.columns([5, 7], gap="medium")

with docs_col, st.container(key="docs"):
    st.subheader("1. Add your documents")
    uploads = st.file_uploader(
        "Upload PDF, Word, .txt or .md files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    with st.expander("Paste text instead"):
        pasted = st.text_area("Text to check against", height=180, key="pasted")
    use_samples = st.toggle("Use the sample HR policies", key="samples", help="Three short files for trying the app.")

    documents, problems = collect_documents(uploads or [], pasted, use_samples)
    for name, reason in problems:
        st.error(f"{name}: {reason}")
    if documents:
        words = sum(len(d["text"].split()) for d in documents)
        st.markdown(
            f'<div class="ready">{len(documents)} document{"s" if len(documents) != 1 else ""} ready, {words:,} words</div>',
            unsafe_allow_html=True,
        )

signature = fingerprint(documents)

answer_key, question_key = f"answer_{use_samples}", f"question_{use_samples}"
st.session_state.setdefault("mode", CHECK)
st.session_state.setdefault(answer_key, SAMPLE_ANSWER if use_samples else "")
st.session_state.setdefault(question_key, SAMPLE_QUESTION if use_samples else "")

with task_col, st.container(key="task"):
    st.subheader("2. Check or ask")
    mode = st.segmented_control("Mode", [CHECK, ASK], key="mode", required=True, label_visibility="collapsed")
    with st.form("task", border=False):
        if mode == ASK:
            text = st.text_input(
                "Type a question about your documents", key=question_key,
                placeholder="Example: Do unused leave days carry over to next year?",
            )
            submitted = st.form_submit_button("Ask and check", type="primary", disabled=not documents)
        else:
            text = st.text_area(
                "Paste an answer you got from an AI", key=answer_key,
                height=150, placeholder="Example: You get 18 paid leave days, and unused days carry over to next year.",
            )
            submitted = st.form_submit_button("Check answer", type="primary", disabled=not documents)
    if not documents:
        st.caption("Add a document first, or turn on the sample HR policies.")

    with st.expander("Settings"):
        engine = st.radio(
            "Who writes the answers", [ENGINE_AUTO, ENGINE_LLM, ENGINE_OFFLINE],
            help=f"Automatic uses {defaults.llm_model} when it is reachable, and quotes your documents when it is not.",
        )
        model_name = st.selectbox(
            "Checking model",
            list(dict.fromkeys([
                defaults.nli_model,
                "cross-encoder/nli-deberta-v3-xsmall",
                "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            ])),
            help="Larger models are more accurate and slower.",
        )
        support = st.slider(
            "Certainty needed to call a claim supported", 0.1, 0.95, float(defaults.entail_threshold), 0.05
        )
        contradict = st.slider(
            "Certainty needed to call a claim contradicted", 0.1, 0.95, float(defaults.contra_threshold), 0.05
        )
        numbers = st.checkbox("Flag numbers that are not in the documents", value=defaults.check_numbers)
        split = st.checkbox("Split long sentences into separate claims", value=True)

if submitted:
    st.session_state.pop("result", None)
    if not text.strip():
        st.warning("Type a question first." if mode == ASK else "Paste an answer first.")
    elif mode == ASK and looks_like_an_answer(text):
        with st.container(key="nudge"):
            st.warning("This looks like an answer, not a question. To ask it anyway, end it with a question mark.")
            st.button("Check it as an answer", type="primary", on_click=move_to_check, args=(text, answer_key))
    else:
        try:
            # Copy, so one visitor's settings never change the shared checker.
            checker = copy.copy(get_checker(model_name))
            checker.entail_threshold, checker.contra_threshold = support, contradict
            checker.check_numbers, checker.split_compound = numbers, split
            with st.spinner("Checking each claim..."):
                retriever = get_retriever(documents, signature)
                if mode == ASK:
                    out = ask(text, engine, retriever, checker)
                    saved = {"check": out["check"], "rag": out}
                else:
                    saved = {"check": checker.check(text, relevant_passages(text, retriever, split))}
            st.session_state["result"] = {**saved, "for": (signature, mode)}
        except Exception as e:
            st.error(f"The check could not finish. {e}")

saved = st.session_state.get("result")
if saved and saved["for"] == (signature, mode):  # hide results once the documents or mode change
    hero.markdown(HERO_SMALL, unsafe_allow_html=True)
    with st.container(key="result"):
        show_result(saved)
