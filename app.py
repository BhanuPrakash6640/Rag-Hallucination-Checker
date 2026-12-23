"""Web app.  Run:  streamlit run app.py

Visitors bring their own documents. Everything they add stays in their browser
session's memory: nothing is written to disk or shared between visitors.
"""

import copy
import hashlib
import html
import json
import logging
import re

import streamlit as st

from hallcheck.config import Settings
from hallcheck.loader import load_documents, read_document
from hallcheck.text_utils import keywords, split_sentences, word_count
from hallcheck.verifier import CONTRADICTED, SKIPPED, SUPPORTED, UNSUPPORTED, HallucinationChecker

st.set_page_config(page_title="RAG Hallucination Checker", page_icon="🔎", layout="wide")

LABELS = {
    SUPPORTED: "Supported",
    CONTRADICTED: "Contradicted",
    UNSUPPORTED: "Not in your documents",
    SKIPPED: "Not a factual claim",
}
ASK, CHECK = "Ask a question", "Check another AI's answer"
ENGINE_AI, ENGINE_QUOTE = "AI model inside this app", "No AI, just show the matching passage"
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
.t-supported {color: #17623F;} .t-contradicted {color: #A61F2B;} .t-unsupported {color: #7A4F00;} .t-skipped {color: #5A6680;}
.num {display: inline-block; min-width: 1.35em; padding: 0 .3em; margin: 0 .3em; border-radius: 3px; color: #fff;
      font-size: .78rem; font-weight: 700; line-height: 1.5; text-align: center; vertical-align: .12em;}
.n-supported {background: #1D7A50;} .n-contradicted {background: #BE2B37;} .n-unsupported {background: #946000;}
.note-row {display: flex; gap: .4rem; padding: .55rem 0; border-top: 1px solid #D5DCE8; line-height: 1.5;}
.note-row .num {flex: none; align-self: flex-start; margin: .15em .2em 0 0;}

/* quoted passages */
.pages {display: grid; gap: 1rem; margin: .6rem 0 1rem;}
.page {border: 1px solid #C9D2E0; border-radius: 4px; overflow: hidden;}
.page .name {background: #EDF1F7; border-bottom: 1px solid #C9D2E0; padding: .55rem 1.2rem; font-weight: 600; font-size: .95rem; overflow-wrap: anywhere;}
.page .body {padding: 1.1rem 1.2rem; font-size: 1.05rem; line-height: 1.85; max-width: 76ch; color: #56627C;}
.page mark.m-quote {background: #D6E3FF;} .page mark.m-supported {background: #D3F0DF;} .page mark.m-contradicted {background: #FCE1E1;}
.page mark {color: #17213A; font-weight: 500; padding: .15em .2em; border-radius: 2px;
            -webkit-box-decoration-break: clone; box-decoration-break: clone;}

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
<p>Ask a question about your documents. The AI answers, and every claim it makes is checked
against what your files really say.</p></div>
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


@st.cache_resource(show_spinner="Loading the AI that writes answers. The first run downloads it (about 1 GB).")
def get_writer(model_name: str):
    from hallcheck.generator import LocalGenerator

    return LocalGenerator(model_name)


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
    from hallcheck.generator import ExtractiveGenerator
    from hallcheck.pipeline import RAGPipeline

    def run(generator):
        return RAGPipeline(Settings(), checker=checker, retriever=retriever, generator=generator).ask(question)

    if engine == ENGINE_QUOTE:
        return run(ExtractiveGenerator())
    try:
        return run(get_writer(Settings().local_llm))
    except Exception:
        logging.exception("The answer model failed, so the app is quoting the documents instead")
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


def proof_sentence(claim, passages: list[dict]) -> str:
    """The one sentence to highlight for a claim.

    A supported claim points into the evidence the model accepted. For a contradicted
    claim the clearest sentence can sit just outside that evidence, so search the whole
    file, and favour one that counts the same thing ("12 days" against "10 days").
    """
    wanted = keywords(claim.claim)

    def units(text: str) -> set[str]:
        return set(re.findall(r"\d[\d,.]*\s+([a-z]+)", text.lower()))

    def closeness(sentence: str) -> float:
        found = keywords(sentence)
        same_unit = 0.15 if units(claim.claim) & units(sentence) else 0.0
        return len(wanted & found) / max(1, len(wanted | found)) + same_unit

    sentences = split_sentences(claim.evidence)
    if claim.verdict == CONTRADICTED:
        for passage in passages:
            if passage["source"] == claim.evidence_source:
                sentences += split_sentences(passage["text"])
    return max(sentences, key=closeness, default="")


def claim_note(number: int, claim) -> str:
    """One line under the answer saying why a claim got its mark."""
    if claim.missing_numbers:
        why = f"{', '.join(claim.missing_numbers)} is not in the matching passages."
    elif claim.verdict == CONTRADICTED:
        why = "Your document says something different."
    elif claim.verdict == UNSUPPORTED:
        why = "Nothing in your documents backs this up."
    else:
        why = "Your document says the same."
    return (
        f'<div class="note-row"><span class="num n-{claim.verdict}">{number}</span>'
        f'<div><b class="t-{claim.verdict}">{LABELS[claim.verdict]}.</b> {html.escape(why)}</div></div>'
    )


def proof_pages(numbered: list, passages: list[dict]) -> str:
    """Each file's passages, with the sentence behind each verdict highlighted and numbered."""
    proof: dict[tuple[str, str], list] = {}
    for number, claim in numbered:
        if claim.verdict in (SUPPORTED, CONTRADICTED):
            proof.setdefault((claim.evidence_source, proof_sentence(claim, passages)), []).append((number, claim.verdict))
    files: dict[str, list[str]] = {}
    seen = set()
    for passage in sorted(passages, key=lambda p: p["id"]):
        source, sentences = passage["source"], split_sentences(passage["text"])
        if not any((source, s) in proof for s in sentences):
            continue
        for sentence in sentences:
            if (source, sentence) in seen:
                continue  # overlapping chunks repeat sentences
            seen.add((source, sentence))
            text = html.escape(sentence)
            for number, verdict in proof.get((source, sentence), [])[:1]:
                tags = "".join(f'<span class="num n-{v}">{n}</span>' for n, v in proof[(source, sentence)])
                text = f'<mark class="m-{verdict}">{tags}{text}</mark>'
            files.setdefault(source, []).append(text)
    return "".join(
        f'<div class="page"><div class="name">{html.escape(f)}</div><div class="body">{" ".join(t)}</div></div>'
        for f, t in files.items()
    )


def summary_html(result) -> str:
    """A bar split by verdict, with a count for each."""
    counts = result.counts()
    shown = [v for v in (CONTRADICTED, UNSUPPORTED, SUPPORTED) if counts[v]]
    bar = "".join(f'<i class="b-{v}" style="flex:{counts[v]}"></i>' for v in shown)
    key = "".join(f'<span class="t-{v}"><b>{counts[v]}</b> {LABELS[v].lower()}</span>' for v in shown)
    return f'<div class="bar" aria-hidden="true">{bar}</div><div class="key">{key}</div>' if shown else ""


def show_quotes(out: dict) -> None:
    """No AI wrote an answer, so show the passages with the matching sentences highlighted.

    There is no verdict here: a quote always matches the file it came from.
    """
    answer = re.sub(r"\s*\[\d+\]", "", out["answer"])
    shown, cards, files = set(), [], []
    for chunk in out["chunks"]:
        sentences = split_sentences(chunk["text"])
        matches = {s for s in sentences if word_count(s) >= 4 and s in answer}
        if not matches - shown:
            continue  # nothing new here: overlapping chunks repeat sentences
        shown |= matches
        if chunk["source"] not in files:
            files.append(chunk["source"])
        text = " ".join(f'<mark class="m-quote">{html.escape(s)}</mark>' if s in matches else html.escape(s) for s in sentences)
        cards.append(
            f'<div class="page"><div class="name">{html.escape(chunk["source"])}</div><div class="body">{text}</div></div>'
        )
    if not cards:
        st.markdown(
            '<div class="verdict" role="status">Your documents do not mention this</div>'
            '<div class="meta">Try different words, or add a document that covers it.</div>',
            unsafe_allow_html=True,
        )
        return
    where = files[0] if len(files) == 1 else f"{len(files)} documents"
    offline = " The AI model could not load, so there is no written answer to check." if out.get("fell_back") else ""
    weak = " It is a weak match, so check that it answers your question." if out["retrieval"]["low_confidence"] else ""
    st.markdown(
        f'<div class="verdict" role="status">Found in {html.escape(where)}</div>'
        f'<div class="meta">The highlighted sentences match your question.{offline}{weak}</div>'
        f'<div class="pages">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def show_result(saved: dict) -> None:
    result, out = saved["check"], saved.get("rag")
    quoted = bool(out) and "offline" in out["engine"]
    if quoted:
        show_quotes(out)
        return
    writer = f"Answer written by {html.escape(out['engine'])}. " if out else ""
    st.markdown(
        f'<div class="verdict" role="status">{headline(result)}</div>'
        f'<div class="meta">{writer}Checked in {result.latency_ms:,.0f} ms.</div>' + summary_html(result),
        unsafe_allow_html=True,
    )
    if out and result.checked and out["retrieval"]["low_confidence"]:
        st.caption("This is a weak match, so read the passage to make sure it answers your question.")

    numbered = list(enumerate(result.checked, 1))
    numbers = {id(c): n for n, c in numbered}
    marked = []
    for c in result.claims:
        tag = f'<span class="num n-{c.verdict}">{numbers[id(c)]}</span>' if id(c) in numbers else ""
        marked.append(f'<span class="mark {c.verdict}">{html.escape(c.claim)}</span>{tag}')

    answer_col, proof_col = st.columns(2, gap="large")
    with answer_col:
        st.markdown(
            f'<div class="part-title">The answer</div><div class="answer">{" ".join(marked)}</div>'
            + "".join(claim_note(n, c) for n, c in numbered),
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download report", json.dumps(result.to_dict(), indent=2), "hallucination_check.json", "application/json"
        )
    with proof_col:
        pages = proof_pages(numbered, saved["passages"])
        if not pages:
            pages = '<div class="meta">No sentence in your documents supports or contradicts this answer.</div>'
        st.markdown(
            f'<div class="part-title">What your documents say</div><div class="pages">{pages}</div>',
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
st.session_state.setdefault("mode", ASK)
st.session_state.setdefault(answer_key, SAMPLE_ANSWER if use_samples else "")
st.session_state.setdefault(question_key, SAMPLE_QUESTION if use_samples else "")

with task_col, st.container(key="task"):
    st.subheader("2. Ask or check")
    mode = st.segmented_control("Mode", [ASK, CHECK], key="mode", required=True, label_visibility="collapsed")
    with st.form("task", border=False):
        if mode == ASK:
            text = st.text_input(
                "Type a question about your documents", key=question_key,
                placeholder="Example: Do unused leave days carry over to next year?",
            )
            submitted = st.form_submit_button("Ask", type="primary", disabled=not documents)
            st.caption("The AI runs inside this app. Your documents are not sent to any outside AI service.")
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
            "Who writes the answers", [ENGINE_AI, ENGINE_QUOTE],
            help=f"The AI model is {defaults.local_llm}. It is small, so it can make mistakes, which the check looks for.",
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
                    saved = {"check": out["check"], "rag": out, "passages": out["chunks"]}
                else:
                    passages = relevant_passages(text, retriever, split)
                    saved = {"check": checker.check(text, passages), "passages": passages}
            st.session_state["result"] = {**saved, "for": (signature, mode)}
        except Exception as e:
            st.error(f"The check could not finish. {e}")

saved = st.session_state.get("result")
if saved and saved["for"] == (signature, mode):  # hide results once the documents or mode change
    hero.markdown(HERO_SMALL, unsafe_allow_html=True)
    with st.container(key="result"):
        show_result(saved)
