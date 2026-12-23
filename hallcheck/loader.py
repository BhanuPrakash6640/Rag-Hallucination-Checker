"""Load documents from a folder and cut them into overlapping chunks."""

import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from .text_utils import split_sentences, word_count

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


_LIST_ITEM = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def reflow_lines(text: str) -> str:
    """Join lines that a PDF wrapped mid-sentence, so each sentence is checked whole.

    A line is treated as wrapped when it does not end a sentence and is nearly as
    long as the longest lines. Short lines (headings) and list items stay separate.
    """
    lines = [line.strip() for line in text.splitlines()]
    lengths = sorted(len(line) for line in lines if line)
    if not lengths:
        return ""
    full_width = lengths[int(0.9 * (len(lengths) - 1))]
    out: list[str] = []
    previous = ""  # the last raw line, "" after a blank line
    for line in lines:
        wrapped = (
            previous
            and line
            and previous[-1] not in ".!?:"
            and len(previous) >= 0.6 * full_width
            and not _LIST_ITEM.match(line)
        )
        if wrapped:
            if out[-1].endswith("-") and line[0].islower():
                out[-1] = out[-1][:-1] + line
            else:
                out[-1] = f"{out[-1]} {line}"
        elif line:
            out.append(line)
        previous = line
    return "\n".join(out)


def _read_pdf(stream) -> str:
    from pypdf import PdfReader

    return "\n".join(reflow_lines(page.extract_text() or "") for page in PdfReader(stream).pages)


def _read_docx(stream) -> str:
    """Read paragraph text from a Word file (a .docx is a zip with XML inside)."""
    with zipfile.ZipFile(stream) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    paragraphs = []
    for paragraph in root.iter(f"{_WORD_NS}p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD_NS}t":
                parts.append(node.text or "")
            elif node.tag in (f"{_WORD_NS}tab", f"{_WORD_NS}br"):
                parts.append(" ")
        paragraphs.append("".join(parts).strip())
    return "\n".join(p for p in paragraphs if p)


def read_document(filename: str, data: bytes) -> str:
    """Return the text of one file from its bytes. Raises ValueError with a clear reason."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"{suffix or 'This file type'} is not supported. Use PDF, Word (.docx), .txt or .md.")
    try:
        if suffix == ".pdf":
            text = _read_pdf(io.BytesIO(data))
        elif suffix == ".docx":
            text = _read_docx(io.BytesIO(data))
        else:
            text = data.decode("utf-8-sig", errors="ignore")
    except Exception as e:
        raise ValueError("The file could not be opened. It may be damaged or password-protected.") from e
    if not text.strip():
        hint = " It looks like a scan, so it needs OCR first." if suffix == ".pdf" else ""
        raise ValueError(f"No text found.{hint}")
    return text


def load_documents(docs_dir: str) -> list[dict]:
    """Return [{"source": file name, "text": full text}] for every supported file."""
    folder = Path(docs_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder.resolve()}")

    documents = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
            continue
        try:
            text = read_document(path.name, path.read_bytes())
        except ValueError:
            continue  # skip empty or unreadable files, as long as others load
        documents.append({"source": path.name, "text": text})
    if not documents:
        raise ValueError(f"No .txt, .md, .pdf or .docx files with text found in {folder.resolve()}")
    return documents


def list_documents(docs_dir: str) -> list[dict]:
    """List supported document files with sizes, for the UI document manager."""
    folder = Path(docs_dir)
    if not folder.exists():
        return []
    out = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            out.append({"source": path.name, "size_bytes": path.stat().st_size})
    return out


def save_document(docs_dir: str, filename: str, data: bytes) -> Path:
    """Save an uploaded document into docs_dir safely. Returns the path."""
    name = Path(filename).name  # drop any directory components
    if not name or name in {".", ".."}:
        raise ValueError("Invalid file name")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {Path(name).suffix or '(none)'}. Use .txt, .md, .pdf or .docx")
    if not data:
        raise ValueError(f"{name} is empty")
    folder = Path(docs_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    target.write_bytes(data)
    return target


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list[str]:
    """Pack whole sentences into chunks of about `chunk_size` words.

    Consecutive chunks share roughly `overlap` words so facts that sit on a
    boundary are not lost.
    """
    sentences = [s for s in split_sentences(text) if not s.startswith("#") or word_count(s) > 6]
    sentences = [s.lstrip("#").strip() for s in sentences]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        n = word_count(sentence)
        if current and current_words + n > chunk_size:
            chunks.append(" ".join(current))
            # keep the last few sentences as overlap
            kept: list[str] = []
            kept_words = 0
            for prev in reversed(current):
                if kept_words + word_count(prev) > overlap:
                    break
                kept.insert(0, prev)
                kept_words += word_count(prev)
            current, current_words = kept, kept_words
        current.append(sentence)
        current_words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(documents: list[dict], chunk_size: int = 120, overlap: int = 30) -> list[dict]:
    chunks = []
    for doc in documents:
        for i, text in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            chunks.append({"id": len(chunks), "source": doc["source"], "chunk": i, "text": text})
    return chunks
