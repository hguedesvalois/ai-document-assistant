"""Core RAG logic: PDF extraction, chunking, embeddings, vector search, and
grounded generation.

The module is intentionally framework-free (no LangChain/LlamaIndex). Every
step is a small function you can read, test, and replace.

Flow:
    PDF -> pages -> chunks (+ metadata) -> embeddings -> Chroma
    question -> embedding -> top-k chunks -> prompt -> Groq -> cited answer
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import Settings, get_settings
from prompts import NO_CONTEXT_ANSWER, build_system_prompt, build_user_prompt

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RAGError(Exception):
    """Base error that is safe to show to the user."""


class EmptyDocumentError(RAGError):
    """The PDF has no extractable text (probably a scan without OCR)."""


class MissingAPIKeyError(RAGError):
    """GROQ_API_KEY is missing or rejected."""


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based page number
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IndexResult:
    source: str
    file_hash: str
    pages: int
    chunks: int
    skipped: bool
    path: Path


@dataclass(frozen=True)
class DocumentInfo:
    source: str
    file_hash: str
    chunks: int
    pages: tuple[int, ...]


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int | None
    chunk_index: int
    distance: float

    @property
    def similarity(self) -> float:
        """Cosine distance -> a 0..1 relevance score for display."""
        return max(0.0, min(1.0, 1.0 - self.distance))


# ---------------------------------------------------------------------------
# Text extraction and chunking
# ---------------------------------------------------------------------------

_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_TRAILING_SPACES_RE = re.compile(r" +\n")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize PDF whitespace without destroying paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = _SPACES_RE.sub(" ", text)
    text = _TRAILING_SPACES_RE.sub("\n", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[PageText]:
    """Extract text page by page. Page numbers are 1-based for humans."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # pypdf raises various errors
            raise RAGError("This PDF is password-protected and cannot be read.") from exc

    pages: list[PageText] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one broken page should not kill the doc
            raw = ""
        pages.append(PageText(page=number, text=clean_text(raw)))
    return pages


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping windows, preferring natural boundaries.

    Characters are used instead of tokens because it works the same for every
    language and needs no tokenizer. The window is cut at the last paragraph,
    line, sentence, or space in its second half when possible.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = clean_text(text)
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            window = text[start:end]
            minimum = chunk_size // 2
            # Prefer the strongest boundary available in the second half of
            # the window: paragraph > line > sentence > clause > word.
            for separator in ("\n\n", "\n", ". ", "; ", ", ", " "):
                cut = window.rfind(separator)
                if cut >= minimum:
                    end = start + cut + len(separator)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def file_sha256(path: str | Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def make_chunks(
    pages: Sequence[PageText],
    source: str,
    file_hash: str,
    *,
    chunk_size: int,
    overlap: int,
    min_chunk_chars: int = 40,
) -> list[Chunk]:
    """Chunk every page and attach the metadata needed for citations."""
    chunks: list[Chunk] = []
    index = 0

    for page in pages:
        pieces = chunk_text(page.text, chunk_size, overlap)

        # Merge a tiny trailing fragment into its predecessor instead of
        # storing a nearly useless chunk.
        if len(pieces) > 1 and len(pieces[-1]) < min_chunk_chars:
            pieces[-2] = f"{pieces[-2]} {pieces[-1]}".strip()
            pieces.pop()

        for position, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{file_hash[:12]}-p{page.page}-c{index}",
                    text=piece,
                    metadata={
                        "source": source,
                        "file_hash": file_hash,
                        "page": page.page,
                        "chunk_index": index,
                        "chunk_in_page": position,
                    },
                )
            )
            index += 1

    return chunks


# ---------------------------------------------------------------------------
# Embeddings (local, via fastembed / ONNX; no PyTorch)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def get_embedder(model_name: str) -> Any:
    """Load the embedding model once per process; the first call downloads it."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


def _uses_e5_prefixes(model_name: str) -> bool:
    return "e5" in model_name.lower()


def embed_documents(texts: Sequence[str], config: Settings | None = None) -> list[list[float]]:
    cfg = config or get_settings()
    if not texts:
        return []

    model = get_embedder(cfg.embed_model)
    if _uses_e5_prefixes(cfg.embed_model) and hasattr(model, "passage_embed"):
        vectors = model.passage_embed(list(texts))
    else:
        vectors = model.embed(list(texts))
    return [vector.tolist() for vector in vectors]


def embed_query(text: str, config: Settings | None = None) -> list[float]:
    cfg = config or get_settings()
    model = get_embedder(cfg.embed_model)
    if _uses_e5_prefixes(cfg.embed_model) and hasattr(model, "query_embed"):
        vectors = model.query_embed([text])
    else:
        vectors = model.embed([text])
    return next(iter(vectors)).tolist()


# ---------------------------------------------------------------------------
# Chroma vector store
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_chroma_client() -> Any:
    import chromadb

    cfg = get_settings()
    cfg.ensure_dirs()
    return chromadb.PersistentClient(path=str(cfg.chroma_dir))


@lru_cache(maxsize=1)
def get_collection() -> Any:
    """One persistent collection shared by the whole app."""
    client = get_chroma_client()
    cfg = get_settings()
    return client.get_or_create_collection(
        name=cfg.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


_ADD_BATCH_SIZE = 128


def _add_chunks(collection: Any, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
    for start in range(0, len(chunks), _ADD_BATCH_SIZE):
        batch = chunks[start : start + _ADD_BATCH_SIZE]
        collection.add(
            ids=[chunk.id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=[list(vector) for vector in vectors[start : start + _ADD_BATCH_SIZE]],
        )


def index_pdf(
    pdf_path: str | Path,
    *,
    replace: bool = False,
    config: Settings | None = None,
) -> IndexResult:
    """Extract, chunk, embed, and store one PDF.

    Indexing is idempotent: the file hash is stored with every chunk, so an
    unchanged file is skipped instead of duplicated. `replace=True` re-indexes
    the file (useful after changing chunk settings).
    """
    cfg = config or get_settings()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    digest = file_sha256(path)
    collection = get_collection()

    existing = collection.get(where={"file_hash": digest}, include=["metadatas"], limit=1)
    if existing["ids"] and not replace:
        return IndexResult(
            source=path.name,
            file_hash=digest,
            pages=0,
            chunks=0,
            skipped=True,
            path=path,
        )

    if existing["ids"] and replace:
        collection.delete(where={"file_hash": digest})

    pages = extract_pages(path)
    if not any(page.text for page in pages):
        raise EmptyDocumentError(
            f"No extractable text found in “{path.name}”. "
            "It is probably a scanned PDF; OCR is not supported yet."
        )

    chunks = make_chunks(
        pages,
        source=path.name,
        file_hash=digest,
        chunk_size=cfg.chunk_size,
        overlap=cfg.chunk_overlap,
        min_chunk_chars=cfg.min_chunk_chars,
    )
    vectors = embed_documents([chunk.text for chunk in chunks], cfg)
    _add_chunks(collection, chunks, vectors)

    return IndexResult(
        source=path.name,
        file_hash=digest,
        pages=len(pages),
        chunks=len(chunks),
        skipped=False,
        path=path,
    )


def list_documents() -> list[DocumentInfo]:
    """Aggregate stored chunks into one entry per indexed PDF."""
    collection = get_collection()
    data = collection.get(include=["metadatas"])

    grouped: dict[str, dict[str, Any]] = {}
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        key = str(meta.get("file_hash", meta.get("source", "unknown")))
        entry = grouped.setdefault(
            key,
            {
                "source": str(meta.get("source", "unknown")),
                "file_hash": key,
                "chunks": 0,
                "pages": set(),
            },
        )
        entry["chunks"] += 1
        if meta.get("page") is not None:
            entry["pages"].add(int(meta["page"]))

    documents = [
        DocumentInfo(
            source=entry["source"],
            file_hash=entry["file_hash"],
            chunks=entry["chunks"],
            pages=tuple(sorted(entry["pages"])),
        )
        for entry in grouped.values()
    ]
    return sorted(documents, key=lambda doc: doc.source.lower())


def delete_document(file_hash: str) -> int:
    """Remove every chunk belonging to a file. Returns the number deleted."""
    collection = get_collection()
    found = collection.get(where={"file_hash": file_hash}, include=["metadatas"])
    count = len(found["ids"])
    if count:
        collection.delete(where={"file_hash": file_hash})
    return count


def count_chunks() -> int:
    return get_collection().count()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieve(
    question: str,
    *,
    k: int | None = None,
    source: str | None = None,
    config: Settings | None = None,
) -> list[RetrievedChunk]:
    """Return the k chunks whose embeddings are closest to the question."""
    cfg = config or get_settings()
    k = k or cfg.top_k
    if count_chunks() == 0 or not question.strip():
        return []

    collection = get_collection()
    result = collection.query(
        query_embeddings=[embed_query(question, cfg)],
        n_results=k,
        where={"source": source} if source else None,
        include=["documents", "metadatas", "distances"],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    chunks: list[RetrievedChunk] = []
    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        chunks.append(
            RetrievedChunk(
                text=text,
                source=str(meta.get("source", "unknown")),
                page=int(meta["page"]) if meta.get("page") is not None else None,
                chunk_index=int(meta.get("chunk_index", 0)),
                distance=float(distance),
            )
        )
    return chunks


def build_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Number the passages so the model can cite them as [1], [2], ..."""
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        location = f", page {chunk.page}" if chunk.page is not None else ""
        parts.append(f"[{number}] {chunk.source}{location}\n{chunk.text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Generation (Groq, OpenAI-compatible API)
# ---------------------------------------------------------------------------


def get_llm_client(config: Settings | None = None) -> Any:
    cfg = config or get_settings()
    if not cfg.is_groq_configured:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Add it to .env (https://console.groq.com/keys) "
            "and restart the app."
        )

    from openai import OpenAI

    return OpenAI(
        api_key=cfg.groq_api_key,
        base_url=cfg.groq_base_url,
        timeout=cfg.request_timeout,
    )


def build_messages(
    question: str,
    context: str,
    history: Sequence[dict[str, str]] | None = None,
    *,
    config: Settings | None = None,
) -> list[dict[str, str]]:
    """System rules + a little chat history + context/question."""
    cfg = config or get_settings()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_system_prompt(cfg.answer_language)}
    ]

    recent = list(history or [])[-cfg.max_history_turns * 2 :]
    for message in recent:
        role = message.get("role")
        content = (message.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1500]})

    messages.append({"role": "user", "content": build_user_prompt(question, context)})
    return messages


def _retryable(exc: Exception) -> bool:
    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )
    except ImportError:  # pragma: no cover - openai is a hard dependency
        return False

    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)):
        return True
    status = getattr(exc, "status_code", None)
    return status in {429, 500, 502, 503, 504}


def _model_unavailable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return status in {400, 404, 422}


def stream_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    history: Sequence[dict[str, str]] | None = None,
    *,
    config: Settings | None = None,
) -> Iterator[str]:
    """Yield the answer token by token. Retries transient failures and falls
    back to a second model if the first one is retired or rejected."""
    cfg = config or get_settings()

    if not chunks:
        yield NO_CONTEXT_ANSWER
        return

    from openai import APIStatusError, AuthenticationError

    client = get_llm_client(cfg)
    messages = build_messages(question, build_context(chunks), history, config=cfg)

    models = [cfg.chat_model]
    if cfg.fallback_chat_model and cfg.fallback_chat_model != cfg.chat_model:
        models.append(cfg.fallback_chat_model)

    last_error: Exception | None = None

    for model in models:
        for attempt in range(3):
            started = False
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    stream=True,
                )
                for event in stream:
                    if not event.choices:
                        continue
                    delta = event.choices[0].delta.content
                    if delta:
                        started = True
                        yield delta
                return

            except AuthenticationError as exc:
                raise MissingAPIKeyError(
                    "Groq rejected the API key. Check GROQ_API_KEY in .env."
                ) from exc

            except Exception as exc:
                if isinstance(exc, APIStatusError):
                    last_error = exc
                else:
                    last_error = exc

                if started:
                    raise RAGError(
                        "The answer was interrupted. Please try again."
                    ) from exc

                if _model_unavailable(exc):
                    break  # try the fallback model

                if _retryable(exc) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue

                raise RAGError(
                    "Could not reach Groq. Check your connection or the free-tier "
                    "rate limit, then try again."
                ) from exc

    raise RAGError(
        f"Groq did not accept the model “{cfg.chat_model}” or its fallback. "
        "Update CHAT_MODEL in .env."
    ) from last_error


def answer_question(
    question: str,
    chunks: Sequence[RetrievedChunk],
    history: Sequence[dict[str, str]] | None = None,
    *,
    config: Settings | None = None,
) -> str:
    """Non-streaming convenience wrapper (CLI/tests)."""
    return "".join(stream_answer(question, chunks, history, config=config))


# ---------------------------------------------------------------------------
# CLI: index a PDF without the web UI
# ---------------------------------------------------------------------------


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs into the local vector store.")
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF files to index")
    parser.add_argument("--replace", action="store_true", help="re-index even if unchanged")
    args = parser.parse_args()

    for pdf in args.pdfs:
        try:
            result = index_pdf(pdf, replace=args.replace)
        except RAGError as exc:
            print(f"[error] {pdf.name}: {exc}")
            continue

        if result.skipped:
            print(f"[skip]  {result.source} (already indexed)")
        else:
            print(f"[ok]    {result.source}: {result.pages} pages, {result.chunks} chunks")

    documents = list_documents()
    print(f"\nStore: {count_chunks()} chunks in {len(documents)} document(s)")
    for doc in documents:
        print(f"  - {doc.source}: {doc.chunks} chunks, pages {doc.pages[:3]}...")


if __name__ == "__main__":
    _cli()
