"""Streamlit front-end.

This file only handles user interaction and rendering. All document/RAG logic
lives in rag_util.py so it can be tested and reused outside Streamlit.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import streamlit as st

import rag_util
from config import settings
from prompts import NO_CONTEXT_ANSWER

MAX_PREVIEW_CHARS = 350

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w.\- ]+", "_", name).strip().replace(" ", "_")
    return cleaned or "document.pdf"


def store_upload(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    """Persist an uploaded file under data/uploads/ with a content-addressed name."""
    digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:12]
    settings.ensure_dirs()
    path = settings.upload_dir / f"{digest}_{safe_filename(uploaded_file.name)}"
    if not path.exists():
        path.write_bytes(uploaded_file.getvalue())
    return path


def remove_stored_file(file_hash: str) -> None:
    for path in settings.upload_dir.glob(f"{file_hash[:12]}_*"):
        path.unlink(missing_ok=True)


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sources(sources: list[rag_util.RetrievedChunk]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for number, source in enumerate(sources, start=1):
            location = f" — page {source.page}" if source.page is not None else ""
            st.markdown(f"**[{number}] {source.source}**{location}")
            st.caption(f"relevance {source.similarity:.2f}")
            preview = source.text.replace("\n", " ")
            if len(preview) > MAX_PREVIEW_CHARS:
                preview = preview[:MAX_PREVIEW_CHARS].rstrip() + "…"
            st.markdown(f"> {preview}")
            if number < len(sources):
                st.divider()


def reset_chat() -> None:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar: configuration, upload, index, documents
# ---------------------------------------------------------------------------


init_state()

with st.sidebar:
    st.header("📚 Documents")

    if settings.is_groq_configured:
        st.success(f"Groq ready · {settings.chat_model}")
    else:
        st.warning(
            "GROQ_API_KEY is missing. Add it to `.env` and restart to enable answers."
        )

    uploaded = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs. Scanned documents need OCR and are not supported yet.",
    )
    replace = st.checkbox("Re-index files that are already indexed", value=False)

    if uploaded and st.button("Index documents", type="primary", use_container_width=True):
        with st.status("Indexing…", expanded=True) as status:
            for file in uploaded:
                st.write(f"Reading **{file.name}**…")
                try:
                    path = store_upload(file)
                    result = rag_util.index_pdf(path, replace=replace)
                    if result.skipped:
                        st.write(f"↩️ Already indexed: {result.source}")
                    else:
                        st.write(
                            f"✅ {result.source}: {result.pages} pages → "
                            f"{result.chunks} chunks"
                        )
                except rag_util.RAGError as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001 - keep the UI alive
                    st.error(f"{file.name}: unexpected error — {exc}")
                    status.update(label="Indexing finished with errors", state="error")
            status.update(label="Indexing finished", state="complete")
        st.rerun()

    st.divider()

    documents = rag_util.list_documents()
    if documents:
        st.caption(f"{len(documents)} document(s) · {rag_util.count_chunks()} chunks")
        for doc in documents:
            page_count = len(doc.pages)
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"**{doc.source}**")
                st.caption(f"{doc.chunks} chunks · {page_count} pages")
            with right:
                if st.button("🗑", key=f"delete-{doc.file_hash}", help="Delete document"):
                    removed = rag_util.delete_document(doc.file_hash)
                    remove_stored_file(doc.file_hash)
                    reset_chat()
                    st.toast(f"Deleted {removed} chunks from {doc.source}")
                    st.rerun()
            st.divider()
    else:
        st.info("No documents indexed yet. Upload a PDF above to get started.")

    st.divider()
    with st.expander("How it works"):
        st.markdown(
            f"""
1. **Extract** text from each PDF page.
2. **Chunk** pages into ~{settings.chunk_size}-character pieces
   ({settings.chunk_overlap} overlap) and keep the page number.
3. **Embed** chunks locally with `{settings.embed_model}`.
4. **Retrieve** the {settings.top_k} closest chunks for your question.
5. **Answer** with Groq (`{settings.chat_model}`), citing `[n]` sources, in
   {settings.answer_language}.

Your PDFs stay on this machine. Only the retrieved passages for a question are
sent to Groq — never the whole document.
            """
        )
        if st.button("Clear chat", use_container_width=True):
            reset_chat()
            st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------


st.title("📚 AI Document Assistant")
st.caption("Ask questions about your PDFs. Answers are grounded in the documents and cited.")

documents = rag_util.list_documents()
has_documents = bool(documents)

if not has_documents:
    st.info(
        "👈 Upload one or more PDFs in the sidebar and click **Index documents**, "
        "then ask a question here."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

question = st.chat_input(
    "Ask something about your documents…",
    disabled=not has_documents or not settings.is_groq_configured,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources: list[rag_util.RetrievedChunk] = []
        try:
            with st.spinner("Searching the documents…"):
                sources = rag_util.retrieve(question)

            if not sources:
                answer = NO_CONTEXT_ANSWER
                st.markdown(answer)
            else:
                # History excludes the current question, which is added by
                # the prompt builder together with the retrieved context.
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                answer = st.write_stream(
                    rag_util.stream_answer(question, sources, history)
                )

        except rag_util.RAGError as exc:
            answer = f"⚠️ {exc}"
            st.error(answer)
        except Exception as exc:  # noqa: BLE001 - surface a readable message
            answer = "⚠️ Something went wrong while answering. Please try again."
            st.error(f"{answer}\n\n`{exc}`")

        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
