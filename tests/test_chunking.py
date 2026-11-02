from __future__ import annotations

import pytest

from prompts import build_system_prompt
from rag_util import (
    PageText,
    RetrievedChunk,
    build_context,
    build_messages,
    chunk_text,
    clean_text,
    make_chunks,
)


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("hello\t\tworld\x00\n\n\n\nagain  ") == "hello world\n\nagain"


def test_chunk_text_returns_nothing_for_empty_input() -> None:
    assert chunk_text("   \n\n ", 100, 10) == []


def test_chunk_text_respects_size_and_overlap() -> None:
    text = "abcdefghij" * 30  # 300 chars, no spaces -> hard windows
    chunks = chunk_text(text, chunk_size=100, overlap=20)

    assert len(chunks) == 4
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert chunks[0][-20:] == chunks[1][:20]
    assert "".join(chunks[:3]) == text[:100] + text[80:180] + text[160:260]


def test_chunk_text_prefers_natural_boundaries() -> None:
    text = ("First sentence. " * 10) + ("Second sentence. " * 10)
    chunks = chunk_text(text, chunk_size=80, overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
    # Cuts should land after ". " rather than in the middle of a word.
    assert all(chunk.rstrip().endswith(".") for chunk in chunks[:-1])


def test_invalid_chunk_settings_raise() -> None:
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, overlap=100)


def test_make_chunks_keeps_page_metadata_and_unique_ids() -> None:
    pages = [PageText(page=1, text="alpha beta gamma. " * 8), PageText(page=2, text="delta " * 40)]
    chunks = make_chunks(
        pages, source="book.pdf", file_hash="a" * 64, chunk_size=60, overlap=10
    )

    assert chunks
    assert {chunk.metadata["page"] for chunk in chunks} == {1, 2}
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.metadata["source"] == "book.pdf" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_make_chunks_merges_tiny_trailing_fragment() -> None:
    chunk_size = 50
    # 51 chars would produce a 1-char trailing chunk without the merge rule.
    chunks = make_chunks(
        [PageText(page=1, text="x" * 51)],
        source="tiny.pdf",
        file_hash="b" * 64,
        chunk_size=chunk_size,
        overlap=0,
        min_chunk_chars=10,
    )

    assert len(chunks) == 1
    # The merge inserts a separating space: 50 chars + " " + 1 char.
    assert len(chunks[0].text) == 52


def test_build_context_numbers_passages_and_pages() -> None:
    chunks = [
        RetrievedChunk(text="uno", source="a.pdf", page=2, chunk_index=0, distance=0.1),
        RetrievedChunk(text="dos", source="b.pdf", page=None, chunk_index=4, distance=0.3),
    ]
    context = build_context(chunks)

    assert "[1] a.pdf, page 2\nuno" in context
    assert "[2] b.pdf\ndos" in context


def test_build_messages_trims_history_and_adds_question() -> None:
    history = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "newer question"},
        {"role": "assistant", "content": "newer answer"},
        {"role": "system", "content": "should be ignored"},
    ]
    messages = build_messages("current?", "[1] a.pdf\ncontext", history)

    assert messages[0]["role"] == "system"
    assert messages[-1]["content"].startswith("Context passages:")
    assert "current?" in messages[-1]["content"]
    assert all(message["role"] != "system" for message in messages[1:])


def test_system_prompt_forces_configured_answer_language() -> None:
    prompt = build_system_prompt("English")

    assert "Always answer in English" in prompt
    assert "{answer_language}" not in prompt
    assert "explicitly asks" in prompt


def test_build_messages_includes_english_instruction() -> None:
    messages = build_messages("question", "[1] a.pdf\ncontext")

    assert "Always answer in English" in messages[0]["content"]
