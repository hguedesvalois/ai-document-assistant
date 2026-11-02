# 📚 AI Document Assistant

A local-first PDF question-answering app. Upload PDFs, ask questions in any
language, and get answers that cite the exact document and page.

- **Retrieval runs locally** — documents are parsed, chunked, and embedded on
  your machine. Only the few passages retrieved for a question are sent to
  Groq (never the whole PDF).
- **Generation uses Groq's free API** — fast, no GPU required.
- **Every answer is grounded** — the model may only use retrieved passages,
  and it cites them as `[1]`, `[2]`, ...

## How it works

```
PDF ──► pypdf (page text) ──► chunker (800 chars, 120 overlap)
                                   │
                                   ▼
                    fastembed (multilingual MiniLM, ONNX)
                                   │
                                   ▼
                         Chroma (persistent, cosine)
                                   │
question ──► embedding ──► top-4 chunks ──► prompt ──► Groq ──► cited answer
```

1. **Extract** — `pypdf` reads each page and keeps its page number.
2. **Chunk** — pages are split into overlapping windows (~800 chars). Chunks
   carry `source`, `page`, `chunk_index`, and `file_hash`.
3. **Embed** — a multilingual sentence-transformer runs locally via ONNX
   (`fastembed`), so document text is never sent to an embedding API.
4. **Store** — vectors go into a local Chroma database under `data/chroma/`.
5. **Retrieve** — the question is embedded and the 4 nearest chunks are fetched.
6. **Generate** — Groq receives only those chunks plus the question, and must
   answer in the question's language with `[n]` citations.

## Setup

Requires Python 3.11–3.13 (3.14 has incomplete native-wheel support).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then add your Groq key
```

Get a free API key at <https://console.groq.com/keys>.

## Run

```bash
streamlit run app.py
```

Then open <http://localhost:8501>, upload PDFs, and click **Index documents**.

### Index from the command line

```bash
python rag_util.py "data/Lecturas de Español A1-C2.pdf"
python rag_util.py --replace "data/other.pdf"   # re-index after changing chunking
```

Re-running without `--replace` skips unchanged files (detected by SHA-256).

## Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | required for answers |
| `CHAT_MODEL` | `openai/gpt-oss-120b` | Groq generation model |
| `FALLBACK_CHAT_MODEL` | `llama-3.1-8b-instant` | used if the main model is retired |
| `ANSWER_LANGUAGE` | `English` | language of every answer, regardless of document language |
| `EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | local embeddings (~220 MB) |
| `TOP_K` | `4` | passages sent to the model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | chunking window (characters) |
| `TEMPERATURE` / `MAX_TOKENS` | `0.2` / `1024` | generation behaviour |
| `MAX_HISTORY_TURNS` | `2` | chat turns included in the prompt |

Changing `CHUNK_SIZE` requires re-indexing (`--replace` or the checkbox in the UI).
`ANSWER_LANGUAGE` controls the output language: retrieval still works across
languages, but answers are written in the configured language by default.

### Better multilingual retrieval

The default embedding model is small and fast. For noticeably better retrieval,
switch to the multilingual E5 large model (2.2 GB download, still local):

```env
EMBED_MODEL=intfloat/multilingual-e5-large
```

Then delete `data/chroma/` and re-index — vectors from different models are not
compatible.

## Project layout

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit UI only |
| `rag_util.py` | extraction, chunking, embeddings, Chroma, retrieval, Groq streaming |
| `config.py` | `.env`-driven settings |
| `prompts.py` | system prompt and prompt assembly |
| `tests/` | chunking, metadata, and prompt tests |
| `data/uploads/` | stored PDFs (gitignored) |
| `data/chroma/` | vector database (gitignored) |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Known limits

- **Scanned PDFs are rejected** — there is no OCR. The app tells you when a PDF
  has no text layer.
- **Free-tier rate limits** — Groq's free tier is roughly 30 requests/min and
  8k tokens/min. Chunks are kept small (`TOP_K=4`) and the UI retries
  transient errors, but heavy use can still hit limits.
- **Single-user, single collection** — no authentication or per-user isolation.
- **Retrieval quality** depends on the PDF's text layer and the embedding model;
  tables, figures, and complex layouts may extract poorly.
