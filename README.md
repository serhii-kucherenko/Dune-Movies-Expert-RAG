# Dune Movie Script Expert

A minimal Retrieval-Augmented Generation (RAG) example that scrapes Dune movie scripts from IMSDb, splits them into chunks, stores embeddings in a local Qdrant vector store, and answers questions using a chat model constrained to script content only.

---

## Features

- Scrapes **Dune: Part One**, **Dune (1984)**, and **Dune: Part Two** (when available) from IMSDb
- Splits scripts into scene-aware chunks using screenplay separators (`INT.`, `EXT.`)
- Stores and indexes embeddings in a local Qdrant collection
- Uses OpenAI embeddings + chat model to answer queries using only script context

---

## Quickstart

### Prerequisites

- **Python 3.12+**
- An OpenAI API key (`OPENAI_API_KEY` in your environment)

### Install

Using `uv` (recommended):

```bash
uv sync
uv run main.py
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python main.py
```

### Run

On first run the app downloads scripts, chunks them, embeds them, and writes to `./qdrant_db`. This can take a minute.

```
--- The Dune Movie Expert is ready to answer your questions ---
```

Example questions:

- `What is the spice melange used for?`
- `Who is Paul Atreides?`
- `What does Muad'Dib mean in the script?`

Type `exit` or `quit` to stop.

---

## Configuration

| Setting | Default | Purpose |
|---------|---------|---------|
| `PERSIST_PATH` | `./qdrant_db` | Local Qdrant storage |
| `COLLECTION_NAME` | `dune-scripts` | Vector collection name |
| Embeddings | `text-embedding-3-small` | OpenAI embedding model |
| Chat model | `gpt-4o` | Answer generation |

Edit `DUNE_SCRIPTS` in `main.py` to add or remove scripts. Delete `./qdrant_db` to re-index from scratch.

---

## RAG pipeline (stages in `main.py`)

1. **Load** — scrape raw script HTML from IMSDb
2. **Chunk** — split into overlapping, scene-aware pieces
3. **Embed & store** — vectorize chunks and persist in Qdrant
4. **Retrieve** — fetch top-k relevant excerpts for each question
5. **Generate** — LLM answers using retrieved context only

---

## Notes

- Scripts are scraped from public IMSDb pages — respect the source terms of service.
- If an answer is not in the ingested scripts, the assistant replies: *"There is no information about this in the Dune scripts."*
- **Dune: Part Two** is skipped automatically until IMSDb publishes the script.
