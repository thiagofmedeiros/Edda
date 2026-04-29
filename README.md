# Setup Guide — Laparoscopic Cholecystectomy Surgical Assistant

## Requirements

- Python 3.12
- NVIDIA GPU (RTX 3090 recommended, 24 GB VRAM)
- CUDA 13
- Windows 11

## Model setup (one-time)

```bash
# Text generation (~7.5 GB VRAM)
ollama pull mistral-nemo:12b-instruct-2407-q4_K_M

# VLM for image description (~9 GB VRAM -- ingest only)
ollama pull llava:13b-v1.6-vicuna-q4_K_M

# Dense embeddings (~270 MB)
ollama pull nomic-embed-text
```

## Quick start

```bash
# 1. Install Python deps
pip install -r requirements.txt

# 2. Install Poppler (PDF text + rasterisation)
winget install -e --id oschwartz10612.Poppler
#    Verify: pdftotext --version

# 3. Drop documents into docs/  (PDF, video, etc.)

# 4. Ingest documents
python src/ingest.py

# 5. Build ChromaDB index
python src/build_index.py

# 6. Run
python cli.py
```

## Ingest options

```bash
python src/ingest.py               # full pipeline (recommended)
python src/ingest.py --force       # reprocess everything
```

## What ingestion produces

Each document goes through four stages:

**1. PDF parsing** — pdfplumber extracts text column-by-column (detects two-column
layout by word position geometry), then falls back to pdftotext → pdfminer → pypdf.
Each page is split into paragraphs at blank-line boundaries.

**2. VLM description** — each page is rasterised and described by LLaVA 13b,
producing figure chunks searchable by content.

**3. Video transcription** — faster-whisper (Whisper medium, CPU by default)
transcribes audio; ffmpeg extracts scene-detected keyframes.

**4. Proposition decomposition** — the LLM decomposes each text paragraph
into atomic factual claims, producing denser, more targeted search units.

**Corpus (after full ingest):** ~1,152 chunks across SAGES guideline, ERAS
booklet, AME operative technique article, and AME video.

## File structure

```
surgical-v2/
├── cli_lc.py                <- main entrypoint (interactive + single-question)
├── requirements.txt
├── README.md
├── docs/                    <- drop source documents here
├── src/
│   ├── agent_lc.py          <- agent (Plan -> Act -> Reason)
│   ├── config.py            <- all settings (model, retrieval, chunking)
│   ├── llm_backend.py       <- Ollama backend (embeddings)
│   ├── ingest.py            <- multi-modal ingestion pipeline
│   ├── autodiscover.py      <- auto-discovers docs/ folder
│   ├── build_index.py       <- builds ChromaDB embedding index
│   ├── retriever.py         <- ChromaDB dense retrieval + type boosting
│   └── pubmed.py            <- NCBI E-utilities live search
└── data/
    ├── chunks.json          <- ingested chunks (text + metadata)
    └── chroma/              <- ChromaDB vector store
```

## How it works

The agent uses a three-phase Plan → Act → Reason loop:

- **Plan** — `ChatOllama` classifies the question and selects tools (JSON output)
- **Act** — runs `retrieve_chunks` (ChromaDB semantic search) and optionally `search_pubmed` (live NCBI query) using
  LangChain `@tool` decorated functions
- **Reason** — `ChatOllama` synthesises an answer using only the retrieved evidence via `SystemMessage` + `HumanMessage`
  prompt

## Components

| Component    | Technology                          |
|--------------|-------------------------------------|
| LLM          | ChatOllama (langchain-ollama)       |
| Embeddings   | OllamaEmbeddings via llm_backend.py |
| Vector store | Chroma (langchain-chroma)           |
| Tools        | @tool decorator (langchain-core)    |

## Configuration

Edit `src/config.py` to change models or retrieval parameters:

```python
OLLAMA_MODEL = "mistral-nemo:12b-instruct-2407-q4_K_M"  # answer model
OLLAMA_VLM = "llava:13b-v1.6-vicuna-q4_K_M"  # vision model (ingest only)
OLLAMA_EMBED = "nomic-embed-text"  # embedding model
TOP_K_FINAL = 15  # retrieved chunks per query
```
