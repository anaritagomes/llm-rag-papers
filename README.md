# LLM RAG Papers

A fully local, private Retrieval-Augmented Generation (RAG) pipeline for querying AI research papers in plain English. No cloud, no API costs — everything runs on your machine.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Papers Included](#papers-included)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Example Queries](#example-queries)
- [Adding New Papers](#adding-new-papers)
- [Troubleshooting](#troubleshooting)

---

## Overview

Instead of training a model on your documents, this project uses RAG:

1. **Ingest** — PDFs are chunked and converted into vectors, stored in a local ChromaDB database
2. **Query** — your question is embedded, the most relevant chunks are retrieved, and a local LLM answers using those chunks as context

The LLM never sees the full papers — only the most relevant excerpts, keeping responses grounded and fast.

---

## How It Works

```
─── INGEST (run once) ──────────────────────────────────────────
papers/*.pdf → pages → 500-char chunks → vectors → ChromaDB (./db)

─── QUERY (run each time) ──────────────────────────────────────
Your question
    → embed question
    → search ChromaDB for top 4 most relevant chunks
    → insert chunks into prompt template
    → send to local LLM via LM Studio
    → print answer + source papers
```

### Key design decisions

| Decision | Value | Reason |
|---|---|---|
| Chunk size | 500 characters | Small enough to be precise, large enough for context |
| Chunk overlap | 50 characters | Prevents answers being split across chunk boundaries |
| Top-k retrieval | 4 chunks | Enough context without overloading the prompt |
| Temperature | 0.2 | Low randomness — keeps answers factual and grounded |
| Embedding model | `all-MiniLM-L6-v2` | Fast, lightweight, runs fully locally |

---

## Papers Included

| Paper | Authors | Year |
|---|---|---|
| [Attention Is All You Need](papers/NIPS-2017-attention-is-all-you-need-Paper.pdf) | Vaswani et al. | 2017 |
| [Language Models Are Few-Shot Learners (GPT-3)](papers/NeurIPS-2020-language-models-are-few-shot-learners-Paper.pdf) | Brown et al. | 2020 |
| [Retrieval-Augmented Generation (RAG)](papers/NeurIPS-2020-retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks-Paper.pdf) | Lewis et al. | 2020 |
| [Chain-of-Thought Prompting](papers/6447_chain_of_thought_prompting_eli.pdf) | Wei et al. | 2022 |
| [Sequence to Sequence Learning](papers/sequence_to_sequence_models_sutskever.pdf) | Sutskever et al. | 2014 |

---

## Project Structure

```
llm-rag-papers/
├── papers/               # PDF research papers
├── db/                   # ChromaDB vector store (auto-generated, not committed)
├── ingest.py             # Step 1: process PDFs into ChromaDB
├── query.py              # Step 2: interactive Q&A CLI
├── requirements.txt      # Python dependencies
├── .env                  # Local config — LM Studio URL and model name (not committed)
└── .gitignore
```

---

## Prerequisites

- **Python 3.10+**
- **[LM Studio](https://lmstudio.ai/)** — runs the LLM locally
- A downloaded GGUF model in LM Studio (e.g. `DeepSeek-R1-Distill-Llama-8B` or `Meta-Llama-3.1-8B-Instruct`)
- **Microsoft C++ Build Tools** (Windows only) — required to build `chroma-hnswlib`
  - Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
  - Install the **"Desktop development with C++"** workload

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/anaritagomes/llm-rag-papers.git
cd llm-rag-papers
```

**2. Create and activate a virtual environment** *(recommended)*

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

> **Windows note:** If `chromadb` fails to build, install a newer version that ships pre-built binaries:
> ```bash
> pip install "chromadb>=0.6.0"
> pip install -r requirements.txt
> ```

---

## Configuration

Create a `.env` file in the project root (never commit this file):

```env
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_API_KEY=lm-studio
MODEL_NAME=lmstudio-community/DeepSeek-R1-Distill-Llama-8B-GGUF
```

| Variable | Description |
|---|---|
| `LM_STUDIO_BASE_URL` | LM Studio local server URL — default is `http://localhost:1234/v1` |
| `LM_STUDIO_API_KEY` | Any string — LM Studio doesn't validate this, but it must be set |
| `MODEL_NAME` | Exact model identifier as shown in LM Studio |

---

## Usage

### Step 1 — Start LM Studio

1. Open **LM Studio**
2. Go to **My Models** → find your model → click **Load**
3. Go to the **Local Server** tab (`↔` icon) → click **Start Server**

### Step 2 — Ingest the papers

Run this once to process the PDFs and build the vector database:

```bash
python ingest.py
```

Expected output:
```
Loading: 6447_chain_of_thought_prompting_eli.pdf
Loading: NeurIPS-2020-language-models-are-few-shot-learners-Paper.pdf
...
Split into 607 chunks.
Stored 607 chunks in ChromaDB at ./db
```

> Re-run `ingest.py` any time you add new papers to `papers/`.

### Step 3 — Query the papers

```bash
python query.py
```

Expected output:
```
RAG over LLM Papers — ask anything. Type 'exit' to quit.

You:
```

Type your question and press Enter. Type `exit` or `quit` to stop.

---

## Example Queries

```
You: What is the attention mechanism?
You: How does RAG retrieve relevant documents?
You: What were GPT-3's few-shot learning results?
You: What is chain-of-thought prompting and why does it help?
You: How does the encoder-decoder architecture work in seq2seq?
```

Example output:
```
You: What is the attention mechanism?

Answer: The attention mechanism allows the model to weigh the relevance of
each input token when producing each output token. Rather than compressing
the entire input into a fixed-length vector, attention computes a weighted
sum over all encoder hidden states...

Sources: NIPS-2017-attention-is-all-you-need-Paper.pdf
```

---

## Adding New Papers

1. Copy the PDF into the `papers/` folder
2. Re-run ingest:

```bash
python ingest.py
```

That's it — the new paper's chunks are added to the existing database and immediately queryable.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'langchain_community'`**
- Dependencies are not installed. Run `pip install -r requirements.txt`.
- If using VS Code, make sure the correct Python interpreter is selected (`Ctrl+Shift+P` → `Python: Select Interpreter`).

**`Failed building wheel for chroma-hnswlib`** (Windows)
- Install Microsoft C++ Build Tools, or bypass with:
  ```bash
  pip install "chromadb>=0.6.0"
  ```

**`Connection refused` when running `query.py`**
- LM Studio is not running or the server is not started.
- Check that the server is on port `1234` (shown in LM Studio's Local Server tab).

**Answers are vague or wrong**
- The retrieved chunks may not contain the answer. Try rephrasing the question.
- Increase `k` in `query.py:36` from `4` to `6` or `8` to retrieve more context.

**Unresolved imports in VS Code**
- Select the correct interpreter: `Ctrl+Shift+P` → `Python: Select Interpreter` → choose the environment where you installed the packages.
