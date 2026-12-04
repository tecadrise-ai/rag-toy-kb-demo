<h1 align="center">Aurora Toy RAG</h1>

<p align="center">
  <b>A small two-stage retrieval-augmented generation demo on a fake B2B helpdesk.</b><br>
  Local embeddings, a Chroma vector store, policy-then-playbook retrieval, and an optional grounded LLM answer.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="ChromaDB" src="https://img.shields.io/badge/vector%20store-Chroma-orange">
  <img alt="sentence-transformers" src="https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-yellow">
  <img alt="Runs locally" src="https://img.shields.io/badge/embeddings-local-brightgreen">
</p>

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Data](#data)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [License](#license)

## Overview

A learning and portfolio demo of **two-stage RAG**. The knowledge base is **100% fictional**: the helpdesk of **Aurora Bean Roasters**, a made-up B2B coffee wholesaler. It is not related to any client project.

A support agent asks a question in plain words. The demo first finds the relevant **policies** (shipping, returns, billing and so on), then uses the question plus those policies to find the matching **playbook** (a troubleshooting script). Optionally an LLM drafts a short answer that uses **only** the retrieved text.

## Features

- **Two-stage retrieval:** policies first, then playbooks steered by the question plus the top policies
- **Fully local embeddings** with `sentence-transformers` (`all-MiniLM-L6-v2`), no API key needed for search
- **Persistent Chroma** vector store on disk, with cosine distance
- **Optional grounded answer** through the OpenAI chat API, instructed to say when the knowledge base does not cover something
- **Interactive or single-shot CLI**, with a `--debug` view of every retrieved chunk and its distance

## How it works

```mermaid
flowchart LR
    Q["User question"] --> S1["Stage 1<br/>vector search: policies"]
    S1 -- "top 3 policies" --> M["Question + policy text"]
    Q --> M
    M --> S2["Stage 2<br/>vector search: playbooks"]
    S2 -- "top 3 playbooks" --> OUT["Retrieved context"]
    OUT --> L{"--llm?"}
    L -- no --> R["Print matches"]
    L -- yes --> A["answer_llm<br/>uses only retrieved chunks"]
```

Why two stages: a short question rarely uses the same words as a playbook. Adding the matching policy text to the query gives the second search more of the domain's vocabulary to match on.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Embeddings | `sentence-transformers`, `all-MiniLM-L6-v2` (local) |
| Vector store | ChromaDB `PersistentClient` (`.chroma_data/`) |
| LLM (optional) | OpenAI Chat Completions over `httpx`, default `gpt-4o-mini`, temperature 0.2 |
| Config | `python-dotenv` |

## Getting started

### Requirements

- Python 3.10 or newer
- An OpenAI API key only if you want the `--llm` answer

### Install

```bash
git clone https://github.com/tecadrise-ai/rag-toy-kb-demo.git
cd rag-toy-kb-demo
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/ingest.py            # builds the vector store
```

## Usage

```bash
python main.py                                   # interactive, type 'exit' to quit
python main.py "customer says the shipment is late"
python main.py "the pallet arrived but we did not order a lift gate" --debug
python main.py "customer wants to return unopened bags from last week" --llm
```

| Flag | What it does |
|---|---|
| `--debug` | Prints every retrieved policy and playbook with its distance |
| `--llm` | Drafts a short answer from the retrieved chunks (needs `OPENAI_API_KEY`) |

## Data

| File | Content |
|---|---|
| `data/policies.json` | 7 policy excerpts: lead times, cold chain, returns, net terms, cupping disputes, PII, pallets |
| `data/playbooks.json` | 6 troubleshooting playbooks, one per common ticket |
| `.chroma_data/` | Generated vector store (git-ignored) |

Each policy has `id`, `title`, `category` and `text`; each playbook has `id`, `title`, `scenario` and `text`. Replace them with your own content to reuse the pipeline.

## Project structure

```text
rag-toy-kb-demo/
├── main.py              # CLI: interactive or single question, --debug, --llm
├── src/
│   ├── ingest.py        # embeds the JSON data into Chroma
│   ├── query_rag.py     # two-stage search
│   ├── llm.py           # optional grounded answer (OpenAI)
│   └── load_env.py      # .env loading and settings
├── data/                # synthetic policies and playbooks
├── requirements.txt
└── .env.example
```

## Configuration

Copy `.env.example` to `.env` (git-ignored) and set:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | empty | Enables `--llm`; leave empty for retrieval only |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model for the drafted answer |

Never commit `.env`, real API keys, customer data or internal URLs.

## Limitations

This is a teaching demo, not a production system. It has a tiny fixed dataset, no reranking, no retrieval evaluation (hit@k, recall), no tests and no citation check on the drafted answer.

## License

Free to use for learning and as a template. No license file is included yet.
