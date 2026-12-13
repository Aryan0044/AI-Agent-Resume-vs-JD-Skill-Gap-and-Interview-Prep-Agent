# Resume vs. JD Skill Gap & Interview Prep Agent

A local-first AI agent built with **Ollama (~4B)**, **LangGraph**, **Model Context Protocol (MCP)**, and **Langfuse** that compares a candidate's resume against a Job Description (JD), computes exact deterministic skill coverage, and generates a tailored Markdown interview prep sheet.

## 1. Problem Statement & Architecture Overview

Hiring managers and candidates spend significant time manually cross-referencing resumes against job descriptions and preparing targeted technical questions. Pure LLM-only approaches often hallucinate percentage scores or get stuck in tool-calling loops on small (~4B) local models.

This project solves both problems using a **Sequential Plan-and-Execute Pipeline** in LangGraph with strict tool capping and deterministic math offloaded to a local FastMCP server:

- **Orchestration Pattern:** Deterministic 3-node LangGraph workflow (`extract_skills → score_gap → generate_questions`) with `recursion_limit=6`.
- **Local LLM & Embeddings:** Ollama `qwen3:4b` (also compatible with `gemma3:4b` or `nemotron-mini`) configured with `num_ctx=8192` + local `nomic-embed-text` via `OllamaEmbeddings`.
- **MCP Integration (≤ 4 Narrowly Typed Tools):**
  1. Official Filesystem MCP Server (`@modelcontextprotocol/server-filesystem` over `data/`) — filtered to `read_file` and `list_directory` (2 tools).
  2. Local FastMCP Server (`src/agent/mcp_server.py`) — exposes `compute_skill_overlap` and `save_prep_sheet` (2 tools).
- **Observability:** Shared Langfuse `CallbackHandler` with `session_id`, environment/stage tags, per-stage latency, token metrics, and versioned prompts mirrored in Langfuse Prompt Management (`src/prompts.py`).

## 2. Repository Structure

```text
Aryan-AI-Agent-Resume-vs-JD-Skill-Gap-and-Interview-Prep-Agent/
├── README.md
├── .env.example
├── pyproject.toml
├── requirements.txt
├── data/
│   ├── resumes/                  # 5 sample Kaggle-style candidate resumes
│   ├── jds/                      # 5 sample target job descriptions
│   ├── sample_queries.json       # Curated resume/JD evaluation pairs
│   └── seed_data.py              # Data & output folder verifier
├── src/
│   ├── config.py                 # Ollama (num_ctx=8192) & Langfuse CallbackHandler setup
│   ├── prompts.py                # Versioned system/guardrail prompts (Langfuse-mirrored)
│   ├── schemas.py                # Pydantic v2 structured output schemas
│   ├── agent/
│   │   ├── mcp_server.py         # Local FastMCP server (compute_skill_overlap, save_prep_sheet)
│   │   └── graph.py              # 3-node LangGraph workflow with recursion_limit=6 & <= 4 MCP tools
│   └── app.py                    # Rich CLI application for live demo
├── eval/
│   ├── dataset.json              # 12 curated test cases with exact ground-truth overlap scores
│   ├── run_eval.py               # Automated Langfuse Dataset + deterministic evaluation runner
│   └── failure_case.md           # Documented failure-to-fix write-up + before/after trace comparison
└── docs/langfuse_traces/         # Exported trace JSON & space for Langfuse dashboard screenshots
```

## 3. One-Command Run Instructions

### Prerequisites
- Python 3.10+
- Node.js / `npx` (for `@modelcontextprotocol/server-filesystem`)
- [Ollama](https://ollama.com/) running locally (`ollama serve`)
- Langfuse account (free Hobby tier or local Docker Compose)

### Setup & Launch

```bash
# 1. Pull the ~4B local LLM and local embedding model
ollama pull qwen3:4b && ollama pull nomic-embed-text

# 2. Create virtual environment and install dependencies
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 3. Configure environment variables (fill in your Langfuse keys in .env)
cp .env.example .env

# 4. Verify sample data and initialize prep sheet output folder
python3 data/seed_data.py

# 5. Launch the live CLI demo (runs all 3 stages via MCP + Ollama + Langfuse)
python3 -m src.app --resume data/resumes/aarav_backend.txt --jd data/jds/senior_backend_engineer.txt
```

Useful CLI flags:
- List sample resumes & JDs: `python3 -m src.app --list`
- Sync versioned prompts to Langfuse: `python3 -m src.app --sync-prompts`
- Run without Node/stdio MCP (local direct fallback): `python3 -m src.app --no-mcp`

## 4. Langfuse Trace & Evaluation Proof Summary

### Run Automated Evaluation

```bash
# Offline deterministic check (verifies exact overlap math & Pydantic schemas on all 12 cases)
python3 -m eval.run_eval --mode deterministic

# Full end-to-end Ollama 4B + MCP + Langfuse Dataset evaluation
python3 -m eval.run_eval --mode full
```

### Proof Artifacts
- **Automated Evaluation Dataset:** 12 curated resume/JD pairs in `eval/dataset.json` covering partial matches, 100% matches, 0% overlap edge cases, and skill alias normalization (`Py` → `Python`, `K8s` → `Kubernetes`, `Postgres` → `PostgreSQL`).
- **Deterministic Pass Rate:** `12/12 (100%)` exact overlap score match and `12/12 (100%)` Pydantic schema validation in deterministic mode.
- **Failure-to-Fix Documentation:** See `eval/failure_case.md` for the documented alias-mismatch & 4B retry-loop failure caught via Langfuse traces and resolved in v1.2.
- **Trace Exports & Screenshots:** See `docs/langfuse_traces/sample_trace_export.json` and `docs/langfuse_traces/README.md` (add your live Langfuse UI screenshots after running `eval/run_eval.py --mode full`).

## 5. Demo Video Link

- **Demo Video:** https://drive.google.com/file/d/1XNWW_3aatg-V0aHgLbsi1ydy_5ioDnOJ/view?usp=sharing
