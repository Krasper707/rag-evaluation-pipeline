---
title: RAG Reliability Lab
sdk: gradio
app_file: app.py
---
# RAG Reliability Lab
**An Evidence-Grounded Indian Regulatory QA System with Automated Reliability Evaluation**

## Overview
Standard RAG demos test 2–3 happy-path queries. **RAG Reliability Lab** builds an end-to-end document intelligence pipeline over **7 real-world Indian regulatory & compliance PDFs** (DPDP Act 2023, DPDP Rules 2025, CERT-In Directions & FAQs 2022, RBI Digital Lending Directions 2025, RBI Digital Payment Authentication Directions 2025, and RBI Integrated Ombudsman Scheme 2026) and systematically benchmarks retrieval, faithfulness, abstention, and latency.

## Architecture

```mermaid
flowchart LR
    A[7 Regulatory PDFs] --> B[PyMuPDF Ingestion<br/>Table + Watermark + Header Cleanup]
    B --> C[Table-Aware Recursive Chunker<br/>327 Chunks]
    C --> D[FAISS Cosine Index<br/>BAAI/bge-small-en-v1.5]
    C --> E[BM25 Sparse Index]
    Q[User Query] --> D
    Q --> E
    D --> F[RRF Fusion + Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    E --> F
    F --> G{Gate 1:<br/>Retrieval Threshold}
    G -- Below Threshold --> X[Abstain Pre-LLM<br/>0 ms LLM Cost]
    G -- Pass --> H[LLM Generation + Gate 2 Abstention<br/>Citations + Ambiguity Check]
    H --> I[FastAPI REST API / Eval Harness]
```

## Key Design Decisions
- **Table- & Watermark-Aware Ingestion (`src/ingestion.py`):** Extracts multi-column legal schedules as Markdown tables via `pymupdf.find_tables()`, merges multi-line rows, folds Latin accents while preserving `₹`/`§`, strips alternating odd/even Gazette headers, and removes diagonal `"Withdrawn"` watermarks non-destructively via span orientation filtering.
- **Table-Safe Chunking (`src/chunking.py`):** Keeps Markdown tables intact up to 1,800 chars so penalty/retention rows stay attached to column headers (`327` chunks total).
- **2-Layer Abstention:**
  - *Gate 1 (Pre-LLM):* Cross-Encoder logit `< -4.0` (or Baseline cosine `< 0.56`) abstains immediately without invoking the LLM.
  - *Gate 2 (LLM Context Gate):* Instructs the LLM to refuse when retrieved passages lack evidence and flag multi-regulation queries as `ambiguous`.
- **Framework-Free Core:** Pure Python, `faiss-cpu`, `rank-bm25`, `sentence-transformers`, and `openai` SDK—no opaque wrapper abstractions.

## Evaluation Methodology
Evaluated on **`evaluation/test_questions.json`** (30 curated questions: `10 factual`, `10 multi_passage`, `5 ambiguous`, `5 unanswerable`) using `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `temperature=0.0`):
- **Deterministic Retrieval Metrics:** `Recall@5`, `MRR`
- **Reliability Metrics:** `Abstention Accuracy`, `Unanswerable Recall`, `False Abstention Rate`
- **LLM-as-a-Judge Metrics:** Binary `Answer Correctness` and `Faithfulness` (grounded strictly in retrieved passages)
- **Latency:** Retrieval, Reranking, LLM, and End-to-End P95 latency

## Experimental Results: Baseline vs. Hybrid + Rerank

| Metric | Experiment A (Semantic) | Experiment B (Hybrid + Rerank) | Delta (B - A) |
|---|---:|---:|---:|
| Recall@5 | **96.0%** | 92.0% | -4.0% |
| MRR | 81.8% | **89.0%** | **+7.2%** |
| Answer Correctness | **92.0%** | 80.0% | -12.0% |
| Faithfulness (answered) | **100.0%** | **100.0%** | +0.0% |
| Abstention Accuracy (All 30) | **100.0%** | 96.7% | -3.3% |
| Unanswerable Recall (`q26–q30`) | **100.0%** | **100.0%** | +0.0% |
| False Abstention Rate (`q01–q25`) | **0.0%** | 4.0% | +4.0% |
| Mean Retrieval+Rerank | **18.8 ms** | 620.8 ms | +602.0 ms |
| Mean Total Latency | 12,744.2 ms | **11,728.9 ms** | **-1,015.3 ms** |
| P95 Total Latency | 16,074.7 ms | **15,556.2 ms** | **-518.6 ms** |

### Key Findings & Failure Analysis
1. **Reranking improved ranking precision (`+7.2% MRR`) and lowered net end-to-end latency (`-1,015 ms`):** Although Cross-Encoder reranking adds `~602 ms`, its sharp `-6.18` to `-10.64` separation on out-of-scope queries blocked all 5 unanswerables at Gate 1 (`0 ms` LLM cost). Baseline cosine similarity (`0.64–0.68`) leaked `q27–q30` to the LLM, wasting ~15s each before Gate 2 caught them.
2. **Table ranking blind spot (`q06`):** `ms-marco-MiniLM-L-6-v2` (trained on prose) down-ranked the DPDP Rules Third Schedule Markdown table (`p12__c2`) below narrative Rule 8 chunks, causing 1 honest false abstention (`q06`).
3. **`top_k=5` truncation (`q18`):** Core principles filled all 5 slots before the separate `Annexure-1` exemptions table (`p7`) could enter context.
4. **Ambiguous query grading (`q24`, `q25`):** Hybrid+Rerank retrieved cross-regulation chunks and correctly flagged ambiguity, whereas single-doc reference answers caused the LLM judge to mark them `0`.

## Setup & Usage

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure .env
# LLM_BASE_URL=https://api.groq.com/openai/v1
# LLM_API_KEY=...
# LLM_MODEL=qwen/qwen3.8-27b

# 3. Ingest, chunk, and build FAISS index
python -m src.ingestion --audit
python -m src.chunking
python -m src.embeddings

# 4. Run evaluation benchmark
python -m src.evaluation --mode all --delay 0.3

# 5. Start FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```

## Limitations & Future Improvements
- Swap `ms-marco-MiniLM-L-6-v2` for a table-friendly reranker (e.g., `BAAI/bge-reranker-base`) and expand `rerank_pool` / `top_k` to reduce table-lookup misses (`q06`, `q18`).
- Add multi-reference ground truths for `ambiguous` evaluation queries (`q24`, `q25`).
- Add ONNX/quantized Cross-Encoder inference to cut the ~600 ms CPU rerank latency.
```

