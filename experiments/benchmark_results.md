# Benchmark Results: Experiment A (Baseline) vs. Experiment B (Hybrid + Rerank)

- **Dataset:** `evaluation/test_questions.json` (30 questions: 10 factual, 10 multi-passage, 5 ambiguous, 5 unanswerable)
- **Corpus:** 7 Indian regulatory & compliance PDFs (327 chunks)

## 1. Overall Comparison

| Metric | Experiment A (Semantic) | Experiment B (Hybrid + Rerank) | Delta (B - A) |
|---|---:|---:|---:|
| Recall@5 | 96.0% | 92.0% | -4.0% |
| MRR | 81.8% | 89.0% | +7.2% |
| Answer Correctness | 92.0% | 80.0% | -12.0% |
| Faithfulness (answered) | 100.0% | 100.0% | +0.0% |
| Abstention Accuracy (All 30) | 100.0% | 96.7% | -3.3% |
| Unanswerable Recall (q26-q30) | 100.0% | 100.0% | +0.0% |
| False Abstention Rate (q01-q25) | 0.0% | 4.0% | +4.0% |
| Mean Retrieval+Rerank (ms) | 18.8 ms | 620.8 ms | +602.0 ms |
| Mean Total Latency (ms) | 12744.2 ms | 11728.9 ms | -1015.3 ms |
| P95 Total Latency (ms) | 16074.7 ms | 15556.2 ms | -518.6 ms |

## 2. Category Breakdown (Recall@5 / MRR / Correctness)

| Category | Exp A Recall@5 | Exp B Recall@5 | Exp A Correctness | Exp B Correctness |
|---|---:|---:|---:|---:|
| factual | 100.0% | 90.0% | 100.0% | 90.0% |
| multi_passage | 100.0% | 100.0% | 90.0% | 90.0% |
| ambiguous | 80.0% | 80.0% | 80.0% | 40.0% |
| unanswerable | N/A | N/A | 100.0% | 100.0% |

## 3. Query-Level Wins & Regressions

**Experiment B improved on 1 queries:** q23

**Experiment B regressed on 3 queries:** q06, q24, q25

## 4. Query-Level Wins & Failure Analysis

### Where Hybrid + Rerank Won
- **Ranking quality (`+7.2% MRR`):** Promoted exact evidence to Rank #1 across `q07` (`0.5 -> 1.0`), `q17` (`0.5 -> 1.0`), `q21` (`0.5 -> 1.0`), and `q22` (`0.5 -> 1.0`).
- **Recall rescue (`q23`):** Found `RBI_Ombudsman_Scheme_2026__p7__c0` (`R@5: 0.0 -> 1.0`), whereas Baseline missed all 3 ground-truth chunks.

### Why Experiment B Regressed on `q06`, `q24`, `q25` (and Shared Miss on `q18`)
1. **`q06` — Reranker bias against Markdown tables (1 false abstention):**
   Baseline placed the DPDP Rules Third Schedule table (`DPDP_Rules_2025_English_only__p12__c2`, containing `"Three years"` for e-commerce entities) at Rank #5 (`MRR=0.2`). `ms-marco-MiniLM-L-6-v2` (trained on narrative web passages) scored Rule 8 prose chunks (`p4__c0–c2`) above the Markdown table, pushing `p12__c2` out of Top-5. Without the Schedule in context, the LLM honestly abstained rather than guessing (`Faithfulness = 100%`).
2. **`q18` — `top_k=5` truncation (both Exp A & Exp B `Corr=0`):**
   Both pipelines retrieved the core payment authentication principles (`p2–p4`) in Top-5, leaving no room for the separate exemptions list in `Annexure-1` (`p7`). Increasing context `top_k` to `7–8` would capture multi-page annexures.
3. **`q24` & `q25` — Reference-answer bias on `ambiguous` queries:**
   In `q24` and `q25`, `hybrid_rerank` retrieved chunks across multiple frameworks (RBI + DPDP for `q24`; CERT-In + DPDP for `q25`), correctly flagged `status="ambiguous"`, and asked for clarification. The LLM judge marked `Corr=0` because the reference answers in `test_questions.json` only covered one framework (`RBI_Digital_Lending` for `q24`; `DPDP_Act` Section 33 for `q25`).

---

## 5. Next Optimizations
1. Replace `ms-marco-MiniLM-L-6-v2` with a stronger table/long-context reranker (e.g., `BAAI/bge-reranker-base`) and expand `rerank_pool` (`15 -> 25`) / `top_k` (`5 -> 7`).
2. Update `ambiguous` ground-truth answers in `test_questions.json` to explicitly accept cross-regulation clarification responses.
3. Run Cross-Encoder via ONNX/GPU batching to reduce the `~600 ms` CPU rerank overhead.
