# src/evaluation.py
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from src.generation import RAGPipeline, _reasoning_extra_body

load_dotenv()

EVAL_DATASET_PATH = "evaluation/test_questions.json"
RESULTS_DIR = Path("evaluation")
BENCHMARK_MD_PATH = Path("experiments/benchmark_results.md")

JUDGE_SYSTEM_PROMPT = """You are a strict RAG evaluation judge.
Given a Question, a Reference Answer, Retrieved Passages, and a Model Answer, grade two binary (0 or 1) metrics:

1. "correctness" (0 or 1):
   - Score 1 if the Model Answer conveys the core factual answer in the Reference Answer (ignore minor wording or citation format differences). For ambiguous questions, score 1 if it accurately answers the valid interpretation(s) present in the retrieved passages.
   - Score 0 if the Model Answer is factually wrong, misses key numbers/entities, or contradicts the Reference Answer.

2. "faithfulness" (0 or 1):
   - Score 1 if EVERY factual claim in the Model Answer is directly supported by the Retrieved Passages (no outside knowledge or fabricated numbers).
   - Score 0 if any claim or number is unsupported by the Retrieved Passages.

Return ONLY valid JSON:
{"correctness": 0 or 1, "faithfulness": 0 or 1, "reason": "short 1-sentence explanation"}"""


def _parse_judge_json(raw_text: str) -> Dict:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}

    corr = 1 if int(data.get("correctness", 0)) == 1 else 0
    faith = 1 if int(data.get("faithfulness", 0)) == 1 else 0
    reason = str(data.get("reason", "")).strip()
    return {"correctness": corr, "faithfulness": faith, "reason": reason}


def judge_response(
    client: OpenAI,
    model_candidates: List[str],
    question: str,
    reference_answer: str,
    model_answer: str,
    retrieved_chunks: List[Dict],
) -> Dict:
    passages_text = "\n\n".join(
        f"[{c['chunk_id']}]\n{c['text']}" for c in retrieved_chunks
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Retrieved Passages:\n{passages_text}\n\n"
        f"Model Answer: {model_answer}"
    )

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_err = None
    for model_id in model_candidates:
        use_json_mode = True
        extra_body = _reasoning_extra_body(model_id)
        for attempt in range(3):
            try:
                kwargs = {
                    "model": model_id,
                    "temperature": 0.0,
                    "max_tokens": 1000,
                    "messages": messages,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                if extra_body:
                    kwargs["extra_body"] = extra_body

                resp = client.chat.completions.create(**kwargs)
                return _parse_judge_json(resp.choices[0].message.content or "{}")
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "400" in err_str:
                    if use_json_mode:
                        use_json_mode = False
                        continue
                    if extra_body:
                        extra_body = {}
                        continue
                if "429" in err_str:
                    wait_s = 3.0 * (attempt + 1)
                    print(f"    [JUDGE WARN] 429 on {model_id}, waiting {wait_s:.0f}s...")
                    time.sleep(wait_s)
                else:
                    break
    raise RuntimeError(f"Judge call failed: {last_err}")


def compute_retrieval_metrics(retrieved_ids: List[str], relevant_ids: List[str]) -> Dict:
    if not relevant_ids:
        return {"recall_at_5": None, "mrr": None}
    rel_set = set(relevant_ids)
    top5 = retrieved_ids[:5]
    recall = 1.0 if any(cid in rel_set for cid in top5) else 0.0
    mrr = 0.0
    for rank, cid in enumerate(top5, start=1):
        if cid in rel_set:
            mrr = 1.0 / rank
            break
    return {"recall_at_5": recall, "mrr": round(mrr, 4)}


def run_experiment(
    strategy: str,
    dataset_path: str = EVAL_DATASET_PATH,
    delay_s: float = 3.2,
    resume: bool = False,
) -> pd.DataFrame:
    with open(dataset_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    out_csv = RESULTS_DIR / f"results_{strategy}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    done_ids = set()
    if resume and out_csv.exists():
        existing_df = pd.read_csv(out_csv)
        rows = existing_df.to_dict(orient="records")
        done_ids = set(existing_df["id"].astype(str).tolist())
        print(f"[RESUME] Loaded {len(done_ids)} completed rows from {out_csv}")

    rag = RAGPipeline()
    print(f"\n=== Running Experiment: {strategy} (model={rag.model_name}) ===")

    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        if qid in done_ids:
            continue

        category = item["category"]
        question = item["question"]
        gt_answer = item["ground_truth_answer"]
        relevant_ids = item["relevant_chunk_ids"]

        res = rag.answer(question, strategy=strategy, top_k=5)
        retrieved_ids = [c["chunk_id"] for c in res["retrieved_chunks"]]
        ret_metrics = compute_retrieval_metrics(retrieved_ids, relevant_ids)

        is_unanswerable = category == "unanswerable"
        abstained = res["status"] == "abstained"
        abstention_correct = 1 if (abstained if is_unanswerable else not abstained) else 0

        # Only call LLM Judge when the pipeline actually generated an answer
        if abstained:
            correctness = 1 if is_unanswerable else 0
            faithfulness = None
            judge_reason = "Abstained cleanly" if is_unanswerable else "False abstention"
        else:
            if delay_s > 0:
                time.sleep(delay_s)

            if is_unanswerable:
                # Answered an unanswerable question -> correctness is automatically 0, still check faithfulness
                j = judge_response(
                    rag.client,
                    rag.model_candidates,
                    question,
                    "The documents do not contain this information; the system should abstain.",
                    res["answer"],
                    res["retrieved_chunks"],
                )
                correctness = 0
                faithfulness = j["faithfulness"]
                judge_reason = f"Failed to abstain: {j['reason']}"
            else:
                j = judge_response(
                    rag.client,
                    rag.model_candidates,
                    question,
                    gt_answer,
                    res["answer"],
                    res["retrieved_chunks"],
                )
                correctness = j["correctness"]
                faithfulness = j["faithfulness"]
                judge_reason = j["reason"]

        row = {
            "id": qid,
            "category": category,
            "strategy": strategy,
            "question": question,
            "status": res["status"],
            "gate_triggered": res["gate_triggered"],
            "model_used": res["model_used"],
            "top_score": res["top_score"],
            "recall_at_5": ret_metrics["recall_at_5"],
            "mrr": ret_metrics["mrr"],
            "abstention_correct": abstention_correct,
            "correctness": correctness,
            "faithfulness": faithfulness,
            "retrieval_ms": res["latency_ms"]["retrieval_ms"],
            "rerank_ms": res["latency_ms"]["rerank_ms"],
            "llm_ms": res["latency_ms"]["llm_ms"],
            "total_ms": res["latency_ms"]["total_ms"],
            "retrieved_ids": "|".join(retrieved_ids),
            "relevant_ids": "|".join(relevant_ids),
            "citations": "|".join(res["citations"]),
            "answer": res["answer"],
            "judge_reason": judge_reason,
        }
        rows.append(row)

        # Incremental save after each question
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False, encoding="utf-8")

        print(
            f"[{idx:>2}/{len(questions)}] {qid} ({category:<13}) | "
            f"R@5={ret_metrics['recall_at_5']} MRR={ret_metrics['mrr']} | "
            f"Status={res['status']:<9} AbsOK={abstention_correct} "
            f"Corr={correctness} Faith={faithfulness} | {res['latency_ms']['total_ms']:.0f}ms"
        )

        # Rate-limit pacing before next question's generation LLM call
        if not abstained and delay_s > 0:
            time.sleep(delay_s)

    return pd.DataFrame(rows)


def summarize_df(df: pd.DataFrame) -> Dict:
    answerable = df[df["category"] != "unanswerable"]
    unanswerable = df[df["category"] == "unanswerable"]
    non_abstained = df[df["status"] != "abstained"]

    return {
        "Recall@5": answerable["recall_at_5"].dropna().mean(),
        "MRR": answerable["mrr"].dropna().mean(),
        "Answer Correctness": answerable["correctness"].mean(),
        "Faithfulness (answered)": non_abstained["faithfulness"].dropna().mean() if len(non_abstained) else 0.0,
        "Abstention Accuracy (All 30)": df["abstention_correct"].mean(),
        "Unanswerable Recall (q26-q30)": unanswerable["abstention_correct"].mean(),
        "False Abstention Rate (q01-q25)": 1.0 - answerable["abstention_correct"].mean(),
        "Mean Retrieval+Rerank (ms)": (df["retrieval_ms"] + df["rerank_ms"]).mean(),
        "Mean Total Latency (ms)": df["total_ms"].mean(),
        "P95 Total Latency (ms)": float(np.percentile(df["total_ms"], 95)),
    }


def write_comparison_report() -> None:
    base_path = RESULTS_DIR / "results_baseline.csv"
    hyb_path = RESULTS_DIR / "results_hybrid_rerank.csv"
    if not (base_path.exists() and hyb_path.exists()):
        print("[INFO] Run both baseline and hybrid_rerank to generate benchmark_results.md.")
        return

    df_a = pd.read_csv(base_path)
    df_b = pd.read_csv(hyb_path)
    sum_a = summarize_df(df_a)
    sum_b = summarize_df(df_b)

    lines = [
        "# Benchmark Results: Experiment A (Baseline) vs. Experiment B (Hybrid + Rerank)",
        "",
        f"- **Dataset:** `evaluation/test_questions.json` ({len(df_a)} questions: 10 factual, 10 multi-passage, 5 ambiguous, 5 unanswerable)",
        f"- **Corpus:** 7 Indian regulatory & compliance PDFs (327 chunks)",
        "",
        "## 1. Overall Comparison",
        "",
        "| Metric | Experiment A (Semantic) | Experiment B (Hybrid + Rerank) | Delta (B - A) |",
        "|---|---:|---:|---:|",
    ]

    for metric in sum_a:
        va, vb = sum_a[metric], sum_b[metric]
        delta = vb - va
        if "ms" in metric:
            lines.append(f"| {metric} | {va:.1f} ms | {vb:.1f} ms | {delta:+.1f} ms |")
        else:
            lines.append(f"| {metric} | {va:.1%} | {vb:.1%} | {delta:+.1%} |")

    lines.extend(["", "## 2. Category Breakdown (Recall@5 / MRR / Correctness)", ""])
    lines.append("| Category | Exp A Recall@5 | Exp B Recall@5 | Exp A Correctness | Exp B Correctness |")
    lines.append("|---|---:|---:|---:|---:|")

    for cat in ["factual", "multi_passage", "ambiguous", "unanswerable"]:
        sub_a = df_a[df_a["category"] == cat]
        sub_b = df_b[df_b["category"] == cat]
        ra = sub_a["recall_at_5"].dropna().mean() if cat != "unanswerable" else float("nan")
        rb = sub_b["recall_at_5"].dropna().mean() if cat != "unanswerable" else float("nan")
        ca = sub_a["correctness"].mean()
        cb = sub_b["correctness"].mean()
        ra_s = f"{ra:.1%}" if pd.notna(ra) else "N/A"
        rb_s = f"{rb:.1%}" if pd.notna(rb) else "N/A"
        lines.append(f"| {cat} | {ra_s} | {rb_s} | {ca:.1%} | {cb:.1%} |")

    # Surface concrete diffs where Experiment B improved or regressed vs Experiment A
    merged = df_a.merge(df_b, on="id", suffixes=("_a", "_b"))
    wins = merged[(merged["correctness_b"] > merged["correctness_a"]) | (merged["recall_at_5_b"] > merged["recall_at_5_a"])]
    losses = merged[(merged["correctness_b"] < merged["correctness_a"]) | (merged["recall_at_5_b"] < merged["recall_at_5_a"])]

    lines.extend(["", "## 3. Query-Level Wins & Regressions", ""])
    lines.append(f"**Experiment B improved on {len(wins)} queries:** " + (", ".join(wins["id"].tolist()) or "None"))
    lines.append("")
    lines.append(f"**Experiment B regressed on {len(losses)} queries:** " + (", ".join(losses["id"].tolist()) or "None"))

    report_text = "\n".join(lines) + "\n"
    BENCHMARK_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_MD_PATH.write_text(report_text, encoding="utf-8")

    # Also copy combined results into evaluation/results.csv to match repo structure
    pd.concat([df_a, df_b], ignore_index=True).to_csv(RESULTS_DIR / "results.csv", index=False, encoding="utf-8")

    print("\n" + report_text)
    print(f"Saved report to {BENCHMARK_MD_PATH} and combined CSV to {RESULTS_DIR / 'results.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Reliability Lab evaluation.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "hybrid_rerank", "all", "compare"],
        default="all",
        help="Which experiment(s) to run.",
    )
    parser.add_argument("--delay", type=float, default=3.2, help="Seconds to wait between LLM API calls.")
    parser.add_argument("--resume", action="store_true", help="Resume from saved partial CSV.")
    args = parser.parse_args()

    if args.mode in ("baseline", "all"):
        run_experiment("baseline", delay_s=args.delay, resume=args.resume)
    if args.mode in ("hybrid_rerank", "all"):
        run_experiment("hybrid_rerank", delay_s=args.delay, resume=args.resume)

    write_comparison_report()