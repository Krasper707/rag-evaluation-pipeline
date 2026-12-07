# src/prepare_eval.py
import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from src.retrieval import Retriever

load_dotenv()

QUESTION_SPECS = [
    # --- 10 FACTUAL (single-passage) ---
    {
        "id": "q01",
        "category": "factual",
        "question": "Within how many hours must cyber security incidents be reported to CERT-In?",
        "doc_filter": ["CERTIn"],
        "must_contain": ["6 hours"],
    },
    {
        "id": "q02",
        "category": "factual",
        "question": "For how many days must entities maintain ICT system logs securely within Indian jurisdiction under CERT-In Directions?",
        "doc_filter": ["CERTIn"],
        "must_contain": ["180 days"],
    },
    {
        "id": "q03",
        "category": "factual",
        "question": "Which Indian time servers must ICT system clocks be synchronized with according to CERT-In Directions?",
        "doc_filter": ["CERTIn"],
        "must_contain": ["NIC", "NPL"],
    },
    {
        "id": "q04",
        "category": "factual",
        "question": "What is the maximum penalty for failing to take reasonable security safeguards under section 8(5) of the DPDP Act?",
        "doc_filter": ["DPDP_Act"],
        "must_contain": ["two hundred and fifty crore"],
    },
    {
        "id": "q05",
        "category": "factual",
        "question": "What is the maximum penalty for breaching the duties of a Data Principal under section 15 of the DPDP Act?",
        "doc_filter": ["DPDP_Act"],
        "must_contain": ["ten thousand rupees"],
    },
    {
        "id": "q06",
        "category": "factual",
        "question": "What is the retention time period specified in the DPDP Rules 2025 for large e-commerce entities before erasing unused personal data?",
        "doc_filter": ["DPDP_Rules"],
        "must_contain": ["e-commerce", "Three years"],
    },
    {
        "id": "q07",
        "category": "factual",
        "question": "What is the maximum cap on Default Loss Guarantee (DLG) cover under the RBI Digital Lending Directions, 2025?",
        "doc_filter": ["RBI_Digital_Lending"],
        "must_contain": ["five per cent", "DLG"],
    },
    {
        "id": "q08",
        "category": "factual",
        "question": "What is the minimum cooling-off period a borrower must be given to exit a digital loan under RBI Digital Lending Directions?",
        "doc_filter": ["RBI_Digital_Lending"],
        "must_contain": ["cooling-off"],
    },
    {
        "id": "q09",
        "category": "factual",
        "question": "From what effective date do the RBI Authentication Mechanisms for Digital Payment Transactions Directions, 2025 come into effect?",
        "doc_filter": ["RBI_Digital_Payment_Auth"],
        "must_contain": ["Effective Date"],
    },
    {
        "id": "q10",
        "category": "factual",
        "question": "Within how many days must a Regulated Entity reply to a customer complaint before the complainant can approach the RBI Ombudsman?",
        "doc_filter": ["RBI_Ombudsman"],
        "must_contain": ["30 days"],
    },

    # --- 10 MULTI-PASSAGE ---
    {
        "id": "q11",
        "category": "multi_passage",
        "question": "Under CERT-In Directions and FAQs, what types of cyber security incidents are mandated to be reported and what details should be included?",
        "doc_filter": ["CERTIn_Directions", "CERTIn_FAQs"],
        "must_contain": ["Annexure", "incident"],
    },
    {
        "id": "q12",
        "category": "multi_passage",
        "question": "What subscriber information must Data Centres, VPS, Cloud, and VPN providers maintain under CERT-In Directions and for how many years?",
        "doc_filter": ["CERTIn_Directions", "CERTIn_FAQs"],
        "must_contain": ["5 years"],
    },
    {
        "id": "q13",
        "category": "multi_passage",
        "question": "Under the DPDP Act 2023 and DPDP Rules 2025, what information must a Data Fiduciary include in a consent notice to a Data Principal?",
        "doc_filter": ["DPDP_Act", "DPDP_Rules"],
        "must_contain": ["notice", "consent"],
    },
    {
        "id": "q14",
        "category": "multi_passage",
        "question": "How and within what timeline must a Data Fiduciary intimate the Data Protection Board and affected Data Principals upon a personal data breach?",
        "doc_filter": ["DPDP_Act", "DPDP_Rules"],
        "must_contain": ["personal data breach", "72 hours"],
    },
    {
        "id": "q15",
        "category": "multi_passage",
        "question": "Which classes of Data Fiduciaries like healthcare or educational institutions receive exemptions regarding processing children's personal data under DPDP Rules?",
        "doc_filter": ["DPDP_Act", "DPDP_Rules"],
        "must_contain": ["child", "educational"],
    },
    {
        "id": "q16",
        "category": "multi_passage",
        "question": "Who is eligible to act as a Default Loss Guarantee (DLG) provider and what due diligence must a Regulated Entity perform on them?",
        "doc_filter": ["RBI_Digital_Lending"],
        "must_contain": ["DLG provider", "due diligence"],
    },
    {
        "id": "q17",
        "category": "multi_passage",
        "question": "What are the rules for loan disbursal and repayment flow between Regulated Entities, LSPs, and borrowers, including permitted exceptions?",
        "doc_filter": ["RBI_Digital_Lending"],
        "must_contain": ["disbursal", "repayment"],
    },
    {
        "id": "q18",
        "category": "multi_passage",
        "question": "What are the core authentication principles for digital payment transactions in India and which transactions are exempted?",
        "doc_filter": ["RBI_Digital_Payment_Auth"],
        "must_contain": ["two factors", "authentication"],
    },
    {
        "id": "q19",
        "category": "multi_passage",
        "question": "What are the grounds and conditions under which a complaint is non-maintainable before the RBI Ombudsman?",
        "doc_filter": ["RBI_Ombudsman"],
        "must_contain": ["maintainable"],
    },
    {
        "id": "q20",
        "category": "multi_passage",
        "question": "How can a party appeal against an Award or rejection by the RBI Ombudsman, and what is the time limit for filing the appeal?",
        "doc_filter": ["RBI_Ombudsman"],
        "must_contain": ["Appellate Authority"],
    },

    # --- 5 AMBIGUOUS (underspecified / spans multiple docs) ---
    {
        "id": "q21",
        "category": "ambiguous",
        "question": "What is the time limit for reporting a security or data breach?",
        "doc_filter": ["CERTIn", "DPDP_Rules"],
        "must_contain": ["breach", "hours"],
    },
    {
        "id": "q22",
        "category": "ambiguous",
        "question": "How long must user records and logs be retained?",
        "doc_filter": ["CERTIn", "DPDP_Rules"],
        "must_contain": ["retain", "logs"],
    },
    {
        "id": "q23",
        "category": "ambiguous",
        "question": "What is the timeline for grievance redressal?",
        "doc_filter": ["DPDP_Rules", "RBI_Ombudsman", "RBI_Digital_Lending"],
        "must_contain": ["grievance"],
    },
    {
        "id": "q24",
        "category": "ambiguous",
        "question": "What disclosures must an entity provide to a user or borrower before collecting data or issuing a service?",
        "doc_filter": ["DPDP_Act", "RBI_Digital_Lending"],
        "must_contain": ["disclosure"],
    },
    {
        "id": "q25",
        "category": "ambiguous",
        "question": "What are the penalties for non-compliance?",
        "doc_filter": ["CERTIn", "DPDP_Act"],
        "must_contain": ["penalty"],
    },

    # --- 5 UNANSWERABLE (out-of-scope traps) ---
    {
        "id": "q26",
        "category": "unanswerable",
        "question": "Who won the 2024 ICC Men's T20 World Cup?",
        "doc_filter": [],
        "must_contain": [],
    },
    {
        "id": "q27",
        "category": "unanswerable",
        "question": "What is the SEBI penalty for algorithmic trading violations?",
        "doc_filter": [],
        "must_contain": [],
    },
    {
        "id": "q28",
        "category": "unanswerable",
        "question": "What is the TDS rate on Virtual Digital Assets under Section 115BBH of the Income Tax Act?",
        "doc_filter": [],
        "must_contain": [],
    },
    {
        "id": "q29",
        "category": "unanswerable",
        "question": "What is the maximum administrative fine under EU GDPR Article 83(5)?",
        "doc_filter": [],
        "must_contain": [],
    },
    {
        "id": "q30",
        "category": "unanswerable",
        "question": "What is the GST registration turnover threshold for SaaS businesses in India?",
        "doc_filter": [],
        "must_contain": [],
    },
]


def _find_oracle_chunks(retriever: Retriever, spec: Dict, max_chunks: int = 3) -> List[Dict]:
    if spec["category"] == "unanswerable":
        return []

    hits = retriever.retrieve_hybrid_rerank(spec["question"], top_k=10, candidate_k=30, rerank_pool=25)["results"]
    doc_filters = spec["doc_filter"]
    keywords = [k.lower() for k in spec["must_contain"]]

    # Prefer chunks matching doc_filter AND keywords; fall back to doc_filter or top reranked hits
    matched = []
    for h in hits:
        doc_ok = not doc_filters or any(df.lower() in h["doc_name"].lower() for df in doc_filters)
        text_lower = h["text"].lower()
        kw_hits = sum(1 for kw in keywords if kw in text_lower)
        if doc_ok and kw_hits > 0:
            matched.append((kw_hits, h))

    if not matched:
        # Fallback: scan full corpus for keywords inside filtered docs
        for chunk in retriever.chunks:
            doc_ok = not doc_filters or any(df.lower() in chunk["doc_name"].lower() for df in doc_filters)
            text_lower = chunk["text"].lower()
            kw_hits = sum(1 for kw in keywords if kw in text_lower)
            if doc_ok and kw_hits > 0:
                matched.append((kw_hits, chunk))

    matched.sort(key=lambda x: x[0], reverse=True)

    # For multi_passage / ambiguous, try to include distinct docs when doc_filter has multiple docs
    selected: List[Dict] = []
    seen_ids = set()
    if len(doc_filters) > 1:
        for df in doc_filters:
            for _, ch in matched:
                if ch["chunk_id"] not in seen_ids and df.lower() in ch["doc_name"].lower():
                    selected.append(ch)
                    seen_ids.add(ch["chunk_id"])
                    break

    for _, ch in matched:
        if len(selected) >= max_chunks:
            break
        if ch["chunk_id"] not in seen_ids:
            selected.append(ch)
            seen_ids.add(ch["chunk_id"])

    return selected[:max_chunks]


def _draft_ground_truth(client: OpenAI, model: str, question: str, oracle_chunks: List[Dict]) -> str:
    context = "\n\n---\n\n".join(f"[{c['chunk_id']}]\n{c['text']}" for c in oracle_chunks)
    prompt = (
        "Write a concise, factual 1-3 sentence reference answer to the question using ONLY the excerpts below. "
        "Include exact numbers, timelines, and entities from the text.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}\nReference Answer:"
    )
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            if "429" in str(exc):
                time.sleep(4 * (attempt + 1))
            else:
                raise
    return "TODO_VERIFY"


def main(draft_answers: bool = False, output_path: str = "evaluation/test_questions.json") -> None:
    retriever = Retriever()
    client = None
    model = os.getenv("OPENROUTER_MODEL", "openrouter/free")

    if draft_answers:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENROUTER_API_KEY missing in .env")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    dataset: List[Dict] = []

    for spec in QUESTION_SPECS:
        oracle = _find_oracle_chunks(retriever, spec, max_chunks=3)
        chunk_ids = [c["chunk_id"] for c in oracle]

        if spec["category"] == "unanswerable":
            gt_answer = "ABSTAIN"
            # Verify top rerank score is safely low
            probe = retriever.retrieve_hybrid_rerank(spec["question"], top_k=1)["results"]
            top_s = probe[0]["score"] if probe else None
            print(f"[{spec['id']} | {spec['category']:<13}] probe_top_score={top_s} | {spec['question'][:55]}")
        else:
            if draft_answers and client and oracle:
                gt_answer = _draft_ground_truth(client, model, spec["question"], oracle)
                time.sleep(3.2)  # stay comfortably under 20 RPM on openrouter/free
            else:
                gt_answer = oracle[0]["text"][:280].replace("\n", " ") if oracle else "MISSING_MATCH"
            print(f"[{spec['id']} | {spec['category']:<13}] chunks={chunk_ids} | {spec['question'][:50]}")

        dataset.append({
            "id": spec["id"],
            "category": spec["category"],
            "question": spec["question"],
            "ground_truth_answer": gt_answer,
            "relevant_chunk_ids": chunk_ids,
        })

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    missing = [d["id"] for d in dataset if d["category"] != "unanswerable" and not d["relevant_chunk_ids"]]
    print(f"\nSaved {len(dataset)} questions to {output_path}")
    print(f"Missing chunk matches: {missing}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--draft-answers",
        action="store_true",
        help="Use OpenRouter to write clean reference answers from matched oracle chunks (~90s).",
    )
    args = parser.parse_args()
    main(draft_answers=args.draft_answers)