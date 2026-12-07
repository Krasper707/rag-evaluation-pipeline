# src/generation.py
import json
import os
import re
import time
from typing import Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI
from src.retrieval import Retriever

load_dotenv()

BASELINE_SCORE_THRESHOLD = 0.56
RERANK_SCORE_THRESHOLD = -4.0

DEFAULT_FALLBACK_MODELS = [
    "openrouter/free",
]

SYSTEM_PROMPT = """You are an evidence-grounded Indian regulatory compliance assistant (covering DPDP Act/Rules, CERT-In Directions/FAQs, and RBI Directions/Ombudsman Scheme).

Rules:
1. Answer ONLY using the numbered context passages below. Do NOT use outside knowledge.
2. Every factual claim must cite the exact chunk_id(s) in square brackets, e.g., [DPDP_Act_2023__p21__c0].
3. If the passages do not contain enough evidence to answer the question, you MUST abstain: set "status" to "abstained", explain briefly what evidence is missing, and leave "citations" empty.
4. If the question is underspecified or ambiguous across multiple regulations/entities in the passages (for example, it could apply to multiple different schemes or timelines), set "status" to "ambiguous", briefly state the possible interpretations found in the passages with citations, and ask the user to clarify.
5. Output ONLY valid JSON matching this exact schema (no extra text outside JSON):
{
  "status": "answered | abstained | ambiguous",
  "answer": "Your concise, evidence-grounded response with inline [chunk_id] citations.",
  "citations": ["chunk_id_1", "chunk_id_2"]
}"""


def _reasoning_extra_body(model_id: str) -> Dict:
    m = model_id.lower()
    if "qwen" in m:
        return {"reasoning_effort": "none"}
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    return {}


def _parse_llm_json(raw_text: str) -> Dict:
    """Strip <think> blocks / markdown fences and parse strict JSON."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass

    if not isinstance(data, dict) or "status" not in data:
        raise ValueError(f"Invalid/truncated JSON from LLM: {raw_text[:200]!r}")

    status = str(data.get("status", "abstained")).lower().strip()
    if status not in {"answered", "abstained", "ambiguous"}:
        status = "abstained"

    answer = str(data.get("answer", "")).strip() or "Insufficient evidence in the provided documents."
    citations = data.get("citations", [])
    if not isinstance(citations, list):
        citations = []

    return {
        "status": status,
        "answer": answer,
        "citations": [str(c).strip() for c in citations],
    }


class RAGPipeline:
    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        model_name: Optional[str] = None,
    ):
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError("Missing LLM_API_KEY (or OPENROUTER_API_KEY) in .env")

        base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        self.model_name = model_name or os.getenv("LLM_MODEL") or os.getenv("OPENROUTER_MODEL", "openrouter/free")

        fallback_env = os.getenv("LLM_FALLBACK_MODELS") or os.getenv("OPENROUTER_FALLBACK_MODELS", "")
        fallbacks = [m.strip() for m in fallback_env.split(",") if m.strip()]

        self.model_candidates: List[str] = []
        for m in [self.model_name] + fallbacks:
            if m not in self.model_candidates:
                self.model_candidates.append(m)

        self.retriever = retriever or Retriever()
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=25.0,
        )

    def _call_llm(self, user_prompt: str, retries_per_model: int = 2) -> Dict:
            last_err = None
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            for model_id in self.model_candidates:
                use_json_mode = True
                extra_body = _reasoning_extra_body(model_id)

                for attempt in range(retries_per_model):
                    try:
                        kwargs = {
                            "model": model_id,
                            "temperature": 0.0,
                            "max_tokens": 1800,
                            "messages": messages,
                        }
                        if use_json_mode:
                            kwargs["response_format"] = {"type": "json_object"}
                        if extra_body:
                            kwargs["extra_body"] = extra_body

                        resp = self.client.chat.completions.create(**kwargs)
                        content = resp.choices[0].message.content or ""
                        parsed = _parse_llm_json(content)
                        parsed["model_used"] = getattr(resp, "model", model_id)
                        return parsed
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
                            wait_s = 2.0 * (attempt + 1)
                            print(f"  [WARN] 429 on {model_id}, waiting {wait_s:.0f}s...")
                            time.sleep(wait_s)
                        else:
                            print(f"  [WARN] {model_id} retry ({err_str[:120]})")
                            time.sleep(0.5)

            raise RuntimeError(f"All LLM models failed. Last error: {last_err}")

    def _build_user_prompt(self, query: str, chunks: List[Dict]) -> str:
        context_blocks = []
        for c in chunks:
            context_blocks.append(
                f"[{c['chunk_id']} | {c['doc_name']} p.{c['page']} | score={c['score']}]\n{c['text']}"
            )
        joined_context = "\n\n---\n\n".join(context_blocks)
        return f"Context Passages:\n{joined_context}\n\nQuestion: {query}"


    def answer(
        self,
        query: str,
        strategy: str = "hybrid_rerank",
        top_k: int = 5,
    ) -> Dict:
        t_start = time.perf_counter()

        ret_out = self.retriever.retrieve(query, strategy=strategy, top_k=top_k)
        chunks = ret_out["results"]
        retrieval_ms = ret_out["retrieval_ms"]
        rerank_ms = ret_out["rerank_ms"]

        top_score = chunks[0]["score"] if chunks else None
        threshold = BASELINE_SCORE_THRESHOLD if strategy == "baseline" else RERANK_SCORE_THRESHOLD

        # Layer 1 Gate: Fast pre-LLM abstention on weak retrieval scores
        if not chunks or top_score is None or top_score < threshold:
            total_ms = (time.perf_counter() - t_start) * 1000
            return {
                "question": query,
                "strategy": strategy,
                "status": "abstained",
                "answer": (
                    "Insufficient evidence in the indexed documents to answer this question reliably "
                    f"(top retrieval score={top_score}, threshold={threshold})."
                ),
                "citations": [],
                "citation_sources": [],
                "gate_triggered": "retrieval_threshold",
                "model_used": None,
                "top_score": top_score,
                "retrieved_chunks": chunks,
                "latency_ms": {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "llm_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            }

        # Layer 2: Grounded LLM generation + context abstention/ambiguity check
        user_prompt = self._build_user_prompt(query, chunks)
        t_llm = time.perf_counter()
        parsed = self._call_llm(user_prompt)
        llm_ms = (time.perf_counter() - t_llm) * 1000

        valid_lookup = {c["chunk_id"]: c for c in chunks}
        valid_citations = [cid for cid in parsed["citations"] if cid in valid_lookup]
        citation_sources = [
            {
                "chunk_id": cid,
                "doc_name": valid_lookup[cid]["doc_name"],
                "page": valid_lookup[cid]["page"],
            }
            for cid in valid_citations
        ]

        status = parsed["status"]
        gate = "llm_abstention" if status == "abstained" else "none"
        total_ms = (time.perf_counter() - t_start) * 1000

        return {
            "question": query,
            "strategy": strategy,
            "status": status,
            "answer": parsed["answer"],
            "citations": valid_citations,
            "citation_sources": citation_sources,
            "gate_triggered": gate,
            "model_used": parsed.get("model_used"),
            "top_score": top_score,
            "retrieved_chunks": chunks,
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "llm_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }


if __name__ == "__main__":
    rag = RAGPipeline()
    print(f"Primary OpenRouter model: {rag.model_name}")
    print(f"Fallback chain: {rag.model_candidates}\n")

    demo_queries = [
        ("Factual", "Within how many hours must cyber security incidents be reported to CERT-In?"),
        ("Table Lookup", "What is the maximum penalty for failing to take reasonable security safeguards under section 8(5) of DPDP Act?"),
        ("Ambiguous", "What is the timeline for resolving a complaint or grievance?"),
        ("Out-of-Scope (Gate 1)", "Who won the 2024 ICC T20 Cricket World Cup?"),
        ("In-Domain Unanswerable (Gate 2)", "What is the SEBI penalty for algorithmic trading violations?"),
    ]

    for label, q in demo_queries:
        res = rag.answer(q, strategy="hybrid_rerank")
        print(f"=== [{label}] {q} ===")
        print(
            f"Status: {res['status']} | Gate: {res['gate_triggered']} | "
            f"Model: {res['model_used']} | TopScore: {res['top_score']}"
        )
        print(f"Latency: {res['latency_ms']}")
        print(f"Answer: {res['answer']}")
        print(f"Citations: {res['citation_sources']}\n")