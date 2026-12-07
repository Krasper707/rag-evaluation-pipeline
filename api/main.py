# api/main.py
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.evaluation import summarize_df
from src.generation import RAGPipeline
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from src.embeddings import FAISS_INDEX_PATH, build_faiss_index

pipeline_state: Dict[str, Any] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not Path(FAISS_INDEX_PATH).exists():
        build_faiss_index()
    pipeline_state["rag"] = RAGPipeline()
    yield
    pipeline_state.clear()

app = FastAPI(
    title="RAG Reliability Lab API",
    description="Evidence-grounded Indian Regulatory QA with Hybrid Reranking, Citations, and 2-Layer Abstention.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Within how many hours must cyber incidents be reported to CERT-In?"])
    strategy: Literal["baseline", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=10)


class CitationSource(BaseModel):
    chunk_id: str
    doc_name: str
    page: int


class QueryResponse(BaseModel):
    question: str
    strategy: str
    status: str
    answer: str
    citations: List[str]
    citation_sources: List[CitationSource]
    gate_triggered: str
    model_used: Optional[str]
    top_score: Optional[float]
    latency_ms: Dict[str, float]
    retrieved_chunks: List[Dict[str, Any]]

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check() -> Dict[str, Any]:
    rag: RAGPipeline = pipeline_state["rag"]
    return {
        "status": "ok",
        "chunks_indexed": len(rag.retriever.chunks),
        "faiss_vectors": rag.retriever.index.ntotal,
        "llm_model": rag.model_name,
    }


@app.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest) -> Dict[str, Any]:
    rag: RAGPipeline = pipeline_state["rag"]
    try:
        return rag.answer(req.question, strategy=req.strategy, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM generation failed: {exc}")


@app.get("/benchmark")
def get_benchmark_summary() -> Dict[str, Any]:
    base_path = Path("evaluation/results_baseline.csv")
    hyb_path = Path("evaluation/results_hybrid_rerank.csv")
    if not (base_path.exists() and hyb_path.exists()):
        raise HTTPException(
            status_code=404,
            detail="Benchmark CSVs not found. Run `python -m src.evaluation --mode all` first.",
        )

    sum_a = summarize_df(pd.read_csv(base_path))
    sum_b = summarize_df(pd.read_csv(hyb_path))
    return {
        "baseline": {k: round(float(v), 4) for k, v in sum_a.items()},
        "hybrid_rerank": {k: round(float(v), 4) for k, v in sum_b.items()},
    }