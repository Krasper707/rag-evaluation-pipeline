# app.py
import gradio as gr
import uvicorn
from api.main import app as fastapi_app
from api.main import pipeline_state
from src.generation import RAGPipeline


def ask_ui(question: str, strategy: str, top_k: int):
    if not question or len(question.strip()) < 3:
        return "Please enter a question (at least 3 characters).", "", "", ""

    rag: RAGPipeline = pipeline_state["rag"]
    res = rag.answer(question.strip(), strategy=strategy, top_k=int(top_k))

    meta = (
        f"**Status:** `{res['status']}`  |  "
        f"**Gate:** `{res['gate_triggered']}`  |  "
        f"**Top Score:** `{res['top_score']}`  |  "
        f"**Model:** `{res['model_used']}`\n\n"
        f"**Latency:** retrieval `{res['latency_ms']['retrieval_ms']} ms` • "
        f"rerank `{res['latency_ms']['rerank_ms']} ms` • "
        f"llm `{res['latency_ms']['llm_ms']} ms` • "
        f"**total `{res['latency_ms']['total_ms']} ms`**"
    )

    citations_md = (
        "\n".join(
            f"- `{c['chunk_id']}` ({c['doc_name']}, p.{c['page']})"
            for c in res["citation_sources"]
        )
        or "_No citations (abstained or none returned)._"
    )

    retrieved_md = "\n\n---\n\n".join(
        f"**#{c['rank']} `{c['chunk_id']}`** (score={c['score']})\n\n{c['text'][:450]}..."
        for c in res["retrieved_chunks"]
    )

    return res["answer"], meta, citations_md, retrieved_md


with gr.Blocks(title="RAG Reliability Lab") as demo:
    gr.Markdown(
        "# RAG Reliability Lab\n"
        "Evidence-grounded QA over **7 Indian regulatory PDFs** (DPDP Act/Rules, CERT-In, RBI) "
        "with 2-layer abstention & citations.  \n"
        "API Docs available at **`/docs`** | Benchmark metrics at **`/benchmark`**."
    )

    with gr.Row():
        question_in = gr.Textbox(
            label="Ask a compliance question",
            placeholder="e.g., Within how many hours must cyber security incidents be reported to CERT-In?",
            scale=4,
        )
        strategy_in = gr.Radio(
            choices=["hybrid_rerank", "baseline"],
            value="hybrid_rerank",
            label="Retrieval Strategy",
            scale=1,
        )
        topk_in = gr.Slider(1, 10, value=5, step=1, label="Top-K", scale=1)

    ask_btn = gr.Button("Run Query", variant="primary")

    gr.Examples(
        examples=[
            ["Within how many hours must cyber security incidents be reported to CERT-In?", "hybrid_rerank", 5],
            ["What is the penalty for failing to take reasonable security safeguards under section 8(5) of DPDP Act?", "hybrid_rerank", 5],
            ["What is the time limit for reporting a security or data breach?", "hybrid_rerank", 5],
            ["What is the SEBI penalty for algorithmic trading violations?", "hybrid_rerank", 5],
        ],
        inputs=[question_in, strategy_in, topk_in],
    )

    answer_out = gr.Markdown(label="Answer")
    meta_out = gr.Markdown(label="Reliability & Latency")
    with gr.Accordion("Citations & Retrieved Chunks", open=True):
        citations_out = gr.Markdown(label="Verified Citations")
        retrieved_out = gr.Markdown(label="Retrieved Passages")

    ask_btn.click(
        fn=ask_ui,
        inputs=[question_in, strategy_in, topk_in],
        outputs=[answer_out, meta_out, citations_out, retrieved_out],
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)