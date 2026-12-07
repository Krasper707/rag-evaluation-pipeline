# src/embeddings.py
import json
from pathlib import Path
from typing import Dict, List
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNKS_PATH = "data/processed_chunks.json"
FAISS_INDEX_PATH = "data/faiss_index.bin"


def load_chunks(chunks_path: str = CHUNKS_PATH) -> List[Dict]:
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}. Run `python -m src.chunking` first.")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_faiss_index(
    chunks_path: str = CHUNKS_PATH,
    index_path: str = FAISS_INDEX_PATH,
    model_name: str = EMBED_MODEL_NAME,
) -> None:
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product on L2-normalized vectors == Cosine Similarity
    index.add(embeddings)

    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"Saved FAISS index ({index.ntotal} vectors, dim={dim}) to {index_path}")


if __name__ == "__main__":
    build_faiss_index()