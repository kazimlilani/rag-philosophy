"""Local ONNX embeddings with all-MiniLM-L6-v2 (no Ollama, no cloud API, no rate limits).

This is our own small wrapper around the model files that ChromaDB's default embedding
function downloads, because ChromaDB 1.5's ONNXMiniLM_L6_V2 uses the old `tokenizers` API
(broken with tokenizers 1.x). 384-dimensional vectors, cosine similarity, fast on CPU.
The model files are cached under ~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load():
    import onnxruntime as ort
    from tokenizers import Tokenizer, Truncation

    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    ef = ONNXMiniLM_L6_V2()
    ef._download_model_if_not_exists()  # checks the cache; downloads only if files are missing
    base = Path(ef.DOWNLOAD_PATH) / ef.EXTRACTED_FOLDER_NAME
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    tokenizer.truncation = Truncation(max_length=256)
    compiled = tokenizer.compile()
    session = ort.InferenceSession(
        str(base / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    return compiled, session


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Return normalized 384-dim embeddings for the given texts."""
    if not texts:
        return []
    compiled, session = _load()
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encodings = [compiled.encode(t) for t in batch]
        max_len = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(batch), max_len), dtype=np.int64)
        mask = np.zeros((len(batch), max_len), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            n = len(encoding.ids)
            ids[row, :n] = encoding.ids
            mask[row, :n] = encoding.attention_mask
        feeds = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        hidden = session.run(None, feeds)[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        out.extend(pooled.astype(np.float32))
    return [v.tolist() for v in out]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
