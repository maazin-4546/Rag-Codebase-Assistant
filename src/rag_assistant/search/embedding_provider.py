from __future__ import annotations

import os
from functools import lru_cache

# Cap native thread pools before ONNX Runtime / BLAS load.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from fastembed import TextEmbedding


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 16
EMBEDDING_DIMENSIONS = 384


@lru_cache(maxsize=1)
def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
) -> TextEmbedding:
    """Lazy-load a single shared FastEmbed model instance."""
    return TextEmbedding(
        model_name=model_name,
        threads=1,
        lazy_load=True,
    )


def generate_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)

    model = get_embedding_model(model_name)

    vectors = list(
        model.embed(
            texts,
            batch_size=batch_size,
            parallel=None,
        )
    )

    if not vectors:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)

    embeddings = np.stack(vectors, axis=0)
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32, copy=False)

    return embeddings


def generate_query_embedding(
    query: str,
    model_name: str = DEFAULT_MODEL_NAME,
) -> np.ndarray:
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    embeddings = generate_embeddings(
        texts=[query],
        model_name=model_name,
        batch_size=1,
    )

    return embeddings[0]
