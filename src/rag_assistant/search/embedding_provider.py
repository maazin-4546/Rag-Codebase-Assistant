from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model(model_name)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.asarray(embeddings, dtype=np.float32)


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