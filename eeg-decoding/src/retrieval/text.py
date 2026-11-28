"""Frozen sentence embeddings (sentence-transformers)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

_MODEL = None


def embed_texts(texts: Sequence[str], model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=None, batch_size=128) -> np.ndarray:
    global _MODEL
    from sentence_transformers import SentenceTransformer

    if _MODEL is None:
        _MODEL = SentenceTransformer(model_name, device=device)
    return _MODEL.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                         convert_to_numpy=True).astype(np.float32)


def embed_table(table: Dict[int, str], **kw) -> Dict[int, np.ndarray]:
    ids = sorted(table)
    e = embed_texts([table[i] for i in ids], **kw)
    return {i: e[k] for k, i in enumerate(ids)}
