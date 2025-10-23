from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass(frozen=True)
class Prototypes:
    # unit-normalized prototypes per category
    category_to_vec: Dict[str, np.ndarray]


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def train_prototypes(
    indices: Iterable[int], embeddings: np.ndarray, categories: Iterable[str]
) -> Prototypes:
    by_cat: Dict[str, List[np.ndarray]] = defaultdict(list)
    for i, cat in zip(indices, categories):
        if cat is None:
            continue
        by_cat[str(cat)].append(embeddings[i])
    cat_to_vec: Dict[str, np.ndarray] = {}
    for cat, vecs in by_cat.items():
        mat = np.vstack(vecs)
        proto = mat.mean(axis=0)
        norm = np.linalg.norm(proto)
        if norm == 0:
            continue
        cat_to_vec[cat] = proto / norm
    return Prototypes(category_to_vec=cat_to_vec)


def classify_unlabeled(
    indices: Iterable[int],
    embeddings: np.ndarray,
    existing_categories: Iterable[str | None],
    prototypes: Prototypes,
    min_sim: float = 0.40,
    min_margin: float = 0.05,
) -> Tuple[List[str | None], List[float | None]]:
    cat_list = list(existing_categories)
    n = len(cat_list)
    sims_out: List[float | None] = [None] * n
    preds: List[str | None] = [None] * n
    if not prototypes.category_to_vec:
        return preds, sims_out

    cats = list(prototypes.category_to_vec.keys())
    mat = np.vstack([prototypes.category_to_vec[c] for c in cats])  # C x D
    for idx_pos, i in enumerate(indices):
        if cat_list[idx_pos]:
            continue
        v = embeddings[i]
        v = v / (np.linalg.norm(v) or 1.0)
        sims = mat @ v  # cosine similarity
        top2 = np.argsort(sims)[-2:][::-1]
        best = top2[0]
        second = top2[1] if len(top2) > 1 else None
        best_sim = float(sims[best])
        margin = float(best_sim - (sims[second] if second is not None else 0.0))
        if best_sim >= min_sim and margin >= min_margin:
            preds[idx_pos] = cats[best]
            sims_out[idx_pos] = best_sim
    return preds, sims_out
