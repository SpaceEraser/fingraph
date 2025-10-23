from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)  # pyright: ignore[reportMissingTypeStubs]
import umap  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]
import hdbscan  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]


def _label_topics(
    texts: List[str], labels: np.ndarray, top_k: int = 3
) -> Dict[int, str]:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=5000, stop_words="english"
    )
    X = vectorizer.fit_transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())
    out: Dict[int, str] = {}
    for c in sorted(set(int(x) for x in labels if x >= 0)):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        mean_tfidf = X[idx].mean(axis=0).A1
        top_idx = mean_tfidf.argsort()[-top_k:][::-1]
        phrase = " ".join(vocab[top_idx]).strip() or f"topic {c}"
        out[c] = phrase
    return out


def discover_topics(
    embeddings: np.ndarray, texts: List[str]
) -> Tuple[List[int], List[str]]:
    if len(embeddings) == 0:
        return [], []
    reducer = umap.UMAP(
        n_components=10, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=42
    )
    z = reducer.fit_transform(embeddings)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=8, min_samples=2, metric="euclidean")
    lab = clusterer.fit_predict(z)
    label_map = _label_topics(texts, lab)
    topic_labels = [label_map.get(int(c), "noise") if c >= 0 else "noise" for c in lab]
    return lab.tolist(), topic_labels
