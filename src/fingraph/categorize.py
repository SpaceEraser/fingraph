# pyright: reportMissingTypeStubs=false, reportMissingImports=false
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from sklearn.cluster import MiniBatchKMeans  # pyright: ignore[reportMissingTypeStubs]
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)  # pyright: ignore[reportMissingTypeStubs]
from sklearn.metrics import silhouette_score  # pyright: ignore[reportMissingTypeStubs]
from sentence_transformers import (
    SentenceTransformer,
)

from .topics import discover_topics  # pyright: ignore[reportMissingTypeStubs]
from .taxonomy import load_taxonomy
from .rules import load_rules, apply_rules, apply_overrides
from .merchants import canonicalize_merchant
from .classify import train_prototypes, classify_unlabeled
from .recurrence import detect_recurring


def build_text(df: pd.DataFrame) -> List[str]:
    parts: List[str] = []
    for _, row in df.iterrows():
        tokens = [
            str(row.get("description") or ""),
            str(row.get("memo") or ""),
            str(row.get("raw_type") or ""),
        ]
        text = " ".join(t.strip().lower() for t in tokens if t and isinstance(t, str))
        parts.append(text)
    return parts


def load_embedder(cache_dir: Path) -> SentenceTransformer:
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", cache_folder=str(cache_dir)
    )
    return model


def compute_embeddings(
    texts: List[str], model: SentenceTransformer, cache_dir: Path, rebuild: bool = False
) -> np.ndarray:
    """Return embeddings for texts, rebuilding cache if it is incompatible.

    The cache is invalidated when:
    - Explicitly requested via rebuild=True
    - Cached row count differs from len(texts)
    - Cached embedding dimension differs from the model's dimension
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache = cache_dir / "embeddings.joblib"

    need_rebuild = rebuild or (not emb_cache.exists())
    embs: np.ndarray | None = None

    if not need_rebuild:
        try:
            loaded = joblib.load(emb_cache)
            embs = np.asarray(loaded)
        except Exception:
            need_rebuild = True

    if embs is not None and not need_rebuild:
        try:
            dim = getattr(
                model, "get_sentence_embedding_dimension", lambda: embs.shape[1]
            )()
        except Exception:
            dim = embs.shape[1] if embs.ndim == 2 else None
        # Invalidate cache when shape does not match current inputs/model
        if (
            embs.ndim != 2
            or embs.shape[0] != len(texts)
            or (dim is not None and embs.shape[1] != dim)
        ):
            need_rebuild = True

    if need_rebuild:
        embs = model.encode(
            texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True
        )
        joblib.dump(embs, emb_cache)

    return np.asarray(embs)


def pick_k(embeddings: np.ndarray, k_range: Tuple[int, int]) -> int:
    n = embeddings.shape[0]
    if n < 10:
        return max(2, min(5, n))
    k_min, k_max = k_range
    k_max = max(k_min, min(k_max, int(np.sqrt(n))))
    candidates = [k for k in [5, 8, 12, 16, 20, 24, 28, 30] if k_min <= k <= k_max]
    if not candidates:
        candidates = list(range(k_min, k_max + 1))

    best_k = candidates[0]
    best_score = -1.0
    for k in candidates:
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1024)
        labels = km.fit_predict(embeddings)
        if len(np.unique(labels)) < 2:
            score = -1
        else:
            score = silhouette_score(embeddings, labels, metric="cosine")
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def label_clusters(texts: List[str], labels: np.ndarray) -> List[str]:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=5000, stop_words="english"
    )
    X = vectorizer.fit_transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())
    out: List[str] = []
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            out.append("uncategorized")
            continue
        mean_tfidf = X[idx].mean(axis=0).A1
        top_idx = mean_tfidf.argsort()[-3:][::-1]
        phrase = " ".join(vocab[top_idx]).strip() or "uncategorized"
        out.append(phrase)
    return out


def cluster_transactions(
    df: pd.DataFrame,
    cache_dir: Path,
    k_range: Tuple[int, int] = (5, 30),
    rebuild_embeddings: bool = False,
    taxonomy_path: Optional[Path] = None,
    rules_path: Optional[Path] = None,
    overrides_path: Optional[Path] = None,
    enable_topics: bool = False,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Canonicalize merchant first
    d0 = df.copy()
    d0["canonical_merchant"] = [
        canonicalize_merchant(x) for x in d0.get("description").astype(str)
    ]
    # Load configs
    tax = load_taxonomy(Path(taxonomy_path or Path("config/taxonomy.yaml")))
    _, compiled_rules = load_rules(Path(rules_path or Path("config/rules.yaml")))

    # Apply manual overrides, then rules
    d1 = apply_overrides(d0, overrides_path)
    d2 = apply_rules(d1, tax, compiled_rules)

    texts = build_text(d2)
    model = load_embedder(cache_dir)
    embs = compute_embeddings(texts, model, cache_dir, rebuild=rebuild_embeddings)

    # Train prototypes from rule-labeled
    labeled_mask = d2["category"].notna()
    labeled_idx = list(np.where(labeled_mask.values)[0])
    if labeled_idx:
        prototypes = train_prototypes(
            labeled_idx, embs, d2.loc[labeled_mask, "category"].values
        )
        # Classify unlabeled
        unlabeled_idx = list(np.where(~labeled_mask.values)[0])
        preds, sims = classify_unlabeled(
            unlabeled_idx,
            embs,
            [None] * len(unlabeled_idx),
            prototypes,
            min_sim=0.40,
            min_margin=0.05,
        )
        # Assign predictions back
        d2.loc[~labeled_mask, "category"] = preds
        d2.loc[~labeled_mask, "category_source"] = ["ml" if p else None for p in preds]
        d2.loc[~labeled_mask, "ml_confidence"] = sims

    # Optional topics for discovery
    if enable_topics:
        topic_ids, topic_labels = discover_topics(embs, texts)
        d2["topic_id"] = topic_ids
        d2["topic_label"] = topic_labels

    # Optional: keep legacy cluster fields for backward-compat charts if needed
    try:
        k = pick_k(embs, k_range)
        fit_path = cache_dir / f"kmeans_k{k}.joblib"
        if fit_path.exists():
            km: MiniBatchKMeans = joblib.load(fit_path)
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1024)
            km.fit(embs)
            joblib.dump(km, fit_path)
        labels = km.predict(embs)
        cluster_names = label_clusters(texts, labels)
        name_map = {i: cluster_names[i] for i in range(len(cluster_names))}
        d2["cluster"] = labels
        d2["cluster_label"] = d2["cluster"].map(name_map)
        counts = d2["cluster"].value_counts()
        tiny_clusters = counts[counts <= max(2, int(0.01 * len(d2)))].index
        d2.loc[d2["cluster"].isin(tiny_clusters), "cluster_label"] = "uncategorized"
    except Exception:
        # Clusters are optional; ignore errors
        pass

    # Recurrence detection
    rec = detect_recurring(d2)
    d2["is_recurring"] = rec.is_recurring
    d2["recurrence_cadence"] = rec.cadence

    return d2
