from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RecurringResult:
    is_recurring: List[bool]
    cadence: List[Optional[str]]


def detect_recurring(
    df: pd.DataFrame, amount_tolerance: float = 0.05, min_occurrences: int = 3
) -> RecurringResult:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d.sort_values(["canonical_merchant", "date"], inplace=True)
    flags = [False] * len(d)
    cadence: List[Optional[str]] = [None] * len(d)

    grouped = d.groupby("canonical_merchant", dropna=False)
    for _, g in grouped:
        if len(g) < min_occurrences:
            continue
        amounts = g["amount"].abs().values
        dates = g["date"].values
        # simple tolerance match on amounts
        median_amt = np.median(amounts)
        if median_amt <= 0:
            continue
        close = np.isclose(amounts, median_amt, rtol=amount_tolerance)
        if close.sum() < min_occurrences:
            continue
        # cadence heuristic: monthly if gaps ~28-31 days
        # compute consecutive day gaps robustly using timedeltas
        g_sorted = g.sort_values("date")
        gaps = g_sorted["date"].diff().dt.days.dropna().to_numpy()
        if len(gaps) == 0:
            continue
        avg_gap = np.median(gaps)
        cad: Optional[str] = None
        if 27 <= avg_gap <= 32:
            cad = "monthly"
        elif 6 <= avg_gap <= 8:
            cad = "weekly"
        idxs = g.index.tolist()
        for j, ok in zip(idxs, close):
            if ok:
                pos = d.index.get_loc(j)
                flags[pos] = True
                cadence[pos] = cad
    # Reorder to original
    order = d.index.argsort()
    # but we want the same order as input
    # d is a view; we built flags in d's order already
    return RecurringResult(is_recurring=flags, cadence=cadence)
