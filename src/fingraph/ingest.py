from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd


@dataclass(frozen=True)
class SourceSpec:
    path: Path
    account: str


def list_csv_files(data_dir: Path) -> List[Path]:
    return sorted(
        [p for p in data_dir.glob("*.csv")] + [p for p in data_dir.glob("*.CSV")]
    )


def read_any_csv(path: Path) -> pd.DataFrame:
    # Try standard quoting and encoding first; fall back if necessary
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception:
        return pd.read_csv(path, encoding="latin1")


def detect_schema(df: pd.DataFrame) -> str:
    cols = [c.strip().lower() for c in df.columns]
    colset = set(cols)
    if {"date", "transaction", "description", "amount", "balance", "currency"}.issubset(
        colset
    ):
        return "chequing-monthly"
    if {"transaction date", "transaction", "name", "memo", "amount"}.issubset(colset):
        return "cc-a"
    if {"date", "transaction", "name", "memo", "amount"}.issubset(colset):
        return "cc-b"
    return "unknown"


def parse_rows(
    df: pd.DataFrame, schema: str, source_file: str, account: str
) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}

    def pick(name: str) -> Optional[str]:
        return cols.get(name)

    if schema == "chequing-monthly":
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df[pick("date")], errors="coerce"),
                "raw_type": df[pick("transaction")].astype(str),
                "description": df[pick("description")].astype(str),
                "memo": pd.Series([None] * len(df)),
                "amount": pd.to_numeric(df[pick("amount")], errors="coerce"),
                "currency": df[pick("currency")].astype(str),
            }
        )
    elif schema in {"cc-a", "cc-b"}:
        date_col = pick("transaction date") or pick("date")
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    df[date_col], errors="coerce", format="%m/%d/%Y"
                ),
                "raw_type": df[pick("transaction")].astype(str),
                "description": df[pick("name")].astype(str),
                "memo": df[pick("memo")].astype(str),
                "amount": pd.to_numeric(df[pick("amount")], errors="coerce"),
                "currency": pd.Series([None] * len(df)),
            }
        )
    else:
        # best-effort fallback
        # heuristically pick likely columns
        candidates = {c.lower(): c for c in df.columns}
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        desc_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ["desc", "name"])),
            None,
        )
        amt_col = next((c for c in df.columns if "amount" in c.lower()), None)
        type_col = next(
            (
                c
                for c in df.columns
                if any(k in c.lower() for k in ["type", "transaction"])
            ),
            None,
        )
        memo_col = next((c for c in df.columns if "memo" in c.lower()), None)

        out = pd.DataFrame(
            {
                "date": (
                    pd.to_datetime(df[date_col], errors="coerce")
                    if date_col
                    else pd.NaT
                ),
                "raw_type": (
                    df[type_col].astype(str)
                    if type_col
                    else pd.Series([None] * len(df))
                ),
                "description": (
                    df[desc_col].astype(str)
                    if desc_col
                    else pd.Series([None] * len(df))
                ),
                "memo": (
                    df[memo_col].astype(str)
                    if memo_col
                    else pd.Series([None] * len(df))
                ),
                "amount": (
                    pd.to_numeric(df[amt_col], errors="coerce")
                    if amt_col
                    else pd.Series([None] * len(df))
                ),
                "currency": pd.Series([None] * len(df)),
            }
        )

    out["account"] = account
    out["source_file"] = source_file

    # Normalize direction strictly from amount sign
    out["direction"] = out["amount"].apply(
        lambda x: "inflow" if pd.notna(x) and x >= 0 else "outflow"
    )

    # Drop rows with missing critical fields
    out = out.dropna(subset=["date", "amount", "description"]).reset_index(drop=True)
    return out


def load_transactions(data_dir: Path) -> pd.DataFrame:
    paths = list_csv_files(data_dir)
    frames: List[pd.DataFrame] = []
    for p in paths:
        df_raw = read_any_csv(p)
        if df_raw.empty:
            continue
        schema = detect_schema(df_raw)
        account = p.stem  # best-effort; could be refined from filename
        frames.append(parse_rows(df_raw, schema, source_file=p.name, account=account))
    if not frames:
        return pd.DataFrame(
            columns=[
                "date",
                "account",
                "source_file",
                "raw_type",
                "description",
                "memo",
                "amount",
                "currency",
                "direction",
            ]
        )
    df = pd.concat(frames, ignore_index=True)
    # Ensure types
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount"]).reset_index(drop=True)
    return df


def filter_transfers(df: pd.DataFrame, days_window: int = 3) -> pd.DataFrame:
    """Identify and remove transfers between accounts.

    A transfer is identified as a pair of transactions with:
    - Same absolute amount (one inflow, one outflow)
    - Different accounts
    - Dates within days_window of each other

    Args:
        df: DataFrame with transaction data
        days_window: Maximum days apart for matching transfers (default 3)

    Returns:
        DataFrame with transfer pairs removed
    """
    if df.empty or len(df) < 2:
        return df

    # Create a working copy with absolute amounts
    df_work = df.copy()
    df_work["abs_amount"] = df_work["amount"].abs()

    # Track indices to remove
    transfer_indices = set()

    # Group by absolute amount to find potential matches
    for abs_amt, group in df_work.groupby("abs_amount"):
        if len(group) < 2:
            continue

        # Separate inflows and outflows
        inflows = group[group["amount"] >= 0]
        outflows = group[group["amount"] < 0]

        if inflows.empty or outflows.empty:
            continue

        # Find matching pairs
        for in_idx, in_row in inflows.iterrows():
            if in_idx in transfer_indices:
                continue

            for out_idx, out_row in outflows.iterrows():
                if out_idx in transfer_indices:
                    continue

                # Check if from different accounts
                if in_row["account"] == out_row["account"]:
                    continue

                # Check if dates are within window
                try:
                    timedelta = in_row["date"] - out_row["date"]
                    # Convert to pandas Timedelta to access days attribute
                    date_diff = abs(pd.Timedelta(timedelta).days)
                except (AttributeError, TypeError, ValueError):
                    continue
                if date_diff <= days_window:
                    # Found a transfer pair
                    transfer_indices.add(in_idx)
                    transfer_indices.add(out_idx)
                    break  # Move to next inflow

    # Filter out transfer transactions
    if transfer_indices:
        df_filtered = df.drop(index=list(transfer_indices)).reset_index(drop=True)
        return df_filtered

    return df
