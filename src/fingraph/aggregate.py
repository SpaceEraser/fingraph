# pyright: reportMissingTypeStubs=false
from __future__ import annotations

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]


def enrich_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["week"] = df["date"].dt.to_period("W").astype(str)
    df["day"] = df["date"].dt.date
    df["weekday"] = df["date"].dt.day_name()
    return df


def totals_by_category(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["category"] = d["category"].fillna("uncategorized")
    return (
        d.groupby("category", dropna=False)["amount"]
        .sum()
        .reset_index()
        .sort_values("amount")
    )


def monthly_by_category(df: pd.DataFrame) -> pd.DataFrame:
    d = enrich_time(df)
    d["category"] = d["category"].fillna("uncategorized")
    return d.groupby(["month", "category"], dropna=False)["amount"].sum().reset_index()


def inflow_outflow_monthly(df: pd.DataFrame) -> pd.DataFrame:
    d = enrich_time(df)
    pivot = (
        d.assign(kind=d["direction"])
        .groupby(["month", "kind"])["amount"]
        .sum()
        .reset_index()
    )
    return pivot


def cashflow_over_time(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    s = df.set_index("date")["amount"].resample(freq).sum().fillna(0)
    return s.reset_index().rename(columns={"amount": "net"})


def top_merchants(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    return (
        df.groupby("description")["amount"]
        .sum()
        .sort_values()
        .head(top_n)
        .reset_index()
    )


def recurring_payments(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d = d[d.get("is_recurring") == True]
    if d.empty:
        return d
    return (
        d.groupby(
            ["canonical_merchant", "recurrence_cadence", "category", "subcategory"],
            dropna=False,
        )["amount"]
        .sum()
        .reset_index()
        .assign(value=lambda x: x["amount"].abs())
        .sort_values("value", ascending=False)
    )


def top_uncategorized_merchants(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    d = df.copy()
    mask_uncat = d["category"].isna() | (
        d["category"].astype(str).str.lower() == "uncategorized"
    )
    d = d[mask_uncat & (d["direction"] == "outflow")]
    if d.empty:
        return d
    g = (
        d.assign(value=d["amount"].abs())
        .groupby("canonical_merchant", dropna=False)["value"]
        .sum()
        .reset_index()
        .sort_values("value", ascending=False)
        .head(top_n)
    )
    return g


def kpis(df: pd.DataFrame) -> dict:
    inflow = df.loc[df["direction"] == "inflow", "amount"].sum()
    outflow = -df.loc[df["direction"] == "outflow", "amount"].sum()
    net = inflow - outflow
    return {"inflow": float(inflow), "outflow": float(outflow), "net": float(net)}
