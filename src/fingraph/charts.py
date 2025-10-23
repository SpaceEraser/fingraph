# pyright: reportMissingTypeStubs=false, reportMissingImports=false
from __future__ import annotations

import plotly.express as px  # pyright: ignore[reportMissingTypeStubs]
import plotly.graph_objects as go  # pyright: ignore[reportMissingTypeStubs]
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]


def pie_spend_by_category(totals: pd.DataFrame) -> go.Figure:
    t = totals.copy()
    t["value"] = t["amount"].abs()
    fig = px.pie(
        t, names="category", values="value", title="Spend by category (absolute)"
    )
    return fig


def stacked_monthly_by_category(monthly: pd.DataFrame) -> go.Figure:
    d = monthly.copy()
    fig = px.bar(
        d,
        x="month",
        y="amount",
        color="category",
        title="Monthly totals by category",
        custom_data=["month", "category"],
    )
    fig.update_layout(barmode="relative")
    fig.update_traces(
        meta="stacked_monthly_by_category",
        hovertemplate="<b>%{customdata[1]}</b><br>Month: %{customdata[0]}<br>Amount: $%{y:,.2f}<extra></extra>",
    )
    return fig


def grouped_in_vs_out(monthly_inout: pd.DataFrame) -> go.Figure:
    d = monthly_inout.copy()
    d["value"] = d["amount"].abs()
    fig = px.bar(
        d,
        x="month",
        y="value",
        color="kind",
        barmode="group",
        title="Deposits vs Spend per month",
        custom_data=["month", "kind"],
    )
    fig.update_traces(
        meta="grouped_in_vs_out",
        hovertemplate="<b>%{customdata[1]}</b><br>Month: %{customdata[0]}<br>Value: $%{y:,.2f}<extra></extra>",
    )
    return fig


def net_cashflow_line(cashflow: pd.DataFrame) -> go.Figure:
    fig = px.line(cashflow, x="date", y="net", title="Net cash flow over time")
    return fig


def ml_confidence_hist(df: pd.DataFrame) -> go.Figure:
    d = df.copy()
    d = d[d["category_source"] == "ml"]
    fig = px.histogram(
        d,
        x="ml_confidence",
        nbins=20,
        title="ML confidence for classified transactions",
    )
    return fig


def treemap_by_category_merchant(df: pd.DataFrame) -> go.Figure:
    d = df.copy()
    d["value"] = d["amount"].abs()
    d["category"] = d["category"].fillna("uncategorized")
    fig = px.treemap(
        d,
        path=["category", "canonical_merchant"],
        values="value",
        title="Treemap: category → merchant spend",
    )
    return fig


def table_recurring(recurring_df: pd.DataFrame) -> go.Figure:
    if recurring_df.empty:
        fig = go.Figure()
        fig.update_layout(title_text="Recurring payments (none detected)")
        return fig
    d = recurring_df.copy()
    cols = [
        "canonical_merchant",
        "recurrence_cadence",
        "category",
        "subcategory",
        "amount",
    ]
    d = d[cols]
    d["amount"] = d["amount"].abs().map(lambda x: f"${x:,.2f}")
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[c.replace("_", " ").title() for c in cols],
                    fill_color="#667eea",
                    font_color="white",
                    align="left",
                ),
                cells=dict(values=[d[c] for c in cols], align="left"),
            )
        ]
    )
    fig.update_layout(title_text="Recurring payments")
    return fig


def table_top_uncategorized(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title_text="Top uncategorized merchants (none)")
        return fig
    d = df.copy()
    cols = ["canonical_merchant", "value"]
    d["value"] = d["value"].map(lambda x: f"${x:,.2f}")
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=["Merchant", "Total Spend"],
                    fill_color="#764ba2",
                    font_color="white",
                    align="left",
                ),
                cells=dict(values=[d[c] for c in cols], align="left"),
            )
        ]
    )
    fig.update_layout(title_text="Top uncategorized merchants (by spend)")
    return fig
