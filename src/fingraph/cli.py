from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from .ingest import load_transactions, filter_transfers
from .categorize import cluster_transactions
from .aggregate import (
    totals_by_category,
    monthly_by_category,
    inflow_outflow_monthly,
    cashflow_over_time,
    kpis as compute_kpis,
    recurring_payments,
    top_uncategorized_merchants,
)
from .charts import (
    pie_spend_by_category,
    stacked_monthly_by_category,
    grouped_in_vs_out,
    net_cashflow_line,
    treemap_by_category_merchant,
    ml_confidence_hist,
    table_recurring,
    table_top_uncategorized,
)
from .report import write_report


app = typer.Typer(add_completion=False)


@app.command()
def run(
    data_dir: Path = typer.Option(
        Path("./data"), help="Directory containing CSV files"
    ),
    out: Path = typer.Option(
        Path("./reports/index.html"), help="Output HTML dashboard path"
    ),
    cache_dir: Path = typer.Option(
        Path(".cache"), help="Cache directory for models/embeddings"
    ),
    k_range: str = typer.Option("5,30", help="K range for clustering, format: min,max"),
    rebuild_embeddings: bool = typer.Option(
        False, help="Force recomputation of embeddings"
    ),
    taxonomy: Path = typer.Option(
        Path("config/taxonomy.yaml"), help="Path to taxonomy YAML"
    ),
    rules: Path = typer.Option(Path("config/rules.yaml"), help="Path to rules YAML"),
    overrides: Path = typer.Option(
        Path("data/overrides.yaml"), help="Path to overrides YAML"
    ),
    no_topics: bool = typer.Option(False, help="Disable topic discovery"),
    ignore_transfers: bool = typer.Option(
        True, help="Ignore transfers between accounts"
    ),
):
    """Ingest CSVs, cluster transactions, and render an interactive dashboard."""
    k_min, k_max = [int(x) for x in k_range.split(",", 1)]
    print("[bold]Loading transactions...[/bold]")
    df = load_transactions(Path(data_dir))
    if df.empty:
        print("[yellow]No transactions found in data directory.[/yellow]")
        raise typer.Exit(code=0)

    if ignore_transfers:
        print("[bold]Filtering transfers...[/bold]")
        df = filter_transfers(df)

    print("[bold]Clustering transactions...[/bold]")
    dfc = cluster_transactions(
        df,
        cache_dir=Path(cache_dir),
        k_range=(k_min, k_max),
        rebuild_embeddings=rebuild_embeddings,
        taxonomy_path=taxonomy,
        rules_path=rules,
        overrides_path=overrides,
        enable_topics=(not no_topics),
    )

    print("[bold]Computing aggregates...[/bold]")
    totals = totals_by_category(dfc)
    monthly = monthly_by_category(dfc)
    inout = inflow_outflow_monthly(dfc)
    flow = cashflow_over_time(dfc)
    metrics = compute_kpis(dfc)
    rec_table = recurring_payments(dfc)
    uncat = top_uncategorized_merchants(dfc)

    print("[bold]Building charts...[/bold]")
    figs = [
        pie_spend_by_category(totals),
        stacked_monthly_by_category(monthly),
        grouped_in_vs_out(inout),
        net_cashflow_line(flow),
        treemap_by_category_merchant(dfc),
        ml_confidence_hist(dfc),
        table_recurring(rec_table),
        table_top_uncategorized(uncat),
    ]

    print(f"[bold]Writing report to {out}[/bold]")
    write_report(Path(out), figs, metrics, dfc)
    print("[green]Done.[/green]")


def main():  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
