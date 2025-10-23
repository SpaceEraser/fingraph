# pyright: reportMissingTypeStubs=false, reportMissingImports=false
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import plotly.io as pio  # pyright: ignore[reportMissingTypeStubs]


TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>FinGraph Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
      * {
        box-sizing: border-box;
        margin: 0;
        padding: 0;
      }

      body {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
        padding: 20px;
      }

      .container {
        max-width: 1400px;
        margin: 0 auto;
        background: white;
        border-radius: 16px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        padding: 32px;
      }

      header {
        margin-bottom: 32px;
        padding-bottom: 20px;
        border-bottom: 3px solid #667eea;
      }

      h1 {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a202c;
        margin-bottom: 8px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }

      .subtitle {
        color: #718096;
        font-size: 0.95rem;
      }

      .kpis {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        gap: 20px;
        margin-bottom: 40px;
      }

      .kpi-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        transition: transform 0.2s, box-shadow 0.2s;
      }

      .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.5);
      }

      .kpi-label {
        font-size: 0.875rem;
        font-weight: 500;
        opacity: 0.95;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
      }

      .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
      }

      .section-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2d3748;
        margin: 40px 0 20px 0;
        padding-bottom: 12px;
        border-bottom: 2px solid #e2e8f0;
      }

      .section-title:first-of-type {
        margin-top: 0;
      }

      .chart-grid {
        display: grid;
        gap: 24px;
        margin-bottom: 32px;
      }

      .chart-grid-2col {
        grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
      }

      .chart-grid-1col {
        grid-template-columns: 1fr;
      }

      .chart-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        transition: box-shadow 0.2s;
        overflow: hidden;
      }

      .chart-card:hover {
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
      }

      .chart-wrapper {
        width: 100%;
        height: 450px;
        position: relative;
      }

      .chart-wrapper-tall {
        height: 550px;
      }

      .chart-wrapper-short {
        height: 400px;
      }

      .chart-wrapper > div {
        width: 100% !important;
        height: 100% !important;
      }

      .plotly-graph-div {
        width: 100% !important;
        height: 100% !important;
      }

      footer {
        text-align: center;
        padding-top: 32px;
        margin-top: 32px;
        border-top: 1px solid #e2e8f0;
        color: #718096;
        font-size: 0.875rem;
      }

      @media (max-width: 768px) {
        .container {
          padding: 20px;
        }

        h1 {
          font-size: 2rem;
        }

        .kpis {
          grid-template-columns: 1fr;
        }

        .chart-grid-2col {
          grid-template-columns: 1fr;
        }

        .chart-wrapper {
          height: 350px;
        }

        .chart-wrapper-tall {
          height: 450px;
        }
      }

      @media print {
        body {
          background: white;
          padding: 0;
        }

        .container {
          box-shadow: none;
        }

        .chart-card:hover {
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        }

        .modal-overlay {
          display: none !important;
        }
      }

      /* Transaction Modal Styles */
      .modal-overlay {
        display: none;
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.6);
        backdrop-filter: blur(4px);
        z-index: 9999;
        align-items: center;
        justify-content: center;
        padding: 20px;
        animation: fadeIn 0.2s ease-out;
      }

      .modal-overlay.active {
        display: flex;
      }

      .modal-content {
        background: white;
        border-radius: 16px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        max-width: 1200px;
        width: 100%;
        max-height: 90vh;
        display: flex;
        flex-direction: column;
        animation: slideUp 0.3s ease-out;
      }

      .modal-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 24px 32px;
        border-radius: 16px 16px 0 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
      }

      .modal-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
      }

      .modal-close {
        background: rgba(255, 255, 255, 0.2);
        border: none;
        color: white;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        font-size: 1.5rem;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: background 0.2s;
      }

      .modal-close:hover {
        background: rgba(255, 255, 255, 0.3);
      }

      .modal-body {
        padding: 24px 32px;
        overflow-y: auto;
        flex: 1;
      }

      .modal-search {
        margin-bottom: 20px;
        display: flex;
        gap: 12px;
        align-items: center;
        flex-wrap: wrap;
      }

      .modal-search input {
        flex: 1;
        min-width: 250px;
        padding: 12px 16px;
        border: 2px solid #e2e8f0;
        border-radius: 8px;
        font-size: 0.95rem;
        font-family: inherit;
        transition: border-color 0.2s;
      }

      .modal-search input:focus {
        outline: none;
        border-color: #667eea;
      }

      .modal-stats {
        display: flex;
        gap: 20px;
        color: #4a5568;
        font-size: 0.95rem;
      }

      .modal-stats strong {
        color: #2d3748;
        font-weight: 600;
      }

      .transactions-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.9rem;
      }

      .transactions-table thead {
        position: sticky;
        top: 0;
        background: #667eea;
        color: white;
        z-index: 10;
      }

      .transactions-table th {
        padding: 12px;
        text-align: left;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.8rem;
        letter-spacing: 0.5px;
        cursor: pointer;
        user-select: none;
      }

      .transactions-table th.sort-asc::after,
      .transactions-table th.sort-desc::after {
        content: '';
        display: inline-block;
        margin-left: 6px;
        border: 6px solid transparent;
      }

      .transactions-table th.sort-asc::after {
        border-bottom-color: white;
        transform: translateY(-2px);
      }

      .transactions-table th.sort-desc::after {
        border-top-color: white;
        transform: translateY(2px);
      }

      .transactions-table tbody tr {
        border-bottom: 1px solid #e2e8f0;
        transition: background 0.15s;
      }

      .transactions-table tbody tr:hover {
        background: #f7fafc;
      }

      .transactions-table td {
        padding: 12px;
        color: #4a5568;
      }

      .transactions-table .amount-positive {
        color: #38a169;
        font-weight: 600;
      }

      .transactions-table .amount-negative {
        color: #e53e3e;
        font-weight: 600;
      }

      .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: #718096;
      }

      .empty-state-icon {
        font-size: 3rem;
        margin-bottom: 16px;
        opacity: 0.5;
      }

      @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
      }

      @keyframes slideUp {
        from {
          transform: translateY(20px);
          opacity: 0;
        }
        to {
          transform: translateY(0);
          opacity: 1;
        }
      }

      @media (max-width: 768px) {
        .modal-content {
          max-height: 95vh;
        }

        .modal-header {
          padding: 20px;
        }

        .modal-body {
          padding: 20px;
        }

        .modal-title {
          font-size: 1.2rem;
        }

        .transactions-table {
          font-size: 0.8rem;
        }

        .transactions-table th,
        .transactions-table td {
          padding: 8px 6px;
        }

        .modal-stats {
          flex-direction: column;
          gap: 8px;
        }
      }
    </style>
  </head>
  <body>
    <div class="container">
      <header>
        <h1>FinGraph Dashboard</h1>
        <div class="subtitle">Financial Overview & Analysis</div>
      </header>

      <div class="kpis">
        <div class="kpi-card">
          <div class="kpi-label">Total Inflow</div>
          <div class="kpi-value">{{ inflow }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Total Outflow</div>
          <div class="kpi-value">{{ outflow }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Net</div>
          <div class="kpi-value">{{ net }}</div>
        </div>
      </div>

      {{ figures | safe }}

      <div class="section-title">Notes</div>
      <p style="color:#4A5568;margin-top:8px">Categories come from overrides → rules → ML. Low-confidence ML classifications are shown in the histogram above for review.</p>

      <footer>
        Generated by FinGraph
      </footer>
    </div>

    <!-- Transaction Details Modal -->
    <div id="transactionModal" class="modal-overlay">
      <div class="modal-content">
        <div class="modal-header">
          <h2 class="modal-title" id="modalTitle">Transactions</h2>
          <button class="modal-close" id="modalClose">&times;</button>
        </div>
        <div class="modal-body">
          <div class="modal-search">
            <input
              type="text"
              id="transactionSearch"
              placeholder="Search transactions..."
            />
            <div class="modal-stats">
              <span><strong>Count:</strong> <span id="transactionCount">0</span></span>
              <span><strong>Total:</strong> <span id="transactionTotal">$0.00</span></span>
            </div>
          </div>
          <div id="transactionTableContainer"></div>
        </div>
      </div>
    </div>

    <script>
      // Transaction data embedded from Python
      const TRANSACTIONS = {{ transaction_data }};

      // Modal management
      const modal = document.getElementById('transactionModal');
      const modalClose = document.getElementById('modalClose');
      const modalTitle = document.getElementById('modalTitle');
      const searchInput = document.getElementById('transactionSearch');
      const tableContainer = document.getElementById('transactionTableContainer');
      const countSpan = document.getElementById('transactionCount');
      const totalSpan = document.getElementById('transactionTotal');

      let currentTransactions = [];

      // Close modal handlers
      modalClose.addEventListener('click', closeModal);
      modal.addEventListener('click', (e) => {
        if (e.target === modal) closeModal();
      });
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeModal();
      });

      function closeModal() {
        modal.classList.remove('active');
      }

      function openModal() {
        modal.classList.add('active');
      }

      // Format currency
      function formatCurrency(amount) {
        const abs = Math.abs(amount);
        const sign = amount < 0 ? '-' : '';
        return sign + '$' + abs.toLocaleString('en-US', {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2
        });
      }

      // Format date
      function formatDate(dateStr) {
        const date = new Date(dateStr);
        return date.toLocaleDateString('en-US', {
          year: 'numeric',
          month: 'short',
          day: 'numeric'
        });
      }

      // Render transactions table
      let currentSort = { key: null, direction: 'asc' };

      const SORT_CONFIG = {
        date: { type: 'date' },
        description: { type: 'text' },
        canonical_merchant: { type: 'text' },
        category: { type: 'text' },
        subcategory: { type: 'text' },
        account: { type: 'text' },
        amount: { type: 'number' },
      };

      function compareValues(a, b, type) {
        if (type === 'number') {
          const na = Number(a) || 0;
          const nb = Number(b) || 0;
          return na - nb;
        }
        if (type === 'date') {
          const da = a ? new Date(a).getTime() : 0;
          const db = b ? new Date(b).getTime() : 0;
          return da - db;
        }
        const ta = (a || '').toString().toLowerCase();
        const tb = (b || '').toString().toLowerCase();
        if (ta < tb) return -1;
        if (ta > tb) return 1;
        return 0;
      }

      function sortTransactions(transactions) {
        const { key, direction } = currentSort;
        if (!key) return [...transactions];
        const { type } = SORT_CONFIG[key] || { type: 'text' };
        const sorted = [...transactions].sort((a, b) => {
          const cmp = compareValues(a[key], b[key], type);
          return direction === 'asc' ? cmp : -cmp;
        });
        return sorted;
      }

      function renderTransactions(transactions, searchTerm = '') {
        currentTransactions = transactions;

        // Filter by search term
        let filtered = transactions;
        if (searchTerm) {
          const term = searchTerm.toLowerCase();
          filtered = transactions.filter(t =>
            (t.description || '').toLowerCase().includes(term) ||
            (t.canonical_merchant || '').toLowerCase().includes(term) ||
            (t.category || '').toLowerCase().includes(term) ||
            (t.subcategory || '').toLowerCase().includes(term) ||
            (t.account || '').toLowerCase().includes(term)
          );
        }

        // Apply sorting
        filtered = sortTransactions(filtered);

        // Update stats
        countSpan.textContent = filtered.length;
        const total = filtered.reduce((sum, t) => sum + (t.amount || 0), 0);
        totalSpan.textContent = formatCurrency(total);

        // Render table
        if (filtered.length === 0) {
          tableContainer.innerHTML = `
            <div class="empty-state">
              <div class="empty-state-icon">📭</div>
              <p>No transactions found</p>
            </div>
          `;
          return;
        }

        const rows = filtered.map(t => {
          const amountClass = (t.amount || 0) >= 0 ? 'amount-positive' : 'amount-negative';
          return `
            <tr>
              <td data-value="${t.date || ''}">${formatDate(t.date)}</td>
              <td data-value="${t.description || ''}">${t.description || 'N/A'}</td>
              <td data-value="${t.canonical_merchant || ''}">${t.canonical_merchant || 'N/A'}</td>
              <td data-value="${t.category || ''}">${t.category || 'Uncategorized'}</td>
              <td data-value="${t.subcategory || ''}">${t.subcategory || '-'}</td>
              <td data-value="${t.account || ''}">${t.account || '-'}</td>
              <td data-value="${t.amount || 0}" class="${amountClass}">${formatCurrency(t.amount || 0)}</td>
            </tr>
          `;
        }).join('');

        const headers = `
          <tr>
            <th data-key="date">Date</th>
            <th data-key="description">Description</th>
            <th data-key="canonical_merchant">Merchant</th>
            <th data-key="category">Category</th>
            <th data-key="subcategory">Subcategory</th>
            <th data-key="account">Account</th>
            <th data-key="amount">Amount</th>
          </tr>
        `;

        tableContainer.innerHTML = `
          <table class="transactions-table">
            <thead>
              ${headers}
            </thead>
            <tbody>
              ${rows}
            </tbody>
          </table>
        `;

        applySortIndicators();
        attachHeaderSortHandlers();
      }

      function toggleSort(key) {
        if (!SORT_CONFIG[key]) return;
        if (currentSort.key === key) {
          currentSort.direction = currentSort.direction === 'asc' ? 'desc' : 'asc';
        } else {
          currentSort.key = key;
          currentSort.direction = 'asc';
        }
        renderTransactions(currentTransactions, searchInput.value);
      }

      function attachHeaderSortHandlers() {
        const headers = tableContainer.querySelectorAll('th[data-key]');
        headers.forEach((th) => {
          th.addEventListener('click', () => {
            const key = th.getAttribute('data-key');
            toggleSort(key);
          });
        });
      }

      function applySortIndicators() {
        const headers = tableContainer.querySelectorAll('th[data-key]');
        headers.forEach((th) => {
          const key = th.getAttribute('data-key');
          th.classList.remove('sort-asc', 'sort-desc');
          th.setAttribute('aria-sort', 'none');
          if (currentSort.key === key) {
            const direction = currentSort.direction === 'asc' ? 'ascending' : 'descending';
            th.classList.add(currentSort.direction === 'asc' ? 'sort-asc' : 'sort-desc');
            th.setAttribute('aria-sort', direction);
          }
        });
      }

      // Search handler
      searchInput.addEventListener('input', (e) => {
        renderTransactions(currentTransactions, e.target.value);
      });

      // Show transactions for a specific filter
      function showTransactions(title, filterFn) {
        const filtered = TRANSACTIONS.filter(filterFn);

        // Sort by date descending
        filtered.sort((a, b) => new Date(b.date) - new Date(a.date));

        modalTitle.textContent = title;
        searchInput.value = '';
        renderTransactions(filtered);
        openModal();
      }

      // Attach click handlers to all Plotly charts
      document.addEventListener('DOMContentLoaded', () => {
        const plots = document.querySelectorAll('.plotly-graph-div');

        plots.forEach((plot) => {
          plot.on('plotly_click', (data) => {
            if (!data.points || data.points.length === 0) return;

            const point = data.points[0];
            let title = 'Transactions';
            let filterFn = () => true;

            const customData = point.customdata || [];
            const meta = point.data && point.data.meta;
            const traceType = point.data && point.data.type;

            // Pie chart - filter by category
            if (traceType === 'pie' && point.label) {
              const category = point.label;
              title = `Transactions: ${category}`;
              filterFn = t => (t.category || 'uncategorized') === category;
            }
            // Stacked bar - filter by category and month using custom data
            else if (meta === 'stacked_monthly_by_category') {
              const [month, category] = customData;
              title = `Transactions: ${category}`;
              if (month) {
                title += ` (${month})`;
              }
              filterFn = t => {
                const tMonth = new Date(t.date).toISOString().substring(0, 7);
                const tCategory = (t.category || 'uncategorized');
                return tCategory === category && (!month || tMonth === month);
              };
            }
            // Grouped bar - filter by kind (direction) and month
            else if (meta === 'grouped_in_vs_out') {
              const [month, kind] = customData;
              const direction = (kind || '').toLowerCase();
              title = `Transactions: ${direction === 'inflow' ? 'Deposits' : 'Spend'}`;
              if (month) {
                title += ` (${month})`;
              }
              filterFn = t => {
                const tMonth = new Date(t.date).toISOString().substring(0, 7);
                const tDirection = (t.direction || '').toLowerCase();
                return tDirection === direction && (!month || tMonth === month);
              };
            }
            // Treemap - filter by category or merchant
            else if (traceType === 'treemap' && point.label !== undefined) {
              const label = point.label;
              title = `Transactions: ${label}`;

              // Try to determine if this is a category or merchant
              const isCategory = point.parent === '';
              if (isCategory) {
                filterFn = t => (t.category || 'uncategorized') === label;
              } else {
                // It's a merchant - filter by merchant
                filterFn = t => (t.canonical_merchant || '') === label;

                // If we can get parent category, filter by both
                if (point.parent) {
                  const category = point.parent;
                  title = `Transactions: ${category} → ${label}`;
                  filterFn = t =>
                    (t.category || 'uncategorized') === category &&
                    (t.canonical_merchant || '') === label;
                }
              }
            }

            showTransactions(title, filterFn);
          });
        });

        // Resize all charts to fit their containers properly
        plots.forEach((plot) => {
          Plotly.Plots.resize(plot);
        });
      });
    </script>
  </body>
  </html>
"""


def render_html(
    figures, kpis: Dict[str, float], df: Optional[pd.DataFrame] = None
) -> str:
    # Serialize transaction data to JSON
    transaction_json = "[]"
    if df is not None and not df.empty:
        # Select relevant columns for display
        cols_to_include = [
            "date",
            "description",
            "canonical_merchant",
            "amount",
            "category",
            "subcategory",
            "account",
            "direction",
        ]
        # Filter to only include columns that exist in the dataframe
        available_cols = [c for c in cols_to_include if c in df.columns]
        df_subset = df[available_cols].copy()

        # Convert date to ISO string format
        if "date" in df_subset.columns:
            df_subset["date"] = pd.to_datetime(df_subset["date"]).dt.strftime(
                "%Y-%m-%d"
            )

        # Replace NaN with None for proper JSON serialization
        df_subset = df_subset.where(pd.notna(df_subset), None)

        # Convert to JSON
        transaction_json = df_subset.to_json(orient="records", date_format="iso")

    # Convert all figures to HTML
    figs_html = []
    for fig in figures:
        # Update figure layout to be responsive
        fig.update_layout(
            autosize=True,
            margin=dict(l=40, r=40, t=60, b=40),
            font=dict(
                family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
                size=12,
            ),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        figs_html.append(
            pio.to_html(
                fig,
                include_plotlyjs=False,
                full_html=False,
                config={"responsive": True},
            )
        )

    # Organize charts into sections with appropriate layouts
    # Expected order from cli.py:
    # 0: pie_spend_by_category
    # 1: stacked_monthly_by_category
    # 2: grouped_in_vs_out
    # 3: net_cashflow_line
    # 4: treemap_by_category_merchant
    # 5: ml_confidence_hist
    # 6: table_recurring
    # 7: table_top_uncategorized

    chart_sections = []

    # Overview section - Pie chart (spending breakdown)
    if len(figs_html) > 0:
        chart_sections.append(
            f"""
        <h2 class="section-title">Spending Breakdown</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper chart-wrapper-short">
              {figs_html[0]}
            </div>
          </div>
        </div>
        """
        )

    # Time series section - Monthly stacked and cashflow line
    if len(figs_html) > 1:
        monthly_charts = []
        if len(figs_html) > 1:
            monthly_charts.append(
                f"""
            <div class="chart-card">
              <div class="chart-wrapper">
                {figs_html[1]}
              </div>
            </div>
            """
            )
        if len(figs_html) > 3:
            monthly_charts.append(
                f"""
            <div class="chart-card">
              <div class="chart-wrapper">
                {figs_html[3]}
              </div>
            </div>
            """
            )

        chart_sections.append(
            f"""
        <h2 class="section-title">Trends Over Time</h2>
        <div class="chart-grid chart-grid-2col">
          {''.join(monthly_charts)}
        </div>
        """
        )

    # Inflow vs Outflow comparison
    if len(figs_html) > 2:
        chart_sections.append(
            f"""
        <h2 class="section-title">Cash Flow Analysis</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper">
              {figs_html[2]}
            </div>
          </div>
        </div>
        """
        )

    # Detailed breakdown - Treemap
    if len(figs_html) > 4:
        chart_sections.append(
            f"""
        <h2 class="section-title">Detailed Transaction Breakdown</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper chart-wrapper-tall">
              {figs_html[4]}
            </div>
          </div>
        </div>
        """
        )

    # ML Confidence
    if len(figs_html) > 5:
        chart_sections.append(
            f"""
        <h2 class="section-title">Model Confidence</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper chart-wrapper-short">
              {figs_html[5]}
            </div>
          </div>
        </div>
        """
        )

    # Recurring payments table
    if len(figs_html) > 6:
        chart_sections.append(
            f"""
        <h2 class="section-title">Recurring Payments</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper chart-wrapper-short">
              {figs_html[6]}
            </div>
          </div>
        </div>
        """
        )

    # Top uncategorized merchants table
    if len(figs_html) > 7:
        chart_sections.append(
            f"""
        <h2 class="section-title">Top Uncategorized Merchants</h2>
        <div class="chart-grid chart-grid-1col">
          <div class="chart-card">
            <div class="chart-wrapper chart-wrapper-short">
              {figs_html[7]}
            </div>
          </div>
        </div>
        """
        )

    figures_blob = "".join(chart_sections)

    # Format currency values
    def format_currency(value: float) -> str:
        abs_value = abs(value)
        sign = "-" if value < 0 else ""
        return f"{sign}${abs_value:,.2f}"

    # Simple inline formatting; no external templating dependency
    return (
        TEMPLATE.replace("{{ inflow }}", format_currency(kpis["inflow"]))
        .replace("{{ outflow }}", format_currency(kpis["outflow"]))
        .replace("{{ net }}", format_currency(kpis["net"]))
        .replace("{{ figures | safe }}", figures_blob)
        .replace("{{ transaction_data }}", transaction_json)
    )


def write_report(
    out_path: Path,
    figures,
    kpis: Dict[str, float],
    df: Optional[pd.DataFrame] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(figures, kpis, df)
    out_path.write_text(html, encoding="utf-8")
