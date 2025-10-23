FinGraph – Unsupervised semantic categorization + interactive dashboard

Usage

1) Install (Python 3.13+)
   `uv pip install -e .`

2) Run the pipeline
   `uv run fingraph --data-dir ./data --out ./reports/index.html --taxonomy config/taxonomy.yaml --rules config/rules.yaml --overrides data/overrides.yaml`

Options
- --k-range 5,30    choose clustering K range
- --cache-dir ./.cache  embeddings/cache location
- --rebuild-embeddings  force recompute embeddings
- --taxonomy config/taxonomy.yaml path to taxonomy YAML
- --rules config/rules.yaml path to rules YAML
- --overrides data/overrides.yaml path to overrides YAML (highest precedence)
- --no-topics disable topic discovery
- --ignore-transfers / --no-ignore-transfers  ignore transfers between accounts (default: enabled)

Notes
- Categories are assigned via hybrid pipeline: manual overrides > rules > ML prototypes > unknown.
- Merchant names are canonicalized; you can add manual mappings in `data/overrides.yaml`.
