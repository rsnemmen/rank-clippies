# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python CLI (`rank_models.py`, with shared math in `ranking_math.py`) that aggregates LLM benchmark leaderboards into a unified ranking: each score is normalized to its gap from the best tracked model, aggregated by median, with rank ranges and tiers from a benchmark bootstrap. See `AGENTS.md` for full methodology details.

**Repository:** https://github.com/rsnemmen/rank-clippies

## Commands

```bash
# Run rankings  (valid categories: general, coding, agentic, stem)
python rank_models.py general
python rank_models.py coding -p
python rank_models.py general -d -p   # debug + plot
python rank_models.py general -p -q   # plot with quadrant overlays

# Type checking
mypy rank_models.py --strict

# Lint / format
ruff check rank_models.py --fix
ruff format rank_models.py

# Tests / validation
python -m pytest tests/ -v
make validate   # ruff + mypy --strict + pytest + JSON export smoke test
```

## Architecture

Stdlib-only for core; pandas/matplotlib/numpy are imported lazily inside plotting functions only.

`ranking_math.py` (shared with `ranking_history.py` / `animate_rankings.py`):
- `calculate_rankings(benchmarks)` — normalized gaps, median, coverage shrinkage toward `shrinkage_prior` (`SHRINK_K`, `SHRINK_QUANTILE`), asymmetric IQR
- `bootstrap_scores(benchmarks)` — resamples benchmarks with replacement (`N_BOOT`, fixed seed)
- `rank_intervals(replicates, results)` / `assign_tiers(results, replicates)` — 68% rank ranges and contiguous tiers

`rank_models.py`:
- `_load_benchmarks_toml(filepath)` / `_load_models_toml(filepath)` — load TOML data via `tomllib`
- `load_data(category)` — loads the benchmarks, models and LiveBench task costs, validates benchmark schema, filters by category tag, and returns `(benchmarks, cost_dict, open_dict, company_dict, title, benchmark_names, task_costs)`
- `_compute_raw(category)` — returns a `RawRanking` NamedTuple: ranked tuples, raw model scores, metadata, and bootstrap replicates
- `compute_rankings(category)` — builds the JSON-serializable shape consumed by the static website (adds `rank_lo`/`rank_hi`)
- `main()` — handles CLI parsing, ASCII table output, optional plotting, and `--export-json`
- `categorize_tiers(results, replicates)` — wraps `assign_tiers` and prints the `--debug` trace
- `create_plot()` — scatter plot of performance vs. USD per attempted LiveBench task on a log-scale X-axis. The optional `-q`/`--quadrants` flag shades and labels four regions using geometric-mean task cost and median score as midpoints.
- `create_ranking_plot()` — horizontal ranking chart; saves `<basename>_ranking.png`

## Project Structure

```
.
├── rank_models.py          # CLI, plots, and JSON export
├── ranking_math.py         # Shared normalization, aggregation, bootstrap tiering
├── data/
│   ├── benchmarks.toml     # Benchmark definitions and scores
│   ├── models.toml         # Token price, LiveBench ID, open-weight and company metadata
│   └── task_costs.toml     # Generated LiveBench task costs by exact model version
├── docs/
│   ├── app.js              # Static website logic
│   ├── assets/logos/       # Company logo PNGs (white monochrome, transparent bg)
│   ├── data/               # Generated JSON consumed by the website
│   └── index.html
├── figures/                # Generated PNG plots (ignored)
├── scripts/
│   ├── refresh_task_costs.py  # Update the offline task costs from LiveBench
│   └── fetch_logos.py      # One-time helper to download/rasterize logos (needs cairosvg)
└── tests/
    └── test_rank_models.py
```

## Data File Format

Two centralized TOML files in `data/`, parsed with standard-library `tomllib`:

**`data/benchmarks.toml`** — one table per benchmark:
```toml
[benchmark_name]
categories = ["general", "stem"]  # one or more category tags
min_score = 13.2                  # score-based: floor value
# OR known_totals = 347           # rank-based: total models evaluated

[benchmark_name.scores]
model_a = 94.2
# Omit models that were not evaluated on this benchmark.
```
- Score-based (`min_score`): gap = (best − score) / (best − min_score); higher score = better
- Rank-based (`known_totals`): gap = rank / total; lower rank number = better
- Omitted scores mean the model was not evaluated on that benchmark
- Valid category tags: `general`, `coding`, `agentic`, `stem` (defined in `CATEGORIES` in `rank_models.py`)

**`data/models.toml`** — one table per model, alphabetical by model name:
```toml
[model_name]
cost = 510        # USD per 1M tokens (input + output)
open = false      # open-weight models get diamond markers in plots
company = "openai"  # logo slug → docs/assets/logos/<company>.png

[open_model]
cost = 23
open = true
company = "google"
```
- Missing `cost` means pricing is unknown
- `open = true` gets a diamond marker in scatter plots; `false` = circle
- `company` is an optional logo slug (lowercase); omit for unknown/anonymous vendors.
  Company logos are white monochrome transparent PNGs in `docs/assets/logos/`. Run
  `python scripts/fetch_logos.py` (requires `pip install cairosvg`) to regenerate logos when
  adding a new company; commit the resulting PNGs. The `company` value flows into the
  website JSON and is used by `create_plot()` to overlay logos on scatter-plot markers.

## Code Style

- Python 3.10+; use `dict[str, ...]` and `str | None` union syntax
- 4-space indent, ~100-char line length, double-quoted strings, f-strings for formatting
- All function parameters and return types annotated
- Errors → `sys.exit()` or `print(..., file=sys.stderr)`; info → stdout
- Optional dependency import pattern: `try: import pandas ... except ImportError: sys.exit(...)`
