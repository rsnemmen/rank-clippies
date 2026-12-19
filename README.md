# LLM Benchmark Aggregator

A command-line tool that computes a unified model ranking from multiple benchmark leaderboards. It normalizes each benchmark score to a common 0–1 scale (the gap to the best tracked model), takes the median across benchmarks, shrinks models with few benchmarks toward a below-average result, and outputs a single sorted table so you can compare models at a glance. Rank ranges and tiers come from resampling the benchmarks, so they show how much each position depends on which benchmarks happen to be included.

Scatter plots compare performance with the estimated dollar cost of attempting one LiveBench task in the selected category. Colors show performance tiers. The terminal table keeps its relative token-price comparison.

## Quick start

```shell
# evaluate across general reasoning leaderboards 
python rank_models.py general  
```

Valid categories: `general`, `coding`, `agentic`, `stem`.

The above command will produce the following output:

```text
+-----------------------------------------------------------------------------------------------------+
| Rank  | Model                   | Rank range | Gap    | -IQR   | +IQR   | # Benchmarks  | Rel. Cost |
+-----------------------------------------------------------------------------------------------------+
| 1     | fable                   | 1-2        | 0.043  | 0.000  | 0.029  | 9             | 1.000     |
| 2     | opus                    | 2-5        | 0.089  | 0.026  | 0.103  | 10            | 0.500     |
| 3     | astra                   | 3-6        | 0.093  | 0.009  | 0.072  | 9             | 1.000     |
| 4     | carbon                  | 3-6        | 0.125  | 0.071  | 0.058  | 9             | 0.250     |
| 5     | neon                    | 2-5        | 0.125  | 0.068  | 0.005  | 7             | 0.375     |
| 6     | sonnet                  | 4-8        | 0.154  | 0.048  | 0.056  | 8             | 0.250     |
...
```

`mimo*` and `kimi*` have better raw medians than `grok`, but they rest on only three and two benchmarks: shrinkage (Methodology §3) places them 11th and 12th, and resampling the benchmarks puts `kimi` anywhere from 9th to 20th.

For the plots:

```shell
# generate performance plot for general reasoning
python rank_models.py general --plot

# generate scatter plot with quadrant overlays
python rank_models.py general --plot --quadrants
```

Plots are written to `figures/General intelligence.png` and `figures/General intelligence_ranking.png` (the `figures/` directory is created automatically).

![General intelligence vs. LiveBench cost per task](docs/general.png)

**Figure 1. General intelligence vs. cost per task.** The vertical axis shows the adjusted median gap to the best tracked model as a percentage of each benchmark's range (0 = best). The horizontal axis shows USD per attempted task on a base-10 log scale. The Pareto frontier connects models that improve on every cheaper model, with one point for the best score at each qualifying price. Colors indicate performance tiers, circles indicate proprietary models, and diamonds indicate open-weight models. Error bars show the spread between the first and third quartiles of a model's benchmark gaps for models with at least three benchmarks.

![General intelligence rankings](docs/general_ranking.png)

**Figure 2. Model ranking (general intelligence).** Larger markers indicate higher cost per task. Small semi-transparent dots show the individual per-benchmark gaps, revealing the spread, skewness, and outliers behind each aggregate score. The `[a–b]` after each name is the model's 68% rank range from resampling benchmarks.

To regenerate plots for all four categories in one shot:

```shell
make refresh-plots
```

`make refresh-plots` loops over `general`, `coding`, `agentic`, and `stem`, calling `rank_models.py --plot --quadrants <category>` for each and writing all PNGs into `figures/`.

If you want to mirror those PNGs into another directory, set `WEBSITE_PLOTS_DIR`:

```shell
make refresh-plots WEBSITE_PLOTS_DIR=/path/to/site/assets
```

For more detailed information about the ranking procedure and for debugging:

```
# show detailed tiering diagnostics
python rank_models.py general --debug

# combine debug and plot
python rank_models.py general -d -p
```


### Requirements

**Core functionality:** Python 3.10+ (standard library only)

**Plotting feature (optional):** pandas, matplotlib, numpy
```bash
pip install pandas matplotlib numpy  # only needed for --plot flag
```

### Command-line Arguments

```
python rank_models.py [category] [-p|--plot] [-d|--debug] [-q|--quadrants]
```

| Argument | Description |
|----------|-------------|
| `category` | Ranking category to compute. One of `general`, `coding`, `agentic`, `stem`. Defaults to `coding` if not provided. |
| `-p`, `--plot` | Generate a performance-versus-cost scatter plot with a Pareto frontier and a separate ranking plot with tiers. Written to `figures/<Category title>.png` and `figures/<Category title>_ranking.png`. |
| `-d`, `--debug` | Show detailed tiering diagnostics: each tier leader, every candidate's bootstrap probability of matching it, and the final tier assignments. |
| `-q`, `--quadrants` | Overlay quadrant dividers and labels on the scatter plot. Divides the chart into four regions — **Best value** (low cost, high perf), **Premium** (high cost, high perf), **Budget** (low cost, low perf), **Avoid** (high cost, low perf) — using the geometric mean of cost and median score as midpoints. Requires `--plot`. |

### Automation shortcuts

```bash
make refresh-task-costs
make refresh-plots
make refresh-ranking-data
make test
make validate
```

- `make refresh-task-costs` downloads the pinned LiveBench CSVs and updates the offline task costs.
- `make refresh-plots` regenerates all plot PNGs for the four categories.
- `make refresh-ranking-data` rewrites website JSON under `docs/data/`.
- `make test` runs `pytest tests/ -v`.
- `make validate` runs `ruff`, `mypy --strict`, `make test`, and a temporary-directory JSON export smoke test.

## Input format for data files

Active model data lives in TOML files under `data/`, parsed with Python's
standard-library `tomllib`. `data/retired.toml` is a historical archive and is not loaded
into rankings or website exports.

### `data/benchmarks.toml`

One TOML table per benchmark. Each benchmark has:

- `categories`: **required** list of one or more category tags (`"general"`, `"coding"`, `"agentic"`, `"stem"`).
- Either `min_score` (score-based) or `known_totals` (rank-based).
- A nested `[benchmark_name.scores]` table mapping model name to score or rank.

**Score-based** — model scores are numeric, higher = better. `min_score` sets the normalization floor. Use the lowest score on the full source leaderboard, including models not tracked here, and note the source in a comment. Every listed score must be at or above `min_score`; `rank_models.py` exits with an error otherwise. The floor sets how much a benchmark spreads models apart, so it effectively controls the benchmark's weight.

```toml
[artificial_analysis_coding]
categories = ["coding"]
min_score = 15

[artificial_analysis_coding.scores]
astra = 53
fable = 58
opus = 58
```

**Rank-based** — models are mapped to integer ranks (lower = better). `known_totals` is the total number of models evaluated on that leaderboard. Ranks must lie in `1..known_totals`.

```toml
[livebench_coding]
categories = ["coding"]
known_totals = 347

[livebench_coding.scores]
kimi = 34
haiku = 19
# Omit models that were not evaluated on this benchmark.
```

The included benchmarks are manually refreshed periodically; see commit history for the last update. Sources include:

https://livebench.ai/#/  
https://scale.com/leaderboard/  
https://arena.ai/leaderboard/  
https://www.tbench.ai/leaderboard/terminal-bench/2.0  
https://artificialanalysis.ai  
https://gorilla.cs.berkeley.edu/leaderboard.html#leaderboard  
https://www.swebench.com

Additional sources: [Vals Index](https://www.vals.ai/benchmarks/vals_index) and
[BioMysteryBench](https://www.vals.ai/benchmarks/biomysterybench).

Vals Index v2.1 contributes its overall GDP-weighted accuracy to the general and agentic
rankings. BioMysteryBench uses Vals AI's human-solvable subset with the Terminus 2 harness;
its overall and human-difficult scores are not mixed into that table. GDPval-AA uses the
v2.1 Elo ratings. These tables use the lowest score on each full source leaderboard as
the normalization floor, including models not tracked here.

### `data/models.toml`

One TOML table per model, alphabetical by model name. Each entry holds USD cost and model type:

```toml
# Haiku 5.5 — Anthropic
[haiku]
livebench_id = "claude-haiku-5.5"
cost = 0.6
open = false

# Kimi K3.1 Pro — Moonshot
[kimi]
livebench_id = "kimi-k3.1-pro"
cost = 12
open = true
```

Keys name the model line, not a version. The comment above each entry records the version its benchmark scores currently refer to, so a version bump updates the scores and the comment in place. Add a new key only for a genuinely different product line (for example `qwen-27b` and `qwen-max`), never for a version of an existing one.

| Field | Description |
|-------|-------------|
| `cost` | USD per 1M tokens (input + output combined). Missing pricing shows `N/A` in Rel. Cost column. |
| `livebench_id` | Exact model version in LiveBench's cost CSV. Update it with the version comment and scores, or omit it when there is no matching run. |
| `livebench_cost_release` | Optional LiveBench release date as a string (`"YYYYMMDD"`). Defaults to `"20261106"`. |
| `open` | `true` = open-weight model (drawn as a **diamond** in scatter plots). `false` = proprietary (drawn as a **circle**). |

Models absent from `models.toml` show `N/A` in the Rel. Cost column.

### Cost per attempted task

The plots use LiveBench 2.0 cost data from [December 16, 2026](https://livebench.ai/data/20261216/cost.csv)
for Gemini Helium and [November 6, 2026](https://livebench.ai/data/20261106/cost.csv)
for all other models, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We sum the dollar spend across the selected suites and divide by the sum of their
task counts (`nq_*`). Each attempt counts once, including unsuccessful attempts.
The leaderboard's separate cost per successful task also adjusts for the score.

| Category | LiveBench suites | Helium attempts | Other models' attempts |
|---|---|---:|---:|
| General | All seven | 464 | 466 |
| Coding | Coding and Long Agentic | 40 | 42 |
| Agentic | Long Agentic | 18 | 18 |
| STEM | Reasoning, Data Analysis and Research | 374 | 374 |

Helium first appears in the [December release](https://livebench.ai/data/20261216/notes.json),
which changed the Coding suite. General and Coding costs therefore cover slightly different
workloads for Helium and the other models.

These are workload-specific estimates. [LiveBench](https://livebench.ai/#/methodology)
prices model calls at provider list rates, including cached input, and excludes
harness helper calls. The [release notes](https://livebench.ai/data/20261106/notes.json)
describe the reasoning settings, including xhigh for Fable 5.2.

`make refresh-task-costs` matches each exact ID in `data/models.toml` to its pinned release
and writes `data/task_costs.toml`. For an offline refresh, save the November CSV as
`cost.csv` and the December CSV as `20261216.csv` in the same directory, then run
`python scripts/refresh_task_costs.py --csv path/to/cost.csv`. Review the changes
and run `make refresh-plots` and `make refresh-ranking-data`. Plotting, ranking and
export work offline.

Missing suite data leaves the affected category unpriced. Models without a positive
cost stay in the rankings and are omitted from the scatter plot. Website tooltips
show dollars per task and, when available, the cost multiple relative to the
category's top-ranked model, even if filters hide it.

## Methodology

### 1. Normalization

**Score-based benchmarks** (all current benchmarks):

```
gap = (max_score - score) / (max_score - min_score)
```

`max_score` is the best score among tracked models, so the best tracked model gets 0.0 and a model at the floor gets 1.0. This is a gap to the leader, not a percentile: it says how far behind the best tracked model a model is, as a share of the benchmark's range. Because the best tracked model defines 0, adding a new top model shifts every other model's gap on that benchmark, so scores are comparable within one run but not across dates.

**Rank-based benchmarks:**

```
gap = rank / known_totals
```

This is a true fractional percentile: a rank of 10 on a 300-model leaderboard (0.033) counts for more than a rank of 10 on a 30-model leaderboard (0.333).

### 2. Median aggregation

A model's base score is the median of its gaps across all benchmarks it appears in. Every benchmark carries equal weight. The median is used instead of the mean for robustness against outlier benchmarks where a model performs unusually well or poorly.

Benchmarks are not equally hard, and models are not all run on the same ones, so a model evaluated mostly on benchmarks where everyone scores near the top gets a better median than an equally capable model evaluated on harder ones. This matters most for models on few benchmarks; the rank ranges in §5 make it visible.

### 3. Coverage shrinkage

A median taken over one or two benchmarks is weak evidence. Each model's median is therefore blended with a phantom result worth one benchmark:

```
score = (n × median + prior) / (n + 1)
```

`n` is the number of benchmarks the model appears in. `prior` is the 75th percentile of all models' medians in the category, i.e. a below-average result. The model's own median gets weight n / (n + 1):

| Benchmarks appeared in | Weight on own median |
|------------------------|----------------------|
| 1                      | 50%                  |
| 2                      | 67%                  |
| 3                      | 75%                  |
| 5                      | 83%                  |
| 10                     | 91%                  |

- Every extra benchmark helps, by a little less each time. There is no cutoff.
- A thin model with a strong median is pulled down. A thin model whose median is already worse than the prior is pulled up toward it, because one bad result is also thin evidence.
- Every model is pulled slightly, including the leader, so the best score is no longer exactly 0. Between near-tied top models, the one with more benchmarks gains a little.
- **Why the 75th percentile:** until shown otherwise, a model with little evidence is assumed somewhat below average, which keeps the conservative intent of a penalty.
- **Why one benchmark's worth:** the value estimated from the data (within-model variance / between-model variance) is 0.8–1.7 on current data, but it swings from 0.3 to 13 across past snapshots. A fixed value keeps the rule stable from one data update to the next.
- The constants are `SHRINK_K` and `SHRINK_QUANTILE` in `ranking_math.py`. The prior is recomputed in every bootstrap resample (§5). Scores are capped at 1.0.

This replaced a flat sparse-data penalty (+0.25 for one benchmark, +0.10 for two, nothing from three on) in November 2026.

### 4. Asymmetric IQR bounds (spread)

The lower (`median − Q1`) and upper (`Q3 − median`) distances from the median to the first and third quartiles are kept separate, reflecting the skew of each model's per-benchmark gaps. Both are scaled by the same weight n / (n + 1) as the score (§3), so the bars still bracket it. They are drawn as error bars in plots. They describe how consistent a model is across benchmarks; they do not shrink as benchmarks are added, so they are not a measure of how precisely the median is known. Models with fewer than 3 benchmarks report `N/A` and get no error bar.

### 5. Uncertainty: benchmark bootstrap

The main source of uncertainty in an aggregate like this is which benchmarks happen to be included. To measure it, the tool resamples the category's benchmarks with replacement 2,000 times (fixed seed, so output is reproducible) and recomputes every model's score on each resample. All models share the same resample, so comparisons between models are paired. A model none of whose benchmarks were drawn is skipped for that resample.

- **Rank range:** the middle 68% of a model's ranks across resamples (roughly ±1σ). It is always widened, if needed, to include the listed rank.
- **Tiers:** see [Tiering Methodology](#tiering-methodology).

Models on few benchmarks naturally get wide rank ranges, because dropping or duplicating one of their benchmarks changes their median a lot.

### 6. Missing data

`None` values and absent keys are treated as "not evaluated" — the benchmark is simply excluded from that model's calculations.

### 7. Name matching

Model keys are compared as exact strings. No fuzzy matching or alias merging is performed (e.g. `qwen3-235` and `qwen3-80` remain separate models).


## Output

### ASCII Table

A sorted ASCII table (best model first):

See the sample in [Quick start](#quick-start).

| Column           | Description                                                                 |
|------------------|-----------------------------------------------------------------------------|
| **Rank**         | Position in the final aggregated ranking (1 = best).                        |
| **Model**        | Model identifier string (exactly as written in the file); `*` = open-weight. |
| **Rank range**   | 68% bootstrap rank interval (see Methodology §5).                           |
| **Gap**          | Median gap to the best tracked model after coverage shrinkage (§3), 0–1 scale (lower = better). |
| **-IQR / +IQR**  | Lower (`median − Q1`) and upper (`Q3 − median`) spread across benchmarks, or `N/A`. |
| **# Benchmarks** | Number of benchmarks the model was evaluated on.                            |
| **Rel. Cost**    | Token price relative to the highest-ranked model with pricing (1.000), or `N/A` if unavailable. |

The JSON export (`--export-json`) carries the same values per model (`avg_pct` holds the gap, `median_pct` the raw median before shrinkage, `rank_lo`/`rank_hi` the rank range) plus top-level `uncertainty` and `shrinkage` blocks with the bootstrap settings and the prior.
Each model's `cost_per_task` is the category's USD estimate or `null`. The `cost` and `rel_cost` fields retain their token-price meanings.

### Visualization Plot (`--plot`)

When using the `--plot` flag, the tool generates two PNG images in a `figures/` subdirectory (auto-created next to `rank_models.py`):

- `figures/<Category title>.png` — scatter plot of performance vs. cost
- `figures/<Category title>_ranking.png` — horizontal ranking chart

e.g. `python rank_models.py general --plot` writes `figures/General intelligence.png` and `figures/General intelligence_ranking.png`.

The scatter plot's Pareto frontier joins the models with the lowest adjusted gap at their price or less, using positive, finite prices. A cheaper model with the same gap takes precedence. The website recomputes the line when you switch categories or filter the models.

Open-weight models are drawn as **diamonds**; proprietary models are drawn as **circles**.

**Quadrant overlay (`--quadrants`, `-q`):** Pass this flag together with `--plot` to divide the scatter plot into four labelled, shaded regions. The vertical divider is placed at the geometric mean of all plotted model costs (log-scale midpoint); the horizontal divider sits at the median aggregate score. This makes it easy to spot which models offer the best performance per dollar.

#### Tiering Methodology

Models are grouped into performance tiers using the benchmark bootstrap (Methodology §5):

1. **Tier 1**: The best-ranked model is the leader. Walking down the ranking, each next model joins the tier while it scores at least as well as the leader in at least 16% of the resamples where both have data.
2. **Next tier**: The first model that fails this test becomes the next leader, and the walk continues from there.
3. **Repeat** until every model has a tier.

**Mathematical criterion**: a candidate joins the current leader's tier if
```
P(candidate_score ≤ leader_score) ≥ 0.16      (over bootstrap resamples)
```
0.16 is the one-sided tail of a ±1σ interval. Tiers are contiguous: a model is never in a better tier than a model ranked above it. Use `--debug` to see every comparison. This is a descriptive grouping, not a formal multiple-comparison test.

## Extending the data

To add a new benchmark, append a new TOML table to `data/benchmarks.toml`:

```toml
[new_bench]
categories = ["general"]
known_totals = 40

[new_bench.scores]
sol = 1
opus = 2
```

Use `min_score` instead of `known_totals` for score-based benchmarks. Omit models that were not evaluated.

To add a new model, insert its key into `data/models.toml` and into each relevant benchmark's scores table:

```toml
# New Model 1.0 — Vendor
[new-model]
cost = 300
open = false
```


## Why "Indistinguishable from Best" Tiering?

Traditional rankings treat every rank position as meaningfully different. This tool instead groups models whose order flips often enough when the benchmark set is resampled that the data cannot support a sharp separation.

This approach answers the practical question: "Which models belong in the current top cluster?" rather than forcing a strict total order out of sparse, noisy benchmark data.

Running `python rank_models.py coding --plot` also writes
`figures/Coding and agentic coding_company_ranking.png`. Each company receives
the arithmetic mean of the adjusted coding scores for its three highest-ranked
models. Companies with fewer models use all available models. Lower is better.
Row labels give the number of models used. The bars span the 16th to 84th
percentiles of the bootstrap means. Each draw averages the selected models
present in that draw and skips companies with none present.

Circle diameter scales logarithmically with the sum of the selected models'
LiveBench coding costs per task. The plot uses the default marker size when a
company's total is incomplete or when the available totals are all equal.
