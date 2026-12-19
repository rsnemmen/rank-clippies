"use strict";

let currentData = null;

const BENCHMARK_METADATA = {
  AISI_CTF: { label: "AISI Advanced CTF", url: "https://www.aisi.gov.uk/blog/our-evaluation-of-openais-gpt-5-5-cyber-capabilities" },
  ARC_AGI_2: { label: "ARC-AGI-2", url: "https://arcprize.org/results/openai-gpt-6-1-sol" },
  ARC_AGI_3: { label: "ARC-AGI-3", url: "https://arcprize.org/results/openai-gpt-6-1-sol" },
  BioMysteryBench: { label: "BioMysteryBench (Human-solvable)", url: "https://www.vals.ai/benchmarks/biomysterybench" },
  CritPt: { label: "CritPt", url: "https://artificialanalysis.ai/evaluations/critpt" },
  DeepSWE: { label: "DeepSWE", url: "https://deepswe.datacurve.ai" },
  GraphWalks_BFS_1M: { label: "GraphWalks BFS 1M", url: "https://epoch.ai/benchmarks?view=graph&tab=eci" },
  FrontierCode: { label: "FrontierCode 1.1 Main", url: "https://cognition.com/frontiercode" },
  "GDPval-AA-v2.1": { label: "GDPval-AA v2.1", url: "https://artificialanalysis.ai/evaluations/gdpval-aa" },
  HLE: { label: "Humanity's Last Exam", url: "https://labs.scale.com/leaderboard" },
  LiveBench_coding: { label: "LiveBench Coding", url: "https://livebench.ai/#/" },
  LiveBench_agents: { label: "LiveBench Agentic Coding", url: "https://livebench.ai/#/" },
  LiveBench_general: { label: "LiveBench General", url: "https://livebench.ai/#/" },
  LiveBench_stem: { label: "LiveBench STEM", url: "https://livebench.ai/#/" },
  artificial_analysis_agentic: { label: "Artificial Analysis Agentic Index", url: "https://artificialanalysis.ai/models/capabilities/agentic/" },
  artificial_analysis_coding: { label: "Artificial Analysis Coding Agent Index", url: "https://artificialanalysis.ai/agents/coding-agents" },
  artificial_analysis_intelligence: { label: "Artificial Analysis Intelligence Index", url: "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence" },
  arena_webdev: { label: "Arena WebDev", url: "https://arena.ai/leaderboard/code/webdev" },
  arena_general: { label: "Chatbot Arena General", url: "https://arena.ai/leaderboard/text" },
  charxiv: { label: "CharXiv", url: "https://charxiv.github.io/" },
  health_bench_pro: { label: "HealthBench Professional", url: "https://healthbenchprofessional.com/" },
  nyt_connections: { label: "NYT Connections", url: "https://github.com/lechmazur/nyt-connections" },
  osworld: { label: "OSWorld", url: "https://os-world.github.io/" },
  ProgramBench: { label: "ProgramBench", url: "https://programbench.com/" },
  simpleBench: { label: "SimpleBench", url: "https://github.com/openai/simple-evals" },
  SWE_Marathon: { label: "SWE-Marathon", url: "https://www.swemarathon.org/" },
  sweatlas_codebase_qna: { label: "SWE Atlas Codebase Q&A", url: "https://labs.scale.com/leaderboard/sweatlas-qna" },
  terminal_bench21: { label: "Terminal-Bench 2.1", url: "https://www.tbench.ai/leaderboard/terminal-bench/2.1" },
  Vals_Index: { label: "Vals Index v2.1", url: "https://www.vals.ai/benchmarks/vals_index" },
  usamo2026: { label: "USAMO 2026", url: "https://artofproblemsolving.com/wiki/index.php/USA_Mathematical_Olympiad" },
};

async function loadCategory(cat) {
  const resp = await fetch(`data/${cat}.json`);
  if (!resp.ok) throw new Error(`Failed to load data/${cat}.json: ${resp.status}`);
  return resp.json();
}

async function loadChangelog() {
  const resp = await fetch("data/changelog.json");
  if (!resp.ok) throw new Error(`Failed to load data/changelog.json: ${resp.status}`);
  return resp.json();
}

function formatGeneratedAt(generatedAt) {
  if (!generatedAt) return "unknown";
  const timestamp = Date.parse(generatedAt);
  if (Number.isNaN(timestamp)) return generatedAt;
  return new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "UTC",
  }).format(timestamp) + " UTC";
}

function updateDataTimestamp(data) {
  const el = document.getElementById("data-updated-at");
  el.textContent = `Benchmark data last updated: ${formatGeneratedAt(data.generated_at)}`;
}

function renderBenchmarkSources(data) {
  document.getElementById("task-scope").textContent = {
    general: "466 tasks across all seven suites (464 for Helium)",
    coding: "42 Coding and Long Agentic tasks (40 for Helium)",
    agentic: "18 Long Agentic tasks",
    stem: "374 Reasoning, Data Analysis and Research tasks",
  }[data.category];
  const listEl = document.getElementById("benchmark-sources-list");
  listEl.replaceChildren();

  for (const benchmarkName of data.benchmark_names ?? []) {
    const metadata = BENCHMARK_METADATA[benchmarkName];
    const item = document.createElement("li");

    if (!metadata) {
      console.warn(`Missing benchmark metadata for ${benchmarkName}`);
      const missing = document.createElement("span");
      missing.className = "benchmark-missing";
      missing.textContent = benchmarkName;
      item.appendChild(missing);
      listEl.appendChild(item);
      continue;
    }

    const link = document.createElement("a");
    link.href = metadata.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = metadata.label;
    item.appendChild(link);
    listEl.appendChild(item);
  }
}

function renderChangelog(changelog) {
  const listEl = document.getElementById("changelog-list");
  listEl.replaceChildren();

  const entries = changelog.entries ?? [];
  if (!entries.length) {
    const item = document.createElement("li");
    item.className = "changelog-empty";
    item.textContent = "No data-file changes found in the available Git history.";
    listEl.appendChild(item);
    return;
  }

  for (const entry of entries) {
    const item = document.createElement("li");
    const date = document.createElement("time");
    const message = document.createElement("span");

    date.dateTime = entry.date;
    date.textContent = entry.date;
    message.textContent = entry.message;

    item.append(date, message);
    listEl.appendChild(item);
  }
}

function getFilters() {
  return {
    hideOpen: document.getElementById("hideOpen").checked,
    hideSparse: document.getElementById("hideSparse").checked,
    showLabels: document.getElementById("showLabels").checked,
    showQuadrants: document.getElementById("showQuadrants").checked,
  };
}

function filterModels(models, { hideOpen, hideSparse }) {
  return models.filter(m => {
    if (hideOpen && m.is_open) return false;
    if (hideSparse && m.n_bench <= 2) return false;
    return true;
  });
}

// Axis label shared with rank_models.py (_SCORE_LABEL)
const SCORE_LABEL = "Adjusted gap to best model, % of benchmark range (lower = better)";

// Raw median gap before coverage shrinkage, on the same 0–100 scale as the axis
function rawMedian(m) {
  return m.median_pct != null ? (m.median_pct * 100).toFixed(1) : "—";
}

// 68% rank interval from the benchmark bootstrap, e.g. "3–7"
function rankRange(m) {
  if (m.rank_lo == null || m.rank_hi == null) return "—";
  return m.rank_lo === m.rank_hi ? `${m.rank_lo}` : `${m.rank_lo}–${m.rank_hi}`;
}

// Deterministic pseudo-random for reproducible jitter
function pseudoRand(seed) {
  const x = Math.sin(seed + 1) * 10000;
  return x - Math.floor(x);
}

// ── Scatter chart ────────────────────────────────────────────────────────────

function hasTaskCost(model) {
  return Number.isFinite(model?.cost_per_task) && model.cost_per_task > 0;
}

function taskCostLabel(model, leader) {
  if (!hasTaskCost(model)) return "Task cost unavailable";
  const cost = model.cost_per_task;
  const amount = cost < 0.1 ? cost.toPrecision(2) : cost.toFixed(2);
  const label = `$${amount} per task`;
  if (!hasTaskCost(leader)) return label;
  const ratio = cost / leader.cost_per_task;
  const name = leader.name[0].toUpperCase() + leader.name.slice(1);
  return `${label} (${ratio < 0.1 ? ratio.toPrecision(2) : ratio.toFixed(2)}× ${name})`;
}

function paretoFrontier(plottable) {
  // Compare the exported gaps at the same precision as the PNG frontier.
  const priced = plottable.filter(m => Number.isFinite(m.avg_pct))
    .sort((a, b) => a.cost_per_task - b.cost_per_task || a.avg_pct - b.avg_pct);
  const frontier = [];
  let bestGap = Infinity;
  for (const model of priced) {
    if (model.avg_pct < bestGap) {
      frontier.push(model);
      bestGap = model.avg_pct;
    }
  }
  return frontier;
}

function buildScatterTraces(models, palette, leader) {
  const plottable = models.filter(hasTaskCost);
  const frontier = paretoFrontier(plottable);
  const frontierGaps = new Map(frontier.map(m => [m.cost_per_task, m.avg_pct]));

  // One trace per (tier, is_open) pair
  const groups = new Map();
  for (const m of plottable) {
    const key = `${m.tier}-${m.is_open ? 1 : 0}`;
    if (!groups.has(key)) groups.set(key, { tier: m.tier, is_open: m.is_open, models: [] });
    groups.get(key).models.push(m);
  }

  const traces = [];
  if (frontier.length) {
    traces.push({
      type: "scatter",
      mode: frontier.length > 1 ? "lines+markers" : "markers",
      name: "Pareto frontier",
      x: frontier.map(m => m.cost_per_task),
      y: frontier.map(m => m.avg_pct * 100),
      line: { color: "#283747", width: 1.8 },
      marker: { symbol: "circle-open", size: 17, color: "#283747", line: { width: 1.4 } },
      hoverinfo: "skip",
    });
  }

  const tiersSeen = new Set();

  const sortedGroups = [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
  for (const [, grp] of sortedGroups) {
    const { tier, is_open, models: gm } = grp;
    const color = palette[(tier - 1) % palette.length];
    const lgKey = `tier-${tier}`;
    const showLegend = !tiersSeen.has(lgKey);
    if (showLegend) tiersSeen.add(lgKey);

    traces.push({
      type: "scatter",
      x: gm.map(m => m.cost_per_task),
      y: gm.map(m => m.avg_pct * 100),
      error_y: {
        type: "data",
        array: gm.map(m => (m.upper_err ?? 0) * 100),
        arrayminus: gm.map(m => (m.lower_err ?? 0) * 100),
        symmetric: false,
        visible: true,
        color,
        thickness: 1.5,
        width: 4,
      },
      mode: "markers",
      marker: {
        symbol: is_open ? "diamond" : "circle",
        size: 10,
        color,
        line: { color: "white", width: 1 },
        opacity: 0.88,
      },
      name: `Tier ${tier}`,
      legendgroup: lgKey,
      showlegend: showLegend,
      customdata: gm.map(m => ({
        rank: m.rank,
        range: rankRange(m),
        name: m.name,
        n_bench: m.n_bench,
        taskCost: taskCostLabel(m, leader),
        frontier: frontierGaps.get(m.cost_per_task) === m.avg_pct ? "<br>On the Pareto frontier" : "",
        open: m.is_open,
        median: rawMedian(m),
        raw: m.raw_scores.map(s => (s * 100).toFixed(1)).join(", ") || "—",
      })),
      hovertemplate:
        "<b>%{customdata.name}</b> (Rank %{customdata.rank})<br>" +
        "Plausible rank range (68%): %{customdata.range}<br>" +
        "Adjusted gap to best: %{y:.1f} (raw median %{customdata.median})<br>" +
        "%{customdata.taskCost}<br>" +
        "Benchmarks (n=%{customdata.n_bench}): %{customdata.raw}<br>" +
        "%{customdata.open}%{customdata.frontier}<extra></extra>",
    });
  }

  return traces;
}

function buildScatterLayout(models, palette, showQuadrants, showLabels, title) {
  const plottable = models.filter(hasTaskCost);
  // Size the axis to the error bars, not just the scores: shrinkage pulls the worst scores in.
  const scores = plottable.map(m => (m.avg_pct + (m.upper_err ?? 0)) * 100);
  const costs = plottable.map(m => m.cost_per_task);
  const logCosts = costs.map(c => Math.log10(c));
  const maxScore = scores.length ? Math.max(...scores) : 100;
  const upper = Math.max(10, Math.min(Math.ceil(maxScore / 10) * 10, 100));
  const xPadding = 0.4;
  const logXMin = logCosts.length ? Math.min(...logCosts) - xPadding : -xPadding;
  const logXMax = logCosts.length ? Math.max(...logCosts) + xPadding : xPadding;
  const ticks = [];
  for (let power = Math.floor(logXMin); power <= logXMax; power++) {
    for (const multiplier of [1, 2, 5]) ticks.push(Number(`${multiplier}e${power}`));
  }

  const layout = {
    title: { text: `LLM Performance vs. Cost per Task<br><sub>${title}</sub>`, x: 0.5, xanchor: "center" },
    xaxis: {
      title: "Cost per task (USD, log scale)",
      type: "log",
      tickmode: "array",
      tickvals: ticks,
      ticktext: ticks.map(x => "$" + (x >= 0.01 && x < 1 ? x.toFixed(2) : x)),
      range: [logXMin, logXMax],
      showgrid: true,
      gridcolor: "#d0d0d0",
      gridwidth: 0.6,
      zeroline: false,
      showline: true,
      linewidth: 0.8,
      mirror: false,
      tickfont: { size: 10 },
    },
    yaxis: {
      title: SCORE_LABEL,
      range: [upper, 0],
      showgrid: true,
      gridcolor: "#d0d0d0",
      gridwidth: 0.6,
      zeroline: false,
      showline: true,
      linewidth: 0.8,
      tickfont: { size: 10 },
    },
    legend: {
      x: 1.01,
      y: 0.98,
      yanchor: "top",
      font: { size: 10 },
      tracegroupgap: 0,
      bgcolor: "rgba(255,255,255,0.9)",
      bordercolor: "#cccccc",
      borderwidth: 1,
    },
    plot_bgcolor: "white",
    paper_bgcolor: "white",
    margin: { t: 80, r: 120, b: 60, l: 70 },
    height: 560,
    font: { family: 'Arial, "Helvetica Neue", Helvetica, sans-serif', size: 11 },
    shapes: [],
    annotations: [],
  };

  if (showQuadrants && costs.length >= 2) {
    const logXMid = logCosts.reduce((a, b) => a + b, 0) / logCosts.length;
    const xMin = 10 ** logXMin;
    const gaps = plottable.map(m => m.avg_pct * 100).sort((a, b) => a - b);
    const yMid = (gaps[Math.floor((gaps.length - 1) / 2)] + gaps[Math.floor(gaps.length / 2)]) / 2;
    const xMid = 10 ** logXMid;
    const xMax = 10 ** logXMax;
    const labelOffset = 0.15;
    const leftLabelX = 10 ** (logXMin + labelOffset);
    const rightLabelX = 10 ** (logXMax - labelOffset);

    layout.shapes = [
      { type: "rect", x0: xMin, x1: xMid, y0: 0,    y1: yMid,  fillcolor: "#a8d8a8", opacity: 0.25, line: { width: 0 }, layer: "below" },
      { type: "rect", x0: xMid, x1: xMax, y0: 0,    y1: yMid,  fillcolor: "#a8c8e8", opacity: 0.25, line: { width: 0 }, layer: "below" },
      { type: "rect", x0: xMin, x1: xMid, y0: yMid, y1: upper, fillcolor: "#f8e8a0", opacity: 0.25, line: { width: 0 }, layer: "below" },
      { type: "rect", x0: xMid, x1: xMax, y0: yMid, y1: upper, fillcolor: "#f8b8b8", opacity: 0.25, line: { width: 0 }, layer: "below" },
      { type: "line", x0: xMid, x1: xMid, y0: 0,    y1: upper, line: { color: "#aaaaaa", width: 1, dash: "dash" }, layer: "below" },
      { type: "line", x0: xMin, x1: xMax, y0: yMid, y1: yMid,  line: { color: "#aaaaaa", width: 1, dash: "dash" }, layer: "below" },
    ];
    layout.annotations = [
      { x: leftLabelX, y: yMid * 0.08 + 1, xref: "x", yref: "y", text: "Best value", showarrow: false, font: { size: 12, color: "#888888" }, fontstyle: "italic" },
      { x: rightLabelX, y: yMid * 0.08 + 1, xref: "x", yref: "y", text: "Premium", showarrow: false, font: { size: 12, color: "#888888" }, xanchor: "right" },
      { x: leftLabelX, y: upper - 2, xref: "x", yref: "y", text: "Budget", showarrow: false, font: { size: 12, color: "#888888" }, yanchor: "bottom" },
      { x: rightLabelX, y: upper - 2, xref: "x", yref: "y", text: "Avoid", showarrow: false, font: { size: 12, color: "#888888" }, xanchor: "right", yanchor: "bottom" },
    ];
  }

  if (showLabels) {
    const labelAnnotations = plottable.map(m => {
      const suffix = m.n_bench === 1 ? "‡" : m.n_bench === 2 ? "†" : "";
      return {
        x: Math.log10(m.cost_per_task),
        y: m.avg_pct * 100,
        xref: "x",
        yref: "y",
        text: `${m.name}${suffix}`,
        showarrow: true,
        arrowhead: 0,
        arrowwidth: 0.5,
        arrowcolor: "#999999",
        ax: 18,
        ay: -14,
        font: { size: 9, color: "#444444" },
        standoff: 2,
        captureevents: false,
      };
    });
    layout.annotations = [...layout.annotations, ...labelAnnotations];
  }

  // Plotly images use axis range coordinates (decades on a log axis) and sizes in axis units.
  const plotHeight = layout.height - layout.margin.t - layout.margin.b;
  layout.images = plottable
    .filter(m => m.company)
    .map(m => ({
      source: `assets/logos/${m.company}.png`,
      xref: "x",
      yref: "y",
      x: Math.log10(m.cost_per_task),
      y: m.avg_pct * 100,
      xanchor: "center",
      yanchor: "middle",
      sizex: (logXMax - logXMin) * 0.04,
      sizey: upper * 8 / plotHeight,
      sizing: "contain",
      layer: "above",
    }));

  return layout;
}

// ── Ranking chart ────────────────────────────────────────────────────────────

function buildRankingTraces(models, palette, leader) {
  const sorted = [...models].sort((a, b) => a.avg_pct - b.avg_pct);
  const n = sorted.length;

  const costs = sorted.filter(hasTaskCost).map(m => m.cost_per_task);
  const logMin = costs.length ? Math.log10(Math.min(...costs)) : 0;
  const logMax = costs.length ? Math.log10(Math.max(...costs)) : 1;

  const traces = [];
  const tiers = [...new Set(sorted.map(m => m.tier))].sort((a, b) => a - b);

  for (const tier of tiers) {
    const color = palette[(tier - 1) % palette.length];

    for (const isOpen of [false, true]) {
      const gm = sorted
        .map((m, i) => ({ ...m, pos: i }))
        .filter(m => m.tier === tier && m.is_open === isOpen);
      if (!gm.length) continue;

      const markerSizes = gm.map(m => {
        if (!hasTaskCost(m) || logMax === logMin) return 8;
        return 5 + ((Math.log10(m.cost_per_task) - logMin) / (logMax - logMin)) * 12;
      });

      traces.push({
        type: "scatter",
        x: gm.map(m => m.avg_pct * 100),
        y: gm.map(m => m.pos),
        error_x: {
          type: "data",
          array: gm.map(m => (m.upper_err ?? 0) * 100),
          arrayminus: gm.map(m => (m.lower_err ?? 0) * 100),
          symmetric: false,
          visible: true,
          color,
          thickness: 1.2,
          width: 3,
        },
        mode: "markers",
        marker: {
          symbol: isOpen ? "diamond" : "circle",
          size: markerSizes,
          color,
          line: { color: "white", width: 0.8 },
          opacity: 0.88,
        },
        name: `Tier ${tier}`,
        legendgroup: `tier-${tier}`,
        showlegend: !isOpen,
        customdata: gm.map(m => ({
          rank: m.rank,
          range: rankRange(m),
          name: m.name,
          n_bench: m.n_bench,
          taskCost: taskCostLabel(m, leader),
          median: rawMedian(m),
          raw: m.raw_scores.map(s => (s * 100).toFixed(1)).join(", ") || "—",
          open: m.is_open,
        })),
        hovertemplate:
          "<b>%{customdata.name}</b> (Rank %{customdata.rank})<br>" +
          "Plausible rank range (68%): %{customdata.range}<br>" +
          "Adjusted gap to best: %{x:.1f} (raw median %{customdata.median})<br>" +
          "%{customdata.taskCost}<br>" +
          "Benchmarks (n=%{customdata.n_bench}): %{customdata.raw}<br>" +
          "%{customdata.open}<extra></extra>",
      });
    }
  }

  // Jittered raw-score overlay dots
  const rawX = [], rawY = [], rawColors = [];
  for (const [i, m] of sorted.entries()) {
    const color = palette[(m.tier - 1) % palette.length];
    for (const [j, score] of m.raw_scores.entries()) {
      rawX.push(score * 100);
      rawY.push(i + (pseudoRand(i * 100 + j) - 0.5) * 0.28);
      rawColors.push(color);
    }
  }
  if (rawX.length) {
    traces.push({
      type: "scatter",
      x: rawX,
      y: rawY,
      mode: "markers",
      marker: { size: 4, color: rawColors, opacity: 0.45, line: { color: "white", width: 0.4 } },
      name: "Individual benchmarks",
      showlegend: true,
      hoverinfo: "skip",
    });
  }

  return { traces, sorted, n };
}

function buildRankingLayout(sorted, n, title) {
  // Include error bars and the raw per-benchmark dots so neither is clipped.
  const scores = sorted.flatMap(m => [
    (m.avg_pct + (m.upper_err ?? 0)) * 100,
    ...m.raw_scores.map(s => s * 100),
  ]);
  const maxScore = scores.length ? Math.max(...scores) : 100;
  const upper = Math.min(Math.ceil(maxScore / 10) * 10, 100);

  const tickvals = sorted.map((_, i) => i);
  const ticktext = sorted.map((m, i) => {
    const suffix = m.n_bench === 1 ? " ‡" : m.n_bench === 2 ? " †" : "";
    return `${i + 1}. ${m.name}${suffix}`;
  });

  // Alternating row background shapes
  const rowShapes = sorted.map((_, i) => ({
    type: "rect",
    x0: 0, x1: upper,
    y0: i - 0.5, y1: i + 0.5,
    fillcolor: i % 2 === 0 ? "#f5f5f5" : "white",
    opacity: 1,
    line: { width: 0 },
    layer: "below",
  }));

  return {
    title: { text: `Model Ranking — ${title}`, x: 0.5, xanchor: "center" },
    xaxis: {
      title: SCORE_LABEL,
      range: [0, upper],
      showgrid: true,
      gridcolor: "#d0d0d0",
      zeroline: false,
      showline: true,
      linewidth: 0.8,
      tickfont: { size: 10 },
    },
    yaxis: {
      tickvals,
      ticktext,
      tickfont: { size: 9.5 },
      range: [n - 0.5, -0.5],
      showline: false,
      showgrid: false,
      zeroline: false,
      ticklen: 0,
    },
    legend: {
      title: { text: "Tier" },
      x: 1.02,
      y: 1,
      yanchor: "top",
      bgcolor: "rgba(255,255,255,0.9)",
      bordercolor: "#cccccc",
      borderwidth: 1,
    },
    plot_bgcolor: "white",
    paper_bgcolor: "white",
    margin: { t: 60, r: 160, b: 50, l: 185 },
    height: Math.max(320, n * 25 + 90),
    font: { family: 'Arial, "Helvetica Neue", Helvetica, sans-serif', size: 11 },
    shapes: rowShapes,
  };
}

// ── Render ───────────────────────────────────────────────────────────────────

const PLOTLY_CONFIG = { responsive: true, displayModeBar: true, displaylogo: false };

function renderCharts(data) {
  const filters = getFilters();
  const models = filterModels(data.models, filters);
  const { palette, title } = data;

  // Keep the comparison fixed to the full category, even if a filter hides its leader.
  const leader = data.models[0];
  const scatterTraces = buildScatterTraces(models, palette, leader);
  const scatterLayout = buildScatterLayout(models, palette, filters.showQuadrants, filters.showLabels, title);
  Plotly.react("scatter-chart", scatterTraces, scatterLayout, PLOTLY_CONFIG);

  const { traces: rankTraces, sorted, n } = buildRankingTraces(models, palette, leader);
  const rankLayout = buildRankingLayout(sorted, n, title);
  Plotly.react("ranking-chart", rankTraces, rankLayout, PLOTLY_CONFIG);
}

// ── Bootstrap ────────────────────────────────────────────────────────────────

async function switchCategory(cat) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.cat === cat));
  try {
    currentData = await loadCategory(cat);
    updateDataTimestamp(currentData);
    renderBenchmarkSources(currentData);
    renderCharts(currentData);
  } catch (err) {
    console.error(err);
    updateDataTimestamp({ generated_at: null });
    renderBenchmarkSources({ benchmark_names: [] });
    document.getElementById("scatter-chart").innerHTML =
      `<p style="color:#c00;padding:1rem">Error loading data: ${err.message}</p>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab").forEach(tab => {
    tab.addEventListener("click", () => switchCategory(tab.dataset.cat));
  });
  ["hideOpen", "hideSparse", "showLabels", "showQuadrants"].forEach(id => {
    document.getElementById(id).addEventListener("change", () => {
      if (currentData) renderCharts(currentData);
    });
  });
  loadChangelog()
    .then(renderChangelog)
    .catch(err => {
      console.error(err);
      renderChangelog({ entries: [] });
    });
  switchCategory("general");
});
