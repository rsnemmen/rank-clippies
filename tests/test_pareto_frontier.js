"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../docs/app.js"), "utf8");
const context = vm.createContext({ document: { addEventListener() {} } });
vm.runInContext(source, context);
const { buildRankingTraces, buildScatterLayout, buildScatterTraces, filterModels } = context;

function model(name, taskCost, gap, { isOpen = false, coverage = 3 } = {}) {
  return {
    name, cost: 48, rel_cost: 1, cost_per_task: taskCost,
    avg_pct: gap, is_open: isOpen, n_bench: coverage, rank: 1, tier: 1, raw_scores: [],
  };
}

function render(models, filters = {}) {
  const traces = buildScatterTraces(filterModels(models, filters), ["#0072B2"], models[0]);
  const frontier = traces.find(trace => trace.name === "Pareto frontier");
  const members = traces.flatMap(trace => trace.customdata ?? [])
    .filter(point => point.frontier);
  return { frontier, members: Array.from(members, point => point.name).sort() };
}

test("the frontier connects strict improvements and marks all models at a tied point", () => {
  const { frontier, members } = render([
    model("expensive tie", 3, 0.1),
    model("best", 2, 0.1),
    model("dominated at the same price", 1, 0.8),
    model("cheapest tie", 1, 0.5),
    model("cheapest", 1, 0.5),
    model("unknown price", null, 0),
    model("zero price", 0, 0),
    model("negative price", -1, 0),
    model("infinite price", Infinity, 0),
  ]);
  assert.equal(frontier.mode, "lines+markers");
  assert.deepEqual(Array.from(frontier.x), [1, 2]);
  assert.deepEqual(Array.from(frontier.y), [50, 10]);
  assert.deepEqual(members, ["best", "cheapest", "cheapest tie"]);
});

test("each website filter can promote a previously dominated model", () => {
  const models = [
    model("sparse", 1, 0.4, { coverage: 2 }),
    model("closed", 2, 0.5),
    model("open", 3, 0.1, { isOpen: true }),
    model("expensive", 4, 0.3),
  ];
  assert.deepEqual(render(models).members, ["open", "sparse"]);
  assert.deepEqual(render(models, { hideOpen: true }).members, ["expensive", "sparse"]);
  assert.deepEqual(render(models, { hideSparse: true }).members, ["closed", "open"]);
});

test("one point has no connecting line, and an empty chart has no frontier", () => {
  const models = [model("fully hidden", 2, 0.2, { isOpen: true })];
  assert.equal(render(models).frontier.mode, "markers");
  assert.equal(render(models, { hideOpen: true }).frontier, undefined);
});

test("scatter positions and quadrants use task dollars and median gaps", () => {
  const models = [
    { ...model("first", 0.1, 0.1), company: "example", upper_err: 0.3 },
    model("second", 10, 0.3),
    model("unpriced", null, 0.8),
  ];
  const layout = buildScatterLayout(models, [], true, true, "Coding");
  assert.equal(layout.xaxis.type, "log");
  assert.equal(layout.xaxis.title, "Cost per task (USD, log scale)");
  assert.equal(layout.xaxis.ticktext[layout.xaxis.tickvals.indexOf(0.1)], "$0.10");
  assert.equal(layout.images[0].x, -1);
  assert.equal(layout.annotations.find(a => a.text === "first").x, -1);
  const dividers = layout.shapes.filter(s => s.type === "line");
  assert.equal(dividers.find(s => s.x0 === s.x1).x0, 1);
  assert.equal(dividers.find(s => s.y0 === s.y1).y0, 20);
});

test("both tooltips keep the full category leader and marker sizes use task cost", () => {
  const leader = model("astra", 14.4991524, 0.1, { isOpen: true });
  const models = filterModels([
    leader, model("fable", 76.9081786, 0.2), model("cheap", 0.05, 0.3), model("missing", null, 0.4),
  ], { hideOpen: true });
  const scatter = buildScatterTraces(models, ["red"], leader).find(t => t.customdata);
  const ranking = buildRankingTraces(models, ["red"], leader).traces[0];
  for (const trace of [scatter, ranking]) {
    assert.equal(trace.customdata[0].taskCost, "$76.91 per task (5.30× Astra)");
    assert.match(trace.hovertemplate, /customdata.taskCost/);
    assert.doesNotMatch(trace.hovertemplate, /tokens/);
  }
  assert.deepEqual(Array.from(scatter.x), [76.9081786, 0.05]);
  assert.deepEqual(Array.from(ranking.marker.size), [17, 5, 8]);
  assert.equal(ranking.customdata[2].taskCost, "Task cost unavailable");
});

test("an unpriced leader leaves absolute costs available without a substitute reference", () => {
  const leader = model("first", null, 0.1);
  const priced = model("second", 0.008, 0.2);
  const trace = buildScatterTraces([leader, priced], ["red"], leader).find(t => t.customdata);
  assert.equal(trace.customdata[0].taskCost, "$0.0080 per task");
});
