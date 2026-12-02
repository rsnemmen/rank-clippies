"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../docs/app.js"), "utf8");
const context = vm.createContext({ document: { addEventListener() {} } });
vm.runInContext(source, context);
const { buildScatterTraces, filterModels } = context;

function model(name, cost, gap, { isOpen = false, coverage = 3 } = {}) {
  return {
    name, cost, rel_cost: cost == null ? null : cost / 2,
    avg_pct: gap, is_open: isOpen, n_bench: coverage, rank: 1, tier: 1, raw_scores: [],
  };
}

function render(models, filters = {}) {
  const traces = buildScatterTraces(filterModels(models, filters), ["#0072B2"]);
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
  assert.deepEqual(Array.from(frontier.x), [0.5, 1]);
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
