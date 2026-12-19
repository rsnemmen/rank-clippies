"""Check the offline LiveBench snapshot, task weighting and plot inputs."""

import tomllib
from pathlib import Path

import pytest

import rank_models
from scripts.refresh_task_costs import build_snapshot, category_costs, render_costs

HEADER = (
    "model,design,research,browser,coding,long_agentic,data_analysis,reasoning,"
    "nq_design,nq_research,nq_browser,nq_coding,nq_long_agentic,nq_data_analysis,nq_reasoning\n"
)
ROW = "example-1.0,5,6,7,24,90,15,20,25,22,25,24,18,150,202\n"


def test_refresh_pools_task_counts_and_uses_exact_model_version() -> None:
    source = HEADER + ROW + ROW.replace("1.0", "1.1").replace(",90,", ",180,")
    snapshot = tomllib.loads(render_costs(source, ["example-1.0"]))
    assert list(snapshot) == ["example-1.0"]
    assert snapshot["example-1.0"] == pytest.approx({
        "general": 167 / 466,
        "coding": 114 / 42,
        "agentic": 90 / 18,
        "stem": 41 / 374,
    })


def test_refresh_uses_each_models_pinned_release_and_task_counts(tmp_path: Path) -> None:
    default = tmp_path / "cost.csv"
    default.write_text(HEADER + ROW, encoding="utf-8")
    december = ROW.replace(",24,18,", ",22,18,")
    helium = december.replace("example-1.0", "gemini-helium")
    (tmp_path / "20261216.csv").write_text(HEADER + december + helium, encoding="utf-8")

    pins = [("example-1.0", "20261106"), ("gemini-helium", "20261216")]
    snapshot = tomllib.loads(build_snapshot(pins, default))
    assert snapshot["example-1.0"]["coding"] == pytest.approx(114 / 42)
    assert snapshot["gemini-helium"] == pytest.approx({
        "general": 167 / 464,
        "coding": 114 / 40,
        "agentic": 90 / 18,
        "stem": 41 / 374,
    })


def test_refresh_rejects_the_same_id_pinned_to_two_releases(tmp_path: Path) -> None:
    pins = [("example-1.0", "20261106"), ("example-1.0", "20261216")]
    with pytest.raises(ValueError, match="distinct livebench_id"):
        build_snapshot(pins, tmp_path / "cost.csv")


@pytest.mark.parametrize("field", ["long_agentic", "nq_long_agentic"])
def test_incomplete_suite_does_not_change_the_workload(field: str) -> None:
    row = dict(zip(HEADER.strip().split(","), ROW.strip().split(","), strict=True))
    row[field] = ""
    assert category_costs(row) == pytest.approx({"stem": 41 / 374})


@pytest.mark.parametrize(
    "source",
    [
        HEADER,
        HEADER + ROW * 2,
        HEADER + "example-1.0,5",
        "model,coding\n",
        HEADER + ROW.replace(",90,", ",nan,"),
    ],
)
def test_invalid_refresh_is_rejected(source: str) -> None:
    with pytest.raises(ValueError):
        render_costs(source, ["example-1.0"])


def test_task_costs_are_independent_of_token_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    models = {
        "new": {"cost": 12, "livebench_id": "new-2"},
        "other": {"livebench_id": "other-1"},
        "missing": {"cost": 8},
        "zero": {"livebench_id": "zero-1"},
    }
    costs = {
        "new-1": {"coding": 55},
        "new-2": {"general": 0.1},
        "other-1": {"coding": 0.5},
        "zero-1": {"coding": 0},
    }
    monkeypatch.setattr(
        rank_models, "_load_models_toml",
        lambda path: models if Path(path).name == "models.toml" else costs,
    )
    benchmark = {"categories": ["coding"], "min_score": 0, "scores": dict.fromkeys(models, 10)}
    monkeypatch.setattr(rank_models, "_load_benchmarks_toml", lambda _: [("test", benchmark)])
    monkeypatch.setattr(rank_models, "bootstrap_scores", lambda _: [])
    raw = rank_models._compute_raw("coding")
    assert {r[0]: r[5] for r in raw.results} == {
        "new": 12, "other": None, "missing": 8, "zero": None,
    }
    assert {r[0]: r[5] for r in raw.plot_results()} == {
        "new": None, "other": 0.5, "missing": None, "zero": None,
    }


def test_png_uses_dollar_coordinates_for_frontier_and_quadrants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("pandas")
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots()
    monkeypatch.setattr(plt, "subplots", lambda **kwargs: (fig, ax))
    monkeypatch.setattr(fig, "savefig", lambda *args: None)
    rank_models.create_plot(
        [("best", 0.1, None, None, 3, 20.0), ("cheap", 0.2, None, None, 3, 0.2)],
        str(tmp_path / "plot.png"), {"best": 1, "cheap": 2}, quadrants=True,
    )
    assert ax.get_xscale() == "log"
    assert ax.xaxis.get_major_formatter()(0.1) == "$0.10"
    frontier = next(line for line in ax.lines if line.get_label() == "Pareto frontier")
    assert list(frontier.get_xdata()) == [0.2, 20.0]
    assert list(ax.lines[-1].get_xdata()) == pytest.approx([2.0, 2.0])


def test_company_plot_uses_the_same_top_models_for_scores_bootstrap_and_costs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots()
    monkeypatch.setattr(plt, "subplots", lambda **kwargs: (fig, ax))
    monkeypatch.setattr(fig, "savefig", lambda *args: None)

    scores = {
        "a1": 0.05, "a2": 0.08, "a3": 0.11, "a4": 0.12,
        "b1": 0.15, "d1": 0.20, "d2": 0.24, "c1": 0.25,
    }
    raw = rank_models.RawRanking(
        results=[(model, score, None, None, 3, 50.0) for model, score in scores.items()],
        model_scores={},
        task_costs={"a1": 2, "a2": 3, "a3": 5, "a4": 10000, "b1": 1, "c1": 100, "d1": 1000},
        open_dict={},
        company_dict={model: model[0] for model in scores},
        title="Coding",
        benchmark_names=[],
        replicates=[
            {"a1": 0.30, "a2": 0.45, "a3": 0.60, "a4": 0.01},
            {"a2": 0.15, "a4": 0.01},
            {"a4": 0.01},
        ],
    )
    rank_models.create_company_ranking_plot(raw, str(tmp_path / "company.png"))

    assert [label.get_text() for label in ax.get_yticklabels()] == [
        "1. a  (n=3)", "2. b  (n=1)", "3. d  (n=2)", "4. c  (n=1)",
    ]
    circles = [line for line in ax.lines if line.get_marker() == "o"]
    assert [line.get_xdata()[0] for line in circles] == pytest.approx([8, 15, 22, 25])
    assert [line.get_markersize() for line in circles] == pytest.approx([11, 5, 7, 17])
    bars = [line for line in ax.lines if line.get_marker() == "|"]
    assert len(bars) == 1
    assert list(bars[0].get_xdata()) == pytest.approx([19.8, 40.2])


def test_cost_marker_sizes_fall_back_when_costs_do_not_vary() -> None:
    assert rank_models._cost_marker_sizes([12.0, 12.0, None]) == [7, 7, 7]
    assert rank_models._cost_marker_sizes([None, 0.0]) == [7, 7]
