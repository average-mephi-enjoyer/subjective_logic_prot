from collections.abc import Iterator, Sequence
from pathlib import Path
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from func import COMPANY_COUNT, History


def _figure(title: str, ylabel: str) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(10, 5.4), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontsize=15, pad=12)
    ax.set_xlabel("Количество обработанных партий")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.grid(alpha=0.24)
    ax.set_axisbelow(True)
    return fig, ax


def _line(ax: Axes, x: Sequence[int], y: Sequence[float],
          label: str, index: int) -> None:
    ax.plot(x, y, label=label, color=colormaps["tab10"](index),
            marker=("o", "s", "^", "D", "v")[index % 5], markersize=3.5,
            linewidth=1.6, linestyle=("-", "--", "-.", ":")[index % 4])


def _finish(ax: Axes, x: Sequence[int], legend: bool = True) -> None:
    if len(x) <= 1:
        tick = x[0] if x else 0
        ax.set_xlim(tick - 0.5, tick + 0.5)
        ax.set_xticks([tick])
    if not x:
        ax.text(0.5, 0.5, "Обработанных партий нет", transform=ax.transAxes,
                ha="center", va="center")
    if legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


def figures(history: History) -> Iterator[tuple[str, Figure]]:
    steps = [step.number for step in history]
    for key, title, ylabel in (
        ("b", "Доверие к результатам процессов предприятий", "Доверие B"),
        ("d", "Недоверие к результатам процессов предприятий", "Недоверие D"),
        ("u", "Неопределённость репутации предприятий", "Неопределённость U"),
        ("forecast", "Прогноз предприятий и априорная оценка следующей партии",
         "Вероятность годности"),
    ):
        fig, ax = _figure(title, ylabel)
        for i in range(COMPANY_COUNT):
            profiles = [step.profiles[i] for step in history]
            values = ([p.forecast for p in profiles] if key == "forecast" else
                      [getattr(p.reputation, key) for p in profiles])
            _line(ax, steps, values, f"C{i + 1}", i)
        _finish(ax, steps)
        yield f"enterprise_{key}", fig
    batches = history[1:]
    batch_steps = steps[1:]
    for name, title, x, opinions in (
        ("chain_historical_components", "Историческое суждение о цепочке",
         steps, [s.historical_chain for s in history]),
        ("batch_chain_components", "Итоговое суждение о прохождении партии",
         batch_steps, [s.processes[-1].prefix for s in batches]),
    ):
        fig, ax = _figure(title, "Значение компонента")
        for i, key in enumerate(("b", "d", "u", "a")):
            _line(ax, x, [getattr(opinion, key) for opinion in opinions], key, i)
        _finish(ax, x)
        yield name, fig
    fig, ax = _figure("Прогноз годности образца следующей партии по цепочке",
                      "Вероятность годности")
    _line(ax, steps, [s.forecast for s in history], "Прогноз", 0)
    _finish(ax, steps, legend=False)
    yield "chain_next_forecast", fig
    fig, ax = _figure("Прогноз и оценка одной и той же партии",
                      "Вероятностная проекция")
    _line(ax, batch_steps, [s.forecast for s in history[:-1]], "До обработки", 0)
    _line(ax, batch_steps, [s.processes[-1].prefix.expectation() for s in batches],
          "После получения свидетельств", 1)
    _finish(ax, batch_steps)
    yield "batch_forecast_vs_assessment", fig


def save_plots(history: History, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, fig in figures(history):
        try:
            fig.savefig(directory / f"{name}.png", dpi=300)
            fig.savefig(directory / f"{name}.svg")
        finally:
            fig.clear()
