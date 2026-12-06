import json
from pathlib import Path
import struct
import subprocess
import sys
from xml.etree import ElementTree
import pytest
from func import Evidence, calculate
from ris import figures


PROFILE_PLOTS = ("enterprise_b", "enterprise_d", "enterprise_u", "enterprise_forecast")
CHAIN_PLOTS = ("chain_historical_components", "chain_next_forecast",
               "batch_chain_components", "batch_forecast_vs_assessment")


@pytest.mark.parametrize("count", [0, 1, 3])
def test_plot_series(count: int) -> None:
    history = calculate([tuple(Evidence(i + j, 1 + j) for i in range(10))
                         for j in range(count)])
    plots = dict(figures(history))
    assert set(plots) == set(PROFILE_PLOTS + CHAIN_PLOTS)
    colors = []
    for name, fig in plots.items():
        ax, = fig.axes
        is_batch = name.startswith("batch_")
        steps = list(range(1 if is_batch else 0, count + 1))
        assert ax.get_ylim() == (0, 1)
        for line in ax.lines:
            assert list(line.get_xdata()) == steps
            assert len(line.get_ydata()) == len(steps)
        if len(ax.lines) > 1:
            assert ax.get_legend() is not None
        if name in PROFILE_PLOTS:
            assert len(ax.lines) == 10
            colors.append([line.get_color() for line in ax.lines])
        if name == "batch_forecast_vs_assessment":
            before, after = ax.lines
            assert list(before.get_ydata()) == [s.forecast for s in history[:-1]]
            assert list(after.get_ydata()) == [s.batch_chain.expectation() for s in history[1:]]
        fig.clear()
    assert all(palette == colors[0] for palette in colors)


@pytest.mark.parametrize("count", [0, 2])
def test_cli_outputs(tmp_path: Path, count: int) -> None:
    source = tmp_path / "партии.txt"
    source.write_text(f"{count}\n" + ("8 2\n"*10 + "9 1\n"*10 if count else ""),
                      encoding="utf-8")
    output = tmp_path / "output"
    args = [sys.executable, str(Path(__file__).resolve().parents[1] / "main.py"),
            str(source)]
    if count:
        output = tmp_path / "графики и отчёт"
        args.extend(["--output-dir", str(output)])
    run = subprocess.run(args, cwd=tmp_path, capture_output=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    assert {path.name for path in output.iterdir()} == (
        {f"{name}.{ext}" for name in PROFILE_PLOTS + CHAIN_PLOTS for ext in ("png", "svg")}
        | {"report.txt", "history.json"}
    )
    for name in PROFILE_PLOTS + CHAIN_PLOTS:
        root = ElementTree.parse(output / f"{name}.svg").getroot()
        assert root.tag.endswith("}svg")
        png = (output / f"{name}.png").read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", png[16:24]) == (3000, 1620)
        start = png.index(b"pHYs") + 4
        assert struct.unpack(">IIB", png[start:start+9]) == (11811, 11811, 1)
    summary = (output / "report.txt").read_text(encoding="utf-8")
    assert summary in run.stdout
    assert str(output) in run.stdout
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    assert [step["batch"] for step in history] == list(range(count + 1))
    assert history[0]["batch_chain"] is None
    assert history[0]["next_forecast"] == 0.5**10
    assert len(history[-1]["companies"]) == 10
    if count:
        first, last = history[1:]
        c = last["companies"][0]
        assert (c["r"], c["s"], c["R"], c["S"]) == (9, 1, 17, 3)
        assert c["prior"] == first["companies"][0]["next_forecast"] == 0.75
        assert c["local"]["P"] == c["prefix_chain"]["P"] == 0.875
        assert c["reputation"]["P"] == pytest.approx(18/22)
        assert last["batch_chain"]["P"] == pytest.approx(0.875**10)
        assert last["historical_chain"]["P"] == last["next_forecast"]
    else:
        assert "Партий нет" in summary

def test_failed_publish_preserves_previous_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from main import save_results
    source = tmp_path / "input.txt"
    source.write_text("0", encoding="utf-8")
    output = tmp_path / "result"
    output.mkdir()
    originals = {"report.txt": "previous report", "history.json": "previous history"}
    for name, content in originals.items():
        (output / name).write_text(content, encoding="utf-8")
    monkeypatch.setattr("ris.save_plots", lambda history, stage: None)
    original_replace = Path.replace
    published = []

    def replace(path: Path, destination: Path) -> Path:
        if destination.parent == output and path.parent.name != "previous":
            published.append(destination)
            if len(published) == 2:
                raise PermissionError("Файл занят")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(PermissionError, match="Файл занят"):
        save_results(calculate([]), output, source, "new report")
    assert len(published) == 2
    assert {p.name: p.read_text(encoding="utf-8") for p in output.iterdir()} == originals
