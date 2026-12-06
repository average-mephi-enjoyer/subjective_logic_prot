import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from doxa import Opinion
from ris import save_plots
from func import BASE_RATE, COMPANY_COUNT, History, Snapshot, calculate, read_dataset


def _opinion_text(op: Opinion) -> str:
    return f"b={op.b:.10g}, d={op.d:.10g}, u={op.u:.10g}, a={op.a:.10g}"


def report(step: Snapshot) -> str:
    lines = [
        f"Обработано партий: {step.number}",
        f"Предприятий: {COMPANY_COUNT}",
        f"Начальные условия: R=S=0, a₀={BASE_RATE}, W=2, ρ=(0, 0, 1, 0.5).",
        "",
        "Итоговые профили предприятий",
        "Предприятие | R | S | B | D | U | a₀ | Pnext",
    ]
    for i, profile in enumerate(step.profiles, 1):
        op = profile.reputation
        lines.append(f"C{i} | {profile.positive_total} | {profile.negative_total} | "
                     f"{op.b:.10g} | {op.d:.10g} | {op.u:.10g} | {op.a:g} | "
                     f"{profile.forecast:.10g}")
    lines.extend(["", "Доверенность последней партии"])
    last = step.batch_chain
    if last is None:
        lines.append("Партий нет. Суждение о конкретной партии отсутствует.")
    else:
        lines.extend([_opinion_text(last), f"P = {last.expectation():.10g}"])
    lines.extend(["", "Интегральная историческая оценка цепочки",
                  f"Ωhist: {_opinion_text(step.historical_chain)}",
                  f"P = {step.forecast:.10g}", "",
                  "Модельная прогнозная вероятность годности случайно выбранного "
                  f"образца следующей партии: {100 * step.forecast:.10g} %."])
    return "\n".join(lines) + "\n"


def _opinion_data(op: Opinion) -> dict[str, float]:
    return {"b": op.b, "d": op.d, "u": op.u, "a": op.a, "P": op.expectation()}


def _record(step: Snapshot) -> dict:
    companies = []
    for i, profile in enumerate(step.profiles):
        entry = {"company": i + 1, "R": profile.positive_total,
                 "S": profile.negative_total, "reputation": _opinion_data(profile.reputation),
                 "next_forecast": profile.forecast}
        if step.processes:
            process = step.processes[i]
            entry.update(r=process.evidence.positive, s=process.evidence.negative,
                         prior=process.prior, local=_opinion_data(process.local),
                         prefix_chain=_opinion_data(process.prefix))
        companies.append(entry)
    last = step.batch_chain
    return {"batch": step.number, "companies": companies,
            "batch_chain": _opinion_data(last) if last is not None else None,
            "historical_chain": _opinion_data(step.historical_chain),
            "next_forecast": step.forecast}


def save_results(history: History, directory: Path, source: Path, summary: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        (stage / "report.txt").write_text(summary, encoding="utf-8")
        with (stage / "history.json").open("w", encoding="utf-8") as target:
            target.write("[\n")
            for i, step in enumerate(history):
                if i:
                    target.write(",\n")
                json.dump(_record(step), target, ensure_ascii=False, allow_nan=False)
            target.write("\n]\n")
        save_plots(history, stage)
        files = list(stage.iterdir())
        for file in files:
            destination = directory / file.name
            if destination.is_dir():
                raise IsADirectoryError(f"Путь результата занят каталогом: {destination}")
            if destination.exists() and destination.samefile(source):
                raise ValueError(f"Путь результата совпадает с датасетом: {destination}")
        backup = stage / "previous"
        backup.mkdir()
        with ExitStack() as rollback:
            for file in files:
                destination = directory / file.name
                if destination.exists() or destination.is_symlink():
                    previous = destination.replace(backup / file.name)
                    rollback.callback(previous.replace, destination)
                else:
                    rollback.callback(destination.unlink, missing_ok=True)
                file.replace(destination)
            rollback.pop_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Оценка доверенности цепочки из 10 предприятий"
    )
    parser.add_argument("dataset", type=Path, help="путь к текстовому датасету UTF-8")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                        help="каталог результатов (по умолчанию output)")
    args = parser.parse_args(argv)
    try:
        history = calculate(read_dataset(args.dataset))
        summary = report(history[-1])
        save_results(history, args.output_dir, args.dataset, summary)
    except (OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(summary, end="")
    print(f"Результаты: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
