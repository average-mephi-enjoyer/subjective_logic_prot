import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from random import Random

SEED = 42
BATCH_COUNT = 16
COMPANY_COUNT = 10
C9_PERCENT = (1, 1, 1, 1, 1, 1, 1, 1, 5, 9, 12, 12, 8, 5, 2, 1)


@dataclass(frozen=True)
class Observation:
    batch: int
    company: str
    n: int
    q: float
    r: int
    s: int
    scenario: str


def defect_model(company: int, batch: int, rng: Random) -> tuple[float, str]:
    match company:
        case 1:
            return 0.0075, "Стабильное высокое качество"
        case 2:
            return 0.015, "Стабильное хорошее качество"
        case 3:
            return (500 - 30 * (batch - 1)) / 10_000, "Постепенное улучшение"
        case 4:
            return (15 + 7 * (batch - 1)) / 1500, "Постепенное ухудшение"
        case 5:
            return 0.04, "Стабильное среднее качество"
        case 6:
            if batch == 9:
                return 0.225, "Единичный производственный сбой"
            return 0.0075, "Штатный режим" if batch < 9 else "Возврат к штатному режиму"
        case 7:
            return rng.randint(100, 600) / 10_000, "Переменная вероятность брака"
        case 8:
            if batch in (10, 11):
                return 0.0075, "Сведения отсутствуют"
            return 0.0075, "Ограниченный объём проверок"
        case 9:
            if batch <= 8:
                scenario = "Штатный режим"
            elif batch <= 12:
                scenario = "Период ухудшения"
            else:
                scenario = "Восстановление качества"
            return C9_PERCENT[batch - 1] / 100, scenario
        case 10:
            return 0.006, "Стабильное высокое качество"
        case _:
            raise ValueError(f"Неизвестное предприятие C{company}")


def generate() -> list[Observation]:
    master = Random(SEED)
    rows = []
    for batch in range(1, BATCH_COUNT + 1):
        for company in range(1, COMPANY_COUNT + 1):
            rng = Random(master.getrandbits(128))
            if company == 8:
                n = 0 if batch in (10, 11) else rng.randint(5, 15)
            else:
                n = rng.randint(100, 200)
            q, scenario = defect_model(company, batch, rng)
            s = rng.binomialvariate(n, q)
            rows.append(Observation(batch, f"C{company}", n, q, n - s, s, scenario))
    return rows


def write_dataset(directory: Path) -> None:
    rows = generate()
    lines = [str(BATCH_COUNT), *(f"{row.r} {row.s}" for row in rows)]
    (directory / "dataset.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    with (directory / "dataset_metadata.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(field.name for field in fields(Observation))
        writer.writerows(astuple(row) for row in rows)


if __name__ == "__main__":
    write_dataset(Path(__file__).resolve().parent)
