from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
import re
from doxa import Opinion


COMPANY_COUNT = 10
BASE_RATE = 0.5


class DatasetError(ValueError):
    """Dataset error"""


@dataclass(frozen=True, slots=True)
class Evidence:
    positive: int
    negative: int


type Batch = tuple[Evidence, ...]


def _number(token: str, line: int) -> int:
    if not re.fullmatch(r"[0-9]+", token):
        raise DatasetError(f"Строка {line}: ожидалось целое неотрицательное "
                           f"число, получено {token!r}.")
    try:
        return int(token)
    except ValueError as exc:
        raise DatasetError(f"Строка {line}: слишком длинная запись числа.") from exc


def read_dataset(path: Path) -> tuple[Batch, ...]:
    count = None
    batches: list[Batch] = []
    current: list[Evidence] = []
    line = 0
    with path.open("rb") as source:
        for line, raw in enumerate(source, 1):
            try:
                tokens = raw.decode("utf-8-sig" if line == 1 else "utf-8").split()
            except UnicodeDecodeError as exc:
                raise DatasetError(f"Строка {line}: требуется кодировка UTF-8.") from exc
            if not tokens:
                continue
            if count is None:
                if len(tokens) != 1:
                    raise DatasetError(f"Строка {line}: ожидалось одно число партий N.")
                count = _number(tokens[0], line)
                continue
            if len(batches) == count:
                raise DatasetError(f"Строка {line}: лишние данные после {count} партий.")
            if len(tokens) != 2:
                raise DatasetError(f"Строка {line}: ожидались ровно два числа r s.")
            current.append(Evidence(*(_number(token, line) for token in tokens)))
            if len(current) == COMPANY_COUNT:
                batches.append(tuple(current))
                current.clear()
    if count is None:
        raise DatasetError(f"Строка {line + 1}: отсутствует количество партий N.")
    if len(batches) != count:
        raise DatasetError(f"Строка {line + 1}: конец файла, ожидались данные партии "
                           f"{len(batches) + 1}, предприятия C{len(current) + 1}.")
    return tuple(batches)


def conjunction(x: Opinion, y: Opinion) -> Opinion:
    base_rate = x.a * y.a
    denominator = (1 - x.a) + x.a * (1 - y.a)
    left = x.b * y.u
    right = x.u * y.b
    belief = x.b * y.b + (
        (1 - x.a) * y.a * left + x.a * (1 - y.a) * right
    ) / denominator
    uncertainty = x.u * y.u + (
        (1 - y.a) * left + (1 - x.a) * right
    ) / denominator
    disbelief = x.d + (1 - x.d) * y.d
    return Opinion(belief, disbelief, uncertainty, base_rate, allow_dogmatic=True)


@dataclass(frozen=True, slots=True)
class Profile:
    positive_total: int
    negative_total: int
    reputation: Opinion

    @property
    def forecast(self) -> float:
        return self.reputation.expectation()


@dataclass(frozen=True, slots=True)
class ProcessResult:
    evidence: Evidence
    local: Opinion
    prefix: Opinion

    @property
    def prior(self) -> float:
        return self.local.a


@dataclass(frozen=True, slots=True)
class Snapshot:
    number: int
    profiles: tuple[Profile, ...]
    processes: tuple[ProcessResult, ...]
    historical_chain: Opinion

    @property
    def batch_chain(self) -> Opinion | None:
        return self.processes[-1].prefix if self.processes else None

    @property
    def forecast(self) -> float:
        return self.historical_chain.expectation()


type History = tuple[Snapshot, ...]


def _chain(opinions: Iterable[Opinion]) -> Iterator[Opinion]:
    return accumulate(opinions, conjunction)


def _snapshot(number: int, profiles: tuple[Profile, ...],
              processes: tuple[ProcessResult, ...]) -> Snapshot:
    historical = tuple(_chain(p.reputation for p in profiles))[-1]
    return Snapshot(number, profiles, processes, historical)


def calculate(batches: Iterable[Batch]) -> History:
    profiles = tuple(Profile(0, 0, Opinion.vacuous(BASE_RATE))
                     for _ in range(COMPANY_COUNT))
    history = [_snapshot(0, profiles, ())]
    for number, batch in enumerate(batches, 1):
        if len(batch) != COMPANY_COUNT:
            raise ValueError(f"Партия {number}: требуется {COMPANY_COUNT} предприятий.")
        local_opinions: list[Opinion] = []
        updated: list[Profile] = []
        for company, (old, evidence) in enumerate(zip(profiles, batch, strict=True), 1):
            r, s = evidence.positive, evidence.negative
            total_r = old.positive_total + r
            total_s = old.negative_total + s
            try:
                local = Opinion.from_evidence(r=r, s=s, a=old.forecast)
                reputation = Opinion.from_evidence(r=total_r, s=total_s, a=BASE_RATE)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Партия {number}, предприятие C{company}: "
                                 f"невозможно представить суждение в doxa ({exc}).") from exc
            local_opinions.append(local)
            updated.append(Profile(total_r, total_s, reputation))
        processes = tuple(ProcessResult(evidence, local, prefix)
                          for evidence, local, prefix in
                          zip(batch, local_opinions, _chain(local_opinions), strict=True))
        profiles = tuple(updated)
        history.append(_snapshot(number, profiles, processes))
    return tuple(history)
