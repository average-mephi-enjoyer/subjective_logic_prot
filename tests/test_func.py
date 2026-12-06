from dataclasses import FrozenInstanceError
from math import prod
from pathlib import Path
from doxa import Opinion
import pytest
from func import Batch, DatasetError, Evidence, calculate, conjunction, read_dataset
from main import main


def batch(r: int, s: int) -> Batch:
    return (Evidence(r, s),) * 10


def test_initial_state() -> None:
    initial, = calculate(())
    assert initial.number == 0
    assert initial.processes == () and initial.batch_chain is None
    assert len(initial.profiles) == 10
    for p in initial.profiles:
        assert (p.positive_total, p.negative_total) == (0, 0)
        assert p.reputation == Opinion.vacuous(0.5)
        assert p.forecast == 0.5
    assert initial.historical_chain == Opinion.vacuous(0.5**10)
    assert initial.forecast == 0.0009765625


def test_evidence_mapping_and_chain_of_ten() -> None:
    step = calculate([batch(8, 2)])[1]
    for i, process in enumerate(step.processes, 1):
        op = process.local
        assert (op.b, op.d, op.u, op.a) == pytest.approx((8/12, 2/12, 2/12, 0.5))
        assert op.expectation() == 0.75
        assert process.prefix.expectation() == pytest.approx(0.75**i)
    assert step.batch_chain is step.processes[-1].prefix
    assert step.batch_chain.expectation() == pytest.approx(0.75**10)
    assert step.forecast == pytest.approx(0.75**10)


def test_slide_conjunction() -> None:
    x = Opinion(0.7, 0.1, 0.2, 0.5)
    z = conjunction(x, x)
    assert (z.b, z.d, z.u, z.a) == pytest.approx((7/12, 0.19, 17/75, 0.25))
    assert z.expectation() == pytest.approx(0.64)


def test_sequence_without_double_counting() -> None:
    _, first, second = calculate([batch(8, 2), batch(9, 1)])
    assert first.processes[0].prior == 0.5
    assert first.profiles[0].forecast == 0.75
    p = second.profiles[0]
    assert second.processes[0].prior == 0.75
    assert second.processes[0].local.expectation() == 0.875
    assert (p.positive_total, p.negative_total) == (17, 3)
    assert p.reputation.a == 0.5
    assert p.forecast == pytest.approx(18/22)
    assert second.forecast == pytest.approx((18/22)**10)
    assert second.batch_chain.expectation() == pytest.approx(0.875**10)
    assert first.profiles[0].positive_total == 8
    with pytest.raises(FrozenInstanceError):
        first.profiles[0].positive_total = 99


def test_missing_evidence_and_uncertainty() -> None:
    initial, pos, neg, empty = calculate([batch(8, 0), batch(0, 3), batch(0, 0)])
    for i, p in enumerate(empty.profiles):
        assert (initial.profiles[i].reputation.u > pos.profiles[i].reputation.u
                > neg.profiles[i].reputation.u == p.reputation.u)
        assert p == neg.profiles[i]
        assert empty.processes[i].local == Opinion.vacuous(neg.profiles[i].forecast)
    assert empty.forecast == neg.forecast
    assert empty.batch_chain.u == 1


def test_all_opinions_and_prefixes_on_heterogeneous_batches() -> None:
    batches = [tuple(Evidence(i*j, (10-i)*(4-j)) for i in range(10))
               for j in range(1, 5)]
    history = calculate(batches)
    for step in history:
        expected = prod(p.forecast for p in step.profiles)
        assert step.forecast == pytest.approx(expected, rel=1e-12, abs=1e-18)
        ops = [step.historical_chain, *(p.reputation for p in step.profiles)]
        prefix_p = 1.0
        for i, pr in enumerate(step.processes):
            assert pr.prior == history[step.number-1].profiles[i].forecast
            assert pr.evidence == batches[step.number-1][i]
            ops.extend((pr.local, pr.prefix))
            prefix_p *= pr.local.expectation()
            assert pr.prefix.expectation() == pytest.approx(prefix_p, rel=1e-12, abs=1e-18)
        for op in ops:
            assert all(0 <= v <= 1 for v in (op.b, op.d, op.u, op.expectation()))
            assert 0 < op.a < 1
            assert op.b + op.d + op.u == pytest.approx(1, abs=1e-14)


def test_repeat_and_revise_early_batch(tmp_path: Path) -> None:
    path = tmp_path / "input.txt"
    data = "3\n" + "8 2\n"*10 + "5 2\n"*10 + "1 4\n"*10
    path.write_text(data, encoding="utf-8")
    original = calculate(read_dataset(path))
    assert original == calculate(read_dataset(path))
    path.write_text(data.replace("8 2", "4 6", 1), encoding="utf-8")
    corrected = calculate(read_dataset(path))
    assert corrected[0] == original[0]
    for old, new in zip(original[1:], corrected[1:], strict=True):
        assert old.profiles[1:] == new.profiles[1:]
        assert old.forecast != new.forecast
        assert old.batch_chain.expectation() != new.batch_chain.expectation()
    assert corrected[2].processes[0].prior == pytest.approx(5/12)
    assert corrected[3].processes[0].prior == pytest.approx(10/19)


@pytest.mark.parametrize(("data", "message"), [
    (b"", "Строка 1: отсутствует"),
    (b"\n\n", "Строка 3: отсутствует"),
    (b"\n-1", "Строка 2: ожидалось целое"),
    (b"1.0", "Строка 1: ожидалось целое"),
    (b"1 1", "Строка 1: ожидалось одно"),
    (b"1\n1 1\n\n", "Строка 4: конец файла"),
    (b"1\n1 2 3", "Строка 2: ожидались ровно два"),
    (b"1\n1", "Строка 2: ожидались ровно два"),
    (b"1\n1 -2", "Строка 2: ожидалось целое"),
    (b"1\n\n1 0.5", "Строка 3: ожидалось целое"),
    (b"1\n?\xff", "Строка 2: требуется кодировка"),
    (b"0\n0 0", "Строка 2: лишние"),
    (b"1\n" + b"0 0\n"*11, "Строка 12: лишние"),
])
def test_invalid_dataset(tmp_path: Path, data: bytes, message: str) -> None:
    path = tmp_path / "dataset.txt"
    path.write_bytes(data)
    with pytest.raises(DatasetError, match=message):
        read_dataset(path)


def test_valid_files_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "data"
    with pytest.raises(FileNotFoundError):
        read_dataset(path)
    path.write_text("\ufeff0\n", encoding="utf-8")
    assert read_dataset(path) == ()
    path.write_bytes(b"\n2\r\n" + b"8 2\r\n\n"*10 + b"0 0\n"*10)
    assert read_dataset(path) == (batch(8, 2), batch(0, 0))


def test_invalid_input_cli(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "invalid.txt"
    output = tmp_path / "results"
    for contents in (None, "1\n-2 0"):
        if contents is not None:
            path.write_text(contents, encoding="utf-8")
        assert main([str(path), "--output-dir", str(output)]) == 1
        error = capsys.readouterr().err
        assert "Ошибка" in error and "Traceback" not in error
        assert not output.exists()
