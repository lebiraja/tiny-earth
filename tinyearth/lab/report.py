"""Gate results as JSON files in runs/lab/, one per gate. A gate that has not run is shown with passed null."""
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from ..run.snapshots import write_json
from . import gates


class GateResult(BaseModel):
    gate: int
    title: str
    question: str
    measure: str
    passMark: str
    result: float | None = None
    control: float | None = None
    interval: tuple[float, float] | None = None     # 95% bootstrap interval of result - control
    seeds: int = 0
    passed: bool | None = None
    ranAt: str | None = None
    note: str = "Not run yet."


def _planned(gate):
    return GateResult(gate=gate.number, title=gate.title, question=gate.question, measure=gate.measure,
                      passMark=gate.pass_mark)


def path_of(runs, number):
    return Path(runs) / "lab" / f"gate-{number}.json"


def results(runs):
    """Every gate, run or not, in order. The wording always comes from gates.py."""
    out = []
    for gate in gates.GATES:
        planned = _planned(gate)
        file = path_of(runs, gate.number)
        if file.exists():
            found = GateResult.model_validate_json(file.read_text())
            planned = found.model_copy(update=planned.model_dump(include={"title", "question", "measure", "passMark"}))
        out.append(planned.model_dump())
    return out


def write(runs, number, result, control, interval, seeds, passed, note):
    entry = _planned(gates.GATES[number]).model_copy(update=dict(
        result=result, control=control, interval=interval, seeds=seeds, passed=bool(passed), note=note,
        ranAt=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")))
    path_of(runs, number).parent.mkdir(parents=True, exist_ok=True)
    write_json(path_of(runs, number), json.loads(entry.model_dump_json()))
    return entry
