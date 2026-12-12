"""Lab tests, inside the container:

    python -m tinyearth.lab gate 1      run gate 1 against its control, write runs/lab/gate-1.json
    python -m tinyearth.lab bench       measure steps per second, write docs/performance.md
"""
import argparse
import os
import sys
import time
from pathlib import Path

from ..run import guard
from . import gates, report

RUNS = Path(os.environ.get("TINYEARTH_RUNS", "runs"))
BENCH = (                   # (size, worlds, creatures per species)
    (128, 1, (0, 0, 0)), (128, 1, (120, 24, 40)), (128, 8, (120, 24, 40)), (256, 1, (120, 24, 40)),
    (256, 16, (120, 24, 40)))
BLOCK = 120


def bench(out):
    import jax

    from ..config import Config
    from ..run.session import keys_of, maker
    from ..step import block

    rows = []
    for size, count, start in BENCH:
        cfg = Config(size=size, start_count=start)
        making, living = keys_of(0, count)
        worlds = maker(cfg)(making)
        worlds, _ = block(cfg, worlds, living, BLOCK)            # compiles
        jax.block_until_ready(worlds)
        started = time.perf_counter()
        for _ in range(5):
            worlds, _ = block(cfg, worlds, living, BLOCK)
        jax.block_until_ready(worlds)
        speed = 5 * BLOCK / (time.perf_counter() - started)
        rows.append(f"| {size} x {size} | {count} | {' / '.join(map(str, start))} | {speed:,.0f} | {speed * count:,.0f} |")
        print(rows[-1], flush=True)
    device = jax.devices()[0].device_kind
    out.write_text(
        "# Performance\n\nWritten by `python -m tinyearth.lab bench` on "
        f"{time.strftime('%Y-%m-%d')}, device: {device}. Steps per second of the whole batch, blocks of "
        f"{BLOCK} steps, after compiling.\n\nThe plan's targets: 1,000 steps/s for an empty 128 x 128 world "
        "(gate 0) and 300 steps/s for a full 128 x 128 world.\n\n"
        "| Map | Worlds | Grazers / predators / humans at start | Steps/s | World-steps/s |\n|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tinyearth.lab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate", help="run one stage gate with its control (hours of GPU time)")
    gate.add_argument("number", type=int, choices=range(len(gates.GATES)))
    commands.add_parser("bench", help="measure speed and write docs/performance.md")
    args = parser.parse_args(argv)
    RUNS.mkdir(exist_ok=True)
    with guard.lock(RUNS, "lab", patience=5):
        if args.command == "bench":
            bench(Path("docs") / "performance.md")
        else:
            entry = report.write(RUNS, args.number, *gates.run_gate(RUNS, args.number))
            print(entry.model_dump_json(indent=2))


if __name__ == "__main__":
    try:
        main()
    except (guard.Busy, ValueError) as problem:
        sys.exit(str(problem))
