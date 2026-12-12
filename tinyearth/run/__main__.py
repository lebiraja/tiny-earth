"""Command line for runs. Examples, inside the container:

    python -m tinyearth.run new --kind demo --size 128 --worlds 1 --seed 1
    python -m tinyearth.run evolve --species all --worlds 8
    python -m tinyearth.run evolve --run ancestors-20261212-210000 --hours 8
    python -m tinyearth.run founders --run ancestors-20261212-210000
    python -m tinyearth.run continue --run real-20261213-080000 --years 20
"""
import argparse
import os
import sys
from pathlib import Path

from ..config import SPECIES, Config
from . import evolve, founders, guard, snapshots
from .session import Session, create

RUNS = Path(os.environ.get("TINYEARTH_RUNS", "runs"))
DEMO_START = {"grazer": 80, "predator": 12, "human": 20}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tinyearth.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser("new", help="make a run to watch: random creatures, nothing evolved")
    new.add_argument("--kind", choices=["demo"], default="demo")
    new.add_argument("--size", type=int, choices=[64, 128, 256], default=128, help="cells per side")
    new.add_argument("--worlds", type=int, default=1)
    new.add_argument("--seed", type=int, default=0)
    new.add_argument("--note", default="")

    ancestors = commands.add_parser("evolve", help="start or continue an ancestor run (overnight work)")
    ancestors.add_argument("--run", help="continue this ancestor run instead of starting one")
    ancestors.add_argument("--species", choices=list(evolve.GROUPS), default="all")
    ancestors.add_argument("--worlds", type=int, default=8)
    ancestors.add_argument("--size", type=int, choices=[64, 128, 256], default=128)
    ancestors.add_argument("--seed", type=int, default=0)
    ancestors.add_argument("--help-years", type=int, default=300, help="years in which newcomers may be added")
    ancestors.add_argument("--alone-years", type=int, default=50, help="years without help needed to pass")
    ancestors.add_argument("--hours", type=float, help="stop after this many hours")

    couple = commands.add_parser("founders", help="start a real run from the best couple of an ancestor run")
    couple.add_argument("--run", required=True, help="the ancestor run")
    couple.add_argument("--worlds", type=int, default=16)
    couple.add_argument("--size", type=int, choices=[64, 128, 256], default=256)
    couple.add_argument("--seed", type=int, default=0)

    going = commands.add_parser("continue", help="go on with any run without watching it")
    going.add_argument("--run", required=True)
    going.add_argument("--years", type=float, default=1.0)

    args = parser.parse_args(argv)
    RUNS.mkdir(exist_ok=True)
    if args.command == "new":
        counts = tuple(DEMO_START[name] for name in SPECIES)
        folder = create(RUNS, args.kind, Config(size=args.size, start_count=counts), args.worlds, args.seed,
                        args.note or "Random creatures, to watch", species=SPECIES)
        print(f"Made run {folder.name}. Open http://localhost:8102 to watch it.")
    elif args.command == "evolve":
        folder = _folder(args.run) if args.run else evolve.start(
            RUNS, args.species, args.worlds, args.size, args.seed, args.help_years, args.alone_years)
        print(f"Evolving {folder.name}. Ctrl-C saves and stops; `evolve --run {folder.name}` goes on.")
        status = evolve.evolve(RUNS, folder, args.hours)
        print(f"{folder.name} is {status['state']} at step {status['step']}.")
    elif args.command == "founders":
        with guard.lock(RUNS, "founders", patience=5):
            folder = founders.build(RUNS, _folder(args.run), args.worlds, args.size, args.seed)
        print(f"Made run {folder.name}.")
    else:
        with guard.lock(RUNS, args.run, patience=5):
            session = Session(_folder(args.run))
            end = session.step + int(args.years * session.cfg.steps_per_year)
            try:
                while session.step < end:
                    guard.wait_until_cool()
                    session.advance(min(evolve.BLOCK, end - session.step))
            finally:
                session.save(state="stopped")
                session.close()
        print(f"{args.run} is at step {session.step}.")


def _folder(run):
    folder = snapshots.run_folder(RUNS, run)
    if folder is None:
        sys.exit(f"There is no run '{run}' in {RUNS}/")
    return folder


if __name__ == "__main__":
    try:
        main()
    except guard.Busy as busy:
        sys.exit(f"{busy}. Close the page at http://localhost:8102 or wait until that job ends.")
