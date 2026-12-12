"""The ancestor phase: hidden worlds that start from random brains and evolve their own instincts.

While a species is below its minimum, random newcomers are added. That help is counted, logged, and
allowed only in the first part of the phase. The phase passes only after a set span without any help.
"""
import signal
import threading
import time

import jax
import numpy as np

from ..config import SPECIES, Config
from ..life import birth
from . import guard
from .session import Session, create

GROUPS = {"grazer": ("grazer",), "grazer,predator": ("grazer", "predator"), "all": SPECIES}
START = {"grazer": 120, "predator": 24, "human": 40}
MINIMUM = {"grazer": 40, "predator": 12, "human": 16}
BLOCK = 120                 # steps between two looks at the worlds
LIVE_EVERY = 2.0            # seconds
REPORT_EVERY = 60.0
HELP_STREAM = 1 << 29       # keeps the chance of help apart from the chance of the steps


def start(runs, species="all", worlds=8, size=128, seed=0, help_years=300, alone_years=50, note=""):
    """A new ancestor run. Nothing is stepped yet."""
    names = GROUPS[species]
    cfg = Config(size=size, start_count=tuple(START[n] if n in names else 0 for n in SPECIES))
    plan = {"help_years": help_years, "alone_years": alone_years,
            "minimum": [MINIMUM[n] if n in names else 0 for n in SPECIES]}
    return create(runs, "ancestors", cfg, worlds, seed, note or f"Ancestors: {', '.join(names)}",
                  species=names, evolve=plan)


def evolve(runs, folder, hours=None):
    """Go on with an ancestor run until it passes, fails, `hours` are over, or Ctrl-C / SIGTERM.
    Always saves before it returns."""
    stop = threading.Event()
    for sign in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sign, lambda *_: stop.set())
    with guard.lock(runs, folder.name, patience=5):
        session = Session(folder)
        try:
            _live(session, stop, hours)
        finally:
            session.save()
            session.close()
    return session.status


def _live(session, stop, hours):
    cfg, plan, status = session.cfg, session.config["evolve"], session.status
    chosen = [i for i, least in enumerate(plan["minimum"]) if least > 0]
    help_ends = plan["help_years"] * cfg.steps_per_year
    alone = plan["alone_years"] * cfg.steps_per_year
    minimum = tuple(plan["minimum"])
    top_up = jax.jit(jax.vmap(lambda world, key: birth.top_up(cfg, world, minimum, key)))
    help_keys = jax.vmap(jax.random.fold_in, (0, None))(session.keys, HELP_STREAM)
    status.setdefault("helped", 0)
    status.setdefault("lastHelp", 0)
    session.write_status(state="evolving")
    ends = time.monotonic() + hours * 3600 if hours else None
    live_at = report_at = 0.0

    while not stop.is_set() and (ends is None or time.monotonic() < ends):
        guard.wait_until_cool(stop.is_set)
        session.advance(BLOCK)
        if session.step < help_ends:
            keys = jax.vmap(jax.random.fold_in)(help_keys, session.worlds.step)
            worlds, added = top_up(session.worlds, keys)
            added = np.asarray(added)
            if added.any():
                session.change(worlds)
                for w, s in zip(*np.nonzero(added)):
                    session.events.note(session.step, int(w), "birth",
                                        f"{added[w, s]} random {SPECIES[s]}s were added from outside.",
                                        added=int(added[w, s]), species=int(s))
                status["helped"] += int(added.sum())
                status["lastHelp"] = session.step

        alive = np.asarray(session.worlds.creatures.alive)
        lasting = [w for w in range(session.count)
                   if all(alive[w, cfg.slots_of(s)].any() for s in chosen)]
        if session.step >= max(help_ends, status["lastHelp"]) + alone:
            session.write_status(state="passed" if lasting else "failed", settled=lasting)
            break
        if session.step >= help_ends and not lasting:
            session.write_status(state="failed", settled=[])
            break

        now = time.monotonic()
        if now >= live_at:
            session.write_live()
            live_at = now + LIVE_EVERY
        if now >= report_at:
            years = session.step / cfg.steps_per_year
            print(f"year {years:.1f}: {len(lasting)} of {session.count} worlds have every species, "
                  f"{status['helped']} helpers so far, drift {session.books.drift:.2e}", flush=True)
            report_at = now + REPORT_EVERY
    else:
        session.write_status(state="stopped")
