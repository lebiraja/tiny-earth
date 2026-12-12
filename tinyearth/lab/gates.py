"""The stage gates of docs/plan.md: question, measure and pass mark, fixed before any test runs.

docs/gates.md repeats this wording. Every gate runs on at least 20 seeds never used for evolving,
against a control that changes one thing on the same seeds, and reports the 95% bootstrap interval
of the paired difference, result minus control.
"""
import tempfile
import time
from dataclasses import dataclass

import numpy as np

SEEDS = 20
BATCH = 10                  # worlds per trial, so two trials make the 20 seeds
FIRST_SEED = 1_000_000      # evolving uses seeds below this
BLOCK = 240                 # one day
RESAMPLES = 10_000


@dataclass(frozen=True)
class Gate:
    number: int
    title: str
    question: str
    measure: str
    pass_mark: str
    control: str


GATES = (
    Gate(0, "A steady world", "Does the land stay in balance for 100 years without creatures?",
         "Share of worlds whose energy and water books stay within 0.1% for 100 years and whose mean air "
         "temperature in years 91-100 is within 3 C of years 11-20. Speed of one empty 128 x 128 world.",
         "At least 19 of 20 worlds, and at least 1,000 steps per second. Looking right in the browser is "
         "judged by eye.",
         "The same worlds without sudden weather changes (storms, droughts, cold snaps)."),
    Gate(1, "Grazers evolve", "Do evolved grazers live longer than random ones on maps they never saw?",
         "Mean years lived by 32 placed grazers, counted up to 50 years; share of worlds with grazers left "
         "after 50 years, with no help.",
         "The lower end of the interval (evolved minus random) at least as large as the control, so evolved at "
         "least 2x random, and grazers left in at least 80% of worlds.",
         "The same number of grazers with random brains."),
    Gate(2, "Hunters and hunted", "Can grazers and predators last together on a 256 x 256 map?",
         "Share of worlds in which both species are still alive after 50 years, no help.",
         "At least 70% of worlds.",
         "The same, with random predator brains."),
    Gate(3, "Learning in life", "Do the same evolved brains live longer when they can learn, while food moves?",
         "Mean years lived by 32 placed grazers in 20 years, learning on, food patches moving one width a "
         "year. Repeated at food_shift 0, 0.5 and 2 for the note.",
         "The interval of the paired difference (on minus off) lies above 0. If not, adjust how fast the "
         "world changes and repeat.",
         "The same brains and worlds with learning off."),
    Gate(4, "A family of humans", "Can one couple found a people?",
         "Share of couple worlds in which a third generation is born within 60 years.",
         "At least 25% of worlds, and more than the control.",
         "A couple with random brains."),
    Gate(5, "Useful things", "Are changed or joined things used more when their properties mean something?",
         "Uses of made things per human year in 60 years; in the note, years lived by adult users against "
         "adults who never used one.",
         "The interval of the paired difference lies above 0, and users live longer than non-users.",
         "New objects get shuffled properties."),
    Gate(6, "Passing it on", "Do behaviours spread beyond the family and outlive their first user?",
         "Kinds of made things per world used by at least three creatures outside the first user's close "
         "family, and used after the first user died, in 80 years.",
         "The interval of the paired difference lies above 0.",
         "Copying switched off."),
)


def bootstrap(values, rng=None):
    """95% interval of the mean."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return None
    rng = rng or np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _mean(values):
    values = np.asarray(values, float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


# ---- running worlds ----

def trials(cfg, gate, groups_for, years, measure):
    """One value per seed: worlds made from unseen seeds, `groups_for(seed)` placed in them, lived for
    `years`, then `measure(session, world)`."""
    from ..run.founders import new_worlds
    from ..run.session import Session, create
    values = []
    for batch in range(SEEDS // BATCH):
        seed = FIRST_SEED + 1000 * gate + batch
        worlds = new_worlds(cfg, BATCH, seed, groups_for(seed))
        with tempfile.TemporaryDirectory() as folder:
            session = Session(create(folder, "lab", cfg, BATCH, seed, worlds=worlds, name="trial"), autosave=0)
            steps = round(years * cfg.steps_per_year)
            while session.step < steps:
                session.advance(BLOCK)
            session.close_books()
            values += [measure(session, w) for w in range(BATCH)]
            session.close()
    return np.array(values, float)


def years_lived(species):
    """Mean years the placed creatures of a species lived, those still alive counted until the end."""
    def measure(session, w):
        placed = [r for r in session.records.family(w, species) if r["mother"] < 0]
        ends = [(r["diedStep"] if r["diedStep"] is not None else session.step) - max(r["bornStep"], 0)
                for r in placed]
        return np.mean(ends) / session.cfg.steps_per_year if ends else np.nan
    return measure


def alive(*species):
    def measure(session, w):
        c = np.asarray(session.worlds.creatures.alive[w])
        return float(all(c[session.cfg.slots_of(s)].any() for s in species))
    return measure


def generation_reached(at_least):
    def measure(session, w):
        return float(max((r["generation"] for r in session.records.family(w, 2)), default=0) >= at_least)
    return measure


def uses_per_human_year(session, w):
    things = session.records.objects(w)
    uses = sum(u["count"] for t in things for u in t["uses"] if t["makerSpecies"] == 2)
    people = session.records.family(w, 2)
    years = sum(((r["diedStep"] if r["diedStep"] is not None else session.step) - max(r["bornStep"], 0))
                for r in people) / session.cfg.steps_per_year
    return uses / years if years else np.nan


def users_live_longer(session, w):
    """Years lived by adult humans who used a made thing, minus those who never did. NaN without both."""
    users = {u["user"] for t in session.records.objects(w) for u in t["uses"]}
    adult = session.cfg.species[2].adult_years * session.cfg.steps_per_year
    lives = {r["id"]: (r["diedStep"] if r["diedStep"] is not None else session.step) - max(r["bornStep"], 0)
             for r in session.records.family(w, 2)}
    grown = {i: life for i, life in lives.items() if life >= adult}
    used = [life for i, life in grown.items() if i in users]
    never = [life for i, life in grown.items() if i not in users]
    if not used or not never:
        return np.nan
    return (np.mean(used) - np.mean(never)) / session.cfg.steps_per_year


def kinds_spread(session, w):
    from . import discoveries
    return float(len(discoveries.spread(session.records, w)))


# ---- the gates ----

def _source(runs, kind):
    """The newest saved ancestor run that has passed its phase, else the newest ancestor run."""
    from ..run import snapshots
    found = [r for r in snapshots.runs_in(runs) if r["kind"] == kind]
    if not found:
        raise ValueError(f"Gate needs a run of kind '{kind}'. Make one with: python -m tinyearth.run evolve")
    return runs / (next((r for r in found if r["status"] == "passed"), found[0])["id"])


def _animals(folder, species):
    from ..run.founders import choose
    return next(g for g in choose(folder).animals if g.species == species)


def _paired(on, off, note=""):
    """Result, control, the interval of their paired difference, and whether it lies above 0."""
    difference = bootstrap(on - off)
    return _mean(on), _mean(off), difference, difference is not None and difference[0] > 0, note


def run_gate(runs, number):
    """Run one gate and return (result, control, interval, seeds, passed, note)."""
    import jax
    from ..config import GRAZER, HUMAN, PREDATOR, Config
    from ..run.founders import choose, random_couple
    from . import controls

    key = jax.random.key(FIRST_SEED + number)
    if number == 0:
        return _gate_0(runs)
    if number in (1, 3):
        folder = _source(runs, "ancestors")
        grazers = _animals(folder, GRAZER)
        cfg = Config(size=128)
        years = 50 if number == 1 else 20

        def evolved(seed):
            return (controls.sample(grazers, 32, seed),)

        if number == 1:
            def random(seed):
                return (controls.random_brains(cfg, controls.sample(grazers, 32, seed), jax.random.fold_in(key, seed)),)
            both = trials(cfg, 1, evolved, years,
                          lambda session, w: (years_lived(GRAZER)(session, w), alive(GRAZER)(session, w)))
            on, left = both[:, 0], both[:, 1]
            off = trials(cfg, 1, random, years, years_lived(GRAZER))
            interval = bootstrap(on - off)
            passed = bool(interval and interval[0] >= _mean(off) and _mean(left) >= 0.8)
            return _mean(on), _mean(off), interval, SEEDS, passed, f"Worlds with grazers after 50 years: {_mean(left):.0%}."
        sweep = {shift: (trials(cfg.replace(food_shift=shift), 3, evolved, years, years_lived(GRAZER)),
                         trials(controls.learning_off(cfg.replace(food_shift=shift)), 3, evolved, years,
                                years_lived(GRAZER))) for shift in (1.0, 0.0, 0.5, 2.0)}
        others = "; ".join(f"food_shift {s}: on {_mean(a):.2f}, off {_mean(b):.2f}" for s, (a, b) in sweep.items())
        result, control, interval, passed, note = _paired(*sweep[1.0], others)
        return result, control, interval, SEEDS, passed, note
    if number == 2:
        folder = _source(runs, "ancestors")
        grazers, predators = _animals(folder, GRAZER), _animals(folder, PREDATOR)
        cfg = Config(size=256)

        def both(seed):
            return controls.sample(grazers, 64, seed), controls.sample(predators, 12, seed)

        def blind(seed):
            g, p = both(seed)
            return g, controls.random_brains(cfg, p, jax.random.fold_in(key, seed))

        on = trials(cfg, 2, both, 50, alive(GRAZER, PREDATOR))
        off = trials(cfg, 2, blind, 50, alive(GRAZER, PREDATOR))
        return _mean(on), _mean(off), bootstrap(on - off), SEEDS, _mean(on) >= 0.7, ""
    folder = _source(runs, "ancestors")
    source = choose(folder)
    cfg = Config(size=256)

    def couple_worlds(seed):
        return (source.couple,) + source.animals

    if number == 4:
        def blank(seed):
            return (random_couple(cfg, jax.random.fold_in(key, seed)),) + source.animals
        on = trials(cfg, 4, couple_worlds, 60, generation_reached(2))
        off = trials(cfg, 4, blank, 60, generation_reached(2))
        return _mean(on), _mean(off), bootstrap(on - off), SEEDS, _mean(on) >= 0.25 and _mean(on) > _mean(off), ""
    if number == 5:
        on = trials(cfg, 5, couple_worlds, 60, uses_per_human_year)
        off = trials(controls.shuffled_properties(cfg), 5, couple_worlds, 60, uses_per_human_year)
        longer = trials(cfg, 5, couple_worlds, 60, users_live_longer)
        result, control, interval, passed, note = _paired(
            on, off, f"Users minus non-users, years lived: {_mean(longer)}. Users may simply have had more "
                        "time to use things; this measure does not separate the two.")
        return result, control, interval, SEEDS, bool(passed and (_mean(longer) or 0) > 0), note
    on = trials(cfg, 6, couple_worlds, 80, kinds_spread)
    off = trials(controls.copying_off(cfg), 6, couple_worlds, 80, kinds_spread)
    result, control, interval, passed, note = _paired(on, off)
    return result, control, interval, SEEDS, passed, note


def _gate_0(runs):
    import jax

    from ..config import Config
    from ..run.session import keys_of, maker
    from ..step import block

    def steady(session, w):
        books = session.books
        drift = max(books.energy_drift[w], books.water_drift[w])
        history = session.records.history(w)
        steps, air = np.array(history["step"]), np.array(history["air"])
        year = steps / session.cfg.steps_per_year
        early, late = air[(year >= 10) & (year < 20)], air[year >= 90]
        return float(drift <= 0.001 and len(early) and len(late) and abs(late.mean() - early.mean()) <= 3)

    cfg = Config(size=128)
    on = trials(cfg, 0, lambda seed: (), 100, steady)
    off = trials(cfg.replace(shock_rate_per_year=0.0), 0, lambda seed: (), 100, steady)

    worlds = maker(cfg)(keys_of(FIRST_SEED, 1)[0])
    keys = keys_of(FIRST_SEED, 1)[1]
    worlds, _ = block(cfg, worlds, keys, BLOCK)           # compiles
    jax.block_until_ready(worlds)
    started = time.perf_counter()
    for _ in range(10):
        worlds, _ = block(cfg, worlds, keys, BLOCK)
    jax.block_until_ready(worlds)
    speed = 10 * BLOCK / (time.perf_counter() - started)
    passed = _mean(on) >= 19 / 20 and speed >= 1000
    return _mean(on), _mean(off), bootstrap(on - off), SEEDS, passed, f"{speed:.0f} steps per second for one empty world."
