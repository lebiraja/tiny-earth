"""A run being lived. The one code path that moves worlds forward: the server, the command line and
the lab all use it, so a run continues the same way whoever continues it."""
import functools
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import step as engine
from ..serve import frames
from ..state import Books
from ..world import climate, ledger
from . import snapshots
from .events import Detail, Events

AUTOSAVE = 300.0            # seconds
CLOSE_BOOKS_EVERY = 2.0     # seconds. The full count reads every map, so not after every step
MOST_DRIFT = 0.001          # share of energy or water the books may fail to explain
CHUNK = 64                  # brains placed per call, so the call compiles once
BOOKS = ("sun", "heat", "added", "water_added")


def now_text():
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def keys_of(seed, count):
    """(making keys, living keys), one each per world. Worlds of one run differ in land and weather."""
    making, living = jax.random.split(jax.random.key(seed))
    each = jax.vmap(jax.random.fold_in, (None, 0))
    numbers = jnp.arange(count)
    return each(making, numbers), each(living, numbers)


@functools.lru_cache(maxsize=None)
def maker(cfg):
    """New worlds, one per key."""
    return jax.jit(jax.vmap(functools.partial(engine.new_world, cfg)))


def create(runs, kind, cfg, count, seed, note="", species=(), name=None, worlds=None, **extra):
    """A new run folder. Without `worlds` the first Session makes them from the seed."""
    folder = Path(runs) / (name or f"{kind}-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    folder.mkdir(parents=True)
    snapshots.write_json(folder / "config.json", {
        "config": json.loads(cfg.to_json()), "kind": kind, "worlds": count, "created": now_text(),
        "seed": seed, "note": note, "species": list(species)} | extra)
    if worlds is not None:
        snapshots.save(cfg, snapshots.path_of(folder, int(worlds.step[0])), worlds)
    return folder


@jax.jit
def _take(tree, w):
    return jax.tree.map(lambda values: values[w], tree)


@functools.partial(jax.jit, static_argnums=0)
def _outside(cfg, worlds, w):
    weather, land, t = _take((worlds.climate, worlds.land, worlds.step), w)
    sky = climate.sky(cfg, weather, t)
    maps = dict(water=sky.water, grass=land.grass, bush=land.bush, fruit=land.fruit, tree=land.tree,
                litter=land.litter, snow=sky.snow, fire=land.fire, ash=land.ash, cloud=sky.cloud, rain=sky.rain,
                soil=land.soil_water, air=sky.air)
    return dict(maps=maps, height=sky.height, sun_height=sky.sun_height, sun_direction=sky.sun_direction,
                wind=sky.wind, shock=weather.shock)


@functools.partial(jax.jit, static_argnums=0)
def _brain_of(species, pools, w, i):
    """Genome and mind of one creature."""
    pool = pools[species]
    return jax.tree.map(lambda values: values[w, i], (pool.genome, pool.mind))


@functools.partial(jax.jit, static_argnums=0)
def _traced(species, trace, slot, row):
    return trace.inputs[:, slot], trace.hidden[species][:, row], trace.outputs[:, slot]


@jax.jit
def _brain_places(genome, worlds, rows):
    """Where born weights lie on three fixed random axes, 0..1. Close relatives land close together."""
    weights = jnp.concatenate([m[worlds, rows].reshape(rows.shape[0], -1)
                               for m in (genome.senses, genome.recurrent, genome.actions)], axis=1)
    axes = jax.random.normal(jax.random.key(7), (weights.shape[1], 3))
    size = jnp.sqrt((weights ** 2).sum(1, keepdims=True)) + 1e-9
    return jax.nn.sigmoid(1.7 * (weights / size) @ axes)        # about evenly spread over 0..1


class Session:
    def __init__(self, folder, moment=None, autosave=AUTOSAVE):
        """The newest point of a run. With `moment` (a step), a copy of the nearest saved moment that
        is never written anywhere."""
        self.folder = Path(folder)
        self.id = self.folder.name
        self.cfg, self.config = snapshots.config_of(folder)
        self.kind, self.count = self.config["kind"], self.config["worlds"]
        self.copy, self.autosave = moment is not None, autosave
        making, self.keys = keys_of(self.config["seed"], self.count)
        saved = snapshots.moments(folder)
        if self.copy:
            self.worlds = snapshots.load(self.cfg, min(saved, key=lambda m: abs(m[0] - moment))[1])
        elif saved:
            self.worlds = snapshots.load(self.cfg, saved[-1][1])
        else:
            self.worlds = maker(self.cfg)(making)
        self.step = int(self.worlds.step[0])
        self.species = frames.species_of_slots(self.cfg)
        self.records = Events(folder)
        self.events = None if self.copy else self.records
        self.status = snapshots.read_json(self.folder / "status.json", {"state": "new", "valid": True})
        self.hurt = np.zeros((self.count, self.cfg.total_slots), bool)
        self.trace = None
        self.pending = np.zeros((len(BOOKS), self.count))
        self.registered = np.zeros(self.count, np.int64)
        self.saved_at = self.closed_at = time.monotonic()
        self.books = None
        if not self.copy:
            totals = snapshots.read_json(self.folder / "books.json", {})
            self.books = ledger.HostBooks(**totals) if totals.get("step") == self.step else ledger.HostBooks()
            if self.books.energy_start is None:
                self.close_books()             # the opening balance
            self.events.open(self.step, np.asarray(self.worlds.next_creature))
            self.register()
            if not saved:
                self.save()

    # ---- living ----

    def advance(self, n, watch=None):
        """Live n steps. With `watch`, the number of a world, `self.trace` keeps what its creatures sensed
        and thought in every step. Returns (StepLog of NumPy arrays, new events)."""
        ids_before = np.asarray(self.worlds.creatures.id) if self.events else None
        if watch is None:
            self.worlds, log = engine.block(self.cfg, self.worlds, self.keys, n)
        else:
            self.worlds, log, self.trace = engine.watched_block(self.cfg, self.worlds, self.keys, n, watch)
        log = jax.device_get(log)
        self.hurt = (log.attacked >= 0).any(0)
        self.pending += np.stack([np.asarray(getattr(self.worlds.books, name), np.float64) for name in BOOKS])
        new = self.events.add_block(self.step, log, self._detail(ids_before)) if self.events else []
        self.step += n
        now = time.monotonic()
        if self.books and now - self.closed_at > CLOSE_BOOKS_EVERY:
            self.close_books()
        if not self.copy and self.autosave and now - self.saved_at > self.autosave:
            self.save()
        return log, new

    def change(self, worlds):
        """Replace the worlds between blocks, for help from outside. Its energy goes in `books.added`."""
        for i, name in enumerate(BOOKS):
            self.pending[i] += np.asarray(getattr(worlds.books, name), np.float64) \
                - np.asarray(getattr(self.worlds.books, name), np.float64)
        self.worlds = worlds.replace(books=Books(*(jnp.zeros(self.count) for _ in BOOKS)))
        if self.events:
            self.register()

    def close_books(self):
        if self.books is None:
            return
        self.books.close(self.worlds, self.worlds.replace(books=Books(*self.pending)))
        self.pending[:] = 0
        self.closed_at = time.monotonic()
        if self.books.drift > MOST_DRIFT and self.status.get("valid", True):
            self.status |= {"valid": False, "invalid": f"The books drifted by {self.books.drift:.4%} at step {self.step}"}
            print(f"Run {self.id} is no longer valid: {self.status['invalid']}", flush=True)

    # ---- records ----

    def register(self):
        """Enter creatures that came from outside, such as founders and helpers, in the family records."""
        c = jax.device_get(self.worlds.creatures)
        new = c.alive & (c.mother < 0) & (c.id >= self.registered[:, None])
        w, s = np.nonzero(new)
        places = self.brains(w, s)
        self.events.add_settlers([
            (int(w[i]), int(c.id[w[i], s[i]]), int(self.species[s[i]]), -1, -1, int(c.generation[w[i], s[i]]),
             bool(c.female[w[i], s[i]]), self.step - int(c.age[w[i], s[i]]), *map(float, places[i]))
            for i in range(len(w))])
        self.registered = np.asarray(self.worlds.next_creature).astype(np.int64)

    def brains(self, worlds, slots):
        """(k, 3) place of the born weights of the creatures in these worlds and slots."""
        places = np.full((len(slots), 3), 0.5)
        for species, pool in enumerate(self.worlds.pools):
            part = self.cfg.slots_of(species)
            mine = np.flatnonzero((slots >= part.start) & (slots < part.stop))
            for start in range(0, len(mine), CHUNK):
                some = mine[start:start + CHUNK]
                padded = np.resize(some, CHUNK)
                found = _brain_places(pool.genome, jnp.asarray(worlds[padded]), jnp.asarray(slots[padded] - part.start))
                places[some] = np.asarray(found)[:len(some)]
        return places

    def _detail(self, ids_before):
        c, o = self.worlds.creatures, self.worlds.objects
        ids, pos, female, object_ids, object_pos, depth, origin = jax.device_get(
            (c.id, c.pos, c.female, o.id, o.pos, o.depth, o.origin))
        return Detail(ids_before, ids, pos, female, object_ids, object_pos, depth, origin, self.brains)

    def save(self, **status):
        """Write everything needed to go on from here."""
        if self.copy:
            return
        self.close_books()
        snapshots.write_json(self.folder / "books.json", {"step": self.step} | self.books.to_dict())
        snapshots.save(self.cfg, snapshots.path_of(self.folder, self.step), self.worlds)
        snapshots.prune(self.folder)
        self.write_status(**status)
        self.saved_at = time.monotonic()

    def write_status(self, **changes):
        alive = np.asarray(self.worlds.creatures.alive)
        population = np.stack([alive[:, self.cfg.slots_of(s)].sum(1) for s in range(len(self.cfg.species))], 1)
        self.status |= changes | {"step": self.step, "population": population.tolist(), "updated": now_text(),
                                  "drift": self.books.drift if self.books else 0.0}
        snapshots.write_json(self.folder / "status.json", self.status)

    def close(self):
        if self.events:
            self.events.close()

    # ---- looking, one world at a time ----

    def bodies(self, w):
        """(Creatures, Objects) of world w, as NumPy arrays."""
        return jax.device_get(_take((self.worlds.creatures, self.worlds.objects), w))

    def outside(self, w):
        """Maps, sun and wind of world w, as NumPy arrays."""
        return jax.device_get(_outside(self.cfg, self.worlds, w))

    def brain(self, w, slot):
        """(Genome, Mind) of one creature, as NumPy arrays."""
        species = int(self.species[slot])
        return jax.device_get(_brain_of(species, self.worlds.pools, w, slot - self.cfg.slots_of(species).start))

    def traced(self, slot):
        """(senses, hidden, outputs) of one creature in every step of the last watched block."""
        species = int(self.species[slot])
        return jax.device_get(_traced(species, self.trace, slot, slot - self.cfg.slots_of(species).start))

    def view(self, w):
        """The frames and facts of world w. Used for the live file and by the server."""
        c, o = self.bodies(w)
        out = self.outside(w)
        population = [int(c.alive[self.cfg.slots_of(s)].sum()) for s in range(len(self.cfg.species))]
        return dict(
            land=frames.land(self.step, out["height"]),
            fields=frames.fields(self.cfg, self.step, out["maps"], out["sun_height"], out["sun_direction"],
                                 out["wind"]),
            creatures=frames.creatures(self.cfg, self.step, c, o, self.hurt[w]),
            objects=frames.ground_objects(self.cfg, self.step, o),
            facts=frames.conditions(self.cfg, self.step, out["maps"], int(out["shock"])) | {"population": population},
            bodies=(c, o), height=out["height"])

    def write_live(self):
        """The newest sample of every world, for a server that cannot step this run itself."""
        arrays = {"step": np.array(self.step), "worlds": np.array(self.count), "size": np.array(self.cfg.size)}
        for w in range(self.count):
            view = self.view(w)
            for name in ("land", "fields", "creatures", "objects"):
                arrays[f"{name}{w}"] = np.frombuffer(view[name], np.uint8)
            arrays[f"facts{w}"] = np.array(json.dumps(view["facts"]))
        snapshots.write_arrays(self.folder / "live.npz", arrays)
