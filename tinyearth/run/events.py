"""What happened in a run, in one SQLite file: events in plain English, family tree, population, things.

One writer (whoever advances the run) and any number of readers in other threads or processes.
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from ..config import SPECIES
from ..lab import discoveries
from ..layout import CAUSES, INJURY
from .snapshots import config_of

SAMPLE_EVERY = 60           # steps between two population samples
MOST_POINTS = 2000          # of a history
CURVE_POINTS = 60
MOST_RELATIVES = 5000       # the family page cannot draw more
SHOCKS = ("calm weather", "storm", "drought", "cold snap")
DEATHS = ("", "starved", "died of thirst", "froze to death", "died of heat", "died of its injuries",
          "died of illness", "died of old age", "was removed")

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
CREATE TABLE IF NOT EXISTS events (
    n INTEGER PRIMARY KEY AUTOINCREMENT, step INTEGER NOT NULL, world INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('birth', 'death', 'attack', 'made', 'first', 'weather', 'fire')),
    id INTEGER NOT NULL, other INTEGER NOT NULL, row INTEGER NOT NULL, col INTEGER NOT NULL,
    text TEXT NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_of_world ON events (world, n);
CREATE INDEX IF NOT EXISTS events_of_kind ON events (world, kind, n);
CREATE TABLE IF NOT EXISTS creatures (
    world INTEGER NOT NULL, id INTEGER NOT NULL, species INTEGER NOT NULL,
    mother INTEGER NOT NULL, father INTEGER NOT NULL, generation INTEGER NOT NULL,
    female INTEGER NOT NULL, born INTEGER NOT NULL, died INTEGER, cause TEXT,
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL, PRIMARY KEY (world, id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS creatures_by_birth ON creatures (world, species, born);
CREATE INDEX IF NOT EXISTS creatures_by_generation ON creatures (world, generation);
CREATE INDEX IF NOT EXISTS creatures_by_mother ON creatures (world, mother);
CREATE INDEX IF NOT EXISTS creatures_by_father ON creatures (world, father);
CREATE TABLE IF NOT EXISTS population (
    world INTEGER NOT NULL, step INTEGER NOT NULL, grazer INTEGER NOT NULL, predator INTEGER NOT NULL,
    human INTEGER NOT NULL, air REAL NOT NULL, rain REAL NOT NULL, fires INTEGER NOT NULL,
    PRIMARY KEY (world, step)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS things (
    world INTEGER NOT NULL, id INTEGER NOT NULL, step INTEGER NOT NULL, maker INTEGER NOT NULL,
    maker_species INTEGER NOT NULL, joined INTEGER NOT NULL, depth INTEGER NOT NULL,
    props TEXT NOT NULL, origin TEXT NOT NULL, PRIMARY KEY (world, id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS uses (
    world INTEGER NOT NULL, thing INTEGER NOT NULL, user INTEGER NOT NULL, step INTEGER NOT NULL,
    count INTEGER NOT NULL, gain REAL NOT NULL, PRIMARY KEY (world, thing, user, step)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS firsts (
    world INTEGER NOT NULL, name TEXT NOT NULL, step INTEGER NOT NULL, PRIMARY KEY (world, name)) WITHOUT ROWID;
"""


class Detail(NamedTuple):
    """What the step log does not hold, copied from the worlds around a block. NumPy, worlds first."""
    ids_before: Any         # (W, N) creature ids when the block began
    ids: Any                # (W, N) and when it ended
    pos: Any                # (W, N, 2)
    female: Any             # (W, N)
    object_ids: Any         # (W, M)
    object_pos: Any         # (W, M, 2)
    object_depth: Any       # (W, M)
    object_origin: Any      # (W, M, 6)
    brains: Callable        # (world indices, slots) -> (k, 3) place of their born weights, 0..1


class Events:
    def __init__(self, folder):
        self.file = Path(folder) / "events.sqlite"
        cfg, raw = config_of(folder)
        self.worlds_count = raw["worlds"]
        self.steps_per_year = cfg.steps_per_year
        self.species = np.repeat(np.arange(len(cfg.species)), [s.slots for s in cfg.species])
        self.db = None

    # ---- writing, from one thread only ----

    def open(self, step, next_ids):
        """Become the writer and forget everything from `step` on: that part will be lived again.
        next_ids holds the next free creature id of every world."""
        self.db = sqlite3.connect(self.file, check_same_thread=False, timeout=10)
        self.db.executescript(SCHEMA)
        with self.db:
            for table in ("events", "population", "things", "uses", "firsts"):
                self.db.execute(f"DELETE FROM {table} WHERE step >= ?", (step,))
            self.db.executemany("DELETE FROM creatures WHERE world = ? AND id >= ?",
                                [(w, int(next_id)) for w, next_id in enumerate(next_ids)])
            self.db.execute("UPDATE creatures SET died = NULL, cause = NULL WHERE died >= ?", (step,))
        self.firsts = set(self.db.execute("SELECT world, name FROM firsts"))
        self.makers = {(w, i): maker for w, i, maker in self.db.execute("SELECT world, id, maker FROM things")}
        self.shock, self.burning = np.zeros(self.worlds_count, int), np.zeros(self.worlds_count, bool)
        for w in range(self.worlds_count):
            last = self.db.execute("SELECT data FROM events WHERE world = ? AND kind = 'weather' "
                                   "ORDER BY n DESC LIMIT 1", (w,)).fetchone()
            self.shock[w] = json.loads(last[0])["code"] if last else 0
            last = self.db.execute("SELECT fires FROM population WHERE world = ? "
                                   "ORDER BY step DESC LIMIT 1", (w,)).fetchone()
            self.burning[w] = bool(last and last[0])

    def close(self):
        if self.db:
            self.db.close()
            self.db = None

    def add_settlers(self, people):
        """Creatures that were not born here: rows of (world, id, species, mother, father, generation,
        female, born, x, y, z). Those already known are left alone."""
        with self.db:
            self._add_people(people)

    def note(self, step, world, kind, text, **data):
        """One event that does not come from the step log, such as help from outside."""
        with self.db:
            self._insert([(step, world, kind, -1, -1, -1, -1, text, data)])

    def add_block(self, step, log, detail=None):
        """Store a block of logs, a StepLog of NumPy arrays (steps, worlds, ...) whose first step is `step`.

        Returns the new events as the dictionaries that readers get."""
        self.new = []
        who = self._who(log, detail)
        with self.db:
            self._births(step, log, detail)
            self._attacks(step, log, who, detail)
            self._deaths(step, log, who)
            self._makings(step, log, who, detail)
            self._uses(step, log, who)
            self._weather(step, log)
            self._samples(step, log)
            return self._insert(sorted(self.new, key=lambda event: event[0]))

    def _insert(self, rows):
        out = []
        for step, world, kind, id_, other, row, col, text, data in rows:
            values = (step, world, kind, id_, other, row, col, text, json.dumps(data))
            n = self.db.execute("INSERT INTO events (step, world, kind, id, other, row, col, text, data) "
                                "VALUES (?,?,?,?,?,?,?,?,?)", values).lastrowid
            out.append(dict(n=n, step=step, world=world, kind=kind, id=id_, other=other, row=row, col=col,
                            text=text, data=data))
        return out

    def _event(self, step, world, kind, id_, other, place, text, **data):
        self.new.append((int(step), int(world), kind, int(id_), int(other), int(place[0]), int(place[1]), text, data))

    def _first(self, name, step, world, id_, other, place, text, **data):
        world = int(world)
        if (world, name) not in self.firsts:
            self.firsts.add((world, name))
            self.db.execute("INSERT INTO firsts VALUES (?,?,?)", (world, name, int(step)))
            self._event(step, world, "first", id_, other, place, text, name=name, **data)

    def _who(self, log, detail):
        """(T, W, N) the creature id in every slot at every step. A newborn acts from the next step on."""
        start = detail.ids_before if detail else np.full(log.born.shape[1:], -1)
        who = np.broadcast_to(start, log.born.shape).copy()
        for t, w, s in np.argwhere(log.born):
            who[t + 1:, w, s] = log.born_id[t, w, s]
        return who

    def _name(self, who_now, id_):
        """'Grazer 12', or 'creature 12' for someone who is not in any slot."""
        slots = np.flatnonzero(who_now == id_)
        return f"{SPECIES[self.species[slots[0]]] if len(slots) else 'creature'} {id_}"

    def _births(self, step, log, detail):
        people, found = [], np.argwhere(log.born)
        present = np.array([detail is not None and detail.ids[w, s] == log.born_id[t, w, s] for t, w, s in found], bool)
        places = np.full((len(found), 3), 0.5)
        if present.any():
            places[present] = detail.brains(found[present, 1], found[present, 2])
        for (t, w, s), here, brain in zip(found, present, places):
            kind, species = SPECIES[self.species[s]], int(self.species[s])
            id_, mother, father, generation = (int(values[t, w, s]) for values in (
                log.born_id, log.born_mother, log.born_father, log.born_generation))
            place = detail.pos[w, s] if here else (-1, -1)
            female = bool(here and detail.female[w, s])
            people.append((int(w), id_, species, mother, father, generation, female, int(step + t), *map(float, brain)))
            self._event(step + t, w, "birth", id_, mother, place,
                        f"{kind.capitalize()} {id_} was born to {mother} and {father}.",
                        species=species, generation=generation)
            self._first(f"birth {kind}", step + t, w, id_, mother, place, f"The first {kind} was born here.")
            if generation >= 2:
                self._first(f"third generation {kind}", step + t, w, id_, mother, place,
                            f"The third generation of {kind}s has begun.")
        self._add_people(people)

    def _add_people(self, people):
        self.db.executemany("INSERT OR IGNORE INTO creatures VALUES (?,?,?,?,?,?,?,?,NULL,NULL,?,?,?)", people)

    def _attacks(self, step, log, who, detail):
        t, w, s = np.nonzero(log.attacked >= 0)
        if not len(t):
            return
        rows = np.stack([w, s, who[t, w, s], log.attacked[t, w, s]], axis=1)
        fights, first, hits = np.unique(rows, axis=0, return_index=True, return_counts=True)
        for (world, slot, victim, attacker), i, count in zip(fights, first, hits):
            place = detail.pos[world, slot] if detail else (-1, -1)
            now = who[t[i], world]
            times = "once" if count == 1 else f"{count} times"
            self._event(step + t[i], world, "attack", attacker, victim, place,
                        f"{self._name(now, attacker).capitalize()} hit {self._name(now, victim)} {times}.",
                        hits=int(count))

    def _deaths(self, step, log, who):
        for t, w, s in np.argwhere(log.died > 0):
            species, cause, id_ = int(self.species[s]), int(log.died[t, w, s]), int(log.died_id[t, w, s])
            kind, place = SPECIES[species], log.died_pos[t, w, s]
            killer = int(log.attacked[t, w, s]) if cause == INJURY else -1
            years = round(float(log.died_age[t, w, s]) / self.steps_per_year, 1)
            end = f"was killed by {self._name(who[t, w], killer)}" if killer >= 0 else DEATHS[cause]
            self._event(step + t, w, "death", id_, killer, place,
                        f"{kind.capitalize()} {id_} {end}, {years} years old.",
                        species=species, cause=CAUSES[cause], ageYears=years)
            self.db.execute("UPDATE creatures SET died = ?, cause = ? WHERE world = ? AND id = ?",
                            (int(step + t), CAUSES[cause], int(w), id_))
            if killer >= 0:
                self._first("kill", step + t, w, killer, id_, place,
                            f"The first kill: {self._name(who[t, w], killer)} killed {kind} {id_}.")
            if log.population[t, w, species] == 0:
                self._first(f"last {kind}", step + t, w, id_, -1, place, f"The last {kind} died.")

    def _makings(self, step, log, who, detail):
        for t, w, k in np.argwhere((log.made >= 0) & (log.made_by >= 0)):
            id_, maker, parents = int(log.made[t, w, k]), int(log.made_by[t, w, k]), log.made_parents[t, w, k]
            # Splitting makes two pieces from the same pair (the thing and the tool), joining makes one thing.
            same = (log.made[t, w] >= 0) & (log.made_parents[t, w] == parents).all(-1)
            joined = bool((parents >= 0).all() and same.sum() == 1)
            props = {name: round(float(v), 4) for name, v in zip(discoveries.PROPS, log.made_props[t, w, k])}
            place, depth, origin = (-1, -1), 1, [0.0] * 6
            at = np.flatnonzero(detail.object_ids[w] == id_) if detail else ()
            if len(at):
                place, depth = detail.object_pos[w, at[0]], int(detail.object_depth[w, at[0]])
                origin = [round(float(v), 3) for v in detail.object_origin[w, at[0]]]
            slots = np.flatnonzero(who[t, w] == maker)
            species = int(self.species[slots[0]]) if len(slots) else -1
            self.makers[int(w), id_] = maker
            self.db.execute("INSERT OR REPLACE INTO things VALUES (?,?,?,?,?,?,?,?,?)", (
                int(w), id_, int(step + t), maker, species, joined, depth, json.dumps(props), json.dumps(origin)))
            name, how = discoveries.label(props, joined), "by joining" if joined else "by splitting"
            text = f"{self._name(who[t, w], maker).capitalize()} made a {name} {how}."
            self._event(step + t, w, "made", maker, -1, place, text,
                        object=id_, label=name, parents=[int(p) for p in parents], depth=depth)
            self._first("made", step + t, w, maker, -1, place, f"The first thing made here: a {name}.", object=id_)
            if joined:
                self._first("joined", step + t, w, maker, -1, place,
                            f"Two things were joined for the first time: a {name}.", object=id_)

    def _uses(self, step, log, who):
        """Only of things somebody made. A block's uses of one thing by one creature become one row."""
        t, w, s = np.nonzero(log.used >= 0)
        if not len(t):
            return
        rows = np.stack([w, log.used[t, w, s], who[t, w, s]], axis=1)
        pairs, which = np.unique(rows, axis=0, return_inverse=True)
        which = which.reshape(-1)
        count = np.bincount(which)
        gain = np.bincount(which, weights=log.used_gain[t, w, s])
        last = np.zeros(len(pairs), int)
        np.maximum.at(last, which, t)
        for (world, thing, user), n, g, end in zip(pairs.tolist(), count, gain, last):
            maker = self.makers.get((world, thing))
            if maker is None:
                continue
            self.db.execute("INSERT OR REPLACE INTO uses VALUES (?,?,?,?,?,?)",
                            (world, thing, user, int(step + end), int(n), float(g)))
            if user != maker:
                name = self._name(who[end, world], user).capitalize()
                self._first("used by another", step + end, world, user, maker, (-1, -1),
                            f"{name} used a thing that {maker} had made. Until now only makers did.", object=thing)

    def _weather(self, step, log):
        codes = np.rint(log.weather[..., 3]).astype(int)                    # (T, W)
        before = np.concatenate([self.shock[None], codes[:-1]])
        for t, w in np.argwhere(codes != before):
            code = int(codes[t, w])
            text = f"A {SHOCKS[code]} has begun." if code else f"The {SHOCKS[before[t, w]]} is over."
            self._event(step + t, w, "weather", -1, -1, (-1, -1), text,
                        code=code, air=round(float(log.weather[t, w, 0]), 1))
        burning = log.fires > 0
        before = np.concatenate([self.burning[None], burning[:-1]])
        for t, w in np.argwhere(burning & ~before):
            cells = int(log.fires[t, w])
            self._event(step + t, w, "fire", -1, -1, (-1, -1), "A fire has started.", cells=cells)
            self._first("fire", step + t, w, -1, -1, (-1, -1), "The first fire.")
        self.shock, self.burning = codes[-1], burning[-1]

    def _samples(self, step, log):
        steps = np.arange(step, step + len(log.fires))
        rows = [(w, int(steps[t]), *log.population[t, w].tolist(), float(log.weather[t, w, 0]),
                 float(log.weather[t, w, 1]), int(log.fires[t, w]))
                for t in np.flatnonzero(steps % SAMPLE_EVERY == 0) for w in range(self.worlds_count)]
        self.db.executemany("INSERT OR REPLACE INTO population VALUES (?,?,?,?,?,?,?,?)", rows)

    # ---- reading, from any thread ----

    def _read(self, sql, *values):
        if not self.file.exists():
            return []
        with closing(sqlite3.connect(f"{self.file.resolve().as_uri()}?mode=ro", uri=True, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, values).fetchall()

    def _thinned(self, world, points):
        """Population samples, evenly thinned out to at most `points`."""
        count = self._read("SELECT COUNT(*) FROM population WHERE world = ?", world)
        stride = max(1, -(-count[0][0] // points)) if count else 1
        return self._read("SELECT * FROM population WHERE world = ? AND (step / ?) % ? = 0 ORDER BY step LIMIT ?",
                          world, SAMPLE_EVERY, stride, points)

    def history(self, world):
        rows = self._thinned(world, MOST_POINTS)
        return {name: [row[name] for row in rows]
                for name in ("step", "grazer", "predator", "human", "air", "rain", "fires")}

    def read(self, world, after=0, limit=200, kinds=(), newest=False):
        """Events after number `after`, oldest first. With `newest`, the last `limit` of them, newest first."""
        some = f"AND kind IN ({','.join('?' * len(kinds))})" if kinds else ""
        order = "DESC" if newest else "ASC"
        rows = self._read(f"SELECT * FROM events WHERE world = ? AND n > ? {some} ORDER BY n {order} LIMIT ?",
                          world, after, *kinds, limit)
        return [dict(row) | {"data": json.loads(row["data"])} for row in rows]

    def latest(self, world, count):
        """The newest `count` events, oldest first."""
        return list(reversed(self.read(world, limit=count, newest=True)))

    def newest(self, world):
        """The number of the latest event."""
        rows = self._read("SELECT MAX(n) FROM events WHERE world = ?", world)
        return (rows[0][0] or 0) if rows else 0

    def family(self, world, species):
        """The latest born of a species, in order of birth."""
        rows = self._read("SELECT * FROM creatures WHERE world = ? AND species = ? ORDER BY born DESC LIMIT ?",
                          world, species, MOST_RELATIVES)
        return [{"id": r["id"], "mother": r["mother"], "father": r["father"], "generation": r["generation"],
                 "female": bool(r["female"]), "bornStep": r["born"], "diedStep": r["died"], "cause": r["cause"],
                 "brain": [round(r[axis], 3) for axis in "xyz"]} for r in reversed(rows)]

    def parents(self, world, species):
        """{id: (mother, father)} of everyone of a species who ever lived here."""
        return {r["id"]: (r["mother"], r["father"]) for r in self._read(
            "SELECT id, mother, father FROM creatures WHERE world = ? AND species = ?", world, species)}

    def children(self, world, id_, until=None):
        """Ids of the children, those born by step `until`."""
        rows = self._read("SELECT id FROM creatures WHERE world = ? AND (mother = ? OR father = ?) AND born <= ? "
                          "ORDER BY born", world, id_, id_, 2 ** 62 if until is None else until)
        return [row["id"] for row in rows]

    def close_family(self, world, id_):
        """Ids of parents, children, and full or half siblings."""
        own = self._read("SELECT mother, father FROM creatures WHERE world = ? AND id = ?", world, id_)
        parents = {p for row in own for p in (row["mother"], row["father"]) if p >= 0}
        siblings = {child for p in parents for child in self.children(world, p)}
        return (parents | siblings | set(self.children(world, id_))) - {id_}

    def died(self, world, ids):
        """{id: step of death} for those of `ids` who are dead."""
        rows = [self._read("SELECT id, died FROM creatures WHERE world = ? AND id = ?", world, i) for i in ids]
        return {row["id"]: row["died"] for found in rows for row in found if row["died"] is not None}

    def objects(self, world):
        """Everything creatures made, oldest first, each with its uses."""
        things = {row["id"]: {
            "id": row["id"], "step": row["step"], "maker": row["maker"], "makerSpecies": row["maker_species"],
            "joined": bool(row["joined"]), "depth": row["depth"], "props": json.loads(row["props"]),
            "origin": json.loads(row["origin"]), "uses": [],
        } for row in self._read("SELECT * FROM things WHERE world = ? ORDER BY step, id", world)}
        for row in self._read("SELECT * FROM uses WHERE world = ?", world):
            if row["thing"] in things:
                things[row["thing"]]["uses"].append(
                    {"user": row["user"], "step": row["step"], "count": row["count"], "gain": row["gain"]})
        return list(things.values())

    def worlds(self):
        """One summary per world. In worlds that ever had humans, `curve` and `extinctStep` are about the
        humans, in all others about all creatures together."""
        out = []
        for w in range(self.worlds_count):
            last = self._read("SELECT * FROM population WHERE world = ? ORDER BY step DESC LIMIT 1", w)
            top = self._read("SELECT MAX(generation) FROM creatures WHERE world = ?", w)
            kinds = self._read("SELECT MAX(species) FROM creatures WHERE world = ?", w)
            counted = "human" if kinds and kinds[0][0] == SPECIES.index("human") else "grazer + predator + human"
            lived = self._read(f"SELECT MAX(step) FROM population WHERE world = ? AND {counted} > 0", w)
            lived, end = lived[0][0] if lived else None, last[0]["step"] if last else 0
            names = [name.strip() for name in counted.split("+")]
            out.append({
                "world": w, "alive": [last[0][name] for name in SPECIES] if last else [0, 0, 0],
                "generation": (top[0][0] or 0) if top else 0, "lastStep": end,
                "extinctStep": lived + SAMPLE_EVERY if lived is not None and lived < end else None,
                "curve": [sum(row[name] for name in names) for row in self._thinned(w, CURVE_POINTS)]})
        return out
