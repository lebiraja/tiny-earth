"""Runs on disk: snapshots, events, founders, resuming, the natural supply of things, gate reports."""
import dataclasses
import json
from functools import partial
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from tinyearth import step as engine
from tinyearth.config import Config
from tinyearth.lab import discoveries, report
from tinyearth.layout import INJURY
from tinyearth.run import founders, snapshots
from tinyearth.run.events import Detail, Events
from tinyearth.run.session import Session, create, keys_of, maker
from tinyearth.serve import frames
from tinyearth.state import StepLog
from tinyearth.things import objects
from tinyearth.world import ledger


def small(**changes):
    base = Config(size=64, max_objects=64, max_new_objects=8, start_count=(4, 2, 2))
    return base.replace(species=tuple(dataclasses.replace(s, slots=8) for s in base.species), **changes)


CFG = small()


def same_worlds(cfg, a, b):
    """Equal in everything that is ever read: brains only in living slots, wombs only while pregnant."""
    alive = np.asarray(a.creatures.alive)
    pregnant = alive & (np.asarray(a.creatures.pregnant) > 0)
    np.testing.assert_array_equal(alive, np.asarray(b.creatures.alive))
    for (keys, x), (_, y) in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree_util.tree_flatten_with_path(b)[0]):
        x, y = np.asarray(x), np.asarray(y)
        rows = snapshots._living_rows(cfg, keys, alive, pregnant)
        if rows is not None:
            x, y = x[rows], y[rows]
        np.testing.assert_array_equal(x, y, err_msg=jax.tree_util.keystr(keys))


def test_copied_tables_match_the_engine():
    from tinyearth.life import body
    from tinyearth.things import slots
    assert discoveries.PROPS == slots.PROPS
    assert frames.INFANT_SHARE == body.INFANT_SHARE


def test_snapshot_comes_back_the_same(tmp_path):
    making, living = keys_of(3, 2)
    worlds, _ = engine.block(CFG, maker(CFG)(making), living, 3)
    path = snapshots.path_of(tmp_path, 3)
    snapshots.save(CFG, path, worlds)
    same_worlds(CFG, worlds, snapshots.load(CFG, path))
    with pytest.raises(ValueError):
        snapshots.load(CFG.replace(learning=False), path)


def test_prune_keeps_the_first_and_the_newest(tmp_path):
    (tmp_path / "snapshots").mkdir()
    for step in range(10):
        snapshots.path_of(tmp_path, step).write_bytes(b"")
    snapshots.prune(tmp_path, keep=3)
    assert [step for step, _ in snapshots.moments(tmp_path)] == [0, 7, 8, 9]


def test_a_resumed_run_goes_on_exactly_like_an_uninterrupted_one(tmp_path):
    straight = Session(create(tmp_path, "demo", CFG, 2, seed=5, name="straight"), autosave=0)
    straight.advance(3)
    straight.advance(3)

    first = Session(create(tmp_path, "demo", CFG, 2, seed=5, name="stopped"), autosave=0)
    first.advance(3)
    first.save()
    first.close()
    again = Session(tmp_path / "stopped", autosave=0)
    assert again.step == 3
    again.advance(3)
    same_worlds(CFG, straight.worlds, again.worlds)


def fabricated_log(cfg):
    """Three steps of one world: a birth, a kill, a joined thing and its use by another creature, a storm."""
    t, n, k = 3, cfg.total_slots, cfg.max_new_objects

    def full(shape, value, dtype=np.int32):
        return np.full((t, 1) + shape, value, dtype)

    log = StepLog(
        died=full((n,), 0), died_id=full((n,), -1), died_age=full((n,), 0), died_pos=full((n, 2), 0),
        born=full((n,), False, bool), born_id=full((n,), -1), born_mother=full((n,), -1),
        born_father=full((n,), -1), born_generation=full((n,), 0), attacked=full((n,), -1),
        used=full((n,), -1), used_gain=full((n,), 0.0, np.float32), made=full((k,), -1), made_by=full((k,), -1),
        made_parents=full((k, 2), -1), made_props=full((k, 10), 0.0, np.float32),
        population=full((3,), 0), fires=full((), 0), weather=full((4,), 0.0, np.float32))
    grazer, predator, human = (cfg.slots_of(s).start for s in range(3))
    log.born[0, 0, grazer], log.born_id[0, 0, grazer] = True, 50
    log.born_mother[0, 0, grazer], log.born_father[0, 0, grazer], log.born_generation[0, 0, grazer] = 1, 2, 2
    log.attacked[1, 0, predator] = 3
    log.died[1, 0, predator], log.died_id[1, 0, predator], log.died_age[1, 0, predator] = INJURY, 9, 3000
    log.made[1, 0, 0], log.made_by[1, 0, 0], log.made_parents[1, 0, 0] = 40, 3, (10, 11)
    log.made_props[1, 0, 0] = [1.0, 1.2, 0.5, 0.2, 0.6, 0.3, 0.5, 0.0, 0.1, 2.0]
    log.used[2, 0, grazer], log.used_gain[2, 0, grazer] = 40, 1.5
    log.population[:, 0] = (1, 0, 1)
    log.weather[1:, 0, 3] = 1
    ids = np.full((1, n), -1)
    ids[0, human] = 3
    detail = Detail(ids, ids.copy(), np.zeros((1, n, 2), int), np.zeros((1, n), bool),
                    np.full((1, cfg.max_objects), -1), np.zeros((1, cfg.max_objects, 2), int),
                    np.zeros((1, cfg.max_objects), int), np.zeros((1, cfg.max_objects, 6)),
                    lambda worlds, slots: np.full((len(slots), 3), 0.5))
    detail.ids[0, grazer] = 50
    return log, detail


def test_events_from_a_fabricated_log(tmp_path):
    snapshots.write_json(tmp_path / "config.json", {"config": json.loads(CFG.to_json()), "kind": "demo",
                                                     "worlds": 1, "created": "2026-12-12T00:00:00Z", "seed": 0})
    events = Events(tmp_path)
    events.open(0, [0])
    events.add_settlers([(0, 3, 2, -1, -1, 0, False, -100, 0.5, 0.5, 0.5),
                         (0, 9, 1, -1, -1, 0, True, -3000, 0.5, 0.5, 0.5)])
    new = events.add_block(0, *fabricated_log(CFG))
    kinds = [e["kind"] for e in new]
    for kind in ("birth", "death", "attack", "made", "weather", "first"):
        assert kind in kinds
    firsts = {e["data"]["name"] for e in new if e["kind"] == "first"}
    assert {"birth grazer", "third generation grazer", "kill", "last predator", "made", "joined",
            "used by another"} <= firsts
    assert [e["n"] for e in new] == sorted(e["n"] for e in new)

    death = next(e for e in new if e["kind"] == "death")
    assert death["id"] == 9 and death["other"] == 3 and "killed" in death["text"]
    family = {r["id"]: r for r in events.family(0, 1)}
    assert family[9]["diedStep"] == 1 and family[9]["cause"] == "injury"
    assert events.children(0, 1) == [50]
    thing = events.objects(0)[0]
    assert thing["joined"] and thing["uses"][0]["user"] == 50 and thing["uses"][0]["count"] == 1
    assert events.history(0)["grazer"] == [1]
    assert all(e["n"] > new[2]["n"] for e in events.read(0, after=new[2]["n"]))
    assert len(events.read(0, kinds=("death",))) == 1
    assert [e["n"] for e in events.read(0, limit=2, newest=True)] == [new[-1]["n"], new[-2]["n"]]
    made = next(e for e in new if e["kind"] == "made")
    assert made["id"] == 3 and made["other"] == -1 and made["data"]["object"] == 40
    used = next(e for e in new if e["kind"] == "first" and e["data"]["name"] == "used by another")
    assert (used["id"], used["other"], used["data"]["object"]) == (50, 3, 40)

    # Opening again at step 1 forgets steps 1 and 2, which will be lived again.
    events.close()
    events.open(1, [100])
    assert {e["step"] for e in events.read(0, limit=1000)} == {0}
    assert events.objects(0) == []
    assert {r["id"]: r for r in events.family(0, 1)}[9]["diedStep"] is None


def test_founders_are_an_unrelated_couple():
    cfg = Config()
    n, human = cfg.total_slots, cfg.slots_of(2)
    adult = int(20 * cfg.steps_per_year)
    c = SimpleNamespace(
        alive=np.zeros(n, bool), id=np.arange(n) + 100, age=np.full(n, adult), female=np.zeros(n, bool),
        injury=np.zeros(n), illness=np.zeros(n), pregnant=np.zeros(n, int), energy=np.full(n, 20.0),
        generation=np.zeros(n, int), mother=np.full(n, -1), father=np.full(n, -1))
    brother, sister, cousin, stranger = (human.start + i for i in range(4))
    c.alive[[brother, sister, cousin, stranger]] = True
    c.female[[sister, stranger]] = True
    c.generation[[brother, sister]] = 9                   # the best generation, but siblings
    c.generation[[cousin, stranger]] = 5
    c.mother[[brother, sister]] = 1
    c.mother[cousin] = 2
    parents = {1: (7, 8), 2: (7, 6)}                       # brother and cousin share grandmother 7
    man, woman = founders.pick_pair(cfg, c, parents)
    assert woman == stranger and man in (brother, cousin)
    c.alive[stranger] = False
    assert founders.pick_pair(cfg, c, parents) is None    # only relatives are left


def test_nature_keeps_loose_things_below_the_cap_and_the_books_closed(monkeypatch):
    monkeypatch.setattr(engine, "STONES_PER_DAY", 1e9)
    monkeypatch.setattr(engine, "FIBRE_PER_DAY", 1e9)
    world = engine.new_world(CFG, jax.random.key(1))
    world = world.replace(objects=objects.blank(CFG))     # nothing scattered, so the caps are reached
    before = float(ledger.energy(CFG, world))
    grow = jax.jit(partial(engine.nature, CFG))
    for i in range(30):
        world = grow(world, jax.random.key(i))
    o = jax.device_get(world.objects)
    natural = o.alive & (o.holder < 0) & (o.maker < 0) & (o.depth == 0)
    cap = engine._loose_count(CFG)
    assert (natural & (o.hardness > 0.8) & (o.flexibility < 0.1)).sum() == cap      # filled up, not beyond
    assert (natural & (o.flexibility > 0.9) & (o.hardness < 0.1)).sum() <= cap
    assert (~o.alive).sum() > 0                            # room is left for things creatures make
    assert abs(float(ledger.energy(CFG, world)) - before) <= 1e-4 * before


def test_gate_reports_have_the_api_shape(tmp_path):
    fields = set(report.GateResult.model_fields)
    planned = report.results(tmp_path)
    assert [g["gate"] for g in planned] == list(range(7))
    assert all(set(g) == fields and g["passed"] is None and g["ranAt"] is None for g in planned)
    report.write(tmp_path, 2, 0.75, 0.4, (0.6, 0.9), 20, True, "")
    ran = report.results(tmp_path)[2]
    assert ran["passed"] is True and ran["interval"] == (0.6, 0.9) and ran["seeds"] == 20
    assert json.loads((tmp_path / "lab" / "gate-2.json").read_text())["gate"] == 2
