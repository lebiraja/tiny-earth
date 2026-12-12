"""Bodies, senses, actions and inheritance, on a small flat world with nobody in it at first."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyearth import layout
from tinyearth.config import GRAZER, HUMAN, PREDATOR, Config
from tinyearth.layout import EAT, INJURY, MATE, NOTHING, PICK_UP, STAY
from tinyearth.life import actions, birth, body, genome, senses, smell
from tinyearth.state import Actions, Sky
from tinyearth.step import new_world
from tinyearth.things import materials, objects

BASE = Config(size=32)
CFG = BASE.replace(species=tuple(dataclasses.replace(s, slots=6) for s in BASE.species))
KEY = jax.random.key(0)


def flat_sky(**changes):
    level = jnp.zeros((CFG.size, CFG.size))
    return Sky(height=level, water=level, light=level + 1.0, air=level + 20.0, rain=level, cloud=level,
               snow=level, wind=jnp.zeros(2), sun_height=jnp.float32(1.0),
               sun_direction=jnp.float32(0.0))._replace(**changes)


@pytest.fixture(scope="module")
def bare():
    """Real climate and empty land: no plants, no things, no creatures."""
    world = new_world(CFG, KEY)
    land = jax.tree.map(jnp.zeros_like, world.land)
    things = world.objects
    things = things.replace(alive=jnp.zeros_like(things.alive), energy=jnp.zeros_like(things.energy),
                            holder=jnp.full_like(things.holder, -1))
    return world.replace(land=land, objects=things)


def settle(world, species, places, females=None, key=KEY):
    """Young adults with random brains at the given cells. They fill the first slots of their species."""
    k = len(places)
    females = [False] * k if females is None else females
    genomes = genome.random(CFG, species, key, k)
    return birth.place(CFG, world, species, genomes, jnp.array(females), jnp.array(places, jnp.int32), key)


def change(world, **fields):
    """Set whole creature arrays, or `name=(slots, value)` for some slots."""
    c = world.creatures
    new = {name: getattr(c, name).at[at].set(value) for name, (at, value) in fields.items()}
    return world.replace(creatures=c.replace(**new))


def choose(move=STAY, hand=NOTHING):
    n = CFG.total_slots
    return Actions(jnp.full(n, move, jnp.int32), jnp.full(n, hand, jnp.int32), jnp.zeros(n, jnp.int32))


def energy(world):
    """Everything stored, plus what was lost as heat."""
    land, c, o = world.land, world.creatures, world.objects
    plants = sum(x.sum() for x in (land.grass, land.bush, land.fruit, land.tree, land.litter))
    bodies = jnp.where(c.alive, c.energy + c.flesh + c.milk, 0.0).sum()
    return float(plants + bodies + jnp.where(o.alive, o.energy, 0.0).sum() + world.books.heat)


def first(species):
    return CFG.slots_of(species).start


# ---- inheritance ----

def test_child_takes_whole_neurons_from_one_parent():
    like = genome.random(CFG, HUMAN, KEY, 4)
    calm = jnp.zeros_like(like.traits).at[:, layout.TRAIT["mutation size"]].set(-50.0)   # smallest size
    parents = [jax.tree.map(lambda x: jnp.full_like(x, value), like).replace(traits=calm, health=like.health)
               for value in (1.0, 2.0)]
    child = genome.child(CFG, *parents, KEY)
    source = np.round(np.asarray(child.bias))
    assert set(np.unique(source)) == {1.0, 2.0}
    for matrix in (child.senses, child.recurrent, jnp.swapaxes(child.actions, 1, 2)):
        assert (np.round(np.asarray(matrix)) == source[:, :, None]).all()
    assert (np.round(np.asarray(child.memory)) == source).all()


def test_bad_gene_copies_only_count_in_pairs():
    some = genome.random(CFG, GRAZER, KEY, 2)
    one_copy = some.replace(health=jnp.zeros_like(some.health).at[:, :, 0].set(True))
    both = some.replace(health=jnp.ones_like(some.health))
    assert (genome.harm(CFG, one_copy) == 0.0).all()
    assert (genome.harm(CFG, both) == 1.0).all()


def test_founders_hardly_learn_and_never_copy():
    founders = genome.random(CFG, HUMAN, KEY, 50)
    assert float(genome.trait(founders, "learn rate, actions").max()) < 1e-3
    assert float(genome.trait(founders, "copying").max()) == 0.0


def test_learned_weights_are_not_inherited(bare):
    world = settle(bare, GRAZER, [(5, 5)], [True])
    pool = world.pools[GRAZER]
    learned = pool.mind.replace(learned_actions=jnp.full_like(pool.mind.learned_actions, 5.0))
    unborn = genome.random(CFG, GRAZER, jax.random.key(9), CFG.species[GRAZER].slots)
    world = world.replace(pools=(pool.replace(mind=learned, womb=unborn),) + world.pools[1:])
    world, log = birth.step(CFG, change(world, pregnant=(0, 1)), jnp.zeros(CFG.total_slots, jnp.int32), KEY)
    assert bool(log.born[1]) and not bool(log.born[0])
    after = world.pools[GRAZER]
    assert all(float(jnp.abs(x[1]).max()) == 0.0 for x in jax.tree.leaves(after.mind))
    assert (after.genome.senses[1] == unborn.senses[0]).all()
    assert float(after.mind.learned_actions[0].min()) == 5.0


# ---- slots ----

def test_birth_waits_for_a_free_slot_and_gets_a_new_id(bare):
    slots = CFG.species[GRAZER].slots
    world = settle(bare, GRAZER, [(5, 5)] * slots, [True] * slots)
    world = change(world, pregnant=(0, 1))
    nobody_dies = jnp.zeros(CFG.total_slots, jnp.int32)
    world, log = birth.step(CFG, world, nobody_dies, KEY)
    assert not log.born.any() and int(world.creatures.pregnant[0]) == 1

    old_ids = np.asarray(world.creatures.id[:slots])
    world, log = birth.step(CFG, world, nobody_dies.at[3].set(INJURY), KEY)
    assert int(log.died[3]) == INJURY and int(log.died_id[3]) == old_ids[3]
    assert bool(log.born[3]) and bool(world.creatures.alive[3])
    assert int(world.creatures.id[3]) not in old_ids
    assert int(world.creatures.mother[3]) == old_ids[0]
    assert int(world.creatures.age[3]) == 0 and not world.creatures.feeling[3].any()


def test_empty_slots_have_no_effect(bare):
    world = settle(bare, GRAZER, [(5, 5), (5, 8)])
    ghost = change(world, pos=(2, jnp.array([5, 6])), energy=(2, 1e3), flesh=(2, 1e3), sound=(2, 1),
                   illness=(2, 1.0), id=(2, 77), move=(2, 1), hand=(2, 5))
    results = []
    for w in (world, ghost):
        sky = flat_sky()
        x = senses.observe(CFG, w, sky, smell.maps(CFG, w, sky))
        w, log = actions.apply(CFG, w, sky, choose(hand=EAT), KEY)
        w, cause = body.live(CFG, w, sky, choose(), KEY)
        c = w.creatures
        results.append((x, log.attacked, cause, w.books.heat, c.energy[:2], c.drives[:2], c.illness[:2]))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, rtol=1e-6)


# ---- senses ----

@pytest.mark.parametrize("heading, direction", [(0, "ahead"), (2, "left"), (4, "behind"), (6, "right")])
def test_sight_turns_with_the_creature(bare, heading, direction):
    world = change(settle(bare, GRAZER, [(10, 10)]), heading=(0, heading))
    grass = world.land.grass.at[9, 10].set(CFG.grass_max)           # one cell to the north
    world = world.replace(land=world.land.replace(grass=grass))
    sky = flat_sky()
    x = senses.observe(CFG, world, sky, smell.maps(CFG, world, sky))
    assert x.shape == (CFG.total_slots, layout.N_SENSES) and layout.N_SENSES == 230
    seen = {name: float(x[0, i]) for i, name in enumerate(layout.SENSES) if name.startswith("grass ")}
    assert seen.pop(f"grass {direction}, near") > 0.2
    assert max(map(abs, seen.values())) == 0.0


def test_neighbours_are_seen_on_the_right_side_and_never_oneself(bare):
    at = {name: i for i, name in enumerate(layout.SENSES)}
    sky = flat_sky()

    def look(world):
        return senses.observe(CFG, world, sky, smell.maps(CFG, world, sky))[0]

    alone = look(change(settle(bare, HUMAN, [(10, 10)]), heading=(first(HUMAN), 0)))
    assert float(jnp.abs(alone[at["nearest: ahead or behind"]:at["hears tone 1"]]).max()) == 0.0

    world = settle(settle(bare, GRAZER, [(10, 10)]), PREDATOR, [(10, 12)])
    x = look(change(world, heading=(0, 0)))                         # faces north, predator in the east
    assert float(x[at["nearest: left or right"]]) == pytest.approx(1.0, abs=1e-5)
    assert float(x[at["nearest: same species"]]) == 0.0
    assert float(x[at["predator right, near"]]) > 0.1
    assert float(x[at["grazer right, near"]]) == 0.0


def test_kinship_comes_from_recorded_parents(bare):
    c = settle(bare, GRAZER, [(1, 1)] * 4).creatures
    c = c.replace(mother=c.mother.at[2:4].set(c.id[0]), father=c.father.at[2].set(c.id[1]))
    pairs = [(0, 2, 0.5), (2, 1, 0.5), (2, 3, 0.25), (0, 1, 0.0)]
    for a, b, expected in pairs:
        assert float(senses.kinship(c, a, b)) == expected


# ---- energy ----

def test_energy_is_conserved_by_eating_living_and_dying(bare):
    world = settle(settle(bare, GRAZER, [(5, 5), (5, 5)], [True, False]), PREDATOR, [(6, 6)])
    world = world.replace(land=world.land.replace(grass=world.land.grass.at[5, 5].set(1.5)))
    carcass = materials.make_row(materials.MEAT, jnp.array([2.0]), jnp.array([4.0]), pos=jnp.array([[6, 6]]))
    things, next_id, _ = objects.add(CFG, world.objects, world.next_object, jnp.array([True]), carcass,
                                     world.step)
    world = change(world.replace(objects=things, next_object=next_id), energy=(slice(None), 5.0),
                   milk=(0, 1.0))
    sky, before = flat_sky(air=jnp.full((CFG.size, CFG.size), -5.0)), energy(world)

    world, _ = actions.apply(CFG, world, sky, choose(hand=EAT), KEY)
    assert energy(world) == pytest.approx(before, rel=1e-4)
    assert float(world.creatures.energy[first(PREDATOR)]) > 5.0
    world, _ = body.live(CFG, world, sky, choose(), KEY)
    assert energy(world) == pytest.approx(before, rel=1e-4)
    assert float(world.books.heat) > 0.0

    died = jnp.zeros(CFG.total_slots, jnp.int32).at[0].set(INJURY)
    flesh = float(world.creatures.flesh[0])
    world, _ = birth.step(CFG, world, died, KEY)
    assert energy(world) == pytest.approx(before, rel=1e-4)
    carcass = jnp.where(world.objects.alive & (world.objects.pos == 5).all(-1), world.objects.energy, 0.0)
    assert float(carcass.sum()) > 0.9 * flesh


def test_a_child_is_made_of_its_mother(bare):
    world = change(settle(bare, HUMAN, [(5, 5)], [True]), pregnant=(first(HUMAN), 1))
    before, mother = energy(world), float(world.creatures.energy[first(HUMAN)])
    drank = float(world.creatures.water[first(HUMAN)])
    world, log = birth.step(CFG, world, jnp.zeros(CFG.total_slots, jnp.int32), KEY)
    c, child = world.creatures, first(HUMAN) + 1
    assert bool(log.born[child]) and energy(world) == pytest.approx(before, rel=1e-5)
    assert float(c.energy[child - 1]) < mother and float(c.flesh[child]) > 0.0
    assert float(c.water[child - 1] + c.water[child]) == pytest.approx(drank, rel=1e-5)


# ---- several want the same ----

def test_scarce_grass_is_shared_evenly(bare):
    world = change(settle(bare, GRAZER, [(5, 5)] * 4), energy=(slice(None), 5.0))
    world = world.replace(land=world.land.replace(grass=world.land.grass.at[5, 5].set(0.8)))
    flesh = jnp.full(CFG.total_slots, CFG.species[GRAZER].flesh)
    world = world.replace(creatures=world.creatures.replace(flesh=flesh))
    world, _ = actions.apply(CFG, world, flat_sky(), choose(hand=EAT), KEY)
    gains = np.asarray(world.creatures.energy[:4]) - 5.0
    assert gains[0] > 0.0
    np.testing.assert_allclose(gains, gains[0], rtol=1e-4)


def test_chance_decides_who_gets_one_stone(bare):
    world = settle(bare, HUMAN, [(5, 5)] * 3)
    stone = materials.make_row(materials.STONE, jnp.array([1.0]), jnp.array([0.0]), pos=jnp.array([[5, 5]]))
    things, next_id, _ = objects.add(CFG, world.objects, world.next_object, jnp.array([True]), stone,
                                     world.step)
    world = world.replace(objects=things, next_object=next_id)

    def winner(key):
        after, _ = actions.apply(CFG, world, flat_sky(), choose(hand=PICK_UP), key)
        return after.creatures.held >= 0

    has = np.asarray(jax.vmap(winner)(jax.random.split(KEY, 60)))
    assert (has.sum(axis=1) == 1).all()
    assert (has[:, first(HUMAN):first(HUMAN) + 3].sum(axis=0) > 5).all()


# ---- mating ----

@pytest.mark.parametrize("hands, happens", [((MATE, MATE), True), ((MATE, EAT), False), ((EAT, MATE), False)])
def test_mating_needs_both(bare, hands, happens):
    world = settle(bare, HUMAN, [(5, 5), (5, 6)], [True, False])
    pool = world.pools[HUMAN]
    healthy = pool.genome.replace(health=jnp.zeros_like(pool.genome.health))
    world = world.replace(pools=world.pools[:HUMAN] + (pool.replace(genome=healthy),))
    start = first(HUMAN)
    chosen = choose()._replace(hand=choose().hand.at[start:start + 2].set(jnp.array(hands)))
    # A fresh harmful copy from each parent in the same pair is too rare to matter here.
    world, _ = actions.apply(CFG, world, flat_sky(), chosen, KEY)
    c = world.creatures
    assert bool(c.pregnant[start] > 0) == happens
    assert int(c.father_to_be[start]) == (int(c.id[start + 1]) if happens else -1)
    assert int(c.pregnant[start + 1]) == 0
