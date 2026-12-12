"""From the ancestor phase to the real world: one couple, and the animals that lived with them.

The couple comes from ONE world. Brains that evolved in different worlds are wired differently,
so children of a mixed couple would not work.
"""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..config import GRAZER, HUMAN, PREDATOR, SPECIES
from ..life import birth
from ..life import genome as genes
from ..world import climate
from . import snapshots
from .session import Session, create, keys_of, maker

CHOICES = 30                # best men and best women compared with each other
WEAK = 0.3                  # injury or illness from here on rules a creature out
DRY = 0.05                  # metres of water
DRINKING = 0.1              # metres: water worth walking to
SHORE = 3                   # cells from a founder to drinkable water


class Group(NamedTuple):
    """Creatures to place in every world: genomes with k rows, (k,) females."""
    species: int
    genomes: Any
    females: Any
    by_water: bool          # next to drinkable water, else far from it on dry ground


class Source(NamedTuple):
    run: str
    world: int
    step: int
    couple: Group
    ids: tuple              # (man, woman)
    animals: tuple          # Groups of the grazers and predators alive in that world


def family(id_, parents):
    """The creature, its parents and its grandparents, as a set of ids."""
    up = {p for p in parents.get(id_, (-1, -1)) if p >= 0}
    return {id_} | up | {g for p in up for g in parents.get(p, (-1, -1)) if g >= 0}


def pick_pair(cfg, c, parents):
    """(man's slot, woman's slot) of the best unrelated couple among the humans of one world, or None.

    `c` holds one world's creatures as NumPy arrays, `parents` maps ids to (mother, father). Best means
    the highest generations, then the best health. Unrelated: no shared parent or grandparent, and
    neither is parent or grandparent of the other."""
    kind, part = cfg.species[HUMAN], cfg.slots_of(HUMAN)
    slots = np.arange(part.start, part.stop)
    years = c.age[slots] / cfg.steps_per_year
    able = c.alive[slots] & (years >= kind.adult_years) & (years < (kind.adult_years + kind.old_years) / 2) \
        & (c.injury[slots] < WEAK) & (c.illness[slots] < WEAK) & (c.pregnant[slots] == 0)
    health = 2 - c.injury[slots] - c.illness[slots] + np.clip(c.energy[slots] / kind.reserve, 0, 1)
    parents = parents | {int(c.id[s]): (int(c.mother[s]), int(c.father[s])) for s in slots[able]}

    def best(female):
        mine = np.flatnonzero(able & (c.female[slots] == female))
        order = sorted(mine, key=lambda i: (-c.generation[slots[i]], -health[i]))[:CHOICES]
        return [(int(c.generation[slots[i]]), float(health[i]), int(slots[i])) for i in order]

    pairs = [((gm + gf, hm + hf), m, f) for gm, hm, m in best(False) for gf, hf, f in best(True)
             if not family(int(c.id[m]), parents) & family(int(c.id[f]), parents)]
    return max(pairs)[1:] if pairs else None


def genomes_at(session, w, slots):
    """Genomes of these creature slots of one species in world w, as NumPy rows."""
    species = int(session.species[slots[0]])
    rows = np.asarray(slots) - session.cfg.slots_of(species).start
    pool = jax.device_get(jax.tree.map(lambda values: values[w], session.worlds.pools[species].genome))
    return jax.tree.map(lambda values: values[rows], pool)


def choose(folder):
    """The couple of an ancestor run, from its newest saved moment. Raises ValueError if there is none."""
    step = snapshots.moments(folder)[-1][0]
    session = Session(folder, moment=step)
    found = []
    for w in range(session.count):
        c, _ = session.bodies(w)
        pair = pick_pair(session.cfg, c, session.records.parents(w, HUMAN))
        if pair:
            m, f = pair
            found.append(((int(c.generation[m]) + int(c.generation[f])), w, m, f, c))
    if not found:
        raise ValueError(f"No world of {session.id} has an unrelated pair of healthy adult humans")
    _, w, m, f, c = max(found, key=lambda entry: entry[:2])
    couple = Group(HUMAN, genomes_at(session, w, [m, f]), np.array([False, True]), True)
    animals = []
    for species in (GRAZER, PREDATOR):
        part = session.cfg.slots_of(species)
        alive = np.flatnonzero(c.alive[part]) + part.start
        if len(alive):
            animals.append(Group(species, genomes_at(session, w, alive), c.female[alive], False))
    return Source(session.id, w, step, couple, (int(c.id[m]), int(c.id[f])), tuple(animals))


def _shore(cfg, sky):
    """A dry cell close to drinkable water, as near the middle of the map as possible."""
    wet = (sky.water > DRINKING).astype(jnp.float32)
    reach = jax.lax.reduce_window(wet, 0.0, jax.lax.max, (2 * SHORE + 1,) * 2, (1, 1), "SAME")
    rows, columns = jnp.meshgrid(jnp.arange(cfg.size), jnp.arange(cfg.size), indexing="ij")
    middle = jnp.hypot(rows - cfg.size / 2, columns - cfg.size / 2)
    dry = sky.water < DRY
    score = jnp.where(dry & (reach > 0), -middle, jnp.where(dry, -1e6 - middle, -1e9))
    cell = jnp.argmax(score)
    return jnp.stack([cell // cfg.size, cell % cfg.size])


def settle(cfg, worlds, keys, groups):
    """Put the same creatures into every world: groups by the water around one shore cell, the others on
    dry ground at least a quarter of the map away from it."""
    plan = tuple((g.species, g.by_water) for g in groups)
    data = tuple((jax.tree.map(jnp.asarray, g.genomes), jnp.asarray(g.females)) for g in groups)

    def one(world, key, data):
        sky = climate.sky(cfg, world.climate, world.step)
        shore = _shore(cfg, sky)
        rows, columns = jnp.meshgrid(jnp.arange(cfg.size), jnp.arange(cfg.size), indexing="ij")
        far = jnp.hypot(rows - shore[0], columns - shore[1]) > cfg.size / 4
        dry = sky.water < DRY
        for (species, by_water), (genomes, females), part in zip(plan, data, jax.random.split(key, len(plan))):
            where_key, place_key = jax.random.split(part)
            n = females.shape[0]
            if by_water:
                near = jnp.stack([jnp.arange(n) // 3 - 1, jnp.arange(n) % 3 - 1], axis=-1)
                pos = jnp.clip(shore + near, 0, cfg.size - 1)
            else:
                odds = jnp.where(dry & far, 0.0, jnp.where(dry, -10.0, -50.0)).ravel()
                cells = jax.random.categorical(where_key, odds, shape=(n,))
                pos = jnp.stack([cells // cfg.size, cells % cfg.size], axis=-1)
            world = birth.place(cfg, world, species, genomes, females, pos.astype(jnp.int32), place_key)
        return world

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))(worlds, keys, data)


def random_couple(cfg, key):
    """The control for the real world: a couple with brains that never evolved."""
    return Group(HUMAN, jax.device_get(genes.random(cfg, HUMAN, key, 2)), np.array([False, True]), True)


def new_worlds(cfg, count, seed, groups):
    """Fresh worlds for this seed, with these groups in each."""
    making, living = keys_of(seed, count)
    place_keys = jax.vmap(jax.random.fold_in, (0, None))(living, 1 << 30)
    return settle(cfg, maker(cfg)(making), place_keys, groups)


def build(runs, folder, count=16, size=256, seed=0, note=""):
    """A `real` run: the chosen couple in `count` worlds with different land and weather, and the animals
    of their world. Every animal arrives as a young adult."""
    source = choose(folder)
    cfg, _ = snapshots.config_of(folder)
    cfg = cfg.replace(size=size, start_count=(0, 0, 0))
    worlds = new_worlds(cfg, count, seed, (source.couple,) + source.animals)
    text = note or f"Couple {source.ids[0]} and {source.ids[1]} from world {source.world} of {source.run}"
    return create(runs, "real", cfg, count, seed, text, species=SPECIES, worlds=worlds,
                  founders={"run": source.run, "world": source.world, "step": source.step,
                            "man": source.ids[0], "woman": source.ids[1]})

