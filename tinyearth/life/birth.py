"""Conceiving, being born and dying. Adding creatures from outside is in life/settling.py."""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..brain import mind
from ..layout import N_DRIVES
from ..things import materials, objects
from ..things.slots import choose, write
from ..world import climate, plants
from . import genome
from .body import BODY_HEAT, NEWBORN_SIZE, inner_needs
from .settling import (first_needs, nobody, place, populate,  # noqa: F401  (others call birth.populate)
                       top_up)

MOST_AT_ONCE = 4             # conceptions, and births, per species and step. Others wait a step
LOSS = 8.0                   # one bad pair of 32 loses 1 - exp(-8/32) = 22% of pregnancies
NEWBORN_RESERVE = 0.6        # share of its store a newborn starts with
MOTHER_GIVES = 0.8           # most of her reserve a mother can put into a child
MOTHER_FLESH = 0.05          # and most of her flesh, when the reserve is not enough
BONE_SHARE, HIDE_SHARE = 0.05, 0.05   # of the flesh, E. The rest is meat
MEAT_PER_KG, BONE_PER_KG, HIDE_PER_KG = 2.0, 1.0, 2.0   # E


class BirthLog(NamedTuple):
    """The fields of state.StepLog that come from births and deaths."""
    died: Any                # (N,) int32 cause, 0 = none
    died_id: Any             # (N,) int32
    died_age: Any            # (N,) int32 steps
    died_pos: Any            # (N, 2) int32
    born: Any                # (N,) bool
    born_id: Any             # (N,) int32
    born_mother: Any         # (N,) int32
    born_father: Any         # (N,) int32
    born_generation: Any     # (N,) int32


def pregnancy_steps(cfg, species):
    return max(2, round(cfg.species[species].pregnancy_years * cfg.steps_per_year))


def conceive(cfg, world, mother_mask, father_slot, key):
    """Mix a child for each mother and keep its genome in the womb. Two bad gene copies can end it at once."""
    c, pools = world.creatures, []
    n_all = c.alive.shape[0]
    pregnant, father_id, father_generation = c.pregnant, c.father_to_be, c.father_generation
    for species, pool in enumerate(world.pools):
        pick_key, mix_key, luck_key, key = jax.random.split(key, 4)
        slots = cfg.slots_of(species)
        who, real = choose(mother_mask[slots], MOST_AT_ONCE, pick_key)
        n = cfg.species[species].slots
        father = father_slot[slots][who]                    # slot among all creatures
        rows = [jax.tree.map(lambda values: values[at], pool.genome)
                for at in (who, jnp.clip(father - slots.start, 0, n - 1))]
        child = genome.child(cfg, *rows, mix_key)
        lost = jax.random.bernoulli(luck_key, 1.0 - jnp.exp(-LOSS * genome.harm(cfg, child)))
        real = real & ~lost

        at = jnp.where(real, who, n)                        # out of range, so "drop" skips it
        womb = jax.tree.map(lambda old, new: old.at[at].set(new, mode="drop"), pool.womb, child)
        pools.append(pool.replace(womb=womb))
        at = jnp.where(real, who + slots.start, n_all)
        pregnant = pregnant.at[at].set(pregnancy_steps(cfg, species), mode="drop")
        father_id = father_id.at[at].set(c.id[father], mode="drop")
        father_generation = father_generation.at[at].set(c.generation[father], mode="drop")
    return world.replace(pools=tuple(pools), creatures=c.replace(
        pregnant=pregnant, father_to_be=father_id, father_generation=father_generation))


def step(cfg, world, cause, key):
    """Remove the dead, then deliver children that are due. Returns (world, BirthLog)."""
    carcass_key, birth_key = jax.random.split(key)
    c = world.creatures
    dead = c.alive & (cause > 0)
    died = dict(
        died=jnp.where(dead, cause, 0).astype(jnp.int32), died_id=jnp.where(dead, c.id, -1),
        died_age=jnp.where(dead, c.age, 0), died_pos=jnp.where(dead[:, None], c.pos, 0))
    world = _bury(cfg, world, dead, carcass_key)
    world, born = _deliver(cfg, world, birth_key)
    c = world.creatures
    return world, BirthLog(
        **died, born=born, born_id=jnp.where(born, c.id, -1), born_mother=jnp.where(born, c.mother, -1),
        born_father=jnp.where(born, c.father, -1), born_generation=jnp.where(born, c.generation, 0))


def _bury(cfg, world, dead, key):
    """A body becomes meat, bone and hide on the ground. What finds no object slot becomes litter."""
    world = objects.drop(cfg, world, dead)
    c = world.creatures
    body = jnp.where(dead, c.energy + c.flesh + c.milk, 0.0)
    who, real = choose(dead, cfg.max_new_objects, key)
    bone = BONE_SHARE * c.flesh[who]
    hide = HIDE_SHARE * c.flesh[who]
    parts = ((materials.MEAT, body[who] - bone - hide, MEAT_PER_KG),
             (materials.BONE, bone, BONE_PER_KG), (materials.HIDE, hide, HIDE_PER_KG))
    things, next_id, placed = world.objects, world.next_object, jnp.zeros_like(body)
    for material, energy, per_kg in parts:
        rows = materials.make_row(material, energy / per_kg, energy, pos=c.pos[who])
        things, next_id, slots = objects.add(cfg, things, next_id, real & (energy > 0), rows, world.step)
        placed = placed.at[who].add(jnp.where(slots >= 0, energy, 0.0))

    water = jnp.where(dead, c.water, 0.0) * climate.WATER_PER_BODY
    return world.replace(
        objects=things, next_object=next_id,
        land=plants.add_litter(cfg, world.land, c.pos, jnp.maximum(0.0, body - placed)),
        climate=climate.give_water(cfg, world.climate, c.pos, water),
        creatures=c.replace(alive=c.alive & ~dead, held=jnp.where(dead, -1, c.held),
                            pregnant=jnp.where(dead, 0, c.pregnant)))


def _deliver(cfg, world, key):
    """Children that are due take free slots of their species. Without a free slot the birth waits."""
    c = world.creatures
    c = c.replace(pregnant=jnp.where(c.alive & (c.pregnant > 1), c.pregnant - 1, c.pregnant))
    born = jnp.zeros_like(c.alive)
    next_id, pools = world.next_creature, []
    for species, pool in enumerate(world.pools):
        pick_key, sex_key, key = jax.random.split(key, 3)
        slots, n = cfg.slots_of(species), cfg.species[species].slots
        # Real mothers come first in `who`, free slots first in `free`, so they pair up in order.
        who, real = choose((c.alive & (c.pregnant == 1))[slots], MOST_AT_ONCE, pick_key)
        free = jnp.nonzero(~c.alive[slots], size=who.shape[0], fill_value=n)[0]
        real = real & (free < n)
        free = jnp.where(real, free, n)                     # out of range, so "drop" skips it

        unborn = jax.tree.map(lambda values: values[who], pool.womb)
        genes = jax.tree.map(lambda old, new: old.at[free].set(new, mode="drop"), pool.genome, unborn)
        newborn = jnp.zeros(n, bool).at[free].set(True, mode="drop")
        pools.append(mind.clear(cfg, pool.replace(genome=genes), newborn))

        ids = next_id + jnp.cumsum(real).astype(jnp.int32) - 1
        next_id = next_id + real.sum().astype(jnp.int32)
        female = jax.random.bernoulli(sex_key, 0.5, real.shape)
        c = _hand_over_life(cfg, c, species, who + slots.start, real,
                            jnp.where(real, free + slots.start, -1), ids, female,
                            genome.trait(unborn, "body size"))
        born = born.at[slots].set(newborn)
    return world.replace(creatures=c, pools=tuple(pools), next_creature=next_id), born


def _hand_over_life(cfg, c, species, mother, real, slot, ids, female, size_trait):
    """Write newborns into `slot`, -1 = none. All their energy and water is taken from `mother`."""
    kind = cfg.species[species]
    count, n_all = mother.shape[0], c.alive.shape[0]
    flesh = NEWBORN_SIZE * kind.flesh * size_trait
    reserve = NEWBORN_RESERVE * NEWBORN_SIZE * kind.reserve * size_trait
    wanted = flesh + reserve
    from_reserve = jnp.minimum(wanted, MOTHER_GIVES * c.energy[mother])
    from_flesh = jnp.minimum(wanted - from_reserve, MOTHER_FLESH * c.flesh[mother])
    share = (from_reserve + from_flesh) / wanted            # below 1 for a starving mother
    water = 0.5 * c.water[mother]

    giving = jnp.where(real, mother, n_all)
    generation = jnp.maximum(c.generation[mother], c.father_generation[mother]) + 1
    parents = dict(mother=c.id[mother], father=c.father_to_be[mother], pos=c.pos[mother],
                   heading=c.heading[mother])
    c = c.replace(
        energy=c.energy.at[giving].add(-from_reserve, mode="drop"),
        flesh=c.flesh.at[giving].add(-from_flesh, mode="drop"),
        water=c.water.at[giving].add(-water, mode="drop"),
        pregnant=c.pregnant.at[giving].set(0, mode="drop"),
        father_to_be=c.father_to_be.at[giving].set(-1, mode="drop"))

    start = dict(
        alive=True, id=ids, generation=generation, female=female, age=0, energy=reserve * share,
        flesh=flesh * share, water=water, warmth=BODY_HEAT, tired=0.0, injury=0.0, illness=0.0,
        milk=0.0, pregnant=0, father_to_be=-1, father_generation=0, held=-1, move=0, hand=0, sound=0,
        drives=jnp.zeros((count, N_DRIVES)), feeling=0.0) | parents
    c = write(c, slot, start)

    arrived = jnp.zeros(n_all, bool).at[jnp.where(real, slot, n_all)].set(True, mode="drop")
    # Giving birth costs a mother reserve and water, but that is not a feeling she should learn from.
    gave = jnp.zeros(n_all, bool).at[giving].set(True, mode="drop")
    hunger_thirst = jnp.where(gave[:, None], inner_needs(cfg, c, 0.0)[:, :2], c.drives[:, :2])
    c = c.replace(drives=c.drives.at[:, :2].set(hunger_thirst))
    return c.replace(drives=first_needs(cfg, c, arrived))
