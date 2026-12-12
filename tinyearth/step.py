"""The order of one step, and blocks of steps for many worlds at once.

Watching, evolving and lab tests all come through here, so they cannot drift apart.
"""
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .brain import mind
from .life import actions as acting
from .life import birth, body, contact, senses, settling, smell
from .state import Books, StepLog, World
from .things import materials, objects
from .world import climate, fire, plants, terrain

SCATTERED = 80              # natural stones, sticks and fibre bundles each, on a map of 128 x 128. Also the most
                            # of stone or fibre that nature lets lie loose, so made things always find a slot
FIBRE_PER_KG = 4.0          # E
DRY = 0.05                  # metres of water in which nothing is scattered
STONES_PER_DAY = 2.0        # weathered out of steep ground, on a map of 128 x 128
FIBRE_PER_DAY = 4.0         # left by dead grass and bushes
SMALLEST_FIBRE = 0.05       # E


class Trace(NamedTuple):
    """One world in every step of a block: what its creatures sensed, and what their brains made of it."""
    inputs: Any             # (steps, N, N_SENSES)
    hidden: Any             # for each species (steps, n, H)
    outputs: Any            # (steps, N, N_OUTPUTS)


def new_world(cfg, key):
    """New land with plants, things lying about, and `cfg.start_count` random creatures."""
    land_key, scatter_key, life_key = jax.random.split(key, 3)
    weather, land = terrain.make(cfg, land_key)
    creatures, pools = settling.nobody(cfg)
    world = World(
        step=jnp.int32(0), next_creature=jnp.int32(0), next_object=jnp.int32(0), climate=weather,
        land=land, creatures=creatures, pools=pools, objects=objects.blank(cfg), books=_empty_books())
    return birth.populate(cfg, _scatter(cfg, world, scatter_key), cfg.start_count, life_key)


def _empty_books():
    return Books(*(jnp.float32(0) for _ in range(4)))


def _loose_count(cfg):
    return min(round(SCATTERED * (cfg.size / 128) ** 2), cfg.max_objects // 8)


def _cells(cfg, key, logits, count):
    cells = jax.random.categorical(key, logits.ravel(), shape=(count,))
    return jnp.stack([cells // cfg.size, cells % cfg.size], axis=-1)


def _scatter(cfg, world, key):
    """Stones, sticks and fibre of different sizes on dry ground. Their energy comes from outside."""
    count = _loose_count(cfg)
    dry = climate.sky(cfg, world.climate, world.step).water < DRY
    things, next_id, added = world.objects, world.next_object, jnp.float32(0)
    for material, heaviest, per_kg in ((materials.STONE, 3.0, 0.0), (materials.WOOD, 2.0, contact.WOOD_PER_KG),
                                       (materials.FIBRE, 0.5, FIBRE_PER_KG)):
        place_key, mass_key, key = jax.random.split(key, 3)
        mass = jax.random.uniform(mass_key, (count,), minval=0.1 * heaviest, maxval=heaviest)
        rows = materials.make_row(material, mass, per_kg * mass,
                                  pos=_cells(cfg, place_key, jnp.where(dry, 0.0, -50.0), count))
        things, next_id, slots = objects.add(cfg, things, next_id, jnp.ones(count, bool), rows, world.step)
        added = added + jnp.where(slots >= 0, per_kg * mass, 0.0).sum()
    return world.replace(objects=things, next_object=next_id,
                         books=world.books.replace(added=world.books.added + added))


def _loose(objects, like):
    """How many natural, unchanged things with these properties lie on the ground."""
    return (objects.alive & (objects.holder < 0) & (objects.maker < 0) & (objects.depth == 0) & like).sum()


def nature(cfg, world, key):
    """A little stone weathers out of steep ground, and dead plants leave fibre, until enough lies loose.
    The same rule everywhere, whoever is near. Fibre takes its energy from the litter where it appears."""
    stone_key, fibre_key, stone_place, fibre_place, mass_key = jax.random.split(key, 5)
    sky = climate.sky(cfg, world.climate, world.step)
    things, dry, most = world.objects, sky.water < DRY, _loose_count(cfg)
    area = (cfg.size / 128) ** 2

    south, east = jnp.gradient(sky.height)
    slope = jnp.sqrt(south ** 2 + east ** 2)
    stone_at = _cells(cfg, stone_place, jnp.where(dry, 3.0 * slope, -50.0), 1)
    stone = jax.random.bernoulli(stone_key, STONES_PER_DAY * area / cfg.steps_per_day, (1,)) \
        & (_loose(things, (things.hardness > 0.8) & (things.flexibility < 0.1)) < most)
    rows = materials.make_row(materials.STONE, jax.random.uniform(mass_key, (1,), minval=0.3, maxval=3.0), 0.0,
                              pos=stone_at)
    things, next_id, _ = objects.add(cfg, things, world.next_object, stone, rows, world.step)

    land = world.land
    fibre_at = _cells(cfg, fibre_place, jnp.where(dry, jnp.log(land.litter + 1e-6), -50.0), 1)
    litter = land.litter[fibre_at[:, 0], fibre_at[:, 1]]
    energy = jnp.minimum(litter, 0.5 * FIBRE_PER_KG)
    fibre = jax.random.bernoulli(fibre_key, FIBRE_PER_DAY * area / cfg.steps_per_day, (1,)) \
        & (energy > SMALLEST_FIBRE) \
        & (_loose(things, (things.flexibility > 0.9) & (things.hardness < 0.1)) < most)
    rows = materials.make_row(materials.FIBRE, energy / FIBRE_PER_KG, energy, pos=fibre_at)
    things, next_id, slots = objects.add(cfg, things, next_id, fibre, rows, world.step)
    taken = jnp.where(slots >= 0, energy, 0.0)
    land = land.replace(litter=land.litter.at[fibre_at[:, 0], fibre_at[:, 1]].add(-taken))
    return world.replace(objects=things, next_object=next_id, land=land)


def step(cfg, world, key):
    """One step of one world. Returns (world, StepLog)."""
    world, log, _ = _step(cfg, world, key)
    return world, log


def _step(cfg, world, key):
    keys = jax.random.split(key, 9)
    now = world.step

    weather, land = climate.step(cfg, world.climate, world.land, now, keys[0])
    sky = climate.sky(cfg, weather, now)
    land, sun, rotted = plants.step(cfg, land, sky, now, keys[1])
    land, things, burnt = fire.step(cfg, land, sky, world.objects, keys[2])
    books = world.books
    world = world.replace(climate=weather, land=land, objects=things,
                          books=books.replace(sun=books.sun + sun, heat=books.heat + rotted + burnt))

    seen = senses.observe(cfg, world, sky, smell.maps(cfg, world, sky))
    world, actions = mind.tick(cfg, world, seen, keys[3])
    world, acted = acting.apply(cfg, world, sky, actions, keys[4])
    world, cause = body.live(cfg, world, sky, actions, keys[5])
    world, births = birth.step(cfg, world, cause, keys[6])
    world, lost = objects.step(cfg, world, sky, keys[7])
    world = nature(cfg, world, keys[8])
    world = world.replace(step=now + 1, books=world.books.replace(heat=world.books.heat + lost))

    alive = world.creatures.alive
    log = StepLog(
        **births._asdict(), **acted._asdict(),
        population=jnp.stack([alive[cfg.slots_of(s)].sum() for s in range(len(cfg.species))]).astype(jnp.int32),
        fires=(world.land.fire > 0).sum().astype(jnp.int32),
        weather=jnp.stack([sky.air.mean(), (sky.rain > 0.5).mean(dtype=jnp.float32), sky.water.mean(),
                           world.climate.shock.astype(jnp.float32)]))
    return world, log, seen


def _scan(cfg, worlds, keys, n, keep):
    """n steps of all worlds. Chance depends only on a world's key and its step, so a run that is
    stopped and continued goes the same way as one that never stopped."""
    nothing = jnp.zeros(len(keys))
    worlds = worlds.replace(books=Books(nothing, nothing, nothing, nothing))

    def one(worlds, _):
        worlds, log, seen = jax.vmap(partial(_step, cfg))(worlds, jax.vmap(jax.random.fold_in)(keys, worlds.step))
        return worlds, (log, keep(worlds, seen))

    return jax.lax.scan(one, worlds, None, length=n)


@partial(jax.jit, static_argnames=("cfg", "n"))
def block(cfg, worlds, keys, n):
    """n steps of all worlds (first axis), one key per world. Returns (worlds, StepLog of (n, worlds, ...)).

    `worlds.books` holds the totals of this block only."""
    worlds, (log, _) = _scan(cfg, worlds, keys, n, lambda worlds, seen: None)
    return worlds, log


@partial(jax.jit, static_argnames=("cfg", "n"))
def watched_block(cfg, worlds, keys, n, world):
    """The same as `block`, and also the Trace of the world with this number."""
    def keep(worlds, seen):
        minds = [pool.mind for pool in worlds.pools]
        return Trace(seen[world], tuple(m.hidden[world] for m in minds),
                     jnp.concatenate([m.outputs[world] for m in minds]))

    worlds, (log, trace) = _scan(cfg, worlds, keys, n, keep)
    return worlds, log, trace
