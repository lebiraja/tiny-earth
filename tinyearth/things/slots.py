"""Where objects are kept: free slots, new objects, vanishing ones, and who gets one that several want."""
import dataclasses
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..layout import ORIGINS
from ..state import Objects

# The order of StepLog.made_props, the same as in state.Objects.
PROPS = ("mass", "length", "hardness", "brittleness", "sharpness", "flexibility", "burnability",
         "wetness", "wear", "energy")


class Made(NamedTuple):
    """New objects of one step, for the log. Unused rows have id -1."""
    ids: Any                # (K,) int32 object id
    by: Any                 # (K,) int32 creature id, -1 = nature
    parents: Any            # (K, 2) int32 object ids
    props: Any              # (K, 10) float32, see PROPS


def no_made(cfg):
    k = cfg.max_new_objects
    none = jnp.full(k, -1, jnp.int32)
    return Made(none, none, jnp.full((k, 2), -1, jnp.int32), jnp.zeros((k, len(PROPS))))


def merge_made(a, b):
    """Both lists in one of the size of `a`. If they do not fit, the last log rows are dropped, never objects."""
    both = Made(*(jnp.concatenate(pair) for pair in zip(a, b)))
    used_first = jnp.argsort(both.ids < 0, stable=True)[:a.ids.shape[0]]
    return Made(*(values[used_first] for values in both))


def blank(cfg):
    """Every slot empty."""
    m = cfg.max_objects
    # One array per field: JAX refuses to reuse the memory of a state that holds the same array twice.
    nobody = {name: jnp.full(m, -1, jnp.int32) for name in ("id", "holder", "maker", "parent_a", "parent_b")}
    numbers = {name: jnp.zeros(m) for name in PROPS + ("digestible",)}
    return Objects(alive=jnp.zeros(m, bool), pos=jnp.zeros((m, 2), jnp.int32), depth=jnp.zeros(m, jnp.int32),
                   born=jnp.zeros(m, jnp.int32), origin=jnp.zeros((m, len(ORIGINS))), **nobody, **numbers)


def describe(objects, slots):
    """Log rows for the objects in these slots, -1 = none."""
    used = slots >= 0
    parents = jnp.stack([objects.parent_a[slots], objects.parent_b[slots]], axis=-1)
    props = jnp.stack([getattr(objects, name)[slots] for name in PROPS], axis=-1)
    return Made(jnp.where(used, objects.id[slots], -1), jnp.where(used, objects.maker[slots], -1),
                jnp.where(used[:, None], parents, -1), jnp.where(used[:, None], props, 0.0))


def write(objects, slots, rows):
    """Set the given fields of the given slots. Rows with slot -1 are skipped."""
    count, size = slots.shape[0], objects.alive.shape[0]
    at = jnp.where(slots >= 0, slots, size)                 # out of range, so "drop" skips it

    def put(name, value):
        old = getattr(objects, name)
        value = jnp.broadcast_to(jnp.asarray(value, old.dtype), (count,) + old.shape[1:])
        return old.at[at].set(value, mode="drop")

    return objects.replace(**{name: put(name, value) for name, value in rows.items()})


def read(objects, slots):
    """All fields of the given slots. Rows with slot -1 hold nonsense and must be masked."""
    return {f.name: getattr(objects, f.name)[slots] for f in dataclasses.fields(objects)}


def number(next_id, wanted):
    """Fresh ids for the wanted rows, -1 for the others."""
    ids = jnp.where(wanted, next_id + jnp.cumsum(wanted) - 1, -1).astype(jnp.int32)
    return ids, (next_id + jnp.sum(wanted)).astype(jnp.int32)


def add(cfg, objects, next_id, wanted_mask, rows, step):
    """Place new objects in free slots. Returns (objects, next_id, slots), slot -1 where there was no room:
    then nothing was made, and the caller still owns that mass and energy."""
    count, size = wanted_mask.shape[0], objects.alive.shape[0]
    # With little room left, a shuffle that changes every step decides, not the order of the rows.
    order = jax.random.permutation(jax.random.fold_in(jax.random.key(0), step), count)
    rank = jnp.zeros(count, jnp.int32).at[order].set((jnp.cumsum(wanted_mask[order]) - 1).astype(jnp.int32))
    free_first = jnp.argsort(objects.alive, stable=True)
    fits = wanted_mask & (rank < jnp.sum(~objects.alive))
    slots = jnp.where(fits, free_first[jnp.clip(rank, 0, size - 1)], -1).astype(jnp.int32)
    ids, next_id = number(next_id, fits)
    plain = dict.fromkeys(PROPS + ("digestible", "origin", "depth"), 0)
    new = plain | dict(holder=-1, maker=-1, parent_a=-1, parent_b=-1) | rows
    return write(objects, slots, new | dict(alive=True, id=ids, born=step)), next_id, slots


def erase(objects, gone):
    """Empty these slots, (M,) mask. The caller has already moved their mass and energy."""
    return objects.replace(
        alive=objects.alive & ~gone,
        id=jnp.where(gone, -1, objects.id), holder=jnp.where(gone, -1, objects.holder),
        mass=jnp.where(gone, 0.0, objects.mass), energy=jnp.where(gone, 0.0, objects.energy))


def crumble(world, gone):
    """Objects that fall apart. Energy left in them becomes litter where they were."""
    objects, land = world.objects, world.land
    gone = gone & objects.alive
    litter = land.litter.at[objects.pos[:, 0], objects.pos[:, 1]].add(jnp.where(gone, objects.energy, 0.0))
    return let_go(world.replace(objects=erase(objects, gone), land=land.replace(litter=litter)))


def let_go(world):
    """Make hands and objects agree: both sides must know about a hold, and the holder must be alive."""
    objects, creatures = world.objects, world.creatures
    size, people = objects.alive.shape[0], creatures.alive.shape[0]
    held, holder = creatures.held, objects.holder
    holds = creatures.alive & (held >= 0) & objects.alive[held] & (holder[held] == jnp.arange(people))
    is_held = objects.alive & (holder >= 0) & creatures.alive[holder] & (held[holder] == jnp.arange(size))
    return world.replace(creatures=creatures.replace(held=jnp.where(holds, held, -1)),
                         objects=objects.replace(holder=jnp.where(is_held, holder, -1)))


def claim(target, wanted, size, key):
    """Who gets a target that several want: a random winner for each. target is (N,) indices below size."""
    luck = jax.random.permutation(key, target.shape[0])
    best = jnp.full(size, -1, luck.dtype).at[jnp.where(wanted, target, size)].max(luck, mode="drop")
    return wanted & (best[target] == luck)


def choose(wanted, most, key):
    """Up to `most` random rows of a mask, as (indices, really wanted). Keeps later arrays small."""
    count = wanted.shape[0]
    luck = jnp.where(wanted, jax.random.permutation(key, count), -1)
    best, rows = jax.lax.top_k(luck, min(most, count))
    return rows, best >= 0


def underfoot(cfg, world):
    """The loose object each creature can reach on its own cell, -1 for none.

    In a pile, a shuffle of the ids decides which one is on top. It changes once an hour, so a creature
    can keep working on one object, but no object hides the others for ever."""
    objects, pos = world.objects, world.creatures.pos
    size = objects.alive.shape[0]
    loose = objects.alive & (objects.holder < 0)
    hour = (world.step // 10).astype(jnp.uint32)
    # Odd multiplier and xor: different ids always get different numbers.
    height = (objects.id.astype(jnp.uint32) * jnp.uint32(2654435761)) ^ (hour * jnp.uint32(2246822519))
    row = jnp.where(loose, objects.pos[:, 0], cfg.size)     # out of range, so "drop" skips it
    column = objects.pos[:, 1]
    highest = jnp.zeros((cfg.size, cfg.size), jnp.uint32).at[row, column].max(height, mode="drop")
    on_top = loose & (highest[objects.pos[:, 0], column] == height)
    top = jnp.full((cfg.size, cfg.size), -1, jnp.int32).at[
        jnp.where(on_top, row, cfg.size), column].set(jnp.arange(size, dtype=jnp.int32), mode="drop")
    return jnp.where(world.creatures.alive, top[pos[:, 0], pos[:, 1]], -1)
