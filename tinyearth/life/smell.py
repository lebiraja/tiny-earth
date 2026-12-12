"""Smells in the air, on a coarse map. A quick estimate from what is there now; nothing is stored."""
import jax.numpy as jnp

from .body import body_size, species_of

CELL = 4                     # world cells per smell cell, along each side
GRAZER_SMELL, PREDATOR_SMELL, HUMAN_SMELL, MEAT_SMELL, SMOKE, BERRIES = range(6)
PUFFS = 5                    # how many times the smell spreads and drifts
FADE = 0.75                  # what is left of a puff after each time
PUFF_STEPS = 2.0             # steps of wind that one puff travels
MEAT_PER_UNIT = 10.0         # E of meat that smells as strongly as one adult animal


def _cells(values):
    """Sum of a full-size map over each smell cell."""
    size = values.shape[0] // CELL
    return values[:size * CELL, :size * CELL].reshape(size, CELL, size, CELL).sum((1, 3))


def _drift(smell, wind):
    """Spread to the four neighbours, then move downwind by up to one cell. What crosses the edge is gone."""
    def shifted(values, axis, part):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        wide = jnp.pad(values, pad)
        count = values.shape[axis]
        before = jnp.take(wide, jnp.arange(count), axis=axis)
        after = jnp.take(wide, jnp.arange(2, count + 2), axis=axis)
        forward, backward = part
        return forward * before + backward * after

    for axis in (0, 1):
        smell = 0.5 * smell + shifted(smell, axis, (0.25, 0.25))
    for axis in (0, 1):
        go = jnp.clip(wind[axis] * PUFF_STEPS / CELL, -1.0, 1.0)
        part = (jnp.maximum(go, 0.0), jnp.maximum(-go, 0.0))
        smell = (1.0 - jnp.abs(go)) * smell + shifted(smell, axis, part)
    return smell


def maps(cfg, world, sky):
    """(S//4, S//4, 6) strengths 0..1 in the order of layout.SMELL_SENSES."""
    size = cfg.size // CELL
    c, things, land = world.creatures, world.objects, world.land
    empty = jnp.zeros((size, size, 6))

    at = jnp.minimum(c.pos // CELL, size - 1)
    source = empty.at[at[:, 0], at[:, 1], species_of(cfg)].add(
        jnp.where(c.alive, body_size(cfg, c), 0.0))
    at = jnp.minimum(things.pos // CELL, size - 1)
    source = source.at[at[:, 0], at[:, 1], MEAT_SMELL].add(
        jnp.where(things.alive, things.energy * things.digestible, 0.0) / MEAT_PER_UNIT)
    source = source.at[:, :, SMOKE].set(_cells(land.fire))
    source = source.at[:, :, BERRIES].set(_cells(land.fruit) / (cfg.fruit_max * CELL))

    puff = total = source
    for _ in range(PUFFS):
        puff = FADE * _drift(puff, sky.wind)
        total = total + puff
    return total / (1.0 + total)
