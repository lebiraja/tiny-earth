"""What each creature perceives: 230 numbers of about -1..1, in the order of layout.SENSES.

Sight looks at fixed cells around the creature, sums them up per compass direction and ring, then
turns the result so that direction 0 is where the creature faces.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..layout import DRIVES, NOTHING, SLEEP, SOUNDS, STAY
from ..things import objects
from ..world import fire
from .body import (BODY_HEAT, all_traits, body_size, capacity, distances, milk_store, others,
                   per_slot, species_of, years)
from .smell import BERRIES, CELL, MEAT_SMELL

NEAR, FAR = 2, 8             # outer edges of the two rings, cells
COMPANY_RANGE = 8.0          # cells within which single creatures are noticed
HEARING_RANGE = 12.0
NIGHT_SIGHT = 0.15           # share of daylight vision left in full darkness
N_AVERAGED = 5               # sight channels grass..slope are averages, fire..human are sums
SLOPE, FIRE = 4, 5           # places in layout.SIGHT_CHANNELS


def _rings():
    """Cells that can be seen, and how much each counts in each direction and ring."""
    span = range(-FAR, FAR + 1)
    offsets = np.array([(r, c) for r in span for c in span if (r, c) != (0, 0)], np.int32)
    away = np.hypot(offsets[:, 0], offsets[:, 1])
    ring = (np.abs(offsets).max(axis=1) > NEAR).astype(int)
    clockwise = np.arctan2(offsets[:, 1], -offsets[:, 0])              # 0 = north
    direction = np.round(clockwise / (np.pi / 4)).astype(int) % 8
    weight = np.zeros((len(offsets), 8, 2), np.float32)
    weight[np.arange(len(offsets)), direction, ring] = 1.0 / away
    average = weight / weight.sum(axis=0)
    # Near and far both reach 1 for one thing at the inner edge of the ring.
    total = weight * np.array([1.0, NEAR + 1.0], np.float32)
    return offsets, away.astype(np.float32), average, total


OFFSETS, AWAY, AVERAGE, TOTAL = _rings()


def observe(cfg, world, sky, smell):
    """(N, N_SENSES). Zero for empty slots."""
    c = world.creatures
    apart, pairs = distances(c.pos), others(c.alive)
    x = jnp.concatenate([
        _sight(cfg, world, sky),
        _body(cfg, world, sky),
        objects.senses(world.objects, c.held),
        objects.senses(world.objects, objects.underfoot(cfg, world)),
        _neighbours(cfg, world, apart, pairs),
        _hearing(c, apart, pairs),
        _smelling(cfg, c, smell),
    ], axis=-1)
    return jnp.where(c.alive[:, None], jnp.clip(x, -1.0, 1.0), 0.0)


def _wet(depth):
    """Standing water in metres as 0..1. A few centimetres already show."""
    return depth / (depth + 0.1)


def _sight(cfg, world, sky):
    c, land, things = world.creatures, world.land, world.objects
    moving_things = jnp.zeros((cfg.size, cfg.size, 4))
    moving_things = moving_things.at[things.pos[:, 0], things.pos[:, 1], 0].add(
        jnp.where(things.alive & (things.holder < 0), 1.0, 0.0))
    moving_things = moving_things.at[c.pos[:, 0], c.pos[:, 1], 1 + species_of(cfg)].add(
        jnp.where(c.alive, body_size(cfg, c), 0.0))
    ground = jnp.stack([land.grass / cfg.grass_max, land.fruit / cfg.fruit_max,
                        land.tree / cfg.tree_max, _wet(sky.water), sky.height, land.fire], axis=-1)
    channels = jnp.concatenate([ground, moving_things], axis=-1)       # (S, S, 10)

    cells = c.pos[:, None, :] + OFFSETS                                # (N, cells, 2)
    inside = ((cells >= 0) & (cells < cfg.size)).all(-1)
    cells = jnp.clip(cells, 0, cfg.size - 1)
    seen = channels[cells[..., 0], cells[..., 1]]                      # (N, cells, 10)
    own_height = sky.height[c.pos[:, 0], c.pos[:, 1]]
    climb = jnp.tanh((seen[..., SLOPE] - own_height[:, None]) / AWAY)  # metres up per cell
    seen = seen.at[..., SLOPE].set(climb) * inside[..., None]

    pooled = jnp.concatenate([
        jnp.einsum("ncf,cdr->ndrf", seen[..., :N_AVERAGED], AVERAGE),
        jnp.einsum("ncf,cdr->ndrf", seen[..., N_AVERAGED:], TOTAL)], axis=-1)   # (N, 8, 2, 10)
    light = NIGHT_SIGHT + (1.0 - NIGHT_SIGHT) * sky.light[c.pos[:, 0], c.pos[:, 1]]
    light = jnp.where(jnp.arange(10) == FIRE, 1.0, light[:, None])     # fire shows in the dark
    vision = light * all_traits(world, "sight")[:, None]
    pooled = pooled * vision[:, None, None, :]
    pooled = jnp.concatenate([pooled[..., :N_AVERAGED], jnp.tanh(pooled[..., N_AVERAGED:])], axis=-1)

    compass = (c.heading[:, None] + jnp.arange(8)) % 8
    turned = jnp.take_along_axis(pooled, compass[:, :, None, None], axis=1)
    return turned.reshape(turned.shape[0], -1)


def _body(cfg, world, sky):
    c, land = world.creatures, world.land
    here = (c.pos[:, 0], c.pos[:, 1])
    air = sky.air[here] + fire.warmth(cfg, land)[here]
    pregnancy = per_slot(cfg, "pregnancy_years") * cfg.steps_per_year
    carrying = jnp.where(c.pregnant > 0, 1.0 - 0.5 * c.pregnant / pregnancy, 0.0)
    wishes = jnp.stack([all_traits(world, f"feels: {d}") for d in DRIVES], axis=-1)
    felt = jnp.tanh(5.0 * (c.feeling * wishes).sum(-1))
    return jnp.stack([
        land.grass[here] / cfg.grass_max, land.fruit[here] / cfg.fruit_max,
        land.tree[here] / cfg.tree_max, _wet(sky.water[here]), land.fire[here], sky.light[here],
        jnp.tanh((air - 20.0) / 15.0), sky.rain[here],
        c.energy / capacity(cfg, c), c.water, (c.warmth - BODY_HEAT) / 5.0, c.tired, c.injury,
        c.illness, years(cfg, c) / per_slot(cfg, "old_years"), c.female.astype(jnp.float32),
        carrying, c.milk / milk_store(cfg), (c.held >= 0).astype(jnp.float32),
        (c.move == SLEEP).astype(jnp.float32), felt, jnp.ones_like(felt),
    ], axis=-1)


def kinship(creatures, one, two):
    """0.5 for parent and child or full siblings, 0.25 for half siblings, else 0. From recorded parents."""
    c = creatures
    same_mother = (c.mother[one] == c.mother[two]) & (c.mother[one] >= 0)
    same_father = (c.father[one] == c.father[two]) & (c.father[one] >= 0)
    parent = (c.mother[one] == c.id[two]) | (c.father[one] == c.id[two]) \
        | (c.mother[two] == c.id[one]) | (c.father[two] == c.id[one])
    return jnp.where(parent, 0.5, 0.25 * same_mother + 0.25 * same_father)


def _neighbours(cfg, world, apart, pairs):
    """The two nearest creatures, (N, 2 * 10)."""
    c, kind = world.creatures, jnp.asarray(species_of(cfg))
    # Whole-cell distances often tie. A number from the id breaks ties, so slot order does not.
    tie = (c.id * 7919 % 101) * 1e-3
    score = jnp.where(pairs & (apart <= COMPANY_RANGE), apart + tie, jnp.inf)
    closeness, who = jax.lax.top_k(-score, 2)                          # (N, 2)
    found = jnp.isfinite(closeness)
    me = jnp.arange(who.shape[0])[:, None]

    away = apart[me, who]
    toward = (c.pos[who] - c.pos[:, None, :]) / jnp.maximum(away, 1.0)[..., None]
    angle = c.heading[:, None] * (jnp.pi / 4)
    ahead = -jnp.cos(angle) * toward[..., 0] + jnp.sin(angle) * toward[..., 1]
    right = jnp.sin(angle) * toward[..., 0] + jnp.cos(angle) * toward[..., 1]

    held, move = c.held[who], c.move[who]
    look = jnp.stack([
        ahead, right, 1.0 - away / (COMPANY_RANGE + 1.0), body_size(cfg, c)[who] / 1.5,
        2.0 * kinship(c, me, who), kind[who] == kind[me],
        (move != STAY) & (move != SLEEP), c.hand[who] != NOTHING, held >= 0,
        jnp.where(held >= 0, world.objects.sharpness[jnp.maximum(held, 0)], 0.0),
    ], axis=-1)
    return jnp.where(found[..., None], look, 0.0).reshape(who.shape[0], -1)


def _hearing(creatures, apart, pairs):
    """Loudness of each tone, (N, 4). A tone was made in the last step."""
    tones = jax.nn.one_hot(creatures.sound, len(SOUNDS))[:, 1:]
    loudness = jnp.where(pairs, jnp.maximum(0.0, 1.0 - apart / HEARING_RANGE), 0.0)
    return jnp.tanh(loudness @ tones)


def _smelling(cfg, creatures, smell):
    """Six smells here, and which way the smell of food grows: ahead and right, (N, 8)."""
    size = smell.shape[0]
    at = jnp.minimum(creatures.pos // CELL, size - 1)
    row, column = at[:, 0], at[:, 1]
    wide = jnp.pad(smell, ((1, 1), (1, 1), (0, 0)), mode="edge")
    south = wide[row + 2, column + 1] - wide[row, column + 1]
    east = wide[row + 1, column + 2] - wide[row + 1, column]

    # Food = meat and other species for a meat gut, berries for a fruit gut.
    meat, kind = per_slot(cfg, "meat_gut"), species_of(cfg)
    taste = np.zeros((len(kind), smell.shape[-1]), np.float32)
    taste[:, :len(cfg.species)] = meat[:, None] * (kind[:, None] != np.arange(len(cfg.species)))
    taste[:, MEAT_SMELL] = meat
    taste[:, BERRIES] = per_slot(cfg, "fruit_gut")
    south, east = (south * taste).sum(-1), (east * taste).sum(-1)

    angle = creatures.heading * (jnp.pi / 4)
    ahead = -jnp.cos(angle) * south + jnp.sin(angle) * east
    right = jnp.sin(angle) * south + jnp.cos(angle) * east
    return jnp.concatenate([smell[row, column],
                            jnp.tanh(3.0 * jnp.stack([ahead, right], axis=-1))], axis=-1)
