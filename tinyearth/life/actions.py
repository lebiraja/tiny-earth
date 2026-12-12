"""What creatures do in one step: walk first, then use their hands.

Each kind of hand action is one batched rule over all creatures. The kinds run one after another;
within a kind everybody acts at once, and chance or sharing settles conflicts.
"""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..layout import (BACK, DRINK, DROP, EAT, FORWARD, GIVE, HEADINGS, HIT, JOIN, LEFT, MATE, NOTHING,
                      PICK_UP, RIGHT, RUB, SLEEP)
from ..things import objects
from ..world import climate, plants
from . import contact
from .body import CAUGHT, body_size, capacity, per_slot

COLLAPSE = 1.0               # tiredness that forces sleep
WAKE = 0.8                   # a collapsed creature sleeps until it is below this
CLIMB_MAX, DROP_MAX = 1.5, 3.0   # metres between neighbouring cells
WADE, TOO_DEEP = 0.4, 1.2    # metres of water
CLIMB_COST = 2.0             # extra cost per metre up, as share of a flat step
WADE_COST = 1.0              # extra cost in deep water
FOOD = 0.05                  # E the gut can reach, below this a thing or plant is not worth a bite
RAW_RISK = 0.05              # chance per bite of completely raw meat to fall ill
WATER_RISK = 0.001           # chance per drinking step

AROUND = np.array(((0, 0),) + HEADINGS, np.int32)


class ActionLog(NamedTuple):
    """The fields of state.StepLog that come from actions."""
    attacked: Any            # (N,) int32
    used: Any                # (N,) int32
    used_gain: Any           # (N,) float32
    made: Any                # (K,) int32
    made_by: Any             # (K,) int32
    made_parents: Any        # (K, 2) int32
    made_props: Any          # (K, 10) float32


def apply(cfg, world, sky, actions, key):
    """Carry out everybody's choices. Returns (world, ActionLog)."""
    k = jax.random.split(key, 9)
    world = _choose(world, actions)
    world = _walk(cfg, world, sky, k[0])
    c = world.creatures
    hand, in_hand = c.hand, c.held
    tool = jnp.where(in_hand >= 0, world.objects.id[in_hand], -1)

    world, eaten = _eat(cfg, world, hand == EAT, k[1])
    world = _drink(cfg, world, sky, hand == DRINK, k[2])
    world = objects.pick_up(cfg, world, hand == PICK_UP, k[3])
    world = objects.drop(cfg, world, hand == DROP)
    world, joined = objects.join(cfg, world, hand == JOIN, k[4])
    world = objects.rub(cfg, world, hand == RUB, k[5])
    world, broken, attacked, struck = contact.hit(cfg, world, hand == HIT, k[6])
    world = contact.give(cfg, world, hand == GIVE, k[7])
    world = contact.mate(cfg, world, hand == MATE, k[8])

    used = (hand == EAT) | (hand == HIT) | (hand == RUB)
    made = objects.merge_made(joined, broken)
    return world, ActionLog(
        attacked=attacked, used=jnp.where(used, tool, -1),
        used_gain=jnp.where(tool >= 0, eaten + struck, 0.0),
        made=made.ids, made_by=made.by, made_parents=made.parents, made_props=made.props)


def _choose(world, actions):
    """Write the choices into the creatures. The exhausted fall asleep, and sleepers do nothing else."""
    c = world.creatures
    exhausted = (c.tired >= COLLAPSE) | ((c.move == SLEEP) & (c.tired > WAKE))
    move = jnp.where(exhausted, SLEEP, actions.move)
    awake = c.alive & (move != SLEEP)
    return world.replace(creatures=c.replace(
        move=jnp.where(c.alive, move, 0).astype(jnp.int32),
        hand=jnp.where(awake, actions.hand, NOTHING).astype(jnp.int32),
        sound=jnp.where(awake, actions.sound, 0).astype(jnp.int32)))


def _walk(cfg, world, sky, key):
    """Left and right turn by an eighth, forward and back go one cell."""
    c = world.creatures
    heading = (c.heading + (c.move == RIGHT) - (c.move == LEFT)) % 8
    go = (c.move == FORWARD).astype(jnp.int32) - (c.move == BACK).astype(jnp.int32)
    goal = c.pos + jnp.asarray(HEADINGS, jnp.int32)[heading] * go[:, None]
    inside = ((goal >= 0) & (goal < cfg.size)).all(-1)
    goal = jnp.clip(goal, 0, cfg.size - 1)

    here, there = (c.pos[:, 0], c.pos[:, 1]), (goal[:, 0], goal[:, 1])
    climb = sky.height[there] - sky.height[here]
    depth = sky.water[there]
    # Somebody caught by a flood can still move to shallower water.
    blocked = ~inside | (climb > CLIMB_MAX) | (climb < -DROP_MAX) \
        | ((depth > TOO_DEEP) & (depth >= sky.water[here]))
    tries = c.alive & (go != 0) & ~blocked
    wading = depth > WADE
    stuck = wading & jax.random.bernoulli(key, 0.5, wading.shape)

    load = jnp.where(c.held >= 0, world.objects.mass[c.held], 0.0) \
        / jnp.maximum(objects.carry_limit(cfg, c), 1e-3)
    length = jnp.where(heading % 2 == 1, np.sqrt(2.0), 1.0)
    cost = cfg.move_cost * body_size(cfg, c) * length \
        * (1.0 + CLIMB_COST * jnp.maximum(climb, 0.0) + WADE_COST * wading + jnp.minimum(load, 2.0))
    paid = jnp.where(tries, jnp.minimum(c.energy, cost), 0.0)
    return world.replace(
        creatures=c.replace(heading=jnp.where(c.alive, heading, c.heading).astype(jnp.int32),
                            pos=jnp.where((tries & ~stuck)[:, None], goal, c.pos).astype(jnp.int32),
                            energy=c.energy - paid),
        books=world.books.replace(heat=world.books.heat + paid.sum()))


def _food_here(world):
    """The loose object on each creature's cell with the most food in it, -1 for none."""
    things, c = world.objects, world.creatures
    food = jnp.where(things.alive & (things.holder < 0), things.energy * things.digestible, 0.0)
    here = (c.pos[:, None, :] == things.pos[None, :, :]).all(-1)
    food = jnp.where(here, food[None, :], 0.0)
    return jnp.where(food.max(axis=1) > FOOD, food.argmax(axis=1), -1)


def _eat(cfg, world, mask, key):
    """One bite: food in the hand, else food on the ground, else berries, else grass.

    Returns (world, E gained). What the gut cannot use falls as litter.
    """
    c, things = world.creatures, world.objects
    here = (c.pos[:, 0], c.pos[:, 1])
    meat_gut, fruit_gut, grass_gut = (per_slot(cfg, f) for f in ("meat_gut", "fruit_gut", "grass_gut"))
    size = body_size(cfg, c)
    bite = cfg.bite * size ** 0.75
    room = jnp.maximum(0.0, capacity(cfg, c) - c.energy)

    def want(who, share):
        """No more than a bite, and no more than fits in the reserve after digestion."""
        return jnp.where(who, jnp.minimum(bite, room / jnp.maximum(share, 1e-3)), 0.0)

    # A gut that gets more out of grass passes over meat.
    held_food = (c.held >= 0) & (things.energy[c.held] * things.digestible[c.held] > FOOD)
    meat = jnp.where(held_food, c.held, _food_here(world))
    meat = jnp.where(meat_gut > grass_gut, meat, -1)
    eats_meat = mask & (meat >= 0)
    eats_fruit = mask & ~eats_meat & (world.land.fruit[here] > FOOD)
    eats_grass = mask & ~eats_meat & ~eats_fruit

    share = things.digestible[meat] * meat_gut
    world, got_meat, reachable = objects.eat(cfg, world, eats_meat, meat, want(eats_meat, share))
    land, got_grass, got_fruit = plants.graze(cfg, world.land, c.pos, want(eats_grass, grass_gut),
                                              want(eats_fruit, fruit_gut))
    gain = got_meat * reachable * meat_gut + got_grass * grass_gut + got_fruit * fruit_gut
    waste = got_meat + got_grass + got_fruit - gain

    risk = RAW_RISK * (1.0 - reachable) * (1.0 - meat_gut) * (got_meat > 0)
    ill = jax.random.bernoulli(key, risk)
    c = world.creatures
    world = world.replace(
        land=plants.add_litter(cfg, land, c.pos, waste),
        creatures=c.replace(energy=c.energy + gain,
                            illness=jnp.where(ill, jnp.maximum(c.illness, CAUGHT), c.illness)))
    return world, gain


def _drink(cfg, world, sky, mask, key):
    """Drink from the deepest water on the own or a neighbouring cell."""
    c = world.creatures
    cells = c.pos[:, None, :] + AROUND
    inside = ((cells >= 0) & (cells < cfg.size)).all(-1)
    cells = jnp.clip(cells, 0, cfg.size - 1)
    depth = jnp.where(inside, sky.water[cells[..., 0], cells[..., 1]], 0.0)
    best = depth.argmax(axis=1)
    source = jnp.take_along_axis(cells, best[:, None, None], axis=1)[:, 0]
    wet = mask & (depth.max(axis=1) > 0.0)
    want = jnp.where(wet, jnp.minimum(cfg.drink, 1.0 - c.water), 0.0) * climate.WATER_PER_BODY
    state, got = climate.drink(cfg, world.climate, source, want)
    ill = (got > 0) & jax.random.bernoulli(key, WATER_RISK, got.shape)
    return world.replace(climate=state, creatures=c.replace(
        water=c.water + got / climate.WATER_PER_BODY,
        illness=jnp.where(ill, jnp.maximum(c.illness, CAUGHT), c.illness)))
