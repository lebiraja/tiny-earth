"""Hand actions that can reach another creature: hitting, giving, mating."""
import jax
import jax.numpy as jnp

from ..things import materials, objects
from ..things.slots import choose, claim
from ..world import plants
from . import birth
from .body import body_size, capacity, distances, others, per_slot, species_of, years

TOUCH = 1.5                  # cells. Reaches the eight cells around, corners included
AHEAD = 0.7                  # cosine: within 45 degrees of where the creature faces
FIST_DAMAGE = 0.1            # injury that one blow of an adult human fist does to a body of NORMAL_FLESH
NORMAL_FLESH = 50.0          # E
EDGE = 2.0                   # a perfectly sharp edge does 1 + EDGE times the damage
HIT_COST = 0.01              # E per blow of an adult
TOOL_WEAR = 0.002            # per unit of force on a body
TREE = 1.0                   # E of standing wood that is worth hitting
WOOD_PER_KG = 5.0            # E
SMALLEST_PIECE = 0.25        # E. Splinters below this are litter
MILK_GULP = 0.5              # E
MILK_WATER = 0.1             # share of a body's water that comes with 1 E of milk
MOTHER_WATER = 0.2           # a mother gives no water below this
MATING_RESERVE = 0.4         # share of the store both need


def _facing(creatures, apart):
    """(N, N) cosine between where the row creature faces and where the column one is. Same cell = 1."""
    toward = (creatures.pos[None, :, :] - creatures.pos[:, None, :]).astype(jnp.float32)
    angle = creatures.heading[:, None] * (jnp.pi / 4)
    forward = -jnp.cos(angle) * toward[..., 0] + jnp.sin(angle) * toward[..., 1]
    return jnp.where(apart > 0, forward / jnp.maximum(apart, 1.0), 1.0)


def _lowest(score):
    """Column with the lowest score in each row, -1 where every score is infinite."""
    return jnp.where(jnp.isfinite(score.min(axis=1)), score.argmin(axis=1), -1).astype(jnp.int32)


def hit(cfg, world, mask, key):
    """Hit a creature ahead, else the thing underfoot, else the tree here.

    Returns (world, made, attacked, gain): id of the worst attacker per slot, and damage done or wood won.
    """
    luck_key, swing_key, strike_key, piece_key = jax.random.split(key, 4)
    c = world.creatures
    n = c.alive.shape[0]
    factor, sharpness, reach = objects.weapon(world.objects, c.held)
    blow = objects.strength(cfg, c) * (1.0 - 0.5 * c.tired) * factor

    # The small random part only decides between creatures at the same distance.
    apart = distances(c.pos)
    near = others(c.alive) & (apart <= TOUCH * reach[:, None]) & (_facing(c, apart) > AHEAD)
    luck = 0.3 * jax.random.uniform(luck_key, (n,))
    victim = _lowest(jnp.where(near, apart + luck[None, :], jnp.inf))
    lands = mask & (victim >= 0)
    swing = jax.random.uniform(swing_key, (n,), minval=0.5, maxval=1.5)
    softness = (NORMAL_FLESH / jnp.maximum(c.flesh, 1.0)) ** (2 / 3)
    damage = jnp.where(lands, FIST_DAMAGE * blow * (1.0 + EDGE * sharpness) * swing * softness[victim], 0.0)

    at = jnp.where(lands, victim, n)                        # out of range, so "drop" skips it
    worst = jnp.zeros(n).at[at].max(damage, mode="drop")
    is_worst = lands & (damage > 0) & (damage == worst[victim])
    attacked = jnp.full(n, -1, jnp.int32).at[jnp.where(is_worst, victim, n)].max(c.id, mode="drop")

    paid = jnp.where(mask, jnp.minimum(c.energy, HIT_COST * body_size(cfg, c)), 0.0)
    world = world.replace(
        creatures=c.replace(injury=jnp.clip(c.injury.at[at].add(damage, mode="drop"), 0.0, 1.0),
                            energy=c.energy - paid),
        objects=objects.wear_tool(world.objects, c.held, jnp.where(lands, TOOL_WEAR * blow, 0.0)),
        books=world.books.replace(heat=world.books.heat + paid.sum()))

    thing = objects.underfoot(cfg, world)
    strikes = mask & ~lands & (thing >= 0)
    world, made = objects.strike(cfg, world, strikes, thing, blow, strike_key)

    fells = mask & ~lands & ~strikes & (world.land.tree[c.pos[:, 0], c.pos[:, 1]] > TREE)
    force = jnp.where(fells, blow * (1.0 + EDGE * sharpness), 0.0)
    land, wood = plants.fell(cfg, world.land, c.pos, force)
    tools = objects.wear_tool(world.objects, c.held, jnp.where(fells, TOOL_WEAR * blow, 0.0))
    world = _drop_wood(cfg, world.replace(land=land, objects=tools), wood, piece_key)
    return world, made, attacked, damage + wood


def _drop_wood(cfg, world, wood, key):
    """Wood (N,) E broken off at each creature's cell becomes pieces, or litter if small or without room."""
    c = world.creatures
    who, real = choose(wood > SMALLEST_PIECE, cfg.max_new_objects, key)
    rows = materials.make_row(materials.WOOD, wood[who] / WOOD_PER_KG, wood[who], pos=c.pos[who])
    things, next_id, slots = objects.add(cfg, world.objects, world.next_object, real, rows, world.step)
    placed = jnp.zeros_like(wood).at[who].add(jnp.where(slots >= 0, wood[who], 0.0))
    return world.replace(objects=things, next_object=next_id,
                         land=plants.add_litter(cfg, world.land, c.pos, wood - placed))


def give(cfg, world, mask, key):
    """Pass on what is held, or milk with empty hands, to the creature ahead or else the nearest in touch."""
    luck_key, pass_key = jax.random.split(key)
    c = world.creatures
    n = c.alive.shape[0]
    apart = distances(c.pos)
    score = apart - 2.0 * (_facing(c, apart) > AHEAD) + 0.3 * jax.random.uniform(luck_key, (n,))[None, :]
    receiver = _lowest(jnp.where(others(c.alive) & (apart <= TOUCH), score, jnp.inf))
    empty = c.held < 0
    world = objects.give(cfg, world, mask & ~empty, receiver, pass_key)

    nurses = mask & empty & (receiver >= 0)
    milk = jnp.where(nurses, jnp.minimum(c.milk, MILK_GULP), 0.0)
    milk, milk_in = _share_out(milk, receiver, capacity(cfg, c) - c.energy)
    water = jnp.minimum(milk * MILK_WATER, jnp.maximum(0.0, c.water - MOTHER_WATER))
    water, water_in = _share_out(water, receiver, 1.0 - c.water)
    c = world.creatures
    return world.replace(creatures=c.replace(
        milk=c.milk - milk, energy=c.energy + milk_in, water=c.water - water + water_in))


def _share_out(offered, receiver, room):
    """Cut offers down in proportion until each receiver has room. Returns (given, received)."""
    n = offered.shape[0]
    at = jnp.where(receiver >= 0, receiver, n)
    total = jnp.zeros(n).at[at].add(offered, mode="drop")
    fits = jnp.clip(jnp.maximum(room, 0.0) / jnp.maximum(total, 1e-9), 0.0, 1.0)
    given = jnp.where(receiver >= 0, offered * fits[receiver], 0.0)
    return given, jnp.zeros(n).at[at].add(given, mode="drop")


def mate(cfg, world, mask, key):
    """Two adults of one species and opposite sex, in touch, who both chose it. A mother may conceive."""
    order_key, claim_key, child_key = jax.random.split(key, 3)
    c, kind = world.creatures, species_of(cfg)
    n = c.alive.shape[0]
    age = years(cfg, c)
    ready = mask & c.alive & (age >= per_slot(cfg, "adult_years")) & (age < per_slot(cfg, "old_years")) \
        & (c.energy >= MATING_RESERVE * capacity(cfg, c))
    mothers = ready & c.female & (c.pregnant == 0)
    fathers = ready & ~c.female
    couple = mothers[:, None] & fathers[None, :] & (kind[:, None] == kind[None, :]) \
        & (distances(c.pos) <= TOUCH)
    # A different random order of the males for each female, from 2N random numbers.
    luck = jax.random.uniform(order_key, (2, n))
    father = _lowest(jnp.where(couple, (luck[0][:, None] + luck[1][None, :]) % 1.0, jnp.inf))
    conceives = claim(father, mothers & (father >= 0), n, claim_key)
    return birth.conceive(cfg, world, conceives, father, child_key)
