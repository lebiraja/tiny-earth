"""Holding, passing on and eating things, and what a creature can tell about them."""
import jax.numpy as jnp
import numpy as np

from .slots import claim, crumble, underfoot

CARRY = 25.0                # kg an adult human can hold
MOSTLY_FOOD = 0.5           # above this digestible share, an eaten thing leaves nothing worth keeping
EMPTY = 1e-3                # E


def strength(cfg, creatures):
    """Adult human = 1. Grows with the cross section of the body, so with flesh to the power 2/3."""
    def each(value):
        return np.concatenate([np.full(s.slots, value(s), np.float32) for s in cfg.species])
    size = jnp.maximum(creatures.flesh, 0.0) / each(lambda s: s.flesh)
    return each(lambda s: s.strength) * size ** (2 / 3)


def carry_limit(cfg, creatures):
    return CARRY * strength(cfg, creatures)


def pick_up(cfg, world, mask, key):
    """Take the object underfoot, if hands are empty and it is not too heavy."""
    objects, creatures = world.objects, world.creatures
    target = underfoot(cfg, world)
    able = mask & creatures.alive & (creatures.held < 0) & (target >= 0) \
        & (objects.mass[target] <= carry_limit(cfg, creatures))
    takes = claim(target, able, objects.alive.shape[0], key)
    return _hand_over(world, jnp.where(takes, target, -1), jnp.arange(mask.shape[0]))


def drop(cfg, world, mask):
    """Put down what is held. It stays on the creature's cell."""
    objects, creatures = world.objects, world.creatures
    drops = mask & creatures.alive & (creatures.held >= 0)
    at = jnp.where(drops, creatures.held, objects.alive.shape[0])
    return world.replace(
        objects=objects.replace(holder=objects.holder.at[at].set(-1, mode="drop"),
                                pos=objects.pos.at[at].set(creatures.pos, mode="drop")),
        creatures=creatures.replace(held=jnp.where(drops, -1, creatures.held)))


def give(cfg, world, mask, receiver_slot, key):
    """Pass the held object to a creature with empty hands that can carry it. The caller checks distance."""
    creatures = world.creatures
    people = jnp.arange(mask.shape[0])
    able = mask & creatures.alive & (creatures.held >= 0) & (receiver_slot >= 0) & (receiver_slot != people) \
        & creatures.alive[receiver_slot] & (creatures.held[receiver_slot] < 0) \
        & (world.objects.mass[creatures.held] <= carry_limit(cfg, creatures)[receiver_slot])
    gives = claim(receiver_slot, able, mask.shape[0], key)
    given = jnp.where(gives, creatures.held, -1)
    world = world.replace(creatures=creatures.replace(held=jnp.where(gives, -1, creatures.held)))
    return _hand_over(world, given, receiver_slot)


def _hand_over(world, slots, receivers):
    """Put object slots[i] into the hands of creature receivers[i]. Slot -1 does nothing."""
    objects, creatures = world.objects, world.creatures
    at = jnp.where(slots >= 0, slots, objects.alive.shape[0])
    who = jnp.where(slots >= 0, receivers, creatures.alive.shape[0])
    return world.replace(
        objects=objects.replace(holder=objects.holder.at[at].set(receivers, mode="drop"),
                                pos=objects.pos.at[at].set(creatures.pos[receivers], mode="drop")),
        creatures=creatures.replace(held=creatures.held.at[who].set(slots, mode="drop")))


def eat(cfg, world, mask, slots, want):
    """Take up to `want` E from the objects in these slots. Those who eat the same one share by what they asked.

    Returns (world, got, digestible share of it). `got` has left the object, useful or not."""
    objects = world.objects
    size = objects.alive.shape[0]
    eats = mask & world.creatures.alive & (slots >= 0) & objects.alive[slots]
    asked = jnp.where(eats, jnp.maximum(want, 0.0), 0.0)
    at = jnp.where(eats, slots, size)
    total = jnp.zeros(size).at[at].add(asked, mode="drop")
    given = jnp.minimum(total, objects.energy)
    got = jnp.where(eats, asked * (given / jnp.maximum(total, 1e-9))[slots], 0.0)

    left = objects.energy - given
    # Only the edible part of a thing gets lighter: a hide handle can be eaten off an axe, the stone stays.
    eaten = given / jnp.maximum(objects.energy, 1e-9) * objects.digestible
    finished = (given > 0) & (left < EMPTY) & (objects.digestible > MOSTLY_FOOD)
    share = jnp.where(eats, objects.digestible[slots], 0.0)
    world = world.replace(objects=objects.replace(energy=left, mass=objects.mass * (1 - eaten)))
    return crumble(world, finished), got, share


def senses(objects, slots):
    """(N, 8) in layout.OBJECT_SENSES order, about 0..1. All zero where the slot is -1."""
    food = objects.energy * objects.digestible
    columns = jnp.stack([
        objects.mass / (objects.mass + 2), jnp.minimum(objects.length / 2, 1), objects.hardness,
        objects.sharpness, objects.flexibility, food / (food + 2), objects.wetness, objects.burnability,
    ], axis=-1)
    return jnp.where((slots >= 0)[:, None], columns[slots], 0.0)
