"""Changing things: striking, joining and rubbing. Results follow from the numbers of the parts.

Force is measured in blows of an adult human fist. All equations are explained in docs/physics-things.md.
"""
import jax
import jax.numpy as jnp

from ..world import fire
from . import materials
from .handling import carry_limit
from .slots import (add, choose, claim, describe, erase, merge_made, no_made, number, read, underfoot,
                    write)

ARM = 1.5                   # kg of arm that moves with every blow
ARM_LENGTH = 0.7            # metres
FIST_HARDNESS, FIST_SHARPNESS = 0.2, 0.05
CELL = 2.0                  # metres
SMALLEST = 0.05             # kg, lighter things do not split
LONGEST = 4.0               # metres
WEAR_PER_FORCE = 0.004
SPARKS = 0.1                # chance per rub of two perfectly hard, dry, burnable things


def weapon(objects, held):
    """(force factor, sharpness, reach in cells) of what is in the hand; a bare fist when held is -1."""
    armed = held >= 0
    mass, length = objects.mass[held], jnp.minimum(objects.length[held], 2.0)
    hardness, limp = objects.hardness[held], objects.flexibility[held]
    swing = jnp.sqrt((ARM + mass) / ARM * (ARM_LENGTH + length) / ARM_LENGTH)
    force = swing * (0.3 + 0.7 * hardness) / (0.3 + 0.7 * FIST_HARDNESS) * (1 - 0.6 * limp)
    return (jnp.where(armed, force, 1.0),
            jnp.where(armed, objects.sharpness[held], FIST_SHARPNESS),
            jnp.where(armed, 1 + length / CELL, 1.0))


def toughness(objects, slots, sharpness):
    """The force that splits these objects when hit with an edge this sharp."""
    hardness = objects.hardness[slots]
    solid = 1 + 5 * hardness * (1 - 0.75 * objects.brittleness[slots]) + 4 * objects.flexibility[slots]
    # An edge helps against soft things. Against hard ones the blow itself has to do the work.
    cut = 1 - 0.8 * sharpness * (1 - hardness)
    return solid * cut * objects.mass[slots] ** 0.2 * (1 - 0.5 * objects.wear[slots])


def wear_tool(objects, held, amount):
    """Wear what is held by `amount` (N,), 0..1. Edges go blunt twice as fast as the whole wears out."""
    at = jnp.where(held >= 0, held, objects.alive.shape[0])
    amount = jnp.clip(amount, 0.0, 0.5)
    return objects.replace(
        wear=objects.wear.at[at].add(amount, mode="drop"),
        sharpness=objects.sharpness.at[at].multiply(1 - 2 * amount, mode="drop"))


def strike(cfg, world, mask, target_slot, force, key):
    """Hit loose objects with what is held, or with a fist. `force` is the full blow, weapon included.

    A target that gives way becomes a large and a small piece. Returns (world, made)."""
    objects, creatures = world.objects, world.creatures
    claim_key, luck_key, pick_key, share_key, edge_key, shuffle_key = jax.random.split(key, 6)
    size, people = objects.alive.shape[0], mask.shape[0]
    hits = mask & creatures.alive & (target_slot >= 0) & objects.alive[target_slot] \
        & (objects.holder[target_slot] < 0)
    first = claim(target_slot, hits, size, claim_key)
    _, sharpness, _ = weapon(objects, creatures.held)
    blow = force * jax.random.uniform(luck_key, (people,), minval=0.7, maxval=1.3)
    splits = first & (blow > toughness(objects, target_slot, sharpness)) \
        & (objects.mass[target_slot] > SMALLEST)
    who, splits = choose(splits, cfg.max_new_objects // 2, pick_key)

    slots, tools = target_slot[who], creatures.held[who]
    whole = read(objects, slots)
    count = who.shape[0]
    share = jax.random.uniform(share_key, (count,), minval=0.15, maxval=0.5)
    edge = whole["hardness"] * whole["brittleness"] \
        * jax.random.uniform(edge_key, (count,), minval=0.9, maxval=1.3)
    common = whole | dict(
        maker=creatures.id[who], parent_a=whole["id"],
        parent_b=jnp.where(tools >= 0, objects.id[tools], -1), depth=whole["depth"] + 1)
    small = common | _piece(whole, share) | dict(sharpness=jnp.clip(edge, 0, 1))
    large = common | _piece(whole, 1 - share) | dict(
        mass=whole["mass"] - small["mass"], energy=whole["energy"] - small["energy"],
        sharpness=jnp.clip(jnp.maximum(whole["sharpness"], 0.5 * edge), 0, 1))
    if cfg.shuffle_properties:
        small_key, large_key = jax.random.split(shuffle_key)
        small, large = _shuffled(small, small_key), _shuffled(large, large_key)

    # The tool wears before the split, while slots still mean what they meant at the blow.
    strain = objects.hardness[target_slot] * (0.3 + objects.brittleness[creatures.held]) \
        / (0.2 + objects.hardness[creatures.held])
    objects = wear_tool(objects, creatures.held, jnp.where(hits, WEAR_PER_FORCE * force * strain, 0.0))

    objects, next_id, small_slots = add(cfg, objects, world.next_object, splits, small, world.step)
    done = small_slots >= 0                                 # no room for a second piece: it stays whole
    ids, next_id = number(next_id, done)
    large_slots = jnp.where(done, slots, -1)
    objects = write(objects, large_slots, large | dict(id=ids, born=world.step))
    made = describe(objects, jnp.concatenate([small_slots, large_slots]))
    return world.replace(objects=objects, next_object=next_id), merge_made(no_made(cfg), made)


def _piece(whole, share):
    """Compact things shrink evenly, long ones break across. The exponent slides between the two."""
    across = 1 / 3 + 2 / 3 * jnp.clip(whole["length"] - 0.3, 0, 1)
    return dict(mass=whole["mass"] * share, energy=whole["energy"] * share,
                length=whole["length"] * share ** across)


def join(cfg, world, mask, key):
    """Tie the held object to the one underfoot. Returns (world, made).

    The more flexible and long the better binder is, the likelier it holds. If it fails, nothing changes."""
    creatures = world.creatures
    claim_key, luck_key, pick_key, shuffle_key = jax.random.split(key, 4)
    size, people = world.objects.alive.shape[0], mask.shape[0]
    other = underfoot(cfg, world)
    tries = claim(other, mask & creatures.alive & (creatures.held >= 0) & (other >= 0), size, claim_key)
    grip = jnp.maximum(_binding(world.objects, creatures.held), _binding(world.objects, other))
    holds = tries & (jax.random.uniform(luck_key, (people,)) < 0.9 * grip ** 2)
    who, holds = choose(holds, cfg.max_new_objects, pick_key)

    held = creatures.held[who]
    a, b = read(world.objects, held), read(world.objects, other[who])
    joined = _joined(a, b, grip[who]) | dict(maker=creatures.id[who], pos=creatures.pos[who])
    if cfg.shuffle_properties:
        joined = _shuffled(joined, shuffle_key)

    # The new object takes the slot of the held one, so joining always has room.
    used_up = jnp.zeros(size, bool).at[jnp.where(holds, other[who], size)].set(True, mode="drop")
    objects = erase(world.objects, used_up)
    ids, next_id = number(world.next_object, holds)
    slots = jnp.where(holds, held, -1)
    too_heavy = joined["mass"] > carry_limit(cfg, creatures)[who]
    objects = write(objects, slots, joined | dict(
        id=ids, born=world.step, holder=jnp.where(too_heavy, -1, who)))
    hands = creatures.held.at[jnp.where(holds & too_heavy, who, people)].set(-1, mode="drop")
    made = describe(objects, slots)
    return world.replace(objects=objects, next_object=next_id, creatures=creatures.replace(held=hands)), \
        merge_made(no_made(cfg), made)


def _binding(objects, slots):
    """0..1, how well something wraps around another thing: it must bend, and be at least half a metre long."""
    return objects.flexibility[slots] * jnp.clip(objects.length[slots] / 0.5, 0, 1)


def _joined(a, b, grip):
    """The numbers of two things tied side by side."""
    mass, energy = a["mass"] + b["mass"], a["energy"] + b["energy"]
    share = a["mass"] / jnp.maximum(mass, 1e-9)

    def mean(name):
        return share * a[name] + (1 - share) * b[name]

    def highest(name):
        return jnp.maximum(a[name], b[name])

    short, long = jnp.minimum(a["length"], b["length"]), highest("length")
    # Where they lie side by side the stiffer one decides; the rest of the long one stays as it was.
    long_bend = jnp.where(a["length"] >= b["length"], a["flexibility"], b["flexibility"])
    stiff_bend = jnp.minimum(a["flexibility"], b["flexibility"])
    overlap = short / jnp.maximum(long, 1e-9)
    useful = a["energy"] * a["digestible"] + b["energy"] * b["digestible"]
    return dict(
        parent_a=a["id"], parent_b=b["id"], depth=highest("depth") + 1,
        mass=mass, energy=energy, digestible=useful / jnp.maximum(energy, 1e-9),
        length=jnp.minimum(long + 0.5 * short, LONGEST),
        hardness=0.7 * highest("hardness") + 0.3 * mean("hardness"),
        brittleness=mean("brittleness"),
        sharpness=highest("sharpness") * (0.6 + 0.4 * grip),          # a loose edge turns away
        flexibility=(1 - overlap) * long_bend + overlap * stiff_bend,
        burnability=mean("burnability"), wetness=mean("wetness"),
        wear=jnp.minimum(mean("wear") + 0.3 * (1 - grip), 0.9),       # a poor knot starts partly worn
        origin=share[:, None] * a["origin"] + (1 - share[:, None]) * b["origin"])


def rub(cfg, world, mask, key):
    """Rub the held object against the one underfoot. Hard dry things may spark, dry fuel catches it."""
    objects, creatures = world.objects, world.creatures
    other = underfoot(cfg, world)
    rubs = mask & creatures.alive & (creatures.held >= 0) & (other >= 0)

    def both(values):
        return values[creatures.held], values[other]

    (hard_a, hard_b), (wet_a, wet_b) = both(objects.hardness), both(objects.wetness)
    fuel = jnp.maximum(*both(objects.burnability))
    chance = SPARKS * hard_a * hard_b * (1 - wet_a) * (1 - wet_b) * (0.3 + 0.7 * fuel)
    land = fire.ignite(cfg, world.land, creatures.pos, jnp.where(rubs, chance, 0.0), key)
    return world.replace(land=land, objects=wear_tool(objects, creatures.held, jnp.where(rubs, 0.002, 0.0)))


def _draw_table():
    """What the control condition draws from: each natural material whole and as a fresh splinter."""
    whole = jnp.asarray([[m.length, m.hardness, m.brittleness, m.sharpness, m.flexibility, m.burnability]
                         for m in materials.ALL])
    edge = whole[:, 1] * whole[:, 2] * 1.1
    return jnp.concatenate([whole, whole.at[:, 3].set(edge)])


def _shuffled(rows, key):
    """Control for invention: every property comes from a random material, each on its own, so acts no
    longer have predictable results. Mass, energy and food stay, so the books still close."""
    table, count = _draw_table(), rows["mass"].shape[0]
    pick = jax.random.randint(key, (count, table.shape[1]), 0, table.shape[0])
    drawn = jnp.take_along_axis(table, pick, axis=0)
    names = ("length", "hardness", "brittleness", "sharpness", "flexibility", "burnability")
    return rows | {name: drawn[:, i] for i, name in enumerate(names)}
