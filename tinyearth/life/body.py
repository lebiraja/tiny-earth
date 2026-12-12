"""What a body does by itself in one step: burn, stay warm, dry out, tire, heal, sicken, grow, age.

Equations and units are in docs/physics-life.md. Nothing here looks at which species a creature is,
only at the numbers of its species in Config.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..layout import (AGE, BACK, COLD, FORWARD, HEAT, ILLNESS, INJURY, N_DRIVES, SLEEP, STARVED,
                      THIRST)
from ..things import objects
from ..world import climate, fire
from . import genome

BODY_HEAT = 37.0             # degrees C
COMFORT = 24.0               # air this warm costs nothing, even without insulation
HOT = 34.0                   # air warmer than this heats a body without insulation
WORK_WARMTH = 4.0            # degrees added by moving
WIND_CHILL = 4.0             # degrees lost in a strong wind without shelter
RAIN_CHILL = 5.0
SHELTER_WARMTH = 4.0         # degrees a full shelter holds in
COVER_PER_KG = 6.0           # degrees kept by a kilogram of soft, flexible stuff
COVER_MAX = 9.0
SHIVER = 0.05                # extra burning per degree of cold, as share of resting burn
SHIVER_LIMIT = 15.0          # degrees of cold that shivering can make up for
SWEAT_LIMIT = 12.0           # degrees of heat that sweating can take away
SWEAT = 0.0002               # share of a body's water per degree and step
COLD_DEATH, HEAT_DEATH = 28.0, 42.0

SLEEP_BURN = 0.8             # resting burn while asleep
SLEEP_REST = 2.5             # how much faster sleep rests than waking tires
EYE_COST = 0.1               # E per day for normal eyesight
NEWBORN_SIZE = 0.06          # share of adult flesh at birth
GROWTH_PER_DAY = 0.25        # fastest growth, share of adult flesh
GROWTH_HEAT = 0.2            # E lost per E built
HEAL_PER_DAY = 0.1
HEAL_COST = 5.0              # E to heal a full injury of an adult
ILLNESS_PER_DAY = 2.0
IMMUNITY_PER_DAY = 0.3
CONTAGION = 0.002            # chance per step next to one fully ill creature
CAUGHT = 0.15                # illness right after infection
HARM_ILLNESS = 12.0          # how much two bad gene copies weaken defence and speed up ageing
HARM_AGEING = 20.0

INFANT_SHARE = 0.15          # of adult_years: age until which a mother makes milk
DEPENDENT_SHARE = 0.4        # of adult_years: age until which parents feel its distance
MILK_STORE = 0.1             # share of an adult's reserve
MILK_PER_DAY = 0.4           # share of adult burn
COMPANY_RANGE = 8.0          # cells
YOUNG_RANGE = 16.0


def per_slot(cfg, field):
    """A number of Config.Species for every creature slot, (N,) float32, known at compile time."""
    return np.concatenate([np.full(s.slots, getattr(s, field), np.float32) for s in cfg.species])


def species_of(cfg):
    return np.concatenate([np.full(s.slots, i, np.int32) for i, s in enumerate(cfg.species)])


def all_traits(world, name):
    """A squashed trait for every creature slot, (N,)."""
    return jnp.concatenate([genome.trait(pool.genome, name) for pool in world.pools])


def all_harm(cfg, world):
    return jnp.concatenate([genome.harm(cfg, pool.genome) for pool in world.pools])


def body_size(cfg, creatures):
    """1 = a normal adult of the species. The floor keeps divisions safe for starved newborns."""
    return jnp.maximum(creatures.flesh / per_slot(cfg, "flesh"), 0.01)


def capacity(cfg, creatures):
    """Most energy a body of this size can store, E."""
    return per_slot(cfg, "reserve") * body_size(cfg, creatures)


def milk_store(cfg):
    return MILK_STORE * per_slot(cfg, "reserve")


def years(cfg, creatures):
    return creatures.age / cfg.steps_per_year


def grown_flesh(flesh, adult_years, size_trait, age_years):
    """Flesh a well-fed body has at this age, E."""
    grown = jnp.minimum(1.0, age_years / adult_years)
    return flesh * size_trait * (NEWBORN_SIZE + (1.0 - NEWBORN_SIZE) * grown)


def distances(pos):
    """Straight-line distance in cells between all creatures, (N, N)."""
    apart = (pos[:, None, :] - pos[None, :, :]).astype(jnp.float32)
    return jnp.sqrt((apart ** 2).sum(-1))


def others(alive):
    """(N, N) True where row and column are two different living creatures."""
    return alive[:, None] & alive[None, :] & ~np.eye(alive.shape[0], dtype=bool)


def inner_needs(cfg, creatures, cold):
    """The five needs of the body itself, (N, 5). `cold` = degrees below comfort."""
    off = jnp.abs(creatures.warmth - BODY_HEAT) / 5.0 + 0.5 * cold / SHIVER_LIMIT
    needs = [1.0 - creatures.energy / capacity(cfg, creatures), 1.0 - creatures.water, off,
             jnp.maximum(creatures.injury, creatures.illness), creatures.tired]
    return jnp.clip(jnp.stack(needs, axis=-1), 0.0, 1.0)


def _social_needs(cfg, creatures, apart, pairs):
    """Loneliness and distance to own young, (N, 2), and who has young."""
    kind = species_of(cfg)
    same = pairs & (kind[:, None] == kind[None, :])
    nearest = jnp.where(same, apart, jnp.inf).min(axis=1)
    lonely = jnp.clip((nearest - COMPANY_RANGE) / COMPANY_RANGE, 0.0, 1.0)

    dependent = years(cfg, creatures) < DEPENDENT_SHARE * per_slot(cfg, "adult_years")
    mine = (creatures.mother[None, :] == creatures.id[:, None]) \
        | (creatures.father[None, :] == creatures.id[:, None])
    young = pairs & mine & dependent[None, :]
    farthest = jnp.where(young, apart, 0.0).max(axis=1)
    missing = jnp.clip((farthest - 1.0) / YOUNG_RANGE, 0.0, 1.0)
    return jnp.stack([lonely, missing], axis=-1), young.any(axis=1)


def _outside(cfg, world, sky, moving):
    """Temperature the skin feels, and degrees of insulation, (N,) each."""
    c = world.creatures
    here = (c.pos[:, 0], c.pos[:, 1])
    shelter = objects.shelter(cfg, world.objects)[here]
    wind = jnp.tanh(jnp.sqrt((sky.wind ** 2).sum()))
    chill = (1.0 - shelter) * (WIND_CHILL * wind + RAIN_CHILL * sky.rain[here])
    felt = sky.air[here] + fire.warmth(cfg, world.land)[here] + WORK_WARMTH * moving - chill

    held = jnp.maximum(c.held, 0)
    cover = COVER_PER_KG * world.objects.flexibility[held] * world.objects.mass[held]
    cover = jnp.where(c.held >= 0, jnp.minimum(cover, COVER_MAX), 0.0)
    own = per_slot(cfg, "insulation") * all_traits(world, "insulation")
    return felt, own + cover + SHELTER_WARMTH * shelter


def _illness(cfg, c, harm, asleep, apart, pairs, key):
    """Illness grows faster in weak bodies than defence can clear it. It spreads between neighbours."""
    weakness = 0.5 * (1.0 - jnp.clip(c.energy / capacity(cfg, c), 0.0, 1.0)) \
        + 0.3 * c.tired + 0.2 * c.injury + HARM_ILLNESS * harm
    change = ILLNESS_PER_DAY * c.illness * weakness - IMMUNITY_PER_DAY * (1.0 + asleep)
    illness = jnp.clip(c.illness + change / cfg.steps_per_day, 0.0, 1.0)

    exposure = jnp.where(pairs & (apart <= 2.0), c.illness[None, :], 0.0).sum(axis=1)
    caught = jax.random.bernoulli(key, 1.0 - jnp.exp(-CONTAGION * exposure))
    return jnp.where(caught & (c.illness < 0.05), CAUGHT, illness)


def live(cfg, world, sky, actions, key):
    """One step of every body. Returns the world and a cause of death per slot, 0 = lives on."""
    c = world.creatures
    alive = c.alive
    catching, ageing = jax.random.split(key)
    day = 1.0 / cfg.steps_per_day
    # creatures.move, not actions.move: an exhausted creature falls asleep whatever it chose.
    asleep = c.move == SLEEP
    moving = (c.move == FORWARD) | (c.move == BACK)
    size = body_size(cfg, c)
    store = capacity(cfg, c)
    harm = all_harm(cfg, world)
    adult_flesh = per_slot(cfg, "flesh")
    burn_per_day = per_slot(cfg, "burn_per_day")

    # Warmth. Cold is paid for with energy, heat with water, and what neither covers changes the core.
    felt, insulation = _outside(cfg, world, sky, moving)
    cold = jnp.maximum(0.0, COMFORT - insulation - felt)
    heat = jnp.maximum(0.0, felt - (HOT - 0.3 * insulation))
    sweated = jnp.where(c.water > 0.1, jnp.minimum(heat, SWEAT_LIMIT), 0.0)
    core = BODY_HEAT - 0.6 * jnp.maximum(0.0, cold - SHIVER_LIMIT) + 0.5 * (heat - sweated)
    warmth = c.warmth + 0.05 * (core - c.warmth)

    # Burning: reserve first, then flesh.
    rest = burn_per_day * size ** 0.75 * day
    healed = jnp.minimum(c.injury, HEAL_PER_DAY * day * (1.0 + asleep) * (c.energy > 0.2 * store))
    need = rest * jnp.where(asleep, SLEEP_BURN, 1.0) \
        + rest * SHIVER * jnp.minimum(cold, SHIVER_LIMIT) \
        + cfg.neuron_cost * per_slot(cfg, "hidden") * day \
        + EYE_COST * all_traits(world, "sight") * day \
        + HEAL_COST * size * healed
    from_reserve = jnp.minimum(c.energy, need)
    from_flesh = jnp.minimum(0.5 * c.flesh, need - from_reserve)
    energy = c.energy - from_reserve
    flesh = c.flesh - from_flesh

    # Growing, only from what is left above a third of the reserve.
    age = c.age + 1
    goal = grown_flesh(adult_flesh, per_slot(cfg, "adult_years"), all_traits(world, "body size"),
                       age / cfg.steps_per_year)
    spare = jnp.maximum(0.0, energy - 0.3 * store)
    growth = jnp.clip(goal - flesh, 0.0, GROWTH_PER_DAY * adult_flesh * day)
    growth = jnp.minimum(growth, spare / (1.0 + GROWTH_HEAT))
    energy = energy - growth * (1.0 + GROWTH_HEAT)
    flesh = flesh + growth
    lost = from_reserve + from_flesh + growth * GROWTH_HEAT

    # Milk while there is an infant, taken back afterwards.
    apart, pairs = distances(c.pos), others(alive)
    infant = years(cfg, c) < INFANT_SHARE * per_slot(cfg, "adult_years")
    nursing = (pairs & infant[None, :] & (c.mother[None, :] == c.id[:, None])).any(axis=1)
    made = jnp.minimum(MILK_PER_DAY * burn_per_day * day, jnp.maximum(0.0, energy - 0.2 * store))
    made = jnp.minimum(made, jnp.maximum(0.0, milk_store(cfg) - c.milk))
    milk_change = jnp.where(nursing, made, -0.01 * c.milk)

    dried = day * cfg.water_per_day * (1.0 + 0.5 * moving - 0.4 * asleep) + SWEAT * sweated
    dried = jnp.minimum(c.water, dried)
    tiring = jnp.where(asleep, -SLEEP_REST, 1.0 + 0.5 * moving) * cfg.sleep_need_per_day * day

    new = c.replace(
        age=age, energy=energy - milk_change, flesh=flesh, milk=c.milk + milk_change,
        water=c.water - dried, warmth=warmth, tired=jnp.clip(c.tired + tiring, 0.0, 1.0),
        injury=jnp.clip(c.injury - healed, 0.0, 1.0),
        illness=_illness(cfg, c, harm, asleep, apart, pairs, catching))

    social, has_young = _social_needs(cfg, new, apart, pairs)
    drives = jnp.concatenate([inner_needs(cfg, new, cold), social], axis=-1)
    feeling = c.drives - drives
    # A child that died or grew up is no relief: only as much as two steps of walking can change.
    step_apart = jnp.clip(feeling[:, N_DRIVES - 1], -2.0 / YOUNG_RANGE, 2.0 / YOUNG_RANGE)
    feeling = feeling.at[:, N_DRIVES - 1].set(jnp.where(has_young, step_apart, 0.0))
    new = new.replace(drives=drives, feeling=feeling)

    hazard = per_slot(cfg, "age_alpha") * jnp.exp(per_slot(cfg, "age_beta") * years(cfg, new)) \
        * (1.0 + HARM_AGEING * harm)
    too_old = jax.random.bernoulli(ageing, jnp.clip(hazard, 0.0, 1.0))
    signs = jnp.stack([
        new.injury >= 1.0, (new.energy <= 1e-4) & (new.flesh < 0.5 * goal), new.water <= 0.0,
        new.warmth < COLD_DEATH, new.warmth > HEAT_DEATH, new.illness >= 1.0, too_old], axis=-1)
    # argmax finds the first sign that is true.
    causes = jnp.array([INJURY, STARVED, THIRST, COLD, HEAT, ILLNESS, AGE])[signs.argmax(axis=-1)]

    given_back = jnp.where(alive, dried, 0.0) * climate.WATER_PER_BODY
    world = world.replace(
        creatures=jax.tree.map(lambda n, o: jnp.where(alive.reshape((-1,) + (1,) * (o.ndim - 1)), n, o),
                               new, c),
        climate=climate.give_water(cfg, world.climate, c.pos, given_back),
        books=world.books.replace(heat=world.books.heat + jnp.where(alive, lost, 0.0).sum()))
    return world, jnp.where(alive & signs.any(axis=-1), causes, 0).astype(jnp.int32)
