"""What time and weather do to things: rot, cooking, wetness, wear. Also the shelter that piles give."""
import jax
import jax.numpy as jnp

from ..world import fire
from .slots import crumble, let_go

ROT_PER_DAY = 0.25          # share of food lost at 20 degrees when half wet
COOKED = 0.95               # digestible share that heat leads to
COOK_PER_STEP = 0.3
COOK_FROM = 10.0            # degrees of fire warmth where cooking starts, full speed at twice that
WEATHER_PER_DAY = 0.05      # wear of something perfectly soft
SMALL_MASS = 0.05           # kg. Crumbs wear out within years, so they do not fill every slot
SMALL_WEAR_PER_DAY = 0.01
EMPTY_MASS = 1e-3           # kg
SHELTER_BULK = 8.0          # metres x root kg on one cell that block 63% of wind and cold


def step(cfg, world, sky, key):
    """One step of ageing for every object. Returns (world, heat)."""
    world = let_go(world)
    objects, creatures, land = world.objects, world.creatures, world.land
    day = 1 / cfg.steps_per_day
    held = objects.holder >= 0
    pos = jnp.where(held[:, None], creatures.pos[objects.holder], objects.pos)
    row, column = pos[:, 0], pos[:, 1]
    air, rain = sky.air[row, column], sky.rain[row, column]
    glow = fire.warmth(cfg, land)[row, column]              # degrees added by fires nearby

    in_water = sky.water[row, column] > 0.02
    soak = 0.1 * rain + 0.2 * in_water
    dry = 0.01 * jnp.clip((air + glow + 5) / 25, 0, 10) * (1 - rain) * ~in_water
    wetness = jnp.clip(objects.wetness + soak * (1 - objects.wetness) - dry * objects.wetness, 0, 1)

    # Heat opens up food that a gut could not reach. The gain needs something digestible to begin with,
    # so what has no food for a gut does not turn into food.
    heated = jnp.clip((glow - COOK_FROM) / COOK_FROM, 0, 1)
    raw = jnp.clip(COOKED - objects.digestible, 0, 1) * objects.digestible
    digestible = objects.digestible + COOK_PER_STEP * heated * raw

    warm = jnp.clip(air / 20, 0, 2)
    food = objects.energy * digestible
    lost = -food * jnp.expm1(-ROT_PER_DAY * day * warm * (0.3 + 1.4 * wetness))
    lost = jnp.where(objects.alive, lost, 0.0)
    energy = objects.energy - lost
    mass = objects.mass * (1 - lost / jnp.maximum(objects.energy, 1e-9))
    digestible = (food - lost) / jnp.maximum(energy, 1e-9)
    digestible = jnp.where(objects.energy > 0, digestible, objects.digestible)

    weather = WEATHER_PER_DAY * (1 - objects.hardness) ** 3 * (0.3 + 0.7 * wetness)
    crumbs = SMALL_WEAR_PER_DAY * jnp.clip(SMALL_MASS / jnp.maximum(objects.mass, 1e-6) - 0.05, 0, 1)
    uneven = jax.random.uniform(key, objects.wear.shape, maxval=2.0)     # equal things do not vanish together
    wear = jnp.clip(objects.wear + day * uneven * (weather + crumbs), 0, 1)

    litter = land.litter.at[row, column].add(0.5 * lost)
    world = world.replace(land=land.replace(litter=litter), objects=objects.replace(
        pos=pos, wetness=wetness, digestible=digestible, energy=energy, mass=mass, wear=wear))
    return crumble(world, (wear >= 1) | (mass < EMPTY_MASS)), 0.5 * jnp.sum(lost)


def shelter(cfg, objects):
    """(S, S) 0..1, how much wind and cold the things lying on each cell keep out."""
    loose = objects.alive & (objects.holder < 0)
    bulk = jnp.where(loose, objects.length * jnp.sqrt(objects.mass), 0.0)
    pile = jnp.zeros((cfg.size, cfg.size)).at[objects.pos[:, 0], objects.pos[:, 1]].add(bulk)
    return 1 - jnp.exp(-pile / SHELTER_BULK)
