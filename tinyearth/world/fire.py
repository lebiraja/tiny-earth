"""Fire: it eats litter, grass, bushes, trees and loose things, moves with wind and dryness, and dies
in the rain. Everything it eats becomes heat. Equations: docs/physics-world.md.
"""
import jax
import jax.numpy as jnp

from .climate import neighbour_mean
from .plants import ramp

SPARK = 0.3                  # intensity of a fresh fire
GOES_OUT = 0.06              # weaker fires die
FOLLOWS = 0.3                # share of the way to the intensity its fuel allows, per step
FULL_FIRE = 0.25             # E of fuel per cell and step that keeps a fire at 1
# share burnt per step at full intensity
LITTER_BURNS, GRASS_BURNS, BUSH_BURNS, FRUIT_BURNS, TREE_BURNS, THINGS_BURN = 0.15, 0.2, 0.08, 0.1, 0.03, 0.05
WET_SOIL, DRY_SOIL = 0.7, 0.2        # soil water at which nothing catches, and everything
WET_GROUND = 0.02            # metres of water
SPREADS = 0.5                # chance per step to catch from four full fires around, on dry fuel
WIND_HELPS = 1.5             # cells per step of wind at which fire hardly moves against it
ASH_PER_E = 0.15
BURNT_OUT = 0.05             # E left in a thing that has burnt up


def _dryness(land):
    return 1 - ramp(land.soil_water, DRY_SOIL, WET_SOIL)


def _ground_fuel(land):
    """E per step that a full fire takes from litter, grass and bush. Damp grass burns badly."""
    return LITTER_BURNS * land.litter + BUSH_BURNS * land.bush \
        + GRASS_BURNS * (0.3 + 0.7 * _dryness(land)) * land.grass


def _heat_from_neighbours(fire, wind):
    """Mean fire of the four neighbours, counting those upwind more."""
    wide = jnp.pad(fire, 1)
    south, east = jnp.clip(wind / WIND_HELPS, -0.9, 0.9)
    return 0.25 * ((1 + south) * wide[:-2, 1:-1] + (1 - south) * wide[2:, 1:-1]
                   + (1 + east) * wide[1:-1, :-2] + (1 - east) * wide[1:-1, 2:])


def _lightning(cfg, sky, key):
    """(S, S) True where lightning strikes. It needs rain somewhere, but may hit dry ground beside it."""
    when, where = jax.random.split(key)
    strikes = jnp.any(sky.rain > 0) & (jax.random.uniform(when) < cfg.lightning_per_day / cfg.steps_per_day)
    row, column = jax.random.randint(where, (2,), 0, cfg.size)
    return jnp.zeros_like(sky.rain, dtype=bool).at[row, column].set(strikes)


def step(cfg, land, sky, objects, key):
    """One step of burning and spreading. Returns (land, objects, heat)."""
    spread_key, catch_key, strike_key = jax.random.split(key, 3)
    fire = land.fire
    row, column = objects.pos[:, 0], objects.pos[:, 1]
    loose = objects.alive & (objects.holder < 0)
    burnable = loose * THINGS_BURN * objects.burnability * (1 - objects.wetness)

    open_air = (1 - 0.95 * sky.rain) * (1 - sky.snow) * (sky.water < WET_GROUND)
    ground = _ground_fuel(land)
    fuel = ground + jnp.zeros_like(fire).at[row, column].add(burnable * objects.energy)
    possible = jnp.minimum(fuel / FULL_FIRE, 1.0)

    # Trees only burn while something burns at their feet.
    grass_burns = 0.3 + 0.7 * _dryness(land)
    litter = LITTER_BURNS * fire * land.litter
    grass = GRASS_BURNS * grass_burns * fire * land.grass
    bush = BUSH_BURNS * fire * land.bush
    fruit = FRUIT_BURNS * fire * land.fruit
    tree = TREE_BURNS * fire ** 2 * land.tree
    share = burnable * fire[row, column]
    things = share * objects.energy
    burnt = litter + grass + bush + fruit + tree

    chance = SPREADS * _heat_from_neighbours(fire, sky.wind) * _dryness(land) * open_air * possible
    catches = jax.random.uniform(spread_key, fire.shape) < chance
    struck = _lightning(cfg, sky, strike_key) \
        & (jax.random.uniform(catch_key) < _dryness(land) * possible)
    burning = jnp.where(fire > 0, fire + FOLLOWS * (possible * open_air - fire), 0.0)
    burning = jnp.where((fire == 0) & (catches | struck), SPARK, burning)

    land = land.replace(
        litter=land.litter - litter, grass=land.grass - grass, bush=land.bush - bush,
        fruit=land.fruit - fruit, tree=land.tree - tree,
        fire=jnp.where(burning < GOES_OUT, 0.0, burning),
        ash=jnp.minimum(land.ash + ASH_PER_E * burnt, 1.0))
    # What has burnt up is gone. things.objects.step empties the hand of anyone still holding it.
    energy = objects.energy - things
    gone = (share > 0) & (energy < BURNT_OUT)
    things = things + jnp.where(gone, energy, 0.0)
    objects = objects.replace(
        alive=objects.alive & ~gone, id=jnp.where(gone, -1, objects.id),
        energy=jnp.where(gone, 0.0, energy), mass=objects.mass * (1 - share))
    return land, objects, burnt.sum() + things.sum()


def ignite(cfg, land, pos, chance, key):
    """Sparks at `pos` (N, 2), each with its own `chance` (N,). They need dry ground and fuel to catch."""
    row, column = pos[:, 0], pos[:, 1]
    likely = chance * (_dryness(land) * jnp.minimum(_ground_fuel(land) / FULL_FIRE, 1.0))[row, column]
    lit = jax.random.uniform(key, chance.shape) < likely
    return land.replace(fire=land.fire.at[row, column].max(jnp.where(lit, SPARK, 0.0)))


def warmth(cfg, land):
    """(S, S) degrees that fire adds to the air: about 35 in a full fire, 15 beside it, 2 around that."""
    near = neighbour_mean(land.fire)
    return jnp.minimum(30.0 * land.fire + 60.0 * near + 20.0 * neighbour_mean(near), 80.0)
