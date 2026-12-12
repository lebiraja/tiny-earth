"""New land: hills around a lake, and plants that look as if they had always been there."""
import jax
import jax.numpy as jnp

from ..state import Land
from ..vendor.dirt.gridworld2d.geology import fractal_noise
from . import climate

HILL_CELLS = 64              # width of the largest hills
RELIEF = 14.0                # metres. Highest and lowest point end up about 20 apart
LAKE_SHARE, LAKE_SPREAD = 0.08, 0.02     # share of the map under water, and how much worlds differ
OLD_TREE = 35.0              # E in a grown tree, about what balances growth and loss


def _noise(cfg, key, width, octaves, height=1.0):
    """Smooth random map around 0, roughly -0.7..0.7 times `height`. `width` = cells per bump."""
    return fractal_noise(key, (cfg.size, cfg.size), octaves, lacunarity=2.0, persistence=0.45,
                         grid_unit_scale=1 / width, height_scale=height)


def _plants(cfg, rock, water, key):
    forest, shrub, rich = jax.random.split(key, 3)
    dry = (water <= 0).astype(jnp.float32)
    low = jnp.clip(1 - rock / climate.HIGHEST, 0, 1)                # low ground is wetter
    woods = jnp.clip(3 * _noise(cfg, forest, 24, 3) + 0.8 * low - 0.3, 0, 1) * dry
    tree = min(OLD_TREE, cfg.tree_max) * woods
    bush = 0.4 * cfg.bush_max * jnp.clip(3 * _noise(cfg, shrub, 12, 3) + 0.3, 0, 1) * dry
    return Land(
        soil_water=jnp.where(dry > 0, 0.4 + 0.2 * low, 1.0),
        nutrient=jnp.clip(0.5 + 0.4 * _noise(cfg, rich, 32, 3), 0.1, 1.0),
        grass=0.4 * cfg.grass_max * (1 - 0.7 * woods) * dry,
        bush=bush, fruit=jnp.zeros_like(rock), tree=tree,
        litter=(1.0 + 0.05 * tree) * dry,
        fire=jnp.zeros_like(rock), ash=jnp.zeros_like(rock))


def make(cfg, key):
    """Returns (climate, land): the first day of spring in a new place."""
    hills, lake, weather, plants = jax.random.split(key, 4)
    rock = _noise(cfg, hills, HILL_CELLS, 5, RELIEF)
    share = LAKE_SHARE + cfg.climate_seed_variation * LAKE_SPREAD \
        * jax.random.uniform(lake, minval=-1.0, maxval=1.0)
    rock = rock - jnp.quantile(rock, share)                         # height 0 is the shore
    water = jnp.maximum(-rock, 0.0)
    return climate.at_rest(cfg, rock, water, weather), _plants(cfg, rock, water, plants)
