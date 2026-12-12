"""Sun, wind, clouds, rain, rivers, soil water and rare shocks.

The weather itself is dirt's landscape (vendor/dirt, MIT), set up here for a temperate valley with
2 m cells and a 12-day year. This module adds the water in the soil, shocks, and the link to the
rest of the world. Equations and the arithmetic behind the constants: docs/physics-world.md.

Water is measured in metres of depth on one cell, everywhere outside dirt's coarse maps.
"""
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp

from ..state import Sky, arrays
from ..vendor.dirt.gridworld2d.climate_pattern_day_year import get_light_direction
from ..vendor.dirt.gridworld2d.climate_pattern_year import get_day_light_length
from ..vendor.dirt.gridworld2d.grid import downsample_grid, upsample_grid
from ..vendor.dirt.gridworld2d.landscape import LandscapeParams, make_landscape

COARSE = 4                   # weather maps have one value per 4 x 4 cells
AREA = COARSE ** 2
CELL_METRES = 2.0
DEGREES = 20.0               # degrees C per unit of dirt temperature

# sun
LATITUDE, TILT = 0.73, 0.41  # radians

# heat. Where the air settles without sun, and how fast it follows the sun
DARK_LOW, DARK_HIGH = -7.8, -11.8    # degrees C at lake level and on the highest ground
HIGHEST = 20.0               # metres above the lake that count as highest
GROUND_HEAT, LAKE_HEAT = 4.4, 4.0    # dirt units of warming by full light
GROUND_DAYS, LAKE_DAYS = 0.83, 2.5   # days to follow a change by 63%

# water
WATER_PER_BODY = 0.01        # a full adult body: 40 litres spread over one cell of 4 square metres
SOIL_CAPACITY = 0.1          # metres of water in soil that is full
STANDING = 0.02              # metres from which water counts as standing
EVAPORATION_PER_DAY = 0.04   # metres at 40 degrees, linear down to nothing at 0
HOTTEST = 40.0
RAIN_PER_DAY = 0.048         # metres while it rains, 2 mm an hour
RAIN_FROM, RAIN_UNTIL = 0.006, 0.0015   # metres of vapour above a cell of the highest ground
LOW_GROUND = 1.25            # low ground needs this much more vapour before it rains
SOAK_PER_DAY = 0.48          # metres that dry soil can drink
DRAIN_PER_DAY = 0.25         # share of the water above DRAIN_FROM that sinks to the springs
DRAIN_FROM = 0.6
SEEP = 0.04                  # share of soil water exchanged with the four neighbours per step
SNOW_FULL = 0.005            # metres of frozen water that hide the ground
SPRINGS, SPRING_FLOW = 3 / 128 ** 2, 0.05    # per cell, and metres per step for each
SINKS, SINK_FLOW = 12 / 128 ** 2, 0.0125

# wind, cells per step
WIND, WIND_MEMORY = 0.7, 0.01        # spread per axis, share forgotten per step

# shocks
CALM, STORM, DROUGHT, COLD_SNAP = range(4)
SHOCKS = ("none", "storm", "drought", "cold snap")
SHOCK_DAYS = (0.0, 0.5, 2.5, 1.5)
FADES = 30.0                 # steps over which a shock ends
STORM_WIND = 2.5             # cells per step
DROUGHT_HEAT, SNAP_COLD = 4.0, 10.0  # degrees
DROUGHT_THIRST = 1.0         # extra evaporation from soil, as a share
BLOWN_OUT, BLOWN_IN = 0.5, 0.25      # vapour exchanged with the air beyond the map per day
SHOCK_EXCHANGE = 20.0        # how many times faster in a shock


@arrays
class State:
    dirt: Any                # vendored LandscapeState
    shock: Any               # int32, CALM, STORM, DROUGHT or COLD_SNAP
    shock_left: Any          # int32 steps
    shock_strength: Any      # float32 0..1
    away: Any                # float32 vapour beyond the edge of the map, metres per map cell
    mild: Any                # float32 degrees by which this world is warmer than the average one


@lru_cache(maxsize=None)
def _landscape(cfg):
    day = cfg.steps_per_day
    params = LandscapeParams(
        world_size=(cfg.size, cfg.size), steps_per_day=day, days_per_year=cfg.days_per_year,
        terrain_downsample=1, light_downsample=COARSE, temperature_downsample=COARSE,
        rain_downsample=COARSE, resource_downsample=COARSE, smell_downsample=COARSE,
        audio_downsample=COARSE,
        include_energy=False, include_biomass=False, include_smell=False, include_audio=False,
        include_erosion=False, rock_mode="constant",
        max_effective_altitude=HIGHEST, min_standing_water=STANDING,
        water_flow_rate=0.2,             # at 0.25 ripples on a lake never calm down
        water_source_density=SPRINGS, water_source_flow=SPRING_FLOW,
        water_sink_density=SINKS, water_sink_flow=SINK_FLOW,
        latitude=LATITUDE, max_season_angle=TILT,
        wind_std=WIND, wind_reversion=WIND_MEMORY,
        initial_temperature=3.0 / DEGREES,
        sea_level_temperature_baseline=DARK_LOW / DEGREES,
        mountain_temperature_baseline=DARK_HIGH / DEGREES,
        ground_heat_absorption=GROUND_HEAT, water_heat_absorption=LAKE_HEAT,
        ground_thermal_mass=1 - 1 / (GROUND_DAYS * day),
        water_thermal_mass=1 - 1 / (LAKE_DAYS * day),
        temperature_diffusion_strength=0.05, temperature_wind_strength=0.05,
        initial_moisture=0.5 * RAIN_FROM, evaporation_rate=EVAPORATION_PER_DAY / day,
        min_evaporation_temp=0.0, max_evaporation_temp=HOTTEST / DEGREES,
        rain_per_step=RAIN_PER_DAY / day, moisture_start_raining=RAIN_FROM,
        moisture_stop_raining=RAIN_UNTIL, rain_altitude_scale=LOW_GROUND)
    # The first call may come from inside jit. What is kept for later calls must be real numbers.
    with jax.ensure_compile_time_eval():
        return make_landscape(params)


# ---- sun ----

def _solar_time(cfg, t):
    """dirt's day starts at 6:00 and its year in mid-autumn, when days get shorter fastest.

    Ours start at midnight and on the first day of spring, with midsummer in the middle of summer.
    """
    days = (cfg.days_per_year * 3 + 7) // 8          # 4.5 rounded up, whole days keep noon at noon
    return t + days * cfg.steps_per_day - cfg.steps_per_day // 4


def daylight(cfg, t):
    """Steps of daylight in the day around step t."""
    return get_day_light_length(_solar_time(cfg, t), cfg.steps_per_day, cfg.steps_per_year)


def _sun(cfg, t):
    """Unit vector towards the sun: (south, east, up)."""
    time = _solar_time(cfg, t)
    season = LATITUDE + TILT * jnp.sin(2 * jnp.pi * time / cfg.steps_per_year)
    return get_light_direction(cfg.steps_per_day, daylight(cfg, t), time, season)


# ---- start ----

def _normals(rock):
    """Which way each coarse cell faces: (south, east, up)."""
    coarse = downsample_grid(rock, rock.shape[0] // COARSE, rock.shape[1] // COARSE, preserve_mass=False)
    south, east = jnp.gradient(coarse, COARSE * CELL_METRES)
    facing = jnp.stack([-south, -east, jnp.ones_like(coarse)], axis=-1)
    return facing / jnp.linalg.norm(facing, axis=-1, keepdims=True)


def _pick_cells(key, chance, count):
    """`count` different cells, (count, 2), drawn in proportion to `chance` (S, S)."""
    size = chance.shape[0]
    cells = jax.random.choice(key, size * size, (count,), replace=False, p=chance.ravel() / chance.sum())
    return jnp.stack([cells // size, cells % size], axis=-1)


def at_rest(cfg, rock, water, key):
    """Calm weather at the start of spring over this land. Heights and depths (S, S) in metres."""
    start, high, low, mild = jax.random.split(key, 4)
    dirt = _landscape(cfg).init(start)
    springs = _pick_cells(high, (rock >= jnp.quantile(rock, 0.85)).astype(jnp.float32),
                          dirt.water_source_locations.shape[0])
    sinks = _pick_cells(low, water ** 2 + 1e-9, dirt.water_sink_locations.shape[0])
    dirt = dirt.replace(
        time=jnp.int32(0), rock=rock, rock_normals=_normals(rock), water=water,
        water_source_locations=springs, water_sink_locations=sinks)
    return State(
        dirt=dirt, shock=jnp.int32(CALM), shock_left=jnp.int32(0), shock_strength=jnp.float32(0),
        away=jnp.float32(BLOWN_OUT / BLOWN_IN * 0.5 * RAIN_FROM),
        mild=cfg.climate_seed_variation * jax.random.normal(mild))


# ---- one step ----

def _next_shock(cfg, climate, key):
    begins, which, strength = jax.random.split(key, 3)
    left = jnp.maximum(climate.shock_left - 1, 0)
    new = (left == 0) & (jax.random.uniform(begins) < cfg.shock_rate_per_year / cfg.steps_per_year)
    kind = jnp.where(new, jax.random.randint(which, (), STORM, COLD_SNAP + 1),
                     jnp.where(left > 0, climate.shock, CALM))
    lasts = (jnp.asarray(SHOCK_DAYS)[kind] * cfg.steps_per_day).astype(jnp.int32)
    return climate.replace(
        shock=kind, shock_left=jnp.where(new, lasts, left),
        shock_strength=jnp.where(new, jax.random.uniform(strength, minval=0.6), climate.shock_strength))


def _push(cfg, climate):
    """Let a shock shift the wind, the incoming heat and the vapour in dirt's state."""
    dirt, day = climate.dirt, 1 / cfg.steps_per_day
    now = climate.shock_strength * jnp.minimum(1.0, climate.shock_left / FADES)
    storm, drought, cold = (now * (climate.shock == kind) for kind in (STORM, DROUGHT, COLD_SNAP))

    gust = STORM_WIND * dirt.wind / (jnp.linalg.norm(dirt.wind) + 1e-6)
    wind = dirt.wind + WIND_MEMORY * storm * gust

    # Added at the speed at which the surface follows, so the air settles this many degrees higher.
    lake = dirt.water[::COARSE, ::COARSE] > STANDING
    follow = jnp.where(lake, day / LAKE_DAYS, day / GROUND_DAYS)
    degrees = climate.mild + DROUGHT_HEAT * drought - SNAP_COLD * cold
    temperature = dirt.temperature + AREA * degrees / DEGREES * follow

    # Dry air carries vapour out of the map and moist air brings it back, so no water is lost.
    out = dirt.moisture * day * BLOWN_OUT * (1 + SHOCK_EXCHANGE * drought)
    back = climate.away * day * BLOWN_IN * (1 + SHOCK_EXCHANGE * storm) * (1 - drought)
    moisture = dirt.moisture - out + AREA * back
    away = climate.away - back + out.sum() / cfg.size ** 2
    dirt = dirt.replace(wind=wind, temperature=temperature, moisture=moisture)
    return climate.replace(dirt=dirt, away=away), drought


def neighbour_mean(field):
    """Mean of the four neighbours of every cell. Beyond the edge a cell sees itself, so sums are kept."""
    wide = jnp.pad(field, 1, mode="edge")
    return 0.25 * (wide[:-2, 1:-1] + wide[2:, 1:-1] + wide[1:-1, :-2] + wide[1:-1, 2:])


def _soil(cfg, dirt, soil_water, drought):
    """Standing water soaks in, soil dries into the air, seeps sideways and drains to the springs."""
    day, size = 1 / cfg.steps_per_day, cfg.size
    air = dirt.temperature * (DEGREES / AREA)
    pull = jnp.clip(air / HOTTEST, 0, 1) * ~dirt.raining * (1 + DROUGHT_THIRST * drought)
    coarse = jnp.stack([pull * EVAPORATION_PER_DAY * day, (air > 0).astype(jnp.float32)], axis=-1)
    fine = upsample_grid(coarse, size, size, preserve_mass=False)
    pull, thawed = fine[..., 0], fine[..., 1]

    stored = soil_water * SOIL_CAPACITY
    soaked = jnp.minimum(dirt.water, SOAK_PER_DAY * day) * thawed
    soaked = jnp.minimum(soaked, jnp.maximum(SOIL_CAPACITY - stored, 0.0))
    bare = dirt.water < STANDING         # dirt itself evaporates open water
    dried = soil_water * pull * bare
    drained = DRAIN_PER_DAY * day * jnp.maximum(stored - DRAIN_FROM * SOIL_CAPACITY, 0.0) \
        * thawed * bare
    stored = stored + soaked - dried - drained
    stored = stored + SEEP * (neighbour_mean(stored) - stored)

    springs = dirt.water_source_locations
    water = (dirt.water - soaked).at[springs[:, 0], springs[:, 1]].add(drained.sum() / springs.shape[0])
    moisture = dirt.moisture + downsample_grid(dried, *dirt.moisture.shape)
    return dirt.replace(water=water, moisture=moisture), stored / SOIL_CAPACITY


def step(cfg, climate, land, t, key):
    weather, shock = jax.random.split(key)
    climate, drought = _push(cfg, _next_shock(cfg, climate, shock))
    # dirt counts on by one before it uses its clock
    dirt = climate.dirt.replace(time=jnp.int32(_solar_time(cfg, t) - 1))
    dirt = _landscape(cfg).step(weather, dirt)
    dirt, soil_water = _soil(cfg, dirt, land.soil_water, drought)
    return climate.replace(dirt=dirt), land.replace(soil_water=soil_water)


def sky(cfg, climate, t):
    """The weather of this moment at full size."""
    dirt = climate.dirt
    altitude = jnp.clip((dirt.rock + dirt.water)[::COARSE, ::COARSE] / HIGHEST, 0, 1)
    rain_from = RAIN_FROM * (LOW_GROUND + altitude * (1 - LOW_GROUND))
    cloud = jnp.clip(dirt.moisture / AREA / rain_from, 0, 1)
    coarse = jnp.stack([dirt.light / AREA, dirt.temperature * (DEGREES / AREA),
                        dirt.raining.astype(jnp.float32), cloud], axis=-1)
    fine = upsample_grid(coarse, cfg.size, cfg.size, preserve_mass=False)
    light, air, rain, cloud = (fine[..., i] for i in range(4))
    south, east, up = _sun(cfg, t)
    return Sky(
        height=dirt.rock, water=dirt.water, light=light, air=air, rain=rain, cloud=cloud,
        snow=jnp.clip(dirt.water / SNOW_FULL, 0, 1) * jnp.clip(-air, 0, 1),
        wind=dirt.wind, sun_height=up,
        sun_direction=jnp.arctan2(east, -south) % (2 * jnp.pi))


# ---- water for creatures ----

def take_shared(field, pos, want):
    """Creatures at `pos` (N, 2) each ask for `want` (N,) of a map. Where they ask for more than there
    is, everyone gets the same share of what they asked for. Returns (what is left, got (N,))."""
    row, column = pos[:, 0], pos[:, 1]
    asked = jnp.zeros_like(field).at[row, column].add(want)
    given = jnp.minimum(field, asked)
    return field - given, want * (given / jnp.maximum(asked, 1e-12))[row, column]


def drink(cfg, climate, pos, want):
    """Take standing water. `want` and the result are in map units, see WATER_PER_BODY."""
    water, got = take_shared(climate.dirt.water, pos, want)
    return climate.replace(dirt=climate.dirt.replace(water=water)), got


def give_water(cfg, climate, pos, amount):
    """Put water on the ground, in map units."""
    water = climate.dirt.water.at[pos[:, 0], pos[:, 1]].add(amount)
    return climate.replace(dirt=climate.dirt.replace(water=water))


def water_stores(climate, land):
    """Every place that holds water, as arrays in metres x cells. Works for NumPy and JAX arrays."""
    cells = land.soil_water.shape[-1] ** 2
    return (climate.dirt.water, climate.dirt.moisture, climate.away * cells,
            land.soil_water * SOIL_CAPACITY)


def total_water(cfg, climate, land):
    return sum(store.sum() for store in water_stores(climate, land))


def shock(climate):
    """The shock going on now as an int32 code: CALM, STORM, DROUGHT or COLD_SNAP (names in SHOCKS)."""
    return climate.shock
