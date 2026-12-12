"""Grass, bushes with fruit, and trees, as energy per cell. Dead matter rots into the soil.

Every E a plant holds came in as sunlight and leaves as heat, as food, or as litter.
Equations: docs/physics-world.md.
"""
import jax
import jax.numpy as jnp

from .climate import take_shared

BEST_LIGHT = 0.35            # mean light of a clear midsummer day, so that a best day gives growth_per_day
COLD, FULL_WARMTH = 4.0, 18.0        # degrees C: nothing grows below, best growth from
WILTS, TOO_HOT = 34.0, 44.0
DROWNS = 0.1                 # metres of standing water

# share of light that a stand takes: most it can take, and the E at which it takes half of that
TREE_SHADE, TREE_HALF = 0.8, 10.0
BUSH_SHADE, BUSH_HALF = 0.5, 2.0
GRASS_HALF = 0.5
# soil water where growth starts and where it is best
TREE_DRINKS, BUSH_DRINKS, GRASS_DRINKS = (0.3, 0.6), (0.15, 0.5), (0.05, 0.4)

# shares per day: burnt by the plant itself, and dropped as litter
GRASS_BREATH, BUSH_BREATH, TREE_BREATH = 0.02, 0.01, 0.0007
GRASS_DROPS, BUSH_DROPS, TREE_DROPS = 0.03, 0.015, 0.0013
FROST = 2.0                  # dropping grows by this factor in frost
DROWNING = 1.0               # extra dropping under water
SEEDS = 0.05                 # share of growth that lands elsewhere as seed
SEED_REACH = 2.0             # cells

FRUIT_SHARE = 0.8            # share of a bush's growth that goes to fruit in season
RIPENING = 0.1               # share of a bush turned into fruit per day in season
RIPE_FROM, RIPE_UNTIL = 0.375, 0.75  # part of the year: midsummer to the end of autumn
FRUIT_DROPS, FRUIT_DROPS_LATE = 0.1, 0.6

ROT = 0.12                   # share of litter per day, when warm and wet
FOOD_HALF = 0.2              # nutrient at which growth is about half
NUTRIENT_PER_E = 0.05
WEATHERING = 0.05            # share of the way to 0.5 that nutrient moves per day by itself
ASH_FADES, ASH_FEEDS = 0.5, 0.3

PATCH_CELLS = 48             # distance between good grass patches
PATCH_LOW, PATCH_HIGH = 0.3, 1.0

CHIP_FROM, WOOD_PER_FORCE = 0.5, 0.6  # blows weaker than this give no wood; E per unit of force above


def ramp(value, low, high):
    """0 below `low`, 1 above `high`, straight in between."""
    return jnp.clip((value - low) / (high - low), 0.0, 1.0)


def good_patches(cfg, t):
    """(S, S) how well grass does in each place now. The pattern drifts by `cfg.food_shift` patch widths
    a year and stays where it is at 0. The mean hardly changes, so both cases offer as much food."""
    drift = 2 * jnp.pi * cfg.food_shift * t / cfg.steps_per_year
    along = 2 * jnp.pi * jnp.arange(cfg.size) / PATCH_CELLS
    wave = jnp.sin(along + drift)[:, None] * jnp.cos(along - drift)[None, :]
    return PATCH_LOW + (PATCH_HIGH - PATCH_LOW) * (0.5 + 0.5 * wave)


def _growth(cfg, land, sky, t):
    """E that tree, bush and grass capture in this step, (3, S, S)."""
    warm = ramp(sky.air, COLD, FULL_WARMTH) * (1 - ramp(sky.air, WILTS, TOO_HOT))
    fed = (1 + FOOD_HALF) * land.nutrient / (land.nutrient + FOOD_HALF)
    best = cfg.growth_per_day / cfg.steps_per_day * sky.light / BEST_LIGHT * warm * fed \
        * (sky.water < DROWNS)
    # Trees stand above bushes, bushes above grass.
    tree_light = TREE_SHADE * land.tree / (land.tree + TREE_HALF)
    bush_light = (1 - tree_light) * BUSH_SHADE * land.bush / (land.bush + BUSH_HALF)
    grass_light = (1 - tree_light - bush_light) * land.grass / (land.grass + GRASS_HALF)

    def room(plant, most):
        return jnp.maximum(1 - plant / most, 0.0)

    return best * jnp.stack([
        tree_light * ramp(land.soil_water, *TREE_DRINKS) * room(land.tree, cfg.tree_max),
        bush_light * ramp(land.soil_water, *BUSH_DRINKS) * room(land.bush, cfg.bush_max),
        grass_light * ramp(land.soil_water, *GRASS_DRINKS) * room(land.grass, cfg.grass_max)
        * good_patches(cfg, t)])


def step(cfg, land, sky, t, key):
    """One step of growing, seeding, fruiting, dropping and rotting. Returns (land, sun, heat)."""
    day = 1 / cfg.steps_per_day
    activity = 0.2 + 0.8 * ramp(sky.air, COLD, FULL_WARMTH)         # dormant plants burn little
    frost = 1 + FROST * (sky.air < 0)
    drowning = DROWNING * (sky.water > DROWNS)

    growth = _growth(cfg, land, sky, t)
    part_of_year = (t % cfg.steps_per_year) / cfg.steps_per_year
    season = ((part_of_year >= RIPE_FROM) & (part_of_year < RIPE_UNTIL)).astype(jnp.float32)
    unripe = season * jnp.maximum(1 - land.fruit / cfg.fruit_max, 0.0)
    to_fruit = FRUIT_SHARE * unripe * growth[1]
    ripened = RIPENING * day * unripe * ramp(sky.air, COLD, FULL_WARMTH) * land.bush

    # Seeds blow with the wind. What leaves on one side comes in on the other, so none are lost.
    kept = growth.at[1].add(-to_fruit)
    blown = jnp.round(SEED_REACH * (sky.wind + jax.random.normal(key, (2,)))).astype(jnp.int32)
    grown = (1 - SEEDS) * kept + jnp.roll(SEEDS * kept, blown, axis=(1, 2))

    grass_breath = GRASS_BREATH * day * activity * land.grass
    bush_breath = BUSH_BREATH * day * activity * land.bush
    tree_breath = TREE_BREATH * day * activity * land.tree
    grass_drops = (GRASS_DROPS * frost + drowning) * day * land.grass
    bush_drops = (BUSH_DROPS * frost + drowning) * day * land.bush
    tree_drops = (TREE_DROPS + 0.1 * drowning) * day * land.tree
    fruit_drops = (jnp.where(season > 0, FRUIT_DROPS, FRUIT_DROPS_LATE) * frost) * day * land.fruit
    rotten = ROT * day * land.litter * (0.1 + 0.9 * ramp(sky.air, 0.0, 25.0)) \
        * (0.3 + 0.7 * land.soil_water)

    old = jnp.stack([land.tree, land.bush, land.grass, land.fruit, land.litter])
    change = jnp.stack([
        grown[0] - tree_breath - tree_drops,
        grown[1] - bush_breath - bush_drops - ripened,
        grown[2] - grass_breath - grass_drops,
        to_fruit + ripened - fruit_drops,
        tree_drops + bush_drops + grass_drops + fruit_drops - rotten])
    new = old + change
    # A large tree cannot store a change smaller than its last float32 digit. Over years that would
    # show in the books, so the part that was rounded away counts as heat.
    rounded = change - (new - old)
    heat = (grass_breath + bush_breath + tree_breath + rotten).sum() + rounded.sum()

    ash_gone = ASH_FADES * day * land.ash
    nutrient = land.nutrient + NUTRIENT_PER_E * (rotten - growth.sum(0)) + ASH_FEEDS * ash_gone \
        + WEATHERING * day * (0.5 - land.nutrient)
    land = land.replace(tree=new[0], bush=new[1], grass=new[2], fruit=new[3], litter=new[4],
                        nutrient=jnp.clip(nutrient, 0.0, 1.0), ash=land.ash - ash_gone)
    return land, growth.sum(), heat


def graze(cfg, land, pos, want_grass, want_fruit):
    """Creatures at `pos` eat. Returns (land, got_grass, got_fruit), each (N,) in E."""
    grass, got_grass = take_shared(land.grass, pos, want_grass)
    fruit, got_fruit = take_shared(land.fruit, pos, want_fruit)
    return land.replace(grass=grass, fruit=fruit), got_grass, got_fruit


def fell(cfg, land, pos, force):
    """Blows of `force` (N,) on the trees at `pos`, a bare adult fist being about 1 and 0 no blow.
    Returns (land, wood_energy (N,)): the E of the wood that came off for each."""
    tree, wood = take_shared(land.tree, pos, WOOD_PER_FORCE * jnp.maximum(force - CHIP_FROM, 0.0))
    return land.replace(tree=tree), wood


def add_litter(cfg, land, pos, energy):
    """Dung, scraps and remains, E (N,), fall on the ground at `pos`."""
    return land.replace(litter=land.litter.at[pos[:, 0], pos[:, 1]].add(energy))
