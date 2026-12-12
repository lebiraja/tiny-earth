"""Weather, plants, fire and the books on a small map."""
import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyearth.config import Config
from tinyearth.layout import N_DRIVES, ORIGINS
from tinyearth.state import Books, Creatures, Objects, Sky, World
from tinyearth.world import climate, fire, ledger, plants, terrain

CFG = Config(size=64)
DAY, YEAR = CFG.steps_per_day, CFG.steps_per_year
CALM = CFG.replace(shock_rate_per_year=0.0, climate_seed_variation=0.0)


@partial(jax.jit, static_argnums=(0, 4))
def weather(cfg, air, land, start, steps, key):
    """Climate only. Returns the last state and, per step, the mean, lowest and highest air temperature,
    the share of the map under rain and the shock."""
    def one(state, step):
        t, key = step
        air, land = climate.step(cfg, *state, t, key)
        sky = climate.sky(cfg, air, t)
        return (air, land), jnp.stack([sky.air.mean(), sky.air.min(), sky.air.max(), sky.rain.mean(),
                                       air.shock.astype(jnp.float32)])
    return jax.lax.scan(one, (air, land), (start + jnp.arange(steps), jax.random.split(key, steps)))


def exact_water(air, land):
    return sum(np.asarray(s, np.float64).sum() for s in climate.water_stores(air, land))


def fair_weather(cfg, air=20.0, light=0.5, rain=0.0):
    def full(value):
        return jnp.full((cfg.size, cfg.size), value, jnp.float32)
    return Sky(height=full(1), water=full(0), light=full(light), air=full(air), rain=full(rain), cloud=full(0),
               snow=full(0), wind=jnp.zeros(2), sun_height=jnp.float32(0.5), sun_direction=jnp.float32(0))


def no_objects(cfg):
    m = cfg.max_objects
    fields = {f.name: jnp.zeros(m) for f in dataclasses.fields(Objects)}
    whole = {name: jnp.full(m, -1) for name in ("id", "holder", "maker", "parent_a", "parent_b")}
    whole |= {name: jnp.zeros(m, jnp.int32) for name in ("depth", "born")}
    return Objects(**fields | whole | dict(alive=jnp.zeros(m, bool), pos=jnp.zeros((m, 2), jnp.int32),
                                           origin=jnp.zeros((m, len(ORIGINS)))))


def empty_world(cfg, key):
    """Land and weather with nobody in it."""
    air, land = terrain.make(cfg, key)
    n = cfg.total_slots
    fields = {f.name: jnp.zeros(n) for f in dataclasses.fields(Creatures)}
    creatures = Creatures(**fields | dict(alive=jnp.zeros(n, bool), pos=jnp.zeros((n, 2), jnp.int32),
                                          drives=jnp.zeros((n, N_DRIVES)), feeling=jnp.zeros((n, N_DRIVES))))
    zero = jnp.float32(0)
    return World(step=jnp.int32(0), next_creature=jnp.int32(0), next_object=jnp.int32(0), climate=air,
                 land=land, creatures=creatures, pools=(), objects=no_objects(cfg),
                 books=Books(sun=zero, heat=zero, added=zero, water_added=zero))


@partial(jax.jit, static_argnums=(0, 2))
def live(cfg, world, steps, key):
    """Climate, plants and fire, with the books kept as `step.py` keeps them."""
    def one(world, key):
        t = world.step
        blow, grow, burn = jax.random.split(key, 3)
        air, land = climate.step(cfg, world.climate, world.land, t, blow)
        sky = climate.sky(cfg, air, t)
        land, sun, rot = plants.step(cfg, land, sky, t, grow)
        land, objects, burnt = fire.step(cfg, land, sky, world.objects, burn)
        books = world.books.replace(sun=world.books.sun + sun, heat=world.books.heat + rot + burnt)
        return world.replace(step=t + 1, climate=air, land=land, objects=objects, books=books), None
    zero = jnp.float32(0)
    world = world.replace(books=Books(sun=zero, heat=zero, added=zero, water_added=zero))
    return jax.lax.scan(one, world, jax.random.split(key, steps))[0]


# ---- weather ----

def test_water_is_conserved_through_rain_rivers_and_shocks():
    cfg = CFG.replace(shock_rate_per_year=20.0)
    start = terrain.make(cfg, jax.random.key(0))
    end, seen = weather(cfg, *start, 0, YEAR, jax.random.key(1))
    assert float(seen[:, 3].max()) > 0, "it never rained, so this test shows nothing"
    assert len(np.unique(seen[:, 4])) > 1, "there was no shock"
    before, after = exact_water(*start), exact_water(*end)
    assert abs(after - before) / before < 1e-3


def test_temperature_stays_sane_and_follows_day_and_season():
    start = terrain.make(CALM, jax.random.key(2))
    _, seen = weather(CALM, *start, 0, 4 * YEAR, jax.random.key(3))
    seen = np.asarray(seen)
    assert np.isfinite(seen).all()
    assert seen[:, 1].min() > -25 and seen[:, 2].max() < 45

    mean = seen[YEAR:, 0].reshape(3, 4, -1).mean((0, 2))        # spring, summer, autumn, winter
    assert mean[1] > mean[0] > mean[3] and mean[1] > mean[2] > mean[3]
    assert 14 < mean[1] < 27 and -4 < mean[3] < 8
    by_hour = seen[YEAR:, 0].reshape(-1, DAY).mean(0)
    assert DAY // 2 <= by_hour.argmax() <= DAY * 5 // 6, "the warmest hour is in the afternoon"


def test_lake_covers_five_to_fifteen_percent_at_the_start():
    for seed in range(4):
        air, _ = terrain.make(CFG, jax.random.key(seed))
        assert 0.05 <= float((air.dirt.water > 0).mean()) <= 0.15


def test_days_are_longest_in_summer_of_the_twelve_day_year():
    days = np.array([float(climate.daylight(CFG, jnp.int32(d * DAY + DAY // 2))) for d in range(24)])
    assert 3 <= days[:12].argmax() < 6 and 9 <= days[:12].argmin() < 12
    np.testing.assert_allclose(days[:12], days[12:], rtol=1e-3)


def test_noon_is_at_twelve_and_the_sun_stands_in_the_south():
    air, _ = terrain.make(CFG, jax.random.key(0))
    heights = [float(climate.sky(CFG, air, jnp.int32(t)).sun_height) for t in range(0, DAY, 10)]
    assert np.argmax(heights) * 10 == DAY // 2
    assert heights[0] < 0
    assert float(climate.sky(CFG, air, jnp.int32(DAY // 2)).sun_direction) == pytest.approx(np.pi, abs=0.05)
    morning = float(climate.sky(CFG, air, jnp.int32(DAY // 3)).sun_direction)
    assert 0 < morning < np.pi, "the sun rises in the east"


def test_drinking_shares_what_is_there():
    air, _ = terrain.make(CFG, jax.random.key(0))
    air = air.replace(dirt=air.dirt.replace(water=jnp.zeros((64, 64)).at[3, 4].set(0.003)))
    pos = jnp.array([[3, 4], [3, 4], [9, 9]])
    air, got = climate.drink(CFG, air, pos, jnp.array([0.002, 0.004, 0.002]))
    np.testing.assert_allclose(got, [0.001, 0.002, 0.0], atol=1e-8)
    assert float(air.dirt.water.min()) >= 0
    air = climate.give_water(CFG, air, pos, got)
    assert float(air.dirt.water[3, 4]) == pytest.approx(0.003, rel=1e-5)


# ---- plants ----

def test_nothing_grows_in_the_dark_or_in_the_cold():
    _, land = terrain.make(CFG, jax.random.key(0))
    for sky in (fair_weather(CFG, light=0.0), fair_weather(CFG, air=2.0)):
        after, sun, heat = plants.step(CFG, land, sky, jnp.int32(DAY), jax.random.key(1))
        assert float(sun) == 0 and float(heat) > 0
        for name in ("grass", "bush", "tree"):
            assert float(getattr(after, name).sum()) < float(getattr(land, name).sum())


def test_trees_shade_grass():
    _, land = terrain.make(CFG, jax.random.key(0))
    flat = jnp.ones((64, 64))
    land = land.replace(grass=flat, bush=0 * flat, soil_water=0.6 * flat, nutrient=0.5 * flat)
    sky, t = fair_weather(CFG), jnp.int32(DAY)
    open_land = plants._growth(CFG, land.replace(tree=0 * flat), sky, t)[2].sum()
    forest = plants._growth(CFG, land.replace(tree=40 * flat), sky, t)[2].sum()
    assert float(forest) < 0.5 * float(open_land)


def test_good_patches_stay_put_without_food_shift_and_move_with_it():
    early, late = jnp.int32(0), jnp.int32(YEAR // 4)
    still = CFG.replace(food_shift=0.0)
    np.testing.assert_allclose(plants.good_patches(still, early), plants.good_patches(still, late))
    moved = jnp.abs(plants.good_patches(CFG, early) - plants.good_patches(CFG, late))
    assert float(moved.max()) > 0.3


def test_grazing_is_fair_and_never_more_than_there_is():
    _, land = terrain.make(CFG, jax.random.key(0))
    land = land.replace(grass=jnp.zeros((64, 64)).at[5, 5].set(1.0).at[6, 6].set(2.0),
                        fruit=jnp.zeros((64, 64)).at[5, 5].set(3.0))
    pos = jnp.array([[5, 5], [5, 5], [6, 6], [7, 7]])
    after, grass, fruit = plants.graze(CFG, land, pos, jnp.array([1.0, 3.0, 0.5, 1.0]),
                                       jnp.array([1.0, 0.0, 1.0, 0.0]))
    np.testing.assert_allclose(grass, [0.25, 0.75, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(fruit, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert float(after.grass.min()) >= 0
    eaten = float(land.grass.sum() - after.grass.sum())
    assert eaten == pytest.approx(float(grass.sum()), abs=1e-5)


def test_felled_wood_leaves_the_tree():
    _, land = terrain.make(CFG, jax.random.key(0))
    land = land.replace(tree=jnp.zeros((64, 64)).at[5, 5].set(30.0))
    after, wood = plants.fell(CFG, land, jnp.array([[5, 5], [5, 5], [1, 1]]), jnp.array([2.0, 0.0, 2.0]))
    assert float(wood[0]) > 0 and float(wood[1]) == 0 and float(wood[2]) == 0
    assert float(after.tree[5, 5] + wood[0]) == pytest.approx(30.0, rel=1e-6)


# ---- fire ----

def burning(cfg, soil_water, rain=0.0, wind=(0.0, 0.0), steps=40):
    """A dry meadow with one burning cell in the middle. Returns the E each cell lost."""
    _, land = terrain.make(cfg, jax.random.key(0))
    flat = jnp.ones((cfg.size, cfg.size))
    land = land.replace(soil_water=soil_water * flat, litter=2 * flat, grass=2 * flat, bush=0 * flat,
                        tree=0 * flat, fire=jnp.zeros_like(flat).at[32, 32].set(1.0))
    sky = fair_weather(cfg, rain=rain)._replace(wind=jnp.array(wind))

    def one(state, key):
        land, objects = state
        land, objects, heat = fire.step(cfg, land, sky, objects, key)
        return (land, objects), heat
    (after, _), heat = jax.lax.scan(one, (land, no_objects(cfg)), jax.random.split(jax.random.key(1), steps))
    lost = np.asarray(4 * flat - after.litter - after.grass)
    np.testing.assert_allclose(float(heat.sum()), lost.sum(), rtol=1e-3)
    return lost


def test_fire_spreads_on_dry_ground_and_not_in_rain_or_on_wet_ground():
    cfg = CFG.replace(lightning_per_day=0.0)
    assert (burning(cfg, 0.1) > 0.1).sum() > 20
    assert (burning(cfg, 0.8) > 0).sum() == 1
    assert (burning(cfg, 0.1, rain=1.0) > 0.1).sum() <= 5


def test_fire_runs_with_the_wind():
    lost = burning(CFG.replace(lightning_per_day=0.0), 0.1, wind=(0.0, 1.5))
    assert lost[:, 33:].sum() > 2 * lost[:, :32].sum()


def test_dry_wood_on_the_ground_burns_into_heat():
    _, land = terrain.make(CFG, jax.random.key(0))
    land = land.replace(fire=jnp.zeros((64, 64)).at[8, 8].set(1.0))
    objects = no_objects(CFG)
    objects = objects.replace(
        alive=objects.alive.at[:3].set(True), pos=objects.pos.at[:3].set(8),
        holder=objects.holder.at[2].set(0), energy=objects.energy.at[:3].set(5.0),
        mass=objects.mass.at[:3].set(1.0), burnability=objects.burnability.at[0].set(0.8).at[2].set(0.8))
    _, after, _ = fire.step(CFG, land, fair_weather(CFG), objects, jax.random.key(0))
    assert float(after.energy[0]) < 5 and float(after.mass[0]) < 1 and bool(after.alive[0])
    assert float(after.energy[1]) == 5, "this one cannot burn"
    assert float(after.energy[2]) == 5, "this one is in someone's hands"


def test_sparks_need_dry_fuel():
    _, land = terrain.make(CFG, jax.random.key(0))
    flat = jnp.ones((64, 64))
    pos, chance = jnp.array([[4, 4]]), jnp.array([1.0])
    dry = land.replace(soil_water=0.1 * flat, litter=3 * flat)
    assert float(fire.ignite(CFG, dry, pos, chance, jax.random.key(0)).fire[4, 4]) > 0
    for hopeless in (dry.replace(soil_water=flat), dry.replace(litter=0 * flat, grass=0 * flat, bush=0 * flat)):
        assert float(fire.ignite(CFG, hopeless, pos, chance, jax.random.key(0)).fire.sum()) == 0


# ---- books ----

def test_energy_and_water_books_close_over_a_year():
    cfg = CFG.replace(lightning_per_day=5.0)                    # enough strikes to have fires in the test
    world, books = empty_world(cfg, jax.random.key(4)), ledger.HostBooks()
    assert books.drift == 0
    for block in range(6):
        after = live(cfg, world, 2 * DAY, jax.random.key(block))
        books.close(world, after)
        world = after
    assert float(books.sun) > 0 and float(books.heat) > 0
    assert books.energy_drift < 1e-3 and books.water_drift < 1e-3
    assert books.drift < 1e-3
    assert float(books.energy_now) == pytest.approx(float(ledger.energy(cfg, world)), rel=1e-4)
    assert float(books.water_now) == pytest.approx(float(ledger.water(cfg, world)), rel=1e-4)

    again = ledger.HostBooks.from_json(books.to_json())
    assert again.drift == pytest.approx(books.drift)


def test_books_notice_energy_from_nowhere():
    world = empty_world(CFG, jax.random.key(0))
    cheat = world.replace(land=world.land.replace(grass=world.land.grass * 2))
    books = ledger.HostBooks()
    books.close(world, cheat)
    assert books.drift > 1e-2


def test_many_worlds_at_once():
    keys = jax.random.split(jax.random.key(0), 3)
    worlds = jax.vmap(lambda key: empty_world(CFG, key))(keys)
    after = jax.vmap(lambda world, key: live(CFG, world, 20, key))(worlds, keys)
    books = ledger.HostBooks()
    books.close(worlds, after)
    assert books.energy_drift.shape == (3,)
    assert books.drift < 1e-3


def test_plants_survive_five_years():
    world = live(CALM, empty_world(CALM, jax.random.key(5)), 5 * YEAR, jax.random.key(6))
    for name in ("grass", "bush", "tree"):
        assert float(getattr(world.land, name).mean()) > 0.1, name
    assert bool(jnp.isfinite(world.land.litter).all())
    for field, most in (("grass", CALM.grass_max), ("bush", CALM.bush_max), ("tree", CALM.tree_max)):
        assert float(getattr(world.land, field).max()) <= most * 1.01


def test_burnt_up_things_are_gone_and_their_energy_is_heat():
    _, land = terrain.make(CFG, jax.random.key(0))
    land = land.replace(fire=jnp.zeros((64, 64)).at[8, 8].set(1.0))
    objects = no_objects(CFG)
    objects = objects.replace(alive=objects.alive.at[0].set(True), id=objects.id.at[0].set(7),
                              pos=objects.pos.at[0].set(8), energy=objects.energy.at[0].set(0.04),
                              mass=objects.mass.at[0].set(0.1), burnability=objects.burnability.at[0].set(1.0))
    burnt_land, after, heat = fire.step(CFG, land, fair_weather(CFG), objects, jax.random.key(0))
    assert not bool(after.alive[0]) and int(after.id[0]) == -1 and float(after.energy[0]) == 0
    plants_burnt = sum(float((getattr(land, n) - getattr(burnt_land, n)).sum())
                       for n in ("litter", "grass", "bush", "fruit", "tree"))
    assert float(heat) == pytest.approx(plants_burnt + 0.04, rel=1e-4)
