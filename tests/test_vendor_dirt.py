"""The fixes in the copied climate code. Each of the first tests fails on the code as we found it."""
import jax
import jax.numpy as jnp
import numpy as np

from tinyearth.config import Config
from tinyearth.vendor.dirt.gridworld2d.climate_pattern_day_year import get_light_direction, light_step
from tinyearth.vendor.dirt.gridworld2d.climate_pattern_year import get_day_light_length
from tinyearth.vendor.dirt.gridworld2d.gas import make_gas
from tinyearth.world import climate

CFG = Config(size=64)
DAY, YEAR = CFG.steps_per_day, CFG.steps_per_year
LAND = climate._landscape(CFG)


def calm_start():
    """Flat dry land without wind."""
    return LAND.init(jax.random.key(0)).replace(time=jnp.int32(0), wind=jnp.zeros(2))


def test_rain_lasts_while_four_neighbours_rain():
    # A patch of 6 x 6 between the thresholds that start and stop rain. With the old expression only
    # cells with 7 raining neighbours stay, so the patch is gone after three steps.
    state = calm_start()
    patch = jnp.zeros((16, 16), bool).at[5:11, 5:11].set(True)
    state = state.replace(raining=patch, moisture=jnp.full((16, 16), 0.005 * climate.AREA))
    step = jax.jit(LAND.step)
    for i in range(10):
        state = step(jax.random.key(i), state.replace(wind=jnp.zeros(2)))
    assert int(state.raining.sum()) >= 24


def test_rain_stops_at_its_own_threshold():
    state = calm_start()
    below = 0.5 * climate.RAIN_UNTIL * climate.AREA
    state = state.replace(raining=jnp.ones((16, 16), bool), moisture=jnp.full((16, 16), below))
    state = jax.jit(LAND.step)(jax.random.key(0), state)
    assert not bool(state.raining.any())


def test_day_length_follows_the_configured_year():
    quarter, three_quarters = YEAR // 4, 3 * YEAR // 4
    np.testing.assert_allclose(get_day_light_length(jnp.int32(0), DAY, YEAR), DAY / 2, rtol=1e-5)
    np.testing.assert_allclose(get_day_light_length(jnp.int32(quarter), DAY, YEAR), DAY * 10 / 24, rtol=1e-5)
    np.testing.assert_allclose(get_day_light_length(jnp.int32(three_quarters), DAY, YEAR), DAY * 14 / 24, rtol=1e-5)
    np.testing.assert_allclose(get_day_light_length(jnp.int32(YEAR + 100), DAY, YEAR),
                               get_day_light_length(jnp.int32(100), DAY, YEAR), rtol=1e-4)


def test_the_sun_is_up_for_as_long_as_the_day_length_says():
    times = jnp.arange(DAY)
    for length in (100.0, 140.0):
        up = jax.vmap(lambda t: get_light_direction(DAY, length, t, 0.7))(times)[:, 2]
        assert abs(int((up > 1e-4).sum()) - length) <= 2
        assert abs(int(jnp.argmax(up)) - DAY // 4) <= 1


def test_no_light_on_slopes_at_night():
    facing_south = jnp.array([0.9, 0.0, 0.436]).reshape(1, 1, 3)        # a steep slope
    noon, midnight = DAY // 4, 3 * DAY // 4
    assert float(light_step(DAY, facing_south, DAY / 2, noon, 0.7)[0, 0]) > 0.5
    assert float(light_step(DAY, facing_south, DAY / 2, midnight, 0.7)[0, 0]) == 0


def test_spreading_gas_is_neither_made_nor_lost():
    gas = make_gas((64, 64), downsample=4, boundary="collect", max_wind=4)
    start = jax.random.uniform(jax.random.key(0), (16, 16))

    def step(grid, key):
        blow, spread = jax.random.split(key)
        return gas.step(spread, grid, wind=3 * jax.random.normal(blow, (2,))), None

    end, _ = jax.lax.scan(step, start, jax.random.split(jax.random.key(1), 5000))
    before, after = np.asarray(start, np.float64).sum(), np.asarray(end, np.float64).sum()
    assert abs(after - before) / before < 1e-4


def test_frozen_springs_and_sinks_do_no_harm():
    state = calm_start()
    state = state.replace(water=jnp.ones((64, 64)), moisture=jnp.zeros((16, 16)),
                          temperature=jnp.full((16, 16), -1.0 * climate.AREA))
    after = jax.jit(LAND.step)(jax.random.key(0), state)
    assert bool(jnp.isfinite(after.water).all())
    np.testing.assert_allclose(float(after.water.sum() + after.moisture.sum()), 64 * 64, rtol=1e-5)
