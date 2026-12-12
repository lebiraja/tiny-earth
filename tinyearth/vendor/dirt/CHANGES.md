# What we changed in dirt

Copied from dirt c0889c7ef2bcf8b20dce89e97f90d784dbf8ec66 and, for `static.py`, mechagogue
405e116872f30198fd3d67d00a14672041fa6f35. Every file starts with a line naming its origin.

## Fixes
1. **Rain could not last** (`landscape.py`). `raining & raining_neighbors > 3` reads as
   `(raining & raining_neighbors) > 3`, which is never true, so rain survived only where 7 or more
   neighbours were raining. Now `(raining & (n > 3)) | (n > 6)`. Not yet reported upstream.
2. **Stop threshold** (`landscape.py`). `moisture_stop_raining` lacked the `rain_downsample**2` that
   `moisture_start_raining` has, so rain stopped 64 times later than set (16 times at our resolution).
3. **Rain per step and first moisture** (`landscape.py`). `rain_per_step` and `initial_moisture` lacked the
   same factor, so the depth of rain depended on the resolution of the weather map. Both are depth per cell now.
4. **Day length** (`climate_pattern_year.py`, `climate_pattern_day_year.py`, `landscape.py`).
   `get_day_light_length` assumed a 360-step year, returned hours where steps were expected, and the
   light ignored the result, so every day had 12 hours of sun. It now takes the steps of a day and a year,
   returns steps, and `get_angle` stretches the day around noon. The sign is turned so that long days fall
   together with the high sun. `get_day_light_strength` takes the year in the same way.
5. **Light from below the horizon** (`climate_pattern_day_year.py`). Slopes facing the sun's direction stayed
   lit all night. Light is now zero when the sun is down.
6. **Wind spread** (`distribution/ou.py`, `landscape.py`). Wind started with a spread of `wind_std` and then
   settled at `wind_std * sqrt(2 * wind_reversion)`. Both are `wind_std` now.
7. **Diffusion kernel** (`gas.py`). Three weights of 1/3 add up to slightly more than one in float32, which
   makes about 6e-8 of all moisture per step. The centre weight is now what the others leave.
8. **No unfrozen springs or sinks** (`landscape.py`). The division by zero was hidden by `where`, but it
   trips `jax_debug_nans`. The divisor is at least one.
9. **Neighbour counts** (`landscape.py`) use float32, because GPU convolutions of int8 are not supported for
   every layout, and are compared halfway between whole numbers.

## Changed to suit us
- The sun rises in the east (last column) and is south (last row) at noon. Upstream it moves along the rows.
  The direction has its own function, `get_light_direction`, so that the sky can report the same sun.

## Removed
- The import of `dirt.visualization.image`, the five `render_*` functions and the colours in `constants.py`.
- Demo blocks under `__main__` and the `test_*` functions in `spawn.py`: they need matplotlib or functions
  that do not exist.
- `simulate_full_weather_day` (twice) and `simulate_full_climate`: they call `weather_step`, which does not exist.
- An invalid escape sequence in a docstring of `climate_pattern_day.py`.
