# Physics of the world: weather, water, plants, fire, books

Code: `tinyearth/world/`. Weather is dirt's landscape (`tinyearth/vendor/dirt`, MIT, changes in its `CHANGES.md`).
None of these constants has been checked by running the code yet. The ones marked **calibrate** are best guesses.

## Units
| Quantity | Unit |
|---|---|
| time | 1 step = 6 min, 240 steps a day, 12-day year, seasons of 3 days (spring, summer, autumn, winter) |
| space | 1 cell = 2 m. Weather maps are coarse: one value per 4 x 4 cells (`COARSE`) |
| height, water | metres. `Sky.water` and `climate.dirt.water` = depth of standing water on a cell |
| water in soil | `land.soil_water` 0..1 of `SOIL_CAPACITY` = 0.1 m |
| water in a body | `WATER_PER_BODY` = 0.01 m: 40 litres over a 4 m² cell. Callers convert, all climate functions take metres |
| temperature | degrees C. One dirt unit = 20 C (`DEGREES`). dirt stores sums over the 16 cells of a coarse cell |
| energy | E, as in `config.py` |

Step 0 is midnight on the first day of spring. Noon is step 120. Midsummer falls near day 4.25 (mid-summer), midwinter near day 10.25.

## Sun
dirt's time = our step + 5 days - 60 steps (`climate._solar_time`), so that its day starts at 6:00 and its year in mid-autumn.
- Day length `L = (12 - 2 sin(2π t'/Y)) h`: 14 h at midsummer, 10 h at midwinter.
- Sun angle in the day runs 0..π over the `L` daylight steps centred on noon, π..2π over the night.
- Season angle `s = 0.73 + 0.41 sin(2π t'/Y)` (latitude 42°, tilt 23.5°). Direction (south, east, up) =
  `(sin s, cos a cos s, sin a cos s)`. Noon height on flat ground: 0.95 at midsummer, 0.42 at midwinter.
- Light = max(0, normal · sun) and 0 when the sun is down, times shade `1 - 0.25 cloud - 0.25 rain`.
- `Sky.sun_direction` = azimuth from north, clockwise. `Sky.sun_height` = up component.

## Temperature
Each coarse cell moves toward `T* = dark + (4/π) · light · absorption` by a share `1/τ` per step.

Mean daily light on flat clear ground (`A · 2/π · L/24`): summer 0.95·0.637·0.583 = 0.352, winter 0.418·0.637·0.417 = 0.111.
Cloud takes about 15% off: summer 0.30, winter 0.094, year 0.197.

- τ (ground) = 0.83 day = 200 steps. Daily cycle: ωτ = 2π/240·200 = 5.2, amplitude kept 1/√(1+5.2²) = 0.19.
  Yearly cycle: ωτ = 2π/2880·200 = 0.44, amplitude kept 0.92, **lag 0.79 day** (well under a 3-day season).
- Degrees per unit of daily light: `K = 20 · 1.273 · 0.85 · absorption`. Summer mean 20 C and winter mean 2 C need
  `K · (0.30 - 0.094) · 0.92 = 18`, so K = 95 and **absorption = 4.4**.
- `dark` = 11 - 95 · 0.197 = **-7.8 C** at lake level, 4 C colder on the highest ground (20 m).
- Daily swing: summer 0.95 · 0.5 · 95 · 0.19 = ±8.5 → 11.5 to **28.5 C**; winter 0.42 · 0.45 · 95 · 0.19 = ±3.4 → **-1.4 C** nights.
- Lakes: τ = 2.5 days, absorption 4.0. They lag about 2 days and swing less, so they freeze rarely.
- Heat spreads with diffusion 0.05 and moves with 5% of the wind: about 10 cells in τ.
- Each world is warmer by `mild` ~ N(0, 1) C · `climate_seed_variation`. **calibrate** absorption and dark if the
  seasonal means come out wrong; the test `test_temperature_stays_sane_and_follows_day_and_season` checks them.

## Water
All moves below take from one store and add to another, so `total_water` stays constant up to float32 rounding.

| Flow | Rule |
|---|---|
| rivers | dirt `flow_step`: water moves to each lower neighbour by `min(0.2 · height difference, water/4)`, ice at 0.001 |
| springs | 3 per 128² on the highest 15% of the land. 12 sinks in the lake (weighted by depth²) send up to 0.05 m per spring per step to the springs, when neither is frozen |
| evaporation | open water, coarse: `0.04 m/day · clip(T/40 C, 0, 1)`, not while raining |
| soil drying | `soil_water · 0.04 m/day · clip(T/40 C)`, only where no water stands (1 + 1·drought) |
| soaking | standing water into thawed soil, up to 0.48 m/day, until the soil is full |
| drainage | soil above 0.6 loses 25%/day of the excess to the springs (ground water) |
| seeping | soil exchanges 4% per step with the four neighbours (river banks stay wet) |
| rain | moisture > 6 mm (· 1.25 on low ground) starts rain, < 1.5 mm stops it; 2 mm/h. Rain cells need 4 raining neighbours to last, 7 to start by themselves, and move with the wind |
| beyond the map | vapour leaves at 0.5/day and comes back at 0.25/day from `away`, so normally `away` ≈ 2 × moisture |

Rain budget: evaporation at a mean 12 C is about 12 mm/day from open water and 6 mm/day from soil at 0.5. Rain at
48 mm/day while it rains then falls about 12% of the time, as showers of 4-6 mm every day or two. **calibrate**.
Lake: the lowest 8% ± 2% of cells start under water (mean depth about 1.3 m); with rivers 5-15% of cells are wet.
Snow = frozen water: `Sky.snow = clip(depth / 5 mm) · clip(-air / 1 C)`.

## Shocks
Rate `shock_rate_per_year`; kind uniform; strength 0.6..1; fade over the last 30 steps. They touch only wind, heat and vapour.
| Shock | Days | Effect |
|---|---|---|
| storm | 0.5 | wind pushed to 2.5 cells/step along its direction; vapour from beyond the map comes in 21 times faster (a few mm of extra rain) |
| drought | 2.5 | +4 C; vapour blown out 11 times faster and none comes back, so no rain; soil dries twice as fast |
| cold snap | 1.5 | -10 C |
Heat shifts are added at the rate the surface follows (`1/τ`), so the air settles that many degrees away.
`climate.shock(state)` gives the code, `climate.SHOCKS` the names.

## Plants (E per cell)
Best growth per step `G = growth_per_day/240 · light/0.35 · warm · fed · (water < 0.1 m)` with
`warm = ramp(air, 4, 18 C) · (1 - ramp(air, 34, 44 C))` and `fed = 1.2 n / (n + 0.2)`.
Light is taken top down: tree `0.8 T/(T+10)`, bush `(1 - tree) 0.5 B/(B+2)`, grass the rest `· G/(G+0.5)`.
Each kind grows `G · its light · ramp(soil, its range) · (1 - P/max)`; grass also `· good_patches`.
Soil ranges: tree 0.3..0.6, bush 0.15..0.5, grass 0.05..0.4.

| | breathes (heat) /day | drops (litter) /day |
|---|---|---|
| grass | 0.02 | 0.03 |
| bush | 0.01 | 0.015 |
| tree | 0.0007 | 0.0013 |
Breathing runs at 0.2..1 with warmth (dormancy). Frost triples dropping; standing water adds 1/day (trees 0.1).

Equilibria in a good summer (G ≈ 0.24 E/day): grass about 1.9 E in the open, trees about 33 E.
- Seeds: 5% of all growth is moved by one random wind-driven shift of the whole map per step (wraps at the edges, so none is lost).
- Fruit from 0.375 to 0.75 of the year (midsummer to the end of autumn): 80% of bush growth goes to fruit, plus 10% of the bush per day. Fruit falls at 0.1/day in season, 0.6/day after.
- Litter rots at 0.12/day · (0.1 + 0.9 ramp(air, 0, 25 C)) · (0.3 + 0.7 soil) into heat; nutrient gets 0.05 per E rotted and
  loses 0.05 per E grown; it drifts 5%/day toward 0.5; ash fades 50%/day and gives 0.3 of it as nutrient.
- `good_patches = 0.3 + 0.7 · (0.5 + 0.5 sin(x + φ) cos(y - φ))`, patches 48 cells apart, `φ = 2π · food_shift · t / Y`.
  `food_shift` = patch widths moved per year; 0 = fixed. The mean is the same for every value.
- Float32 cannot store a small change to a large tree. What rounding drops is counted as heat, so the books stay exact.

`graze`, `fell`, `drink` share by `climate.take_shared`: if creatures on one cell ask for more than there is, each gets the same share of what it asked.
`fell`: wood = 0.6 E per unit of force above 0.5 (a bare adult fist is about 1).

## Fire
- Fuel a full fire takes per step: litter 0.15, bush 0.08, grass 0.2 · (0.3 + 0.7 dryness), ground objects 0.05 · burnability · (1 - wetness), fruit 0.1, trees 0.03 · fire².
  Dryness = `1 - ramp(soil, 0.2, 0.7)`.
- Intensity moves 30% per step toward `min(fuel / 0.25 E, 1) · (1 - 0.95 rain)(1 - snow)(no standing water)`; out below 0.06.
- A cell catches with chance `0.5 · upwind-weighted mean of the 4 neighbours · dryness · open air · fuel share`. Wind of 1.5 cells/step nearly stops spread against it.
- Lightning: chance `lightning_per_day / 240` per step while it rains anywhere, at one random cell; it catches with chance dryness · fuel share.
- Burnt E is heat; ash += 0.15 per E. An object with less than 0.05 E left is removed (`alive` False, `id` -1), its rest is heat.
- `warmth` (degrees added to the air) = `30 f + 60 · mean4(f) + 20 · mean4(mean4(f))`, at most 80:
  **about 35 on a full fire, 15 beside it, 2.5 diagonally**. The cooking threshold in `things/ageing.py` (10) is passed on the fire and beside it.
- `ignite`: each spark catches with `chance · dryness · fuel share` of its cell.

## Books (`ledger.py`)
- Energy stores: grass, bush, fruit, tree, litter, `alive · (energy + flesh + milk)`, `alive · objects.energy`.
- Water stores: standing water, moisture, `away`, soil water, `alive · water · WATER_PER_BODY`. An object's wetness holds no water.
- `HostBooks.close(before, after)` sums in float64 per world.
  `energy drift = |now - (start + sun + added - heat)| / max(sun so far, now)`, `water drift = |now - (start + water_added)| / now`.
  `.drift` is the worst over both and all worlds. `to_json()` / `HostBooks.from_json()` for `books.json`.
