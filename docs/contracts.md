# Contracts between the parts

Written before the code, so the parts can be built at the same time. `tinyearth/config.py`, `layout.py`,
`state.py`, `docs/API.md`, `web/src/net/types.ts` and `web/src/store.ts` are fixed. If one of them is
wrong, say so in the report instead of changing it alone.

## Rules for all engine code
- Pure functions on arrays. `cfg` is static. No Python branch on an array value. Fixed shapes only.
- Everything handles one world. `jax.vmap` adds the worlds axis outside.
- Every creature rule is masked by `alive`. Every function that uses chance takes `key`.
- **Energy is never made or lost silently.** Energy moves between arrays, or is added to `books.heat`.
  Plants add to `books.sun` what they capture. Helpers outside the world add to `books.added`.
- **Water likewise:** climate water + moisture + soil water + creature water is constant. An object's `wetness` is only a property and holds no counted water.
- Several creatures may want the same thing in one step. Share plants and water in proportion to what each
  asked for. For one object or one partner, a random priority decides. Never let slot order decide.
- Physics never reads `objects.origin` and no code branches on a material name.
- Short modules, plain names, comments only where the reason is not obvious.

## Engine functions

| Module | Function |
|---|---|
| `world/terrain.py` | `make(cfg, key) -> (climate, land)`: new land, weather at rest, plants at a natural start |
| `world/climate.py` | `step(cfg, climate, land, t, key) -> (climate, land)` sun, wind, rain, rivers, soil water, shocks · `sky(cfg, climate, t) -> Sky` · `drink(cfg, climate, pos, want) -> (climate, got)` · `give_water(cfg, climate, pos, amount) -> climate` · `total_water(cfg, climate, land)` · `WATER_PER_BODY` converts a full body's water to map units |
| `world/plants.py` | `step(cfg, land, sky, t, key) -> (land, sun, heat)` growth, seeds, dormancy, fruit, rot · `graze(cfg, land, pos, want_grass, want_fruit) -> (land, got_grass, got_fruit)` · `fell(cfg, land, pos, force) -> (land, wood_energy)` · `add_litter(cfg, land, pos, energy) -> land` |
| `world/fire.py` | `step(cfg, land, sky, objects, key) -> (land, objects, heat)` · `ignite(cfg, land, pos, chance, key) -> land` · `warmth(cfg, land) -> (S,S)` degrees added near fire |
| `world/ledger.py` | `energy(cfg, world) -> scalar` total stored E · `water(cfg, world)` · `class HostBooks` (float64, outside JAX): `.close(world_before, world_after)`, `.drift` |
| `life/senses.py` | `observe(cfg, world, sky, smell) -> (N, N_SENSES)`, each roughly -1..1 |
| `life/smell.py` | `maps(cfg, world, sky) -> (S//4, S//4, 6)` smells carried by the wind, computed from what is there now |
| `life/body.py` | `live(cfg, world, sky, actions, key) -> (world, cause (N,))` burning, warmth, water loss, sleep, healing, illness, ageing, growth, drives and `feeling`; returns causes but does not remove anyone |
| `life/actions.py` | `apply(cfg, world, sky, actions, key) -> (world, ActionLog)`: moving, then all hand actions. Calls `things.objects` for object acts and `life.birth.conceive` for mating. `ActionLog` = the `attacked, used, used_gain, made*` fields of `StepLog` |
| `life/genome.py` | `random(cfg, species, key, n) -> Genome` · `child(cfg, mother, father, key) -> Genome` (all batched over n) · `relatedness(cfg, genome_a, genome_b)` · `harm(cfg, genome) -> (n,)` 0..1 · `trait(genome, name)` squashed value |
| `life/birth.py` | `conceive(cfg, world, mother_mask, father_slot, key) -> world` · `step(cfg, world, cause, key) -> (world, BirthLog)` removes the dead (body becomes a carcass object plus litter), gives birth, weans · `populate(cfg, world, counts, key) -> world` random creatures of any age · `place(cfg, world, species, genomes, females, pos, key) -> world` · `top_up(cfg, world, minimum, key) -> (world, added)` |
| `brain/network.py` | `think(cfg, genome, mind, x, alive, key) -> (mind, Actions, choice)` for one species; `choice` carries what `learn` needs |
| `brain/learning.py` | `learn(cfg, genome, mind, feeling, x, alive) -> mind`: uses traces and `expected` from the last step with the feeling that followed · `remember(cfg, genome, mind, choice, alive) -> mind`: updates traces · `copy(cfg, genome, mind, seen_actions, seen_weight, alive) -> mind` |
| `brain/mind.py` | `tick(cfg, world, x, key) -> (world, Actions)` runs learn, think, remember and copy for all three pools · `blank(cfg, species) -> Mind` · `clear(cfg, pool, newborn_mask) -> pool` |
| `things/materials.py` | Natural materials as property rows: `STONE, WOOD, FIBRE, BONE, HIDE, MEAT`, `make_row(...)` |
| `things/objects.py` | `add(cfg, objects, next_id, wanted_mask, rows, step) -> (objects, next_id, slots)` · `pick_up, drop, hit, join, rub, eat, give` each `(cfg, world, ...) -> ...` batched over creatures · `step(cfg, world, sky, key) -> (world, heat)` rot, drying, wear, following the holder · `shelter(cfg, objects) -> (S,S)` 0..1 wind and cold blocked · `senses(objects, slots) -> (N, 8)` |
| `step.py` | `new_world(cfg, key) -> World` · `step(cfg, world, key) -> (World, StepLog)` · `block(cfg, worlds, keys, n) -> (worlds, StepLog)` scan of vmap, jitted |

Order inside `step`: climate, plants, fire, smell and senses, `mind.tick`, `actions.apply`, `body.live`, `birth.step`,
`objects.step`, books, log.

## Who reads `feeling`
`body.live` writes `feeling` at the end of step t. `mind.tick` reads it at step t+1, before new actions are chosen. A newborn's is zero.

## Runs on disk
`runs/<id>/config.json` (`config`, `kind`, `worlds`, `created`, `seed`, `note`), `status.json`, `snapshots/<step>.npz` (whole `World`, with worlds axis),
`events.sqlite`, `live.npz` (newest sample while evolving, written then renamed), `books.json`. `runs/gpu.lock` is held by the one GPU job.

| Module | Function |
|---|---|
| `run/snapshots.py` | `save(path, worlds)`, `load(cfg, path)`, `prune(folder, keep=50)` |
| `run/events.py` | `class Events(folder)`: `.add_block(step, log)`, `.history(world)`, `.read(world, after, limit, kinds)`, `.family(world, species)`, `.objects(world)`, `.worlds()` |
| `run/session.py` | `class Session(folder)`: `.advance(n)`, `.save()`; used by both the server and the CLI, so runs are continued by one code path |
| `run/guard.py` | `gpu_temperature()`, `wait_until_cool()`, `lock()` |
| `run/__main__.py` | CLI: `new`, `evolve`, `founders`, `continue` |
| `lab/__main__.py` | CLI: `gate <n>`, `bench` |

## Frontend
Root `web/src/main.tsx` mounts `App.tsx`. `net/connect.ts` exports `connect()`: opens the socket, decodes frames into the store, replaces `send`.
`net/api.ts` exports typed `get*` functions for every HTTP path. With `?demo=1`, `net/demo.ts` feeds invented data instead and
`connection` is `'demo'`; the UI must say clearly that it is made-up data.

| File | Export | Props |
|---|---|---|
| `map/WorldMap.tsx` | `WorldMap` | none, reads the store |
| `map/markers.ts` | `drawPortrait(canvas, creature-like)` | used by panels to draw the same figure as the map |
| `brain/BrainView.tsx` | `BrainView` | none |
| `panels/*.tsx`, `pages/*.tsx` | one component per file | none, unless local |

Look: `theme/tokens.css` holds all colours, sizes and fonts. No other colour literals in components; the map's shader palette lives in `map/palette.ts`.

## Natural supply of loose materials
`step.new_world` scatters stones, sticks and fibre. `step.step` then runs `nature(cfg, world, key) -> world` right after `objects.step`, so
they never run out for good: a little stone weathers out of steep ground, and dead grass and bush leave fibre. Fibre energy is taken
from `land.litter` on that cell, never made. Each kind stops appearing once enough of it lies loose, so objects creatures make always
have free slots. The rule is the same everywhere and never depends on where creatures are. These objects have `maker` -1 and are not in `made`.
