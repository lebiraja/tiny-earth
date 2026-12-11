# 002 Tiny Earth: build plan

## Context

Lebi wants a small piece of Earth on an RTX 4050 (6 GB) where plants, animals and two humans live
under consistent physics. Each animal and human has its own small neural network. Nobody programs
what they do. They should learn, breed and invent, and we should be able to see how their neurons
make it happen. Research is done (`002-tiny-earth/docs/`). This plan covers the engine, the
networks, the frontend and the order of work.

**What success looks like:** a world worth watching from stage 1, and honest tests at every stage
that show whether evolution, learning and invention really happened.

## Decisions (confirmed by Lebi, 2026-12-11)

| Topic | Decision |
|---|---|
| Founders | Ancestors evolve their own instincts first, then one male and one female start the real world |
| Invention | Material properties, no recipe list |
| View | 2D in the browser first, 3D as the last stage |
| Engine | Our own in JAX, reusing `dirt`'s climate code with credit |
| `life-simulation` | Rewrite its ideas, copy no code, credit it clearly (it has no licence) |
| Animals | One grazer (deer-like), one predator (wolf-like) |
| World | 128 x 128 cells for building, 256 x 256 for the real runs |
| Protection | The same couple in many parallel worlds; follow the ones that last. No rescue |
| Your role | **Watch only.** The page has no control that changes a world |
| Life | 1 step = 6 simulated minutes, 240 steps a day, 12-day year (four 3-day seasons), adult at 15 |
| Style | Hand-painted field map |
| Running | Overnight GPU runs are fine; public MIT repo; LEARN.md |

Defaults I chose: port 8102 on localhost, predators can hunt humans, violence between humans is
physically possible, inbreeding has a real genetic cost, and no language model anywhere.

### Corrections to the research docs (done)
- **`dirt` and `mechagogue` are MIT**, declared in their `pyproject.toml`. The docs had said "no licence".
- **"1x to 100x" does not fit.** At 1 step = 6 minutes, 100x shows one step every 3.6 seconds. Speeds
  become *one day per minute* (4 steps/s), *5 days per minute*, *25 days per minute* and *full speed*.
- `docs/idea.md` mentioned playing with a world. Now watch only. Switching neurons off survives only as
  an offline lab test on a saved copy.

## Architecture

```
 evolve (CLI, overnight) ─┐            one GPU job at a time (file lock)
 lab    (CLI, controls)  ─┼─> tinyearth engine (JAX, pure functions) ─> runs/<id>/
 server (FastAPI, :8102) ─┘        step(world_state, key) -> world_state      ├ config.json
        │  WebSocket: binary map and creature frames, JSON for the rest       ├ snapshots/*.npz
        v                                                                     └ events.sqlite
 web (TypeScript, React, three.js), built into static files served by the server
```

- **One pure step function.** `jax.lax.scan` runs blocks of steps on the GPU and `jax.vmap` runs
  many worlds. Watching, evolving and lab tests all call the same step, so they cannot drift apart.
- **Fixed-size arrays.** Each species has slots with an `alive` mask. Nothing is resized in the loop.
- **One run at a time on the GPU.** During an overnight run the server shows samples of that run.

### Repo layout (own git repo in `002-tiny-earth/`, like 001)

```
tinyearth/
  config.py            every constant, hashed into each run
  world/  climate.py plants.py fire.py ledger.py terrain.py
  life/   body.py senses.py actions.py genome.py birth.py species.py
  brain/  network.py learning.py drives.py
  things/ materials.py objects.py
  step.py              the order of one step
  run/    evolve.py founders.py snapshots.py events.py guard.py
  lab/    controls.py discoveries.py neurons.py report.py
  serve/  app.py frames.py
  vendor/dirt/         copied MIT files + LICENSE + CHANGES.md
web/src/  map/ panels/ brain/ pages/ net/ theme/
tests/  docs/  runs/ (ignored)  Dockerfile  docker-compose.yml  CREDITS.md  LICENSE  LEARN.md
```

Image: `python:3.12-slim` with `jax[cuda13]==0.12.1` (needs driver 580 or newer; this laptop has 620). A Node
stage builds the web files. Services: `earth` (server, healthcheck, `gpus: all`) and, under a `dev` profile,
`web` (Vite). `evolve`, `lab` and `pytest` run through `docker compose run --rm earth ...`.

## The world

### Reused from dirt (`sources/gpu-ecosystem/dirt/dirt/`, MIT)
Copy `gridworld2d/{landscape,gas,water,geology,perlin_noise,grid,spawn,erosion,dynamics,observations,climate_pattern_day,climate_pattern_day_year,climate_pattern_year}.py`,
`distribution/{ou,stochastic_rounding}.py`, `constants.py`, and `mechagogue/static.py`.
This gives terrain, rivers, ice, sun angle, clouds, wind, temperature, evaporation, rain and smell.

Changes, each listed in `vendor/dirt/CHANGES.md`:
1. Remove the renderer import.
2. Fix rain: `raining & raining_neighbors > 3` is read as `(raining & n) > 3`, which is never true, so
   rain survives only where 7 or more neighbours are raining. Add a regression test. Offer the fix upstream, with Lebi's OK.
3. `get_day_light_length(t)` ignores the year setting. Pass in the 12-day year.
4. Retune: one dirt cell is 10 cm, ours is about 2 m. Temperature has to follow 3-day seasons.
5. Turn off its energy and biomass layers. Ours replace them.

### Written by us
| Part | Rule |
|---|---|
| Soil | Moisture soaks in from rain and rivers; nutrients return from dung, carcasses and ash |
| Grass, berry bush, tree | Grow with light x water x warmth x nutrients, spread seeds, go dormant in the cold. Trees give wood |
| Sudden change | Storm, drought, cold snap and flood come from rare shifts in the wind and moisture inputs, not from effects placed on creatures |
| Fire | Starts from lightning or sparks; spreads by dryness, fuel and wind; leaves ash |
| Moving food | Best patches shift with season and weather, so memory and learning can pay |

**The ledger:** sunlight in = energy stored + heat lost, and water is constant. It is tested on every commit and
logged in every run. A run whose books drift more than 0.1% is marked invalid.

## Bodies

Energy, water, core temperature, fatigue, injury, illness, age, sex, pregnancy, milk, carried object.

- Moving, thinking, growing, keeping warm and healing all cost energy. Bigger brains cost more.
- Death comes from starving, thirst, cold, heat, injury, illness or age (emevo's Gompertz hazard, Apache-2.0).
- Humans: child until 15, fertile from 15 to about 45, pregnant for 3/4 of a year. Infants live on milk and
  shared food. Animals grow up in about 1 year.
- **Inbreeding:** 32 hidden gene pairs, some carrying harmful recessive variants. Closely related
  parents more often pass on two bad copies. The cost emerges instead of being a penalty we set.

## The brain

One design for all species: 64 hidden neurons for humans, 32 for animals.

```
 senses (~230)  ->  hidden (64, recurrent)  ->  move 6 | hand 10 | sound 5 | value 1
 h = (1-a)*h + a*tanh(Wi*x + (Wr + Lr)*h + b)        W = born with,  L = learned in life
 out = (Wo + Lo)*h                                   a = each neuron's own memory speed
```

| Senses | Size |
|---|---|
| Sight: 8 directions x near/far x 10 channels (grass, berry, tree, water, slope, fire, object, 3 species), turned to face forward, weaker at night | 160 |
| Own cell and body needs | ~22 |
| Held object and object underfoot: 8 properties each | 16 |
| Two nearest creatures: direction, size, relatedness, what they are doing and holding | ~20 |
| Sound and smell | 12 |

| Output | Choices |
|---|---|
| Move | stay, forward, left, right, back, sleep |
| Hand | nothing, pick up, drop, eat, drink, hit, join, give, mate, rub |
| Sound | silent, or one of 4 tones with no meaning |

"Hunt", "cook" and "build" are never actions. They are names the lab gives to sequences afterwards.

### Three kinds of learning
1. **Evolution.** The genome holds `W`, `b`, `a`, learning speeds, trace length, the reward weights and a few body traits. A child gets
   each neuron whole from one parent, plus mutation. Mutation size evolves too.
2. **Lifetime.** Feeling = drop in hunger, thirst, cold, pain and loneliness, weighted by *inherited*
   reward weights (emevo's idea, so evolution decides what feels good). Surprise = feeling + expected future - expected before.
   Output connections learn by actor-critic with eligibility traces; recurrent ones by surprise x recent activity. No backpropagation, so it
   runs for every creature at every step. `L` starts at zero at birth and is never inherited. Learning speed also starts at zero, so evolution must choose learning.
3. **Culture (stage 6).** Seeing a neighbour act can nudge the same connection by an inherited "copying" strength that starts at zero.

## Things and invention

Up to 1,024 objects per world. Each stores its maker, its parent objects and: mass, length, hardness, brittleness, sharpness,
flexibility, burnability, food energy, wetness and wear. Raw materials: stone, wood, plant fibre, bone, hide, meat.

| Act | Calculated result |
|---|---|
| Hit A with B | Force from strength, mass and length of B. If it beats A's toughness, A splits. Hard and brittle pieces come out sharp. Mass is conserved |
| Join A and B | Length, mass and edge come from the parts. The grip depends on how flexible and long one part is, so fibre ties well and stone does not |
| Hit a creature or carcass | Damage from force and sharpness. Length adds reach |
| Rub or hit hard things near dry fuel | Small chance of sparks |
| Near fire | Warms bodies. Heated meat gives more energy and less illness |
| Piled or carried objects | Block wind and hold heat |

All equations go in `docs/physics.md`. A test fails if code ever branches on a material's *name*.
`lab/discoveries.py` finds inventions afterwards: new property groups, depth of parent objects, reuse, and survival benefit against a control.

## Ancestors, founders, survivors

1. **Ancestor phase:** 8 to 16 hidden worlds starting from random brains. Below a minimum population,
   new random creatures are added. That help is logged and must be **off** before the phase can pass.
2. **Founders:** one adult male and one adult female from the *same* world but different families. Different
   worlds evolve incompatible brain wiring, so their children would not work.
3. **Real world:** the couple is copied into 16 worlds with different weather and land. Grazers, predators and plants are already settled there.
4. **Survivors:** the Worlds page ranks them by generations reached. You can watch any of them.

## Frontend

TypeScript, React, Vite, zustand and three.js. The 2D map uses a flat camera in three.js, so the 3D stage reuses the scene.
Use the `unslop` and `dataviz` skills when building it.

**Data:** binary frames. Land once at the start; plants, water and weather at 2 per second; creatures at up to 20 per second (about 12 KB each),
smoothed between steps. Brain data is sent only for the selected creature. Format in `docs/API.md`.
The page only sends: choose run, world, creature, speed, pause. Server tests confirm no message can change a world.

| Page | Contents |
|---|---|
| **Map** (home) | The painted world fills the screen. Earthy height colours, hill shading from the real sun, water, trees and bushes, snow, rain, cloud shadows, night. Small readable figures with poses for walking, sleeping, hitting, eating and carrying. Zoom to one creature |
| Top bar | Season and day, weather, world name, speed, pause |
| Creature panel | Body needs, what it senses, what it is doing, what it holds, parents and children |
| **Brain view** | Senses -> 64 neurons -> actions, live. Switch between *born with* and *learned in life*. Click a neuron for what it responds to most, with the strength of the link |
| Timeline (bottom) | Populations over time, marked with births, deaths, storms and firsts. Click to open the nearest saved moment as a copy |
| Family | Family tree coloured by brain similarity |
| Discoveries | New kinds of objects and behaviours: who, when, who used them later |
| Worlds | All parallel worlds side by side, with survival curves |
| Lab | Each stage's test with its control and pass or fail, including failures |

## Stages and gates

Pass marks are written to `docs/gates.md` **before** each test. Every test uses at least 20 unseen seeds, a control and a confidence interval.
If a gate fails twice, I stop and bring Lebi the options.

| # | Build | Gate |
|---|---|---|
| 0 | Repo, Docker, vendored climate, plants, ledger, map page | 100 years without runaway climate; ledger within 0.1%; at least 1,000 steps/s at 128 x 128; looks right in the browser |
| 1 | Grazers: body, senses, brain, genome, birth, creature panel, brain view, `evolve` | Evolved grazers live at least 2x longer than random ones on unseen maps; population lasts 50 years with no help |
| 2 | Predators, smell, sound, carcasses, timeline | Both species last 50 years in at least 70% of worlds at 256 x 256 |
| 3 | Lifetime learning | Same evolved brains, learning on against off: learners live longer when food moves. If not, adjust how fast the world changes and repeat |
| 4 | Human bodies, childcare, ancestor phase, founders, Family and Worlds pages | A third generation is born in at least 25% of couple worlds, against a blank-couple control |
| 5 | Things, fire, Discoveries page | Changed or joined objects are used more than when their properties are shuffled, and users live longer |
| 6 | Copying and sound | A behaviour spreads to non-relatives and outlives its first user, more than with copying off |
| 7 | 3D view, LEARN.md, polish, publish | Playwright checks pass; Lebi reviews everything before the first push |

**Honest odds:** stages 0 to 2 likely, 3 and 4 possible, 5 hard, 6 uncertain. The Genesis Engine tried learning and
objects with proper controls and found no benefit. A negative result gets reported, not hidden. Published studies find learning pays
at medium rates of change, so stage 3 sweeps that rate (arXiv 2303.06734).

### Speed budget
The toy test gave about 1,500 steps/s for 512 brains in PyTorch. The target is 300 steps/s for a full 128 x 128 world, or about
200 human generations (8 hours at 43,200 steps each) overnight in one world. The benchmark is repeated at every stage and saved in `docs/performance.md`. If speed falls short,
in order: coarser weather updates, fewer sight channels, fewer slots. Parallel worlds share this speed, so ancestor runs use 128 x 128.

## First steps after approval
1. Save this plan as `docs/plan.md`. Fix the three corrections in `docs/{idea,research,sources}.md`.
2. `git init` in `002-tiny-earth/`; add LICENSE (MIT), CREDITS.md, DECISIONS.md, `docs/gates.md`. Work on branches, conventional commits, no attribution lines.
3. Stage 0 in this order: config, vendored climate with tests, plants, ledger, step, server frames, map page.
4. Show stage 0 running and report the gate results before starting stage 1.

`CREDITS.md` names `dirt` (Walsman, Su, Wang, Bejjani, with their paper), `mechagogue`, `emevo` (Kanagawa), `life-simulation`
(Vytisk, ideas only) and The Genesis Engine (ideas only). Each vendored file keeps a header saying where it came from, with its commit.
GitHub issues and PRs per stage start once the repo exists. Creating and pushing it needs Lebi's yes.

## Reuse
- `001-snake-neuroevolution/snake/trainer.py`: safe save (write, then rename) and the run history pattern.
- `001-snake-neuroevolution/snake/server.py`: polling the trainer, health route, WebSocket shape.
- `emevo/src/emevo/{birth_and_death,reward_fn,genetic_ops}.py` (Apache-2.0): hazards, inherited rewards, mutation. Keep its notices.
- `mechagogue/player_list.py`: pattern only. Its `identified_player_list` uses undefined names.

## Safety on the laptop
`run/guard.py` reads the GPU temperature, pauses at 85 C and continues at 75 C. Autosave every 5 minutes, safe to stop and resume.
JAX may use at most 75% of GPU memory. Keep the newest 50 snapshots per run. Overnight runs start only when asked.

## Verification
- `docker compose run --rm earth pytest`: ledger, rain fix, seasons, fracture and joining, inheritance, *learned weights never inherited*,
  learning rule on a tiny two-choice task, slots reused correctly, saved and resumed run matches, read-only server.
- `docker compose run --rm web npx vitest run`: frame decoding and panels. Playwright: open the map, pick a creature, see its brain change, change speed.
- `docker compose run --rm earth python -m tinyearth.lab gate <n>` runs a gate and writes its report.
- `docker compose up -d`, open `http://localhost:8102`, and look at it in Chrome at each stage. Screenshots go in `docs/`.
- After each stage: update STATUS.md, `docs/architecture.md`, `docs/docker.md` and `docs/API.md`.
