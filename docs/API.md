# Server interface

Port 8102, this machine only. **Nothing here can change a world.** The browser chooses what to look at.

## WebSocket `/ws`

### Browser to server (JSON). These five and no others; anything else is ignored.

| Message | Meaning |
|---|---|
| `{"cmd":"watch","run":"<id>","world":0}` | Show this world of this run, from its newest point |
| `{"cmd":"moment","step":12345}` | Show the nearest saved moment as a copy that is never saved. `{"cmd":"moment","step":null}` returns to the newest point |
| `{"cmd":"select","id":17}` | Send brain data for this creature. `null` to stop |
| `{"cmd":"speed","value":4}` | Steps per second: 4, 20, 100, or 0 for as fast as possible |
| `{"cmd":"pause","value":true}` | Pause or continue |

### Server to browser, JSON

| `type` | Fields |
|---|---|
| `status` | `run`, `kind`, `world`, `worlds`, `step`, `size`, `speed`, `paused`, `copy` (bool), `sampled` (bool: an evolving run we only get samples of), `stepsPerSecond`, `device`, `message` (string or null), `population` `[g,p,h]`, `season`, `day` (day of the year, 1..daysPerYear), `year` (0 = the first year), `clock` (0..24), `air`, `weather` (`clear`/`cloud`/`rain`/`snow`/`storm`/`drought`/`cold snap`) |
| `creature` | Details of the selected one, every half second: `id`, `species`, `female`, `ageYears`, `stage`, `generation`, `mother`, `father`, `children` (ids), `alive`, `needs` (7 numbers 0..1 in `layout.DRIVES` order), `energy` (0..1 share of the most it can store), `water`, `warmth`, `tired`, `injury`, `illness`, `pregnant` (0..1), `milk`, `move`, `hand`, `sound`, `held` (object or null), `traits` (18 squashed numbers), `learnedShare` (0..1: size of learned weights against born ones), `surprise` |
| `neurons` | About every 2 s for the selected one: `id`, `links`: for each hidden neuron up to 3 of `{"kind":"sense"|"action","index":n,"r":0.61}`, strongest correlation over its last 2,000 steps, plus `samples` |
| `event` | One new event, same shape as in `/api/.../events` |

Object shape: `id`, `maker`, `parents` `[a,b]`, `depth`, `bornStep`, `mass`, `length`, `hardness`, `brittleness`,
`sharpness`, `flexibility`, `burnability`, `wetness`, `wear`, `origin` (6 shares).

### Server to browser, binary. Little-endian

Every frame starts with 16 bytes: `kind u8, version u8 (=1), size u16 (S), step u32, count u32, spare u32`.

| kind | Name | When | Body |
|---|---|---|---|
| 1 | LAND | on watch, and when rock changes | `min f32, max f32` then S*S `u16` rock height scaled between them |
| 2 | FIELDS | 2 per second | `sunHeight f32, sunDirection f32, windRow f32, windCol f32`, then `count` layers of S*S `u8` in the order below |
| 3 | CREATURES | up to 20 per second | `count` records of 32 bytes |
| 4 | OBJECTS | 2 per second | `count` records of 16 bytes, only objects on the ground |
| 5 | BRAIN | with each CREATURES frame while one is selected | `id u32, inputs u16, hidden u16, outputs u16, pad u16`, then f32 `inputs`, `hidden`, `outputs` values. `outputs` = 21 action probabilities and the expected future |
| 6 | WEIGHTS | on select, then every 2 s | same 12-byte head, then f32 matrices `bornSenses [H][I]`, `bornRecurrent [H][H]`, `bornActions [O][H]`, `learnedRecurrent [H][H]`, `learnedActions [O][H]` |

FIELDS layers, 13: `water` (0..2 m), `grass`, `bush`, `fruit`, `tree` (0..their maximum), `litter` (0..10 E), `snow`, `fire`, `ash`,
`cloud`, `rain`, `soil` (0..1), `air` (-30..50 C).

Creature record: `id u32, row u16, col u16, species u8, female u8, heading u8, move u8, hand u8, sound u8, stage u8
(0 infant, 1 child, 2 adult, 3 old), flags u8 (1 pregnant, 2 ill, 4 injured, 8 holding, 16 hurt just now), energy u8, water u8,
warmth u8 (0..255 = 30..44 C), tired u8, bodySize u8 (0..255 = 0..1 of a full-grown adult's flesh), heldLook u8 (largest origin, 255 none), generation u16, heldId u32 (0xffffffff none), ageYears f32`.

Object record: `id u32, row u16, col u16, look u8 (largest origin), depth u8, sharpness u8, length u8 (0..255 = 0..4 m), mass f32`.

## HTTP, all GET

| Path | Returns |
|---|---|
| `/health` | `{ok, device, run, step}` |
| `/api/layout` | All lists of `tinyearth/layout.py`: `senses, groups, outputs, moves, hands, sounds, drives, traits, origins, causes, species, hidden, stepsPerDay, daysPerYear, adultYears` |
| `/api/runs` | `[{id, kind, created, step, worlds, size, status, species, note}]`, newest first. `kind`: `demo`, `ancestors`, `real`, `lab` |
| `/api/runs/{run}/history?world=0` | `{step:[], grazer:[], predator:[], human:[], air:[], rain:[], fires:[]}`, at most 2,000 points |
| `/api/runs/{run}/events?world=0&after=0&limit=200&kinds=birth,death&newest=1` | `[{n, step, world, kind, id, other, row, col, text, data}]`, oldest first after `n = after`. With `newest=1`: the last `limit` events, newest first. `kind`: `birth, death, attack, made, first, weather, fire`. `id` is always the creature the event is about (the newborn, the dead, the attacker, the maker), -1 when none; `other` is the second creature (mother, killer, victim), -1 when none; objects go in `data.object` |
| `/api/runs/{run}/moments?world=0` | `[{step, file}]` saved moments |
| `/api/runs/{run}/family?world=0&species=human` | `[{id, mother, father, generation, female, bornStep, diedStep, cause, brain:[x,y,z]}]`. `brain` = position of its born weights on 3 random axes, 0..1, so similar brains get similar colours |
| `/api/runs/{run}/discoveries?world=0` | `[{id, firstStep, maker, makerSpecies, label, props, origin, depth, made, users, uses, meanGain, outlivedMaker}]` |
| `/api/runs/{run}/worlds` | `[{world, alive:[g,p,h], generation, lastStep, extinctStep, curve:[...]}]` |
| `/api/lab` | `[{gate, title, question, measure, passMark, result, control, interval:[lo,hi], seeds, passed (true/false/null), ranAt, note}]`. `passed: null` = not run yet. `result` and `control` are on the same scale; `interval` is the 95% paired bootstrap interval of `result - control` (same seeds and worlds for both) |
