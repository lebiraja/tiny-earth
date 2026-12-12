# The physics of life

Equations for bodies, senses, actions, genomes and births: `tinyearth/life/`. Nothing has been run or calibrated, so
every constant is a first guess; the names in capitals are the constants in the code.

Units: 1 step = 6 minutes, `day = 1 / steps_per_day`. Energy in E, water as a share of a full body (0..1, the same for
every body size), temperature in degrees C, distances in cells (about 2 m). All numbers of a species come from `Config.Species`.

## Size
- `size = flesh / species.flesh` (1 = average adult). Store `= reserve x size`. Strength from `things.objects.strength`.
- Adult target flesh `= species.flesh x trait(body size)`, 0.7..1.3. A newborn has `NEWBORN_SIZE` = 6% of it.
- Expected flesh at age `a`: `target x (0.06 + 0.94 x min(1, a / adult_years))`.

## Burning (`body.live`)
`need = rest x (0.8 asleep, else 1) + rest x SHIVER x min(cold, 15) + neuron_cost x H x day + 0.1 x sight x day + 5 x size x healed`,
with `rest = burn_per_day x size^0.75 x day`. Paid from the reserve, then from up to half the flesh. All of it goes to `books.heat`.

Growth: `min(target(age) - flesh, 0.25 x species.flesh x day, spare / 1.2)` where `spare` is the reserve above 30% of the store;
20% of what is built goes to heat. Moving costs `move_cost x size x step length x (1 + 2 x metres up + 1 if wading + load / carry limit)`,
charged in `actions.apply`. A blow costs `0.01 x size`.

## Warmth
- Felt temperature: `air + fire.warmth + 4 if walking - (1 - shelter) x (4 x tanh(wind speed) + 5 x rain)`.
- Insulation in degrees: `species.insulation x trait (0.5..1.5) + 4 x shelter + min(9, 6 x flexibility x mass of the held thing)`.
- `cold = max(0, 24 - insulation - felt)`, `heat = max(0, felt - (34 - 0.3 x insulation))`.
- Shivering covers up to 15 degrees of cold at 5% of resting burn per degree. Sweating covers up to 12 degrees of heat while
  water > 0.1, at 0.0002 water per degree and step.
- Core: `warmth += 0.05 x (37 - 0.6 x uncovered cold + 0.5 x uncovered heat - warmth)`. Death below 28 or above 42.

## Water
Loss per step: `water_per_day x day x (1 + 0.5 walking - 0.4 asleep) + sweat`. All of it goes back to the map at the creature's cell
(`climate.give_water`, times `WATER_PER_BODY`). Drinking takes `min(cfg.drink, 1 - water)` from the deepest of the own and eight
neighbouring cells. Death at 0.

## Sleep, injury, illness, age
- Tiredness `+ sleep_need_per_day x day x (1 + 0.5 walking)` awake, `- 2.5 x that` asleep. At 1 a creature falls asleep and
  sleeps until it is below 0.8, whatever it chooses. A sleeper does nothing with its hands and makes no sound.
- Healing: `0.1 / day` (twice asleep), only with more than 20% of the store.
- Illness: `+ (2 x illness x weakness - 0.3 x (1 + asleep)) x day`, with
  `weakness = 0.5 hunger + 0.3 tired + 0.2 injury + 12 x harm`. Catching: chance `1 - exp(-0.002 x Σ illness of others within 2 cells)`
  per step, which sets illness to 0.15. Sources: each drinking step 0.1%, each bite of meat
  `5% x (1 - digestible share) x (1 - meat_gut)`, so cooked meat and a meat gut are safer. Death at 1.
- Age: Gompertz hazard per step `age_alpha x exp(age_beta x years) x (1 + 20 x harm)`.

## Milk
A mother whose child is younger than 15% of `adult_years` makes `0.4 x burn_per_day x day` milk per step from her reserve
(only above 20% of her store), up to 10% of her species' reserve. Otherwise 1% of it per step goes back to her reserve.
Milk reaches a child only through **give** with empty hands: up to 0.5 E per step, with 0.1 water per E.

## Drives (0 fine .. 1 dire) and feeling
hunger `1 - reserve / store`, thirst `1 - water`, temperature `|warmth - 37| / 5 + 0.5 x cold / 15`, pain `max(injury, illness)`,
tiredness, loneliness `clip((distance to nearest of own species - 8) / 8)`, offspring `clip((distance to farthest own young - 1) / 16)`
for young under 40% of `adult_years` (0 without any). `feeling = old drives - new drives`. The offspring feeling is clipped to what two
steps of walking can change, so a child's death or growing up is not felt as relief. Arrivals and newborns start with their own needs
as old drives, and birth resets the mother's hunger and thirst, so neither event is a feeling.

## Senses (230, `senses.observe`)
- Sight: cells up to 8 away, ring "near" = 1..2, "far" = 3..8 (square rings). Each cell belongs to the nearest of 8 compass
  directions and counts `1 / distance`. Grass, berries, trees, water (`depth / (depth + 0.1)`) and slope (`tanh(metres up per cell)`)
  are weighted means; fire, loose objects and the three species (sum of body sizes) are weighted sums, `x 3` for the far ring, then
  `tanh`. Cells outside the map read 0. Everything but fire is dimmed to `0.15 + 0.85 x light`, then all of it is multiplied
  by the sight trait. Directions are turned so 0 is the heading.
- Neighbours: the two nearest living creatures within 8 cells (oneself excluded; ties broken by a number from the id, not the slot).
  Relatedness from recorded parents: parent and child or full siblings 0.5, half siblings 0.25, else 0 (shown as `2 x` it).
- Hearing: each tone is `tanh(Σ max(0, 1 - distance / 12))` over others who made it in the last step.
- Smell (`smell.maps`): body sizes, meat energy / 10, fire and fruit are summed onto a grid 4 times coarser, then 5 times spread to the
  neighbours, carried by `wind x 2` steps and faded by 0.75; `total / (1 + total)`. "Smell ahead/right" is the gradient of food smell:
  `meat_gut x (meat + other species) + fruit_gut x berries`, turned to the heading, `tanh(3 x)`.

## Actions (`actions.apply`)
Order: walk, then eat, drink, pick up, drop, join, rub, hit, give, mate. Within each, all act at once.
- Walk: left and right turn by 45 degrees; forward and back move one cell. Blocked by the map edge, more than 1.5 m up or 3 m down,
  or water deeper than 1.2 m unless it is shallower than where one stands. Water deeper than 0.4 m fails half the steps.
- Eat: food in the hand, else the loose object with most food on the own cell, else berries (if more than 0.05 E), else grass.
  A gut that gets more from grass than from meat skips meat. Bite `bite x size^0.75`, no more than fits after digestion.
  Gain = energy taken x gut share (x digestible share for objects); the rest becomes litter.
- Hit: the nearest other creature within `1.5 x reach` cells and within 45 degrees of the heading (same cell counts),
  else the object underfoot (`objects.strike`), else the tree on the own cell (`plants.fell`). Blow = strength x (1 - 0.5 tired) x
  weapon force. Damage = `0.1 x blow x (1 + 2 x sharpness) x random(0.5, 1.5) x (50 / victim flesh)^(2/3)`.
  Wood comes off as pieces of `E / 5` kg; pieces under 0.25 E and pieces without a free slot become litter.
- Give: to the creature ahead within touch (1.5 cells), else the nearest in touch. Milk offers are cut back in proportion where the
  receiver's store is full.
- Mate: a female and a male of one species, both adult and younger than `old_years`, both with at least 40% of their store,
  within touch, and both chose mate. Each female picks one male at random; a male chosen by several gets one at random.

## Genome (`genome.py`)
- Random brain: each weight exists with chance 0.2 (senses, recurrent) or 0.5 (actions), size `N(0, 1) / sqrt(fan-in x density)`.
- Child: each hidden neuron (its sense row, recurrent row, bias, memory and output column) from one parent; each output bias and each
  trait from either; health: one random copy from each parent. Then 8% of weights, biases and memories and 25% of traits get
  `N(0, mutation size)` (traits and memory `x 3`), and each healthy copy turns harmful with chance 0.001.
- `harm` = share of gene pairs with two harmful copies. A pregnancy is lost at once with chance `1 - exp(-8 x harm)`.
- `relatedness(a, b)` = share of hidden neurons whose existing sense weights are mostly bit-equal: about 0.5 for parent and child.

| Trait | Squashing of raw `r` | Founders' raw |
|---|---|---|
| learn rate, actions / neurons | `0.01 x softplus(10 r)` | -0.6 ± 0.1 (about 0.00002) |
| trace length | `0.98 x sigmoid(r)` | 1 ± 0.5 |
| patience | `0.8 + 0.195 x sigmoid(r)` | 0 ± 0.5 |
| forgetting | log scale 1e-6..1e-2 | 0 ± 0.5 |
| copying | `0.1 x max(0, r)` | 0 exactly |
| boldness (softmax temperature) | log scale 0.2..5 | 0 ± 0.3 |
| mutation size | log scale 0.005..0.2 | 0 ± 0.5 |
| body size, insulation, sight | `low + (high - low) x sigmoid(r)`: 0.7..1.3, 0.5..1.5, 0.5..1.5 | 0 ± 0.5 |
| feels: each drive | `2 x tanh(r)` | 0.5 ± 0.3 (relief starts as pleasant) |

## Birth and death (`birth.py`)
- Up to 4 conceptions and 4 births per species and step; more wait a step. A due birth without a free slot waits.
- Newborn: flesh `0.06 x species.flesh x its size trait`, reserve 60% of its store, half of the mother's water. Its energy comes from
  up to 80% of the mother's reserve, then up to 5% of her flesh. Same cell and heading as the mother.
- Death: the held thing is dropped, water goes to the map, and `reserve + flesh + milk` becomes meat (the rest), bone (5% of flesh,
  1 E/kg) and hide (5% of flesh, 2 E/kg); meat is 2 E/kg. Up to `max_new_objects` bodies per step become objects; the rest, and
  any part without a free slot, becomes litter.
- Outside the step (`settling.py`): `populate` places random founders aged from half of `adult_years` to 70% of `old_years` in 6 herds per
  species on dry, green cells, with 70% of the store and 0.9 water; `place` puts chosen genomes in as young adults; `top_up` refills
  each species to a minimum. All of their energy and water is entered in `books.added` and `books.water_added`.
