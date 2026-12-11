# The idea

## In one paragraph

Build a small, closed piece of Earth that obeys consistent physics. Put plants, several animal
species and two humans in it. Give each animal and human a body with real needs and its own small
neural network. Give them no goals, no instructions and no list of inventions. Let
death, birth and learning do the work, run it far faster than real time on an RTX 4050, and make
the brains visible, so we can see which neurons are behind what they do.

The question it asks: **how far up the ladder from "alive" to "society" can small neural networks
climb, if we only write the physics?**

## The one rule: write physics, not progress

The wording comes from The Genesis Engine (see research.md).

| We write | We never write |
|---|---|
| Stone is hard, wood burns, meat rots, cold drains body heat | "Stone + stick = axe" |
| Objects can be picked up, hit, joined, heated, dropped | A list of things that can be invented |
| A sound can be made and heard nearby | What any sound means |
| Hunger hurts, eating relieves it | "Go and find food" |
| A baby gets a mixed, slightly mutated copy of its parents' starting brain | Roles, jobs, stone age, bronze age |

If something interesting shows up, we can then honestly say nobody programmed it.

## The world

A square grid, 128 x 128 to start, about one metre to a few metres per cell.

| Part | What it does |
|---|---|
| Time | Day, night and seasons, driven by the angle of the sun |
| Climate | Temperature, wind, evaporation, cloud and rain, feeding each other |
| Sudden change | Storm, drought, cold snap, flood, wildfire: from the same physics plus rare shocks |
| Land and water | Height, rivers, a lake, soil moisture |
| Plants | Grass, berry bushes, trees. They need light, water and warmth, they spread, burn and die |
| Animals | Start with a grazer and a predator, then add a small scavenger. Same kind of brain, smaller |
| Materials | Each object has hardness, weight, sharpness, length, burnability and wetness |
| Conservation | Energy and matter move around and are never created by accident |

Conservation is not decoration. The `life-simulation` project had a bug that created free energy
for babies, and its population looked healthy only because of that bug.

## The humans

**Body:** energy, water, body temperature, tiredness, injury, illness, age, sex, pregnancy, and a
childhood in which they depend on adults.

**Senses:** a small view around them, hearing, smell, touch, and their own body state.

**Actions:** move, pick up, drop, eat, drink, hit, join, give, make a sound, rest, mate. Only
basic movements. "Hunt", "build" and "cook" are not actions. They are names *we* give to
sequences we notice.

**Brain:** a small recurrent network, so it has short-term memory. Around 64 to 128 hidden neurons.

### Three ways to learn, like us

| Layer | In nature | Here | Speed |
|---|---|---|---|
| Evolution | Genes, instinct | Starting weights, plus the rules for how the brain learns, are inherited with mutation | Generations |
| Lifetime learning | Experience | Connections strengthen or weaken during life, driven by relief from hunger, thirst, cold and pain | One life |
| Culture | Copying, teaching, language | Watching others, sounds, and objects that outlive their maker | Between lives |

What is learned in life is **not** passed on through birth. It passes only by culture. That gap is
exactly why culture would be worth something.

### How invention works without a list

Objects have properties. Joining or hitting them gives a new object whose properties are
*calculated*. Hitting a hard, brittle stone leaves a sharp flake. Joining a sharp flake to a long
stick gives something long and sharp. What it is good for follows from physics: sharp cuts hide,
long keeps the predator further away. No recipe says "spear".

Every survival project I found with crafting uses a fixed recipe list instead. This is the newest
part of the idea, and the riskiest.

## Watching it

- Speed control, with pause, and a fast mode that skips drawing.
- Click any creature: its body, senses, live neurons, and which connections changed today.
- Family tree, showing how a brain changed from ancestor to descendant.
- Watch only: nothing on the page can change the world. To show what a neuron really does, a lab
  test switches it off in a saved copy and checks which behaviour disappears.
- A log of firsts: first birth, first joined object, first behaviour copied by someone else.
- Open any saved moment and watch it again as a copy.

## The hard problems

### 1. 100x is far too slow for evolution

| Real span | At 100x | At about 540,000x (*) |
|---|---|---|
| One human generation, 25 years | 3 months | 24 minutes |
| 300,000 years, roughly the age of *Homo sapiens* | 3,000 years | 200 days |

(*) One step = 6 simulated minutes, at 1,500 steps per second, which is the best case measured below.

So we need both a fast engine and **compressed life**: shorter years and childhoods, with the
proportions kept. With a 12-day year and adulthood at 15, a generation is about 43,000 steps. That
is 30 seconds at 1,500 steps per second, or 2 to 3 minutes at a more likely 300.

So watching has its own speeds, from one simulated day per minute (4 steps per second) up to 25 days
per minute, and evolving runs at full speed.

### 2. Two people with blank brains will die

This has been tried. Nafs AI puts a blank "Adam" and "Eve" in a world and recorded **0 births in
20 runs at every one of its six tuning stages**. They died before learning anything useful.

A blank brain is also not realistic. The first *Homo sapiens* were born with instincts from
millions of years of evolution. A baby knows how to suck, cry and fear falling.

Proposed answer: an **ancestor phase**. Run many hidden worlds of simple ancestors, from random
brains, until evolution alone has produced instincts: go to food, avoid danger, seek a mate.
Then place one male and one female from that line in the real world and start the clock. Nobody
programmed them, so the idea stays intact.

### 3. Two founders and a small world are both fragile

- Everyone descends from two people, so inbreeding is severe. A common rule of thumb puts the
  short-term minimum at an effective population of 50.
- Small worlds die more. In the Harvard-led study of evolving populations, extinction risk was
  about **25 times higher** on a 128 x 128 map than on 512 x 512.

Proposed answer: keep the two founders, make inbreeding cost a setting, run many copies of the
world at once and follow the ones that live. Grow the map once it is stable.

### 4. Learning and culture may not appear by themselves

The Genesis Engine built lifetime learning and object handling, tested them against controls, and
got nothing above the controls. `life-simulation` found memory being selected *against*, since it
cost more than it returned. Their lesson: instinct wins unless the world changes **within a
lifetime** and learning pays well. Our weather, seasons, moving herds and spoiling food
have to make learning worth its price.

### 5. Modern society is not a realistic promise

No project I found has gone from blank neural networks to anything like a society. The ones that
show cities and computers either script them as eras and actions, or use language models already
trained on human writing. Honest expectations:

| Result | My estimate |
|---|---|
| Finding food, avoiding danger, stable population | Likely, others have done it |
| Predator and prey cycles, hunting | Likely |
| Learning within a lifetime that clearly helps | Possible, needs a well-designed world |
| Using and joining objects usefully | Possible, hard |
| Meaningful signals, behaviour passed down | Uncertain. This would be a real result |
| Farming, language, civilisation | Very unlikely on this hardware |

## Does it fit the RTX 4050?

Yes for a small world. Measured on this laptop (6 GB card) with `experiments/bench_feasibility.py`:
a 128 x 128 world with 24 simple layers and a *separate, changing* brain for each creature.

| Creatures | Hidden neurons | Steps per second | GPU memory |
|---|---|---|---|
| 2 | 64 | 1,674 | 0.02 GB |
| 512 | 64 | 1,556 | 0.08 GB |
| 512 | 128 | 365 | 0.23 GB |
| 2,048 | 64 | 324 | 0.28 GB |
| 2,048 | 128 | 94 | 0.88 GB |
| 64 in each of 16 worlds | 64 | 352 | 0.47 GB |

This is a stand-in, without real weather, bodies or objects, so expect the real thing to be several
times slower. Two useful facts: 2 creatures cost the same as 512, and speed runs out long
before memory. Realistic body physics for every joint is out of reach at these speeds, so "physics" here
means heat, water, energy, materials and movement on a grid, not muscles.

## Stages

Each stage has a pass mark, and we do not go on until it is met.

| # | Build | Passes when |
|---|---|---|
| 0 | World only: sun, weather, water, plants | Runs 100 simulated years without freezing, flooding or drifting, and energy adds up |
| 1 | One grazer species with evolving brains | Evolved brains clearly outlive random ones on unseen maps |
| 2 | Predator, then the human body | Populations last without topping up |
| 3 | Lifetime learning | Learners beat the same brains with learning switched off |
| 4 | Two founders from the ancestor phase | Third generation born in a fair share of worlds |
| 5 | Objects with properties | Joined or modified objects used more than chance, and they help survival |
| 6 | Sound and copying | A behaviour spreads to non-relatives and outlives its inventor |

The viewer grows with each stage. Stages 0 and 1 already give something worth watching.

## Decisions

Settled on 2026-12-11. The full list is in [plan.md](plan.md).

1. **Founders:** evolved from ancestors that started with random brains.
2. **Invention:** material properties, no recipes.
3. **Engine:** our own in JAX, reusing `dirt`'s climate code (MIT) with credit.
4. **View:** 2D in the browser first, 3D last.
