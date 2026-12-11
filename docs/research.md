# What already exists

Researched 2026-12-11. I read the READMEs, docs and selected source code of these projects, and the
relevant parts of the main papers. **I did not run any of them**, so results below are what their
authors report.

## Answer

**Nothing does all of it.** Every piece exists somewhere, but no project combines an Earth-like
climate, individual neural brains that learn in life, human-like bodies, two founders and
invention from physics, on a GPU.

| | Neural brain each | Learns in life | Evolves | Weather | Human needs | Invention without recipes | GPU |
|---|---|---|---|---|---|---|---|
| **Tiny Earth (goal)** | yes | yes | yes | yes | yes | yes | yes |
| Nafs AI | yes | yes | partly | yes | yes | no | not used in code |
| The Human Box | no, score table | yes | partly | yes | yes | no, ~5,000 written actions | no |
| Freewill | partly, shared core | yes | between runs | partly | yes | no, 40 action families | no |
| life-simulation | yes | yes | yes | yes | animals only | no objects | drawing only |
| JaxLife | yes | no | yes | slow terrain change | energy only | programmable robots | yes |
| dirt | yes | no | yes | **yes, best** | animals only | no | yes |
| emevo | yes | **yes, PPO** | rewards only | no | energy | no | yes |
| The Genesis Engine | yes | yes | yes | partly | animals only | **yes, by design** | no |
| Craftax | one player | yes | no | day and night | yes | no, fixed recipes | yes |

## The closest to the whole idea

### Nafs AI: almost the same idea, and a warning
[theredhacker0345/nafs-ai](https://github.com/theredhacker0345/nafs-ai), GPL-3.0, Python, about
30,000 lines.

Adam and Eve wake with no knowledge in a 64 x 64 world with weather, hunger, body temperature,
pregnancy, inbreeding and culture tracking. Each has a network that learns during life, and no
restart after death.

Its own results table: 20 of 20 runs reached first contact after tuning, **0 of 20 reached a birth
at any of six stages**. Average life ranged from 87 to about 1,200 steps. The author's diagnosis is
that they die before learning has time to work.

*Take:* its list of body systems. *Avoid:* one blank life with no evolution behind it.

### The Human Box: the best-looking version, but scripted
[1homsi/thehumanbox](https://github.com/1homsi/thehumanbox), MIT, Rust, 180 stars, active.
[Play it](https://thehumanbox.com).

From the stone age onward through 45 eras, with tribes, languages, religions and wars. The
architecture doc says plainly that it is **not** a neural network: people learn a table of scores
for choosing among about 5,000 actions that a programmer wrote. Its "brew beer" action
is a file with a required era and a set reward.

*Take:* how it presents a living world, and time control up to 5,000x. *Avoid:* eras and written actions.

### Freewill: small evolving brains in a village
[naveen8875/freewill](https://github.com/naveen8875/freewill), MIT, TypeScript and Python, alpha.

3 to 100 villagers forage, build, trade and steal. A small network picks from a list of legal
actions, and evolution happens between runs. In the recorded tests, 20 villagers died out by day
27 and 50 by day 36. Running on a CPU, it made 304 decisions in 43 seconds.

*Take:* the testing method, which reports "evolution not yet proven" until it beats a baseline.

### Smaller ones
- [AI-Human-civilization- ("Primal")](https://github.com/Avirajengg/AI-Human-civilization-), Apache-2.0:
  the same dream with sound principles. Only a random walker on a 20 x 20 grid so far.
- [EMERGENCE](https://github.com/Mirzabaig313/EMERGENCE), AGPL-3.0: grazers that learn and evolve, with 8 hidden neurons.
- [Teruno](https://github.com/jovfranca/Teruno), MIT: small text-only civilisation model.

## The strongest parts to learn from

### dirt: the world
[aaronwalsman/dirt](https://github.com/aaronwalsman/dirt), JAX, MIT (declared in `pyproject.toml`, no licence file).

The closest match to the environment: rock height, flowing water, sun angle by season and latitude,
cloud shade, temperature, wind, evaporation, rain, plant matter, smell carried by wind, and sound.
Slow things run on coarser grids, which is how it stays fast.

The [paper built on it](https://arxiv.org/abs/2510.18221) reached over 60,000 creatures, each with
its own network. Long-distance foraging, sight-based foraging and predation emerged with no reward.
Small worlds were much worse: extinction risk at 128 x 128 was about 25 times that at 512 x 512.
Their largest runs took about 10 hours on an H100, a far bigger card than ours.

### life-simulation: the brain and the viewer
[dominikvytisk/life-simulation](https://github.com/dominikvytisk/life-simulation), TypeScript,
**no licence file**. [Live demo](https://dominikvytisk.github.io/life-simulation/).

The closest to the mind we want: inherited weights kept apart from learned ones, memory,
curiosity, a small internal model of the world, sounds without assigned meanings, imitation, and a
live brain view. About 1,800 creatures on one CPU thread.

It is also honest about its results: memory is mostly selected away, and culture is "present but not
established".

### emevo: learning and evolution together
[oist/emevo](https://github.com/oist/emevo), Apache-2.0, JAX, active.

Creatures are born, learn by reinforcement during life, and die. What they inherit is
**what feels rewarding**. This answers "who decides what is good?": evolution does. Papers cover
[food and movement](https://arxiv.org/abs/2406.15016) and
[fear](https://arxiv.org/abs/2507.09992). The author warns that the code is not easy for others to use.

### The Genesis Engine: the philosophy, and honest failures
[ctadros1/The-Genesis-Engine](https://github.com/ctadros1/The-Genesis-Engine), Rust, **no licence file**.

The best-written thinking on this problem. Materials have properties, combined objects get their
properties from their parts, and there is no recipe list. Over 120 worlds with
controls, lifetime learning showed no advantage by its tests. Object use was reachable but did not
pay. Start with `docs/25-emergence-and-epistemic-position.md` and "The Ladder To Learning And
Culture" in `planning/backlog.md`.

### JaxLife: evolving tool use
[luchris429/JaxLife](https://github.com/luchris429/JaxLife), JAX, **no licence file**, 2024.

Creatures with memory networks evolve in a changing landscape and can program robots. The
[paper](https://arxiv.org/abs/2409.00853) reports basic communication, farming and tool use, and
says results vary wildly with starting conditions. It skips low-level physics on purpose. Default:
128 creatures on 128 x 128, so about our size.

### Others worth knowing
- [EcoEvoJax](https://github.com/flowersteam/EcoEvoJax) (no licence): evolution without generations
  or resets. You breed while you have energy and die when you run out. We should copy this rule.
- [ALIEN](https://github.com/chrxh/alien) (BSD-3): the most polished GPU life simulator. Particle creatures
  whose cells carry small networks. More microbes than humans.
- [Polyworld](https://github.com/polyworld/polyworld) (Apple licence): the 1990s original, with neural
  creatures that eat, fight, mate and learn.
- [ApeSDK / Simulated Ape](https://github.com/barbalet/apesdk): apes with weather, memory, language and
  social ties, in C, worked on since 1996. No GPU.
- [Craftax](https://github.com/MichaelTMatthews/Craftax) (MIT): hunger, thirst, sleep, crafting and caves
  in JAX. Best reference for fast survival rules. [craftax.cu](https://github.com/Infatoshi/craftax.cu)
  shows how much faster hand-written CUDA can go.

## The language-model route, and why not

[Project Sid](https://arxiv.org/abs/2411.00114) ran up to 1,000 characters in Minecraft, with jobs, rules and
religion. Its repository holds only the report, not the code.
[Generative Agents](https://github.com/joonspk-research/generative_agents) (Apache-2.0) is open.

These look like societies because the model has already read about societies. They replay
human culture and do not discover it, so they cannot answer our question.

## What the failures agree on

1. **Blank brains and one life do not work.** Evolution has to come first. (Nafs AI)
2. **Small populations die.** (Harvard-led study, Freewill)
3. **Learning must pay.** In a steady world, instinct is cheaper. (Genesis, life-simulation)
4. **Culture comes after learning.** There must be something worth copying. (Genesis)
5. **Always run a control**: same world, learning off or brain random. Without it, good-looking
   behaviour proves nothing. (Genesis, Freewill, life-simulation)
6. **Check the energy books.** Free energy looks like success. (life-simulation)

## Gaps in this research

- I searched the web and GitHub. Videos, Discord projects and closed games were not covered.
- TensorNEAT, a GPU library for growing networks, is gone from GitHub and PyPI. We keep only the paper.
- No claims were checked by running the projects. Nafs AI and `dirt` are the two worth running first.
