# Tiny Earth

A small square of Earth, running on one GPU. It has day and night, seasons, weather, water,
forest and animals. Two humans, a male and a female, start in it. Every creature has its own
small neural network. Nobody programs what they should do. They have to learn to eat, survive,
have children and invent things, while we watch their neurons and speed up time.

**Status: researched and planned, 2026-12-11. Nothing is built yet.** Stage 0 (land, weather, water,
plants and the map page) comes next. See the [plan](docs/plan.md).

| Read | For |
|---|---|
| [docs/idea.md](docs/idea.md) | The full idea, the design, the hard problems, the stages |
| [docs/plan.md](docs/plan.md) | The build plan: engine, networks, frontend, tests for every stage |
| [docs/research.md](docs/research.md) | What already exists, how close it is, what worked and what failed |
| [docs/sources.md](docs/sources.md) | Every project and paper, with links, licences and where the copy is |

| Folder | Contents |
|---|---|
| `sources/` | Source code of 30 related projects, each pinned to a commit in `manifest.tsv`. `sources/fetch.sh` downloads them again |
| `papers/` | 17 papers as PDF. `papers/fetch.sh` downloads them again |
| `experiments/` | `bench_feasibility.py`, the GPU speed test quoted in the docs |

The downloaded code and papers belong to their authors, so they are not in this
repository. Run the two `fetch.sh` scripts to get them.

## Licence

MIT for everything in this repository.
