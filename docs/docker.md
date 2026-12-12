# Docker

Nothing here has been run yet. The commands are what the files describe.

## Services

| Service | What | Port |
|---|---|---|
| `earth` | The server (`uvicorn tinyearth.serve.app:app`), with the built page in `/app/static`. Healthcheck on `/health` | `127.0.0.1:8102` -> 8000 |
| `web` (profile `dev`) | Vite with live reload while working on the page, talks to `earth` | `127.0.0.1:5173` |

## Volumes

| Host | Container | |
|---|---|---|
| `./runs` | `/app/runs` | every run, `gpu.lock`, `lab/gate-<n>.json` |
| `./docs` | `/app/docs` | `lab bench` writes `docs/performance.md` |
| `./tinyearth`, `./tests` | read-only | code changes need no rebuild |
| `jax-cache` | `/cache` | compiled XLA programs, so the second start is fast |

## Commands

```
docker compose up -d                                                 # the server, then open http://localhost:8102
docker compose run --rm earth python -m tinyearth.run new --kind demo   # a run to watch
docker compose run --rm earth python -m tinyearth.run evolve --species all --worlds 8 --hours 8
docker compose run --rm earth python -m tinyearth.run evolve --run <id>  # go on after Ctrl-C
docker compose run --rm earth python -m tinyearth.run founders --run <ancestor id>
docker compose run --rm earth python -m tinyearth.run continue --run <id> --years 20
docker compose run --rm earth python -m tinyearth.lab gate 1
docker compose run --rm earth python -m tinyearth.lab bench
docker compose run --rm earth pytest
docker compose --profile dev up web                                  # page with live reload on :5173
```

Only one job uses the GPU at a time (`runs/gpu.lock`). A command-line job that finds the server stepping waits
5 seconds, then stops with a message: pause or close the page and try again. The server, in turn, shows samples
of a running `evolve` instead of stepping. Ctrl-C (or `docker stop`, which sends SIGTERM) makes `evolve` save
and stop; it can always be continued. The server saves when it shuts down, but Docker kills it after 10
seconds, so a save of a large run may be cut short; the newest autosave (at most 5 minutes old) remains.

## Without a GPU

`gpus: all` makes Docker refuse to start `earth` on a machine without an NVIDIA GPU. Remove that line (or use
an override file) and set `JAX_PLATFORMS=cpu`. Everything works on the CPU, much more slowly. The tests set
`JAX_PLATFORMS=cpu` themselves (`tests/conftest.py`). The GPU temperature guard reports nothing without a GPU
and never pauses.
