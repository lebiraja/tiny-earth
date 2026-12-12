# Architecture

What runs where, and how data moves. **Nothing described here has been run yet**: the code was written
and checked by reading only. Speeds, memory use and compile times are unknown until the first run.

## What runs where

```
 browser (web/, React)                     one container `earth` (Python 3.12, JAX, FastAPI, port 8102)
 ─────────────────────                     ──────────────────────────────────────────────────────────────
  GET /api/...  ───── HTTP ─────────────>  serve/app.py      read-only: runs/, events.sqlite, lab JSON
  /ws commands  ───── JSON ─────────────>  serve/viewer.py   Engine thread: the ONLY code that steps a world
  frames, status <─── binary + JSON ────         │             └ run/session.py  Session(folder)
                                                 │                   ├ step.py      block / watched_block (jit)
                                                 │                   ├ run/snapshots.py  snapshots/*.npz
                                                 │                   └ run/events.py     events.sqlite
                                                 │
 command line, same image ───────────────────────┤  run/__main__.py  new | evolve | founders | continue
                                                 └  lab/__main__.py  gate <n> | bench
                       all of them take runs/gpu.lock (run/guard.py) while they use the GPU
```

## Data flow

1. `step.block(cfg, worlds, keys, n)` runs n steps of all worlds of a run on the GPU (`lax.scan` over a `vmap`).
   It returns the worlds and a `StepLog` with axes (steps, worlds, ...). The key of each step is the world's
   key folded with its step number, so a run continued from a snapshot goes exactly the way it would have gone.
2. `Session.advance(n)` copies the log to the host and hands it to `Events.add_block`, which turns it into rows
   with NumPy (no loop over slots): births, deaths, attacks (one row per attacker, victim and block), things
   made, uses of made things (one row per thing, user and block), weather shocks, fires, a population sample
   every 60 steps, and "firsts" in plain English.
3. Every 2 seconds the session closes the books (`world/ledger.HostBooks`, float64). A drift above 0.1% marks
   the run invalid in `status.json`; it stays invalid.
4. Every 5 minutes, and when it stops, the session saves `snapshots/<step>.npz`, `books.json` and
   `status.json`. Files are written to a temporary name and renamed.
5. When a session opens a run, `events.sqlite` forgets everything from the snapshot's step on, because those
   steps will be lived again.

## The server

- **One shared view.** All browsers watch the same run, world and moment, at the same speed. A `watch`,
  `moment`, `speed` or `pause` from any browser changes it for everyone. Only `select` belongs to one browser.
- **The Engine thread** owns the Session. WebSocket handlers only parse commands (Pydantic, strict, five
  commands, anything else ignored) and take frames from a per-browser mailbox that keeps only the newest frame
  of each kind, so a slow browser skips frames instead of falling behind. Events are kept in order, up to 300.
- **Speeds.** 4, 20 and 100 steps per second step one at a time on a clock. Speed 0 steps blocks of 20 as fast as
  the GPU allows. Creature frames go out at most 20 times a second, fields, objects and status twice a second,
  weights and neuron links of a selected creature every 2 seconds.
- **Watching moves time on.** A watched run is stepped and saved by the server, through the same Session the
  command line uses. Watching an ancestor run in the server steps it without the evolve helpers.
- **Moments** open the nearest snapshot as a copy that is never saved and writes no events.
- **The GPU lock.** The server takes `runs/gpu.lock` only while it steps. It lets go 30 s after the last
  browser leaves and after 5 minutes of pause. If another process holds the lock (an overnight `evolve`), the
  server shows that run's `live.npz`, which `evolve` writes every 2 seconds, with `sampled: true`. Creature
  details are not available then.
- **GPU memory.** The server uses `XLA_PYTHON_CLIENT_ALLOCATOR=platform`, so memory is taken as needed and
  given back when a world is closed, and an evolve job can start while the server keeps running. This is slower
  than JAX's default pool; whether it is fast enough is not measured yet. Command-line jobs use the default
  pool capped at 75% (`XLA_PYTHON_CLIENT_MEM_FRACTION` in the Dockerfile).
- **Paths.** Run ids must match `[a-z0-9][a-z0-9-]{0,63}` and resolve to a direct child of `runs/`, so no id
  or symlink leads elsewhere.

## Choices worth knowing

| Choice | Why |
|---|---|
| Snapshots store brains only for living slots, wombs only while pregnant | Brains are about 95% of a world, and most slots are empty. Nothing reads them; they come back as zeros |
| A snapshot is checked against the Config digest | A run cannot be continued with other rules by accident |
| Old snapshots are pruned to the newest 50 plus the first | Disk. A 16-world real run may still take several GB |
| `events.sqlite` in WAL mode, one writer, short transactions | Readers in the server's HTTP threads and in other processes open it read-only |
| Creatures that come from outside (founders, helpers) are registered by the session | They are not in the step log |
| The brain colour of a creature is its born weights projected on 3 fixed random axes, through a sigmoid | Relatives get similar colours without any training |
| Natural stone and fibre keep appearing (`step.nature`), up to a cap per kind | Otherwise they run out for good. Fibre energy comes out of the litter of its cell |
| Evolve helpers (`birth.top_up`) are counted, written as events, and only allowed in the first `help_years` | The phase passes only after `alone_years` without any help |
| Founders: one man and one woman from the same world, no shared parent or grandparent, highest generation, then health | Brains from different worlds are wired differently |

## Files

| Path | Contents |
|---|---|
| `tinyearth/step.py` | `new_world`, `step`, `block`, `watched_block`, `nature` |
| `tinyearth/run/` | `session.py` (the one way to advance a run), `snapshots.py`, `events.py`, `guard.py`, `evolve.py`, `founders.py`, CLI |
| `tinyearth/lab/` | `gates.py` (gate wording and runners), `controls.py`, `report.py`, `neurons.py`, `discoveries.py`, CLI |
| `tinyearth/serve/` | `app.py` (HTTP and WebSocket), `viewer.py` (Engine thread, commands, mailboxes), `frames.py` (binary frames) |
