"""The web server: the page, read-only HTTP and one WebSocket per browser. See docs/API.md.

Nothing here can change a world. The engine thread (viewer.py) is the only code that steps one.
"""
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

# Take GPU memory only as needed and give it back when the world is closed, so an evolve job can start
# while the server keeps running. Set before JAX is imported anywhere.
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

from .. import layout  # noqa: E402
from ..config import SPECIES, Config  # noqa: E402
from ..lab import discoveries, report  # noqa: E402
from ..run import snapshots  # noqa: E402
from ..run.events import Events  # noqa: E402
from .viewer import Client, Engine, parse  # noqa: E402

RUNS = Path(os.environ.get("TINYEARTH_RUNS", "runs"))
STATIC = Path(os.environ.get("TINYEARTH_STATIC", "static"))
KINDS = ("birth", "death", "attack", "made", "first", "weather", "fire")


@asynccontextmanager
async def lifespan(app):
    RUNS.mkdir(exist_ok=True)
    app.state.engine = Engine(RUNS)
    app.state.engine.start()
    yield
    await asyncio.to_thread(app.state.engine.stop)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return app.state.engine.health


@app.get("/api/layout")
def get_layout():
    cfg = Config()
    return {"senses": list(layout.SENSES), "groups": [list(g) for g in layout.GROUPS],
            "outputs": list(layout.OUTPUTS), "moves": list(layout.MOVES), "hands": list(layout.HANDS),
            "sounds": list(layout.SOUNDS), "drives": list(layout.DRIVES), "traits": list(layout.TRAITS),
            "origins": list(layout.ORIGINS), "causes": list(layout.CAUSES), "species": list(SPECIES),
            "hidden": [s.hidden for s in cfg.species], "stepsPerDay": cfg.steps_per_day,
            "daysPerYear": cfg.days_per_year, "adultYears": [s.adult_years for s in cfg.species]}


@app.get("/api/runs")
def get_runs():
    return snapshots.runs_in(RUNS)


def run_folder(run: str):
    """The folder of a run named in the path. Unknown or malformed ids, and anything that would lead
    outside runs/, are 404."""
    folder = snapshots.run_folder(RUNS, run)
    if folder is None:
        raise HTTPException(404, f"There is no run '{run}'")
    return folder


Folder = Annotated[Path, Depends(run_folder)]
World = Annotated[int, Query(ge=0, lt=1024)]


def records(folder, world):
    events = Events(folder)
    if world >= events.worlds_count:
        raise HTTPException(404, f"This run has {events.worlds_count} worlds")
    return events


@app.get("/api/runs/{run}/history")
def get_history(folder: Folder, world: World = 0):
    return records(folder, world).history(world)


@app.get("/api/runs/{run}/events")
def get_events(folder: Folder, world: World = 0, after: Annotated[int, Query(ge=0)] = 0,
               limit: Annotated[int, Query(ge=1, le=2000)] = 200, kinds: str = "",
               newest: Annotated[int, Query(ge=0, le=1)] = 0):
    wanted = [kind for kind in kinds.split(",") if kind in KINDS]
    if kinds and not wanted:
        return []
    return records(folder, world).read(world, after, limit, wanted, newest=bool(newest))


@app.get("/api/runs/{run}/moments")
def get_moments(folder: Folder, world: World = 0):
    records(folder, world)
    return [{"step": step, "file": path.name} for step, path in snapshots.moments(folder)]


@app.get("/api/runs/{run}/family")
def get_family(folder: Folder, world: World = 0, species: str = "human"):
    if species not in SPECIES:
        raise HTTPException(404, f"Species is one of {', '.join(SPECIES)}")
    return records(folder, world).family(world, SPECIES.index(species))


@app.get("/api/runs/{run}/discoveries")
def get_discoveries(folder: Folder, world: World = 0):
    return discoveries.find(records(folder, world), world)


@app.get("/api/runs/{run}/worlds")
def get_worlds(folder: Folder):
    return Events(folder).worlds()


@app.get("/api/lab")
def get_lab():
    return report.results(RUNS)


@app.websocket("/ws")
async def socket(ws: WebSocket):
    await ws.accept()
    engine = app.state.engine
    client = Client(asyncio.get_running_loop())
    engine.join_browser(client)

    async def listen():
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            command = parse(message.get("text"))
            if command is not None:
                engine.obey(client, command)

    async def talk():
        while True:
            payload = await client.next()
            if isinstance(payload, bytes):
                await ws.send_bytes(payload)
            else:
                await ws.send_json(payload)

    tasks = [asyncio.create_task(listen()), asyncio.create_task(talk())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if not isinstance(task.exception(), (WebSocketDisconnect, RuntimeError, type(None))):
                task.result()
    finally:
        engine.leave(client)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@app.get("/{path:path}")
def page(path: str):
    """Files of the built page. Any other path that is not under /api is a page of the app."""
    if path.startswith("api/") or not (STATIC / "index.html").is_file():
        raise HTTPException(404, "Not found")
    file = (STATIC / path).resolve()
    if path and file.is_file() and STATIC.resolve() in file.parents:
        return FileResponse(file)
    return FileResponse(STATIC / "index.html")
