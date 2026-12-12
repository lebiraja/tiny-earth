"""The engine thread, and the browsers it shows one world to.

One thread owns the Session and the GPU. Browsers only change what is shown and how fast time
passes: every browser watches the same world at the same speed, only `select` belongs to one browser.
WebSocket handlers never step a world; they put commands here and take frames out.
"""
import asyncio
import gc
import json
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..layout import N_SENSES, TRAITS
from ..lab import discoveries
from ..lab.neurons import Recorder
from ..run import guard, snapshots
from ..run.events import Events
from . import frames

FULL_SPEED_BLOCK = 20       # steps per block at speed 0
CREATURES_EVERY = 0.05      # seconds: at most 20 creature frames a second
FIELDS_EVERY = 0.5
DETAIL_EVERY = 0.5
WEIGHTS_EVERY = 2.0
SAMPLE_EVERY = 0.5
GRACE = 30.0                # seconds without any browser before the GPU is let go
LONG_PAUSE = 300.0          # seconds paused before the GPU is let go
RECENT_EVENTS = 100         # sent after the status when a browser arrives or the world changes
QUEUED_EVENTS = 300
LAND_CHANGE = 0.01          # metres of rock that make a new LAND frame worth sending
THING_PROPS = discoveries.PROPS[:9]


# ---- what a browser may say ----

class _Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)


class Watch(_Command):
    cmd: Literal["watch"]
    run: Annotated[str, Field(pattern=f"^{snapshots.RUN_ID.pattern}$")]
    world: Annotated[int, Field(ge=0, lt=1024)]


class Moment(_Command):
    cmd: Literal["moment"]
    step: Annotated[int, Field(ge=0)] | None


class Select(_Command):
    cmd: Literal["select"]
    id: Annotated[int, Field(ge=0)] | None


class Speed(_Command):
    cmd: Literal["speed"]
    value: Literal[0, 4, 20, 100]


class Pause(_Command):
    cmd: Literal["pause"]
    value: bool


COMMAND = TypeAdapter(Annotated[Watch | Moment | Select | Speed | Pause, Field(discriminator="cmd")])


def parse(text):
    """The command in a text message, or None for anything else, which is then ignored."""
    if not isinstance(text, str) or len(text) > 1000:
        return None
    try:
        return COMMAND.validate_json(text)
    except ValidationError:
        return None


# ---- one browser ----

class Client:
    """One browser. Messages leave in the order they came, but a newer frame of a kind replaces an
    older one that has not left yet, in its place. So a slow browser skips frames instead of falling
    behind, and an event never overtakes the status that came before it. At most 300 events wait."""

    def __init__(self, loop):
        self.loop = loop
        self.selected = None
        self.fresh = True           # has not had the recent events yet
        self.box = {}
        self.waiting_events = deque()
        self.ready = asyncio.Event()

    def put(self, key, payload):
        """From any thread."""
        try:
            self.loop.call_soon_threadsafe(self._put, key, payload)
        except RuntimeError:        # the browser's loop has already closed
            pass

    def clear(self):
        try:
            self.loop.call_soon_threadsafe(self._clear)
        except RuntimeError:
            pass

    def _put(self, key, payload):
        if key == "event":
            key = ("event", payload["n"])
            self.waiting_events.append(key)
            if len(self.waiting_events) > QUEUED_EVENTS:
                self.box.pop(self.waiting_events.popleft(), None)
        self.box[key] = payload
        self.ready.set()

    def _clear(self):
        self.box.clear()
        self.waiting_events.clear()

    async def next(self):
        """The next message: bytes for a frame, a dict for JSON."""
        while not self.box:
            self.ready.clear()
            await self.ready.wait()
        key = next(iter(self.box))
        if key in self.waiting_events:
            self.waiting_events.remove(key)
        return self.box.pop(key)


# ---- the engine ----

@dataclass(frozen=True)
class Wish:
    run: str | None = None      # None = the newest run
    world: int = 0
    moment: int | None = None


@dataclass
class Watched:
    """A selected creature."""
    id: int
    slot: int | None
    recorder: Recorder
    detail: dict | None = None
    sent: dict = field(default_factory=dict)


class Engine(threading.Thread):
    def __init__(self, runs):
        super().__init__(name="engine", daemon=True)
        self.runs = Path(runs)
        self.lock = threading.Lock()            # guards clients, cache, wish, speed, paused
        self.woken, self.quit = threading.Event(), threading.Event()
        self.clients, self.cache = set(), {}
        self.wish, self.shown = Wish(), None
        self.speed, self.paused, self.news = 4, False, True
        self.paused_since = self.alone_since = self.due = 0.0
        self.session = self.held = None
        self.asleep = self.first = self.hot = False
        self.world, self.bodies, self.height, self.watched = 0, None, None, {}
        self.sent, self.rate, self.live_seen = {}, deque(maxlen=40), None
        self.device = guard.device_name()
        self.scene = {"run": "", "kind": "demo", "world": 0, "worlds": 0, "step": 0, "size": 0, "copy": False,
                      "sampled": False, "message": None, "population": [0, 0, 0], "season": "spring", "day": 1,
                      "year": 0, "clock": 0.0, "air": 0.0, "weather": "clear"}

    # ---- from the browsers' side ----

    def join_browser(self, client):
        with self.lock:
            self.clients.add(client)
            for key, payload in self.cache.items():
                client.put(key, payload)
            self.news = True
        self.woken.set()

    def leave(self, client):
        with self.lock:
            self.clients.discard(client)
            if not self.clients:
                self.alone_since = time.monotonic()

    def obey(self, client, command):
        """Apply one parsed command. Only what is shown and how fast it goes can change."""
        with self.lock:
            if isinstance(command, Watch):
                self.wish = Wish(command.run, command.world)
                self.asleep = False
            elif isinstance(command, Moment) and self.wish.run is not None:
                self.wish = replace(self.wish, moment=command.step)
                self.asleep = False
            elif isinstance(command, Select):
                client.selected = command.id
            elif isinstance(command, Speed):
                self.speed, self.due = command.value, 0.0
            elif isinstance(command, Pause):
                self.paused, self.paused_since = command.value, time.monotonic()
                self.asleep = self.asleep and command.value
            self.news = True
        self.woken.set()

    def stop(self):
        self.quit.set()
        self.woken.set()
        self.join()

    @property
    def health(self):
        return {"ok": True, "device": self.device, "run": self.scene["run"] or None, "step": self.scene["step"]}

    # ---- the thread ----

    def run(self):
        while not self.quit.is_set():
            try:
                self._turn()
            except Exception:       # keep serving the page, and say what went wrong
                traceback.print_exc()
                self._close(save=False)
                self._say(message="The engine stopped with an error, see the server log. Trying again in 10 s.")
                self.quit.wait(10)
        self._close()

    def _nap(self, seconds):
        self.woken.wait(max(seconds, 0.0))
        self.woken.clear()

    def _turn(self):
        now = time.monotonic()
        with self.lock:
            clients, wish, news = list(self.clients), self.wish, self.news
            self.news = False
        if not clients:
            if self.session and now - self.alone_since > GRACE:
                self._close()
            self._nap(1.0)
            return
        if wish.run is None:
            runs = snapshots.runs_in(self.runs)
            if not runs:
                self._say(message="There are no runs yet. Make one with: docker compose run --rm earth "
                                  "python -m tinyearth.run new --kind demo")
                self._nap(2.0)
                return
            with self.lock:
                self.wish = wish = replace(wish, run=runs[0]["id"])
        if self.asleep:
            if news:
                self._send_status()
            self._nap(0.5)
            return
        if (self.session is None or wish != self.shown) and not self._open(wish):
            return
        if news:
            self._send_status()
        self._welcome(self.session.records, self.world)
        self._follow(clients)
        self._play(now)

    def _open(self, wish):
        """Show what the browsers asked for. False when it cannot be stepped here."""
        import jax

        from ..run.session import Session
        folder = snapshots.run_folder(self.runs, wish.run)
        if folder is None:
            self._close()
            self._say(run=wish.run, message=f"There is no run called '{wish.run}'.")
            self._nap(2.0)
            return False
        same = self.session is not None and self.shown is not None and self.session.id == wish.run \
            and self.shown.moment == wish.moment
        if not same:
            self._close()
            try:
                self.held = guard.lock(self.runs, wish.run)
                self.held.__enter__()
            except guard.Busy as busy:
                self.held = None
                self._sample(wish, busy.run)
                return False
            self._say(run=wish.run, sampled=False, copy=wish.moment is not None,
                      message="Loading this world. The first time it is compiled, which takes a few minutes.")
            moment = wish.moment if snapshots.moments(folder) else None
            self.session = Session(folder, moment=moment)
            self.device = jax.devices()[0].device_kind
            self.live_seen = None
        self.world = min(wish.world, self.session.count - 1)
        self.shown, self.first, self.due = wish, True, 0.0
        self._reset_view()
        s = self.session
        self._say(run=s.id, kind=s.kind, world=self.world, worlds=s.count, size=s.cfg.size, step=s.step,
                  copy=s.copy, sampled=False, message=None)
        with self.lock:
            for client in self.clients:
                client.fresh = True
        return True

    def _reset_view(self):
        with self.lock:
            self.cache.clear()
            for client in self.clients:
                client.clear()
        self.watched, self.sent, self.bodies, self.height = {}, {}, None, None
        self.rate.clear()

    def _close(self, save=True):
        """Save, and give the GPU back."""
        if self.session is not None:
            try:
                if save:
                    self.session.save()
            finally:
                self.session.close()
                self.session = None
                gc.collect()
        if self.held is not None:
            self.held.__exit__(None, None, None)
            self.held = None

    # ---- stepping and showing ----

    def _play(self, now):
        if self.paused and not self.first:
            if now - self.paused_since > LONG_PAUSE:
                self._close()
                self.asleep = True
                self._say(message="Paused for a long time, so the GPU was let go. Continue to load the world again.")
                return
            self._follow_selected(now, stepped=False)
            self._nap(0.1)
            return
        if self.speed and not self.first:
            if now < self.due:
                self._nap(self.due - now)
                return
            self.due = max(self.due + 1 / self.speed, now)
        guard.wait_until_cool(self.quit.is_set, self._heat)
        if self.hot:
            self.hot = False
            self._say(message=None)

        s = self.session
        _, events = s.advance(FULL_SPEED_BLOCK if self.speed == 0 else 1, watch=self.world)
        self.rate.append((time.monotonic(), s.step))
        for event in events:
            if event["world"] == self.world:
                self._share("event", {"type": "event"} | event)
        self._show(time.monotonic())
        self.first = False

    def _heat(self, text):
        self.hot = True
        self._say(message=text)

    def _due(self, name, every, now):
        if self.first or now - self.sent.get(name, -1e9) >= every:
            self.sent[name] = now
            return True
        return False

    def _show(self, now):
        s, w = self.session, self.world
        if self._due("fields", FIELDS_EVERY, now):
            view = s.view(w)
            if self.height is None or np.abs(view["height"] - self.height).max() > LAND_CHANGE:
                self.height = view["height"]
                self._share("land", view["land"])
            self._share("fields", view["fields"])
            self._share("objects", view["objects"])
            self._share("creatures", view["creatures"])
            self.bodies = view["bodies"]
            self.scene |= view["facts"] | {"step": s.step}
            self._send_status()
        elif self._due("creatures", CREATURES_EVERY, now):
            c, o = s.bodies(w)
            self.bodies = (c, o)
            self._share("creatures", frames.creatures(s.cfg, s.step, c, o, s.hurt[w]))
        self._follow_selected(now, stepped=True)

    def _share(self, key, payload):
        """To every browser. Frames are also kept for browsers that arrive later."""
        with self.lock:
            if key != "event":
                self.cache[key] = payload
            for client in self.clients:
                client.put(key, payload)

    def _say(self, **changes):
        self.scene |= changes
        self._send_status()

    def _send_status(self):
        rate = 0.0
        if len(self.rate) > 1 and self.rate[-1][0] > self.rate[0][0]:
            rate = (self.rate[-1][1] - self.rate[0][1]) / (self.rate[-1][0] - self.rate[0][0])
        self._share("status", {"type": "status", **self.scene, "speed": self.speed, "paused": self.paused,
                               "stepsPerSecond": round(rate, 1), "device": self.device})

    def _welcome(self, records, world):
        """The recent events, after the status, for browsers that arrived or whose world changed."""
        with self.lock:
            fresh = [client for client in self.clients if client.fresh]
        if not fresh:
            return
        for event in records.latest(world, RECENT_EVENTS):
            for client in fresh:
                client.put("event", {"type": "event"} | event)
        for client in fresh:
            client.fresh = False

    # ---- selected creatures ----

    def _follow(self, clients):
        """Keep one Watched per creature that some browser selected."""
        wanted = {client.selected for client in clients} - {None}
        for gone in set(self.watched) - wanted:
            del self.watched[gone]
        if self.bodies is None:
            return
        for id_ in wanted - set(self.watched):
            slots = np.flatnonzero(self.bodies[0].id == id_)
            if len(slots):
                hidden = self.session.cfg.species[int(self.session.species[slots[0]])].hidden
                self.watched[id_] = Watched(id_, int(slots[0]), Recorder(N_SENSES, hidden))

    def _to(self, id_, key, payload):
        with self.lock:
            for client in self.clients:
                if client.selected == id_:
                    client.put(key, payload)

    def _follow_selected(self, now, stepped):
        s, w = self.session, self.world
        if self.bodies is None:
            return
        c, o = self.bodies
        for watched in self.watched.values():
            first = not watched.sent
            if watched.slot is not None and c.id[watched.slot] != watched.id:
                watched.slot = None                     # dead, and the slot went to a newborn
            if watched.slot is None:
                if watched.detail and watched.detail["alive"]:
                    watched.detail = watched.detail | {"alive": False}
                    self._to(watched.id, "creature", watched.detail)
                continue
            slot = watched.slot
            if s.trace is not None and (stepped or first):
                senses, hidden, outputs = s.traced(slot)
                if stepped:
                    watched.recorder.add(senses, hidden, outputs)
                self._to(watched.id, "brain", frames.brain(s.cfg, s.step, watched.id, senses[-1], hidden[-1],
                                                           outputs[-1]))
            if first or now - watched.sent.get("detail", -1e9) >= DETAIL_EVERY:
                watched.sent["detail"] = now
                genome, mind = s.brain(w, slot)
                children = s.records.children(w, watched.id, until=s.step)
                watched.detail = creature_detail(s.cfg, c, o, slot, int(s.species[slot]), genome, mind, children)
                self._to(watched.id, "creature", watched.detail)
                if first or now - watched.sent.get("weights", -1e9) >= WEIGHTS_EVERY:
                    watched.sent["weights"] = now
                    self._to(watched.id, "weights", frames.weights(
                        s.cfg, s.step, watched.id, genome.senses, genome.recurrent, genome.actions,
                        mind.learned_recurrent, mind.learned_actions))
                    self._to(watched.id, "neurons", {"type": "neurons", "id": watched.id,
                                                     "samples": watched.recorder.samples,
                                                     "links": watched.recorder.links()})

    # ---- a run that another process is stepping ----

    def _sample(self, wish, holder):
        """Show the samples that an evolving run writes every few seconds."""
        folder = snapshots.run_folder(self.runs, holder) if holder else None
        live = folder / "live.npz" if folder else None
        if live is None or not live.exists():
            self._say(sampled=False, message=f"The GPU is busy with {holder or 'another job'}. "
                                             "This page goes on by itself when it is free.")
            self._nap(2.0)
            return
        changed = live.stat().st_mtime
        if (holder, wish.world, changed) != self.live_seen:
            with np.load(live) as data:
                count, step = int(data["worlds"]), int(data["step"])
                w = min(wish.world, count - 1)
                parts = {name: data[f"{name}{w}"].tobytes() for name in ("land", "fields", "creatures", "objects")}
                facts = json.loads(str(data[f"facts{w}"]))
            before = self.live_seen
            if before is None or before[:2] != (holder, wish.world):
                self._reset_view()
                newest = Events(folder).read(w, limit=1, newest=True)
                self.sent["event"] = newest[0]["n"] if newest else 0
                with self.lock:
                    for client in self.clients:
                        client.fresh = True
            self.rate.append((changed, step))
            for name, payload in parts.items():
                self._share(name, payload)
            for event in Events(folder).read(w, after=self.sent.get("event", 0), limit=QUEUED_EVENTS):
                self._share("event", {"type": "event"} | event)
                self.sent["event"] = event["n"]
            other = f"Run {holder} is using the GPU, so {wish.run} cannot run now. " if wish.run != holder else ""
            config = snapshots.read_json(folder / "config.json")
            self._say(run=holder, kind=config["kind"], world=w, worlds=count, step=step,
                      size=config["config"]["size"], copy=False, sampled=True,
                      message=other + "Selected creatures show no details while another process runs the world."
                      if other else None, **facts)
            self._welcome(Events(folder), w)
            self.live_seen = (holder, wish.world, changed)
        self._nap(SAMPLE_EVERY)


def describe_thing(o, slot):
    return {"id": int(o.id[slot]), "maker": int(o.maker[slot]),
            "parents": [int(o.parent_a[slot]), int(o.parent_b[slot])], "depth": int(o.depth[slot]),
            "bornStep": int(o.born[slot]), **{name: round(float(getattr(o, name)[slot]), 4) for name in THING_PROPS},
            "origin": [round(float(v), 3) for v in o.origin[slot]]}


def creature_detail(cfg, c, o, slot, species, genome, mind, children):
    """The `creature` message of docs/API.md for the creature in `slot`."""
    from ..life import genome as genes
    from ..life.birth import pregnancy_steps

    def size(*matrices):
        return sum(float(np.sqrt((np.asarray(m) ** 2).sum())) for m in matrices)

    learned = size(mind.learned_recurrent, mind.learned_actions)
    born = size(genome.recurrent, genome.actions)
    left, held = int(c.pregnant[slot]), int(c.held[slot])
    kind = cfg.species[species]
    return {
        "type": "creature", "id": int(c.id[slot]), "species": species, "female": bool(c.female[slot]),
        "ageYears": round(float(c.age[slot]) / cfg.steps_per_year, 3),
        "stage": int(frames.stages(cfg, c.age[slot:slot + 1], np.array([species]))[0]),
        "generation": int(c.generation[slot]), "mother": int(c.mother[slot]), "father": int(c.father[slot]),
        "children": children, "alive": bool(c.alive[slot]),
        "needs": [round(float(v), 3) for v in c.drives[slot]],
        "energy": round(float(c.energy[slot]) / (kind.reserve * max(float(c.flesh[slot]) / kind.flesh, 0.01)), 3),
        "water": round(float(c.water[slot]), 3),
        "warmth": round(float(c.warmth[slot]), 2), "tired": round(float(c.tired[slot]), 3),
        "injury": round(float(c.injury[slot]), 3), "illness": round(float(c.illness[slot]), 3),
        "pregnant": round(1 - left / pregnancy_steps(cfg, species), 3) if left else 0.0,
        "milk": round(float(c.milk[slot]), 3), "move": int(c.move[slot]), "hand": int(c.hand[slot]),
        "sound": int(c.sound[slot]), "held": describe_thing(o, held) if held >= 0 else None,
        "traits": [round(float(genes.trait(genome, name)), 4) for name in TRAITS],
        "learnedShare": round(learned / (learned + born), 4) if learned + born else 0.0,
        "surprise": round(float(mind.surprise), 4),
    }
