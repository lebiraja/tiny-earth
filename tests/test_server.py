"""The server: exact frame bytes, the command whitelist, read-only behaviour, safe paths."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tinyearth.config import Config
from tinyearth.run import guard, snapshots
from tinyearth.serve import app as server
from tinyearth.serve import frames
from tinyearth.serve.viewer import Client, Engine, parse

CFG = Config(size=8)


def test_record_sizes_follow_the_api():
    assert (frames.HEAD.itemsize, frames.CREATURE.itemsize, frames.OBJECT.itemsize, frames.BRAIN_HEAD.itemsize) \
        == (16, 32, 16, 12)


def fake_world(cfg):
    n, m = cfg.total_slots, 4
    c = SimpleNamespace(
        alive=np.zeros(n, bool), id=np.arange(n), pos=np.zeros((n, 2), np.int32), female=np.zeros(n, bool),
        heading=np.zeros(n, int), move=np.zeros(n, int), hand=np.zeros(n, int), sound=np.zeros(n, int),
        age=np.zeros(n, int), pregnant=np.zeros(n, int), illness=np.zeros(n), injury=np.zeros(n),
        held=np.full(n, -1), energy=np.zeros(n), water=np.zeros(n), warmth=np.full(n, 37.0), tired=np.zeros(n),
        flesh=np.zeros(n), generation=np.zeros(n, int))
    o = SimpleNamespace(
        alive=np.array([True, True, False, True]), holder=np.array([-1, 5, -1, -1]), id=np.array([7, 8, -1, 9]),
        pos=np.array([[1, 2], [0, 0], [0, 0], [3, 4]]), origin=np.eye(6)[[0, 2, 0, 5]], depth=np.array([0, 3, 0, 1]),
        sharpness=np.array([1.0, 0.5, 0, 0]), length=np.array([2.0, 1, 0, 8]), mass=np.array([1.5, 2, 0, 3]))
    human = cfg.slots_of(2).start
    for slot in (0, 3, human):
        c.alive[slot] = True
    c.pos[human], c.female[human], c.age[human] = (5, 6), True, 20 * cfg.steps_per_year
    c.energy[human], c.flesh[human], c.held[human] = 20.0, 60.0, 1
    c.warmth[human], c.generation[human], c.pregnant[human] = 44.0, 70000, 10
    return c, o, human


def test_creature_frame_round_trip():
    c, o, human = fake_world(CFG)
    hurt = np.zeros(CFG.total_slots, bool)
    hurt[human] = True
    frame = frames.creatures(CFG, 77, c, o, hurt)
    assert len(frame) == 16 + 3 * 32
    head = np.frombuffer(frame[:16], frames.HEAD)[0]
    assert (head["kind"], head["version"], head["size"], head["step"], head["count"]) == (3, 1, 8, 77, 3)
    record = np.frombuffer(frame[16:], frames.CREATURE)[2]
    assert (record["id"], record["row"], record["col"], record["species"], record["female"]) == (human, 5, 6, 2, 1)
    assert record["stage"] == 2 and record["flags"] == frames.PREGNANT | frames.HOLDING | frames.HURT
    assert record["energy"] == 128 and record["warmth"] == 255 and record["bodySize"] == 255
    assert record["heldLook"] == 2 and record["heldId"] == 8 and record["generation"] == 65535
    assert record["ageYears"] == pytest.approx(20)
    other = np.frombuffer(frame[16:], frames.CREATURE)[0]
    assert other["heldId"] == frames.NO_OBJECT and other["heldLook"] == frames.NOTHING_HELD


def test_object_land_fields_brain_and_weights_frames():
    _, o, _ = fake_world(CFG)
    frame = frames.ground_objects(CFG, 5, o)
    assert len(frame) == 16 + 2 * 16
    things = np.frombuffer(frame[16:], frames.OBJECT)
    assert list(things["id"]) == [7, 9] and list(things["look"]) == [0, 5] and things["length"][1] == 255
    assert things["mass"][0] == pytest.approx(1.5) and things["sharpness"][0] == 255

    height = np.linspace(-2, 6, 64, dtype=np.float32).reshape(8, 8)
    land = frames.land(1, height)
    assert len(land) == 16 + 8 + 2 * 64
    low, high = np.frombuffer(land[16:24], "<f4")
    heights = np.frombuffer(land[24:], "<u2")
    assert (low, high) == (-2, 6) and heights[0] == 0 and heights[-1] == 65535

    maps = {name: np.full((8, 8), top, np.float32) for name, (_, top) in frames.layers(CFG).items()}
    fields = frames.fields(CFG, 1, maps, 0.5, 1.0, (0.1, -0.2))
    assert len(fields) == 16 + 16 + 13 * 64
    assert np.frombuffer(fields[:16], frames.HEAD)[0]["count"] == 13
    assert set(np.frombuffer(fields[32:], np.uint8)) == {255}

    brain = frames.brain(CFG, 1, 17, np.zeros(230), np.ones(64), np.zeros(22))
    assert len(brain) == 16 + 12 + 4 * (230 + 64 + 22)
    assert tuple(np.frombuffer(brain[16:28], frames.BRAIN_HEAD)[0])[:4] == (17, 230, 64, 22)
    h, i, o_ = 64, 230, 22
    weights = frames.weights(CFG, 1, 17, np.zeros((h, i)), np.zeros((h, h)), np.ones((o_, h)),
                             np.zeros((h, h)), np.zeros((o_, h)))
    assert len(weights) == 16 + 12 + 4 * (h * i + 2 * h * h + 2 * o_ * h)
    floats = np.frombuffer(weights[28:], "<f4")
    assert floats[h * i + h * h:h * i + h * h + o_ * h].min() == 1


def test_calendar_words():
    cfg = Config()
    facts = frames.conditions(cfg, cfg.steps_per_year + 4 * cfg.steps_per_day + 120,
                              {"air": np.full((2, 2), -3.0), "rain": np.ones((2, 2)), "cloud": np.ones((2, 2))}, 0)
    assert (facts["season"], facts["day"], facts["year"], facts["clock"]) == ("summer", 5, 1, 12)
    assert facts["weather"] == "snow"


GOOD = [{"cmd": "watch", "run": "demo-20261212-101010", "world": 0}, {"cmd": "moment", "step": 120},
        {"cmd": "moment", "step": None}, {"cmd": "select", "id": 17}, {"cmd": "select", "id": None},
        {"cmd": "speed", "value": 0}, {"cmd": "speed", "value": 100}, {"cmd": "pause", "value": True}]
BAD = [{"cmd": "train", "action": "restart"}, {"cmd": "step"}, {"cmd": "save"}, {"cmd": "watch", "run": "../x", "world": 0},
       {"cmd": "watch", "run": "a/b", "world": 0}, {"cmd": "watch", "run": "Demo", "world": 0},
       {"cmd": "watch", "run": "demo", "world": -1}, {"cmd": "watch", "run": "demo", "world": "0"},
       {"cmd": "watch", "run": "demo\n", "world": 0}, {"cmd": "moment"}, {"cmd": "moment", "step": -5},
       {"cmd": "select", "id": True}, {"cmd": "speed", "value": 5}, {"cmd": "speed", "value": True},
       {"cmd": "pause", "value": 1}, {"cmd": "pause"}, ["watch"], "watch", 17, None]


def test_only_the_five_commands_are_understood():
    assert all(parse(json.dumps(message)) is not None for message in GOOD)
    assert all(parse(json.dumps(message)) is None for message in BAD)
    assert parse("{not json") is None and parse(None) is None and parse(" " * 2000) is None


def test_commands_change_only_what_is_shown(tmp_path):
    engine = Engine(tmp_path)
    client = Client(loop=None)
    allowed = {"wish", "speed", "paused", "paused_since", "due", "news", "asleep"}
    before = {name: value for name, value in vars(engine).items() if name not in allowed}
    for message in GOOD + BAD:
        command = parse(json.dumps(message))
        if command is not None:
            engine.obey(client, command)
    after = {name: value for name, value in vars(engine).items() if name not in allowed}
    assert after.keys() == before.keys() and all(after[k] is before[k] for k in before)
    assert engine.session is None and engine.speed == 100 and engine.paused


def files_of(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.rglob("*"))
            if path.is_file()}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    return tmp_path


def until(ws, want, most=200):
    for _ in range(most):
        message = ws.receive()
        if message.get("text"):
            data = json.loads(message["text"])
            if want(data):
                return data
    raise AssertionError("the message never came")


def test_without_runs_the_status_says_how_to_make_one(runs):
    with TestClient(server.app) as client, client.websocket_connect("/ws") as ws:
        status = until(ws, lambda m: m["type"] == "status" and m["message"])
        assert "python -m tinyearth.run new" in status["message"] and status["run"] == ""
        assert client.get("/health").json()["ok"]
        assert client.get("/api/runs").json() == []


def test_no_message_changes_a_run(runs):
    folder = runs / "demo-20261212-101010"
    folder.mkdir()
    snapshots.write_json(folder / "config.json", {"config": json.loads(CFG.to_json()), "kind": "demo", "worlds": 1,
                                                  "created": "2026-12-12T10:10:10Z", "seed": 0})
    before = files_of(folder)
    # Another process holds the GPU, so the server may only look.
    with guard.lock(runs, "someone-else"), TestClient(server.app) as client, client.websocket_connect("/ws") as ws:
        for message in GOOD + BAD:
            ws.send_text(json.dumps(message))
        ws.send_bytes(b"\x00\x01")
        ws.send_text("{broken")
        status = until(ws, lambda m: m["type"] == "status" and m["message"] and "busy" in m["message"])
        assert not status["sampled"]
        assert client.get("/api/runs").json()[0]["id"] == folder.name
    assert files_of(folder) == before


def test_paths_cannot_leave_the_runs_folder(runs, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    snapshots.write_json(outside / "config.json", {"config": {}, "kind": "demo", "worlds": 1, "created": "", "seed": 0})
    (runs / "escape").symlink_to(outside, target_is_directory=True)
    with TestClient(server.app) as client:
        for path in ("/api/runs/..%2Foutside/history", "/api/runs/escape/history", "/api/runs/Bad_Id/events",
                     "/api/runs/%2E%2E/worlds", "/api/runs/nothing-here/moments"):
            assert client.get(path).status_code == 404, path
        assert client.get("/api/runs").json() == []
        assert client.get("/api/lab").status_code == 200
        assert client.get("/api/nothing").status_code == 404
