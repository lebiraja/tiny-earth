"""Files of a run: its settings, and whole worlds saved in a way that a crash cannot spoil.

Everything is written to a temporary file first and renamed when it is complete.
"""
import functools
import json
import os
import re
from pathlib import Path

import jax
import numpy as np

from ..config import Config

META = "meta"
RUN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def write_json(path, data):
    path = Path(path)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)


def read_json(path, missing=None):
    """The contents of a JSON file, or `missing` when there is no such file."""
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return missing


def config_of(folder):
    """(Config, the whole config.json) of a run."""
    raw = json.loads((Path(folder) / "config.json").read_text())
    return Config.from_json(json.dumps(raw["config"])), raw


def write_arrays(path, arrays):
    temp = Path(path).with_name(f"{Path(path).name}.{os.getpid()}.tmp")
    with open(temp, "wb") as file:
        np.savez(file, **arrays)
    temp.replace(path)


def _living_rows(cfg, path, alive, pregnant):
    """Which rows of an array are worth saving: (worlds, slots) mask, or None for all of it.

    Brains are 95% of a world, and most slots are empty. The brain of an empty slot is never read,
    nor is the womb of a creature that is not pregnant, so both come back as zeros.
    """
    if getattr(path[0], "name", None) != "pools":
        return None
    slots = cfg.slots_of(path[1].idx)
    return (alive & pregnant if path[2].name == "womb" else alive)[:, slots]


def save(cfg, path, worlds):
    """Write all worlds of a run. Arrays keep their place in World as their name in the file."""
    alive = np.asarray(worlds.creatures.alive)
    pregnant = np.asarray(worlds.creatures.pregnant) > 0
    arrays = {META: np.array([cfg.digest, str(len(alive))])}
    for keys, leaf in jax.tree_util.tree_flatten_with_path(worlds)[0]:
        rows = _living_rows(cfg, keys, alive, pregnant)
        values = np.asarray(leaf)
        arrays[jax.tree_util.keystr(keys)] = values if rows is None else values[rows]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_arrays(path, arrays)


def load(cfg, path):
    """The worlds of a file, exactly as they went on. The file must belong to this Config."""
    from ..step import new_world
    with np.load(path) as data:
        digest, count = data[META]
        if digest != cfg.digest:
            raise ValueError(f"{path} was made with other settings ({digest}, not {cfg.digest})")
        keys = jax.random.split(jax.random.key(0), int(count))
        shapes = jax.eval_shape(jax.vmap(functools.partial(new_world, cfg)), keys)
        alive, pregnant = data[".creatures.alive"], data[".creatures.pregnant"] > 0

        def read(keys, shape):
            rows = _living_rows(cfg, keys, alive, pregnant)
            values = data[jax.tree_util.keystr(keys)]
            if rows is not None:
                values, found = np.zeros(shape.shape, shape.dtype), values
                values[rows] = found
            if values.shape != shape.shape or values.dtype != shape.dtype:
                raise ValueError(f"{path}: {jax.tree_util.keystr(keys)} does not fit this version of the engine")
            return jax.device_put(values)

        return jax.tree_util.tree_map_with_path(read, shapes)


def moments(folder):
    """[(step, path)] of all saved moments, oldest first."""
    files = sorted((Path(folder) / "snapshots").glob("*.npz"))
    return [(int(file.stem), file) for file in files]


def path_of(folder, step):
    return Path(folder) / "snapshots" / f"{step:010d}.npz"


def prune(folder, keep=50):
    """Delete old moments, but keep the newest `keep` and always the very first one."""
    for _, file in moments(folder)[1:-keep]:
        file.unlink()


def run_folder(runs, run):
    """The folder of a run, or None. Ids must match RUN_ID, so no id can lead outside `runs`."""
    if not isinstance(run, str) or not RUN_ID.fullmatch(run):
        return None
    folder = Path(runs) / run
    if not (folder / "config.json").is_file() or folder.resolve().parent != Path(runs).resolve():
        return None
    return folder


def runs_in(runs):
    """What /api/runs shows for every run, newest first."""
    found = []
    for config_file in Path(runs).glob("*/config.json"):
        folder = run_folder(runs, config_file.parent.name)
        if folder is None:
            continue
        raw = read_json(config_file)
        status = read_json(folder / "status.json", {})
        state = status.get("state", "new") if status.get("valid", True) else "invalid"
        found.append({"id": folder.name, "kind": raw["kind"], "created": raw["created"],
                      "step": status.get("step", 0), "worlds": raw["worlds"], "size": raw["config"]["size"],
                      "status": state, "species": raw.get("species", []), "note": raw.get("note", "")})
    return sorted(found, key=lambda run: run["created"], reverse=True)
