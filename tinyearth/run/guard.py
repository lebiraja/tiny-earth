"""Keeps the laptop safe: one GPU job at a time, and a pause when the GPU gets hot."""
import contextlib
import fcntl
import json
import os
import time
from pathlib import Path

import pynvml

HOT = 85                # degrees C: pause here
COOL = 75               # and continue here
CHECK_EVERY = 5.0       # seconds

_next_check = 0.0


class Busy(Exception):
    """Another process has the GPU. `run` is the id it wrote into the lock file."""

    def __init__(self, run):
        super().__init__(f"The GPU is in use by run '{run or 'unknown'}'")
        self.run = run


def _ask(question):
    """One question to the GPU driver, None when there is no driver or no GPU."""
    try:
        pynvml.nvmlInit()
        try:
            return question(pynvml.nvmlDeviceGetHandleByIndex(0))
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return None


def gpu_temperature():
    """Degrees C, or None when it cannot be read."""
    return _ask(lambda gpu: pynvml.nvmlDeviceGetTemperature(gpu, pynvml.NVML_TEMPERATURE_GPU))


def device_name():
    """The GPU's name without starting JAX, or 'cpu'."""
    return _ask(pynvml.nvmlDeviceGetName) or "cpu"


def wait_until_cool(stop=lambda: False, say=lambda text: print(text, flush=True)):
    """Call between blocks of steps. Returns at once unless the GPU is hot."""
    global _next_check
    if time.monotonic() < _next_check:
        return
    heat = gpu_temperature()
    if heat is not None and heat >= HOT:
        say(f"The GPU is at {heat} C. Waiting until it is down to {COOL} C.")
        while heat is not None and heat > COOL and not stop():
            time.sleep(1)
            heat = gpu_temperature()
    _next_check = time.monotonic() + CHECK_EVERY


@contextlib.contextmanager
def lock(runs, run, patience=0.0):
    """Hold the GPU for `run`. Raises Busy when another process still has it after `patience` seconds."""
    until = time.monotonic() + patience
    with open(Path(runs) / "gpu.lock", "a+") as file:
        while not _take(file, fcntl.LOCK_EX):
            if time.monotonic() >= until:
                raise Busy(_holder_in(file))
            time.sleep(0.2)
        _write(file, json.dumps({"run": run, "pid": os.getpid()}))
        try:
            yield
        finally:
            _write(file, "")            # closing the file gives the lock back


def holder(runs):
    """The run that has the GPU now, '' when it does not say, None when the GPU is free."""
    with open(Path(runs) / "gpu.lock", "a+") as file:
        return None if _take(file, fcntl.LOCK_SH) else _holder_in(file)


def _take(file, how):
    try:
        fcntl.flock(file, how | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _write(file, text):
    file.seek(0)
    file.truncate()
    file.write(text)
    file.flush()


def _holder_in(file):
    file.seek(0)
    try:
        return json.loads(file.read())["run"]
    except (ValueError, KeyError):      # read between taking the lock and writing the name
        return ""
