"""The binary frames of docs/API.md, byte for byte. Little-endian.

Plain NumPy, so it works without JAX or a GPU. Every function takes the arrays of one world.
"""
import numpy as np

VERSION = 1
LAND, FIELDS, CREATURES, OBJECTS, BRAIN, WEIGHTS = range(1, 7)
NOTHING_HELD = 255
NO_OBJECT = 0xFFFFFFFF
PREGNANT, ILL, INJURED, HOLDING, HURT = 1, 2, 4, 8, 16      # creature flags
NOTICEABLE = 0.2                    # injury or illness from here on sets the flag
LONGEST = 4.0                       # metres shown by an object's length byte
INFANT_SHARE = 0.15                 # of the years to adulthood, the same number as in life/body.py

HEAD = np.dtype([("kind", "u1"), ("version", "u1"), ("size", "<u2"), ("step", "<u4"),
                 ("count", "<u4"), ("spare", "<u4")])
CREATURE = np.dtype([
    ("id", "<u4"), ("row", "<u2"), ("col", "<u2"), ("species", "u1"), ("female", "u1"),
    ("heading", "u1"), ("move", "u1"), ("hand", "u1"), ("sound", "u1"), ("stage", "u1"),
    ("flags", "u1"), ("energy", "u1"), ("water", "u1"), ("warmth", "u1"), ("tired", "u1"),
    ("bodySize", "u1"), ("heldLook", "u1"), ("generation", "<u2"), ("heldId", "<u4"), ("ageYears", "<f4")])
OBJECT = np.dtype([
    ("id", "<u4"), ("row", "<u2"), ("col", "<u2"), ("look", "u1"), ("depth", "u1"),
    ("sharpness", "u1"), ("length", "u1"), ("mass", "<f4")])
BRAIN_HEAD = np.dtype([("id", "<u4"), ("inputs", "<u2"), ("hidden", "<u2"), ("outputs", "<u2"), ("pad", "<u2")])


def layers(cfg):
    """The 13 map layers in the order they are sent, with the values that become 0 and 255."""
    return {"water": (0, 2), "grass": (0, cfg.grass_max), "bush": (0, cfg.bush_max),
            "fruit": (0, cfg.fruit_max), "tree": (0, cfg.tree_max), "litter": (0, 10),
            "snow": (0, 1), "fire": (0, 1), "ash": (0, 1), "cloud": (0, 1), "rain": (0, 1),
            "soil": (0, 1), "air": (-30, 50)}


def byte(values, low=0.0, high=1.0):
    share = (np.asarray(values, np.float32) - low) / (high - low)
    return (np.clip(np.nan_to_num(share), 0, 1) * 255 + 0.5).astype(np.uint8)


def head(kind, size, step, count):
    return np.array([(kind, VERSION, size, step, count, 0)], HEAD).tobytes()


def species_of_slots(cfg):
    return np.repeat(np.arange(len(cfg.species)), [s.slots for s in cfg.species])


def stages(cfg, age, species):
    """0 infant, 1 child, 2 adult, 3 old, for ages in steps."""
    years = age / cfg.steps_per_year
    adult = np.array([s.adult_years for s in cfg.species])[species]
    old = np.array([s.old_years for s in cfg.species])[species]
    return (years >= INFANT_SHARE * adult) * 1 + (years >= adult) * 1 + (years >= old) * 1


def land(step, height):
    low, high = float(height.min()), float(height.max())
    scaled = (height - low) / max(high - low, 1e-6) * 65535
    return (head(LAND, height.shape[0], step, 0) + np.array([low, high], "<f4").tobytes()
            + (np.clip(scaled, 0, 65535) + 0.5).astype("<u2").tobytes())


def fields(cfg, step, maps, sun_height, sun_direction, wind):
    """`maps` holds one (S, S) array for every name in `layers`."""
    scales = layers(cfg)
    return (head(FIELDS, cfg.size, step, len(scales))
            + np.array([sun_height, sun_direction, wind[0], wind[1]], "<f4").tobytes()
            + b"".join(byte(maps[name], *scale).tobytes() for name, scale in scales.items()))


def creatures(cfg, step, c, objects, hurt):
    """`c` and `objects` have the fields of state.Creatures and state.Objects."""
    slots = np.flatnonzero(c.alive)
    species = species_of_slots(cfg)[slots]
    flesh = np.array([s.flesh for s in cfg.species])[species]
    reserve = np.array([s.reserve for s in cfg.species])[species]
    size = np.maximum(c.flesh[slots] / flesh, 0.01)         # the same floor as life/body.py
    held = c.held[slots]
    holding = held >= 0
    out = np.zeros(len(slots), CREATURE)
    out["id"], out["row"], out["col"] = c.id[slots], c.pos[slots, 0], c.pos[slots, 1]
    out["species"], out["female"] = species, c.female[slots]
    out["heading"], out["move"] = c.heading[slots], c.move[slots]
    out["hand"], out["sound"] = c.hand[slots], c.sound[slots]
    out["stage"] = stages(cfg, c.age[slots], species)
    out["flags"] = (PREGNANT * (c.pregnant[slots] > 0) + ILL * (c.illness[slots] > NOTICEABLE)
                    + INJURED * (c.injury[slots] > NOTICEABLE) + HOLDING * holding + HURT * hurt[slots])
    out["energy"], out["water"] = byte(c.energy[slots] / (reserve * size)), byte(c.water[slots])
    out["warmth"], out["tired"] = byte(c.warmth[slots], 30, 44), byte(c.tired[slots])
    out["bodySize"] = byte(size)
    out["heldLook"] = np.where(holding, objects.origin[held].argmax(1), NOTHING_HELD)
    out["generation"] = np.minimum(c.generation[slots], 65535)
    out["heldId"] = np.where(holding, objects.id[held], NO_OBJECT)
    out["ageYears"] = c.age[slots] / cfg.steps_per_year
    return head(CREATURES, cfg.size, step, len(out)) + out.tobytes()


def ground_objects(cfg, step, objects):
    slots = np.flatnonzero(objects.alive & (objects.holder < 0))
    out = np.zeros(len(slots), OBJECT)
    out["id"], out["row"], out["col"] = objects.id[slots], objects.pos[slots, 0], objects.pos[slots, 1]
    out["look"] = objects.origin[slots].argmax(1)
    out["depth"] = np.minimum(objects.depth[slots], 255)
    out["sharpness"] = byte(objects.sharpness[slots])
    out["length"] = byte(objects.length[slots], 0, LONGEST)
    out["mass"] = objects.mass[slots]
    return head(OBJECTS, cfg.size, step, len(out)) + out.tobytes()


def _brain_head(creature, inputs, hidden, outputs):
    return np.array([(creature, inputs, hidden, outputs, 0)], BRAIN_HEAD).tobytes()


def _floats(*arrays):
    return b"".join(np.asarray(a, "<f4").tobytes() for a in arrays)


def brain(cfg, step, creature, inputs, hidden, outputs):
    return (head(BRAIN, cfg.size, step, 1) + _brain_head(creature, len(inputs), len(hidden), len(outputs))
            + _floats(inputs, hidden, outputs))


def weights(cfg, step, creature, senses, recurrent, actions, learned_recurrent, learned_actions):
    """Matrices as [to, from]: senses [H][I], recurrent [H][H], actions [O][H]."""
    return (head(WEIGHTS, cfg.size, step, 1)
            + _brain_head(creature, senses.shape[1], senses.shape[0], actions.shape[0])
            + _floats(senses, recurrent, actions, learned_recurrent, learned_actions))


SEASONS = ("spring", "summer", "autumn", "winter")
SHOCK_WEATHER = {1: "storm", 2: "drought", 3: "cold snap"}      # world.climate shock codes
RAINING = 0.1               # share of the map under rain from which it counts as rain or snow
CLOUDY = 0.5


def conditions(cfg, step, maps, shock):
    """Calendar and weather words for the status message. Day of the year counts from 1, years
    from 0. Step 0 is midnight on the first day of spring."""
    days = step // cfg.steps_per_day
    in_year = days % cfg.days_per_year
    season_days = cfg.days_per_year // len(SEASONS)
    air = float(np.mean(maps["air"]))
    if shock in SHOCK_WEATHER:
        weather = SHOCK_WEATHER[shock]
    elif np.mean(maps["rain"] > 0.5) > RAINING:
        weather = "snow" if air < 0 else "rain"
    else:
        weather = "cloud" if np.mean(maps["cloud"]) > CLOUDY else "clear"
    return {"season": SEASONS[in_year // season_days], "day": in_year + 1, "year": days // cfg.days_per_year,
            "clock": round((step % cfg.steps_per_day) / cfg.steps_per_day * 24, 2),
            "air": round(air, 1), "weather": weather}
