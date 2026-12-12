"""Sorts the things creatures made into kinds, and counts who used them.

Names only describe what a thing is like. What it was for is never claimed, because nobody knows.
"""
from collections import defaultdict

# The columns of StepLog.made_props. A copy of things.slots.PROPS, so this file needs no JAX; a test compares them.
PROPS = ("mass", "length", "hardness", "brittleness", "sharpness", "flexibility", "burnability",
         "wetness", "wear", "energy")


def words(props, joined):
    """The describing words of a thing. Things with the same words are the same kind."""
    found = ["joined"] if joined else []
    if props["length"] >= 1.0:
        found.append("long")
    elif props["length"] < 0.2:
        found.append("small")
    if props["mass"] >= 5.0:
        found.append("heavy")
    if props["sharpness"] >= 0.4:
        found.append("sharp")
    if props["flexibility"] >= 0.5:
        found.append("bendy")
    elif props["hardness"] >= 0.6:
        found.append("hard")
    return tuple(found)


def label(props, joined=False):
    return " ".join((words(props, joined) or ("plain",)) + ("thing",))


def find(events, world):
    """One entry per kind of thing made in this world, most used first."""
    kinds = defaultdict(list)
    for thing in events.objects(world):
        kinds[label(thing["props"], thing["joined"])].append(thing)
    makers = {things[0]["maker"] for things in kinds.values()}
    died = events.died(world, makers)
    found = []
    for name, things in kinds.items():
        first = things[0]
        uses = [use for thing in things for use in thing["uses"]]
        count = sum(use["count"] for use in uses)
        end = died.get(first["maker"])
        found.append({
            "id": first["id"], "firstStep": first["step"], "maker": first["maker"],
            "makerSpecies": first["makerSpecies"], "label": name, "props": first["props"],
            "origin": first["origin"], "depth": first["depth"], "made": len(things),
            "users": len({use["user"] for use in uses}), "uses": count,
            "meanGain": sum(use["gain"] for use in uses) / count if count else 0.0,
            "outlivedMaker": end is not None and any(use["step"] > end for use in uses),
        })
    return sorted(found, key=lambda kind: (-kind["uses"], kind["firstStep"]))


def spread(events, world):
    """Kinds that reached other families and lived on: at least three users who are neither parent, child
    nor sibling of the first user, and uses after the first user's death."""
    kinds = defaultdict(list)
    for thing in events.objects(world):
        kinds[label(thing["props"], thing["joined"])] += thing["uses"]
    found = []
    for name, uses in kinds.items():
        if not uses:
            continue
        pioneer = min(uses, key=lambda use: use["step"])["user"]
        close = events.close_family(world, pioneer)
        end = events.died(world, {pioneer}).get(pioneer)
        strangers = {use["user"] for use in uses} - close - {pioneer}
        if len(strangers) >= 3 and end is not None and any(use["step"] > end for use in uses):
            found.append(name)
    return found
