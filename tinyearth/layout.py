"""Names for every input, output and inherited trait. The single source of truth.

The engine, the lab and the browser all read their labels from here (the browser through
GET /api/layout).
"""
# Eight headings, as (row, column) steps. 0 is north (up the screen), then clockwise.
HEADINGS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))

# ---- actions ----
MOVES = ("stay", "forward", "left", "right", "back", "sleep")
HANDS = ("nothing", "pick up", "drop", "eat", "drink", "hit", "join", "give", "mate", "rub")
SOUNDS = ("silent", "tone 1", "tone 2", "tone 3", "tone 4")
STAY, FORWARD, LEFT, RIGHT, BACK, SLEEP = range(6)
NOTHING, PICK_UP, DROP, EAT, DRINK, HIT, JOIN, GIVE, MATE, RUB = range(10)
OUTPUTS = tuple(f"move: {m}" for m in MOVES) + tuple(f"hand: {h}" for h in HANDS) \
    + tuple(f"sound: {s}" for s in SOUNDS) + ("expected future",)
MOVE_SLICE = slice(0, 6)
HAND_SLICE = slice(6, 16)
SOUND_SLICE = slice(16, 21)
VALUE = 21
N_OUTPUTS = len(OUTPUTS)                      # 22

# ---- senses, in order ----
SIGHT_DIRECTIONS = ("ahead", "ahead right", "right", "behind right", "behind", "behind left",
                    "left", "ahead left")
SIGHT_RINGS = ("near", "far")                 # 1-2 cells, 3-8 cells
SIGHT_CHANNELS = ("grass", "berries", "trees", "water", "slope", "fire", "object",
                  "grazer", "predator", "human")
BODY_SENSES = (
    "grass here", "berries here", "tree here", "water here", "fire here", "light", "warmth of air", "rain",
    "energy", "body water", "body warmth", "tiredness", "injury", "illness", "age", "is female",
    "pregnant", "milk", "hands full", "asleep", "last feeling", "constant",
)
OBJECT_SENSES = ("weight", "length", "hardness", "sharpness", "flexibility", "food", "wetness", "burnability")
NEIGHBOUR_SENSES = ("ahead or behind", "left or right", "closeness", "size", "relatedness", "same species",
                    "moving", "using hands", "holding something", "sharpness held")
SOUND_SENSES = ("tone 1", "tone 2", "tone 3", "tone 4")
SMELL_SENSES = ("grazer", "predator", "human", "meat", "smoke", "berries", "smell ahead", "smell right")

# (group, start, length). Groups are what the brain view draws as blocks.
SENSES = []
GROUPS = []


def _add(group, names):
    GROUPS.append((group, len(SENSES), len(names)))
    SENSES.extend(names)


_add("sight", [f"{c} {d}, {r}" for d in SIGHT_DIRECTIONS for r in SIGHT_RINGS for c in SIGHT_CHANNELS])
_add("body", BODY_SENSES)
_add("held object", [f"held: {o}" for o in OBJECT_SENSES])
_add("object underfoot", [f"underfoot: {o}" for o in OBJECT_SENSES])
_add("nearest creature", [f"nearest: {n}" for n in NEIGHBOUR_SENSES])
_add("second creature", [f"second: {n}" for n in NEIGHBOUR_SENSES])
_add("hearing", [f"hears {s}" for s in SOUND_SENSES])
_add("smell", [f"smells {s}" for s in SMELL_SENSES])
SENSES = tuple(SENSES)
GROUPS = tuple(GROUPS)
N_SENSES = len(SENSES)                        # 230

# ---- drives: what can feel good or bad. Each is "how much better did this get since last step" ----
DRIVES = ("hunger", "thirst", "temperature", "pain", "tiredness", "loneliness", "offspring near")
N_DRIVES = len(DRIVES)

# ---- inherited numbers besides the weights. All are stored raw and squashed where used ----
TRAITS = (
    "learn rate, actions", "learn rate, neurons", "trace length", "patience", "forgetting",
    "copying", "boldness", "mutation size",
    "body size", "insulation", "sight",
) + tuple(f"feels: {d}" for d in DRIVES)
TRAIT = {name: i for i, name in enumerate(TRAITS)}
N_TRAITS = len(TRAITS)                        # 18

# ---- what things are made of. Only for drawing and for the lab. Physics never reads this ----
ORIGINS = ("stone", "wood", "fibre", "bone", "hide", "meat")

# ---- causes of death ----
CAUSES = ("alive", "starved", "thirst", "cold", "heat", "injury", "illness", "age", "removed")
ALIVE, STARVED, THIRST, COLD, HEAT, INJURY, ILLNESS, AGE, REMOVED = range(9)
