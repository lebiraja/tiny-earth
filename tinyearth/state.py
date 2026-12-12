"""The complete state of one world, as plain arrays.

N = Config.total_slots (all species, one block of slots each), M = Config.max_objects,
S = Config.size, n = slots of one species, H = its hidden neurons.
"""
import dataclasses
from typing import Any, NamedTuple

import jax


def arrays(cls):
    """A frozen dataclass whose fields are all arrays (or other such classes), usable by JAX."""
    cls = dataclasses.dataclass(frozen=True)(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    jax.tree_util.register_dataclass(cls, data_fields=names, meta_fields=[])
    cls.replace = lambda self, **changes: dataclasses.replace(self, **changes)
    return cls


@arrays
class Land:
    """Everything that belongs to a place. All (S, S), float32, energies in E per cell."""
    soil_water: Any         # 0..1 share of what the soil can hold
    nutrient: Any           # 0..1
    grass: Any
    bush: Any
    fruit: Any
    tree: Any
    litter: Any             # dead plants, dung and scraps, E. Burns, or rots into nutrient and heat
    fire: Any               # 0..1 intensity
    ash: Any                # 0..1, fades into nutrient


@arrays
class Creatures:
    """Bodies. All (N,) unless noted. Dead slots keep old numbers: always mask with `alive`."""
    alive: Any              # bool
    id: Any                 # int32, unique in the world, never reused
    mother: Any             # int32 id, -1 for founders
    father: Any             # int32 id, -1 for founders
    generation: Any         # int32
    female: Any             # bool
    age: Any                # int32 steps
    pos: Any                # int32 (N, 2) row, column
    heading: Any            # int32 0..7
    energy: Any             # float32 E in reserve
    flesh: Any              # float32 E built into the body
    water: Any              # float32 0..1
    warmth: Any             # float32 core temperature, degrees C (37 is right)
    tired: Any              # float32 0..1
    injury: Any             # float32 0..1, 1 kills
    illness: Any            # float32 0..1, 1 kills
    milk: Any               # float32 E available to feed an infant
    pregnant: Any           # int32 steps left, 0 = not pregnant
    father_to_be: Any       # int32 id of the unborn child's father, -1 = none
    father_generation: Any  # int32
    held: Any               # int32 object slot, -1 = empty hands
    move: Any               # int32 last move chosen, see layout.MOVES
    hand: Any               # int32 last hand action chosen
    sound: Any              # int32 last sound chosen
    drives: Any             # float32 (N, N_DRIVES) current need levels, 0 = fine, 1 = dire
    feeling: Any            # float32 (N, N_DRIVES) relief since the last step (old need - new need)


@arrays
class Genome:
    """What is inherited. First axis is the slot within the species."""
    senses: Any             # (n, H, N_SENSES)   weights, senses -> hidden
    recurrent: Any          # (n, H, H)          weights, hidden -> hidden, [to, from]
    actions: Any            # (n, N_OUTPUTS, H)  weights, hidden -> outputs
    bias: Any               # (n, H)
    action_bias: Any        # (n, N_OUTPUTS)
    memory: Any             # (n, H)             raw; a = sigmoid(memory) is how fast a neuron changes
    traits: Any             # (n, N_TRAITS)      raw, see layout.TRAITS
    health: Any             # (n, gene_pairs, 2) bool, True = harmful copy


@arrays
class Mind:
    """What happens in one life. Zero at birth, never inherited."""
    hidden: Any             # (n, H)
    learned_recurrent: Any  # (n, H, H)
    learned_actions: Any    # (n, N_OUTPUTS, H)
    trace_recurrent: Any    # (n, H, H)
    trace_actions: Any      # (n, N_OUTPUTS, H)
    expected: Any           # (n,) value predicted at the last step
    surprise: Any           # (n,) last prediction error, for the viewer
    outputs: Any            # (n, N_OUTPUTS) last action probabilities and expected future, for the viewer


@arrays
class Pool:
    """Brains of one species."""
    genome: Genome
    womb: Genome            # genome of the unborn child, in the mother's slot
    mind: Mind


@arrays
class Objects:
    """Loose things. All (M,) unless noted."""
    alive: Any              # bool
    id: Any                 # int32 unique, -1 in unused slots
    pos: Any                # int32 (M, 2). Follows the holder while held
    holder: Any             # int32 creature SLOT, -1 = on the ground
    maker: Any              # int32 creature ID that made or changed it, -1 = nature
    parent_a: Any           # int32 object ID, -1
    parent_b: Any           # int32 object ID, -1
    depth: Any              # int32 how many changes lie behind it, 0 = natural
    born: Any               # int32 step
    mass: Any               # kg
    length: Any             # metres
    hardness: Any           # 0..1
    brittleness: Any        # 0..1
    sharpness: Any          # 0..1
    flexibility: Any        # 0..1
    burnability: Any        # 0..1
    wetness: Any            # 0..1
    wear: Any               # 0..1, 1 = falls apart
    energy: Any             # E stored in it
    digestible: Any         # 0..1 share of `energy` a meat gut can use. 0 for wood and stone
    origin: Any             # (M, 6) shares of layout.ORIGINS. Drawing and lab only


@arrays
class Books:
    """Running totals for the current block of steps. Reset by the host, which keeps the full sums."""
    sun: Any                # E captured by plants
    heat: Any               # E lost as heat
    added: Any              # E added from outside (populate, top_up)
    water_added: Any        # water added from outside, should stay 0 after the start


@arrays
class World:
    step: Any               # int32
    next_creature: Any      # int32 next free creature id
    next_object: Any        # int32 next free object id
    climate: Any            # vendored dirt LandscapeState plus our shock state, see world/climate.py
    land: Land
    creatures: Creatures
    pools: tuple            # (Pool, Pool, Pool), in species order
    objects: Objects
    books: Books


class Sky(NamedTuple):
    """Weather of this moment, every map at full size (S, S). Made by world.climate.sky()."""
    height: Any             # metres, rock only
    water: Any              # depth of standing water, metres
    light: Any              # 0..1
    air: Any                # air temperature near the ground, degrees C
    rain: Any               # 0..1
    cloud: Any              # 0..1
    snow: Any               # 0..1 frozen cover
    wind: Any               # (2,) row and column, cells per step
    sun_height: Any         # () sine of the sun's elevation, below 0 at night
    sun_direction: Any      # () radians, 0 = north, clockwise


class Actions(NamedTuple):
    """One choice per creature, (N,) int32."""
    move: Any
    hand: Any
    sound: Any


class StepLog(NamedTuple):
    """What happened in one step. Fixed size, so lax.scan can stack it."""
    died: Any               # (N,) int32 layout cause, 0 = still alive or empty
    died_id: Any            # (N,) int32
    died_age: Any           # (N,) int32 steps
    died_pos: Any           # (N, 2) int32
    born: Any               # (N,) bool, newborn now in this slot
    born_id: Any            # (N,) int32
    born_mother: Any        # (N,) int32
    born_father: Any        # (N,) int32
    born_generation: Any    # (N,) int32
    attacked: Any           # (N,) int32 id of the creature that hurt this slot most, -1
    used: Any               # (N,) int32 id of the object held while eating, hitting, rubbing, -1
    used_gain: Any          # (N,) float32 E gained or damage done with it
    made: Any               # (K,) int32 object id, -1. K = Config.max_new_objects
    made_by: Any            # (K,) int32 creature id, -1 = nature
    made_parents: Any       # (K, 2) int32 object ids
    made_props: Any         # (K, 10) float32, in the order of things.objects.PROPS (mass..wear, then energy)
    population: Any         # (3,) int32
    fires: Any              # () int32 burning cells
    weather: Any            # (4,) float32 mean air temperature, rain share, mean water depth, shock code
