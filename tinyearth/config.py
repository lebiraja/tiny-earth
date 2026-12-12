"""Every constant of the world, in one place.

A Config never changes during a run. It is hashable, so JAX can treat it as a compile-time
constant, and its hash is stored with every run.

Units: 1 step = 6 simulated minutes. 1 cell = about 2 metres. Energy is in "E": an adult human
uses about 10 E a day. Temperatures are in degrees Celsius.
"""
import dataclasses
import hashlib
import json
from dataclasses import dataclass

GRAZER, PREDATOR, HUMAN = 0, 1, 2
SPECIES = ("grazer", "predator", "human")


@dataclass(frozen=True)
class Species:
    """What differs between species. The brain and all rules are the same code for everyone."""
    name: str
    slots: int              # most that can be alive at once
    hidden: int             # hidden neurons
    adult_years: float      # age at which the body is full grown and fertile
    old_years: float        # fertility ends here
    age_alpha: float        # Gompertz ageing: hazard per step = alpha * exp(beta * years)
    age_beta: float
    pregnancy_years: float
    burn_per_day: float     # E an adult uses per day at rest, before movement and thinking
    reserve: float          # most energy an adult can store
    flesh: float            # E built into an adult body
    strength: float
    grass_gut: float        # share of plant energy the gut can use: grass
    fruit_gut: float        # berries
    meat_gut: float         # meat
    insulation: float       # degrees of cold tolerated before extra burning


@dataclass(frozen=True)
class Config:
    # space and time
    size: int = 128
    steps_per_day: int = 240
    days_per_year: int = 12

    # living things
    species: tuple = (
        Species("grazer", 256, 32, 1.0, 9.0, 2e-7, 0.80, 0.50, 5.0, 25.0, 40.0, 0.6, 0.60, 0.70, 0.05, 14.0),
        Species("predator", 64, 32, 1.5, 10.0, 2e-7, 0.75, 0.40, 8.0, 60.0, 50.0, 1.6, 0.02, 0.15, 0.80, 16.0),
        Species("human", 128, 64, 15.0, 45.0, 4e-8, 0.11, 0.75, 10.0, 40.0, 60.0, 1.0, 0.05, 0.80, 0.70, 6.0),
    )
    start_count: tuple = (0, 0, 0)       # how many random creatures `life.birth.populate` places
    water_per_day: float = 0.4           # share of a full body's water used per day
    sleep_need_per_day: float = 1.0      # fatigue gained by a day awake (0 = rested, 1 = exhausted)
    neuron_cost: float = 0.004           # E per hidden neuron per day
    move_cost: float = 0.010             # E per cell moved on flat ground, adult
    bite: float = 1.0                    # most E taken in one eating step
    drink: float = 0.25                  # share of a full body's water taken in one drinking step
    gene_pairs: int = 32                 # hidden health genes
    harmful_share: float = 0.06          # share of harmful copies among random founders

    # objects
    max_objects: int = 1024
    max_new_objects: int = 16            # most objects that can appear in one step

    # plants, E per cell
    grass_max: float = 4.0
    bush_max: float = 6.0
    fruit_max: float = 4.0
    tree_max: float = 60.0
    growth_per_day: float = 0.4          # best-case growth, E per cell per day
    food_shift: float = 1.0              # how strongly good patches move with season (0 = fixed)

    # weather
    climate_seed_variation: float = 1.0
    shock_rate_per_year: float = 1.5     # rare storms, droughts, cold snaps
    lightning_per_day: float = 0.02      # strikes per map per day while raining

    # switches used by lab controls. They change the rules for everyone, never one creature.
    learning: bool = True
    copying: bool = True
    shuffle_properties: bool = False     # control for invention: new objects get shuffled properties

    @property
    def steps_per_year(self):
        return self.steps_per_day * self.days_per_year

    @property
    def total_slots(self):
        return sum(s.slots for s in self.species)

    def slots_of(self, species):
        """The slice of creature slots that belongs to a species. Slots never change species."""
        start = sum(s.slots for s in self.species[:species])
        return slice(start, start + self.species[species].slots)

    def to_json(self):
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text):
        raw = json.loads(text)
        raw["species"] = tuple(Species(**s) for s in raw["species"])
        raw["start_count"] = tuple(raw["start_count"])
        return Config(**raw)

    @property
    def digest(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)
