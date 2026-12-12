"""Natural materials as rows of numbers.

These rows are only starting values. After an object exists, the rules see its numbers and never
what it came from, so a hard brittle bone and a hard brittle stone behave alike.
"""
from typing import NamedTuple

import jax.numpy as jnp

from ..layout import ORIGINS


class Material(NamedTuple):
    look: int               # place in layout.ORIGINS, for drawing only
    length: float           # metres for a 1 kg piece. Longer pieces grow with the cube root of mass
    hardness: float
    brittleness: float
    sharpness: float
    flexibility: float
    burnability: float
    digestible: float       # share of its energy that a meat gut can reach while raw


#                  look length hard  brittle sharp flex  burns digestible
STONE = Material(0, 0.12, 0.90, 0.80, 0.10, 0.00, 0.00, 0.0)
WOOD = Material(1, 0.95, 0.50, 0.20, 0.05, 0.25, 0.80, 0.0)
FIBRE = Material(2, 1.00, 0.05, 0.02, 0.00, 0.95, 0.90, 0.0)
BONE = Material(3, 0.35, 0.70, 0.50, 0.10, 0.05, 0.10, 0.1)
HIDE = Material(4, 0.80, 0.10, 0.02, 0.00, 0.80, 0.30, 0.2)
MEAT = Material(5, 0.25, 0.05, 0.02, 0.00, 0.60, 0.15, 0.7)
ALL = (STONE, WOOD, FIBRE, BONE, HIDE, MEAT)


def make_row(material, mass, energy, **others):
    """Properties of a fresh piece, keyed like state.Objects. Mass in kg and energy in E may be
    single numbers or arrays. `others` adds or replaces fields, such as pos, maker or wetness."""
    mass = jnp.asarray(mass, jnp.float32)

    def fill(value):
        return jnp.broadcast_to(jnp.asarray(value, jnp.float32), mass.shape)

    look = jnp.asarray([float(i == material.look) for i in range(len(ORIGINS))])
    return dict(
        mass=mass, length=material.length * jnp.cbrt(mass), hardness=fill(material.hardness),
        brittleness=fill(material.brittleness), sharpness=fill(material.sharpness),
        flexibility=fill(material.flexibility), burnability=fill(material.burnability),
        wetness=fill(0.0), wear=fill(0.0), energy=fill(energy), digestible=fill(material.digestible),
        origin=jnp.broadcast_to(look, mass.shape + look.shape),
    ) | others
