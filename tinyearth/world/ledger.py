"""The books: energy only comes in as sun or from helpers and leaves as heat; water stays the same."""
import jax
import numpy as np

from . import climate


def _energy_stores(world):
    land, c, things = world.land, world.creatures, world.objects
    return (land.grass, land.bush, land.fruit, land.tree, land.litter,
            c.alive * (c.energy + c.flesh + c.milk), things.alive * things.energy)


def _water_stores(world):
    # Wetness of things is not a store: it is a thin film, and `things` never takes it from the map.
    c = world.creatures
    return climate.water_stores(world.climate, world.land) \
        + (c.alive * c.water * climate.WATER_PER_BODY,)


def energy(cfg, world):
    """All stored energy, E."""
    return sum(store.sum() for store in _energy_stores(world))


def water(cfg, world):
    """All water, in metres x cells."""
    return sum(store.sum() for store in _water_stores(world))


def _per_world(stores, worlds_shape):
    """Sum of all stores in float64, one number per world."""
    return sum(np.asarray(store, np.float64).reshape(worlds_shape + (-1,)).sum(-1) for store in stores)


class HostBooks:
    """Running totals on the host in float64, because float32 sums lose too much over a long run.

    Works for one world and for many: with a leading worlds axis every total is an array over worlds.
    Call `close` after every block of steps. Between blocks the books in the world start at zero again.
    """
    TOTALS = ("energy_start", "energy_now", "water_start", "water_now", "sun", "heat", "added", "water_added")

    def __init__(self, **totals):
        for name in self.TOTALS:
            value = totals.get(name)
            setattr(self, name, None if value is None else np.asarray(value, np.float64))

    @staticmethod
    def _stored(world):
        world = jax.tree.map(np.asarray, world.replace(pools=()))
        shape = world.step.shape
        return _per_world(_energy_stores(world), shape), _per_world(_water_stores(world), shape)

    def close(self, world_before, world_after):
        """Add one block. `world_before` only matters the first time, as the opening balance."""
        if self.energy_start is None:
            self.energy_start, self.water_start = self._stored(world_before)
            for name in ("sun", "heat", "added", "water_added"):
                setattr(self, name, np.zeros_like(self.energy_start))
        self.energy_now, self.water_now = self._stored(world_after)
        for name in ("sun", "heat", "added", "water_added"):
            setattr(self, name, getattr(self, name) + np.asarray(getattr(world_after.books, name), np.float64))

    @property
    def energy_drift(self):
        """Share of energy that the books cannot explain, per world."""
        expected = self.energy_start + self.sun + self.added - self.heat
        return np.abs(self.energy_now - expected) / np.maximum(np.maximum(self.sun, self.energy_now), 1e-9)

    @property
    def water_drift(self):
        expected = self.water_start + self.water_added
        return np.abs(self.water_now - expected) / np.maximum(self.water_now, 1e-9)

    @property
    def drift(self):
        """The worst of both over all worlds, one float. 0 before the first block."""
        if self.energy_start is None:
            return 0.0
        return float(max(np.max(self.energy_drift), np.max(self.water_drift)))

    def to_json(self):
        """Plain lists for books.json."""
        return {name: None if getattr(self, name) is None else getattr(self, name).tolist()
                for name in self.TOTALS}

    @classmethod
    def from_json(cls, saved):
        return cls(**saved)
