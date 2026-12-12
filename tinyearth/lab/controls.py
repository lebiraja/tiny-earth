"""The controls the gates compare against. Each changes one thing and keeps everything else equal:
the same land, weather and seeds. Switches change the rules for every creature, never for one."""
import jax
import numpy as np

from ..life import genome as genes
from ..run.founders import Group, random_couple


def random_brains(cfg, group, key):
    """The same creatures with brains that never evolved."""
    count = len(group.females)
    return group._replace(genomes=jax.device_get(genes.random(cfg, group.species, key, count)))


def learning_off(cfg):
    return cfg.replace(learning=False)


def copying_off(cfg):
    return cfg.replace(copying=False)


def shuffled_properties(cfg):
    """New objects get properties drawn at random, so making something has no predictable result."""
    return cfg.replace(shuffle_properties=True)


def blank_couple(cfg, key):
    return random_couple(cfg, key)


def sample(group, count, seed):
    """`count` creatures drawn from a group, half of them female where the group allows."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(group.females), size=count, replace=len(group.females) < count)
    females = np.arange(count) % 2 == 1
    return Group(group.species, jax.tree.map(lambda values: values[rows], group.genomes), females, group.by_water)
