"""What is inherited, and how two parents make a third genome.

A child takes each hidden neuron whole from one parent: everything going in and everything going
out. Mixing single weights would break neurons that work.
"""
import math

import jax
import jax.numpy as jnp

from ..layout import N_DRIVES, N_OUTPUTS, N_SENSES, N_TRAITS, TRAIT, TRAITS
from ..state import Genome

SENSE_DENSITY = 0.2          # share of connections that exist in a random brain
RECURRENT_DENSITY = 0.2
ACTION_DENSITY = 0.5
WEIGHT_CHANCE = 0.08         # share of weights that mutate in a child
TRAIT_CHANCE = 0.25
TRAIT_STEP = 3.0             # traits span about -2..2 raw, so they move further than weights
HEALTH_CHANCE = 0.001        # a healthy copy turns harmful


def _between(low, high):
    return lambda raw: low + (high - low) * jax.nn.sigmoid(raw)


def _log_between(low, high):
    return lambda raw: jnp.exp(math.log(low) + math.log(high / low) * jax.nn.sigmoid(raw))


def _speed(raw):
    """0 or more. Almost 0 below -0.5, then rising 0.1 per unit."""
    return 0.1 * jax.nn.softplus(10.0 * raw) / 10.0


# trait: (squashing, mean raw value of a random founder, spread of it)
TRAIT_TABLE = {
    "learn rate, actions": (_speed, -0.6, 0.1),              # about 0.00002 at the start
    "learn rate, neurons": (_speed, -0.6, 0.1),
    "trace length": (_between(0.0, 0.98), 1.0, 0.5),         # share of a trace kept each step
    "patience": (_between(0.8, 0.995), 0.0, 0.5),            # discount of the future
    "forgetting": (_log_between(1e-6, 1e-2), 0.0, 0.5),      # share of learned weights lost each step
    "copying": (lambda raw: 0.1 * jnp.maximum(raw, 0.0), 0.0, 0.0),   # exactly 0 until it evolves
    "boldness": (_log_between(0.2, 5.0), 0.0, 0.3),          # softmax temperature
    "mutation size": (_log_between(0.005, 0.2), 0.0, 0.5),   # about 0.03 at the start
    "body size": (_between(0.7, 1.3), 0.0, 0.5),             # times the species' flesh
    "insulation": (_between(0.5, 1.5), 0.0, 0.5),            # times the species' insulation
    "sight": (_between(0.5, 1.5), 0.0, 0.5),                 # times normal eyesight, and its cost
} | {name: (lambda raw: 2.0 * jnp.tanh(raw), 0.5, 0.3)       # -2..2, relief starts as pleasant
     for name in TRAITS[-N_DRIVES:]}


def trait(genome, name):
    """The usable value of a trait, for every row of `genome`."""
    return TRAIT_TABLE[name][0](genome.traits[..., TRAIT[name]])


def _sparse(key, shape, fan_in, density):
    strength, exists = jax.random.split(key)
    weights = jax.random.normal(strength, shape) / math.sqrt(max(1.0, fan_in * density))
    return jnp.where(jax.random.bernoulli(exists, density, shape), weights, 0.0)


def random(cfg, species, key, n):
    """`n` genomes that descend from nobody."""
    hidden = cfg.species[species].hidden
    k = jax.random.split(key, 8)
    means = jnp.array([TRAIT_TABLE[t][1] for t in TRAITS], jnp.float32)
    spreads = jnp.array([TRAIT_TABLE[t][2] for t in TRAITS], jnp.float32)
    return Genome(
        senses=_sparse(k[0], (n, hidden, N_SENSES), N_SENSES, SENSE_DENSITY),
        recurrent=_sparse(k[1], (n, hidden, hidden), hidden, RECURRENT_DENSITY),
        actions=_sparse(k[2], (n, N_OUTPUTS, hidden), hidden, ACTION_DENSITY),
        bias=0.2 * jax.random.normal(k[3], (n, hidden)),
        action_bias=0.5 * jax.random.normal(k[4], (n, N_OUTPUTS)),
        memory=jax.random.normal(k[5], (n, hidden)),
        traits=means + spreads * jax.random.normal(k[6], (n, N_TRAITS)),
        health=jax.random.bernoulli(k[7], cfg.harmful_share, (n, cfg.gene_pairs, 2)),
    )


def blank(cfg, species):
    """Zeros for every slot of a species."""
    n, hidden = cfg.species[species].slots, cfg.species[species].hidden
    return Genome(
        senses=jnp.zeros((n, hidden, N_SENSES)),
        recurrent=jnp.zeros((n, hidden, hidden)),
        actions=jnp.zeros((n, N_OUTPUTS, hidden)),
        bias=jnp.zeros((n, hidden)),
        action_bias=jnp.zeros((n, N_OUTPUTS)),
        memory=jnp.zeros((n, hidden)),
        traits=jnp.zeros((n, N_TRAITS)),
        health=jnp.zeros((n, cfg.gene_pairs, 2), bool),
    )


def _mix(mother, father, key):
    n, hidden = mother.bias.shape
    neurons, outputs, traits, copies = jax.random.split(key, 4)
    from_mother = jax.random.bernoulli(neurons, 0.5, (n, hidden))
    output_from_mother = jax.random.bernoulli(outputs, 0.5, mother.action_bias.shape)
    trait_from_mother = jax.random.bernoulli(traits, 0.5, mother.traits.shape)
    # One of the two copies from each parent, at random.
    first = jax.random.bernoulli(copies, 0.5, mother.health.shape)
    from_each = [jnp.where(first[..., i], parent.health[..., 0], parent.health[..., 1])
                 for i, parent in enumerate((mother, father))]
    row = from_mother[:, :, None]
    return Genome(
        senses=jnp.where(row, mother.senses, father.senses),
        recurrent=jnp.where(row, mother.recurrent, father.recurrent),
        actions=jnp.where(from_mother[:, None, :], mother.actions, father.actions),
        bias=jnp.where(from_mother, mother.bias, father.bias),
        action_bias=jnp.where(output_from_mother, mother.action_bias, father.action_bias),
        memory=jnp.where(from_mother, mother.memory, father.memory),
        traits=jnp.where(trait_from_mother, mother.traits, father.traits),
        health=jnp.stack(from_each, axis=-1),
    )


def _mutate(genome, key):
    size = trait(genome, "mutation size")

    def jitter(values, key, chance, scale):
        amount, hit = jax.random.split(key)
        scale = scale.reshape(scale.shape + (1,) * (values.ndim - 1))
        change = scale * jax.random.normal(amount, values.shape)
        return values + jnp.where(jax.random.bernoulli(hit, chance, values.shape), change, 0.0)

    k = jax.random.split(key, 8)
    return Genome(
        senses=jitter(genome.senses, k[0], WEIGHT_CHANCE, size),
        recurrent=jitter(genome.recurrent, k[1], WEIGHT_CHANCE, size),
        actions=jitter(genome.actions, k[2], WEIGHT_CHANCE, size),
        bias=jitter(genome.bias, k[3], WEIGHT_CHANCE, size),
        action_bias=jitter(genome.action_bias, k[4], WEIGHT_CHANCE, size),
        memory=jitter(genome.memory, k[5], WEIGHT_CHANCE, TRAIT_STEP * size),
        traits=jitter(genome.traits, k[6], TRAIT_CHANCE, TRAIT_STEP * size),
        health=genome.health | jax.random.bernoulli(k[7], HEALTH_CHANCE, genome.health.shape),
    )


def child(cfg, mother, father, key):
    """One child per row of `mother` and `father`."""
    mixing, mutating = jax.random.split(key)
    return _mutate(_mix(mother, father, mixing), mutating)


def harm(cfg, genome):
    """Share of gene pairs where both copies are harmful. One bad copy alone does nothing."""
    return jnp.mean(genome.health.all(-1), axis=-1, dtype=jnp.float32)


def relatedness(cfg, genome_a, genome_b):
    """Share of neurons that are copies of the same ancestor's neuron: mostly equal weights, bit for bit.

    About 0.5 for parent and child. Falls with every generation of mutation.
    """
    exists = (genome_a.senses != 0.0) | (genome_b.senses != 0.0)
    same = exists & (genome_a.senses == genome_b.senses)
    share = same.sum(-1) / jnp.maximum(exists.sum(-1), 1)
    return jnp.mean(share > 0.5, axis=-1, dtype=jnp.float32)
