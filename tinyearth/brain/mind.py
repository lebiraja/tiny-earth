"""Runs the brains of all three species, and starts each life with an empty mind."""
import jax
import jax.numpy as jnp

from .. import layout
from ..state import Actions, Mind
from . import learning, network

WATCH_DISTANCE = 6          # cells


def tick(cfg, world, x, key):
    """Think, then learn from how the last action turned out, remember the new one, and copy.

    x is (N, N_SENSES) for all species. Returns the world with new minds, and the chosen Actions.
    """
    creatures = world.creatures
    pools, chosen = [], []
    for species, pool in enumerate(world.pools):
        think_key, watch_key = jax.random.split(jax.random.fold_in(key, species))
        slots = cfg.slots_of(species)
        alive, genome = creatures.alive[slots], pool.genome
        mind, actions, choice = network.think(cfg, genome, pool.mind, x[slots], alive, think_key)
        mind = learning.learn(cfg, genome, mind, creatures.feeling[slots], alive)
        mind = learning.remember(cfg, genome, mind, choice, alive)
        if cfg.copying and cfg.learning:
            seen, weight = watch(creatures, slots, watch_key)
            mind = learning.copy(cfg, genome, mind, seen, weight, alive)
        pools.append(pool.replace(mind=mind))
        chosen.append(actions)
    actions = Actions(*(jnp.concatenate(parts) for parts in zip(*chosen)))
    return world.replace(pools=tuple(pools)), actions


def watch(creatures, slots, key):
    """What the nearest awake creature of the same species did in the last step.

    Returns (n, N_OUTPUTS) with a 1 per choice, and (n,) 1.0 where somebody was seen.
    """
    alive, pos = creatures.alive[slots], creatures.pos[slots]
    move, hand, sound = creatures.move[slots], creatures.hand[slots], creatures.sound[slots]
    n = alive.shape[0]
    awake = alive & (move != layout.SLEEP)
    distance = jnp.sum((pos[:, None] - pos[None, :]) ** 2, axis=-1).astype(jnp.float32)
    visible = awake[None, :] & ~jnp.eye(n, dtype=bool) & (distance <= WATCH_DISTANCE ** 2)
    # Squared distances are whole numbers, so noise below 1 only decides between equals.
    distance = jnp.where(visible, distance + 0.5 * jax.random.uniform(key, (n, n)), jnp.inf)
    nearest = jnp.argmin(distance, axis=1)
    seen = jnp.concatenate([
        jax.nn.one_hot(move, len(layout.MOVES)), jax.nn.one_hot(hand, len(layout.HANDS)),
        jax.nn.one_hot(sound, len(layout.SOUNDS)), jnp.zeros((n, 1))], axis=-1)[nearest]
    return seen, (jnp.any(visible, axis=1) & awake).astype(jnp.float32)


def blank(cfg, species):
    """Empty minds for every slot of a species."""
    n, hidden, out = cfg.species[species].slots, cfg.species[species].hidden, layout.N_OUTPUTS
    return Mind(
        hidden=jnp.zeros((n, hidden)),
        learned_recurrent=jnp.zeros((n, hidden, hidden)), learned_actions=jnp.zeros((n, out, hidden)),
        trace_recurrent=jnp.zeros((n, hidden, hidden)), trace_actions=jnp.zeros((n, out, hidden)),
        expected=jnp.zeros(n), surprise=jnp.zeros(n), outputs=jnp.zeros((n, out)))


def clear(cfg, pool, newborn_mask):
    """Nothing learned is inherited: a newborn starts with an empty mind."""
    def wipe(values):
        mask = newborn_mask.reshape(newborn_mask.shape + (1,) * (values.ndim - 1))
        return jnp.where(mask, 0.0, values)
    return pool.replace(mind=jax.tree.map(wipe, pool.mind))
