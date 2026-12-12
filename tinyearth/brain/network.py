"""The small neural network that every creature has: senses -> hidden neurons -> actions.

Letters used for shapes: n creatures of one species, H hidden neurons, I senses, O outputs.
"""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .. import layout
from ..life import genome as genes
from ..state import Actions

GROUPS = (layout.MOVE_SLICE, layout.HAND_SLICE, layout.SOUND_SLICE)
N_CHOICES = layout.VALUE                      # 21 action outputs, then the expected future


class Choice(NamedTuple):
    """What one step of thinking leaves behind for learning."""
    before: Any             # (n, H) neurons before this step
    after: Any              # (n, H) neurons after it
    push: Any               # (n, H) how each neuron's own activity changes if its input grows
    taken: Any              # (n, 21) 1 for the chosen move, hand action and sound
    chances: Any            # (n, 21) probabilities they were drawn from
    temperature: Any        # (n,)


def think(cfg, genome, mind, x, alive, key):
    """One step for one species. Fills `outputs` but leaves `expected`, which `learn` still needs."""
    speed = jax.nn.sigmoid(genome.memory)
    incoming = jnp.einsum("nhi,ni->nh", genome.senses, x) + genome.bias \
        + jnp.einsum("nhk,nk->nh", genome.recurrent + mind.learned_recurrent, mind.hidden)
    activity = jnp.tanh(incoming)
    hidden = (1 - speed) * mind.hidden + speed * activity
    hidden = jnp.where(alive[:, None], hidden, 0.0)
    out = jnp.einsum("noh,nh->no", genome.actions + mind.learned_actions, hidden) + genome.action_bias

    temperature = genes.trait(genome, "boldness")
    logits = out[:, :N_CHOICES] / temperature[:, None]
    picks, taken, chances = [], [], []
    for group, group_key in zip(GROUPS, jax.random.split(key, len(GROUPS))):
        pick = jax.random.categorical(group_key, logits[:, group], axis=-1)
        picks.append(jnp.where(alive, pick, 0).astype(jnp.int32))
        taken.append(jax.nn.one_hot(pick, group.stop - group.start, dtype=jnp.float32))
        chances.append(jax.nn.softmax(logits[:, group], axis=-1))
    chances = jnp.concatenate(chances, axis=-1)

    outputs = jnp.concatenate([chances, out[:, layout.VALUE:]], axis=-1)
    choice = Choice(mind.hidden, hidden, speed * (1 - activity ** 2) * activity,
                    jnp.concatenate(taken, axis=-1), chances, temperature)
    mind = mind.replace(hidden=hidden, outputs=jnp.where(alive[:, None], outputs, 0.0))
    return mind, Actions(*picks), choice
