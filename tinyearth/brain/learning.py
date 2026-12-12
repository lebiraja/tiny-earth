"""Learning within one life, at every step, without backpropagation.

Each connection keeps a fading trace of its recent part in what the creature did. When things turn
out better or worse than expected, every connection changes by surprise x trace. See docs/brain.md.
"""
import jax.numpy as jnp

from .. import layout
from ..life import genome as genes

LEARNED_LIMIT = 3.0         # largest learned change of one connection
SURPRISE_LIMIT = 2.0        # one shock cannot rewrite a brain


def feels(genome, feeling):
    """One number for how good the last step was: relief of each need x inherited weight."""
    weights = jnp.stack([genes.trait(genome, f"feels: {d}") for d in layout.DRIVES], axis=-1)
    return jnp.sum(weights * feeling, axis=-1)


def learn(cfg, genome, mind, feeling, alive):
    """Learn from the last action. Runs after `think`, which has put the new expectation in `outputs`,
    and before `remember`, so the traces still describe the action that caused `feeling`."""
    expected_now = mind.outputs[:, layout.VALUE]
    started = jnp.any(mind.trace_actions != 0, axis=(1, 2)) & alive     # False in the first step of life
    surprise = feels(genome, feeling) + genes.trait(genome, "patience") * expected_now - mind.expected
    surprise = jnp.where(started, surprise, 0.0)
    mind = mind.replace(expected=jnp.where(alive, expected_now, 0.0), surprise=surprise)
    if not cfg.learning:
        return mind.replace(learned_actions=jnp.zeros_like(mind.learned_actions),
                            learned_recurrent=jnp.zeros_like(mind.learned_recurrent))

    step = jnp.clip(surprise, -SURPRISE_LIMIT, SURPRISE_LIMIT)
    keep = 1 - genes.trait(genome, "forgetting")

    def change(learned, trace, rate):
        new = keep[:, None, None] * learned + (rate * step)[:, None, None] * trace
        return _bounded(new, alive)

    return mind.replace(
        learned_actions=change(mind.learned_actions, mind.trace_actions,
                               genes.trait(genome, "learn rate, actions")),
        learned_recurrent=change(mind.learned_recurrent, mind.trace_recurrent,
                                 genes.trait(genome, "learn rate, neurons")))


def remember(cfg, genome, mind, choice, alive):
    """Fade the traces and add what each connection did in the choice just made."""
    keep = (genes.trait(genome, "patience") * genes.trait(genome, "trace length"))[:, None, None]
    toward = (choice.taken - choice.chances) / choice.temperature[:, None]
    toward = jnp.concatenate([toward, jnp.ones_like(toward[:, :1])], axis=-1)      # last row: the value
    actions = keep * mind.trace_actions + toward[:, :, None] * choice.after[:, None, :]
    recurrent = keep * mind.trace_recurrent + choice.push[:, :, None] * choice.before[:, None, :]
    return mind.replace(trace_actions=jnp.where(alive[:, None, None], actions, 0.0),
                        trace_recurrent=jnp.where(alive[:, None, None], recurrent, 0.0))


def copy(cfg, genome, mind, seen_actions, seen_weight, alive):
    """Make what a neighbour was seen doing a little more likely in the state the watcher is in now.

    seen_actions (n, N_OUTPUTS) has a 1 for each seen choice, seen_weight (n,) is 0 when nobody was seen.
    """
    if not (cfg.copying and cfg.learning):
        return mind
    toward = (seen_actions - mind.outputs).at[:, layout.VALUE].set(0.0)
    strength = genes.trait(genome, "copying") * seen_weight
    learned = mind.learned_actions + (strength[:, None] * toward)[:, :, None] * mind.hidden[:, None, :]
    return mind.replace(learned_actions=_bounded(learned, alive))


def _bounded(learned, alive):
    return jnp.where(alive[:, None, None], jnp.clip(learned, -LEARNED_LIMIT, LEARNED_LIMIT), 0.0)
