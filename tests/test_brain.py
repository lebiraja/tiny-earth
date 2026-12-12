"""The network and learning within one life."""
import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from tinyearth import layout
from tinyearth.brain import learning, mind, network
from tinyearth.config import HUMAN, Config
from tinyearth.life import genome as genes
from tinyearth.state import Pool

N, H = 32, 8
EAT, HIT = layout.HAND_SLICE.start + layout.EAT, layout.HAND_SLICE.start + layout.HIT
EVERYONE = jnp.ones(N, bool)


def small_config(**changes):
    cfg = Config()
    return cfg.replace(species=tuple(dataclasses.replace(s, slots=N, hidden=H) for s in cfg.species), **changes)


@pytest.fixture
def traits(monkeypatch):
    """Trait values set by hand, so these tests do not depend on how raw values are squashed."""
    values = {name: 0.0 for name in layout.TRAITS} | {"boldness": 1.0, "feels: hunger": 1.0}
    monkeypatch.setattr(genes, "trait", lambda genome, name: jnp.full(genome.bias.shape[0], values[name]))
    return values


def two_choices(cfg):
    """Random senses, no action weights, and biases that leave only eating and hitting."""
    genome = genes.blank(cfg, HUMAN)
    closed = jnp.zeros(layout.N_OUTPUTS).at[layout.HAND_SLICE].set(-20.0).at[jnp.array([EAT, HIT])].set(0.0)
    return genome.replace(senses=jax.random.normal(jax.random.key(1), genome.senses.shape),
                          action_bias=jnp.broadcast_to(closed, genome.action_bias.shape))


def live(cfg, genome, state, reward_of, steps, seed=0):
    """Think, act and learn in an unchanging place. reward_of(hand) -> (n,) is felt one step later."""
    x = jnp.zeros((N, layout.N_SENSES)).at[:, -1].set(1.0)

    def one(carry, key):
        state, reward = carry
        state, actions, choice = network.think(cfg, genome, state, x, EVERYONE, key)
        feeling = jnp.zeros((N, layout.N_DRIVES)).at[:, layout.DRIVES.index("hunger")].set(reward)
        state = learning.learn(cfg, genome, state, feeling, EVERYONE)
        state = learning.remember(cfg, genome, state, choice, EVERYONE)
        return (state, reward_of(actions.hand)), None

    keys = jax.random.split(jax.random.key(seed), steps)
    return jax.lax.scan(one, (state, jnp.zeros(N)), keys)[0][0]


def likes_eating(hand):
    return (hand == layout.EAT).astype(jnp.float32)


def test_learns_the_rewarded_choice(traits):
    cfg = small_config()
    traits["learn rate, actions"] = 0.05
    after = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), likes_eating, 600)
    assert after.outputs[:, EAT].mean() > 0.85
    other = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), lambda hand: 1 - likes_eating(hand), 600)
    assert other.outputs[:, EAT].mean() < 0.15


def test_expectation_moves_toward_what_happens(traits):
    cfg = small_config()
    traits["learn rate, actions"] = 0.02
    good = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), lambda hand: jnp.ones(N), 800)
    bad = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), lambda hand: -jnp.ones(N), 800)
    assert jnp.allclose(good.outputs[:, layout.VALUE], 1.0, atol=0.2)
    assert jnp.allclose(bad.outputs[:, layout.VALUE], -1.0, atol=0.2)


@pytest.mark.parametrize("switched_on", [True, False])
def test_nothing_is_learned_without_learning(traits, switched_on):
    """Once with a learning rate of zero, once with a high rate but learning switched off."""
    cfg = small_config(learning=switched_on)
    traits["learn rate, actions"] = traits["learn rate, neurons"] = 0.0 if switched_on else 0.05
    after = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), likes_eating, 50)
    assert not after.learned_actions.any()
    assert not after.learned_recurrent.any()


def test_neurons_learn_too_and_stay_bounded(traits):
    cfg = small_config()
    traits["learn rate, neurons"] = 1.0
    traits["patience"], traits["trace length"] = 0.9, 0.9
    after = live(cfg, two_choices(cfg), mind.blank(cfg, HUMAN), lambda hand: jnp.ones(N), 200)
    assert after.learned_recurrent.any()
    assert jnp.abs(after.learned_recurrent).max() <= learning.LEARNED_LIMIT


def test_first_step_of_life_learns_nothing(traits):
    cfg = small_config()
    traits["learn rate, actions"] = traits["learn rate, neurons"] = 0.1
    stale = mind.blank(cfg, HUMAN).replace(expected=jnp.full(N, 5.0))
    after = live(cfg, two_choices(cfg), stale, likes_eating, 1)
    assert not after.learned_actions.any()
    assert not after.surprise.any()
    assert jnp.array_equal(after.expected, after.outputs[:, layout.VALUE])


def test_learned_weights_fade(traits):
    cfg = small_config()
    traits["forgetting"] = 0.1
    state = mind.blank(cfg, HUMAN)
    state = state.replace(learned_actions=jnp.ones_like(state.learned_actions))
    after = learning.learn(cfg, two_choices(cfg), state, jnp.zeros((N, layout.N_DRIVES)), EVERYONE)
    assert jnp.allclose(after.learned_actions, 0.9)


def test_traces_fade(traits):
    cfg = small_config()
    traits["patience"], traits["trace length"] = 0.9, 0.5
    state = mind.blank(cfg, HUMAN)
    state = state.replace(trace_actions=jnp.ones_like(state.trace_actions),
                          trace_recurrent=jnp.ones_like(state.trace_recurrent))
    still = jnp.zeros((N, H))
    nothing = network.Choice(still, still, still, jnp.zeros((N, 21)), jnp.zeros((N, 21)), jnp.ones(N))
    after = learning.remember(cfg, two_choices(cfg), state, nothing, EVERYONE)
    assert jnp.allclose(after.trace_actions, 0.45)
    assert jnp.allclose(after.trace_recurrent, 0.45)


def test_dead_slots_stay_empty(traits):
    cfg = small_config()
    traits["learn rate, actions"] = 0.05
    alive = jnp.arange(N) % 2 == 0
    genome, x = two_choices(cfg), jnp.ones((N, layout.N_SENSES))
    state, actions, choice = network.think(cfg, genome, mind.blank(cfg, HUMAN), x, alive, jax.random.key(0))
    state = learning.remember(cfg, genome, state, choice, alive)
    for values in jax.tree.leaves((state, tuple(actions))):
        assert not values[~alive].any()
    assert state.hidden[alive].any(axis=1).all()
    for group in network.GROUPS:
        assert jnp.allclose(state.outputs[alive][:, group].sum(axis=1), 1.0, atol=1e-5)


def test_copying_makes_the_seen_act_likelier(traits):
    cfg = small_config()
    traits["copying"] = 0.1
    genome, x = two_choices(cfg), jnp.ones((N, layout.N_SENSES))
    state, _, _ = network.think(cfg, genome, mind.blank(cfg, HUMAN), x, EVERYONE, jax.random.key(0))
    seen = jnp.zeros((N, layout.N_OUTPUTS)).at[:, EAT].set(1.0)
    watching = (jnp.arange(N) < 4).astype(jnp.float32)
    copied = learning.copy(cfg, genome, state, seen, watching, EVERYONE)
    again, _, _ = network.think(cfg, genome, copied, x, EVERYONE, jax.random.key(0))
    plain, _, _ = network.think(cfg, genome, state, x, EVERYONE, jax.random.key(0))
    assert (again.outputs[:4, EAT] > plain.outputs[:4, EAT]).all()
    assert not copied.learned_actions[4:].any()
    assert not copied.learned_actions[:, layout.VALUE].any()
    for off in (small_config(copying=False), small_config(learning=False)):
        assert learning.copy(off, genome, state, seen, watching, EVERYONE) is state


def test_watching_finds_the_nearest_awake_neighbour():
    creatures = SimpleNamespace(
        alive=jnp.array([True, True, True, False, True]),
        pos=jnp.array([[0, 0], [0, 2], [0, 3], [0, 1], [50, 50]]),
        move=jnp.array([0, layout.SLEEP, 1, 0, 0]),
        hand=jnp.array([0, 1, layout.RUB, 2, 0]), sound=jnp.zeros(5, jnp.int32))
    seen, weight = mind.watch(creatures, slice(0, 5), jax.random.key(0))
    assert seen.shape == (5, layout.N_OUTPUTS)
    assert seen[0, layout.HAND_SLICE.start + layout.RUB] == 1      # not the sleeper, not the dead one
    assert weight.tolist() == [1, 0, 1, 0, 0]                      # sleepers and loners see nobody


def test_clear_wipes_only_newborns():
    cfg = small_config()
    full = jax.tree.map(jnp.ones_like, mind.blank(cfg, HUMAN))
    genome = jax.tree.map(jnp.ones_like, genes.blank(cfg, HUMAN))
    newborn = jnp.arange(N) == 3
    pool = mind.clear(cfg, Pool(genome, genome, full), newborn)
    for values in jax.tree.leaves(pool.mind):
        assert not values[3].any()
        assert (values[~newborn] == 1).all()
    assert (pool.genome.senses == 1).all()
