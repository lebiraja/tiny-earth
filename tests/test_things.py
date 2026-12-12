"""Objects: nothing is lost, results follow from properties, and nobody is favoured by slot order."""
import ast
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import tinyearth
from tinyearth import layout
from tinyearth.config import Config
from tinyearth.state import Books, Creatures, Land, Sky, World
from tinyearth.things import ageing, crafting, materials, objects

N, M, S = 12, 24, 8
PERSON, FRIEND = 8, 9           # the last four slots are human
KEYS = jax.random.split(jax.random.key(0), 300)
HERE, THERE = (2, 2), (5, 5)


def config(**changes):
    cfg = Config()
    small = tuple(dataclasses.replace(s, slots=4, hidden=8) for s in cfg.species)
    return cfg.replace(species=small, size=S, max_objects=M, max_new_objects=8, **changes)


CFG = config()


def empty_world(cfg=CFG):
    """Adults in every slot, everyone on cell HERE, no objects. Fields that things/ never reads are zero."""
    whole = {"id", "mother", "father", "generation", "age", "heading", "pregnant", "father_to_be",
             "father_generation", "held", "move", "hand", "sound"}
    body = {f.name: jnp.zeros(N, jnp.int32 if f.name in whole else jnp.float32)
            for f in dataclasses.fields(Creatures)}
    body |= dict(alive=jnp.ones(N, bool), female=jnp.zeros(N, bool), id=100 + jnp.arange(N),
                 held=jnp.full(N, -1), pos=jnp.full((N, 2), HERE[0]),
                 flesh=jnp.concatenate([jnp.full(4, s.flesh) for s in cfg.species]),
                 drives=jnp.zeros((N, layout.N_DRIVES)), feeling=jnp.zeros((N, layout.N_DRIVES)))
    land = Land(**{f.name: jnp.zeros((S, S)) for f in dataclasses.fields(Land)})
    zero = jnp.zeros(())
    return World(step=jnp.int32(50), next_creature=jnp.int32(200), next_object=jnp.int32(0), climate=None,
                 land=land, creatures=Creatures(**body), pools=(), objects=objects.blank(cfg),
                 books=Books(zero, zero, zero, zero))


def put(cfg, world, material, mass, energy=0.0, holder=-1, pos=HERE, **others):
    """Add one object, in somebody's hand or on the ground. Returns (world, slot)."""
    row = materials.make_row(material, mass, energy, pos=jnp.array(pos), holder=holder, **others)
    things, next_id, slots = objects.add(cfg, world.objects, world.next_object, jnp.ones(1, bool), row, world.step)
    world = world.replace(objects=things, next_object=next_id)
    if holder >= 0:
        held = world.creatures.held.at[holder].set(slots[0])
        world = world.replace(creatures=world.creatures.replace(held=held))
    return world, int(slots[0])


def only(*slots):
    return jnp.zeros(N, bool).at[jnp.array(slots)].set(True)


def totals(world):
    things = world.objects
    return float((things.mass * things.alive).sum()), float((things.energy * things.alive).sum())


def strike(world, target, force, key, cfg=CFG, who=PERSON):
    return objects.strike(cfg, world, only(who), jnp.full(N, target), jnp.full(N, force), key)


def sky(air=20.0, rain=0.0):
    flat = jnp.zeros((S, S))
    return Sky(flat, flat, flat, flat + air, flat + rain, flat, flat, jnp.zeros(2), jnp.zeros(()), jnp.zeros(()))


# ---- keeping objects ----

def test_add_gives_free_slots_and_new_ids():
    world, first = put(CFG, empty_world(), materials.STONE, 1.0)
    wanted = jnp.array([True, False, True])
    rows = materials.make_row(materials.WOOD, jnp.array([1.0, 2.0, 3.0]), 4.0, pos=jnp.array(THERE))
    things, next_id, slots = objects.add(CFG, world.objects, world.next_object, wanted, rows, 60)
    assert slots[1] == -1 and first not in slots.tolist()
    assert int(things.alive.sum()) == 3 and next_id == 3
    assert things.mass[slots[0]] == 1.0 and things.mass[slots[2]] == 3.0
    assert len({int(i) for i in things.id[things.alive]}) == 3
    assert (things.holder[slots[0]], things.parent_a[slots[0]], things.depth[slots[0]]) == (-1, -1, 0)


def test_when_full_nothing_is_made_or_lost():
    world = empty_world()
    rows = materials.make_row(materials.STONE, 1.0, 2.0, pos=jnp.array(THERE))
    things, next_id, slots = objects.add(CFG, world.objects, world.next_object, jnp.ones(M + 5, bool), rows, 1)
    assert int((slots == -1).sum()) == 5 and next_id == M and things.alive.all()
    full = world.replace(objects=things, next_object=next_id)
    after, made = strike(full, 0, 1000.0, KEYS[0])
    assert (made.ids == -1).all()
    assert totals(after) == totals(full)


def test_log_lists_merge():
    none = objects.no_made(CFG)
    one = none._replace(ids=none.ids.at[3].set(7), by=none.by.at[3].set(9))
    both = objects.merge_made(one, one._replace(ids=one.ids.at[3].set(8)))
    assert both.ids.tolist() == [7, 8] + [-1] * 6
    assert both.by.tolist()[:2] == [9, 9] and both.props.shape == (8, 10)


def test_two_want_one_and_luck_decides():
    world, stone = put(CFG, empty_world(), materials.STONE, 1.0)
    after = jax.vmap(lambda key: objects.pick_up(CFG, world, only(PERSON, FRIEND), key))(KEYS)
    held = after.creatures.held
    assert ((held == stone).sum(axis=1) == 1).all()
    assert 0.35 < float((held[:, PERSON] == stone).mean()) < 0.65
    assert (after.objects.holder[0, stone] == jnp.argmax(held[0] == stone)).all()


def test_too_heavy_to_lift():
    world, _ = put(CFG, empty_world(), materials.STONE, 100.0)
    assert (objects.pick_up(CFG, world, only(PERSON), KEYS[0]).creatures.held == -1).all()


def test_drop_and_give():
    world, stone = put(CFG, empty_world(), materials.STONE, 1.0, holder=PERSON)
    given = objects.give(CFG, world, only(PERSON), jnp.full(N, FRIEND), KEYS[0])
    assert given.creatures.held[PERSON] == -1 and given.creatures.held[FRIEND] == stone
    assert given.objects.holder[stone] == FRIEND
    dropped = objects.drop(CFG, given, only(FRIEND))
    assert dropped.creatures.held[FRIEND] == -1 and dropped.objects.holder[stone] == -1
    assert objects.underfoot(CFG, dropped)[PERSON] == stone


# ---- changing objects ----

def test_a_split_keeps_mass_and_energy():
    for material in materials.ALL:
        world, target = put(CFG, empty_world(), material, 2.0, 6.0)
        after, made = strike(world, target, 1000.0, KEYS[0])
        assert int(after.objects.alive.sum()) == 2
        assert totals(after) == pytest.approx((2.0, 6.0), rel=1e-5)
        assert int((made.ids >= 0).sum()) == 2
        assert made.parents[0].tolist() == [0, -1]
        assert (made.by[:2] == world.creatures.id[PERSON]).all()


def test_hard_brittle_things_split_sharp_and_soft_ones_do_not():
    def edge(material):
        world, target = put(CFG, empty_world(), material, 2.0)
        return float(strike(world, target, 1000.0, KEYS[0])[0].objects.sharpness.max())
    assert edge(materials.STONE) > 0.6
    assert edge(materials.BONE) > 0.25
    assert edge(materials.HIDE) < 0.05 and edge(materials.MEAT) < 0.05


def test_fists_do_not_split_stone_but_a_stone_does():
    bare, target = put(CFG, empty_world(), materials.STONE, 1.0)
    armed, _ = put(CFG, bare, materials.STONE, 1.0, holder=PERSON)

    def share_split(world):
        force = float(objects.weapon(world.objects, world.creatures.held)[0][PERSON])
        _, made = jax.vmap(lambda key: strike(world, target, force, key))(KEYS)
        return float((made.ids >= 0).any(axis=1).mean())

    assert share_split(bare) == 0
    assert share_split(armed) > 0.3


def test_weapon_numbers():
    world, _ = put(CFG, empty_world(), materials.WOOD, 2.0, holder=PERSON)
    force, sharpness, reach = objects.weapon(world.objects, world.creatures.held)
    assert force[FRIEND] == 1 and reach[FRIEND] == 1
    assert force[PERSON] > 2 and reach[PERSON] > 1.4
    assert sharpness[FRIEND] == pytest.approx(0.05)


def test_striking_wears_the_tool():
    world, target = put(CFG, empty_world(), materials.STONE, 5.0)
    world, tool = put(CFG, world, materials.STONE, 1.0, holder=PERSON, sharpness=0.8)
    after, _ = strike(world, target, 3.0, KEYS[0])
    assert after.objects.wear[tool] > 0
    assert after.objects.sharpness[tool] < 0.8


def test_fibre_joins_better_than_stone():
    def success(material, mass):
        world, _ = put(CFG, empty_world(), material, mass, holder=PERSON)
        world, _ = put(CFG, world, materials.WOOD, 2.0)
        _, made = jax.vmap(lambda key: objects.join(CFG, world, only(PERSON), key))(KEYS)
        return float((made.ids >= 0).any(axis=1).mean())
    assert success(materials.FIBRE, 0.2) > 0.6
    assert success(materials.STONE, 1.0) < 0.2


def test_joining_uses_up_both_parts(monkeypatch):
    monkeypatch.setattr(crafting, "_binding", lambda things, slots: jnp.full(slots.shape, 1.1))      # always holds
    world, axe = put(CFG, empty_world(), materials.WOOD, 2.0, 8.0, holder=PERSON)
    world, head = put(CFG, world, materials.STONE, 1.0, sharpness=0.9)
    after, made = objects.join(CFG, world, only(PERSON), KEYS[0])
    things = after.objects
    assert things.alive[axe] and not things.alive[head]
    assert totals(after) == pytest.approx((3.0, 8.0))
    assert after.creatures.held[PERSON] == axe and things.holder[axe] == PERSON
    assert things.length[axe] > world.objects.length[axe]
    assert things.hardness[axe] > world.objects.hardness[axe]
    assert made.parents[0].tolist() == [0, 1] and made.ids[0] == 2 and things.depth[axe] == 1
    assert things.origin[axe].tolist() == pytest.approx([1 / 3, 2 / 3, 0, 0, 0, 0], abs=1e-5)


def test_shuffled_control_keeps_the_books():
    cfg = config(shuffle_properties=True)
    edges = []
    for key in KEYS[:20]:
        world, target = put(cfg, empty_world(cfg), materials.HIDE, 2.0, 6.0)
        after, _ = strike(world, target, 1000.0, key, cfg=cfg)
        assert totals(after) == pytest.approx((2.0, 6.0), rel=1e-5)
        edges.append(float(after.objects.sharpness.max()))
    assert max(edges) > 0.3         # even hide can come out sharp, so acts predict nothing


def test_rubbing_hard_dry_things_sparks(monkeypatch):
    chances = []

    def ignite(cfg, land, pos, chance, key):
        chances.append(chance)
        return land
    monkeypatch.setattr(crafting.fire, "ignite", ignite, raising=False)
    for material, wetness in ((materials.STONE, 0.0), (materials.STONE, 1.0), (materials.FIBRE, 0.0)):
        world, _ = put(CFG, empty_world(), material, 1.0, holder=PERSON, wetness=wetness)
        world, _ = put(CFG, world, materials.WOOD, 1.0)
        objects.rub(CFG, world, only(PERSON), KEYS[0])
    dry, wet, soft = (float(c[PERSON]) for c in chances)
    assert dry > 0.01 and wet == 0 and soft < dry / 5
    assert float(chances[0].sum()) == pytest.approx(dry)        # nobody else makes sparks


# ---- eating ----

def test_eaters_share_by_what_they_asked():
    world, meat = put(CFG, empty_world(), materials.MEAT, 1.0, 2.0)
    want = jnp.zeros(N).at[PERSON].set(3.0).at[FRIEND].set(1.0)
    after, got, share = objects.eat(CFG, world, only(PERSON, FRIEND), jnp.full(N, meat), want)
    assert (float(got[PERSON]), float(got[FRIEND])) == pytest.approx((1.5, 0.5))
    assert share[PERSON] == pytest.approx(materials.MEAT.digestible)
    assert not after.objects.alive[meat]
    left_over = totals(after)[1] + float(after.land.litter.sum())
    assert float(got.sum()) + left_over == pytest.approx(2.0)


def test_a_small_bite_leaves_the_rest():
    world, meat = put(CFG, empty_world(), materials.MEAT, 10.0, 20.0, holder=PERSON)
    after, got, _ = objects.eat(CFG, world, only(PERSON), world.creatures.held, jnp.ones(N))
    assert float(got.sum()) == pytest.approx(1.0)
    assert totals(after)[1] == pytest.approx(19.0)
    assert 9.0 < totals(after)[0] < 10.0 and after.creatures.held[PERSON] == meat


# ---- time ----

@pytest.fixture
def no_fire(monkeypatch):
    monkeypatch.setattr(ageing.fire, "warmth", lambda cfg, land: jnp.zeros((S, S)), raising=False)


def test_rot_moves_energy_to_litter_and_heat(no_fire):
    world, meat = put(CFG, empty_world(), materials.MEAT, 10.0, 20.0, wetness=1.0)
    after, heat = objects.step(CFG, world, sky(), KEYS[0])
    assert after.objects.energy[meat] < 20.0 and heat > 0
    total = totals(after)[1] + float(after.land.litter.sum()) + float(heat)
    assert total == pytest.approx(20.0, rel=1e-5)
    frozen, heat = objects.step(CFG, world, sky(air=-5.0), KEYS[0])
    assert frozen.objects.energy[meat] == 20.0 and heat == 0


def test_worn_out_things_become_litter(no_fire):
    world, stick = put(CFG, empty_world(), materials.WOOD, 1.0, 5.0, holder=PERSON, wear=1.0)
    after, heat = objects.step(CFG, world, sky(), KEYS[0])
    assert not after.objects.alive[stick] and after.creatures.held[PERSON] == -1
    assert float(after.land.litter[HERE]) + float(heat) == pytest.approx(5.0)


def test_things_follow_their_holder_and_fall_when_they_die(no_fire):
    world, stone = put(CFG, empty_world(), materials.STONE, 1.0, holder=PERSON)
    body = world.creatures
    world = world.replace(creatures=body.replace(pos=body.pos.at[PERSON].set(jnp.array(THERE))))
    moved, _ = objects.step(CFG, world, sky(), KEYS[0])
    assert moved.objects.pos[stone].tolist() == list(THERE) and moved.objects.holder[stone] == PERSON
    dead = moved.replace(creatures=moved.creatures.replace(alive=moved.creatures.alive.at[PERSON].set(False)))
    after, _ = objects.step(CFG, dead, sky(), KEYS[0])
    assert after.objects.holder[stone] == -1 and after.objects.alive[stone]
    assert after.objects.pos[stone].tolist() == list(THERE)


def test_rain_wets_sun_dries_and_fire_cooks(monkeypatch, no_fire):
    world, meat = put(CFG, empty_world(), materials.MEAT, 1.0, 2.0)
    wet, _ = objects.step(CFG, world, sky(rain=1.0), KEYS[0])
    dry, _ = objects.step(CFG, wet, sky(), KEYS[0])
    assert wet.objects.wetness[meat] > dry.objects.wetness[meat] > 0
    monkeypatch.setattr(ageing.fire, "warmth", lambda cfg, land: jnp.full((S, S), 30.0))
    cooked, _ = objects.step(CFG, world, sky(), KEYS[0])
    assert cooked.objects.digestible[meat] > materials.MEAT.digestible


def test_shelter_and_senses():
    world, branch = put(CFG, empty_world(), materials.WOOD, 2.0)
    one = float(objects.shelter(CFG, world.objects)[HERE])
    world, _ = put(CFG, world, materials.WOOD, 2.0)
    two = objects.shelter(CFG, world.objects)
    assert 0 < one < float(two[HERE]) < 1 and two[THERE] == 0
    seen = objects.senses(world.objects, jnp.array([branch, -1]))
    assert seen.shape == (2, len(layout.OBJECT_SENSES))
    assert (seen >= 0).all() and (seen <= 1).all() and not seen[1].any()


# ---- the rule that makes invention mean something ----

CONSTANTS = {name.upper() for name in layout.ORIGINS}


def _mentions_material(node):
    return any((isinstance(part, ast.Constant) and part.value in layout.ORIGINS)
               or (isinstance(part, ast.Name) and part.id in CONSTANTS)
               or (isinstance(part, ast.Attribute) and part.attr in CONSTANTS | {"look"})
               for part in ast.walk(node))


def _sources(*folders):
    root = Path(tinyearth.__file__).parent
    return [path for folder in folders for path in sorted((root / folder).glob("*.py"))]


def test_no_rule_asks_for_a_material_by_name():
    for path in _sources("things", "life", "world"):
        for node in ast.walk(ast.parse(path.read_text())):
            asks = []
            if isinstance(node, (ast.If, ast.IfExp, ast.While)):
                asks = [node.test]
            elif isinstance(node, ast.Match):
                asks = [node.subject, *(case.pattern for case in node.cases)]
            elif isinstance(node, ast.Compare):
                asks = [node]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("where", "select", "cond"):
                asks = node.args[:1]
            for asked in asks:
                # make_row turns a material into numbers, the one place where `look` is compared.
                if path.name != "materials.py":
                    assert not _mentions_material(asked), f"{path.name}:{node.lineno} asks for a material"


def test_only_things_touch_origin():
    for path in _sources("life", "world"):
        for node in ast.walk(ast.parse(path.read_text())):
            reads = isinstance(node, ast.Attribute) and node.attr == "origin"
            assert not reads, f"{path.name}:{node.lineno} reads origin"
