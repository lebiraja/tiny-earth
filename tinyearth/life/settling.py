"""Putting creatures into a world from outside: empty slots, random founders, chosen founders.

Their energy and water are new to the world, so they are entered in `books.added` and `books.water_added`.
Nothing here runs inside `step`.
"""
import jax
import jax.numpy as jnp

from ..brain import mind
from ..layout import N_DRIVES
from ..state import Creatures, Pool
from ..things.slots import write
from ..world import climate
from . import genome
from .body import BODY_HEAT, grown_flesh, inner_needs

HERDS = 6                    # random founders start in this many groups per species, so they can meet
HERD_SPREAD = 4              # cells
DRY = 0.3                    # metres of water a founder is not placed in
START_RESERVE, START_WATER = 0.7, 0.9


def nobody(cfg):
    """(Creatures, pools) with every slot empty, for a new world."""
    n = cfg.total_slots

    def whole(value):
        return jnp.full(n, value, jnp.int32)

    creatures = Creatures(
        alive=jnp.zeros(n, bool), id=whole(-1), mother=whole(-1), father=whole(-1), generation=whole(0),
        female=jnp.zeros(n, bool), age=whole(0), pos=jnp.zeros((n, 2), jnp.int32), heading=whole(0),
        energy=jnp.zeros(n), flesh=jnp.zeros(n), water=jnp.zeros(n), warmth=jnp.full(n, BODY_HEAT),
        tired=jnp.zeros(n), injury=jnp.zeros(n), illness=jnp.zeros(n), milk=jnp.zeros(n),
        pregnant=whole(0), father_to_be=whole(-1), father_generation=whole(0), held=whole(-1),
        move=whole(0), hand=whole(0), sound=whole(0),
        drives=jnp.zeros((n, N_DRIVES)), feeling=jnp.zeros((n, N_DRIVES)))
    pools = tuple(Pool(genome=genome.blank(cfg, s), womb=genome.blank(cfg, s), mind=mind.blank(cfg, s))
                  for s in range(len(cfg.species)))
    return creatures, pools


def first_needs(cfg, creatures, arrived):
    """Needs of creatures that just arrived, so that their first `feeling` is not a shock from zero."""
    needs = jnp.pad(inner_needs(cfg, creatures, 0.0), ((0, 0), (0, N_DRIVES - 5)))
    return jnp.where(arrived[:, None], needs, creatures.drives)


def _settle(cfg, world, species, who, genes, females, age, pos, key):
    """Fill the slots marked in `who`. All arguments after it have one row per slot of the species."""
    kind, slots, pool = cfg.species[species], cfg.slots_of(species), world.pools[species]
    n = kind.slots
    flesh = grown_flesh(kind.flesh, kind.adult_years, genome.trait(genes, "body size"),
                        age / cfg.steps_per_year)
    energy = START_RESERVE * kind.reserve * flesh / kind.flesh
    c = write(world.creatures, jnp.where(who, jnp.arange(n) + slots.start, -1), dict(
        alive=True, id=world.next_creature + jnp.cumsum(who) - 1, mother=-1, father=-1, generation=0,
        female=females, age=age, pos=pos, heading=jax.random.randint(key, (n,), 0, 8), energy=energy,
        flesh=flesh, water=START_WATER, warmth=BODY_HEAT, tired=0.0, injury=0.0, illness=0.0, milk=0.0,
        pregnant=0, father_to_be=-1, father_generation=0, held=-1, move=0, hand=0, sound=0, feeling=0.0))
    arrived = jnp.zeros_like(c.alive).at[slots].set(who)
    c = c.replace(drives=first_needs(cfg, c, arrived))

    def put(old, new):
        return jnp.where(who.reshape((n,) + (1,) * (old.ndim - 1)), new, old)

    pool = mind.clear(cfg, pool.replace(genome=jax.tree.map(put, pool.genome, genes)), who)
    pools = world.pools[:species] + (pool,) + world.pools[species + 1:]
    count = who.sum()
    books = world.books.replace(
        added=world.books.added + jnp.where(who, energy + flesh, 0.0).sum(),
        water_added=world.books.water_added + START_WATER * climate.WATER_PER_BODY * count)
    return world.replace(creatures=c, pools=pools, books=books,
                         next_creature=(world.next_creature + count).astype(jnp.int32))


def _herd_places(cfg, world, n, key):
    """(n, 2) dry cells in a few groups, more likely where plants grow."""
    spot_key, member_key, offset_key = jax.random.split(key, 3)
    land = world.land
    dry = climate.sky(cfg, world.climate, world.step).water < DRY
    odds = jnp.where(dry, jnp.log(0.2 + land.grass + land.fruit), -50.0)
    spots = jax.random.categorical(spot_key, odds.ravel(), shape=(HERDS,))
    centres = jnp.stack([spots // cfg.size, spots % cfg.size], axis=-1)
    centre = centres[jax.random.randint(member_key, (n,), 0, HERDS)]
    pos = centre + jax.random.randint(offset_key, (n, 2), -HERD_SPREAD, HERD_SPREAD + 1)
    pos = jnp.clip(pos, 0, cfg.size - 1)
    return jnp.where(dry[pos[:, 0], pos[:, 1]][:, None], pos, centre)


def populate(cfg, world, counts, key):
    """Add `counts` (one number per species) random creatures of any age, as far as slots are free."""
    for species, kind in enumerate(cfg.species):
        genes_key, sex_key, age_key, place_key, turn_key, key = jax.random.split(key, 6)
        free = ~world.creatures.alive[cfg.slots_of(species)]
        who = free & (jnp.cumsum(free) <= counts[species])
        n = kind.slots
        # From half grown, because nobody is there to feed infants, to well before old age.
        age = jax.random.uniform(age_key, (n,), minval=0.5 * kind.adult_years, maxval=0.7 * kind.old_years)
        world = _settle(cfg, world, species, who, genome.random(cfg, species, genes_key, n),
                        jax.random.bernoulli(sex_key, 0.5, (n,)),
                        (age * cfg.steps_per_year).astype(jnp.int32),
                        _herd_places(cfg, world, n, place_key), turn_key)
    return world


def place(cfg, world, species, genomes, females, pos, key):
    """Add one young adult per row of `genomes`, `females` (k,) and `pos` (k, 2). Used for founders."""
    age_key, turn_key = jax.random.split(key)
    kind, pool = cfg.species[species], world.pools[species]
    n, count = kind.slots, pos.shape[0]
    free = jnp.nonzero(~world.creatures.alive[cfg.slots_of(species)], size=count, fill_value=n)[0]

    def spread(empty, rows):
        return empty.at[free].set(rows, mode="drop")

    age = kind.adult_years * cfg.steps_per_year \
        * jax.random.uniform(age_key, (n,), minval=1.0, maxval=1.2)
    return _settle(cfg, world, species, spread(jnp.zeros(n, bool), True),
                   jax.tree.map(spread, pool.genome, genomes), spread(jnp.zeros(n, bool), females),
                   jnp.ceil(age).astype(jnp.int32), spread(jnp.zeros((n, 2), jnp.int32), pos), turn_key)


def top_up(cfg, world, minimum, key):
    """Bring each species up to `minimum` with random creatures. Returns (world, added (3,) int32)."""
    def alive(world):
        return jnp.stack([world.creatures.alive[cfg.slots_of(s)].sum() for s in range(len(cfg.species))])

    before = alive(world)
    world = populate(cfg, world, jnp.maximum(0, jnp.asarray(minimum) - before), key)
    return world, (alive(world) - before).astype(jnp.int32)
