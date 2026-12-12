# The physics of things

Equations for objects: `tinyearth/things/`. Nothing here has been run or calibrated yet, so every constant is a first guess.

An object is a row of numbers. The rules read these numbers and never ask what material it was. `origin` is only mixed
into new objects, for drawing and for the lab. A test fails if a rule asks for a material by name.

| Number | Unit |
|---|---|
| mass `m`, length `L` | kg, metres |
| hardness `h`, brittleness `b`, sharpness `s`, flexibility `f`, burnability `c`, wetness `w`, wear | 0..1 |
| energy, digestible | E, and the share of it a meat gut can reach |

Force is counted in blows of an adult human fist. `random(a, b)` is an even draw.

## Materials (`materials.py`)

Starting numbers for a 1 kg piece. Length grows as `m^(1/3)`. The caller chooses mass and energy.

| | length | h | b | s | f | c | digestible |
|---|---|---|---|---|---|---|---|
| stone | 0.12 | 0.90 | 0.80 | 0.10 | 0.00 | 0.00 | 0 |
| wood | 0.95 | 0.50 | 0.20 | 0.05 | 0.25 | 0.80 | 0 |
| fibre | 1.00 | 0.05 | 0.02 | 0.00 | 0.95 | 0.90 | 0 |
| bone | 0.35 | 0.70 | 0.50 | 0.10 | 0.05 | 0.10 | 0.1 |
| hide | 0.80 | 0.10 | 0.02 | 0.00 | 0.80 | 0.30 | 0.2 |
| meat | 0.25 | 0.05 | 0.02 | 0.00 | 0.60 | 0.15 | 0.7 |

## Strength and weapons

```
strength     = species strength · (flesh / adult flesh)^(2/3)
carry limit  = 25 kg · strength
swing        = sqrt( (1.5 + m)/1.5 · (0.7 + min(L, 2))/0.7 )      1.5 kg and 0.7 m are the arm
force factor = swing · (0.3 + 0.7 h)/(0.3 + 0.7·0.2) · (1 - 0.6 f)
reach        = 1 + min(L, 2)/2 cells                              one cell is 2 m
```

The same work put into more moving mass gives more momentum, and a longer handle gives a longer swing. Hard things pass the
blow on, limp ones do not. A bare fist has factor 1, sharpness 0.05 and reach 1. The full blow is `strength · force factor`.

## Striking

```
toughness = (1 + 5 h (1 - 0.75 b) + 4 f) · (1 - 0.8 · s_tool · (1 - h)) · m^0.2 · (1 - 0.5 wear)      target's numbers
splits if   force · random(0.7, 1.3) > toughness        and the target weighs more than 0.05 kg
```

The smaller piece gets a share `q = random(0.15, 0.5)` of mass and energy, the other piece keeps the rest.
Length shrinks by `q^k`. `k` goes from 1/3 for compact things to 1 for things longer than 1.3 m.

```
edge = h · b · random(0.9, 1.3)      small piece: s = edge      large piece: s = max(old s, edge/2)
tool: wear += x,  s *= (1 - 2x)      x = 0.004 · force · h_target · (0.3 + b_tool)/(0.2 + h_tool)
```

All other numbers pass on unchanged. Examples from these formulas, calculated by hand: a 1 kg stone has toughness 2.8. A fist reaches at
most 1.3, a 1 kg hammerstone has force 2.95 and splits it in a little over half of the blows.

## Joining

```
binding of a part = f · clip(L / 0.5, 0, 1)
grip              = the better binding of the two
chance to hold    = 0.9 · grip²                         if it fails, nothing changes
```

That gives about 81% for 0.2 kg of fibre, 6% for a stick and 0% for a stone. The result has the summed mass and energy, and:

| Number | Result |
|---|---|
| length | longer + half the shorter, at most 4 m |
| hardness | 0.7 · higher + 0.3 · mean by mass |
| sharpness | higher · (0.6 + 0.4 grip) |
| flexibility | along the overlap the stiffer part, elsewhere the longer part |
| brittleness, burnability, wetness, origin | mean by mass |
| digestible | mean by energy |
| wear | mean by mass + 0.3 (1 - grip), at most 0.9 |

A stone tied to fibre stays flexible, so it can still be tied to a stick. A result too heavy to carry falls to the ground.

## Rubbing

`chance of a spark = 0.1 · h1 h2 · (1 - w1)(1 - w2) · (0.3 + 0.7 · higher c)`. `world/fire.py` then decides whether the cell catches fire.

## Eating

Eaters of one object get `energy · asked / total asked` if there is not enough. Mass falls by the eaten share of energy times `digestible`.
When the energy runs out, a thing that was mostly food (digestible above 0.5) is gone. Other things stay: a hide binding can be eaten off an axe.
Mass is not part of the energy books, so vanishing scraps lose no energy.

## Time and weather (each step, `day` = 1/240)

```
rot     = energy · digestible · (1 - exp(-0.25 · day · clip(air/20, 0, 2) · (0.3 + 1.4 w)))      half litter, half heat
wetting = (0.1 · rain + 0.2 if lying in water) · (1 - w)
drying  = 0.01 · clip((air + fire warmth + 5)/25, 0, 10) · (1 - rain) · w                        not in water
cooking = 0.3 · clip((fire warmth - 10)/10, 0, 1) · (0.95 - digestible) · digestible             added to digestible
wear   += day · random(0, 2) · ( 0.05 (1 - h)³ (0.3 + 0.7 w) + 0.01 · clip(0.05/m - 0.05, 0, 1) )
```

**Wetness holds no map water.** It is only a number that slows sparks and speeds up rot. Rain that wets an object is not taken from the
water books, so those books close without objects.

At wear 1 a thing falls apart and its energy becomes litter. Small crumbs wear faster, so they do not fill all slots. Hard things above
1 kg hardly wear by weather.

## Shelter

`blocked = 1 - exp(-sum(L · sqrt(m)) / 8)` over the loose things on a cell. One 2 kg branch blocks about 19%, eight block about 82%.

## Who gets it, and what is full

- If several creatures want one object or one receiver, a random order decides.
- In a pile, a shuffle of the ids decides which object is on top. It changes every 10 steps (one hour).
- At most `max_new_objects / 2` things split per step, and at most `max_new_objects` are joined.
- With no free slot, a blow leaves the target whole. Joining always has room, because the result takes the slot of the held part.
  `add` returns slot -1, and the caller still owns the energy.

## Control condition

With `shuffle_properties`, each new piece or joined object gets every property (length, h, b, s, f, c) from a random row of a fixed table:
the six materials, whole and as splinters. Each property is drawn on its own. Mass, energy and digestible stay. Acts still make new
objects, but their results cannot be predicted.
