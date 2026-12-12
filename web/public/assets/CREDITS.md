# Asset credits

Everything in this folder is either CC0 (public domain dedication) or CC-BY 3.0 with the credit below.
Nothing here comes from Mixamo, Sketchfab "Standard", stores, or ripped games. `web/assets/fetch.sh` re-downloads every
original file and checks it against a pinned SHA-256. Processing used gltf-transform 4.5, meshoptimizer, sharp, obj2gltf
and FBX2glTF, plus small scripts; no asset is used unmodified unless the table says so.

## Why these

Rigged and animated creatures with a clean licence decided the set. The Quaternius Ultimate Animated Animals deer, stag
and wolf are the only CC0 deer and wolf we found that come with walk, gallop, eat, attack and death clips on one rig.
Realistic free deer and wolves are either blend-only (no exporter available here), Sketchfab-only or non-commercial. For
people, Quaternius Universal Base Characters (CC0, near-realistic proportions, plain bodies) share a skeleton with the
Universal Animation Library 1 and 2 (CC0, 120+ clips). That let us bake locomotion, eating, picking up, carrying,
striking, throwing and lying clips into each body. The underwear was recoloured to tanned hide so the figures read as
prehistoric. For plants we used Quaternius' textured kits (Stylized Nature MegaKit, Textured Stylized Trees). They are
cheap enough to instance in thousands and textured, so they sit between the faceted animals and the smoother humans.
Rocks, the stone and the stick are photoscanned Poly Haven models reduced to about 0.5k-1.4k triangles. The ground uses
ambientCG photo PBR sets and the sky uses a soft Poly Haven HDRI. These lean the scene towards realism where low-poly
assets would add nothing. Trade-off: the creatures are stylised low-poly, not photoreal, because no photoreal rigged
CC0 deer or wolf exists that we could verify.

## Creatures (`creatures/`)

| File | Title, author | Source page | Licence | Changes |
|---|---|---|---|---|
| `deer.glb` | "Deer" (Ultimate Animated Animal Pack), Quaternius | https://poly.pizza/m/T6Cs7tmMHJ (pack: https://quaternius.com/packs/ultimateanimatedanimals.html) | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Removed 13 duplicate `AnimalArmature\|*` clips, resampled keys, scaled to 1.70 m tall, cleared invalid `skin.skeleton` |
| `stag.glb` | "Stag" (Ultimate Animated Animal Pack), Quaternius | https://poly.pizza/m/tQdzbZ1Cmw | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Same as deer; scaled to 2.35 m including antlers (1.1x the deer's body) |
| `wolf.glb` | "Wolf" (Ultimate Animated Animal Pack), Quaternius | https://poly.pizza/m/P1gU3Qkr9r | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Same as deer; scaled to 1.00 m (ears), 2.07 m nose to tail |
| `human_female.glb` | "Superhero_Female_FullBody" + "Hair_Long" (Universal Base Characters, Standard), Quaternius | https://quaternius.itch.io/universal-base-characters, https://quaternius.com/packs/universalbasecharacters.html | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Merged hair onto body skeleton; dark underwear recoloured to hide brown in the base-colour texture; 20 clips added (see below); simplified 18.0k to 7.6k triangles; textures WebP 1024 px; scaled to 1.63 m |
| `human_male.glb` | "Superhero_Male_FullBody" + "Hair_SimpleParted" + "Hair_Beard", Quaternius | as above | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | As female; 16.7k to 7.3k triangles; scaled to 1.74 m |
| (animation data in both humans) | Universal Animation Library (Standard), Quaternius | https://quaternius.com/packs/universalanimationlibrary.html, mirror https://opengameart.org/content/universal-animation-library | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Unreal FBX converted with FBX2glTF; clips Idle_Loop, Walk_Loop, Jog_Fwd_Loop, Sprint_Loop, Punch_Cross, Death01, Hit_Chest, PickUp_Table, Crouch_Idle_Loop, Fixing_Kneeling, Sitting_Idle_Loop, Swim_Fwd_Loop, Interact copied by bone name; only rotations plus pelvis translation kept (rescaled from cm and to each body's hip height) |
| (animation data in both humans) | Universal Animation Library 2 (Standard), Quaternius | https://quaternius.com/packs/universalanimationlibrary2.html, mirror https://opengameart.org/content/universal-animation-library-2 | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Clips Consume, LayToIdle, Melee_Hook, TreeChopping_Loop, OverhandThrow, Farm_Harvest, Walk_Carry_Loop copied the same way |

Human clip names in the GLBs (renamed from the library names): Idle, Walk, Run, Sprint, Eat, LayToIdle, Punch, Strike,
Chop, Throw, Death, Hit, PickUp, PickUp_High, Carry, Crouch, Craft, Sit, Swim, Interact.

## Plants (`plants/`)

| File | Title, author | Source page | Licence | Changes |
|---|---|---|---|---|
| `oak_1.glb`, `oak_2.glb` | "CommonTree_3", "CommonTree_5" (Stylized Nature MegaKit, Standard), Quaternius | https://quaternius.itch.io/stylized-nature-megakit, https://quaternius.com/packs/stylizednaturemegakit.html | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | glTF to GLB; scaled to 12 m and 9 m; textures WebP up to 1024 px; vertex colours clamped to 0..1 |
| `pine_1.glb`, `pine_2.glb` | "Pine_4", "Pine_5", same kit | as above | CC0 1.0 | Scaled to 14 m and 11 m; as above |
| `bush_1.glb` | "Bush_Common", same kit | as above | CC0 1.0 | Scaled to 1.3 m; as above |
| `fern_1.glb` | "Fern_1", same kit | as above | CC0 1.0 | Scaled to 0.6 m; vertex colours removed |
| `grass_short.glb`, `grass_tall.glb`, `grass_wispy.glb` | "Grass_Common_Short", "Grass_Common_Tall", "Grass_Wispy_Short", same kit | as above | CC0 1.0 | Scaled to 0.45, 0.8, 0.5 m; vertex colours removed |
| `berry_bush_1.glb` | "Bush_Common", same kit, plus berries | as above | CC0 1.0 (berries: our own geometry, CC0) | Added 135 small red berries (1080 triangles) on the outer leaves by script; scaled to 1.3 m |
| `birch_1.glb`, `birch_2.glb` | "Birch_2", "Birch_4" (Textured Stylized Trees, May 2020), Quaternius | https://quaternius.itch.io/textured-lowpoly-trees, https://quaternius.com/packs/stylizedtree.html | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | OBJ converted with obj2gltf; Birch_Bark.png and Birch_Leaves_Green.png assigned (leaves alpha-masked, double-sided); scaled to 11 m and 12.5 m; WebP |

## Rocks (`rocks/`) and objects (`objects/`)

| File | Title, author | Source page | Licence | Changes |
|---|---|---|---|---|
| `rocks/boulder.glb` | "Boulder 01", Poly Haven | https://polyhaven.com/a/boulder_01 | CC0 1.0, https://polyhaven.com/license | 1k glTF; reduced 66k to 1.4k triangles (meshoptimizer sloppy); textures WebP 1024; base at y=0, centred |
| `rocks/rock_moss_a.glb`, `rock_moss_b.glb` | "Rock Moss Set 01" (rocks 02 and 05), Poly Haven | https://polyhaven.com/a/rock_moss_set_01 | CC0 1.0, https://polyhaven.com/license | One rock per file; reduced to 1.2k triangles; as above |
| `rocks/rock_moss_c.glb`, `rock_small.glb` | "Rock Moss Set 02" (rocks 10 and 08), Poly Haven | https://polyhaven.com/a/rock_moss_set_02 | CC0 1.0, https://polyhaven.com/license | One rock per file; reduced to 1.0k and 0.6k triangles; as above |
| `objects/stone.glb` | "Rock 07", Poly Haven | https://polyhaven.com/a/rock_07 | CC0 1.0, https://polyhaven.com/license | Reduced 14.8k to 500 triangles; scaled x0.65 (21 cm long); vertex colours removed; textures 512 px |
| `objects/wood.glb` | "Dry Branches Medium 01" (branch a), Poly Haven | https://polyhaven.com/a/dry_branches_medium_01 | CC0 1.0, https://polyhaven.com/license | One branch; reduced to 600 triangles; scaled x0.8 (1.04 m); textures 512 px |
| `objects/bone.glb` | "Bone", Quaternius | https://poly.pizza/m/uMs0lDp1u3 | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Scaled to 35 cm, laid flat |
| `objects/meat.glb` | "Raw steak", Kay Lousberg (KayKit) | https://poly.pizza/m/cPqpljOHjk | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | Scaled to 22 cm; atlas texture WebP 256 px |
| `objects/fibre.glb` | "Rope", J-Toastie | https://poly.pizza/m/dkNzi6oDQj | **CC-BY 3.0**, https://creativecommons.org/licenses/by/3.0/ | Scaled to a 30 cm coil; base at y=0 |
| `objects/hide.glb` | "Animal Hide", Zsky | https://poly.pizza/m/GaurgMNrWC | **CC-BY 3.0**, https://creativecommons.org/licenses/by/3.0/ | Scaled to 1.4 m long; base at y=0 |

## Textures, sky, fire

| File | Title, author | Source page | Licence | Changes |
|---|---|---|---|---|
| `ground/grass_*.webp` | "Grass 004", ambientCG (Lennart Demes) | https://ambientcg.com/a/Grass004 | CC0 1.0, https://docs.ambientcg.com/license/ | 1K JPG set: Color, NormalGL, Roughness re-encoded as WebP |
| `ground/dirt_*.webp` | "Ground 071", ambientCG | https://ambientcg.com/a/Ground071 | CC0 1.0, https://docs.ambientcg.com/license/ | As above |
| `ground/rock_*.webp` | "Rock 030", ambientCG | https://ambientcg.com/a/Rock030 | CC0 1.0, https://docs.ambientcg.com/license/ | As above |
| `ground/sand_*.webp` | "Ground 080", ambientCG | https://ambientcg.com/a/Ground080 | CC0 1.0, https://docs.ambientcg.com/license/ | As above |
| `ground/snow_*.webp` | "Snow 006", ambientCG | https://ambientcg.com/a/Snow006 | CC0 1.0, https://docs.ambientcg.com/license/ | As above |
| `ground/mud_*.webp` | "Ground 048", ambientCG | https://ambientcg.com/a/Ground048 | CC0 1.0, https://docs.ambientcg.com/license/ | As above |
| `water/water_normal.webp` | Tiny Earth project (generated) | made by a script from a seeded random wave spectrum | CC0 1.0 (our own work) | Tileable 1024 px OpenGL-convention normal map |
| `sky/farm_field_puresky_2k.hdr` | "Farm Field (Pure Sky)", Poly Haven | https://polyhaven.com/a/farm_field_puresky | CC0 1.0, https://polyhaven.com/license | None (2k HDR as published) |
| `sky/rogland_clear_night_1k.hdr` | "Rogland Clear Night", Poly Haven | https://polyhaven.com/a/rogland_clear_night | CC0 1.0, https://polyhaven.com/license | None (1k HDR as published) |
| `fire/flame_sheet.png` | "Particle Pack" flame_01..06, Kenney | https://kenney.nl/assets/particle-pack | CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ | The six transparent flame frames resized to 256 px and packed left-to-right into one 1536x256 sheet |

## Required attribution (CC-BY 3.0)

- "Rope" by J-Toastie (https://poly.pizza/m/dkNzi6oDQj), licensed under CC-BY 3.0
  (https://creativecommons.org/licenses/by/3.0/). Rescaled.
- "Animal Hide" by Zsky (https://poly.pizza/m/GaurgMNrWC), licensed under CC-BY 3.0
  (https://creativecommons.org/licenses/by/3.0/). Rescaled.

These credits must ship with the app (for example on an About page) and stay in this file.
