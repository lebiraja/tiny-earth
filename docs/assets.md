# 3D assets

The viewer shows the world in realistic 3D, with the 2D painted map kept as an overview. Models, textures and the sky
come from free assets that we may publish in a public MIT repository. Physics never depends on any of them.

## Where they live
The asset files are not in git (they stay on this machine). Git keeps only `manifest.json`, `CREDITS.md` and `fetch.sh`.
`fetch.sh` downloads the original files; the processed versions in use (rescaled, merged animations, smaller textures) exist only locally.

- `web/public/assets/` the files, served as `/assets/...`
- `web/public/assets/manifest.json` the only file the code reads to find them (format below)
- `web/public/assets/CREDITS.md` every file: title, author, source URL, licence, changes we made
- `web/assets/fetch.sh` downloads everything again from the original sources, pinned by URL and SHA-256

## Rules
- Licences: CC0 first. CC-BY only with credit in CREDITS.md. Nothing with "no redistribution", "personal use only",
  NC, ND or unclear terms (so no Mixamo, Sketchfab "Standard" or store assets), and no ripped game assets.
- Format: glTF binary (`.glb`), Y up, metres, textures in the GLB as KTX2 or WebP/JPEG, at most 2048 px.
- Budget for the whole folder: about 120 MB, and a 6 GB laptop GPU renders up to 450 creatures and thousands of plants.
  Creatures need one level of detail of at most ~8k triangles. Plants and rocks need a low-poly version suitable for instancing.

## manifest.json
```json
{
  "version": 1,
  "creatures": {
    "grazer":      { "file": "creatures/deer.glb", "height": 1.3, "facing": 0, "female": null, "child": null,
                     "clips": { "idle": "Idle", "walk": "Walk", "run": "Run", "eat": "Eat", "sleep": "Death", "hit": "Attack", "die": "Death" } },
    "predator":    { "...": "same shape" },
    "human_female":{ "...": "same shape, plus 'carry', 'pick': clip names or null" },
    "human_male":  { "...": "same shape" }
  },
  "plants":   { "tree": [ { "file": "...", "height": 9 } ], "bush": [ ... ], "berry_bush": [ ... ], "grass": [ ... ] },
  "rocks":    [ { "file": "...", "height": 0.6 } ],
  "objects":  { "stone": "...", "wood": "...", "fibre": "...", "bone": "...", "hide": "...", "meat": "..." },
  "ground":   { "grass": { "color": "...", "normal": "...", "rough": "..." }, "dirt": {}, "rock": {}, "sand": {}, "snow": {}, "mud": {} },
  "water":    { "normal": "..." },
  "sky":      { "hdri": "sky/....hdr", "night": null },
  "fire":     { "flame": "... sprite sheet or null" }
}
```
- `height`: real height in metres, used to scale the model. One map cell is about 2 m.
- `facing`: radians to turn the model so it faces +Z.
- `clips`: animation name inside the GLB for each pose, `null` if missing (the viewer then uses the nearest one).
- Children are the adult model scaled down, unless `child` names a separate file.
- Any entry may be missing; the viewer then falls back to the painted figures.
