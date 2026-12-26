# Character playground (three.js)

**Play:** unzip and double-click `index.html`. Nothing to install, works offline.
**Put it online:** upload `index.html`, `config.js`, `character.js`, `character-3d.js` and `game.js` into one folder.

| Key | Action |
|---|---|
| W A S D / arrows | walk (relative to the camera) |
| Shift | run |
| Space | jump |
| C | sit / stand |
| T | sprite / 3D / both side by side |
| P | polygon view: off / lines / clay |
| drag / wheel | turn camera / zoom |
| 1 / 2 | 8 / 16 directions |
| B / V | blend directions / show capsule |

Phones get a stick and buttons on the screen. Speeds, height and language are in `config.js`.

## Use the character elsewhere
`character.glb` is standard glTF: 23 bones, clips `idle` `walk` `run` `jump` `sit`, one texture. It opens in Blender, Unity (glTFast), Godot and three.js.
`sheets/*.png` are the sprites: columns = frames, rows = 16 directions. Row 0 faces the camera, the next rows turn until the character looks to the right of the picture. The feet are at 90 % of the cell height, the body is 80 % of it. `jump` = crouch, up, down, land.
`sheets/sheets.json` has the frame counts; `stride` = distance per walk cycle in body heights (keeps the feet from sliding).

After editing a sheet or the GLB: `pip install pillow`, then `python tools/pack_character.py`.

## Code
`src/main.js` input and movement, `src/impostor.js` sprite, `src/model.js` 3D character, `src/world.js` scene and collisions. Rebuild with `npm install` once, then `npm run build`.
three.js is included in `game.js` (MIT, see `LICENSE-three.txt`).
