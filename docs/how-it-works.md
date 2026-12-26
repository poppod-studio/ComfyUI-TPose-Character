# How it works

```
sheet ─► split, check, measure ─► Hunyuan3D-2mv shape ─► TRELLIS.2 material map ─┐
              │                            │                                      ▼
              └── colours, joints ─────────┴───────────────► paint ─► rig ─► GLB, FBX, sprites, zip
```

## 1. Sheet (`sheet.py`)

The three figures are cut out and scaled to the same height. K-means finds the material colours (skin, hair, shirt, …) and joins shades of the same material. A large patch of clearly another hue, such as a cream shirt under a green jacket, becomes a material of its own. A thin dark line far from the rest of its material is a shadow and is left open. The outline of the front view gives arm pits, crotch, neck, elbows, wrists and knees, and the skirt edge if there is one. When the arms do not reach far enough to the sides, the step stops: every later step depends on the T-pose.

Arms that slant down by more than 20 degrees (an A-pose) are raised (`apose.py`). The shape is still made from the pictures as they were drawn. Then the arms are turned up around the shoulder, on the mesh and in the pictures, and every later step only sees a T-pose. When the side view looks left, the shape is made as a mirror image and turned back at the end.

The left and right half of front and back are compared. Where they clearly differ, for example hair over one shoulder, the side view counts less on the side it does not show.

With **picture** on `low poly` the sheet is read differently, because every facet has exactly one colour and small differences are real:

- Only specks are joined with their surroundings. There are no soft shadows to look for.
- Eyes and brows are the dark spots with skin around them.
- What hangs from the hair moves with the head, whatever its colour.
- A border between a light and a dark facet of the same cloth is no border between materials, so more of the surface gets its material straight from the picture.

## 2. Shape and material map (ComfyUI)

Hunyuan3D-2mv makes the shape from the three views. TRELLIS.2 paints it once more. Its colours drift away from the picture, but its **borders** between materials follow the shape well, so only those are used.

## 3. Paint (`paint.py`)

1. Points on the mesh are matched to the pictures, row by row, because the mesh and the picture never have quite the same outline. The arms are unrolled like a tube.
2. Each point gets a material. The pictures decide where they show the surface clearly, TRELLIS.2 decides near edges of the shape such as hems. Where neither is clear (under the chin, in an ear, inside a collar) the known materials spread along the surface of the mesh like heat. Folds and the borders of the TRELLIS.2 texture stop them, so a jacket does not leak onto the neck although it is close by. A stripe printed on flat cloth stays where the picture has it.
3. Every material has its own copy of each picture with all other materials painted out. A border that is slightly off can never put cloth on a hand.
4. Light is blended slowly between the views, while eyes, prints and buttons come only from the front or the back picture, so they stay sharp.
5. Parts that no picture shows take the smoothed colour of their own material from around them, again along the surface.

### Low-poly style (`lowpoly.py`)

Used instead of the 2048 texture when **style** is `low poly`:

1. The shape is rebuilt as one closed outer skin. The original has layers inside and edges shared by three or four triangles, and those cannot be simplified cleanly.
2. The painted colours become a few flat ones. A border that fades slowly is a shadow and disappears, a border in one step is a real one and stays. Parts of one material, and all skin, share one colour.
3. Triangles are cut along the colour borders and then reduced. The borders keep their place, and elbows, knees, hands and eyes keep more triangles than the rest.
4. The texture holds colour swatches and small pieces of the picture for eyes, brows, mouth and prints. The skin of the face is shaded smoothly, everything else has hard edges.

## 4. Rig (`rig.py`)

22 bones with the names of Mixamo, plus `Root` on the ground. Heights come from the picture. The place of the hip, knee and ankle is the middle of the real leg on the mesh, and depth is measured there too. A ball joint beside the body, as on a robot, is recognised by its shape and turns as a whole. A point belongs to the arm when it lies in the tube of the measured arm. Hair below the neck follows the head, and hair that touches a sleeve is cut free from it. The edge of a skirt swings with the legs and is kept apart from the legs inside it.

The rest pose is the T. For all moves the arms first swing down until they almost touch the body. This angle is measured for each character. A fixed angle leaves a gap under the arm of a slim character and pushes the hand into the hip of a wide one.

`fbx.py` writes the FBX without any extra program: mesh, texture, skeleton, weights, bind pose and the five moves at 30 frames per second.

## 5. Game (`sprites.py`, `pack.py`, `web/`)

Sprites are drawn on the CPU from 1.5 million coloured points, 16 directions for each frame. In the game the physics body is a capsule. The sprite is a flat card that always faces the camera and shows the direction closest to the camera angle. The same moves are in the GLB, so both can be compared with key **T**.

A step length per character is stored with the sprites, so the feet do not slide.
