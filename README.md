# ComfyUI-TPose-Character

**One picture of a character in T-pose (front, side, back) → a rigged, animated, textured game character in ComfyUI.**

[ภาษาไทย](README.th.md)

![five sheets and the finished characters](docs/images/hero.jpg)

You get, from one queue:

- `character.glb`: about 24 000 triangles, one 2048 texture, a humanoid skeleton, clips `idle` `walk` `run` `jump` `sit`
- `character.fbx`: the same character for Unity, Unreal and Blender, with the bone names of Mixamo
- sprite sheets of every move from 16 directions
- a zip with a small three.js game: unzip, double-click `index.html`, walk around. Key **T** switches between sprite and 3D.

## The picture

The nodes check the picture first and stop with an explanation if it cannot work.

- Front, side and back view in **one** picture, on a **white** background, same height, not touching each other
- **T-pose**: arms straight out to the sides, legs slightly apart. An A-pose (arms slanting down, clear of the body) also works: the arms are raised to the T
- The side view may look to the right or to the left. Right is tested more
- Best results: even light, no props in the hands, long hair **not** lying on the arms

![what the picture must look like](docs/images/sheet_guide.jpg)

**[Prompts to copy, eight examples with their results, and the most common mistakes](docs/picture.md)**

## Install

1. ComfyUI **0.48+** and a GPU with 16 GB (tested on an AMD RX 7800 XT, Windows; NVIDIA and Linux are untested).
2. Clone both packs into `ComfyUI/custom_nodes`. The second one paints TRELLIS.2 textures on any mesh.
   ```bash
   git clone https://github.com/poppod-studio/ComfyUI-TPose-Character
   git clone https://github.com/poppod-studio/ComfyUI-Hunyuan-Trellis2-ROCm
   pip install -r ComfyUI-TPose-Character/requirements.txt
   ```
   Use the Python of ComfyUI for `pip`. Then restart ComfyUI.
3. Download the models:

| File | Folder in `models/` | From |
|---|---|---|
| `hunyuan3d-dit-v2-mv.safetensors` | `checkpoints/` | [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/main/hunyuan3d-dit-v2-mv): download `model.fp16.safetensors` and rename it |
| `trellis_2_int8_convrot.safetensors` | `diffusion_models/` | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors) |
| `trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` | `vae/` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/tree/main/vae) |
| `shape_enc_next_dc_f16c32_fp16.safetensors` | `vae/` | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B/resolve/main/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors) |
| `dino_v3_L_naf_fp32.safetensors` | `clip_vision/` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors) |

> **Licence:** Hunyuan3D-2mv may not be used, and its results may not be used or shown, in the **EU, the UK and South Korea**. See [Licences](#licences) before you publish a character.

## Use

Load `example_workflows/tpose_sheet_to_character.json`, choose your picture, type a name, queue.

![the workflow](docs/images/workflow.png)

| Step | Node | Time on an RX 7800 XT |
|---|---|---|
| 1. Split the sheet, check the pose, measure the joints | **T-Pose Sheet** | 16 s |
| 2. Shape from three views | Hunyuan3D-2mv | 2.6 min |
| 3. Material map | TRELLIS.2 | 2.2 min |
| 4. Colours, skeleton, moves, sprites, zip (CPU) | **Build Character** | 2.4 min |

Several characters can wait in the queue: the nodes clear the video memory between them, so each takes the same time.

The files are in `output/3d/<name>/`. Look at **measured** first: the red dots must sit on shoulders, elbows, wrists, hips, knees and ankles.

## Low-poly style (optional)

![the same characters in the low-poly style](docs/images/lowpoly.jpg)

Set **style** on *Build Character* to `low poly`. The default `smooth` is unchanged. You get the same files, skeleton and moves, but the character has about 2 500 triangles, hard edges and one flat colour per material. Only eyes, brows, mouth and prints keep a piece of the picture.

**low_poly_triangles** sets the number. Fewer triangles look more angular: 1 200 has clear facets, 5 000 is almost smooth. Without ComfyUI: `python -m tpose_character build … --low-poly 2500`.

**Is your sheet itself drawn in low poly**, with visible facets? Then also set **picture** on *T-Pose Sheet* to `low poly` (`check … --picture "low poly"`). The picture is then read facet by facet: goggles, trims and dyed strands stay parts of their own, and light and dark facets are not taken for shadows. For every other kind of picture leave it on `smooth`.

![low-poly sheets and the finished characters](docs/images/lowpoly_sheets.jpg)

| Your sheet | **picture** | **style** |
|---|---|---|
| soft shading, 3D toy, cartoon | `smooth` | `smooth` or `low poly` |
| low poly with facets | `low poly` | `low poly` or `smooth` |

## Use the character elsewhere

The FBX has 22 bones with the Mixamo names (`Hips`, `Spine`, `LeftArm`, `LeftUpLeg`, …) plus a `Root` on the ground. It rests in the T-pose with no rotation on any bone, faces +Z and is 1 m tall. The texture and the five moves are inside the file; Unity wants the texture beside it as well, that is the `.jpg` with the same name.

| Program | What to do |
|---|---|
| Unity | Put the `.fbx` **and the `.jpg`** in the same folder of `Assets`, choose **Rig → Animation Type → Humanoid** and press **Apply**. Any humanoid clip then plays on it, and its own clips play on other humanoids. For a taller figure change **Scale Factor**. |
| Blender | **File → Import → FBX**. Each move is an action. |
| Unreal | Import as a skeletal mesh and retarget with an IK Rig (not tested). |
| Mixamo | Upload the FBX (not tested). |

Fingers have no bones, so the hand moves as one piece.

Without ComfyUI you can run steps 1 and 4 on their own: `python -m tpose_character --help`.

## How it works

- **Hidden places follow the surface.** Under the chin, behind an ear or inside a collar no picture shows the material clearly. There the known materials spread along the mesh and stop at folds.
- **Colours come from your picture**, not from a model. TRELLIS.2 only tells where one material ends and the next begins, so a sleeve that sits a little lower on the mesh than in the picture does not put cloth on the hand.
- **The joints are measured**: heights in the picture, depth and the middle of the legs on the mesh itself. The weights follow the measured arm, legs, skirt and hair.
- **The arms hang as far down as the body allows.** The angle is found per character, so there is no gap under the arm and no hand inside the hip.

More: [docs/how-it-works.md](docs/how-it-works.md)

## Limits

- Tested on nine characters: child proportions, adults, a robot, long hair, a skirt and three low-poly sheets, one of them in A-pose. Clothes, colours and proportions far from these may need a second try with a clearer picture.
- What no view shows (under long hair, inside a skirt, the inner arm) is filled in from its surroundings.
- The side view is used for both sides: a bag or a scar on one side appears on both. When front and back show a clear difference between left and right, such as hair over one shoulder, the unseen side is painted from front and back instead.
- Hands have no finger joints and faces do not move.
- A skirt swings with the legs. There is no cloth simulation.

## Licences

The code is GPL-3.0, like ComfyUI. Models are downloaded by you and have their own terms, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The strictest is Hunyuan3D-2mv (Tencent Hunyuan 3D 2.0 Community License). This is a summary, not legal advice:

- not valid in the EU, the UK and South Korea, for the model **and for what it generates**
- products with more than 1 million monthly users need a separate licence from Tencent
- results may not be used to improve other AI models

You also need the rights to the picture you start from.
