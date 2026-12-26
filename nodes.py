"""ComfyUI nodes. All the work is in tpose_character/, which does not need ComfyUI."""
import logging
import os
import re
import tempfile
from pathlib import Path

import comfy.model_management as mm
import folder_paths
import numpy as np
import torch
from comfy_api.latest import IO, UI
from PIL import Image

from .tpose_character import sheet
from .tpose_character.build import STYLES, build
from .tpose_character.pack import pack
from .tpose_character.sprites import CELL, sheets

Character = IO.Custom("TPOSE_CHARACTER")
log = lambda *a: logging.info("[TPose Character] " + " ".join(str(x) for x in a))


def _free_vram():
    """Move the models of earlier steps out of video memory. ComfyUI keeps them there as long as the next model just fits; on a 16 GB card
    the shape step then has too little room to work in and takes six times as long."""
    mm.unload_all_models()
    mm.soft_empty_cache()


def _tensor(images):
    return torch.from_numpy(np.stack([np.asarray(i.convert("RGB")) for i in images]).astype("f4") / 255)


def _arrays(mesh):
    """first mesh of the batch as numpy: vertices, faces, uv or None, texture or None"""
    nv = None if mesh.vertex_counts is None else int(mesh.vertex_counts[0])
    nf = None if mesh.face_counts is None else int(mesh.face_counts[0])
    get = lambda x, n=None: None if x is None else x[0][:n].detach().cpu().numpy()
    tex = get(mesh.texture)
    return get(mesh.vertices, nv).astype(float), get(mesh.faces, nf).astype(int), get(mesh.uvs, nv), None if tex is None else (np.clip(tex[..., :3], 0, 1) * 255).astype(np.uint8)


class TPoseSheet(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TPoseSheet", display_name="T-Pose Sheet (split + check)", category="3d/character",
            description="Splits one picture with front, side and back view (white background, T-pose or A-pose) and measures the joints. Stops with an explanation when the picture cannot be used.",
            inputs=[IO.Image.Input("image"), IO.String.Input("name", default="character", tooltip="Used for the file names."),
                    IO.Combo.Input("picture", options=list(sheet.PICTURES), default="smooth", optional=True, tooltip="How the sheet is drawn. smooth: soft shading, right for most pictures. low poly: visible facets of one colour each.")],
            outputs=[Character.Output(display_name="character"), IO.Image.Output(display_name="measured"), IO.String.Output(display_name="info")])

    @classmethod
    def execute(cls, image, name, picture="smooth") -> IO.NodeOutput:
        _free_vram()                                                             # whatever ran before this workflow
        folder = tempfile.mkdtemp(prefix="tpose_", dir=_temp()); im = Image.fromarray((image[0, ..., :3].cpu().numpy() * 255).round().astype(np.uint8))
        try:
            c, warn = sheet.prepare(im, folder, picture)
        except sheet.NotTPose as e:
            raise ValueError(f"This sheet cannot be used: {e}") from e
        info = "\n".join([f"arm span {c['span']:.2f} of the body height", f"skirt or wide hem: {'yes' if c['hem'] else 'no'}", *warn])
        return IO.NodeOutput({"folder": folder, "name": name}, _tensor([Image.open(f"{folder}/measured.png")]), info)


class TPoseViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TPoseViews", display_name="T-Pose Views", category="3d/character",
            description="The single views, cut out and centred: white background for Hunyuan3D-2mv, black for TRELLIS.2.",
            inputs=[Character.Input("character"), IO.Combo.Input("background", options=["white", "black"], default="white"), IO.Int.Input("size", default=1024, min=256, max=2048, step=64)],
            outputs=[IO.Image.Output(display_name=n) for n in ("front", "side", "back", "side_mirror")])

    @classmethod
    def execute(cls, character, background, size) -> IO.NodeOutput:
        return IO.NodeOutput(*(_tensor([v]) for v in sheet.cutouts(character["folder"], 255 if background == "white" else 0, size)))


class TPoseBuild(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TPoseBuildCharacter", display_name="Build Character (rig + texture + game zip)", category="3d/character", is_output_node=True,
            description="Paints the shape with the colours of the sheet, adds a humanoid skeleton with idle, walk, run, jump and sit, and writes a GLB and an FBX (Unity, Unreal, Blender). With the game zip on, it also draws 16-direction sprites and packs a three.js demo. Runs on the CPU for 2 to 4 minutes.",
            inputs=[Character.Input("character"), IO.Mesh.Input("shape", tooltip="The untextured mesh from Hunyuan3D-2mv."),
                    IO.Mesh.Input("materials", tooltip="The same shape with a TRELLIS.2 texture. Only its borders between materials are used, not its colours."),
                    IO.Int.Input("triangles", default=24000, min=2000, max=200000, step=1000), IO.Combo.Input("texture_size", options=["1024", "2048", "4096"], default="2048"),
                    IO.Boolean.Input("game_zip", default=True, tooltip="Also make sprite sheets and a playable web demo."),
                    IO.Combo.Input("style", options=list(STYLES), default=STYLES[0], optional=True, tooltip="low poly: hard edges and flat colours. 'triangles' and 'texture_size' are not used then."),
                    IO.Int.Input("low_poly_triangles", default=2500, min=500, max=20000, step=100, optional=True, tooltip="Only for the low poly style.")],
            outputs=[IO.File3DGLB.Output(display_name="character_glb"), IO.Image.Output(display_name="texture"), IO.Image.Output(display_name="sprites"), IO.String.Output(display_name="files")])

    @classmethod
    def execute(cls, character, shape, materials, triangles, texture_size, game_zip, style=STYLES[0], low_poly_triangles=2500) -> IO.NodeOutput:
        from comfy_api.latest import Types
        _free_vram()                                                             # the rest runs on the CPU: leave the card to whatever comes next
        slug = re.sub(r"[^\w-]+", "_", character["name"]).strip("_") or "character"; folder = Path(character["folder"])
        out, file, n, sub, _ = folder_paths.get_save_image_path(f"3d/{slug}/{slug}", folder_paths.get_output_directory()); target = Path(out) / f"{file}_{n:05}_.glb"
        build(folder, _arrays(shape), _arrays(materials), target, triangles, int(texture_size), slug, sprites=game_zip, log=log, style=style, low_faces=low_poly_triangles); files = [str(target), *(str(target.with_suffix(e)) for e in ('.fbx', '.jpg'))]; tex = _tensor([Image.open(folder / "texture.png")]); preview = torch.zeros(1, 64, 64, 3)
        if game_zip:
            # sprites run in this process: spawning workers would import ComfyUI again on Windows
            s = sheets(folder, workers=0, log=log); import shutil; shutil.copy(target, folder / "character.glb"); files.append(pack(folder, slug, target.with_suffix(".zip"), log))
            walk = Image.fromarray(np.concatenate([np.concatenate([s["walk"][d * CELL:(d + 1) * CELL, f * CELL:(f + 1) * CELL] for f in range(8)], 1) for d in (0, 2, 4, 8)], 0)); bg = Image.new("RGBA", walk.size, (150, 170, 190, 255)); bg.alpha_composite(walk); preview = _tensor([bg])
        return IO.NodeOutput(Types.File3D(str(target), "glb"), tex, preview, "\n".join(files), ui=UI.Saved3DModels([UI.SavedResult(target.name, sub, IO.FolderType.output)]))


def _temp():
    d = folder_paths.get_temp_directory(); os.makedirs(d, exist_ok=True); return d


NODES = [TPoseSheet, TPoseViews, TPoseBuild]
