"""Build the example workflow (UI .json for the ComfyUI editor + API .json for /prompt) from node schemas.

usage:
  python tools/build_workflows.py --object-info http://127.0.0.1:8188     # read schemas from a running ComfyUI
  python tools/build_workflows.py                                          # use tools/object_info_slim.json

Writes example_workflows/tpose_sheet_to_character.json (editor) and example_workflows/api/... (API).
Building from schemas (instead of hand-editing JSON) keeps widget order and defaults in step with ComfyUI.
"""
import argparse
import json
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAME = "tpose_sheet_to_character"
SLIM = os.path.join(HERE, "object_info_slim.json")

def build(image="tpose_sheet.jpg"):
    G, N = [], []

    def n(k, c, pos, lit=None, lk=None):
        N.append((k, c, pos, lit or {}, lk or {}))

    G.append(("1. T-pose sheet: front, side, back on white. Stops here when the picture cannot be used", -40, -40, 1800, 560, "#3f789e"))
    n("load", "LoadImage", [0, 40], {"image": image})
    n("sheet", "TPoseSheet", [360, 40], {"name": "character", "picture": "smooth"}, {"image": ("load", 0)})
    n("measured", "PreviewImage", [720, 40], {}, {"images": ("sheet", 1)})
    n("info", "PreviewAny", [1080, 40], {}, {"source": ("sheet", 2)})
    n("white", "TPoseViews", [360, 260], {"background": "white"}, {"character": ("sheet", 0)})
    n("black", "TPoseViews", [1440, 260], {"background": "black"}, {"character": ("sheet", 0)})

    G.append(("2. Shape: Hunyuan3D-2mv from three views", -40, 580, 2540, 560, "#8a5a9e"))
    n("hy", "ImageOnlyCheckpointLoader", [0, 640], {"ckpt_name": "hunyuan3d-dit-v2-mv.safetensors"})
    n("hy_ms", "ModelSamplingAuraFlow", [360, 640], {"shift": 1.0}, {"model": ("hy", 0)})
    for i, v in enumerate(("front", "side", "back")):
        n("cv_" + v, "CLIPVisionEncode", [360, 760 + 120 * i], {"crop": "center"}, {"clip_vision": ("hy", 1), "image": ("white", i)})
    n("hy_cond", "Hunyuan3Dv2ConditioningMultiView", [720, 760], {}, {"front": ("cv_front", 0), "right": ("cv_side", 0), "back": ("cv_back", 0)})
    n("hy_lat", "EmptyLatentHunyuan3Dv2", [720, 940], {"resolution": 3072, "batch_size": 1})
    n("hy_ks", "KSampler", [1060, 640], {"seed": 42, "steps": 30, "cfg": 5.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0},
      {"model": ("hy_ms", 0), "positive": ("hy_cond", 0), "negative": ("hy_cond", 1), "latent_image": ("hy_lat", 0)})
    n("hy_vae", "VAEDecodeHunyuan3D", [1420, 640], {"num_chunks": 8000, "octree_resolution": 288}, {"samples": ("hy_ks", 0), "vae": ("hy", 2)})
    n("hy_mesh", "VoxelToMesh", [1780, 640], {"algorithm": "surface net", "threshold": 0.6}, {"voxel": ("hy_vae", 0)})
    n("shape", "DecimateMesh", [2140, 640], {"target_face_count": 150000, "placement_mode": "midpoint"}, {"mesh": ("hy_mesh", 0)})

    G.append(("3. Material map: TRELLIS.2 paints the shape; only its borders between materials are used", -40, 1200, 3260, 760, "#9e7a3f"))
    n("dino", "CLIPVisionLoader", [0, 1260], {"clip_name": "dino_v3_L_naf_fp32.safetensors"})
    for i, v in enumerate(("front", "side", "back", "mirror")):
        n("tc_" + v, "Trellis2Conditioning", [360, 1260 + 130 * i], {}, {"clip_vision_model": ("dino", 0), "image": ("black", i)})
    n("c1", "ConditioningCombine", [720, 1260], {}, {"conditioning_1": ("tc_front", 0), "conditioning_2": ("tc_back", 0)})
    n("c2", "ConditioningCombine", [720, 1390], {}, {"conditioning_1": ("tc_side", 0), "conditioning_2": ("tc_mirror", 0)})
    n("c3", "ConditioningCombine", [720, 1520], {}, {"conditioning_1": ("c1", 0), "conditioning_2": ("c2", 0)})
    n("svae", "VAELoader", [0, 1400], {"vae_name": "trellis_2_shape_vae_bf16.safetensors"})
    n("tvae", "VAELoader", [0, 1520], {"vae_name": "trellis_2_texture_vae_bf16.safetensors"})
    n("unet", "UNETLoader", [0, 1640], {"unet_name": "trellis_2_int8_convrot.safetensors", "weight_dtype": "default"})
    n("attn", "ModelAttentionBackend", [0, 1780], {"attention": "comfy kitchen attention"}, {"model": ("unet", 0)})
    n("enc", "Trellis2EncodeMesh", [1060, 1260], {"encoder_name": "shape_enc_next_dc_f16c32_fp16.safetensors", "resolution": "1024", "boundary_weight": 0.2, "regularization_weight": 0.01}, {"mesh": ("shape", 0)})
    n("recon", "VaeDecodeShapeTrellis", [1420, 1260], {}, {"samples": ("enc", 0), "vae": ("svae", 0)})
    n("stage", "Trellis2TextureStage", [1060, 1520], {}, {"positive": ("c3", 0), "negative": ("tc_front", 1), "shape_latent": ("enc", 0)})
    n("t_ks", "KSampler", [1420, 1520], {"seed": 43, "steps": 12, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0},
      {"model": ("attn", 0), "positive": ("stage", 0), "negative": ("stage", 1), "latent_image": ("stage", 2)})
    n("t_dec", "VaeDecodeTextureTrellis", [1780, 1520], {}, {"samples": ("t_ks", 0), "vae": ("tvae", 0), "shape_subdivides": ("recon", 1)})
    n("sn", "MeshSmoothNormals", [1780, 1260], {"crease_angle": 180.0}, {"mesh": ("enc", 1)})
    n("uv", "UnwrapMesh", [2140, 1260], {"segmenter": "pec", "resolution": 2048, "padding": 1, "weld_distance": 0.0001}, {"mesh": ("sn", 0)})
    n("bake", "BakeTextureFromVoxel", [2140, 1520], {"texture_size": 2048}, {"mesh": ("uv", 0), "voxel_colors": ("t_dec", 0), "reference_mesh": ("recon", 0)})
    n("apply", "ApplyTextureToMesh", [2500, 1260], {}, {"mesh": ("uv", 0), "base_color": ("bake", 0)})
    n("undo", "ApplyMeshTransform", [2860, 1260], {"invert": True}, {"mesh": ("apply", 0), "transform": ("enc", 2)})

    G.append(("4. Character: colours of the sheet, skeleton, five moves, sprites, game zip (CPU)", -40, 2020, 1800, 640, "#3f9e5a"))
    n("build", "TPoseBuildCharacter", [0, 2080], {"triangles": 24000, "texture_size": "2048", "game_zip": True, "style": "smooth", "low_poly_triangles": 2500}, {"character": ("sheet", 0), "shape": ("shape", 0), "materials": ("undo", 0)})
    n("files", "PreviewAny", [0, 2440], {}, {"source": ("build", 3)})
    n("tex", "PreviewImage", [720, 2080], {}, {"images": ("build", 1)})
    n("spr", "PreviewImage", [1080, 2080], {}, {"images": ("build", 2)})
    return G, N


WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR"}


def is_widget(spec):
    t = spec[0]
    return isinstance(t, list) or t in WIDGET_TYPES or (isinstance(t, str) and t.startswith("COMFY_DYNAMICCOMBO"))


def to_json(oi, G, N):
    ids = {k: i + 1 for i, (k, *_) in enumerate(N)}
    ui_nodes, links, api = {}, [], {}
    for k, c, pos, lit, lk in N:
        sp = oi[c]
        io = sp.get("input_order", {})
        inp = {**(sp["input"].get("required") or {}), **(sp["input"].get("optional") or {})}
        names = (io.get("required") or []) + (io.get("optional") or [])
        inputs, wv, ain = [], [], {}
        for nm in names:
            s = inp[nm]
            meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            if is_widget(s) and nm not in lk:
                opts = s[0] if isinstance(s[0], list) else meta.get("options")
                if nm in lit:
                    val = lit[nm]
                elif "default" in meta:
                    val = meta["default"]
                elif opts and not isinstance(opts[0], dict):
                    val = opts[0]
                else:
                    raise SystemExit(f"{k}.{nm}: no value and no default")
                wv.append(val)
                ain[nm] = val
                if meta.get("control_after_generate"):
                    wv.append("fixed")
                if meta.get("image_upload"):
                    wv.append("image")
            elif nm in lk:
                src, slot = lk[nm]
                ain[nm] = [str(ids[src]), slot]
                inputs.append({"name": nm, "type": s[0] if isinstance(s[0], str) else "COMBO", "link": None})
            else:
                if nm in (io.get("required") or []):
                    raise SystemExit(f"unlinked required input {k}.{nm}")
                inputs.append({"name": nm, "type": s[0] if isinstance(s[0], str) else "COMBO", "link": None})
        outs = [{"name": nm, "type": t, "links": [], "slot_index": i}
                for i, (t, nm) in enumerate(zip(sp["output"], sp.get("output_name", sp["output"])))]
        ui_nodes[k] = {"id": ids[k], "type": c, "pos": pos, "size": [320, max(70, 56 + 26 * len(wv) + 22 * len(inputs))],
                       "flags": {}, "order": ids[k], "mode": 0, "inputs": inputs, "outputs": outs,
                       "properties": {"Node name for S&R": c}, "widgets_values": wv}
        api[str(ids[k])] = {"class_type": c, "inputs": ain, "_meta": {"title": c}}
    lid = 1
    for k, c, pos, lit, lk in N:
        dst = ui_nodes[k]
        for nm, (src, slot) in lk.items():
            s = ui_nodes[src]
            di = next(i for i, x in enumerate(dst["inputs"]) if x["name"] == nm)
            dst["inputs"][di]["link"] = lid
            s["outputs"][slot]["links"].append(lid)
            links.append([lid, s["id"], slot, dst["id"], di, s["outputs"][slot]["type"]])
            lid += 1
    wf = {"last_node_id": len(N), "last_link_id": lid - 1, "nodes": list(ui_nodes.values()), "links": links,
          "groups": [{"id": i + 1, "title": t, "bounding": [x, y, w, h], "color": col, "font_size": 24, "flags": {}}
                     for i, (t, x, y, w, h, col) in enumerate(G)],
          "config": {}, "extra": {"ds": {"scale": 0.45, "offset": [200, 150]}}, "version": 0.4}
    return wf, api


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-info", default=SLIM, help="ComfyUI base URL or object_info .json file (default: tools/object_info_slim.json)")
    src = ap.parse_args().object_info
    oi = json.load(urllib.request.urlopen(src.rstrip("/") + "/object_info", timeout=60) if src.startswith("http") else open(src))
    G, N = build()
    wf, api = to_json(oi, G, N)
    os.makedirs(os.path.join(ROOT, "example_workflows", "api"), exist_ok=True)
    json.dump(wf, open(os.path.join(ROOT, "example_workflows", NAME + ".json"), "w"), indent=1)
    json.dump(api, open(os.path.join(ROOT, "example_workflows", "api", NAME + ".json"), "w"), indent=1)
    print(f"{NAME}: {len(N)} nodes")
    if src != SLIM:  # keep a small schema snapshot so the workflow can be rebuilt offline
        slim = {c: oi[c] for c in sorted({c for _, c, *_ in N})}
        used = {v for *_, lit, _ in N for v in lit.values() if isinstance(v, str)}
        for sp in slim.values():
            for group in ("required", "optional"):
                for d in (sp["input"].get(group) or {}).values():
                    opts = d[0] if isinstance(d[0], list) else (d[1].get("options") if len(d) > 1 else None)
                    if opts and any(isinstance(o, str) and re.search(r"\.\w{3,11}$", o) for o in opts):
                        opts[:] = [o for o in opts if o in used] or sorted(used & {lit.get(k) for *_, lit, _ in N for k in lit if k == "image"})      # file lists of this computer do not belong in the repo
        json.dump(slim, open(SLIM, "w"), indent=1)


if __name__ == "__main__":
    main()
