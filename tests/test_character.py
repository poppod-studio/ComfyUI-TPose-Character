"""CPU tests on a synthetic doll: the sheet is drawn, the mesh is built from capsules, so no model output is needed."""
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent))
from tpose_character.util import surface_samples
from tpose_character import glb, sheet  # noqa: E402
from tpose_character.build import build  # noqa: E402
from tpose_character.rig import ANIMS, PARENT, pose  # noqa: E402

SKIN, HAIR, SHIRT, PANTS, SHOE = (236, 188, 150), (60, 40, 30), (40, 130, 190), (50, 60, 110), (150, 40, 40)
# parts of the doll in body heights: colour, end points, radius
PARTS = [(PANTS, (.055, .30, 0), (.055, .10, 0), .045), (SHOE, (.055, .035, -.01), (.055, .035, .04), .033), (SHIRT, (0, .33, 0), (0, .50, 0), .095), (SHIRT, (.07, .53, 0), (.26, .53, 0), .036), (SKIN, (.26, .53, 0), (.37, .53, 0), .024),
         (SKIN, (0, .58, 0), (0, .62, 0), .05), (SKIN, (0, .78, .02), (0, .80, .02), .165), (HAIR, (0, .83, -.02), (0, .825, -.02), .172)]


def _all_parts():
    for col, a, b, r in PARTS:
        yield col, a, b, r
        if a[0] or b[0]: yield col, (-a[0], *a[1:]), (-b[0], *b[1:]), r


def _view(axis, sign, size=600, arms=True):
    im = Image.new("RGB", (size, size), "white"); d = ImageDraw.Draw(im); near = lambda p: sorted(p, key=lambda t: sign * (t[1][2 - axis] + t[2][2 - axis]) * (1 if axis == 0 else -1))
    for col, a, b, r in near(_all_parts()):
        if not arms and a[1] == .53: b = (a[0] * 1.3, .36, 0)
        P = [(size / 2 + sign * p[axis] * size * .9, size * .96 - p[1] * size * .9) for p in (a, b)]; R = r * size * .9; d.line(P, fill=col, width=int(2 * R)); [d.ellipse((x - R, y - R, x + R, y + R), fill=col) for x, y in P]
    return im


def _sheet(arms=True):
    g = Image.new("RGB", (2100, 700), "white"); [g.paste(_view(ax, s, arms=arms), (50 + 700 * i, 50)) for i, (ax, s) in enumerate(((0, 1), (2, 1), (0, -1)))]; return g


def _mesh():
    """union of the capsules with marching cubes is not needed: the parts may overlap"""
    V, F, C, n = [], [], [], 0
    for col, a, b, r in _all_parts():
        a, b = np.array(a, float), np.array(b, float); u = np.linspace(0, np.pi, 25); v = np.linspace(0, 2 * np.pi, 33); U, W = np.meshgrid(u, v, indexing="ij"); s = np.stack([np.sin(U) * np.cos(W), np.cos(U), np.sin(U) * np.sin(W)], -1).reshape(-1, 3); axis = b - a
        t = np.clip(.5 + 2 * (s @ axis) / (np.linalg.norm(axis) + 1e-9), 0, 1)[:, None]; p = s * r + a + axis * t                  # points along the straight part too: colours are read at the points
        q = np.arange(24 * 33).reshape(24, 33)[:, :-1].ravel(); f = np.concatenate([np.c_[q, q + 1, q + 33], np.c_[q + 1, q + 34, q + 33]]); V.append(p); F.append(f + n); C.append(np.repeat([col], len(p), 0)); n += len(p)
    V, F, C = map(np.concatenate, (V, F, C)); pal = np.unique(C, axis=0); tex = np.repeat(np.repeat(pal[None], 8, 0), 8, 1).astype(np.uint8); i = (C[:, None] == pal).all(2).argmax(1); uv = np.c_[(i + .5) / len(pal), np.full(len(C), .5)]; return V, F, uv, tex


def test_arms_down_is_refused(tmp_path):
    with pytest.raises(sheet.NotTPose): sheet.prepare(_sheet(arms=False), tmp_path)


def test_one_view_is_refused(tmp_path):
    with pytest.raises(sheet.NotTPose): sheet.prepare(_view(0, 1), tmp_path)


def test_fbx_records_are_well_formed(tmp_path):
    """every record of the file ends where its header says, all the way down"""
    from tpose_character import fbx
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]); I = [0, 0, 0, 1]; keys = [({"Hips": I, "Head": I}, 0.), ({"Hips": [0, .1, 0, .995], "Head": I}, .1)]
    fbx.write_character(tmp_path / "a.fbx", "a", V, np.tile([0, 0, 1.], (3, 1)), V[:, :2], np.array([[0, 1, 2]]), np.array([[1, 0]] * 3), np.array([[1., 0]] * 3), ["Root", "Hips", "Head"], {"Root": None, "Hips": "Root", "Head": "Hips"}, {"Root": (0, 0, 0), "Hips": (0, .5, 0), "Head": (0, .9, 0)}, {"walk": (np.array([0, 1.]), keys)}, b"\xff\xd8picture")
    b = (tmp_path / "a.fbx").read_bytes(); names = []

    def record(at):
        end, count, size = struct.unpack_from("<III", b, at)
        if not end: return at + 13
        n = b[at + 12]; names.append(b[at + 13:at + 13 + n].decode()); p = at + 13 + n + size
        while p < end: p = record(p)
        assert p == end, names[-1]
        return end
    at = 27
    while struct.unpack_from("<I", b, at)[0]: at = record(at)
    assert names.count("Model") == 4 and names.count("AnimationStack") == 1 and names.count("Deformer") == 4
    assert names.count("AnimationCurve") == 9 and "Connections" in names


def test_moves_are_finite_and_loop():
    for a, n in ANIMS.items():
        for i in range(n): assert all(np.isfinite(v) for v in pose(a, i, n).values())
    a, b = pose("walk", 0, 8), pose("walk", 8, 8); assert all(abs(a[k] - b[k]) < 1e-6 for k in a)


def test_sheet_to_game(tmp_path):
    c, _ = sheet.prepare(_sheet(), tmp_path)
    assert .7 < c["span"] < .9 and abs(c["shoulder"][1] - .53) < .03 and c["hem"] is None
    cuts = sheet.cutouts(tmp_path, 0, 256); assert len(cuts) == 4 and cuts[0].size == (256, 256) and cuts[0].getpixel((2, 2)) == (0, 0, 0)
    m = _mesh(); out = build(tmp_path, (m[0], m[1], None, None), m, faces=4000, texture=512, samples=60000, log=lambda *a: None)
    b = open(out, "rb").read(); n = struct.unpack_from("<I", b, 12)[0]; js = json.loads(b[20:20 + n]); assert {a["name"] for a in js["animations"]} == set(ANIMS) and len(js["skins"][0]["joints"]) == len(PARENT)
    x = Path(out).with_suffix(".fbx").read_bytes(); assert x[:18] == b"Kaydara FBX Binary" and struct.unpack_from("<I", x, 23)[0] == 7400 and all(k + b"\0\1Model" in x for k in (b"Hips", b"LeftUpLeg", b"RightForeArm", b"Head"))
    assert (Path(out).stem + ".jpg").encode() in x and Path(out).with_suffix(".jpg").exists()
    V, F, uv, tex = glb.read(out); assert len(F) > 2000 and tex.shape[:2] == (512, 512)
    look = lambda p: tex[tuple((uv[np.linalg.norm(V / np.ptp(V[:, 1]) - p, axis=1).argmin()][::-1] * 511).astype(int))].astype(int)       # colours end up on the right parts
    assert np.abs(look((0, .42, .095)) - SHIRT).max() < 40 and np.abs(look((.37, .53, .0)) - SKIN).max() < 40
    from tpose_character.pack import pack
    from tpose_character.sprites import sheets
    s = sheets(tmp_path, workers=0, log=lambda *a: None); assert s["walk"].shape == (16 * 256, 8 * 256, 4) and s["walk"][:256, :256, 3].max() == 255
    names = zipfile.ZipFile(pack(tmp_path, "Doll", log=lambda *a: None)).namelist(); assert {"doll/index.html", "doll/game.js", "doll/character.js", "doll/character-3d.js", "doll/character.glb"} <= set(names)


def test_hair_tip_behind_an_arm_stays_hair():
    """a small tip that shows below the arm touches only the sleeve and the background; it used to become sleeve"""
    a = np.full((sheet.SIZE, sheet.SIZE, 3), 255, np.uint8); hair, cloth = (120, 60, 45), (90, 150, 110)
    a[200:700, 500:1030] = hair; a[600:1400, 600:930] = cloth; a[600:750, 200:1330] = cloth; a[750:806, 520:552] = hair
    shade = np.random.default_rng(1).normal(0, 9, (sheet.SIZE // 16,) * 2).repeat(16, 0).repeat(16, 1)[..., None]; a = np.where(a.min(2, keepdims=True) < 255, np.clip(a + shade, 0, 250), 255).astype(np.uint8)
    classes, _, _ = sheet.segment({k: a.copy() for k in ('front', 'side', 'back')}); f = classes['front']
    assert f[776, 536] == f[400, 760] != f[1000, 760]


@pytest.mark.parametrize("kind", [bool, np.uint8])
def test_eye_marks_are_the_points_on_the_eye(kind):
    """a 0/1 picture must select points, not be read as point numbers 0 and 1"""
    from types import SimpleNamespace
    from tpose_character.paint import Painter
    y, x = np.mgrid[0:40, 0:40]
    p = np.c_[x.ravel() / 40, y.ravel() / 40, np.zeros(1600)]
    eye = np.zeros((40, 40), kind)
    eye[20:30, 10:20] = 1
    me = SimpleNamespace(project=lambda p, n: ([("front", y.ravel(), x.ravel(), np.ones(1600))],), detail={"front": eye}, rig=SimpleNamespace(neck=0.1))
    tree = Painter._marks(me, p, None)
    assert tree.n == 100 and np.allclose(tree.mins, [0.25, 0.5, 0]) and np.allclose(tree.maxes, [0.475, 0.725, 0])


def test_low_poly(tmp_path):
    """few triangles with hard edges, a closed surface, and every part in its own flat colour"""
    sheet.prepare(_sheet(), tmp_path); m = _mesh(); out = build(tmp_path, (m[0], m[1], None, None), m, samples=60000, log=lambda *a: None, style="low poly", low_faces=1200)
    V, F, uv, tex = glb.read(out); assert 900 < len(F) <= 1200 and len(V) == 3 * len(F)
    _, w = np.unique(np.round(V, 5), axis=0, return_inverse=True); f = w.reshape(-1)[F]; e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); assert (np.unique(e, axis=0, return_counts=True)[1] % 2 == 0).mean() > .99
    i, b = surface_samples(V, F, 40000, 0); on = lambda x: (x[F[i]] * b[..., None]).sum(1); q = on(V) / np.ptp(V[:, 1]); k = on(uv) * len(tex); look = lambda p: tex[tuple(k[np.linalg.norm(q - p, axis=1).argmin()][::-1].astype(int))].astype(int)
    for p, col in (((0, .42, .095), SHIRT), ((.35, .53, .02), SKIN), ((.055, .2, .045), PANTS), ((0, .95, -.1), HAIR)): assert np.abs(look(p) - col).max() < 40, p
    from tpose_character.sprites import sheets
    s = sheets(tmp_path, moves=["walk"], workers=0, log=lambda *a: None); assert s["walk"][:256, :256, 3].max() == 255


def test_unknown_style_is_refused(tmp_path):
    with pytest.raises(ValueError, match="style"): build(tmp_path, None, None, style="cubist")
