"""Step 1. A 3-view T-pose sheet -> three aligned views, a map of the materials in them, and the body proportions.
Nothing here knows about a particular outfit: materials are found by clustering the colours of this sheet."""
import json
from itertools import product
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from . import apose
from .util import lab, blur

SIZE = 1536          # every view is stored as SIZE x SIZE pixels
MIN_SPAN = .62       # arm span / body height below this is not a T-pose
VIEWS = ('front', 'side', 'back')
PICTURES = {'smooth': dict(merge=15.), 'low poly': dict(merge=9., max_materials=18, facets=True)}      # how near two colours of one material are. In a low-poly picture every facet has one colour, so dark brown, black and grey can be told apart


class NotTPose(ValueError):
    """The picture cannot be used; the message says what to change."""


def figure_mask(a):
    """Character pixels on a plain light background. Soft floor shadows are left out, white shoes with a sharp edge are kept."""
    a = a.astype(int); mx, mn = a.max(2), a.min(2)
    solid = ndi.binary_opening(ndi.binary_fill_holes((mx - mn > 28) | (mx < 150)), iterations=2)
    bg = np.median(np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3)]), 0)
    d = ndi.uniform_filter(np.abs(a - bg).max(2).astype(float), 3); loose = ndi.binary_fill_holes(d > 14) & ~solid
    edge = ndi.maximum_filter(d, 7) - ndi.minimum_filter(d, 7)                                   # sharp border = part of the drawing
    lb, n = ndi.label(ndi.binary_opening(loose, iterations=2))
    if n:
        near = ndi.binary_dilation(solid, iterations=4); rim = (lb > 0) & ndi.binary_dilation(d <= 14, iterations=2)
        idx = np.arange(1, n + 1); touch = ndi.maximum(near, lb, idx) > 0
        sharp = ndi.mean(np.where(rim, edge, 0), lb, idx) / np.maximum(1e-6, ndi.mean(rim.astype(float), lb, idx))
        solid |= np.isin(lb, idx[touch & (sharp > 34)])
    solid = ndi.binary_opening(ndi.binary_fill_holes(solid), iterations=2)
    d6 = d > 6; lb, n = ndi.label(ndi.binary_opening(d6 & ~solid, iterations=2))                  # white cloth: hardly darker than the ground where the light falls on it, but clearly in its folds, and it ends abruptly
    if n:
        rim = ndi.binary_dilation(~d6, iterations=3) & (lb > 0); edge = ndi.maximum_filter(d, 9) - ndi.minimum_filter(d, 9); near = ndi.binary_dilation(solid, iterations=4); size = np.bincount(lb.ravel())
        for i in np.where(size[1:] > .002 * solid.sum())[0] + 1:
            m = lb == i
            if near[m].any() and np.median(d[m]) > 20 and np.median(edge[m & rim]) > 15: solid |= ndi.binary_dilation(m, iterations=2) & d6
        solid = ndi.binary_opening(ndi.binary_fill_holes(solid), iterations=2)
    return solid


def split(image):
    """Cut the sheet into front, side, back. Returns {view: rgb array}, [warnings]."""
    a = np.asarray(image.convert('RGB')); fg = figure_mask(a); lb, n = ndi.label(ndi.binary_dilation(fg, iterations=3))
    if not n: raise NotTPose('no character found; use a plain white background')
    size = ndi.sum(fg, lb, range(1, n + 1)); big = [i + 1 for i in np.argsort(-size)[:3] if size[i] > .2 * size.max()]
    if len(big) != 3:
        raise NotTPose(f'found {len(big)} separate figures, need 3 (front, side, back) that do not touch each other')
    parts = sorted(((ndi.find_objects(((lb == i) & fg).astype(int))[0], i) for i in big), key=lambda s: s[0][1].start)
    hs = [s[0].stop - s[0].start for s, _ in parts]; H = max(hs); warn = []
    if min(hs) / H < .97: warn.append(f'the 3 figures differ in height: {hs} px')
    ws = [s[1].stop - s[1].start for s, _ in parts]; edge = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    if ws[1] > max(.62 * ws[0], .5 * hs[1]): warn.append('the middle figure is wide for a side view: it must be a strict profile, with the near arm pointing at the camera')
    if np.percentile(edge.min(1), 20) < 244: warn.append('the background is not pure white: a rim of it can stay around the character')
    S = int(max(H * 1.12, 1.06 * max(s[1].stop - s[1].start for s, _ in parts))); out = {}
    for name, (s, li) in zip(VIEWS, parts):
        y0 = s[0].stop + int(H * .06) - S; x0 = (s[1].start + s[1].stop) // 2 - S // 2
        own = ndi.binary_dilation(lb == li, iterations=14); c = np.full((S, S, 3), 255, np.uint8)
        Y0, Y1 = max(y0, 0), min(y0 + S, a.shape[0]); X0, X1 = max(x0, 0), min(x0 + S, a.shape[1])
        c[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = np.where(own[Y0:Y1, X0:X1, None], a[Y0:Y1, X0:X1], 255)
        out[name] = np.asarray(Image.fromarray(c).resize((SIZE, SIZE), Image.LANCZOS))
    return out, warn


# ---------------------------------------------------------------- materials
LW = .6                                                                    # lightness counts less than hue: shading is not a material


def _neighbour(lb, i, box, cls, C, own, longest):
    """class around component i (the most similar one with a good part of the border, or the one with the longest border), and how much of the border is background"""
    s = tuple(slice(max(0, b.start - 2), b.stop + 2) for b in box); me = lb[s] == i
    ring = ndi.binary_dilation(me, iterations=2) & ~me; v = cls[s][ring]; bg = (v < 0).mean() if len(v) else 1.
    v = v[v >= 0]
    if not len(v): return None, bg, 0
    n = np.bincount(v, minlength=len(C)); ok = np.where(n >= .15 * n.sum())[0]; t = int(n.argmax() if longest else ok[np.linalg.norm(C[ok] - C[own], axis=1).argmin()]); return t, bg, n[t] / n.sum()


def _hue(a, b):
    """angle between the hues of two Lab colours in degrees (0 when both are nearly grey, 90 when only one is)"""
    a, b = a[1:], b[1:]; na, nb = np.linalg.norm(a), np.linalg.norm(b); return (90. if max(na, nb) > 12 else 0.) if min(na, nb) < 7 else float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def _join_shades(out, feat, C, det):
    """Two classes are light and shadow of one material when they have the same hue, most of their common border is a soft gradient,
    and one of them is much smaller (a jacket next to skin of a similar colour is not)."""
    near = {k: ndi.binary_dilation(d, iterations=8) for k, d in det.items()}
    while True:
        J = {}; size = np.zeros(len(C)); med = np.array([np.median(x, 0) if len(x) else C[c] for c, x in enumerate(np.concatenate([feat[k][out[k] == c] for k in out]) for c in range(len(C)))])
        for k, v in out.items():
            size += np.bincount(v[v >= 0], minlength=len(C))
            for ax in (0, 1):
                c, g = np.moveaxis(v, ax, 0), np.moveaxis(feat[k], ax, 0); a, b = c[3:-4], c[4:-3]; r, q = np.where((a != b) & (a >= 0) & (b >= 0) & ~np.moveaxis(near[k], ax, 0)[3:-4]); t = np.linalg.norm(g[r + 1, q] - g[r + 6, q], axis=1); lo, hi = np.minimum(a, b)[r, q], np.maximum(a, b)[r, q]
                for u, w in {(int(x), int(y)) for x, y in zip(lo, hi)}: J.setdefault((u, w), []).append(t[(lo == u) & (hi == w)])
        best = None
        for (u, w), t in J.items():
            t = np.concatenate(t) / max(np.linalg.norm(med[u] - med[w]), 6); m = np.median(t)
            if len(t) > 150 and min(np.linalg.norm(med[u][1:]), np.linalg.norm(med[w][1:])) > 9 and _hue(med[u], med[w]) < 12 and m < .42 and (t > .7).mean() < .4 and min(size[u], size[w]) < .4 * max(size[u], size[w]) and (best is None or m < best[0]): best = (m, u, w)
        if best is None: return out
        _, u, w = best; keep, drop = (u, w) if size[u] >= size[w] else (w, u); out = {k: np.where(v == drop, keep, v).astype(np.int8) for k, v in out.items()}


def _shadow_of(lb, i, box, cls, f, C):
    """class of the neighbour that component i fades into. Light and shadow of one material meet in a soft gradient; between two
    materials the colour jumps within a few pixels."""
    s = tuple(slice(max(0, b.start - 6), b.stop + 6) for b in box); me, k, g = lb[s] == i, cls[s], f[s]; found = {}
    own = g[me].mean(0)
    for ax in (0, 1):
        m, c, v = (np.moveaxis(x, ax, 0) for x in (me, k, g))
        if len(m) < 8: continue
        for a, b, d in ((m[3:-4], c[4:-3], v), (m[4:-3], c[3:-4], v)):
            r, q = np.where(a & (b >= 0) & ~(m[4:-3] & m[3:-4])); t = np.linalg.norm(d[r + 1, q] - d[r + 6, q], axis=1)
            for y in np.unique(b[r, q]): found.setdefault(int(y), []).append(t[b[r, q] == y])
    best = None; total = sum(len(x) for v in found.values() for x in v)
    for y, t in found.items():
        t = np.concatenate(t); n = k == y; D = np.linalg.norm(own - (g[n & ndi.binary_dilation(me, iterations=6)].mean(0) if n.any() else C[y])); D = max(D, .6 * np.linalg.norm(own - C[y]), 6)
        if len(t) > .2 * total and np.median(t) < .42 * D and _hue(own, C[y]) < 28 and (best is None or len(t) > best[1]): best = (y, len(t))
    return best[0] if best else None


def segment(views, max_materials=14, merge=15., facets=False):
    """One shared palette for the 3 views -> {view: int8 class map, -1 = background}, palette (Lab, lightness scaled).
    Small details (eyes, buttons, prints) become part of the material around them, so they are painted together with it. facets: a flat-coloured picture has no soft shadows to join, so only specks and dark marks (eyes, brows) are joined."""
    half = {k: np.stack([ndi.median_filter(np.asarray(Image.fromarray(v).resize((SIZE // 2,) * 2, Image.BOX))[..., i], 7) for i in range(3)], -1) for k, v in views.items()}
    fg = {k: ndi.binary_erosion(figure_mask(v)[::2, ::2], iterations=1) for k, v in views.items()}
    feat = {k: lab(h) * [LW, 1, 1] for k, h in half.items()}; g = np.random.default_rng(0)
    X = np.concatenate([feat[k][ndi.binary_erosion(fg[k], iterations=3)] for k in views]); X = X[g.choice(len(X), min(len(X), 30000), replace=False)]
    C = X[[0]]
    for _ in range(max_materials - 1):
        d = ((X[:, None] - C) ** 2).sum(2).min(1); C = np.concatenate([C, X[[g.choice(len(X), p=d / d.sum())]]])
    for _ in range(25):
        l = ((X[:, None] - C) ** 2).sum(2).argmin(1); C = np.array([X[l == j].mean(0) if (l == j).any() else C[j] for j in range(len(C))])
    n = np.bincount(l, minlength=len(C)).astype(float); C, n = C[n > 0], n[n > 0]
    while len(C) > 2:                                                       # join shades of the same material
        D = np.linalg.norm(C[:, None] - C, axis=2) + 1e9 * np.eye(len(C)); i, j = np.unravel_index(D.argmin(), D.shape)
        if D[i, j] > merge: break
        C[i] = (C[i] * n[i] + C[j] * n[j]) / (n[i] + n[j]); n[i] += n[j]; C, n = np.delete(C, j, 0), np.delete(n, j)
    out = {}; det = {}; first = {}; orig = {}
    for k in views:
        cls = np.where(fg[k], ((feat[k][..., None, :] - C) ** 2).sum(-1).argmin(-1), -1).astype(np.int8)
        first[k] = cls; orig[k] = cls.copy()
    for k in views:
        cls = first[k]; area = fg[k].sum(); detail = np.zeros(cls.shape, bool); moved = np.zeros(cls.shape, bool)
        for limit, enclosed in ((.0006, False), (.004, True)) if facets else ((.0015, False), (.004, False), (.02, None), (.05, None), (.09, None), (.012, True), (.03, True), (.045, True)):
            for c in range(len(C)):
                lb, m = ndi.label(cls == c)
                if not m: continue
                size = np.bincount(lb.ravel()); boxes = ndi.find_objects(lb)
                for i in np.where(size[1:] < limit * area)[0] + 1:
                    if enclosed is None:
                        t = _shadow_of(lb, i, boxes[i - 1], cls, feat[k], C)
                        if t is not None: cls[boxes[i - 1]][lb[boxes[i - 1]] == i] = t
                        continue
                    t, bg, share = _neighbour(lb, i, boxes[i - 1], cls, C, c, enclosed)
                    if not enclosed and t is not None and _hue(C[c], C[t]) > 28 and bg > .5 and ndi.distance_transform_edt(np.pad(lb[boxes[i - 1]] == i, 1)).max() > 4: continue      # a hair tip behind an arm stands against the background: not a speck of the sleeve
                    if facets and enclosed and (t is None or share < .8 or C[c][0] > C[t][0] - 8 * LW): continue                 # a buckle or a pocket is a part, only an eye or a brow is a mark
                    if t is not None and (not enclosed or bg < .05):
                        s = boxes[i - 1]; me = lb[s] == i; cls[s][me] = t; share = share > .85; moved[s][me] |= share
                        if share and np.linalg.norm(C[t] - C[c]) > 22: detail[s][me] = 1            # an eye, a button, a print
                        lb[s][me] = 0
        out[k] = cls; det[k] = detail; orig[k] = np.where(moved, orig[k], -1)
    if not facets: out = _join_shades(out, feat, C, det)
    det = {k: det[k] | ((orig[k] >= 0) & (np.linalg.norm(C[orig[k]] - C[out[k]], axis=2) > 22)) for k in out}; big = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1); out, det = ({k: big(v) for k, v in d.items()} for d in (out, det))
    keep = sorted({int(c) for v in out.values() for c in np.unique(v) if c >= 0}); new = np.full(len(C) + 1, -1); new[keep] = np.arange(len(keep))
    return {k: new[v].astype(np.int8) for k, v in out.items()}, C[keep], det


# ---------------------------------------------------------------- proportions
def hair_classes(cls, m, t, b, pal, facets=False):
    """classes of the hair: the one on top of the head plus its lights and shadows. Empty when the same colour is on the arms
    as well (then it is no hair but e.g. a robot shell)"""
    h = b - t; top = cls[t:t + int((.04 if facets else .10) * h)]; top = top[top >= 0]                # an adult has a small head: the forehead begins soon
    if not len(top): return []
    c = int(np.bincount(top).argmax()); cols = np.where(m.any(0))[0]; w = np.ptp(cols); y0 = t + int(.2 * h)
    arm = np.concatenate([cls[y0:, cols[0]:cols[0] + int(.22 * w)].ravel(), cls[y0:, cols[-1] - int(.22 * w):cols[-1]].ravel()]); arm = arm[arm >= 0]
    on_arm = lambda k: len(arm) == 0 or (arm == k).mean() > .05
    if on_arm(c): return []
    if facets: return [c] + [k for k in range(len(pal)) if k != c and not on_arm(k) and (top == k).mean() > .06 and np.linalg.norm(pal[k] - pal[c]) < 16 and pal[k][0] < pal[c][0] + 9]      # the facets of the hair have several colours
    ab = pal[:, 1:]; ch = np.linalg.norm(ab, axis=1); out = [c]
    for k in range(len(pal)):                                                                  # same hue, other brightness
        if k != c and not on_arm(k) and ch[c] > 8 and .3 < ch[k] / ch[c] < 1.6 and ab[k] @ ab[c] / (ch[k] * ch[c]) > .955: out.append(k)
    return out


def free_brows(classes, detail, c):
    """an eyebrow that touches the fringe is part of the face, not of the hair (in place)"""
    if not c['hair']: return
    v = classes['front']; s = v[::2, ::2].copy(); rows = np.where((s >= 0).sum(1) > 4)[0]; h = np.ptp(rows); top = rows[-1] - int(c['neck'] * h); hair = np.isin(s, c['hair']); hair[top:] = 0; r = max(3, int(.011 * h)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    lb, m = ndi.label(ndi.binary_opening(hair & ~ndi.binary_opening(hair, yy ** 2 + xx ** 2 <= r * r), iterations=1)); d = detail['front'][::2, ::2].copy()
    for i, b in enumerate(ndi.find_objects(lb), 1):
        hh, ww = (t.stop - t.start for t in b)
        if ww < 1.8 * hh or ww < .03 * h: continue
        e = tuple(slice(max(0, t.start - 4), t.stop + 4) for t in b); me = lb[e] == i; ring = s[e][ndi.binary_dilation(me, iterations=4) & ~ndi.binary_dilation(me, iterations=2)]; face = ring[(ring >= 0) & ~np.isin(ring, c['hair'])]
        if len(face) > .65 * len(ring): me = ndi.binary_dilation(me, iterations=2) & np.isin(s[e], c['hair']); s[e][me] = np.bincount(face).argmax(); d[e][me] = 1
    big = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1); v[:] = big(s); detail['front'][:] = big(d)


def free_skin(views, classes, c):
    """skin in the shadow of the hair can be as dark as the hair (its hue still tells them apart), and a blush as red (in place)"""
    if not c['hair']: return
    for n, v in classes.items():
        s = v[::2, ::2].copy(); rows = np.where((s >= 0).sum(1) > 4)[0]; h = np.ptp(rows); y = int(rows[-1] - (c['neck'] + .01) * h); a = np.asarray(Image.fromarray(views[n]).resize(s.shape[::-1], Image.BOX)); f = lab(np.stack([ndi.median_filter(a[..., i], 5) for i in range(3)], -1))[:y]; head = s[:y]; hair = np.isin(head, c['hair']); face = (head >= 0) & ~hair; face[:max(0, y - int(.3 * h))] = 0
        if face.any() and c.get('picture') == 'low poly': face &= head == np.bincount(head[face]).argmax()      # a grey lock or a goggle is a colour of its own here, no part of the face
        if face.sum() < 200 or hair.sum() < 200: continue
        hue, chroma = np.degrees(np.arctan2(f[..., 2], f[..., 1])), np.hypot(f[..., 1], f[..., 2]); A, B = np.median(hue[face]), np.median(hue[hair])
        H = np.median(f[hair], 0); step = np.stack([ndi.maximum_filter(f[..., i], 3) - ndi.minimum_filter(f[..., i], 3) for i in range(3)], -1).max(2)
        soft = hair & (step < 5) & (f[..., 0] > H[0] + 5) & (f[..., 0] < np.median(f[face][:, 0])); near = ndi.binary_propagation(ndi.binary_erosion(face, iterations=2), mask=soft | face) & hair & (n == 'front')      # a blush in the shade has the colour of red hair, but no edge towards the face
        m = near | (hair & (chroma > 12) & (np.abs(hue - A) < np.abs(hue - B)) & (f[..., 0] > H[0]) & (abs(A - B) >= 12)); m = ndi.binary_opening(m, iterations=2); lb, k = ndi.label(m | face)
        if not k: continue
        big = np.bincount(lb.ravel())[1:].argmax() + 1; head[m & (lb == big)] = np.bincount(head[face]).argmax(); v[:] = np.repeat(np.repeat(s, 2, 0), 2, 1)


def free_ears(views, classes, detail, c):
    """an ear or a piece of neck with hair all round it was taken for a print on the hair (in place)"""
    if not c['hair']: return
    pix = {}
    for n, v in classes.items():
        s = v[::2, ::2]; rows = np.where((s >= 0).sum(1) > 4)[0]; h = np.ptp(rows); a = np.asarray(Image.fromarray(views[n]).resize(s.shape[::-1], Image.BOX)); pix[n] = s.copy(), rows[-1] - c['neck'] * h, h, lab(np.stack([ndi.median_filter(a[..., i], 5) for i in range(3)], -1)) * [.5, 1, 1]
    s, y, h, f = pix['front']; top = np.s_[int(y - .2 * h):int(y)]; face = s[top][(s[top] >= 0) & ~np.isin(s[top], c['hair'])]
    if len(face) < 200: return
    k = np.bincount(face).argmax(); skin = np.median(f[top][s[top] == k], 0); hair = np.median(np.concatenate([f[np.isin(s, c['hair'])] for s, _, _, f in pix.values()]), 0)
    if np.linalg.norm(skin - hair) < 14: return
    for n, (s, y, h, f) in pix.items():
        m = np.isin(s, c['hair']) & (np.linalg.norm(f - skin, axis=2) < .75 * np.linalg.norm(f - hair, axis=2)); m[int(y + .05 * h):] = 0; m[:int(y - .55 * (1 - c['neck']) * h)] = 0; m = ndi.binary_opening(m, iterations=2); lb, q = ndi.label(m)
        if not q: continue
        size, thick = np.bincount(lb.ravel()), ndi.maximum(ndi.distance_transform_edt(m), lb, np.arange(q + 1)); ok = (size > .0003 * h * h) & (thick >= .006 * h); ok[0] = 0
        if n == 'back': ok &= ndi.maximum(ndi.binary_dilation(s < 0, iterations=4), lb, np.arange(q + 1)) > 0      # from behind an ear is only seen at the outline; inside it is a shine on the hair
        m = ok[lb]; s[m] = k
        big = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1); v = classes[n]; v[:] = np.where(big(m), k, v); detail[n][big(ndi.binary_dilation(m, iterations=3))] = 0


def split_off(views, classes, detail, palette, c):
    """a cream shirt that was counted as part of a green jacket, or a brown belt: a large patch of clearly another hue and not darker
    becomes a material of its own (in place, returns the longer palette)"""
    f = {n: lab(np.stack([ndi.gaussian_filter(v[..., i].astype(float), 1.5) for i in range(3)], -1)) for n, v in views.items()}; w = np.array([LW, 1, 1])
    for u in range(len(palette)):
        if u in c['hair'] or not any((v == u).any() for v in classes.values()): continue
        own = np.median(np.concatenate([f[n][classes[n] == u] for n in classes]), 0)
        if np.linalg.norm(own[1:]) < 7: continue
        turn_ = np.degrees(np.arctan2(own[2], own[1])); found = []; free = {n: (classes[n] == u) & ~ndi.binary_dilation(detail[n], iterations=4) for n in classes}
        core = {}
        for n in classes:
            d = f[n] - own; hue = np.abs((np.degrees(np.arctan2(f[n][..., 2], f[n][..., 1])) - turn_ + 180) % 360 - 180); m = ndi.binary_opening(free[n] & (hue > 25) & (np.hypot(f[n][..., 1], f[n][..., 2]) > 6) & (d[..., 0] > -8) & (np.linalg.norm(d * w, axis=2) > 16), iterations=4); core[n] = m; lb, _ = ndi.label(m)
            if n == 'side': continue                                                                 # the hand is in front of the body there
            for i in np.where(np.bincount(lb.ravel()) > .008 * (classes[n] >= 0).sum())[0]:
                if i: found.append((int((lb == i).sum()), np.median(f[n][lb == i], 0)))
        rest = [k for k in range(len(palette)) if k != u and k not in c['hair'] and sum((v == k).sum() for v in classes.values()) > 2000]; other = [np.median(np.concatenate([f[n][classes[n] == k] for n in classes]), 0) for k in rest]; new = []
        for a, col in sorted(found, key=lambda t: -t[0]):
            if all(np.linalg.norm((col - o) * w) > 14 for o in new + other): new.append(col)
        if not found: continue
        C = np.array([own] + new + other); ids = [u] + list(range(len(palette), len(palette) + len(new))) + rest; palette = np.concatenate([palette, np.array(new).reshape(-1, 3)])
        for n, v in classes.items():
            m = v == u; e = f[n][m]; k = np.linalg.norm((e[:, None] - C) * np.stack([np.where(e[:, 0] > own[0] + 12, .6, .25)] + [np.ones(len(e))] * 2, 1)[:, None], axis=2).argmin(1)      # its shadow keeps the hue, not the lightness
            g = np.zeros(v.shape, int); g[m] = k
            for j in range(1, len(C)):
                lb, _ = ndi.label(ndi.binary_opening(g == j, iterations=3)); size = np.bincount(lb.ravel()); big = (size > .001 * (v >= 0).sum()) & (np.bincount(lb.ravel(), core[n].ravel(), len(size)) > .25 * size); big[0] = 0; v[ndi.binary_dilation(big[lb], iterations=3) & (g == j)] = ids[j]
    return palette


def grow_detail(views, classes, detail, c):
    """the tips of lashes and brows belong to the eye they start from: follow the dark line out of the marked area (in place)"""
    for n in ('front', 'side'):
        v, d = classes[n], detail[n]; rows = np.where((v >= 0).sum(1) > 4)[0]; h = np.ptp(rows); y = int(rows[-1] - c['neck'] * h); f = lab(views[n].astype(float))
        for u in np.unique(v[:y][d[:y] > 0]):
            m = v[:y] == u
            if u < 0 or u in c['hair'] or m.sum() < 500: continue
            seed = (d[:y] > 0) & m; line = m & (f[:y, :, 0] - ndi.median_filter(f[:y:2, ::2, 0], 21).repeat(2, 0).repeat(2, 1)[:y, :v.shape[1]] < -14) & ndi.binary_dilation(seed, iterations=max(4, int(.022 * h))) & ~ndi.binary_dilation((v[:y] >= 0) & ~m, iterations=3); d[:y][ndi.binary_propagation(seed, mask=seed | line)] = 1


def free_shine(views, classes, detail, c):
    """a shine or a shadow on the hair has the hue of the hair: it is no pattern (in place). A hair clip or a ribbon has another hue"""
    for n, v in classes.items():
        m = np.isin(v, c['hair']); d = detail[n] > 0
        if m.sum() < 500 or not (m & d).any(): continue
        f = lab(np.stack([ndi.gaussian_filter(views[n][..., i].astype(float), 1.5) for i in range(3)], -1)); own = np.median(f[m & ~d], 0); lb, k = ndi.label(m & d)
        for i, b in enumerate(ndi.find_objects(lb), 1):
            me = lb[b] == i
            if _hue(np.median(f[b][me], 0), own) < 18: detail[n][b][me] = 0


def _skin_hue(q, chroma):
    """Lab colour between pink and yellow: skin, light or dark. Blond hair is yellower"""
    return np.linalg.norm(q[1:]) > chroma and 15 < np.degrees(np.arctan2(q[2], q[1])) < 78


def own_hair(views, classes, palette):
    """flat-coloured pictures: hair of the same colour as the gloves or sleeves becomes a material of its own (in place, returns the longer palette).
    Only above a face with skin: the head of a robot is one with its arms"""
    v = classes['front']; m = figure_mask(views['front']); r = np.where(m.sum(1) > 4)[0]; t, h = r[0], np.ptp(r); top = v[t:t + int(.04 * h)]; top = top[top >= 0]
    if not len(top) or hair_classes(v, m, t, r[-1], palette, True): return palette
    k = int(np.bincount(top).argmax()); x = np.where(m[t + int(.05 * h):t + int(.2 * h)].any(0))[0]; cx = (x[0] + x[-1]) // 2; face = v[t + int(.05 * h):t + int(.2 * h), cx - int(.05 * h):cx + int(.05 * h)]
    if np.isin(face, [i for i, q in enumerate(palette) if i != k and _skin_hue(q / [LW, 1, 1], 9)]).mean() < .25: return palette
    found = {}
    for n, c in classes.items():
        s = c[::2, ::2]; lb, _ = ndi.label(s == k); y = np.where((s >= 0).sum(1) > 2)[0][0]; at = np.unique(lb[y:y + int(.06 * h)]); a = np.isin(lb, at[at > 0]); found[n] = a
        if a[y + int(.175 * h):].sum() > .6 * a.sum(): return palette                              # it runs into the clothes
    for n, a in found.items(): classes[n][np.repeat(np.repeat(a, 2, 0), 2, 1)] = len(palette)
    return np.concatenate([palette, palette[k:k + 1]])


def face_marks(views, classes, detail, palette, c):
    """flat-coloured pictures: eyes and brows are the dark spots with skin around them. They become part of the skin and are painted from the picture (in place)"""
    h = c['base'] - c['top']; cx = int(c['center']); y = int(c['base'] - (c['neck'] + .01) * h) // 2; big = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
    f = {n: lab(np.stack([ndi.median_filter(np.asarray(Image.fromarray(views[n]).resize((SIZE // 2,) * 2, Image.BOX))[..., i], 3) for i in range(3)], -1)) for n in ('front',)}
    box = np.s_[int(y - .3 * (1 - c['neck']) * h):y, int(cx - .06 * h) // 2:int(cx + .06 * h) // 2]; k = classes['front'][::2, ::2][box]; k = np.where(np.isin(k, c['hair']), -1, k)
    if (k >= 0).sum() < 100: return
    C = f['front'][box]; tones = [((k == q).sum(), np.median(C[k == q], 0)) for q in np.unique(k[k >= 0]) if (k == q).mean() > .08]; tones = [(m, q) for m, q in tones if _skin_hue(q, 9)]; tones = [q for m, q in tones if m > .3 * max(m for m, _ in tones)]      # not a lock of blond hair beside the face
    if not tones: return                                                                           # a robot or a mask
    skin = max(tones, key=lambda q: q[0])
    for n, F in f.items():
        s, d = classes[n][::2, ::2].copy(), detail[n][::2, ::2] > 0; g = F[:y]; turn = np.abs((np.degrees(np.arctan2(g[..., 2], g[..., 1])) - np.degrees(np.arctan2(skin[2], skin[1])) + 180) % 360 - 180)
        on = s[:y] >= 0; bare = on & (turn < 25) & (np.hypot(g[..., 1], g[..., 2]) > 9) & (g[..., 0] > .55 * skin[0]); lb, m = ndi.label(ndi.binary_opening(on & ~bare)); total = (s >= 0).sum(); small = np.isin(lb, np.where(np.bincount(lb.ravel()) < .006 * total)[0]) & (lb > 0); crown = c['top'] / 2 + .35 * (1 - c['neck']) * h / 2; found = []
        for i, b in enumerate(ndi.find_objects(lb), 1):
            if b[0].start < crown or b[0].stop - b[0].start > 1.2 * (b[1].stop - b[1].start): continue      # the hair line; a shadow beside the jaw
            e = tuple(slice(max(0, q.start - 6), min(q.stop + 6, z)) for q, z in zip(b, lb.shape)); me = lb[e] == i
            if not 12 < me.sum() < .006 * total or np.median(g[e][me][:, 0]) > .6 * skin[0]: continue
            ring = ndi.binary_dilation(me, iterations=5) & ~ndi.binary_dilation(me, iterations=2) & ~small[e]; near = ring & bare[e]
            if near.sum() < .7 * ring.sum(): continue
            found.append((e, ndi.binary_dilation(me, iterations=2), np.bincount(s[e][near]).argmax()))
        if len(found) + d[box][:, d[box].shape[1] // 8:-d[box].shape[1] // 8].any() < 2: continue           # one brow above goggles does not make a bare face
        for e, me, q in found: s[e][me] = q; d[e][me] = 1
        classes[n][:] = big(s); detail[n][:] = big(d)


def hanging(views, classes, palette, c):
    """flat-coloured pictures: a lit strand can have the colour of a vest further down, and a dyed one any colour. What hangs from the hair becomes a material of its own
    (in place, returns the longer palette): c['hair'] gets the ones that look like hair, c['hang'] the others, which only move with the head"""
    if not c['hair']: return palette
    h = (c['base'] - c['top']) / 2; y = int(c['base'] / 2 - (c['neck'] + .01) * h); w = np.array([1, 1, 1]); own = palette[c['hair'][0]]; new = {}; hair = list(c['hair'])
    for n, v in classes.items():
        s = v[::2, ::2].copy(); old = s.copy(); f = lab(np.asarray(Image.fromarray(views[n]).resize(s.shape[::-1], Image.BOX)))
        for k in range(len(palette)):
            if k in hair: continue
            alike = np.linalg.norm((palette[k] - own) * w) < 20; lb, m = ndi.label(old == k)
            for i, b in enumerate(ndi.find_objects(lb), 1):
                me = lb[b] == i; size = me.sum()
                if size < 40 or me[:max(0, y - b[0].start)].sum() < .55 * size or not alike and b[0].stop < y + .01 * h: continue
                if _skin_hue(np.median(f[b][me], 0), 14): continue                                     # its own colour: the class can be a mixture of a blond lock and light skin
                e = tuple(slice(max(0, q.start - 3), q.stop + 3) for q in b); a = lb[e] == i; ring = ndi.binary_dilation(a, iterations=3) & ~a
                near = np.isin(old[e], hair) & ring; end = int(.15 * len(a)) + 6                         # a long strand touches the hair only at its upper end
                if near.sum() < .3 * ring.sum() if alike else max(near.sum() / ring.sum(), .5 * near[:end].sum() / max(1, ring[:end].sum())) < .1: continue
                if k not in new: new[k] = len(palette); palette = np.concatenate([palette, palette[k:k + 1]]); (c['hair'] if alike else c.setdefault('hang', [])).append(new[k])
                s[e][a] = new[k]
        v[:] = np.repeat(np.repeat(s, 2, 0), 2, 1)
    return palette


def drop_strays(classes, detail):
    """the dark line where hair lies on cloth can have the colour of the socks: a thin piece far from every solid part of its material is left open (in place)"""
    P = {}
    for n, v in classes.items():
        rows = np.where((v >= 0).sum(1) > 4)[0]; h = np.ptp(rows)
        for u in np.unique(v[v >= 0]):
            m = v == u; lb, k = ndi.label(m); thick = ndi.maximum(ndi.distance_transform_edt(m), lb, np.arange(1, k + 1)) / h
            for i, b in enumerate(ndi.find_objects(lb)): P.setdefault(int(u), []).append((n, b, lb[b] == i + 1, thick[i], (rows[-1] - b[0].stop) / h, (rows[-1] - b[0].start) / h))
    for u, L in P.items():
        solid = [(a, b) for *_, t, a, b in L if t > .013]
        if not solid: continue
        for n, b, me, t, y0, y1 in L:
            if t > .013 or me.sum() < 60 or detail[n][b][me].mean() > .2 or any(y0 - .08 < q and y1 + .08 > p for p, q in solid): continue
            s = tuple(slice(max(0, t_.start - 12), t_.stop + 12) for t_ in b); v = classes[n][s]; all_ = np.zeros(v.shape, bool); all_[tuple(slice(t_.start - r.start, t_.stop - r.start) for t_, r in zip(b, s))] = me; o = (v < 0) | (v == u); ring = ndi.binary_dilation(all_, iterations=2) & ~all_
            if o.all() or (v[ring] < 0).mean() > .4: continue                                        # a part of its own in front of the background, like an antenna
            v[all_] = -1                                                                              # it is a shadow: neither its material nor its colour counts


def join_face(views, classes, palette, c):
    """shadow on the face or neck that runs into cloth of a similar colour: above the neck line it is judged on its own (in place)"""
    for (n, v), low in product(classes.items(), (-.012, .045)):                                # below the neck line only pieces that end there: the neck, not the collar
        rows = np.where((v >= 0).sum(1) > 4)[0]; y = int(rows[-1] - (c['neck'] - low) * np.ptp(rows)) // 2; s = v[::2, ::2].copy(); head = s[:y]
        a = np.asarray(Image.fromarray(views[n]).resize(s.shape[::-1], Image.BOX))[:y + 8]; f = lab(np.stack([ndi.median_filter(a[..., i], 7) for i in range(3)], -1)) * [LW, 1, 1]; f = f[:y]
        for k in range(len(palette)):
            if k in c['hair']: continue
            lb, m = ndi.label(head == k); size = np.bincount(lb.ravel())
            for i, b in enumerate(ndi.find_objects(lb), 1):
                if 40 < size[i] < .15 * (head >= 0).sum() and (low < 0 or b[0].stop < y):
                    t = _shadow_of(lb, i, b, head, f, palette)
                    if t is not None and t not in c['hair']: head[b][lb[b] == i] = t
        v[:] = np.repeat(np.repeat(s, 2, 0), 2, 1)


def join_hair(classes, hair):
    """shadow pieces of the hair that touch the hair more than anything else become hair (in place)"""
    for v in classes.values():
        s = v[::2, ::2].copy()
        for k in hair[1:]:
            lb, m = ndi.label(s == k)
            for i, b in enumerate(ndi.find_objects(lb), 1):
                b = tuple(slice(max(0, t.start - 3), t.stop + 3) for t in b); me = lb[b] == i; r = s[b][ndi.binary_dilation(me, iterations=3) & ~me]; r = r[(r >= 0) & (r != k)]
                if len(r) and (r == hair[0]).mean() > .4: s[b][me] = hair[0]
        v[:] = np.repeat(np.repeat(s, 2, 0), 2, 1)


def measure(views, classes, palette, facets=False):
    """Joint positions from the front view. Unit = body height, y up from the sole, x from the middle of the head."""
    q, cls = views['front'], classes['front']; m0 = figure_mask(q); r = np.where(m0.sum(1) > 4)[0]; t, b = r[0], r[-1]; h = b - t; Z = SIZE
    span = np.ptp(np.where(m0.any(0))[0]) / h
    hair = hair_classes(cls, m0, t, b, palette, facets); m = m0.copy()
    if hair: m &= ~ndi.binary_dilation(np.isin(cls, hair), iterations=3)                  # long hair must not be taken for an arm or a neck
    hd = np.where(m0[t + int(.05 * h):t + int(.25 * h)].any(0))[0]; cx = (hd[0] + hd[-1]) / 2
    rows = [np.where(x)[0] for x in m0[t + int(.05 * h):t + int(.25 * h)]]; mid = float(np.median([(x[0] + x[-1]) / 2 for x in rows if len(x)])); cx = mid if abs(mid - cx) > .02 * h else cx      # one shoulder or a pony tail in these rows
    xs = (np.arange(Z) - cx) / h; yy = (b - np.arange(Z)) / h
    # arm = lowest run of character pixels in every column, followed from the finger tips inwards
    low = np.full(Z, np.nan); top = np.full(Z, np.nan)
    for c in np.where(m.any(0))[0]:
        z = np.where(m[:, c])[0]; z = z[yy[z] > .30]
        if len(z):
            g = np.where(np.diff(z) > (.035 * h if abs(xs[c]) > .36 * span else 3))[0]; low[c] = yy[z[-1]]; top[c] = yy[z[g[-1] + 1] if len(g) else z[0]]      # a thumb below the hand is one with it
    arms = []
    for s in (1, -1):
        o = np.where(np.isfinite(low) & (xs * s > 0))[0]; o = o[np.argsort(-xs[o] * s)]
        if not len(o): arms.append(o); continue
        th = top[o] - low[o]; keep = len(o)
        lowest = np.array([np.median(low[o[max(0, i - 60):i + 1]]) for i in range(len(o))])
        for i in range(int(.06 * h), len(o)):
            if low[o[i]] < lowest[i] - .035: keep = i; break                                  # underside drops away: arm pit
        arms.append(o[:keep])
    if span < MIN_SPAN or min(map(len, arms)) < .12 * h:
        raise NotTPose(f'not a T-pose: arm span is {span:.2f} of the height, need {MIN_SPAN} or more. Both arms must be stretched straight out to the sides')
    mid = [(low[o] + top[o]) / 2 for o in arms]; outer = [np.abs(xs[o]) > np.abs(xs[o]).min() + .02 for o in arms]
    tilt = [float(np.degrees(np.arctan(np.polyfit(np.abs(xs[o][k]), c[k], 1)[0]))) for o, c, k in zip(arms, mid, outer)]
    if max(map(abs, tilt)) > 20: raise NotTPose(f'arms are not level ({tilt[0]:.0f} and {tilt[1]:.0f} degrees)')
    at = lambda x, v: float(np.nanmean([np.interp(x, np.abs(xs[o])[::-1], c[::-1]) for o, c in zip(arms, v)]))
    pit = float(np.mean([np.abs(xs[o]).min() for o in arms])); tip = float(np.mean([np.abs(xs[o]).max() for o in arms]))
    thick = [top[o] - low[o] for o in arms]; pity = float(np.mean([np.median(low[o[-12:]]) for o in arms])); L = tip - pit
    # wrist: about a third of the arm from the tip; moved to the clearest change of colour or, failing that, the thinnest spot nearby
    X = np.linspace(tip - .43 * L, tip - .24 * L, 60); col = lab(np.stack([blur(q[..., i].astype(float), 3) for i in range(3)], -1)); step = np.zeros(60)
    for o, c in zip(arms, mid):
        s = np.sign(xs[o]).mean(); pick = lambda x: col[(b - np.interp(x, np.abs(xs[o])[::-1], c[::-1]) * h).astype(int), (cx + s * x * h).astype(int)]
        step += np.linalg.norm(pick(X + .012) - pick(X - .012), axis=1) / 2
    wrist = float(X[step.argmax()]) if step.max() > 22 else float(X[np.argmin([at(x, thick) + .15 * abs(x - tip + .33 * L) for x in X])])
    sho = pit - .30 * at(pit + .03, thick); shy = at(pit + .02, mid); elbow = (sho + wrist) / 2
    # neck: lowest of the narrow rows between shoulder and head
    w = np.array([np.ptp(np.where(m[i])[0]) / h if m[i].any() else 9 for i in range(Z)]); u = np.where((yy > shy + .025) & (yy < shy + .16))[0]
    neck = float(yy[u[w[u] <= 1.12 * w[u].min()][-1]]) if len(u) else shy + .06
    ic = int(cx); gap = [i for i in range(Z) if .01 < yy[i] < .45 and t < i < b and not m0[i, ic - 2:ic + 3].any()]
    crotch = float(yy[min(gap)]) if gap else .16; warn = [] if gap else ['the legs touch each other; leave a gap between them']
    f = int(b - .10 * h); cs = np.where(m0[f])[0]; leg = float(np.mean([np.abs(xs[cs[xs[cs] * s > 0]]).mean() for s in (1, -1)])); hem = None
    row = lambda v: np.ptp(np.where(m0[int(b - v * h)])[0]) / h
    if gap and row(crotch + .02) > 1.35 * row(max(.03, crotch - .02)):                         # a skirt hides the crotch
        hem = crotch; crotch = max(crotch, .70 * pity - .10)
    hip = crotch + .10 if crotch < .30 else crotch + .06
    c = dict(span=span, tilt=float(np.mean(tilt)), armpit=[pit, pity], shoulder=[sho, shy], elbow=[elbow, at(elbow, mid)], wrist=[wrist, at(wrist, mid)], tip=tip, arm_thickness=at(elbow, thick),
             neck=neck, crotch=crotch, hem=hem, hip=[leg, hip], knee=[leg, .5 * hip + .02], ankle=[leg, .045], hair=hair, center=cx, top=int(t), base=int(b))
    X = np.linspace(pit, tip - .005, 48); lo, hi = (np.array([at(x, [v[o] for o in arms]) for x in X]) for v in (low, top))
    c['arm'] = [X.round(4).tolist(), ndi.gaussian_filter1d(lo, 1).round(4).tolist(), ndi.gaussian_filter1d(hi, 1).round(4).tolist()]
    return {k: (v if k in ('hair', 'arm') else np.round(v, 4).tolist() if isinstance(v, list) else round(float(v), 4) if isinstance(v, float) else v) for k, v in c.items()}, warn


def preview(views, classes, palette, c):
    """what was measured, and the material map, side by side"""
    o = Image.fromarray(views['front']); d = ImageDraw.Draw(o); h = c['base'] - c['top']; P = lambda x, y: (c['center'] + x * h, c['base'] - y * h)
    for s in (1, -1):
        for chain in (('shoulder', 'elbow', 'wrist'), ('hip', 'knee', 'ankle')):
            J = [P(s * c[k][0], c[k][1]) for k in chain]; d.line(J, fill='cyan', width=6)
            for z in J: d.ellipse([z[0] - 11, z[1] - 11, z[0] + 11, z[1] + 11], fill='red', outline='white')
        z = P(s * c['armpit'][0], c['armpit'][1]); d.ellipse([z[0] - 9, z[1] - 9, z[0] + 9, z[1] + 9], fill='lime')
    for v in (c['neck'], c['crotch']): d.line([P(-.12, v), P(.12, v)], fill='lime', width=4)
    mean = np.array([np.concatenate([views[k][classes[k] == i] for k in views]).mean(0) if any((classes[k] == i).any() for k in views) else (0, 0, 0) for i in range(len(palette))] + [(255, 255, 255)]).astype(np.uint8)
    return Image.fromarray(np.concatenate([np.asarray(o)] + [mean[classes[k]] for k in VIEWS], 1))


def symmetry(classes, palette, c):
    """how alike the left and right half are at 24 heights from the chest to the top of the head (1 = the same). None for a symmetric character.
    A pixel has a partner when the same colour, in any light, is within a hundredth of the height of its mirrored place"""
    f = palette[:, None] - palette; same = np.linalg.norm(f * [.4, 1, 1], axis=2) < 14; reach = max(1, int(.01 * (c['base'] - c['top'])))
    def alike(a, b):
        out = np.zeros(a.shape, bool)
        for u in np.unique(a[a >= 0]): out |= (a == u) & ndi.binary_dilation((b >= 0) & same[u][b], np.ones((3, 3)), iterations=reach)
        return out
    h = c['base'] - c['top']; cx = int(c['center']); edge = np.linspace(c['armpit'][1] - .1, .98, 25); out = np.zeros(24)
    for i, (y0, y1) in enumerate(zip(edge[:-1], edge[1:])):
        w = int((.2 if y0 > c['neck'] else .1) * h); s = []
        for k in ('front', 'back'): q = classes[k][int(c['base'] - y1 * h):int(c['base'] - y0 * h)]; a, b = q[:, cx - w:cx][:, ::-1], q[:, cx + 1:cx + w + 1]; s.append((alike(a, b).sum() + alike(b, a).sum()) / max(1, (a >= 0).sum() + (b >= 0).sum()))
        out[i] = np.mean(s)
    return [((edge[:-1] + edge[1:]) / 2).round(4).tolist(), ndi.gaussian_filter1d(out, 1).round(3).tolist()] if out[edge[:-1] > c['neck']].mean() < .88 else None


def level(views):
    """A-pose and side views to the left are fine too -> (T-pose views with the side to the right, how the arms hung or None, front and back for the shape or None, side view turned, notes).
    When the side view looks left the shape is made mirrored, from mirrored pictures, so that all three still belong together; build() turns it back"""
    m = {k: figure_mask(v) for k, v in views.items()}; left = apose.faces_left(m['side']); hang = {k: apose.find(m[k]) for k in ('front', 'back')}; pose = hang['front']; shape = {k: views[k] for k in ('front', 'back')}; views = dict(views); note = []
    if pose and pose['angle'] > apose.LEVEL:
        note.append(f"A-pose, arms {pose['angle']:.0f} degrees down: they are raised to the T"); views.update({k: apose.straighten(hang[k] or pose, views[k], m[k]) for k in hang})
    else: pose = None
    if left: note.append('the side view looks left: the shape is made mirrored and turned back'); views['side'] = views['side'][:, ::-1].copy(); shape = {k: v[:, ::-1] for k, v in shape.items()}
    return views, pose, shape if left or pose else None, left, note


def prepare(image, folder, picture='smooth'):
    """Full step 1: writes ref/*.png, classes.npz, char.json, measured.png into folder and returns (character dict, warnings).
    picture = how the sheet is drawn: 'smooth' (soft shading) or 'low poly' (facets of one colour)."""
    if picture not in PICTURES: raise ValueError(f'picture must be one of {tuple(PICTURES)}')
    f = Path(folder); (f / 'ref').mkdir(parents=True, exist_ok=True); views, warn = split(image); facets = PICTURES[picture].get('facets'); views, pose, turned, left, w0 = level(views); warn += w0; classes, pal, detail = segment(views, **PICTURES[picture]); pal = own_hair(views, classes, pal) if facets else pal; c, w2 = measure(views, classes, pal, facets); c.update(apose=pose, mirror=left, picture=picture, symmetry=symmetry(classes, pal, c)); facets or join_hair(classes, c['hair']); free_skin(views, classes, c); free_ears(views, classes, detail, c); join_face(views, classes, pal, c); free_brows(classes, detail, c); free_shine(views, classes, detail, c); grow_detail(views, classes, detail, c); pal = hanging(views, classes, pal, c) if facets else pal; face_marks(views, classes, detail, pal, c) if facets else drop_strays(classes, detail); pal = split_off(views, classes, detail, pal, c)
    for k, v in views.items(): Image.fromarray(v).save(f / f'ref/{k}.png')
    Image.fromarray(views['side'][:, ::-1]).save(f / 'ref/side_mirror.png')
    for k in ('front', 'back'):                                                                       # what the shape is made from, when that is not what the painter uses
        p = f / f'ref/shape_{k}.png'
        if turned: Image.fromarray(turned[k]).save(p)
        else: p.unlink(missing_ok=True)
    np.savez_compressed(f / 'classes.npz', palette=pal, **classes, **{'detail_' + k: v for k, v in detail.items()}); json.dump(c, open(f / 'char.json', 'w'), indent=1)
    p = preview(views, classes, pal, c); p.resize((p.width // 2, p.height // 2), Image.LANCZOS).save(f / 'measured.png'); return c, warn + w2


def cutouts(folder, background=255, size=1024, pad=1.1):
    """front, side, back and mirrored side of a prepared folder, cut out, centred on a square"""
    out = []
    for k in ('front', 'side', 'back', 'side_mirror'):
        p = Path(folder) / f'ref/shape_{k}.png'; a = np.asarray(Image.open(p if p.exists() else Path(folder) / f'ref/{k}.png').convert('RGB')); m = figure_mask(a); r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]; s = int(max(np.ptp(r), np.ptp(c)) * pad); y, x = (r[0] + r[-1] - s) // 2, (c[0] + c[-1] - s) // 2
        soft = Image.fromarray((ndi.gaussian_filter(ndi.binary_erosion(m).astype('f4'), .8) * 255).astype(np.uint8)); box = (x, y, x + s, y + s); im = Image.new('RGB', a.shape[1::-1], (background,) * 3); im.paste(Image.fromarray(a), mask=soft); sq = Image.new('RGB', (s, s), (background,) * 3); sq.paste(im, (-x, -y)); out.append(sq.resize((size, size), Image.LANCZOS))
    return out
