"""The low-poly look: a few flat colours, few triangles with hard edges, borders between colours that run along triangle edges.
Only eyes, brows and prints keep a small piece of the picture. Everything ends up in one small texture: colour swatches and those pieces."""
import heapq
import numpy as np
import fast_simplification
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .paint import sample, extend
from .util import smooth, blur, lab, face_normals, vertex_normals, surface_samples

EVEN = 4e-5                                                                 # how much triangles of one size are preferred over large flat ones
SOFT = .5                                                                   # largest colour step of a shadow border, as a share of the whole difference
W = np.array([.55, 1, 1])                                                   # light and shade count less than the colour itself


# ---------------------------------------------------------------- colours
def _face(painter):
    """the list of eyes and prints lacks the mouth and sometimes a brow or the white of an eye: find what is darker or lighter than the skin on
    both sides of it. Soft shading changes slowly and is not found"""
    im, cl, det = painter.img['front'], painter.classes['front'], painter.detail['front'] > 0; b, h, cx = painter.frame['front']; R, C = np.mgrid[:im.shape[0], :im.shape[1]]; head = R < b - (painter.rig.neck + .01) * h; out = np.zeros(cl.shape, 'f4'); eye = det & head & (np.abs(C - cx) < .2 * h)
    if eye.sum() < 50: return out
    r, c = np.where(eye); wide = np.percentile(np.abs(c - cx), 95); mid = np.median(r); skin = np.bincount(cl[head & ~det & ndi.binary_dilation(eye, iterations=14) & (cl >= 0)], minlength=1).argmax()
    m = ndi.binary_fill_holes((cl == skin) & head | eye); m = ndi.binary_opening(m, iterations=3); T = lab(im); L = blur(T[..., 0], 1); inner = ndi.binary_erosion(m, iterations=max(4, int(.06 * wide))); x, y = (C - cx) / wide, (R - mid) / wide
    zone = inner & (np.abs(x) < 1.25) & (y > -1.1) & (y < 1.5); A = np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)[zone]; z = L[zone]; w = np.ones(len(z))
    for _ in range(12): f = A @ np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]; w = 1 / (1 + ((z - f) / 4) ** 2)                # the light on the bare skin; everything else stands out from it
    d = np.zeros(L.shape); d[zone] = z - f; blob = ndi.binary_opening(np.abs(d) > 11, iterations=2); l, n = ndi.label(blob | (det & zone)); size = np.bincount(l.ravel(), minlength=n + 1); edge = np.bincount(l[zone & ~ndi.binary_erosion(zone, iterations=2)], minlength=n + 1); has = np.bincount(l[det & zone], minlength=n + 1); across = np.array([0] + [o[1].stop - o[1].start if o else 0 for o in ndi.find_objects(l, n)]); deep = ndi.mean(y, l, np.arange(n + 1)); light = ndi.mean(d, l, np.arange(n + 1)) > 0; tone = lambda q: np.median(T[q], 0); shadow = _shade_distance(np.array([[1e3] * 3] + [tone(l == g) for g in range(1, n + 1)]), tone(m & ~det)[None])[:, 0] < 1; keep = (has > 20) & (across < 1.4 * wide) & ~((edge >= 5) & (deep > .5) & shadow) | (edge < 5) & (size > 30) & (across < wide) & (deep < 1.15) & ~light; keep[0] = False; blob = keep[l]
    k = max(5, int(.16 * wide)) | 1; line = (ndi.grey_closing(L, k) - L > 4.5) & zone & ndi.binary_erosion(m, iterations=k // 2 + 3) & (y > .25) & (y < 1.2) & (np.abs(x) < .8) & ~ndi.binary_dilation(det | blob, iterations=5); l, n = ndi.label(ndi.binary_closing(line, iterations=2)); size = np.bincount(l.ravel(), minlength=n + 1); size[0] = 0
    if size.max() > 12: g = ndi.find_objects(l); long = np.array([0] + [o[1].stop - o[1].start for o in g]); blob |= (long > .15 * wide)[l]             # the mouth is a line across
    return blur(ndi.binary_dilation(blob, iterations=3).astype('f4'), 1.5).astype('f4')


def marks(painter, p, n):
    """per point: 0..1 part of an eye, a brow, the mouth or a print in the front or back picture, its colour there, and how much that differs from the ground around it"""
    if not hasattr(painter, 'face'):
        painter.face = _face(painter)[..., None]; painter.solid = {nm: blur(ndi.binary_erosion(m, iterations=7).astype('f4'), 2)[..., None] for nm, m in painter.fg.items()}
        painter.ground = {}
        for nm in ('front', 'back'): m = painter.soft[nm][..., 0] > .04; m = m | (painter.face[..., 0] > .04) if nm == 'front' else m; painter.ground[nm] = extend(painter.img[nm], painter.fg[nm] & ~m & ndi.binary_erosion(painter.fg[nm], iterations=4), 4)      # what the picture would show without them
    out = []
    for nm, r, c, w in painter.project(p, n)[0][:2]: f = lambda im: sample([im], r, c)[0]; out.append(((np.where(p[:, 1:2] > painter.rig.neck, f(painter.face), f(painter.soft[nm])) if nm == 'front' and painter.face.any() else f(painter.soft[nm]))[:, 0] * smooth(.1, .25, w) * f(painter.solid[nm])[:, 0], f(painter.img[nm]), f(painter.ground[nm])))
    (a, ca, ga), (b, cb, gb) = out
    if painter.c.get('picture') == 'low poly':                                                            # there a print or a buckle is one more facet, only the face keeps a piece of the picture: on the skin, not on the hair beside it
        off = _off_face(painter, p); on = (painter.label[painter.tree.query(np.c_[p, n * .006], k=5, workers=4)[1]] == painter.bare).mean(1); a, b = a * (on > .5) * (p[:, 1] > painter.rig.neck) * (np.abs(off) < .016), b * 0
    q = (a >= b)[:, None]; c = np.where(q, ca, cb); return np.maximum(a, b), c, np.linalg.norm((lab(c) - lab(np.where(q, ga, gb))) * W, axis=1)


def _off_face(painter, p):
    """how far a point is in front of the surface of the face, in body heights"""
    if not hasattr(painter, 'bare'): painter.bare = np.bincount(painter.label[_near_eyes(painter, painter.hp)]).argmax() if painter.marks else -1
    if not hasattr(painter, 'plane'):
        q = painter.hp[(painter.label == painter.bare) & (painter.hp[:, 1] > painter.rig.neck) & (painter.hn[:, 2] > .5)] if painter.bare >= 0 else []; painter.plane = None
        if len(q) > 200:
            f = lambda q: np.c_[np.ones(len(q)), q[:, 0], q[:, 1], q[:, 0] ** 2, q[:, 1] ** 2, q[:, 0] * q[:, 1]]; A, w = f(q), np.ones(len(q))
            for _ in range(15): k = np.linalg.lstsq(A * w[:, None], q[:, 2] * w, rcond=None)[0]; w = 1 / (1 + ((q[:, 2] - A @ k) / .006) ** 2)
            painter.plane = f, k
    return np.zeros(len(p)) if painter.plane is None else p[:, 2] - painter.plane[0](p) @ painter.plane[1]


def _strands(painter, V, material, col):
    """a strand in front of the face got the skin beside it in the picture on its inner side: it is hair all round (in place)"""
    q = painter.c['hair'] + painter.c.get('hang', []); hair = np.isin(material, q) & (V[:, 1] > painter.rig.neck - .05); off = _off_face(painter, V)
    if painter.plane is None or hair.sum() < 50: return
    out = np.where((material == painter.bare) & (V[:, 1] > painter.rig.neck) & (off > .012) & (np.abs(V[:, 0]) > .02))[0]; front = np.where(hair & (off > .006))[0]
    if not len(out) or len(front) < 50: return
    d, j = cKDTree(V[front]).query(V[out], workers=4); ok = d < .03; material[out[ok]] = material[front[j[ok]]]; col[out[ok]] = col[front[j[ok]]]


def _merge(C, w, mat, facets=False):
    """join colours that are the same thing in light and shade (inside a material), or nearly the same colour (anywhere). The larger one gives the colour"""
    C, w, mat = [c for c in C], list(w), [{m} for m in mat]
    while len(C) > 1:
        c = np.array(C); L = c[:, 0]; hue = c[:, 1:] / (L[:, None] + 16) * 70; d = lambda x: np.linalg.norm(x[:, None] - x[None], axis=2); m = np.array([[bool(a & b) for b in mat] for a in mat]); D = np.minimum(d(c * W) / 11, np.where(m, np.maximum(d(hue) / 17, np.abs(L[:, None] - L) / 40), 9)) + np.eye(len(c)) * 1e9; D = d(c * W) / 6 + np.eye(len(c)) * 1e9 if facets else D; i, j = np.unravel_index(D.argmin(), D.shape)
        if D[i, j] > 1: break
        if w[j] > w[i]: i, j = j, i
        w[i] += w[j]; mat[i] |= mat[j]; del C[j], w[j], mat[j]
    return np.array(C), mat


def _shade_distance(T, C):
    """how far a colour is from being a palette colour in another light, 1 = at the limit"""
    hue = lambda c: c[:, 1:] / (c[:, :1] + 16) * 70; return np.maximum(np.linalg.norm(hue(T)[:, None] - hue(C), axis=2) / 12, np.abs(T[:, :1] - C[:, 0]) / 32)


def flat_colours(V, F, col, known, material, face=(), small=5e-4, facets=False):
    """one flat colour per vertex -> (score per vertex and colour, palette in sRGB). known = False where an eye or a print hides the base colour; face = some vertices of the face.
    facets = the picture is low-poly itself: its light and dark facets are kept, nothing counts as a shadow"""
    T = lab(col); area = np.zeros(len(V)); a = np.linalg.norm(face_normals(V, F), axis=1) / 2
    for i in range(3): np.add.at(area, F[:, i], a / 3)
    C = []; w = []; of = []; K = 10 if facets else 6
    for m in np.unique(material):                                                                   # start colours: the main ones of every material
        q = np.where((material == m) & known)[0]
        if area[q].sum() < small: continue
        c = T[np.random.default_rng(0).choice(q, K, p=area[q] / area[q].sum())]
        for _ in range(12):
            j = np.linalg.norm((T[q][:, None] - c) * W, axis=2).argmin(1); s = np.bincount(j, area[q], K); c = np.where(s[:, None] > 0, np.stack([np.bincount(j, area[q] * T[q, k], K) for k in range(3)], 1) / np.maximum(s, 1e-12)[:, None], c)
        C.append(c[s > 0]); w.append(s[s > 0]); of.append(np.full((s > 0).sum(), m))
    start, w, of = map(np.concatenate, (C, w, of)); C, mats = _merge(start, w, of, facets); k = len(C)
    D = np.linalg.norm((T[:, None] - C) * W, axis=2); D = D if facets else np.minimum(D, _shade_distance(T, C) * 9); S = np.exp(-(D / 9) ** 2) + 1e-6; S *= np.stack([np.where(np.isin(material, list(m)), 1, .01) for m in mats], 1); S /= S.sum(1, keepdims=True); S[~known] = 0      # a light spot on the forehead is no shirt
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); i, j = e.T; ok = known[i] & known[j]
    g = np.where(ok, np.exp(-(np.linalg.norm((T[i] - T[j]) * W, axis=1) / 8) ** 2), .3) + .02; A = coo_matrix((np.r_[g, g], (np.r_[i, j], np.r_[j, i])), (len(V),) * 2).tocsr(); A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A; S0 = S
    for t in range(60): S = .1 * S0 + (.9 + .1 * ~known[:, None]) * (A @ S)
    for t in range(4):                                                                              # small islands join what is around them
        L = S.argmax(1); same = L[i] == L[j]; n, comp = connected_components(coo_matrix((np.ones(same.sum()), (i[same], j[same])), (len(V),) * 2), directed=False); size = np.bincount(comp, area, n); bad = np.where(size[comp] < small)[0]
        b = ~same & ((size[comp[i]] < small) != (size[comp[j]] < small))
        if not len(bad) or not b.any(): break
        lo = np.where(size[comp[i[b]]] < small, i[b], j[b]); hi = np.where(size[comp[i[b]]] < small, j[b], i[b]); v = np.zeros((n, k)); np.add.at(v, (comp[lo], L[hi]), 1); go = v[comp[bad]].sum(1) > 0
        if facets: q = np.stack([np.bincount(comp, area * known * T[:, x], n) for x in range(3)], 1) / np.maximum(np.bincount(comp, area * known, n), 1e-12)[:, None]; go &= ~((np.linalg.norm((q - C[v.argmax(1)]) * W, axis=1) > 25) & (size > .3 * small))[comp[bad]]      # a goggle lens is small, but nothing round it has its colour
        bad = bad[go]; S[bad] = np.eye(k)[v[comp[bad]].argmax(1)]
    stuff = np.unique(material, return_inverse=True)[1].reshape(-1); parts_of = lambda x: connected_components(coo_matrix((np.ones(x.sum()), (i[x], j[x])), (len(V),) * 2), directed=False)
    for t in range(4):                                                                              # the same for the materials: only parts of some size count
        same = stuff[i] == stuff[j]; n, comp = parts_of(same); tiny = np.bincount(comp, area, n)[comp] < (.0006 if facets else .003); b = ~same & (tiny[i] != tiny[j])
        if not b.any(): break
        lo, hi = np.where(tiny[i[b]], i[b], j[b]), np.where(tiny[i[b]], j[b], i[b]); v = np.zeros((n, stuff.max() + 1)); np.add.at(v, (comp[lo], stuff[hi]), 1); go = v[comp].sum(1) > 0; stuff = np.where(go, v[comp].argmax(1), stuff)
    for t in range(12):                                                                             # light and shade fade in slowly, a real border is one step: join parts with a soft border
        L = S.argmax(1); same = (L[i] == L[j]) & (stuff[i] == stuff[j]); n, comp = parts_of(same); size = np.bincount(comp, area, n); b = np.where(~same & ok)[0]; pa, pb = comp[i[b]], comp[j[b]]; lo, hi = np.where(size[pa] < size[pb], pa, pb), np.where(size[pa] < size[pb], pb, pa)
        key, inv = np.unique(lo.astype(np.int64) * n + hi, return_inverse=True); step = np.linalg.norm((T[i[b]] - T[j[b]]) * W, axis=1); o = np.lexsort((step, inv)); cnt = np.bincount(inv); med = step[o][np.r_[0, np.cumsum(cnt)[:-1]] + cnt // 2]; q = np.unique(np.r_[key // n, key % n]); mean = np.zeros((n, 3)); r = np.isin(comp, q) & known; order = np.argsort(comp[r], kind='stable'); parts = np.split(T[r][order], np.cumsum(np.bincount(comp[r], minlength=n))[:-1]); mean[q] = np.reshape([np.median(parts[c], 0) if len(parts[c]) else np.zeros(3) for c in q], (-1, 3))
        far = np.linalg.norm((mean[key // n] - mean[key % n]) * W, axis=1); soft = med / np.maximum(far, 1e-6); other = np.bincount(inv, stuff[i[b]] != stuff[j[b]]) > .5 * cnt; shade = np.array([_shade_distance(mean[[x // n]], mean[[x % n]])[0, 0] for x in key]) < 1; go = ((soft < SOFT) | (far < 12)) & (cnt >= 8) & (~other | shade & (size[key // n] < .006)) if not facets else far < 6; best = {}
        for c in np.where(go)[0]: best[key[c] // n] = min(best.get(key[c] // n, (9, 0)), (soft[c], key[c] % n))
        if not best: break
        L_of = np.zeros(n, int); L_of[comp] = L; to = np.full(n, -1); to[list(best)] = [L_of[h] for _, h in best.values()]; r = np.where(to[comp] >= 0)[0]; S[r] = np.eye(k)[to[comp[r]]]
    L = S.argmax(1); same = L[i] == L[j]; n, comp = connected_components(coo_matrix((np.ones(same.sum()), (i[same], j[same])), (len(V),) * 2), directed=False); size = np.bincount(comp, area, n); C = []; new = np.zeros(n, int)
    kind = np.zeros(n, int); kind[comp] = stuff; of = []; pal = []; skin = np.bincount(comp[face], minlength=n).argmax() if len(face) else -1
    for q in np.argsort(-size):                                                                     # every part has its own colour. Parts of nearly the same colour share one, and so do parts of one material, or of skin, in more or less light. The lighter half counts: the picture has its shadows painted in
        m = np.where((comp == q) & known)[0]; m = m if len(m) > 5 else np.where(comp == q)[0]; lo, hi = np.percentile(T[m, 0], (25, 75) if facets else (40, 85)); m = m[(T[m, 0] >= lo) & (T[m, 0] <= hi)] if len(m) > 5 else m; own = T[m].mean(0); d = np.array([9.])
        if C and facets: d = np.linalg.norm((np.array(C) - own) * W, axis=1) / 4
        elif C: d = np.minimum(np.linalg.norm((np.array(C) - own) * W, axis=1) / 7, _shade_distance(own[None], np.array(C))[0] / np.where(np.array(of) == -1, .8, np.where(np.array(of) == kind[q], .5, 1e-3)))
        new[q] = g = d.argmin() if d.min() < 1 else len(C)
        if g == len(C): C.append(own); of.append(kind[q]); pal.append(col[m].mean(0))
        elif not facets and size[q] > .01 and own[0] > C[g][0]: C[g] = own; pal[g] = col[m].mean(0)
        if q == skin: of[g] = -1
    S = np.eye(len(C))[new[comp]]
    for t in range(6): S = .5 * S + .5 * (A @ S)
    u = np.unique(S.argmax(1)); return S[:, u], np.array(pal)[u]


def cut(V, F, S):
    """split the triangles where the flat colour changes -> vertices, faces, colour of every face"""
    L = S.argmax(1); l = L[F]; mixed = (l != l[:, :1]).any(1); G = F[mixed]; g = L[G]
    e = np.sort(np.stack([G, np.roll(G, -1, 1)], 2), 2); diff = L[e[..., 0]] != L[e[..., 1]]; u, inv = np.unique(e[diff], axis=0, return_inverse=True); la, lb = L[u].T; r = np.arange(len(u)); d0 = S[u[:, 0], la] - S[u[:, 0], lb]; d1 = S[u[:, 1], lb] - S[u[:, 1], la]
    t = np.clip(d0 / np.maximum(d0 + d1, 1e-9), .15, .85)[:, None]; mid = V[u[:, 0]] * (1 - t) + V[u[:, 1]] * t; at = np.full(diff.shape, -1); at[diff] = inv.reshape(-1) + len(V); three = diff.all(1); out = [F[~mixed]]; lo = [l[~mixed, 0]]
    q = np.where(~three)[0]; o = (~diff[q]).argmax(1); f = lambda M, s: M[q, (o + s) % 3]                    # corners a, b have one colour, c another
    a, b, c, ca, bc, A_, C_ = f(G, 0), f(G, 1), f(G, 2), f(at, 2), f(at, 1), f(g, 0), f(g, 2); out += [np.c_[a, b, bc], np.c_[a, bc, ca], np.c_[c, ca, bc]]; lo += [A_, A_, C_]
    q = np.where(three)[0]; m = len(V) + len(u) + np.arange(len(q)); centre = V[G[q]].mean(1)
    for s in range(3): v, nx, pv = G[q, s], at[q, s], at[q, (s + 2) % 3]; out += [np.c_[v, nx, m], np.c_[v, m, pv]]; lo += [g[q, s]] * 2
    return np.concatenate([V, mid, centre]), np.concatenate(out), np.concatenate(lo)


# ---------------------------------------------------------------- triangles
def _weld(V, F, L):
    _, i, w = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True); F = w.reshape(-1)[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); F, L = F[ok], L[ok]; _, q = np.unique(np.sort(F, 1), axis=0, return_index=True); F, L = F[q], L[q]; u, w = np.unique(F, return_inverse=True); return V[i][u], w.reshape(-1, 3), L


def skin(V, F, step=.004):
    """the outer surface alone, as one clean closed skin. The shape comes with layers inside, and with edges that three or four triangles share;
    no triangle can be taken away there"""
    i, b = surface_samples(V, F, 900000, 5); p = (V[F[i]] * b[..., None]).sum(1); n = face_normals(V, F)[i]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; lo = p.min(0) - 4 * step; size = np.ceil((p.max(0) + 4 * step - lo) / step).astype(int) + 1
    wall = np.zeros(size, bool); wall[tuple(np.round((p - lo) / step).astype(int).T)] = 1; core = wall
    for grow in range(5):                                                                           # what can be reached from outside is outside. A crack lets the outside in: close it with a thicker wall
        wall = ndi.binary_dilation(wall); r, k = ndi.label(~wall); out = r == r[0, 0, 0]
        if (~wall & ~out).sum() * step ** 3 > .3 * abs((V[F[:, 0]] * np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6): break
    seen = ndi.binary_dilation(out, iterations=grow + 3); q = seen[tuple(np.round((p - lo) / step).astype(int).T)]; p, n = p[q], n[q]      # walls deeper inside, where parts overlap, are no skin
    near = np.stack(np.where(ndi.binary_dilation(core, iterations=grow + 2) & seen), 1); x = near * step + lo
    d, j = cKDTree(p).query(x, k=10, workers=4); w = 1 / (d + .15 * step) ** 2; side = (np.einsum('nki,nki->nk', x[:, None] - p[j], n[j]) * w).sum(1) / w.sum(1); at = tuple(near.T); f = np.where(out, 3. * step, -3. * step); s = np.where(wall[at], np.clip(side, -d[:, 0], d[:, 0]), np.where(out[at], d[:, 0], -d[:, 0])); f[at] = s
    f = ndi.gaussian_filter(f, .8) + 1e-9
    c = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]); m = f < 0; hit = np.zeros(size - 1, bool); al = np.ones(size - 1, bool)
    for q in c: t = m[q[0]:size[0] - 1 + q[0], q[1]:size[1] - 1 + q[1], q[2]:size[2] - 1 + q[2]]; hit |= t; al &= t
    g = np.stack(np.where(hit & ~al), 1); num = np.full(size - 1, -1); num[tuple(g.T)] = np.arange(len(g)); val = f[tuple((g[:, None] + c).reshape(-1, 3).T)].reshape(-1, 8); P = np.zeros((len(g), 3)); k = np.zeros(len(g))
    for a in range(8):                                                                              # surface nets: one point per cell, in the middle of where the surface crosses its edges
        for b in range(a + 1, 8):
            if np.abs(c[a] - c[b]).sum() != 1: continue
            x = (val[:, a] < 0) != (val[:, b] < 0); t = val[x, a] / (val[x, a] - val[x, b]); P[x] += c[a] + (c[b] - c[a]) * t[:, None]; k[x] += 1
    P = (P / k[:, None] + g) * step + lo; T = []
    for ax in range(3):                                                                             # one square per grid edge that the surface crosses
        o = np.eye(3, dtype=int); u_, v_ = o[(ax + 1) % 3], o[(ax + 2) % 3]; first = m[tuple(slice(0, size[i] - (i == ax)) for i in range(3))]; second = m[tuple(slice(int(i == ax), None) for i in range(3))]; e = np.stack(np.where(first != second), 1); q = np.stack([num[tuple((e - d).T)] for d in (u_ * 0, u_, u_ + v_, v_)], 1); inside = first[tuple(e.T)]; q[~inside] = q[~inside][:, ::-1]
        near_ = ((P[q[:, 0]] - P[q[:, 2]]) ** 2).sum(1) < ((P[q[:, 1]] - P[q[:, 3]]) ** 2).sum(1); T += [np.where(near_[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]), np.where(near_[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])]
    T = np.concatenate(T)
    k, piece = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (len(P),) * 2), directed=False); piece = piece[T[:, 0]]; volume = np.bincount(piece, (P[T[:, 0]] * np.cross(P[T[:, 1]], P[T[:, 2]])).sum(1) / 6, k); ok = (volume > 2e-6)[piece]      # no crumbs, no hollows inside the body
    u, w = np.unique(T[ok], return_inverse=True); return P[u], w.reshape(-1, 3)


def thin_out(V, F, L, count):
    """the fast first step: every colour patch alone, with its border kept"""
    if len(F) <= count: return _weld(V, F, L)
    a = np.linalg.norm(face_normals(V, F), axis=1); Vs, Fs, Ls, n = [], [], [], 0
    for c in np.unique(L):
        f = F[L == c]; u, w = np.unique(f, return_inverse=True); v, f = V[u].astype('f4'), w.reshape(-1, 3).astype('i4'); t = int(count * a[L == c].sum() / a.sum())
        if len(f) > max(t, 50): v, f = fast_simplification.simplify(v, f, target_count=max(t, 50), agg=3, preserve_border=True)
        Vs.append(v); Fs.append(np.asarray(f, int) + n); Ls.append(np.full(len(f), c)); n += len(v)
    return _weld(np.concatenate(Vs).astype(float), np.concatenate(Fs), np.concatenate(Ls))


def reduce(V, F, L, count, care):
    """quadric edge collapse that keeps the borders between colours. care = weight per vertex: more triangles where it is high"""
    P = [tuple(p) for p in V.tolist()]; T = [list(f) for f in F.tolist()]; L = L.tolist(); vf = [set() for _ in P]; care = list(map(float, care)); alive = len(T)
    for t, f in enumerate(T):
        for v in f: vf[v].add(t)
    n = face_normals(V, F); A = np.linalg.norm(n, axis=1); n = n / np.maximum(A, 1e-12)[:, None]; d = -(n * V[F[:, 0]]).sum(1); h = np.c_[n, d]; K = np.einsum('ni,nj->nij', h, h) * (A / 2)[:, None, None]; Q = np.zeros((len(V), 4, 4))
    for i in range(3): np.add.at(Q, F[:, i], K)
    border = [set() for _ in P]; edges = {}
    for t, f in enumerate(T):
        for i in range(3): a, b = f[i], f[(i + 1) % 3]; edges.setdefault((a, b) if a < b else (b, a), []).append(t)
    for (a, b), ts in edges.items():
        if len(ts) == 2 and L[ts[0]] == L[ts[1]]: continue
        border[a].add(b); border[b].add(a); s = V[b] - V[a]; ln = s @ s
        for t in ts:                                                                                # walls that stand on the border: it stays where it is
            m = np.cross(s, n[t]); q = np.linalg.norm(m)
            if q > 1e-12: m = m / q; w = np.r_[m, -m @ V[a]]; w = np.outer(w, w) * ln * .5; Q[a] += w; Q[b] += w
    iu = np.triu_indices(4); Q = [tuple(x) for x in Q[:, iu[0], iu[1]].tolist()]; stamp = [0] * len(P); heap = []

    def err(q, p):
        x, y, z = p; a, b, c, d, e, f, g, h_, i, j = q; return x * (a * x + 2 * (b * y + c * z + d)) + y * (e * y + 2 * (f * z + g)) + z * (h_ * z + 2 * i) + j

    def best(q, a, b):
        """the place with the smallest error, or the best of the two ends and the middle"""
        A_, B, C, D, E, F_, G, H, I, _ = q; c0, c1, c2 = E * H - F_ * F_, C * F_ - B * H, B * F_ - C * E; det = A_ * c0 + B * c1 + C * c2; mid = tuple((s + t) / 2 for s, t in zip(a, b)); r2 = sum((s - t) ** 2 for s, t in zip(a, b)); tr = A_ + E + H
        if abs(det) > 1e-4 * tr ** 3:
            p = (-(c0 * D + c1 * G + c2 * I) / det, -(c1 * D + (A_ * H - C * C) * G + (B * C - A_ * F_) * I) / det, -(c2 * D + (B * C - A_ * F_) * G + (A_ * E - B * B) * I) / det)
            if sum((s - t) ** 2 for s, t in zip(p, mid)) < r2: return p
        return min((a, b, mid), key=lambda p: err(q, p))

    def push(a, b):
        ba, bb = border[a], border[b]; pa, pb = P[a], P[b]; fa, fb = len(ba) not in (0, 2), len(bb) not in (0, 2); q = tuple(s + t for s, t in zip(Q[a], Q[b]))
        if ba and bb:
            if b not in ba or (fa and fb) or ba & bb: return
            p = pa if fa else pb if fb else best(q, pa, pb)
        else: p = pa if ba else pb if bb else best(q, pa, pb)
        ln = sum((s - t) ** 2 for s, t in zip(pa, pb)); heapq.heappush(heap, ((max(err(q, p), 0) + EVEN * ln * ln) * max(care[a], care[b]), a, b, stamp[a], stamp[b], p, q))
    for a, b in edges: push(a, b)

    def normal(a, b, c):
        ux, uy, uz, vx, vy, vz = b[0] - a[0], b[1] - a[1], b[2] - a[2], c[0] - a[0], c[1] - a[1], c[2] - a[2]; return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx, max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, (ux - vx) ** 2 + (uy - vy) ** 2 + (uz - vz) ** 2)
    while heap and alive > count:
        _, a, b, sa, sb, p, q = heapq.heappop(heap)
        if stamp[a] != sa or stamp[b] != sb: continue
        both = vf[a] & vf[b]; na = {v for t in vf[a] for v in T[t]}; nb = {v for t in vf[b] for v in T[t]}
        if len((na & nb) - {a, b}) != len(both) or not both: continue                                 # the surface would pinch
        bad = False
        for v, o in ((a, b), (b, a)):
            for t in vf[v]:
                if t in both: continue
                f = [P[i] for i in T[t]]; x, y, z, _ = normal(*f); f[T[t].index(v)] = p; X, Y, Z, l2 = normal(*f); m0, m1 = (x * x + y * y + z * z) ** .5, (X * X + Y * Y + Z * Z) ** .5
                if x * X + y * Y + z * Z < .35 * m0 * m1 or m1 < .06 * l2: bad = True; break
            if bad: break
        if bad: continue
        for t in both:
            for v in T[t]: vf[v].discard(t)
        alive -= len(both)
        for t in vf[b]: T[t][T[t].index(b)] = a
        vf[a] |= vf[b]; vf[b] = set(); P[a] = p; Q[a] = q; care[a] = max(care[a], care[b])
        for v in border[b]: border[v].discard(b); border[v].add(a) if v != a else None
        border[a] = (border[a] | border[b]) - {a, b}; border[b] = set(); stamp[a] += 1; stamp[b] += 1
        ring = {v for t in vf[a] for v in T[t]} - {a}
        for v in ring: push(a, v)
    keep = sorted(set().union(*vf)); f = np.array([T[t] for t in keep]); u, w = np.unique(f, return_inverse=True); return np.array([P[i] for i in u]), w.reshape(-1, 3), np.array([L[t] for t in keep])


# ---------------------------------------------------------------- texture
def texture(painter, v, f, l, pal, ref, size=1024, cell=32, log=print):
    """-> picture, corner uv (faces, 3, 2). ref = (tree, points, normals) of the dense surface"""
    from .build import rasterize
    tree, RV, RN = ref; k = len(pal); tex = np.full((size, size, 3), 128, np.uint8); row = size // cell; uv = np.zeros((len(f), 3, 2))
    for c in range(k): y, x = divmod(c, row); tex[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell] = np.clip(pal[c], 0, 255).round()
    uv[:] = (np.c_[l % row, l // row][:, None] + .5) * cell / size; top = (-(-k // row)) * cell + 4
    n = face_normals(v, f); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; i, b = surface_samples(v, f, 250000, 3); p = (v[f[i]] * b[..., None]).sum(1); j = tree.query(p, workers=4)[1]; q = np.c_[p[:, :2], RV[j, 2]]; a, c, off = marks(painter, q, RN[j]); hit = np.bincount(i, (a > .3) & (off > 9), len(f)) / np.maximum(np.bincount(i, minlength=len(f)), 1) > .02
    hit &= np.abs(n[:, 2]) > .12; sg = np.sign(n[:, 2]).astype(int); pick = np.where(hit)[0]
    if not len(pick): return tex, uv
    e = {}; pairs = []
    for t in pick:
        for s in range(3): d = tuple(sorted((f[t, s], f[t, (s + 1) % 3]))); [pairs.append((t, o)) for o in e.get(d, []) if l[o] == l[t] and sg[o] == sg[t]]; e.setdefault(d, []).append(t)
    pairs = np.array(pairs, int).reshape(-1, 2); _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(f),) * 2), directed=False)
    m = (a > .3) & (off > 14); C, B = lab(c), lab(pal)[l[i]]; head = (p[:, 1] > painter.rig.neck) & (n[i, 2] > 0); print_ = (_shade_distance(C, lab(pal))[np.arange(len(p)), l[i]] > 1) & (C[:, 0] > B[:, 0] - 18); f_ = lambda q: np.bincount(i, m & q, len(f)); ink = f_(head) * 4 + f_(~head & print_) + f_(~head & ~print_) / 30 / len(i) * np.linalg.norm(face_normals(v, f), axis=1).sum() / 2; at = f[pick].ravel(); _, g = connected_components(coo_matrix((np.ones(3 * len(pick)), (np.repeat(np.arange(len(pick)), 3), len(pick) + at)), (len(pick) + len(v),) * 2), directed=False); g = g[:len(pick)]; big = np.bincount(g, ink[pick]) > 6e-5; hit[pick[~big[g]]] = False; pick = np.where(hit)[0]; parts = [np.where(hit & (comp == g))[0] for g in np.unique(comp[pick])]; pick = np.sort(np.concatenate(parts)) if parts else pick[:0]
    if not len(pick): return tex, uv
    box = []
    for t in parts: P = v[f[t]][..., :2] * [sg[t[0]], 1]; lo = P.reshape(-1, 2).min(0); box.append((t, P * [1, -1], np.array([lo[0], -P[..., 1].max()]), np.ptp(P.reshape(-1, 2), axis=0)))
    box.sort(key=lambda b: -b[3][1]); s = 1500.
    while True:                                                                                     # rows of boxes, as large as they fit
        x, y, h, at = 4, top, 0, []
        for _, _, _, wh in box:
            w_, h_ = np.ceil(wh * s).astype(int) + 8
            if x + w_ > size: x, y, h = 4, y + h, 0
            at.append((x, y)); x += w_; h = max(h, h_); over = x > size
            if over: break
        if not over and y + h <= size: break
        s *= .93
    for (t, P, lo, _), o in zip(box, at): uv[t] = ((P - lo) * s + np.array(o) + 4) / size
    log(len(pick), 'triangles keep a piece of the picture, in', len(parts), 'parts,', round(s), 'pixels per body height')
    F2 = np.arange(len(pick) * 3).reshape(-1, 3); I, B = rasterize(uv[pick].reshape(-1, 2), F2, size); M = I >= 0; t = pick[I[M]]; p = (v[f[t]] * B[M][..., None]).sum(1); j = tree.query(p, workers=4)[1]; p = np.c_[p[:, :2], RV[j, 2]]; a, c, off = marks(painter, p, RN[j]); base = pal[l[t]]
    a = (a * smooth(4, 11, off))[:, None]; tex[M] = np.clip(base * (1 - a) + c * a, 0, 255).round()
    free = np.zeros((size, size), bool); free[top:] = ~M[top:]; D, ix = ndi.distance_transform_edt(~M, return_indices=True); g = free & (D < 5); tex[g] = tex[ix[0][g], ix[1][g]]; return tex, uv


def _near_eyes(painter, p, count=0):
    if not painter.marks: return np.zeros(0, int)
    q = painter.marks.data; q = q[(np.abs(q[:, 0]) < .2) & (q[:, 1] >= np.percentile(q[:, 1], 40))]; return np.unique(cKDTree(p).query(q[::20], k=max(count, 1), workers=4)[1])


def _soft_face(painter, p, n, N, V, l, pal):
    """hard edges everywhere but in the face: a round cheek made of facets looks like a mask"""
    if not painter.marks: return n
    skin = np.bincount(np.repeat(l, 3)[_near_eyes(painter, p)], minlength=len(pal)).argmax()
    head = np.repeat(l == skin, 3) & (p[:, 1] > painter.rig.neck - .005); s = N[cKDTree(V).query(p, k=60, workers=4)[1]].mean(1); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
    t = (head * .85)[:, None]; n = n * (1 - t) + s * t; return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def make(painter, V, F, N, col, hair_cut, rig, triangles=2500, log=print):
    """dense painted mesh -> corner arrays (one vertex per triangle corner): positions, normals, uv, faces, texture"""
    V0, N0, col0 = V, N, col; V, F = skin(V, F); log('clean skin,', len(F), 'triangles')
    if len(F) > 150000: V, F = fast_simplification.simplify(V.astype('f4'), F.astype('i4'), target_count=150000, agg=3); V, F = V.astype(float), F.astype(int)
    N = vertex_normals(V, F); j = cKDTree(np.c_[V0, N0 * .006]).query(np.c_[V, N * .006], workers=4)[1]; col, material = col0[j], painter.vlabel[j]; facets = painter.c.get('picture') == 'low poly'
    if facets: _strands(painter, V, material, col)
    known = marks(painter, V, N)[0] < .1; face = _near_eyes(painter, V, 200); S, pal = flat_colours(V, F, col, known, material, face, small=2.5e-4 if facets else 5e-4, facets=facets); log(len(pal), 'flat colours'); v, f, l = cut(V, F[~hair_cut(V, F)], S); v, f, l = thin_out(v, f, l, max(16000, 3 * triangles)); log(len(f), 'triangles with clean borders')
    J = rig.J; ax = np.abs(v[:, 0]); y = v[:, 1]; bump = lambda t, w: np.exp(-(t / w) ** 2); arm = rig.arm(v); care = 1 + 3 * arm * (bump(ax - J['elb'][0], .025) + (ax > J['wri'][0] - .02)) + 3 * ~arm * (ax < .3) * bump(y - J['knee'][1], .025) + (6 * (painter.marks.query(v)[0] < .03) if painter.marks else 0) + (4 * (y > rig.neck) if facets else 0)      # goggles, a mask, strands: the head of a low-poly picture has the smallest parts
    v, f, l = reduce(v, f, l, triangles, care); log(len(f), 'triangles,', len(v), 'points'); tex, uv = texture(painter, v, f, l, pal, (cKDTree(V), V, N), log=log)
    n = face_normals(v, f); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; corner = v[f].reshape(-1, 3); n = _soft_face(painter, corner, np.repeat(n, 3, 0), N, V, l, pal); return corner, n, uv.reshape(-1, 2), np.arange(3 * len(f)).reshape(-1, 3), tex
