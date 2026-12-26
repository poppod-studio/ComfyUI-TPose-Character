"""A sheet in A-pose (arms slanting down) works too: the shape is made from the pictures as they are, then the arms are raised to the T,
on the mesh and in the front and back pictures alike. Everything after that only knows the T-pose."""
import numpy as np
from scipy import ndimage as ndi
from .util import smooth

LEVEL, STEEP = 20, 62                                                       # degrees below the horizontal: less is a T-pose already, more is an arm along the body


def _runs(row):
    d = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0])); return d[::2], d[1::2]


def frame(mask):
    """sole row, height, middle column of the head"""
    r = np.where(mask.sum(1) > 4)[0]; h = r[-1] - r[0]; hd = np.where(mask[r[0] + int(.05 * h):r[0] + int(.25 * h)].any(0))[0]; return r[-1], h, (hd[0] + hd[-1]) / 2


def find(mask):
    """how the arms hang in a front or back silhouette: angle, turning point, arm pit, radius (unit = body height, x = distance from the middle); None when they do not hang free of the body"""
    b, h, cx = frame(mask); out = []
    for s in (1, -1):
        rows = []; pit = None
        for i in range(b - int(.9 * h), b - int(.3 * h)):
            a, e = _runs(mask[i]); x0, x1 = ((a - cx) / h, (e - cx) / h) if s > 0 else ((cx - e[::-1]) / h, (cx - a[::-1]) / h)
            body = np.where((x0 < .03) & (x1 > -.03))[0]; j = body[-1] + 1 if len(body) else len(x0); j += int(np.argmax(x0[j:] - x1[j - 1:-1])) if j < len(x0) else 0      # the widest gap is the one between body and arm, others are in the clothes
            if j < len(x0) and x0[j] - x1[j - 1] > .003 and x1[-1] - x0[j] > .02: rows.append((i, x1[j - 1], x0[j], x1[-1]))
            elif len(rows) > .06 * h: break
            else: rows = []
        if len(rows) < .06 * h: return None
        pit = np.array([(rows[0][1] + rows[0][2]) / 2, (b - rows[0][0]) / h]); P = np.concatenate([np.c_[np.linspace(x0, x1, 24), np.full(24, (b - i) / h)] for i, _, x0, x1 in rows]); w = np.repeat([x1 - x0 for _, _, x0, x1 in rows], 24)
        full = np.ones(len(P), bool)
        for _ in range(4):                                                                              # the rows cut the root of the arm at a slant, which pulls the axis down: only the part with its whole cross-section counts
            q, v = P[full], w[full]; c = (q * v[:, None]).sum(0) / v.sum(); d = np.linalg.eigh(np.einsum('ni,nj,n->ij', q - c, q - c, v))[1][:, -1]; d = d * np.sign(d[0]); full = (P - [rows[0][3], pit[1]]) @ d > 0
            if full.mean() < .2: break
        out.append((float(np.degrees(np.arctan2(-d[1], d[0]))), *c, *pit))
    ang, x, y, px, py = np.mean(out, 0)
    if abs(out[0][0] - out[1][0]) > 15 or ang > STEEP: return None
    d = np.array([np.cos(np.radians(ang)), -np.sin(np.radians(ang))]); n = np.array([-d[1], d[0]]); u = d @ (px - x, py - y); r = abs(n @ (px - x, py - y)); foot = np.array([x, y]) + d * u; return dict(angle=float(ang), pivot=(foot - .5 * r * d).tolist(), pit=[float(px), float(py)], radius=float(r))


def _weight(a, x, y):
    """how much of the turn a point takes (x >= 0): all of it on the arm, none on the body. The arm and the body part along the line that halves the angle between them"""
    t = np.radians(a['angle']); px, py = a['pit']; r = a['radius']; u = (x - px) * np.cos(t) - (y - py) * np.sin(t); b = (t + np.pi / 2) / 2; along = (x - px) * np.cos(b) - (y - py) * np.sin(b); off = (x - px) * np.sin(b) + (y - py) * np.cos(b)
    w = np.clip(.25 * along, .0005, .01); return smooth(-.9 * r, .9 * r, u) * np.where(along > 0, np.clip(off / w * .5 + .5, 0, 1), 1)


def _turned(a, x, y, w):
    t = np.radians(a['angle']) * w; cx, cy = a['pivot']; c, s = np.cos(t), np.sin(t); return cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c


def raise_arms(a, P, N=None):
    """points (and normals) of the mesh in A-pose -> T-pose"""
    P = P.copy(); g = np.where(P[:, 0] < 0, -1., 1.); x = np.abs(P[:, 0]); w = _weight(a, x, P[:, 1]); X, Y = _turned(a, x, P[:, 1], w); P[:, 0], P[:, 1] = g * X, Y
    if N is None: return P
    N = N.copy(); t = np.radians(a['angle']) * w; nx, ny = g * N[:, 0], N[:, 1].copy(); N[:, 0], N[:, 1] = g * (nx * np.cos(t) - ny * np.sin(t)), nx * np.sin(t) + ny * np.cos(t); return P, N


def lower_arms(a, P):
    """points of the arms in T-pose -> where they are in the pictures of the A-pose"""
    P = P.copy(); g = np.where(P[:, 0] < 0, -1., 1.); X, Y = _turned(a, np.abs(P[:, 0]), P[:, 1], -1.); P[:, 0], P[:, 1] = g * X, Y; return P


def straighten(a, image, mask):
    """the front or back picture with the arms raised"""
    b, h, cx = frame(mask); R, C = np.mgrid[:mask.shape[0], :mask.shape[1]]; x = (C - cx) / h; y = (b - R) / h; q = (np.abs(x) > .3 * a['pit'][0]) & (y > a['pit'][1] - 1.2 * np.hypot(*a['pit'])) ; g = np.where(x[q] < 0, -1., 1.); X, Y = np.abs(x[q]), y[q]
    W = np.linspace(1, 0, 33); f = [_weight(a, *_turned(a, X, Y, -w)) - w for w in W]; best = np.full(len(X), np.nan)                       # which share of the turn brings a point of the picture here?
    for i in range(32):
        s = np.isnan(best) & (f[i] <= 0) & (f[i + 1] >= 0); d = f[i + 1] - f[i]; best[s] = W[i] - np.where(d > 1e-9, -f[i] / np.maximum(d, 1e-9), 0)[s] / 32
    sx, sy = _turned(a, X, Y, -np.nan_to_num(best)); r, c = b - sy * h, cx + g * sx * h; soft = ndi.binary_dilation(mask, iterations=2); out = image.copy(); near = ndi.map_coordinates(soft.astype('f4'), [r, c], order=0) > 0; near &= ~np.isnan(best)
    v = np.stack([ndi.map_coordinates(image[..., k].astype('f4'), [r, c], order=1, mode='nearest') for k in range(3)], 1); out[q] = np.where(near[:, None], v, 255).round().clip(0, 255).astype(np.uint8); return out


def silhouette(P, size=600):
    """front outline of a normalized mesh from points on it"""
    m = np.zeros((size + 41, 2 * size), bool); m[np.clip(size + 20 - (P[:, 1] * size).astype(int), 0, size + 40), np.clip((P[:, 0] * size + size).astype(int), 0, 2 * size - 1)] = 1; return ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))


def faces_left(mask):
    """side view: the toes point to the left"""
    b, h, _ = frame(mask); x = lambda lo, hi: np.where(mask[b - int(hi * h):b - int(lo * h)].any(0))[0]; foot, shin = x(0, .05), x(.09, .16); return bool(shin[0] - foot[0] > foot[-1] - shin[-1])
