"""Sprite sheets: the skinned surface points drawn from 16 directions. Columns = frames, rows = directions (0 = facing the camera, then
turning until the character looks to the right of the picture)."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .rig import ANIMS, Rig, pose
from .util import rx, ry, turn

DIRS, CELL, SS, ELEV, SCALE, GROUND = 16, 256, 2, 10, .8, .9; S = CELL * SS


def render(P, N, C, yaw, light=(.80, .26)):
    """light = brightness in the shade and what the sun adds: a painted texture already has soft light in it, flat colours have none"""
    Q = (rx(np.radians(ELEV)) @ ry(yaw)).astype('f4'); q = turn(P, Q); m = turn(N, Q); l = np.array([-.35, .6, .72], 'f4'); l /= np.linalg.norm(l); sh = light[0] + light[1] * np.clip(m[:, 0] * l[0] + m[:, 1] * l[1] + m[:, 2] * l[2], 0, 1)
    front = np.where(m[:, 2] > -.15)[0]; x, y = (q[front, 0] * SCALE * S + S / 2).astype(int), (GROUND * S - q[front, 1] * SCALE * S).astype(int); ok = (x >= 0) & (x < S) & (y >= 0) & (y < S); front = front[ok]; pix = y[ok] * S + x[ok]
    key = ((q[front, 2] + 2) * 2e5).astype(np.int64) << 22 | np.arange(len(front)); buf = np.full(S * S, -1, np.int64); np.maximum.at(buf, pix, key); hit = buf >= 0
    j = front[buf[hit] & ((1 << 22) - 1)]; rgb = np.zeros((S * S, 3), 'f4'); rgb[hit] = C[j] * sh[j, None]; z = np.full(S * S, -9, 'f4'); z[hit] = q[j, 2]; hit = hit.reshape(S, S); rgb = rgb.reshape(S, S, 3); z = z.reshape(S, S)
    for size in (3, 5): near = ndi.minimum_filter(ndi.maximum_filter(z, size), size); gap = hit & (near - z > .025); hit_ = hit & ~gap; z = np.where(gap, near, z); solid = hit_ if size == 3 else solid & hit_      # a gap between the points of a sleeve shows the hair behind it
    full = ndi.binary_closing(hit, iterations=2); lb, _ = ndi.label(~full); full |= (np.bincount(lb.ravel()) < 420)[lb]; ix = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True); rgb = rgb[ix[0], ix[1]]      # closes pinholes, bleeds colour past the edge
    al = full.reshape(CELL, SS, CELL, SS).mean((1, 3)); rgb = rgb.reshape(CELL, SS, CELL, SS, 3).mean((1, 3)); return np.dstack([np.clip(rgb, 0, 255), al * 255]).astype(np.uint8)


_data = {}


def _load(folder):
    if folder not in _data: z = np.load(Path(folder) / 'samples.npz'); _data.clear(); _data[folder] = (Rig.load(Path(folder) / 'rig.pkl'), z['p'], z['n'], z['c'], {k[2:]: z[k] for k in z.files if k[:2] == 'w_'}, tuple(z['light'].tolist()) if 'light' in z.files else (.80, .26))
    return _data[folder]


def _frame(job):
    folder, name, i = job; rig, p, n, c, W, light = _load(folder); P, N = rig.skin(p, W, pose(name, i, ANIMS[name]), n); return name, i, [render(P, N, c, 2 * np.pi * d / DIRS, light) for d in range(DIRS)]


def sheets(folder, moves=None, workers=3, log=print):
    """writes <folder>/sheets/<move>.png. workers = processes, 0 = threads in this process"""
    f = Path(folder); (f / 'sheets').mkdir(exist_ok=True); moves = list(moves or ANIMS); out = {a: np.zeros((DIRS * CELL, ANIMS[a] * CELL, 4), np.uint8) for a in moves}
    jobs = [(str(f), a, i) for a in moves for i in range(ANIMS[a])]

    def put(results):
        for a, i, ims in results:
            for d, im in enumerate(ims): out[a][d * CELL:(d + 1) * CELL, i * CELL:(i + 1) * CELL] = im
    if workers:
        with ProcessPoolExecutor(workers) as ex: put(ex.map(_frame, jobs))
    else:
        _data.clear(); _load(str(f))
        with ThreadPoolExecutor(4) as ex: put(ex.map(_frame, jobs))
        _data.clear()
    for a in moves: Image.fromarray(out[a]).save(f / f'sheets/{a}.png')
    log('sprite sheets', ', '.join(moves)); return out
