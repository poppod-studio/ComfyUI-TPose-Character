"""Small numeric helpers shared by the other modules."""
import numpy as np
from scipy import ndimage as ndi


def smooth(a, b, x):
    """0 at a, 1 at b, smooth in between (a > b flips the direction)."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rx(a): return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
def ry(a): return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
def rz(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def blur(a, sigma):
    """Gaussian blur of a 2D array; wide blurs run on a reduced copy."""
    if sigma < 6:
        return ndi.gaussian_filter(a, sigma, truncate=3)
    q = int(sigma // 3); h, w = a.shape; H = -(-h // q) * q; W = -(-w // q) * q
    b = np.pad(a, ((0, H - h), (0, W - w)), mode='edge').reshape(H // q, q, W // q, q).mean((1, 3))
    b = ndi.gaussian_filter(b, sigma / q, truncate=3)
    grid = np.meshgrid((np.arange(h) + .5) / q - .5, (np.arange(w) + .5) / q - .5, indexing='ij')
    return ndi.map_coordinates(b, grid, order=1, mode='nearest')


def lab(rgb):
    """sRGB 0..255 -> CIE Lab."""
    c = np.asarray(rgb, float) / 255; c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def face_normals(V, F):
    t = V[F]; return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


def vertex_normals(V, F):
    n = face_normals(V, F); o = np.zeros_like(V)
    for i in range(3): np.add.at(o, F[:, i], n)
    return o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)


def surface_samples(V, F, count, seed=1):
    """Random surface points: face index and barycentric weights."""
    g = np.random.default_rng(seed); a = np.linalg.norm(face_normals(V, F), axis=1)
    i = g.choice(len(F), count, p=a / a.sum()); r = np.sqrt(g.random(count)); s = g.random(count)
    return i, np.stack([1 - r, r * (1 - s), r * s], 1)


def turn(p, M):
    """points (n, 3) times a 3x3 matrix, like p @ M.T, but safe in several threads: OpenBLAS in numpy 2.4 for Windows crashes there"""
    return np.einsum('ij,kj->ik', p, M)
