"""Step 2. shape + material map + prepared sheet -> game-ready character: UV, texture, a humanoid skeleton, 5 moves (character.glb and .fbx), and
coloured surface points for the sprites (samples.npz)."""
import io, json, time
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import fast_simplification, xatlas
from . import apose, fbx, glb, lowpoly
from .paint import Painter
from .rig import Rig, PARENT, ARMS, pose, normalize, ANIMS
from .util import vertex_normals, surface_samples


STYLES = 'smooth', 'low poly'


def load_sheet(folder):
    f = Path(folder); c = json.load(open(f / 'char.json')); views = {n: np.asarray(Image.open(f / f'ref/{n}.png').convert('RGB')) for n in ('front', 'side', 'back')}; z = np.load(f / 'classes.npz'); return c, views, {n: z[n].astype(int) for n in views}, {n: z['detail_' + n] for n in views}


def texture_points(mesh, count=1500000):
    """coloured points of the TRELLIS.2 result"""
    V, F, UV, im = mesh; i, b = surface_samples(V, F, count, 0); q = (UV[F[i]] * b[..., None]).sum(1); h, w = im.shape[:2]; n = np.cross(V[F[i, 1]] - V[F[i, 0]], V[F[i, 2]] - V[F[i, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return (V[F[i]] * b[..., None]).sum(1), n, im[np.clip((q[:, 1] % 1 * h).astype(int), 0, h - 1), np.clip((q[:, 0] % 1 * w).astype(int), 0, w - 1)].astype('f4')


def lookup(ref, p, n):
    P, N, C = ref; d, j = cKDTree(np.c_[P, N * .012]).query(np.c_[p, n * .012], k=6, workers=4); w = 1 / (d + 2e-3); return (C[j] * w[..., None]).sum(1) / w.sum(1)[:, None]


def weld(V, F):
    """one vertex per place: the shape comes with cracks between its parts, and the simplifier would open them"""
    _, i, w = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); F = w.reshape(-1)[F]; return V[i], F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def _outward(v, tri, V, N):
    """the simplifier folds a few triangles over: turn those round, or they are holes in the surface"""
    m = (np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]) * N[cKDTree(V).query(v[tri].mean(1), workers=4)[1]]).sum(1) < 0; tri = tri.copy(); tri[m] = tri[m][:, ::-1]; return tri


def rasterize(uv, F, size):
    """for every texel inside a triangle (plus a small margin): face index and barycentric weights"""
    I = np.full((size, size), -1, np.int32); B = np.zeros((size, size, 3), 'f4'); q = uv * size - .5
    for t, f in enumerate(F):
        a, b, c = q[f]; x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0); x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), size - 1); D = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(D) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / D; w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / D; w0 = 1 - w1 - w2; m = (w0 > -.02) & (w1 > -.02) & (w2 > -.02)
        if m.any(): I[Y[m], X[m]] = t; B[Y[m], X[m]] = np.stack([w0[m], w1[m], w2[m]], 1)
    return I, B


def animation_clips(rig, v, W):
    def key(d):
        P = np.zeros_like(v)
        for b, (X, t) in rig.bones(d).items(): P += W[b][:, None] * (v @ X.T + t)
        return {b: Rotation.from_matrix(m).as_quat() for b, m in rig.rotations(d).items()}, d['up'] - np.percentile(P[:, 1], .1)
    out = {}
    for a, fr, dur in (('idle', np.arange(17) / 4, 2.), ('walk', np.arange(25) / 3, 1.), ('run', np.arange(25) / 3, .6), ('jump', [0, 1, 2, 3], 1.), ('sit', np.linspace(-1, 4, 13), .5)):
        k = [key(pose(a, int(i) if a == 'jump' else i, ANIMS[a])) for i in fr]; out[a] = (np.linspace(0, dur, len(k)), k)
    return out


def build(folder, shape, materials, out=None, faces=24000, texture=2048, name='Character', samples=600000, sprites=True, log=print, style='smooth', low_faces=2500):
    """shape and materials are GLB paths or (vertices, faces, uv, texture) tuples; folder is the one filled by sheet.prepare(). Returns the path of the GLB.
    style 'low poly' gives low_faces triangles with hard edges and flat colours instead (faces and texture are not used then)."""
    if style not in STYLES: raise ValueError(f'style must be one of {STYLES}')
    t0 = time.time(); say = lambda *a: log(f'{time.time() - t0:5.1f}s', *a); f = Path(folder); out = Path(out or f / 'character.glb'); c, views, classes, detail = load_sheet(f)
    V, F, _, _ = shape if isinstance(shape, tuple) else glb.read(shape); M = materials if isinstance(materials, tuple) else glb.read(materials)
    if M[3] is None: raise ValueError('the material mesh has no texture')
    V, F = weld(V, F); ref = texture_points(M)
    if c.get('mirror'): V, F, ref = V * [-1, 1, 1], F[:, ::-1], (ref[0] * [-1, 1, 1], ref[1] * [-1, 1, 1], ref[2])
    V, norm = normalize(V, c); ref = (norm(ref[0]), ref[1], ref[2])
    if c.get('apose'):
        i, b = surface_samples(V, F, samples); pose = apose.find(apose.silhouette((V[F[i]] * b[..., None]).sum(1))) or c['apose']; V = apose.raise_arms(pose, V); ref = (*apose.raise_arms(pose, ref[0], ref[1]), ref[2]); c['apose'] = pose; say('arms raised by', round(pose['angle'], 1), 'degrees')
    N = vertex_normals(V, F); i, b = surface_samples(V, F, samples); hp = (V[F[i]] * b[..., None]).sum(1); hn = (N[F[i]] * b[..., None]).sum(1); hn /= np.linalg.norm(hn, axis=1, keepdims=True) + 1e-9
    rig = Rig(c, V, hp); say('joints', {k: np.round(v, 3).tolist() for k, v in rig.J.items()}, 'arm swing', rig.down); painter = Painter(c, rig, views, classes, detail, hp, hn, lookup(ref, hp, hn), (V, F, N, lookup(ref, V, N)), say)
    low = style == 'low poly'

    def stuck(p, f, hair, W):
        """triangles between hair and an arm: hair that lies on an arm is one surface with it, and would be pulled along like a curtain"""
        a = sum(W[k] for k in ARMS); return (a[f].max(1) > .6) & (np.where(hair[f] > .5, W['Head'][f], 0).max(1) > .35)
    cut = lambda p, f: stuck(p, f, h := painter.hair(p), rig.weights(p, h)) if c['hair'] else np.zeros(len(f), bool)
    if low:
        v, n, uv, tri, tex = lowpoly.make(painter, V, F, N, painter.colour(V, N), cut, rig, low_faces, say); Image.fromarray(tex).save(f / 'texture.png')
    else:
        v, tri = fast_simplification.simplify(V.astype('f4'), F.astype('i4'), target_count=faces, agg=3); tri = _outward(v, tri.astype(int), V, N); vm, idx, uv = xatlas.parametrize(v, tri.astype('u4')); tri = idx.astype(int); v = v[vm].astype(float); d, j = cKDTree(V).query(v, k=4, workers=4); n = (N[j] * (1 / (d + 1e-5))[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)
        say(len(tri), 'triangles,', len(v), 'vertices'); I, B = rasterize(uv, tri, texture); m = I >= 0; q = tri[I[m]]; w = B[m][..., None]; p = (v[q] * w).sum(1); pn = (n[q] * w).sum(1); pn /= np.linalg.norm(pn, axis=1, keepdims=True) + 1e-9
        col = painter.colour(p, pn); say(len(p), 'texels painted'); tex = np.zeros((texture, texture, 3)); tex[m] = col; ix = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); tex = np.clip(tex[ix[0], ix[1]], 0, 255).astype(np.uint8); Image.fromarray(tex).save(f / 'texture.png')
    hair = painter.hair(v); W = rig.weights(v, hair); bones = list(PARENT); Wm = np.zeros((len(v), len(bones)))
    for k, w in W.items(): Wm[:, bones.index(k)] = w
    if c['hair'] and not low: q = stuck(v, tri, hair, W); tri = tri[~q]; say('cut', int(q.sum()), 'triangles between hair and arms')
    top = np.argsort(-Wm, 1)[:, :4]; tw = np.take_along_axis(Wm, top, 1); tw /= tw.sum(1, keepdims=True); top[tw == 0] = 0
    clips = animation_clips(rig, v, W); args = v, n, uv, tri, top, tw, bones, PARENT, rig.pivots(), clips; jpg = io.BytesIO(); Image.fromarray(tex).save(jpg, 'JPEG', quality=95, subsampling=0); out.with_suffix('.jpg').write_bytes(jpg.getvalue())
    size = glb.write_character(out, name, *args, tex, 95 if low else 92, 'low poly' if low else 'body'), fbx.write_character(out.with_suffix('.fbx'), name, *args, jpg.getvalue()); say('wrote', out.name, 'and .fbx', *(round(x / 1e6, 2) for x in size), 'MB')
    if sprites and low:
        i, b = surface_samples(v, tri, int(2.5 * samples), 2); mix = lambda x: (x[tri[i]] * b[..., None]).sum(1); q = np.clip((mix(uv) * len(tex)).astype(int), 0, len(tex) - 1); P = Wm / Wm.sum(1, keepdims=True); w = mix(P).astype('f4')
        np.savez(f / 'samples.npz', p=mix(v).astype('f4'), n=mix(n).astype('f4'), c=tex[q[:, 1], q[:, 0]].astype('f4'), light=(.62, .5), **{'w_' + k: w[:, bones.index(k)] for k in W}); rig.save(f / 'rig.pkl'); say('sprite points saved')
    elif sprites:
        i, b = surface_samples(V, F, int(2.5 * samples), 2); sp = (V[F[i]] * b[..., None]).sum(1); sn = (N[F[i]] * b[..., None]).sum(1); sn /= np.linalg.norm(sn, axis=1, keepdims=True) + 1e-9
        hair = painter.hair(sp); W = rig.weights(sp, hair); keep = (hair < .4) | (sum(W[k] for k in ARMS) < .3); sp, sn = sp[keep], sn[keep]      # hair stuck to a sleeve would show as specks
        np.savez(f / 'samples.npz', p=sp.astype('f4'), n=sn.astype('f4'), c=painter.colour(sp, sn).astype('f4'), **{'w_' + k: x[keep] for k, x in W.items()}); rig.save(f / 'rig.pkl'); say('sprite points saved')
    return str(out)
