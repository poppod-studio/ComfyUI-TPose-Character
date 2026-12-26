"""Read and write binary glTF with numpy and Pillow only."""
import io, json, struct
import numpy as np
from PIL import Image

_DT = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; _N = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def read(path):
    """all meshes of a GLB joined: vertices, faces, uv or None, base colour image or None (node transforms are applied)"""
    b = open(path, 'rb').read(); off = 12; js = bin_ = None
    while off < len(b):
        n, t = struct.unpack_from('<II', b, off); d = b[off + 8:off + 8 + n]; off += 8 + n
        if t == 0x4E4F534A: js = json.loads(d)
        elif bin_ is None: bin_ = d

    def acc(i):
        a = js['accessors'][i]; v = js['bufferViews'][a['bufferView']]; dt = np.dtype(_DT[a['componentType']]); k = _N[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 0) or dt.itemsize * k
        return np.ndarray((a['count'], k), dt, bin_, o, (st, dt.itemsize)).copy()

    def local(x):
        if 'matrix' in x: return np.array(x['matrix'], float).reshape(4, 4).T
        M = np.eye(4); a, b_, c, d = x.get('rotation', (0, 0, 0, 1)); R = np.array([[1 - 2 * (b_ * b_ + c * c), 2 * (a * b_ - c * d), 2 * (a * c + b_ * d)], [2 * (a * b_ + c * d), 1 - 2 * (a * a + c * c), 2 * (b_ * c - a * d)], [2 * (a * c - b_ * d), 2 * (b_ * c + a * d), 1 - 2 * (a * a + b_ * b_)]])
        M[:3, :3] = R * np.array(x.get('scale', (1, 1, 1))); M[:3, 3] = x.get('translation', (0, 0, 0)); return M
    Vs, Fs, Us, tex, n = [], [], [], None, 0; nodes = js.get('nodes', [])

    def walk(i, M):
        nonlocal n, tex
        x = nodes[i]; M = M @ local(x)
        if 'mesh' in x:
            for pr in js['meshes'][x['mesh']]['primitives']:
                at = pr['attributes']; v = acc(at['POSITION']).astype(float) @ M[:3, :3].T + M[:3, 3]; Vs.append(v); Fs.append((acc(pr['indices']).reshape(-1, 3) if 'indices' in pr else np.arange(len(v)).reshape(-1, 3)).astype(np.int64) + n); n += len(v)
                Us.append(acc(at['TEXCOORD_0']) if 'TEXCOORD_0' in at else np.zeros((len(v), 2)))
                try: im = js['images'][js['textures'][js['materials'][pr['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]; w = js['bufferViews'][im['bufferView']]; o = w.get('byteOffset', 0); tex = np.asarray(Image.open(io.BytesIO(bin_[o:o + w['byteLength']])).convert('RGB'))
                except (KeyError, IndexError): pass
        for c in x.get('children', []): walk(c, M)
    for r in js['scenes'][js.get('scene', 0)]['nodes']: walk(r, np.eye(4))
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Us) if tex is not None else None, tex


def write_character(path, name, V, N, UV, F, joints, weights, bones, parent, pivots, clips, texture, quality=92, material='body'):
    """skinned mesh + one texture + animations. clips: {name: (times, [(quaternions per bone, hip height)])}"""
    buf = bytearray(); bv = []; ac = []

    def acc(a, ty, ct, target=None, minmax=False):
        while len(buf) % 4: buf.append(0)
        b = a.tobytes(); bv.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(b), **({'target': target} if target else {})}); buf.extend(b); e = {'bufferView': len(bv) - 1, 'componentType': ct, 'count': len(a), 'type': ty}
        if minmax: e.update(min=np.atleast_1d(a.min(0)).tolist(), max=np.atleast_1d(a.max(0)).tolist())
        ac.append(e); return len(ac) - 1
    f4 = lambda a: np.ascontiguousarray(a, '<f4'); small = len(V) < 65536
    at = {'POSITION': acc(f4(V), 'VEC3', 5126, 34962, True), 'NORMAL': acc(f4(N), 'VEC3', 5126, 34962), 'TEXCOORD_0': acc(f4(UV), 'VEC2', 5126, 34962), 'JOINTS_0': acc(np.ascontiguousarray(joints, 'u1'), 'VEC4', 5121, 34962), 'WEIGHTS_0': acc(f4(weights), 'VEC4', 5126, 34962)}
    ind = acc(np.ascontiguousarray(F.reshape(-1), '<u2' if small else '<u4'), 'SCALAR', 5123 if small else 5125, 34963)
    ibm = np.tile(np.eye(4), (len(bones), 1, 1)); ibm[:, 3, :3] = [-np.array(pivots[b]) for b in bones]; ib = acc(f4(ibm.reshape(-1, 16)), 'MAT4', 5126); nodes = []
    for b in bones:
        x = {'name': b, 'translation': (np.array(pivots[b], float) - np.array(pivots[parent[b]] if parent[b] else (0, 0, 0), float)).tolist()}; ch = [i for i, c in enumerate(bones) if parent[c] == b]
        nodes.append({**x, 'children': ch} if ch else x)
    nodes.append({'name': name, 'mesh': 0, 'skin': 0}); an = []
    for a, (t, keys) in clips.items():
        ti = acc(f4(t), 'SCALAR', 5126, minmax=True); S = []; C = []
        for b in keys[0][0]:
            q = np.array([k[0][b] for k in keys])
            for i in range(1, len(q)): q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
            S.append({'input': ti, 'output': acc(f4(q), 'VEC4', 5126)}); C.append({'sampler': len(S) - 1, 'target': {'node': bones.index(b), 'path': 'rotation'}})
        S.append({'input': ti, 'output': acc(f4(np.array([[0, k[1], 0] for k in keys])), 'VEC3', 5126)}); C.append({'sampler': len(S) - 1, 'target': {'node': 0, 'path': 'translation'}}); an.append({'name': a, 'samplers': S, 'channels': C})
    im = io.BytesIO(); Image.fromarray(texture).save(im, 'JPEG', quality=quality, subsampling=0); im = im.getvalue()
    while len(buf) % 4: buf.append(0)
    bv.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(im)}); buf.extend(im)
    while len(buf) % 4: buf.append(0)
    js = {'asset': {'version': '2.0', 'generator': 'ComfyUI-TPose-Character'}, 'scene': 0, 'scenes': [{'nodes': [0, len(nodes) - 1]}], 'nodes': nodes, 'meshes': [{'name': name, 'primitives': [{'attributes': at, 'indices': ind, 'material': 0}]}],
          'skins': [{'joints': list(range(len(bones))), 'inverseBindMatrices': ib, 'skeleton': 0}], 'materials': [{'name': material, 'doubleSided': True, 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0, 'roughnessFactor': .75}}],
          'textures': [{'source': 0, 'sampler': 0}], 'samplers': [{'magFilter': 9729, 'minFilter': 9987}], 'images': [{'bufferView': len(bv) - 1, 'mimeType': 'image/jpeg'}], 'animations': an, 'accessors': ac, 'bufferViews': bv, 'buffers': [{'byteLength': len(buf)}]}
    jb = json.dumps(js, separators=(',', ':')).encode(); jb += b' ' * (-len(jb) % 4); size = 28 + len(jb) + len(buf)
    with open(path, 'wb') as f: f.write(struct.pack('<IIIII', 0x46546C67, 2, size, len(jb), 0x4E4F534A) + jb + struct.pack('<II', len(buf), 0x4E4942) + bytes(buf))
    return size
