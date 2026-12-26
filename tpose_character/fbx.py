"""Write a skinned, animated character as binary FBX 7.4 with numpy only: for Unity (Humanoid), Unreal, Blender, Maya and the Mixamo upload."""
import struct, zlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TICK = 46186158000                                                          # FBX time units per second
_FILE_ID = b'\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1'; _TIME_ID = '1970-01-01 10:00:00:000'      # the footer belongs to this pair
_FOOT_ID = b'\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e'; _FOOT_END = b'\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b'


class L(int):
    """a 64 bit whole number"""


def _prop(v):
    if isinstance(v, bool): return b'C' + struct.pack('<?', v)
    if isinstance(v, L): return b'L' + struct.pack('<q', v)
    if isinstance(v, (int, np.integer)): return b'I' + struct.pack('<i', v)
    if isinstance(v, (float, np.floating)): return b'D' + struct.pack('<d', v)
    if isinstance(v, str): b = v.encode(); return b'S' + struct.pack('<I', len(b)) + b
    if isinstance(v, bytes): return b'R' + struct.pack('<I', len(v)) + v
    v = np.ascontiguousarray(v).reshape(-1); code = {'f8': b'd', 'f4': b'f', 'i4': b'i', 'i8': b'l'}[v.dtype.str[1:]]; raw = v.tobytes(); z = zlib.compress(raw, 1)
    return code + (struct.pack('<III', len(v), 1, len(z)) + z if len(z) < len(raw) else struct.pack('<III', len(v), 0, len(raw)) + raw)


def _node(name, props, children, at):
    """bytes of one record that starts at file position `at`"""
    n = name.encode(); P = b''.join(map(_prop, props)); pos = at + 13 + len(n) + len(P); out = []
    for c in children: b = _node(*c, pos); out.append(b); pos += len(b)
    if children or not props or name in ('AnimationStack', 'AnimationLayer'): out.append(b'\0' * 13); pos += 13
    return struct.pack('<IIIB', pos, len(props), len(P), len(n)) + n + P + b''.join(out)


def N(name, *props, c=()): return name, props, list(c)
def P70(*rows): return N('Properties70', c=[N('P', *r) for r in rows])
def _num(name, v): return name, 'double', 'Number', '', float(v)
def _vec(name, kind, v, flag='A'): return (name, kind, '', flag, *map(float, v))
def _id(name, kind): return f'{name}\0\1{kind}'


def _curves(times, keys, fps=30):
    """keys on an even grid: straight lines between them then follow the rotation exactly enough"""
    t = np.linspace(times[0], times[-1], max(2, int(round((times[-1] - times[0]) * fps)) + 1)); times = np.asarray(times, float)
    deg = {b: np.degrees(np.unwrap(Slerp(times, Rotation.from_quat([k[0][b] for k in keys]))(t).as_euler('xyz'), axis=0)) for b in keys[0][0]}
    return t, deg, np.interp(t, times, [k[1] for k in keys])


def write_character(path, name, V, Nv, UV, F, joints, weights, bones, parent, pivots, clips, texture_png, scale=100.):
    """same arguments as glb.write_character, with the texture as PNG or JPEG bytes. Unity only uses it by itself when a picture with the name of the file lies beside it; one unit of the mesh becomes `scale` centimetres"""
    ids = iter(range(1000000, 10**9)); new = lambda: L(next(ids)); obj = []; con = []; link = lambda a, b, p=None: con.append(N('C', 'OP', a, b, p) if p else N('C', 'OO', a, b)); f8 = lambda a: np.asarray(a, '<f8'); i4 = lambda a: np.asarray(a, '<i4'); root = L(0)
    _, first, w = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); w = w.reshape(-1); keep = (w[F[:, 0]] != w[F[:, 1]]) & (w[F[:, 1]] != w[F[:, 2]]) & (w[F[:, 0]] != w[F[:, 2]]); F = F[keep]; G = w[F]; X = V[first] * scale      # one vertex per place, UV seams stay in the UV layer
    poly = G.copy(); poly[:, 2] = ~poly[:, 2]; mesh, model, mat, tex, vid = (new() for _ in range(5)); layer = lambda kind, *c: N(kind, 0, c=[N('Version', 101), N('Name', ''), *c]); el = lambda t: N('LayerElement', c=[N('Type', t), N('TypedIndex', 0)])
    obj.append(N('Geometry', mesh, _id(name, 'Geometry'), 'Mesh', c=[N('Vertices', f8(X)), N('PolygonVertexIndex', i4(poly)), N('GeometryVersion', 124),
        layer('LayerElementNormal', N('MappingInformationType', 'ByPolygonVertex'), N('ReferenceInformationType', 'Direct'), N('Normals', f8(Nv[F]))),
        layer('LayerElementUV', N('MappingInformationType', 'ByPolygonVertex'), N('ReferenceInformationType', 'IndexToDirect'), N('UV', f8(np.c_[UV[:, 0], 1 - UV[:, 1]])), N('UVIndex', i4(F))),
        layer('LayerElementMaterial', N('MappingInformationType', 'AllSame'), N('ReferenceInformationType', 'IndexToDirect'), N('Materials', i4([0]))), N('Layer', 0, c=[N('Version', 100), el('LayerElementNormal'), el('LayerElementUV'), el('LayerElementMaterial')])]))
    obj.append(N('Model', model, _id(name, 'Model'), 'Mesh', c=[N('Version', 232), P70(('DefaultAttributeIndex', 'int', 'Integer', '', 0)), N('Shading', True), N('Culling', 'CullingOff')])); link(model, root); link(mesh, model)
    obj.append(N('Material', mat, _id('body', 'Material'), '', c=[N('Version', 102), N('ShadingModel', 'phong'), N('MultiLayer', 0), P70(_vec('DiffuseColor', 'Color', (1, 1, 1)), _num('DiffuseFactor', 1), _vec('SpecularColor', 'Color', (0, 0, 0)), _num('SpecularFactor', 0), _num('Shininess', 5))])); link(mat, model)
    file = Path(path).stem + ('.png' if texture_png[:4] == b'\x89PNG' else '.jpg')
    obj.append(N('Video', vid, _id(name + '_color', 'Video'), 'Clip', c=[N('Type', 'Clip'), P70(('Path', 'KString', 'XRefUrl', '', file)), N('UseMipMap', 0), N('Filename', file), N('RelativeFilename', file), N('Content', texture_png)]))
    obj.append(N('Texture', tex, _id(name + '_color', 'Texture'), '', c=[N('Type', 'TextureVideoClip'), N('Version', 202), N('TextureName', _id(name + '_color', 'Texture')), P70(('UseMaterial', 'bool', '', '', 1)), N('Media', _id(name + '_color', 'Video')), N('FileName', file), N('RelativeFilename', file), N('ModelUVTranslation', 0., 0.), N('ModelUVScaling', 1., 1.), N('Texture_Alpha_Source', 'None'), N('Cropping', 0, 0, 0, 0)])); link(tex, mat, 'DiffuseColor'); link(vid, tex)
    # skeleton: every bone starts without rotation, in the T-pose
    B = {}; at = {b: np.array(pivots[b], float) * scale for b in bones}; mtx = lambda t: f8(np.r_[np.eye(4)[:3].ravel(), t, 1.]); pose = [N('PoseNode', c=[N('Node', model), N('Matrix', mtx((0, 0, 0)))])]
    for b in bones:
        B[b], a = new(), new(); obj.append(N('NodeAttribute', a, _id(b, 'NodeAttribute'), 'LimbNode', c=[P70(_num('Size', 3)), N('TypeFlags', 'Skeleton')])); up = parent[b]
        obj.append(N('Model', B[b], _id(b, 'Model'), 'LimbNode', c=[N('Version', 232), P70(('InheritType', 'enum', '', '', 1), ('DefaultAttributeIndex', 'int', 'Integer', '', 0), _vec('Lcl Translation', 'Lcl Translation', at[b] - (at[up] if up else 0)), _vec('Lcl Rotation', 'Lcl Rotation', (0, 0, 0)), _vec('Lcl Scaling', 'Lcl Scaling', (1, 1, 1))), N('Shading', True), N('Culling', 'CullingOff')]))
        link(a, B[b]); link(B[b], B[up] if up else root); pose.append(N('PoseNode', c=[N('Node', B[b]), N('Matrix', mtx(at[b]))]))
    obj.append(N('Pose', new(), _id(name, 'Pose'), 'BindPose', c=[N('Type', 'BindPose'), N('Version', 100), N('NbPoseNodes', len(pose)), *pose])); W = np.zeros((len(X), len(bones))); J, Q = joints[first], weights[first]
    for i in range(J.shape[1]): np.add.at(W, (np.arange(len(X)), J[:, i]), Q[:, i])
    skin = new(); obj.append(N('Deformer', skin, _id('', 'Deformer'), 'Skin', c=[N('Version', 101), N('Link_DeformAcuracy', 50.)])); link(skin, mesh)
    for i, b in enumerate(bones):
        m = np.where(W[:, i] > 0)[0]; k = new(); data = [N('Indexes', i4(m)), N('Weights', f8(W[m, i]))] if len(m) else []
        obj.append(N('Deformer', k, _id('', 'SubDeformer'), 'Cluster', c=[N('Version', 100), N('UserData', '', ''), *data, N('Transform', mtx(-at[b])), N('TransformLink', mtx(at[b]))])); link(k, skin); link(B[b], k)
    count = dict(stack=0, node=0, curve=0); longest = 0.
    for clip, (times, keys) in clips.items():
        t, deg, hips = _curves(times, keys); T = np.asarray(np.round(t * TICK), '<i8'); st, la = new(), new(); end = L(int(T[-1])); longest = max(longest, t[-1]); count['stack'] += 1; span = [(k, 'KTime', 'Time', '', L(0) if 'Start' in k else end) for k in ('LocalStart', 'LocalStop', 'ReferenceStart', 'ReferenceStop')]
        obj.append(N('AnimationStack', st, _id(clip, 'AnimStack'), '', c=[P70(*span)])); obj.append(N('AnimationLayer', la, _id('BaseLayer', 'AnimLayer'), '')); link(la, st)
        for b, kind, val in [('Hips', 'T', at['Hips'] - at['Root'] + np.c_[hips * 0, hips * scale, hips * 0])] + [(b, 'R', v) for b, v in deg.items()]:
            cn = new(); count['node'] += 1; obj.append(N('AnimationCurveNode', cn, _id(kind, 'AnimCurveNode'), '', c=[P70(*[('d|' + x, 'Number', '', 'A', float(val[0, i])) for i, x in enumerate('XYZ')])])); link(cn, la); link(cn, B[b], 'Lcl Translation' if kind == 'T' else 'Lcl Rotation')
            for i, x in enumerate('XYZ'):
                cu = new(); count['curve'] += 1; obj.append(N('AnimationCurve', cu, _id('', 'AnimCurve'), '', c=[N('Default', float(val[0, i])), N('KeyVer', 4008), N('KeyTime', T), N('KeyValueFloat', np.asarray(val[:, i], '<f4')), N('KeyAttrFlags', i4([4])), N('KeyAttrDataFloat', np.zeros(4, '<f4')), N('KeyAttrRefCount', i4([len(T)]))])); link(cu, cn, 'd|' + x)
    kinds = [('GlobalSettings', 1), ('Geometry', 1), ('Model', len(bones) + 1), ('NodeAttribute', len(bones)), ('Material', 1), ('Texture', 1), ('Video', 1), ('Pose', 1), ('Deformer', len(bones) + 1), ('AnimationStack', count['stack']), ('AnimationLayer', count['stack']), ('AnimationCurveNode', count['node']), ('AnimationCurve', count['curve'])]
    axis = [(k, 'int', 'Integer', '', v) for k, v in (('UpAxis', 1), ('UpAxisSign', 1), ('FrontAxis', 2), ('FrontAxisSign', 1), ('CoordAxis', 0), ('CoordAxisSign', 1), ('OriginalUpAxis', 1), ('OriginalUpAxisSign', 1))]; who = 'ComfyUI-TPose-Character'
    top = [N('FBXHeaderExtension', c=[N('FBXHeaderVersion', 1003), N('FBXVersion', 7400), N('EncryptionType', 0), N('CreationTimeStamp', c=[N('Version', 1000), *[N(k, v) for k, v in (('Year', 1970), ('Month', 1), ('Day', 1), ('Hour', 10), ('Minute', 0), ('Second', 0), ('Millisecond', 0))]]), N('Creator', who)]),
        N('FileId', _FILE_ID), N('CreationTime', _TIME_ID), N('Creator', who), N('GlobalSettings', c=[N('Version', 1000), P70(*axis, _num('UnitScaleFactor', 1), _num('OriginalUnitScaleFactor', 1), ('TimeMode', 'enum', '', '', 6), ('TimeSpanStart', 'KTime', 'Time', '', L(0)), ('TimeSpanStop', 'KTime', 'Time', '', L(int(longest * TICK))))]),
        N('Documents', c=[N('Count', 1), N('Document', new(), '', 'Scene', c=[P70(('SourceObject', 'object', '', ''), ('ActiveAnimStackName', 'KString', '', '', next(iter(clips), ''))), N('RootNode', root)])]), N('References'),
        N('Definitions', c=[N('Version', 100), N('Count', sum(n for _, n in kinds)), *[N('ObjectType', k, c=[N('Count', n)]) for k, n in kinds if n]]), N('Objects', c=obj), N('Connections', c=con), N('Takes', c=[N('Current', next(iter(clips), ''))])]
    out = bytearray(b'Kaydara FBX Binary\x20\x20\x00\x1a\x00' + struct.pack('<I', 7400))
    for t in top: out += _node(*t, len(out))
    out += b'\0' * 13 + _FOOT_ID + b'\0' * 4; out += b'\0' * (16 - len(out) % 16) + struct.pack('<I', 7400) + b'\0' * 120 + _FOOT_END
    with open(path, 'wb') as f: f.write(out)
    return len(out)
