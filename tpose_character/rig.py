"""Skeleton, skin weights and moves. Every number comes from the measured proportions (sheet.py) or from the mesh itself."""
import pickle
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .util import smooth, rx, ry, rz, turn

ANIMS = {'idle': 4, 'walk': 8, 'run': 8, 'jump': 4, 'sit': 5}             # sprite frames of every move
# the usual humanoid skeleton, with the bone names that Mixamo uses: Unity, Unreal and Blender tools recognise them
PARENT = {'Root': None, 'Hips': 'Root', 'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Neck': 'Spine2', 'Head': 'Neck'}
SIDES = (('Left', 1), ('Right', -1))                                       # the character looks to +z, so its left hand is at +x
for _s, _ in SIDES: PARENT.update({_s + 'Shoulder': 'Spine2', _s + 'Arm': _s + 'Shoulder', _s + 'ForeArm': _s + 'Arm', _s + 'Hand': _s + 'ForeArm', _s + 'UpLeg': 'Hips', _s + 'Leg': _s + 'UpLeg', _s + 'Foot': _s + 'Leg', _s + 'ToeBase': _s + 'Foot'})
ARMS = [s + b for s, _ in SIDES for b in ('Arm', 'ForeArm', 'Hand')]


def normalize(V, c):
    """height 1, sole at y=0, head centred on x=0"""
    V = V.astype(float).copy(); s = np.ptp(V[:, 1]); o = np.array([0, V[:, 1].min(), 0]); V = (V - o) / s
    h = V[V[:, 1] > c['neck'] + .1]; dx = (h[:, 0].max() + h[:, 0].min()) / 2; V[:, 0] -= dx
    return V, lambda P: (P - o) / s - [dx, 0, 0]


class Rig:
    def __init__(self, c, V, samples):
        """c = proportions of the picture, V = normalized mesh, samples = dense points on it"""
        self.c = c; ax = np.abs(samples[:, 0]); y, z = samples[:, 1], samples[:, 2]
        self.k = k = c['tip'] / np.abs(V[:, 0]).max()                                             # mesh -> picture, sideways
        self.pit, self.pity = c['armpit'][0] / k, c['armpit'][1]; self.neck, self.crotch, self.hem = c['neck'], c['crotch'], c['hem']
        # the arm as a tube: height from the picture, depth from the outer half of the mesh arm (nothing hangs there)
        X, lo, hi = (np.array(v) for v in c['arm']); X = X / k; e = c['elbow'][0] / k; xs = np.linspace(e, X[-1] - .02, 14); zc = []; dy = []
        for x in xs:
            m = (np.abs(ax - x) < .008) & (y > self.pity - .12) & (y < self.neck); a, b = np.interp(x, X, lo), np.interp(x, X, hi)
            m &= np.abs(y - (a + b) / 2) < (b - a) + .02
            if m.sum() > 20: zc.append((x, (np.percentile(z[m], 2) + np.percentile(z[m], 98)) / 2)); dy.append((np.percentile(y[m], 2) + np.percentile(y[m], 98) - a - b) / 2)
        zc = np.array(zc); self.zfit = np.polyfit(zc[:, 0], zc[:, 1], 1); d = float(np.median(dy)); self.tube = (X, lo + d, hi + d)
        t = np.array(c['arm'][2]) - np.array(c['arm'][1]); j = int(t[X < self.pit + .06].argmax()); after = t[(X > X[j]) & (X < X[j] + .06)]; self.ball = float(X[j] + .004) if X[j] > self.pit + .006 and t[j] > 1.4 * max(t[0], after.min() if len(after) else 9) else None      # a ball joint beside the body (robot, doll): it turns as a whole
        J = {}; mid = lambda m: float((np.percentile(z[m], 1) + np.percentile(z[m], 99)) / 2) if m.sum() > 20 else 0.
        for n, j in (('sho', 'shoulder'), ('elb', 'elbow'), ('wri', 'wrist')): J[n] = (c[j][0] / k, c[j][1] + d, float(np.polyval(self.zfit, max(c[j][0] / k, self.pit))))
        if self.ball: J['sho'] = (self.ball, J['sho'][1], float(np.polyval(self.zfit, self.ball)))
        body = ~self.arm(samples); low = (self.hem or self.crotch) - .03                              # the legs: middle of the real leg at every joint, not the place of the feet
        def leg(h):
            m = body & (np.abs(y - h) < .008) & (ax < .3); return (float(np.percentile(ax[m], 2) + np.percentile(ax[m], 98)) / 2, mid(m)) if m.sum() > 20 else (c['hip'][0], 0.)
        for n, j in (('hip', 'hip'), ('knee', 'knee'), ('ankle', 'ankle')): h = c[j][1]; x, d_ = leg(min(max(h, .09), low)); J[n] = (x, h, d_)
        m = body & (y < .035); toe = float(np.percentile(z[m], 99)); J['toe'] = (float(np.median(ax[m & (z > toe - .03)])), .018, J['ankle'][2] + .62 * (toe - J['ankle'][2]))
        J['head'] = (0, self.neck - .012, mid((np.abs(y - self.neck + .03) < .008) & (ax < .05))); base = J['sho'][1] + .55 * (self.neck - J['sho'][1]); J['neck'] = (0, base, J['head'][2]); hy = J['hip'][1]; J['hips'] = (0, hy, J['hip'][2])
        for n, t in (('sp0', .16), ('sp1', .38), ('sp2', .64)): h = hy + t * (base - hy); J[n] = (0, h, mid(body & (np.abs(y - h) < .008) & (ax < .05)))
        J['cla'] = (.3 * J['sho'][0], base - .25 * (base - J['sho'][1]), (J['sho'][2] + J['neck'][2]) / 2); self.J = J
        if self.hem:
            self.hem = self._hem(samples); q = samples[np.abs(y - self.hem + .035) < .01]; q = np.c_[np.abs(q[:, 0]), q[:, 2]]; lo, hi = np.percentile(q, 1, 0), np.percentile(q, 99, 0); self.legs = (lo + hi) / 2, (hi - lo) / 2 + .006      # the legs just below the skirt
        self.down = self._arm_swing(samples)

    def save(self, path): Path(path).write_bytes(pickle.dumps(self.__dict__))                  # plain data: the class has another name inside ComfyUI

    @classmethod
    def load(cls, path): r = cls.__new__(cls); r.__dict__ = pickle.loads(Path(path).read_bytes()); return r

    def _hem(self, p):
        """the lower edge of the skirt on the mesh: where the silhouette suddenly gets narrow (the picture can be 2 % off)"""
        ax = np.abs(p[~self.arm(p)][:, 0]); y = p[~self.arm(p)][:, 1]; h = np.arange(self.hem + .012, self.hem - .05, -.002); w = np.array([np.percentile(ax[np.abs(y - t) < .002], 98) if (np.abs(y - t) < .002).sum() > 10 else 0 for t in h])
        low = np.where(w < .8 * w[:4].mean())[0]; return float(h[low[0]] if len(low) else self.hem)

    def _in_leg(self, p):
        """the legs at the edge of a skirt: inside their outline, up to a little above the edge. All other points there are cloth"""
        m, r = self.legs; return (np.hypot((np.abs(p[:, 0]) - m[0]) / r[0], (p[:, 2] - m[1]) / r[1]) < 1.08) & (p[:, 1] < self.hem + .03)

    def arm(self, p, grow=.008, wide=.05):
        """points on the arm, outside the arm pit. Further out nothing else is there, so a thumb or a wide cuff may stick out of the tube"""
        ax = np.abs(p[:, 0]); grow = np.where(ax > self.pit + .05, np.maximum(grow, wide), grow); lo, hi = np.interp(ax, self.tube[0], self.tube[1]), np.interp(ax, self.tube[0], self.tube[2])
        return (ax > self.pit) & (p[:, 1] > lo - grow) & (p[:, 1] < hi + grow) & (np.abs(p[:, 2] - np.polyval(self.zfit, ax)) < .65 * (hi - lo) + grow + .004)

    def _arm_swing(self, p):
        """largest swing from the T that leaves the hanging arm just touching the body: no gap under the arm, no arm inside the hip"""
        a = self.arm(p); q = p[a & (np.abs(p[:, 0]) > self.pit + .02)]; b = p[~a]; sx, sy, _ = self.J['sho']; tilt = self.c['tilt']; z0 = np.median(q[:, 2]); b = b[np.abs(b[:, 2] - z0) < .05]
        if self.c['hair']: b = b[np.abs(b[:, 0]) < self.pit + (.03 if not self.hem else .2) * (b[:, 1] < self.pity - .1)]
        x = np.abs(q[:, 0]) - sx; y = q[:, 1] - sy; bins = np.arange(.05, self.pity - .03, .012); outer = np.array([np.percentile(np.abs(b[np.abs(b[:, 1] - h) < .008, 0]), 98) if (np.abs(b[:, 1] - h) < .008).sum() > 8 else 0 for h in bins])
        for deg in np.arange(88 + tilt, 50, -1.):
            t = np.radians(deg); X, Y = sx + x * np.cos(t) + y * np.sin(t), sy - x * np.sin(t) + y * np.cos(t); i = np.round((Y - bins[0]) / .012).astype(int); gap = []
            for j in range(len(bins)):
                m = i == j
                if m.sum() > 15: gap.append(outer[j] - np.percentile(X[m], 3))
            if not gap or np.percentile(gap, 90) < .010: break
        return float(deg)

    # ------------------------------------------------------------ weights
    def weights(self, p, hair=None):
        """{bone: weight per point}. hair = 0..1 per point for hair that hangs below the neck: it follows the head."""
        x, y = p[:, 0], p[:, 1]; ax = np.abs(x); sx, ex = self.J['sho'][0], self.J['elb'][0]; hair = np.zeros(len(p)) if hair is None else hair * ~(self.arm(p, .003, 0) & (ax > self.pit + .012))      # a sleeve that touches the hair is still a sleeve
        a = smooth(sx - .03, sx + .045, ax) * smooth(self.pity - .05, self.pity + .012, y - np.minimum(0, .35 * (self.pit - ax))) * (1 - smooth(self.neck - .03, self.neck - .01, y) * smooth(-.002, .014, y - np.interp(ax, self.tube[0], self.tube[2]))) * (1 - hair)      # a shoulder as high as the neck still turns with the arm
        if getattr(self, 'ball', None): a = smooth(self.pit - .004, 2 * self.ball - self.pit, ax) * self.arm(p, .02) * (1 - hair)      # rounded over the whole ball
        out = smooth(self.pit + .008, self.pit + .035, ax) * self.arm(p, .012) * (1 - hair); a = a if getattr(self, 'ball', None) else np.maximum(a, out)            # past the arm pit the whole tube is arm, also when the neck is lower than the sleeve
        f = a * smooth(ex - .03, ex + .03, ax)
        head = np.maximum(smooth(self.neck - .020, self.neck + .002, y), hair * (1 - .55 * smooth(self.neck, self.neck - .22, y))) * (1 - a)
        rest = np.clip(1 - a - head, 0, 1); hip = self.J['hip'][1]; leg = rest * smooth(hip + .047, hip - .068, y); side = np.where(y < self.crotch - .012, (x > 0) * 1., smooth(-.025, .025, x))
        if self.hem:                                                                              # skirt: swings with both legs, softly from left to right
            cloth = (y > self.hem - .025) & ~self._in_leg(p); leg = np.where(cloth, rest * .8 * smooth(hip + .05, self.hem, y), leg); side = np.where(cloth, smooth(-.09, .09, x), side)
        K = self.J['knee'][1]; sh = leg * smooth(K + .025, K - .025, y); ft = leg * smooth(.05, .03, y)
        J = self.J; trunk = np.clip(1 - a - leg - head, 0, 1); W = {'Head': head}; up = lambda n, w: smooth(J[n][1] - w, J[n][1] + w, y)
        w = .4 * (J['sp1'][1] - J['sp0'][1]); s0, s1, s2, nk = up('sp0', w), up('sp1', w), up('sp2', w), up('neck', .012) * smooth(.9 * sx, .5 * sx, ax); nk = np.minimum(nk, s2); cla = np.minimum(smooth(.35 * sx, .95 * sx, ax) * smooth(self.pity, J['sho'][1], y), s2 - nk)
        W.update({'Hips': trunk * (1 - s0), 'Spine': trunk * (s0 - np.minimum(s1, s0)), 'Spine1': trunk * np.maximum(0, s1 - s2), 'Spine2': trunk * (s2 - nk - cla), 'Neck': trunk * nk})
        hand = f * smooth(J['wri'][0] - .012, J['wri'][0] + .012, ax); lo = np.minimum(ft, sh); toe = lo * smooth(J['toe'][2] - .012, J['toe'][2] + .012, p[:, 2])
        for (s, g), m in zip(SIDES, (side, 1 - side)):
            am = x * g > 0; W.update({s + 'Shoulder': trunk * cla * am, s + 'Arm': (a - f) * am, s + 'ForeArm': (f - hand) * am, s + 'Hand': hand * am, s + 'UpLeg': (leg - sh) * m, s + 'Leg': (sh - lo) * m, s + 'Foot': (lo - toe) * m, s + 'ToeBase': toe * m})
        return {b: w.astype('f4') for b, w in W.items()}

    def pivots(self):
        J = self.J; P = {'Root': (0, 0, 0), 'Hips': J['hips'], 'Spine': J['sp0'], 'Spine1': J['sp1'], 'Spine2': J['sp2'], 'Neck': J['neck'], 'Head': J['head']}
        for s, g in SIDES: P.update({s + b: (g * J[j][0],) + tuple(J[j][1:]) for b, j in (('Shoulder', 'cla'), ('Arm', 'sho'), ('ForeArm', 'elb'), ('Hand', 'wri'), ('UpLeg', 'hip'), ('Leg', 'knee'), ('Foot', 'ankle'), ('ToeBase', 'toe'))})
        return P

    # ------------------------------------------------------------ moves
    def rotations(self, d):
        """local joint rotations of a pose; the rest pose is the T, so the upper arm first swings down"""
        r = np.radians; o = {b: ry(r(d['yaw'] * t)) @ rx(r(d['lean'] * t)) for b, t in (('Spine', .4), ('Spine1', .3), ('Spine2', .3))}; o.update({b: ry(r(-d['yaw'] * t)) @ rx(r(d['head'] * t)) for b, t in (('Neck', .4), ('Head', .6))})
        for s, g in SIDES:
            D = rz(-g * r(self.down)); k = s[0]; o[s + 'Arm'] = rx(-r(d['sho' + k])) @ rz(g * r(d['abd'])) @ D; o[s + 'ForeArm'] = D.T @ rx(-r(d['elb' + k])) @ D
            o[s + 'UpLeg'] = rx(-r(d['hip' + k])); o[s + 'Leg'] = rx(r(d['knee' + k])); o[s + 'Foot'] = rx(-r(d['foot' + k])); o[s + 'ToeBase'] = rx(-r(d['toe' + k]))
        return o

    def bones(self, d):
        o = self.rotations(d); P = self.pivots(); B = {'Root': (np.eye(3), np.zeros(3))}; I = np.eye(3)
        for b, par in PARENT.items():
            if par: X, t = B[par]; j = np.array(P[b]); R = o.get(b, I); B[b] = (X @ R, X @ (j - R @ j) + t)
        del B['Root']; return B

    def skin(self, p, W, d, n=None):
        P = np.zeros_like(p); N = None if n is None else np.zeros_like(n)
        for b, (X, t) in self.bones(d).items():
            w = W[b]; m = w > 1e-4; P[m] += w[m, None] * (turn(p[m], X.astype(p.dtype)) + t.astype(p.dtype))
            if n is not None: N[m] += w[m, None] * turn(n[m], X.astype(n.dtype))
        P[:, 1] += d['up'] - np.percentile(P[:, 1], .1); return P if n is None else (P, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9))


def pose(name, i, n):
    """joint angles in degrees of frame i of n (i may be fractional)"""
    d = dict(lean=0, yaw=0, head=0, up=0, abd=0, **{f'{a}{s}': 0. for a in ('hip', 'knee', 'foot', 'toe', 'sho', 'elb') for s in 'LR'}); ph = 2 * np.pi * i / n
    if name == 'idle': d.update(lean=.8 * np.sin(ph), head=1.5 * np.sin(ph - .6), shoL=2 * np.sin(ph), shoR=2 * np.sin(ph), elbL=8, elbR=8, abd=.7 + .7 * np.sin(ph))
    if name in ('walk', 'run'):
        H, K0, K1, A, E, L = (30, 6, 45, 28, 18, 3) if name == 'walk' else (46, 14, 80, 48, 75, 11)
        for s, o in (('R', 0), ('L', np.pi)):
            d['hip' + s] = H * np.sin(ph + o) + (6 if name == 'run' else 0); d['knee' + s] = K0 + K1 * max(0, np.cos(ph + o)) ** 1.5
            d['foot' + s] = -.35 * d['hip' + s] + .4 * d['knee' + s]; d['sho' + s] = -A * np.sin(ph + o); d['elb' + s] = E; d['toe' + s] = 26 * max(0, -np.sin(ph + o)) ** 2
        d.update(lean=L, yaw=(5 if name == 'walk' else 9) * np.sin(ph), head=-L * .7, up=0 if name == 'walk' else .035 * abs(np.cos(ph)), abd=2 if name == 'walk' else 4)
    if name == 'jump':
        q = [dict(hip=38, knee=70, lean=14, sho=-35, elb=25), dict(hip=-8, knee=8, lean=2, sho=48, elb=35), dict(hip=30, knee=62, lean=6, sho=40, elb=40), dict(hip=26, knee=48, lean=10, sho=30, elb=30)][i]
        for a in ('hip', 'knee', 'sho', 'elb'): d[a + 'L'] = d[a + 'R'] = q[a]
        foot = (q['knee'] - q['hip']) * (i in (0, 3)); d.update(lean=q['lean'], head=-q['lean'] * .6, abd=(6, 12, 10, 6)[i], footL=foot, footR=foot)
        if i == 2: d['hipL'] += 14; d['kneeR'] += 18
    if name == 'sit':
        e = float(smooth(0, 1, (i + 1) / n)); d.update(lean=14 * np.sin(np.pi * e) - 3 * e, abd=5 * e)
        for s in 'LR': d['hip' + s] = 86 * e; d['knee' + s] = 70 * np.sin(np.pi * e) + 8 * e; d['sho' + s] = 30 * e; d['elb' + s] = 22 * e
    return d
