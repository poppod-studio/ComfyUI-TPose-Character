"""Colours for the mesh from the three pictures. Every material gets its own picture layer (all other materials painted out), so a border
that sits slightly off between mesh and picture never puts cloth on a hand. Which material a point has comes from the pictures where they
show it clearly, and from there spreads to the unclear parts guided by the TRELLIS.2 texture (its borders are good, its colours are not used)."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .apose import lower_arms
from .util import smooth, blur, lab
from .sheet import figure_mask, SIZE

G = 700                                                                     # resolution of the visibility maps
VIEW = (('front', 0, 1, (0, 0, 1)), ('back', 0, -1, (0, 0, -1)), ('side', 2, 1, (-1, 0, 0)), ('side', 2, 1, (1, 0, 0)))


def extend(a, ok, sig=3):
    """keep pixels where ok, continue them outwards"""
    ix = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); e = a[ix[0], ix[1]]; s = np.stack([blur(e[..., i], sig * 2) for i in range(3)], -1); return np.where(ok[..., None], e, s)


def sample(ims, r, c):
    """bilinear lookup of several (h, w, 3) pictures at the same places"""
    h, w = ims[0].shape[:2]; r, c = np.clip(r, 0, h - 1.001).astype('f4'), np.clip(c, 0, w - 1.001).astype('f4'); a, b = r.astype(np.int64), c.astype(np.int64); u, v = (r - a)[:, None], (c - b)[:, None]; i = a * w + b
    k = ((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v); out = []
    for im in ims: f = im.reshape(h * w, -1); out.append(sum(f[i + o] * q for o, q in zip((0, 1, w, w + 1), k)))
    return out


class Painter:
    def __init__(self, c, rig, views, classes, detail, hp, hn, hT, mesh, log=print):
        """hp, hn, hT = dense surface points, their normals and TRELLIS.2 colours; mesh = (vertices, faces, normals, colours) of the same surface"""
        cut = {}
        for n, v in views.items(): x = np.where(figure_mask(v).any(0))[0]; cut[n] = np.s_[:, max(0, x[0] - 24):x[-1] + 25]          # empty margins only cost time
        views, classes, detail = ({n: d[n][cut[n]] for n in views} for d in (views, classes, detail))
        for n in ('front', 'back'):                                                                 # a mark at the outline of the head is no eye but an ear or a sideburn, seen edge-on
            l, k = ndi.label(detail[n]); far = ndi.distance_transform_edt(figure_mask(views[n]))
            if k: near = ndi.minimum(far, l, np.arange(k + 1)) < 8; near[0] = False; y = np.arange(len(l))[:, None]; top = np.where((classes[n] >= 0).any(1))[0]; detail[n] = (detail[n] > 0) & ~(near[l] & (y < top[-1] - c['neck'] * np.ptp(top)))
        self.detail = detail
        self.c, self.rig, self.classes = c, rig, classes; self.k = rig.k; self.img = {n: views[n].astype(float) for n in views}; self.ncls = max(int(v.max()) for v in classes.values()) + 1
        self.fg = {n: figure_mask(views[n]) for n in views}; self.inner = {n: ndi.binary_erosion(m, iterations=5) for n, m in self.fg.items()}; am = rig.arm(hp); self.hp, self.hn, self.am = hp, hn, am
        self.frame = {}
        for n, m in self.fg.items():
            r = np.where(m.sum(1) > 4)[0]; h = r[-1] - r[0]; hd = np.where(m[r[0] + int(.05 * h):r[0] + int(.25 * h)].any(0))[0]; self.frame[n] = (r[-1], h, (hd[0] + hd[-1]) / 2)
        self._row_maps(); self._depth(); self._mask_arm(); self._torso(); self._ridge()
        self._graph(mesh); self.label = self._labels(hp, hn, lab(hT)); self.tree = cKDTree(np.c_[hp, hn * .006]); log('materials on the mesh', np.bincount(self.label, minlength=self.ncls).tolist())
        self._agree(hp, hn)
        self._light(hp, hn); self.shade = None; self.marks = self._marks(hp, hn); self.soft = {n: blur(ndi.binary_dilation(d, iterations=9).astype('f4'), 3)[..., None].astype('f4') for n, d in detail.items()}

    def _graph(self, mesh):
        V, F, N, T = mesh; self.mesh = V, F, N, lab(T); e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); a, b = e.T; step = V[b] - V[a]
        self.edges = a, b, np.maximum(0, -((N[b] - N[a]) * step).sum(1) / (np.linalg.norm(step, axis=1) + 1e-9))            # how deep the fold is

    # ------------------------------------------------------------ mesh -> picture
    def _row_maps(self):
        """per height: where the outline of the mesh is and where it is in the picture"""
        self.ys = np.linspace(.01, .99, 197); q = self.hp[~self.am]; self.rows = {}; X, lo, hi = self.rig.tube; a0, a1 = lo.min() - .03, hi.max() + .03
        for n, axis, f in (('front', 0, 1), ('back', 0, -1), ('side', 2, 1)):
            b, h, cx = self.frame[n]; M = []; P = []
            for y in self.ys:
                s = f * q[np.abs(q[:, 1] - y) < .004, axis]; cc = np.where(self.fg[n][min(SIZE - 1, int(b - y * h))])[0]; skip = n != 'side' and a0 < y < a1
                M.append((np.nan, np.nan) if len(s) < 20 or skip else (np.percentile(s, .5), np.percentile(s, 99.5))); P.append((np.nan, np.nan) if len(cc) < 5 or skip else ((cc[0] - cx) / h, (cc[-1] - cx) / h))
            M, P = np.array(M), np.array(P); ok = np.isfinite(M).all(1) & np.isfinite(P).all(1); wm, wp = np.ptp(M, axis=1), np.ptp(P, axis=1); k = self.k if n != 'side' else np.nanmedian(wp / wm)
            s = np.clip(wp / np.maximum(wm, 1e-3), k * .88, k * 1.12); o = P.mean(1) - s * M.mean(1); ok &= np.abs(o - np.nanmedian(o)) < .05
            fill = lambda v: ndi.gaussian_filter1d(np.interp(self.ys, self.ys[ok], v[ok]), 2.5); self.rows[n] = (fill(s), fill(o))

    def _pix(self, n, u, y):
        b, h, cx = self.frame[n]; return b - y * h, cx + u * h

    def _grid(self, q, axis, sg): return np.clip((q[:, 1] * G).astype(int), 0, G), np.clip((sg * q[:, axis] * G + G / 2).astype(int), 0, G - 1)

    def _depth(self):
        """nearest surface per view: with the arms (they hide hair and body) and without (for the arms themselves, and for the side view)"""
        self.dep = []
        for n, axis, sg, vd in VIEW:
            D = []
            for q in ((self.hp, self.hp[~self.am]) if axis == 0 else (self.hp[~self.am],) * 2):
                d = np.full((G + 1, G), -9.); np.maximum.at(d, self._grid(q, axis, sg), q @ np.array(vd, float)); D.append(blur(ndi.grey_closing(d, 5), .7))
            self.dep.append(D)
        K = np.zeros((G + 1, G), bool); q = self.hp[self.am]; K[self._grid(q if not self.c.get('apose') else lower_arms(self.c['apose'], q), 2, 1)] = 1; self.hidden = blur(ndi.binary_dilation(ndi.binary_closing(K, iterations=4), iterations=10).astype(float), 6)      # the arm points at the camera in the side view, or hangs in front of the body

    def _mask_arm(self):
        """side picture: the pixels of the arm itself say nothing about the body behind it"""
        h, w = self.fg['side'].shape; b, H, cx = self.frame['side']; R, C = np.mgrid[:h, :w]; y = (b - R) / H; s, o = (np.interp(y, self.ys, t) for t in self.rows['side']); z = ((C - cx) / H - o) / s
        m = ndi.map_coordinates(self.hidden, [y * G, z * G + G / 2], order=1, mode='constant') > .15; self.inner['side'] &= ~m; self.classes['side'] = np.where(m, -1, self.classes['side'])

    def _torso(self):
        """outline of the torso per height: the front and back pictures are wrapped round the side where the arm hides it"""
        r = self.rig; q = self.hp[~self.am & (np.abs(self.hp[:, 0]) < r.pit + .04)]; self.ty = np.linspace(r.crotch + .06, r.pity - .045, 40); self.tor = {}
        for sg in (1, -1):
            R = []
            for y in self.ty:
                p = q[(np.abs(q[:, 1] - y) < .007) & (q[:, 2] * sg > 0)]; a, z = np.abs(p[:, 0]), np.abs(p[:, 2]); M = np.percentile(a, 98) if len(a) else .1; t = np.abs(a - M * .86) < .006; R.append((M, M * .86, np.percentile(z[t], 90) if t.sum() > 5 else .05))
            self.tor[sg] = ndi.gaussian_filter1d(np.array(R), 1.5, axis=0)

    def _wrap(self, p, n, sg):
        ax = np.abs(p[:, 0]); M, R, Z = (np.interp(p[:, 1], self.ty, v) for v in self.tor[sg].T)
        s = np.where((ax > R) & (np.abs(n[:, 2]) < .8), R + np.hypot(ax - R, np.maximum(0, Z - sg * p[:, 2])), ax); hi = M - .012; per = np.maximum(.025, .5 * (hi - .05))
        return np.sign(p[:, 0]) * np.where(s > hi, hi - (per - np.abs((s - hi) % (2 * per) - per)), s)

    def _ridge(self):
        r = self.rig; q = self.hp[(self.hp[:, 1] > r.pity) & (self.hp[:, 1] < r.neck - .012)]; e = np.linspace(.5 * r.pit, r.pit + .045, 34); T = []; Z = []
        for x in e:
            w = q[np.abs(np.abs(q[:, 0]) - x) < .004]; w = w[w[:, 1] > w[:, 1].max() - .004] if len(w) else np.array([[0, r.pity, 0]]); T.append(w[:, 1].max()); Z.append(np.median(w[:, 2]))
        self.rid = (e, ndi.gaussian_filter1d(np.array(T), 1.5), ndi.gaussian_filter1d(np.array(Z), 1.5))

    def project(self, p, n):
        """-> for each of the 4 view directions: picture name, row, column, weight; arms and hidden torso sides are unrolled"""
        r = self.rig; x, y, z = p.T; ax = np.abs(x); arm = r.arm(p); out = []
        X, lo, hi = r.tube; yc, ry_ = (np.interp(ax, X, lo) + np.interp(ax, X, hi)) / 2, (np.interp(ax, X, hi) - np.interp(ax, X, lo)) / 2 + 1e-4; zc = np.polyval(r.zfit, ax)
        u = (y - yc) / ry_; th = np.arctan2(u, np.abs(z - zc) / ry_); a5 = np.radians(50); v = np.where(np.abs(th) < a5, np.sin(th), np.sign(th) * (np.sin(a5) - (np.abs(th) - a5) * .95))
        wx = r.J['wri'][0]; hand = smooth(wx - .01, wx + .01, ax); v = v * (1 - hand) + np.clip(u, -.9, .9) * hand; fr = smooth(-.12, .12, (z - zc) / ry_)
        wrap = smooth(r.crotch + .07, r.crotch + .09, y) * smooth(r.pity + .035, r.pity - .015, y) * ~arm; oX, olo, ohi = (np.array(t) for t in self.c['arm'])
        for j, (nm, axis, sg, vd) in enumerate(VIEW):
            vd = np.array(vd, float); cos = n @ vd; c = np.clip(cos, 0, 1); g = self._grid(p, axis, sg); s_, o_ = (np.interp(y, self.ys, t) for t in self.rows[nm]); d = p @ vd
            vis = smooth(-.05, -.015, d - np.where(arm, self.dep[j][1][g], self.dep[j][0][g])); w = c ** 2 * vis
            if axis == 0:
                t = np.where(ax > .8 * r.pit, smooth(r.pity - .06, r.pity - .02, y) * (y < r.neck), 0); U = sg * x * (s_ * (1 - t) + self.k * t) + o_ * (1 - t); Uw = np.interp(y, self.ys, self.rows[nm][0]) * sg * self._wrap(p, n, sg) + o_
                xp = ax * self.k; row, col = self._pix(nm, U, y); ar, ac = self._pix(nm, sg * x * self.k, (np.interp(xp, oX, olo) + np.interp(xp, oX, ohi)) / 2 + v * .92 * (np.interp(xp, oX, ohi) - np.interp(xp, oX, olo)) / 2)
                hid = wrap * self.hidden[self._grid(p, 2, 1)]; _, wc = self._pix(nm, Uw, y); wt = np.maximum(w, .05 * wrap * smooth(-.03, .03, z * sg))
                side = np.abs(n[:, 2]) < .55; use = (hid > .5) & side; col = np.where(use, wc, col); w = np.where(use, wt, w)
                row, col = np.where(arm, ar, row), np.where(arm, ac, col); f = fr if sg > 0 else 1 - fr; w = np.where(arm, f * np.where(f > .5, vis, 1) + 1e-3, w)
            else:
                row, col = self._pix(nm, z * s_ + o_, y); w = w * (1 - self.hidden[g]); w = np.where(arm, 0, w); w = w if not self.c.get('symmetry') else w * np.where((x > 0) == bool(self.c['mirror']), 1, smooth(.8, .96, np.interp(y, *self.c['symmetry'])))      # the side picture shows one side only: on the other one it counts where the character looks the same left and right
            out.append((nm, row, col, w + 2e-3 * np.clip(.5 + cos / 2, 0, 1) ** 2 * (1 if axis == 0 else ~arm)))
        return out, arm, np.abs(v)

    # ------------------------------------------------------------ materials
    @staticmethod
    def _rough(p, n, size=.006):
        """0 on a flat patch, higher near an edge of the shape: a hem or a sole has one, a printed stripe has none"""
        g = np.round((p - p.min(0)) / size).astype(int) + 4; sh = g.max(0) + 5; at = np.ravel_multi_index(g.T, sh); f = lambda w: ndi.gaussian_filter(np.bincount(at, w, np.prod(sh)).reshape(sh).astype('f4'), 1.5, truncate=2)
        k = f(None); s = np.sqrt(sum(f(n[:, i]) ** 2 for i in range(3))); return (1 - s / np.maximum(k, 1e-6))[tuple(g.T)]

    def _borders(self, name):
        """where two materials meet. The light and the dark facets of one material do not count"""
        m = self.classes[name]; f = np.array([np.median(np.concatenate([lab(self.img[k][self.classes[k] == c][::7]) for k in self.classes if (self.classes[k] == c).sum() > 7] or [np.full((1, 3), 1e3)]), 0) for c in range(self.ncls)]) * [.4, 1, 1]
        apart = np.linalg.norm(f[:, None] - f, axis=2) > 13; apart = np.pad(apart, (0, 1), constant_values=True); apart[-1, -1] = False; e = np.zeros(m.shape, bool)
        for a, b, x, y in ((m[1:], m[:-1], e[1:], e[:-1]), (m[:, 1:], m[:, :-1], e[:, 1:], e[:, :-1])): d = apart[a, b]; x |= d; y |= d
        return e

    def _jaw(self, p, n, pr):
        """a strand beside the face hides the cheek and the jaw in the side picture: what the front picture shows as skin is not hair (weights of the side pictures there: 0)"""
        q = self.c['hair'] + self.c.get('hang', []); at = lambda a: self.classes[a[0]][tuple(np.clip(np.round(t).astype(int), 0, s - 1) for t, s in zip(a[1:3], self.classes[a[0]].shape))]; head = p[:, 1] > self.rig.neck
        if not q or not head.any(): return pr
        m = self.classes['front']; deep = ndi.distance_transform_edt((m >= 0) & ~np.isin(m, q))[tuple(np.clip(np.round(t).astype(int), 0, s - 1) for t, s in zip(pr[0][1:3], m.shape))] / self.frame['front'][1]      # the strand on the mesh can be a little beside the one in the picture
        f = at(pr[0]); face = ((deep > .012) | (n[:, 1] < -.35) & (deep > .003)) & (p[:, 1] > self.rig.neck - .06) & (p[:, 2] > np.median(p[head, 2])) & (f >= 0) & ~np.isin(f, q)
        return [a if a[0] != 'side' else (*a[:3], np.where(face & np.isin(at(a), q), 0, a[3])) for a in pr]

    def _labels(self, p, n, T):
        facets = self.c.get('picture') == 'low poly'; pr, arm, v = self.project(p, n); pr = self._jaw(p, n, pr) if facets else pr; W = np.stack([a[3] for a in pr], 1); best = W.argmax(1); rough = self._rough(p, n); lb = np.full(len(p), -1); far = {}; lim = {}; near = {nm: ndi.binary_dilation(d, iterations=9) for nm, d in self.detail.items()}; keep, clear, deep = np.zeros((3, len(p)), bool)
        for nm, m in self.classes.items():
            e = self._borders(nm) if facets else ndi.maximum_filter(m, 3) != ndi.minimum_filter(m, 3); far[nm] = ndi.distance_transform_edt(~e); lim[nm] = np.clip(.5 * ndi.maximum_filter(far[nm][::4, ::4], 13).repeat(4, 0).repeat(4, 1)[:m.shape[0], :m.shape[1]] * (.7 if facets else 1), *((2, 14) if facets else (5, 26)))      # flat colours have sharp borders: a narrow trim counts too
        for j, (nm, r, c, w) in enumerate(pr):
            i = np.where((best == j) & (w > .22))[0]; ri, ci = (np.clip(np.round(t[i]).astype(int), 0, m_ - 1) for t, m_ in zip((r, c), self.classes[nm].shape)); ok = (far[nm][ri, ci] > np.where((rough[i] < .012) & (w[i] > .5), 2 if facets else 4, lim[nm][ri, ci])) & ~(arm[i] & (v[i] > .78)); dt = near[nm][ri, ci] & (self.classes[nm][ri, ci] >= 0) & (w[i] > .3); keep[i[dt & (nm != 'side')]] = 1; deep[i[(far[nm][ri, ci] > .02 * self.frame[nm][1]) & (w[i] > .6)]] = 1; ok |= dt; lb[i[ok]] = self.classes[nm][ri, ci][ok]; clear[i[ok & (w[i] > .6)]] = 1
        F = np.c_[p / .015, T / 9, n * .6].astype('f4')
        isle, dark = np.zeros((2, len(p)), bool)
        for step in range(2):
            if not step:                                                                                            # the texture disagrees with the picture: the picture is shifted here
                i = np.where(lb >= 0)[0]; mean = np.full((self.ncls, 3), 1e4)
                for c in range(self.ncls):
                    if (lb == c).sum() > 100: mean[c] = np.median(T[lb == c], 0)
                D = np.linalg.norm((T[i][:, None] - mean) * [.6, 1, 1], axis=2); g = np.round((p[i] - p.min(0)) / .01).astype(int) + 5; sh = g.max(0) + 6
                around = np.zeros((len(i), self.ncls), bool)                                                         # materials within 4 % of the body height
                for c in range(self.ncls): f = np.zeros(sh, bool); f[tuple(g[lb[i] == c].T)] = 1; around[:, c] = ndi.binary_dilation(f, iterations=4)[tuple(g.T)]
                D2 = np.where(around, D, 1e4); own = D[np.arange(len(i)), lb[i]]; sure = own > D2.min(1) + np.where(np.isin(lb[i], self.c['hair']), 4, 9); bad = (sure | (own > D.min(1) + 18)) & ~((keep[i] | deep[i]) & ~np.isin(lb[i], self.c['hair'])); to = np.where(sure, D2.argmin(1), D.argmin(1))      # far off its own material: unclear, also when the right one is not near
                open_ = (np.abs(p[i, 1] - self.rig.neck) < .07) & (np.abs(p[i, 0]) < self.rig.pit); hair = self.c['hair']      # hair is no print, and round the neck the outline of the picture is often a little off
                for u in range(self.ncls):
                    if u in hair: continue
                    for v in range(self.ncls):
                        z = bad & ~open_ & (lb[i] == u) & (to == v)
                        if not z.any(): continue
                        f = np.zeros(sh, bool); f[tuple(g[z].T)] = 1; part = ndi.label(f, np.ones((3, 3, 3)))[0][tuple(g[z].T)]; n_ = part.max() + 1
                        flat = ndi.median(rough[i[z]], part, np.arange(n_)) < .02; seen = ndi.median(W[i[z], :2].max(1), part, np.arange(n_)) > .4; bad[np.where(z)[0][(flat & seen)[part]]] = 0      # print on flat cloth: the front or back picture is right
                lb[i[bad]] = -1; dark = lb < 0
            i = np.where(lb >= 0)[0]; i = i if len(i) < 160000 else np.random.default_rng(0).choice(i, 160000, replace=False); q = np.where(lb < 0)[0]; new = lb.copy()
            if len(q): new[q] = self._spread(p, n, T, lb, q)
            if not step:                                                                                            # the top of a shoulder under long hair: no picture shows it, but it is the same cloth as just in front of it and behind it
                r = self.rig; ax = np.abs(p[:, 0]); top = (ax > .5 * r.pit) & (ax < r.pit + .06) & (p[:, 1] < r.neck) & (p[:, 1] > np.interp(ax, self.rid[0], self.rid[1]) - .05) & ~np.isin(new, self.c['hair']); seen_ = np.bincount(lb[top & (lb >= 0)], minlength=self.ncls)
                if seen_.max() > .8 * max(seen_.sum(), 1): new[top & (lb < 0) & (n[:, 1] > 0)] = seen_.argmax()
            q = np.where(isle)[0]                                                                       # a speck takes the material around it, whatever its colour
            if len(q): f = [0, 1, 2, 6, 7, 8]; new[q] = self._vote(cKDTree(F[i][:, f]).query(F[q][:, f], k=9, workers=4), lb[i])
            if step:
                q = ((p - p.min(0)) / .005 + 5).T; sh = np.ceil(q.max(1)).astype(int) + 6; vote = np.zeros((self.ncls, len(p)), 'f4'); at = np.round(q).astype(int)      # straighten the borders, more so where no picture shows them
                field = lambda m, w: ndi.map_coordinates(ndi.gaussian_filter(np.bincount(np.ravel_multi_index(at[:, m], sh), minlength=np.prod(sh)).reshape(sh).astype('f4'), w, truncate=3), q, order=1); every = np.ones(len(p), bool); near, wide = field(every, 1.8), field(every, 3.2); h = smooth(.3, .7, field(dark, 1.8) / np.maximum(near, 1e-6))
                for c in range(self.ncls): m = new == c; vote[c] = field(m, 1.8) / np.maximum(near, 1e-6) * (1 - h) + field(m, 3.2) / np.maximum(wide, 1e-6) * h
                size, piece = self._pieces(p, new); left = np.bincount(piece, vote.argmax(0) == new, len(size)) / np.maximum(size, 1); lost = (piece < len(size) - 1) & (left[piece] < .7) & (size[piece] > (.0003 if facets else .0015) * len(p))
                if lost.any():                                                                          # a thin strip, such as the hem of a skirt, would be smoothed away: straighten it only a little
                    fine = field(every, 1.); u = smooth(.05, .3, field(lost, 1.8) / np.maximum(near, 1e-6))
                    for c in range(self.ncls): vote[c] = vote[c] * (1 - u) + field(new == c, 1.) / np.maximum(fine, 1e-6) * u
                vote /= np.maximum(vote.sum(0), 1e-6); q = (vote.max(0) < .45) & (np.sort(vote, 0)[-3] > .2) if self.ncls > 2 else np.zeros(len(p), bool); vote[:, q] = 0; vote[new[q], q] = 1      # where three materials meet the wrong one can win: the point keeps its own
                self.vote = vote.T.astype('f4'); return vote.argmax(0)
            # islands: a small patch of one material inside another is a mistake
            g = np.round((p - p.min(0)) / .006).astype(int); sh = g.max(0) + 1; lb = new.copy(); open_all = (np.abs(p[:, 1] - self.rig.neck) < .07) & (np.abs(p[:, 0]) < self.rig.pit)
            size, piece = self._pieces(p, new); loose = (piece < len(size) - 1) & (size[piece] < .02 * np.bincount(new, minlength=self.ncls)[new]) & open_all      # along the surface: the jaw and a hood just below it are not one piece
            for c in range(self.ncls):
                m = new == c
                if m.any(): vox = np.zeros(sh, bool); vox[tuple(g[m].T)] = 1; l, k = ndi.label(vox, np.ones((3, 3, 3))); size = np.bincount(l.ravel()); at = l[tuple(g[m].T)]; shown = np.bincount(at, ~dark[m], len(size)); crumb = (size[at] < .02 * size[1:].sum()) & open_all[m] | loose[m]; guess = (shown[at] < 4) & (size[at] < 900)
                if m.any() and facets and mean[c, 0] < 1e4: tone = np.stack([ndi.median(T[m][:, q], at, np.arange(len(size))) for q in range(3)], 1); guess &= (np.linalg.norm((tone - mean[c]) * [.6, 1, 1], axis=1) > 14)[at] | (np.bincount(at, p[m, 1], len(size)) / np.maximum(size, 1) > .4 * self.rig.neck + .6)[at]      # no picture shows this trim clearly, but the texture has its colour there. On top of the head it has skin where hair should be
                if m.any(): small = np.where(m)[0][(size[at] < 25) | crumb | guess]; small = small[~clear[small] | (open_all & ~keep)[small]]; lb[small] = -1; isle[small] = 1
        return lb

    def _pieces(self, p, lb):
        """connected pieces of one material along the surface -> points in each piece, piece of each point"""
        V = self.mesh[0]; a, b, _ = self.edges; k = len(V); at = cKDTree(V).query(p, workers=4)[1]; vl = lb[cKDTree(p).query(V, workers=4)[1]]; e = vl[a] == vl[b]
        n, part = connected_components(coo_matrix((np.ones(e.sum()), (a[e], b[e])), (k, k)), False); piece = np.where(vl[at] == lb, part[at], n); return np.bincount(piece, minlength=n + 1), piece      # the last one: points that differ from their mesh point

    def _flow(self, w, X, known, guess, g):
        """values X of the known mesh points spread over the unknown ones along the edges (weights w), with a light pull (g) towards a guess"""
        a, b, _ = self.edges; n = len(X); s, u = np.where(known)[0], np.where(~known)[0]; W = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()[u]; A = diags(np.asarray(W.sum(1)).ravel() + g) - W[:, u]; B = W[:, s] @ X[s] + g * guess; M = diags(1 / A.diagonal()); X = X.copy()
        for c in range(X.shape[1]): X[u, c] = cg(A, B[:, c], x0=guess[:, c], rtol=1e-4, maxiter=600, M=M)[0]
        return X

    def _spread(self, p, n, tp, lb, q, g=.05, sigma=4):
        """materials of the points q that no picture shows clearly (inside a collar, under the chin, in an ear). The known materials flow
        along the surface like heat; folds and the colour borders of the TRELLIS.2 texture stop them."""
        V, F, N, T = self.mesh; i = np.where(lb >= 0)[0]; k = self.ncls; d, j = cKDTree(p[i]).query(V, k=5, workers=4); j = i[j]; ok = (d < .006) & (np.einsum('nkc,nc->nk', n[j], N) > .3) & (np.linalg.norm((tp[j] - T[:, None]) * [.6, 1, 1], axis=2) < 9)
        S = np.stack([((lb[j] == c) & ok).sum(1) for c in range(k)], 1).astype(float); m = S.sum(1); known = (m >= 2) & (S.max(1) > .7 * m); S /= np.maximum(m, 1)[:, None]
        a, b, fold = self.edges; w = np.exp(-(np.linalg.norm((T[b] - T[a]) * [.6, 1, 1], axis=1) / sigma) ** 2 - (fold / .3) ** 2) + 1e-4
        s = np.where(known)[0]; r = np.random.default_rng(0).choice(s, min(len(s), 30000), replace=False); u = np.where(~known)[0]
        if len(u) and len(s):
            f = lambda x: np.c_[x[1] / 7, x[0] / .12]; dj = cKDTree(f((V[r], T[r]))).query(f((V[u], T[u])), k=25, workers=4); h = 1 / (dj[0] + .2); guess = (S[r][dj[1]] * h[..., None]).sum(1) / h.sum(1)[:, None]      # what has this colour round here
            S = self._flow(w, S, known, guess, g)
        d, j = cKDTree(V).query(p[q], k=6, workers=4); w = np.maximum(np.einsum('nkc,nc->nk', N[j], n[q]), .02) / (d + 1e-3); return np.einsum('nkc,nk->nc', S[j], w).argmax(1)

    @staticmethod
    def _vote(dj, lb):
        d, j = dj; w = 1 / (d + .05); L = lb[j]; s = np.stack([(w * (L == c)).sum(1) for c in range(lb.max() + 1)], 1); return s.argmax(1)

    def hair(self, p):
        """0..1 per point: hair that belongs to the head although it hangs lower"""
        if not self.c['hair']: return np.zeros(len(p))
        if not hasattr(self, '_h'):
            m = np.isin(self.label, self.c['hair'] + self.c.get('hang', [])) & ~(self.am & (np.abs(self.hp[:, 0]) > self.rig.J['elb'][0])); g = np.round((self.hp - self.hp.min(0)) / .008).astype(int); vox = np.zeros(g.max(0) + 1, bool); vox[tuple(g[m].T)] = 1; l, _ = ndi.label(vox, np.ones((3, 3, 3)))
            top = np.unique(l[tuple(g[m & (self.hp[:, 1] > .85)].T)]); self._h = m & np.isin(l[tuple(g.T)], top[top > 0]); self._t = cKDTree(self.hp)
        _, j = self._t.query(p, k=8, workers=4); return self._h[j].mean(1)

    # ------------------------------------------------------------ colours
    def _light(self, p, n):
        """how much light and shade every picture gives, smoothed over the surface: each picture has its own lighting, a quick change shows as an edge"""
        W = np.stack([a[3] for a in self.project(p, n)[0]], 1); W /= W.sum(1, keepdims=True); self.lo0 = p.min(0) - .08; g = np.round((p - self.lo0) / .01).astype(int); sh = g.max(0) + 9; f = lambda v: ndi.gaussian_filter(np.bincount(np.ravel_multi_index(g.T, sh), v, np.prod(sh)).reshape(sh).astype('f4'), 2.6, truncate=3); k = f(np.ones(len(p))) + 1e-6
        self.wg = [f(W[:, i]) / k for i in range(4)]

    def _marks(self, p, n):
        """where the front picture has eyes, brows and lashes (tree of points, or None)"""
        _, r, c, w = self.project(p, n)[0][0]; d = self.detail['front']; r, c = (np.clip(np.round(t).astype(int), 0, s - 1) for t, s in zip((r, c), d.shape)); m = (w > .15) & (d[r, c] > 0) & (p[:, 1] > self.rig.neck); return cKDTree(p[m]) if m.sum() > 50 else None

    def _agree(self, p, n):
        """a pixel lends no colour to its material when the surface there turned out to be another one (the dark plate under a head)"""
        hit = {k: np.zeros((2,) + m.shape, 'f4') for k, m in self.classes.items()}
        for nm, r, c, w in self.project(p, n)[0]:
            i = np.where(w > .2)[0]; m = self.classes[nm]; r, c = (np.clip(np.round(t[i]).astype(int), 0, s - 1) for t, s in zip((r, c), m.shape)); np.add.at(hit[nm], ((m[r, c] == self.label[i]).astype(int), r, c), 1)
        f, f1 = (lab(np.stack([blur(self.img['side'][..., i], q) for i in range(3)], -1)) * [.6, 1, 1] for q in (2, 1)); m = self.classes['side']; far, tip = np.zeros((2,) + m.shape, bool)
        for c in range(self.ncls):
            q = (m == c) & self.inner['side']
            if q.sum() > 500:
                mid = np.median(f[q], 0); far |= (m == c) & (np.linalg.norm(f - mid, axis=2) > 32); off = (m == c) & (np.linalg.norm(f1 - mid, axis=2) > 24) & (f1[..., 0] < mid[0])
                l, k = ndi.label(off & ~ndi.binary_dilation(self.detail['side'], iterations=6)); at = np.unique(l[ndi.binary_dilation((m >= 0) & (m != c), iterations=4)]); small = np.bincount(l.ravel()) < (.022 * self.frame['side'][1]) ** 2; tip |= (l > 0) & np.isin(l, at) & small[l]      # the tip of a lock of hair on the forehead
        self.inner['side'] &= ~ndi.binary_dilation(ndi.binary_opening(far & ~ndi.binary_dilation(self.detail['side'], iterations=6), iterations=4), iterations=8) & ~ndi.binary_dilation(tip, iterations=6)      # something else that only looks like a part of it from this side
        for nm, (no, yes) in hit.items(): self.inner[nm] &= (ndi.gaussian_filter(no, 2.5) <= 1.5 * ndi.gaussian_filter(yes, 2.5)) | ndi.binary_dilation(self.detail[nm], iterations=9)

    def _layer(self, nm, c):
        m = (self.classes[nm] == c) & self.inner[nm]
        if m.sum() < 150: return None
        at = tuple(slice(max(0, int(i.min()) - 50), int(i.max()) + 51) for i in np.where(m)); m = m[at]; det = self.detail[nm][at] > 0      # only the part of the picture with this material
        e = ndi.binary_erosion(m, iterations=2); b = self.img[nm][at]; ok = e if e.sum() > 100 else m; f = extend(b, ok).astype('f4'); d = ndi.binary_dilation(det & m, iterations=7); plain = f
        if d.any() and (ok & ~d).sum() > 100: plain = np.where(d[..., None], extend(b, ok & ~d, 6), f).astype('f4')          # light without eyes, buttons and prints: only that is blended between pictures
        lo, mid = (np.stack([blur(plain[..., i], q) for i in range(3)], -1).astype('f4') for q in (22, 7)); return (lo, mid - lo, f - mid, plain - mid), at[0].start, at[1].start

    def _parts(self, p, n, step=300000):
        """projection, light weights and material shares in slices, kept as 32 bit: 2.6 million texels would need gigabytes otherwise"""
        out = []
        for i in range(0, len(p), step):
            a, b = p[i:i + step], n[i:i + step]; pr, arm, _ = self.project(a, b); d, j = self.tree.query(np.c_[a, b * .006], k=14, workers=4); w = np.exp(-(d / np.maximum(.0022, d[:, 3:4])) ** 2); w = (w / w.sum(1, keepdims=True)).astype('f4')
            P = np.exp(45 * np.einsum('nkc,nk->nc', self.vote[j], w)); P /= P.sum(1, keepdims=True); g = ((a - self.lo0) / .01).T
            out.append((np.stack([np.stack(t[1:4], 1) for t in pr], 1).astype('f4'), arm, P.astype('f4'), self.label[j[:, 0]], np.stack([ndi.map_coordinates(v, g, order=1, mode='nearest') for v in self.wg], 1).astype('f4')))
        return [np.concatenate(v) for v in zip(*out)]

    def colour(self, p, n):
        k = len(p); first = self.shade is None                                                     # the mesh itself is painted once along with the first points: its colours fill what no picture shows
        if first: p, n = np.concatenate([p, self.mesh[0]]).astype(p.dtype), np.concatenate([n, self.mesh[2]]).astype(n.dtype)
        A, arm, P, L0, Ws = self._parts(p, n); pr = [(VIEW[k][0], A[:, k, 0], A[:, k, 1]) for k in range(4)]; W = A[:, :, 2]; s = 1 - smooth(.3, .6, np.abs(n[:, 2])); sharp = np.stack([s * 0 + 1, s * 0 + 1, s, s], 1).astype('f4') + 1e-6; col = np.zeros((len(p), 3), 'f4'); best = np.zeros(len(p), 'f4')
        W3 = [np.maximum(smooth(.08, .2, W[:, a]), smooth(.004, .012, W[:, a]) * (p[:, 1] > self.rig.neck)) * sample([self.soft[n]], pr[a][1], pr[a][2])[0][:, 0] for a, n in ((0, 'front'), (1, 'back'))]
        near = max(.045, .2 * (1 - self.rig.neck)); beside = smooth(1.35 * near, near, self.marks.query(p, workers=4, distance_upper_bound=1.4 * near)[0].clip(0, 1)) if self.marks else np.zeros(len(p))      # an eye is painted from the front: the one of the side picture sits a little beside it
        for c in range(self.ncls):
            s = P[:, c]; q = np.where(s > .02)[0]
            if not len(q): continue
            with ThreadPoolExecutor(3) as t: lay = dict(zip(('front', 'back', 'side'), t.map(lambda nm: self._layer(nm, c), ('front', 'back', 'side'))))      # one material at a time: a layer set is 100 MB
            has = np.array([lay[a[0]] is not None for a in pr])
            if not has.any(): continue
            Wq = W[q] * has + 1e-9 * has; wl = Ws[q] * has + 1e-6 * has; wl /= wl.sum(1, keepdims=True); wh = Wq * sharp[q]; wh /= wh.max(1, keepdims=True); wm, wh = (t / t.sum(1, keepdims=True) for t in (wl ** 2, wh ** 8)); conf = smooth(.004, .06, Wq.max(1))[:, None]
            for a in (0, 1):                                                                                # eyes and prints come from the front or back picture alone
                if has[a]: u = W3[a][q][:, None]; wh = wh * (1 - u) + np.eye(4)[a] * u

            def one(j):
                if not has[j]: return 0
                nm, r, cc = pr[j]; i = np.where(np.maximum(wl[:, j], wh[:, j]) > .004)[0]; o = np.zeros((len(q), 3), 'f4'); ims, r0, c0 = lay[nm]; lo, mid, hi, bare = sample(ims, r[q[i]] - r0, cc[q[i]] - c0)
                if j > 1: u = np.maximum(smooth(.02, .05, W[q[i], 0] * has[0]), beside[q[i]])[:, None]; hi = hi * (1 - u) + bare * u
                o[i] = lo * wl[i, j][:, None] + (mid * wm[i, j][:, None] + hi * wh[i, j][:, None]) * conf[i]; return o
            with ThreadPoolExecutor(4) as t: v = sum(t.map(one, range(4)))
            col[q] += v * s[q][:, None]; best[q] += s[q]
        col /= np.maximum(best, 1e-6)[:, None]; w = W.max(1); col = self._shoulder(p, n, col, np.where(arm, 0, w))
        if first: self._shade(col[k:], w[k:], arm[k:], L0[k:])
        return self._fill(p[:k], n[:k], col[:k], w[:k], P[:k], arm[:k])

    def _shoulder(self, p, n, col, w):
        """tops of the shoulders face none of the cameras: continue the edge of the front and back pictures over them. w = how well a picture does show the point"""
        r = self.rig; x, y, z = p.T; ax = np.abs(x); e, T, Z = self.rid; rt, rz = np.interp(ax, e, T), np.interp(ax, e, Z); d = np.hypot(np.maximum(0, rt - y), z - rz); q = np.where((ax > .55 * r.pit) & (ax < r.pit + .045) & (y > r.pity + .03) & (y < r.neck - .01) & (d < .05) & (n[:, 1] > .3))[0]
        if not len(q): return col
        cloth = np.bincount(self.label[(np.abs(self.hp[:, 0]) < r.pit) & (np.abs(self.hp[:, 1] - r.pity) < .03) & ~self.am], minlength=self.ncls).argmax(); q = q[self.label[self.tree.query(np.c_[p[q], n[q] * .006], workers=4)[1]] == cloth]
        if not len(q): return col
        t = smooth(.048, .025, d[q]) * smooth(.55 * r.pit, .65 * r.pit, ax[q]) * smooth(r.pit + .045, r.pit + .022, ax[q]) * smooth(.3, .6, n[q, 1]) * smooth(.5, .25, w[q]); f = smooth(-.006, .006, z[q] - rz[q]); new = np.zeros((len(q), 3)); tot = 0
        for nm, sg, fw in (('front', 1, f), ('back', -1, 1 - f)):
            lay = self._layer(nm, cloth)
            if lay is None: continue
            lay, r0, c0 = lay
            b, h, cx = self.frame[nm]; m = self.fg[nm] & (self.classes[nm] == cloth); u = np.linspace(-r.pit * self.k - .05, r.pit * self.k + .05, 160); lim = b - (r.neck - .012) * h; top = []
            for c in np.round(cx + u * h).astype(int): k = np.where(m[:, c] & (np.arange(SIZE) > lim))[0]; top.append(k[0] if len(k) else np.nan)
            top = np.array(top); ok = np.isfinite(top)
            if ok.sum() < 20: continue
            U = sg * x[q] * self.k; row = np.interp(U, u[ok], ndi.median_filter(top[ok], 5)) + (.007 + d[q]) * h; cc = cx + U * h
            new += fw[:, None] * np.stack([ndi.map_coordinates(lay[0][..., i] + lay[1][..., i] + lay[2][..., i], [row - r0, cc - c0], order=1, mode='nearest') for i in range(3)], 1); tot = tot + fw
        if np.isscalar(tot): return col
        t = (t * smooth(.3, .6, tot))[:, None]; col[q] = col[q] * (1 - t) + new / np.maximum(tot, 1e-3)[:, None] * t; return col

    def _fill(self, p, n, col, w, P, arm):
        """parts no picture shows well (soles, inner legs, under the chin): the colour around them flows in, inside the same material"""
        t = np.maximum(smooth(.15, .05, w), smooth(.35, .22, w) * smooth(-.7, -.85, n[:, 1])); q = np.where((t > 0) & ~arm)[0]      # a surface that faces down is seen at a flat angle: the shadow line of the chin would be stretched over it
        if not len(q): return np.clip(col, 0, 255)
        V, _, N, _ = self.mesh; t = t[q][:, None]; d, j = cKDTree(V).query(p[q], k=12, workers=4); h = np.maximum(np.einsum('nkc,nc->nk', N[j], n[q]), .02) / (d + 1e-3); new = np.zeros((len(q), 3))
        for c in range(self.ncls):
            i = np.where(P[q, c] > .01)[0]
            if len(i): g = h[i] * np.where(self.vlabel[j[i]] == c, 1, 1e-4); new[i] += P[q[i], c][:, None] * np.einsum('nkc,nk->nc', self.shade[j[i]], g / g.sum(1, keepdims=True))
        col[q] = col[q] * (1 - t) + new / np.maximum(P[q].sum(1), 1e-6)[:, None] * t; return np.clip(col, 0, 255)

    def _shade(self, C, w, arm, lb):
        """smooth colour of every mesh point: from the pictures where they show it well, spread along the surface elsewhere"""
        self.vlabel = lb; good = (w > .35) | arm; a, b, fold = self.edges
        guess = np.stack([np.median(C[m], 0) if (m := good & (lb == c)).sum() > 20 else np.median(C[lb == c], 0) if (lb == c).any() else C.mean(0) for c in range(self.ncls)])[lb]
        self.shade = self._flow(np.where(lb[a] == lb[b], np.exp(-(fold / .6) ** 2) + .01, 1e-6), C, good, guess[~good], 2e-3)
