"""F1 (the tester's play test 20.11.2026, world xl1-xl8-l1; report reports/generator/f1-drei-fixes.md): river sources.

Finding (work/f1/src_cmp.py, riv-before.jpg): the V2 plan puts every source into a plan massif, but
  * the quilted terrain does not reproduce the plan massif at the source: plan height 8.7-32.7 m -> terrain 5.6-14.8 m,
    the source ends in the plain at the mountain foot or next to a small hill ("Quelle aus dem Boden"), and
  * generator_v3.choose_rivers picks the kept rivers by slot-usable length only: a tributary (own spring) is kept
    as the second / third river (L-0001: tributary from a 9.6 m plain source into a river whose own spring lies at
    6.9 m), and a river with a high massif source is dropped for one with a low source (XL-0008 line 2, 18.3 m).

Rules (hard, on the terrain that is exported; ON by default, F1_RIVERS_OFF=1 = V3 behaviour):
  1 sources: every kept river starts in a real massif on the quilted terrain - bank height (max ground in 4 tiles)
    >= SRC_BANK_MIN, local relief range in 40 tiles >= SRC_RELIEF_MIN (same definition as the F1 mine rule), bank
    >= SRC_ABOVE_MIN over the local plain base and mountain around the spring (Massif).  Note: the OG RiverGrid ends
    at the valley floor (tips .3-8 m over the base), so the visible OG spring height comes from V1 (source_m 8.3-14.9 m).  A source that fails is extended upstream along the cheapest valley (Dijkstra, climbing costs)
    into the nearest cell that passes (<= SRC_REACH tiles); a tributary that cannot reach one is removed, a main river
    is kept and reported (f1_src_fail).
  2 one source per river system: choose_rivers keeps no tributary while independent sea-mouth rivers exist (no OG
    spring model is placed, so a tributary would be a second source).
"""
import math

import ogdata  # noqa: F401  (python-packages: scipy)
import os

import numpy as np
from scipy.ndimage import distance_transform_edt as edt, label

ON = os.environ.get('F1_RIVERS_OFF', '') != '1'
VERSION = 'f1.5'
SRC_BANK_MIN = 8.3       # m: smallest main-river source height of the 12 roman XL/L OG islands (V1 source_m 8.3-14.9)
SRC_RELIEF_MIN = 8.2     # m: OG minimum local relief range (40 tiles) at a mine access (F1 'real mountain')
SRC_ABOVE_MIN = 6.       # m over the local plain base (p10 of the dry land in 40 tiles): on the mountain, not its foot
SRC_HI_SHARE = .25       # share of the 12-tile disc higher than base + SRC_ABOVE_MIN (mountain around the spring)
SRC_BODY_MIN = 600       # tiles of the connected high ground (> base + SRC_ABOVE_MIN) the spring belongs to
SRC_DEEP_ABOVE = 8.      # an extended spring goes this far up (m over the base) when reachable ...
SRC_DEEP_HI = .45        # ... with this much mountain around it (not just over the threshold at the foot)
KEEP_MAIN = os.environ.get('F1_SRC_KEEP_MAIN', '') == '1'   # 1 = a failing main river stays (reported)
PLAN_SRC_MIN = 12.       # m plan height at a plan source: choose_rivers prefers these (terrain ~.55-.9 of the plan)
SRC_REACH = 40.          # tiles of upstream extension at most
SRC_SEP = 24.            # tiles: a spring this close to another river joins its valley (L-0001 7.8, XL-0003 14.2 still merged) -> fails
MOUNT_MIN = 400          # tiles of a mountain group (konstrukt_a1.MOUNT_MIN)


def _base_maps_ref(hc, R=40, step=2):
    """max and 10th percentile of the dry land within R tiles, coarse grid (step), upsampled to n x n."""
    n = hc.shape[0]
    m = (n+step-1)//step
    mx, p10 = np.zeros((m, m)), np.zeros((m, m))
    off = np.arange(-R, R+1, 2)
    oz, ox = np.meshgrid(off, off, indexing='ij')
    disc = np.hypot(oz, ox) <= R
    oz, ox = oz[disc], ox[disc]
    for i, z in enumerate(range(0, n, step)):
        zz = np.clip(z+oz, 0, n-1)
        for j, x in enumerate(range(0, n, step)):
            v = hc[zz, np.clip(x+ox, 0, n-1)]
            dv = v[v > 0]
            mx[i, j] = v.max()
            p10[i, j] = np.percentile(dv, 10) if dv.size else 0.
    up = lambda a: np.repeat(np.repeat(a, step, 0), step, 1)[:n, :n]
    return up(mx), up(p10)


# P1c (speed, byte-identical to _base_maps_ref): the reference runs np.percentile once per coarse cell (147k calls
# per 768 map, 79 maps per K terrain = 10M calls, ~1/3 of the K terrain stage).  _base_maps gathers the same disc
# samples for a block of cells at once, takes the max per row and the 10th percentile of the dry samples with ONE
# np.percentile call per group of cells with the same dry-sample count (the dry samples of a row are moved to its
# end by np.partition; percentile only depends on the multiset, the axis call is the same elementwise arithmetic).
# A small memo keeps the last maps: a call on a height field that differs from a remembered one in a few tiles
# (zugang_f3.carve_access: one corridor per pass) recomputes only the cells whose disc can reach a changed tile.
# P1C_OFF=1 = the reference loop.
P1C_ON = os.environ.get('P1C_OFF', '') != '1'
_BM_MEMO = []          # [(hc copy, R, step, mx coarse, p10 coarse)], newest last
_BM_MEMO_N = 4
_BM_CHUNK = 4096       # cells per gather (4096 x 1313 samples x 8 B = 43 MB)


def _bm_disc(R):
    off = np.arange(-R, R+1, 2)
    oz, ox = np.meshgrid(off, off, indexing='ij')
    disc = np.hypot(oz, ox) <= R
    return disc, oz[disc], ox[disc]


def _bm_cells(hc, R, step, ci, cj, mx, p10):
    """mx / p10 of the cells (ci, cj) exactly as _base_maps_ref: cells grouped by their dry-sample count k, one
    np.percentile(axis=1) per group chunk."""
    n = hc.shape[0]
    m = mx.shape[0]
    disc, oz, ox = _bm_disc(R)
    K = oz.size
    rows = np.clip(np.arange(m)[:, None]*step+oz[None, :], 0, n-1)*n      # flat index = rows[i] + cols[j]
    cols = np.clip(np.arange(m)[:, None]*step+ox[None, :], 0, n-1)
    flat = hc.ravel()
    if step == 2 and R % 2 == 0 and ci.size > 20000:
        # dry-sample count of every cell from the sample lattice (sample rows / cols 2*(i+d) clipped to the map)
        from scipy.ndimage import correlate
        r = R//2
        a = np.clip(2*(np.arange(m+2*r)-r), 0, n-1)
        lat = (hc[a[:, None], a[None, :]] > 0).astype(np.int32)
        cnt = correlate(lat, disc.astype(np.int32), mode='constant', cval=0)[r:r+m, r:r+m]
        c = cnt[ci, cj]
    else:
        c = np.empty(ci.size, np.intp)
        for a0 in range(0, ci.size, _BM_CHUNK):
            V = flat[rows[ci[a0:a0+_BM_CHUNK]]+cols[cj[a0:a0+_BM_CHUNK]]]
            c[a0:a0+_BM_CHUNK] = (V > 0).sum(axis=1)
    order = np.argsort(c, kind='stable')
    cs = c[order]
    ks, starts = np.unique(cs, return_index=True)
    ends = np.append(starts[1:], cs.size)
    for k, s0, s1 in zip(ks, starts, ends):
        for a0 in range(s0, s1, _BM_CHUNK):
            sel = order[a0:min(a0+_BM_CHUNK, s1)]
            zi, xj = ci[sel], cj[sel]
            V = flat[rows[zi]+cols[xj]]
            mx[zi, xj] = V.max(axis=1)
            if k == 0:
                p10[zi, xj] = 0.
                continue
            if k == K:
                Pk = V
            else:
                Pk = np.partition(np.where(V > 0, V, -np.inf), K-k, axis=1)[:, K-k:]
            p10[zi, xj] = np.percentile(Pk, 10, axis=1)


def _base_maps(hc, R=40, step=2):
    """max and 10th percentile of the dry land within R tiles, coarse grid (step), upsampled to n x n."""
    if not P1C_ON or hc.ndim != 2 or hc.shape[0] != hc.shape[1] or not np.issubdtype(hc.dtype, np.floating):
        return _base_maps_ref(hc, R, step)
    n = hc.shape[0]
    m = (n+step-1)//step
    up = lambda a: np.repeat(np.repeat(a, step, 0), step, 1)[:n, :n]
    best = None
    for e in _BM_MEMO:
        if e[0].shape == hc.shape and e[0].dtype == hc.dtype and e[1] == R and e[2] == step:
            ch = ~((e[0] == hc) | (np.isnan(e[0]) & np.isnan(hc)))
            k = int(ch.sum())
            if best is None or k < best[0]:
                best = (k, e, ch)
    if best is not None and best[0] == 0:
        e = best[1]
        # identity, not ==: the entries hold arrays (list.remove would compare them elementwise)
        del _BM_MEMO[[id(x) for x in _BM_MEMO].index(id(e))]
        _BM_MEMO.append(e)
        return up(e[3]), up(e[4])
    if best is not None:
        from scipy.ndimage import maximum_filter
        # every sample of a cell lies within R tiles (Chebyshev) of the cell centre, clipped samples too
        near = maximum_filter(best[2], size=2*R+1, mode='constant', cval=False)[::step, ::step][:m, :m]
        ci, cj = np.nonzero(near)
        if ci.size > .6*m*m:
            best = None
        else:
            mx, p10 = best[1][3].copy(), best[1][4].copy()
            _bm_cells(hc, R, step, ci.astype(np.intp), cj.astype(np.intp), mx, p10)
    if best is None:
        mx, p10 = np.zeros((m, m)), np.zeros((m, m))
        ci, cj = np.divmod(np.arange(m*m, dtype=np.intp), m)
        _bm_cells(hc, R, step, ci, cj, mx, p10)
    _BM_MEMO.append((hc.copy(), R, step, mx, p10))
    del _BM_MEMO[:-_BM_MEMO_N]
    return up(mx), up(p10)


class Massif:
    """'Real massif' test on a tile-centre height field hc (n x n, metres): the spring lies ON the mountain, not at
    its foot - bank >= SRC_BANK_MIN, bank >= SRC_ABOVE_MIN over the local plain base (p10 of the dry land in 40
    tiles), >= SRC_HI_SHARE of the 12-tile disc higher than base + SRC_ABOVE_MIN (mountain around the spring) and the
    local relief range >= SRC_RELIEF_MIN."""

    def __init__(self, hc, area=None):
        from scipy.ndimage import maximum_filter, uniform_filter
        self.hc = hc
        self.n = hc.shape[0]
        mx, p10 = _base_maps(hc)
        self.bank = maximum_filter(hc, 9)
        self.rel = mx-p10
        self.above = self.bank-p10
        self.hi = uniform_filter((hc > p10+SRC_ABOVE_MIN).astype(float), 25)
        high = hc > p10+SRC_ABOVE_MIN                 # a real massif: the high ground around is one big body
        lab, _ = label(high, np.ones((3, 3)))          # (tester: no '5 m hill' - a lone knoll is a few dozen tiles)
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        big = (lab > 0) & (sz[lab] >= SRC_BODY_MIN)
        self.body = edt(~big) <= 4
        self.mask = (self.body & (self.bank >= SRC_BANK_MIN) & (self.above >= SRC_ABOVE_MIN) & (self.hi >= SRC_HI_SHARE) &
                     (self.rel >= SRC_RELIEF_MIN) & (hc > 0))

    def relief(self, z, x):
        return self.rel[min(max(int(z), 0), self.n-1), min(max(int(x), 0), self.n-1)]

    def ok_mask(self):
        return self.mask

    def ok(self, x, z):
        zi, xi = int(z), int(x)
        return bool(0 <= zi < self.n and 0 <= xi < self.n and self.mask[zi, xi])

    def values(self, x, z):
        zi, xi = min(max(int(z), 0), self.n-1), min(max(int(x), 0), self.n-1)
        return dict(bank=round(float(self.bank[zi, xi]), 1), above=round(float(self.above[zi, xi]), 1),
                    hi=round(float(self.hi[zi, xi]), 2), relief=round(float(self.rel[zi, xi]), 1))


def _extend(p, M, avoid, okm):
    """Cheapest upstream valley from p[0] into a cell that passes the massif test; None if none within SRC_REACH."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    hc = M.hc
    n = M.n
    x0, z0 = p[0]
    R = int(SRC_REACH)+2
    zs, zt, xs, xt = max(int(z0)-R, 0), min(int(z0)+R+1, n), max(int(x0)-R, 0), min(int(x0)+R+1, n)
    H = hc[zs:zt, xs:xt]
    ok = okm[zs:zt, xs:xt].copy()
    yy, xx = np.mgrid[zs:zt, xs:xt]
    walk = (H > .3) & (~avoid[zs:zt, xs:xt] | (np.hypot(yy+.5-z0, xx+.5-x0) <= SRC_SEP+2.))   # never along another river
    near = np.zeros(H.size)
    h, w = H.shape
    idx = np.arange(h*w).reshape(h, w)
    rows, cols, cost = [], [], []
    for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[0:h-dz, max(0, -dx):w-max(0, dx)]
        b = idx[dz:h, max(0, dx):w+min(0, dx)]
        ha, hb = H.ravel()[a.ravel()], H.ravel()[b.ravel()]
        wa, wb = walk.ravel()[a.ravel()], walk.ravel()[b.ravel()]
        m = wa & wb
        L = math.hypot(dz, dx)
        # valley preference: climbing costs, a steep step (> .6 m per tile) costs a lot (no gorge through a wall)
        # upstream walk: a descent (back into a dip) costs, a climb is what we want, a wall step (> .6 m/tile) not
        dh = (hb-ha)/L
        c = L*(1.+2.*np.clip(-dh, 0, None)+.1*np.clip(dh, 0, None)+6.*np.clip(np.abs(dh)-.6, 0, None))
        cb = L*(1.+2.*np.clip(dh, 0, None)+.1*np.clip(-dh, 0, None)+6.*np.clip(np.abs(dh)-.6, 0, None))
        rows += [a.ravel()[m], b.ravel()[m]]
        cols += [b.ravel()[m], a.ravel()[m]]
        cost += [c[m], cb[m]]
    G = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), shape=(h*w, h*w)).tocsr()
    s = idx[int(z0)-zs, int(x0)-xs]
    D, pred = dijkstra(G, directed=True, indices=s, return_predecessors=True, limit=SRC_REACH*2)
    D = D.reshape(h, w)
    deep = ok & (M.above[zs:zt, xs:xt] >= SRC_DEEP_ABOVE) & (M.hi[zs:zt, xs:xt] >= SRC_DEEP_HI) & np.isfinite(D)
    cand = np.argwhere(deep if deep.any() else ok & np.isfinite(D))
    if not len(cand):
        return None
    order = np.argsort(D[cand[:, 0], cand[:, 1]])
    for k in order[:400]:
        cz, cx = cand[k]
        # walk back
        chain = []
        j = idx[cz, cx]
        while j != s and j >= 0:
            chain.append((j % w+xs+.5, j//w+zs+.5))
            j = pred[j]
        if len(chain) < 2:
            return None
        chain = np.array(chain, float)                      # new source (target cell) first ... next to p[0] last
        q = np.vstack([chain, p[:1]])
        # smooth and resample to 0.5 tiles
        from scipy.ndimage import gaussian_filter1d
        if len(q) > 6:
            q[1:-1] = np.column_stack([gaussian_filter1d(q[:, 0], 2., mode='nearest'),
                                       gaussian_filter1d(q[:, 1], 2., mode='nearest')])[1:-1]
        s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        t = np.arange(0, s_[-1], .5)
        ext = np.column_stack([np.interp(t, s_, q[:, 0]), np.interp(t, s_, q[:, 1])])
        return ext
    return None


def plan_coast_cost(line, distance):
    """Prefer a route inland when a candidate follows the shore for most of its run."""
    xy = line[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    inland = np.cumsum(step) < step.sum()-35.
    centre = (xy[1:]+xy[:-1])/2
    x, z = np.clip(centre.astype(int), 0, distance.shape[0]-1).T
    length = float(step[inland].sum())
    share = float(step[inland & (distance[z, x] <= 40.)].sum())/length if length else 0.
    # Placement still validates the real source against the massif. A low plan-height penalty
    # must not outweigh avoiding a long stretch that simply copies the silhouette.
    return 10000.*max(share-.69, 0.)


def plan_good(plan, line):
    """Plan-level preference (generator_v3.choose_rivers): the plan source lies in a plan massif at >= PLAN_SRC_MIN."""
    x, z = np.asarray(line)[0, :2]
    n = plan['H'].shape[0]
    zi, xi = min(max(int(z), 0), n-1), min(max(int(x), 0), n-1)
    return bool(plan['massif'][zi, xi]) and float(plan['H'][zi, xi]) >= PLAN_SRC_MIN


def fix_sources(out, paths, widths, parents):
    """Rule 1 on the quilted terrain (generator_v3.terrain, before carve_lines).  Edits paths / widths / parents in
    place (a removed tributary disappears from all three).  Returns the report dict."""
    if not ON or not paths:
        return dict(on=ON)
    h = out['h']
    n = (h.shape[0]-1)//2
    hc = h[1::2, 1::2][:n, :n]
    M = Massif(hc, out['area'])
    okm = M.ok_mask()
    rep = dict(version=VERSION, sources=[], extended=[], removed=[], fail=[])
    keep, dropped = [], set()
    for i, p in enumerate(paths):
        if parents[i] is not None and parents[i] in dropped:       # tributary of a removed river
            rep['removed'].append(dict(path=i, orphan=True))
            dropped.add(i)
            continue
        x, z = p[0]
        v0 = M.values(x, z)
        others = np.zeros((n, n), bool)              # other kept rivers: spring separation and extension corridor
        for j, q in enumerate(paths):
            if j == i or j in dropped:
                continue
            qi = np.clip(q[:, :2].astype(int), 0, n-1)
            others[qi[:, 1], qi[:, 0]] = True
        dist_o = edt(~others) if others.any() else np.full((n, n), 999.)
        sep = float(dist_o[int(min(max(z, 0), n-1)), int(min(max(x, 0), n-1))])
        if sep <= SRC_SEP:
            # f1.3 (XL-0003): a spring next to another river is not only moved - the upper course that runs along
            # the other river goes too (else both valleys merge into one system with two springs).  The river now
            # starts where it leaves the other river (> SRC_SEP); the massif test / extension below works from there.
            pi = np.clip(p[:, :2].astype(int), 0, n-1)
            far = dist_o[pi[:, 1], pi[:, 0]] > SRC_SEP
            k = int(np.argmax(far)) if far.any() else len(p)
            if k >= .6*len(p) or len(p)-k < 80:
                v0['sep'] = round(sep, 1)
                rep['removed'].append(dict(path=i, main=parents[i] is None, cut='along another river', **v0))
                dropped.add(i)
                continue
            rep.setdefault('cut', []).append(dict(path=i, points=k, tiles=round(k*.5, 1)))
            p = paths[i] = p[k:]
            widths[i] = widths[i][k:]
            x, z = p[0][:2]
            v0 = M.values(x, z)
            sep = float(dist_o[int(min(max(z, 0), n-1)), int(min(max(x, 0), n-1))])
        v0['sep'] = round(sep, 1)
        basic = M.ok(x, z) and sep > SRC_SEP
        # f1.2: the later steps (valley carve, OG slot sites, shave, wall talus) take 2-3 m off a spring that only
        # just passes (after-build XL-0001 / L-0001 failed the same test on the finished terrain) - such a spring
        # goes further up to a deep spot (SRC_DEEP_*) when one is reachable, else it stays as it is.
        if basic and v0['above'] >= SRC_DEEP_ABOVE and v0['hi'] >= SRC_DEEP_HI:
            rep['sources'].append(dict(path=i, **v0, ext=0))
            keep.append(i)
            continue
        avoid = dist_o <= SRC_SEP if others.any() else others
        ext = _extend(p[:, :2], M, avoid, okm & ~avoid)
        if ext is not None and basic:
            v1 = M.values(*ext[0])
            if not (v1['above'] >= SRC_DEEP_ABOVE and v1['hi'] >= SRC_DEEP_HI):
                ext = None                            # no deeper spot reachable: the passing spring stays
        if ext is None and basic:
            rep['sources'].append(dict(path=i, **v0, ext=0))
            keep.append(i)
            continue
        if ext is None:
            # 'sonst Flussstueck entfernen': a tributary always, a main river while another main river stays
            others_main = [j for j in range(len(paths)) if j != i and parents[j] is None and j not in dropped]
            if parents[i] is not None or (others_main and not KEEP_MAIN):
                rep['removed'].append(dict(path=i, main=parents[i] is None, **v0))
                dropped.add(i)
                continue
            rep['fail'].append(dict(path=i, **v0))
            rep['sources'].append(dict(path=i, **v0, ext=0))
            keep.append(i)
            continue
        k = len(ext)
        paths[i] = np.vstack([ext, p[1:]]) if p.shape[1] == 2 else np.vstack([np.column_stack([ext, np.repeat(p[:1, 2:], k, 0)]), p[1:]])
        widths[i] = np.r_[np.full(k-1, widths[i][0]), widths[i]]
        v1 = M.values(*paths[i][0][:2])
        rep['extended'].append(dict(path=i, tiles=round(k*.5, 1), before=v0, after=v1))
        rep['sources'].append(dict(path=i, **v1, ext=round(k*.5, 1)))
        keep.append(i)
    keep = [i for i in keep if parents[i] is None or parents[i] not in dropped]
    if len(keep) < len(paths):
        remap = {old: new for new, old in enumerate(keep)}
        paths[:] = [paths[i] for i in keep]
        widths[:] = [widths[i] for i in keep]
        parents[:] = [None if parents[i] is None else remap.get(parents[i]) for i in keep]
    rep['kept'] = len(paths)
    return rep


def report_after(out):
    """Spring test on the finished terrain (after carve, OG slot sites, shave, F1 walls) - what is exported."""
    if not ON:
        return dict(on=False)
    if not out.get('river_paths'):
        return dict(sources=[], ok=True)
    h = np.rint(out['h']*128)/128
    n = (h.shape[0]-1)//2
    M = Massif(h[1::2, 1::2][:n, :n])
    rows = []
    for i, P in enumerate(out.get('river_paths', [])):
        x, z = P[0][:2]
        rows.append(dict(path=i, ok=M.ok(x, z), **M.values(x, z)))
    return dict(sources=rows, ok=all(r['ok'] for r in rows))
