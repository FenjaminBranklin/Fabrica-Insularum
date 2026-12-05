"""v1.9b: cliff coasts transplanted from the OG islands along our shoreline.

User on the synthetic 1.9 cliffs: "viel zu gerade, wie die Eiger-Nordwand" / "immer noch unnatürlich und
viel zu fallend, orientier dich an OG Klippen".  So the cliff coast is no longer synthesised: every OG
island's shoreline is traced; stretches that are cliff coast (> 3.5 m four tiles inland, no beach, no
river mouth) form a library of shore-parallel strips.  Our shoreline outside the harbour bays is tiled
with such strips (25-50 tiles each, 4-tile cross-fades), mapped by (along-shore position, distance to the
waterline).  Heights, material maps, grit, displacement, trees and buildable areas within ~10 tiles of
the water come 1:1 from the OG cliff; the height offset to our plateau is faded in over those 10 tiles.
Our waterline stays where it is (the OG strip starts at its own waterline).

v1.10 (user on 1.9: "minimal zu gestaucht, der Uebergang muss weniger aggressiv sein"; measured with
cliffcheck.py): the OG strips ended at ~6.5 m after 6 tiles, then came a flat shelf (7-10 tiles) and our
plateau climbed on to ~14 m over the next 20 tiles - a low, sharp-shouldered step instead of the OG
flank that rolls over continuously to its plateau.  Each strip is now stretched along the normal by s
(1.15-1.6, chosen per segment together with the strip) in BOTH directions - d -> s*d, h -> s*h - so the
flank keeps the OG slope but reaches our plateau where it joins (11*s tiles inland).  Materials, grit,
displacement and trees are looked up at d/s.  The curvature fade (coves) no longer applies within
7 tiles of the water: in a tight cove (x85 z291) it left a 3-tile notch of our own grass slope in the
cliff - the green 'Rutsche' seen in game.
"""
import numpy as np
import ogdata  # noqa: F401
from scipy.ndimage import gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree

from island_v16 import N, smooth
from coast_v17 import open_sea

DS = np.arange(-3, 12.01, .5)           # distances to the waterline sampled per strip (tiles)
S_GRID = np.array([1.15, 1.25, 1.35, 1.45, 1.6])   # v1.10 stretch factors along the normal
S_PREF = 1.4
DSO = np.arange(-3, 12*S_GRID[-1]+.01, .5)         # our side: distances covered by a stretched strip
STEP = .5                               # along-shore sample spacing (tiles)
K4 = int(np.flatnonzero(np.isclose(DS, 4))[0])
K1 = int(np.flatnonzero(np.isclose(DS, 1))[0])
K11 = int(np.flatnonzero(np.isclose(DS, 11))[0])
DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def trace(mask):
    """Moore-neighbour boundary of the largest component of mask (row, col), closed, ordered."""
    lab, n = label(mask)
    big = np.argmax(np.bincount(lab.ravel())[1:])+1
    m = np.pad(lab == big, 1)
    r0, c0 = np.argwhere(m)[0]
    cur, back = (r0, c0), (r0, c0-1)
    out = [cur]
    for _ in range(4*m.size):
        i = DIRS.index((back[0]-cur[0], back[1]-cur[1]))
        for k in range(1, 9):
            d = DIRS[(i+k) % 8]
            p = (cur[0]+d[0], cur[1]+d[1])
            if m[p]:
                pd = DIRS[(i+k-1) % 8]
                back = (cur[0]+pd[0], cur[1]+pd[1])
                cur = p
                break
        if cur == out[0] and len(out) > 2:
            break
        out.append(cur)
    return np.array(out, float)-1


def shoreline(h, step_px=2):
    """Smoothed, uniformly resampled shoreline (tile coords x, z), inward normals, of the main land."""
    land = ~open_sea(h)
    rc = trace(land)/step_px                         # half-tile grid -> tiles
    xz = rc[:, ::-1]
    xz = gaussian_filter1d(xz, 3., axis=0, mode='wrap')
    seg = np.hypot(*np.diff(np.vstack([xz, xz[:1]]), axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    u = np.arange(0, s[-1], STEP)
    P = np.column_stack([np.interp(u, s, np.r_[xz[:, 0], xz[0, 0]]), np.interp(u, s, np.r_[xz[:, 1], xz[0, 1]])])
    P = gaussian_filter1d(P, 2., axis=0, mode='wrap')
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)+1e-9
    Nn = np.column_stack([-T[:, 1], T[:, 0]])
    probe = lambda q: map_coordinates(h, [2*q[:, 1], 2*q[:, 0]], order=1, mode='nearest')
    if np.mean(probe(P+2*Nn) > probe(P-2*Nn)) < .5:
        Nn = -Nn
    return P, T, Nn


def strips(I):
    """OG cliff strips of one island: list of (source coords (m, len(DS), 2) as x,z) runs."""
    h = I.h
    P, T, Nn = shoreline(h)
    src = P[:, None, :]+DS[None, :, None]*Nn[:, None, :]
    hs = map_coordinates(h, [2*src[..., 1], 2*src[..., 0]], order=1, mode='nearest')
    rd = map_coordinates(I.rdist.astype(np.float32), [P[:, 1], P[:, 0]], order=0, mode='nearest')
    inside = np.all((src > 2) & (src < I.n-2), axis=(1, 2))
    land = hs[:, DS >= .5]
    ok = (hs[:, K4] > 3.5) & (hs[:, K1] > .6) & (land.min(1) > .2) & (rd > 10) & inside
    ok = gaussian_filter1d(ok.astype(float), 3, mode='wrap') > .7
    runs = []
    lab, n = label(ok)
    for k in range(1, n+1):
        idx = np.flatnonzero(lab == k)
        if len(idx) >= 50:
            runs.append((src[idx], hs[idx]))
    return runs


def transplant(out, isl, rng, wb_fn):
    """Replace the coast band outside the harbour bays by OG cliff strips. wb_fn(h) -> cliff weight grid."""
    h = out['h']
    wb = wb_fn(h)
    library = []
    for k, I in enumerate(isl):
        for src, hs in strips(I):
            library.append((k, src, hs))
    P, T, Nn = shoreline(h)
    M = len(P)
    ray = P[:, None, :]+DSO[None, :, None]*Nn[:, None, :]
    h_our = map_coordinates(h, [2*ray[..., 1], 2*ray[..., 0]], order=1, mode='nearest')
    at = lambda ids, d: h_our[ids, np.clip(np.rint((d-DSO[0])/.5).astype(int), 0, len(DSO)-1)]   # h_our(ids, d)
    wbs = map_coordinates(wb, [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    want = wbs > .3
    # tile the wanted arcs with OG strips (segments overlap by B samples, trapezoid weights)
    B = 8
    Hsum = np.zeros((M, len(DSO))); Wsum = np.zeros(M); Ssum = np.zeros(M)
    prim = np.full(M, -1); primw = np.zeros(M); prim_src = np.zeros((M, len(DS), 2))
    if want.all():
        want[0] = False
    start = int(np.flatnonzero(~want)[0])
    order = np.roll(np.arange(M), -start)
    lab, n = label(want[order])
    used = 0
    for a in range(1, n+1):
        arc = order[lab == a]
        pos = 0
        while pos < len(arc):
            rest = len(arc)-pos
            best = None
            for _ in range(80):
                k, src, hs = library[rng.integers(len(library))]
                L = int(min(rest, len(src)-2*B, rng.integers(40, 101)))
                if L < 20:
                    continue
                if 0 < rest-L < 20:
                    L = rest if rest+2*B <= len(src) else max(20, rest-20)
                L = min(L, len(src)-2*B)
                span = np.arange(pos-B, pos+L+B)
                ids_ = arc[np.clip(span, 0, len(arc)-1)]
                o = int(rng.integers(0, len(src)-len(span)+1))
                # v1.10: the stretched strip (s*h at s*d) has to meet our terrain where it ends (11*s inland)
                top = hs[o:o+len(span), K11]
                res = [np.abs(s*top-at(ids_, 11*s)).mean()+.8*abs(s-S_PREF) for s in S_GRID]
                si = int(np.argmin(res))
                # 1.9 asked for the FULL plateau height already 4 tiles inland -> steep strips with a sharp shoulder;
                # OG cliffs roll over: h(4) ~ 0.6 h(11) (median of all OG cliff profiles, cliffcheck.py)
                score = res[si]+.6*S_GRID[si]*np.abs(hs[o:o+len(span), K4]-.6*top).mean()-.004*L
                if best is None or score < best[0]:
                    best = (score, k, src[o:o+len(span)], hs[o:o+len(span)], L, span, ids_, S_GRID[si])
            if best is None:
                pos += 20
                continue
            _, k, ssrc, shs, L, span, ids_, s = best
            w = np.minimum(1, np.minimum(np.arange(len(span))+1, len(span)-np.arange(len(span)))/(2*B))
            w[(span < 0) | (span >= len(arc))] = 0
            # stretched profile on our distance grid: s*h(d/s) on land, unchanged under water
            dsrc = np.where(DSO > 0, DSO/s, DSO)
            sh = np.array([np.interp(dsrc, DS, row) for row in shs])*np.where(DSO > 0, s, 1.)[None, :]
            np.add.at(Hsum, ids_, w[:, None]*sh)
            np.add.at(Wsum, ids_, w)
            np.add.at(Ssum, ids_, w*s)
            better = w > primw[ids_]
            prim[ids_[better]] = k
            primw[ids_[better]] = w[better]
            prim_src[ids_[better]] = ssrc[better]
            pos += L
            used += 1
    has = Wsum > 0
    Hog = np.where(has[:, None], Hsum/np.maximum(Wsum, 1e-9)[:, None], h_our)
    sfac = gaussian_filter1d(np.where(has, Ssum/np.maximum(Wsum, 1e-9), S_PREF), 4, mode='wrap')
    dj = 11*sfac                                                    # where the stretched strip joins our terrain
    corr = np.clip(np.array([np.interp(dj[j], DSO, h_our[j]-Hog[j]) for j in range(M)]), -5, 6)
    corr = gaussian_filter1d(corr, 6, mode='wrap')
    Hnew = Hog+corr[:, None]*smooth(DSO[None, :]/dj[:, None])
    tree = cKDTree(P)
    # curvature of our shoreline: moving inland by ds the along-shore scale is (1 - kappa*ds); where the
    # mapping fans out (coves) or folds (narrow capes) the strip is faded out instead of smeared radially
    dT = np.gradient(T, axis=0)/STEP
    kappa = gaussian_filter1d((dT*Nn).sum(1), 4, mode='wrap')
    # near a join between two strips the material source switches along a ragged line, not a straight one
    join = np.convolve(np.r_[prim[-8:], prim, prim[:8]] != np.roll(np.r_[prim[-8:], prim, prim[:8]], 1),
                       np.ones(17), 'same')[8:-8] > 0

    def locate(S, off, per_tile):
        """Grid cells (S x S, centre j+off per_tile) near the coast: nearest shore sample, (i_frac, ds)."""
        q = (np.arange(S)+off)/per_tile
        zz, xx = np.meshgrid(q, q, indexing='ij')
        d0, i0 = tree.query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=12*S_GRID[-1]+1)
        sel = np.isfinite(d0)
        cells = np.flatnonzero(sel)
        i = i0[sel]
        v = np.column_stack([xx.ravel()[cells], zz.ravel()[cells]])-P[i]
        ds = (v*Nn[i]).sum(1)
        t = (v*T[i]).sum(1)/STEP
        fi = (i+t) % M
        stretch = 1-kappa[i]*np.maximum(ds, 0)
        fade = smooth((1.7-stretch)/.4)*smooth((stretch-.45)/.2)
        fade = np.maximum(fade, 1-smooth((ds-7)/2))        # v1.10: never fade out the cliff face itself
        dss = np.where(ds > 0, ds/sfac[i], ds)            # v1.10: position inside the (unstretched) OG strip
        keep = (ds > -3) & (dss < 12) & has[i] & (fade > .02)
        return cells[keep], fi[keep], ds[keep], i[keep], fade[keep], dss[keep]

    def tab(A, fi, ds):
        """Bilinear lookup of a per-(sample, DS) table."""
        k = (ds-DS[0])/.5                                  # DS and DSO share start and step
        i0 = np.floor(fi).astype(int) % M; i1 = (i0+1) % M; a = fi-np.floor(fi)
        k0 = np.clip(np.floor(k).astype(int), 0, A.shape[1]-2); b = np.clip(k-k0, 0, 1)
        return ((1-a)*(1-b))[..., None]*A[i0, k0]+(a*(1-b))[..., None]*A[i1, k0] + \
            ((1-a)*b)[..., None]*A[i0, k0+1]+(a*b)[..., None]*A[i1, k0+1] if A.ndim == 3 else \
            (1-a)*(1-b)*A[i0, k0]+a*(1-b)*A[i1, k0]+(1-a)*b*A[i0, k0+1]+a*b*A[i1, k0+1]

    # ---- heights (half-tile grid) and displacement
    cells, fi, ds, i, fade, dss = locate(2*N+1, 0, 2)
    wgt = map_coordinates(wb, [2*np.clip(P[i, 1], 0, N), 2*np.clip(P[i, 0], 0, N)], order=1)
    w = wgt*(1-smooth((dss-8.5)/3))*(1-smooth((-ds-1.8)/1.2))*fade
    hf = h.ravel().copy()
    hf[cells] = hf[cells]*(1-w)+tab(Hnew, fi, ds)*w
    out['h'] = hf.reshape(h.shape)
    src = tab(prim_src, fi, dss)
    hard = (w > .5) & (prim[i] >= 0)
    for key, grid in (('gdisp', 'gdisp'), ('rdisp', 'rdisp')):
        arr = out[key].ravel()
        for k in np.unique(prim[i][hard]):
            m = hard & (prim[i] == k)
            I = isl[k]
            val = getattr(I, grid)[np.clip(np.rint(2*src[m, 1]).astype(int), 0, 2*I.n),
                                   np.clip(np.rint(2*src[m, 0]).astype(int), 0, 2*I.n)]
            arr[cells[m]] = val
        out[key] = arr.reshape(out[key].shape)
    # ---- materials: ids (4 per tile), alpha (8 per tile), grit (2 per tile), trees / area (tiles)
    mask4 = np.zeros((4*N, 4*N), bool)
    for key, S2, per in (('ids', 4*N, 4), ('alpha', 8*N, 8), ('grit', 2*N, 2), ('trees', N, 1), ('area', N, 1)):
        cells2, fi2, ds2, i2, fade2, dss2 = locate(S2, .5, per)
        q = (np.arange(S2)+.5)/per
        jn = join[i2]
        if jn.any():                                  # ragged material seam between neighbouring strips
            zc, xc = np.divmod(cells2[jn], S2)
            wob = np.sin(q[zc]*.9+q[xc]*.4)*2.5+np.sin(q[zc]*.31-q[xc]*.77)*2.5
            i2 = i2.copy(); fi2 = fi2.copy()
            i2[jn] = (i2[jn]+np.rint(wob).astype(int)) % M
            fi2[jn] = (fi2[jn]+np.rint(wob)) % M
        wg = map_coordinates(wb, [2*np.clip(P[i2, 1], 0, N), 2*np.clip(P[i2, 0], 0, N)], order=1)
        jitter = rng.uniform(-.12, .12, len(cells2))
        hard2 = (wg*(1-smooth((dss2-8.5)/3))*(1-smooth((-ds2-1.8)/1.2))*fade2+jitter > .5) & (prim[i2] >= 0)
        src2 = tab(prim_src, fi2, dss2)
        arr = out[key].reshape(-1)
        for k in np.unique(prim[i2][hard2]):
            m = hard2 & (prim[i2] == k)
            I = isl[k]
            if key in ('ids', 'alpha'):
                A, D = I.mats()
                grid = np.asarray(D if key == 'ids' else A)
            else:
                grid = {'grit': I.grit2, 'trees': I.trees, 'area': I.area}[key]
            R = grid.shape[0]/I.n
            r = np.clip((src2[m, 1]*R).astype(int), 0, grid.shape[0]-1)
            c = np.clip((src2[m, 0]*R).astype(int), 0, grid.shape[1]-1)
            arr[cells2[m]] = grid[r, c]
        out[key] = arr.reshape(out[key].shape)
        if key == 'ids':
            mask4.ravel()[cells2[hard2]] = True
    out['og_coast4'] = mask4
    out['cliff_w'] = wb
    return dict(strips_in_library=len(library), segments=used, shore_samples=int(want.sum()),
                coast_tiles=float(mask4.sum()/16), mean_abs_corr=float(np.abs(corr[want]).mean()),
                stretch_p10_50_90=np.percentile(sfac[want & has], [10, 50, 90]).round(2).tolist())
