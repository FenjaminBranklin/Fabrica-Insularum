"""v1.11: whole OG coast profiles - massifs on the cliff coast, OG bay profiles in the harbour bays.

In-game feedback on 1.10 (screenshots feedback/sv-1.10, OG next to ours):
  Strand  OG: a broad sand band (~15-20 tiles) in a round bay, a flat turquoise shelf under water,
          a clean wet/dry line and a soft grass rim.  1.10: a narrow frayed strip, the water deep at
          once, grass down to the water.
  Klippen OG: high rock massifs with almost vertical walls, headlands, needles, changing height.
          1.10: an even, low ramp along a smooth curve with stretched texture.  "Das Strecken aus
          1.10 war die falsche Richtung."
So the coast band is no longer an OG strip squeezed/stretched onto our plateau: whole OG cross
sections are copied 1:1 (no stretch, s = 1), including their sea side:
  massifs(out, isl, rng, wb_fn)  outside the bays: OG steep-coast sections chosen for HIGH walls
        (wall height and section class alternate along the coast), copied from 8 tiles out at sea
        (needles, small headlands, the cliff foot) to 12 tiles inland, then blended into our terrain
        until 17 tiles.  Our smoothed shoreline stays the reference, so the coast outline keeps its
        large-scale course (the tester's rule) while the rock detail is the OG one.
  bays(out, isl, rng)  inside the four harbour bays, where the plain behind is reachable: OG beach
        sections (sand band >= 9 tiles, OG shelf -0.5 m at 4 tiles, ~-1.5 m at 10 tiles) copied
        from 18 tiles out at sea to 20 tiles inland - shelf, sand, wet/dry line, grass rim,
        materials, grit, displacement, trees and building area.
"""
import numpy as np
import ogdata
from scipy.ndimage import gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree

from island_v16 import N, smooth
from coast_og import shoreline, STEP
from coast_v17 import open_sea

SAND_IDS = ogdata.SAND


def sand_cover(I):
    """Lerp-over sand coverage per tile of an OG island (cached)."""
    f = ogdata.CACHE/f'{I.name}-sand111.npy'
    if f.exists():
        return np.load(f)
    A, D = I.mats()
    D = np.asarray(D); A = np.asarray(A)
    # ids: 4 cells per tile, 6 layers x 5 bit; alpha: 8 cells per tile
    ids = ogdata.unpack(D)
    al = ogdata.unpack(A[::2, ::2]).astype(np.float32)/31
    cov = np.zeros(ids.shape[:2], np.float32)
    for k in range(6):
        cov = cov*(1-al[..., k])+np.isin(ids[..., k], SAND_IDS)*al[..., k]
    n = I.n
    cov = cov.reshape(n, cov.shape[0]//n, n, -1).mean((1, 3))
    np.save(f, cov)
    return cov


# ------------------------------------------------------------------ libraries
def _sample(I, DS):
    P, T, Nn = shoreline(I.h)
    src = P[:, None, :]+DS[None, :, None]*Nn[:, None, :]
    hs = map_coordinates(I.h, [2*src[..., 1], 2*src[..., 0]], order=1, mode='nearest')
    rd = map_coordinates(I.rdist.astype(np.float32), [P[:, 1], P[:, 0]], order=0, mode='nearest')
    inside = np.all((src > 2) & (src < I.n-2), axis=(1, 2))
    return P, src, hs, rd, inside


def _runs(ok, src, hs, feat, minlen):
    ok = gaussian_filter1d(ok.astype(float), 3, mode='wrap') > .7
    lab, n = label(ok)
    out = []
    for k in range(1, n+1):
        idx = np.flatnonzero(lab == k)
        if len(idx) >= minlen:
            out.append((src[idx], hs[idx], feat[idx]))
    return out


MDS = np.arange(-8, 18.01, .5)            # massif sections: distances to the waterline (tiles)
BDS = np.arange(-18, 24.01, .5)           # bay sections


def _k(DS, d):
    return int(np.flatnonzero(np.isclose(DS, d))[0])


def massif_library(isl):
    """OG steep coasts: >= 2.4 m 1.5 tiles inland, > 5.5 m at 4 tiles, rocky, no river."""
    lib = []
    for k, I in enumerate(isl):
        P, src, hs, rd, inside = _sample(I, MDS)
        rock = map_coordinates(I.rockw, [src[:, _k(MDS, 1):_k(MDS, 5), 1], src[:, _k(MDS, 1):_k(MDS, 5), 0]],
                               order=0, mode='nearest').mean(1)
        sea = hs[:, MDS <= -2]
        # OG cliff coasts (9.6k profiles): h(1.5) p50 2.4 m / p75 3.3, h(4) p50 5.0 / p75 6.5, h(8) p50 7.6 /
        # p90 13.  All rocky steep coasts enter; massifs() then alternates high (top 30 % by h(4)) and medium.
        ok = (hs[:, _k(MDS, 1.5)] > 1.2) & (hs[:, _k(MDS, 4)] > 3.5) & (hs[:, MDS >= .5].min(1) > .3) & \
            ((sea > 0).mean(1) < .25) & (rock > .35) & (rd > 10) & inside
        needle = (hs[:, (MDS >= -8) & (MDS <= -2)] > .5).any(1)          # rock needles / stacks off the wall
        feat = np.column_stack([hs[:, _k(MDS, 4)], hs[:, _k(MDS, 8)], rock, needle])
        lib += [(k,)+r for r in _runs(ok, src, hs, feat, 36)]
    return lib


def bay_library(isl):
    """OG beaches: sand >= 9 tiles wide, flat (0-2.5 m) to 12 tiles, shallow shelf, no river mouth."""
    lib = []
    for k, I in enumerate(isl):
        P, src, hs, rd, inside = _sample(I, BDS)
        cov = sand_cover(I)
        cs = map_coordinates(cov, [src[..., 1]-.5, src[..., 0]-.5], order=1, mode='nearest')
        land = cs[:, BDS >= 0]
        width = np.argmax(land < .35, 1)*.5            # sand band width from the waterline
        flat = (hs[:, _k(BDS, 1):_k(BDS, 12)] > .02).all(1) & (hs[:, _k(BDS, 1):_k(BDS, 12)] < 2.5).all(1)
        shelf = (hs[:, _k(BDS, -4)] > -1.6) & (hs[:, _k(BDS, -10)] > -3.2) & (hs[:, BDS <= -1] < 0).all(1)
        ok = flat & shelf & (width >= 9) & (hs[:, _k(BDS, 20)] < 6) & (rd > 12) & inside
        feat = np.column_stack([width, hs[:, _k(BDS, -10)], hs[:, _k(BDS, 20)]])
        lib += [(k,)+r for r in _runs(ok, src, hs, feat, 30)]
    return lib


# ------------------------------------------------------------------ transplant
# G3 (tester 23.11., L-0001 bay z149 x223): a bay section is copied 1:1 up to the land fade (ds 19-23); its flat OG
# beach (0.5 m) ran on up to the fade and then climbed to our plain in 3-4 tiles - a 1-1.5 m bank (33-65 %) across
# the plain, which with our relief behind stood as a lone ridge.  Now the copied piece JOINS our plain: on land
# (ds > 0) the copy stays inside the cone of slope G3_BAY_G around the untouched land next to it, so the beach climbs
# to our plain as a 12 % ramp wherever it ends (land fade, arc ends, nearest-shoreline switches).  The waterline,
# the shelf and the sea side are copied exactly as before (cells the copy keeps below .2 m are not raised).
G3_BAY_ON = __import__('os').environ.get('G3_BAY_OFF', '') != '1'
G3_BAY_G = .12
G3_BAY_R = 30.              # tiles: reach of the cone (beyond it the copy is free, as before)
G3_BAY_GA = .2              # lift limit next to the kept waterline (dune gate: sand slopes .25-1.2 count)
# perf task 3f: `locate()` was also rewritten to walk its S x S query grid in row blocks. It was proved 797/797
# identical and then reverted: measured transplant 14.88 s in blocks against 14.17 s single-shot on S:196,
# because every block pays the kd-tree thread-pool ramp-up again and the final concatenate copies all the
# output arrays. See docs/perf-baseline.md, "Rejected on measurement - blocked locate()".


def _g3_join(h, cells, dev, ds, g=G3_BAY_G):
    """dev = copy - our height at the copied half-tile cells -> dev with the copied land kept within the slope-g
    cone around the untouched land (h > .2, not changed by the copy)."""
    from scipy.ndimage import grey_dilation, grey_erosion
    touched = np.zeros(h.size, bool)
    touched[cells[np.abs(dev) > 1e-4]] = True
    touched = touched.reshape(h.shape)
    free = ~touched & (h > .2)
    if not free.any() or not touched.any():
        return dev
    zi, xi = np.nonzero(touched)
    m = int(2*G3_BAY_R)+2
    z0, z1, x0, x1 = max(zi.min()-m, 0), min(zi.max()+m+1, h.shape[0]), max(xi.min()-m, 0), min(xi.max()+m+1, h.shape[1])
    hb, fb = h[z0:z1, x0:x1].astype(float), free[z0:z1, x0:x1]
    U = np.where(fb, hb, 1e3)
    L = np.where(fb, hb, -1e3)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    diag = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], bool)
    for _ in range(int(2*G3_BAY_R)):            # half-tile steps: .5 tiles straight, .707 diagonal
        U = np.minimum(U, np.minimum(grey_erosion(U, footprint=cross)+.5*g, grey_erosion(U, footprint=diag)+.7071*g))
        L = np.maximum(L, np.maximum(grey_dilation(L, footprint=cross)-.5*g, grey_dilation(L, footprint=diag)-.7071*g))
    zc, xc = np.divmod(cells, h.shape[1])
    zc, xc = zc-z0, xc-x0
    hc = hb[zc, xc]
    new = hc+dev
    keep = (new < .2) | (ds <= 0)                       # never lift the copied waterline / shelf / sea side ...
    A = np.full(hb.shape, 1e3)
    A[zc[keep], xc[keep]] = np.maximum(new[keep], 0.)   # the sea side counts as the waterline (0 m)
    for _ in range(int(2*G3_BAY_R)):                    # ... and lift the beach next to it at most G3_BAY_GA per tile
        A = np.minimum(A, np.minimum(grey_erosion(A, footprint=cross)+.5*G3_BAY_GA,
                                     grey_erosion(A, footprint=diag)+.7071*G3_BAY_GA))
    # lift only back towards OUR terrain under the copy (g3e XL-0008 z83 x288: a massif foot next to the bay seeded
    # the cone and lifted the OG beach 1 m above our plain -> a shelf)
    r = np.clip(new, np.where(keep, -1e3, np.minimum(L[zc, xc], np.maximum(new, hc))), U[zc, xc])
    r = np.where(r > new, np.maximum(new, np.minimum(r, A[zc, xc])), r)   # no sand step at the kept waterline
    return np.where(ds > 0, r-hc, dev)


def transplant(out, isl, rng, P, T, Nn, want, wsrc, lib, DS, cfg):
    """Tile the wanted shore samples with library sections and copy them 1:1 (no stretch).
    cfg: d_join (corr measured), corr_from/corr_clip, land_fade=(d0, width), sea_fade=(d0, width),
         score(feat, hs, h_our_join, rng_state) -> extra score, seg=(min, max) samples."""
    h = out['h']
    M = len(P)
    ray = P[:, None, :]+DS[None, :, None]*Nn[:, None, :]
    h_our = map_coordinates(h, [2*ray[..., 1], 2*ray[..., 0]], order=1, mode='nearest')
    KJ = _k(DS, cfg['d_join'])
    B = 8
    Hsum = np.zeros((M, len(DS))); Wsum = np.zeros(M)
    prim = np.full(M, -1); primw = np.zeros(M); prim_src = np.zeros((M, len(DS), 2))
    if not want.any():
        return dict(segments=0), np.zeros_like(out["ids"], dtype=bool)
    if want.all():
        want = want.copy(); want[0] = False
    start = int(np.flatnonzero(~want)[0])
    order = np.roll(np.arange(M), -start)
    lab, n = label(want[order])
    used, picks = 0, []
    state = {'n': 0}
    for a in range(1, n+1):
        arc = order[lab == a]
        pos = 0
        while pos < len(arc):
            rest = len(arc)-pos
            best = None
            state['n'] += 1
            for _ in range(120):
                k, src, hs, feat = lib[rng.integers(len(lib))]
                L = int(min(rest, len(src)-2*B, rng.integers(*cfg['seg'])))
                if L < 16:
                    continue
                if 0 < rest-L < 16:
                    L = rest if rest+2*B <= len(src) else max(16, rest-16)
                L = min(L, len(src)-2*B)
                span = np.arange(pos-B, pos+L+B)
                ids_ = arc[np.clip(span, 0, len(arc)-1)]
                o = int(rng.integers(0, len(src)-len(span)+1))
                sh = hs[o:o+len(span)]
                score = np.abs(sh[:, KJ]-h_our[ids_, KJ]).mean()+cfg['score'](feat[o:o+len(span)], sh, h_our[ids_], state)-.004*L
                if best is None or score < best[0]:
                    best = (score, k, src[o:o+len(span)], sh, L, span, ids_, feat[o:o+len(span)])
            if best is None:
                pos += 16
                continue
            _, k, ssrc, shs, L, span, ids_, f = best
            picks.append(f.mean(0))
            w = np.minimum(1, np.minimum(np.arange(len(span))+1, len(span)-np.arange(len(span)))/(2*B))
            w[(span < 0) | (span >= len(arc))] = 0
            np.add.at(Hsum, ids_, w[:, None]*shs)
            np.add.at(Wsum, ids_, w)
            better = w > primw[ids_]
            prim[ids_[better]] = k
            primw[ids_[better]] = w[better]
            prim_src[ids_[better]] = ssrc[better]
            pos += L
            used += 1
    has = Wsum > 0
    Hog = np.where(has[:, None], Hsum/np.maximum(Wsum, 1e-9)[:, None], h_our)
    lo, hi = cfg['corr_clip']
    corr = gaussian_filter1d(np.clip(h_our[:, KJ]-Hog[:, KJ], lo, hi), 6, mode='wrap')
    Hnew = Hog+corr[:, None]*smooth((DS[None, :]-cfg['corr_from'])/(cfg['d_join']-cfg['corr_from']))
    tree = cKDTree(P)
    dT = np.gradient(T, axis=0)/STEP
    kappa = gaussian_filter1d((dT*Nn).sum(1), 4, mode='wrap')
    join = np.convolve(np.r_[prim[-8:], prim, prim[:8]] != np.roll(np.r_[prim[-8:], prim, prim[:8]], 1),
                       np.ones(17), 'same')[8:-8] > 0
    l0, lw = cfg['land_fade']
    s0, sw = cfg['sea_fade']
    smax = cfg.get('stretch_max', 1.7)

    def locate(S, off, per_tile, warp=None):
        q = (np.arange(S)+off)/per_tile
        zz, xx = np.meshgrid(q, q, indexing='ij')
        # R2 speed: workers=-1 splits the (up to 4096^2) independent queries over all cores, results identical
        d0, i0 = tree.query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=max(-DS[0], DS[-1])+1,
                            workers=-1)
        sel = np.isfinite(d0)
        cells = np.flatnonzero(sel)
        pos = np.column_stack([xx.ravel()[cells], zz.ravel()[cells]])

        def frame(pos, i):
            v = pos-P[i]
            ds = (v*Nn[i]).sum(1)
            t = (v*T[i]).sum(1)/STEP
            stretch = 1-kappa[i]*np.maximum(ds, 0)
            fade = smooth((smax-stretch)/.4)*smooth((stretch-.45)/.2)
            fade = np.maximum(fade, 1-smooth((ds-7)/2))         # never fade out the waterline zone itself
            keep = (ds > DS[0]) & (ds < DS[-1]) & has[i] & (fade > .02)
            return (i+t) % M, ds, fade, keep
        i = i0[sel]
        fi, ds, fade, keep = frame(pos, i)
        if warp is None:
            return cells[keep], fi[keep], ds[keep], i[keep], fade[keep]
        # R1: the copy MASK (not the copied content) is looked up at domain-warped positions, so every border of
        # the copied piece - sea end, arc ends, nearest-shoreline switches - wanders instead of running straight
        wp = pos+np.column_stack([map_coordinates(warp[0], [pos[:, 1]/2, pos[:, 0]/2], order=1, mode='wrap'),
                                  map_coordinates(warp[1], [pos[:, 1]/2, pos[:, 0]/2], order=1, mode='wrap')])
        dw, iw = tree.query(wp, workers=-1)
        _, dsw, fadew, keepw = frame(wp, iw)
        keep &= keepw | (ds > 0)
        return cells[keep], fi[keep], ds[keep], i[keep], fade[keep], iw[keep], dsw[keep], np.where(keepw, fadew, 0)[keep]

    def tab(A, fi, ds):
        k = (ds-DS[0])/.5
        i0 = np.floor(fi).astype(int) % M; i1 = (i0+1) % M; a = fi-np.floor(fi)
        k0 = np.clip(np.floor(k).astype(int), 0, A.shape[1]-2); b = np.clip(k-k0, 0, 1)
        return ((1-a)*(1-b))[..., None]*A[i0, k0]+(a*(1-b))[..., None]*A[i1, k0] + \
            ((1-a)*b)[..., None]*A[i0, k0+1]+(a*b)[..., None]*A[i1, k0+1] if A.ndim == 3 else \
            (1-a)*(1-b)*A[i0, k0]+a*(1-b)*A[i1, k0]+(1-a)*b*A[i0, k0+1]+a*b*A[i1, k0+1]

    # envelope: the copy fades out INSIDE the wanted arcs (8 samples = 4 tiles each side) - at the arc ends
    # the segments stop, a weight > 0 there left straight steps across the shelf (seen in the 1.11 draft render)
    env = smooth((gaussian_filter1d((want & has).astype(float), 6, mode='wrap')-.5)/.45)
    wsrc = wsrc*env

    # R1 optics (generator only, out['optik_r1']): the sea-side end of the copy was a line parallel to our
    # smoothed (large-scale straight) shoreline at s0 tiles - in game a straight strip of OG cliff-foot rock /
    # shelf in the shallow water ("gerade rechteckige Streifen", feedback/gen-kanten.png).  Now the end wanders
    # with a smooth noise field (u in [0, 1], ~12-tile wavelength) and fades over >= 3 tiles, always inside the
    # sampled OG range DS[0]; materials under water additionally stop at the 2.5 m depth contour of the result.
    r1 = bool(out.get('optik_r1'))
    if r1:
        from scipy.ndimage import gaussian_filter as _gf
        un = _gf(rng.standard_normal((N//2+2, N//2+2)), 3., mode='wrap'); un /= un.std()+1e-9
        un = 1/(1+np.exp(-1.6*un))                                     # 0..1, median .5
        s_end = -DS[0]-.5
        sw_r1 = max(sw, 3.)
        s0_r1 = min(s0, s_end-sw_r1)
        amp_r1 = .45*s0
        nmid = _gf(rng.standard_normal((2*N+4, 2*N+4)), 3., mode='wrap'); nmid /= nmid.std()+1e-9   # ~3-tile blobs
        warp_r1 = []
        for _ in range(2):
            f = _gf(rng.standard_normal((N//2+2, N//2+2)), 3., mode='wrap'); f /= f.std()+1e-9
            warp_r1.append(2.5*f)                                      # tiles, ~12-tile wavelength

    def _wob(cells, S, per_tile, off):
        zc, xc = np.divmod(cells, S)
        return map_coordinates(un, [(zc+off)/per_tile/2, (xc+off)/per_tile/2], order=1, mode='wrap')

    def weight(i, ds, fade, u=None):
        wg = map_coordinates(wsrc, [np.clip(i, 0, M-1).astype(float)], order=1, mode='wrap')
        if u is None:
            return wg*(1-smooth((ds-l0)/lw))*(1-smooth((-ds-s0)/sw))*fade
        return wg*(1-smooth((ds-l0)/lw))*(1-smooth((-ds-(s0_r1-amp_r1*(1-u)))/sw_r1))*fade

    if r1:
        cells, fi, ds, i, fade, iw, dsw, fadew = locate(2*N+1, 0, 2, warp_r1)
        w = weight(iw, dsw, fadew, _wob(cells, 2*N+1, 2, 0))
    else:
        cells, fi, ds, i, fade = locate(2*N+1, 0, 2)
        w = weight(i, ds, fade)
    hf = h.ravel().copy()
    if cfg.get('g3_join', False):
        hf[cells] = hf[cells]+_g3_join(h, cells, (tab(Hnew, fi, ds)-hf[cells])*w, ds)
    else:
        hf[cells] = hf[cells]*(1-w)+tab(Hnew, fi, ds)*w
    out['h'] = hf.reshape(h.shape)
    src = tab(prim_src, fi, ds)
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
    mask4 = np.zeros((4*N, 4*N), bool)
    for key, S2, per in (('ids', 4*N, 4), ('alpha', 8*N, 8), ('grit', 2*N, 2), ('trees', N, 1), ('area', N, 1)):
        if r1:
            cells2, fi2, ds2, i2, fade2, iw2, dsw2, fadew2 = locate(S2, .5, per, warp_r1)
        else:
            cells2, fi2, ds2, i2, fade2 = locate(S2, .5, per)
        q = (np.arange(S2)+.5)/per
        jn = join[i2]
        if jn.any():
            zc, xc = np.divmod(cells2[jn], S2)
            wob = np.sin(q[zc]*.9+q[xc]*.4)*2.5+np.sin(q[zc]*.31-q[xc]*.77)*2.5
            i2 = i2.copy(); fi2 = fi2.copy()
            i2[jn] = (i2[jn]+np.rint(wob).astype(int)) % M
            fi2[jn] = (fi2[jn]+np.rint(wob)) % M
        jitter = rng.uniform(-.12, .12, len(cells2))
        if r1:
            # sediment-like border: ~3-tile blobs of noise on the threshold and on the depth contour, so the end of
            # the copied cliff-foot rock / shelf sand is ragged at 1-3 tiles instead of one long smooth line
            zc2, xc2 = np.divmod(cells2, S2)
            nm = map_coordinates(nmid, [2*(zc2+.5)/per, 2*(xc2+.5)/per], order=1, mode='wrap')
            wsea = np.where(dsw2 < 0, .3*nm, 0.)
            hard2 = (weight(iw2, dsw2, fadew2, _wob(cells2, S2, per, .5))+wsea+jitter > .5) & (prim[i2] >= 0)
            hfin = map_coordinates(out['h'], [2*(zc2+.5)/per, 2*(xc2+.5)/per], order=1, mode='nearest')
            hard2 &= (ds2 > -1.5) | (hfin+.8*nm > -2.5)
        else:
            hard2 = (weight(i2, ds2, fade2)+jitter > .5) & (prim[i2] >= 0)
        src2 = tab(prim_src, fi2, ds2)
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
    picks = np.array(picks) if picks else np.zeros((0, 3))
    return dict(library=len(lib), segments=used, shore_samples=int(want.sum()), coast_tiles=float(mask4.sum()/16),
                mean_abs_corr=float(np.abs(corr[want & has]).mean()) if (want & has).any() else 0.,
                feat_p10_50_90=np.percentile(picks, [10, 50, 90], 0).round(2).tolist() if len(picks) else []), mask4


def massifs(out, isl, rng, wb_fn):
    """Cliff coast outside the bays: whole OG massif sections, wall height alternating along the coast."""
    h = out['h']
    wb = wb_fn(h)
    lib = massif_library(isl)
    P, T, Nn = shoreline(h)
    wbs = map_coordinates(wb, [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    want = wbs > .3
    tall = np.array([f[:, :2].mean() for _, _, _, f in lib])      # v1.11 fix: wall height = mean of h(4), h(8)
    hi_cut = np.percentile(tall, 85)          # "high massif" = top 15 % of the OG cliff sections by h(4)
    lo_cut = np.percentile(tall, 20)          # v1.11 fix: strict high/low alternation (was 1.4 m std vs OG 1.8-2.2)

    def score(feat, sh, hj, state):
        # alternate high massifs and lower walls along the coast ("wechselnde Hoehe")
        tgt_high = (state['n'] % 2) == 0
        h4 = feat[:, :2].mean()
        style = 2.5*max(hi_cut-h4, 0) if tgt_high else 2.5*max(h4-lo_cut, 0)
        style -= .8*feat[:, 3].mean()                                   # prefer sections with needles
        under = np.maximum(hj[:, _k(MDS, 12)]-sh[:, _k(MDS, 12)]-4, 0).mean()     # trough behind the wall
        return style+.5*under
    cfg = dict(d_join=16, corr_from=7, corr_clip=(-6, 6), land_fade=(13, 4), sea_fade=(6, 2), seg=(24, 48),
               score=score, stretch_max=1.7)
    stats, mask4 = transplant(out, isl, rng, P, T, Nn, want, wbs, lib, MDS, cfg)
    out['og_coast4'] = out.get('og_coast4', np.zeros_like(mask4)) | mask4
    out['cliff_w'] = wb
    return stats


def bays(out, isl, rng, bay_fn):
    """Harbour bays: whole OG beach sections (shelf, sand, grass rim) where the plain behind is reachable."""
    h = out['h']
    lib = bay_library(isl)
    P, T, Nn = shoreline(h)
    bay = bay_fn(h)
    bs = map_coordinates(bay, [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    probe = lambda d: map_coordinates(h, [2*(P[:, 1]+d*Nn[:, 1]), 2*(P[:, 0]+d*Nn[:, 0])], order=1, mode='nearest')
    rd = map_coordinates(out['river_dist'], [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    zsd = map_coordinates(out['tg']['zsd'], [P[:, 1]+20*Nn[:, 1], P[:, 0]+20*Nn[:, 0]], order=1, mode='nearest')
    # reachable bay shore: low flat plain behind (<= 4 m at 20 tiles), no massif, no river mouth
    plain = (probe(20) < 4.5) & (probe(10) < 3.5) & (zsd < -1)
    wsrc = bs*smooth((rd-8)/4)*plain
    wsrc = gaussian_filter1d(wsrc, 4, mode='wrap')
    want = wsrc > .35

    def score(feat, sh, hj, state):
        width = feat[:, 0].mean()
        return .25*max(17-width, 0)+.3*np.abs(sh[:, _k(BDS, -10)]+1.5).mean()
    cfg = dict(d_join=22, corr_from=12, corr_clip=(-2, 3), land_fade=(19, 4), sea_fade=(9, 8), seg=(30, 80),
               score=score, stretch_max=2.4, g3_join=G3_BAY_ON)
    stats, mask4 = transplant(out, isl, rng, P, T, Nn, want, np.clip(wsrc*1.6, 0, 1), lib, BDS, cfg)
    out['og_coast4'] = out.get('og_coast4', np.zeros_like(mask4)) | mask4
    out['og_bay4'] = mask4
    return stats


# ---- v1.11 fix: rock needles / small headlands in front of the cliff wall (OG "Felsnadeln", "Vorgebirge")
# The massif library hardly contains them (2 of 45 sections): its continuous-run filter drops jagged coast.
# Here every OG cliff stretch (cliffcheck profiles) with land 2-8 tiles seaward is one needle piece; the
# piece (heights, material, grit, displacement) is copied 1:1 (rotated, not stretched) in front of our wall.
# Heights only ever rise (max), so our wall and the straight large-scale outline stay as they are.
NDS = np.arange(-8, 6.01, .5)


def needle_library(isl):
    import cliffcheck as cc
    lib, ok_tiles = [], 0.
    for k, I in enumerate(isl):
        _, _, ok = cc.profiles(I.h, I.rdist)
        P, T, Nn = shoreline(I.h)
        src = P[:, None, :]+NDS[None, :, None]*Nn[:, None, :]
        hs = map_coordinates(I.h, [2*src[..., 1], 2*src[..., 0]], order=1, mode='nearest')
        inside = np.all((src > 12) & (src < I.n-12), axis=(1, 2))
        hit = ok & inside & (hs[:, (NDS >= -8) & (NDS <= -2)] > 0).any(1)
        ok_tiles += ok.sum()*STEP
        lab, n = label(hit)
        for r in range(1, n+1):
            idx = np.flatnonzero(lab == r)
            if len(idx) < 2:
                continue
            c = idx[len(idx)//2]
            lib.append((k, P[c], T[c], Nn[c], len(idx)*STEP, float(hs[idx][:, NDS <= -2].max())))
    return lib, ok_tiles


def needles(out, isl, rng, wb_fn):
    h = out['h']
    lib, ok_tiles = needle_library(isl)
    if not lib:
        return dict(library=0, stamps=0)
    rate = len(lib)/ok_tiles                        # OG needle pieces per tile of cliff coast
    P, T, Nn = shoreline(h)
    M = len(P)
    wbs = map_coordinates(wb_fn(h), [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    hw = lambda d: map_coordinates(h, [2*(P[:, 1]+d*Nn[:, 1]), 2*(P[:, 0]+d*Nn[:, 0])], order=1, mode='nearest')
    cand = (wbs > .6) & (hw(4) > 3) & (hw(-10) < -1.5)
    cand = gaussian_filter1d(cand.astype(float), 6, mode='wrap') > .95     # 3 tiles margin to bays/river mouths
    # positions: walk along the candidate coast, gaps drawn from the OG rate (at least one piece width apart)
    picks, j = [], 0
    while j < M:
        gap = rng.exponential(1/rate)/STEP
        j += int(max(gap, 24))
        if j < M and cand[j]:
            picks.append(j)
    hf = h.copy()
    S1 = h.shape[0]
    stamped = []
    r1 = bool(out.get('optik_r1'))
    if r1:
        # R1 optics: the piece window was a rectangle (sea end a straight line 9.5 tiles out, 1.5-tile fade) - in
        # the water a straight-edged shelf block ("rechteckige Streifen", seed 9).  Now its borders wander with a
        # ~3-tile noise, fade over 3-3.5 tiles, and the OG sea floor below -2.5 m is not stamped at all.
        from scipy.ndimage import gaussian_filter as _gf
        nzf = _gf(rng.standard_normal((2*N+4, 2*N+4)), 4., mode='wrap'); nzf /= nzf.std()+1e-9
    for j in picks:
        k, Pog, Tog, Nog, L, hmax = lib[rng.integers(len(lib))]
        I = isl[k]
        W = L/2+5
        P0, T0, N0 = P[j], T[j], Nn[j]
        R = np.hypot(W, 10)+1
        def frame(per, off, S):
            lo = np.clip(np.floor((P0-R)*per-off).astype(int), 0, S-1)
            hi = np.clip(np.ceil((P0+R)*per-off).astype(int)+1, 0, S)
            xs = (np.arange(lo[0], hi[0])+off)/per
            zs = (np.arange(lo[1], hi[1])+off)/per
            zz, xx = np.meshgrid(zs, xs, indexing='ij')
            d = np.stack([xx-P0[0], zz-P0[1]], -1)
            u, v = d@T0, d@N0
            og = Pog[None, None, :]+u[..., None]*Tog[None, None, :]+v[..., None]*Nog[None, None, :]
            if r1:
                nz = map_coordinates(nzf, [2*zz, 2*xx], order=1, mode='wrap')
                w = smooth((W-np.abs(u)+1.5*nz)/3)*smooth((v+8.+1.5*nz)/3.5)*(1-smooth((v-1)/2))
            else:
                w = smooth((W-np.abs(u))/3)*smooth((v+9.5)/1.5)*(1-smooth((v-1)/2))
            return (slice(lo[1], hi[1]), slice(lo[0], hi[0])), og, w
        sl, og, w = frame(2, 0, S1)
        hog = map_coordinates(I.h, [2*og[..., 1], 2*og[..., 0]], order=1, mode='nearest')
        cur = hf[sl]
        add = w*np.maximum(hog-cur, 0)
        if r1:
            add *= smooth((hog+2.5)/1.5)
        hf[sl] = cur+add
        stamped.append((j, k, Pog, Tog, Nog, W))
        # displacement on the half-tile grid where the piece rises
        hard = (add > .15) & (hog > -.4) & (w > .5)
        for key in ('gdisp', 'rdisp'):
            arr = out[key]
            src = getattr(I, key)
            r = np.clip(np.rint(2*og[..., 1]).astype(int), 0, 2*I.n)
            c = np.clip(np.rint(2*og[..., 0]).astype(int), 0, 2*I.n)
            sub = arr[sl]
            sub[hard] = src[r, c][hard]
            arr[sl] = sub
        # material / grit at their own resolutions
        A, D = I.mats()
        for key, per, grid in (('ids', 4, np.asarray(D)), ('alpha', 8, np.asarray(A)), ('grit', 2, I.grit2)):
            arr = out[key]
            sl2, og2, w2 = frame(per, .5, arr.shape[0])
            ho = map_coordinates(I.h, [2*og2[..., 1], 2*og2[..., 0]], order=1, mode='nearest')
            hc = map_coordinates(h, [2*((np.arange(sl2[0].start, sl2[0].stop)+.5)/per)[:, None]*np.ones((1, sl2[1].stop-sl2[1].start)),
                                     2*((np.arange(sl2[1].start, sl2[1].stop)+.5)/per)[None, :]*np.ones((sl2[0].stop-sl2[0].start, 1))],
                                 order=1, mode='nearest')
            m = (w2*(ho-hc) > .15) & (ho > -.4) & (w2 > .5)
            Rr = grid.shape[0]/I.n
            r = np.clip((og2[..., 1]*Rr).astype(int), 0, grid.shape[0]-1)
            c = np.clip((og2[..., 0]*Rr).astype(int), 0, grid.shape[1]-1)
            sub = arr[sl2]
            sub[m] = grid[r, c][m]
            arr[sl2] = sub
            if key == 'ids':
                out['og_coast4'][sl2] |= m
    out['h'] = hf
    raised = hf-h
    return dict(library=len(lib), og_pieces_per_100_tiles=round(rate*100, 2), stamps=len(stamped),
                candidate_tiles=float(cand.sum()*STEP), raised_tiles=float((raised > .15).sum()/4),
                new_land_tiles=float(((h <= 0) & (hf > 0)).sum()/4))
