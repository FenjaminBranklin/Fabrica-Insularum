"""Generator 2: seed-driven macro generator for an XL island (outline, massifs, relief, drainage, slot candidates).

Call after `import ogdata` (puts scipy on sys.path):
    python makro_v2.py og                 OG statistics of all 12 roman islands -> work/gen2/og-stats.json
    python makro_v2.py seed 7             one seed -> work/gen2/seed-7.png + metrics (no cache)
    python makro_v2.py sheet 1-20 [dest]  seeds 1..20 (cache work/gen2/seeds/seed-<n>.pkl, 6 worker processes)
                                          -> dest/2-makro-seeds.png, 2-makro-og.png, 2-makro-metriken.png,
                                             2-makro-seeds.json (gates + metrics + attempt log per seed)
In code: generate(seed) -> plan dict; layout_from_seed(seed) -> island_v16.layout()-shaped dict (not wired).

Nothing here builds or packages an island.  The result of generate() is a coarse macro plan:
    land, zone (area-1 equivalent: massifs + coastal cliff rim, open at the harbour bays), massif (high
    massifs only), H (macro relief in m, tile grid 512^2), rivers (centre lines with width), flow
    accumulation, buildable mask and candidates for mines (mountain foot), river slots and harbours.
Visible detail (cliffs, beaches, rocks, materials) must still come from OG sections (coast_og, coast_v111,
island_v16.quilt) and slots must still be whole OG sites (slots_v112); the candidates only tell those
stages where to look.

All metrics are computed with the SAME functions on the 12 OG islands and on generated islands; the gate
limits are the OG minimum / maximum (see GATES).
"""
import json
import os
import math
import sys
import time
from pathlib import Path

import ogdata                     # first: work/python-packages on sys.path
import numpy as np
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, label, binary_fill_holes,
                           maximum_filter, map_coordinates, binary_dilation, sobel)
from scipy.spatial import ConvexHull, cKDTree

BASE = Path(__file__).resolve().parent
OUT = BASE/'work/gen2'
N = 512
SEA = -6.0
# perf task note: plan.md 4a/4b ("flow" / "priority_fill" as pure-CPU wins) are NOT wins, measured.  On a
# realistic 512^2 surface (55 % land): priority_fill 0.255 s, flow 0.056 s.  Rewriting the acc[r] += acc[i]
# loop with Python lists and the dn[zz][xx] lookups with flat zz*N+xx lists is byte-identical but 1.05x and
# 0.98x - the flat index costs a multiply that cancels the saved list subscript.  Both reverted; the plan
# search's cost is NOT in these two loops, it is in the numpy geometry of makro_v2.generate's attempts.


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def noise(rng, sigma, shape=(N, N)):
    f = gf(rng.standard_normal(shape), sigma, mode='wrap')
    return f/f.std()


def _disk_open_full(mask, r):
    return edt(~(edt(mask) > r)) <= r+.5


def _bbox(mask, grow):
    """Rows/cols range of the True tiles grown by `grow` (clamped), None if there is none."""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(0))
    n0, n1 = mask.shape
    return (max(0, rows[0]-grow), min(n0, rows[-1]+1+grow), max(0, cols[0]-grow), min(n1, cols[-1]+1+grow))


def disk_open(mask, r):
    """R2b: computed on the bounding box of the mask grown by ceil(r)+2.  The eroded set E lies inside the mask,
    the opening within r+.5 of E; on the crop both distance transforms see every tile that decides a crop tile
    (a ring of False around the mask, all of E) -> bit-identical to _disk_open_full; empty outside."""
    b = _bbox(mask, int(math.ceil(r))+2)
    if b is None or (b[0] == 0 and b[2] == 0 and b[1] == mask.shape[0] and b[3] == mask.shape[1]):
        return _disk_open_full(mask, r)
    z0, z1, x0, x1 = b
    E = edt(mask[z0:z1, x0:x1]) > r
    if not E.any():                  # E empty everywhere: the full transform has no zero to measure from -
        return _disk_open_full(mask, r)       # keep its exact (degenerate) result
    out = np.zeros(mask.shape, bool)
    out[z0:z1, x0:x1] = edt(~E) <= r+.5
    return out


def disk_close(mask, r):
    """R2b: ~disk_open(~mask, r) on the bounding box of the mask grown by 2*ceil(r)+3.  Farther than r from the
    mask every tile is in the eroded sea, so it stays open (closing False); inside, every eroded tile within r+.5
    of a tile that can close lies in the crop -> bit-identical."""
    b = _bbox(mask, 2*int(math.ceil(r))+3)
    if b is None or (b[0] == 0 and b[2] == 0 and b[1] == mask.shape[0] and b[3] == mask.shape[1]):
        return ~_disk_open_full(~mask, r)
    z0, z1, x0, x1 = b
    E = edt(~mask[z0:z1, x0:x1]) > r
    if not E.any():
        return ~_disk_open_full(~mask, r)
    out = np.zeros(mask.shape, bool)
    out[z0:z1, x0:x1] = ~(edt(~E) <= r+.5)
    return out



class _OgdataView:
    """R2b: the name `ogdata` inside makro_v2 (also in sources patched into it): the module itself, but sd() is
    the memoised one - same values, the source text of every function stays unchanged."""
    def __init__(self, mod):
        self.__dict__['_mod'] = mod

    def __getattr__(self, k):
        return getattr(self.__dict__['_mod'], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__['_mod'], k, v)

    @staticmethod
    def sd(mask):
        return _sd_memo(mask)


_OGDATA = ogdata
ogdata = _OgdataView(_OGDATA)
_SD = {}
# perf task note: the 12-entry cap above is NOT the limit, measured.  generate(4242) makes 465 sd() calls with
# 277 misses (6.3 s inside them), so widening the memo to 64 entries looked worthwhile - but the same seed then
# took 48.12 s against 48.02 s with the cap.  The misses are distinct masks per attempt, not evictions.
# SD_MEMO_MAX was reverted; do not retry it without a hit-rate measurement first.


def _sd_memo(mask):
    """R2b: ogdata.sd with a small content-keyed cache (the same zone / land is measured many times per attempt:
    16 x 2 x sd(zone) in the river threshold search, 4 x sd(land) in the coast metrics).  The cached array is
    read-only, so no caller can change it; the values are those of ogdata.sd."""
    import hashlib
    if not isinstance(mask, np.ndarray) or mask.dtype != bool:
        return _OGDATA.sd(mask)
    m = np.ascontiguousarray(mask)
    key = (m.shape, hashlib.blake2b(m.tobytes(), digest_size=16).digest())
    v = _SD.get(key)
    if v is None:
        v = _OGDATA.sd(m)
        v.flags.writeable = False
        if len(_SD) >= 12:
            _SD.pop(next(iter(_SD)))
        _SD[key] = v
    return v


def main_component(mask):
    lab, n = label(mask)
    if n == 0:
        return mask
    return lab == np.argmax(np.bincount(lab.ravel())[1:])+1


MACRO_SIGMA = 8.     # tiles: coast features below ~20 tiles (cliff blocks, needles, notches) come from the OG coast
                     # sections of the pipeline (coast_og, coast_v111), not from the macro plan


def macro_land(land):
    """Coarse outline used by every coast metric: holes filled, islets dropped, MACRO_SIGMA blur of the signed
    distance (cliff blocks, needles and notches of the OG coast detail are not part of the macro outline)."""
    land = binary_fill_holes(main_component(land))
    land = gf(ogdata.sd(land), MACRO_SIGMA) > 0
    return binary_fill_holes(main_component(land))


def curvature(land, s):
    """Signed curvature (1/tiles, convex > 0) of the smoothed outline at scale s, on the coast tiles."""
    phi = gf(ogdata.sd(land).astype(np.float64), s)
    gz, gx = np.gradient(phi)
    nrm = np.hypot(gx, gz)+1e-9
    nz, nx = gz/nrm, gx/nrm
    k = -(np.gradient(nx, axis=1)+np.gradient(nz, axis=0))
    coast = land & binary_dilation(~land)
    return k[coast], coast


def hull_mask(pts, shape):
    from PIL import Image, ImageDraw
    hull = ConvexHull(pts)
    poly = [tuple(p) for p in pts[hull.vertices][:, ::-1]]        # (x, z)
    im = Image.new('L', shape[::-1], 0)
    ImageDraw.Draw(im).polygon(poly, fill=1)
    return np.array(im, bool)


# ================================================================== metrics (OG and generated alike)
def coast_metrics(land, flat_shore=None):
    land = macro_land(land)
    A = int(land.sum())
    k4, coast = curvature(land, 4.)
    k15, _ = curvature(land, 1.5)
    k10, _ = curvature(land, 10.)
    zz, xx = np.nonzero(coast)
    pts = np.c_[zz, xx].astype(float)
    hull = hull_mask(pts, land.shape) | land
    defi = hull & ~land
    depth = edt(hull)
    lab, n = label(defi)
    bays = 0
    if n:
        dmax = np.zeros(n+1)
        np.maximum.at(dmax, lab.ravel(), depth.ravel())
        sz = np.bincount(lab.ravel(), minlength=n+1)
        bays = int(((dmax[1:] >= 12) & (sz[1:] >= 300)).sum())
    # moment ellipse with the same area -> IoU (high = geometric oval)
    lz, lx = np.nonzero(land)
    cz, cx = lz.mean(), lx.mean()
    C = np.cov(np.c_[lz-cz, lx-cx].T)
    ev, V = np.linalg.eigh(C)
    zg, xg = np.mgrid[:land.shape[0], :land.shape[1]]
    q = np.c_[(zg-cz).ravel(), (xg-cx).ravel()] @ V
    a2 = np.sqrt(ev)*np.sqrt(A/(math.pi*np.sqrt(ev[0]*ev[1])))
    ell = (((q/a2)**2).sum(1) <= 1).reshape(land.shape)
    iou = (ell & land).sum()/(ell | land).sum()
    ang = np.arctan2(zz-cz, xx-cx)
    r = np.hypot(zz-cz, xx-cx)
    b = ((ang+math.pi)/(2*math.pi)*72).astype(int) % 72
    rmax = np.zeros(72)
    np.maximum.at(rmax, b, r)
    m = dict(land=A,
             convexity=round(A/hull.sum(), 3),
             straight=round(float((np.abs(k4) < 1/60).mean()), 3),        # coast running straight (radius > 60)
             tight=round(float((np.abs(k15) > 1/6).mean()), 3),            # noses / notches, radius < 6 tiles
             concave=round(float((k10 < -1/80).mean()), 3),               # coast in large concave arcs (bays)
             bays=bays,
             ellipse_iou=round(float(iou), 3),
             radial_cv=round(float(rmax.std()/rmax.mean()), 3),
             elong=round(float(np.sqrt(ev[1]/ev[0])), 3))
    if flat_shore is not None:
        m['harbour_bays'] = harbour_bays(land, flat_shore)
    return m, land


def harbour_bays(land, flat):
    """Flat shore segments (beach, no cliff) >= 20 coast tiles long on a concave stretch."""
    coast = land & (edt(land) <= 1.5)
    seg = coast & flat
    lab, n = label(binary_dilation(seg, iterations=2) & (edt(land) <= 3.5))
    if not n:
        return 0
    k10, cmask = curvature(land, 10.)
    kf = np.zeros(land.shape)
    kf[cmask] = k10
    cnt = 0
    for i in range(1, n+1):
        s = seg & (lab == i)
        if s.sum() >= 20 and kf[s & cmask].mean() < 0:
            cnt += 1
    return cnt


def flat_shore_of(th, land):
    """Coast tiles whose land within 5 tiles stays below 2.5 m (beach) - cliffs rise above that."""
    h = np.where(land, th, 0)
    return maximum_filter(h, size=11) < 2.5


def massif_metrics(th, land, zone):
    land = binary_fill_holes(main_component(land))
    A = land.sum()
    dc = edt(land)
    hs = gf(np.where(land, th, 0), 2)
    high = land & (hs >= 14)
    lab, n = label(high)
    sz = np.bincount(lab.ravel(), minlength=n+1)
    keep = [i for i in range(1, n+1) if sz[i] >= 300]
    rim_area = comp = 0.
    depth = []
    for i in keep:
        c = lab == i
        if dc[c].min() <= 15:
            rim_area += sz[i]
        zz, xx = np.nonzero(c)
        try:
            comp += sz[i]*sz[i]/hull_mask(np.c_[zz, xx].astype(float), c.shape).sum()
        except Exception:
            comp += sz[i]
        depth.append(np.percentile(dc[c], 90))
    tot = sum(sz[i] for i in keep) or 1
    zo = zone & land
    zl, zn = label(disk_open(zo, 5))
    zsz = np.bincount(zl.ravel())[1:]
    return dict(zone_frac=round(float(zo.sum()/A), 3),
                zone_parts=int((zsz >= 600).sum()),
                massifs=len(keep),
                massif_frac=round(float(tot/A if keep else 0), 3),
                massif_rim=round(float(rim_area/tot), 3),
                massif_compact=round(float(comp/tot), 3),
                massif_depth=round(float(max(depth)/dc.max()) if depth else 0, 3),
                peak=round(float(th[land].max()), 1))


def relief_metrics(th, land, zone, slope, river=None):
    land = binary_fill_holes(main_component(land))
    A = land.sum()
    build = land & ~zone & (slope <= .24)
    # connectivity: river tiles join the banks (bridges; OG rivers are never area 1 either)
    bl, bn = label(build | (river & land) if river is not None else build)
    bsz = np.bincount(bl.ravel(), weights=build.ravel())[1:] if bn else np.array([0])
    out = edt(~zone)
    foot = land & ~zone & (out > 0) & (out <= 8)
    hs = gf(np.where(land, th, 0), 2)
    high = land & (hs >= 14)
    return dict(build_frac=round(float(build.sum()/A), 3),
                build_main=round(float(bsz.max()/max(build.sum(), 1)), 3),
                plain_radius=round(float(edt(build).max()), 1),
                plain_h50=round(float(np.median(th[build])), 2),
                plain_h90=round(float(np.percentile(th[build], 90)), 2),
                plain_slope=round(float(np.median(slope[build])), 3),
                foot_slope=round(float(np.median(slope[foot])), 3),
                mass_slope=round(float(np.median(slope[high])) if high.any() else 0, 3))


def line_length(L):
    return float(np.hypot(*np.diff(L[:, :2], axis=0).T).sum())


def river_metrics(lines, land, zone):
    """lines: list of arrays (x, z, water level, width), ordered source -> mouth."""
    land = binary_fill_holes(main_component(land))
    dc = edt(land)
    zs = ogdata.sd(zone & land)
    L = [l for l in lines if line_length(l) >= 25]
    lens = [line_length(l) for l in L]
    w = np.concatenate([l[:, 3] for l in L]) if L else np.zeros(1)
    def at(f, p):
        return f[int(np.clip(p[1], 0, f.shape[0]-1)), int(np.clip(p[0], 0, f.shape[1]-1))]
    sea = [at(dc, l[-1]) <= 4 for l in L]
    src_zone = [at(zs, l[0]) > -6 for l in L]      # spring inside the rim/massif zone or at its foot
    sinu = [line_length(l)/max(np.hypot(*(l[-1, :2]-l[0, :2])), 1) for l in L]
    return dict(rivers=len(L),
                sinuosity=round(float(np.median(sinu)), 2) if L else 0,
                river_len=round(float(sum(lens)), 1),
                river_longest=round(float(max(lens) if lens else 0), 1),
                width_p50=round(float(np.median(w)), 2),
                width_p90=round(float(np.percentile(w, 90)), 2),
                to_sea=int(sum(sea)),
                src_at_mountain=round(float(np.mean(src_zone)) if L else 0, 2),
                src_h50=round(float(np.median([l[0, 2] for l in L])) if L else 0, 2))


def slot_metrics(mines, rivslots, harbours, land, zone, lines):
    land = binary_fill_holes(main_component(land))
    dc = edt(land)
    zs = ogdata.sd(zone & land)
    def at(f, p):
        return f[int(np.clip(p[1], 0, f.shape[0]-1)), int(np.clip(p[0], 0, f.shape[1]-1))]
    md = [at(zs, m) for m in mines]
    mc = [at(dc, m) for m in mines]
    rd = []
    if lines and rivslots:
        T = cKDTree(np.vstack([l[:, :2] for l in lines]))
        rd = T.query(np.array([r[:2] for r in rivslots]))[0].tolist()
    sp = cKDTree(np.array([m[:2] for m in mines])).query(np.array([m[:2] for m in mines]), 2)[0][:, 1] \
        if len(mines) > 1 else np.zeros(1)
    return dict(mines=len(mines), river_slots=len(rivslots), harbours=len(harbours),
                mine_zone_d50=round(float(np.median(md)), 2) if md else 0,
                mine_coast_min=round(float(min(mc)), 1) if mc else 0,
                mine_spacing_min=round(float(sp.min()), 1),
                rslot_line_d50=round(float(np.median(rd)), 2) if rd else 0)


# ================================================================== OG statistics
def og_island(name, slots):
    z = np.load(ogdata.CACHE/f'{name}.npz')
    th = z['h'][:-1:2, :-1:2].astype(np.float64)
    land = th > 0
    zone = land & disk_open(land & (z['area'] == 1), 1)
    lines = [np.array(l) for l in slots['lines']]
    mines = [(m[0], m[1], m[2]) for m in slots['mines']]
    rivs = [(m[0], m[1], m[2]) for m in slots['rivers']]
    return dict(th=th, land=land, zone=zone, slope=z['slope'].astype(np.float64), lines=lines, mines=mines,
                rivslots=rivs, river=z['river'])


def all_metrics(d, harbours):
    c, mland = coast_metrics(d['land'], flat_shore_of(d['th'], d['land']))
    m = dict(c)
    m.update(massif_metrics(d['th'], d['land'], d['zone']))
    m.update(relief_metrics(d['th'], d['land'], d['zone'], d['slope'], d.get('river')))
    m.update(river_metrics(d['lines'], d['land'], d['zone']))
    m.update(slot_metrics(d['mines'], d['rivslots'], harbours, d['land'], d['zone'], d['lines']))
    return m


def og_stats(write=True):
    slots = json.load(open(OUT/'og-slots.json'))
    res = {}
    for name in ogdata.NAMES:
        d = og_island(name, slots[name])
        m = all_metrics(d, [])
        m['harbours'] = m['harbour_bays']
        res[name] = m
        print(name[13:], m, flush=True)
    if write:
        json.dump(res, open(OUT/'og-stats.json', 'w'), indent=1)
    return res




# ================================================================== generator
def _poly_mask(pts, up=4):
    """Polygon (x, z in tiles) -> boolean tile mask via 4x supersampling."""
    from PIL import Image, ImageDraw
    im = Image.new('L', (N*up, N*up), 0)
    ImageDraw.Draw(im).polygon([(float(x)*up, float(z)*up) for x, z in pts], fill=1)
    return np.array(im, np.float32).reshape(N, up, N, up).mean((1, 3)) > .5


LOBES = (5, 10, .22, .4, 9, 13)  # lobe count range, size range (x R), vertex count range


def _lobe(rng, c, size, elong, phi):
    k = int(rng.integers(LOBES[4], LOBES[5]))
    t = np.sort((np.arange(k)+rng.uniform(-.25, .25, k))/k*2*math.pi)
    r = size*rng.uniform(.8, 1.15, k)
    x, z = np.cos(t)*r*elong, np.sin(t)*r
    return np.c_[c[0]+x*math.cos(phi)-z*math.sin(phi), c[1]+x*math.sin(phi)+z*math.cos(phi)]


def _shape(rng, R):
    """Union of a core and 3-6 lobes (each a random convex polygon with straight edges)."""
    from PIL import Image, ImageDraw
    im = Image.new('L', (N*2, N*2), 0)
    dr = ImageDraw.Draw(im)
    c = np.array([N/2, N/2])
    polys = [_lobe(rng, c, R*rng.uniform(.62, .78), rng.uniform(1., 1.35), rng.uniform(0, math.pi))]
    nl = int(rng.integers(LOBES[0], LOBES[1]))
    a0 = rng.uniform(0, 2*math.pi)
    for j in range(nl):
        a = a0+2*math.pi*j/nl+rng.uniform(-.35, .35)*2*math.pi/nl
        d = R*rng.uniform(.45, .85)
        size = R*rng.uniform(LOBES[2], LOBES[3])
        polys.append(_lobe(rng, c+d*np.array([math.cos(a), math.sin(a)]), size, rng.uniform(1., 1.7), a))
    for P in polys:
        dr.polygon([(float(x)*2, float(z)*2) for x, z in P], fill=1)
    return np.array(im, np.float32).reshape(N, 2, N, 2).mean((1, 3)) > .5


WARP = ((12, 40), (13, 26), (5, 12))     # domain warp of the outline: (amplitude, wavelength sigma) in tiles


def outline(rng, area):
    """Lobed outline: union of straight-edged lobes -> two-octave warp (calm arcs of 30-80 tiles like the OG
    coasts) -> 4-tile blur and disk opening/closing (no noses or notches below ~8 tiles) -> 3-4 harbour bays
    chosen among the concave arcs (wide crescents carved where too few exist)."""
    R = 170.
    sub = np.random.default_rng(rng.integers(1 << 30))
    state = sub.bit_generator.state
    zz, xx = np.mgrid[:N, :N].astype(np.float32)
    wx = sum(a*noise(rng, sg) for a, sg in WARP)
    wz = sum(a*noise(rng, sg) for a, sg in WARP)
    for it in range(6):
        sub.bit_generator.state = state
        land = _shape(sub, R)
        sd = ogdata.sd(land).astype(np.float32)
        sd = map_coordinates(sd, [np.clip(zz+wz, 0, N-1), np.clip(xx+wx, 0, N-1)], order=1)
        land = gf(sd, 4.) > 0
        land = disk_open(disk_close(land, 6), 6)
        land = binary_fill_holes(main_component(land))
        lz, lx = np.nonzero(land)
        margin = min(lz.min(), lx.min(), N-1-lz.max(), N-1-lx.max())
        f = math.sqrt(area/land.sum())
        if margin < 26:
            f = min(f, .96)
        if abs(f-1) < .02 and margin >= 26:
            break
        R *= f
    bays = harbour_bays_of(land, rng)
    return land, bays


def harbour_bays_of(land, rng, want=None):
    """3-4 harbour bays: the concave arcs of the outline (convex-hull deficiencies) that are wide and open
    enough; if fewer exist, wide shallow crescents are cut into straight stretches."""
    want = want or int(rng.choice([3, 4, 4]))
    zz, xx = np.mgrid[:N, :N]
    coast = land & binary_dilation(~land)
    cz, cx = np.nonzero(coast)
    hull = hull_mask(np.c_[cz, cx].astype(float), land.shape) | land
    depth = edt(hull)
    lab, n = label(hull & ~land)
    cands = []
    for i in range(1, n+1):
        c = lab == i
        dmax = depth[c].max()
        if dmax < 8 or c.sum() < 250:
            continue
        # mouth = the part of the deficiency on the hull edge
        mz, mx = np.nonzero(c & (depth <= 1.5))
        if len(mz) < 2:
            continue
        width = np.hypot(mz.max()-mz.min(), mx.max()-mx.min())
        if not 35 <= width <= 160 or dmax > .55*width:
            continue                                   # too narrow / too deep: inlet, not a harbour bay
        bz, bx = np.nonzero(c & binary_dilation(land))
        mid = np.array([mx.mean(), mz.mean()])
        j = np.argmax(depth[bz, bx])
        p = np.array([bx[j]+.5, bz[j]+.5])
        v = mid-p
        cands.append(dict(c=p, n=v/(np.linalg.norm(v)+1e-9), r=width/2, depth=float(dmax), carved=False,
                          score=width+rng.uniform(0, 40)))
    cands.sort(key=lambda b: -b['score'])
    bays = []
    for b in cands:
        if len(bays) < want and all(np.hypot(*(b['c']-o['c'])) > 110 for o in bays):
            bays.append(b)
    tries = 0
    while len(bays) < want and tries < 200:
        tries += 1
        i = int(rng.integers(len(cz)))
        p = np.array([cx[i]+.5, cz[i]+.5])
        if any(np.hypot(*(p-o['c'])) < 130 for o in bays):
            continue
        phi = gf(ogdata.sd(land).astype(np.float64), 8.)
        gz, gx = np.gradient(phi)
        nv = -np.array([gx[cz[i], cx[i]], gz[cz[i], cx[i]]])
        nv /= np.linalg.norm(nv)+1e-9
        rb, dep = rng.uniform(60, 80), rng.uniform(12, 17)
        cc = p+nv*(rb-dep)
        cut = np.hypot(xx+.5-cc[0], zz+.5-cc[1]) <= rb
        if (cut & land).sum() < 600:
            continue
        land &= ~cut
        land[:] = gf(ogdata.sd(land).astype(np.float32), 3.) > 0
        land[:] = binary_fill_holes(main_component(land))
        coast = land & binary_dilation(~land)
        cz, cx = np.nonzero(coast)
        j = np.argmin(np.hypot(cx+.5-cc[0], cz+.5-cc[1]))
        q = np.array([cx[j]+.5, cz[j]+.5])
        bays.append(dict(c=q, n=(cc-q)/(np.linalg.norm(cc-q)+1e-9), r=rb, depth=dep, carved=True, score=0))
    for b in bays:
        b['n'] = b['n']/np.linalg.norm(b['n'])
    return bays


def _coast_pts(land):
    cz, cx = np.nonzero(land & binary_dilation(~land))
    phi = gf(ogdata.sd(land).astype(np.float64), 8.)
    gz, gx = np.gradient(phi)
    nv = -np.c_[gx[cz, cx], gz[cz, cx]]
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)+1e-9
    return np.c_[cx+.5, cz+.5], nv


def _blob(rng, land, p, nv, along, inward, warp=8., W=None):
    """Compact blob anchored on the coast at p (outward normal nv): warped ellipse reaching inland.
    W: optional precomputed unit warp fields (wx, wz) - the rim fill reuses them (speed)."""
    return _blob_box(rng, land, p, nv, along, inward, warp, W)[0]


def _open_local(mask, op, box, r=3):
    """R2b speed: op = disk_open(mask, r) recomputed only around box (z0, z1, x0, x1), the only place where mask
    changed since op was exact.  disk_open is local: E = edt(mask) > r needs mask within r+1 of a tile, the
    opening needs E within r+1, so the opening changes only within 2r+2 of box (U) and is exact on U when it is
    computed on a crop with another 2r+2 margin.  Distances are sqrt(integer) both ways -> bit-identical."""
    n0, n1 = mask.shape
    g = 2*r+3
    z0, z1, x0, x1 = box
    uz0, uz1, ux0, ux1 = max(0, z0-g), min(n0, z1+g), max(0, x0-g), min(n1, x1+g)
    cz0, cz1, cx0, cx1 = max(0, uz0-g), min(n0, uz1+g), max(0, ux0-g), min(n1, ux1+g)
    m = mask[cz0:cz1, cx0:cx1]
    if m.all():
        E = np.ones(m.shape, bool)               # no sea / plain tile in reach: everything stays
    else:
        E = edt(m) > r
    if not E.any():                              # never for a rim zone; exact fallback anyway
        op[:] = _disk_open_full(mask, r)
        return op
    o = edt(~E) <= r+.5
    op[uz0:uz1, ux0:ux1] = o[uz0-cz0:uz1-cz0, ux0-cx0:ux1-cx0]
    return op


def _open_init(mask, r):
    """(disk_open(mask, r), degenerate): degenerate = no tile survives the erosion; then the full transform's
    result has no zero to measure from and cannot be updated locally (R2b: recomputed in full instead)."""
    E = edt(mask) > r
    if not E.any():
        return _disk_open_full(mask, r), True
    return edt(~E) <= r+.5, False


def _blob_box(rng, land, p, nv, along, inward, warp=8., W=None):
    """_blob plus the box (z0, z1, x0, x1) outside which the blob is empty (R2b)."""
    t = np.array([-nv[1], nv[0]])
    c = p-nv*inward*.55
    if W is None:
        wx, wz = warp*noise(rng, 18), warp*noise(rng, 18)
        mx, mz = float(np.abs(wx).max()), float(np.abs(wz).max())
    else:
        # R2b speed: the shared unit fields are scaled on the box only; max|warp*w| = warp*max|w| exactly
        # (positive scale, same element), cached per field
        wx, wz = W[0], W[1]
        mx, mz = warp*_absmax(W[0]), warp*_absmax(W[1])
    # R2 speed: evaluate only the bounding box of the warped ellipse.  Every tile outside it has u*u+v*v > 1,
    # and inside the box the per-tile arithmetic is the same as on the full grid -> bit-identical mask.
    ex = math.hypot(along*t[0], inward*nv[0])+mx+2.
    ez = math.hypot(along*t[1], inward*nv[1])+mz+2.
    x0, x1 = max(0, int(math.floor(c[0]-ex-.5))), min(N, int(math.ceil(c[0]+ex+.5))+1)
    z0, z1 = max(0, int(math.floor(c[1]-ez-.5))), min(N, int(math.ceil(c[1]+ez+.5))+1)
    out = np.zeros(land.shape, bool)
    if x0 >= x1 or z0 >= z1:
        return out, (0, 0, 0, 0)
    ax = np.arange(N)+.5
    xx, zz = ax[None, x0:x1], ax[z0:z1, None]
    if W is None:
        dx, dz = xx+wx[z0:z1, x0:x1]-c[0], zz+wz[z0:z1, x0:x1]-c[1]
    else:
        dx, dz = xx+warp*wx[z0:z1, x0:x1]-c[0], zz+warp*wz[z0:z1, x0:x1]-c[1]
    u = (dx*t[0]+dz*t[1])/along
    v = (dx*nv[0]+dz*nv[1])/inward
    out[z0:z1, x0:x1] = land[z0:z1, x0:x1] & (u*u+v*v <= 1)
    return out, (z0, z1, x0, x1)


_ABSMAX = {}


def _absmax(w):
    """max|w| of a shared warp field, cached (the entry holds the array, so its id cannot be reused)."""
    k = id(w)
    v = _ABSMAX.get(k)
    if v is None or v[0] is not w:
        if len(_ABSMAX) >= 8:
            _ABSMAX.clear()
        v = _ABSMAX[k] = (w, float(np.abs(w).max()))
    return v[1]


def _inland_massif(blob, massif, dc, bays):
    from scipy.signal import fftconvolve

    z, x = np.nonzero(blob)
    kernel = blob[z.min():z.max()+1, x.min():x.max()+1]
    n = len(z)
    free = (dc >= 20.) & ~massif
    zz, xx = np.ogrid[:dc.shape[0], :dc.shape[1]]
    for bay in bays:
        bx, bz = bay['c']
        free &= (xx-bx)**2+(zz-bz)**2 >= (bay['r']+25.)**2
    flipped = kernel[::-1, ::-1]
    fits = fftconvolve(free.astype(float), flipped, mode='valid') > n-.5
    depth = fftconvolve(dc, flipped, mode='valid')/n
    fits &= depth >= dc[blob].mean()+.18*dc.max()
    depth[~fits] = -np.inf
    for _ in range(8):
        r, c = np.unravel_index(int(depth.argmax()), depth.shape)
        if not np.isfinite(depth[r, c]):
            break
        candidate = np.zeros_like(blob)
        candidate[z-z.min()+r, x-x.min()+c] = True
        lab, count = label((dc > 14) & ~(massif | candidate))
        sizes = np.bincount(lab.ravel())[1:]
        if count and sizes.max() >= .97*sizes.sum():
            return candidate
        depth[max(0, r-10):r+11, max(0, c-10):c+11] = -np.inf
    return blob


def zones(rng, land, bays, P):
    """Massifs (high, compact, from the coast) + coastal rim (cliff hills) = zone, the AreaIDs-1 equivalent.
    Opened at the harbour bays and at the planned river mouths."""
    A = land.sum()
    dc = edt(land)
    pts, nrm = _coast_pts(land)
    bayc = np.array([b['c'] for b in bays])
    dbays = np.hypot(pts[:, None, 0]-bayc[None, :, 0], pts[:, None, 1]-bayc[None, :, 1])
    free = (dbays > np.array([b['r'] for b in bays])[None, :]+30).all(1)      # per bay: own radius + 30
    n = P['n_massifs']
    share = -np.sort(-rng.dirichlet(np.full(n, 2.5)))     # main massif first
    want = P['massif_frac']*A/.75*share          # zone blob area per massif (about 60 % ends up >= 14 m)
    massif = np.zeros_like(land)
    lab = np.zeros(land.shape, np.int16)
    anchors = []
    R = dc.max()
    q = np.clip((pts-nrm*.65*R).astype(int), 0, N-1)
    deep = dc[q[:, 1], q[:, 0]] >= .5*R                 # coast facing a deep interior (main massif)
    for i in range(n):
        for t in range(80):
            j = int(rng.integers(len(pts)))
            if free[j] and all(np.hypot(*(pts[j]-a)) >= 110 for a in anchors) and (i > 0 or deep[j] or t > 60):
                break
        else:
            continue
        anchors.append(pts[j])
        ratio = rng.uniform(.45, .8) if i == 0 else rng.uniform(.8, 1.5)   # along-coast / inland: the main
        # massif reaches deep inland (OG massif_depth .52-.86 = deepest massif), the others stay coastal
        inward = math.sqrt(want[i]/(math.pi*ratio*.62))
        sub = np.random.default_rng(rng.integers(1 << 30))
        # R2b speed: the stream was reset to the same state before each of the 5 blobs, so all five drew the
        # same two warp fields - drawn once now (same values, same order: wx then wz)
        Wm = (noise(sub, 18), noise(sub, 18))
        for _ in range(4):
            b = _blob(None, land, pts[j], nrm[j], ratio*inward, inward, 11., Wm)
            inward *= math.sqrt(want[i]/max(b.sum(), 1))**.8
        b = _blob(None, land, pts[j], nrm[j], ratio*inward, inward, 11., Wm) & ~massif
        b = disk_open(b, 5)
        if i == 1 and P.get('f2_route') == 'inland' and b.any():
            # Relocate one secondary range only when its entire footprint fits inland.
            moved = _inland_massif(b, massif, dc, bays)
            if moved is not b:
                P['f2_inland_placed'] = True
                b = moved
        for _ in range(4):                   # OG: massifs sit on the rim, the plain stays one piece
            core = land & ~(massif | b) & (dc > 14)
            cl, cn = label(core)
            csz = np.bincount(cl.ravel())[1:]
            if cn and csz.max() >= .97*csz.sum():
                break
            b &= dc <= .8*dc[b].max()
        else:
            continue
        massif |= b
        lab[b] = len(anchors)
    # coastal rim: cliff hills of varying width, plus low rim hills up to the zone share; never at the
    # bays (the plain reaches the beach) and at the mouths (river valley through the rim)
    zz, xx = np.mgrid[:N, :N]+.5
    nozone = np.zeros_like(land)
    for b in bays:
        nozone |= np.hypot(xx-b['c'][0], zz-b['c'][1]) < min(.9*b['r']+14, 50)
    for m in P['mouths']:
        nozone |= np.hypot(xx-m[0], zz-m[1]) < 26
    massif &= ~nozone
    w = 5+16*smooth(.5+.35*noise(rng, 30))
    zone = (massif | (land & (dc <= w))) & ~nozone
    k = 0
    W = (noise(rng, 18), noise(rng, 18))
    target = P["zone_frac"]*A
    zop, zdeg, dirty = None, False, []   # R2b: disk_open(zone, 3) kept up to date around the new blobs only
    while k < 600:
        if (zone & land).sum() >= target:
            if zop is None or zdeg:
                zop, zdeg = _open_init(zone, 3)
            else:
                for bx in dirty:
                    _open_local(zone, zop, bx)
            dirty = []
            if (zop & land).sum() >= target:
                break
        k += 1
        j = int(rng.integers(len(pts)))
        pz, px = min(int(pts[j][1]), N-1), min(int(pts[j][0]), N-1)
        if nozone[pz, px]:
            continue
        b, bx = _blob_box(rng, land, pts[j], nrm[j], rng.uniform(22, 48), rng.uniform(16, 34), 6., W)
        zone |= b & ~nozone
        if bx[1] > bx[0]:
            dirty.append(bx)
    zone = (disk_open(zone, 3) | massif) & land
    plain = land & ~zone
    pl, pn = label(plain)
    psz = np.bincount(pl.ravel())
    zone |= plain & (psz[pl] < 900) & (pl > 0)
    # every remaining plain pocket (bay beaches behind the rim) gets a 14-tile pass to the main plain
    for _ in range(6):
        pl, pn = label(land & ~zone)
        if pn < 2:
            break
        psz = np.bincount(pl.ravel())
        psz[0] = 0
        main = pl == psz.argmax()
        dm, (iz, ix) = edt(~main, return_indices=True)
        for i in range(1, pn+1):
            if i == psz.argmax():
                continue
            c = pl == i
            k = np.argmin(np.where(c, dm, np.inf))
            z0, x0 = divmod(int(k), N)
            z1, x1 = iz[z0, x0], ix[z0, x0]
            t = np.clip(((xx-.5-x0)*(x1-x0)+(zz-.5-z0)*(z1-z0))/max((x1-x0)**2+(z1-z0)**2, 1), 0, 1)
            cor = np.hypot(xx-.5-(x0+t*(x1-x0)), zz-.5-(z0+t*(z1-z0))) <= 7
            zone &= ~cor
            massif &= ~cor
    # rim spurs where the plain is wider open than on OG islands (OG plain radius <= 54 tiles): a tapered,
    # warped tongue of rim hills from the nearest zone edge towards the centre of the widest plain disc
    for _ in range(5):
        dp = edt(land & ~zone)
        if dp.max() <= P.get('plain_r', 50.):
            break
        z0, x0 = np.unravel_index(np.argmax(dp), dp.shape)
        _, (iz, ix) = edt(~zone, return_indices=True)
        bz, bx = iz[z0, x0], ix[z0, x0]
        v = np.array([x0-bx, z0-bz], float)
        reach = rng.uniform(.8, 1.05)
        r0 = dp.max()*rng.uniform(.38, .5)
        ex, ez = xx-.5+4*W[0], zz-.5+4*W[1]
        t = np.clip(((ex-bx)*v[0]+(ez-bz)*v[1])/max(v @ v, 1)/reach, 0, 1)
        d = np.hypot(ex-(bx+t*reach*v[0]), ez-(bz+t*reach*v[1]))
        zone |= land & (d <= r0*(1-.55*t))
    zl, zn = label(zone)
    zsz = np.bincount(zl.ravel())
    zone &= ~((zsz[zl] < 150) & (zl > 0))
    massif &= zone
    return zone, massif, lab*massif, anchors


def plan_mouths(rng, land, bays, massif_hint, n):
    """River mouths: coast points far from the massifs (long rivers across the plain), away from the bays."""
    pts, nrm = _coast_pts(land)
    bayc = np.array([b['c'] for b in bays])
    dbay = cKDTree(bayc).query(pts)[0]
    dm = edt(~massif_hint)
    far = dm[np.clip(pts[:, 1].astype(int), 0, N-1), np.clip(pts[:, 0].astype(int), 0, N-1)]
    score = far*rng.uniform(.6, 1., len(pts))
    score[(dbay < 55) | (far < 25)] = -1
    out = []
    for j in np.argsort(-score):
        if score[j] <= 0 or len(out) == n:
            break
        if all(np.hypot(*(pts[j]-o)) > 110 for o in out):
            out.append(pts[j])
    return out


def geodesic(cost, mask, sources):
    """Distance over mask (8-neighbour, step length x mean cost) from sources [(z, x, offset)]."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    M = int(mask.sum())
    idx = -np.ones((N+2, N+2), np.int64)
    idx[1:-1, 1:-1][mask] = np.arange(M)
    cp = np.pad(cost, 1, mode='edge')
    a, ca = idx[1:-1, 1:-1], cp[1:-1, 1:-1]
    R, C, W = [], [], []
    for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        b, cb = idx[1+dz:N+1+dz, 1+dx:N+1+dx], cp[1+dz:N+1+dz, 1+dx:N+1+dx]
        ok = (a >= 0) & (b >= 0)
        w = math.hypot(dz, dx)*(ca[ok]+cb[ok])/2
        R += [a[ok], b[ok]]
        C += [b[ok], a[ok]]
        W += [w, w]
    for z, x, off in sources:
        if idx[z+1, x+1] >= 0:
            R.append(np.array([M]))
            C.append(np.array([idx[z+1, x+1]]))
            W.append(np.array([max(off, 1e-6)]))
    G = coo_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), shape=(M+1, M+1)).tocsr()
    d = dijkstra(G, directed=True, indices=M)
    out = np.full(mask.shape, np.inf)
    out[mask] = d[:M]
    return out


def priority_fill(H, land, eps=1e-3):
    """Priority-flood depression filling from the coast (Barnes et al. 2014, epsilon variant)."""
    import heapq
    F = np.where(land, np.inf, H)
    done = ~land
    edge = land & binary_dilation(~land)
    heap = []
    for z, x in zip(*np.nonzero(edge)):
        heap.append((float(H[z, x]), int(z), int(x)))
        F[z, x] = H[z, x]
    done = done | edge
    heapq.heapify(heap)
    Hl = H.tolist()
    dn = done.tolist()
    Fl = F.tolist()
    while heap:
        h, z, x = heapq.heappop(heap)
        for dz, dx in NB8:
            zz, xx = z+dz, x+dx
            if 0 <= zz < N and 0 <= xx < N and not dn[zz][xx]:
                dn[zz][xx] = True
                v = Hl[zz][xx]
                if v < h+eps:
                    v = h+eps
                Fl[zz][xx] = v
                heapq.heappush(heap, (v, zz, xx))
    return np.array(Fl)


NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def flow(F, land, rain):
    """D8 steepest descent on the filled surface + rain-weighted accumulation."""
    best = np.zeros(F.shape)
    rec = -np.ones(F.shape, np.int64)
    flat = np.arange(N*N).reshape(N, N)
    Fp = np.pad(F, 1, constant_values=np.inf)
    fp = np.pad(flat, 1, constant_values=-1)
    for dz, dx in NB8:
        drop = (F-Fp[1+dz:N+1+dz, 1+dx:N+1+dx])/math.hypot(dz, dx)
        upd = land & (drop > best)
        best[upd] = drop[upd]
        rec[upd] = fp[1+dz:N+1+dz, 1+dx:N+1+dx][upd]
    acc = np.where(land, rain, 0.).ravel()
    recf = rec.ravel()
    order = np.argsort(-F.ravel(), kind='stable')
    order = order[land.ravel()[order]]
    for i in order.tolist():
        r = recf[i]
        if r >= 0:
            acc[r] += acc[i]
    return rec, acc.reshape(N, N)


def network(rec, acc, land, T, min_len=25., head=None):
    """River lines (cell lists, source -> mouth) of the channels with acc >= T that reach the sea: the main
    stem follows the largest upstream accumulation, side branches >= min_len become tributaries."""
    recf = rec.ravel()
    accf = acc.ravel()
    landf = land.ravel()
    ch = (accf >= T) & landf
    ups = {}
    for i in np.flatnonzero(ch).tolist():
        r = recf[i]
        if r >= 0 and ch[r]:
            ups.setdefault(r, []).append(i)
    mouths = [i for i in np.flatnonzero(ch).tolist() if recf[i] < 0 or not landf[recf[i]]]
    hups = {}
    if head is not None:                      # head extension: weaker channels up to the spring in the zone
        hc = (accf >= T/40) & landf
        for i in np.flatnonzero(hc).tolist():
            r = recf[i]
            if r >= 0 and hc[r]:
                hups.setdefault(r, []).append(i)
    lines = []
    for m in sorted(mouths, key=lambda j: -accf[j]):
        stack = [(m, None)]
        while stack:
            s, j = stack.pop()
            path = [s]
            cur = s
            while cur in ups:
                nxt = sorted(ups[cur], key=lambda q: -accf[q])
                for side in nxt[1:]:
                    stack.append((side, cur))
                cur = nxt[0]
                path.append(cur)
            if head is not None:
                hd = head.ravel()
                steps = 0
                while cur in hups and hd[cur] < 8 and steps < 200:
                    cur = max(hups[cur], key=lambda q: accf[q])
                    path.append(cur)
                    steps += 1
            cells = path[::-1]+([j] if j is not None else [])
            lines.append(dict(cells=cells, join=j, mouth=j is None, root=m))
    out = []
    for L in lines:
        c = np.array(L['cells'])
        xz = np.c_[c % N+.5, c//N+.5]
        ln = float(np.hypot(*np.diff(xz, axis=0).T).sum()) if len(c) > 1 else 0.
        if ln >= min_len:
            L['xz'] = xz
            L['len'] = ln
            out.append(L)
    return out


def _smooth_line(xz, sigma=2.5, spacing=.5):
    from scipy.ndimage import gaussian_filter1d
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    t = np.arange(0, s[-1]+1e-9, spacing)
    p = np.c_[np.interp(t, s, xz[:, 0]), np.interp(t, s, xz[:, 1])]
    if len(p) > 6:
        q = gaussian_filter1d(p, sigma/spacing, axis=0, mode='nearest')
        q[0], q[-1] = p[0], p[-1]
        p = q
    return p


def _meander(p, rng, amp, wave, ok):
    """Lateral sinus offset with drifting phase (zero at both ends), only where ok(x, z)."""
    from scipy.ndimage import gaussian_filter1d
    if len(p) < 40:
        return p
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    tg = np.gradient(p, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)+1e-9
    nv = np.c_[-tg[:, 1], tg[:, 0]]
    ph = np.cumsum(rng.normal(0, .04, len(p)))+rng.uniform(0, 2*math.pi)
    off = amp*np.sin(2*math.pi*s/wave+ph)*smooth(s/25)*smooth((s[-1]-s)/25)
    good = np.array([ok(x, z) for x, z in p+nv*off[:, None]])
    off = gaussian_filter1d(np.where(good, off, 0), 8)
    return p+nv*off[:, None]


def rasterize_lines(lines, cap=40.):
    """Per tile: distance to the nearest centre-line point, its width and water level."""
    P = np.vstack(lines)
    # P1: only tiles within cap (+1) of the line points' box are queried - every other tile has no neighbour
    # within distance_upper_bound (inf -> cap, index len(P) -> len(P)-1), exactly as the full-map query
    x0 = max(0, int(np.floor(P[:, 0].min()-cap-1.5)))
    x1 = min(N, int(np.ceil(P[:, 0].max()+cap+1.5)))
    z0 = max(0, int(np.floor(P[:, 1].min()-cap-1.5)))
    z1 = min(N, int(np.ceil(P[:, 1].max()+cap+1.5)))
    d = np.full((N, N), np.inf)
    j = np.full((N, N), len(P), np.intp)
    if x0 < x1 and z0 < z1:
        zz, xx = np.mgrid[z0:z1, x0:x1]+.5
        dw, jw = cKDTree(P[:, :2]).query(np.c_[xx.ravel(), zz.ravel()], distance_upper_bound=cap)
        d[z0:z1, x0:x1] = dw.reshape(z1-z0, x1-x0)
        j[z0:z1, x0:x1] = jw.reshape(z1-z0, x1-x0)
    j = np.minimum(j.ravel(), len(P)-1)
    d = np.where(np.isfinite(d), d, cap)
    return d, P[j, 3].reshape(N, N), P[j, 2].reshape(N, N)


def candidates(rng, H, land, zone, massif, lines, bays, rdist, slope):
    """Slot / harbour candidates (positions where slots_v112 later transplants WHOLE OG sites)."""
    dc = edt(land)
    zs = ogdata.sd(zone)                     # > 0 inside the zone
    zz, xx = np.mgrid[:N, :N]
    # mines: pad at the zone edge (OG median 1 tile inside: the footprint reaches into the mountain),
    # mountain behind it (>= 5 m within 10 tiles), >= 22 tiles from the coast, away from rivers / bays
    up = maximum_filter(H, size=25)
    bayd = cKDTree(np.array([b['c'] for b in bays])).query(np.c_[xx.ravel()+.5, zz.ravel()+.5])[0].reshape(N, N)
    pad = land & (zs >= -2) & (zs <= 1.5) & (dc >= 22) & (rdist >= 12) & (slope <= .3) & ((up-H) >= 4) & (bayd >= 30)
    gz, gx = np.gradient(gf(zs, 2.))
    cand = np.c_[xx[pad]+.5, zz[pad]+.5]
    score = (up-H)[pad]+rng.uniform(0, 6, len(cand))+4*massif[pad]
    mines = []
    for j in np.argsort(-score):
        p = cand[j]
        if all(np.hypot(*(p-q[:2])) >= 18 for q in mines):
            a = math.degrees(math.atan2(gz[int(p[1]), int(p[0])], gx[int(p[1]), int(p[0])]))
            mines.append((float(p[0]), float(p[1]), float((round(a/45)*45) % 360)))
        if len(mines) == 12:
            break
    # river slots: beside the centre line (OG 1.7-3.7 tiles), every >= 16 tiles along the line (an OG
    # section is +-8 tiles), away from spring, mouth, junctions, zone and coast
    juncs = [L[-1, :2] for L, meta in lines if not meta['mouth']]
    rs = []
    for L, meta in sorted(lines, key=lambda t: -len(t[0])):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(L[:, :2], axis=0).T))]
        last = -99.
        for k in range(len(L)):
            if s[k] < 10 or s[-1]-s[k] < 12 or s[k]-last < 16:
                continue
            if juncs and min(np.hypot(*(L[k, :2]-j)) for j in juncs) < 10:
                continue
            tg = L[min(k+4, len(L)-1), :2]-L[max(k-4, 0), :2]
            tg /= np.linalg.norm(tg)+1e-9
            nv = np.array([-tg[1], tg[0]])
            off = float(np.clip(.45*L[k, 3]+.4, 2.1, 3.2))
            best = None
            for sgn in (1, -1):
                q = L[k, :2]+sgn*nv*off
                zi, xi = int(q[1]), int(q[0])
                if not (0 <= zi < N and 0 <= xi < N) or not land[zi, xi] or zs[zi, xi] > -3 or dc[zi, xi] < 8:
                    continue
                v = slope[zi, xi]+rng.uniform(0, .02)
                if best is None or v < best[0]:
                    best = (v, q, sgn)
            if best is None or any(np.hypot(*(best[1]-r[:2])) < 14 for r in rs):
                continue
            a = math.degrees(math.atan2(-best[2]*nv[1], -best[2]*nv[0]))+90   # OG: yaw = towards water + 90
            rs.append((float(best[1][0]), float(best[1][1]), float((round(a/45)*45) % 360)))
            last = s[k]
    harb = [(float(b['c'][0]), float(b['c'][1]), math.degrees(math.atan2(b['n'][1], b['n'][0]))) for b in bays]
    return mines, rs, harb


# ------------------------------------------------------------------ gates from the OG statistics
ONE_SIDED_HI = {'tight', 'plain_slope', 'foot_slope'}     # the macro plan is calmer than OG detail by design
INFO = {'mine_spacing_min', 'mine_coast_min', 'harbour_bays'}     # reported, not gated
COAST_KEYS = ('land', 'convexity', 'straight', 'tight', 'concave', 'bays', 'ellipse_iou', 'radial_cv', 'elong')


def gates():
    og = json.load(open(OUT/'og-stats.json'))
    G = {}
    for k in next(iter(og.values())):
        v = [m[k] for m in og.values()]
        G[k] = [0. if k in ONE_SIDED_HI else float(min(v)), float(max(v))]
    xl = [m['land'] for n, m in og.items() if 'extralarge' in n]
    G['land'] = [float(min(xl)), float(max(xl))]             # XL size class
    G['harbours'] = [3., 4.]                                 # task: 3-4 harbour bays
    G['mines'] = [G['mines'][0], 99.]                       # candidates: at least as many as OG has slots
    G['river_slots'] = [G['river_slots'][0], 99.]
    G['massif_rim'] = [.75, 1.]                             # task: massifs start at the coast
    for k in INFO:
        G.pop(k, None)
    return G


def check(m, G):
    return [k for k, (lo, hi) in G.items() if k in m and not lo-1e-9 <= m[k] <= hi+1e-9]


# ------------------------------------------------------------------ generate
def params(rng):
    og = json.load(open(OUT/'og-stats.json'))
    return dict(area=rng.uniform(80000, 98000),
                n_massifs=int(rng.choice([max(1, m['massifs']) for m in og.values()])),
                massif_frac=rng.uniform(.08, .22),
                zone_frac=rng.uniform(.45, .55),
                peak=rng.uniform(34, 57),
                plain_top=rng.uniform(8, 14),
                n_mouths=int(rng.choice([2, 3, 3, 4])),
                river_len=rng.uniform(490, 720),
                plain_r=rng.uniform(44, 54),
                wmin=rng.uniform(3.4, 4.2), wmax=rng.uniform(6., 8.5))


OUTLINE_CHECK = [None]     # R2b: accept.outline_check of the running search (set by generate / the pool worker)


# ================================================================== V2: rivers first, relief around them
# (reports/generator/v2-fluss-zuerst.md).  Until V2 the rivers were emergent (D8 on the finished relief): the
# closed coastal rim plus a plain falling to the mouths made a coast-parallel trough = river along the silhouette,
# main stems sprang in the plain.  V2 sets the main rivers in the plan: source in the core slope of a massif,
# mouth in a concave coast section (planned bay), course = geodesic path with a high coast cost and noise
# (meanders), across the interior; the plain is then built around the rivers (valley falling from source to
# mouth, plain rising away from the river and towards the rim, rim open at the mouths) and D8 only adds small
# tributaries that spring in a massif.  Constructive: no draw-and-reject.  V2_RIVERS_OFF=1 = old Generator 2.
import os as _os
V2 = dict(rivers=_os.environ.get('V2_RIVERS_OFF', '') != '1')
V2_COAST_COST = 9.        # extra cost per tile on the coast, decays with exp(-dc / 20): the course keeps inland
V2_SRC_REL = (.35, .75)   # source: relative depth inside its massif (edge 0 .. core 1) = slope below the peak
V2_SRC_DIST = (90., 240.)  # source - mouth straight distance (tiles, XL plan scale; OG longest river 159-343 tiles)
V2_SRC_PREF = 190.        # preferred straight distance (longer ones score down), first main river
V2_SRC_PREF2 = 125.       # further main rivers (OG: about 3 rivers to the sea, 389-744 tiles together)
V2_APART = 8.             # extra cost near an earlier main course: independent rivers to the sea (OG to_sea 2-6)
V2_SRC_GAP = 55.          # two sources at least this far apart
V2_VALLEY_RISE = .45      # geodesic offset per tile of river (from the mouth): the valley floor rises upstream
V2_INNER_MIN = 32.        # tiles: coast distance of the straight run mouth -> source at 1/3 and 2/3 (crosses inland)
V2_INNER_FULL = 65.       # full score from this coast distance on
V2_NORMAL_COS = .55       # mouth -> source within ~57 degrees of the inland coast normal at the mouth
V2_CORE_OFS = 20.         # Stadtkern core floor: geodesic offset like a valley 45 tiles above the mouth
# F2 (tester F1-Spieltest: Fluesse parallel am Fuss einer Kuesten-Gebirgswand): the source choice tests the course
# itself with the fluss_f2 metric (share running coast-parallel behind a massif / along a flank) and takes the best
# scored source whose course crosses the inland; a foot band along the massif flank costs extra.
F2 = dict(on=_os.environ.get('F2_RIVERS_OFF', '') != '1')
F2_SCORE_OK = .5          # fluss_f2.score of a course accepted at once (1 = limit; OG main rivers <= .88, 17 of 19 <= .22)
F2_SCORE_MAX = .85        # worse courses only when no candidate of the mouth is better; above: mouth skipped
F2_TRY = 14               # source candidates tested per mouth (best score first, 20 tiles apart)
F2_FLANK_COST = 2.        # extra cost on the 1-12 tiles outside a massif (decays with exp(-d / 6))
V2_RIM_RAMP = float(os.environ.get("V2_RIM_RAMP", "2.5"))  # m: the plain rises towards the coastal rim (no trough behind the rim)


def plan_mouths_v2(rng, land, bays, massif_hint, n):
    """River mouths in concave coast sections (planned bays), far from the massifs, away from the harbour bays."""
    pts, nrm = _coast_pts(land)
    k, _ = curvature(land, 10.)              # same tile order as _coast_pts (np.nonzero of the coast mask)
    conc = np.clip(.5-25*k, 0, 1)            # concave (k < 0) -> 1, straight .5, convex 0
    bayc = np.array([b['c'] for b in bays])
    dbay = cKDTree(bayc).query(pts)[0]
    dm = edt(~massif_hint)
    far = dm[np.clip(pts[:, 1].astype(int), 0, N-1), np.clip(pts[:, 0].astype(int), 0, N-1)]
    score = np.minimum(far, 90)*(.35+conc)*rng.uniform(.8, 1., len(pts))
    score[(dbay < 55) | (far < 25)] = -1
    out = []
    for j in np.argsort(-score):
        if score[j] <= 0 or len(out) == n:
            break
        if all(np.hypot(*(pts[j]-o)) > 110 for o in out):
            out.append(pts[j])
    return out


def _descend(D, z, x):
    """Steepest descent on a geodesic distance field from (z, x) to its source: the shortest path."""
    path = [(z, x)]
    for _ in range(8*N):
        best, bd = None, D[z, x]
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                a, b = z+dz, x+dx
                if (dz or dx) and 0 <= a < N and 0 <= b < N and D[a, b] < bd:
                    best, bd = (a, b), D[a, b]
        if best is None:
            break
        z, x = best
        path.append(best)
    return np.array(path)


def _main_rivers(rng, P, land, zone, massif, mlab, dc, n01):
    """Main river courses (cells, source -> mouth) for the planned mouths."""
    zz, xx = np.mgrid[:N, :N]+.5
    dmi = edt(massif)*massif
    rel = np.zeros(land.shape)
    for i in range(1, int(mlab.max())+1):
        m = (mlab == i) & massif
        if m.any():
            rel[m] = dmi[m]/max(dmi[m].max(), 1.)
    cand = massif & (dmi >= 4) & (rel >= V2_SRC_REL[0]) & (rel <= V2_SRC_REL[1]) & (dc >= 15)
    used_lab = []
    mains, used = [], []
    occ = np.zeros(land.shape, bool)
    gdz, gdx = np.gradient(gf(dc, 6))                  # inland direction (coast normal) at the mouths
    total = 0.
    dmo = edt(~massif) if massif.any() else np.full(land.shape, 1e3)
    FF = None
    route = P.get('f2_route', 'wall')
    if F2['on'] and route != 'f1':
        import fluss_f2
        FF = fluss_f2.Field(~land, np.where(massif, 30., 3.), massif)
    for m in P['mouths']:
        if mains and total >= P['river_len']-80 or len(mains) >= P['n_mouths']:   # OG total 389-744 tiles
            break                                           # (2 spare mouths: used when one has no inland source)
        mx, mz = min(int(m[0]), N-1), min(int(m[1]), N-1)
        r = np.hypot(xx-m[0], zz-m[1])
        cost = ((1+1.6*n01)+V2_COAST_COST*np.exp(-dc/20)*smooth(r/40)+np.where(zone & ~massif, 2., 0.)
                + np.where(massif, 1., 0.))
        if FF is not None:
            cost = cost+F2_FLANK_COST*np.exp(-dmo/6.)*(dmo > 0)*smooth(r/40)
        if occ.any():
            cost = cost+V2_APART*np.exp(-edt(~occ)/14)*smooth(r/30)
        r3b = _v2_r3b()
        if r3b is not None and r3b.get('core'):         # Stadtkern: the course goes around the city core + band
            z0, x0, z1, x1 = r3b['core']['box']
            bw = 14
            cost = cost+np.where((zz >= z0-bw) & (zz <= z1+bw) & (xx >= x0-bw) & (xx <= x1+bw), 25., 0.)
        D = geodesic(cost, land, [(mz, mx, 0.)])
        okd = np.isfinite(D) & (r >= (V2_SRC_DIST[0] if not mains else 70.)) & (r <= V2_SRC_DIST[1])
        for u in used:
            okd &= np.hypot(xx-u[1], zz-u[0]) >= V2_SRC_GAP
        if occ.any():
            docc = edt(~occ)
            okd &= docc >= 25                              # not on / next to an earlier course
            for f in np.linspace(.08, .92, 12):            # and on the mouth's side of it (no crossing = own
                qz = np.clip((m[1]+f*(zz-m[1])).astype(int), 0, N-1)        # river to the sea, not a tributary)
                qx = np.clip((m[0]+f*(xx-m[0])).astype(int), 0, N-1)
                okd &= docc[qz, qx] > 6
        ok = cand & okd                                     # only in a massif (no source in the rim hills)
        w = np.where(np.isin(mlab, used_lab), .7, 1.)       # another massif first (one river per range)
        if not ok.any():
            continue
        # the straight run mouth -> source must cross the interior (not along the coast): coast distance at 1/3
        # and 2/3 of the way
        inner = np.full(land.shape, np.inf)
        for f in (1/3., 2/3.):
            qz = np.clip((m[1]+f*(zz-m[1])).astype(int), 0, N-1)
            qx = np.clip((m[0]+f*(xx-m[0])).astype(int), 0, N-1)
            inner = np.minimum(inner, dc[qz, qx])
        ok &= inner >= V2_INNER_MIN
        # and it leaves the mouth inland, roughly along the coast normal (not along the coast)
        gn = np.array([gdx[mz, mx], gdz[mz, mx]])
        gn = gn/(np.linalg.norm(gn)+1e-9)
        cosn = ((xx-m[0])*gn[0]+(zz-m[1])*gn[1])/np.maximum(r, 1)
        ok &= cosn >= V2_NORMAL_COS
        w = w*smooth(inner/V2_INNER_FULL)
        if not ok.any():
            continue
        ratio = np.where(ok, D, 0.)/np.maximum(r*1.8, 1)       # detour against a straight run over average cost
        rp = V2_SRC_PREF if not mains else V2_SRC_PREF2      # the first river crosses the island, the others shorter
        pref = np.minimum(r, rp)-.5*np.maximum(r-rp, 0)
        score = np.where(ok, w*pref*(1-.6*np.maximum(ratio-1.25, 0))*rng.uniform(.85, 1., land.shape), -np.inf)
        sz, sx = np.unravel_index(int(np.argmax(score)), land.shape)
        path = _descend(D, sz, sx)
        if FF is not None:
            if route == 'coast':
                sz, sx, path = _f2_pick(score, D, FF, sz, sx, path, coast_only=True)
            else:
                sz, sx, path = _f2_pick(score, D, FF, sz, sx, path)
            if path is None:
                continue                                  # every course of this mouth runs along a wall
        if occ.any() and (edt(~occ)[path[:, 0], path[:, 1]] <= 4).any():
            # it would join an earlier river: one more geodesic with the earlier courses (+6 tiles) closed
            D2 = geodesic(cost, land & (edt(~occ) > 6), [(mz, mx, 0.)])     # corridor around them closed
            if np.isfinite(D2[sz, sx]):
                path = _descend(D2, sz, sx)
        used.append((sz, sx))
        used_lab.append(int(mlab[sz, sx]))
        mains.append(path)
        occ[path[:, 0], path[:, 1]] = True
        total += float(np.hypot(*np.diff(path, axis=0).T).sum())*1.1
    return mains


def _f2_par(FF, path):
    import fluss_f2
    return fluss_f2.score(fluss_f2.stem_metrics(path[::-1].astype(float), FF))   # _descend: mouth -> source


def _f2_pick(score, D, FF, sz, sx, path, coast_only=False):
    """F2: best scored source whose course crosses the inland (score <= F2_SCORE_OK); else the least parallel one
    up to F2_SCORE_MAX; else (None, None, None).  The score is fluss_f2.score (wall / coast-parallel share)."""
    if coast_only:
        from fluss_f2 import stem_metrics

        def course(p):
            return stem_metrics(p[::-1].astype(float), FF).get('par', 0.)

        good, limit = .15, .30
    else:
        def course(p):
            return _f2_par(FF, p)

        good, limit = F2_SCORE_OK, F2_SCORE_MAX
    best = (course(path), sz, sx, path)
    if best[0] <= good:
        return sz, sx, path
    sc = np.where(np.isfinite(score), score, -np.inf).ravel()
    order = np.argsort(-sc)
    tried = [(sz, sx)]
    for j in order[:4000]:
        if len(tried) >= F2_TRY or not np.isfinite(sc[j]):
            break
        z, x = divmod(int(j), N)
        if any(np.hypot(z-a, x-b) < 20 for a, b in tried):
            continue
        tried.append((z, x))
        p = _descend(D, z, x)
        q = course(p)
        if q <= good:
            return z, x, p
        if q < best[0]:
            best = (q, z, x, p)
    if best[0] <= limit:
        return best[1], best[2], best[3]
    return None, None, None


def _v2_r3b():
    """R3B (stadtkern_r3b) state when its plan hooks are installed and on, else None."""
    r = globals().get('R3B')
    return r if isinstance(r, dict) and r.get('on') else None


def _relief_v2(rng, P, land, bays, zone, massif, mlab, dc, plain):
    """V2 relief: rivers first.  -> (H, lines, acc, T, zone) or (None, why)."""
    from scipy.ndimage import gaussian_filter1d
    n01 = smooth(.5+.3*noise(rng, 14))
    paths = _main_rivers(rng, P, land, zone, massif, mlab, dc, n01)
    if not paths:
        return None, 'v2: no main river'
    # confluence: a later course that reaches an earlier one ends there (tributary of it)
    mains = []
    occ = np.zeros(land.shape, bool)
    for pth in paths:
        if occ.any():
            dd = edt(~occ)
            hit = np.flatnonzero(dd[pth[:, 0], pth[:, 1]] <= 4)
            if len(hit):
                if hit[0] < 40:
                    continue
                pth = pth[:hit[0]+1]
                mains.append((pth, False))
                occ[pth[:, 0], pth[:, 1]] = True
                continue
        mains.append((pth, True))
        occ[pth[:, 0], pth[:, 1]] = True
    # planned mouths without a river (spares): the coastal rim closes again there (rim gaps only at real mouths)
    zz0, xx0 = np.mgrid[:N, :N]+.5
    ends = [p[-1] for p, sea in mains if sea]
    for m in P['mouths']:
        if all(math.hypot(m[1]-e[0]-.5, m[0]-e[1]-.5) > 8 for e in ends):
            zone = zone | (land & (np.hypot(xx0-m[0], zz0-m[1]) < 26) & (dc <= 12))
    plain = land & ~zone
    # 2 relief around the rivers: plain from the geodesic distance to the river courses (offset rises upstream)
    cost = (1+1.2*n01)*np.where(zone, 2.5, 1.)
    src = []
    for pth, _ in mains:
        s_m = np.r_[0, np.cumsum(np.hypot(*np.diff(pth[::-1], axis=0).T))][::-1]    # along-river distance to mouth
        for (z, x), s in list(zip(pth, s_m))[::2]:
            if not massif[z, x]:
                src.append((int(z), int(x), max(V2_VALLEY_RISE*s, 1e-3)))
    src += [(int(b['c'][1]), int(b['c'][0]), 30.) for b in bays]
    r3 = _v2_r3b()
    if r3 is not None and r3.get('core'):            # v2.9 Stadtkern: the city core is a low basin like a valley
        z0, x0, z1, x1 = [int(v) for v in r3['core']['box']]    # floor (the rivers go around it; far from them it
        for z in range(max(z0, 0), min(z1, N-1)+1, 4):      # was the highest land, above every mine source:
            for x in range(max(x0, 0), min(x1, N-1)+1, 4):  # aqueduct reach XL-0001 .906 / XL-0002 .869)
                if land[z, x] and not massif[z, x]:
                    src.append((z, x, V2_CORE_OFS))
    D = geodesic(cost, land, src)
    D = np.where(np.isfinite(D), D, np.max(D[np.isfinite(D)]))
    Dn = np.clip(D/np.percentile(D[plain], 95), 0, 1.25)
    Hp = .9+P['plain_top']*Dn**.85+.6*noise(rng, 50)*smooth(dc/30)
    drv = edt(~occ)
    rimz = zone & ~massif
    Hp = Hp+np.where(plain, V2_RIM_RAMP*np.exp(-edt(~rimz)/14)*smooth(drv/20), 0)    # plain rises to the rim
    Hrim = (3+6*smooth(.5+.35*noise(rng, 25)))*smooth(edt(~plain)/7)
    dmi = edt(massif)*massif
    Hm = np.zeros_like(Hp)
    for i in range(1, int(mlab.max())+1):
        m = mlab == i
        if not m.any():
            continue
        dmax = dmi[m].max()
        peak = P['peak']*(1. if i == 1 else rng.uniform(.65, 1.))
        shelf = rng.uniform(2.5, 5.)
        core = smooth(np.clip((dmi-5)/max(dmax-5, 1), 0, 1))**.85
        Hm = np.where(m, shelf*smooth(dmi/8)+np.maximum(peak-shelf-Hp, 0)*core, Hm)
    Hm += np.where(massif, .16*P['peak']*((1-np.abs(noise(rng, 9)))-.4)*smooth(dmi/10), 0)
    Hm = np.maximum(Hm*(.55+.45*smooth(dc/14)), 0)
    foot = np.where(plain, 1.8*smooth(1-edt(~massif)/30)*np.exp(-edt(~zone)/9), 0)
    H = Hp+np.where(massif, np.maximum(Hm, Hrim), Hrim)+foot
    H = H-.75*np.maximum(H-11, 0)*smooth(edt(~massif)/10)
    zz, xx = np.mgrid[:N, :N]+.5
    for b in bays:
        r = np.hypot(xx-b['c'][0], zz-b['c'][1])
        H = np.where(plain, np.minimum(H, .35+.07*dc+.13*np.maximum(r-b['r'], 0)), H)
    if _v2_r3b() is not None:
        H = R3B_flatten(H, land)                          # noqa: F821 (registered by stadtkern_r3b)
    H = np.where(land, np.maximum(H, .3), np.maximum(-1-.35*edt(~land), -12))
    # 3 main river lines: smoothed, meanders in the plain, level falling monotonically from source to mouth
    ok = lambda x, z: 0 <= int(z) < N and 0 <= int(x) < N and plain[int(z), int(x)] and dc[int(z), int(x)] > 6
    lines = []
    for pth, to_sea in mains:
        xz = np.c_[pth[:, 1]+.5, pth[:, 0]+.5]
        if _v2_r3b() is not None:
            xz = R3B_lateral(xz)                          # noqa: F821 (no axis-parallel stretches near the core)
        p = _smooth_line(xz)
        p = _meander(p, rng, rng.uniform(5, 9), rng.uniform(45, 80), ok)
        if not to_sea:
            allp = np.vstack([q[:, :2] for q, _ in lines])
            p = np.vstack([p[:-1], allp[cKDTree(allp).query(p[-1])[1]]])
        ci = np.clip(p.astype(int), 0, N-1)
        lvl = np.minimum.accumulate(H[ci[:, 1], ci[:, 0]]-.25)
        if to_sea:
            lvl = np.maximum(lvl-np.linspace(0, 1, len(lvl))*lvl[-1], 0.)
            lvl[-1] = 0.
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        w = P['wmin']+(P['wmax']-P['wmin'])*np.sqrt(s/max(s[-1], 1)) if to_sea else np.full(len(p), P['wmin'])
        w = gaussian_filter1d(np.maximum.accumulate(w), 6)
        lines.append((np.c_[p, lvl, w], dict(mouth=to_sea, len=float(s[-1]), v2='main')))
    # provisional carve of the main valleys (the final carve in attempt() repeats it, minimum = idempotent)
    bank = np.where(zone, .45, .12)
    Hc = np.full(H.shape, np.inf)
    for L, _ in lines:
        d1, w1, l1 = rasterize_lines([L], 140.)
        Hc = np.minimum(Hc, np.where(d1 <= w1/2, l1-.35+.2*smooth(d1/np.maximum(w1/2, 1)),
                                     l1+.25+bank*np.maximum(d1-w1/2, 0)-.4*smooth(1-(d1-w1/2)/2)))
    H = np.where(land, np.minimum(H, Hc), H)
    # 4 D8 only for small tributaries that spring in a massif and join a main river
    F = priority_fill(H, land)
    rain = np.where(massif, 4., np.where(zone, 1.5, 1.))
    rec, acc = flow(F, land, rain)
    msd = ogdata.sd(massif)
    allp = np.vstack([q[:, :2] for q, _ in lines])
    tree = cKDTree(allp)
    main_len = sum(l['len'] for _, l in lines)
    target = float(np.clip(P['river_len']-main_len, 60., 260.))
    lo, hi = 50., 30000.
    best = None
    zsd = ogdata.sd(zone)
    for _ in range(14):
        T = math.sqrt(lo*hi)
        net = network(rec, acc, land, T, head=zsd)
        trib = [l for l in net if not l['mouth'] and msd[int(l['xz'][0, 1]), int(l['xz'][0, 0])] > -2
                and tree.query(l['xz'][-1])[0] <= 8 and l['len'] >= 30]
        tot = sum(l['len'] for l in trib)
        score = abs(tot-target)
        if best is None or score < best[2]:
            best = (trib, T, score)
        lo, hi = (T, hi) if tot > target else (lo, T)
    trib, T, _ = best
    trib = sorted(trib, key=lambda l: -l['len'])[:2*len(lines)]
    for l in trib:
        p = _smooth_line(l['xz'])
        p = np.vstack([p[:-1], allp[tree.query(p[-1])[1]]])
        ci = np.clip(p.astype(int), 0, N-1)
        lvl = np.minimum.accumulate(F[ci[:, 1], ci[:, 0]]-.25)
        lines.append((np.c_[p, lvl, np.full(len(p), P['wmin'])], dict(l, v2='trib')))
    return H, lines, acc, T, zone


def _relief_d8(rng, P, land, bays, zone, massif, mlab, dc, plain):
    """Generator 2 relief (until V2): relief first, rivers emergent from D8 drainage on the finished relief.
    -> (H, lines, acc, T) or (None, why)."""
    # 3 relief: plain from the geodesic distance to the mouths (it drains there, calm and broad); rim
    # hills; massifs with foothill shelf, core and ridges; foothills in the plain; flat beaches in the bays
    n01 = smooth(.5+.3*noise(rng, 14))
    cost = (1+1.2*n01)*np.where(zone, 2.5, 1.)
    src = [(int(m[1]), int(m[0]), 0.) for m in P['mouths']]
    src += [(int(b['c'][1]), int(b['c'][0]), 30.) for b in bays]
    D = geodesic(cost, land, src)
    D = np.where(np.isfinite(D), D, np.max(D[np.isfinite(D)]))
    Dn = np.clip(D/np.percentile(D[plain], 95), 0, 1.25)          # normalised: plain top height is a parameter
    Hp = .9+P['plain_top']*Dn**.85+.6*noise(rng, 50)*smooth(dc/30)
    Hrim = (3+6*smooth(.5+.35*noise(rng, 25)))*smooth(edt(~plain)/7)
    dmi = edt(massif) * massif          # inside a massif, distance from its edge (plain AND sea): the core lies
                                         # inland like on OG islands (massif_depth .52-.86), not at the cliff
    Hm = np.zeros_like(Hp)
    for i in range(1, int(mlab.max())+1):
        m = mlab == i
        if not m.any():
            continue
        dmax = dmi[m].max()
        peak = P['peak']*(1. if i == 1 else rng.uniform(.65, 1.))
        shelf = rng.uniform(2.5, 5.)
        core = smooth(np.clip((dmi-5)/max(dmax-5, 1), 0, 1))**.85
        Hm = np.where(m, shelf*smooth(dmi/8)+np.maximum(peak-shelf-Hp, 0)*core, Hm)
    Hm += np.where(massif, .16*P['peak']*((1-np.abs(noise(rng, 9)))-.4)*smooth(dmi/10), 0)
    Hm = np.maximum(Hm*(.55+.45*smooth(dc/14)), 0)
    foot = np.where(plain, 1.8*smooth(1-edt(~massif)/30)*np.exp(-edt(~zone)/9), 0)
    H = Hp+np.where(massif, np.maximum(Hm, Hrim), Hrim)+foot
    H = H-.75*np.maximum(H-11, 0)*smooth(edt(~massif)/10)    # away from the massifs land stays below ~14 m
    zz, xx = np.mgrid[:N, :N]+.5
    for b in bays:
        r = np.hypot(xx-b['c'][0], zz-b['c'][1])
        H = np.where(plain, np.minimum(H, .35+.07*dc+.13*np.maximum(r-b['r'], 0)), H)   # ramp <= .2: no step
    H = np.where(land, np.maximum(H, .3), np.maximum(-1-.35*edt(~land), -12))
    # 4 drainage: fill, D8, accumulation (orographic: massif x4, rim x1.5) -> river network from the relief;
    # threshold chosen so that the total river length matches the drawn OG-like target
    F = priority_fill(H, land)
    rain = np.where(massif, 4., np.where(zone, 1.5, 1.))
    rec, acc = flow(F, land, rain)
    lo, hi = 50., 30000.
    best = None
    for _ in range(16):
        T = math.sqrt(lo*hi)
        net = network(rec, acc, land, T, head=ogdata.sd(zone))
        roots = {l['root'] for l in net if l['mouth'] and acc.ravel()[l['root']] >= 6*T}
        net = [l for l in net if l['root'] in roots]
        mf = massif.ravel()                  # a system whose main stem runs mostly inside a massif is a gorge,
        net = [l for l in net if not any(m['mouth'] and m['root'] == l['root'] and mf[m['cells']].mean() > .4
                                         for m in net)]                       # not mountain -> plain -> sea
        zsd = ogdata.sd(zone)                # tributaries that spring in the open plain are dropped (OG: springs
        net = [l for l in net if l['mouth'] or zsd[int(l['xz'][0, 1]), int(l['xz'][0, 0])] > -6]   # at the mountains)
        tot = sum(l['len'] for l in net)
        longest = max([l['len'] for l in net] or [0])
        score = abs(tot-P['river_len'])+6*max(0., 190-longest)
        if best is None or score < best[3]:
            best = (net, tot, T, score)
        lo, hi = (T, hi) if tot > P['river_len'] else (lo, T)
    net, tot, T, _ = best
    if not net:
        return None, 'no river'
    ok = lambda x, z: 0 <= int(z) < N and 0 <= int(x) < N and plain[int(z), int(x)] and dc[int(z), int(x)] > 6
    accmax = max(acc.ravel()[l['root']] for l in net)
    from scipy.ndimage import gaussian_filter1d
    lines = []
    for l in net:
        p = _smooth_line(l['xz'])
        p = _meander(p, rng, rng.uniform(5, 9), rng.uniform(45, 80), ok)
        if not l['mouth']:
            allp = np.vstack([q[:, :2] for q, _ in lines])
            p = np.vstack([p[:-1], allp[cKDTree(allp).query(p[-1])[1]]])
        ci = np.clip(p.astype(int), 0, N-1)
        lvl = np.minimum.accumulate(F[ci[:, 1], ci[:, 0]]-.25)
        if l['mouth']:
            lvl = np.maximum(lvl-np.linspace(0, 1, len(lvl))*lvl[-1], 0.)
            lvl[-1] = 0.
        a = acc[ci[:, 1], ci[:, 0]]
        w = P['wmin']+(P['wmax']-P['wmin'])*np.sqrt(np.clip(a/accmax, 0, 1))
        w = gaussian_filter1d(np.maximum.accumulate(w), 6)
        lines.append((np.c_[p, lvl, w], l))
    return H, lines, acc, T


def attempt(seed, k, verbose=False, need_bays=None, f2_route='wall'):
    """need_bays (R2): stop right after the outline if the bay count differs - such a plan would be rejected by
    the accept hook anyway, so this only saves time and never changes which plan is chosen."""
    rng = np.random.default_rng([seed, k])
    P = params(rng)
    if f2_route != 'wall':
        P['f2_route'] = f2_route
    t0 = time.time()
    G = gates()
    # 1 outline
    land, bays = outline(rng, P['area'])
    cm, _ = coast_metrics(land)
    bad = check(cm, {g: G[g] for g in COAST_KEYS})
    if bad or not 3 <= len(bays) <= 4:
        return None, 'outline:'+','.join(bad or ['bays'])
    if need_bays is not None and len(bays) != need_bays:
        return None, 'outline:%d bays' % len(bays)
    if OUTLINE_CHECK[0] is not None:          # R2b: the outline-only part of the caller's accept hook, early
        r2b_why = OUTLINE_CHECK[0](land, bays, P)
        if r2b_why:
            return None, 'outline: r2b '+r2b_why
    dc = edt(land)
    # 2 massifs and rim zone (mouths planned against a first massif draft)
    _, massif0, _, _ = zones(np.random.default_rng([seed, k, 1]), land, bays, dict(P, mouths=[]))
    P['mouths'] = (plan_mouths_v2 if V2['rivers'] else plan_mouths)(rng, land, bays, massif0,
                                                                   P['n_mouths']+(2 if V2['rivers'] else 0))
    zone, massif, mlab, anchors = zones(np.random.default_rng([seed, k, 1]), land, bays, P)
    plain = land & ~zone
    if V2['rivers']:
        res = _relief_v2(rng, P, land, bays, zone, massif, mlab, dc, plain)
    else:
        res = _relief_d8(rng, P, land, bays, zone, massif, mlab, dc, plain)
    if res[0] is None:
        return None, res[1]
    H, lines, acc, T = res[:4]
    if len(res) > 4:                         # V2: rim closed again at the spare mouths without a river
        zone = res[4]
    # carve bed and valley (plain: banks 0.12 m/tile = buildable, zone: 0.45 m/tile gorge)
    rd, rw, rl = rasterize_lines([L for L, _ in lines])
    bank = np.where(zone, .45, .12)
    Hc = np.full(H.shape, np.inf)
    for L, _ in lines:                       # per line, then the minimum: continuous where valleys meet
        d1, w1, l1 = rasterize_lines([L], 140.)
        Hc = np.minimum(Hc, np.where(d1 <= w1/2, l1-.35+.2*smooth(d1/np.maximum(w1/2, 1)),
                                     l1+.25+bank*np.maximum(d1-w1/2, 0)-.4*smooth(1-(d1-w1/2)/2)))
    H = np.where(land, np.minimum(H, Hc), H)
    H = np.where(land & (rd > rw/2), np.maximum(H, .3), H)
    river = land & (rd <= rw/2)
    zone = zone & ~((rd <= rw/2+6) & ~massif)         # the rim opens where the river breaks through
    gz, gx = np.gradient(H)
    slope = np.hypot(gx, gz)
    # flat pockets that cannot be reached from the main plain (gorge floors) are unbuildable, like OG area 1
    bl, bn = label((land & ~zone & (slope <= .24)) | river)
    if bn > 1:
        bsz = np.bincount(bl.ravel())
        bsz[0] = 0
        zone |= (bl > 0) & (bl != bsz.argmax())        # incl. river tiles cut off from the main plain
    mines, rslots, harb = candidates(rng, H, land, zone, massif, lines, bays, rd, slope)
    out = dict(seed=seed, attempt=k, P={a: ([list(map(float, q)) for q in v] if isinstance(v, list) else v)
                                        for a, v in P.items()},
               land=land, zone=zone, massif=massif, H=H.astype(np.float32), acc=acc.astype(np.float32),
               river=river, lines=[L for L, _ in lines], bays=bays, mines=mines, rslots=rslots, harbours=harb,
               slope=slope.astype(np.float32), T=T, beaches=[(b['c'].copy(), b['n'].copy()) for b in bays],
               build=land & ~zone & (slope <= .24))
    m = all_metrics(dict(th=H, land=land, zone=zone, slope=slope, lines=out['lines'], mines=mines,
                         rivslots=rslots, river=river), harb)
    out['metrics'] = m
    out['gate_fail'] = check(m, G)
    if verbose:
        print(f'seed {seed} attempt {k}: {time.time()-t0:.1f}s fail={out["gate_fail"]}', flush=True)
    return out, ','.join(out['gate_fail'])


def generate(seed, max_attempts=100, verbose=False, accept=None, need_bays=None, start=0, log=None, ctx=None):
    """Deterministic: tries (seed, 0), (seed, 1), ... and returns the first plan that passes every OG gate
    (or the last complete one, with gate_fail set).
    R2: accept(plan) -> None | reason is a further plan gate (generator_v3.plan_check: 4 bays, enough flat
    plain); a rejected plan gets 'r2: <reason>' in gate_fail.  start/log resume a search whose attempts
    < start are known to be rejected (an older cached plan), the result is the same as searching from 0.
    R2b: ctx = (module, function, args) rebuilds the caller's plan context in a worker process and returns the
    same accept hook; then the attempts run in a process pool (par_workers()) and are consumed strictly in the
    order k = start, start+1, ... - attempt k depends only on (seed, k), so the result is the serial one."""
    workers = par_workers() if ctx is not None else 1
    if workers > 1:
        try:
            return _generate_par(seed, max_attempts, need_bays, start, log, ctx, workers)
        except _PoolBroken as e:                     # a worker died (memory?): redo the search serially
            print(f'makro_v2: worker pool failed ({e.args[0]}), serial search', flush=True)
            _par_reset()
    log, last = list(log or []), None
    saved, OUTLINE_CHECK[0] = OUTLINE_CHECK[0], getattr(accept, 'outline_check', None)
    try:
        for k in range(start, max_attempts):
            out, why = attempt(seed, k, verbose, need_bays)
            if out is not None:
                last = out
                if not out['gate_fail'] and accept is not None:
                    r = accept(out)
                    if r:
                        out['gate_fail'] = ['r2: '+r]
                        why = out['gate_fail'][0]
            log.append(why)
            if out is not None and not out['gate_fail']:
                break
    finally:
        OUTLINE_CHECK[0] = saved
    if last is not None:
        last['attempt_log'] = log
    return last


# ================================================================== R2b: ordered parallel plan search
class _PoolBroken(Exception):
    pass


_PAR = {'key': None, 'ex': None}
_WCTX = {'accept': None}


def par_workers():
    """Worker processes of the plan search: env MAKRO_WORKERS (1 = serial), default = logical CPUs - 1 (measured
    XL seed 12: 6 workers 62 s, 11 workers 46 s on 6 cores / 12 threads).  Island batches set
    MAKRO_WORKERS = batch_workers(jobs) for their seed processes (set_batch_workers)."""
    import os
    v = os.environ.get('MAKRO_WORKERS', '').strip()
    if v:
        return max(1, int(v))
    return max(1, (os.cpu_count() or 2)-1)


def batch_workers(jobs):
    import os
    return max(2, ((os.cpu_count() or 2)-1)//max(1, int(jobs)))


def set_batch_workers(jobs):
    """R2b: plan-search workers per seed process of an island batch with `jobs` processes (env, inherited by the
    spawned seed processes; an explicit MAKRO_WORKERS wins)."""
    import os
    os.environ.setdefault('MAKRO_WORKERS', str(batch_workers(jobs)))


def par_context_xl():
    """XL plan context (run_seed): unpatched makro_v2 with generator_v3.plan_check as accept hook."""
    import generator_v3 as g3
    return g3.plan_check


def _par_init(ctx):
    import importlib
    import os
    os.environ['MAKRO_WORKERS'] = '1'
    mod, fn, args = ctx
    _WCTX['accept'] = getattr(importlib.import_module(mod), fn)(*args)
    import makro_v2 as mk
    mk.OUTLINE_CHECK[0] = getattr(_WCTX['accept'], 'outline_check', None)


def _par_attempt(seed, k, need_bays):
    """Worker: attempt (seed, k) of the context's (patched) makro_v2 plus its accept hook - the same steps as
    one iteration of the serial loop in generate."""
    import makro_v2 as mk
    out, why = mk.attempt(seed, k, False, need_bays)
    acc = _WCTX['accept']
    if out is not None and not out['gate_fail'] and acc is not None:
        r = acc(out)
        if r:
            out['gate_fail'] = ['r2: '+r]
            why = out['gate_fail'][0]
    return out, why


def _par_reset():
    ex = _PAR['ex']
    _PAR.update(key=None, ex=None)
    if ex is not None:
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def _pool(ctx, workers):
    if _PAR['key'] != (ctx, workers) or _PAR['ex'] is None:
        _par_reset()
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _PAR['ex'] = ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=_par_init,
                                         initargs=(ctx,))
        _PAR['key'] = (ctx, workers)
    return _PAR['ex']


def _generate_par(seed, max_attempts, need_bays, start, log, ctx, workers):
    import makro_v2 as mk
    from concurrent.futures.process import BrokenProcessPool
    ex = _pool(tuple(ctx), workers)
    log, last = list(log or []), None
    futs, nxt = {}, start
    try:
        for k in range(start, max_attempts):
            while nxt < max_attempts and nxt < k+2*workers:          # look-ahead window, consumed in order
                futs[nxt] = ex.submit(mk._par_attempt, seed, nxt, need_bays)
                nxt += 1
            try:
                out, why = futs.pop(k).result()
            except BrokenProcessPool as e:
                raise _PoolBroken(str(e))
            if out is not None:
                last = out
            log.append(why)
            if out is not None and not out['gate_fail']:
                break
    finally:
        for f in futs.values():
            f.cancel()
    if last is not None:
        last['attempt_log'] = log
    return last


def layout_from_seed(seed):
    """Drop-in shape of island_v16.layout(): dict(land, zone, beaches=[(centre, outward normal)], rng) plus
    plan=the full macro plan (H, massif, rivers, candidates).  NOT wired into run_v16 / build_sinus_viridis_16
    yet (task: build nothing); the next generator step decides how the quilt uses H and the rivers."""
    o = run_seed(seed)
    return dict(land=o['land'], zone=o['zone'], beaches=[(b['c'].copy(), b['n'].copy()) for b in o['bays']],
                rng=np.random.default_rng([seed, 99]), plan=o)


# ================================================================== pictures
def _font(sz):
    from PIL import ImageFont
    for f in ('C:/Windows/Fonts/consola.ttf', 'C:/Windows/Fonts/arial.ttf'):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def panel(H, land, zone, build, river, lines=(), mines=(), rslots=(), harbours=(), size=320, title='', sub=''):
    """Top view: hill shade x colour (sea by depth, building land green, zone brown/grey, high ground
    lighter), rivers blue, harbours yellow squares, mine candidates red triangles, river slots white dots."""
    from PIL import Image, ImageDraw
    n = H.shape[0]
    gz, gx = np.gradient(gf(H, .7))
    sh = np.clip(.75+.9*(-gx*.7-gz*.7)/np.sqrt(1+gx*gx+gz*gz), .35, 1.25)
    col = np.zeros((n, n, 3))
    dep = np.clip(-H/12, 0, 1)[..., None]
    col[:] = (np.array([70, 120, 170])*(1-dep)+np.array([25, 50, 95])*dep)
    hl = np.clip(H/45, 0, 1)[..., None]
    lz = land & zone
    col[lz] = (np.array([128, 104, 76])*(1-hl)+np.array([200, 190, 180])*hl)[lz]
    lp = land & ~zone
    col[lp] = (np.array([150, 150, 95])*(1-hl)+np.array([190, 180, 150])*hl)[lp]
    col[build] = (np.array([96, 150, 70])*(1-hl)+np.array([170, 190, 120])*hl)[build]
    col[land] *= sh[land][:, None]
    col[river] = (60, 140, 230)
    im = Image.fromarray(np.clip(col, 0, 255).astype('u1')).resize((size, size), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    f = size/n
    for L in lines:
        dr.line([(x*f, z*f) for x, z in L[::4, :2]], fill=(40, 110, 230), width=max(1, int(size/300)))
    for x, z, a in harbours:
        r = 5*size/320
        dr.rectangle([x*f-r, z*f-r, x*f+r, z*f+r], fill=(250, 215, 60), outline=(0, 0, 0))
    for x, z, a in mines:
        r = 5*size/320
        dr.polygon([(x*f, z*f-r), (x*f-r, z*f+r*.8), (x*f+r, z*f+r*.8)], fill=(220, 40, 40), outline=(0, 0, 0))
    for x, z, a in rslots:
        r = 3*size/320
        dr.ellipse([x*f-r, z*f-r, x*f+r, z*f+r], fill=(255, 255, 255), outline=(0, 0, 80))
    if title:
        dr.text((4, 2), title, fill=(255, 255, 255), font=_font(int(13*size/320)))
    if sub:
        y = size-4-int(11*size/320)*(sub.count('\n')+1)-2*sub.count('\n')
        dr.multiline_text((4, y), sub, fill=(255, 255, 255), font=_font(int(11*size/320)), spacing=2)
    return im


def seed_panel(o, size=320):
    m = o['metrics']
    sub = (f"Land {m['land']/1000:.0f}k  Bau {m['build_frac']:.2f}  Gip {m['peak']:.0f}m\n"
           f"Massive {m['massifs']}  Fluesse {m['rivers']} ({m['river_len']:.0f})  H {len(o['harbours'])}\n"
           f"Minen {len(o['mines'])}  Flussplaetze {len(o['rslots'])}  Gate {'OK' if not o['gate_fail'] else 'X'}")
    return panel(o['H'], o['land'], o['zone'], o['build'], o['river'], o['lines'], o['mines'], o['rslots'],
                 o['harbours'], size, f"Seed {o['seed']} (Versuch {o['attempt']})", sub)


# ================================================================== sheets
SEEDDIR = OUT/'seeds'
KEEP = ('seed', 'attempt', 'P', 'land', 'zone', 'massif', 'H', 'river', 'lines', 'bays', 'mines', 'rslots',
        'harbours', 'build', 'metrics', 'gate_fail', 'attempt_log', 'T')


R2_VERSION = 1                 # plan selection with generator_v3.plan_check (report r2-quote-tempo)
R2_MAX_ATTEMPTS = 400
XL_CTX = ('makro_v2', 'par_context_xl', ())     # R2b: parallel plan search context


def run_seed(seed, rank=0):
    """rank > 0 (R2 plan fallback): the rank-th accepted plan of the seed - the search continues after the
    plan of rank-1 (cache seed-<n>-r<rank>.pkl); rank 0 is the unchanged first plan below.
    Returns the rank-1 plan itself when no further plan exists (gate_fail stays set on a failed search)."""
    if rank > 0:
        return _run_rank(seed, rank)
    return _run_first(seed)


def _run_rank(seed, rank):
    import pickle
    import os
    import generator_v3 as g3
    f = SEEDDIR/f'seed-{seed}-r{rank}.pkl'
    if f.exists():
        o = pickle.load(open(f, 'rb'))
        if o.get('r2') == R2_VERSION:
            return o
    prev = run_seed(seed, rank-1)
    t0 = time.time()
    if prev.get('gate_fail') or prev.get('attempt') is None or prev['attempt']+1 >= R2_MAX_ATTEMPTS:
        o = dict(prev, gate_fail=list(prev.get('gate_fail') or [])+['r2: no plan of rank %d' % rank])
    else:
        o = generate(seed, R2_MAX_ATTEMPTS, accept=g3.plan_check, need_bays=g3.HARBOUR_BAYS,
                     start=prev['attempt']+1, log=list(prev.get('attempt_log', []))+['r2: rank %d taken' % (rank-1)], ctx=XL_CTX)
        o = {k: o[k] for k in KEEP+('r2_plain',) if k in o}
    o['r2'] = R2_VERSION
    o['rank'] = rank
    o['seconds'] = round(time.time()-t0, 1)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
    pickle.dump(o, open(tmp, 'wb'))
    tmp.replace(f)
    return o


def _run_first(seed):
    """generate(seed) with a pickle cache (work/gen2/seeds/seed-<n>.pkl); returns the reduced plan.
    R2: plans are selected with generator_v3.plan_check (4 harbour bays, enough flat plain).  A cache file from
    before R2 is moved to seeds/pre-r2/ (backup); if its plan passes plan_check it IS the R2 plan (all earlier
    attempts failed the OG gate), otherwise the search resumes after it.  Same seed -> same plan as before."""
    import pickle
    import os
    import generator_v3 as g3
    SEEDDIR.mkdir(parents=True, exist_ok=True)
    f = SEEDDIR/f'seed-{seed}.pkl'
    old = None
    if f.exists():
        o = pickle.load(open(f, 'rb'))
        if o.get('r2') == R2_VERSION:
            return o
        old = o
    t0 = time.time()
    if old is not None and not old.get('gate_fail') and old.get('attempt') is not None:
        why = g3.plan_check(old)
        if why is None:
            o = dict(old, r2=R2_VERSION)
        else:
            o = generate(seed, R2_MAX_ATTEMPTS, accept=g3.plan_check, need_bays=g3.HARBOUR_BAYS,
                         start=old['attempt']+1, log=list(old.get('attempt_log', []))[:-1]+['r2: '+why], ctx=XL_CTX)
    else:
        o = generate(seed, R2_MAX_ATTEMPTS, accept=g3.plan_check, need_bays=g3.HARBOUR_BAYS, ctx=XL_CTX)
    o = {k: o[k] for k in KEEP+('r2_plain',) if k in o}
    o['r2'] = R2_VERSION
    o['seconds'] = round(time.time()-t0+(old.get('seconds', 0) if old is not None else 0), 1)
    if old is not None:
        bak = SEEDDIR/'pre-r2'
        bak.mkdir(exist_ok=True)
        if not (bak/f.name).exists():
            f.replace(bak/f.name)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
    pickle.dump(o, open(tmp, 'wb'))
    tmp.replace(f)
    return o


def og_panel(name, slots, m, size=320):
    d = og_island(name, slots)
    build = d['land'] & ~d['zone'] & (d['slope'] <= .24)
    short = name.replace('roman_island_', '').replace('extralarge', 'XL').replace('large', 'L')
    sub = (f"Land {m['land']/1000:.0f}k  Bau {m['build_frac']:.2f}  Gip {m['peak']:.0f}m\n"
           f"Massive {m['massifs']}  Fluesse {m['rivers']} ({m['river_len']:.0f})  H {m['harbour_bays']}\n"
           f"Minen {m['mines']}  Flussplaetze {m['river_slots']}")
    return panel(d['th'], d['land'], d['zone'], build, d['river'], d['lines'], d['mines'], d['rivslots'], (),
                 size, 'OG '+short, sub)


def _legend(dr, x, y, f):
    items = [((96, 150, 70), 'Bauland (Steigung <= 24 %)'), ((150, 150, 95), 'flach, nicht Bau'),
             ((128, 104, 76), 'Zone (Area 1: Massive + Klippenrand)'), ((60, 140, 230), 'Fluss'),
             ((250, 215, 60), 'Hafenbucht'), ((220, 40, 40), 'Minen-Kandidat'), ((255, 255, 255), 'Flussplatz-Kandidat')]
    for c, t in items:
        dr.rectangle([x, y+3, x+14, y+17], fill=c, outline=(0, 0, 0))
        dr.text((x+20, y), t, fill=(230, 230, 230), font=f)
        x += 30+int(dr.textlength(t, font=f))


def metric_sheet(og, gen, G, path):
    """One row per gated metric: OG gate interval (grey bar), the 12 OG values (black ticks), the generated
    seeds (green = inside, red = outside)."""
    from PIL import Image, ImageDraw
    keys = [k for k in G]
    W, rh, x0, x1 = 1500, 24, 230, 1360
    im = Image.new('RGB', (W, 70+rh*len(keys)), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    f, fb = _font(14), _font(18)
    dr.text((10, 10), 'Generator 2 - Metriken: OG-Gate (grau), 12 OG-Inseln (schwarz), Seeds (gruen = im Gate, rot = ausserhalb)',
            fill=(0, 0, 0), font=fb)
    for r, k in enumerate(keys):
        y = 50+r*rh
        ov = [m[k] for m in og.values() if k in m]
        gv = [m[k] for m in gen if k in m]
        lo, hi = G[k]
        vals = ov+gv+[lo, min(hi, max(ov+gv)*1.05 if hi > 50 else hi)]
        a, b = min(vals), max(vals)
        pad = (b-a)*.06+1e-9
        a, b = a-pad, b+pad
        X = lambda v: x0+(x1-x0)*(min(v, b)-a)/(b-a)
        if r % 2 == 0:
            dr.rectangle([0, y, W, y+rh], fill=(238, 238, 238))
        dr.text((10, y+4), k, fill=(0, 0, 0), font=f)
        dr.rectangle([X(lo), y+7, X(min(hi, b)), y+rh-7], fill=(185, 185, 185))
        for v in ov:
            dr.line([X(v), y+3, X(v), y+rh-3], fill=(0, 0, 0), width=2)
        for v in gv:
            ok = lo-1e-9 <= v <= hi+1e-9
            dr.ellipse([X(v)-4, y+rh/2-4, X(v)+4, y+rh/2+4], fill=(40, 170, 60) if ok else (220, 30, 30))
        dr.text((x1+12, y+4), f'[{lo:.3g} .. {hi:.3g}]', fill=(60, 60, 60), font=f)
    im.save(path)


def sheet(seeds, dest=None, workers=6):
    from PIL import Image, ImageDraw
    from multiprocessing import Pool
    todo = [s for s in seeds if not (SEEDDIR/f'seed-{s}.pkl').exists()]
    if todo:
        with Pool(min(workers, len(todo))) as pool:
            for o in pool.imap_unordered(run_seed, todo):
                print(f"seed {o['seed']}: attempt {o['attempt']} fail={o['gate_fail']} {o['seconds']}s", flush=True)
    res = [run_seed(s) for s in seeds]
    dest = Path(dest) if dest else OUT
    dest.mkdir(parents=True, exist_ok=True)
    G = gates()
    og = json.load(open(OUT/'og-stats.json'))
    sz, cols = 360, 5
    rows = (len(res)+cols-1)//cols
    im = Image.new('RGB', (sz*cols, 64+sz*rows), (20, 24, 32))
    dr = ImageDraw.Draw(im)
    npass = sum(not o['gate_fail'] for o in res)
    dr.text((8, 6), f'Generator 2 (makro_v2.py): {len(res)} Seeds, Grobstruktur XL - {npass}/{len(res)} bestehen alle OG-Gates',
            fill=(255, 255, 255), font=_font(20))
    _legend(dr, 8, 36, _font(14))
    for i, o in enumerate(res):
        im.paste(seed_panel(o, sz), ((i % cols)*sz, 64+(i//cols)*sz))
    im.save(dest/'2-makro-seeds.png')
    slots = json.load(open(OUT/'og-slots.json'))
    im = Image.new('RGB', (sz*4, 64+sz*3), (20, 24, 32))
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), 'OG-Vergleich: die 12 roemischen OG-Inseln, gleiche Darstellung und gleiche Metriken wie die Seeds',
            fill=(255, 255, 255), font=_font(20))
    _legend(dr, 8, 36, _font(14))
    for i, name in enumerate(ogdata.NAMES):
        im.paste(og_panel(name, slots[name], og[name], sz), ((i % 4)*sz, 64+(i//4)*sz))
    im.save(dest/'2-makro-og.png')
    metric_sheet(og, [o['metrics'] for o in res], G, dest/'2-makro-metriken.png')
    table = dict(gates=G, seeds={str(o['seed']): dict(attempt=o['attempt'], gate_fail=o['gate_fail'], metrics=o['metrics'],
                                                       seconds=o.get('seconds'), attempt_log=o.get('attempt_log'),
                                                       params={k: v for k, v in o['P'].items() if k != 'mouths'})
                                 for o in res})
    json.dump(table, open(dest/'2-makro-seeds.json', 'w'), indent=1, default=float)
    return res


# ================================================================== CLI
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'og'
    if cmd == 'og':
        og_stats()
    elif cmd == 'seed':
        o = generate(int(sys.argv[2]), verbose=True)
        print(json.dumps(o['metrics']), o['attempt_log'])
        seed_panel(o, 640).save(OUT/f'seed-{o["seed"]}.png')
    elif cmd == 'sheet':
        rng_ = sys.argv[2] if len(sys.argv) > 2 else '1-20'
        a_, b_ = map(int, rng_.split('-'))
        sheet(list(range(a_, b_+1)), sys.argv[3] if len(sys.argv) > 3 else None)
