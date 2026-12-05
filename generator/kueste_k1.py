"""K1: coast profile like the OG islands (scree / sand foot, beach, light shallow-water strip, varying cliffs).

the tester's comparison 18.11.2026 (docs/ai/feedback/2026-11-18-kueste: og.png / gen.png):
  OG   rock faces end on a scree / sand foot, in front of it a light shallow-water strip, then the deep;
       the edge is irregular (coves, spurs, rocks in the water) and the cliff height changes.
  gen  one continuous rock wall of the same height falls vertically into deep water - no foot, no shelf.

Part 1 - measurement on the EXPORTED island (heights, materials, props as the game reads them), the same code
for the OG Latium islands and for generated islands (reference work/k1/og-k1.json):

    python kueste_k1.py og                       OG reference (all decoded roman Latium pool islands XL/L/M/S)
    python kueste_k1.py seed <a7m> [...]         gate values of exported islands
    python kueste_k1.py dry <terrain.pkl>        apply() on a finished terrain pickle (offline check, not saved)

Part 2 - the fix (`apply`, ONE exchangeable call in run_v16.detail, after the coast / bay / shore stages and
before the OG slot sites; no change to the macro plan or the slot logic):
    every coast sample outside the harbour bays and river mouths gets a profile class along the coast
    (seeded runs, soft transitions): 'saum' rock coast with scree/sand foot, 'strand' low beach coast,
    'flach' cliff with a shallow shelf.  The OG cross sections of that class (profile library cut from the OG
    islands, relative to their waterline) give foot width / foot heights, shelf heights and the cliff height
    factor; our cliff is moved inland behind the foot (only lowered, never raised), the sea in front gets the OG
    shelf, the foot gets OG foot materials (sand / scree), small OG rock stacks stand in the shallow strip.
"""
import json
import math
import os
import pickle
import struct
import sys
import time
from pathlib import Path

import ogdata                  # noqa: F401  first: python-packages / native_io on sys.path
import numpy as np
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter1d, map_coordinates, label,
                           binary_dilation, gaussian_filter as gf, uniform_filter1d)

BASE = Path(__file__).resolve().parent
WORK = BASE/'work/k1'
OG_REF = WORK/'og-k1.6.json'           # V3: k1.6 reference (adds the outer-platform keys; og-k1.json = k1.3 stays)
VERSION = 'k1.6'                       # apply() + measurement version (gate rows / karte_r5 cache)
REF_VERSION = 'k1.6'                   # measurement version of the OG reference (og-k1.6.json)
LIB_VERSION = 'k1.1'                   # profile library (lib-k1.1.pkl, cut from the OG islands)
R = np.arange(-16, 20.01, .5)          # distances to the waterline crossing along the inward normal (tiles)
SAUM_H = 1.5                           # m: the foot ends where the ground first rises above this
DEEP = 1.2                             # m: depth where the light shallow strip ends (OG 5-9.5 tiles, gen 2-2.5)
CLIFF_TOP = 4.0                        # m: highest point 0-10 tiles inland above this = cliff coast sample
WIN = 40                               # tiles: window for the along-coast cliff height variation
ROCK_IDS = (2, 14, 15, 17, 9)
SAND_IDS = (7, 11, 6, 3, 19)
R3_DECODED = BASE/'work/r3/decoded'
R3_OG = BASE/'work/r3/og'


def _k(d):
    return int(np.argmin(np.abs(R-d)))


# ------------------------------------------------------------------ scenes
def scene(spec):
    """Exported island (a7m path) or OG island ('og:name'); materials from the embedded MaterialIDs2/Alphas2
    (same resolution for OG and generated islands)."""
    import annoscene
    from native_io import db
    if spec.startswith('og:'):
        name = spec[3:]
        d = ogdata.DECODED/name
        if not d.is_dir():
            d = R3_DECODED/name
        game = db.parse((d/'gamedata.data').read_bytes())
        render = db.parse((d/'rd3d.data').read_bytes())
        return annoscene.Scene(game, render, None, 'embedded', name)
    import rda_writer
    a7m = Path(spec)
    pay = rda_writer.read_rda(a7m.read_bytes())
    game, render = db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data'])
    return annoscene.Scene(game, render, None, 'embedded', a7m.parent.name)


def coverage(sc, mats):
    """Lerp-over coverage of a material set per tile (n x n)."""
    n = sc.n
    a = np.asarray(sc.alpha)
    i = np.asarray(sc.ids)
    res = max(i.shape[0], n)                      # level 0: ids 4/tile, alpha 8/tile; embedded: ids 1/2, alpha 1/tile
    if a.shape[0] > res:
        a = a[::a.shape[0]//res, ::a.shape[0]//res]
    elif a.shape[0] < res:
        a = a.repeat(res//a.shape[0], 0).repeat(res//a.shape[0], 1)
    if i.shape[0] < res:
        i = i.repeat(res//i.shape[0], 0).repeat(res//i.shape[0], 1)
    cov = np.zeros((res, res), np.float32)
    for layer in range(6):
        al = (((a >> (5*layer)) & 31)/31).astype(np.float32)
        m = (i >> (5*layer)) & 31
        cov = cov*(1-al)+np.isin(m, mats)*al
    if res > n:
        f = res//n
        cov = cov[:n*f, :n*f].reshape(n, f, n, f).mean((1, 3))
    return cov


# ------------------------------------------------------------------ cross sections
EDGE_NEAREST = False   # N4: kontinent_r4 sets it - the K window border is no island border (the continent goes on)


def sections(h, river=None, step=2, inside=True):
    """Coast cross sections of the main land: P (x, z tiles), Nn (inward normal), d0 (waterline crossing along
    the normal), hs (heights at R from the crossing), ok (valid sample)."""
    from coast_og import shoreline
    P, T, Nn = shoreline(h)
    P, T, Nn = P[::step], T[::step], Nn[::step]          # STEP .5 -> step 2 = one sample per tile
    D = np.arange(-8, 8.01, .25)
    ray = P[:, None, :]+D[None, :, None]*Nn[:, None, :]
    hr = map_coordinates(h, [2*ray[..., 1], 2*ray[..., 0]], order=1, mode='nearest')
    up = (hr[:, :-1] < 0) & (hr[:, 1:] >= 0)
    d0 = np.full(len(P), np.nan)
    for i in range(len(P)):
        j = np.flatnonzero(up[i])
        if len(j):
            k = j[np.argmin(np.abs(D[j]))]
            a, b = hr[i, k], hr[i, k+1]
            d0[i] = D[k]+.25*(-a)/(b-a+1e-9)
    ok = np.isfinite(d0)
    d0 = np.where(ok, d0, 0.)
    src = P[:, None, :]+(d0[:, None]+R[None, :])[..., None]*Nn[:, None, :]
    hs = map_coordinates(h, [2*src[..., 1], 2*src[..., 0]], order=1, mode='nearest')
    n = (h.shape[0]-1)//2
    if inside:
        ok &= np.all((src > 2) & (src < n-2), axis=(1, 2))
    else:                      # N4 (K): rays past the window border read the border value (mode 'nearest')
        ok &= np.all((P > 2) & (P < n-2), axis=1)
    if river is not None and river.any():
        rd = edt(~river)
        rp = map_coordinates(rd.astype(np.float32), [P[:, 1], P[:, 0]], order=0, mode='nearest')
        ok &= rp > 8
    return dict(P=P, T=T, Nn=Nn, d0=d0, hs=hs, src=src, ok=ok)


def profile_values(hs):
    """Per cross section: foot width, shelf width, cliff top, wall-into-deep flag."""
    land = R > 0
    top = hs[:, (R >= 0) & (R <= 10)].max(1)
    above = (hs > SAUM_H) & land[None, :]
    saum = np.where(above.any(1), R[np.argmax(above, 1)], R[-1])
    sea = R < 0
    deep = (hs < -DEEP) & sea[None, :]
    # nearest deep sample seaward of the waterline (largest R < 0 with h < -DEEP)
    last = np.where(deep.any(1), R[len(R)-1-np.argmax(deep[:, ::-1], 1)], R[0])
    shelf = -last
    wall = (hs[:, _k(2)] > 3.) & (hs[:, _k(-2)] < -1.)           # >3 m 2 tiles inland, >1 m deep 2 tiles out
    return dict(top=top, saum=saum, shelf=shelf, wall=wall)


def window_std(top, cliff, win):
    """Median over along-coast windows (win samples, closed coast) of the std of the cliff top height."""
    n = len(top)
    if n < win or cliff.sum() < win//2:
        return None
    vals = []
    for s in range(0, n, max(win//4, 1)):
        idx = (np.arange(win)+s) % n
        c = cliff[idx]
        if c.mean() >= .6:
            vals.append(float(np.std(top[idx][c])))
    return round(float(np.median(vals)), 3) if vals else None


def islets(sc, coast_len):
    """Rocks in the water: rock / cliff props standing in water within 14 tiles of the coast plus small terrain
    stacks (land components of 1-80 half-tile cells off the main land), per 100 tiles of coastline."""
    h = sc.h
    n = sc.n
    land = h > 0
    lab, nl = label(land)
    if nl == 0:
        return 0., 0, 0
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    main = np.argmax(cnt)
    dmain = edt(lab != main)*.5
    small = [k for k in range(1, nl+1) if k != main and cnt[k] <= 80]
    stacks = 0
    if small:
        cz = np.array([np.argwhere(lab == k)[0] for k in small])
        stacks = int((dmain[cz[:, 0], cz[:, 1]] <= 14).sum())
    props = 0
    for name, pos, _, _ in sc.props:
        nm = name.lower()
        if '/rocks/' not in nm and 'roman_cliff' not in nm:
            continue
        x, z = pos[0], pos[2]
        if not (1 <= x < n-1 and 1 <= z < n-1):
            continue
        g = h[int(2*z), int(2*x)]
        if g < -.2 and dmain[int(2*z), int(2*x)] <= 14:
            props += 1
    return round(100.*(props+stacks)/max(coast_len, 1.), 3), props, stacks


def mat_scene(spec):
    """k1.3: level-0 material maps (the terrain texture the game renders up close) for the foot / face material
    rows.  OG: embedded maps ~ level 0 (XL04 foot sand .622 / .632, L02 .429 / .499); exported islands: the
    embedded MaterialIDs2 / Alphas2 are the 3rd downsample of build_sinus_viridis_16.downsample (weights of covered
    layers count), XL-0003 k1.2: embedded .16 vs level 0 .76 - so the embedded maps do not show the foot."""
    import annoscene
    try:
        if spec.startswith('og:'):
            return annoscene.og(spec[3:], 0)
        return annoscene.exported(spec, 0)
    except Exception:                          # noqa: BLE001  (no level-0 maps: embedded, recorded in mat_level)
        return None


def measure(spec):
    return measure_scene(scene(spec), mat_scene(spec))


def measure_scene(sc, msc=None):
    n = sc.n
    h = sc.h
    river = sc.river_grid.astype(bool) if sc.river_grid is not None else None
    S = sections(h, river)
    hs, ok = S['hs'], S['ok']
    v = profile_values(hs)
    ms = msc if msc is not None else sc
    sand = coverage(ms, SAND_IDS)
    rock = coverage(ms, ROCK_IDS)
    src = S['src']

    def cov_at(c, r0, r1):
        sel = (R >= r0) & (R <= r1)
        q = src[:, sel]*(c.shape[0]/n)                 # cells per tile (embedded 1, level 0 4)
        return map_coordinates(c, [q[..., 1]-.5, q[..., 0]-.5], order=1, mode='nearest').mean(1)
    foot_sand = cov_at(sand, .25, 2.)
    face_rock = cov_at(rock, 2.5, 7.)
    cliff = ok & (v['top'] > CLIFF_TOP)
    m = ok
    res = dict(name=sc.name, version=VERSION, coast_tiles=int(ok.sum()), cliff_tiles=int(cliff.sum()),
               mat_level=0 if msc is not None else 'embedded')
    if ok.sum() < 50:
        return res
    q = lambda a, p: round(float(np.percentile(a, p)), 3)
    res.update(
        k1_saum_p50=q(v['saum'][cliff], 50) if cliff.sum() else None,      # foot width at the cliff coast (tiles)
        k1_saum_lt1_share=round(float((v['saum'][cliff] < 1.).mean()), 3) if cliff.sum() else None,
        k1_shelf_p50=q(v['shelf'][m], 50),                                  # light shallow strip to -1.2 m (tiles)
        k1_shelf_cliff_p50=q(v['shelf'][cliff], 50) if cliff.sum() else None,
        k1_wall_deep_share=round(float(v['wall'][m].mean()), 3),            # wall straight into deep water
        # V3 (k1.6): what the low in-game camera sees - is the water still light 12 tiles out, how deep at 16?
        # (OG: broad irregular platform -1..-2 m; gen k1.5: 8-tile ribbon at -0.7 m, then -2.3 m at 12, -4 m at 16)
        k1_shallow12_share=round(float((hs[m, _k(-12)] > -DEEP).mean()), 3),
        k1_shallow16_share=round(float((hs[m, _k(-16)] > -DEEP).mean()), 3),
        k1_depth12_p50=q(hs[m, _k(-12)], 50),
        k1_depth16_p50=q(hs[m, _k(-16)], 50),
        k1_cliff_h_std40=window_std(np.where(ok, v['top'], 0.), cliff, WIN),
        k1_cliff_top_p10=q(v['top'][cliff], 10) if cliff.sum() else None,
        k1_cliff_top_p50=q(v['top'][cliff], 50) if cliff.sum() else None,
        k1_cliff_top_p90=q(v['top'][cliff], 90) if cliff.sum() else None,
        k1_cliff_share=round(float(cliff.sum()/ok.sum()), 3),
        k1_saum_std40=window_std(np.where(ok, v['saum'], 0.), cliff, WIN),   # foot width changes along the coast
        k1_foot_h2_p50=q(hs[cliff, _k(2)], 50) if cliff.sum() else None,
        k1_foot_sand_share=round(float((foot_sand[cliff] >= .35).mean()), 3) if cliff.sum() else None,
        k1_face_rock_share=round(float((face_rock[cliff] >= .35).mean()), 3) if cliff.sum() else None,
    )
    res['k1_rocks_water_per_100'], res['rock_props_water'], res['rock_stacks'] = islets(sc, float(ok.sum()))
    # median cross section (cliff samples) for the report
    if cliff.sum():
        res['profile_cliff_p50'] = [round(float(x), 2) for x in np.median(hs[cliff], 0)[::4]]
    res['profile_r'] = [float(x) for x in R[::4]]
    return res


# ------------------------------------------------------------------ OG reference and gate
def og_names():
    names = [n for n in ogdata.NAMES if n.startswith('roman_island')]
    if R3_DECODED.is_dir():
        names += sorted(p.name for p in R3_DECODED.iterdir() if p.name.startswith('roman_island') and p.name not in names)
    return names


def og_reference(force=False):
    if OG_REF.exists() and not force:
        ref = json.loads(OG_REF.read_text())
        if ref.get('_version') == REF_VERSION:
            return ref
    ref = {'_version': REF_VERSION}
    for name in og_names():
        try:
            ref[name] = measure('og:'+name)
        except Exception as e:                  # noqa: BLE001 - report and continue
            ref[name] = dict(error=repr(e))
        print(name, {k: v for k, v in ref[name].items() if not isinstance(v, (list, dict))}, flush=True)
    OG_REF.parent.mkdir(parents=True, exist_ok=True)
    OG_REF.write_text(json.dumps(ref, indent=1))
    return ref


GATE_KEYS = ('k1_saum_p50', 'k1_saum_lt1_share', 'k1_shelf_p50', 'k1_wall_deep_share', 'k1_saum_std40', 'k1_cliff_h_std40',
             'k1_foot_sand_share', 'k1_rocks_water_per_100', 'k1_shallow12_share', 'k1_depth16_p50')


def gate_limits():
    """K1 gate (report k1-kueste), limits from the OG Latium islands XL/L (the classes the gate runs on;
    M/S OG values are in og-k1.json for the spans):
      k1_saum_p50              >= OG min    foot width (scree / sand) at the cliff coast
      k1_saum_lt1_share        <= OG max    share of the cliff coast without a foot (< 1 tile)
      k1_shelf_p50             >= OG min    light shallow strip in front of the coast (to 2.5 m depth)
      k1_wall_deep_share       <= OG max    wall straight into deep water
      k1_saum_std40            >= OG min    foot width changes along the coast (40-tile windows)
      k1_cliff_h_std40         >= OG min    cliff height changes along the coast (40-tile windows)
      k1_foot_sand_share       >= OG min    rock -> sand / scree -> water material sequence at the cliff foot
      k1_rocks_water_per_100   >= OG min    rocks / stacks in the water
      k1_shallow12_share       >= OG min    V3: share of the coast still shallower than 1.2 m 12 tiles out (broad platform)
      k1_depth16_p50           >= OG min    V3: median depth 16 tiles out not deeper than the deepest OG (no ribbon + drop)"""
    ref = og_reference()
    og = [v for k, v in ref.items() if not k.startswith('_') and 'error' not in v
          and ('extralarge' in k or 'large' in k)]
    col = lambda key: [r[key] for r in og if r.get(key) is not None]
    return {
        'k1_saum_p50': ('>=', round(min(col('k1_saum_p50')), 3)),
        'k1_saum_lt1_share': ('<=', round(max(col('k1_saum_lt1_share')), 3)),
        'k1_shelf_p50': ('>=', round(min(col('k1_shelf_p50')), 3)),
        'k1_wall_deep_share': ('<=', round(max(col('k1_wall_deep_share')), 3)),
        'k1_saum_std40': ('>=', round(min(col('k1_saum_std40')), 3)),
        'k1_cliff_h_std40': ('>=', round(min(col('k1_cliff_h_std40')), 3)),
        'k1_foot_sand_share': ('>=', round(min(col('k1_foot_sand_share')), 3)),
        'k1_rocks_water_per_100': ('>=', round(min(col('k1_rocks_water_per_100')), 3)),
        'k1_shallow12_share': ('>=', round(min(col('k1_shallow12_share')), 3)),
        'k1_depth16_p50': ('>=', round(min(col('k1_depth16_p50')), 3)),
    }


GATED = ('XL', 'L')                  # limits from the OG XL / L islands; other classes: values recorded, not gated


def gate_values(a7m, size='XL'):
    """K1 gate values of an exported island (generator_v3.gate / groessen_r3.gate).  Sizes outside GATED only get
    the 'k1' detail (not gated: their OG spans are in og-k1.json, no rebuilt series yet)."""
    try:
        m = measure(str(a7m))
    except Exception as e:                       # noqa: BLE001  (a crash fails the gate)
        return dict(k1_version=VERSION, k1_error=repr(e), k1_shelf_p50=-1.) if size in GATED else dict(k1_error=repr(e))
    v = {k: m.get(k) for k in GATE_KEYS} if size in GATED else {}
    v['k1_version'] = VERSION
    v['k1'] = {k: x for k, x in m.items() if k not in GATE_KEYS or size not in GATED}
    return v


def check(vals, lim=None):
    lim = lim or gate_limits()
    bad = []
    for k, (op, x) in lim.items():
        y = vals.get(k)
        if y is None:
            continue
        if not {'>=': y >= x, '<=': y <= x}[op]:
            bad.append(k)
    return bad


# ================================================================== part 2: the fix (run_v16.detail -> apply)
K1 = {'on': os.environ.get('GENERATOR_K1', '1') != '0'}       # switch (default on); GENERATOR_K1=0 = pre-K1 coast
LIB = WORK/f'lib-{LIB_VERSION}.pkl'
CLASSES = ('saum', 'strand', 'flach')
SEA_FULL, SEA_END = -9., -14.         # sea side: OG shelf at full weight to 9 tiles out, faded out at 14 tiles
LAND_FULL, LAND_END = 7., 11.         # land side, counted from the moved cliff foot
SHIFT_MAX = 4.5                       # tiles the cliff foot may move inland (only lowering)
ROCK_KEEP = ('roman_rock_05', 'roman_rock_06', 'roman_rock_07')   # k1.4: small OG sea rocks only - roman_cliff_01_*
ROCK_SCALE_MAX = 1.9                  # (whole cliff models) and roman_rock_02 (~10 m pillars) stood as huge blocks
ROCK_TARGET = 1.                      # OG rocks in the water per 100 coast tiles (V3: .6 -> 1.0 = OG XL/L median of k1_rocks_water_per_100 .99)


def _instances(name):
    """OG prop instances with raw Scale / Color bytes (like build_sinus_viridis_16.instances_of)."""
    from native_io import db, attributes, element
    r = db.parse((ogdata.DECODED/name/'rd3d.data').read_bytes())
    names = [b.decode('utf-16le') for _, n, b, s in attributes(r) if n == '32768' and s[-1:] == ('FileNames',)]
    rec, cur = [], {}
    lo, hi = element(r, 'Instances')
    for kind, tag, b in r.nodes[lo+1:hi]:
        if kind == 'attr':
            cur[r.attrs.get(tag)] = b
        elif kind == 'close' and cur:
            rec.append((names[struct.unpack('<I', cur['Index'])[0]], struct.unpack('<fff', cur['Position']),
                        struct.unpack('<ffff', cur['Rotation']), cur['Scale'], cur['Color']))
            cur = {}
    return rec


def classify(v, foot_sand):
    """Profile class per OG cross section (-1 = none)."""
    top, saum, shelf = v['top'], v['saum'], v['shelf']
    c = np.full(len(top), -1)
    c[(top > 4) & (saum >= 1.5) & (saum <= 4.5) & (shelf >= 4) & (foot_sand >= .3)] = 0          # saum
    c[(top > 2.5) & (saum > 4.5) & (saum <= 9) & (shelf >= 4) & (foot_sand >= .3)] = 1           # strand
    c[(top > 4) & (saum < 1.5) & (shelf >= 5)] = 2                                               # flach
    return c


def library(isl):
    """OG cross-section runs per class (0.5-tile spacing, >= 12 tiles long) + OG rocks standing in their water."""
    if LIB.exists():
        lib = pickle.loads(LIB.read_bytes())
        if lib.get('names') == [I.name for I in isl]:
            return lib
    from scipy.spatial import cKDTree
    from coast_v111 import sand_cover
    runs = {c: [] for c in range(len(CLASSES))}
    for k, I in enumerate(isl):
        S = sections(I.h, None, step=1)
        v = profile_values(S['hs'])
        rd = map_coordinates(I.rdist.astype(np.float32), [S['P'][:, 1], S['P'][:, 0]], order=0, mode='nearest')
        cov = sand_cover(I)
        sel = (R >= .25) & (R <= 2.)
        q = S['src'][:, sel]
        foot_sand = map_coordinates(cov, [q[..., 1]-.5, q[..., 0]-.5], order=1, mode='nearest').mean(1)
        cls = np.where(S['ok'] & (rd > 10), classify(v, foot_sand), -1)
        # rocks in the water near this coast, in coast coordinates (sample j, offset along normal r, along tangent t)
        tree = cKDTree(S['P'])
        rocks = []
        for fn, pos, rot, scale, color in _instances(I.name):
            if '/rocks/' not in fn.lower():
                continue
            x, y, z = pos
            g = float(map_coordinates(I.h, [[2*z], [2*x]], order=1)[0])
            if g > -.2:
                continue
            dist, j = tree.query([x, z])
            if dist > 14:
                continue
            rr = float(np.dot([x-S['P'][j, 0], z-S['P'][j, 1]], S['Nn'][j])-S['d0'][j])
            tt = float(np.dot([x-S['P'][j, 0], z-S['P'][j, 1]], S['T'][j]))
            if -12 <= rr <= -.5:
                rocks.append((int(j), rr, tt, float(y-g), fn, rot, scale, color))
        rj = np.array([r[0] for r in rocks]) if rocks else np.zeros(0, int)
        for c in range(len(CLASSES)):
            m = gaussian_filter1d((cls == c).astype(float), 3, mode='wrap') > .7
            lab, nl = label(m)
            for L in range(1, nl+1):
                idx = np.flatnonzero(lab == L)
                if len(idx) < 24:
                    continue
                j0, j1 = idx[0], idx[-1]
                rk = [r for r, jx in zip(rocks, rj) if j0 <= jx <= j1]
                runs[c].append(dict(k=k, j0=int(j0), P=S['P'][idx], T=S['T'][idx], Nn=S['Nn'][idx], d0=S['d0'][idx],
                                    hs=S['hs'][idx].astype(np.float32), saum=v['saum'][idx], top=v['top'][idx],
                                    rocks=[(r[0]-j0,)+r[1:] for r in rk]))
        print('k1 library', I.name, {CLASSES[c]: len([r for r in runs[c] if r['k'] == k]) for c in runs},
              'rocks', len(rocks), flush=True)
    lib = dict(names=[I.name for I in isl], runs=runs)
    LIB.parent.mkdir(parents=True, exist_ok=True)
    LIB.write_bytes(pickle.dumps(lib))
    return lib


def _plan(rng, M, want, top, lib, thin_foot_weight=1.):
    """Profile class runs along our coast and the OG run copied into each: per sample (class, run id, index)."""
    cls = np.full(M, -1); rid = np.full(M, -1); jj = np.full(M, -1)
    runs = lib['runs']
    flat = [(c, n) for c in runs for n in range(len(runs[c]))]
    fidx = {f: k for k, f in enumerate(flat)}
    i = 0
    prev = -1
    while i < M:
        L = int(rng.integers(16, 60))                     # k1.2: 8-30 tiles per class run (k1.1: 15-45, foot var < OG)
        seg = np.arange(i, min(i+L, M))
        i += L
        if not want[seg].any():
            continue
        tmean = float(np.median(top[seg]))
        p = np.array([.55, .15, .30]) if tmean >= 4 else np.array([.25, .45, .30])
        if thin_foot_weight != 1.:
            p[2] *= thin_foot_weight
            p /= p.sum()
        if prev >= 0 and runs[prev] and p.sum() > p[prev]:
            p = p.copy(); p[prev] = 0.; p /= p.sum()       # k1.5: next run never the same class (foot width varies)
        c = int(rng.choice(3, p=p))
        if not runs[c]:
            c = next(k for k in range(3) if runs[k])
        cand = runs[c]
        tops = np.array([np.median(r['top']) for r in cand])
        pos = 0
        while pos < len(seg):
            score = np.abs(tops-tmean)+rng.uniform(0, 3, len(cand))
            r = int(np.argmin(score))
            n = len(cand[r]['saum'])
            take = min(n, len(seg)-pos)
            off = int(rng.integers(0, n-take+1))
            s = seg[pos:pos+take]
            cls[s] = c; rid[s] = fidx[(c, r)]; jj[s] = off+np.arange(take)
            pos += take
        prev = c
    return cls, rid, jj, flat


def _locate(P, T, Nn, d0, xs, zs):
    """Grid points -> (nearest coast sample, fractional sample, offset to the waterline along the normal, lateral)."""
    from scipy.spatial import cKDTree
    M = len(P)
    _, i = cKDTree(P).query(np.column_stack([xs, zs]))
    dx, dz = xs-P[i, 0], zs-P[i, 1]
    lat = dx*T[i, 0]+dz*T[i, 1]
    rr = dx*Nn[i, 0]+dz*Nn[i, 1]-d0[i]
    step = float(np.median(np.hypot(*np.diff(P, axis=0).T)))
    fi = (i+lat/step) % M
    return i, fi, rr, lat


def _lerp(A, fi):
    M = len(A)
    i0 = np.floor(fi).astype(int) % M
    a = fi-np.floor(fi)
    a = a.reshape(a.shape+(1,)*(A.ndim-1))
    return A[i0]*(1-a)+A[(i0+1) % M]*a


def _at_r(H, rr):
    """Row-wise linear interpolation of profiles H (cells x len(R)) at offsets rr."""
    x = np.clip((rr-R[0])/.5, 0, len(R)-1.001)
    k = np.floor(x).astype(int)
    a = x-k
    rows = np.arange(len(rr))
    return H[rows, k]*(1-a)+H[rows, k+1]*a


def _band_cells(band, S2):
    f = S2/band.shape[0]
    if f >= 1:
        b = band.repeat(int(round(f)), 0).repeat(int(round(f)), 1)
    else:
        b = band[::int(round(1/f)), ::int(round(1/f))]
    return b[:S2, :S2]


def _noise(rng, S2):
    nz = gf(rng.standard_normal((S2//4+1, S2//4+1)).astype(np.float32), 1.5, mode='wrap')
    nz /= nz.std()+1e-9
    return nz.repeat(4, 0).repeat(4, 1)[:S2, :S2]


def _small_rock(fn, scale):
    nm = fn.lower().replace(chr(92), '/').rsplit('/', 1)[-1]
    s = struct.unpack('<f', bytes(scale[:4]))[0] if isinstance(scale, (bytes, bytearray)) and len(scale) >= 4 else 1.
    return nm.startswith(ROCK_KEEP) and s <= ROCK_SCALE_MAX


def _rock(P, T, Nn, d0, ogNn, rr, tt, dy, fn, rot, scale, color):
    X, Z = P+(d0+rr)*Nn+tt*T
    yaw = math.atan2(Nn[0], Nn[1])-math.atan2(ogNn[0], ogNn[1])
    a = (0., math.sin(yaw/2), 0., math.cos(yaw/2))
    b = rot
    q = (a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1], a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],
         a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3], a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2])
    return (fn, float(X), float(Z), float(dy), q, scale, color)


def _smooth_noise(rng, S, cell):
    """Smooth noise (std 1) on an S x S grid with blobs of about `cell` grid cells (bilinear, no block edges)."""
    m = S//cell+3
    g = gf(rng.standard_normal((m, m)).astype(np.float32), 1., mode='wrap')
    g /= g.std()+1e-9
    q = np.arange(S, dtype=np.float32)/cell+1
    return map_coordinates(g, np.meshgrid(q, q, indexing='ij'), order=1, mode='wrap')


MAT_SEA = -5.                          # tiles: seaward end of the copied OG materials (ragged +-MAT_RAG); k1.2 test: -10 -> 16.8 shallow seams, -7 -> 11.1, -5 -> 5.7 (XL-0003, OG max 11.3)
MAT_RAG = 2.
JOINT_JIT = 2.5                        # tiles: along-coast jitter of the OG piece joints


def _copy_mats(out, isl, band, P, T, Nn, d0, W, foot_end, shift, ogk, ogP, ogT, ogN, ogd0, step, seed):
    ids_o, alp_o, grt_o = np.asarray(out['ids']), np.asarray(out['alpha']), np.asarray(out['grit'])
    S4 = ids_o.shape[0]
    n = S4//4
    fa, fg = alp_o.shape[0]//S4, S4//grt_o.shape[0]           # alpha 2 x 2 per id cell, grit 1 per 2 x 2 id cells
    per = S4/n
    M = len(P)
    zq, xq = np.nonzero(_band_cells(band, S4))
    xs2, zs2 = (xq+.5)/per, (zq+.5)/per
    i2, fi2, rr2, lat2 = _locate(P, T, Nn, d0, xs2, zs2)
    nz1 = _smooth_noise(np.random.default_rng([int(seed) % (2**32), 1302]), S4, 6)[zq, xq]
    nz2 = _smooth_noise(np.random.default_rng([int(seed) % (2**32), 1303]), S4, 6)[zq, xq]
    nzj = _smooth_noise(np.random.default_rng([int(seed) % (2**32), 1304]), S4, 16)[zq, xq]
    fj = (fi2+np.clip(nzj, -2, 2)*JOINT_JIT/step) % M
    ij = np.rint(fj).astype(int) % M
    d = (fi2-ij+M/2.) % M-M/2.
    latj = d*step
    Wq = _lerp(W, fi2)
    fe2 = _lerp(foot_end, fi2)
    sh2 = _lerp(shift, fi2)
    top_r = np.where(fe2 > 0, fe2+1.5+sh2, .5)
    sel = (np.abs(lat2) <= .75*max(step, .5)+.5) & (rr2 >= MAT_SEA+MAT_RAG*nz1) & (rr2 <= top_r+1.2*nz2)
    sel &= (Wq+.25*nz2 > .55) & (ogk[ij] >= 0) & (np.abs(latj) <= JOINT_JIT*2+1)
    ij, rr2, latj, zq, xq = ij[sel], rr2[sel], latj[sel], zq[sel], xq[sel]
    src = ogP[ij]+(ogd0[ij]+rr2)[:, None]*ogN[ij]+latj[:, None]*ogT[ij]
    ids_n, alp_n, grt_n = ids_o.copy(), alp_o.copy(), grt_o.copy()
    for k in np.unique(ogk[ij]):
        m = ogk[ij] == k
        I = isl[k]
        A, D = I.mats()
        A, D = np.asarray(A), np.asarray(D)
        R4 = D.shape[0]/I.n
        r_ = np.clip((src[m, 1]*R4).astype(int), 0, D.shape[0]-1)
        c_ = np.clip((src[m, 0]*R4).astype(int), 0, D.shape[1]-1)
        ids_n[zq[m], xq[m]] = D[r_, c_]
        fA = A.shape[0]//D.shape[0]
        for a in range(fa):
            for b in range(fa):
                alp_n[fa*zq[m]+a, fa*xq[m]+b] = A[np.minimum(fA*r_+a*fA//fa, A.shape[0]-1),
                                                  np.minimum(fA*c_+b*fA//fa, A.shape[1]-1)]
        g = I.grit2
        Rg = g.shape[0]/D.shape[0]
        top = (zq[m] % fg == 0) & (xq[m] % fg == 0)
        grt_n[zq[m][top]//fg, xq[m][top]//fg] = g[np.minimum((r_[top]*Rg).astype(int), g.shape[0]-1),
                                                 np.minimum((c_[top]*Rg).astype(int), g.shape[1]-1)]
    out['ids'], out['alpha'], out['grit'] = ids_n.astype(ids_o.dtype), alp_n.astype(alp_o.dtype), grt_n.astype(grt_o.dtype)
    return dict(ids=int(sel.sum()), alpha=int(sel.sum())*fa*fa, grit=int(sel.sum())//(fg*fg))


# ------------------------------------------------------------------ V3 (k1.6): broad outer platform
# Report v3-kueste-sichtbar: in the low oblique view (the tester's in-game camera) the k1.5 coast showed a uniform 8-tile
# ribbon at -0.7 m with a crisp edge, then -2.3 m at 12 and -4 m at 16 tiles - from a distance a thin line in front of
# a wall that seems to stand in deep water.  The OG coast stands on a broad, irregular platform (-1..-2 m out to 16+
# tiles, 23-41 % of the coast still shallower than 1.2 m 12-16 tiles out) that darkens gradually.
V3 = {'on': os.environ.get('K1_V3_OFF', '0') != '1'}     # default ON; K1_V3_OFF=1 = k1.5 coast (before builds)
PLAT_D0 = 5.          # tiles: the platform starts behind the copied K1 shelf (K1 full to 9, faded at 14 tiles)
PLAT_BASE = (.5, 1.05)    # m: depth at the platform start (noise along / across the coast)
PLAT_SLOPE = (.01, .15)   # m per tile further out (gentle, varying)
PLAT_W = (16., 34.)       # tiles: platform width before it fades back to our sea floor over PLAT_FADE
PLAT_FADE = 16.
PLAT_TOP = -.6            # m: never shallower than this (no new shoals / land)
PLAT_EDGE = 14.           # tiles: fade out before the island border (the ocean outside stays as it is)


def _field(rng, shape, sigma):
    f = gf(rng.standard_normal(shape), sigma, mode='wrap')
    r = np.argsort(np.argsort(f.ravel())).reshape(shape)/float(f.size-1)
    return r                                                   # uniform 0..1, smooth


def platform(out, seed):
    """V3 / k1.6: raise the open sea in front of the coast to a broad, irregular OG-like platform (raise only,
    never above PLAT_TOP, faded at harbour bays, river mouths and the island border)."""
    from coast_v17 import open_sea
    h0 = np.asarray(out['h'], np.float64)
    sea = open_sea(h0)
    d = edt(sea)*.5                                            # tiles from the nearest land (incl. islets)
    rng = np.random.default_rng([int(seed) % (2**32), 1601])
    sh = h0.shape
    sub = tuple(max(8, x//4) for x in sh)                       # noise on a coarse grid, upsampled (fast)
    zoom = lambda f: map_coordinates(f, np.mgrid[0:sub[0]-1:sh[0]*1j, 0:sub[1]-1:sh[1]*1j], order=1)
    a, b, c = (zoom(_field(rng, sub, 6.)) for _ in range(3))   # sigma 6 coarse cells = 12 tiles
    fa, fc = (zoom(_field(rng, sub, 1.5)) for _ in range(2))     # fine blotches (3 tiles): no smooth parallel edge
    fe = zoom(_field(rng, sub, 3.))                              # v3.3: wobble of the island-border fade
    base = PLAT_BASE[0]+a*(PLAT_BASE[1]-PLAT_BASE[0])+(fa-.5)*.5
    slope = PLAT_SLOPE[0]+b*(PLAT_SLOPE[1]-PLAT_SLOPE[0])
    width = PLAT_W[0]+c*(PLAT_W[1]-PLAT_W[0])+(fc-.5)*12.
    tgt = np.minimum(-(base+slope*np.maximum(d-PLAT_D0, 0.)), PLAT_TOP)
    w = np.clip((d-2.)/3., 0, 1)*np.clip(1-(d-width)/PLAT_FADE, 0, 1)
    n2 = sh[0]
    zz, xx = np.mgrid[0:sh[0], 0:sh[1]]
    edge = np.minimum(np.minimum(zz, sh[0]-1-zz), np.minimum(xx, sh[1]-1-xx))*.5
    w *= np.clip((edge-PLAT_EDGE-14.*fe)/18., 0, 1)            # v3.3: wide, wobbling fade (no straight cut parallel
                                                               # to the island border, XL-0003 v3.2)
    w *= np.clip((edge-.9*d-8.-8.*fe)/10., 0, 1)               # v3.4: near the border the platform gets narrower with
                                                               # the coast (edge follows the coast, not the border)
    if 'og_bay4' in out and np.any(out['og_bay4']):            # harbour bays: ships / Kontor water untouched
        b4 = np.asarray(out['og_bay4'], bool)
        r = max(1, int(round(b4.shape[0]/float(n2-1))))        # og_bay4: quarter-tile grid -> half-tile grid
        bay = b4[::r, ::r][:n2, :sh[1]]
        bay = np.pad(bay, ((0, max(0, sh[0]-bay.shape[0])), (0, max(0, sh[1]-bay.shape[1]))))[:sh[0], :sh[1]]
        db = edt(~bay)*.5
        w *= np.clip((db-10.)/12., 0, 1)
    if 'river_dist' in out:                                    # river mouths: the OG flare stays
        rd = np.asarray(out['river_dist'], np.float64)[:sh[0], :sh[1]]
        w *= np.clip((rd-8.)/8., 0, 1)
    w = np.where(sea, w, 0.)
    dh = np.where(sea, np.maximum(tgt-h0, 0.)*w, 0.)
    dh = gf(dh, 3., mode='nearest')                            # no steps (optik shallow seams)
    h = np.where(sea, np.minimum(h0+dh, np.maximum(h0, PLAT_TOP)), h0)
    out['h'] = h.astype(np.asarray(out['h']).dtype)
    rz = h-h0
    return dict(version=VERSION, raised_cells=int((rz > .05).sum()), raise_p90=round(float(np.percentile(rz[rz > .05], 90)), 2)
                if (rz > .05).any() else 0., max_raise=round(float(rz.max()), 2))


def apply(out, isl, seed):
    """K1 coast profile (report k1-kueste): OG foot / beach / shelf cross sections along the cliff coast outside the
    harbour bays and river mouths.  Heights: sea only raised (to the OG shelf, never above -0.25 m), land only lowered
    (cliff moved inland behind the OG foot).  Materials / grit of the foot and shelf band copied from the OG section,
    trees cleared where the ground was lowered, OG rocks standing in the copied water -> out['k1_props'] (placed by
    the build, build_props)."""
    if not K1['on']:
        return dict(on=False)
    from coast_v17 import open_sea
    lib = library(isl)
    runs = lib['runs']
    rng = np.random.default_rng([int(seed) % (2**32), 1301])
    h0 = np.array(out['h'], np.float64)
    S = sections(h0, None, step=1, inside=not EDGE_NEAREST)
    P, T, Nn, d0, hs, ok = S['P'], S['T'], S['Nn'], S['d0'], S['hs'], S['ok']
    M = len(P)
    step = float(np.median(np.hypot(*np.diff(P, axis=0).T)))
    v = profile_values(hs)
    probe = lambda F: map_coordinates(np.asarray(F, np.float32), [2*P[:, 1], 2*P[:, 0]], order=1, mode='nearest')
    wb = probe(out['cliff_w']) if 'cliff_w' in out else np.ones(M)
    rdp = probe(out['river_dist'])
    want = ok & (wb > .5) & (rdp > 9)
    if 'og_bay4' in out and np.any(out['og_bay4']):
        b4 = binary_dilation(out['og_bay4'], iterations=24)
        want &= ~b4[np.clip((4*P[:, 1]).astype(int), 0, b4.shape[0]-1), np.clip((4*P[:, 0]).astype(int), 0, b4.shape[1]-1)]
    from grund_g1 import DLC_ON
    from minen_f3 import klass
    # VM's native cliffs usually have a wider scree foot. Still sample thin
    # shelves, with a lower frequency, from the same measured donor profiles.
    thin_foot_weight = .20 if DLC_ON and klass(None) == 'VM' else 1.
    cls, rid, jj, flat = _plan(rng, M, want, v['top'], lib, thin_foot_weight)
    have = want & (cls >= 0)
    # per-sample OG profile, foot width and OG frame
    ogH = hs.astype(np.float32).copy()
    og_saum = np.zeros(M); ogP = np.zeros((M, 2)); ogT = np.zeros((M, 2)); ogN = np.zeros((M, 2)); ogd0 = np.zeros(M)
    ogk = np.full(M, -1)
    for i in np.flatnonzero(have):
        c, r = flat[rid[i]]
        run = runs[c][r]
        j = jj[i]
        ogH[i] = run['hs'][j]; og_saum[i] = run['saum'][j]
        ogP[i], ogT[i], ogN[i], ogd0[i], ogk[i] = run['P'][j], run['T'][j], run['Nn'][j], run['d0'][j], run['k']
    shift = np.where(have & (cls != 2), np.clip(og_saum-v['saum'], 0, SHIFT_MAX), 0.)
    foot_end = np.where(have & (cls != 2), og_saum+2.5, -1.)
    W = np.clip(gaussian_filter1d(have.astype(float), 3/step, mode='wrap')*1.3, 0, 1)*\
        (gaussian_filter1d(have.astype(float), 1/step, mode='wrap') > .05)
    shift = gaussian_filter1d(shift, 2/step, mode='wrap')
    foot_end = gaussian_filter1d(foot_end, 1/step, mode='wrap')
    # --- heights on the half-tile grid
    sea = open_sea(h0)
    sdist = (edt(~sea)-edt(sea))*.5
    band = (sdist > -16) & (sdist < 18)
    zc, xc = np.nonzero(band)
    xs, zs = xc/2., zc/2.
    i, fi, rr, lat = _locate(P, T, Nn, d0, xs, zs)
    Wc = _lerp(W, fi)
    lat_ok = np.abs(lat) <= .75*max(step, .5)+.5
    good = lat_ok & (Wc > 0)
    zc, xc, xs, zs, fi, rr, Wc = zc[good], xc[good], xs[good], zs[good], fi[good], rr[good], Wc[good]
    H = _lerp(ogH, fi)
    sh = _lerp(shift, fi)
    fe = _lerp(foot_end, fi)
    NnI = _lerp(Nn, fi)
    hc = h0[zc, xc]
    og_at = _at_r(H, rr)
    # sea: OG shelf, only raising, never above -0.25 m
    s_m = (rr < 0) & (hc < 0)
    ws = Wc*np.clip((rr-SEA_END)/(SEA_FULL-SEA_END), 0, 1)
    tgt = np.minimum(og_at, -.25)
    hn = np.where(s_m, hc+ws*np.maximum(tgt-hc, 0), hc)
    # land: OG foot, our cliff moved inland by `shift` (only lowering)
    hsft = map_coordinates(h0, [2*(zs-sh*NnI[:, 1]), 2*(xs-sh*NnI[:, 0])], order=1, mode='nearest')
    foot = np.where(rr <= fe, og_at, -99.)
    F = np.maximum(foot, hsft)
    F = np.where(rr > .3, np.maximum(F, .12+.04*np.minimum(rr, 5)), F)
    l_m = (rr >= 0) & (hc > 0)
    wl = Wc*np.clip((LAND_END-(rr-sh))/(LAND_END-LAND_FULL), 0, 1)
    hn = np.where(l_m, hc+wl*(np.minimum(hc, F)-hc), hn)
    h = h0.copy()
    h[zc, xc] = hn
    out['h'] = h.astype(np.asarray(out['h']).dtype)
    dh = h-h0
    # --- materials, grit (OG section copy in the foot / shelf band)
    # k1.2: one selection on the MaterialIDs grid (4 cells / tile); the 2 x 2 alpha cells and the grit cell of a
    # selected id cell come from the SAME OG id cell (ids / alpha pairs stay consistent).  The borders of the copied
    # band are ragged (1-2 tile noise on the sea end, the land end and the lateral weight) and the joints between
    # two OG pieces are jittered along the coast, so no copy border is a straight line (optik_shallow_seams).
    copied = _copy_mats(out, isl, band, P, T, Nn, d0, W, foot_end, shift, ogk, ogP, ogT, ogN, ogd0, step, seed)
    # trees: none where the ground was lowered (foot / moved face)
    tr = np.asarray(out['trees'])
    low = dh < -.3
    nt = tr.shape[0]
    lt = low[:2*nt, :2*nt].reshape(nt, 2, nt, 2).any((1, 3))
    tr = tr.copy(); tr[lt] = False
    out['trees'] = tr
    # --- OG rocks standing in the copied water (with their section), topped up from the library to ROCK_TARGET
    props = []
    for i in np.flatnonzero(have):
        c, r = flat[rid[i]]
        run = runs[c][r]
        for (j, rr_, tt, dy, fn, rot, scale, color) in run['rocks']:
            if j == jj[i] and _small_rock(fn, scale):
                props.append(_rock(P[i], T[i], Nn[i], d0[i], run['Nn'][j], rr_, tt, dy, fn, rot, scale, color))
    coast_len = float(want.sum()*step)
    lib_rocks = [(c, r, rk) for c in runs for r, run in enumerate(runs[c]) for rk in run['rocks'] if c != 1
                 and _small_rock(rk[4], rk[6])]
    need = int(ROCK_TARGET*coast_len/100)-len(props)
    cand = np.flatnonzero(have & (cls != 1))
    tries = 0
    while need > 0 and len(cand) and lib_rocks and tries < 400:
        tries += 1
        i = int(rng.choice(cand))
        c, r, (j, rr_, tt, dy, fn, rot, scale, color) = lib_rocks[int(rng.integers(len(lib_rocks)))]
        props.append(_rock(P[i], T[i], Nn[i], d0[i], runs[c][r]['Nn'][j], rr_, tt, dy, fn, rot, scale, color))
        need -= 1
    keep = []
    for p_ in props:
        X, Z = p_[1], p_[2]
        if not (2 <= X < h.shape[1]/2-2 and 2 <= Z < h.shape[0]/2-2):
            continue
        g = float(map_coordinates(h, [[2*Z], [2*X]], order=1)[0])
        if -6 < g < -.3:
            keep.append(p_)
    out['k1_props'] = keep
    out['k1'] = dict(version=VERSION, samples=int(have.sum()), coast_samples=int(want.sum()), all_samples=int(M),
                     classes={CLASSES[c]: int((cls[have] == c).sum()) for c in range(3)},
                     shift_p50=round(float(np.median(shift[have])), 2) if have.any() else 0.,
                     raised_sea_cells=int((dh > .05).sum()), lowered_land_cells=int((dh < -.05).sum()),
                     max_raise=round(float(dh.max()), 2), max_lower=round(float(-dh.min()), 2),
                     copied=copied, rocks=len(keep))
    if V3['on']:
        out['k1']['platform'] = platform(out, seed)
    return out['k1']


def build_props(d, h):
    """build_sinus_viridis_16.transfer_props: the K1 rocks on the final ground (ground + OG height over its ground)."""
    rows = d.get('k1_props') or []
    if not rows or not K1['on']:
        return []
    out = []
    for fn, X, Z, dy, q, scale, color in rows:
        g = float(map_coordinates(np.asarray(h, np.float32), [[2*Z], [2*X]], order=1, mode='nearest')[0])
        if g < -.3:
            out.append((fn, (X, g+dy, Z), q, scale, color))
    return out


# ------------------------------------------------------------------ CLI
def main(argv):
    if not argv or argv[0] == 'og':
        ref = og_reference(force=bool(argv[1:2] == ['--force']))
        print(json.dumps(gate_limits()))
        return ref
    if argv[0] == 'seed':
        lim = gate_limits()
        rows = {}
        for a in argv[1:]:
            v = gate_values(a)
            bad = check(v, lim)
            rows[a] = dict(values={k: v[k] for k in GATE_KEYS}, failed=bad, extra=v['k1'])
            print(a, json.dumps({k: v[k] for k in GATE_KEYS}), 'FAILED' if bad else 'ok', bad, flush=True)
        return rows
    if argv[0] == 'dry':
        d = pickle.loads(Path(argv[1]).read_bytes())
        S0 = sections(np.asarray(d['h'], np.float64), None)
        v0 = profile_values(S0['hs'])
        st = apply(d, ogdata.islands(), int(argv[2]) if len(argv) > 2 else 1)
        S1 = sections(np.asarray(d['h'], np.float64), None)
        v1 = profile_values(S1['hs'])
        for nm, S_, v_ in (('before', S0, v0), ('after', S1, v1)):
            ok = S_['ok']; cl = ok & (v_['top'] > CLIFF_TOP)
            print(nm, 'saum p50', np.median(v_['saum'][cl]), 'shelf p50', np.median(v_['shelf'][ok]),
                  'wall', round(float(v_['wall'][ok].mean()), 3), 'saum_std40', window_std(np.where(ok, v_['saum'], 0.), cl, WIN))
        print(st)
        return st
    if argv[0] == 'build':
        return build(argv[1], argv[2], argv[argv.index('--ledger')+1] if '--ledger' in argv else None)
    if argv[0] == 'testworld':
        a1 = _a1()
        a1.install_karte()
        import debug_testmodus as D
        return D.main(['testworld']+argv[1:])
    raise SystemExit(__doc__)


# ------------------------------------------------------------------ K1 builds on the A1 pipeline (own seed folders)
def _a1():
    """konstrukt_a1 (A1 pipeline, unchanged) with the K1 seed folders work/k1/a1/<G>/s<nnn>: the A1 builds in
    work/a1 (K1 off) stay untouched; plans are shared (work/a1/plans, read-only cache)."""
    import konstrukt_a1 as A
    if os.environ.get('A1_NO_K1') == '1':
        raise SystemExit('K1 build with A1_NO_K1=1 makes no sense')
    A.seed_dir = lambda size, seed: WORK/'a1'/size/f's{int(seed):03d}'
    return A


def _seeds(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a)+1))
    return out


def build(size, seeds, ledger=None):
    """python kueste_k1.py build XL 3,11,20 [--ledger f.jsonl]: A1 plan + ONE terrain (K1 on) + ONE build + gate."""
    led = Path(ledger) if ledger else WORK/f'build-{size}.jsonl'
    seeds = _seeds(seeds)
    if len(seeds) > 1:                   # stadtkern_r3b.hook: one island kind per process -> one process per seed
        import subprocess
        for s in seeds:
            subprocess.run([sys.executable, str(BASE/'kueste_k1.py'), 'build', size, str(s), '--ledger', str(led)], cwd=str(BASE))
        return [json.loads(x) for x in led.read_text().splitlines() if x.strip()]
    A = _a1()
    rows = []
    for s in seeds:
        t0 = time.time()
        try:
            r = A.generate(size, s)
            row = dict(A.row(r), k1=VERSION, k1_values={k: (r.get('values') or {}).get(k) for k in GATE_KEYS},
                       optik_shallow_seams=(r.get('values') or {}).get('optik_shallow_seams'))
        except Exception as e:                       # noqa: BLE001  (one seed fails, the batch goes on)
            row = dict(size=size, seed=s, error=repr(e))
        row['wall_s'] = round(time.time()-t0, 1)
        with open(led, 'a') as f:
            f.write(json.dumps(row, default=str)+chr(10))
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps(row, default=str)[:400], flush=True)
        rows.append(row)
    return rows


if __name__ == '__main__':
    main(sys.argv[1:])
