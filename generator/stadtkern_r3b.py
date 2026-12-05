"""R3b: Stadtkern - a large connected rectangular building area for L and XL islands.

Report: reports/generator/r3b-stadtkern.md (project folder).  Nothing here changes an existing code file:
XL runs generator_v3, L runs groessen_r3, both with run-time hooks (like R3) and their own work folders
work/r3b/<G>/s<nnn>, plans work/r3b/plans/<G>/.

1. city_rect(): largest axis-parallel all-buildable rectangle / compact rectangle (sides <= 2:1) / square on the tile
   grid (maximal-rectangle histogram algorithm, one O(n^2) pass, no brute force).
2. island_type(size, seed): 'stadtkern' or 'zerklueftet' from the seed (deterministic hash, share per size).
3. Stadtkern plans: makro_v2 with a reserved, river-free central plain (massifs and rim hills pushed to the edge,
   no rim spurs into the plain, the core slightly domed so the drainage - and with it the rivers - runs around it).
4. Gate: the existing gate of the size unchanged + city rectangle >= limit (XL >= XL04, L >= .75 x XL04).

    python stadtkern_r3b.py og                         (measure all OG islands -> work/r3b/og-rect.json)
    python stadtkern_r3b.py types 1-20                  (island type per size and seed)
    python stadtkern_r3b.py generate XL 3               (one seed: type -> plan -> terrain -> build -> gate)
    python stadtkern_r3b.py batch XL,L 1-20 --jobs 3 --ledger work/r3b/batch.jsonl
    python stadtkern_r3b.py sheet reports/generator/r3b-stadtkern.png
"""
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import ogdata  # noqa: E402,F401  (sets up scipy / native_io paths)
from scipy.ndimage import maximum_filter, distance_transform_edt as edt, binary_dilation  # noqa: E402

WORK = BASE/'work/r3b'
VERSION = 'r3b.7'          # r3b.2: hard slot rule (slots_r3b) for every seed; r3b.3 (B1): river detour around the
                            # core wanders (no axis-parallel rectangle walk), B1 river/tint/seam fixes + B1 gate; r3b.4: shorter wander; r3b.5: lateral wander on every Stadtkern line (D8 raster); r3b.6: wander never towards the core; r3b.7: river knots cut, site materials blended over the fade ring

# ================================================================== 1. metric: largest buildable rectangle
SLOPE_MAX = .24          # task: grade <= 24 % (the plan rule; the build gate's tile rule uses > .25 = steep)
COAST_BAND = 6           # tiles: Kontor / harbour strip along the waterline (gate plain: sea distance > 6)
SLOT_R = 5.              # tiles around a mine / river slot object (building + entrance)
WA_R = 4.                # tiles around a slot's WorkArea object
SLOT_GUIDS = (2882, 37926, 2969, 38471)
WA_GUIDS = (26668, 27877)
ASPECT = 2.              # compact rectangle: long side <= 2 x short side (a town, not a strip)


def _disk_mask(n, pts, r):
    m = np.zeros((n, n), bool)
    if not len(pts):
        return m
    zz, xx = np.mgrid[:n, :n]+.5
    ri = int(math.ceil(r))+1
    for x, z in pts:
        z0, z1 = max(0, int(z)-ri), min(n, int(z)+ri+1)
        x0, x1 = max(0, int(x)-ri), min(n, int(x)+ri+1)
        if z0 >= z1 or x0 >= x1:
            continue
        m[z0:z1, x0:x1] |= np.hypot(xx[z0:z1, x0:x1]-x, zz[z0:z1, x0:x1]-z) <= r
    return m


def slot_points(game):
    """(x, z) of slot objects and of WorkArea objects in the island gamedata."""
    argv, sys.argv = sys.argv, sys.argv[:1]          # legacy build_sinus_viridis_15 reads sys.argv on import
    try:
        import objects_v110 as O110
    finally:
        sys.argv = argv
    objs, _ = O110.template_objects(game)
    s = [(o['pos'][0], o['pos'][2]) for o in objs.values() if o['guid'] in SLOT_GUIDS and 'pos' in o]
    w = [(o['pos'][0], o['pos'][2]) for o in objs.values() if o['guid'] in WA_GUIDS and 'pos' in o]
    return s, w


def buildable_mask(gh, area, river, slots=(), workareas=()):
    """Tile grid: every tile a town building may use (area 8193, dry, grade <= 24 %, no river (3x3), no slot /
    WorkArea, outside the Kontor/harbour band along the coast)."""
    n = area.shape[0]
    hc = gh[1::2, 1::2]
    dry = hc > 0
    grade = maximum_filter(np.hypot(*np.gradient(gh, .5)), size=3)[1::2, 1::2]
    m = (area == 8193) & dry & (grade <= SLOPE_MAX) & ~maximum_filter(river.astype(bool), size=3)
    m &= edt(dry) > COAST_BAND
    m &= ~_disk_mask(n, slots, SLOT_R)
    m &= ~_disk_mask(n, workareas, WA_R)
    return m


def city_rect(mask):
    """Largest all-True axis-parallel rectangles of a 2-D bool grid, one histogram pass (O(rows x cols)):
    rect = largest by area, compact = largest with long side <= ASPECT x short side, square = largest square.
    Every all-True rectangle lies inside a 'maximal' rectangle the stack pops (bar height x maximal width), so
    the best compact / square sub-rectangle of the popped ones is exact.  Boxes are (z0, x0, z1, x1), exclusive."""
    m = np.asarray(mask, bool)
    R, C = m.shape
    h = np.zeros(C+1, np.int32)
    best = dict(rect=(0, None), compact=(0, None), square=(0, None))
    for r in range(R):
        h[:C] = np.where(m[r], h[:C]+1, 0)
        hl = h.tolist()
        st = []                        # column indices with increasing heights
        for c in range(C+1):
            hc = hl[c]
            start = c
            while st and hl[st[-1]] >= hc:
                j = st.pop()
                H = hl[j]
                left = st[-1]+1 if st else 0
                W = c-left
                if H and W:
                    a = H*W
                    if a > best['rect'][0]:
                        best['rect'] = (a, (r-H+1, left, r+1, c))
                    hh, ww = min(H, int(ASPECT*W)), min(W, int(ASPECT*H))
                    if hh*ww > best['compact'][0]:
                        best['compact'] = (hh*ww, (r-hh+1, left, r+1, left+ww))
                    s = min(H, W)
                    if s*s > best['square'][0]:
                        best['square'] = (s*s, (r-s+1, left, r+1, left+s))
                start = left
            st.append(c)
        del start
    out = {}
    for k, (a, box) in best.items():
        if box is None:
            out[k] = dict(area=0, w=0, h=0, box=None)
        else:
            z0, x0, z1, x1 = box
            out[k] = dict(area=int(a), w=int(x1-x0), h=int(z1-z0), box=[int(z0), int(x0), int(z1), int(x1)])
    out['buildable'] = int(m.sum())
    return out


def measure_game(game):
    import generator_v3 as g3
    gh, area, water, river = g3.island_fields(game)
    s, w = slot_points(game)
    m = buildable_mask(gh, area, river, s, w)
    r = city_rect(m)
    r.update(n=int(area.shape[0]), slots=len(s), workareas=len(w))
    return r, m


def measure_a7m(a7m):
    import generator_v3 as g3
    game, _ = g3._load_a7m(a7m)
    return measure_game(game)


# ------------------------------------------------------------------ OG islands
def og_names():
    xl = sorted(p.name for p in (BASE/'work/og-decoded').iterdir() if 'extralarge' in p.name)
    rest = sorted(p.name for p in (BASE/'work/r3/decoded').iterdir())
    return xl+rest


def og_game(name):
    from native_io import db
    root = BASE/'work/og-decoded' if 'extralarge' in name else BASE/'work/r3/decoded'
    return db.parse((root/name/'gamedata.data').read_bytes())


def og_measure(write=True):
    res = {}
    for name in og_names():
        t = time.time()
        r, m = measure_game(og_game(name))
        r['seconds'] = round(time.time()-t, 1)
        res[name] = r
        np.save(WORK/'og-masks'/f'{name}.npy', np.packbits(m)) if write else None
        print(name, 'rect', r['rect']['area'], f"{r['rect']['w']}x{r['rect']['h']}", 'compact', r['compact']['area'],
              f"{r['compact']['w']}x{r['compact']['h']}", 'square', r['square']['area'], 'buildable', r['buildable'],
              'slots', r['slots'], r['seconds'], 's', flush=True)
    if write:
        (WORK/'og-rect.json').write_text(json.dumps(res, indent=1))
    return res


def og_ref():
    f = WORK/'og-rect.json'
    if not f.exists():
        (WORK/'og-masks').mkdir(parents=True, exist_ok=True)
        og_measure()
    return json.loads(f.read_text())


# ================================================================== 2. island type from the seed
SHARE = {'XL': .7, 'L': .5, 'M': .1, 'S': 0.}       # task: XL ~70 %, L ~50 %, M rare, S never


def island_type(size, seed):
    """Deterministic: sha256 of (size, seed) -> u in [0, 1); 'stadtkern' if u < SHARE[size]."""
    h = hashlib.sha256(f'r3b-island-type:{size}:{int(seed)}'.encode()).digest()
    u = int.from_bytes(h[:8], 'little')/2.**64
    return 'stadtkern' if u < SHARE[size] else 'zerklueftet'


# ================================================================== 3. Stadtkern plan (makro_v2 hooks)
# Core = inner city rectangle (virtual XL-scale plan tiles, before scale_plan / zoom).  Around it a river band
# (rivers are rerouted onto the band's outer edge) and a plain margin without rim hills / massifs.
CORE = {'XL': (100, 124), 'L': (96, 118), 'M': (64, 80)}     # min .. max side of the reserved city core
CORE_COAST = 26          # core stays this far from the coast (rim + harbour band)
RIVER_BAND = 14          # rivers run on the border of core + RIVER_BAND
NOZONE_BAND = 22         # no massif / rim hill within core + NOZONE_BAND
PLAN_RECT = {'XL': 13000, 'L': 9000, 'M': 4500}     # plan-level compact city rectangle (after scale/zoom) >= this
PLAN_SLOPE = .24
MAKRO_BASE = {'XL': 70000000, 'L': 73000000, 'M': 72000000}   # own random streams of Stadtkern plans
R3B = {'on': False, 'size': None, 'core': None, 'land_id': None}


def _patch(module, name, edits, extra=None):
    """Like groessen_r3.patch_source, but the patched source is registered in linecache, so a later
    patch_source (groessen_r3.makro_size) can patch the patched function again."""
    import inspect
    import linecache
    import textwrap
    orig = getattr(module, name)
    src = textwrap.dedent(inspect.getsource(orig))
    for old, new in edits:
        n = src.count(old)
        assert n == 1, (module.__name__, name, old, n)
        src = src.replace(old, new)
    fn = f'<r3b patch {module.__name__}.{name}>'
    linecache.cache[fn] = (len(src), None, src.splitlines(True), fn)
    g = module.__dict__
    if extra:
        g.update(extra)
    exec(compile(src, fn, 'exec'), g)
    return orig


def _smooth01(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def core_of(land, bays):
    """Reserved city core of a virtual plan outline: the largest compact rectangle >= CORE_COAST from the coast and
    clear of the harbour bays, capped to CORE[size] and centred in it.  None if it is smaller than the minimum."""
    if R3B['land_id'] is land and R3B['core'] is not None:
        return R3B['core'] or None
    lo, hi = CORE[R3B['size']]
    n = land.shape[0]
    zz, xx = np.mgrid[:n, :n]+.5
    ok = edt(land) >= CORE_COAST
    for b in bays:
        ok &= np.hypot(xx-b['c'][0], zz-b['c'][1]) > min(.9*b['r']+14, 50)+RIVER_BAND
    r = city_rect(ok)['compact']
    core = False
    if r['box'] is not None and min(r['w'], r['h']) >= lo:
        z0, x0, z1, x1 = r['box']
        w, h = min(r['w'], hi), min(r['h'], hi)
        cz, cx = (z0+z1)//2, (x0+x1)//2
        box = (cz-h//2, cx-w//2, cz-h//2+h, cx-w//2+w)
        core = dict(box=box, w=int(w), h=int(h))
    # R2b fix: the cache holds the land array itself (identity), not id(land) - a freed land of an earlier attempt
    # could hand its id to a later one, which then got the earlier core (process-history dependent plans)
    R3B['land_id'], R3B['core'] = land, core
    return core or None


def _box_mask(n, box, grow=0):
    z0, x0, z1, x1 = box
    m = np.zeros((n, n), bool)
    m[max(0, z0-grow):min(n, z1+grow), max(0, x0-grow):min(n, x1+grow)] = True
    return m


def _nozone(land):
    c = R3B['core'] if R3B['land_id'] is land else None
    return _box_mask(land.shape[0], c['box'], NOZONE_BAND) & land if c else np.zeros_like(land)


def _flatten(H, land):
    """City core: the makro relief smoothed at ~18 tiles (no foothill bumps), blended out over 16 tiles."""
    from scipy.ndimage import gaussian_filter
    c = R3B['core'] if R3B['land_id'] is land else None
    if not c:
        return H
    C = _box_mask(land.shape[0], c['box'], 6)
    w = _smooth01(1-edt(~C)/16.)
    Hs = gaussian_filter(np.where(land, H, 0.), 18)/np.maximum(gaussian_filter(land.astype(float), 18), 1e-3)
    return np.where(land, (1-w)*H+w*Hs, H)


def _perimeter(box):
    z0, x0, z1, x1 = box
    return np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], float)


def _rect_walk(box, a, b):
    """Shorter way from boundary point a to boundary point b along the rectangle (x, z points every tile)."""
    P = _perimeter(box)
    L = np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)
    cum = np.r_[0, np.cumsum(L)]

    def par(q):
        best = None
        for i in range(4):
            p0, p1 = P[i], P[(i+1) % 4]
            d = p1-p0
            t = float(np.clip(((q-p0) @ d)/(d @ d), 0, 1))
            dist = np.hypot(*(p0+t*d-q))
            if best is None or dist < best[0]:
                best = (dist, cum[i]+t*L[i])
        return best[1]

    def pt(s):
        s %= cum[-1]
        i = min(int(np.searchsorted(cum, s, side='right')-1), 3)
        return P[i]+(P[(i+1) % 4]-P[i])*(s-cum[i])/L[i]
    sa, sb = par(a), par(b)
    fw = (sb-sa) % cum[-1]
    step = 1. if fw <= cum[-1]/2 else -1.
    span = fw if step > 0 else cum[-1]-fw
    return np.array([pt(sa+step*t) for t in np.arange(0, span+1e-9, 1.)]+[pt(sb)])


def _reroute(xz):
    """A makro river line that crosses the core + RIVER_BAND rectangle is led around it on the rectangle border
    (shorter side); a tributary ending inside is dropped (None)."""
    c = R3B['core']
    if not c:
        return xz
    z0, x0, z1, x1 = c['box']
    box = (z0-RIVER_BAND, x0-RIVER_BAND, z1+RIVER_BAND, x1+RIVER_BAND)
    x, z = xz[:, 0], xz[:, 1]
    ins = (x >= box[1]) & (x <= box[3]) & (z >= box[0]) & (z <= box[2])
    if not ins.any():
        return xz
    if ins[-1]:
        return None
    if ins[0]:
        k = int(np.nonzero(ins)[0].max())+1
        xz = xz[k:]
        return xz if len(xz) > 1 else None
    i, j = int(np.nonzero(ins)[0].min()), int(np.nonzero(ins)[0].max())
    a, b = xz[i-1], xz[j+1]
    walk = _rect_walk(box, a, b)
    if B1_REROUTE['on']:
        walk = _b1_wander(box, walk)
    return np.vstack([xz[:i], walk, xz[j+1:]])


# B1 (report b1-fluesse): the walk along the core + RIVER_BAND rectangle ran the river for 50-120 tiles exactly
# parallel to the map axes with right-angle bends (tester: 'Fluesse laufen wegen der Quadrat-Regel total parallel
# zum Rand').  The walk now rounds the corners (Gaussian over arc length) and wanders across the band with a
# seeded meander (wave 35-55 tiles, +-B1_WANDER tiles normal to the rectangle, tapered to 0 over 8 tiles at both
# joins; r3b.3 had 55-90 / 20 tiles and still left L-shaped axis runs on XL-0013 / XL-0778), so it
# keeps >= RIVER_BAND - B1_WANDER - 1 tiles from the core and is never a straight axis run.
B1_REROUTE = {'on': True}
B1_WANDER = 8.
B1_CORNER = 7.           # tiles: Gaussian sigma that rounds the rectangle corners


def _b1_lateral(xz):
    """B1 (r3b.5): the makro lines are D8 flow paths on the plan raster.  Around the domed city core they run for
    20-40 tiles exactly along a map axis (XL-0013 / XL-0778 after r3b.4: axis share 0.23-0.35, OG max 0.30),
    mostly at the heads where makro_v2._meander does not act (first 25 tiles, mountain zone).  Every line of a
    Stadtkern plan gets a seeded lateral wander along its own normal (+-B1_LATERAL tiles, wave 24-38 tiles,
    tapered to 0 over 6 tiles at both ends, so head and junction / mouth stay where the drainage put them)."""
    from scipy.ndimage import gaussian_filter1d
    if xz is None or len(xz) < 12 or not B1_REROUTE['on']:
        return xz
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    t = np.arange(0, s[-1]+1e-9, 1.)
    p = np.c_[np.interp(t, s, xz[:, 0]), np.interp(t, s, xz[:, 1])]
    if len(p) < 12:
        return xz
    q = gaussian_filter1d(p, 3., axis=0, mode='nearest')
    tg = np.gradient(q, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)+1e-9
    nv = np.c_[-tg[:, 1], tg[:, 0]]
    key = [int(round(v)) % 100000 for v in np.r_[p[0], p[-1]]]
    rng = np.random.default_rng([73, *key])
    wave, ph = rng.uniform(24, 38), rng.uniform(0, 2*np.pi)
    e = np.minimum(t, t[-1]-t)
    m = B1_LATERAL*np.sin(2*np.pi*t/wave+ph+np.cumsum(rng.normal(0, .03, len(t))))*_smooth01(e/6.)
    c = R3B['core']
    if c:
        # r3b.6: never closer to the city core than before (or than the river band edge) - the r3b.5 wander cut
        # into the city rectangle of L-0953 (city_compact_tiles)
        d0, d1 = _box_dist(c['box'], p), _box_dist(c['box'], p+nv*m[:, None])
        m = np.where(d1 < np.minimum(d0, RIVER_BAND)-.01, 0., m)
        m = gaussian_filter1d(m, 2., mode='nearest')*_smooth01(e/6.)
    return p+nv*m[:, None]


def _box_dist(box, p):
    z0, x0, z1, x1 = box
    dx = np.maximum(np.maximum(x0-p[:, 0], p[:, 0]-x1), 0)
    dz = np.maximum(np.maximum(z0-p[:, 1], p[:, 1]-z1), 0)
    return np.hypot(dx, dz)


B1_LATERAL = 4.5


def _b1_wander(box, walk):
    from scipy.ndimage import gaussian_filter1d
    if len(walk) < 8:
        return walk
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(walk, axis=0).T))]
    t = np.arange(0, s[-1]+1e-9, 1.)
    p = np.c_[np.interp(t, s, walk[:, 0]), np.interp(t, s, walk[:, 1])]
    q = gaussian_filter1d(p, B1_CORNER, axis=0, mode='nearest')
    e = np.minimum(t, t[-1]-t)
    taper = _smooth01(e/min(8., max(t[-1]/3, 1.)))
    q = p*(1-taper[:, None])+q*taper[:, None]
    z0, x0, z1, x1 = box
    c = np.array([(x0+x1)/2, (z0+z1)/2])
    nrm = q-c
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)+1e-9
    key = [int(round(v)) for v in np.r_[walk[0], walk[-1]]]
    rng = np.random.default_rng([71, *[k % 100000 for k in key]])
    wave, ph, ph2 = rng.uniform(30, 45), rng.uniform(0, 2*np.pi), rng.uniform(0, 2*np.pi)
    # r3b.6: outward only (0 .. B1_WANDER tiles beyond the band edge) - the city core keeps its full band
    m = (1.+B1_WANDER*(.5+.5*(.75*np.sin(2*np.pi*t/wave+ph)+.25*np.sin(2*np.pi*t/(.43*wave)+ph2))))*taper
    return q+nrm*m[:, None]


def _install_attempt():
    import makro_v2 as mk
    if getattr(mk, '_r3b_patched', False):
        return
    _patch(mk, 'zones', [('    massif &= ~nozone\n',
                          '    if R3B["on"]:\n        nozone = nozone | R3B_nozone(land)\n    massif &= ~nozone\n')],
           extra={'R3B': R3B, 'R3B_nozone': _nozone})
    _patch(mk, 'attempt', [
        ("        return None, 'outline:%d bays' % len(bays)\n",
         "        return None, 'outline:%d bays' % len(bays)\n"
         "    if R3B['on'] and R3B_core(land, bays) is None:\n"
         "        return None, 'outline: no city core'\n")],
        extra={'R3B_core': core_of})
    # V2: the D8 relief moved from attempt() into makro_v2._relief_d8 (same text); makro_v2._relief_v2 applies
    # R3B_flatten / R3B_reroute / R3B_lateral itself when R3B is on
    _patch(mk, '_relief_d8', [
        ("    H = np.where(land, np.maximum(H, .3), np.maximum(-1-.35*edt(~land), -12))\n",
         "    H = R3B_flatten(H, land) if R3B['on'] else H\n"
         "    H = np.where(land, np.maximum(H, .3), np.maximum(-1-.35*edt(~land), -12))\n"),
        ("        p = _smooth_line(l['xz'])\n",
         "        r3b_xz = R3B_lateral(R3B_reroute(l['xz'])) if R3B['on'] else l['xz']\n"
         "        if r3b_xz is None or (not l['mouth'] and not lines):\n"
         "            continue\n"
         "        p = _smooth_line(r3b_xz)\n")],
        extra={'R3B_core': core_of, 'R3B_flatten': _flatten, 'R3B_reroute': _reroute, 'R3B_lateral': _b1_lateral})
    mk._r3b_patched = True


def _relax(G):
    """Stadtkern: the OG plan gates that encode the scattered OG plain are lower bounds only (task: OG is no
    target): plain radius (OG <= 54 tiles) open upwards, main massif depth (OG reaches deep inland) open downwards."""
    G = dict(G)
    if 'plain_radius' in G:
        G['plain_radius'] = [G['plain_radius'][0], 999.]
    if 'massif_depth' in G:
        G['massif_depth'] = [0., G['massif_depth'][1]]
    # the reserved core is plain: more building land than OG (upper bound open), the rim hills cannot reach the
    # OG zone share any more (measured .30-.38 on XL seed 1 attempts) -> lower bound .30; massifs stay >= OG
    if 'build_frac' in G:
        G['build_frac'] = [G['build_frac'][0], .9]
    if 'zone_frac' in G:
        G['zone_frac'] = [ZONE_MIN, G['zone_frac'][1]]
    if 'massif_compact' in G:
        G['massif_compact'] = [min(.6, G['massif_compact'][0]), 1.]
    return G


ZONE_MIN = .30


def _stadt_params(base):
    def params(rng):
        P = base(rng)
        P['plain_r'] = 999.                                  # no rim spurs into the plain
        P['zone_frac'] = float(min(P['zone_frac'], .43+.07*rng.random()))   # zone share at the low OG end
        P['stadtkern'] = True
        return P
    return params


class stadtkern_plan:
    """Context: makro_v2 plans with a reserved city core (and the relaxed gates) for size G."""
    def __init__(self, size):
        self.size = size

    def __enter__(self):
        import makro_v2 as mk
        _install_attempt()
        R3B.update(on=True, size=self.size, core=None, land_id=None)
        self.saved = dict(gates=mk.gates, params=mk.params)
        if self.size == 'XL':
            mk.gates = (lambda g: lambda: _relax(g()))(mk.gates)
            mk.params = _stadt_params(mk.params)
        else:
            import groessen_r3 as r3
            self.saved_r3 = dict(_virtual_gates=r3._virtual_gates, _params=r3._params, plan_gates=r3.plan_gates)
            r3._virtual_gates = (lambda f: lambda size: _relax(f(size)))(r3._virtual_gates)
            r3.plan_gates = (lambda f: lambda size: _relax(f(size)))(r3.plan_gates)
            r3._params = (lambda f: lambda size: _stadt_params(f(size)))(r3._params)
        return self

    def __exit__(self, *a):
        import makro_v2 as mk
        R3B.update(on=False, core=None, land_id=None)
        mk.gates, mk.params = self.saved['gates'], self.saved['params']
        if self.size != 'XL':
            import groessen_r3 as r3
            for k, v in self.saved_r3.items():
                setattr(r3, k, v)


def plan_city(sp):
    """City rectangle of a scaled / zoomed plan: plain, plan slope <= .24, > 6 tiles from the sea, no river
    (+3), no mine / river slot candidate (r 5)."""
    import makro_v2 as mk
    land = sp['land']
    gz, gx = np.gradient(np.asarray(sp['H'], float))
    m = land & ~sp['zone'] & (np.hypot(gx, gz) <= PLAN_SLOPE) & (edt(land) > COAST_BAND)
    if sp['lines']:
        rd, rw, _ = mk.rasterize_lines(sp['lines'])
        m &= ~(rd <= rw/2+3)
    n = land.shape[0]
    m &= ~_disk_mask(n, [q[:2] for q in sp.get('mines', [])], SLOT_R)
    m &= ~_disk_mask(n, [q[:2] for q in sp.get('rslots', [])], SLOT_R)
    r = city_rect(m)
    jump = max([float(np.hypot(*np.diff(L[:, :2], axis=0).T).max()) for L in sp['lines'] if len(L) > 1] or [0.])
    return dict(compact=r['compact'], rect=r['rect'], square=r['square'], max_jump=round(jump, 1))


def city_accept(size, base):
    """Chained plan gate: the size's own gate (XL: generator_v3.plan_check, L/M: groessen_r3.plan_accept) first,
    then the city rectangle of the scaled / zoomed plan."""
    def accept(plan):
        why = base(plan)
        if why:
            return why
        if size == 'XL':
            import generator_v3 as g3
            sp = g3.scale_plan(plan)
        else:
            import groessen_r3 as r3
            sp = r3.zoom(plan, size)
        pc = plan_city(sp)
        plan['r3b_plan_city'] = pc
        plan['r3b_core'] = R3B['core'] or None
        if pc['max_jump'] > 12:
            return 'r3b: river junction jump %.0f' % pc['max_jump']
        if pc['compact']['area'] < PLAN_RECT[size]:
            return 'r3b: plan city %d < %d' % (pc['compact']['area'], PLAN_RECT[size])
        return None
    accept.outline_check = getattr(base, 'outline_check', None)     # R2b: base runs first, so its early part too
    return accept


def makro_seed(size, seed):
    return MAKRO_BASE[size]+int(seed)


PLAN_ATTEMPTS = 600


def plan_dir(size):
    return WORK/'plans'/size


def par_ctx(size):
    """R2b: context of the parallel plan search (makro_v2.generate ctx); None (serial) when the size context
    was patched by another module (groessen_r3.par_ctx)."""
    if size == 'XL':
        return ('stadtkern_r3b', 'par_context', (size,))
    import groessen_r3 as r3
    return ('stadtkern_r3b', 'par_context', (size,)) if r3.par_ctx(size) else None


def par_context(size):
    """Worker side of par_ctx: the contexts of run_plan entered for good, same nesting -> same accept hook."""
    stadtkern_plan(size).__enter__()
    if size == 'XL':
        import generator_v3 as g3
        return city_accept(size, g3.plan_check)
    import groessen_r3 as r3
    r3.makro_size(size).__enter__()
    return city_accept(size, r3.plan_accept(size))


def run_plan(size, seed, rank=0):
    """Accepted Stadtkern plan of rank `rank` (cache work/r3b/plans/<G>/seed-<n>[-r<k>].pkl).
    XL: the plan in makro_v2 format (generator_v3 scales it); L/M: the zoomed plan (groessen_r3 format)."""
    import makro_v2 as mk
    d = plan_dir(size)
    d.mkdir(parents=True, exist_ok=True)
    f = d/(f'seed-{seed}.pkl' if rank == 0 else f'seed-{seed}-r{rank}.pkl')
    if f.exists():
        o = pickle.loads(f.read_bytes())
        if o.get('r3b') == VERSION:
            return o
    t0 = time.time()
    start, log = 0, []
    if rank > 0:
        prev = run_plan(size, seed, rank-1)
        if prev.get('gate_fail'):
            return prev
        start, log = prev['attempt']+1, list(prev.get('attempt_log', []))
    keep = mk.KEEP+('r2_plain', 'r3_plain', 'r3_metrics', 'r3b_plan_city', 'r3b_core')
    with stadtkern_plan(size):
        if size == 'XL':
            import generator_v3 as g3
            o = mk.generate(makro_seed(size, seed), PLAN_ATTEMPTS, accept=city_accept(size, g3.plan_check),
                            need_bays=g3.HARBOUR_BAYS, start=start, log=log, ctx=par_ctx(size))
            o = {k: o[k] for k in keep if k in o}
        else:
            import groessen_r3 as r3
            with r3.makro_size(size):
                o = mk.generate(makro_seed(size, seed), PLAN_ATTEMPTS, accept=city_accept(size, r3.plan_accept(size)),
                                need_bays=r3.SIZES[size]['harbours'], start=start, log=log, ctx=par_ctx(size))
            o = {k: o[k] for k in keep if k in o}
            z = r3.zoom(o, size)
            z['metrics'] = r3.plan_metrics(z, size) if not o.get('gate_fail') else o.get('r3_metrics')
            z.update(virtual_attempt=o['attempt'], seed_size=seed)
            o = z
    o.update(r3b=VERSION, rank=rank, seconds=round(time.time()-t0, 1), makro_seed=makro_seed(size, seed),
             island_type='stadtkern')
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(pickle.dumps(o))
    tmp.replace(f)
    return o


# ================================================================== 4. terrain / build / gate (existing pipelines + hooks)
XL04 = 'roman_island_extralarge_04'
L_SHARE = .75            # task: Stadtkern-L >= 75 % of the XL04 value


def city_limit(size):
    """Gate minimum of the compact city rectangle (tiles) for a Stadtkern island, None = not gated."""
    og = og_ref()
    ref = og[XL04]['compact']['area']
    # M (rare Stadtkern): at least the best OG-M island (the XL04 scale does not fit a 320 map island)
    m_best = max(v['compact']['area'] for k, v in og.items() if 'medium' in k)
    return {'XL': ref, 'L': int(math.ceil(L_SHARE*ref)), 'M': m_best}.get(size)


def seed_dir(size, seed):
    return WORK/size/f's{int(seed):03d}'


def gate_dir(size, seed, kind):
    """Seed folder work/r3b/<G>/s<nnn> for both types (r3b.2: zerklueftet seeds are rebuilt with the hard
    slot rule; r3b.1 reused the unchanged generator's R2 / R3 folders)."""
    return seed_dir(size, seed)


def a7m_of(size, seed, kind):
    """Exported island of a seed (same layout for generator_v3 and groessen_r3 builds)."""
    return (gate_dir(size, seed, kind)/'build'/'[Map] Sinus Viridis (TAMPER)'/'data/sinus_viridis/vg3'/XL04 /
            (XL04+'.a7m'))


def _city_gate(size, seed, res, a7m):
    r, _ = measure_a7m(a7m)
    lim = city_limit(size)
    res.setdefault('values', {})['city'] = {k: r[k] for k in ('rect', 'compact', 'square', 'buildable', 'slots')}
    res['values']['city_compact_tiles'] = r['compact']['area']
    res.setdefault('gates', {})['city_compact_tiles'] = dict(value=r['compact']['area'], rule=['>=', lim],
                                                            ok=bool(r['compact']['area'] >= lim))
    if r['compact']['area'] < lim:
        res['failed'] = list(res.get('failed', []))+['city_compact_tiles']
        res['passed'] = False
    return res


def _slot_gate(size, res):
    """Hard slot rule (slots_r3b): class targets of OG mine / river sites, no 1.11 rest positions."""
    import slots_r3b as S3
    rows = S3.slot_gate(size, res.get('values', {}))
    res.setdefault('gates', {}).update(rows)
    bad = [k for k, r in rows.items() if not r['ok']]
    if bad:
        res['failed'] = list(res.get('failed', []))+[k for k in bad if k not in res.get('failed', [])]
        res['passed'] = False
    return res


def hook(size, seed=None, kind='stadtkern', target=None):
    """Point generator_v3 (XL) / groessen_r3 (L, M) at the r3b folders and children (this process); Stadtkern
    seeds also at the Stadtkern plans.  Every seed gets the hard slot rule (slots_r3b): class targets in the
    terrain stage, cloned slot objects in the build, pre-gate and gate rows."""
    import makro_v2 as mk
    import generator_v3 as g3
    import groessen_r3 as r3
    import slots_r3b as S3
    if getattr(g3, '_r3b_hooked', None) == (size, kind):
        return
    assert getattr(g3, '_r3b_hooked', None) is None, ('one hook per process', g3._r3b_hooked, size, kind)
    g3._r3b_hooked = (size, kind)
    os.environ['R3B_KIND'] = kind                 # children: Stadtkern plan hook only for Stadtkern seeds
    me = str(BASE/'stadtkern_r3b.py')
    import f1_export
    if seed is not None and (size in ('XL', 'L') or (size in f1_export.SM and f1_export.SM_ON)):
        import slots_v2
        os.environ['V2_SEED'] = str(seed)
        os.environ['F1_MINE_CAP_PATH'] = str((target or seed_dir(size, seed))/slots_v2.F1_CAP)
        os.environ['F1_SIZE'] = size
        slots_v2.clear_mine_cap()
    want = S3.slot_targets(size)                  # V2 (#879): seed draw (V2_SEED), else #290
    if size == 'XL':
        if kind == 'stadtkern':
            mk.run_seed = lambda s, rank=0: run_plan('XL', s, rank)
        g3.seed_dir = lambda s: seed_dir('XL', s)
        # cheap pre-gate before the build: class targets instead of 7 river / 10 mine sites
        r3.patch_source(g3, 'generate', [(
            "if at['og_river_sites'] < 7 or at['og_mine_sites'] < 10:",
            "if at['og_river_sites'] < R3B_RIVER or at['og_mine_sites'] < R3B_MINE():")],
            dict(R3B_RIVER=want['river'], R3B_MINE=lambda: S3.slot_targets(size)['mine']))   # F1: cap after terrain
    else:
        if kind == 'stadtkern':
            r3.run_plan = lambda sz, s, rank=0: run_plan(sz, s, rank)
        r3.seed_dir = lambda sz, s: seed_dir(sz, s)
        _r3_slot_targets(r3)
    orig_run = g3._run

    def run(cmd, log):
        cmd = [str(c) for c in cmd]
        if cmd[1].endswith('run_v16.py'):
            cmd = [cmd[0], me, '_xl_terrain']+cmd[2:]
        elif cmd[1].endswith('build_sinus_viridis_16.py'):
            cmd = [cmd[0], me, '_xl_build']+cmd[2:]
        elif cmd[1].endswith('groessen_r3.py'):
            cmd = [cmd[0], me, '_r3']+cmd[2:]
        return orig_run(cmd, log)
    g3._run = run
    if size == 'XL':
        orig_gate = g3.gate

        def gate(s, package_check=None):
            res = _slot_gate('XL', orig_gate(s, package_check))
            if kind == 'stadtkern':
                res = _city_gate('XL', s, res, g3.build_paths(s)[2])
            import shutil
            shutil.rmtree(g3.seed_dir(s)/'package', ignore_errors=True)    # byte copy of the build (disk)
            return res
        g3.gate = gate
    else:
        orig_gate = r3.gate

        def gate(sz, s, package_check=None):
            res = _slot_gate(sz, orig_gate(sz, s, package_check))
            return _city_gate(sz, s, res, r3.build_paths(sz, s)[2]) if kind == 'stadtkern' else res
        r3.gate = gate


def _r3_slot_targets(r3):
    """groessen_r3: slot counts of the size = class targets (template objects are cloned up to them), river
    minimum = target (all OG sites)."""
    import slots_r3b as S3
    if getattr(r3.template_slots, '_r3b', False):
        return
    orig_ts = r3.template_slots

    def template_slots(size):
        t = dict(orig_ts(size))
        w = S3.slot_targets(size)
        t.update(river=max(t['river'], w['river']), mine=max(t['mine'], w['mine']), template_river=t['river'],
                 template_mine=t['mine'])
        return t
    template_slots._r3b = True
    r3.template_slots = template_slots
    r3.river_min = lambda size: S3.slot_targets(size)['river']


def generate(size, seed, reuse=True):
    """Seed -> island type -> gate result with the city rectangle.  Zerklueftet seeds run the R2 / R3 generator
    (generator_v3 / groessen_r3) with the hard slot rule only, Stadtkern seeds additionally the Stadtkern plan
    and the city-rectangle gate; both in work/r3b/<G>/s<nnn> (r3b.2)."""
    import generator_v3 as g3
    import groessen_r3 as r3
    kind = island_type(size, seed)
    t0 = time.time()
    gd = gate_dir(size, seed, kind)
    res = None
    if reuse and (gd/'gate.json').exists():
        old = json.loads((gd/'gate.json').read_text())
        import raender_b2
        b2_ok = (old.get('values') or {}).get('b2_version') == raender_b2.VERSION     # B2 gate inside
        import plateau_b3
        b3_ok = size not in plateau_b3.REACH_SIZES or old.get('b3') == plateau_b3.VERSION    # B3 terraces / reach + gate
        import f1_export
        f1_ok = f1_export.compatible(old, size)
        if old.get('passed') is not None and old.get('r3b') == VERSION and b2_ok and b3_ok and f1_ok:
            res = old
            res['reused'] = True
    if res is None:
        hook(size, seed, kind)
        res = g3.generate(seed) if size == 'XL' else r3.generate(size, seed)
    a7m = a7m_of(size, seed, kind)
    if res.get('reused') and kind == 'stadtkern' and a7m.exists() and res.get('attempts'):
        # re-evaluate the city gate of a reused Stadtkern result (current limit and rule format)
        was = res.get('passed') or res.get('failed') == ['city_compact_tiles']
        res['failed'] = [f for f in res.get('failed', []) if f != 'city_compact_tiles']
        res['passed'] = bool(was and not res['failed'])
        res = _city_gate(size, seed, res, a7m)
    if kind == 'zerklueftet' and a7m.exists() and res.get('passed') is not None:
        r, _ = measure_a7m(a7m)
        res.setdefault('values', {})['city'] = {k: r[k] for k in ('rect', 'compact', 'square', 'buildable', 'slots')}
        res['values']['city_compact_tiles'] = r['compact']['area']
    res.update(size=size, seed=seed, island_type=kind, r3b=VERSION, city_limit=city_limit(size) if kind == 'stadtkern' else None)
    if kind == 'stadtkern':
        p = run_plan(size, seed, max([a.get('plan', 0) for a in res.get('attempts', [])] or [0]))
        res['plan_city'] = p.get('r3b_plan_city')
        res['plan_core'] = p.get('r3b_core')
    reused = res.pop('reused', False)
    if True:                                     # r3b.2: every seed has its own r3b folder
        (gd/'gate.json').write_text(json.dumps(res, indent=2, default=str))
    res['reused'] = reused
    res['r3b_seconds'] = round(time.time()-t0, 1)
    return res


def _row(res):
    v = res.get('values', {})
    c = v.get('city', {})
    return dict(size=res['size'], seed=res['seed'], type=res['island_type'], passed=res.get('passed'),
                failed=res.get('failed'), reused=bool(res.get('reused')),
                compact=c.get('compact', {}).get('area'), compact_wh=[c.get('compact', {}).get('w'), c.get('compact', {}).get('h')],
                rect=c.get('rect', {}).get('area'), square=c.get('square', {}).get('area'),
                buildable_gate=v.get('buildable_land_tiles'), mines=v.get('og_mine_sites'), rivers=v.get('og_river_sites'),
                river_fill=v.get('own_river_fill'), kontor_bays=v.get('kontor_bays'), slot_objects=v.get('slot_objects'),
                plan_city=(res.get('plan_city') or {}).get('compact', {}).get('area'),
                times=res.get('times'), seconds=res.get('r3b_seconds'))


def _batch_one(args):
    size, seed = args
    t = time.time()
    try:
        return _row(generate(size, seed))
    except Exception as e:                       # noqa: BLE001  (ledger keeps the error, batch continues)
        import traceback
        return dict(size=size, seed=seed, type=island_type(size, seed), passed=False, error=repr(e),
                    trace=traceback.format_exc()[-1500:], seconds=round(time.time()-t, 1))


def batch(jobs_list, jobs, ledger):
    """Process pool (one fresh process per seed: hooks are process-global), fsynced JSONL ledger, resumable."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    led = Path(ledger)
    led.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if led.exists():
        for line in led.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r['size'], r['seed']))
    todo = [j for j in jobs_list if tuple(j) not in done]
    import makro_v2 as mk
    mk.set_batch_workers(jobs)                   # R2b: plan-search workers per seed process
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as ex:
        futs = {ex.submit(_batch_one, j): j for j in todo}
        for f in as_completed(futs):
            r = f.result()
            with open(led, 'a') as fh:
                fh.write(json.dumps(r, default=str)+'\n')
                fh.flush()
                os.fsync(fh.fileno())
            print(r['size'], r['seed'], r['type'], 'PASS' if r.get('passed') else 'FAIL', r.get('failed') or r.get('error'),
                  'compact', r.get('compact'), r.get('seconds'), 's', flush=True)


# ================================================================== 5. overview sheet
OG_SHOW = ('roman_island_extralarge_04', 'roman_island_extralarge_01', 'roman_island_large_03', 'roman_island_large_06')


def _cell(gh, city, px, title, lines, col):
    """Own relief render (north up like the game map) with the compact city rectangle (orange) and the largest
    square (yellow); the caption below."""
    from PIL import Image, ImageDraw
    import groessen_r3 as r3
    n = (gh.shape[0]-1)//2
    im = r3._hillshade(gh, n, n).convert('RGB')
    dr = ImageDraw.Draw(im)
    for key, c, w in (('square', (255, 220, 60), 2), ('compact', (255, 110, 0), 4)):
        b = (city.get(key) or {}).get('box')
        if b:
            z0, x0, z1, x1 = b
            dr.rectangle([x0-2, z0-2, x1+1, z1+1], outline=(0, 0, 0), width=w+2)
            dr.rectangle([x0, z0, x1-1, z1-1], outline=c, width=w)
    im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((px, px))
    cell = Image.new('RGB', (px, px+16*len(lines)+22), (245, 243, 238))
    cell.paste(im, (0, 0))
    d2 = ImageDraw.Draw(cell)
    f = r3._font(13)
    d2.rectangle([0, 0, px-1, px-1], outline=col, width=3)
    d2.text((2, px+3), title, fill=col, font=r3._font(14))
    for i, t in enumerate(lines):
        d2.text((2, px+21+i*16), t, fill=(30, 30, 30), font=f)
    return cell


def sheet(out_png, ledger, per_row=10, px=190):
    from PIL import Image, ImageDraw
    import generator_v3 as g3
    import groessen_r3 as r3
    rows = {}
    for line in Path(ledger).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r['size'], r['seed'])] = r
    ref = og_ref()
    xl04 = ref[XL04]['compact']['area']
    fmt = lambda v: f'{v:,}'.replace(',', '.')
    blocks = []
    for size in ('XL', 'L'):
        cells = []
        for (sz, sd), r in sorted(rows.items()):
            if sz != size:
                continue
            a7m = a7m_of(size, sd, r['type'])
            if not a7m.exists():
                continue
            game, _ = g3._load_a7m(a7m)
            gh = g3.island_fields(game)[0]
            city, _ = measure_game(game)
            c = city['compact']
            k = 'K' if r['type'] == 'stadtkern' else 'z'
            ok = r.get('passed')
            col = (0, 120, 0) if ok else (180, 0, 0)
            cells.append(_cell(gh, city, px, f"{size}-{sd:03d} {k} {'PASS' if ok else 'FAIL'}",
                               [f"Rechteck {c['w']}x{c['h']}={fmt(c['area'])}", f"= {c['area']/xl04:.2f} x XL04",
                                f"Quadrat {city['square']['w']}  Bau {fmt(r.get('buildable_gate') or 0)}"], col))
        blocks.append((f'{size}: Seeds 1-20 (K = Stadtkern, z = zerklueftet; orange = groesstes kompaktes Rechteck, '
                       f'gelb = groesstes Quadrat)', cells))
    cells = []
    for name in OG_SHOW:
        game = og_game(name)
        gh = g3.island_fields(game)[0]
        c = ref[name]['compact']
        cells.append(_cell(gh, ref[name], int(px*((gh.shape[0]-1)//2)/512), f"OG {name[13:]}",
                           [f"Rechteck {c['w']}x{c['h']}={fmt(c['area'])}", f"= {c['area']/xl04:.2f} x XL04",
                            f"Quadrat {ref[name]['square']['w']}"], (60, 60, 60)))
    blocks.append(('OG-Referenz (gleicher Massstab): XL04 = Massstab, dazu XL01, L03, L06 (beste OG-L)', cells))
    cw = px+10
    ch = max(c.size[1] for _, cs in blocks for c in cs)+10
    W = per_row*cw+20
    H = 50+sum(30+(-(-len(cs)//per_row))*ch for _, cs in blocks)
    sh = Image.new('RGB', (W, H), (245, 243, 238))
    dr = ImageDraw.Draw(sh)
    dr.text((10, 10), f'R3b Stadtkern: groesstes bebaubares Rechteck (Steigung <= 24 %, kein Fluss/Slot/Kontorstreifen); '
            f'Massstab XL04 = {fmt(xl04)} Kacheln; Stadtkern-Gate XL >= {fmt(city_limit("XL"))}, L >= {fmt(city_limit("L"))}',
            fill=(0, 0, 0), font=r3._font(17))
    y = 44
    for title, cs in blocks:
        dr.text((10, y), title, fill=(0, 0, 0), font=r3._font(16))
        y += 28
        for i, c in enumerate(cs):
            if i and i % per_row == 0:
                y += ch
            sh.paste(c, (10+(i % per_row)*cw, y))
        y += ch+2
    sh.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out_png, optimize=True)
    return out_png


# ================================================================== CLI
def _range(spec):
    out = []
    for part in str(spec).split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b)+1)) if b else [int(a)]
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else 'help'
    WORK.mkdir(parents=True, exist_ok=True)
    kind = os.environ.get('R3B_KIND', 'stadtkern')
    if cmd == '_xl_terrain':                     # child: run_v16 (Stadtkern plan if Stadtkern) + slot targets
        import slots_r3b as S3
        hook('XL', kind=kind)
        S3.install_terrain('XL')
        import konstrukt_a1
        if konstrukt_a1.F1_MINES:
            konstrukt_a1.install_terrain()
        sys.argv = ['run_v16.py']+argv[2:]
        import run_v16
        run_v16.main()
    elif cmd == '_xl_build':                     # child: build_sinus_viridis_16 + cloned slot objects
        import slots_r3b as S3
        S3.install_build('XL')
        sys.argv = ['build_sinus_viridis_16.py']+argv[2:]
        import build_sinus_viridis_16 as B
        B.main()
    elif cmd == '_r3':                           # child: groessen_r3 terrain / build stage (+ Stadtkern plan)
        import slots_r3b as S3
        size = argv[3]
        hook(size, kind=kind)
        import groessen_r3 as r3
        if argv[2] == '_terrain':
            orig_tc = r3.terrain_context

            def terrain_context(sz):
                orig_tc(sz)
                S3.install_terrain(sz)            # after the R3 transplant / river_sites patches
                import konstrukt_a1
                if sz == 'L' and konstrukt_a1.F1_MINES:
                    konstrukt_a1.install_terrain()
            r3.terrain_context = terrain_context
        elif argv[2] == '_build':
            S3.install_build(size)
        sys.argv = ['groessen_r3.py']+argv[2:]
        r3.main(argv[2:])
    elif cmd == 'generate':
        r = generate(argv[2], int(argv[3]), reuse='--rebuild' not in argv)
        print(json.dumps(_row(r), default=str))
    elif cmd == 'batch':
        jl = [(sz, sd) for sz in argv[2].split(',') for sd in _range(argv[3])]
        jobs = int(argv[argv.index('--jobs')+1]) if '--jobs' in argv else 3
        led = argv[argv.index('--ledger')+1] if '--ledger' in argv else str(WORK/'batch.jsonl')
        batch(jl, jobs, led)
    elif cmd == 'sheet':
        led = argv[argv.index('--ledger')+1] if '--ledger' in argv else str(WORK/'batch.jsonl')
        print(sheet(argv[2], led))
    elif cmd == 'plan':
        for size in argv[2].split(','):
            for sd in _range(argv[3]):
                t = time.time()
                o = run_plan(size, sd, int(argv[4]) if len(argv) > 4 else 0)
                print(size, sd, 'attempt', o['attempt'], 'fail', o.get('gate_fail'), 'city', o.get('r3b_plan_city'),
                      'core', o.get('r3b_core'), round(time.time()-t, 1), 's', flush=True)
    elif cmd == 'types':
        for size in ('S', 'M', 'L', 'XL'):
            ty = [island_type(size, sd) for sd in _range(argv[2])]
            print(size, sum(t == 'stadtkern' for t in ty), '/', len(ty),
                  ' '.join('K' if t == 'stadtkern' else '.' for t in ty))
    elif cmd == 'og':
        (WORK/'og-masks').mkdir(parents=True, exist_ok=True)
        og_measure()
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv)
