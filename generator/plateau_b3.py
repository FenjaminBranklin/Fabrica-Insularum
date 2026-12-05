"""B3: plateaus / terraces and aqueduct supply (report reports/generator/b3-plateaus.md, project folder).

the tester 17.11.2026: "die original insel lebte davon dass es unterschiedliche plateaus gab ... im aquaedukt fliesst
das wasser nur nach unten ... wenn die meisten bergzugaenge (wo die wasserquelle ist) im sueden sind, kann ein
grosser teil der insel nicht versorgt werden".

Works on the EXPORTED island (gameplay HeightMap /128, AreaIDs, RiverGrid, a7minfo RandomSlotObjects), so OG
islands and generated islands are measured with the same code.

  plateaus      terrace structure of the open building land (area 8193, dry, grade <= 24 %, no river, > 10
                tiles from the coast): plateau_steps = riser bands (2-tile smoothed grade >= 14 %, >= 150 tiles,
                >= 2 m high), each separating two plateaus; step_share = share of that land on terrace slopes
                (smoothed grade >= 16 %); land_below_sources = share of the building land lower than the median
                mine slot (tester: sources must lie above the settlement land).
  supply        aqueduct model from the game asset (Aqueduct Roman Aqueduct MinGround Main, AqueductHeightLimits):
                the water channel runs MinimumHeight 2.8 .. MaximumHeight 6 m above ground, never uphill and
                at most MaximumSlopePercent 2.5 % downhill; it starts at a mountain slot (Aqueduct Roman Basin
                19691 is built on the mine / mountain slots 2882 / 37926) at most
                MaximumSourceConnectionHeight 4 m above the slot ground.  Interval propagation of the possible
                channel level on a 2-tile grid over island building area (area 8193, rivers may be bridged).
                supply_share = building land within the Aqueduct Roman Distribution radius (36 tiles) of a
                reachable channel cell; reach_share = building land the channel itself can reach.

    python plateau_b3.py og                      OG reference (12 roman XL/L islands) -> work/b3/og-b3.json
    python plateau_b3.py seed <a7m>              one exported island -> JSON
    python plateau_b3.py map <a7m|og:name> <png> diagnostic map (plateaus coloured, supply hatch, sources)
"""
import json
import os
import struct
import sys
from pathlib import Path

import ogdata                  # noqa: F401  first: python-packages / native_io on sys.path
import numpy as np
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, label, maximum_filter,
                           binary_dilation)

BASE = Path(__file__).resolve().parent
OG_REF = BASE/'work/b3/og-b3.json'
VERSION = 'b3.7'               # b3.7 (fix 1): site AreaID patch in the build-area emulation, reach gate +
                               # shave for S / M / VM / VS (tester 18.11.), cut-off lobes get a ramp corridor
                               # generator + gate stamp (b3.2: flat foot, terraced coast, >= 3 rings, mesa shave;
                               # b3.6: buildable risers B3_RISER_CAP .15, no mine slot in the city rect,
                               # flat city floor B3_CORE_FLAT 1.05)
MEASURE_VERSION = 'b3.1'       # measurement on the exported island (unchanged since b3.1: OG reference stays valid)
MINFO = BASE/'work/og-minfo'
MINE_GUIDS = (2882, 37926)
# plateau segmentation
SMOOTH = 2.0                   # tiles: Gaussian on the tile heights before the flatness test (OG micro relief)
RISER = .14                    # smoothed grade of a terrace riser (OG plains: floors ~0-8 %, risers 14-30 %)
RISER_MIN = 150                # tiles: a riser band, not a bump
RISER_DH = 2.                  # m: height of a riser band (p5..p95 of the heights in the band)
# aqueduct (assets.xml, AqueductSegment/AqueductHeightLimits of 'Aqueduct Roman Aqueduct MinGround Main')
AQ_MIN, AQ_MAX, AQ_SRC, AQ_SLOPE = 2.8, 6.0, 4.0, .025
AQ_RADIUS = 36.                # Aqueduct Roman Distribution RadiusDistance
CELL = 2                       # tiles per propagation cell
FED_TILES = 2                  # b3.7 reach_fed: building land within this many tiles of a channel cell (the 2x2 cell
                               # raster drops every boundary row off the even grid: fringe, not missing water)


# ------------------------------------------------------------------ loading
def _slots(meta):
    out, asset = [], None
    for _, n, b, s in ogdata.attributes(meta):
        if 'RandomSlotObjects' not in s:
            continue
        if n == '32768':
            asset = int.from_bytes(b, 'little')
        elif n == 'Position':
            out.append((asset, struct.unpack('<fff', b)))
    return out


def load(spec):
    """spec 'og:<name>' or a path to an exported .a7m (its .a7minfo next to it)."""
    from native_io import db
    spec = str(spec)
    if spec.startswith('og:'):
        name = spec[3:]
        game = db.parse((ogdata.DECODED/name/'gamedata.data').read_bytes())
        cands = sorted(MINFO.rglob(name+'.a7minfo'), key=lambda p: p.parts[-9] if len(p.parts) > 9 else '')
        meta = db.parse(cands[-1].read_bytes())
    else:
        import rda_writer
        p = Path(spec)
        name = p.stem
        game = db.parse(rda_writer.read_rda(p.read_bytes())['gamedata.data'])
        meta = db.parse(p.with_suffix('.a7minfo').read_bytes())
    from native_io import sparse_decode
    raw = np.frombuffer(ogdata.field(game, 'HeightMap', 'HeightMap'), '<i2')
    hw = int(round(raw.size**.5))
    n = (hw-1)//2
    gh = raw.reshape(hw, hw)/128
    area = sparse_decode(game, 'AreaIDs').reshape(n, n)
    river = ogdata.bits(game, 'RiverGrid', n)
    mines = [(x, y, z) for a, (x, y, z) in _slots(meta) if a in MINE_GUIDS]
    return dict(name=name, gh=gh, area=area, river=river, n=n, mines=mines)


def load_pkl(path):
    """Quick look at a terrain.pkl before the build (approximation: river from river_dist, area from the pkl)."""
    import pickle
    t = pickle.loads(Path(path).read_bytes())
    gh = np.asarray(t['h'], float)
    n = (gh.shape[0]-1)//2
    rd = t.get('river_dist')
    river = (rd[1::2, 1::2][:n, :n] < 2.) if rd is not None else np.zeros((n, n), bool)
    mines = [tuple(s['pos']) for s in t.get('og_slot_sites', []) if s['kind'] == 'mine']
    return dict(name=Path(path).stem, gh=gh, area=site_patch(t, build_area(gh, np.asarray(t['area']), rd)),
                river=river, n=n, mines=mines)


def site_patch(t, area):
    """b3.7: the OG slot sites keep their own AreaIDs in the build (slots_v112.apply_patch after encode_game) - the
    emulation must too (L-0234: pre-gate green on the pkl, build reach .960; the patch alone moved the pkl .953 -> .947)."""
    pt = t.get('og_site_patch')
    if not pt or 'area' not in pt:
        return area
    a = np.array(area, copy=True)
    idx = np.asarray(pt['idx']).astype(int)
    ok = idx < a.size
    a.reshape(-1)[idx[ok]] = np.asarray(pt['area'])[ok]
    return a


def build_area(gh, area, rd, channel=2.6):
    """AreaIDs as the build writes them (build_sinus_viridis_16 + _15.encode_game): plan area 8193 stays 8193 only
    where dry, not steeper than .25 (3x3 half-tile max), off the river channel and in one of the 14 biggest such
    groups (> 220 tiles); the rest of the dry land becomes 1 (mountain).  B3 fix 2: risers steeper than .25 are
    unbuildable strips after the build - the aqueduct cannot cross them, the pre-gate on the terrain.pkl must see
    that (terrain.pkl 'area' alone gave reach .988 where the build had .959, XL-0145)."""
    from scipy.ndimage import label as _label
    n = (gh.shape[0]-1)//2
    hc = gh[1::2, 1::2][:n, :n]
    dry = hc > 0
    steep = maximum_filter(np.hypot(*np.gradient(gh, .5)), size=3)[1::2, 1::2][:n, :n] > .25
    dj = (rd[1::2, 1::2][:n, :n]-channel) if rd is not None else np.full((n, n), 99.)
    elig = (area[:n, :n] == 8193) & dry & ~steep & (dj > 1.2)
    groups, _ = _label(elig)
    pop = np.bincount(groups.ravel())
    pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    build = np.isin(groups, order[pop[order] > 220])
    riv = (rd[1::2, 1::2][:n, :n] < channel) & dry if rd is not None else np.zeros((n, n), bool)
    return np.where(build | riv | ~dry & (area[:n, :n] == 8193), 8193, np.where(dry, 1, 0)).astype(area.dtype)


def fields(d):
    gh, area, river = d['gh'], d['area'], d['river']
    gz, gx = np.gradient(gh, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2]       # generator_v3.slope_metrics rule
    hc = gh[1::2, 1::2]
    dry = hc > .3
    isl = (area == 8193) & dry
    riv = binary_dilation(river, iterations=1) if river.any() else np.zeros_like(dry)
    build = isl & ~riv & (grade <= .24)
    return hc, grade, isl, build, riv


# ------------------------------------------------------------------ plateaus
def plateaus(d, F=None):
    """Terrace structure of the open building land.  OG plains are stepped: flat floors separated by risers
    (smoothed grade >= RISER, 2-4 m high, mostly still buildable); the generated plains of 17.11. were one smooth
    ramp / dome.  plateau_steps = riser bands (>= RISER_MIN tiles, >= RISER_DH m high) inside the open building
    land (> 10 tiles from the coast, > 3 from unbuildable ground) - each one separates two plateaus;
    step_share = share of that land on terrace slopes (smoothed grade >= .16)."""
    hc, grade, isl, build, riv = F or fields(d)
    land = hc > .3
    w = gf(land.astype(float), SMOOTH)
    hs = gf(np.where(land, hc, 0.), SMOOTH)/np.maximum(w, 1e-3)
    gz, gx = np.gradient(hs)
    gs = np.hypot(gz, gx)
    inner = build & (edt(land) > 10) & (edt(isl) > 3)
    lab, nl = label(inner & (gs >= RISER), structure=np.ones((3, 3)))
    steps = []
    for i in range(1, nl+1):
        m = lab == i
        if m.sum() < RISER_MIN:
            continue
        h = hc[m]
        dh = float(np.percentile(h, 95)-np.percentile(h, 5))
        if dh >= RISER_DH:
            steps.append(i)
    ys = np.array([y for _, y, _ in d['mines']])
    bh = hc[build]
    res = dict(plateau_steps=len(steps),
               step_share=round(float((inner & (gs >= .16)).sum()/max(inner.sum(), 1)), 4),
               land_below_sources=round(float((bh < np.median(ys)).mean()), 4) if ys.size and bh.size else None,
               build_tiles=int(build.sum()),
               build_h_p10=round(float(np.percentile(bh, 10)), 2) if bh.size else None,
               build_h_p90=round(float(np.percentile(bh, 90)), 2) if bh.size else None,
               source_h_med=round(float(np.median(ys)), 2) if ys.size else None)
    return res, lab, steps


# ------------------------------------------------------------------ aqueduct supply
def _shift(a, dz, dx, fill):
    out = np.full_like(a, fill)
    n0, n1 = a.shape
    out[max(dz, 0):n0+min(dz, 0), max(dx, 0):n1+min(dx, 0)] = a[max(-dz, 0):n0+min(-dz, 0), max(-dx, 0):n1+min(-dx, 0)]
    return out


def reach(d, F=None, max_iter=3000, levels=False):
    """Channel level interval [lo, hi] per CELL x CELL cell; finite = an aqueduct from some mountain slot gets there."""
    hc, grade, isl, build, riv = F or fields(d)
    n = hc.shape[0]
    m = n//CELL
    blk = lambda a: a[:m*CELL, :m*CELL].reshape(m, CELL, m, CELL)
    tmax = blk(hc).max(axis=(1, 3))
    tmin = blk(hc).min(axis=(1, 3))
    ok = blk((isl | riv) & (hc > -1.)).mean(axis=(1, 3)) >= .75
    lo = np.full((m, m), np.inf, np.float32)
    hi = np.full((m, m), -np.inf, np.float32)
    zz, xx = np.mgrid[:m, :m]
    for x, y, z in d['mines']:
        cx, cz = (x/CELL), (z/CELL)
        near = (np.hypot(xx+.5-cx, zz+.5-cz) <= 3./CELL+.75) & ok
        a = np.maximum(y+AQ_MIN, tmax+AQ_MIN)
        b = np.minimum(y+AQ_SRC, tmin+AQ_MAX)
        a = np.maximum(a, y+AQ_MIN)
        s = near & (a <= b)
        lo = np.where(s, np.minimum(lo, a), lo)
        hi = np.where(s, np.maximum(hi, b), hi)
    floor_ = (tmax+AQ_MIN).astype(np.float32)
    ceil_ = (tmin+AQ_MAX).astype(np.float32)
    dirs = [(dz, dx) for dz in (-1, 0, 1) for dx in (-1, 0, 1) if dz or dx]
    it = 0
    for it in range(max_iter):
        changed = False
        for dz, dx in dirs:
            dist = CELL*np.hypot(dz, dx)
            nlo = _shift(lo, dz, dx, np.inf)-AQ_SLOPE*dist
            nhi = _shift(hi, dz, dx, -np.inf)
            a = np.maximum(nlo, floor_)
            b = np.minimum(nhi, ceil_)
            g = ok & (a <= b) & ((a < lo-1e-4) | (b > hi+1e-4))
            if g.any():
                changed = True
                lo = np.where(g, np.minimum(lo, a), lo)
                hi = np.where(g, np.maximum(hi, b), hi)
        if not changed:
            break
    if levels:
        return np.isfinite(lo), it, lo, hi
    return np.isfinite(lo), it


def supply(d, F=None):
    hc, grade, isl, build, riv = F or fields(d)
    n = hc.shape[0]
    R, it = reach(d, F)
    up = np.zeros((n, n), bool)
    m = R.shape[0]
    up[:m*CELL, :m*CELL] = np.repeat(np.repeat(R, CELL, 0), CELL, 1)
    dist = edt(~up) if up.any() else np.full((n, n), 1e9)
    sup = build & (dist <= AQ_RADIUS)
    bt = max(int(build.sum()), 1)
    fed = build & binary_dilation(up, iterations=FED_TILES)
    res = dict(supply_share=round(float(sup.sum()/bt), 4), reach_share=round(float((build & up).sum()/bt), 4),
               reach_fed=round(float(fed.sum()/bt), 4), mine_slots=len(d['mines']), reach_iterations=int(it))
    return res, up, sup


def measure(spec):
    d = load_pkl(spec) if str(spec).endswith('.pkl') else load(spec)
    F = fields(d)
    res = dict(name=d['name'], version=MEASURE_VERSION)
    p, _, _ = plateaus(d, F)
    s, _, _ = supply(d, F)
    res.update(p)
    res.update(s)
    return res


# ------------------------------------------------------------------ generator: terraces in the makro relief
B3 = {'on': os.environ.get('GENERATOR_B3_OFF') != '1'}   # switch (generator_v3.terrain); off = the r3b.7 / b1.3 relief
B3_TOP = (12., 16.)            # m: plain height at the mountain foot above the coast level (OG XL/L build land
                               #    p90 8-21 m; mine slots 6-16 m)
B3_STEP = (4.2, 5.2)           # m: terrace (plateau) height - OG risers 2-4 m, measured >= RISER_DH after smoothing
B3_SPACING = (50., 68.)        # tiles: width of one terrace ring (floor + riser) around the massifs
B3_RISER_W = 9.               # tiles: riser width before the quilt guidance smoothing / grade cap
B3_RAMP_W = 60.                # tiles: riser width on a ramp (4-5 m over ~60 tiles: grade < .1, not a terrace edge)
B3_RAMP_SIGMA = 18.            # tiles: noise scale of the ramp pattern
B3_COAST = .2                  # m/tile: plain height limit rising from the coast
B3_NOISE = 1.2              # m: 35-tile relief noise of the base (extra mesas / bays in the terraces)
B3_WARP = 14.                 # tiles: noise warp of the mountain distances
B3_RIVER_SMOOTH = 30.         # tiles: water level of the re-carved river valleys smoothed along the course
B3_RISER_CAP = .15            # grade cap of the quilt guidance on buildable risers
B3_RIVER_FADE = 0.            # tiles: terrace levels fade towards a kept river (35 tried: cost 1-7 OG river sites, off)
B3_VALLEY = .12               # m/tile: valley wall beyond the 4-tile river floodplain (makro_v2: .12 everywhere -
                               #   a 40-tile-wide cut through a 5 m terrace, parallel to the river)
B3_CORE_MARGIN = 1.6           # protected city square = this x the Stadtkern gate minimum (tiles)
B3_CORE_CAP = .16             # riser grade cap inside the protected city square (b3.4: .12 -> step_share red on every
                               # Stadtkern island; .16 keeps the risers just at the step_share grade)
B3_CORE_BLUR = 20.            # tiles: blur of the Stadtkern rectangle weight (no riser cap raise inside)
B3_BAY = .22                  # m/tile: rise of the harbour-bay ramp beyond the bay radius
B3_CORE_RAMP = 0.              # Stadtkern: risers become ramps in a square of this x the city minimum (0 = off)
B3_CORE_FLAT = 1.05           # Stadtkern: one flat terrace floor under this x the city minimum (0 = off; city
                               # rect + B3 green in 3 / 6 terrain tests, off 1 / 6; work/b3/t/cf0 cf105 cf12)
B3_MINE_NOT_CORE = True        # slots_v112.mine_sites: no mine slot in the Stadtkern plan rectangle
B3_FOOT_FLAT = 1.             # warp fades in over this x spacing from the foot (0 = off, b3.1)
B3_COAST_STEPS = True         # the coast rise as terraces (False = uniform rise, b3.1)
B3_MIN_STEPS = 3               # minimum number of terrace rings near each massif
B3_FIT = (.8, 0., 30.)        # b3.7 narrow plains: if the B3_FIT[0] quantile of the plain's foot distance is below
                               # B3_FIT[1] x spacing, the rings shrink to fit nsteps (spacing >= B3_FIT[2] tiles)
B3_FLOOR = .15                 # floors keep this share of the underlying fall (drainage, not dead flat)
if os.environ.get('B3_TUNE'):  # research only (work/b3 tuning runs): JSON overrides of the B3_* constants above
    globals().update({k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(os.environ['B3_TUNE']).items()
                      if k.startswith('B3_')})


def _sm(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def _core_weight(plan, n, margin, blur):
    """Smooth weight of a centred square of margin x the Stadtkern city minimum (tiles) in the plan rectangle."""
    box = ((plan.get('r3b_plan_city') or {}).get('compact') or {}).get('box')
    if box is None:
        return None
    import stadtkern_r3b
    lim = stadtkern_r3b.city_limit(plan.get('size', 'XL')) or 0
    z0, x0, z1, x1 = [int(v) for v in box]
    side = int(np.ceil(np.sqrt(margin*lim)))
    cz, cx = (z0+z1)//2, (x0+x1)//2
    hz, hx = min(side, z1-z0)//2, min(side, x1-x0)//2
    C = np.zeros((n, n))
    C[max(cz-hz, 0):cz+hz, max(cx-hx, 0):cx+hx] = 1.
    return np.clip(2*gf(C, blur), 0, 1)


def terrace_plan(plan, H, zone, keep, rng):
    """B3: plain relief of a scaled / zoomed makro plan rebuilt as OG-like terraces.

    OG plains rise towards the mountains (the mine / aqueduct slots sit 3-6 m above the median building land)
    and step down to the coast in 2-4 m terraces.  The makro plain drained to the river mouths and (Stadtkern) was
    domed in the middle, so slots ended up at or below the settlement land and there were no terraces.
      base   h0 + top * exp(-dm/B3_FALL) * sm((dc-8)/40)**.5, dm = distance to the massifs and their foothill
             zone (not where a kept river leaves them; warped by 25-tile noise, no rim hills: the Stadtkern keeps
             straight rim edges around its core): highest at the mountain foot, falling to the coast (+ 35-tile
             noise, only downward at the foot),
             Gaussian B3_BASE_SMOOTH (organic plateau edges, no polygonal contours)
      steps  staircase of the base: floors keep B3_FLOOR of the fall, risers take B3_RISER of each step
      rivers valleys of the kept rivers re-carved into the new relief (water smoothed + monotone down, banks .12
             m/tile for 4 tiles, then B3_VALLEY)
      core   no dome and no special shape in the Stadtkern rectangle; in a centred square of B3_CORE_MARGIN x the
             city gate minimum (blurred weight) the riser cap is B3_CORE_CAP (city rectangle: every tile <= 24 %)
      bays   the beach ramps of makro_v2 (harbour bays stay low)
      zone   massifs / rim follow the plain change near the foot (no ditch / wall at the mountain foot)
    Returns H and info incl. gcap (riser cells may be steeper than the .12 plain cap of generator_v3.target)."""
    import makro_v2 as mk
    import grund_g1
    import minen_f3
    roman_ground = grund_g1.GROUND_ON and minen_f3.klass(plan.get('size')) not in minen_f3.DLC_CLASSES
    land = plan['land']
    n = land.shape[0]
    massif = plan.get('massif')
    if massif is None or not massif.any():
        massif = zone
    plain = land & ~zone
    dc = edt(land)
    dm = edt(~(massif & land))
    mz = land & ((massif & land) | (zone & (dm < 30)))     # mountain incl. its foothill zone: the plain peaks at its foot
    lines = [np.asarray(plan['lines'][i], float).copy() for i in keep]
    if lines:                                  # ... but not where a kept river leaves the mountain (no mine slot there:
        rdp, rwp, _ = mk.rasterize_lines(lines, 80.)       # slots_v112 keeps 16 tiles from rivers) - valleys drain
        mz_src = mz & (rdp > rwp/2+20)
        if mz_src.sum() > .3*mz.sum():
            mz = mz_src
    dm2 = edt(~mz)
    top = rng.uniform(*B3_TOP)*plan.get('zoom', 1.)**.5
    step = rng.uniform(*B3_STEP)
    minimum_steps = max(B3_MIN_STEPS, 4) if roman_ground else B3_MIN_STEPS
    nsteps = max(minimum_steps, int(round(top/step)))
    step = min(step, top/nsteps)           # fix 2: at least B3_MIN_STEPS rings (2 rings: L-0234 had 0-2 risers)
    spacing = rng.uniform(*B3_SPACING)*plan.get('zoom', 1.)**.5
    foot_q = float(np.quantile(dm2[plain], B3_FIT[0])) if plain.any() else 0.
    spacing0 = spacing
    if B3_FIT[1] and foot_q < B3_FIT[1]*spacing:  # b3.7: narrow (craggy) plains - fewer than B3_FIT[1] rings fit
        spacing = max(foot_q/(nsteps+.3), min(B3_FIT[2]*plan.get('zoom', 1.)**.5, spacing))   # (L-0003: 2 risers)
    h0 = .8
    # terrace rings around every massif: floor k spans the (noise-warped) distance band [k, k+1) x spacing from the
    # mountain foot, the highest floor at the foot (the mine / aqueduct slots sit there), each ring one riser lower.
    # (distances warped by 25-tile noise: the Stadtkern keeps zone edges straight around its core - terrace edges
    # parallel to them would be geometric lines)
    warp = B3_WARP*mk.noise(rng, 25, (n, n))
    if B3_FOOT_FLAT:            # fix 2: no warp at the mountain foot - the whole foot is the top floor, so a mine /
        warp = warp*_sm(dm2/(B3_FOOT_FLAT*spacing))    # aqueduct slot anywhere on it is not below a nearby mesa
    dmw = np.maximum(dm2+warp, 0)
    cont = np.clip(nsteps-dmw/spacing, 0, nsteps)          # continuous terrace index: nsteps at the foot, 0 far out
    if lines and B3_RIVER_FADE:   # river valleys stay low: no plateau beside a river whose mountain foot has no slot
        cont = cont*_sm((rdp-rwp/2-4)/B3_RIVER_FADE)          # (slots keep 16 tiles from rivers: no water source)
    wcf = _core_weight(plan, n, B3_CORE_FLAT, 26. if roman_ground else 6.) if B3_CORE_FLAT else None
    if wcf is not None and (wcf > .99).any():
        c0 = np.floor(np.median(cont[wcf > .99]))+.3
        if not roman_ground:
            cont = cont*(1-wcf)+c0*wcf
    else:
        wcf = None
    k = np.floor(cont)
    r = cont-k
    # ramps: on ~1/4 of every ring the riser is a gentle ramp (grade < RISER) - road access between the plateaus
    # (OG plateaus are connected) and it splits the rings into separate terrace edges
    ramp = _sm((mk.noise(rng, B3_RAMP_SIGMA, (n, n))-.55)/.4)
    wr = np.minimum((B3_RISER_W+(B3_RAMP_W-B3_RISER_W)*ramp)/spacing, .9)
    if B3_CORE_RAMP:            # fix 3: inside a square of B3_CORE_RAMP x the Stadtkern city minimum the risers are
        wcr = _core_weight(plan, n, B3_CORE_RAMP, 8.)      # ramps (the city rectangle needs every tile <= 24 %,
        if wcr is not None:                                # XL-0145 city_compact_tiles); terraces stay around it
            wr = wr*(1-wcr)+.9*wcr
    T = k+_sm((r-(1-wr))/wr)
    Ht = h0+step*(T+B3_FLOOR*(cont-T))                        # floors keep a gentle fall (drainage)
    if roman_ground and wcf is not None:
        # Merge the city floor into the constructed terraces in height space.
        # Quantizing the blend would put a near-straight riser around the core.
        Ht += wcf*(h0+step*c0-Ht)
    nz = mk.noise(rng, 35, (n, n))
    Ht = Ht+B3_NOISE*np.where(nz > 0, nz*(1-cont/nsteps), nz)*_sm(dc/25)   # never above the slots at the foot
    # the coast stays low (cliff coast: the OG coast table takes over within 15 tiles)
    cap = h0+B3_COAST*np.maximum(dc+.5*warp-6, 0)
    if B3_COAST_STEPS:          # fix 2: the coast rise is terraced too (small / craggy islands are mostly coast
        cc = (cap-h0)/step      # rise: a uniform 12-20 % slope had no riser at all, L-0086 0 steps)
        kc = np.floor(cc)
        wrc = np.minimum((B3_RISER_W+(B3_RAMP_W-B3_RISER_W)*ramp)*B3_COAST/step, .9)
        Tc = kc+_sm((cc-kc-(1-wrc))/wrc)
        cap = h0+step*(Tc+B3_FLOOR*(cc-Tc))
    Ht = np.minimum(Ht, cap)
    # beach ramps of the harbour bays (steeper outside the bay than makro_v2's .13 and noise-warped: the old ramp
    # reached 60+ tiles inland and its large circles became straight plateau edges)
    zz, xx = np.mgrid[:n, :n]+.5
    for b in plan['bays']:
        rr = np.hypot(xx-b['c'][0], zz-b['c'][1])+warp
        Ht = np.minimum(Ht, .35+.07*dc+B3_BAY*np.maximum(rr-b['r'], 0))
    # Stadtkern rectangle (plan r3b_plan_city): no special shape (a box-shaped riser pattern would be a
    # geometric artefact); risers are capped at B3_RISER_CAP, i.e. stay buildable, so the city rectangle keeps
    box = ((plan.get('r3b_plan_city') or {}).get('compact') or {}).get('box')
    core = [int(v) for v in box] if box is not None else None
    # river valleys of the kept rivers, cut into the new relief
    Hv = np.full((n, n), np.inf)
    from scipy.ndimage import map_coordinates
    for L in lines:
        g = map_coordinates(gf(Ht, 3), [L[:, 1]-.5, L[:, 0]-.5], order=1, mode='nearest')
        lvl = np.minimum.accumulate(g-.4)
        # an even fall through the terraces (OG river sections are matched by their fall; no step at a riser)
        from scipy.ndimage import gaussian_filter1d
        ds = float(np.median(np.hypot(*np.diff(L[:, :2], axis=0).T))) if len(L) > 2 else 1.
        lvl = np.minimum.accumulate(gaussian_filter1d(lvl, B3_RIVER_SMOOTH/max(ds, .1), mode='nearest'))
        L[:, 2] = np.maximum(lvl, 0.)
        d1, w1, l1 = mk.rasterize_lines([L], 140.)
        Hv = np.minimum(Hv, np.where(d1 <= w1/2, l1-.35+.2*_sm(d1/np.maximum(w1/2, 1)),
                                     l1+.25+.12*np.maximum(d1-w1/2, 0)+(B3_VALLEY-.12)*np.maximum(d1-w1/2-4, 0)
                                     - .4*_sm(1-(d1-w1/2)/2)))
    Hp_new = np.minimum(Ht, Hv)
    Hp_new = np.maximum(Hp_new, .3)
    # plain: new relief; zone: old relief + the plain change carried ~15 tiles up the mountain foot
    D = np.where(plain, Hp_new-H, 0.)
    if plain.any():
        dist, (iz, ix) = edt(~plain, return_indices=True)
        Dz = D[iz, ix]*np.exp(-dist/15.)
    else:
        Dz = np.zeros_like(D)
    Hout = np.where(plain, Hp_new, np.where(land, np.maximum(H+np.maximum(Dz, 0), .3), H))
    # cells where a riser runs: the quilt guidance may be steeper there than the .12 plain cap
    gz, gx = np.gradient(Ht)
    riser = plain & (np.hypot(gz, gx) > .1) & (ramp < .5)
    from scipy.ndimage import binary_dilation as bd
    # The full G1 profile limits native grain and terrace rise together.
    riser_cap = max(B3_RISER_CAP, .17) if roman_ground else B3_RISER_CAP
    gcap = np.where(bd(riser, iterations=8), riser_cap, 0.)
    if core is not None:          # Stadtkern rectangle: lower riser cap B3_CORE_CAP (the city rectangle needs every
        C = np.zeros((n, n))      # tile <= 24 % incl. the OG detail); smooth weight, no box edge.
        z0, x0, z1, x1 = core     # Only a centred square of B3_CORE_MARGIN x the gate's city minimum, not the whole
        import stadtkern_r3b      # (often 2-3x larger) plan rectangle: the terraces stay around it
        lim = stadtkern_r3b.city_limit(plan.get('size', 'XL')) or 0
        side = int(np.ceil(np.sqrt(B3_CORE_MARGIN*lim)))
        cz, cx = (z0+z1)//2, (x0+x1)//2
        hz, hx = min(side, z1-z0)//2, min(side, x1-x0)//2
        C[max(cz-hz, 0):cz+hz, max(cx-hx, 0):cx+hx] = 1.
        wcap = np.clip(2*gf(C, B3_CORE_BLUR), 0, 1)
        gcap = np.where(gcap > 0, gcap*(1-wcap)+B3_CORE_CAP*wcap, 0.)
    gcap = gcap.astype(np.float32)
    info = dict(version=VERSION, top=round(float(top), 2), step=round(float(step), 2), steps=nsteps,
                spacing=round(float(spacing), 1), spacing0=round(float(spacing0), 1), foot_q=round(foot_q, 1), core=core,
                riser_tiles=int(riser.sum()), plain_mean_change=round(float(D[plain].mean()), 2) if plain.any() else 0.)
    return Hout.astype(np.float32), dict(info=info, gcap=gcap)


# ------------------------------------------------------------------ OG reference and gate
B3_SHAVE = {'on': True, 'target': .975, 'min_blob': 12, 'iters': 5, 'margin': .3, 'max_dz': 6., 'near': 20, 'keep_sites': 16.,
            'keep_river': 10.}
# b3.7: a cut-off lobe (unreachable building land, not too high, a mountain / steep band between it and the reachable
# land) gets a ramp corridor through the band - kept only if the reach of the island rises (trial per iteration)
B3_LOBE = {'on': True, 'min_tiles': 25, 'min_len': 12., 'max_gap': 60., 'half_w': 5., 'taper': 4., 'max_grade': .14, 'max_dz': 7.,
           'per_iter': 6, 'tries': 12, 'site_soft': True}


def _lobe_corridors(gh, hc, area, build, up, lab, cut, wkeep_, rd, cfg, info, tgt=None, blobs=None):
    """Ramp corridors from cut-off lobes (label ids in cut) to the nearest reachable building land; edits gh / area
    in place, returns the number of corridors.  The corridor follows a straight line, rises linearly between the two
    ground heights (grade <= max_grade) and is an offset of the smoothed surface (the quilted OG detail stays); the
    plan area of its core becomes building land.  Never through water, a river or an OG slot site (wkeep)."""
    n = hc.shape[0]
    if tgt is None:
        tgt = build & up & (wkeep_ >= .5)       # corridor end on reachable land off the OG sites
    if blobs is None:
        blobs = [lab == b for b in sorted(cut, key=lambda b: -int((lab == b).sum()))[:cfg['per_iter']]]
    if not tgt.any():
        return 0
    dist, (iz, ix) = edt(~tgt, return_indices=True)
    hs = gf(hc, 2.)
    zz, xx = np.mgrid[:n, :n]+.5
    D = np.zeros((n, n), np.float32)
    W = np.zeros((n, n), np.float32)
    core_all = np.zeros((n, n), bool)
    made = 0
    skip = info.setdefault('lobe_skip', {})

    def _try(pz, px):
        """One straight ramp from lobe tile (pz, px) to the nearest reachable tile: (core, w, dz) or a skip reason."""
        gap = float(dist[pz, px])
        if not 0. < gap <= cfg['max_gap']:
            return 'gap'
        qz, qx = int(iz[pz, px]), int(ix[pz, px])
        L = float(np.hypot(qz-pz, qx-px))
        vz, vx = (qz-pz)/L, (qx-px)/L
        cl = lambda v: min(max(int(round(v)), 0), n-1)
        # a short steep band (M-0010: 2-4 tiles of riser > .25 next to the lobe): the ramp reaches further into the
        # lobe and into the reachable land until its grade is <= max_grade (and at least min_len long)
        for _ in range(8):
            dh = abs(float(hs[cl(qz), cl(qx)]-hs[cl(pz), cl(px)]))
            e = max(0., max(dh/cfg['max_grade'], cfg['min_len'])-L)/2.
            if e < .5 or L+2*e > cfg['max_gap']+20:
                break
            pz, px, qz, qx = pz-e*vz, px-e*vx, qz+e*vz, qx+e*vx
            L += 2*e
        hp, hq = float(hs[cl(pz), cl(px)]), float(hs[cl(qz), cl(qx)])
        if abs(hq-hp)/max(L, 1.) > cfg['max_grade']:
            return 'grade'
        # projection on the segment p -> q (extended by the half width into the lobe / the reachable land)
        t = (zz-.5-pz)*vz+(xx-.5-px)*vx
        tc = np.clip(t, 0., L)
        dperp = np.hypot(zz-.5-(pz+tc*vz), xx-.5-(px+tc*vx))
        ext = (t > -cfg['half_w']) & (t < L+cfg['half_w'])
        core = (dperp <= cfg['half_w']) & ext
        w = np.clip((cfg['half_w']+cfg['taper']-dperp)/cfg['taper'], 0., 1.)*ext
        dz = hp+(hq-hp)*tc/L-hs
        seg = core & (t >= 0) & (t <= L)
        if (hc[seg] <= 0.).mean() > .05:
            return 'water'
        if not cfg.get('site_soft') and (wkeep_[core] < .5).any():
            return 'site'               # OG slot site on the way (road ramps: the offset is just zero on the site)
        if rd is not None and (rd[1::2, 1::2][:n, :n][core] < 3.5).any():
            return 'river'              # never through the river channel (the bank next to it may become a ramp)
        if np.abs(dz[seg]).max() > cfg['max_dz']:
            return 'massif'             # a real massif, not a saddle
        return core, w, dz

    for blob in blobs:
        cand = np.argwhere(blob)
        cand = cand[np.argsort(dist[blob], kind='stable')]
        tried = []
        res = None
        for pz, px in cand:              # nearest first; other start points spaced >= 6 tiles apart
            if any(abs(pz-a)+abs(px-c) < 6 for a, c in tried):
                continue
            tried.append((pz, px))
            res = _try(int(pz), int(px))
            if not isinstance(res, str):
                break
            skip[res] = skip.get(res, 0)+1
            if len(tried) >= cfg['tries']:
                break
        if res is None or isinstance(res, str):
            continue
        core, w, dz = res
        sel = w > W
        D[sel], W[sel] = dz[sel], w[sel]
        core_all |= core & (hs > .6) & (wkeep_ > .5)
        made += 1
    if not made:
        return 0
    Dt = gf(D*W, 1.)*wkeep_
    D2 = np.zeros_like(gh)
    D2[:2*n, :2*n] = np.repeat(np.repeat(Dt, 2, 0), 2, 1)
    gh += gf(D2, 1.)
    a = area[:n, :n]
    a[core_all & (a == 1)] = 8193
    info['lobe_tiles'] = info.get('lobe_tiles', 0)+int(core_all.sum())
    return made


B3_DESPECK = {'on': True, 'max_tiles': 30, 'iters': 4, 'river': 2.7, 'sigma': 1.5}


def _despeck(gh, out, rd, wsite, info):
    """b3.7: small unbuildable specks inside the building land (plan area 8193, but a micro bump steeper than .25 ->
    area 1 in the build) cut the aqueduct cells around them (M plans: 180-310 speck tiles in 24-57 groups, OG L03: 18
    in 6; build in non-aqueduct cells M .033-.056, OG .015).  The bump is smoothed (half-tile Gaussian, blended in
    over 2 tiles) - never on an OG slot site or the river channel."""
    from scipy.ndimage import label as _label
    cfg = B3_DESPECK
    n = (gh.shape[0]-1)//2
    plan = out['area'][:n, :n]                  # view: plan edits go into out['area']
    rdc = rd[1::2, 1::2][:n, :n] if rd is not None else np.full((n, n), 99.)
    tiles = 0
    for _ in range(cfg['iters']):
        hc = gh[1::2, 1::2][:n, :n]
        a = site_patch(out, build_area(gh, np.asarray(out['area']), rd))[:n, :n]
        bad = (a != 8193) & (hc > .3)
        lab, nl = _label(bad)
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        small = np.isin(lab, np.nonzero((sz > 0) & (sz < cfg['max_tiles']))[0])
        tgt = small & (rdc >= cfg['river']) & (wsite >= .99)
        plan[tgt & (plan == 1)] = 8193          # a plan-mountain speck of < max_tiles inside the plain is plain too
        if not tgt.any():
            break
        tiles += int(tgt.sum())
        W = np.clip(gf(binary_dilation(tgt, iterations=2).astype(float), 1.)*2, 0, 1)*wsite
        W2 = np.zeros_like(gh)
        W2[:2*n, :2*n] = np.repeat(np.repeat(W, 2, 0), 2, 1)
        gh[...] = gh*(1-W2)+gf(gh, cfg['sigma'])*W2
    info['despeck_tiles'] = tiles
    return tiles


def _reach_share(gh, out, rd, river, n, mines):
    d = dict(gh=gh, area=site_patch(out, build_area(gh, np.asarray(out['area']), rd)), river=river, n=n, mines=mines)
    F = fields(d)
    R = reach(d, F)[0]
    m = R.shape[0]
    up = np.zeros((n, n), bool)
    up[:m*CELL, :m*CELL] = np.repeat(np.repeat(R, CELL, 0), CELL, 1)
    return float((F[3] & up).sum()/max(int(F[3].sum()), 1))


def shave(out):
    """B3 fix 2 (after the OG slot transplant, run_v16.main): mesas the aqueduct cannot reach are lowered.

    The terraces peak at the mountain foot, but the mine / aqueduct slots only go where an OG mine site fits (coast >
    22, river > 16 tiles, OG window match) - a top floor in front of a foot without a slot stays above every
    source (water only flows downhill, XL-0145 / XL-0778: reach .89-.95).  Per unreachable blob of building land
    (build-area rule of build_area) that lies ABOVE the channel of the reachable land next to it (max channel level
    within B3_SHAVE['near'] tiles - AQ_MIN - margin), the blob is lowered by its p95 excess (<= max_dz) - a smooth
    offset (riser rim included, 3-tile taper), so the quilted OG surface detail stays.  Blobs that are not too high
    but cut off (a lobe behind a mountain) are left alone.  Never within keep_sites tiles of an OG slot site (OG
    location stays exact) or keep_river tiles of a river."""
    from scipy.ndimage import grey_dilation
    cfg = B3_SHAVE
    gh = out['h']
    n = (gh.shape[0]-1)//2
    rd = out.get('river_dist')
    river = (rd[1::2, 1::2][:n, :n] < 2.) if rd is not None else np.zeros((n, n), bool)
    sites = out.get('og_slot_sites', [])
    mines = [tuple(x['pos']) for x in sites if x['kind'] == 'mine']
    info = dict(before=None, after=None, lowered_tiles=0, blobs=0, dz_max=0., iters=0)
    if not mines:
        return info
    zz, xx = np.mgrid[:n, :n]+.5
    keep = np.zeros((n, n), bool)
    for x in sites:
        keep |= np.hypot(xx-x['pos'][0], zz-x['pos'][2]) < cfg['keep_sites']
    if rd is not None:
        keep |= rd[1::2, 1::2][:n, :n] < cfg['keep_river']
    wkeep = 1.-np.clip(gf(keep.astype(float), 3)*2, 0, 1)
    wkeep[keep] = 0.
    ksite = np.zeros((n, n), bool)              # b3.7 lobe corridors / despeck: the copied OG site tiles + 2 (a
    pt = out.get('og_site_patch')               # corridor may run along a bank or past a site, not through it)
    if pt is not None and len(pt.get('idx', [])):
        idx = np.asarray(pt['idx']).astype(int)
        flat = ksite.reshape(-1)
        flat[idx[idx < flat.size]] = True
        ksite = binary_dilation(ksite, iterations=2)
    else:
        for x in sites:
            ksite |= np.hypot(xx-x['pos'][0], zz-x['pos'][2]) < cfg['keep_sites']
    wsite = 1.-np.clip(gf(ksite.astype(float), 3)*2, 0, 1)
    wsite[ksite] = 0.
    gh_pre = gh.copy()                          # b3.7 river guard (see the end)
    if B3_DESPECK['on']:
        _despeck(gh, out, rd, wsite, info)
    for it in range(cfg['iters']+1):
        d = dict(gh=gh, area=site_patch(out, build_area(gh, np.asarray(out['area']), rd)), river=river, n=n,
                 mines=mines)
        F = fields(d)
        hc, grade, isl, build, riv = F
        R, _, lo, hi = reach(d, F, levels=True)
        m = R.shape[0]
        up = np.zeros((n, n), bool)
        up[:m*CELL, :m*CELL] = np.repeat(np.repeat(R, CELL, 0), CELL, 1)
        HI = np.full((n, n), -np.inf, np.float32)
        HI[:m*CELL, :m*CELL] = np.repeat(np.repeat(np.where(R, hi, -np.inf), CELL, 0), CELL, 1)
        share = float((build & up).sum()/max(int(build.sum()), 1))
        if it == 0:
            info['before'] = round(share, 4)
        info['after'] = round(share, 4)
        if share >= cfg['target'] or it == cfg['iters']:
            break
        un = build & ~up
        lab, nl = label(un)
        D = np.zeros((n, n), np.float32)
        cut = []
        for b in range(1, nl+1):
            blob = lab == b
            if blob.sum() < cfg['min_blob']:
                continue
            ring = binary_dilation(blob, iterations=int(cfg['near'])) & up
            if not ring.any():
                if blob.sum() >= B3_LOBE['min_tiles']:
                    cut.append(b)
                continue
            cap = float(HI[ring].max())-AQ_MIN-cfg['margin']
            dz = float(np.percentile(hc[blob]-cap, 95))
            if dz <= .2:
                if blob.sum() >= B3_LOBE['min_tiles']:
                    cut.append(b)   # not too high, cut off (lobe behind a mountain): lowering does not help
                continue
            D[blob] = min(dz, cfg['max_dz'])
            info['blobs'] += 1
            info['dz_max'] = round(max(info['dz_max'], min(dz, cfg['max_dz'])), 2)
        info['lobe_cut'] = len(cut)
        lobe_ok = False
        if B3_LOBE['on'] and cut:
            # b3.7: lobe repair - ramp corridors, kept only if the reach share rises (same pass as the lowering)
            gh0, area0 = gh.copy(), np.array(out['area'], copy=True)
            made = _lobe_corridors(gh, hc, out['area'], build, up, lab, cut, wsite, rd, B3_LOBE, info)
            if made:
                if _reach_share(gh, out, rd, river, n, mines) > share+1e-4:
                    lobe_ok = True
                    info['lobes'] = info.get('lobes', 0)+made
                else:
                    gh[...] = gh0
                    out['area'][...] = area0
                    info['lobe_rejected'] = info.get('lobe_rejected', 0)+made
        if not D.any():
            if not lobe_ok:
                break
            info['iters'] = it+1
            continue
        Dt = gf(grey_dilation(D, size=7), 2.)*wkeep*(hc > .3)
        info['lowered_tiles'] += int((Dt > .1).sum())
        D2 = np.zeros_like(gh)
        D2[:2*n, :2*n] = np.repeat(np.repeat(Dt, 2, 0), 2, 1)
        D2 = gf(D2, 1.)
        gh[...] = np.where(D2 > 0, np.maximum(gh-D2, np.minimum(gh, .6)), gh)
        info['iters'] = it+1
    if B3_ROAD['on']:
        _road_fix(gh, out, rd, sites, wsite, info)
    if B3_RIVER_GUARD and rd is not None:
        # b3.7 river guard: despeck / lobe / road ramps never raise the river ribbon (finish_rivers carved the bed
        # below the water before the shave; XL-0023 had a road ramp across a river: +0.3 m on the channel = a
        # sand dam, river_dams_per_100 red).  Full guard up to B3_RIVER_GUARD[0] (river_dist units: W/5, the
        # ribbon edge is 2.5), faded out by B3_RIVER_GUARD[1].
        w = 1.-np.clip((rd-B3_RIVER_GUARD[0])/(B3_RIVER_GUARD[1]-B3_RIVER_GUARD[0]), 0, 1)
        up_ = np.maximum(gh-gh_pre, 0.)*w
        info['river_guard'] = int((up_ > .02).sum())
        gh[...] = gh-up_
    return info


B3_RIVER_GUARD = (3.5, 5.5)       # river_dist: no shave raise inside 3.5 (0.7 widths), faded out by 5.5 (() = off)


B3_ROAD = {'on': True, 'iters': 3, 'reach': 5., 'grade': .35, 'near': 24.}


def _road_cut(gh, out, rd, sites):
    """Emulation of raender_b2.strasse_values on the terrain: road tiles (area 8193 after the build rule, dry, grade
    <= .35; rivers count as passable - the OG river sections carry fords), main network = the component with the most
    building land; OG mine / river sites whose foot is farther than SLOT_REACH from it."""
    n = (gh.shape[0]-1)//2
    a = site_patch(out, build_area(gh, np.asarray(out['area']), rd))[:n, :n]
    hc = gh[1::2, 1::2][:n, :n]
    gz, gx = np.gradient(gh, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]
    road = (a == 8193) & (hc > 0) & (grade <= B3_ROAD['grade'])
    if rd is not None:
        road |= (rd[1::2, 1::2][:n, :n] < 2.6) & (hc > -3.)
    lab, k = label(road)
    if k == 0:
        return None, road, []
    build = road & (grade <= .24)
    bl = np.bincount(lab[build].ravel(), minlength=k+1)
    bl[0] = -1
    net = lab == int(np.argmax(bl))
    dnet = edt(~net)
    cut = [x for x in sites if x['kind'] in ('mine', 'river') and
           dnet[min(int(x['pos'][2]), n-1), min(int(x['pos'][0]), n-1)] > B3_ROAD['reach']]
    return net, road, cut


def _road_fix(gh, out, rd, sites, wsite, info):
    """b3.7 (L-0261 strasse_slots_cut: two mine slots 14 tiles from the road network behind a terrace riser): a slot
    cut off from the main road network gets a ramp corridor (the lobe corridor builder) from the land around its foot
    to the network; kept only if fewer slots are cut."""
    n = (gh.shape[0]-1)//2
    zz, xx = np.mgrid[:n, :n]+.5
    rim = np.zeros((n, n), bool)                # exact copied site tiles + 1 (the OG location itself stays exact)
    pt = out.get('og_site_patch')
    if pt is not None and len(pt.get('idx', [])):
        idx = np.asarray(pt['idx']).astype(int)
        rim.reshape(-1)[idx[idx < n*n]] = True
        rim = binary_dilation(rim, iterations=1)
    wrim = (~rim).astype(np.float32)
    net, road, cut = _road_cut(gh, out, rd, sites)
    info['road_cut_before'] = len(cut)
    for _ in range(B3_ROAD['iters']):
        if not cut or net is None:
            break
        blobs = []
        lab, _ = label(road)
        for x in cut:                           # the road piece at the slot foot (inside the copied OG site, which
            near = np.hypot(xx-x['pos'][0], zz-x['pos'][2]) <= B3_ROAD['reach']     # reaches ~20 tiles around it)
            ids = np.unique(lab[near & road])
            blob = np.isin(lab, ids[ids > 0]) & ~net
            if blob.sum() >= 4:
                blobs.append(blob)
        if not blobs:
            break
        gh0, area0 = gh.copy(), np.array(out['area'], copy=True)
        hc = gh[1::2, 1::2][:n, :n]
        made = _lobe_corridors(gh, hc, out['area'], None, None, None, None, wrim, rd,
                               dict(B3_LOBE, max_grade=.2, site_soft=True, min_len=8.), info, tgt=net & (wrim >= .99),
                               blobs=blobs)
        if not made:
            break
        net2, road2, cut2 = _road_cut(gh, out, rd, sites)
        if len(cut2) >= len(cut):
            info['road_tried'] = info.get('road_tried', 0)+made
            gh[...] = gh0
            out['area'][...] = area0
            info['road_rejected'] = info.get('road_rejected', 0)+made
            break
        info['road_corridors'] = info.get('road_corridors', 0)+made
        net, road, cut = net2, road2, cut2
    info['road_cut_after'] = len(cut)


OG_NAMES = ('roman_island_extralarge_01', 'roman_island_extralarge_02', 'roman_island_extralarge_03',
            'roman_island_extralarge_04', 'roman_island_large_01', 'roman_island_large_02', 'roman_island_large_03',
            'roman_island_large_04', 'roman_island_large_05', 'roman_island_large_06', 'roman_island_large_07',
            'roman_island_large_09')


def og_reference(force=False):
    if OG_REF.exists() and not force:
        ref = json.loads(OG_REF.read_text())
        if ref.get('_version') == MEASURE_VERSION:
            return ref
    ref = {'_version': MEASURE_VERSION}
    for name in OG_NAMES:
        ref[name] = measure('og:'+name)
        print(name, {k: v for k, v in ref[name].items() if not isinstance(v, (list, dict))}, flush=True)
    OG_REF.parent.mkdir(parents=True, exist_ok=True)
    OG_REF.write_text(json.dumps(ref, indent=1))
    return ref


GATE_KEYS = ('plateau_steps', 'step_share', 'reach_share')
INFO_KEYS = ('land_below_sources', 'supply_share', 'source_h_med', 'reach_fed')     # reported next to the gate
GATE_SIZES = ('XL', 'L')       # terraces built + plateau keys gated (OG reference = the 12 roman XL + L islands)
REACH_SIZES = ('XL', 'L', 'M', 'S', 'SF', 'VM', 'VS')    # the tester 18.11.: aqueduct reach gated for every size + volcanic
                                                         # (SF = karte_r5's S with one river)
OG_REF_SM = BASE/'work/b3/og-b3-sm.json'           # work/b3/og_sm.py: OG M01-08, S01-07, DLC01 VM01-03 / VS
REACH_POOL = ('roman_island_medium_', 'roman_island_small_', 'roman_dlc01_island_', 'roman_dlc_01_island_')
# reach_fed limit pooled over the 20 OG S + M + DLC01 islands (as XL + L are pooled): min .973 (small_04); per class
# M .999 / VM+VS .994 / S .973 - the M / V minima sit at 1 - 1 % and an OG river site that lies .4 m above the
# channel (M-0176, M-1062: 100 tiles inside the copied site, cannot be lowered) alone costs .7-1 %
PREGATE_MARGIN = .003          # reach margin of the pkl pre-gate (emulation vs build; L-0234 build .960 under pkl)


def gate_limits(size='XL'):
    """B3 gate (report b3-plateaus), all from the 12 roman OG islands XL + L (work/b3/og-b3.json):
      plateau_steps       OG min .. OG max   terrace risers in the building land ('Plateaus')
      step_share          >= OG min          terrace slopes in the building land (a smooth ramp has none)
      reach_share         >= OG min          building land an aqueduct from a mountain slot reaches downhill
    land_below_sources (building land below the median mountain slot) is reported, not gated: the class slot
    count (XL 18 mine slots) uses nearly every mountain foot, so it follows the foot heights, not the plan."""
    ref = og_reference()
    og = [v for k, v in ref.items() if not k.startswith('_')]
    col = lambda key: [r[key] for r in og if r.get(key) is not None]
    if size in GATE_SIZES or size not in REACH_SIZES:
        return {
            'plateau_steps': ('in', [min(col('plateau_steps')), max(col('plateau_steps'))]),
            'step_share': ('>=', round(min(col('step_share')), 4)),
            'reach_share': ('>=', round(min(col('reach_share')), 4)),
        }
    # b3.7 (tester 18.11.): S / M / volcanic - aqueduct reach_fed >= min of the 20 OG S+M+DLC01 islands (land within
    # FED_TILES of a channel cell; the strict reach_share of the small classes is dominated by the 2x2 raster fringe
    # along the frayed plain edge: generated M .94 strict / .998 fed where the OG M is .97 / 1.0 - report b3-plateaus);
    # plateau_steps / step_share only measured (OG S 1-3, M 2-4 risers, VS 0 - no terraces on the small classes)
    sm = {k: v for k, v in json.loads(OG_REF_SM.read_text()).items() if not k.startswith('_') and 'error' not in v}
    ogs = [v['reach_fed'] for k, v in sm.items() if k.startswith(REACH_POOL)]
    return {'reach_fed': ('>=', round(min(ogs), 4))}


def pregate(pkl, size='XL'):
    """Cheap B3 check of a terrain.pkl before the build (generator_v3 / groessen_r3 generate): failed gate keys.
    b3.7: reach needs PREGATE_MARGIN above the limit (the emulation still misses small build differences)."""
    try:
        m = measure(str(pkl))
    except Exception as e:                       # noqa: BLE001  (a crash is reported, the full gate decides)
        return ['b3_pregate_error %r' % e]
    lim = dict(gate_limits(size))
    for k in ('reach_share', 'reach_fed'):
        if k in lim:                             # never above 1 (OG M reach_fed .999)
            lim[k] = ('>=', min(lim[k][1]+PREGATE_MARGIN, (lim[k][1]+1.)/2))
    return [k for k, r in lim.items() if m.get(k) is None or not ok(m[k], r)]


def gate_values(a7m):
    m = measure(str(a7m))
    v = {k: m.get(k) for k in GATE_KEYS+INFO_KEYS}
    v['b3_version'] = VERSION
    v['b3'] = {k: x for k, x in m.items() if k not in GATE_KEYS+INFO_KEYS}
    return v


def ok(v, rule):
    op, lim = rule
    if op == 'in':
        return lim[0] <= v <= lim[1]
    return {'>=': v >= lim, '<=': v <= lim, '==': v == lim}[op]


def check(a7m, size='XL'):
    """B3 gate of one exported island: dict(passed, failed, values)."""
    v = gate_values(a7m)
    lim = gate_limits(size)
    failed = [k for k, r in lim.items() if v.get(k) is None or not ok(v[k], r)]
    return dict(passed=not failed, failed=failed, values=v, limits=lim)


# ------------------------------------------------------------------ diagnostic map
def diag_map(spec, png, size=700, title=None):
    """Height colours 0..16 m with 1 m contours, terrace riser bands magenta, building land without aqueduct
    water hatched dark, mine slots white, rivers cyan, unbuildable land grey."""
    from PIL import Image, ImageDraw
    d = load_pkl(spec) if str(spec).endswith('.pkl') else load(spec)
    F = fields(d)
    hc, grade, isl, build, riv = F
    p, lab, steps = plateaus(d, F)
    s, up, sup = supply(d, F)
    n = hc.shape[0]
    stops = np.array([[30, 90, 40], [90, 160, 60], [200, 200, 70], [200, 120, 50], [150, 60, 60], [240, 240, 240]], float)
    x = np.clip(hc/16., 0, 1)*(len(stops)-1)
    i = np.clip(x.astype(int), 0, len(stops)-2)
    f = (x-i)[..., None]
    col = stops[i]*(1-f)+stops[i+1]*f
    gz, gx = np.gradient(hc)
    col = col*np.clip(.8+1.5*(gx-gz), .4, 1.3)[..., None]
    hs = gf(hc, 1.)
    cont = (np.floor(hs) != np.floor(np.roll(hs, 1, 0))) | (np.floor(hs) != np.floor(np.roll(hs, 1, 1)))
    land = hc > .3
    col[cont & land] *= .5
    col[~isl & land] = col[~isl & land]*.45+70
    rs = np.isin(lab, steps) & (lab > 0)
    col[rs] = col[rs]*.35+np.array([255, 0, 200])*.65
    hatch = ((np.add.outer(np.arange(n), np.arange(n)) % 5) < 2) & build & ~up
    col[hatch] = (25, 25, 25)
    col[~land] = (30, 50, 90)
    col[riv] = (60, 200, 240)
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    k = size/n
    for x0, y0, z0 in d['mines']:
        dr.ellipse([x0*k-4, z0*k-4, x0*k+4, z0*k+4], fill=(255, 255, 255), outline=(0, 0, 0))
    dr.rectangle([0, 0, size, 30], fill=(0, 0, 0))
    dr.text((5, 2), (title or d['name'])+f"   terrace steps {p['plateau_steps']}  step share {p['step_share']:.3f}",
            fill=(255, 255, 255))
    dr.text((5, 16), f"aqueduct reach {s['reach_share']:.3f}  land below sources {p['land_below_sources']:.2f}  "
                     f"(hatch = no water)", fill=(255, 255, 255))
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    im.save(png, quality=86)
    return p, s


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'og':
        og_reference(force='--force' in sys.argv)
    elif cmd == 'seed':
        print(json.dumps(measure(sys.argv[2]), indent=1))
    elif cmd == 'check':
        print(json.dumps(check(sys.argv[2]), indent=1))
    elif cmd == 'map':
        print(diag_map(sys.argv[2], sys.argv[3]))
