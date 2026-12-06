"""Generator 3: a complete XL island from the seed alone, with an automatic quality gate.

Structure from makro_v2 (outline, harbour bays, rim massifs, relief, drainage), detail from the existing
OG machinery (island_v16 quilt, coast_v111 cliffs/bays, coast_v19 shore, rivers_v16 banks, slots_v112 whole
OG slot sites).  Nothing reads candidate #2 (work/v15-2.pkl) or any seed-7 tuning: every random stream is
derived from (seed, variant).

    python generator_v3.py generate <seed> [export]      plan -> terrain -> build -> gate [-> package]
    python generator_v3.py batch <a-b> [--want 5] [--package 2]
    python generator_v3.py batch <a-b> --jobs 4 [--ledger f.jsonl]   R2: process pool, all seeds, ledger
    python generator_v3.py gate <seed>                   re-run the gate on an existing build
    python generator_v3.py og-gates                      reference values (OG XL01-04 + Sinus Viridis 1.12)
    python generator_v3.py publish <seed>                copy a passed seed's package to <WS>/Generator Seeds
    python generator_v3.py sheet <a,b,c> <png>           comparison sheet (top view, render, gate values)
    python generator_v3.py testworld <a,b>               TAMPER test world with the published islands fixed at XL corners
    python generator_v3.py testworld <a,b> --debug       R13 debug world: start on island a, Kontors, money, all unlocked

Work files: work/gen3/s<seed>/ (terrain pickle, build, logs, gate.json, renders).  Packages for the tester:
<WS>/Generator Seeds/.  Never installs anything.
"""
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import ogdata                                   # path setup (python-packages, native_io, TAMPER) - first
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, label, binary_closing,
                           map_coordinates, maximum_filter)
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
WORK = BASE/'work/gen3'
SEEDS_OUT = BASE/'Generator Seeds'
N = 512
GUID0 = 1947892800          # island asset GUID = GUID0 + seed (Sinus Viridis block 19478926xx/27xx stays untouched)
TEMPLATE_STEM = 'roman_island_extralarge_04'
BUILD_VERSION = 'g3'        # build_sinus_viridis_16 version tag (path data/sinus_viridis/vg3/... before the rename)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def noise(rng, sigma, shape=(N, N)):
    f = gf(rng.standard_normal(shape), sigma, mode='wrap')
    return f/f.std()


def seed_dir(seed):
    return WORK/f's{seed:03d}'


# ================================================================== structure: makro plan -> layout
def _parents(lines):
    """Index of the line a tributary ends on (makro_v2 appends the parent point), None for a sea mouth."""
    par = []
    for i, L in enumerate(lines):
        p = None
        for j in range(i):
            if cKDTree(lines[j][:, :2]).query(L[-1, :2])[0] < 1e-3:
                p = j
                break
        par.append(p)
    return par


def _usable(L, dc, end_cut):
    """Tiles of centre line where slots_v112 may put an OG river section (spring/mouth/coast excluded)."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(L[:, :2], axis=0).T))]
    ci = np.clip(L[:, :2].astype(int), 0, N-1)
    ok = (s >= 10) & (s[-1]-s >= end_cut) & (dc[ci[:, 1], ci[:, 0]] >= 16)
    return float(ok.sum()*.5)


def choose_rivers(plan):
    """The template carries two river curves: keep the pair of makro rivers with the most usable length.
    Pair = two sea-mouth systems, or a mouth river and one of its own tributaries."""
    lines = plan['lines']
    par = _parents(lines)
    dc = edt(plan['land'])
    best = None
    import fluss_f1                                # F1: one spring per river system, springs in a real massif
    f1 = fluss_f1.ON
    good = [fluss_f1.plan_good(plan, L) for L in lines] if f1 else [True]*len(lines)
    coast_cost = [fluss_f1.plan_coast_cost(line, dc) for line in lines] if f1 else [0.]*len(lines)
    f2c = _f2_costs(plan, lines, par)              # F2: main rivers parallel to a coastal massif wall only when needed
    coast_cost = [c+f for c, f in zip(coast_cost, f2c)]
    n_main = sum(p is None for p in par)
    for a in range(len(lines)):
        if par[a] is not None:
            continue
        ua = _usable(lines[a], dc, 26)
        for b in range(len(lines)):
            if b == a or (par[b] is not None and par[b] != a):
                continue
            if f1 and par[b] is not None:          # F1: a tributary is a second spring (no OG spring model)
                continue
            ub = _usable(lines[b], dc, 14)
            if par[b] is None and ub > ua:          # two independent rivers: the longer one is the main curve
                pair = (b, a)
            else:
                pair = (a, b)
            score = ua+ub-coast_cost[a]-coast_cost[b]-1000.*((not good[a])+(not good[b]))    # F1: low plan springs only when nothing else
            if best is None or score > best[0]:
                best = (score, pair)
    if best is None:                               # a single river system (not seen in seeds 1-20; F1: one main river)
        a = max((i for i in range(len(lines)) if par[i] is None), key=lambda i: len(lines[i]))
        return [a], [None], 0.
    a, b = best[1]
    return [a, b], [None, 0 if par[b] is not None else None], best[0]


F2_CHOOSE_PEN = 600.     # F2: score penalty for a kept main river that does not cross the inland (fluss_f2.quer)
F2_CHOOSE_W = 120.       # ... plus this per unit of fluss_f2.score (1 = limit)


def _f2_costs(plan, lines, par):
    """F2 (tester F1 test: rivers parallel behind a coastal massif wall): choose_rivers cost per line from the
    fluss_f2 metric on the plan relief; 0 for tributaries, when F2 is off or the plan has no relief."""
    import makro_v2 as mk
    route = (plan.get('P') or {}).get('f2_route', 'wall')
    if not getattr(mk, 'F2', {}).get('on') or route == 'f1' or plan.get('H') is None:
        return [0.]*len(lines)
    import fluss_f2
    h, sea, massif = fluss_f2.plan_fields(plan)
    F = fluss_f2.Field(sea, h, fluss_f2.massif_of(h, ~sea))
    out = []
    for i, L in enumerate(lines):
        if par[i] is not None:
            out.append(0.)
            continue
        st = fluss_f2.plan_stems(dict(lines=[L]))
        m = fluss_f2.stem_metrics(st[0], F) if st else {}
        if m.get('L', 0) < fluss_f2.MIN_STEM:
            out.append(0.)
            continue
        if route == 'coast':
            out.append(300.*m['par']+(F2_CHOOSE_PEN if m['par'] > fluss_f2.PAR_MAX else 0.))
        else:
            out.append(F2_CHOOSE_W*fluss_f2.score(m)+(0. if fluss_f2.quer(m) else F2_CHOOSE_PEN))
    return out


def _disk(r):
    o = np.arange(-r, r+1)
    return np.hypot(*np.meshgrid(o, o)) <= r


def harmonic_fill(H, mask, iters=500):
    """Replace H inside mask by a smooth membrane fixed to the surrounding terrain."""
    if not mask.any():
        return H
    keep = ~mask
    w = gf(keep.astype(float), 10)
    guess = gf(np.where(keep, H, 0.), 10)/np.maximum(w, 1e-6)
    F = np.where(mask, guess, H).astype(float)
    zz, xx = np.nonzero(mask)
    z0, z1 = max(zz.min()-2, 0), min(zz.max()+3, N)
    x0, x1 = max(xx.min()-2, 0), min(xx.max()+3, N)
    sub, m = F[z0:z1, x0:x1], mask[z0:z1, x0:x1]
    for _ in range(iters):
        p = np.pad(sub, 1, mode='edge')
        avg = (p[:-2, 1:-1]+p[2:, 1:-1]+p[1:-1, :-2]+p[1:-1, 2:])/4
        sub = np.where(m, avg, sub)
    F[z0:z1, x0:x1] = sub
    return F


TARGET_LAND = 100000        # tiles: OG XL04 104k dry; 1.12 106k.  makro_v2 plans 78-98k (gate 74-102k)
MIN_MARGIN = 16             # tiles of open sea between island and map edge after scaling
BUILD_MIN = 36000           # gate: buildable land tiles (OG XL01-04 37.8-42.5k with the same rule)
# R2 (report r2-quote-tempo): plan-level acceptance before any terrain is built.  Final buildable land was
# 0.78-0.88 x the plan's flat plain (land & ~zone & slope <= .24 after scale_plan) on seeds 1-22; every plan
# >= 43,256 passed, every plan <= 41,514 failed.  43,000 keeps all previously passing plans unchanged.
PLAN_MIN_PLAIN = 43000
HARBOUR_BAYS = 4            # task: 4 harbour bays (makro_v2 itself allows 3-4)
ONE_BUILD = [False]         # A2 (konstrukt_a1): stop after the first full build
VARIANTS = (0, 1, 2, 3)     # terrain variants per plan (repair); a variant below BUILD_MIN is never built
PLAN_RANKS = 5              # R2: plans per seed (rank 1, 2 = next accepted makro plans when a plan fails); b3.7: 5 - the B3
                            # gate rejects more terrains (XL-0023 / L-0003: no variant of 3 plans reached the gate)


def plan_plain(plan):
    """Flat plain of the scaled plan (tiles) - the cheap predictor of the final buildable land."""
    sp = scale_plan(plan)
    gz, gx = np.gradient(sp['H'])
    return int((sp['land'] & ~sp['zone'] & (np.hypot(gx, gz) <= .24)).sum())


def plan_check(plan):
    """R2 plan gate (makro_v2.generate accept hook): None = accept, else the reason."""
    if len(plan['bays']) != HARBOUR_BAYS:
        return '%d harbour bays' % len(plan['bays'])
    pp = plan_plain(plan)
    plan['r2_plain'] = pp
    if pp < PLAN_MIN_PLAIN:
        return 'plain %d < %d' % (pp, PLAN_MIN_PLAIN)
    return None


def scale_plan(plan):
    """Scale the makro plan about the map centre to ~TARGET_LAND tiles (never down, at most x1.10 linear, keeps
    MIN_MARGIN to the edge).  The quilt loses ~5 % of the plain to OG foothill and cliff slopes, so the small
    makro plans (78-90k) end up with L-island building land (32-33k) instead of XL (OG XL01-04: 37.8-42.5k)."""
    land = plan['land']
    zz, xx = np.nonzero(land)
    c = N/2
    ext = max(np.abs(zz+.5-c).max(), np.abs(xx+.5-c).max())
    s = float(np.clip(math.sqrt(TARGET_LAND/land.sum()), 1., 1.10))
    s = min(s, (c-MIN_MARGIN)/ext)
    s = max(s, 1.)
    import raender_b2                     # B2: the island has to fit the 416 ActiveMapRect of the XL slot
    side = max(zz.max()+1-zz.min(), xx.max()+1-xx.min())
    s = min(s, raender_b2.LAND_SIDE_MAX/side)
    if abs(s-1.) <= .001:
        return dict(plan, scale=1.)
    q = (np.arange(N)+.5-c)/s+c-.5
    Z, X = np.meshgrid(q, q, indexing='ij')
    rs = lambda a, o=1: map_coordinates(np.asarray(a, np.float32), [Z, X], order=o, mode='nearest')
    out = dict(plan)
    for k in ('land', 'zone', 'massif'):
        out[k] = rs(plan[k].astype(np.float32)) > .5
    out['H'] = rs(plan['H'])
    out['lines'] = [np.c_[c+s*(L[:, 0]-c), c+s*(L[:, 1]-c), L[:, 2:]] for L in plan['lines']]
    # keep the junction points exactly on their parents (scaling is affine, so they stay on the line)
    out['bays'] = [dict(b, c=c+s*(np.asarray(b['c'], float)-c), r=b['r']*s) for b in plan['bays']]
    out['scale'] = round(s, 4)
    return out


def fill_dropped(plan, keep):
    """Valleys of makro rivers that do not become one of the two river curves are filled (no dry ditches),
    and the cliff rim is closed again where it had opened for their mouths."""
    import makro_v2 as mk
    H = plan['H'].astype(float).copy()
    land, zone, massif = plan['land'], plan['zone'].copy(), plan['massif']
    drop = [L for i, L in enumerate(plan['lines']) if i not in keep]
    info = dict(dropped_lines=len(drop), filled_tiles=0, rim_closed_tiles=0)
    if not drop:
        return H, zone, info
    dd, dw, _ = mk.rasterize_lines(drop, 80.)
    kd, kw, _ = mk.rasterize_lines([plan['lines'][i] for i in keep], 80.)
    mask = land & (dd <= dw/2+np.where(zone, 10, 22)) & (kd > kw/2+8)
    H = np.where(land, harmonic_fill(H, mask), H)
    corridor = land & (dd <= dw/2+8) & ~massif & (kd > kw/2+8)
    closed = binary_closing(zone, structure=_disk(10)) & corridor & ~zone
    zone |= closed
    # plain pockets cut off by the closed rim become mountain meadows (island_v16.layout rule)
    plain = land & ~zone
    lab, _ = label(plain)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    pocket = land & (lab > 0) & (sizes[lab] < 900)
    zone |= pocket
    info.update(filled_tiles=int(mask.sum()), rim_closed_tiles=int(closed.sum()), pocket_tiles=int(pocket.sum()))
    return H, zone, info


def target(lay, T, H):
    """Coarse guidance for the OG quilt.  Inland it is the makro relief (smoothed to the ~10-tile scale of the
    OG coarse layer, because the quilt adds the OG residual on top); within ~15 tiles of the sea it is the
    OG height table plus the 1.7+ cliff plateau (beach only in the harbour bays), exactly as island_v16.target."""
    import island_v16 as iv
    land, zone, rng = lay['land'], lay['zone'], lay['rng']
    coast = np.clip(ogdata.sd(land), -40, 60)
    zsd = np.clip(ogdata.sd(zone), -40, 40)
    table = iv.lookup(T, coast, zsd)
    # smooth to the OG coarse scale, but never let the massif lift the plain in front of it: plain cells are
    # smoothed over plain cells only, the rise happens on the zone side (as in the OG: area 1 = the slope)
    pl = land & ~zone
    Hl = np.where(land, H, table)
    Hp = gf(np.where(pl, Hl, 0.), 6)/np.maximum(gf(pl.astype(float), 6), 1e-3)
    Hs = gf(Hl, 6)
    Hs = np.where(pl, np.minimum(Hs, Hp), Hs)
    w = smooth((coast-3)/12)
    tgt = np.where(land, w*Hs+(1-w)*gf(table, 2), table)
    import grund_g1                             # G1: massif foot ramp of the slope cap (grund_g1.FOOT_GCAP)
    f0, fw, fmax = grund_g1.FOOT_GCAP if grund_g1.ground_for_class() else (-8., 10., .55)
    gcap = .12+(fmax-.12)*smooth((zsd-f0)/fw)
    if lay.get('b3_gcap') is not None:          # B3: terrace risers may be steeper than the plain cap
        gcap = np.maximum(gcap, lay['b3_gcap'])
    zz, xx = np.mgrid[:N, :N]+.5
    r = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in (lay.get('a3_relief_beaches') or lay['beaches'])], 0)
    beach = .8*np.exp(-(r/38)**2)*(np.abs(coast) < 10)
    cliff = smooth((r-34)/22)
    ch = np.clip(5.5+1.4*noise(rng, 12), 3.5, 8.)
    plateau = cliff*ch*smooth(coast/3.5)*(1-smooth((coast-6)/70))
    tgt = np.where(land, np.maximum(tgt, plateau), tgt)
    gcap = np.maximum(gcap, 2.4*cliff*(coast < 5))
    tgt = np.where(land, iv.lipschitz(tgt, land, gcap), tgt)
    floor = lay.get('floor')
    if floor is None:
        return dict(coast=coast, zsd=zsd, coarse=gf(tgt, 1.5), beach=gf(beach, 2), cliff=cliff)
    # The slope cap above starts from the plain. A boundary that must meet fixed native heights (the K seam
    # ramp to the kept OG mountains) is an envelope from below, so it is applied after the cap.
    floor = np.asarray(floor, float)
    tgt = np.where(land, np.maximum(tgt, floor), tgt)
    return dict(coast=coast, zsd=zsd, coarse=gf(tgt, 1.5), beach=gf(beach, 2), cliff=cliff, floor=floor)


def extend_mouth(p, h, step=.5, n=80):
    """Run the last river metres straight on until the water is reached (the quilt may move the shore a little)."""
    v = p[-1]-p[-5]
    v /= np.linalg.norm(v)+1e-9
    tail = [p[-1]]
    for _ in range(n):
        x, z = tail[-1]
        if not (0 <= 2*z < h.shape[0]-1 and 0 <= 2*x < h.shape[1]-1) or h[int(2*z), int(2*x)] < -.5:
            break
        tail.append(tail[-1]+v*step)
    return np.vstack([p, np.array(tail[1:])]) if len(tail) > 1 else p


def terrain(seed, variant=0, verbose=True, rank=0):
    """Seed -> quilted terrain dict (island_v16 format) plus the two river centre lines.
    rank > 0: the R2 fallback plan of that rank (own random streams); rank 0 is bit-identical to before."""
    import makro_v2 as mk
    import island_v16 as iv
    import rivers_v16 as rv
    t0 = time.time()
    plan = scale_plan(mk.run_seed(seed, rank))
    # Rank chooses the layout. F2 retries keep the detail stream of that
    # layout and variant, even if its order among the candidates changes.
    detail_rank = 0 if (plan.get('P') or {}).get('f2_route') else rank
    rk = [detail_rank] if detail_rank else []
    keep, parents, usable = choose_rivers(plan)
    H, zone, fill = fill_dropped(plan, keep)
    import slots_a3                        # A3: harbour bays / Kontor plain reserved on the plan, before B3 + relief
    fill['a3_bays'] = slots_a3.reserve_bays(plan, keep, H, zone)
    import plateau_b3                      # B3 (report b3-plateaus): terraces, plain rising to the mountain slots
    b3 = None
    fill['b3_size'] = plan.get('size', 'XL')    # b3.7: run_v16 shaves (aqueduct reach) every size in REACH_SIZES
    if plateau_b3.B3['on'] and plan.get('size', 'XL') in plateau_b3.GATE_SIZES:
        H, b3 = plateau_b3.terrace_plan(plan, H, zone, keep, np.random.default_rng([seed, 31, variant]+rk))
        fill['b3'] = b3['info']
    lay = dict(land=plan['land'].copy(), zone=zone,
               beaches=[(b['c'].copy(), b['n'].copy()) for b in plan['bays']],
               rng=np.random.default_rng([seed, 99, variant]+rk))
    keep_b = fill.get('a3_bays', {}).pop('relief_keep', None)
    if keep_b:                              # A3 a3.4: a moved harbour anchor keeps the old bay's beach relief (only
        lay['a3_relief_beaches'] = lay['beaches']+[(c, n) for c, n in keep_b]   # the harbour / Kontor moves)
    if plan.get('terrain_floor') is not None:  # fixed boundary heights (continent seam to the kept native land)
        lay['floor'] = plan['terrain_floor']
    if b3 is not None:
        lay['b3_gcap'] = b3['gcap']
        lay['b3_core'] = b3['info'].get('core')     # Stadtkern plan rectangle (slots_v112.mine_sites keeps it free)
    isl = ogdata.islands()
    T = np.load(iv.WORK/'v16-table.npy') if (iv.WORK/'v16-table.npy').exists() else iv.height_table(isl)[0]
    tg = target(lay, T, H)
    lib = iv.Library(isl)
    labels, placed, size = iv.quilt(lib, tg, np.random.default_rng([seed, 7, variant]+rk), verbose=False)
    out = iv.compose(lib, labels, placed, size, tg)
    import grund_g1                        # G1: the plain buildable by construction, no knolls below the OG massif minimum
    fill['g1_ground'] = grund_g1.ground(out, tg, lay.get('b3_gcap'))     # B3 riser cells keep the riser grade
    if verbose:
        print('g1 ground', json.dumps(fill['g1_ground']), flush=True)
    out.update(lay=lay, tg=tg)
    rng = np.random.default_rng([seed, 5, variant]+rk)
    paths, widths = [], []
    for k, i in enumerate(keep):
        p = plan['lines'][i][:, :2].astype(float).copy()
        mouth = parents[k] is None
        if mouth:
            p = extend_mouth(p, out['h'])
        w = rv.width_profile(p, rng, mouth=mouth)
        if not mouth:
            w = np.clip(w*.82, 3., 5.6)            # side arms narrow into the junction (run_v16 rule)
        paths.append(p)
        widths.append(w)
    import fluss_f1                                # F1: every spring in a real massif on the quilted terrain
    f1_src = fluss_f1.fix_sources(out, paths, widths, parents)
    if verbose:
        print('f1 sources', json.dumps(f1_src, default=str), flush=True)
    info = dict(seed=seed, variant=variant, makro_attempt=plan.get('attempt'), makro_gate_fail=plan.get('gate_fail'),
                makro_seconds=plan.get('seconds'), scale=plan['scale'], land_tiles=int(plan['land'].sum()),
                bays=len(plan['bays']), makro_lines=len(plan['lines']),
                kept_lines=keep, kept_parents=parents, kept_usable_tiles=usable,
                river_tiles=[round(float(np.hypot(*np.diff(p, axis=0).T).sum()), 1) for p in paths],
                patches=len(placed), seconds=round(time.time()-t0, 1), f1_sources=f1_src, **fill)
    if rank:
        info['plan_rank'] = rank
    info['detail_rank'] = detail_rank
    out['gen3'] = info
    if verbose:
        print('gen3 terrain', json.dumps(info), flush=True)
    return out, isl, paths, widths, parents, rng


def carve_lines(out, paths, widths, parents, mouth_level=0.):
    """rivers_v16.carve for any river set: every sea-mouth river tapers to the sea level, a tributary never
    lies below its parent at the junction (the 1.12 carve assumed path 0 = mouth, path 1 = its tributary)."""
    import rivers_v16 as rv
    h = out['h']
    zz, xx = np.mgrid[:2*N+1, :2*N+1]*.5
    g = gf(h, 3)
    levels = []
    for i, p in enumerate(paths):
        hold = (out.get('g2_plan') or {}).get(i)     # G2 plan: waterfall mouth (held plateau + fall, see below)
        ground = gf(map_coordinates(g, [p[:, 1]*2, p[:, 0]*2], order=1), 8, mode='nearest')
        water = rv.isotonic_down(ground-.55)
        # gen3: the makro valleys are only ~10 tiles wide and partly smoothed away in the quilt guidance -
        # a least-squares water line would sit above the ground in the dips and the carve would build levees
        # there; the water never lies above the (smoothed) ground minus 0.3 m instead (cut, never embank)
        water = np.minimum.accumulate(np.minimum(water, ground-.3))
        if parents[i] is None and hold is not None:
            # G2 plan: waterfall mouth - the water stays on the plateau (between the high banks) up to the cliff,
            # then falls to the sea; the plateau level is the water at the start of the stretch, below the banks
            import muendung_g2
            a = int(np.clip(hold['coast']-muendung_g2.HOLD_TOP, 2, len(water)-2))
            lvl = min(hold['level'], float(water[min(hold['start'], a)]))
            hl = (lvl, min(hold['start'], a), a) if lvl >= muendung_g2.HOLD_MIN else None
            if hl is not None:
                lvl, a0, a = hl
                water[a0:a+1] = np.maximum(water[a0:a+1], lvl)
                b = int(min(hold['coast']+4, len(water)-1))
                water[a:b+1] = np.linspace(lvl, mouth_level+.05, b-a+1)
                water[b:] = np.minimum(water[b:], mouth_level+.05)
            else:
                m = min(40, len(water)-1)
                water[-m:] = np.minimum(water[-m:], np.linspace(water[-m], mouth_level+.05, m))
        elif parents[i] is None:
            m = min(40, len(water)-1)
            water[-m:] = np.minimum(water[-m:], np.linspace(water[-m], mouth_level+.05, m))
        else:
            _, j = cKDTree(paths[parents[i]]).query(p[-1])
            water = np.minimum.accumulate(np.maximum(water, levels[parents[i]][j]))
        water = np.maximum(gf(water, 6 if hold is None else 2, mode='nearest'), mouth_level)
        water = np.minimum.accumulate(water)
        levels.append(water)
    allp, allw = np.concatenate(paths), np.concatenate(levels)
    allk = np.concatenate(widths)/5.
    r, j = cKDTree(allp).query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=40)
    r, j = r.reshape(xx.shape), j.reshape(xx.shape)
    near = np.isfinite(r)
    jj = np.minimum(j, len(allw)-1)
    wl = np.where(near, allw[jj], 0)
    rr = np.where(near, r/allk[jj], 99.)
    import waende_f1
    if waende_f1.CARVE_ON:              # F1: behind a spring (nearest point = first path point) the valley head is
        heads = np.cumsum([0]+[len(p) for p in paths[:-1]])      # half as wide - no flat bowl around the spring
        rr = np.where(near & np.isin(jj, heads), rr*2., rr)
    prof = np.interp(rr, rv.PROF_R, rv.PROF_H)
    upper = wl+prof+np.where(rr < 2.5, 0, .22*(rr-2.5)+.02*np.maximum(rr-6, 0)**2)
    lower = wl+prof-np.where(rr < 2.5, 0, .05+.12*(rr-2.5))
    import waende_f1
    if waende_f1.CARVE_ON:
        # F1 (cause of the vertical grass walls along the valleys and of the flat bowl around the springs): the valley
        # profile ended at rr 16 and was blended back to the untouched ground over 4 width units - a mountain 10 m
        # above the valley profile became a 2.5:1 wall.  Now the valley side keeps rising at CARVE_SIDE m per tile from
        # rr 12 until it meets the ground (a sloped valley side instead of a cut wall); fade out only at the 40-tile
        # search radius.
        rt = np.where(near, r, 99.)
        u12 = wl+np.interp(12., rv.PROF_R, rv.PROF_H)+.22*9.5+.02*36.
        side = u12+waende_f1.CARVE_SIDE*np.maximum(rt-12.*allk[jj], 0)
        upper = np.where(rr < 12, upper, side)
        lower = np.where(rr < 11, lower, -np.inf)
        lower = np.where(h > .2, lower, np.minimum(lower, h))
        newh = np.clip(h, lower, upper)
        blend = smooth((rt-34.)/6.)
        # f1.3: only inland - near the sea the V3 carve stays (after2/after3 builds: the long valley sides at the mouth
        # changed the K1 coast fringe, XL-0008 k1_saum_std40 .816 -> .707, L-0001 k1_shallow12_share .299 -> .233)
        from scipy.ndimage import distance_transform_edt as _edt
        dsea = _edt(h > 0)*.5
        win = smooth((dsea-waende_f1.CARVE_SEA)/12.)
        u0 = np.where(rr < 16, wl+prof+np.where(rr < 2.5, 0, .22*(rr-2.5)+.02*np.maximum(rr-6, 0)**2), np.inf)
        old_h = np.clip(h, lower, u0)
        old_b = smooth((rr-12)/4)
        newh = win*(newh*(1-blend)+h*blend)+(1-win)*(old_h*(1-old_b)+h*old_b)
        blend = np.zeros_like(h)
    else:
        up_v = upper
        upper = np.where(rr < 16, upper, np.inf)
        lower = np.where(rr < 11, lower, -np.inf)
        lower = np.where(h > .2, lower, np.minimum(lower, h))
        newh = np.clip(h, lower, upper)
        blend = smooth((rr-12)/4)
        import grund_g1                 # G1: in the plain the valley side rises <= VALLEY_G (no gorge wall at rr 12-16)
        if grund_g1.VALLEY_ON and out.get('tg') is not None:
            newh = grund_g1.valley_side(out, h, newh, blend, up_v, lower, wl, rr, np.where(near, r, 99.), allk[jj])
            blend = np.zeros_like(h)
            near = near | (np.abs(newh-h) > 1e-4)   # G1b: the continuous valley side may reach beyond 40 tiles
    hb = np.where(near, newh*(1-blend)+h*blend, h)
    if rv.G3_LEVEE_ON:
        # G3 (tester t2-1, XL-0001 plain between the Kontor bay and the river): the levee clamp 'lower' ended hard at
        # rr 11 - where the plain falls away from the river it stood as a 1-3 m step ~25 tiles from the water (the
        # two mini hills of t2-1).  Now the levee end follows the plain: a straight line from the bank top to rr 11.
        if os.environ.get('G3_DUMP'):     # research (G3): the levee inputs of this carve
            import pickle
            pickle.dump(dict(h=h, hb=hb, rr=rr, k=np.where(np.isfinite(r), allk[jj], 1.), wl=wl),
                        open(os.path.join(os.environ['G3_DUMP'], 'g3-levee.pkl'), 'wb'))
        hb = rv._g3_levee_face(h, hb, rr, np.where(np.isfinite(r), allk[jj], 1.), wl)
    out['h'] = hb
    out['river_dist'] = rr
    out['river_paths'] = [np.column_stack([p, w, wd]) for p, w, wd in zip(paths, levels, widths)]
    return out


def est_build(out):
    """Buildable tiles exactly as build_sinus_viridis_16.load() derives them from the terrain pickle."""
    h = out['h']
    dry = h[1::2, 1::2] > 0
    dj = out['river_dist']-2.6
    steep = maximum_filter(np.hypot(*np.gradient(h, .5)), size=3)[1::2, 1::2] > .25
    el = (out['area'] == 8193) & dry & ~steep & (dj[1::2, 1::2] > 1.2)
    g, _ = label(el)
    pop = np.bincount(g.ravel())
    pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    return int(np.isin(g, order[pop[order] > 220]).sum())


def ring_area_fix(out):
    """slots_v112 copies the OG AreaIDs out to blend weight .5 (~10-12 tiles), but outside the exact core the
    ground is already half ours: where that blended ground is steep (build rule: grade > .25), an OG 8193 cell
    would be 'buildable' on a slope that the OG never has (OG XL01-04: 0-0.06 % of their 8193 plain steeper
    than .5).  Those ring cells get area 1; the cores (slot + WorkArea footprints) stay exact OG."""
    import slots_v112 as S
    patch = out.get('og_site_patch')
    if patch is None or not len(patch['idx']):
        return 0
    h = out['h']
    steep = maximum_filter(np.hypot(*np.gradient(h, .5)), size=3)[1::2, 1::2] > .25
    idx = patch['idx'].astype(int)
    zi, xi = idx//N, idx % N
    cen = np.array([np.array(s['pos'])[[0, 2]] for s in out['og_slot_sites']])
    core = np.array([S.RIVER_CORE if s['kind'] == 'river' else S.MINE_CORE for s in out['og_slot_sites']])
    dist, j = cKDTree(cen).query(np.c_[xi+.5, zi+.5])
    ring = dist > core[j]+.5
    fix = ring & steep[zi, xi] & (patch['area'] == 8193)
    patch['area'] = np.where(fix, 1, patch['area']).astype(patch['area'].dtype)
    area = out['area']
    area[zi[fix], xi[fix]] = 1
    return int(fix.sum())


def bank_excess(h, P, R=(9., 15.)):
    """Per centre-line point: median and max of (ground - water) on both banks 9-15 tiles out."""
    t = np.gradient(P[:, :2], axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]+1e-9
    nv = np.c_[-t[:, 1], t[:, 0]]
    vals = []
    for r in np.arange(R[0], R[1]+.1, 1.5):
        for sgn in (1, -1):
            q = P[:, :2]+sgn*r*nv
            vals.append(map_coordinates(h, [2*q[:, 1], 2*q[:, 0]], order=1, mode='nearest')-P[:, 2])
    vals = np.array(vals)
    return np.median(vals, 0), vals.max(0)


def river_point_ok(out, med=(0., 2.5), mx=7.):
    """Where an OG river section (+-8 tiles, OG banks ~0.9 m over the water) fits our valley: the bank ring
    must neither lie below the water (river on a crest -> pasted core = ring wall) nor in a gorge."""
    ok = []
    for P in out['river_paths']:
        m, x = bank_excess(out['h'], P)
        good = (m >= med[0]) & (m <= med[1]) & (x <= mx)
        # the slot stretch (+-4 tiles = +-8 points) must be good
        k = np.ones(17)
        ok.append(np.convolve(~good, k, mode='same') == 0)
    return ok


# ================================================================== quality gate
def _load_a7m(a7m):
    import rda_writer
    from native_io import db
    pay = rda_writer.read_rda(Path(a7m).read_bytes())
    return db.parse(pay['gamedata.data']), pay


def island_fields(game, n=None):
    """Gameplay height (half-tile grid), AreaIDs, Water / River bit grids of an island payload."""
    from native_io import sparse_decode
    raw = np.frombuffer(ogdata.field(game, 'HeightMap', 'HeightMap'), '<i2')
    hw = int(round(raw.size**.5))
    n = (hw-1)//2
    gh = raw.reshape(hw, hw)/128
    area = sparse_decode(game, 'AreaIDs').reshape(n, n)
    water = ogdata.bits(game, 'Water', n)
    river = ogdata.bits(game, 'RiverGrid', n)
    return gh, area, water, river


def slope_metrics(gh, area, river):
    """Steigung: grade (m per tile) per tile = max over the 3x3 half-tile gradient field."""
    gz, gx = np.gradient(gh, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2]
    hc = gh[1::2, 1::2]
    dry = hc > 0
    sea_d = edt(dry)
    riv = maximum_filter(river, size=9)
    plain = (area == 8193) & dry & ~riv & (sea_d > 6)
    inland = dry & (sea_d > 8) & ~riv
    return dict(plain_grade_p50=round(float(np.percentile(grade[plain], 50)), 3),
                plain_grade_p90=round(float(np.percentile(grade[plain], 90)), 3),
                plain_steep_share=round(float((grade[plain] > .5).mean()), 4),
                wall_share=round(float((grade[inland] > 2.).mean()), 4),
                peak_m=round(float(hc.max()), 1))


def waterway(gh, water, area):
    """Wasserweg-Sperre: the Water bit grid must block (almost) all land - OG 99.4-99.8 % - and leave the open sea free."""
    hc = gh[1::2, 1::2]
    dry = hc > 0
    sea = ~dry
    free_lab, _ = label(~water)
    border = np.unique(np.r_[free_lab[0], free_lab[-1], free_lab[:, 0], free_lab[:, -1]])
    border = border[border > 0]
    ocean = np.isin(free_lab, border)
    far_sea = sea & (edt(sea) > 3)
    return dict(land_blocked=round(float(water[dry].mean()), 4),
                open_sea_blocked=round(float(water[far_sea].mean()), 4),
                land_in_ocean=int((ocean & dry).sum()),
                ocean_free_share=round(float(ocean[far_sea].mean()), 4)), ocean


def kontor_sites(gh, area, beaches, ocean, reach=40):
    """Kontor placement per harbour bay: a 6 x 6 tile buildable pad (area 8193, dry, grade <= .25) right at the
    waterline with 6 x 4 tiles of maritime building water (area 8193, 0..-4.5 m) in front, reachable from the
    open sea within 12 tiles."""
    hc = gh[1::2, 1::2]
    dry = hc > 0
    gz, gx = np.gradient(gh, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2]
    pad_ok = (area == 8193) & dry & (grade <= .25)
    quay_ok = (area == 8193) & ~dry & (hc >= -4.5)
    sea_d = edt(dry)
    shore = dry & (edt(~dry) <= 1)
    sm = gf(ogdata.sd(dry), 2)
    vz, vx = np.gradient(sm)
    nrm = np.hypot(vz, vx)+1e-9
    gzz, gxx = np.mgrid[:N, :N]+.5
    res = []
    for (cx, cz), _ in beaches:
        zz, xx = np.nonzero(shore & (np.hypot(gxx-cx, gzz-cz) < reach))
        fits = 0
        best = None
        for z, x in zip(zz, xx):
            ux, uz = -vx[z, x]/nrm[z, x], -vz[z, x]/nrm[z, x]        # outward (towards the sea)
            tx, tz = -uz, ux
            a = np.arange(-2.5, 3.0, 1.)
            land_pts = [(x+.5-ux*d+tx*s, z+.5-uz*d+tz*s) for d in np.arange(.5, 6.5, 1.) for s in a]
            sea_pts = [(x+.5+ux*d+tx*s, z+.5+uz*d+tz*s) for d in np.arange(1.5, 5.5, 1.) for s in a]
            li = np.clip(np.array(land_pts).astype(int), 0, N-1)
            si = np.clip(np.array(sea_pts).astype(int), 0, N-1)
            lf = pad_ok[li[:, 1], li[:, 0]].mean()
            sf = quay_ok[si[:, 1], si[:, 0]].mean()
            ax, az = int(np.clip(x+ux*12, 0, N-1)), int(np.clip(z+uz*12, 0, N-1))
            ok = lf >= .9 and sf >= .9 and ocean[az, ax]
            fits += ok
            if best is None or lf+sf > best[0]:
                best = (lf+sf, round(float(lf), 2), round(float(sf), 2))
        res.append(dict(centre=[round(float(cx), 1), round(float(cz), 1)], kontor_positions=int(fits),
                        best_pad_quay=best[1:] if best else None))
    return res


def dune(a7m):
    import dunecheck
    return dunecheck.dune_share(str(a7m))


def og_reference(force=False):
    """Same gate metrics on the four OG XL islands and on the accepted Sinus Viridis 1.12 (cached)."""
    f = WORK/'og-gates.json'
    if f.exists() and not force:
        return json.loads(f.read_text())
    from native_io import db
    import dunecheck
    import rda_writer
    ref = {}
    for i in (1, 2, 3, 4):
        name = f'roman_island_extralarge_0{i}'
        game = db.parse((ogdata.DECODED/name/'gamedata.data').read_bytes())
        gh, area, water, river = island_fields(game)
        m = slope_metrics(gh, area, river)
        m.update(waterway(gh, water, area)[0])
        m.update(dune=dunecheck.dune_share('og:'+name)['dune'])
        ref[name] = m
    a7m = (BASE/'Sinus Viridis 1.12/[Map] Sinus Viridis (TAMPER)/data/sinus_viridis/v112'/TEMPLATE_STEM/(TEMPLATE_STEM+'.a7m'))
    if a7m.exists():
        game, _ = _load_a7m(a7m)
        gh, area, water, river = island_fields(game)
        m = slope_metrics(gh, area, river)
        w, ocean = waterway(gh, water, area)
        m.update(w)
        m.update(dune=dune(a7m)['dune'])
        d = pickle.loads((BASE/'work/v16-7.pkl').read_bytes())
        m['kontor'] = kontor_sites(gh, area, d['lay']['beaches'], ocean)
        rep = json.loads((BASE/'Sinus Viridis 1.12/Pruefbericht.json').read_text())
        m['buildable_land_tiles'] = rep['buildable_land_tiles']
        ref['sinus_viridis_1.12'] = m
    WORK.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(ref, indent=2))
    return ref


def gate_limits():
    """Gate = OG range, widened to the accepted 1.12 where 1.12 lies outside (tester: 'wirkt wie Vanilla')."""
    ref = og_reference()
    og = [v for k, v in ref.items() if k.startswith('roman')]
    sv = ref.get('sinus_viridis_1.12', {})
    hi = lambda key: max([m[key] for m in og]+([sv[key]] if key in sv else []))
    return {
        'buildable_land_tiles': ('>=', BUILD_MIN),
        'harbour_curves': ('==', 4),
        'kontor_bays': ('==', 4),
        'og_river_sites': ('>=', 7),
        'og_mine_sites': ('>=', 5),
        'plain_grade_p90': ('<=', hi('plain_grade_p90')),
        'plain_steep_share': ('<=', hi('plain_steep_share')),
        'wall_share': ('<=', hi('wall_share')),
        'dune': ('<=', hi('dune')),
        'land_blocked': ('>=', .994),
        'open_sea_blocked': ('<=', max(.005, hi('open_sea_blocked'))),
        'land_in_ocean': ('<=', hi('land_in_ocean')),       # unblocked shore tiles touching the open sea (OG 100-380)
        'package_valid': ('==', True),
        **_optik_limits(),
        **_b2_limits(),
        **_b3_limits(),
        **_b4_limits(),
    }


def _b4_limits():
    """B4 (report b4-vulkan): every harbour curve has a kontor site on real building land away from river mouths, no
    random slot lists left; volcanic-set islands also without Latium limestone rocks and with pale volcanic material
    <= OG + .5 (vulkan_b4.gate_limits; rows only gated where gate_values reports them)."""
    import vulkan_b4
    return vulkan_b4.gate_limits()


def b4_values(a7m):
    import vulkan_b4
    try:
        v = vulkan_b4.gate_values(a7m)
        v.pop('b4_harbour_detail', None)
        return v
    except Exception as e:                       # noqa: BLE001  (a crash fails the gate)
        return dict(b4_error=repr(e), b4_harbours_unbuildable=-1)


def _optik_limits():
    """R1 optics (report r1-optik): straight cut-out seams in the shallow coast water and river bed / junction /
    mouth against the 12 OG islands (optik_r1.gate_limits, cache work/r1/og-optik.json)."""
    import optik_r1
    import fluss_b1
    import kueste_k1
    return {**optik_r1.gate_limits(), **fluss_b1.gate_limits(),       # + B1 (report b1-fluesse)
            **kueste_k1.gate_limits()}                                # + K1 (report k1-kueste)


def _b2_limits():
    """B2 (report b2-raender): ActiveMapRect inside the 432 slot distance, nothing outside it, no trees in the water / air,
    no single rocks on building land, every building area and slot connected to the main road network."""
    import raender_b2
    return dict(raender_b2.gate_limits(), rand_rect_max_side=('<=', raender_b2.RECT_CAP))


def _b3_limits():
    """B3 (report b3-plateaus): terrace risers in the building land (OG range), terrace-slope share and aqueduct
    reach from the mountain slots (>= OG min), from the 12 roman OG islands XL + L (plateau_b3.gate_limits)."""
    import plateau_b3
    return plateau_b3.gate_limits()


def b3_values(a7m):
    import plateau_b3
    try:
        return plateau_b3.gate_values(a7m)
    except Exception as e:                       # noqa: BLE001  (a crash fails the gate)
        return dict(b3_error=repr(e), plateau_steps=-1, step_share=-1., reach_share=-1.)


def b2_values(a7m):
    import raender_b2
    try:
        return raender_b2.gate_values(a7m)
    except Exception as e:                       # noqa: BLE001  (a crash fails the gate)
        return dict(b2_error=repr(e), rand_land_outside=-1)


def _ok(v, rule):
    op, lim = rule
    if op == 'in':                              # B3: closed range [lo, hi]
        return lim[0] <= v <= lim[1]
    return {'>=': v >= lim, '<=': v <= lim, '==': v == lim}[op]


def build_paths(seed):
    out = seed_dir(seed)/'build'
    mod = out/'[Map] Sinus Viridis (TAMPER)'
    src = mod/f'data/sinus_viridis/v{BUILD_VERSION}'/TEMPLATE_STEM
    return out, src, src/(TEMPLATE_STEM+'.a7m')


def gate(seed, package_check=None):
    """All gate values of a built seed (reads the exported files, not the pipeline's own numbers where possible)."""
    out, src, a7m = build_paths(seed)
    rep = json.loads((out/'Pruefbericht.json').read_text())
    d = pickle.loads((seed_dir(seed)/'terrain.pkl').read_bytes())
    game, _ = _load_a7m(a7m)
    gh, area, water, river = island_fields(game)
    vals = dict(buildable_land_tiles=rep['buildable_land_tiles'], harbour_curves=rep['harbour_curves'],
                og_river_sites=rep['slots']['og_river'], og_mine_sites=rep['slots']['og_mine'],
                own_river_fill=rep['slots'].get('own_river_fill', 0), maritime_build_tiles=rep['maritime_build_tiles'],
                area_8193_dry_tiles=rep['area_8193_dry_tiles'])
    vals.update(slope_metrics(gh, area, river))
    w, ocean = waterway(gh, water, area)
    vals.update(w)
    vals.update(dune(a7m))
    k = kontor_sites(gh, area, d['lay']['beaches'], ocean)
    vals['kontor'] = k
    vals['kontor_bays'] = sum(b['kontor_positions'] > 0 for b in k)
    # slot objects actually written (a7minfo RandomSlotObjects of the export)
    vals['slot_objects'] = rep['slots'].get('slot_lists')
    import optik_r1
    vals.update(optik_r1.gate_values(a7m))
    vals.update(b2_values(a7m))
    import fluss_b1                     # B1 (report b1-fluesse): river course / banks / springs, tint patches
    vals.update(fluss_b1.gate_values(a7m))
    import kueste_k1                    # K1 (report k1-kueste): coast profile (foot, shelf, wall, rocks in the water)
    vals.update(kueste_k1.gate_values(a7m, 'XL'))
    vals.update(b3_values(a7m))         # B3 (report b3-plateaus): terraces, aqueduct reach
    vals.update(b4_values(a7m))         # B4 (report b4-vulkan): harbours vs mouths, slot lists, volcanic rocks/material
    import kontor_k2                    # K2: harbour curves on land like OG (Kontor half on the shore)
    vals.update(kontor_k2.gate_values(a7m))
    import minen_f3
    import startcoast                   # SC: Coastline_StartCoast on a usable Kontor site (start Kontor / ship)
    vals.update(startcoast.gate_values(a7m, minen_f3.klass('XL')))
    if package_check is not None:
        vals['package'] = package_check
        vals['package_valid'] = bool(package_check.get('all_checks_passed'))
    lim = gate_limits()
    lim.update(startcoast.gate_limits(minen_f3.klass('XL')))
    res = {key: dict(value=vals[key], rule=list(rule), ok=bool(_ok(vals[key], rule)))
           for key, rule in lim.items() if key in vals and vals[key] is not None}
    failed = [key for key, r in res.items() if not r['ok']]
    result = dict(seed=seed, passed=not failed and 'package_valid' in vals, failed=failed, gates=res, values=vals,
                  terrain=d.get('gen3'), b1=vals.get('b1_version'), b3=vals.get('b3_version'), k1=vals.get('k1_version'))
    import f1_export
    return f1_export.apply_gate(result, 'XL', a7m, d, game, gh, area, river)


# ================================================================== export (Generator 1: own pool island)
def island_def(seed):
    stem = f'roman_island_extralarge_g{seed:03d}'
    isl = {'guid': GUID0+seed, 'name': f'roman_extralarge_g{seed:03d}', 'stem': stem,
           'dir': f'data/sinus_viridis/gen/{stem}', 'region': 'Roman', 'difficulty': 'Normal;Hard',
           'type': 'Normal;Starter', 'placeholder': 'XL', 'anchor_guid': 108749,
           'mod_id': f'generator-seed-{seed:03d}', 'mod_folder': f'[Island] Generator Seed {seed:03d} XL',
           'version': '3.0.0'}
    isl['path'] = isl['dir']+'/'+isl['stem']+'.a7m'
    return isl


def export(seed, dest_root):
    """Island mod (own RandomIsland asset + files under own stem, zusatzinsel.py) plus a test world with the
    island fixed at one corner (so the tester sees it in the first game), both zipped and validated."""
    import zusatzinsel as Z
    isl = island_def(seed)
    _, src, a7m = build_paths(seed)
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    mod = dest_root/isl['mod_folder']
    if mod.exists():
        shutil.rmtree(mod)
    Z.export_island(src, TEMPLATE_STEM, mod, isl)
    from island_terrain import patch_island         # river fit on the packed heightfield (legacy R8 path too)
    path = mod/isl['dir']/(isl['stem']+'.a7m')
    binary, _ = patch_island(path, verify_terrain=True)
    if binary is not None:
        draft = path.with_suffix('.a7m.tmp')
        draft.write_bytes(binary)
        os.replace(draft, path)
    assets = mod/'data/base/config/export/assets.xml'
    assets.parent.mkdir(parents=True)
    assets.write_text(Z.island_assets_xml(isl), encoding='utf-8')
    german = (f'Generator 3, Seed {seed}: eigenstaendige ZUSAETZLICHE XL-Insel im Latium-Inselpool (GUID {isl["guid"]}, '
              f'Pfad {isl["dir"]}). Komplett aus dem Seed erzeugt (Makroplan + OG-Ausschnitte). Ersetzt keine Originalinsel.')
    english = (f'Generator 3, seed {seed}: additional XL island in the Latium random pool (own GUID {isl["guid"]}, own path), '
               'generated from the seed alone. Replaces no original island.')
    info = json.loads(Z.island_modinfo(isl, german, english))
    info['ModName'] = Z._languages(f'Generator Seed {seed:03d} - Zusatzinsel (XL-Pool)')
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for f in ('Inselvorschau.png',):
        if (build_paths(seed)[0]/f).exists():
            shutil.copy2(build_paths(seed)[0]/f, dest_root/f)
    return mod, isl


def check_package(seed, mod, isl):
    import zusatzinsel as Z
    import re
    _, src, a7m = build_paths(seed)
    res = {'island_files': Z.check_island(src, TEMPLATE_STEM, mod, isl, fit_surface=True)}
    old = Z.ISLAND
    try:
        Z.ISLAND = isl                       # simulate_pool checks the GUID of Z.ISLAND
        res['pool'] = Z.simulate_pool(Z.game_assets(), mod/'data/base/config/export/assets.xml')
    finally:
        Z.ISLAND = old
    files = [p for p in mod.rglob('*') if p.is_file()]
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    res['longest_installed_path'] = max(len(game_mods+mod.name+'/'+p.relative_to(mod).as_posix()) for p in files)
    res['files_under_data_base_provinces'] = [p.as_posix() for p in files if '/data/base/provinces/' in p.as_posix()]
    res['modops_touching_108749'] = re.findall(r'<ModOp[^>]*GUID="108749"[^>]*Type="(?!addNextSibling)', (mod/'data/base/config/export/assets.xml').read_text())
    pool_ok = (res['pool']['original_assets_unchanged'] and res['pool']['guid_unique'] and res['pool']['new_guid_free_in_game']
               and res['pool']['latium_xl_starter_pool_with_mod'] == res['pool']['latium_xl_starter_pool_game']+[isl['name']])
    files_ok = all(v for k, v in res['island_files'].items() if k.endswith(('identical', 'changed', 'no_stem', 'paths')))
    res['all_checks_passed'] = bool(pool_ok and files_ok and res['longest_installed_path'] < 240
                                    and not res['files_under_data_base_provinces'] and not res['modops_touching_108749'])
    return res


def zip_package(seed, dest_root, mod):
    import zusatzinsel as Z
    z = Path(dest_root)/f'Generator-Seed-{seed:03d}-Mod.zip'
    size = Z.zip_folder(mod, z)
    return z, size


# ================================================================== renders
def render(seed, a7m=None, out_png=None):
    """Offline render (render_island, overview) of the exported island."""
    a7m = a7m or build_paths(seed)[2]
    out_png = out_png or seed_dir(seed)/'render-overview.png'
    cmd = [sys.executable, str(BASE/'render_island.py'), str(a7m), str(out_png), '--view', 'overview']
    r = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout)[-800:]
    return out_png, None


# ================================================================== pipeline driver
LAST_PEAK_MB = [None]      # peak working set of the last _run child (Windows), read by generate()


def _run(cmd, log):
    t = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        # Popen + wait instead of run: the process object keeps the handle open, so the peak memory of the
        # finished child can still be read (R2 measurement for the parallel batch)
        pr = subprocess.Popen(cmd, cwd=BASE, stdout=f, stderr=subprocess.STDOUT)
        code = pr.wait()
        LAST_PEAK_MB[0] = _peak_handle(pr) if os.name == 'nt' else None
    return code, round(time.time()-t, 1)


def _peak_handle(pr):
    """Peak working set via the Popen handle (valid after exit until the object is dropped)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        ok = ctypes.WinDLL('psapi').GetProcessMemoryInfo(wintypes.HANDLE(int(pr._handle)), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize/2**20) if ok else None
    except Exception:
        return None


def _tail(log, n=6):
    try:
        return Path(log).read_text(encoding='utf-8', errors='replace').strip().splitlines()[-n:]
    except OSError:
        return []


def generate(seed, do_export=False, variants=VARIANTS, verbose=True, ranks=PLAN_RANKS):
    """Seed -> gate result.  A failing terrain variant is repaired by the next variant (new quilt/river
    streams on the same makro plan); a seed whose every variant fails is discarded.
    R2: the plan is chosen with plan_check (4 bays, enough flat plain); a terrain variant whose exact
    buildable-land estimate (est_build = the gate's rule on the terrain) is below BUILD_MIN is not built.
    R2 plan fallback: when the variants of a plan are used up (or two built variants fail the same gate key),
    the next accepted makro plan of the same seed (rank 1, 2) is tried - deterministic, gate unchanged."""
    import makro_v2 as mk
    import p6_fast as P6                 # P6: identical plan ranks skipped, map attempt budget (P6_OFF=1: off)
    sd = seed_dir(seed)
    sd.mkdir(parents=True, exist_ok=True)
    times = dict(makro_s=0., makro_cached=True)
    attempts = []
    res = None
    plan = None
    p6r, p6b, p6_stop = P6.Ranks(), P6.Budget(os.environ.get('A1_SIZE', 'XL')), False
    p6c = P6.Crashes()                                       # hotfix 0.12.4 (#1): a crash is an error, not a reject
    import s1_fast as S1                                     # S1: next terrain variants start ahead (S1_OFF=1: off)
    S1.begin(variants)
    for rank in range(ranks):
        t = time.time()
        plan = mk.run_seed(seed, rank)
        times['makro_s'] = round(times['makro_s']+plan.get('seconds', round(time.time()-t, 1)), 1)
        if plan.get('gate_fail') or len(plan['bays']) != 4:
            if rank == 0:
                res = dict(seed=seed, passed=False, failed=['makro gate: %s' % plan['gate_fail']
                                                            if plan.get('gate_fail') else 'makro: %d harbour bays (need 4)' % len(plan['bays'])],
                           times=times, attempts=[])
                (sd/'gate.json').write_text(json.dumps(res, indent=2))
                if verbose:
                    print(f'seed {seed}: discarded before terrain ({res["failed"][0]})', flush=True)
                return res
            break                                            # no further plan: the seed keeps its failures
        r0 = p6r.same_as(rank, plan)
        if r0 is not None:                                   # P6: same plan -> same attempts, same failures
            attempts.append(p6r.skip_row(rank, r0))
            if r0 in p6r.res:
                res = p6r.res[r0]
            continue
        gate_fails = {}
        built = False
        for v in variants:
            if not p6b.take(attempts):                       # P6: map candidate out of terrain attempts
                p6_stop = True
                break
            at = dict(variant=v) if rank == 0 else dict(plan=rank, variant=v)
            cmd = [sys.executable, str(BASE/'run_v16.py'), str(seed), '--variant', str(v), '--out', str(sd/'terrain.pkl')]
            tag = f'v{v}' if rank == 0 else f'p{rank}v{v}'
            code, at['terrain_s'] = _run(cmd+(['--plan', str(rank)] if rank else []), sd/f'run-{tag}.log')
            at['terrain_peak_mb'] = LAST_PEAK_MB[0]
            if code != 0:
                at['error'] = 'terrain: '+' | '.join(_tail(sd/f'run-{tag}.log', 3))
                attempts.append(at)
                crash = P6.crash_of(sd/f'run-{tag}.log', code)
                if crash is not None and p6c.add(at, crash, attempts, p6b):
                    break                                    # #1: same error twice in a row - stop the seed
                continue
            d = pickle.loads((sd/'terrain.pkl').read_bytes())
            sites = d.get('og_slot_sites', [])
            at['og_river_sites'] = sum(s['kind'] == 'river' for s in sites)
            at['og_mine_sites'] = sum(s['kind'] == 'mine' for s in sites)
            if at['og_river_sites'] < 7 or at['og_mine_sites'] < 10:
                # cheap pre-gate: the template needs 10 mine objects (slots_v112.author_objects asserts), >= 7 OG river sites
                at['error'] = f'slots: {at["og_river_sites"]} OG river / {at["og_mine_sites"]} OG mine sites'
                attempts.append(at)
                continue
            at['est_build_tiles'] = (d.get('gen3') or {}).get('est_build_tiles')
            if at['est_build_tiles'] is not None and at['est_build_tiles'] < BUILD_MIN:
                # R2 pre-gate: est_build is the gate's own rule on this terrain (identical to the exported value on
                # seeds 1-22), so building it could only fail the gate -> next variant at once (saves build+export)
                at['error'] = f'pre-gate: buildable land {at["est_build_tiles"]} < {BUILD_MIN}'
                attempts.append(at)
                continue
            import plateau_b3                   # B3 pre-gate on the terrain (terraces / aqueduct reach), saves the build
            b3f = plateau_b3.pregate(sd/'terrain.pkl') if plateau_b3.B3['on'] else []
            if b3f:
                at['error'] = 'B3 pre-gate: '+','.join(b3f)
                attempts.append(at)
                continue
            code, at['build_s'] = _run([sys.executable, str(BASE/'build_sinus_viridis_16.py'), str(seed), BUILD_VERSION,
                                        '--pkl', str(sd/'terrain.pkl'), '--out', str(sd/'build')], sd/f'build-{tag}.log')
            at['build_peak_mb'] = LAST_PEAK_MB[0]
            if code != 0:
                at['error'] = 'build: '+' | '.join(_tail(sd/f'build-{tag}.log', 3))
                attempts.append(at)
                continue
            t = time.time()
            stage = sd/'package'
            mod, isl = export(seed, stage)
            pk = check_package(seed, mod, isl)
            at['package_s'] = round(time.time()-t, 1)
            t = time.time()
            res = gate(seed, pk)
            at['gate_s'] = round(time.time()-t, 1)
            at['failed'] = res['failed']
            attempts.append(at)
            built = True
            if res['passed'] or ONE_BUILD[0]:     # A2: one full build per island, terrain
                break                             # variants only before the first build
            for k in res['failed']:
                gate_fails[k] = gate_fails.get(k, 0)+1
            if max(list(gate_fails.values())+[0]) >= 2:
                # the same gate key failed on two built variants: it sits in the plan (coast, bays), not in the
                # random detail streams -> the next plan is the cheaper repair
                break
        p6r.done(rank, res, built)
        if p6_stop or p6c.repeat or (res is not None and res.get('passed')):
            break
    S1.end()                                                 # S1: unused prefetched variants killed + removed
    if p6_stop:
        res = dict(seed=seed, passed=False, failed=[p6b.reason()], p6_cap=p6b.cap)
    err = p6c.result(dict(seed=seed), attempts, p6b.cap)     # #1: repeated crash / every attempt crashed
    if err is not None and not (res is not None and res.get('passed')):
        res = err
        if verbose:
            print(f'seed {seed}: ERROR {err["error"]} | ' + err['error_tail'].replace(chr(10), ' | '), flush=True)
    if res is None:
        res = dict(seed=seed, passed=False, failed=['no variant reached the gate'])
    if plan is not None and plan.get('r2_plain') is not None:
        times['plan_plain'] = plan['r2_plain']
        times['makro_attempt'] = plan.get('attempt')
        times['plan_rank'] = plan.get('rank', 0)
    res['attempts'] = attempts
    times.update({k: round(sum(a.get(k, 0) for a in attempts), 1) for k in ('terrain_s', 'build_s', 'package_s', 'gate_s')})
    times['island_s'] = round(sum(times[k] for k in ('terrain_s', 'build_s', 'package_s', 'gate_s')), 1)
    times['island_with_makro_s'] = round(times['island_s']+(times['makro_s'] or 0), 1)
    res['times'] = times
    if res.get('passed'):
        t = time.time()
        png, err = render(seed)
        # G1 fix run 3: seed folders on a short path (A1_SEED_ROOT on a subst drive, Windows MAX_PATH) are not
        # below BASE (resolved) - report the absolute path there instead of failing a passed build
        res['render'] = (str(png.relative_to(BASE)) if png.is_relative_to(BASE) else str(png)) if png else None
        res['render_error'] = err
        res['times']['render_s'] = round(time.time()-t, 1)
        if do_export:
            res['export'] = publish(seed)
    if not P6.capped(res):                # P6: a budget-dropped map candidate is not built (no gate.json)
        (sd/'gate.json').write_text(json.dumps(res, indent=2, default=str))
    if verbose:
        print(f'seed {seed}: {"PASS" if res.get("passed") else "FAIL"} {res.get("failed")} {json.dumps(times)}', flush=True)
    return res


def publish(seed):
    """Copy the validated package of a passed seed to <WS>/Generator Seeds/Seed-<n>/ and zip it."""
    dest = SEEDS_OUT/f'Seed-{seed:03d}'
    if dest.exists():
        shutil.rmtree(dest)
    mod, isl = export(seed, dest)
    pk = check_package(seed, mod, isl)
    z, size = zip_package(seed, dest, mod)
    sd = seed_dir(seed)
    for f in ('render-overview.png', 'gate.json'):
        if (sd/f).exists():
            shutil.copy2(sd/f, dest/f)
    (dest/'Pruefbericht.json').write_text(json.dumps(dict(package=pk, zip=z.name, zip_bytes=size, island=isl), indent=2))
    assert pk['all_checks_passed'], pk
    return dict(folder=str(dest.relative_to(BASE)), zip=z.name, zip_bytes=size, guid=isl['guid'], stem=isl['stem'])


def sheet(seeds, out_png):
    """One column per seed: top view (build preview, rivers marked) and offline 3D render, gate values below."""
    from PIL import Image, ImageDraw
    import makro_v2 as mk
    W = 420
    cols = []
    for sd_ in seeds:
        d = seed_dir(sd_)
        g = json.loads((d/'gate.json').read_text())
        top = d/'build'/'Inselvorschau.png'
        ren = d/'render-overview.png'
        RH = int(W*.8)
        col = Image.new('RGB', (W, W+RH+190), (20, 20, 24))
        if top.exists():
            col.paste(Image.open(top).convert('RGB').resize((W, W)), (0, 0))
        if ren.exists():
            im = Image.open(ren).convert('RGB')
            w0, h0 = im.size
            im = im.crop((int(w0*.16), int(h0*.06), int(w0*.84), int(h0*.06)+int(w0*.68*.8)))
            col.paste(im.resize((W, RH)), (0, W))
        dr = ImageDraw.Draw(col)
        f = mk._font(15)
        v = g.get('values', {})
        t = g.get('times', {})
        lines = [f'Seed {sd_}: {"BESTANDEN" if g.get("passed") else "VERWORFEN " + ",".join(g.get("failed", []))}',
                 f'Bauflaeche {v.get("buildable_land_tiles")}  Haefen {v.get("harbour_curves")}  Kontor-Buchten {v.get("kontor_bays")}',
                 f'OG-Fluss {v.get("og_river_sites")}  OG-Berg {v.get("og_mine_sites")}  Duene {v.get("dune")}',
                 f'Steigung p90 {v.get("plain_grade_p90")}  steil {v.get("plain_steep_share")}  Wand {v.get("wall_share")}',
                 f'Sperre Land {v.get("land_blocked")}  Meer {v.get("open_sea_blocked")}  Paket {v.get("package_valid")}',
                 f'Laufzeit Insel {t.get("island_s")} s (+ Makro {t.get("makro_s")} s)']
        for i, L in enumerate(lines):
            dr.text((6, W+RH+6+i*30), L, fill=(235, 235, 235), font=f)
        cols.append(col)
    sheet_img = Image.new('RGB', (W*len(cols)+6*(len(cols)-1), cols[0].size[1]), (0, 0, 0))
    for i, c in enumerate(cols):
        sheet_img.paste(c, (i*(W+6), 0))
    sheet_img.save(out_png)
    return out_png


TEST_WORLD = {'slug': 'generator-seeds-testwelt', 'display': 'Generator Seeds Testwelt', 'guid': GUID0+90,
              'description': 'Test world: the Generator 3 islands fixed at the XL starter corners, other XL places random'}


def build_test_world(seeds, dest_root):
    """TAMPER world (Latium) with the published generator islands FIXED at XL starter corners (MapFilePath, like the
    Sinus Viridis worlds 1.6-1.12) so the first game shows them; the remaining XL places draw from the pool."""
    import zusatzinsel as Z
    from zipfile import ZipFile
    from tempfile import TemporaryDirectory
    cwd, config, fdb, mod_exporter, models, xml_io = Z._tamper()
    try:
        lat, alb = Z.pool_test_templates(models, config)
        isls = [island_def(s) for s in seeds]
        xl = [e for e in lat.islands if e.size == 'ExtraLarge']
        for e, isl in zip(xl, isls):
            e.map_file_path = isl['path']
            e.element_type = 0
        class XMLWriter:
            _resolve_and_save_xml = staticmethod(xml_io.save_xml)
        with TemporaryDirectory(prefix='gen3-') as work:
            work = Path(work)
            mod_exporter.build_mod_zip([lat, alb], TEST_WORLD['slug'], TEST_WORLD['display'], TEST_WORLD['description'],
                                       TEST_WORLD['guid'], str(work/'map.zip'), XMLWriter(), progress=lambda v: None)
            with ZipFile(work/'map.zip') as archive:
                archive.extractall(work/'map')
            source = next((work/'map').iterdir())
            target = Path(dest_root)/source.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
    finally:
        os.chdir(cwd)
    info = json.loads((target/'modinfo.json').read_text(encoding='utf-8'))
    info['Version'] = '3.0.0'
    info['Dependencies']['Require'] = [i['mod_id'] for i in isls]
    info['Dependencies']['LoadAfter'] = [i['mod_id'] for i in isls]
    info['Description']['German'] = ('Testwelt Generator 3: Latium, XL-Starterplaetze fest belegt mit ' +
                                     ', '.join(f'Seed {s} ({island_def(s)["stem"]})' for s in seeds) +
                                     '; die uebrigen XL-Plaetze ziehen zufaellig aus dem Pool.')
    (target/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+chr(10), encoding='utf-8')
    chk = Z.check_pool_test_map(target)
    z = Path(dest_root)/'Generator-Seeds-Testwelt.zip'
    size = Z.zip_folder(target, z)
    return dict(folder=target.name, zip=z.name, zip_bytes=size, check=chk)


def _batch_one(seed):
    """Process-pool worker: one seed, quiet; returns the ledger row."""
    t = time.time()
    try:
        r = generate(seed, verbose=False)
    except Exception as e:                                   # a crash is a failed seed, the batch goes on
        import traceback
        return dict(seed=seed, passed=False, failed=[f'crash: {type(e).__name__}: {e}'],
                    trace=traceback.format_exc()[-1500:], wall_s=round(time.time()-t, 1), pid=os.getpid())
    return dict(seed=seed, passed=r.get('passed'), failed=r.get('failed'), times=r.get('times'),
                attempts=r.get('attempts'), wall_s=round(time.time()-t, 1), pid=os.getpid())


def _pool_init():
    """Worker start: path setup once and the OG caches warm (one process at a time builds missing caches)."""
    import ogdata as _og                                  # noqa: F401  (sys.path)


def batch_parallel(seeds, jobs, ledger):
    """R2: generate many seeds in a process pool (each worker runs whole seeds; terrain/build stay child
    processes so their memory is returned after every stage).  Ledger: one fsynced JSON line per finished seed.
    Deterministic per seed - the pool only changes the order of completion, never a result."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    import ground_v19
    for nm in ogdata.NAMES:                                # build the shared OG tint caches before the pool
        ground_v19.tint_source(nm)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    import makro_v2 as mk
    mk.set_batch_workers(jobs)                             # R2b: plan-search workers per seed process
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context('spawn'), initializer=_pool_init) as ex:
        futs = {ex.submit(_batch_one, s): s for s in seeds}
        for f in as_completed(futs):
            row = f.result()
            row['batch_elapsed_s'] = round(time.time()-t0, 1)
            rows.append(row)
            with open(ledger, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, default=str)+'\n')
                fh.flush()
                os.fsync(fh.fileno())
            print(f'seed {row["seed"]}: {"PASS" if row.get("passed") else "FAIL"} {row.get("failed")} '
                  f'{row.get("wall_s")} s', flush=True)
    ok = sum(bool(r.get('passed')) for r in rows)
    print(f'passed {ok}/{len(rows)} in {time.time()-t0:.0f} s with {jobs} jobs', flush=True)
    _cleanup('generator_v3 batch --jobs', seeds)
    return 0


def _cleanup(source, seeds):
    """C1: remove the regenerable intermediate builds (failed / published seeds, older generators) at the end of a
    batch; never touches what karte_r5 / debug_testmodus read.  GENERATOR_NO_CLEANUP=1 disables it."""
    try:
        import cleanup_work
        cleanup_work.auto(source, fresh=[seed_dir(s) for s in seeds])
    except Exception as ex:                            # cleanup must never fail a batch
        print(f'cleanup_work skipped: {ex!r}', flush=True)


def _range(spec):
    if '-' in spec:
        a, b = spec.split('-')
        return list(range(int(a), int(b)+1))
    return [int(s) for s in spec.split(',')]


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0]
    if cmd == 'generate':
        seed = int(argv[1])
        res = generate(seed, do_export='export' in argv[2:])
        return 0 if res.get('passed') else 2
    if cmd == 'gate':
        seed = int(argv[1])
        mod = seed_dir(seed)/'package'/island_def(seed)['mod_folder']
        pk = check_package(seed, mod, island_def(seed)) if mod.exists() else None
        print(json.dumps(gate(seed, pk), indent=2, default=str))
        return 0
    if cmd == 'sheet':
        print(sheet(_range(argv[1]), Path(argv[2])))
        return 0
    if cmd == 'publish':
        print(json.dumps(publish(int(argv[1])), indent=2))
        return 0
    if cmd == 'testworld':
        if '--debug' in argv[2:]:                   # R13: separate debug world + debug mod (debug_testmodus.py)
            import debug_testmodus
            res = debug_testmodus.build_debug_world(['G3-%d' % s for s in _range(argv[1])], SEEDS_OUT)   # R13b: G3 IDs
            print(json.dumps(res, indent=2))
            return 0 if res['all_checks_passed'] else 2
        print(json.dumps(build_test_world(_range(argv[1]), SEEDS_OUT), indent=2))
        return 0
    if cmd == 'og-gates':
        print(json.dumps(og_reference(force=True), indent=2))
        print(json.dumps(gate_limits(), indent=2))
        return 0
    if cmd == 'batch' and '--jobs' in argv:
        return batch_parallel(_range(argv[1]), int(argv[argv.index('--jobs')+1]),
                              Path(argv[argv.index('--ledger')+1]) if '--ledger' in argv else WORK/'batch.jsonl')
    if cmd == 'batch':
        seeds = _range(argv[1])
        want = int(argv[argv.index('--want')+1]) if '--want' in argv else 5
        npkg = int(argv[argv.index('--package')+1]) if '--package' in argv else 0
        passed, ledger = [], WORK/'batch.jsonl'
        for s in seeds:
            if len(passed) >= want:
                break
            r = generate(s)
            with open(ledger, 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(seed=s, passed=r.get('passed'), failed=r.get('failed'), times=r.get('times')),
                                   default=str)+'\n')
                f.flush()
                os.fsync(f.fileno())
            if r.get('passed'):
                passed.append(s)
        for s in passed[:npkg]:
            print('published', publish(s), flush=True)
        print('passed seeds', passed, flush=True)
        _cleanup('generator_v3 batch', seeds)
        return 0
    print(__doc__)
    return 1


import s1_fast  # noqa: E402  S1: base child runner with terrain prefetch (below every hook; S1_OFF=1: plain _run)
s1_fast.install(sys.modules[__name__])


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
