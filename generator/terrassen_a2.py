"""A2: terraces derived from the source heights - the B3 rules are made in the terrain stage, not only checked.

A1 left 9 XL / 21 L of 50 seeds on the B3 pre-gate (plateau_steps < 3, step_share < OG min, reach_share < OG min):
the terrace rings of plateau_b3.terrace_plan are drawn before the OG slot sites exist, the quilt / shave then
flattened them or left mesas above every source.  A2 runs AFTER the OG slot transplant + shave + A1 edge_fix (hook
konstrukt_a1.install_edge), when the aqueduct sources (mine / mountain slots) are fixed:

  1 levels     the terrace floor levels come from the source heights: top floor = median source ground + AQ_SRC -
               AQ_MIN (the highest ground an aqueduct channel from that source can still feed), every further floor
               STEP metres below.  Floors are cut by LOWERING the building land onto the next level below (never
               raised, so the aqueduct reach can only grow); risers keep a grade the build still counts as building
               land (<= .24) and the B3 measurement counts as riser (>= .14).
  2 reach      if the aqueduct reach is below the OG minimum, the b3.7 shave runs again with more passes / depth
               (the staircase restores the risers the deeper shave flattens - a1.1's failure).
  3 choose     variants (STEP, riser grade) are measured with the B3 pre-gate emulation (plateau_b3.load_pkl rules,
               0.5 s each); the first variant that keeps all three B3 rows (reach + margin) wins, else the best one;
               the untouched terrain is kept when it already passes.

Never within KEEP_SITE tiles of an OG slot site (the OG window must match), KEEP_RIVER of a river or within
COAST_FADE tiles of the coast (K1 coast profile stays exactly as K1 made it).

    python terrassen_a2.py test <terrain.pkl> [...]      offline: B3 values before / after (pkl not written)
"""
import os
import sys
import time

import ogdata  # noqa: F401
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt as edt, gaussian_filter as gf

VERSION = 'a2.3'
ON = os.environ.get('A2_TERRACE_OFF') != '1'
STEPS = (3.0, 3.6, 2.6)      # m: floor spacing variants (OG risers 2-4 m; measured riser band needs >= 2 m)
RISER_G = (.145, .13, .16)
KEEPS = (0., .4)                   # share of the fall the floors keep (0 = flat floors)               # target mean riser grade variants (peak = 1.5 x; build land <= .24 after smoothing)
SLOPE_SIGMA = 6.                   # tiles: smoothing of the plain slope that sets the riser width
HS_SIGMA = 2.5                     # tiles: smoothing of the heights the staircase is cut from (micro relief stays)
KEEP_SITE = 16.                    # tiles (= B3_SHAVE keep_sites)
KEEP_RIVER = 5.                    # river_dist units
COAST_FADE = (12., 20.)            # tiles from the sea: no change .. full change
LINEAR = True                      # constant-grade riser (smoothstep peaks at 1.5 x the mean)
RISER_SMOOTH = 2.                  # tiles
CORE_MARGIN = 1.3                  # protected square = this x the Stadtkern city minimum (plateau_b3 flat floor 1.05)
CORE_PAD = 6                       # tiles around the Stadtkern plan rectangle without a staircase
MAX_DROP = 3.0                     # m: lowering cap per tile
REACH_MARGIN = .002                # reach above the OG minimum the A2 step aims at (pkl emulation vs build)
MAX_SHAVES = 3                     # deeper shaves per island (each ~3-8 s)
STAIRCASE_G1_OFF = os.environ.get('A2_STAIRCASE', '') != '1'   # G1: staircase only with G1_POSTFIX=1 / A2_STAIRCASE=1
SHAVE_MORE = dict(iters=10, max_dz=9., target=.985)


def _d(out):
    import plateau_b3 as pb
    gh = out['h']
    n = (gh.shape[0]-1)//2
    rd = out.get('river_dist')
    river = (rd[1::2, 1::2][:n, :n] < 2.) if rd is not None else np.zeros((n, n), bool)
    mines = [tuple(s['pos']) for s in out.get('og_slot_sites', []) if s['kind'] == 'mine']
    area = pb.site_patch(out, pb.build_area(gh, np.asarray(out['area']), rd))
    return dict(name='a2', gh=gh, area=area, river=river, n=n, mines=mines)


def values(out):
    import plateau_b3 as pb
    d = _d(out)
    F = pb.fields(d)
    p, _, _ = pb.plateaus(d, F)
    s, _, _ = pb.supply(d, F)
    return dict(plateau_steps=p['plateau_steps'], step_share=p['step_share'], reach_share=s['reach_share'],
                source_h_med=p.get('source_h_med')), d, F


def city(out):
    """Stadtkern compact city rectangle on the terrain (stadtkern_r3b.buildable_mask / city_rect on the build-area
    emulation, OG slot sites as slots; XL-0003: 15210 here, 15600 in the build gate)."""
    import stadtkern_r3b
    d = _d(out)
    n = d['n']
    sl = [(s['pos'][0], s['pos'][2]) for s in out.get('og_slot_sites', [])]
    m = stadtkern_r3b.buildable_mask(out['h'][:2*n+1, :2*n+1], d['area'][:n, :n], d['river'], sl, ())
    return stadtkern_r3b.city_rect(m)['compact']['area']


def failed(v, size):
    import plateau_b3 as pb
    lim = dict(pb.gate_limits(size))
    if 'reach_share' in lim:
        lim['reach_share'] = ('>=', lim['reach_share'][1]+REACH_MARGIN)
    return [k for k, r in lim.items() if k in v and (v[k] is None or not pb.ok(v[k], r))]


def _weight(out, d, F):
    gh = out['h']
    n = d['n']
    hc, grade, isl, build, riv = F
    land = hc > .3
    zz, xx = np.mgrid[:n, :n]+.5
    keep = np.zeros((n, n), bool)
    for s in out.get('og_slot_sites', []):
        keep |= np.hypot(xx-s['pos'][0], zz-s['pos'][2]) < KEEP_SITE
    pt = out.get('og_site_patch')
    if pt is not None and len(pt.get('idx', [])):
        idx = np.asarray(pt['idx']).astype(int)
        k2 = np.zeros(keep.size, bool)
        k2[idx[idx < k2.size]] = True
        keep |= binary_dilation(k2.reshape(keep.shape), iterations=3)
    rd = out.get('river_dist')
    if rd is not None:
        keep |= rd[1::2, 1::2][:n, :n] < KEEP_RIVER
    coast = edt(land)
    wc = np.clip((coast-COAST_FADE[0])/(COAST_FADE[1]-COAST_FADE[0]), 0, 1)
    plain = binary_dilation(build, iterations=2) & land
    w = np.clip(gf(plain.astype(float), 2.)*1.6-.3, 0, 1)*wc
    wk = 1.-np.clip(gf(keep.astype(float), 3)*2, 0, 1)
    wk[keep] = 0.
    core = ((out.get('gen3') or {}).get('b3') or {}).get('core') or (out.get('lay') or {}).get('b3_core')
    if core is not None:
        # Stadtkern: the flat city floor of plateau_b3 (B3_CORE_FLAT) stays one floor (city_compact_tiles)
        # (a centred square of CORE_MARGIN x the city minimum + CORE_PAD, like plateau_b3._core_weight)
        z0, x0, z1, x1 = [int(v) for v in core]
        try:
            import stadtkern_r3b
            lim = stadtkern_r3b.city_limit((out.get('gen3') or {}).get('b3_size') or os.environ.get('A1_SIZE') or 'XL')
        except Exception:                # noqa: BLE001
            lim = None
        cz, cx = (z0+z1)//2, (x0+x1)//2
        hz, hx = (z1-z0)//2, (x1-x0)//2
        if lim:
            side = int(np.ceil(np.sqrt(CORE_MARGIN*lim)))
            hz, hx = min(side, z1-z0)//2, min(side, x1-x0)//2
        C = np.zeros((n, n))
        C[max(cz-hz-CORE_PAD, 0):cz+hz+CORE_PAD, max(cx-hx-CORE_PAD, 0):cx+hx+CORE_PAD] = 1.
        wk = wk*(1.-np.clip(2*gf(C, 4.), 0, 1))
    return w*wk


def staircase(out, d, F, step, g_riser, keep=0.):
    """Coarse-tile lowering field (>= 0) that cuts the plain into floors at source-derived levels.  keep > 0: the
    floors keep that share of the underlying fall (period step/(1-keep), riser height `step`) - flat floors after
    every riser leave the aqueduct channel 2.8 + step m above the next floor, a falling floor lets it catch up."""
    import plateau_b3 as pb
    hc = F[0]
    land = hc > .3
    wl = gf(land.astype(float), HS_SIGMA)
    hs = gf(np.where(land, hc, 0.), HS_SIGMA)/np.maximum(wl, 1e-3)
    gz, gx = np.gradient(gf(hs, SLOPE_SIGMA))
    slope = np.hypot(gz, gx)
    ys = [y for _, y, _ in d['mines']]
    top = (float(np.median(ys)) if ys else float(np.percentile(hc[land], 90)))+pb.AQ_SRC-pb.AQ_MIN
    P = step/(1.-keep)
    t = (hs-top)/P                     # level 0 = top floor; riser tops at top - k*P
    k = np.floor(t)
    f = t-k
    # riser share of one period: rise `step` over step/g_riser tiles, the period is P/slope tiles
    r = np.clip((1.-keep)*slope/g_riser, .12, 1.-keep)
    s = np.clip((f-(1.-r))/r, 0, 1)
    sr = s if LINEAR else s*s*(3-2*s)
    phi = np.where(f <= 1.-r, keep*f/np.maximum(1.-r, 1e-3), keep+(1.-keep)*sr)
    drop = np.clip((hs-(top+P*(k+phi))), 0, MAX_DROP)
    staircase.riser = (s > 0) & (s < 1)
    return drop


def apply_drop(out, drop, w):
    gh = out['h']
    n = (gh.shape[0]-1)//2
    D = drop*w
    D2 = np.zeros_like(gh)
    D2[:2*n, :2*n] = np.repeat(np.repeat(D, 2, 0), 2, 1)
    D2 = gf(D2, 1.)
    gh[...] = np.where(D2 > 0, np.maximum(gh-D2, np.minimum(gh, .6)), gh)
    rz = getattr(staircase, 'riser', None)
    if RISER_SMOOTH and rz is not None:
        # the quilted OG micro relief on a riser + the riser grade exceed the build limit (.24, 3x3 max): the riser
        # band is smoothed (Gaussian RISER_SMOOTH tiles) so it stays building land and the aqueduct can cross it
        R = gf((rz & (D > .05)).astype(float), 1.5)*np.clip(w*2, 0, 1)
        R2 = np.zeros_like(gh)
        R2[:2*n, :2*n] = np.repeat(np.repeat(np.clip(R*2, 0, 1), 2, 0), 2, 1)
        gh[...] = gh*(1-R2)+gf(gh, 2*RISER_SMOOTH)*R2
    return int((D > .1).sum())


def _shave_more(out):
    import plateau_b3 as pb
    old = dict(pb.B3_SHAVE)
    try:
        pb.B3_SHAVE.update(SHAVE_MORE)
        inner = getattr(pb.shave, '_a1_inner', None) or pb.shave
        return inner(out)
    finally:
        pb.B3_SHAVE.clear()
        pb.B3_SHAVE.update(old)


def _score(v, size):
    import plateau_b3 as pb
    lim = dict(pb.gate_limits(size))
    f = failed(v, size)
    pen = 0.
    if 'reach_share' in lim:
        pen += max(0., lim['reach_share'][1]+REACH_MARGIN-v['reach_share'])*50
    if 'step_share' in lim:
        pen += max(0., lim['step_share'][1]-v['step_share'])*50
    if 'plateau_steps' in lim:
        lo, hi = lim['plateau_steps'][1]
        pen += max(0, lo-v['plateau_steps'], v['plateau_steps']-hi)
    return (len(f), pen)


def guarantee(out, size):
    """Make the three B3 rows on the terrain (in place); returns the info dict for out['gen3']."""
    t0 = time.time()
    if not ON:
        return dict(a2=VERSION, off=True)
    v0, d, F = values(out)
    info = dict(a2=VERSION, before=v0, variant=None)
    if not failed(v0, size):
        info.update(after=v0, seconds=round(time.time()-t0, 1))
        return info
    gh0, area0 = out['h'].copy(), np.array(out['area'], copy=True)
    best = (_score(v0, size), None, gh0, area0, v0)
    city_lim = None
    if (((out.get('gen3') or {}).get('b3') or {}).get('core')) is not None:
        try:
            import stadtkern_r3b
            lim = stadtkern_r3b.city_limit(size)
            c0 = city(out)
            info['city_before'] = c0
            city_lim = lim if lim and c0 >= lim else None
        except Exception as e:         # noqa: BLE001
            info['city_error'] = repr(e)
    terr_ok = 'plateau_steps' not in failed(v0, size) and 'step_share' not in failed(v0, size)
    import grund_g1
    import minen_f3
    if (grund_g1.GROUND_ON and not grund_g1.POSTFIX and STAIRCASE_G1_OFF
            and minen_f3.klass(size) not in minen_f3.DLC_CLASSES):
        # G1: no staircase cut into the finished relief (it cost .04 of the buildable lowland and drew the straight
        # riser at the Stadtkern pad); the terraces are built at construction (plateau_b3 + grund_g1.RISER_G).  A
        # variant whose terraces miss the B3 rows is rejected by the B3 pre-gate (A1 tries the next variant).
        info['g1_staircase_off'] = not terr_ok
        terr_ok = True
    cands = [(None, None, 0.)] if terr_ok else [(st, g, kp) for kp in KEEPS for st in STEPS for g in RISER_G]
    shaves = 0
    for st, g, kp in cands:
        out['h'][...] = gh0
        out['area'][...] = area0
        if st is not None:
            apply_drop(out, staircase(out, d, F, st, g, kp), _weight(out, d, F))
        if city_lim and city(out) < city_lim:
            info.setdefault('city_rejected', []).append((st, g, kp))
            continue                   # the staircase cut the Stadtkern rectangle below the city minimum
        v, _, _ = values(out)
        tag = (st, g, kp, False)
        f = failed(v, size)
        if f == ['reach_share'] and shaves < MAX_SHAVES:
            # terraces made, reach short: the deeper shave lowers the mesas above the channel (staircase first,
            # so the shave works on the final floors and the risers stay)
            shaves += 1
            info['shave_more'] = _shave_more(out)
            v, _, _ = values(out)
            tag = (st, g, kp, True)
        sc = _score(v, size)
        if sc < best[0]:
            best = (sc, tag, out['h'].copy(), np.array(out['area'], copy=True), v)
        if not sc[0]:
            break
    out['h'][...] = best[2]
    out['area'][...] = best[3]
    info.update(after=best[4], variant=best[1], failed_after=failed(best[4], size), seconds=round(time.time()-t0, 1))
    return info


LINK_ON = os.environ.get('A2_LINK_OFF') != '1'


def link(out, size):
    """strasse_a2.road_link after the terraces; undone if it costs a B3 row (the terraces were made first)."""
    import strasse_a2
    v0, _, _ = values(out)
    f0 = failed(v0, size)
    gh0, area0 = out['h'].copy(), np.array(out['area'], copy=True)
    pt = out.get('og_site_patch')
    pa0 = np.array(pt['area'], copy=True) if pt is not None and 'area' in pt else None
    li = strasse_a2.road_link(out)
    li = {k: v for k, v in li.items() if k.startswith('link') or k in ('lobe_skip',)}
    if li.get('links'):
        v1, _, _ = values(out)
        f1 = failed(v1, size)
        if len(f1) > len(f0):
            out['h'][...] = gh0
            out['area'][...] = area0
            if pa0 is not None:
                pt['area'][...] = pa0
            li['undone_b3'] = f1
        li['b3_after'] = v1
    return li


STEEP_ON = os.environ.get('A2_STEEP_OFF') != '1'
STEEP_G = .35                      # grade above which a copied OG-window tile is no building land (build rule .25)
STEEP_KEEP = 3.                    # tiles around a slot position keep the OG AreaIDs exactly


def steep_patch(out):
    """plain_steep_share (gate <= .0018, A1 XL-0008 .0019 / L-0009 .0021): every steep plain tile of the A1 builds
    lies in a copied OG slot window - the window keeps its OG AreaIDs (og_site_patch, re-applied by the build) on
    our steeper relief.  Such tiles (grade > STEEP_G, the generator's own build rule demotes > .25 elsewhere) become
    mountain ground in the patch and the plan area; the slot positions themselves stay exact."""
    from scipy.ndimage import maximum_filter
    pt = out.get('og_site_patch')
    if pt is None or 'area' not in pt or not len(pt.get('idx', [])):
        return dict(tiles=0)
    gh = out['h']
    n = (gh.shape[0]-1)//2
    grade = maximum_filter(np.hypot(*np.gradient(gh, .5)), size=3)[1::2, 1::2][:n, :n]
    hc = gh[1::2, 1::2][:n, :n]
    idx = np.asarray(pt['idx']).astype(int)
    ok = idx < n*n
    zz, xx = np.divmod(idx[ok], n)
    near = np.zeros(ok.sum(), bool)
    for q in out.get('og_slot_sites', []):
        near |= np.hypot(xx+.5-q['pos'][0], zz+.5-q['pos'][2]) < STEEP_KEEP
    pa = np.asarray(pt['area'])
    rd = out.get('river_dist')
    riv = maximum_filter(rd[1::2, 1::2][:n, :n] < 2.6, size=9) if rd is not None else np.zeros((n, n), bool)
    sel = (pa[ok] == 8193) & (hc[zz, xx] > 0) & (grade[zz, xx] > STEEP_G) & ~near & ~riv[zz, xx]   # gate: off rivers
    pos = np.flatnonzero(ok)[sel]
    pt['area'][pos] = 1
    a = out['area']
    a[zz[sel], xx[sel]] = np.where(a[zz[sel], xx[sel]] == 8193, 1, a[zz[sel], xx[sel]])
    return dict(tiles=int(sel.sum()))


def install():
    """konstrukt_a1.install_edge calls this: plateau_b3.shave (A1 wrapper) gets the A2 step at its end."""
    import plateau_b3 as pb
    if getattr(pb.shave, '_a2', False):
        return
    inner = pb.shave

    def shave(out):
        info = inner(out)
        size = os.environ.get('A1_SIZE') or out.get('gen3', {}).get('b3_size') or 'XL'
        try:
            info['a2_terrace'] = guarantee(out, size)
        except Exception as e:     # noqa: BLE001  (reported; the B3 pre-gate still decides)
            info['a2_terrace'] = dict(a2=VERSION, error=repr(e))
        print('a2 terrace', info['a2_terrace'], flush=True)
        if LINK_ON:
            try:
                info['a2_road'] = link(out, size)
            except Exception as e:     # noqa: BLE001
                info['a2_road'] = dict(error=repr(e))
            print('a2 road', info['a2_road'], flush=True)
        if STEEP_ON:
            try:
                info['a2_steep'] = steep_patch(out)
            except Exception as e:     # noqa: BLE001
                info['a2_steep'] = dict(error=repr(e))
            print('a2 steep', info['a2_steep'], flush=True)
        return info
    shave._a2 = True
    shave._a1_inner = getattr(inner, '_a1_inner', None) or inner
    pb.shave = shave


def _test(paths, size=None):
    import pickle
    from pathlib import Path
    for p in paths:
        out = pickle.loads(Path(p).read_bytes())
        out['h'] = np.asarray(out['h'], float)
        out['area'] = np.array(out['area'])
        sz = size or ('XL' if '/XL/' in p.replace('\\', '/') else 'L')
        info = guarantee(out, sz)
        print(p, sz, 'before', info['before'], 'after', info.get('after'), info.get('variant'),
              info.get('failed_after'), info.get('seconds'), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'test':
        _test(sys.argv[2:])
