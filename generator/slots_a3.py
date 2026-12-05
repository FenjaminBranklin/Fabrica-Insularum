"""A3 (report reports/generator/a3-slots-haefen.md): slot and harbour sites reserved in the plan BEFORE the relief.

Two blocks of the A2 series (seeds 1-20, XL / L, first full build) are addressed here, nothing else:

1. River slot sites (slots_r3b.SLOT_MIN: XL 13, L 12 = OG maximum of the class, decision #290).
   * plan: `river_capacity` counts the reservable OG-section stretches along the two kept makro rivers
     (generator_v3.choose_rivers, same end cuts as slots_v112.river_sites, one stretch per STRETCH tiles).
     konstrukt_a1 ranks a plan candidate below every candidate that keeps the A3 minimum (plan stage, cached).
   * relief: `reserve_rivers` runs right after the river carve and BEFORE slots_v112 looks for OG sections.  It
     reserves stretches (spacing = RIVER_CORE + RIVER_FADE + 1, positions as slots_v112.river_sites allows them)
     until the class target plus a margin is reached; stretches whose bank ring does not fit an OG section
     (generator_v3.river_point_ok: banks 9-15 tiles out 0..2.5 m over the water, max 7 m) get an OG river bank
     around the reserved site: the bank ring is pulled into the band water + BANK_LO .. BANK_HI and faded out
     into the surrounding relief.  Already fitting stretches stay untouched.
2. Harbour bays / Kontor sites (gate rows kontor_bays, b4_harbours_unbuildable).
   * `reserve_bays` runs on the scaled plan right after generator_v3.fill_dropped, BEFORE B3 / the quilt
     target: every bay anchor (the beach the relief, harbour curve and Kontor check are built around) keeps
     MOUTH_KEEP tiles to every kept river mouth (OG L/XL min 41, vulkan_b4.MOUTH_DIST 30) - a bay anchor at a
     mouth slides along the same bay coast; and the bay hinterland is reserved plain (zone off, plan height
     down to the neighbouring plain), connected to the main plain - fill_dropped's rim closing / pocket rule
     had turned some bays into mountain zone (L-0003, XL-0013: kontor_positions 0, AreaIDs 1 behind the beach).

A3['on'] (env A3_OFF=1 switches everything off) - default ON.
A4 (reports/generator/a4-ablation.md): A3['rivers'] default OFF (ablation seeds 1-9 XL+L: RIVERS_OFF 11/18 vs
all-on 10/18, no seed lost); A3_RIVERS_OFF=0 switches the plan river stretches on again.  Bays / coast stay ON.
"""
import math
import os

import numpy as np
import ogdata                                   # path setup (python-packages: scipy) - first
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, label
from scipy.spatial import cKDTree

VERSION = 'a3.4'
A3 = dict(on=os.environ.get('A3_OFF', '') != '1', bays=os.environ.get('A3_BAYS_OFF', '') != '1',
          rivers=os.environ.get('A3_RIVERS_OFF', '1') != '1', coast=os.environ.get('A3_COAST_OFF', '') != '1')

# ------------------------------------------------------------------ rivers
SLOT_RIVER = {'XL': 13, 'L': 12, 'M': 7, 'S': 5}     # = slots_r3b.SLOT_MIN river
STRETCH = 20.             # tiles between reserved stretches (slots_v112 RIVER_CORE + RIVER_FADE = 19, +1)
MARGIN = 3                # reserved stretches above the class target (a stretch may lose its section to the turn fit)
BANK_LO, BANK_HI = .5, 2.0
ALONG_CORE, ALONG_FADE = 10., 6.      # tiles along the river (OG section +-8 tiles)
LAT_CORE, LAT_FADE = 15.5, 8.         # tiles across (bank ring 9-15 tiles)
BAD_MAX = 6.              # m: a stretch further off the OG bank band is not reshaped (would cut a gorge wall)
PLAN_CAP = {'XL': 190., 'L': 150.}    # plan: usable kept-river tiles (virtual makro scale) - A3 minimum


def _size():
    return os.environ.get('A1_SIZE') or 'XL'


def river_capacity(plan):
    """Plan stage: usable tiles of the two kept makro rivers and the number of reservable stretches."""
    import generator_v3 as g3
    keep, par, usable = g3.choose_rivers(plan)
    return dict(usable=round(float(usable), 1), stretches=int(usable//STRETCH), kept=list(keep))


def plan_violation(plan, size):
    """konstrukt_a1: > 0 when the plan's kept rivers cannot carry the OG river sites of the class."""
    if not A3['on'] or size not in PLAN_CAP:
        return 0., None
    cap = river_capacity(plan)
    lim = PLAN_CAP[size]
    if cap['usable'] >= lim:
        return 0., cap
    return round(1.+(lim-cap['usable'])/lim, 4), cap


def _s(P):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]


def dry_or_river(out, hc):
    """Dry land plus the river beds: a river channel below sea level (low rivers, water < ~1.5 m) is no coast.
    slots_v112.river_sites measured its 16-tile coast distance on hc > 0, so every low river stretch (XL-0012:
    median 0 tiles on the main river) was excluded from the OG river sites."""
    dry = hc > 0
    if not A3['on'] or not A3['coast'] or not out.get('river_paths'):
        return dry
    n = hc.shape[0]
    P = np.concatenate([np.asarray(q, float) for q in out['river_paths']])
    w = P[:, 3] if P.shape[1] > 3 else np.full(len(P), 5.)
    zz, xx = np.mgrid[:n, :n]+.5
    cand = edt(~dry) <= 12                          # only cells below 0 near land can be a bed
    q = np.column_stack([xx[cand], zz[cand]])
    r, j = cKDTree(P[:, :2]).query(q, distance_upper_bound=12.)
    ok = np.isfinite(r)
    bed = np.zeros_like(dry)
    sel = np.flatnonzero(cand.ravel())[ok]
    bed.ravel()[sel] = r[ok] <= w[np.minimum(j[ok], len(P)-1)]/2+2.
    return dry | bed


def _pos_ok(out, paths, pi, s):
    """Positions slots_v112.river_sites may use (spring / mouth / junction cut, coast, other river)."""
    hc = out['h'][1::2, 1::2]
    coast = edt(dry_or_river(out, hc))
    P = paths[pi]
    n = hc.shape[0]
    ci = np.clip(P[:, :2].astype(int), 0, n-1)
    ok = (s >= 10) & (s[-1]-s >= (26 if pi == 0 else 14)) & (coast[ci[:, 1], ci[:, 0]] >= 16)
    others = [q for qi, q in enumerate(paths) if qi != pi]
    if others:
        d, _ = cKDTree(np.concatenate([q[:, :2] for q in others])).query(P[:, :2])
        ok &= d >= 13
    ok[:8] = False
    ok[-8:] = False
    return ok


def _greedy(cands, s, chosen_xy, P, gap):
    """Left-to-right picks along one path with `gap` tiles between picks and to every earlier pick."""
    picks = []
    last = -1e9
    for j in np.flatnonzero(cands):
        if s[j]-last < gap:
            continue
        if chosen_xy and min(math.hypot(P[j, 0]-x, P[j, 1]-z) for x, z in chosen_xy) < gap:
            continue
        picks.append(int(j))
        chosen_xy.append((float(P[j, 0]), float(P[j, 1])))
        last = s[j]
    return picks


def _repair(out, P, s, j, others):
    """OG river bank around the reserved stretch j of path P (half-tile height grid)."""
    h = out['h']
    x, z = P[j, :2]
    R = ALONG_CORE+ALONG_FADE+LAT_CORE+LAT_FADE
    n2 = h.shape[0]
    z0, z1 = max(int(2*(z-R)), 0), min(int(2*(z+R))+1, n2)
    x0, x1 = max(int(2*(x-R)), 0), min(int(2*(x+R))+1, n2)
    zz, xx = np.mgrid[z0:z1, x0:x1]*.5
    q = np.column_stack([xx.ravel(), zz.ravel()])
    sel = np.abs(s-s[j]) <= ALONG_CORE+ALONG_FADE+LAT_CORE+LAT_FADE
    idx = np.flatnonzero(sel)
    r, k = cKDTree(P[idx, :2]).query(q)
    k = idx[k]
    ds = np.abs(s[k]-s[j])
    w = (1-np.clip((ds-ALONG_CORE)/ALONG_FADE, 0, 1))*(1-np.clip((r-LAT_CORE)/LAT_FADE, 0, 1))
    w = w*w*(3-2*w)
    if others is not None:
        ro, _ = others.query(q)
        w *= np.clip((ro-6.)/4., 0, 1)          # never touch another river's channel / banks
    wl = P[k, 2]
    lo = np.where(r >= 7., wl+BANK_LO, -np.inf)
    hi = np.where(r >= 3.5, wl+BANK_HI, np.inf)
    hv = h[z0:z1, x0:x1].ravel()
    nv = np.clip(hv, lo, hi)
    w = np.where(hv > 0, w, 0.)                # sea stays sea
    new = hv+w*(nv-hv)
    h[z0:z1, x0:x1] = new.reshape(zz.shape)
    return float(np.abs(new-hv).max())


def reserve_rivers(out, size=None):
    """After generator_v3.carve_lines, before river_point_ok / slots_v112: reserve OG river-site stretches up to
    the class target + MARGIN; stretches without a fitting bank ring get an OG bank around them."""
    import grund_g1
    from minen_f3 import klass
    size = size or _size()
    volcanic_medium = klass(size) == 'VM' and grund_g1.dlc_ground(size)
    reserve = A3['rivers'] or (volcanic_medium and 'A3_RIVERS_OFF' not in os.environ)
    if not A3['on'] or not reserve or not out.get('river_paths'):
        return dict(a3=VERSION, on=False)
    import generator_v3 as g3
    if volcanic_medium:
        # VM packs eight native sites onto one stem. Form stable low banks in
        # the construction stage before a section is chosen or transplanted.
        from slots_r3b import slot_targets
        want = slot_targets('VM')['river']+MARGIN
    else:
        want = SLOT_RIVER.get(size, 13)+MARGIN
    paths = [np.asarray(P, float) for P in out['river_paths']]
    ok = g3.river_point_ok(out)
    S = [_s(P) for P in paths]
    pos = [_pos_ok(out, paths, pi, S[pi]) for pi in range(len(paths))]
    chosen_xy = []
    fit = [_greedy(pos[pi] & ok[pi], S[pi], chosen_xy, paths[pi], STRETCH) for pi in range(len(paths))]
    n_fit = sum(len(f) for f in fit)
    rep, dz = [], 0.
    if n_fit < want:
        # badness of a non-fitting point: how far its bank ring is outside the OG band (fix the mildest first)
        cand = []
        for pi, P in enumerate(paths):
            m, x = g3.bank_excess(out['h'], P)
            bad = np.maximum(np.maximum(-m, m-2.5), 0)+np.maximum(x-7., 0)/3.
            bad = np.convolve(bad, np.ones(17), mode='same')/17.+.5*__import__('scipy.ndimage', fromlist=['x']).maximum_filter1d(bad, 17)
            for j in np.flatnonzero(pos[pi] & ~ok[pi]):
                cand.append((float(bad[j]), pi, int(j)))
        cand.sort()
        for bad, pi, j in cand:
            if n_fit+len(rep) >= want or bad > BAD_MAX:
                break
            P = paths[pi]
            if min((math.hypot(P[j, 0]-x, P[j, 1]-z) for x, z in chosen_xy), default=1e9) < STRETCH:
                continue
            others = [q for qi, q in enumerate(paths) if qi != pi]
            tree = cKDTree(np.concatenate([q[:, :2] for q in others])) if others else None
            dz = max(dz, _repair(out, P, S[pi], j, tree))
            chosen_xy.append((float(P[j, 0]), float(P[j, 1])))
            rep.append((pi, j, round(bad, 2)))
    out['a3_river_reserved'] = chosen_xy
    ok2 = g3.river_point_ok(out)
    return dict(a3=VERSION, want=want, fitting=n_fit, repaired=len(rep), reserved=n_fit+len(rep),
                dz_max=round(dz, 2), fit_points_before=[int(o.sum()) for o in ok],
                fit_points_after=[int(o.sum()) for o in ok2], repaired_at=rep[:20])


# ------------------------------------------------------------------ harbour bays
MOUTH_KEEP = 44.          # tiles bay anchor -> kept river mouth (OG L/XL min 41; b4 counts Kontor pads >= 30)
SHIFT_MAX = 60.           # the anchor slides at most this far along the coast (same bay)
SHIFT_FAR = 130.          # second search radius (another stretch of coast with plain behind it)
ANCHOR_GAP = 60.          # anchors keep this distance to each other
PAD_R = 22.               # reserved plain around the anchor (tiles)
PAD_MIN = 500             # main-plain tiles within PAD_R that make the reservation unnecessary
CORRIDOR = 9.             # half width of the plain corridor to the main plain
CORRIDOR_MAX = 90.        # farther main plain: no corridor (reported)
# SM: the second search radius is an XL / L scale ("another stretch of coast" 60-130 tiles away is another bay of a
# 500-700 tile island).  An M / S island is 190-300 tiles across: S-0001 got its harbour anchor moved 88 tiles, half
# way round the island, onto a shore without building land behind it (kontor_bays 1 of 2, b4_harbours_unbuildable 1,
# two beaches -> dune over the OG S limit).  The OG M / S islands keep harbour curves as near as 21.0 (medium_04),
# 26.9 (medium_05) and 7.2 tiles (small_07) to a river mouth, their Kontor pads lie on the far side of the curve
# (vulkan_b4.harbours) -> M / S: the anchor slides inside its own bay (SHIFT_MAX) or stays where the plan put it.
NEAR_ONLY = ('M', 'SF')


def _mouths(plan, keep, dc):
    ms = []
    for i in keep:
        P = np.asarray(plan['lines'][i])
        for e in (P[0], P[-1]):
            x, z = int(np.clip(e[0], 0, dc.shape[1]-1)), int(np.clip(e[1], 0, dc.shape[0]-1))
            if dc[z, x] < 6:
                ms.append(np.array(e[:2], float))
    return ms


def reserve_bays(plan, keep, H, zone):
    """On the scaled plan, before B3 / quilt target: every bay anchor keeps MOUTH_KEEP tiles to the kept river
    mouths and has main plain behind it.  An anchor that misses one of the two slides along the coast to the
    nearest coast point that keeps both (open water in front, ANCHOR_GAP to the other anchors) - first within
    SHIFT_MAX (same bay), then up to SHIFT_FAR.  Only if no such coast point exists, the plain is carved (zone off
    around the anchor + corridor to the main plain, plan height down to the neighbouring plain)."""
    if not A3['on'] or not A3['bays']:
        return dict(a3=VERSION, on=False)
    import ogdata
    from scipy.signal import fftconvolve
    land = plan['land']
    n = land.shape[0]
    dc = edt(land)
    mouths = _mouths(plan, keep, dc)
    sm = gf(ogdata.sd(land), 2)
    vz, vx = np.gradient(sm)
    nrm = np.hypot(vz, vx)+1e-9
    coast = land & (dc <= 1.5)
    cz, cx = np.nonzero(coast)
    cpt = np.column_stack([cx+.5, cz+.5])
    ux, uz = -vx[cz, cx]/nrm[cz, cx], -vz[cz, cx]/nrm[cz, cx]
    zz, xx = np.mgrid[:n, :n]+.5

    def main_plain():
        plain = land & ~zone
        lab, nl = label(plain)
        if nl == 0:
            return np.zeros_like(land)
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        return lab == int(np.argmax(sizes))

    r = int(PAD_R)
    ky, kx = np.mgrid[-r:r+1, -r:r+1]
    disk = (np.hypot(kx, ky) <= PAD_R).astype(float)
    main = main_plain()
    behind = fftconvolve(main.astype(float), disk, mode='same')       # main-plain tiles within PAD_R
    open_sea = np.ones(len(cpt), bool)
    for dd in (12., 20.):                         # open water in front (harbour curve, quay, approach)
        sx = np.clip((cpt[:, 0]+ux*dd).astype(int), 0, n-1)
        sz = np.clip((cpt[:, 1]+uz*dd).astype(int), 0, n-1)
        open_sea &= ~land[sz, sx]
    pad_c = behind[cz, cx] >= PAD_MIN
    info = dict(a3=VERSION, mouths=len(mouths), moved=[], carved=[], kept=[])
    bays = plan['bays']
    for i, b in enumerate(bays):
        c = np.asarray(b['c'], float)
        nb = np.asarray(b['n'], float)
        dm = min((float(np.hypot(*(c-m))) for m in mouths), default=999.)
        ci, cj = int(np.clip(c[1], 0, n-1)), int(np.clip(c[0], 0, n-1))
        have = float(behind[ci, cj])
        if dm >= MOUTH_KEEP and have >= PAD_MIN:
            continue
        others = [np.asarray(o['c'], float) for k, o in enumerate(bays) if k != i]
        d0 = np.hypot(*(cpt-c).T)
        good = open_sea & pad_c
        for m in mouths:
            good &= np.hypot(*(cpt-m).T) >= MOUTH_KEEP
        for o in others:
            good &= np.hypot(*(cpt-o).T) >= ANCHOR_GAP
        k = None
        for lim, dot in ((SHIFT_MAX, .2), (SHIFT_FAR, -1.))[:1 if plan.get('size', 'XL') in NEAR_ONLY else 2]:
            g = good & (d0 <= lim) & (ux*nb[0]+uz*nb[1] >= dot)
            if g.any():
                k = int(np.argmin(np.where(g, d0, np.inf)))
                break
        if k is not None:
            info.setdefault('relief_keep', []).append((c.copy(), nb.copy()))   # the old bay keeps its beach relief
            newn = np.array([ux[k], uz[k]])
            b['c'], b['n'] = cpt[k].copy(), newn/(np.linalg.norm(newn)+1e-9)
            info['moved'].append(dict(bay=i, mouth_before=round(dm, 1), plain_before=int(have),
                                      shift=round(float(d0[k]), 1)))
            continue
        if have >= PAD_MIN:
            info['kept'].append(dict(bay=i, mouth=round(dm, 1), why='no coast point keeps mouth + plain'))
            continue
        # fallback: carve the plain behind the anchor (zone off) and a corridor to the main plain
        mz, mx = np.nonzero(main)
        if not len(mz):
            continue
        dmain = np.hypot(mx+.5-c[0], mz+.5-c[1])
        j = int(np.argmin(dmain))
        seg = np.array([mx[j]+.5, mz[j]+.5])-c
        L = float(np.linalg.norm(seg))
        carve = land & (np.hypot(xx-c[0], zz-c[1]) <= PAD_R)
        if L <= CORRIDOR_MAX:
            t = np.clip(((xx-c[0])*seg[0]+(zz-c[1])*seg[1])/max(L*L, 1e-6), 0, 1)
            carve |= land & (np.hypot(xx-(c[0]+t*seg[0]), zz-(c[1]+t*seg[1])) <= CORRIDOR)
        near = main & (np.hypot(xx-c[0], zz-c[1]) <= 70.)
        href = float(np.median(H[near])) if near.any() else float(np.median(H[main]))
        newz = carve & zone
        H[carve] = np.minimum(H[carve], href)
        zone[carve] = False
        info['carved'].append(dict(bay=i, mouth=round(dm, 1), plain_before=int(have),
                                   corridor=round(L, 1) if L <= CORRIDOR_MAX else None,
                                   zone_cleared=int(newz.sum()), href=round(href, 2)))
    if 'harbours' in plan and len(plan['harbours']) == len(bays):
        plan['harbours'] = [(float(b['c'][0]), float(b['c'][1]), h[2]) for b, h in zip(bays, plan['harbours'])]
    return info


PLANS = __import__('pathlib').Path(__file__).resolve().parent/'work/a3/plans'


def cached_short(plan, size):
    """A cached (A1) plan whose kept rivers are below the A3 minimum (L plans are zoomed: limit x zoom)."""
    if not A3['on'] or size not in PLAN_CAP:
        return False
    cap = river_capacity(plan)
    return cap['usable'] < PLAN_CAP[size]*float(plan.get('zoom', 1.) or 1.)
