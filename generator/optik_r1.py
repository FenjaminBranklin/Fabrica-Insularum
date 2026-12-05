"""R1 optics: measurable metrics for cut-out seams, river beds and river mouths (Generator, Latium).

Works on the EXPORTED island (annoscene.Scene: render height map, material maps, RiverGrid, river Bezier
curves) so OG islands and generated seeds are measured with exactly the same code:

  seams(scene)    straight axis-aligned steps (>= SEAM_MIN tiles) in the material colour, the height map and
                  the water depth - the "rectangular strips" of hard-edged OG cut-outs (quilt/slot windows).
                  Reported per zone: shallow sea (coast band), land, river band.
  river(scene)    bed profile and banks of the river tiles: bed roughness (sand humps / steps along the bed),
                  bank material (sand/rock/grass share on the 1-3 tile bank ring), width variation, number of
                  isolated bumps in the bed and the mouth transition (width growth, depth ramp into the sea).

    python optik_r1.py og                          OG reference (12 roman islands) -> work/r1/og-optik.json
    python optik_r1.py seed <a7m> [name]           one exported island -> JSON on stdout
    python optik_r1.py map <a7m> <png>             seam map (red = straight seam) for visual checks
"""
import json
import sys
from pathlib import Path

import ogdata                  # noqa: F401  first: puts work/python-packages (scipy) and native_io on sys.path
import numpy as np
from scipy.ndimage import (binary_dilation, distance_transform_edt as edt, gaussian_filter as gf, label,
                           map_coordinates, uniform_filter1d)

BASE = Path(__file__).resolve().parent
OG_REF = BASE/'work/r1/og-optik.json'
SEAM_MIN = 10         # tiles: a straight run shorter than this is texture, longer is a cut edge
ANGLES = (0, 15, 30, 45, 60, 75)   # tested orientations (each also at +90 degrees)
COLORS = {7: (196, 178, 140), 11: (214, 196, 152), 6: (170, 160, 140), 3: (160, 150, 130), 24: (140, 112, 78),
          0: (110, 95, 70), 14: (186, 178, 162), 2: (204, 196, 182), 1: (96, 138, 58), 5: (120, 92, 140),
          13: (62, 100, 44), 15: (160, 152, 140), 4: (120, 120, 120), 10: (150, 150, 150), 22: (150, 150, 82),
          23: (162, 152, 92), 19: (182, 166, 130), 17: (150, 140, 120), 8: (140, 135, 125), 21: (140, 140, 130),
          25: (130, 130, 120), 9: (132, 126, 116), 20: (60, 90, 70)}
SAND = (7, 11, 6, 3, 19)
ROCK = (2, 14, 15, 17, 9)


# ------------------------------------------------------------------ material fields (4 px per tile)
def mat_layers(alpha, ids, n):
    """Albedo (lerp-over of the 6 layers, same as island_v16.material_rgb) plus sand/rock coverage, 4 px/tile."""
    a = np.asarray(alpha)
    a = a[::a.shape[0]//(4*n), ::a.shape[0]//(4*n)] if a.shape[0] > 4*n else a
    i = np.asarray(ids)
    if i.shape[0] < a.shape[0]:
        f = a.shape[0]//i.shape[0]
        i = i.repeat(f, 0).repeat(f, 1)
    else:
        i = i[::i.shape[0]//a.shape[0], ::i.shape[0]//a.shape[0]]
    lut = np.zeros((32, 3), np.float32)
    for k, v in COLORS.items():
        lut[k] = v
    rgb = np.zeros(a.shape+(3,), np.float32)
    sand = np.zeros(a.shape, np.float32); rock = np.zeros(a.shape, np.float32)
    for layer in range(6):
        al = (((a >> (5*layer)) & 31)/31).astype(np.float32)
        m = (i >> (5*layer)) & 31
        rgb = rgb*(1-al[..., None])+lut[m]*al[..., None]
        sand = sand*(1-al)+np.isin(m, SAND)*al
        rock = rock*(1-al)+np.isin(m, ROCK)*al
    return rgb, sand, rock


def _scene(spec):
    import annoscene
    if spec.startswith('og:'):
        return annoscene.og(spec[3:], 0)
    return annoscene.exported(Path(spec), 0)


# ------------------------------------------------------------------ straight seam detector
def _axis_runs(G, thr, L, crisp=.7):
    """Seams that run along axis 0 of G (edge across axis 1): a step of more than thr whose change happens within
    2 pixels (>= crisp of the change over 6 pixels: a cut, not a painted or eroded slope), staying within +-1 pixel
    of one column for >= L pixels."""
    d2 = np.zeros(G.shape[:2], np.float32); d6 = np.zeros(G.shape[:2], np.float32)
    a = G[:, 2:]-G[:, :-2]; b = G[:, 6:]-G[:, :-6]
    if a.ndim == 3:
        a = np.sqrt((a**2).sum(-1)); b = np.sqrt((b**2).sum(-1))
    d2[:, 1:-1] = np.abs(a); d6[:, 3:-3] = np.abs(b)
    left = np.pad(d2[:, :-1], ((0, 0), (1, 0))); right = np.pad(d2[:, 1:], ((0, 0), (0, 1)))
    ridge = (d2 > thr) & (d2 >= left) & (d2 >= right) & (d2 >= crisp*d6)
    tol = ridge | np.pad(ridge[:, 1:], ((0, 0), (0, 1))) | np.pad(ridge[:, :-1], ((0, 0), (1, 0)))
    tol = tol | (np.pad(tol[:-2], ((1, 1), (0, 0))) & np.pad(tol[2:], ((1, 1), (0, 0))))
    run = uniform_filter1d(tol.astype(np.float32), L, axis=0, mode='constant')*L > L-.5
    span = uniform_filter1d(run.astype(np.float32), L, axis=0, mode='constant') > 0
    return ridge & span


def straight_runs(F, thr, px, min_tiles=SEAM_MIN, angles=(0,)):
    """Map of straight cut seams of F (scalar or colour field, px pixels per tile) at the given orientations
    (degrees; 0 = along the map axes, both axes are always tested).  Natural OG relief and material edges are
    soft or curved; the border of a hard-copied cut-out is a crisp step on a straight line."""
    from scipy.ndimage import rotate
    out = np.zeros(F.shape[:2], bool)
    L = int(round(min_tiles*px))
    for ang in angles:
        G = F if ang == 0 else rotate(F, ang, axes=(1, 0), order=1, reshape=True, mode='nearest')
        m = _axis_runs(G, thr, L) | _axis_runs(np.swapaxes(G, 0, 1), thr, L).T
        if ang:
            m = rotate(m.astype(np.float32), -ang, axes=(1, 0), order=1, reshape=True) > .3
            oz = (m.shape[0]-F.shape[0])//2; ox = (m.shape[1]-F.shape[1])//2
            m = m[oz:oz+F.shape[0], ox:ox+F.shape[1]]
        out |= m
    return out


def zones(sc):
    """Zone masks at half-tile resolution (2N x 2N, like the height samples): the shallow coast water
    (0.3-7.9 m deep, <= 16 tiles from the waterline) where cut-out edges show through the water, the dry coast
    band (16 tiles inland), inland and the river band."""
    n = sc.n
    h2 = sc.h[:2*n, :2*n]
    land = h2 > 0
    sd = (edt(land)-edt(~land))*.5                  # tiles
    riv = sc.river_grid.astype(bool).repeat(2, 0).repeat(2, 1)
    river_band = binary_dilation(riv, iterations=8) if riv.any() else np.zeros_like(land)
    near = (np.abs(sd) <= 16) & ~river_band
    shallow = near & (h2 < -.3) & (h2 > -7.9)
    return dict(shallow=shallow, coast_land=near & (h2 > .3), inland=land & (sd > 16) & ~river_band,
                river=river_band), sd


def seams(sc, want_map=False):
    """Straight cut seams (tiles of seam line) per zone; headline = seams in the shallow coast water per 100
    tiles of shoreline (OG XL/L: see work/r1/og-optik.json)."""
    n = sc.n
    rgb, sand, rock = mat_layers(sc.alpha, sc.ids, n)
    # material at 2 px per tile (mean of 2x2), height at its native 2 samples per tile
    rgb2 = rgb.reshape(2*n, 2, 2*n, 2, 3).mean((1, 3)); sand2 = sand.reshape(2*n, 2, 2*n, 2).mean((1, 3))
    rock2 = rock.reshape(2*n, 2, 2*n, 2).mean((1, 3))
    dep = np.clip(sc.h[:2*n, :2*n], -8, 2)          # what shows: the water depth band and the low coast
    m_mat = (straight_runs(rgb2, 36., 2, angles=ANGLES) | straight_runs(sand2, .45, 2, angles=ANGLES) |
             straight_runs(rock2, .45, 2, angles=ANGLES))
    m_h = straight_runs(dep, .8, 2, angles=ANGLES)
    Z, sd = zones(sc)
    shore_len = max(float((np.abs(sd) <= .5).sum())/4, 1.)          # ~ tiles of shoreline (2 px per tile, both sides)
    res = {'shore_tiles': round(shore_len)}
    for zname, zm in Z.items():
        res[zname] = dict(mat_tiles=round(float(m_mat[zm].sum()/2), 1), height_tiles=round(float(m_h[zm].sum()/2), 1))
    sh = res['shallow']
    res['shallow_seams_per_100'] = round(100*(sh['mat_tiles']+sh['height_tiles'])/shore_len, 2)
    res['coast_land_seams_per_100'] = round(100*res['coast_land']['mat_tiles']/shore_len, 2)
    if want_map:
        return res, m_mat, m_h, rgb2.mean(-1)
    return res


# ------------------------------------------------------------------ river bed / banks / mouth
OFFS = np.array([-2., -1.6, -1.3, -1., -.75, -.5, -.25, 0., .25, .5, .75, 1., 1.3, 1.6, 2.])   # x half width


def sample_curve(r, step=.5):
    """Points (x, y, z), unit direction (x, z) and full width every `step` tiles along one river Bezier curve
    (tangents i/o relative to the node, as written by the game; missing tangents = straight segments)."""
    p, w = r['p'], r['w']
    has_t = len(r['i']) == len(p) and len(r['o']) == len(p)
    pts, wid = [], []
    for k in range(len(p)-1):
        P0, P1 = p[k], p[k+1]
        C0 = P0+(r['o'][k] if has_t else 0); C1 = P1+(r['i'][k+1] if has_t else 0)
        L = np.linalg.norm((P1-P0)[[0, 2]])
        m = max(2, int(np.ceil(L/step)))
        t = np.arange(m)[:, None]/m
        B = (1-t)**3*P0+3*(1-t)**2*t*C0+3*(1-t)*t**2*C1+t**3*P1
        pts.append(B); wid.append(w[k]+(w[k+1]-w[k])*t[:, 0])
    pts.append(p[-1:]); wid.append(w[-1:])
    P = np.concatenate(pts); W = np.concatenate(wid)
    d = np.gradient(P[:, [0, 2]], axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1))]
    return P, d, W, seg


def river(sc):
    """River metrics on the exported curves (water level = curve y, full width = w) and the render height map.
    Inland = curve samples more than 12 tiles from water deeper than 1 m.
      dams_per_100      sand dams: the whole channel core (offsets -.35/0/+.35 half widths) above water+.05 m for
                        >= 1 tile, lower than 1 m (higher ones are OG waterfalls with props) - per 100 tiles
      core_hump_share   share of core samples (offsets -.35/0/.35) above water+.05 m (lumps in the ribbon)
      profile_*         median terrain - water at 0 / .5 / .8 / 1.2 half widths (OG cross profile)
      width_*           width p50, CV and p95 of the width change per tile
      bank_sand/rock    material on the banks (1.0-1.6 half widths)
      junction_ratio    tributary end width / main width at the junction (max over junctions)
      mouth_flare       end width / median width upstream (mouth rivers; OG 1.8-2.2), mouth_w_end, mouth_bed"""
    from scipy.spatial import cKDTree
    n = sc.n
    th = sc.h[:-1:2, :-1:2]
    sea_d = edt(th > -1.)
    _, sand, rock = mat_layers(sc.alpha, sc.ids, n)
    tsand = sand.reshape(n, 4, n, 4).mean((1, 3)); trock = rock.reshape(n, 4, n, 4).mean((1, 3))
    C = [sample_curve(r) for r in sc.rivers if len(r['p']) >= 2]
    if not C:
        return {}
    L = 0.; dams = []; hump = []; prof = {0: [], .5: [], .8: [], 1.2: []}; wj = []; wid = []
    bs, br = [], []
    mouths, junctions = [], []
    for ci, (P, d, W, seg) in enumerate(C):
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        at = lambda f: map_coordinates(sc.h, [2*(P[:, 2]+nrm[:, 1]*f*W/2), 2*(P[:, 0]+nrm[:, 0]*f*W/2)], order=1) - P[:, 1]
        ds = map_coordinates(sea_d, [P[:, 2]-.5, P[:, 0]-.5], order=1, mode='nearest')
        inl = ds > 12
        core = np.array([at(-.35), at(0), at(.35)])
        if inl.any():
            L += float(np.ptp(seg[inl]))
            hump.append((core[:, inl] > .05).ravel())
            dry = (core.min(0) > .05) & inl
            lab, nl = label(dry)
            for k in range(1, nl+1):
                m = lab == k
                if np.ptp(seg[m])+.25 >= 1. and core[:, m].min(0).max() < 1.:
                    dams.append([round(float(P[m][0, 0]), 1), round(float(P[m][0, 2]), 1)])
            for f in prof:
                v = np.r_[at(f)[inl], at(-f)[inl]] if f else at(0)[inl]
                prof[f].append(v)
            dl = np.maximum(np.diff(seg), .05)
            wj.append((np.abs(np.diff(W))/dl)[inl[1:]]); wid.append(W[inl])
            for f in (1.0, 1.3, 1.6):
                for sg in (1, -1):
                    X = P[:, 0]+nrm[:, 0]*sg*f*W/2; Z = P[:, 2]+nrm[:, 1]*sg*f*W/2
                    bs.append(map_coordinates(tsand, [Z-.5, X-.5], order=1, mode='nearest')[inl])
                    br.append(map_coordinates(trock, [Z-.5, X-.5], order=1, mode='nearest')[inl])
        # mouth
        h_end = map_coordinates(sc.h, [[2*P[0, 2], 2*P[-1, 2]], [2*P[0, 0], 2*P[-1, 0]]], order=1)
        for o in ((slice(None), ds[-1], h_end[1]) if ds[-1] <= ds[0] else (slice(None, None, -1), ds[0], h_end[0]),):
            sl, dend, hend = o
            if dend > 6 and hend > -.2:          # a mouth ends in the sea (or on its shallow shelf)
                continue
            Wm, dm = W[sl], ds[sl]
            up = dm > 30
            base = float(np.median(Wm[up])) if up.any() else float(np.median(Wm))
            last = dm <= dend+2
            # curve length beyond the coast: after the last sample with a bank (1.4 half widths) on land
            Pm = P[sl]; nm_ = nrm[sl]
            bank = np.max([map_coordinates(sc.h, [2*(Pm[:, 2]+sg*nm_[:, 1]*.7*Wm), 2*(Pm[:, 0]+sg*nm_[:, 0]*.7*Wm)], order=1)
                           for sg in (-1, 1)], 0)
            lnd = np.flatnonzero(bank > 0)
            out_t = float(abs(seg[sl][-1]-seg[sl][lnd[-1]])) if len(lnd) else 0.
            mouths.append(dict(out_tiles=round(out_t, 1), flare=round(float(Wm[-1])/max(base, .1), 2), w_end=round(float(Wm[-1]), 2),
                               bed=round(float(np.median(core[1][sl][last])), 2)))
        # junction: an end of this curve on another curve
        for end in (0, -1):
            best = None
            for cj, (Q, dq, Wq, sq) in enumerate(C):
                if cj == ci:
                    continue
                dd, k = cKDTree(Q[:, [0, 2]]).query(P[end, [0, 2]])
                if best is None or dd < best[0]:
                    best = (dd, k, Wq)
            if best is not None and best[0] < 3 and ds[end] > 6:
                junctions.append(float(W[end])/max(float(best[2][best[1]]), .1))
    cat = lambda a: np.concatenate(a) if a else np.zeros(1)
    hump = cat(hump); wj = cat(wj); wid = cat(wid); bs = cat(bs); br = cat(br)
    res = dict(river_len_tiles=round(L, 1), dams=len(dams), dams_per_100=round(100*len(dams)/max(L, 1), 3),
               dam_at=dams[:6], core_hump_share=round(float(hump.mean()), 4),
               **{f'profile_{f}': round(float(np.median(cat(v))), 3) for f, v in prof.items()},
               width_p50=round(float(np.median(wid)), 2), width_cv=round(float(np.std(wid)/max(np.mean(wid), .1)), 3),
               width_jump_p95=round(float(np.percentile(wj, 95)), 3),
               bank_sand=round(float(bs.mean()), 3), bank_rock=round(float(br.mean()), 3),
               junction_ratio=round(max(junctions), 2) if junctions else None, mouths=mouths)
    if mouths:
        res['mouth_flare'] = round(float(min(m['flare'] for m in mouths)), 2)
        res['mouth_out_tiles'] = round(float(max(m['out_tiles'] for m in mouths)), 1)
        res['mouth_w_end'] = round(float(min(m['w_end'] for m in mouths)), 2)
        res['mouth_bed'] = round(float(max(m['bed'] for m in mouths)), 2)
    return res


# ================================================================== R1 fixes for the generator (terrain stage)
# OG cross profile of the channel (terrain - water in m over |offset| / half width): the carve table
# (rivers_v16.PROF_R/PROF_H, units of w/5 -> here half widths) and what the 12 OG islands show (report r1).
CORE_S = np.array([0., .4, .8, 1.2])
CORE_H = np.array([-.25, -.10, .20, .43])
TOL_BEND = .3          # tiles: largest allowed gap between the exported Bezier and the carved centre line


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


# B1 (report b1-fluesse): river course / banks / springs.  B1['on'] = False reproduces r3b.2 bit-identically.
B1 = {'on': True}
B1_SMOOTH = 1.5                   # tiles: low-pass of the centre line (roughness into the OG range)
B1_MOUTH_SEA = 6.                 # tiles: a curve end this close to water deeper than 1 m is a mouth (flare)
B1_BANK_S = np.array([.85, 1.0, 1.3, 1.6, 2.0, 3.0])          # half widths
B1_BANK_H = np.array([.12, .30, .45, .55, .62, .62])          # m over the water (<= OG median profile)
B1_BANK_OUT = 3.2                 # half widths: the raise fades out here
B1_BANK_MAX = .9                  # m: never more than this (no dykes)
B1_Y_TOL = .1                     # m: drawn water level vs the carved / OG water level
B1_PIN = 3.                       # tiles around a river slot foot point where the OG centre line stays exact
S_CORE = 8.                       # = slots_v112.RIVER_CORE (tiles): OG river slot section kept as copied


def b1_water_to_cores(paths, h, cores, parents):
    """Inside the copied OG river sections the bed and banks are OG terrain; where our water level stood above
    both OG banks (0.7-1.1 m over the copied bed at the exposed spots of XL-0287) the ribbon floated over the OG
    channel without any bank.  The water is lowered there to 0.1 m under the lower bank (never below the bed +
    0.1 m), smoothed along the flow and kept monotone downstream.  Returns the number of lowered path points."""
    from scipy.ndimage import gaussian_filter1d
    if not cores:
        return 0
    C = np.array(cores)
    n = 0
    for i, p in enumerate(paths):
        if len(p) < 6:
            continue
        dd = np.gradient(p[:, :2], axis=0); dd /= np.linalg.norm(dd, axis=1, keepdims=True)+1e-9
        nx, nz = -dd[:, 1], dd[:, 0]
        hw = 1.1*(p[:, 3] if p.shape[1] > 3 else np.full(len(p), 5.))/2
        side = np.min([map_coordinates(h, [2*(p[:, 1]+sg*nz*hw), 2*(p[:, 0]+sg*nx*hw)], order=1, mode='nearest')
                       for sg in (-1, 1)], 0)
        bed = map_coordinates(h, [2*p[:, 1], 2*p[:, 0]], order=1, mode='nearest')
        near = np.min(np.hypot(p[:, 0, None]-C[:, 0], p[:, 1, None]-C[:, 1]), 1) < S_CORE+2.
        tgt = np.where(near & (side < p[:, 2]+.05), np.maximum(side-.1, bed+.1), np.inf)
        tgt = np.minimum(tgt, p[:, 2])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        step = max(float(s[-1])/(len(p)-1), .05)
        low = p[:, 2]-tgt
        low = np.maximum(low, gaussian_filter1d(low, 1.5/step, mode='nearest'))
        new = np.minimum.accumulate(p[:, 2]-low)
        if parents[i] is not None:
            # a tributary must not end under the main river's level at the junction: keep its end as it was
            new[-1] = max(new[-1], min(p[-1, 2], new[-2] if len(new) > 1 else new[-1]))
        n += int((new < p[:, 2]-.02).sum())
        p[:, 2] = new
    return n


def b1_fit_cores(fits, h, out):
    """Inside the copied OG river sections the terrain is the OG channel and stays untouched (complete OG slot
    sites).  Where our (smoothed, width-smoothed) ribbon is wider than that OG channel its edge lay on OG bed
    terrain below the water - 9-12 % of the run looked bankless.  The ribbon width at those nodes is narrowed
    (down to 0.55x) until both edges (1.1 half widths) lie on terrain above the water; returns nodes narrowed."""
    cores = [np.array(s_['pos'])[[0, 2]] for s_ in out.get('og_slot_sites', []) if s_['kind'] == 'river']
    if not cores:
        return 0
    C = np.array(cores)
    n = 0
    for f in fits:
        P, st, W, _ = f
        T = _tangents(P)
        d = T[:, [0, 2]]/(np.linalg.norm(T[:, [0, 2]], axis=1, keepdims=True)+1e-9)
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        near = np.min(np.hypot(P[:, 0, None]-C[:, 0], P[:, 2, None]-C[:, 1]), 1) < S_CORE+2.
        W = W.copy()
        for k in np.flatnonzero(near):
            for fac in (1., .9, .8, .7, .62, .55):
                hw = 1.1*fac*W[k]/2
                e = [map_coordinates(h, [[2*(P[k, 2]+sg*nrm[k, 1]*hw)], [2*(P[k, 0]+sg*nrm[k, 0]*hw)]], order=1)[0]
                     for sg in (1, -1)]
                if min(e) >= P[k, 1]+.05:
                    break
            if fac < 1.:
                W[k] *= fac; n += 1
        f[2] = np.maximum(W, 2.2)
        # a spring inside an OG section whose end is still bare after narrowing: the curve starts at the first
        # node with a bank on both sides (at most 2 nodes / 8 tiles dropped)
        drop = 0
        while drop < 2 and len(f[0]) - drop > 4 and near[drop] and f[1][drop+1]-f[1][0] < 8.:
            P0, W0 = f[0][drop], f[2][drop]
            hw = 1.1*W0/2
            e = [map_coordinates(h, [[2*(P0[2]+sg*nrm[drop, 1]*hw)], [2*(P0[0]+sg*nrm[drop, 0]*hw)]], order=1)[0]
                 for sg in (1, -1)]
            if min(e) >= P0[1]+.05:
                break
            drop += 1
        if drop:
            f[0], f[1], f[2] = f[0][drop:], f[1][drop:]-f[1][drop], f[2][drop:]
            n += 100*drop
    return n


B1_LOOP_CHORD, B1_LOOP_RATIO, B1_LOOP_REACH = 2., 2.5, 14.     # tiles / arc:chord / tiles (b1_deloop)


def b1_deloop(p):
    """Cut knots out of a centre line: a stretch whose arc (<= B1_LOOP_REACH tiles) is > B1_LOOP_RATIO times the
    chord between its ends (< B1_LOOP_CHORD tiles) is a self-loop / hairpin - the lateral wander offset folded on a
    tight bend (L-0953: a 4-tile knot drawn as a water loop, roughness 0.31).  Returns (path, cuts)."""
    n = len(p)
    if n < 4:
        return p, 0
    xz = p[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    keep, i, cuts = [], 0, 0
    while i < n:
        keep.append(i)
        js = np.arange(i+2, min(int(np.searchsorted(s, s[i]+B1_LOOP_REACH, 'right')), n))
        if len(js):
            ch = np.hypot(*(xz[js]-xz[i]).T)
            ok = (ch < B1_LOOP_CHORD) & (s[js]-s[i] > B1_LOOP_RATIO*np.maximum(ch, .5))
            if ok.any():
                i = int(js[np.flatnonzero(ok)[-1]])
                cuts += 1
                continue
        i += 1
    return (p[keep] if cuts else p), cuts


def b1_smooth_path(p, sigma=None, cores=(), stats=None):
    """Centre line (x, z, water, width) low-passed in x/z over arc length; both ends stay where they are.  Knots
    (b1_deloop) are cut before and after; a path that had one is low-passed a second time (no corner left)."""
    if len(p) < 6:
        return p
    p, c0 = b1_deloop(p)
    q, c1 = b1_deloop(_b1_lowpass(p, sigma, cores))
    if c0 or c1:
        q = _b1_lowpass(q, sigma, cores)
        if stats is not None:
            stats.append(c0+c1)
    return q


def _b1_lowpass(p, sigma=None, cores=()):
    from scipy.ndimage import gaussian_filter1d
    sigma = B1_SMOOTH if sigma is None else sigma
    if len(p) < 6:
        return p
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    step = max(float(s[-1])/(len(p)-1), .05)
    q = p.copy()
    for c in (0, 1):
        v = gaussian_filter1d(p[:, c], sigma/step, mode='nearest')
        # pin the ends: blend back to the original over 2 sigma at both ends
        e = np.minimum(s, s[-1]-s)
        w = smooth(e/(2*sigma))
        for cp in cores:          # the OG slot foot keeps its centre line (pinned 3 tiles, fade 3 tiles); the rest of
            # the 16-tile OG section is smoothed too - its joins to our line carried the kinks ('gekrakelt')
            w = w*smooth((np.hypot(p[:, 0]-cp[0], p[:, 1]-cp[1])-B1_PIN)/3.)
        q[:, c] = p[:, c]*(1-w)+v*w
    return q


def _bezier(P, T, step=.25):
    """What the game draws: cubic segments P_k, P_k+T_k, P_k+1-T_k+1, P_k+1 (T = the river 'o' handle)."""
    pts, seg_id, tt = [], [], []
    for k in range(len(P)-1):
        L = np.linalg.norm((P[k+1]-P[k])[[0, 2]])
        m = max(2, int(np.ceil(L/step)))
        t = np.arange(m)[:, None]/m
        B = (1-t)**3*P[k]+3*(1-t)**2*t*(P[k]+T[k])+3*(1-t)*t**2*(P[k+1]-T[k+1])+t**3*P[k+1]
        pts.append(B); seg_id.append(np.full(m, k)); tt.append(t[:, 0])
    pts.append(P[-1:]); seg_id.append([len(P)-2]); tt.append([1.])
    return np.concatenate(pts), np.concatenate(seg_id).astype(int), np.concatenate(tt)


def _tangents(P):
    prev = np.r_[0, np.arange(len(P)-1)]; post = np.r_[np.arange(1, len(P)), len(P)-1]
    return (P[post]-P[prev])/6


def fit_curve(path, rng):
    """Control points for one dense river path (x, z, water, width): the 1.12 spacing (~4.8 tiles, random 3-7)
    refined until the Catmull-Rom Bezier stays within TOL_BEND of the carved line - at the tight OG bends the
    sparse curve cut across the inner bank and the water ribbon ran over bank terrain ("kantige Klumpen an
    Biegungen")."""
    from scipy.spatial import cKDTree
    xz = path[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    st = [0.]
    while st[-1] < s[-1]-2:
        st.append(st[-1]+float(np.clip(rng.normal(4.8, 1.1), 3., 7.)))
    st[-1] = s[-1]
    st = np.array(st)
    for _ in range(8):
        P = np.column_stack([np.interp(st, s, xz[:, 0]), np.interp(st, s, path[:, 2]), np.interp(st, s, xz[:, 1])])
        B, sid, tb = _bezier(P, _tangents(P), .25)
        d, _ = cKDTree(B[:, [0, 2]]).query(xz)
        seg = np.clip(np.searchsorted(st, s, side='right')-1, 0, len(st)-2)
        bad = [k for k in np.unique(seg[d > TOL_BEND]) if st[k+1]-st[k] > 1.6]
        if B1['on']:
            # B1: the water level too - at the steps of the OG sections (waterfalls, tilted joins) the sparse nodes
            # drew the ribbon up to 4 m above the copied bed ('Wasserfluss buggt in der Luft', ribbon edges with
            # nothing under them).  Segments whose drawn water deviates > B1_Y_TOL from the path are split.
            sb = st[sid]+tb*(st[np.minimum(sid+1, len(st)-1)]-st[sid])
            ey = np.abs(B[:, 1]-np.interp(sb, s, path[:, 2]))
            bad = sorted(set(bad) | {int(k) for k in np.unique(sid[ey > B1_Y_TOL]) if st[k+1]-st[k] > 1.0})
        if not bad:
            break
        st = np.sort(np.r_[st, [(st[k]+st[k+1])/2 for k in bad]])
    W = np.interp(st, s, path[:, 3]) if path.shape[1] > 3 else np.full(len(st), 5.)
    return P, st, W, float(d.max())


def _smooth_w(st, W, sigma=2.5):
    """Width along the curve without node-to-node jumps (OG section joins): Gaussian over arc length."""
    if len(W) < 3:
        return W
    D = st[:, None]-st[None]
    K = np.exp(-.5*(D/sigma)**2)
    return (K@W)/K.sum(1)


def soften_seabed(out):
    """R1: the OG cliff-foot troughs and shelf edges copied along our (large-scale straight) coast run as long crisp
    steps through the water 2-8 tiles out (height seams in the shallow band, seeds 10/17).  Below -1.5 m the sea
    floor is low-passed (sigma ~1.2 tiles, full weight from -3 m); waterline, land and harbour water down to -1.5 m
    stay as they are, and nothing is raised above -1.2 m (no new shoals)."""
    h = out['h']
    w = smooth((-h-1.5)/1.5)
    hs = gf(h, 2.5, mode='nearest')
    new = h*(1-w)+hs*w
    new = np.where(w > 0, np.minimum(new, np.maximum(h, -1.2)), h)
    out['h'] = new
    return dict(softened_vertices=int((np.abs(new-h) > .05).sum()), max_change_m=round(float(np.abs(new-h).max()), 2))


def finish_rivers(out, seed):
    """R1: exported river curves + bed conform.  Writes out['river_curves'] (list of dict P, T, W, U - used by
    build_sinus_viridis_16.rebuild_rivers) and lowers terrain that stands in the water ribbon of those curves.
      - curve follows the carved / OG centre line within TOL_BEND (adaptive nodes)
      - width smoothed (no jumps at OG section joins), tributary narrower than the main river at the junction,
        main river at least 1.1x the tributary below the junction
      - mouth: OG flare (x ~1.9 to 8.5-10.5 tiles over the last 16 tiles), centre falling to -1.2 m under the water
        at the shoreline, banks of the mouth stretch kept above the water (no flooded flats around the mouth)
      - channel core (|offset| <= .45 half widths): terrain never above the OG cross profile -> no dams / sand humps;
        inside the copied OG slot cores only terrain ABOVE the water is cut (the OG site stays as copied)."""
    import slots_v112 as S
    from scipy.spatial import cKDTree
    from scipy.ndimage import distance_transform_edt as _edt
    rng = np.random.default_rng([seed, 31])
    paths = out['river_paths']
    parents = out.get('gen3', {}).get('kept_parents') or [None]+[0]*(len(paths)-1)
    h = out['h']
    info = dict(nodes=[], max_gap=[], mouth=[], junction=[])
    # mouth: Generator 3 ran the line on to -0.5 m BEFORE the coast stages reshaped the shore, so the exported
    # ribbon often ran several tiles out over the sea and ended in a straight cap (seed 13).  The curve now ends
    # one tile past the point where the final bed drops below -0.6 m, the water falling to sea level there.
    paths = [p.copy() for p in paths]
    info['mouth_trim_tiles'] = []
    g2_falls = {m['path'] for m in out.get('g2_mouths', [])}   # G2: OG waterfall mouth = native line, no ramp/flare
    springs = out.get('gen3', {}).get('f1_waterfall') or {}
    g2_springs = {m['path']: m for m in springs.get('done', [])} if springs.get('g2') else {}
    for i, p in enumerate(paths):
        if parents[i] is not None or len(p) < 20 or i in g2_falls:
            continue
        # OG: the curve ends where the river leaves the coast - beyond that both banks (1.4 half widths) are sea
        dd = np.gradient(p[:, :2], axis=0); dd /= np.linalg.norm(dd, axis=1, keepdims=True)+1e-9
        nx, nz = -dd[:, 1], dd[:, 0]
        half = .7*(p[:, 3] if p.shape[1] > 3 else np.full(len(p), 5.))
        bank = np.max([map_coordinates(h, [2*(p[:, 1]+sg*nz*half), 2*(p[:, 0]+sg*nx*half)], order=1, mode='nearest')
                       for sg in (-1, 1)], 0)
        land = np.flatnonzero(bank > 0)
        if len(land) and land[-1] < len(p)-2:
            cut = int(land[-1])+2
            info['mouth_trim_tiles'].append(round(float(np.hypot(*np.diff(p[cut-1:, :2], axis=0).T).sum()), 1))
            p = p[:cut]
            m = min(16, len(p)-1)
            p[-m:, 2] = np.minimum(p[-m:, 2], np.linspace(p[-m, 2], .02, m))
            paths[i] = p
    # B1 (report b1-fluesse): the carved line (makro line + spliced OG sections) wiggles at 1-3 tiles - the drawn
    # river looked 'gekrakelt' (curvature roughness 0.19-0.23 rad/tile, OG 0.085-0.147).  Low-pass over arc
    # length (sigma B1_SMOOTH tiles, ends fixed): roughness in the OG range, centre shift <= ~0.65 tiles.
    th0 = h[1::2, 1::2]
    sea_d0 = _edt(th0 > -1.)
    at_sea = []
    if B1['on']:
        core_xz = [np.array(s_['pos'])[[0, 2]] for s_ in out.get('og_slot_sites', []) if s_['kind'] == 'river']
        info['b1_loops_cut'] = []
        paths = [b1_smooth_path(p, cores=core_xz, stats=info['b1_loops_cut']) for p in paths]
        info['b1_water_lowered'] = b1_water_to_cores(paths, h, core_xz, parents)
    for i, p in enumerate(paths):
        x, z = p[-1, 0], p[-1, 1]
        h_end = float(map_coordinates(h, [[2*z], [2*x]], order=1, mode='nearest')[0])
        at_sea.append(float(map_coordinates(sea_d0, [[z-.5], [x-.5]], order=1, mode='nearest')[0]) <= B1_MOUTH_SEA
                      or h_end < -.2)          # = optik_r1.river: a mouth ends in the sea or on its shelf
    info['b1_mouth_at_sea'] = at_sea
    fits = [list(fit_curve(p, rng)) for p in paths]
    for i, f in enumerate(fits):
        P, st, W, gap = f
        native_width = W
        W = _smooth_w(st, np.clip(W, 3., 10.))
        if B1['on']:
            # B1: a spring starts narrow (OG inland ends: median 4.5 tiles) - taper the first 8 tiles
            W = W*(.7+.3*smooth(st/8.))
        if i in g2_springs:
            # The transplanted source has its own basin and lip widths. For example L01-q2
            # starts at 20 tiles wide, then narrows over the fall. Blend only at the splice.
            from module_m1 import SEC
            weight = 1-smooth((st-(SEC-8.))/8.)
            W = W*(1-weight)+native_width*weight
        if parents[i] is None and (at_sea[i] or not B1['on']) and i not in g2_falls:   # mouth river: OG flare (B1: only into the sea -
            # a flared end on land was the tester's 'Krawatte': a wide trapezoid of water without banks)
            up = st < st[-1]-24
            base = float(np.median(W[up])) if up.any() else float(np.median(W))
            w_end = float(np.clip(1.9*base, 8.5, 10.5))
            r = np.clip((st-(st[-1]-16))/16, 0, 1)**1.5
            W = W*(1-r)+np.maximum(W, w_end)*r
            info['mouth'].append(dict(w_base=round(base, 2), w_end=round(w_end, 2)))
        f[2] = W
    # junctions: tributary end narrower than the main river there; main at least 1.1x as wide below the junction
    for i, f in enumerate(fits):
        par = parents[i]
        if par is None:
            continue
        P, st, W, _ = f
        Pm, sm, Wm, _ = fits[par]
        j = int(np.argmin(np.hypot(Pm[:, 0]-P[-1, 0], Pm[:, 2]-P[-1, 2])))
        ramp = np.clip((sm-(sm[j]-4))/6, 0, 1)
        Wm = np.maximum(Wm, Wm*(1-ramp)+np.maximum(Wm, 1.1*min(float(W[-1]), 6.5))*ramp)
        r = np.clip((st-(st[-1]-10))/10, 0, 1)
        W = W*(1-r)+np.minimum(W, .85*float(Wm[j]))*r
        fits[par][2] = Wm; f[2] = W
        info['junction'].append(dict(main_w=round(float(Wm[j]), 2), trib_w_end=round(float(W[-1]), 2)))
    if B1['on']:
        info['b1_core_narrowed'] = b1_fit_cores(fits, h, out)
    curves = []
    for P, st, W, gap in fits:
        T = _tangents(P)
        seg = np.maximum(np.hypot(*np.diff(P[:, [0, 2]], axis=0).T), .1)
        slope = np.r_[np.abs(np.diff(P[:, 1]))/seg, 0]
        U = np.column_stack([np.ones(len(P)), np.clip(3.2+4*slope, 3., 6.), np.ones(len(P))])
        curves.append(dict(P=P, T=T, W=W, U=U))
        info['nodes'].append(len(P)); info['max_gap'].append(round(gap, 2))
    out['river_curves'] = curves
    # ---- bed conform on the exact Bezier
    cores = [np.array(s_['pos'])[[0, 2]] for s_ in out.get('og_slot_sites', []) if s_['kind'] == 'river']
    th = h[1::2, 1::2]
    sea_d = _edt(th > -1.)                                       # tiles to water deeper than 1 m
    allB, allHW, allMr = [], [], []
    for i, c in enumerate(curves):
        B, sid, t = _bezier(c['P'], c['T'], .25)
        Wb = c['W'][sid]*(1-t)+c['W'][np.minimum(sid+1, len(c['W'])-1)]*t
        ds = map_coordinates(sea_d, [B[:, 2]-.5, B[:, 0]-.5], order=1, mode='nearest')
        allB.append(B); allHW.append(Wb/2)
        allMr.append(np.clip((16-ds)/14, 0, 1) if parents[i] is None else np.zeros(len(B)))
    B = np.concatenate(allB); HW = np.concatenate(allHW); MR = np.concatenate(allMr)
    cid = np.concatenate([np.full(len(b_), i_) for i_, b_ in enumerate(allB)])
    tree = cKDTree(B[:, [0, 2]])
    n2 = h.shape[0]
    zz, xx = np.mgrid[:n2, :n2]*.5
    q = np.column_stack([xx.ravel(), zz.ravel()])
    reach = (B1_BANK_OUT+.2)*float(HW.max())+2 if B1['on'] else 2*float(HW.max())+2
    d, j = tree.query(q, distance_upper_bound=reach)
    near = np.isfinite(d)
    idx = np.flatnonzero(near)
    d, j = d[near], j[near]
    Y, sN, mr = B[j, 1], d/HW[j], MR[j]
    deep = .25+.95*mr                                            # centre depth: OG -0.25 m, mouth -1.2 m
    ceil = Y+np.interp(sN, CORE_S, CORE_H)
    ceil = np.where(sN < .4, Y-deep*(1-sN/.4)-.10*(sN/.4), ceil)
    core_w = 1-smooth((sN-.45)/.2)                              # |s| <= .45, faded out by .65
    hf = h.ravel().copy()
    old = hf[idx].copy()
    in_core = np.zeros(len(idx), bool)
    for cp in cores:
        in_core |= np.hypot(q[idx, 0]-cp[0], q[idx, 1]-cp[1]) < S.RIVER_CORE+.5
    tgt = np.where(in_core, np.minimum(old, Y-.05), np.minimum(old, ceil))
    new = np.minimum(old*(1-core_w)+tgt*core_w, old)
    # mouth banks: keep the banks of the mouth stretch above the water (fading to the shoreline)
    dsea = map_coordinates(sea_d, [q[idx, 1]-.5, q[idx, 0]-.5], order=1, mode='nearest')
    lift = Y+.3*smooth((dsea-2)/4)
    bank = (sN > 1.0) & (sN < 1.8) & (mr > 0) & (old > -.5) & (old < lift) & ~in_core
    w_b = mr*smooth((1.8-sN)/.3)*smooth((sN-1.0)/.2)
    new = np.where(bank, np.maximum(new, old*(1-w_b)+lift*w_b), new)
    if B1['on']:
        # B1 banks ('kein Ufer'): the ribbon edge (1.0-1.1 half widths) lay on terrain at or below the water in
        # 9-25 % of the inland run (OG median 4.5 %).  Terrain from 0.9 to B1_BANK_OUT half widths is raised to at
        # least the OG cross profile (bank_1.0 +0.34 m, 1.3 +0.54, 1.6 +0.66 median of the 12 OG islands),
        # fading out to the untouched relief.  Because the nearest-sample distance is radial at a curve end, the
        # same rule closes a rim around each spring (no borderless water rectangle).  Not in the copied OG slot
        # cores, not at the mouth stretch, not in the sea, not over another river's ribbon (junctions).
        sea_v = map_coordinates(sea_d, [q[idx, 1]-.5, q[idx, 0]-.5], order=1, mode='nearest')
        floor_ = Y+np.interp(sN, B1_BANK_S, B1_BANK_H)
        wfade = smooth((B1_BANK_OUT-sN)/1.2)*smooth((sN-.85)/.1)
        # inside a copied OG section only the ribbon margin (1.0-2.2 half widths) away from the slot foot (> B1_PIN+1
        # tiles) and at most +0.4 m: the smoothed ribbon is up to ~0.6 tiles off the OG channel there and one bank
        # lay below the water (L-0234 / L-0261: the remaining bankless spots were all 3-8.5 tiles from a slot foot)
        dfoot = np.full(len(idx), 99.)
        for cp in cores:
            dfoot = np.minimum(dfoot, np.hypot(q[idx, 0]-cp[0], q[idx, 1]-cp[1]))
        core_ok = in_core & (dfoot > B1_PIN+1.) & (sN >= 1.0) & (sN <= 2.2)
        ok = ((~in_core) | core_ok) & ((mr <= 0) | (sea_v > 10.)) & (sea_v > 3) & (old > Y-1.) & (sN > .85)
        # vertices inside any ribbon (normalised distance to its own curve < 1.05) stay as they are
        jn = np.zeros(len(idx), bool)
        for k_, c in enumerate(curves):
            Bk, sk, tk = _bezier(c['P'], c['T'], .5)
            Wk = (c['W'][sk]*(1-tk)+c['W'][np.minimum(sk+1, len(c['W'])-1)]*tk)/2
            dk, jk = cKDTree(Bk[:, [0, 2]]).query(q[idx], distance_upper_bound=float(Wk.max())*1.2+.5)
            fin = np.isfinite(dk) & (cid[j] != k_)                 # other rivers' ribbons only
            jn[fin] |= dk[fin]/Wk[jk[fin]] < 1.05
        ok &= ~jn
        raise_ = np.minimum(np.clip(floor_-new, 0, B1_BANK_MAX), np.where(in_core, .4, B1_BANK_MAX))*wfade*ok
        new = new+raise_
        info['b1_bank_raised_vertices'] = int((raise_ > .02).sum())
        info['b1_bank_raise_max_m'] = round(float(raise_.max()), 2)
    hf[idx] = new
    out['h'] = hf.reshape(h.shape)
    info.update(lowered_vertices=int((new < old-.02).sum()), lowered_in_og_cores=int(((new < old-.02) & in_core).sum()),
                bank_raised_vertices=int((new > old+.02).sum()), max_cut_m=round(float((old-new).max()), 2))
    # river_dist (build: channel, RiverGrid, buildable distance) also from the exported curves: distance / (w/5)
    rr = np.full(n2*n2, 99.)
    rr[idx] = d/(2*HW[j]/5)
    rr = rr.reshape(n2, n2)
    distance = np.minimum(out['river_dist'], rr)
    if g2_springs:
        from module_m1 import SEC
        for m in g2_springs.values():
            x, z = m['spring']
            source = (xx-x)**2+(zz-z)**2 <= SEC**2
            # Use the fitted spline raster in the source window. The pre-fit mask can have
            # detached cells from the wider sampled basin behind the final curve.
            distance[source] = rr[source]
    out['river_dist'] = distance
    return info


def measure(spec):
    sc = _scene(spec)
    return dict(name=sc.name, seams=seams(sc), river=river(sc))


def og_reference():
    import ogdata
    rows = {}
    for name in ogdata.NAMES:
        if not name.startswith('roman'):
            continue
        try:
            rows[name] = measure('og:'+name)
        except Exception as e:                 # noqa: BLE001 - report and continue
            rows[name] = dict(error=repr(e))
        print(name, json.dumps(rows[name])[:300], flush=True)
    p = OG_REF
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, indent=1))
    return rows


GATE_KEYS = ('optik_shallow_seams', 'river_dams_per_100', 'river_core_hump', 'river_mouth_flare', 'river_junction_ratio',
             'river_mouth_out')


def gate_values(a7m):
    """R1 gate values of an exported island (generator_v3.gate)."""
    m = measure(str(a7m))
    rv = m['river']
    return dict(optik_shallow_seams=m['seams']['shallow_seams_per_100'],
                optik_coast_land_seams=m['seams']['coast_land_seams_per_100'],
                river_dams_per_100=rv.get('dams_per_100', 0.), river_core_hump=rv.get('core_hump_share', 0.),
                river_mouth_flare=rv.get('mouth_flare'), river_junction_ratio=rv.get('junction_ratio'),
                river_mouth_out=rv.get('mouth_out_tiles'),
                optik=m)


def gate_limits():
    """Limits from the 12 roman OG islands (XL + L, work/r1/og-optik.json): coast seams never worse than the
    worst OG island; river dams / lumps in the ribbon / junction width ratio not worse than the median OG island,
    mouth flare at least the median OG mouth (the tester's seed-9 findings are exactly these spots)."""
    ref = json.loads(OG_REF.read_text()) if OG_REF.exists() else og_reference()
    og = [v for v in ref.values() if 'error' not in v]
    col = lambda f: [x for x in (f(v) for v in og) if x is not None]
    med = lambda f: round(float(np.median(col(f))), 3)
    return {
        'optik_shallow_seams': ('<=', max(col(lambda v: v['seams']['shallow_seams_per_100']))),
        'river_dams_per_100': ('<=', med(lambda v: v['river'].get('dams_per_100'))),
        'river_core_hump': ('<=', med(lambda v: v['river'].get('core_hump_share'))),
        'river_mouth_flare': ('>=', med(lambda v: v['river'].get('mouth_flare'))),
        'river_junction_ratio': ('<=', med(lambda v: v['river'].get('junction_ratio'))),
        # OG: every mouth curve ends where the river leaves the coast (0.0 tiles beyond); +1 tile tolerance
        'river_mouth_out': ('<=', round(max(col(lambda v: v['river'].get('mouth_out_tiles'))+[0.])+1., 1)),
    }


def seam_map(spec, png):
    from PIL import Image
    sc = _scene(spec)
    res, m_mat, m_h, lum = seams(sc, True)
    img = np.repeat(np.clip(lum, 0, 255)[..., None], 3, -1).astype(np.uint8)
    sea = sc.h[:2*sc.n, :2*sc.n] < 0
    img[sea] = (img[sea]*.5+np.array([20, 50, 90])).astype(np.uint8)
    img[m_mat] = (255, 30, 30)
    img[m_h] = (255, 220, 0)
    Image.fromarray(img).save(png)
    return res


if __name__ == '__main__':
    import ogdata  # noqa: F401  (paths for native_io)
    cmd = sys.argv[1]
    if cmd == 'og':
        og_reference()
    elif cmd == 'seed':
        print(json.dumps(measure(sys.argv[2]), indent=1))
    elif cmd == 'map':
        print(json.dumps(seam_map(sys.argv[2], sys.argv[3]), indent=1))
