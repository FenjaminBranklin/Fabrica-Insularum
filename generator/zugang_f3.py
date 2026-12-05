"""F3 access fix (run_v16._shape, before the F1 wall fix): ramp/gap from every river/mine slot below the OG access
width to the main building land, and the copied OG window AreaIDs (og_site_patch) relabelled 8193 inside the corridor."""
import os
import numpy as np
from minen_f3 import *  # noqa
from minen_f3 import _disc
from scipy.ndimage import binary_erosion
VERSION = "f3.7-zugang"
ON = os.environ.get('F3_OFF', '') != '1'


# ------------------------------------------------------------------ fix: ramp / gap from a slot to the main land
CORE_R = 6           # tiles: corridor half width at target height (opening radius 3 + grade filter + margin)
BLEND_R = 12         # tiles: blend back to the original relief
GAP_GRADE = .15      # grade along the corridor (building limit .24, 3x3 max filter on half tiles)
CARVE_W = 4          # carve to one width step above the OG floor (3): the export (rounding, river raster,
                     # wall fix after the carve) lost one step on XL-0008 v1; OG river slots are all >= 4
SLOT_KEEP = 5.       # tiles: slot footprint inside the copied OG window that always keeps its AreaIDs
KEEP_R = 2           # tiles around every slot entrance stay untouched (OG window, object height)
ROCK_COST = 6.       # Dijkstra cost of a tile that is not walkable
BANK_R = 5.         # tiles: corridor cells this close to the river channel cost like the bed
RELABEL_COST = 1.5   # Dijkstra cost of flat dry ground blocked only by its AreaID
EXTEND_MAX = 60      # tiles: ramp may run this far into the main land to meet its level
PASSES = 6
PASSES_FLOOR = 14    # f3.7: stage 1 (OG floor w3) keeps carving while slots remain (XL-0008 p1v0 26 -> 10 in 6 passes)
SPRING_R = 14.       # f3.6: tiles around every river source the corridor never enters (fluss_f1 massif test: 12-tile disc)
DEBUG = os.environ.get('F3_DEBUG', '') == '1'
CARVE_ON = os.environ.get('F3_CARVE_OFF', '') != '1' and __import__('grund_g1').POSTFIX   # G1: off by default
# VK (task 930cc11d66): the continent K carves its mine and river slots too.  The G1 window pick validates the
# windows instead of carving, but on K it cannot reach the 31 / 34 OG slots with fit windows only (K-66 / K-1: the
# best round keeps 31 mines with 6-9 narrow and 5-20 narrow rivers; the mine relief row = the narrow mines, their
# relief is >= 8.2 m) -> the access ramps the N4 limits assume ('the generator carves ramps to 3', minen_f3) run on
# K.  Latium / VM / VS unchanged.  VK_CARVE_K=0 = WS state.
CARVE_K = os.environ.get('VK_CARVE_K', '1') == '1'
# K-66 (first K carve): every pass from the first broke one spring that passed the massif test (its plain base is the
# p10 of 40 tiles, high-ground share over 25 tiles: a corridor beyond SPRING_R moves both), so the key kept pass 0 =
# no corridor at all.  On K the corridors of a pass that breaks a spring are undone and the slots carved in that pass
# within CORE_R of the broken spring's high-ground body (else within K_SPRING_R, else the nearest one) are left out;
# the other slots keep carving.  When that stalls, the left-out slots of multi-slot passes are tried one by one.
K_SPRING_R = 52.     # tiles: 40-tile massif base window + BLEND_R
K_EXTRA_PASSES = 24  # K: undone passes + the deferred slots one by one
# K-66 fix2/fix3: hull-band slots (wide in the window) lost one to four width steps in the export blend -> on K the
# slots within K_BAND_HD of the hull are carved to CARVE_W already in the first stage (the key still counts < 3 first)
K_BAND_HD = 24.


def _k_spring_body_dist(h, n, springs):
    """Tile distance to the high-ground bodies (fluss_f1.Massif: hc > local p10 + SRC_ABOVE_MIN, 8-connected) that
    touch the given springs (within 4 tiles, like Massif.body).  K-66: a corridor through such a body split it below
    SRC_BODY_MIN and the spring lost its massif."""
    import fluss_f1
    from scipy.ndimage import label
    from scipy.ndimage import distance_transform_edt as edt
    hc = (np.rint(h*128)/128)[1::2, 1::2][:n, :n]
    _, p10 = fluss_f1._base_maps(hc)
    lab, _ = label(hc > p10+fluss_f1.SRC_ABOVE_MIN, np.ones((3, 3)))
    keep = set()
    for x, z in springs:
        zi, xi = int(z), int(x)
        keep |= set(np.unique(lab[max(zi-4, 0):zi+5, max(xi-4, 0):xi+5]).tolist())-{0}
    if not keep:
        return np.full(hc.shape, np.inf)
    return edt(~np.isin(lab, sorted(keep)))


def _k_band(slots):
    """K: slots within K_BAND_HD of the continent hull (window tiles, kontinent_r4.hull_dist)."""
    try:
        import kontinent_r4
        hd = kontinent_r4.hull_dist()
    except Exception:                     # noqa: BLE001  (no continent context: no band)
        return [False]*len(slots)
    n = hd.shape[0]
    return [bool(hd[min(max(int(z), 0), n-1), min(max(int(x), 0), n-1)] < K_BAND_HD) for x, y, z in slots]


def carve_k(size):
    import minen_f3
    return CARVE_K and ON and os.environ.get('F3_CARVE_OFF', '') != '1' and minen_f3.klass(size) == 'K'


# SM (tester 23.11., M / S on the generator path of XL / L): the G1 window pick validates the windows instead of
# carving.  On the small islands it runs out of fit windows: the building land is one plain of 4-7k (S) / 12-18k (M)
# tiles, the one river carries all 2 / 4 river slots and a slot behind a neck narrower than 7 tiles has no other
# stretch to move to (first builds without the corridor: S-0002 / S-0003 / M-0001 / M-0002 two builds each with
# 1-2 narrow river slots and 1-3 narrow mines; only M-0003 and one S-0001 plan passed).  Like on K the remaining
# narrow slots get the F3 access corridor (grade <= .15, buildable ground) - slots that the pick already placed with
# the OG access width are not touched (carve_access changes nothing when no slot is below the width).
# SM_CARVE=0 = pick only.
SM_CARVE = os.environ.get('SM_CARVE', '1') == '1'


def carve_sm(size):
    import f1_export
    import minen_f3
    return (SM_CARVE and ON and f1_export.SM_ON and os.environ.get('F3_CARVE_OFF', '') != '1'
            and minen_f3.klass(size) in f1_export.SM)


def _graph(cost):
    from scipy.sparse import coo_matrix
    nz, nx = cost.shape
    idx = np.arange(nz*nx).reshape(nz, nx)
    rows, cols, wts = [], [], []
    for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[0:nz-dz, max(0, -dx):nx-max(0, dx)]
        b = idx[dz:nz, max(0, dx):nx+min(0, dx) if dx < 0 else nx]
        if dx == 1:
            a, b = idx[0:nz-dz, 0:nx-1], idx[dz:nz, 1:nx]
        elif dx == -1:
            a, b = idx[0:nz-1, 1:nx], idx[1:nz, 0:nx-1]
        else:
            a, b = idx[0:nz-dz, :], idx[dz:nz, :]
        ca, cb = cost.ravel()[a.ravel()], cost.ravel()[b.ravel()]
        w = (ca+cb)/2*np.hypot(dz, dx)
        ok = np.isfinite(w)
        rows += [a.ravel()[ok], b.ravel()[ok]]
        cols += [b.ravel()[ok], a.ravel()[ok]]
        wts += [w[ok], w[ok]]
    return coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nz*nx, nz*nx)).tocsr()


def _ramp(path, land, inside, hc, landwalk, grade):
    """Tile path (slot end first, ends in the main land) -> (z, x, target) of the tiles to reshape.  Walkable
    building ground keeps its height (a cut through a plain would leave steep trench walls that split it); every
    blocked stretch between two walkable anchors becomes a straight ramp, widened along the path until its grade
    is <= GAP_GRADE."""
    n = hc.shape[1]
    pts = [divmod(int(c), n) for c in path]
    k = next((i for i, (z, x) in enumerate(pts) if land[z, x]), len(pts)-1)
    pts = pts[:k+1]
    zt, xt = np.asarray(pts).T
    seg = np.r_[0, np.cumsum(np.hypot(np.diff(zt), np.diff(xt)))]
    hv = hc[zt, xt].astype(float)
    anchor = landwalk[zt, xt] & (grade[zt, xt] <= GAP_GRADE)     # margin: the 3x3 grade maximum of the axis
    anchor[0] = anchor[-1] = True                 # slot entrance and main land keep their height
    tp = hv.copy()
    sel = np.zeros(len(pts), bool)
    a = 0
    while a < len(pts)-1:
        b = a+1
        while b < len(pts)-1 and not anchor[b]:
            b += 1
        if b == a+1 and abs(hv[b]-hv[a]) <= GAP_GRADE*max(seg[b]-seg[a], 1.):
            a = b
            continue
        while b < len(pts)-1 and abs(hv[b]-hv[a]) > GAP_GRADE*max(seg[b]-seg[a], 1.):
            b += 1                                # absorb anchors until the ramp is gentle enough
        L = max(seg[b]-seg[a], 1.)
        tp[a+1:b] = hv[a]+(hv[b]-hv[a])*(seg[a+1:b]-seg[a])/L
        sel[a+1:b] = True
        a = b
    if len(tp) > 4:                               # smooth the profile (nearest-axis core has no steps)
        sm = np.convolve(np.r_[[tp[0]]*2, tp, [tp[-1]]*2], np.ones(5)/5, 'valid')
        sm[0], sm[-1] = tp[0], tp[-1]
        tp = sm
    # the whole path is the corridor axis (necks narrower than the access width are widened); walkable anchors
    # at their own height
    return zt, xt, tp


def carve_access(out, size, river_only=False):
    """Ramp/gap (<= GAP_GRADE, 2*CORE_R+1 wide) from every slot below the OG access width to the main land."""
    k_carve = carve_k(size)
    sm_carve = carve_sm(size)
    if k_carve or sm_carve:
        river_only = False                     # VK / SM: mine and river slots
    if not ON or (not CARVE_ON and not k_carve and not sm_carve
                  and (not river_only or os.environ.get('F3_CARVE_OFF') == '1')):
        return None
    import plateau_b3 as B3
    from scipy.ndimage import distance_transform_edt as edt
    from scipy.sparse.csgraph import dijkstra
    rd = out.get('river_dist')
    n = (out['h'].shape[0]-1)//2
    report = dict(version=VERSION, passes=[])
    # f3.6: a corridor must not break an F1 spring that passed the massif test before (XL-0008 v0: a ridge gap cut
    # the spring's high ground, fluss_f1.report_after dropped the river -> 11 of 13 OG river sites)
    springs = [tuple(np.asarray(P[0][:2], float)) for P in (out.get('river_paths') or []) if len(P)]

    def springs_ok(h):
        import fluss_f1
        if not springs or not fluss_f1.ON:
            return []
        M_ = fluss_f1.Massif((np.rint(h*128)/128)[1::2, 1::2][:n, :n])
        return [bool(M_.ok(x, z)) for x, z in springs]
    ok0 = springs_ok(out['h'])
    best = None
    river_targets = None
    skip, last_carved, last_paths = set(), [], {}    # VK (K): slots whose corridor broke a spring
    deferred, k_hist = [], []                       # VK (K): left-out slots to retry alone, open-slot history
    for cw in (LIMITS['width'], CARVE_W):      # stage 1: OG floor, stage 2: one step margin (kept only if
        if best is not None:                   # it does not cost a slot at the floor, see the key)
            out['h'], out['area'] = best[2], best[3]
            if best[4] is not None:
                out['og_site_patch']['area'] = best[4]
        npass = (PASSES_FLOOR if cw == LIMITS['width'] else PASSES)+(K_EXTRA_PASSES if k_carve else 0)
        for it in range(npass+1):
            h = out['h']
            area = B3.site_patch(out, B3.build_area(np.rint(h*128)/128, out['area'], rd))
            hc = h[1::2, 1::2][:n, :n]
            grade = grade_of(h)
            chan = export_river(out, hc)      # f3.4: the export RiverGrid (OG window gaps are no crossing)
            sites = [s for s in out.get('og_slot_sites', []) if s['kind'] in ('mine', 'river')]
            slots = [s['pos'] for s in sites]
            widths = access(hc, grade, area, chan, slots)
            if river_only and river_targets is None:
                river_targets = {i for i, (s, w) in enumerate(zip(sites, widths))
                                 if s['kind'] == 'river' and w < LIMITS['width']}
            need = [cw]*len(slots)
            if k_carve:
                need = [max(cw, CARVE_W) if b else cw for b in _k_band(slots)]
            bad = [i for i, w in enumerate(widths) if w < need[i] and (not river_only or i in river_targets)]
            report['passes'].append(dict(slots=len(slots), bad=len(bad), widths=list(widths)))
            # corridors of later passes can cut earlier ones: keep the state with the fewest slots below the width
            okk = springs_ok(h) if len(report['passes']) > 1 else ok0
            broken = sum(a and not b for a, b in zip(ok0, okk))
            report['passes'][-1]['springs_broken'] = broken
            key = (broken, sum(w < LIMITS['width'] for w in widths), sum(w < CARVE_W for w in widths), sum(w < 0 for w in widths))
            if river_only:
                mine_bad = sum(w < LIMITS['width'] for s, w in zip(sites, widths) if s['kind'] == 'mine')
                river_bad = sum(w < LIMITS['width'] for s, w in zip(sites, widths) if s['kind'] == 'river')
                river_tight = sum(widths[i] < CARVE_W for i in river_targets)
                key = (broken, mine_bad, river_bad, river_tight)
            if best is None or key < best[0]:
                pt = out.get('og_site_patch')
                best = (key, len(report['passes'])-1, out['h'], out['area'], None if pt is None or 'area' not in pt else np.array(pt['area']))
            if k_carve and broken and last_carved:
                lost = [springs[j] for j, (a, b) in enumerate(zip(ok0, okk)) if a and not b]
                body_d = _k_spring_body_dist(best[2], n, lost)
                near = {i for i in last_carved if body_d[last_paths[i]].min() <= CORE_R}
                if not near:
                    dist_ = lambda i: min(np.hypot(slots[i][0]-sx, slots[i][2]-sz) for sx, sz in lost)
                    near = {i for i in last_carved if dist_(i) <= K_SPRING_R} or {min(last_carved, key=dist_)}
                skip |= near
                if len(last_carved) > 1:
                    deferred.extend(sorted(i for i in near if i not in deferred))
                report['passes'][-1]['k_skip'] = sorted(int(i) for i in near)
                out['h'], out['area'] = best[2], best[3]
                if best[4] is not None:
                    out['og_site_patch']['area'] = best[4]
                last_carved = []
                continue
            if k_carve:
                open_ = [i for i in bad if i not in skip]
                k_hist.append(len(open_))
                stalled = not open_ or (len(k_hist) > 3 and min(k_hist[-3:]) >= min(k_hist[:-3]))
                while stalled and deferred and deferred[0] not in bad:
                    skip.discard(deferred.pop(0))   # wide now: back to the normal passes if it narrows again
                if stalled and deferred:
                    open_ = [deferred.pop(0)]       # one left-out slot alone
                    k_hist.clear()
                    report['passes'][-1]['k_solo'] = int(open_[0])
                bad = open_
            if not bad or it == npass:
                break
            walk = walkable(hc, grade, area, chan)
            land = main_land(walk, cw)
            # target the opened core of the main land, not its dilated fringe: a fringe tile can sit behind a neck
            # narrower than the access width (L-0001 river slot 260/336)
            deep = binary_erosion(land, _disc(cw)) & land
            if deep.any():
                land = deep
            inside = edt(land)
            # flat dry ground that is only blocked by its AreaID (stale OG window ring, rock label) needs a relabel only
            cost = np.where(walk, 1., np.where((hc > .3) & (grade <= .24), RELABEL_COST, ROCK_COST))
            # the river bed and its banks (walkable only as a crossing) are no access corridor: cross the ridge instead
            landwalk = (area == 8193) & (hc > .3) & (grade <= .24)
            cost[walk & ~landwalk] = 1.5*ROCK_COST
            cost[chan] = 1.5*ROCK_COST
            # a corridor along the bank stays steep (the channel keeps its height): leave the river at a right angle
            if chan.any():
                cost[(edt(~chan) < BANK_R) & np.isfinite(cost)] = 1.5*ROCK_COST
            cost[(hc <= 0) & ~chan] = np.inf
            if springs:                 # f3.6: no corridor through a spring's massif disc
                gz_, gx_ = np.mgrid[:n, :n]
                for x, z in springs:
                    cost[(gz_+.5-z)**2+(gx_+.5-x)**2 < SPRING_R**2] = np.inf
            if rd is not None:          # f3.4: channel cells the export RiverGrid leaves out (OG window gaps) are no
                cost[(rd[1::2, 1::2][:n, :n] < 2.6) & (hc > 0) & ~chan] = np.inf   # crossing and keep their height
            # f3.4: the corridor never runs through the channel: its bed and the copied OG windows keep their height and
            # AreaIDs (protect), so a crossing cannot be widened (L-0001 mines 249/258, 271/303, 249/282, 310/308)
            cost[chan] = np.inf
            g = _graph(cost)
            dist, pred, _ = dijkstra(g, indices=np.flatnonzero(land.ravel()), min_only=True, return_predecessors=True)
            H = h.shape[0]
            mask = np.zeros(h.shape, bool)
            target = np.zeros(h.shape)
            protect = h <= .3
            if rd is not None:
                protect |= rd < 2.6
            for (x, y, z) in slots:
                zi, xi, r = int(round(2*z)), int(round(2*x)), 2*KEEP_R
                zz, xx = np.ogrid[max(zi-r, 0):min(zi+r+1, H), max(xi-r, 0):min(xi+r+1, H)]
                protect[zz, xx] |= (zz-zi)**2+(xx-xi)**2 <= r*r
            if out.get('f1_src_taken'):          # F1 springs/waterfall heads keep their massif
                from quelle_f1 import CORE
                gz_, gx_ = np.ogrid[:H, :H]
                for x, z in out['f1_src_taken']:
                    protect |= (gz_*.5-z)**2+(gx_*.5-x)**2 < CORE**2
            if springs:
                gz_, gx_ = np.ogrid[:H, :H]
                for x, z in springs:
                    protect |= (gz_*.5-z)**2+(gx_*.5-x)**2 < SPRING_R**2
            if river_only:
                from muendung_g2 import CORE
                gz_, gx_ = np.ogrid[:H, :H]
                for mouth in out.get('g2_mouths', []):
                    x, z = mouth['T']
                    protect |= (gz_*.5-z)**2+(gx_*.5-x)**2 < CORE**2
            carved = 0
            last_carved, last_paths = [], {}
            for i in bad:
                x, y, z = slots[i]
                zi, xi = int(z), int(x)
                cells = [(a, b) for a in range(zi-SLOT_R, zi+SLOT_R+1) for b in range(xi-SLOT_R, xi+SLOT_R+1)
                         if 0 <= a < n and 0 <= b < n and (a-zi)**2+(b-xi)**2 <= SLOT_R**2 and np.isfinite(dist[a*n+b])]
                if not cells:
                    continue
                # start at the slot itself so the ramp begins at the entrance height
                c = zi*n+xi if np.isfinite(dist[zi*n+xi]) else min((a*n+b for a, b in cells), key=lambda q: dist[q])
                path = [c]
                while pred[c] >= 0:
                    c = int(pred[c])
                    path.append(c)
                zt, xt, tp = _ramp(path, land, inside, hc, landwalk, grade)
                if not len(zt):
                    continue
                if DEBUG:
                    report.setdefault('debug', []).append(dict(slot=(xi, zi), z=zt.tolist(), x=xt.tolist(), t=np.round(tp, 2).tolist()))
                mask[2*zt+1, 2*xt+1] = True
                target[2*zt+1, 2*xt+1] = tp
                carved += 1
                last_carved.append(i)
                last_paths[i] = (zt, xt)
            if not carved:
                break
            d, (iz, ix) = edt(~mask, return_indices=True)
            d = d/2.
            t = target[iz, ix]
            f = np.clip((d-CORE_R)/(BLEND_R-CORE_R), 0, 1)
            new = np.where(d <= BLEND_R, t*(1-f)+h*f, h)
            # symmetric blend (a fill-only step at the core edge would be a new steep wall) and a light smoothing of
            # the nearest-axis core so its 3x3 grade maximum stays under the building slope
            from scipy.ndimage import gaussian_filter
            new = np.where(d <= BLEND_R, gaussian_filter(new, 1.5), h)
            new = np.where(protect, h, new)
            out['h'] = new
            core = (d <= CORE_R)[1::2, 1::2][:n, :n] & (hc > 0)
            a = np.array(out['area'], copy=True)
            sub = a[:n, :n]
            sub[core & (sub != 0)] = 8193
            out['area'] = a
            # the build re-applies the copied OG window AreaIDs (og_site_patch): relabel its ring cells in the corridor
            # (the exact slot cores stay OG, like generator_v3.ring_area_fix)
            pt = out.get('og_site_patch')
            if pt is not None and len(pt.get('idx', [])) and 'area' in pt:
                import slots_v112 as S
                from scipy.spatial import cKDTree
                idx = np.asarray(pt['idx']).astype(int)
                ok = idx < n*n
                zi_, xi_ = np.minimum(idx//n, n-1), idx % n
                allsites = out.get('og_slot_sites', [])
                cen = np.array([np.array(s['pos'])[[0, 2]] for s in allsites])
                rad = np.array([S.RIVER_CORE if s['kind'] == 'river' else S.MINE_CORE for s in allsites])
                dist, j = cKDTree(cen).query(np.c_[xi_+.5, zi_+.5])
                # inside the copied window, beyond the slot footprint, flat ground too: the window's OG rock rims sit
                # on our reshaped ground (L-0001 river slot 217/203: rock line 7-8 tiles out on flat land)
                flat = grade_of(out['h']) <= .24
                ring = ((dist > rad[j]+.5) | (dist > SLOT_KEEP)) & flat[zi_, xi_]   # steep cells stay out (plain_steep_share)
                fix = ok & core[zi_, xi_] & ring & (np.asarray(pt['area']) != 8193)
                pt['area'] = np.where(fix, 8193, pt['area']).astype(np.asarray(pt['area']).dtype)
                report['passes'][-1]['relabelled'] = int(fix.sum())
            report['passes'][-1]['carved'] = carved
    if best is not None and best[1] != len(report['passes'])-1 and not DEBUG:
        out['h'], out['area'] = best[2], best[3]
        if best[4] is not None:
            out['og_site_patch']['area'] = best[4]
    if any(p.get('carved') for p in report['passes']) and (not river_only or best[1] > 0):
        import terrassen_a2                 # copied-window 8193 tiles the corridor blend made steep -> mountain ground
        report['steep_patch'] = terrassen_a2.steep_patch(out)
    report['kept_pass'] = best[1] if best is not None else None
    report['bad_after'] = best[0][2 if river_only else 1] if best is not None else None
    report['springs_broken'] = best[0][0] if best is not None else None
    out.setdefault('gen3', {})['f3_access'] = report
    return report
