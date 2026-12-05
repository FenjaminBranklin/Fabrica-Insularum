"""F1 (the tester's play test 20.11.2026, neg-1/3/4/7/8): vertical, jagged walls with grass texture and saw-tooth shadows.

Measurement (work/f1/wall_m.py, export heights + terrain.pkl materials): tiles with slope > 1.5 (rise/run, 56 deg)
under > 50 % green material (ids 1, 13, 20), per 1000 land tiles: OG 0.00-0.33 (12 roman XL/L), V3 builds 0.83-0.93;
green share of all tiles steeper than 2.0: OG .005-.021, V3 .056-.060.  The walls sit along the carved river valleys
(generator_v3.carve_lines clips the quilted terrain to the valley profile: a bank cut into a quilt patch that was
grass before the cut), at OG window seams and at terrace / shave risers - wherever a height edit made a slope after
the materials were chosen.  The materials come from the quilt (before the edits); nothing re-checked them.

Cause 1 (largest share): generator_v3.carve_lines clamped the ground to the valley profile only up to rr 16 and
blended back to the untouched ground over 4 width units - next to a mountain that is a 2-3:1 wall.  Fixed there
(CARVE_ON, valley side rising CARVE_SIDE m per tile until it meets the ground).
Fix (terrain stage, last step after the B3 / A2 shave, ON by default, F1_WALLS_OFF=1 = V3):
  1 geometry  outside real rock (vegetation cover > VEG_ROCK) slopes above SMAX are relaxed (talus: the upper cell
              gives, the lower cell takes, mass-preserving) and the wall band gets a 1-tile Gaussian - no saw-tooth
              steps, no vertical grass faces.  Never in the river channel, within KEEP_SITE of an OG slot site (the OG
              window must match), within COAST_KEEP tiles of the sea (K1 coast profile) or below sea level.
  2 material  every texel steeper than ROCK_S0..ROCK_S1 (dithered fade) turns its vegetation layers (grass 1, 13,
              20, lavender 5) into OG rock (15, the most frequent non-sand id on OG faces steeper than 2.0).
"""
import os

import ogdata  # noqa: F401  (python-packages: scipy)
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, label, maximum_filter

ON = os.environ.get('F1_WALLS_OFF', '') != '1'
VERSION = 'f1.7'
# generator_v3.carve_lines: sloped valley sides + narrow valley head.  OFF by default since f1.4: the walls metric
# did not move (talus below does the work: XL-0001/XL-0008/L-0001 green steep share .014/.013/.012 with and .014/.013/
# .014 without) but every carve change re-rolls the K1 coast detail (XL-0008 k1_saum_std40 .816 -> .707, gate .73).
CARVE_ON = ON and os.environ.get('F1_CARVE_ON', '') == '1'
CARVE_SEA = 48.      # tiles from the sea: the sloped valley sides start here (fade over 12 tiles); coast = V3 carve
CARVE_SIDE = .8      # m per tile: valley side beyond the bank profile (rr 12) until it meets the ground
VEG = (1, 13, 20, 5)
GREEN = (1, 13, 20)
# N4 (report n4-dlc-qualitaet): volcanic set roman_materialset_02_volcanic - the dry grasses 22 / 23 are green
# volcanic grass (grass_01_h/g_volcanic), 28 grass_01_e_volcanic, 30 lavender (vulkan_r4.REMAP 5 -> 30): on the DLC
# classes they count as vegetation / green too (terrain stage: Latin ids, export: volcanic ids).
VEG_DLC = VEG+(22, 23, 28, 30)
GREEN_DLC = GREEN+(22, 23, 28, 30)


def _dlc():
    import minen_f3
    return minen_f3.klass(None) in minen_f3.DLC_CLASSES and os.environ.get('N4_DLC_OFF', '') != '1'


def veg_ids():
    return VEG_DLC if _dlc() else VEG


def green_ids():
    return GREEN_DLC if _dlc() else GREEN
ROCK_ID = 15
ROCK_IDS = (2, 14, 15, 16, 17)
DLC_ROCK_IDS = ROCK_IDS+(4, 9, 27, 29, 31)


def rock_ids():
    return DLC_ROCK_IDS if _dlc() and os.environ.get('VDLC_OFF') != '1' else ROCK_IDS

SMAX = 1.25          # talus target (rise/run)
EXPORT_MAX = 1.5     # hard non-rock limit; native sand foot retains its naturally steep transition
VEG_ROCK = .3        # vegetation cover below this = real rock face (left as it is)
ITERS = 40
KEEP_SITE = 12.      # tiles around an OG slot site (geometry only)
COAST_KEEP = 6.      # tiles from the sea (geometry only)
RIVER_KEEP = 3.      # river_dist units (channel + inner bank)
ROCK_S0, ROCK_S1 = .95, 1.35    # texel slope fade of the vegetation -> rock replacement


def veg_cover(alpha, ids, res, ids_set=VEG):
    """Visible cover (lerp-over of the 6 layers) of the ids in ids_set on a res x res grid."""
    a = np.asarray(alpha)
    i = np.asarray(ids)
    st = a.shape[0]//res
    a = a[::st, ::st] if st >= 1 else a
    f = res//i.shape[0]
    i = i.repeat(f, 0).repeat(f, 1) if f > 1 else i[::max(i.shape[0]//res, 1), ::max(i.shape[0]//res, 1)]
    cov = np.zeros(a.shape, np.float32)
    if _dlc() and os.environ.get('VDLC_OFF') != '1' and __import__('boden_t1').ON:
        total = np.zeros(a.shape, np.float32)
        for k in range(6):
            al = (a >> (5*k)) & 31
            total += al
            cov += np.isin((i >> (5*k)) & 31, ids_set)*al
        return cov/np.maximum(total, 1.)
    for k in range(6):
        al = ((a >> (5*k)) & 31).astype(np.float32)/31
        cov = cov*(1-al)+np.isin((i >> (5*k)) & 31, ids_set)*al
    return cov


def slope(gh):
    gy, gx = np.gradient(gh, .5)
    return np.hypot(gx, gy)


def measure(out):
    gh = out['h']
    n = (gh.shape[0]-1)//2
    s = maximum_filter(slope(gh), 3)[1::2, 1::2][:n, :n]
    g = veg_cover(out['alpha'], out['ids'], 4*n, green_ids())
    g = g.reshape(n, 4, n, 4).mean((1, 3))
    land = gh[1::2, 1::2][:n, :n] > .3
    m = land & (s > 1.5) & (g > .5)
    st2 = land & (s > 2.)
    return dict(green_steep15_tiles=int(m.sum()),
                green_steep15_per1000=round(1000*float(m.sum())/max(int(land.sum()), 1), 2),
                green_share_steep20=round(float(g[st2].mean()) if st2.any() else 0., 3))


# P1c (speed, bit-identical h / moved): the talus loop of fix() evaluates all 4 x 2.4M neighbour pairs of a 768 map in
# each of the 40 iterations (~13 s per call, 8-9 calls per K terrain).  A pair can only move when one end is free and
# the other is not kept, and its height difference only changes when an end changed in the previous iteration ->
# _talus keeps those candidate pairs and re-evaluates per iteration only the pairs that moved last time or touch a
# changed vertex.  Same elementwise arithmetic, same accumulation order per vertex (direction by direction, the b
# end first); the skipped terms are exact +0.0 (dh never becomes -0.0: it starts +0 and only gets nonzero terms).
# P1C_OFF=1 = the reference loop.
P1C_ON = os.environ.get('P1C_OFF', '') != '1'


def _talus(h, free, keep, moved):
    H = h.shape[0]
    hf = h.reshape(-1)
    assert hf.base is h or np.shares_memory(hf, h)
    fr, nk = free.reshape(-1), ~keep.reshape(-1)
    idx = np.arange(H*H).reshape(H, H)
    dirs = []
    for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        L = .5*np.hypot(dz, dx)
        a = (slice(0, H-dz), slice(max(0, -dx), H-max(0, dx)))
        b = (slice(dz, H), slice(max(0, dx), H+min(0, dx)))
        ia, ib = idx[a].reshape(-1), idx[b].reshape(-1)
        c = (fr[ib] & nk[ia]) | (fr[ia] & nk[ib])          # m is False for every other pair in every iteration
        ia, ib = ia[c], ib[c]
        dirs.append([SMAX*L, ia, ib, fr[ib], fr[ia], nk[ia], nk[ib], np.ones(ia.size, bool)])
    for _ in range(ITERS):
        dh_tot = np.zeros(H*H)
        any_ = False
        for e in dirs:
            lim, ia, ib, fb, fa, ka, kb, act = e[:8]
            sel = np.flatnonzero(act)
            A, B = ia[sel], ib[sel]
            d = hf[B]-hf[A]
            ex = np.abs(d)-lim
            up = d > 0
            m = (ex > 0) & np.where(up, fb[sel], fa[sel]) & np.where(up, ka[sel], kb[sel])
            e[8:] = [sel[m]]
            if not m.any():
                continue
            any_ = True
            q = (.125*ex*np.sign(d))[m]
            dh_tot[B[m]] -= q
            dh_tot[A[m]] += q
        if not any_:
            break
        hf += dh_tot
        ch = dh_tot != 0
        moved |= ch.reshape(H, H)
        for e in dirs:
            act = ch[e[1]] | ch[e[2]]
            act[e[8]] = True
            e[7] = act


def fix(out, strict=True):
    if not ON:
        return dict(on=False)
    gh = out['h']
    H = gh.shape[0]
    n = (H-1)//2
    rep = dict(version=VERSION, before=measure(out))
    # ---------------------------------------------------------------- 1 geometry
    veg = veg_cover(out['alpha'], out['ids'], 4*n, veg_ids())            # 4 per tile
    vh = np.zeros(gh.shape, np.float32)
    vh[:2*n, :2*n] = veg.reshape(2*n, 2, 2*n, 2).mean((1, 3))
    vh[2*n:, :] = vh[2*n-1:2*n, :]
    vh[:, 2*n:] = vh[:, 2*n-1:2*n]
    sea = gh < -.5
    dsea = edt(~sea)*.5                                                  # tiles
    zz, xx = np.mgrid[:H, :H]*.5
    keep = (dsea <= COAST_KEEP) | (gh < .3)
    rd = out.get('river_dist')
    if rd is not None:
        keep |= rd < RIVER_KEEP
    for s in out.get('og_slot_sites', []):
        keep |= np.hypot(xx-s['pos'][0], zz-s['pos'][2]) < KEEP_SITE
    from quelle_f1 import CORE
    for x, z in out.get('f1_src_taken', ()):
        keep |= np.hypot(xx-x, zz-z) < CORE
    free = ~keep & (vh > VEG_ROCK)
    h = gh.astype(np.float64).copy()
    moved = np.zeros(gh.shape, bool)
    for _ in (() if P1C_ON else range(ITERS)):      # P1c: _talus is this loop on an active pair set (same h, moved)
        dh_tot = np.zeros_like(h)
        any_ = False
        for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            L = .5*np.hypot(dz, dx)
            a = (slice(0, H-dz), slice(max(0, -dx), H-max(0, dx)))
            b = (slice(dz, H), slice(max(0, dx), H+min(0, dx)))
            d = h[b]-h[a]                                                 # b higher -> d > 0
            ex = np.abs(d)-SMAX*L
            hi_free = np.where(d > 0, free[b], free[a])                  # the vegetated upper cell gives
            lo_ok = np.where(d > 0, ~keep[a], ~keep[b])
            m = (ex > 0) & hi_free & lo_ok
            if not m.any():
                continue
            any_ = True
            q = np.where(m, .125*ex*np.sign(d), 0.)
            dh_tot[b] -= q
            dh_tot[a] += q
        if not any_:
            break
        h += dh_tot
        moved |= dh_tot != 0
    if P1C_ON:
        _talus(h, free, keep, moved)
    band = maximum_filter(moved, 3) & ~keep
    if band.any():
        w = np.clip(gf(band.astype(float), 1.), 0, 1)*band
        h = h*(1-w)+gf(h, 1.)*w
    rep['geometry_vertices'] = int(band.sum())
    rep['geometry_max_dz'] = round(float(np.abs(h-gh).max()), 2) if band.any() else 0.
    out['h'] = h.astype(gh.dtype)
    # ---------------------------------------------------------------- 2 material
    ids = np.array(out['ids'], copy=True)
    res = ids.shape[0]                                                   # 4 per tile
    s = slope(out['h'])
    s4 = np.repeat(np.repeat(s[:2*n, :2*n], res//(2*n), 0), res//(2*n), 1)
    rng = np.random.default_rng(117)
    thr = ROCK_S0+(ROCK_S1-ROCK_S0)*rng.random(s4.shape)
    hit = (s4 > thr) & (np.repeat(np.repeat(gh[:2*n, :2*n], res//(2*n), 0), res//(2*n), 1) > .2)
    changed = 0
    for k in range(6):
        lay = (ids >> np.uint32(5*k)) & np.uint32(31)
        m = hit & np.isin(lay, veg_ids())
        if m.any():
            ids[m] = (ids[m] & ~np.uint32(31 << (5*k))) | np.uint32(ROCK_ID << (5*k))
            changed += int(m.sum())
    out['ids'] = ids
    if strict:
        rep['rock_texels'] = recolor_final(out)
    rep['material_layers_changed'] = changed
    rep['after'] = measure(out)
    return rep


def recolor_final(out):
    """Retexture steep faces after terrain edits, including native export edge taper."""
    # Tile-wide maxima would also overwrite gentle sand at the foot of a cliff.
    ids, alpha = out['ids'], out['alpha']
    res = ids.shape[0]
    rounded = np.rint(out['h']*128)/128
    grade, height = grade_at_materials(rounded, res)
    rock = veg_cover(alpha, ids, res, rock_ids())
    recolor = (height > .299) & (grade > EXPORT_MAX-.002) & (rock <= .5)
    ratio = alpha.shape[0]//res
    ids[recolor] = ROCK_ID
    alpha[recolor.repeat(ratio, 0).repeat(ratio, 1)] = 31
    return int(recolor.sum())


def grade_at_materials(gh, res):
    from scipy.ndimage import map_coordinates

    step = (gh.shape[0]-1)/res
    indices = np.indices((res, res), np.float32)*step+step/2
    return map_coordinates(slope(gh), indices, order=1), map_coordinates(gh, indices, order=1)


def measure_export(a7m, gh):
    """Read the level-0 material DDS alongside the native height data."""
    from pathlib import Path
    from annoscene import _dds_u4

    a7m = Path(a7m)
    m = a7m.parent/'_gamedata'/a7m.stem/'materialmaps'/'0'
    alpha, ids = _dds_u4(m/'matalpha.dds'), _dds_u4(m/'matid.dds')
    result = measure(dict(h=gh, ids=ids, alpha=alpha))
    res = ids.shape[0]
    grade, height = grade_at_materials(gh, res)
    rock = veg_cover(alpha, ids, res, rock_ids())
    land = height > .3
    nonrock = land & (rock <= .5)
    hit = nonrock & (grade > EXPORT_MAX)
    n = (gh.shape[0]-1)//2
    factor = res//n
    result['steep_nonrock_tiles'] = int(hit.reshape(n, factor, n, factor).any(axis=(1, 3)).sum())
    result['max_nonrock_grade'] = float(grade[nonrock].max(initial=0.))
    return result
