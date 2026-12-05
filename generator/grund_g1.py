"""G1 (the tester's N2 play test 21.11.2026, n2-1..n2-4): the ground itself - plains buildable by construction, no
purposeless mini hills, soft OG-like ground materials.  This module holds the G1 ground measurement (export / OG /
terrain dict) and the construction-stage fixes that run_v16 / generator_v3 call.

Measurement (same code for OG and our exports, report reports/generator/g1-grundgelaende.md):
  plain_green        green / earth tiles of the plain: vegetation or bare cover > .5, rock cover <= .5, more than
                     ROCK_GAP tiles from rock, more than COAST_GAP from the sea, more than RIVER_GAP from RiverGrid
  plain_build_share  share of plain_green tiles with grade <= .24 (grade = max 3x3 half-tile gradient, as the
                     buildings check it, generator_v3.slope_metrics)
  mini_hills         merge-tree summits (minen_f3.MergeTree) with prominence MINI_P0..OG massif minimum (8.80 m) on a
                     green, rock-free summit tile in the plain = grass bumps without a purpose (n2-2 / n2-3)
  hard_edges         4-neighbour texel pairs (material-id resolution, 4 per tile) whose bare (sand + earth) cover jumps
                     by more than EDGE_JUMP; tile_aligned = share of them on a tile border (a staircase: 1.0 = every
                     hard edge on the tile grid, random seams ~.25); per 1000 land tiles
  inland_bare        tiles with bare cover > .5 farther than 12 tiles from the sea, 6 from RiverGrid, 4 from rock,
                     grade < .5, per 1000 land tiles (inland sand dunes / earth patches, n2-1 / n2-4)
"""
import os

import ogdata  # noqa: F401  (python-packages: scipy)
import boden_t1
import numpy as np
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, maximum_filter, binary_dilation)

VERSION = 'g1.3'
VEG = (1, 13, 20, 5, 22, 23, 28, 30)          # grass, dark grass, lavender (+ volcanic grasses)
ROCK = (2, 14, 15, 16, 17, 9, 4, 10)
ROCK_GAP, COAST_GAP, RIVER_GAP = 4, 10, 6
MASSIF_GAP, LOW_REL = 8, 8.
MINI_P0 = 1.5          # m: smaller summits are micro relief (walkable, OG has them everywhere)
OG_MASSIF_P = 8.80     # minen_f3: OG mine body minimum prominence (129 OG mines)
OG_MASSIF_AREA = 214   # minen_f3: OG mine body minimum area (tiles)
MINI_AREA = 9          # tiles: smaller bodies are micro relief
SADDLE_BASE = 6.       # m: key saddle at most this far above the local plain level = a body standing in the plain
EDGE_JUMP = .6


def cover(alpha, ids, res, ids_set):
    """Visible cover of ids_set (lerp-over of the 6 layers) at res x res."""
    a = np.asarray(alpha)
    i = np.asarray(ids)
    a = a[::a.shape[0]//res, ::a.shape[0]//res] if a.shape[0] >= res else a.repeat(res//a.shape[0], 0).repeat(
        res//a.shape[0], 1)
    i = i[::i.shape[0]//res, ::i.shape[0]//res] if i.shape[0] >= res else i.repeat(res//i.shape[0], 0).repeat(
        res//i.shape[0], 1)
    cov = np.zeros(a.shape, np.float32)
    for k in range(6):
        al = ((a >> (5*k)) & 31).astype(np.float32)/31
        cov = cov*(1-al)+np.isin((i >> (5*k)) & 31, ids_set)*al
    return cov


def grade_of(gh):
    gz, gx = np.gradient(gh, .5)
    n = (gh.shape[0]-1)//2
    return maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]


def summits(hc, land):
    import minen_f3
    t = minen_f3.MergeTree(np.where(land, hc, 0.))
    out = []
    for s, sad in t.saddle.items():
        z, x = divmod(s, hc.shape[1])
        out.append((z, x, float(t.h.ravel()[s]-sad), t.area.get(s, 0), float(sad)))
    return out


def plain_base(hc, land, size=41):
    """Local plain level: lowest land height in a size x size window (sea does not count)."""
    from scipy.ndimage import minimum_filter
    return minimum_filter(np.where(land, hc, 1e4), size=size)


def massif_mask(hc, land, sm=None):
    """Real massifs: every body with OG massif prominence AND area, down to 1 m above its key saddle."""
    from scipy.ndimage import label
    sm = summits(hc, land) if sm is None else sm
    m = np.zeros(land.shape, bool)
    for z, x, p, a, sad in sorted(sm, key=lambda s: s[4]):
        if p < OG_MASSIF_P or a < OG_MASSIF_AREA or m[z, x]:
            continue
        lab, _ = label(land & (hc > sad+1.))
        if lab[z, x]:
            m |= lab == lab[z, x]
    return m


def mini_hills(hc, land, d_sea, d_riv, sm=None, massif=None):
    """Elevation bodies below the OG massif minimum that rise from the plain: key saddle within SADDLE_BASE m of
    the local plain level, prominence MINI_P0 .. OG_MASSIF_P (or larger but under OG_MASSIF_AREA tiles), at least
    MINI_AREA tiles, away from the sea and the river (sub-peaks of a massif have their saddle high up: not counted)."""
    sm = summits(hc, land) if sm is None else sm
    base = plain_base(hc, land)
    res = []
    for z, x, p, a, sad in sm:
        if p < MINI_P0 or a < MINI_AREA or d_sea[z, x] <= COAST_GAP or d_riv[z, x] <= 3:
            continue
        if sad-base[z, x] > SADDLE_BASE:
            continue
        if p < OG_MASSIF_P or a < OG_MASSIF_AREA:
            res.append((z, x, p, a))
    return res


def measure(gh, alpha, ids, river=None):
    n = (gh.shape[0]-1)//2
    hc = gh[1::2, 1::2][:n, :n]
    land = hc > .3
    grade = grade_of(gh)
    R = np.asarray(ids).shape[0]
    q = R//n
    veg4 = cover(alpha, ids, R, VEG)
    rock4 = cover(alpha, ids, R, ROCK)
    bare4 = np.clip(1-veg4-rock4, 0, 1)
    veg, rock, bare = (c.reshape(n, q, n, q).mean((1, 3)) for c in (veg4, rock4, bare4))
    rocky = land & (rock > .5)
    d_rock = edt(~rocky) if rocky.any() else np.full(land.shape, 99.)
    d_sea = edt(land)
    if river is not None and np.asarray(river).any():
        d_riv = edt(~np.asarray(river, bool))
    else:
        d_riv = np.full(land.shape, 99.)
    sm = summits(hc, land)
    plain = land & (rock <= .5) & (d_rock > ROCK_GAP) & (d_sea > COAST_GAP) & (d_riv > RIVER_GAP)
    # wide plain: every green / earth tile not next to rock (n2-2: grass flank at the foot of a rock knoll)
    wide = land & (rock <= .5) & (d_rock > 1) & (d_sea > COAST_GAP) & (d_riv > RIVER_GAP)
    # lowland: plain outside massif bodies (more than LOW_REL m above the local plain level or within MASSIF_GAP
    # tiles of a rock face) - the acceptance number of G1 core goal 1 (grass outside massifs, cliffs, valleys)
    low = land & (rock <= .5) & (d_rock > MASSIF_GAP) & (hc-plain_base(hc, land) < LOW_REL) & (d_sea > COAST_GAP) &         (d_riv > RIVER_GAP)
    nl = max(int(land.sum()), 1)
    mh = mini_hills(hc, land, d_sea, d_riv, sm)
    # hard bare-material edges at texel resolution (land texels)
    land4 = land.repeat(q, 0).repeat(q, 1)
    jx = (np.abs(np.diff(bare4, axis=1)) > EDGE_JUMP) & land4[:, 1:] & land4[:, :-1]
    jz = (np.abs(np.diff(bare4, axis=0)) > EDGE_JUMP) & land4[1:] & land4[:-1]
    on_x = (np.arange(R-1) % q) == q-1
    al = int(jx[:, on_x].sum()+jz[on_x, :].sum())
    he = int(jx.sum()+jz.sum())
    inland = land & (d_sea > 12) & (d_riv > 6) & (d_rock > 4) & (grade < .5)
    return dict(
        land_tiles=nl,
        plain_green_tiles=int(plain.sum()),
        lowland_tiles=int(low.sum()),
        lowland_build_share=round(float((grade[low] <= .24).mean()) if low.any() else 0., 4),
        wide_build_share=round(float((grade[wide] <= .24).mean()) if wide.any() else 0., 4),
        wide_steep_per1000=round(1000.*float((wide & (grade > .24)).sum())/nl, 2),
        plain_build_share=round(float((grade[plain] <= .24).mean()) if plain.any() else 0., 4),
        plain_steep_per1000=round(1000.*float((plain & (grade > .24)).sum())/nl, 2),
        plain_grade_p90=round(float(np.percentile(grade[plain], 90)) if plain.any() else 0., 3),
        mini_hills=len(mh),
        mini_hills_per100k=round(1e5*len(mh)/nl, 2),
        mini_hill_list=[(int(z), int(x), round(p, 2), int(a)) for z, x, p, a in sorted(mh, key=lambda s: -s[2])[:12]],
        hard_edges_per1000=round(1000.*he/nl, 2),
        hard_edges_tile_aligned=round(al/max(he, 1), 3),
        inland_bare_per1000=round(1000.*float((inland & (bare > .5)).sum())/nl, 2),
        bare_share_land=round(float(bare[land].mean()), 4))


def load_export(a7m):
    from pathlib import Path
    import generator_v3 as g3
    from annoscene import _dds_u4
    a7m = Path(a7m)
    game, _ = g3._load_a7m(a7m)
    gh, area, water, river = g3.island_fields(game)
    m = a7m.parent/'_gamedata'/a7m.stem/'materialmaps'/'0'
    return gh, np.array(_dds_u4(m/'matalpha.dds')), np.array(_dds_u4(m/'matid.dds')), river


def load_og(name):
    I = ogdata.Island(name)
    A, D = I.mats()
    return I.gh.astype(float), np.array(A), np.array(D), I.river


if __name__ == '__main__':
    import json
    import sys
    for a in sys.argv[1:]:
        f = load_og(a) if not a.endswith('.a7m') else load_export(a)
        r = measure(*f)
        print(json.dumps(dict(src=a, **r)), flush=True)


# ------------------------------------------------------------------ G1 fix 1: material mip levels (root of n2-1 / n2-4)
# The in-game ground at normal camera distance is baked from the lower material levels (materialmaps/1..3 and the
# rd3d MaterialAlphas2 / MaterialIDs2 = level 3).  build_sinus_viridis_16.downsample averaged the RAW layer alphas
# per material (ignoring that upper layers cover lower ones), kept the 6 largest raw sums and re-sorted them by a
# global rank: a 2 x 2 block whose stack was sand-over-grass became grass-over-sand, whole blocks flipped between
# sand and grass -> tile-sized sand / earth / grass patches with staircase edges that level 0 does not have.
# Measured (tools/g1_metrics.py levels): OG XL04 level 1 differs from its level 0 by .025 visible green per tile,
# ours by .22 (green share .39 -> .59), hard tile jumps 1.7 (OG) vs 15.6 per 1000 land tiles.
# Fix: downsample the VISIBLE cover (lerp-over weights) - average, choose the 6 strongest visible materials per id
# cell, keep them in the OG stacking rank, solve the layer alphas so the lerp-over reproduces the averaged cover.
MIPS_ON = os.environ.get('G1_MIPS_OFF', '') != '1'
# G1 point 4: the after-the-fact clearing steps are OFF in the build (proof that the ground needs them no more):
# zugang_f3 access corridors, konstrukt_a1.edge_fix (steep edge tiles smoothed into plain) and the
# f1_export.prune_mines removals (audit only: what it would remove is recorded, nothing is removed; the mine picker
# takes no reserve windows).  G1_POSTFIX=1 = the F3 / N4 behaviour.
POSTFIX = os.environ.get('G1_POSTFIX', '') == '1'


def _visible(a, i):
    """(rows, cols) packed alpha, ids already at alpha resolution -> (rows, cols, 32) visible weights."""
    a = a.astype(np.int64)
    i = i.astype(np.int64)
    W = np.zeros(a.shape+(32,), np.float32)
    rest = np.ones(a.shape, np.float32)
    for k in range(5, -1, -1):
        al = ((a >> (5*k)) & 31).astype(np.float32)/31
        m = (i >> (5*k)) & 31
        w = al*rest
        for mat in np.unique(m[w > 0]):
            W[..., mat] += np.where(m == mat, w, 0.)
        rest *= 1-al
    return W


def downsample(alpha, ids, rank, band=128):
    """Half-resolution material level that keeps the visible cover (see above).  Same interface as
    build_sinus_viridis_16.downsample: alpha S x S, ids S/2 x S/2 -> alpha S/2 x S/2, ids S/4 x S/4."""
    S = alpha.shape[0]//2
    out_a = np.zeros((S, S), np.uint32)
    out_i = np.zeros((S//2, S//2), np.uint32)
    rank = np.asarray(rank, np.float64)
    sh = (5*np.arange(6)).astype(np.int64)
    for r0 in range(0, S, band):                    # r0..r1: output alpha rows
        r1 = min(S, r0+band)
        a = np.asarray(alpha[2*r0:2*r1])
        i = np.asarray(ids[r0:r1]).repeat(2, 0).repeat(2, 1)
        W = _visible(a, i)
        Wa = W.reshape(r1-r0, 2, S, 2, 32).mean((1, 3))                   # output alpha texels
        Wi = Wa.reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))          # output id cells
        top = np.argsort(-Wi, axis=-1, kind='stable')[..., :6]
        present = np.take_along_axis(Wi, top, -1) > 1e-4
        rk = np.where(present, rank[top], 99.)                           # absent slots on top (alpha 0)
        order = np.argsort(rk, axis=-1, kind='stable')
        top = np.take_along_axis(top, order, -1)
        present = np.take_along_axis(present, order, -1)
        mats = np.where(present, top, 0).astype(np.int64)
        out_i[r0//2:r1//2] = (mats << sh).sum(-1).astype(np.uint32)
        tp = top.repeat(2, 0).repeat(2, 1)
        pp = present.repeat(2, 0).repeat(2, 1)
        ws = np.take_along_axis(Wa, tp, -1)*pp
        tot = ws.sum(-1, keepdims=True)
        first = np.argmax(pp, -1)                                        # bottom present layer carries empty cover
        ws = np.where(tot > 1e-6, ws/np.maximum(tot, 1e-6), np.eye(6, dtype=np.float32)[first])
        rem = np.cumsum(ws, -1)
        al = np.where(rem > 1e-6, ws/np.maximum(rem, 1e-6), 0.)
        q = np.clip(np.rint(al*31), 0, 31).astype(np.int64)*pp
        q[np.arange(q.shape[0])[:, None], np.arange(q.shape[1])[None, :], first] = 31
        out_a[r0:r1] = (q << sh).sum(-1).astype(np.uint32)
    return out_a, out_i


def install_mips():
    """build_sinus_viridis_16.export_materials looks downsample up in its module: point it here (ON by default)."""
    import build_sinus_viridis_16 as bsv16
    if boden_t1.ON:                       # T1: OG coarse levels in the engine's weight model (see boden_t1)
        if bsv16.downsample is not boden_t1.mip:
            bsv16.downsample_legacy = getattr(bsv16, 'downsample_legacy', bsv16.downsample)
            bsv16.downsample = boden_t1.mip
        return 't1'
    if MIPS_ON and not getattr(bsv16.downsample, '_g1', False):
        downsample._g1 = True
        bsv16.downsample_legacy = bsv16.downsample
        bsv16.downsample = downsample
    return MIPS_ON


# ------------------------------------------------------------------ G1 fix 2: the ground relief at construction
# generator_v3.terrain = makro plan relief (target, lipschitz .12 in the plain) + the OG residual of the quilted
# patches.  The residual of a patch is the OG relief minus the OG coarse relief (sigma 10 tiles): a patch cut from an
# OG massif foot, a knoll or a river bank carries bumps of 2-8 m and 3-15 tiles - in our plain they stand as knolls
# without a purpose (n2-3, f1-5) and as short grass slopes > 24 % (n2-2).  Nothing removed them; F3 later carved
# corridors through them and A1 smoothed their edges.  G1 builds the plain right in the first place:
#   1 mini bodies: every elevation body standing in the plain (key saddle near the local plain level) below the OG
#     massif minimum (prominence 8.80 m / 214 tiles, minen_f3) is lowered to its saddle (a trace of KNOLL_KEEP stays);
#   2 plain relief: the low-frequency part (> LF_SIGMA) is slope-limited to PLAIN_G (upper and lower envelope), the
#     fine OG grain (< LF_SIGMA) is amplitude-limited to GRAIN_M - OG plains: 90-97 % of the green tiles <= 24 %.
# Plain weight: outside the plan massif zone (zsd), beyond the coast band (cliff / beach profile stays), soft edges.
GROUND_ON = os.environ.get('G1_GROUND_OFF', '') != '1'
DLC_VERSION = 'vdlc.5'     # vdlc.5: K seam hull fade + linear site pin fall-off; vdlc.4: larger caldera bay with cone ring (VM / VS, cal4); vdlc.3: K seam foothill ramp floor; vdlc.2: lava, ash
DLC_ON = os.environ.get('VDLC_OFF') != '1' and os.environ.get('N4_DLC_OFF') != '1'


def ground_for_class(size=None):
    import minen_f3
    return GROUND_ON and (DLC_ON or minen_f3.klass(size) not in minen_f3.DLC_CLASSES)


def latium_sizes():
    """Latium classes on the constructive G1 slot pick: XL / L and (SM, the tester 23.11.) M / S (= SF)."""
    import f1_export
    return ('XL', 'L')+(f1_export.SM if f1_export.SM_ON else ())


def dlc_ground(size=None):
    import minen_f3
    return GROUND_ON and DLC_ON and minen_f3.klass(size) in minen_f3.DLC_CLASSES

# 2c massif foot: the target ramps the slope cap .12 -> .55 over the 10 tiles before the plan zone (generator_v3.target)
# and the quilt puts OG foot relief on it - a 24-55 % green band around every massif (the red arcs of the lowland map,
# lowland build share .93-.96 vs OG .98-1.00).  OG massifs rise from a buildable plain with a short rocky face.  The
# lowest FOOT_REL m above the local plain level (FOOT_WIN window) join the slope-limited plain.
FOOT_ON = os.environ.get('G1_FOOT', '') == '1'
FOOT_REL, FOOT_FADE, FOOT_WIN = 6., 2., 41
PLAIN_G = .15          # m per tile, low-frequency plain slope limit (grade check: <= .24 incl. the grain)
RISER_G = .188          # m per tile, the same limit on the B3 terrace riser cells (plateau_b3 gcap > 0): OG risers are
                       # building land with smoothed grade .16-.24 (B3 step_share >= .034 of the building land on
                       # smoothed grade >= .16).  One plain limit of .15 flattened every riser below .16 (step_share
                       # .013-.016), so terrassen_a2.guarantee cut a staircase into the finished relief afterwards:
                       # lowland -.044 and the straight riser at the Stadtkern pad (XL-0001 1057 steep tiles)
LF_SIGMA = 2.          # half-tiles: low / high frequency split of the plain relief
GRAIN_M = .12          # m: fine OG grain amplitude kept in the plain
GRAIN_RISER = .04      # m: the same on the B3 riser cells (OG risers are smooth: smoothed .16-.24, raw <= .24)
KNOLL_KEEP = .12       # share of a mini body's height above its saddle that stays (no dead-flat discs)
ZONE_IN, ZONE_W = 9., 9.  # plain weight ramps from zsd ZONE_IN-ZONE_W (plain) to ZONE_IN (massif side)
COAST_IN, COAST_W = 7., 8.  # and from the coast band COAST_IN to COAST_IN+COAST_W tiles inland
FLOOR_FADE = 2.             # m of boundary floor (generator_v3.target) over which the plain weight goes to 0
FOOT_GCAP = (0., 8., .55)  # generator_v3.target: slope cap ramps .12 -> FOOT_GCAP[2] from zsd FOOT_GCAP[0] over [1] tiles
if os.environ.get('G1_TUNE'):  # research only: JSON overrides of the constants above
    import json as _json
    globals().update({k: (tuple(v) if isinstance(v, list) else v) for k, v in _json.loads(os.environ['G1_TUNE']).items()
                      if k.isupper()})


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def _reconstruct(marker, mask_f):
    """Grey reconstruction by dilation of marker under mask_f (8-neighbour)."""
    from scipy.ndimage import grey_dilation
    r = np.minimum(marker, mask_f)
    for _ in range(4000):
        nr = np.minimum(grey_dilation(r, size=(3, 3)), mask_f)
        if np.array_equal(nr, r):
            break
        r = nr
    return r


def lower_mini_bodies(hc, land, wp):
    """Tile heights -> (new heights, info): mini bodies in the plain lowered to their saddle (see above)."""
    from scipy.ndimage import label
    f = np.where(land, hc, 0.)
    r = _reconstruct(f-OG_MASSIF_P, f)         # every body loses up to OG_MASSIF_P from its top
    dome = f-r
    lab, nlab = label(dome > .05, structure=np.ones((3, 3)))
    if not nlab:
        return hc, dict(bodies=0)
    idx = np.arange(1, nlab+1)
    from scipy.ndimage import maximum as lmax, sum as lsum, mean as lmean
    top = np.asarray(lmax(dome, lab, idx))
    area = np.asarray(lsum(np.ones_like(dome), lab, idx))
    wmean = np.asarray(lmean(wp, lab, idx))
    small = (top < OG_MASSIF_P-.05) & (top >= .6) & (wmean > .5)     # a full 8.8 m dome = real massif top
    sel = np.zeros(nlab+1, bool)
    sel[1:] = small
    m = sel[lab]
    new = np.where(m, r+KNOLL_KEEP*dome, hc)
    return new, dict(bodies=int(small.sum()), tiles=int(m.sum()),
                     top_m=sorted([round(float(t), 2) for t in top[small]], reverse=True)[:12])


def plain_weight(tg, shape):
    """Tile grid plain weight 0..1 (plan zone signed distance zsd < 0 outside the massifs, coast distance)."""
    zsd, coast = np.asarray(tg['zsd'], float), np.asarray(tg['coast'], float)
    w = _smooth((ZONE_IN-zsd)/ZONE_W)*_smooth((coast-COAST_IN)/COAST_W)
    if tg.get('floor') is not None:       # a fixed boundary ramp (generator_v3.target floor) is not plain
        w = w*(1-_smooth(np.asarray(tg['floor'], float)/FLOOR_FADE))
    return w[:shape[0], :shape[1]]


def _up(t, n2):
    from scipy.ndimage import map_coordinates
    zz = np.arange(n2)/2-.5
    return map_coordinates(t, np.meshgrid(zz, zz, indexing='ij'), order=1, mode='nearest')


def ground(out, tg, b3_gcap=None):
    """Construction stage (generator_v3.terrain right after the quilt compose): mini bodies + plain relief."""
    import island_v16 as iv
    if not ground_for_class():
        return dict(on=False)
    h = out['h']
    n2 = h.shape[0]
    n = (n2-1)//2
    hc = h[1::2, 1::2][:n, :n].copy()
    land = hc > .3
    wp = plain_weight(tg, hc.shape)*land
    before = _plain_stats(h, wp)
    # 1 mini bodies (tile grid -> smooth half-tile delta)
    new, info = lower_mini_bodies(hc, land, wp)
    dt = gf(new-hc, .7)
    h = h+_up(dt, n2)
    # 2 plain relief: low frequency slope-limited, fine grain amplitude-limited
    if FOOT_ON:                                   # the lowest FOOT_REL m of every rise belong to the plain too
        hc1 = h[1::2, 1::2][:n, :n]
        rel = hc1-plain_base(hc1, land, FOOT_WIN)
        coastw = _smooth((np.asarray(tg['coast'], float)[:n, :n]-COAST_IN)/COAST_W)
        foot = _smooth((FOOT_REL-rel)/FOOT_FADE)*coastw*land
        info['foot_tiles'] = int(((foot > .5) & (wp <= .5)).sum())
        wp = np.maximum(wp, foot)
    W = _up(wp, n2)
    lf = gf(h, LF_SIGMA)
    hf = h-lf
    mask = W > .02
    g = PLAIN_G*.5                                # per half-tile step
    if b3_gcap is not None and RISER_G > PLAIN_G:  # B3 riser cells: riser grade (smooth weight, no cell edge)
        rw = np.clip(gf((np.asarray(b3_gcap, float)[:n, :n] > 0).astype(float), 2.)*2, 0, 1)
        g = (PLAIN_G+(RISER_G-PLAIN_G)*_up(rw, n2))*.5
    gm = GRAIN_M
    if b3_gcap is not None and GRAIN_RISER < GRAIN_M:
        gm = GRAIN_M+(GRAIN_RISER-GRAIN_M)*_up(np.clip(gf((np.asarray(b3_gcap, float)[:n, :n] > 0).astype(float), 2.)*2, 0, 1), n2)
    grain = np.clip(hf, -gm, gm)
    # Limit the grain and underlying terrace together. Adding native grain after
    # the envelope can put an otherwise walkable riser above the building grade.
    fine = lf+grain
    lo = iv.lipschitz(fine, mask, g)
    lim = -iv.lipschitz(-lo, mask, g)
    h2 = h+(lim-h)*W
    land2 = _up(land.astype(float), n2) > .5
    out['h'] = np.where(land2 & (h > .3), np.maximum(h2, .31), h)    # never move the shoreline
    if 'area' in out and 'rockw' in out:
        # The quilt can copy a source AreaID for a rock face onto a grassy
        # part of the destination plain whose relief was just rebuilt.
        plain = land & (wp > .99) & (np.asarray(tg['zsd'])[:n, :n] <= 0)
        grade = grade_of(out['h'])
        build = plain & (grade <= .24) & (out['rockw'][:n, :n] < .35)
        out['area'][:n, :n][build] = 8193
    after = _plain_stats(out['h'], wp)
    return dict(on=True, version=VERSION, mini=info, plain_before=before, plain_after=after)


def _plain_stats(h, wp):
    g = grade_of(h)
    m = wp > .5
    if not m.any():
        return {}
    return dict(tiles=int(m.sum()), build_share=round(float((g[m] <= .24).mean()), 4),
                p90=round(float(np.percentile(g[m], 90)), 3))


def trace(out, tag):
    """G1_TRACE=1: plain / knoll numbers after each terrain step (attribution of steep grass, research only)."""
    if os.environ.get('G1_TRACE') != '1':
        return
    import json
    if os.environ.get('G1_TRACE_DUMP'):          # research: heights + slot sites per stage
        import pickle
        pickle.dump(dict(h=out['h'].astype(np.float32), sites=[(s['kind'], s['pos']) for s in out.get('og_slot_sites', [])],
                         rd=out['river_dist'].astype(np.float32) if 'river_dist' in out else None),
                    open(os.path.join(os.environ['G1_TRACE_DUMP'], 'tr-%s.pkl' % tag), 'wb'))
    h = out['h']
    n = (h.shape[0]-1)//2
    riv = out['river_dist'][1::2, 1::2][:n, :n] < 2.6 if 'river_dist' in out else None
    r = measure(h, out['alpha'], out['ids'], riv)
    acc = {}
    if out.get('og_slot_sites'):
        import f1_export
        import minen_f3
        import plateau_b3 as B3
        hh = np.rint(h*128)/128
        area = B3.site_patch(out, B3.build_area(hh, out['area'], out['river_dist']))
        river = minen_f3.export_river(out, hh[1::2, 1::2][:n, :n])
        for kind in ('river', 'mine'):
            w = f1_export.slot_access(hh, area, river, [s['pos'] for s in out['og_slot_sites'] if s['kind'] == kind])
            acc[kind] = [(int(s['pos'][0]), int(s['pos'][2]), ww) for s, ww in
                         zip([s for s in out['og_slot_sites'] if s['kind'] == kind], w) if ww < 3]
        ms = [s['pos'] for s in out['og_slot_sites'] if s['kind'] == 'mine']
        if ms:
            vals, _, _ = f1_export.mine_geometry(hh[1::2, 1::2], area, ms, os.environ.get('A1_SIZE'))
            acc['relief'] = sorted((round(v['relief'], 2), round(v['peak'], 2), int(p[0]), int(p[2]))
                                   for p, v in zip(ms, vals))[:3]
    print('g1 trace', tag, json.dumps({k: r[k] for k in ('lowland_build_share', 'plain_build_share', 'plain_steep_per1000',
                                                          'mini_hills', 'mini_hill_list')}), 'access<3', acc,
          'steep_zsd', _steep_zsd(out, riv), flush=True)


def _steep_zsd(out, riv):
    """Research (G1_TRACE): steep lowland tiles by plan-zone signed distance (massif foot band attribution)."""
    if out.get('tg') is None:
        return None
    h = out['h']
    n = (h.shape[0]-1)//2
    hc = h[1::2, 1::2][:n, :n]
    land = hc > .3
    R = np.asarray(out['ids']).shape[0]
    q = R//n
    rock = cover(out['alpha'], out['ids'], R, ROCK).reshape(n, q, n, q).mean((1, 3))
    d_rock = edt(~(land & (rock > .5)))
    d_riv = edt(~riv) if riv is not None and riv.any() else np.full(land.shape, 99.)
    low = land & (rock <= .5) & (d_rock > MASSIF_GAP) & (hc-plain_base(hc, land) < LOW_REL) & (edt(land) > COAST_GAP) \
        & (d_riv > RIVER_GAP)
    st = low & (grade_of(h) > .24)
    zsd = np.asarray(out['tg']['zsd'], float)[:n, :n]
    b = (-99, -16, -10, -6, -3, 0, 99)
    return [int((st & (zsd >= b[i]) & (zsd < b[i+1])).sum()) for i in range(len(b)-1)]+[int(st.sum()), int(low.sum())]


# ------------------------------------------------------------------ G1 fix 3: the ground material follows the slope
# OG islands paint the 24 % building limit into the ground: green cover per tile .50-.74 up to 24 %, then a step to
# .29-.37 with rock .25-.32 (sand 7 .2, rock 15 .15, rock 17 .1 on 24-70 % slopes, XL01 / L01).  Ours (N2 test
# islands): .41 green / .15 rock on 24-32 % - the quilt hands out the materials of the OG patch, the heights are
# edited afterwards (rivers, coast, slots, terraces), so grass lay on slopes nobody can build on (n2-2, n2-3:
# "Bauflaeche blockiert" on green ground).  The last material step of the build now derives the green limit from the
# final export heights at full material resolution with a noisy soft band (no tile edges): green above the OG cover
# of its slope class turns into the OG scree mix.
SLOPE_MAT_ON = os.environ.get('G1_SLOPE_MAT_OFF', '') != '1'
VMAX_FLAT, VMAX_STEEP = .62, .31     # green cover limit below / above the building slope
G0, GW = .225, .05                   # soft band start / width (grade)
SCREE = ((7, .3), (15, .4), (17, .3))
GRADE_NOISE = .025


def _w32(idw, alw):
    """id words (c,), alpha words (c, 4) -> visible weights (c, 4, 32)."""
    idw = idw.astype(np.int64)
    alw = alw.astype(np.int64)
    c = len(idw)
    W = np.zeros((c, 4, 32), np.float32)
    rest = np.ones((c, 4), np.float32)
    r = np.arange(c)[:, None].repeat(4, 1)
    t = np.arange(4)[None, :].repeat(c, 0)
    for k in range(5, -1, -1):
        al = ((alw >> (5*k)) & 31).astype(np.float32)/31
        m = ((idw >> (5*k)) & 31)[:, None].repeat(4, 1)
        np.add.at(W, (r, t, m), al*rest)
        rest *= 1-al
    return W


def _encode(Wb, rank):
    """(c, 4, 32) weights -> id words (c,), alpha words (c, 4): six strongest, OG stacking rank, lerp-over alphas."""
    sh = (5*np.arange(6)).astype(np.int64)
    S = Wb.sum(1)
    top = np.argsort(-S, axis=1, kind='stable')[:, :6]
    present = np.take_along_axis(S, top, 1) > 1e-4
    rk = np.where(present, rank[top], 99.)
    order = np.argsort(rk, axis=1, kind='stable')
    top = np.take_along_axis(top, order, 1)
    present = np.take_along_axis(present, order, 1)
    ids = (np.where(present, top, 0).astype(np.int64) << sh).sum(1)
    ws = np.take_along_axis(Wb, top[:, None, :].repeat(4, 1), 2)*present[:, None, :]
    tot = ws.sum(2, keepdims=True)
    first = np.argmax(present, 1)
    eye = np.eye(6, dtype=np.float32)[first][:, None, :].repeat(4, 1)
    ws = np.where(tot > 1e-6, ws/np.maximum(tot, 1e-6), eye)
    rem = np.cumsum(ws, 2)
    al = np.where(rem > 1e-6, ws/np.maximum(rem, 1e-6), 0.)
    q = np.clip(np.rint(al*31), 0, 31).astype(np.int64)*present[:, None, :]
    q[np.arange(len(q))[:, None], np.arange(4)[None, :], first[:, None].repeat(4, 1)] = 31
    return ids, (q << sh).sum(2)


def slope_materials(d, rank, seed=0, chunk=150000, scree=SCREE, active=None, vegetation=VEG):
    """Build stage, after the last height edit (build_sinus_viridis_16 before export_materials): green cover above
    the OG limit of the final slope becomes OG scree.  Returns changed id cells."""
    from scipy.ndimage import zoom
    if not SLOPE_MAT_ON:
        return 0
    ids, alpha = d['ids'], d['alpha']
    S = ids.shape[0]
    h = np.rint(np.asarray(d['h'])*128)/128
    n = (h.shape[0]-1)//2
    f = S//n
    g = zoom(grade_of(h), f, order=1)[:S, :S]
    hq = zoom(h[1::2, 1::2][:n, :n], f, order=1)[:S, :S]
    rng = np.random.default_rng([int(seed), 117])
    nz = gf(rng.standard_normal((S, S)).astype(np.float32), 1.6)
    nz /= nz.std()+1e-9
    geff = g+GRADE_NOISE*nz
    vmax = VMAX_FLAT-(VMAX_FLAT-VMAX_STEEP)*_smooth((geff-G0)/GW)
    select = (hq > .3) & (geff > G0)
    if active is not None:
        select &= active
    cand = np.flatnonzero(select.ravel())
    veg = np.zeros(32, bool)
    veg[list(vegetation)] = True
    rank = np.asarray(rank, np.float64)
    changed = 0
    if boden_t1.ON:
        return _slope_materials_t1(ids, alpha, S, cand, vmax, veg, rank, chunk, scree)
    for c0 in range(0, len(cand), chunk):
        c = cand[c0:c0+chunk]
        ci, cj = np.divmod(c, S)
        ti = (2*ci[:, None]+np.array([0, 0, 1, 1]))
        tj = (2*cj[:, None]+np.array([0, 1, 0, 1]))
        W = _w32(ids[ci, cj], alpha[ti, tj])
        V = W[..., veg].sum(2)
        lim = vmax[ci, cj][:, None]
        ex = np.maximum(V-lim, 0.)
        hit = (ex > .02).any(1)
        if not hit.any():
            continue
        W, V, ex = W[hit], V[hit], ex[hit]
        ci, cj, ti, tj = ci[hit], cj[hit], ti[hit], tj[hit]
        keep = np.where(V > 1e-6, (V-ex)/np.maximum(V, 1e-6), 1.)
        W[..., veg] *= keep[..., None]
        for mat, share in scree:
            W[..., mat] += ex*share
        nid, nal = _encode(W, rank)
        ids[ci, cj] = nid.astype(ids.dtype)
        alpha[ti, tj] = nal.astype(alpha.dtype)
        changed += int(hit.sum())
    return changed


def _slope_materials_t1(ids, alpha, S, cand, vmax, veg, rank, chunk, scree):
    """T1: the same green limit in the engine's weight model (boden_t1): material shares = alpha / sum(alpha).
    G1 read the cell as a lerp-over stack and re-encoded it with the bottom layer at 31 - in the game the bottom
    material (sand / earth) then dominated exactly the edited cells: tile patches with staircase edges.  Now the
    excess green of every texel moves to the OG scree mix continuously (no per-cell cut), the cell keeps its slot
    order and every texel its raw alpha sum, so the edit fades into the untouched neighbours."""
    changed = 0
    for c0 in range(0, len(cand), chunk):
        c = cand[c0:c0+chunk]
        ci, cj = np.divmod(c, S)
        ti = (2*ci[:, None]+np.array([0, 0, 1, 1]))
        tj = (2*cj[:, None]+np.array([0, 1, 0, 1]))
        R = boden_t1.raw32(alpha[ti, tj], np.asarray(ids[ci, cj])[:, None].repeat(4, 1))
        Ssum = R.sum(2)
        W = R/np.maximum(Ssum[..., None], 1e-6)
        V = W[..., veg].sum(2)
        ex = np.maximum(V-vmax[ci, cj][:, None], 0.)
        hit = (ex > .5/31).any(1)                     # below half an alpha step nothing would change
        if not hit.any():
            continue
        W, V, ex, Ssum = W[hit], V[hit], ex[hit], Ssum[hit]
        ci, cj, ti, tj = ci[hit], cj[hit], ti[hit], tj[hit]
        keep = np.where(V > 1e-6, (V-ex)/np.maximum(V, 1e-6), 1.)
        W[..., veg] *= keep[..., None]
        for mat, share in scree:
            W[..., mat] += ex*share
        nid, nal = boden_t1.encode_cells(ids[ci, cj], W, Ssum, rank)
        ids[ci, cj] = nid.astype(ids.dtype)
        alpha[ti, tj] = nal.astype(alpha.dtype)
        changed += int(hit.sum())
    return changed


# ------------------------------------------------------------------ G1 fix 2b: knolls cut off by the river valley
# G1_TRACE on L-0001: the f1-5 knoll (5.9-6.9 m, ~500 tiles at tile 282 / 318, F3 report) is NOT in the quilted
# ground - it appears in generator_v3.carve_lines: the valley cuts a massif spur off and leaves it standing between
# river and plain.  Part of building the valley: every body the carve separated (key saddle near the local plain
# level, below the OG massif minimum, away from the coast band and the spring heads) goes down to its saddle.
SPRING_KEEP = 16.      # tiles around a river head (F1 spring windows need their massif)

# ------------------------------------------------------------------ G1 fix 2d: the river valley in the plain
# generator_v3.carve_lines clipped the ground to the valley profile up to rr 16 and blended back to the untouched
# ground over 4 width units: in a plain 4-8 m above the water that is a 1:1 grass wall on both banks (n2-1, n2-4:
# the river in a gorge, F3 had to cut ramps to 5 of 12 L-0001 river slots).  OG plain rivers lie in wide shallow
# valleys.  In the plain (plain_weight) the valley side now keeps rising at VALLEY_G m per tile from rr 6 until it
# meets the ground (fade out only at the 32-40 tile search radius); massif and coast keep the V3 / F1 carve.
VALLEY_ON = os.environ.get('G1_VALLEY_OFF', '') != '1' and GROUND_ON
VALLEY_G = .17
# G1 fix run 3 (XL-0008: all 13 river slots below access width 3 in every pick round): the channel lip to rr 6 kept
# the V3 bank profile (~.3 m per tile) and the .17 m/tile side plus the OG grain gave 35-40 % tiles > 24 % (3x3
# max grade) out to rr 20 - a steep rim along the whole river, the valley floor reached the plain only through
# passes narrower than the OG access width.  In the plain the gentle side now starts at the channel lip (rr
# BANK_R) and rises VALLEY_BANK_G m per tile (headroom under the 24 % building slope for the grain).
BANK_ON = os.environ.get('G1_BANK', '1') == '1'
BANK_R = 3.
VALLEY_BANK_G = .13
# G1b (L-0001 trace: carve cost .017 of the lowland, the largest single step): the valley side above was built per
# cell from the NEAREST river point (its water level and width) and cut back to the untouched ground at rt 32-40.
# Where the nearest point jumps (inside of a bend, between two rivers, at a tributary) or the plain lies more than
# ~4.5 m above the bank at rt 32, the side had a crease: 703 new steep cells 5-25 tiles from the water, median
# grade .44, in otherwise flat plain.  Now the side is ONE continuous envelope: the bank profile (rr < BANK_R) rises
# at VALLEY_BANK_G m per tile in every direction (lower envelope of cones, island_v16.lipschitz) until it meets the
# ground, the fill under the bank falls the same way - no seam, no cut-off ring.  G1B_VALLEY_CONE=0 = G1 side.
VALLEY_CONE = os.environ.get('G1B_VALLEY_CONE', '0') == '1'   # OFF: open problem, see report g1b (XL bankless / dams)


def _cone_side(h, upper, lower, rr):
    """(cut, fill) envelopes of the bank profile on the half-tile grid, slope VALLEY_BANK_G m per tile."""
    import island_v16 as iv
    bank = rr < BANK_R
    if not bank.any():
        return np.full(h.shape, np.inf), np.full(h.shape, -np.inf)
    zs, xs = np.nonzero(h > -1.)                 # the whole land: the side ends where it meets the ground
    z0, z1, x0, x1 = zs.min(), zs.max()+1, xs.min(), xs.max()+1
    sl = (slice(z0, z1), slice(x0, x1))
    g = VALLEY_BANK_G*.5                         # per half-tile cell
    every = np.ones(bank[sl].shape, bool)
    up = iv.lipschitz(np.where(bank[sl], upper[sl], np.inf), every, g)
    lo = -iv.lipschitz(np.where(bank[sl], -lower[sl], np.inf), every, g)
    U = np.full(h.shape, np.inf)
    L = np.full(h.shape, -np.inf)
    U[sl], L[sl] = up, lo
    return U, L


def valley_side(out, h, newh, blend, upper, lower, wl, rr, rt, k):
    import rivers_v16 as rv
    if not ground_for_class():
        return newh*(1-blend)+h*blend
    n2 = h.shape[0]
    wpl = _up(plain_weight(out['tg'], (n2//2, n2//2)), n2)[:n2, :n2]
    if BANK_ON:
        ub = wl+float(np.interp(BANK_R, rv.PROF_R, rv.PROF_H))+.22*(BANK_R-2.5)
        up_new = np.where(rr < BANK_R, upper, ub+VALLEY_BANK_G*np.maximum(rt-BANK_R*k, 0))
    else:
        u6 = wl+float(np.interp(6., rv.PROF_R, rv.PROF_H))+.22*3.5
        up_new = np.where(rr < 6, upper, u6+VALLEY_G*np.maximum(rt-6*k, 0))
    if VALLEY_CONE and BANK_ON:
        # cone seeds = the bank top of every channel cell (its own water level + the profile at BANK_R), not the
        # channel profile itself: seeds on the bed (below the water) cut the bank below the water (XL-0008 v0
        # river_bankless_share .106 > .063)
        U, L = _cone_side(h, np.broadcast_to(ub, h.shape), lower, rr)
        # bank guard: a cone from a DOWNSTREAM bank undercuts the bank where the river falls faster than
        # VALLEY_BANK_G (terrace steps, rapids: XL-0008 v0 river_bankless_share .103); near its own channel the
        # side never lies below the local bank top falling at 1.5 x VALLEY_BANK_G (continuous, < 24 %)
        guard = np.where(rt < 99., ub-1.5*VALLEY_BANK_G*np.maximum(rt-BANK_R*k, 0), -np.inf)
        U = np.maximum(U, guard)
        # bank fill: next to the channel the floor stays the G1 one from the nearest river point (rr < 11: low
        # ground beside the water is lifted to the bank profile).  The cone floor alone fell .13 m/tile from the
        # channel edge and left the banks of low OG floodplains under the water (XL-0008 bankless .103)
        L = np.maximum(L, lower)
        g_new = np.minimum(np.maximum(h, L), U)
        g_new = np.where(rr < BANK_R, np.clip(h, lower, upper), g_new)
    else:
        g_new = np.clip(h, lower, up_new)
        b_new = _smooth((rt-32.)/8.)
        g_new = g_new*(1-b_new)+h*b_new
    g_old = newh*(1-blend)+h*blend
    res = wpl*g_new+(1-wpl)*g_old
    near = rt < 40
    if os.environ.get('G1_TRACE_DUMP'):          # research: the parts of the valley side blend
        import pickle
        pickle.dump(dict(wpl=wpl.astype(np.float32), g_new=g_new.astype(np.float32), g_old=g_old.astype(np.float32),
                         rt=np.asarray(rt, np.float32), h=h.astype(np.float32)),
                    open(os.path.join(os.environ['G1_TRACE_DUMP'], 'vs-%d.pkl' % len(os.listdir(os.environ['G1_TRACE_DUMP']))), 'wb'))
    print('g1 valley side', dict(wpl_near=round(float(wpl[near].mean()), 3), lowered_cells=int((res < g_old-.05).sum()),
                                 max_dz=round(float((g_old-res).max()), 2)), flush=True)
    return res


def valley_knolls(out):
    if not ground_for_class():
        return dict(on=False)
    from scipy.ndimage import label
    h = out['h']
    n2 = h.shape[0]
    n = (n2-1)//2
    hc = h[1::2, 1::2][:n, :n].copy()
    land = hc > .3
    d_sea = edt(land)
    base = plain_base(hc, land)
    keep = np.zeros(land.shape, bool)
    zz, xx = np.mgrid[:n, :n]+.5
    for p in out.get('river_paths') or []:
        x, z = float(p[0][0]), float(p[0][1])
        keep |= np.hypot(xx-x, zz-z) < SPRING_KEEP
    rd = out.get('river_dist')
    chan = (rd[1::2, 1::2][:n, :n] < 3.) if rd is not None else np.zeros(land.shape, bool)
    new = hc.copy()
    done = []
    for z, x, p, a, sad in sorted(summits(hc, land), key=lambda s: -s[2]):
        if p < MINI_P0 or p >= OG_MASSIF_P or a < MINI_AREA or d_sea[z, x] <= COAST_GAP:
            continue
        if sad-base[z, x] > SADDLE_BASE or keep[z, x]:
            continue
        lab, _ = label(land & (new > sad+.01))
        if not lab[z, x]:
            continue
        body = (lab == lab[z, x]) & ~chan
        if body.sum() > 4*OG_MASSIF_AREA or (body & keep).any():
            continue
        new = np.where(body, sad+KNOLL_KEEP*(new-sad), new)
        done.append((int(z), int(x), round(p, 2), int(body.sum())))
    if done:
        out['h'] = h+_up(gf(new-hc, .7), n2)
    return dict(on=True, knolls=done)


# ------------------------------------------------------------------ G1 fix 2e: the lowland rule at the end of the relief
# The relief steps after the slot transplant (optik_r1 river finishing, B3 shave / A2 terraces) re-steepen parts of
# the plain the construction made buildable (G1_TRACE L-0001: lowland .96 at the transplant -> .93 after the shave).
# The same plain rule as in ground() closes the relief stage: the lowland (the lowest LOW_REL m above the local plain
# level, not the river channel, not the coast band, not the OG slot window cores) keeps a slope <= LOWLAND_G.
# Global, the same everywhere - no corridor, no slot flattening (the slot cores are left exactly as pasted).
# Tested (L-0001 terrain stage): lowland .936 -> .961, 2 of 3 narrow mines open, river slots unchanged, but the B3
# pre-gate loses plateau_steps (the terraces the B3 / A2 gate demands) -> OFF by default, G1_LOWLAND=1 = on.
LOWLAND_ON = os.environ.get('G1_LOWLAND', '') == '1' and GROUND_ON
LOWLAND_G = .19
SITE_CORE = {'mine': 9., 'river': 8.}


def lowland(out):
    import island_v16 as iv
    import minen_f3
    if not LOWLAND_ON or minen_f3.klass(None) in minen_f3.DLC_CLASSES or out.get('tg') is None:
        return dict(on=False)
    h = out['h']
    n2 = h.shape[0]
    n = (n2-1)//2
    hc = h[1::2, 1::2][:n, :n]
    land = hc > .3
    rel = hc-plain_base(hc, land)
    coast = np.asarray(out['tg']['coast'], float)[:n, :n]
    w = _smooth((LOW_REL-1.-rel)/2.)*_smooth((coast-COAST_IN)/COAST_W)*land
    rd = out.get('river_dist')
    if rd is not None:
        w = w*_smooth((rd[1::2, 1::2][:n, :n]-3.)/3.)
    zz, xx = np.mgrid[:n, :n]+.5
    for s in out.get('og_slot_sites', []):
        c = SITE_CORE.get(s['kind'], 9.)
        w = w*_smooth((np.hypot(xx-s['pos'][0], zz-s['pos'][2])-c)/3.)
    before = float((grade_of(h)[w > .5] <= .24).mean()) if (w > .5).any() else 0.
    W = _up(w, n2)
    lf = gf(h, LF_SIGMA)
    hf = h-lf
    mask = W > .02
    g = LOWLAND_G*.5
    lo = iv.lipschitz(lf, mask, g)
    up = -iv.lipschitz(-lo, mask, g)
    lim = np.where(mask, up, lf)
    grain = np.clip(hf, -GRAIN_M, GRAIN_M)
    h2 = lf+(lim-lf)*W+hf+(grain-hf)*W
    out['h'] = np.where(h > .3, np.maximum(h2, .31), h)
    after = float((grade_of(out['h'])[w > .5] <= .24).mean()) if (w > .5).any() else 0.
    return dict(on=True, tiles=int((w > .5).sum()), build_before=round(before, 4), build_after=round(after, 4))


# ------------------------------------------------------------------ G1 fix 4: river slots only where the plain is
# G1_TRACE L-0001 (carving off): 5 of 12 river slots without access width 3 - all on the reach where the river cuts
# between the southern massif and a rock ridge (access map work/g1/prev/acc-l1-a.png): 60-80 % of the ring 5-16
# tiles around each slot is steeper than 24 %.  generator_v3.river_point_ok only looks at the banks 9-15 tiles out
# (gorge test) and the relaxed slot levels (slots_r3b P_ALLOWED False) ignore even that.  OG: every river slot reaches
# the building land with width >= 3.  So a river slot stretch now needs the walkable main land (grade <= .24, opened
# with the OG access width, river bed passable like minen_f3.walkable) within PLAIN_REACH tiles - at the strict slot
# levels, before any slot exists.  GUI run r4 (every level, river bed not passable): rivers split the plain, a whole
# river lost its slots, L-0001 got 7-11 of 12 river sites in 24 attempts -> no variant reached the gate.  The relaxed
# levels (slots_r3b P_ALLOWED False) now drop the rule like the bank-ring test; the F3 access gate decides there.
RIVER_PLAIN_ON = os.environ.get('G1_RIVER_PLAIN', '1') == '1' and GROUND_ON
PLAIN_REACH = 14.


def river_plain_ok(out):
    """Distance (tiles) to the walkable main land of the constructed relief, or None.  Evaluated per slot level on
    the CURRENT river path (plain_mask): quelle_f1 / optik re-sample the path heads after the carve."""
    import minen_f3
    if not RIVER_PLAIN_ON or not ground_for_class():
        return None
    h = out['h']
    n = (h.shape[0]-1)//2
    hc = h[1::2, 1::2][:n, :n]
    riv = np.zeros((n, n), bool)               # roads cross the river (bridge / ford) - the minen_f3.walkable rule
    for P in out['river_paths']:
        xi = np.clip(P[:, 0].astype(int), 0, n-1)
        zi = np.clip(P[:, 1].astype(int), 0, n-1)
        riv[zi, xi] = True
    riv = binary_dilation(riv, iterations=3)
    area = out.get('area')
    if area is None:
        area = np.full(hc.shape, 8193, dtype=np.uint16)
    walk = minen_f3.walkable(hc, grade_of(h), area[:n, :n], riv)
    main = minen_f3.main_land(walk, minen_f3.limits()['width']) & ~riv
    return edt(~main)


def plain_mask(out, P):
    """Per path point: the 17-point stretch around it stays within PLAIN_REACH tiles of the walkable plain."""
    from scipy.ndimage import map_coordinates
    d = out.get('g1_plain_dist')
    if d is None:
        return None
    v = map_coordinates(d, [P[:, 1]-.5, P[:, 0]-.5], order=1, mode='nearest')
    return np.convolve(~(v <= PLAIN_REACH), np.ones(17), mode='same') == 0


# ------------------------------------------------------------------ G1 fix 7: mine windows chosen compliant at the pick
# With the post-hoc steps off (no F3 reserve windows, no f1_export prune, no access carving) the A1 picker set OG mine
# windows that only fit after the fact: f1_mine_relief 1-9, f3_mine_access 1-9 per island (G1 r5).  The picker now
# measures native access on the composed banks during A1 selection. The full trial set is
# then checked for own massif, relief, flank grouping and access before the export.
MINE_PICK_ON = os.environ.get('G1_MINE_PICK', '1') == '1' and GROUND_ON
MINE_PROBE_LIMIT = 84
# G1b (tester 21.11., root 3): an OG mine window is only taken where the composed terrain gives it its OWN mountain
# (minen_f3 merge-tree body >= the OG minimum: prominence 8.8 m, summit 13.88 m, 214 tiles), F1 relief with the
# probe margin and natural access >= the OG width - checked per window BEFORE it enters the arrangement, from the
# first round on (G1: only access, and only in the repeat rounds after an unfit set).  G1B_MINE_OWN=0 = G1 behaviour.
MINE_OWN_ON = os.environ.get('G1B_MINE_OWN', '1') == '1'
MINE_OWN_LIMIT = 160    # probes per arrangement with the own-body check (each ~1 s: paste, access, merge tree)
_MINE_CACHE = {}
MINE_STATS = {}     # G1b: window probe outcomes per pick round (reported in the river pick info)
_MINE_BLOCK = set()
_MINE_BAD_FEET = []
CHECK = {'n': 0, 'bad': 0}     # P2a: P2_CHECK=1 window probes compared / differing (allowed_check)


# V-DLC: the per-window own-body probe builds a pure-Python merge tree over the whole map. On the 768-tile
# continent that is several seconds per candidate (up to MINE_OWN_LIMIT per round, up to nine rounds: one K terrain
# variant ran > 40 min inside this probe). K probes a square of OWN_CROP_K tiles around the entrance instead. A crop
# can only lower a body's key saddle (prominence up) and the 214-tile area floor is local, so the crop is a
# permissive pre-filter; the full-map massif test stays authoritative in _slot_probe for the whole arrangement.
OWN_CROP_K = 128


def _own_mine_row(hc, area, position, size):
    import f1_export
    import minen_f3
    if minen_f3.klass(size) != 'K':
        return f1_export.mine_geometry(hc, area, [position], size)[0][0]
    x, y, z = (float(v) for v in position)
    zi, xi = int(z), int(x)
    z0, x0 = max(zi-OWN_CROP_K, 0), max(xi-OWN_CROP_K, 0)
    z1, x1 = min(zi+OWN_CROP_K+1, hc.shape[0]), min(xi+OWN_CROP_K+1, hc.shape[1])
    return f1_export.mine_geometry(hc[z0:z1, x0:x1], area[z0:z1, x0:x1], [(x-x0, y, z-z0)], size)[0][0]


# VK: continent pick diagnostics (K only, counters in MINE_STATS = the per-round 'windows' of the g1 river pick
# log; no effect on the choice).  K-66 v1: the window-check rounds reject 106-147 windows on access and keep 13-18,
# the joint probe of the best round finds 9 unfit (5 narrow, 4 flank excess).  The counters split both by cause:
#   k_w<width>          access width of each probed window (window-check rounds)
#   k_rej_band / core   rejected windows within / beyond K_BAND_HD tiles of the hull (kontinent_r4 continent_hd)
#   joint_narrow / joint_relief / joint_flank / joint_gap   unfit mines of the joint probe by first cause
K_PICK_STATS = os.environ.get('VK_PICK_STATS', '1') == '1'
K_BAND_HD = 20.


def _k_window_stats(out, center, width, ok):
    key = 'k_w%d' % int(width)
    MINE_STATS[key] = MINE_STATS.get(key, 0)+1
    hd = out.get('continent_hd')
    if not ok and hd is not None:
        zi = min(max(int(center[1]), 0), hd.shape[0]-1)
        xi = min(max(int(center[0]), 0), hd.shape[1]-1)
        key = 'k_rej_band' if hd[zi, xi] < K_BAND_HD else 'k_rej_core'
        MINE_STATS[key] = MINE_STATS.get(key, 0)+1


def mine_candidate_filter(out, taken):
    """Check the complete native window before it enters the A1 arrangement."""
    import f1_export
    import minen_f3
    import plateau_b3
    import slots_v112 as slots

    size = minen_f3.klass(os.environ.get('A1_SIZE') or os.environ.get('F1_SIZE'))
    dlc = dlc_ground(size)
    if not MINE_PICK_ON or POSTFIX or (size not in latium_sizes() and not dlc) or not minen_f3.ON:
        return None

    def allowed_ref(site, k, t, offset):
        window = (site['src'], tuple(site['pos'].round(3)), int(k*90), tuple(t))
        if window in _MINE_BLOCK:
            return False
        position = slots._place(site, k, t, offset)['pos']
        center = np.asarray(position)[[0, 2]]
        if any(np.linalg.norm(center-foot) <= 6. for foot in _MINE_BAD_FEET):
            return False
        own_check = MINE_OWN_ON and bool(out.get('g1_probe_optics'))    # inside the G1 slot pick (XL/L strict)
        if not (out.get('g1_check_mine_window') or own_check):
            return True                   # the complete arrangement still has to pass the joint probe
        key = (window, float(offset))
        if key in _MINE_CACHE:
            return _MINE_CACHE[key]
        if len(_MINE_CACHE) >= (MINE_OWN_LIMIT if own_check else MINE_PROBE_LIMIT):
            MINE_STATS['limit'] = MINE_STATS.get('limit', 0)+1
            return False
        room = min([np.linalg.norm(center-q)-slots.MINE_CORE-.5 for q in taken
                    if np.linalg.norm(center-q) > .1]+[99.])
        probe = dict(out)
        for field in ('h', 'gdisp', 'rdisp', 'area', 'trees', 'grit'):
            if field in out:
                probe[field] = out[field].copy()
        if not slots.B1_MATS['on']:
            for field in ('ids', 'alpha'):
                probe[field] = out[field].copy()
        placed = out.get('og_site_patch')
        fields = ('idx', 'area', 'river', 'ford', 'tree', 'env')
        patch = ({field: [placed[field]] for field in fields} if placed
                 else {field: list(out.get('f1_src_patch', {}).get(field, ())) for field in fields})
        paste_materials = slots.b1_paste_mats
        slots.b1_paste_mats = lambda *a, **kw: None
        try:
            slots.paste(probe, site, k, t, offset, slots.MINE_CORE, slots.MINE_FADE, patch, room)
        finally:
            slots.b1_paste_mats = paste_materials
        probe['og_site_patch'] = {field: np.concatenate(v) if v else np.zeros(0) for field, v in patch.items()}
        hh = np.rint(probe['h']*128)/128
        area = plateau_b3.site_patch(probe, plateau_b3.build_area(hh, probe['area'], probe['river_dist']))
        hc = hh[1::2, 1::2]
        river = minen_f3.export_river(probe, hc)
        minimum = minen_f3.limits(size)['width']
        want_width = max(minimum, out.get('g1_mine_width', minimum))
        # access alone on a single pasted window is stricter than on the composed set (the river windows and
        # their seams are not there yet: L-0001 round 0 rejected 156 windows the joint probe accepts) -> as in G1
        # only in the repeat rounds; the own mountain is a property of the window itself and checked always
        width = f1_export.slot_access(hh, area, river, [position])[0] if out.get('g1_check_mine_window') else None
        ok = width is None or width >= want_width
        if ok and own_check:              # G1b: the window's own mountain on the composed terrain
            row = _own_mine_row(hc, area, position, size)
            if width is not None:
                row['width'] = width
            relief = f1_export.dlc(size, 'relief', f1_export.RELIEF_MIN)
            margin = 0. if dlc else .5
            ok = (row['relief'] >= relief+margin and f1_export.mine_ok(row, f1_export.rise_min(size), size))
            why = ('ok' if ok else 'own' if not row.get('own', True) else 'relief' if row['relief'] < f1_export.RELIEF_MIN+.5
                   else 'mountain' if not row['mountain'] else 'rise_peak')
            MINE_STATS[why] = MINE_STATS.get(why, 0)+1
        elif not ok:
            MINE_STATS['access'] = MINE_STATS.get('access', 0)+1
        if K_PICK_STATS and minen_f3.klass(size) == 'K' and width is not None:
            _k_window_stats(out, center, width, ok)
        # A1 already filters the source position against the own massif tree.
        # The composed terrain's massif, relief and flank tests run once for the
        # full trial set in _slot_probe.
        _MINE_CACHE[key] = ok
        return ok

    state = {}

    def allowed_p2(site, k, t, offset):
        """P2a: allowed_ref with the paste and all measurements on the window around the slot (p2a_window, same
        result and the same _MINE_CACHE / MINE_STATS entries; P2_OFF=1 = allowed_ref, P2_CHECK=1 = both, compared)."""
        import p2b_cache
        window = (site['src'], tuple(site['pos'].round(3)), int(k*90), tuple(t))
        if window in _MINE_BLOCK:
            return False
        position = slots._place(site, k, t, offset)['pos']
        center = np.asarray(position)[[0, 2]]
        if any(np.linalg.norm(center-foot) <= 6. for foot in _MINE_BAD_FEET):
            return False
        own_check = MINE_OWN_ON and bool(out.get('g1_probe_optics'))
        if not (out.get('g1_check_mine_window') or own_check):
            return True
        key = (window, float(offset))
        if key in _MINE_CACHE:
            return _MINE_CACHE[key]
        if len(_MINE_CACHE) >= (MINE_OWN_LIMIT if own_check else MINE_PROBE_LIMIT):
            MINE_STATS['limit'] = MINE_STATS.get('limit', 0)+1
            return False
        room = min([np.linalg.norm(center-q)-slots.MINE_CORE-.5 for q in taken
                    if np.linalg.norm(center-q) > .1]+[99.])
        minimum = minen_f3.limits(size)['width']
        want_width = max(minimum, out.get('g1_mine_width', minimum))
        # P2b: the probe answer through the persistent cache (p2b_cache; P2B_OFF=1 = always computed)
        width, row = p2b_cache.measure(state, out, site, k, t, offset, room, size, position, want_width,
                                       bool(out.get('g1_check_mine_window')), own_check, OWN_CROP_K)
        ok = width is None or width >= want_width
        if ok and own_check:
            if width is not None:
                row['width'] = width
            relief = f1_export.dlc(size, 'relief', f1_export.RELIEF_MIN)
            margin = 0. if dlc else .5
            ok = (row['relief'] >= relief+margin and f1_export.mine_ok(row, f1_export.rise_min(size), size))
            why = ('ok' if ok else 'own' if not row.get('own', True) else 'relief' if row['relief'] < f1_export.RELIEF_MIN+.5
                   else 'mountain' if not row['mountain'] else 'rise_peak')
            MINE_STATS[why] = MINE_STATS.get(why, 0)+1
        elif not ok:
            MINE_STATS['access'] = MINE_STATS.get('access', 0)+1
        if K_PICK_STATS and minen_f3.klass(size) == 'K' and width is not None:
            _k_window_stats(out, center, width, ok)
        _MINE_CACHE[key] = ok
        return ok

    def allowed_check(site, k, t, offset):
        """P2_CHECK=1: allowed_p2, then (state restored) allowed_ref; compares the answer and the cache / stats
        entries, keeps the reference state and answer.  One JSON line per call to P2_CHECK_LOG."""
        import json
        import time
        cache0, stats0 = dict(_MINE_CACHE), dict(MINE_STATS)
        t0 = time.perf_counter()
        new = allowed_p2(site, k, t, offset)
        t1 = time.perf_counter()
        cache1, stats1 = dict(_MINE_CACHE), dict(MINE_STATS)
        _MINE_CACHE.clear()
        _MINE_CACHE.update(cache0)
        MINE_STATS.clear()
        MINE_STATS.update(stats0)
        ref = allowed_ref(site, k, t, offset)
        t2 = time.perf_counter()
        base = state.get('probe')
        restored = base is None or base.same(out)
        same = bool(new == ref and cache1 == _MINE_CACHE and stats1 == MINE_STATS and restored)
        CHECK['n'] += 1
        CHECK['bad'] += not same
        computed = len(_MINE_CACHE) > len(cache0)
        if os.environ.get('P2_CHECK_LOG'):
            with open(os.environ['P2_CHECK_LOG'], 'a') as f:
                f.write(json.dumps(dict(same=same, ok=bool(ref), new=bool(new), cache=cache1 == _MINE_CACHE,
                                        stats=stats1 == MINE_STATS, restored=bool(restored), computed=computed,
                                        s_new=round(t1-t0, 4), s_ref=round(t2-t1, 4)))+'\n')
        if not same:
            print('p2a check MISMATCH', CHECK, site['src'], int(k*90), tuple(t), offset, new, ref, flush=True)
        return ref

    if os.environ.get('P2_OFF', '') == '1':
        return allowed_ref
    return allowed_check if os.environ.get('P2_CHECK', '') == '1' else allowed_p2


# ------------------------------------------------------------------ G1 fix 8: plain-like seams of the OG slot windows
# G1_TRACE dumps (XL-0001 / L-0001, stages d-springs -> detail): the OG slot window transplant (slots_v112.paste)
# costs .012-.038 of the lowland - 95 % of the new steep tiles lie in the height blend ring (mines 9-14 tiles, rivers
# 8-15).  The ring cross-faded the WHOLE OG window (its mountain flank, banks, knolls) into our plain over 5 tiles: OG
# relief that belongs to another island plus a 1-2 m offset on 5 tiles = a 30-60 % grass bank around every slot.
# Widening that cross-fade only moved the bank outwards (tested).  Now the core stays exact OG and outside it only the
# mismatch at the core edge (per direction) fades out over a ring of 1.5 x |mismatch| (p90) / SEAM_G tiles (at least
# the old fade, at most up to the next copied core and SEAM_MAX) - our plain keeps its own relief.  The copied OG
# footprint (AreaIDs, displacement, materials) keeps the old fade.
SEAM_ON = os.environ.get('G1_SEAM_OFF', '') != '1' and GROUND_ON
SEAM_G = .10           # G1b: .15 -> .10 - the ring's fade grade adds to the plain's own slope (PLAIN_G .15 low-
                       # frequency + grain): .15 left OG windows at the massif foot with .25-.30 aprons (L-0001 P0V0
                       # 385 of 527 steep lowland tiles within 20 tiles of a slot; .10 / 34: 269 steep, lowland .975 -> .987)
SEAM_MAX = 34.         # G1b: 26 -> 34, room for the gentler ring
SEAM_G_RIVER, SEAM_MAX_RIVER = .10, 34.   # river windows: the same gentle ring since SEAM_BED keeps it out of the
                                          # bed (without it: L-0001 P0V0 river_dams_per_100 .263 red; G1 had .15 / 26,
                                          # XL-0001 r7s: 550 of 1063 steep lowland tiles in the river rings)
# G1 fix run 3 (XL-0008: the 6 river slots below access width 3 were exactly those whose core almost touches the
# next member of the same river section, room 7.6-7.8 < core+.5): the ring width was limited by ONE scalar room
# (distance to the nearest other core) in every direction, so the seam towards the plain shrank to half a tile -
# a vertical step between the OG pad and the plain.  With SEAM_DIR the ring takes its full width (<= SEAM_MAX) and
# fades out only towards the other copied cores (CORES, set by slots_v112.transplant): those keep their exact OG
# heights, the blend weight goes to 0 over SEAM_DIR_EDGE tiles before their edge.
SEAM_DIR = os.environ.get('G1_SEAM_DIR', '1') == '1' and SEAM_ON
# G1b: the ring stays out of the river bed.  The angular smoothing of seam_blend carries the bank mismatch into the
# channel direction, so a wide ring lifted our bed over its whole width (L-0001 P0V0 with .10 / 34 at river windows:
# river_dams_per_100 .263).  Within the bank (river_dist < BANK_R + SEAM_BED_W) the ring now ends after SEAM_BED_FADE
# tiles from the core edge (the bed meets our water level as with the pre-G1 cross-fade); the plain beside the
# channel keeps the full, gentle ring.
SEAM_BED = os.environ.get('G1B_SEAM_BED', '1') == '1' and SEAM_ON
SEAM_BED_W, SEAM_BED_FADE = 3., 3.
SEAM_DIR_EDGE = 3.
CORES = []


def set_cores(cores):
    """slots_v112.transplant: (centre, radius) of every copied core (the list object itself, it grows with the mines)."""
    global CORES
    CORES = cores if cores is not None else []


def _other_cores(centre):
    return [(np.asarray(q, float), float(r)) for q, r in CORES if np.hypot(*(np.asarray(q, float)-centre)) > .1]


def _edge_mismatch(out, I, centre, k, t, c, core, q, d):
    """Per vertex: OG (+c) minus our height at the core edge on the ray centre -> vertex."""
    import slots_v112 as S112
    from scipy.ndimage import map_coordinates
    dd = np.maximum(d, 1e-6)[..., None]
    pc = np.asarray(centre)+(q-np.asarray(centre))*np.minimum(core/dd, 1.)
    src = S112._src_coords(pc, k, t)
    native = map_coordinates(I.gh, [src[..., 1]*2, src[..., 0]*2], order=1, mode='nearest')
    ours = map_coordinates(out['h'], [pc[..., 1]*2, pc[..., 0]*2], order=1, mode='nearest')
    return native+c-ours


def seam_fade(out, I, centre, k, t, c, core, fade, room, kind=None):
    """Width of the mismatch ring (tiles from the centre), or None for the legacy cross-fade."""
    if not SEAM_ON or room is None or not ground_for_class():
        return None
    a = np.linspace(0, 2*np.pi, 72, endpoint=False)
    q = np.stack([centre[0]+(core+.5)*np.cos(a), centre[1]+(core+.5)*np.sin(a)], -1)
    d = np.full(len(a), core+.5)
    mis = np.abs(_edge_mismatch(out, I, centre, k, t, c, core, q, d))
    grade, top = (SEAM_G_RIVER, SEAM_MAX_RIVER) if kind in ('river', 'rsec') else (SEAM_G, SEAM_MAX)
    need = core+1.5*float(np.percentile(mis, 90))/grade
    if SEAM_DIR and CORES:
        return float(np.clip(max(fade, need), core+.5, top))
    return float(np.clip(max(fade, need), core+.5, min(top, max(core+.5, float(room)))))


def seam_blend(out, I, centre, k, t, c, core, hfade, ii, jj, q, d, og_h):
    ours = out['h'][ii, jj]
    from scipy.ndimage import gaussian_filter1d
    angles = np.linspace(0, 2*np.pi, 144, endpoint=False)
    edge = np.stack([np.cos(angles), np.sin(angles)], -1)*core+centre
    mismatch = _edge_mismatch(out, I, centre, k, t, c, core, edge, np.full(len(edge), core))
    theta = np.arctan2(q[..., 1]-centre[1], q[..., 0]-centre[0])
    exact = np.interp(theta, angles, mismatch, period=2*np.pi)
    smooth = np.interp(theta, angles, gaussian_filter1d(mismatch, 5., mode='wrap'), period=2*np.pi)
    transition = _smooth((d-core)/3.)
    wr = 1-_smooth((d-core)/max(hfade-core, 1e-3))
    if SEAM_DIR and CORES:
        for qc, r in _other_cores(np.asarray(centre, float)):
            edge_d = np.hypot(q[..., 0]-qc[0], q[..., 1]-qc[1])-r
            wr = wr*_smooth(edge_d/SEAM_DIR_EDGE)
    rd = out.get('river_dist')
    if SEAM_BED and rd is not None:
        bed = 1-_smooth((np.asarray(rd)[ii, jj]-BANK_R)/SEAM_BED_W)
        wr = wr*(1-bed)+np.minimum(wr, 1-_smooth((d-core)/SEAM_BED_FADE))*bed
    return np.where(d <= core, og_h, ours+(exact+(smooth-exact)*transition)*wr)


# ------------------------------------------------------------------ G1 fix 9: river slots chosen with access at the pick
# The relaxed slot levels (slots_r3b P_ALLOWED False) have no bank / plain test, so with the F3 carving off they put
# river windows into gorge pockets (L-0001 G1 terrain: 4 slots on one gorge reach, access width 2, enclosed by > 50 %
# slopes).  The whole OG site transplant now runs once on a PROBE copy; every probe river slot is measured with the
# F3 access rule on the probe terrain; the river stretches (RIVER_BLOCK_R tiles) of the slots below the OG width
# are excluded at every level and the real transplant runs with them excluded (same random stream).  Up to
# RIVER_PICK_ROUNDS rounds.  The terrain is never cut; a slot without natural access is not placed.
RIVER_PICK_ON = os.environ.get('G1_RIVER_PICK', '1') == '1' and GROUND_ON
RIVER_PICK_ROUNDS = 5
# G2b: a new spring donor changes the composed terrain, and the six rounds can end with one unfit mine window
# (XL-0001 v1: best round 14 mines / 1 unfit -> f1_mine_relief + f3_mine_access at the export). Only when no round
# gave a clean set, up to G2B_EXTRA_ROUNDS more rounds keep the round-5 mine target with the window check on and the
# accumulated blocks; islands that found a clean set before are unchanged.
G2B_EXTRA_ROUNDS = int(os.environ.get('G2B_EXTRA_ROUNDS', '3'))
_RIVER_BLOCK = set()
# G1 fix run 3: the block above only held the exact placement (source, window, rotation, translation); the next
# round put another OG section (or the same one two path points further) onto the same gorge reach (XL-0008: 3-4
# narrow river slots in every round, all on the reach through the massif).  RIVER_BLOCK_POS now excludes the whole
# stretch: no river member within RIVER_BLOCK_R tiles of a slot that failed the access width, in every later round.
# Escalation: a stretch is blocked only when it fails a SECOND time (a failed slot within RIVER_BLOCK_R of a slot
# that failed in an earlier round) - a first failure only blocks the exact window, another OG window may fit the
# same stretch (L-0001: blocking every first failure left 11 of 12 river slots).
RIVER_BLOCK_POS = []
_RIVER_FAILED = []
RIVER_BLOCK_R = 10.


def river_rim(site, k, core):
    """Sample the native buildable bank where its window meets the new plain."""
    from slots_v112 import rot
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    source = site['I']
    xz = site['pos'][[0, 2]]+core*np.stack([np.cos(angles), np.sin(angles)], -1)
    x, z = np.clip(np.floor(xz).astype(int), 0, source.n-1).T
    plain = (source.area[z, x] == 8193) & ~source.river[z, x]
    vertices = np.rint(xz[plain]*2).astype(int)
    x, z = np.clip(vertices, 0, 2*source.n).T
    dest = rot(vertices, k).astype(np.intp)
    return dest, source.gh[z, x]


def river_fit(height, distance, rim, members, t, offset):
    if distance is None:
        return 0.
    n = distance.shape[0]
    x, z = np.clip(np.floor(members).astype(int), 0, n-1).T
    far = np.maximum(distance[z, x]-3., 0.).max()
    mismatch = []
    for vertices, native in rim:
        if len(vertices):
            x, z = np.clip(vertices+np.rint(t*2).astype(int), 0, height.shape[0]-1).T
            mismatch.extend(abs(height[z, x]-native-offset))
    return .45*far+(.75*float(np.mean(mismatch)) if mismatch else 0.)



P3_ON = os.environ.get('P3_OFF', '') != '1'     # P3 (task ef43dbe7ed): river_blocked faster, same answers
_P3_BLOCK_POS = [(), (), None]                 # (RIVER_BLOCK_POS entries (held), their ids, their (n, 2) array)


def _p3_block_pos():
    """RIVER_BLOCK_POS as an (n, 2) float array, rebuilt whenever the list holds other objects (the held entries
    keep their ids unique, so equal id tuples mean the same objects)."""
    ids = tuple(map(id, RIVER_BLOCK_POS))
    if ids != _P3_BLOCK_POS[1]:
        _P3_BLOCK_POS[:] = [tuple(RIVER_BLOCK_POS), ids,
                            np.array([np.asarray(q, float) for q in RIVER_BLOCK_POS]).reshape(-1, 2)]
    return _P3_BLOCK_POS[2]


def river_blocked(site, k, t):
    """P3: = river_blocked_ref, the stretch test as one vectorised hypot over RIVER_BLOCK_POS (same element
    operations: p - q per entry, hypot, < RIVER_BLOCK_R)."""
    if not P3_ON:
        return river_blocked_ref(site, k, t)
    if (site['src'], tuple(site['pos'].round(3)), int(k*90), tuple(t)) in _RIVER_BLOCK:
        return True
    if RIVER_BLOCK_POS:
        from slots_v112 import rot
        p = rot(site['pos'][[0, 2]], k)+np.asarray(t)
        D = p-_p3_block_pos()
        return bool((np.hypot(D[:, 0], D[:, 1]) < RIVER_BLOCK_R).any())
    return False


def river_blocked_ref(site, k, t):
    """P3: river_blocked before P3 (P3_OFF=1), unchanged."""
    if (site['src'], tuple(site['pos'].round(3)), int(k*90), tuple(t)) in _RIVER_BLOCK:
        return True
    if RIVER_BLOCK_POS:
        from slots_v112 import rot
        p = rot(site['pos'][[0, 2]], k)+np.asarray(t)
        return any(np.hypot(*(p-q)) < RIVER_BLOCK_R for q in RIVER_BLOCK_POS)
    return False


def _walls_preview(out, size):
    """Heights after the F1 wall finish (waende_f1.fix, run_v16 after the shave) on a copy of the probe.

    G1 fix run 3 (L-0001 P1/V0): the probe saw 9.55 m relief at mine 266/312, the F1 talus pass then lowered the
    vegetated crest 1.5 m and the export measured 8.09 m < 8.2.  The probe judges the slot set on the terrain the
    export will carry, so it applies the same wall geometry to a throwaway copy (materials and heights of `out`
    stay untouched)."""
    import waende_f1
    if not waende_f1.ON:
        return out['h']
    tmp = {k: out[k] for k in ('alpha', 'ids', 'river_dist', 'og_slot_sites', 'f1_src_taken') if k in out}
    tmp['h'] = np.array(out['h'], copy=True)
    waende_f1.fix(tmp, strict=False)                 # strict only adds the export rock recolour (materials)
    return tmp['h']


def _slot_probe(out, size):
    import f1_export
    import minen_f3
    import plateau_b3 as B3
    hh = np.rint(_walls_preview(out, size)*128)/128
    area = B3.site_patch(out, B3.build_area(hh, out['area'], out['river_dist']))
    n = area.shape[0]
    river = minen_f3.export_river(out, hh[1::2, 1::2][:n, :n])
    sites = out.get('og_slot_sites', [])
    rs = [s for s in sites if s['kind'] == 'river']
    ms = [s for s in sites if s['kind'] == 'mine']
    rw = f1_export.slot_access(hh, area, river, [s['pos'] for s in rs])
    mw = f1_export.slot_access(hh, area, river, [s['pos'] for s in ms])
    values, gaps, links = f1_export.mine_geometry(hh[1::2, 1::2], area, [s['pos'] for s in ms], size)
    width = minen_f3.limits(size)['width']
    dlc = dlc_ground(size)
    # The native continent has one narrow river approach. Prefer full-width
    # arrangements, with the same allowance the continent export gate uses.
    bad_river = [s for s, w in zip(rs, rw) if w < width]
    if dlc and minen_f3.klass(size) == 'K' and len(bad_river) == 1 and min(rw) == width-1:
        bad_river.clear()
    for row, w in zip(values, mw):
        row['width'] = w
    # Leave room for the normal downstream terrace/wall finishing. A
    # borderline 8.2 m relief fit can lose a few decimetres before export.
    min_relief = f1_export.dlc(size, 'relief', f1_export.RELIEF_MIN)+(0. if dlc else .5)
    bad_mine = [s for s, row in zip(ms, values)
                if row['relief'] < min_relief or not f1_export.mine_ok(row, f1_export.rise_min(size), size)]
    if K_PICK_STATS and minen_f3.klass(size) == 'K':
        for row in values:
            if row['relief'] < min_relief or not f1_export.mine_ok(row, f1_export.rise_min(size), size):
                key = 'joint_narrow' if row.get('width', width) < width else 'joint_relief'
                MINE_STATS[key] = MINE_STATS.get(key, 0)+1
    if len(values):
        from scipy.sparse.csgraph import connected_components
        _, groups = connected_components(links, directed=False)
        flank_max = f1_export.dlc(size, 'flank', f1_export.FLANK_MAX)
        reject = []
        for group in np.flatnonzero(np.bincount(groups) > flank_max):
            reject.extend(np.flatnonzero(groups == group)[flank_max:])
        close = np.flatnonzero(np.tril(gaps < f1_export.gap_min(size), -1).any(1)) if dlc else []
        gap_rows = set(int(i) for i in close)-set(int(i) for i in reject)
        if dlc:
            reject.extend(close)
        for index in reject:
            if ms[index] not in bad_mine:
                bad_mine.append(ms[index])
                if K_PICK_STATS and minen_f3.klass(size) == 'K':
                    key = 'joint_gap' if int(index) in gap_rows else 'joint_flank'
                    MINE_STATS[key] = MINE_STATS.get(key, 0)+1
    import makro_v2
    course_ok = True
    if makro_v2.V2['rivers'] and makro_v2.F2['on'] and not dlc:
        import fluss_f2
        hc = hh[1::2, 1::2][:n, :n]
        sea = fluss_f2.sea_of((hc <= 0) & ~river)
        stems = fluss_f2.sea_stems([path[:, [1, 0]] for path in out['river_paths']], sea)
        courses = fluss_f2.island_metrics(hc, sea, stems)
        course_ok = bool(courses['rivers']) and courses['n_par'] == 0
    return len(rs), len(ms), bad_river, bad_mine, course_ok


def install_river_pick():
    """run_v16.detail, right before slots_v112.transplant."""
    import slots_v112 as S112
    if getattr(S112.transplant, '_g1', False):
        return
    inner = S112.transplant

    def transplant(out, rng, *a, **kw):
        import copy
        import minen_f3
        size = minen_f3.klass(os.environ.get('A1_SIZE') or os.environ.get('F1_SIZE'))
        dlc = dlc_ground(size)
        _RIVER_BLOCK.clear()
        RIVER_BLOCK_POS.clear()
        _RIVER_FAILED.clear()
        _MINE_BLOCK.clear()
        _MINE_BAD_FEET.clear()
        _MINE_CACHE.clear()
        MINE_STATS.clear()
        if (not RIVER_PICK_ON or POSTFIX or (size not in latium_sizes() and not dlc)
                or not minen_f3.ON or not out.get('river_paths')):
            return inner(out, rng, *a, **kw)
        info = dict(rounds=[])
        import slots_v2
        drawn = slots_v2.draw(size, int(os.environ['V2_SEED'])) if os.environ.get('V2_SEED') else None
        if dlc:
            import slots_r3b
            target = slots_r3b.slot_targets(size)
            want, min_mines = target['river'], target['mine']
        else:
            want = drawn['river'] if drawn else (13 if size == 'XL' else 12)
            min_mines = slots_v2.OG_SPAN[size]['mine'][0]
        best = None
        river_fits = {} if dlc else None
        import s1_fast as S1
        s1_last = None
        for r in range(RIVER_PICK_ROUNDS+1+G2B_EXTRA_ROUNDS):
            probe = copy.deepcopy(out)
            probe['g1_probe_optics'] = True
            if river_fits is not None:
                probe['g1_river_fits'] = river_fits
            # If the bank-fit ordering cannot pack an accessible connected
            # set, also try the existing curve-fit ordering.
            if r == 3:
                _RIVER_BLOCK.clear()
                if dlc:
                    RIVER_BLOCK_POS.clear()
                    _RIVER_FAILED.clear()
            prior = info['rounds'][best[3]] if best is not None else None
            probe['g1_rank_rims'] = r < 3 or (prior is not None and not prior['narrow'] and prior['course_ok'])
            if prior is not None and prior['unfit_mines']:
                probe['g1_check_mine_window'] = r in (1, 2) or r > RIVER_PICK_ROUNDS
                if r == 2:
                    probe['g1_mine_width'] = minen_f3.limits(size)['width']+1
                if r >= 4 and drawn:
                    # Draw a fresh, smaller arrangement within the existing F1/OG
                    # interval when the full arrangement cannot keep its access.
                    probe['g1_mine_target'] = max(min_mines, drawn['mine']-(min(r, RIVER_PICK_ROUNDS)-3))
            _MINE_CACHE.clear()
            s1_sig = S1.g1_sig(probe, (_RIVER_BLOCK, RIVER_BLOCK_POS, _RIVER_FAILED, _MINE_BLOCK, _MINE_BAD_FEET))
            s1_hit = S1.g1_round(s1_last, s1_sig)        # S1: same input as the round before -> same round
            if s1_hit is not None:
                _, probe, res, rivers, mines, bad_river, bad_mine, course_ok, s1_win = s1_hit
                MINE_STATS.clear()
                MINE_STATS.update(s1_win)
            else:
                res = inner(probe, copy.deepcopy(rng), *a, **kw)
                probe.pop('g1_river_fits', None)
                for key in ('g1_probe_optics', 'g1_rank_rims', 'g1_check_mine_window', 'g1_mine_width',
                            'g1_mine_target'):
                    probe.pop(key, None)
                rivers, mines, bad_river, bad_mine, course_ok = _slot_probe(probe, size)
                S1.g1_compare(s1_last, s1_sig, probe, res, rivers, mines, bad_river, bad_mine, course_ok, MINE_STATS)
                s1_last = S1.g1_keep(s1_sig, probe, res, rivers, mines, bad_river, bad_mine, course_ok, MINE_STATS)
            info['rounds'].append(dict(river=rivers, mine=mines, narrow=len(bad_river),
                                       unfit_mines=len(bad_mine), course_ok=course_ok, windows=dict(MINE_STATS)))
            MINE_STATS.clear()
            key = (rivers < want, mines < min_mines, not course_ok, len(bad_river)+len(bad_mine), -mines, -rivers)
            if best is None or key < best[0]:
                best = (key, probe, res, r)
            if rivers >= want and mines >= min_mines and course_ok and not bad_river and not bad_mine:
                break
            if dlc and r >= 3 and not bad_river and not bad_mine:
                # The alternate fit order was tried and there is no additional
                # obstruction to avoid. Let the next terrain variant run.
                break
            for blocked, failed in ((_RIVER_BLOCK, bad_river), (_MINE_BLOCK, bad_mine)):
                blocked.update((s['src'], tuple(s['src_pos']), s['rot'], tuple(s['t'])) for s in failed)
            for s in bad_river:
                q = np.asarray(s['pos'], float)[[0, 2]]
                if any(np.hypot(*(q-f)) < RIVER_BLOCK_R for f in _RIVER_FAILED):
                    RIVER_BLOCK_POS.append(q)               # second failure on this stretch
            _RIVER_FAILED.extend(np.asarray(s['pos'], float)[[0, 2]] for s in bad_river)
            if r >= 1:
                _MINE_BAD_FEET.extend(np.asarray(s['pos'])[[0, 2]] for s in bad_mine)
        _MINE_CACHE.clear()
        _MINE_BLOCK.clear()
        _MINE_BAD_FEET.clear()
        _, probe, res, r = best
        out.clear()                                     # the best probe IS the result (the caller's generator is
        out.update(probe)                               # fresh per transplant call, nothing else draws from it)
        if drawn:
            slots_v2.set_mine_cap(drawn['mine'], info['rounds'][r]['mine'])
        info['final'] = dict(info['rounds'][r], round=r)
        info['blocked'] = len(_RIVER_BLOCK)
        info['blocked_stretches'] = len(RIVER_BLOCK_POS)
        _RIVER_BLOCK.clear()
        RIVER_BLOCK_POS.clear()
        _RIVER_FAILED.clear()
        S112.STATS['g1_river_pick'] = info
        res = dict(res, g1_river_pick=info) if isinstance(res, dict) else res
        print('g1 river pick', info, flush=True)
        if S1.G1_STATS['reused'] or S1.G1_STATS['checked']:
            print('s1 g1 rounds', S1.G1_STATS, flush=True)
        return res
    transplant._g1 = True
    S112.transplant = transplant


if os.environ.get('G1_TUNE'):  # research only (G1b): the overrides again for the constants defined further down
    import json as _json
    globals().update({k: (tuple(v) if isinstance(v, list) else v) for k, v in _json.loads(os.environ['G1_TUNE']).items()
                      if k.isupper()})
