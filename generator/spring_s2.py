"""Spring S2: close the breach in the rim of a spring crater (ONLY the breach), then add the lake exactly as S1.

S1 (springs1.py) fills 12 of 38 spring craters with an OG lake object.  The other 26 have a breach in the rim
(the OG inflow notches at about 10 and 7 o'clock): a lake at the head level would end in a water wall.

  crater   Ship Q1 crater (spring_crater.survey) of the ORIGINAL heights, unchanged.
  ring     height-grid vertices (half-tile spacing) outside the crater within RING tiles of its edge, behind the cap.
  gap      ring vertices lower than the lake level + TOL = the breach (where the water would run out).  Gaps are
           8-connected groups; a gap wider than GAP_MAX tiles, or one within RIVER_PAD tiles of the river / waterfall
           strip of ANY river, is not closed (the crater is skipped with that reason).
  barrier  ring vertices within BAR tiles of a gap are raised to head + RISE (0.3..0.5 m); outward and along the
           rim the raise fades with a smoothstep over FADE tiles to zero, so the strip is at most RING + FADE
           (<= 3) tiles wide and meets the rim neighbours without a step.  Only raising (max(old, new)); no crater
           cell, no river cell, nothing else changes.
  lake     spring_s1.fit_lake / apply_game on the raised heights (identical S1 code, same template, same DROP).
Every height store gets the same vertex change: rd3d CoarseHeightMap (i16, m*256), gamedata HeightMap (i16, m*128),
the mesh tiles (_gamedata/<stem>/meshes/*/*.tmc vertex y + normal/tangent) and the height pages
(normalmaps/*/*.ctt 'Downsampled').  SPRING_S2_OFF=1 disables the step (file stays byte-identical).
"""
import os
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label, map_coordinates

import spring_crater as Q
import spring_s1 as L

ENV = 'SPRING_S2_OFF'
VERSION = 's2.1'
RISE = float(os.environ.get('S2_RISE', '0.4'))   # m above the head water level (brief: 0.3..0.5)
RING = (1.0, 1.5, 2.0)     # tiles: rim band next to the crater edge that has to hold the water (tried in order)
TOL = .10             # m: ring vertices below lake level + TOL are part of the breach
BAR = .5              # tiles along the rim beyond a gap vertex that are raised to the full barrier height
FADE = 'STRIP_MAX - ring'   # tiles: smoothstep fade of the raise outward / along the rim (2.0 or 1.5)
GAP_MAX = 6.          # tiles: brief limit; wider breaches are closed only because of directive d0277fa (all 26)
GAP_HARD = float(os.environ.get('S2_GAP_HARD', '20'))   # tiles: wider is not closed (S-0395 = 18.5, directive d0277fa)
STRIP_MAX = 3.        # tiles: no changed vertex is farther than this from the crater edge (brief)
BREACH_NEAR = 1.5     # tiles: rim vertices this close to the crater and below the lake level = breach vertices
RIVER_PAD = 2.        # tiles: no changed vertex this close to the water strip of any river (river + waterfall)
GRID = .5             # tiles between height-grid vertices
EIGHT = np.ones((3, 3), bool)


def enabled():
    return os.environ.get(ENV) != '1'


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3 - 2*x)


class Box:
    """Height-grid vertices around one spring head, in the head frame of its crater."""

    def __init__(self, shape, crater):
        c = crater
        pad = Q.WIN + 4.
        lo = np.floor((c.origin - pad)/GRID).astype(int).clip(0, None)
        hi = np.ceil((c.origin + pad)/GRID).astype(int) + 1
        self.i0, self.i1 = lo[1], min(hi[1], shape[0])       # rows = z
        self.j0, self.j1 = lo[0], min(hi[0], shape[1])       # cols = x
        zz, xx = np.mgrid[self.i0:self.i1, self.j0:self.j1]*GRID
        self.xz = np.stack([xx, zz], -1)
        rel = self.xz - c.origin
        self.s = rel @ c.direction
        self.t = rel @ c.cross
        self.win = (self.s >= c.s[0]) & (self.s <= c.s[-1]) & (np.abs(self.t) <= c.t[-1])
        a = np.round((self.s - c.s[0])/Q.STEP).astype(int).clip(0, len(c.s)-1)
        b = np.round((self.t - c.t[0])/Q.STEP).astype(int).clip(0, len(c.t)-1)
        self.a, self.b = a, b

    def raster(self, grid):
        """Nearest survey-raster value at every vertex (False outside the window)."""
        return grid[self.a, self.b] & self.win

    @property
    def sl(self):
        return slice(self.i0, self.i1), slice(self.j0, self.j1)


def river_zone(box, curves, pad=RIVER_PAD):
    """Vertices within pad tiles of the water strip of any river (whole spline, waterfall included)."""
    import river_surface as RS
    pts = box.xz.reshape(-1, 2)
    foot = np.zeros(len(pts), bool)
    lo, hi = pts.min(0) - 20, pts.max(0) + 20
    for curve in curves:
        p, w, _ = curve.dense()
        keep = ((p[:, [0, 2]] >= lo) & (p[:, [0, 2]] <= hi)).all(1)
        if keep.sum() < 2:
            continue
        idx = np.flatnonzero(keep)
        sel = slice(max(idx[0]-1, 0), min(idx[-1]+2, len(p)))
        foot |= RS.surface_at(pts, p[sel], w[sel]) > -np.inf
    foot = foot.reshape(box.s.shape)
    return distance_transform_edt(~foot)*GRID <= pad, foot


def plan(h, curve, curves):
    """Breach closure for one river head.  -> dict(status, reason, new heights h2 (m) or None, masks, numbers).
    status: 'closed' (h2 holds a lake), 'no-breach' (S1 territory or no pool), 'skip' (reason)."""
    lake, crater, info = L.fit_lake(h, curve)
    out = dict(status='no-breach', reason='', h2=None, crater=crater)
    if lake is not None:
        out['reason'] = 'S1 crater: holds a lake without a terrain change'
        return out
    if crater is None or not crater.mask.any() or crater.tiles < Q.MIN_TILES or \
            float((crater.level - crater.floor[crater.mask]).max()) < Q.MIN_DEPTH:
        out['reason'] = 'no spring pool: %s' % info
        return out
    if not crater.closed:
        out.update(status='skip', reason='crater bed is open (no rim, no template): %s' % info)
        return out
    c = crater
    box = Box(h.shape, c)
    hv = h[box.sl]
    maskv = box.raster(c.mask)
    behind = box.s <= 1e-6
    zone, foot = river_zone(box, curves)
    oldv = box.raster(binary_dilation(c.old, EIGHT))
    level = c.level - L.DROP
    target = c.level + RISE
    dist = distance_transform_edt(~maskv)*GRID
    out.update(level=level, target=target, head=c.level, box=box)
    last = None
    for ring_w in RING:
        ring = ~maskv & (dist > 0) & (dist <= ring_w) & behind & box.win & ~foot & ~oldv
        gap = ring & (hv < level + TOL)
        if not gap.any():
            last = 'no ring vertex below the lake level (wall elsewhere: %s)' % info
            continue
        lab, n = label(binary_dilation(gap, EIGHT) & ring, EIGHT)
        gaps = []
        keep = np.zeros_like(gap)
        for k in range(1, n+1):
            part = (lab == k) & gap
            leak = part & (hv < level)
            if not leak.any():
                continue                 # rim within TOL above the lake: holds, not a breach
            keep |= part
            pts = np.column_stack([box.s[leak], box.t[leak]])
            span = float(np.max(np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1)))) + GRID
            gaps.append(dict(vertices=int(part.sum()), width=round(span, 2), at_river=bool((leak & zone).any()),
                             depth=round(float(level - hv[part].min()), 3),
                             centre=[round(float(box.s[leak].mean()), 2), round(float(box.t[leak].mean()), 2)],
                             xz=[round(float(box.xz[leak][:, 0].mean()), 2),
                                 round(float(box.xz[leak][:, 1].mean()), 2)]))
        gap = keep
        if not gaps:
            last = 'no rim vertex below the lake level (wall elsewhere: %s)' % info
            continue
        out['gaps'] = gaps
        if any(g['at_river'] for g in gaps):
            out.update(status='skip', reason='breach within %g tiles of the river / waterfall strip' % RIVER_PAD)
            return out
        if any(g['width'] > GAP_HARD for g in gaps):
            out.update(status='skip', reason='breach %.1f tiles wide (> %g)' % (
                max(g['width'] for g in gaps), GAP_HARD))
            return out
        out['wide'] = [g['width'] for g in gaps if g['width'] > GAP_MAX]
        dgap = distance_transform_edt(~gap)*GRID
        core = ring & (dgap <= BAR)
        dcore = distance_transform_edt(~core)*GRID
        fade = max(STRIP_MAX - ring_w, .5)          # the strip ends exactly at STRIP_MAX: no step
        w = np.where(core, 1., smooth(1 - dcore/fade))
        allowed = ~maskv & (dist <= STRIP_MAX) & ~zone & ~foot & ~oldv & box.win & behind
        # the checker's strip (check_s2.mask_for): within STRIP_MAX of a rim vertex below the lake level
        breach = ~maskv & (dist <= BREACH_NEAR) & (hv < level) & behind & box.win & ~foot & ~oldv
        dbreach = distance_transform_edt(~breach)*GRID
        w = np.where(allowed, w*smooth((STRIP_MAX - dbreach)/.75), 0.)
        h2v = hv + w*np.maximum(0., target - hv)
        h2v = np.where(h2v > hv + 1./256, h2v, hv)
        h2 = h.copy()
        h2[box.sl] = h2v
        lake2, crater2, info2 = L.fit_lake(h2, curve)
        changed = h2v != hv
        g0 = np.hypot(*np.gradient(hv, GRID))
        g1 = np.hypot(*np.gradient(h2v, GRID))
        rim = ~maskv & (dist <= STRIP_MAX) & ~changed & box.win & behind & ~foot
        out.update(slope_strip_max=round(float(g1[changed].max()) if changed.any() else 0., 2),
                   slope_rim_p95=round(float(np.percentile(g0[rim], 95)) if rim.any() else 0., 2),
                   slope_rim_max=round(float(g0[rim].max()) if rim.any() else 0., 2),
                   above_rim=round(float(target - np.percentile(hv[rim & (dist <= 1.0)], 75)), 2) if rim.any() else 0.)
        out.update(ring=ring_w, strip=changed, strip_vertices=int(changed.sum()),
                   strip_max_raise=round(float((h2v - hv).max()), 3),
                   strip_max_dist=round(float(dist[changed].max()) if changed.any() else 0., 2))
        if lake2 is not None:
            # the checker rasterises the outline with the plain S1 raster: it must see no wall either
            plain = _S1_RASTER(crater2, lake2.outline_st)
            if L.check(crater2, lake2.level, plain, lake2.allowed)[1].any():
                last = 'raised rim leaves a wall at ring %g tiles' % ring_w
                continue
            out.update(status='closed', reason='breach closed (%d gap(s), ring %g tiles)' % (len(gaps), ring_w),
                       h2=h2, crater2=crater2, lake=lake2, lake_info=info2)
            return out
        last = 'raised rim still holds no lake: %s' % info2
    out.update(status='skip', reason=last)
    return out


def _raster_with_outline(crater, poly_st):
    """springs1.raster plus every survey cell an outline sample falls in (nearest cell) - the cells the checker
    (check_outside_mask.check_lake) tests the outline samples on.  Pulls the outline in where a sample would land
    outside the basin, which the S1 raster test alone misses by one cell on some raised rims."""
    out = _S1_RASTER(crater, poly_st)
    a = np.round((poly_st[:, 0] - crater.s[0])/Q.STEP).astype(int)
    b = np.round((poly_st[:, 1] - crater.t[0])/Q.STEP).astype(int)
    ok = (a >= 0) & (a < len(crater.s)) & (b >= 0) & (b < len(crater.t))
    out[a[ok], b[ok]] = True
    return out


_S1_RASTER = L.raster


class outline_cells:
    """Context: springs1 fits with _raster_with_outline (only inside S2 plan / apply_game; the checker keeps S1)."""

    def __enter__(self):
        L.raster = _raster_with_outline

    def __exit__(self, *exc):
        L.raster = _S1_RASTER


# ---- height stores ---------------------------------------------------------------------------------------------

def quantise(h2, h_i16):
    """New i16 render heights: old value wherever the change is below one unit."""
    new = np.rint(h2*256).astype(np.int64)
    new = np.where(new > h_i16.astype(np.int64), new, h_i16.astype(np.int64))
    return new.astype('<i2')


def patch_render(render, h_new_i16):
    from native_io import attributes, replace
    for i, n, b, s in list(attributes(render)):
        if n == 'map' and s and s[-1] == 'CoarseHeightMap':
            replace(render, i, h_new_i16.tobytes())
            return
    raise ValueError('no CoarseHeightMap')


def patch_gameplay(game, h_old_i16, h_new_i16):
    from native_io import attributes, replace
    import ogdata
    for i, n, b, s in list(attributes(game)):
        if n == 'HeightMap' and s[-1:] == ('HeightMap',):
            g = np.frombuffer(b, '<i2').reshape(h_old_i16.shape).copy()
            ch = h_new_i16 != h_old_i16
            g[ch] = np.rint(h_new_i16[ch]/2.).astype('<i2')
            replace(game, i, g.tobytes())
            return
    raise ValueError('no gameplay HeightMap')


def patch_mesh(raw, delta, hnew):
    """(new bytes or None, vertices changed) for one .tmc; delta / hnew in i16 units on the height grid."""
    from native_io import attributes, db, replace
    doc = db.parse(raw)
    edited = 0
    gz, gx = np.gradient(hnew/256., GRID)
    for i, n, b, _ in list(attributes(doc)):
        if n != 'Vertices' or not b or len(b) % 16:
            continue
        v = np.frombuffer(b, '<u2').reshape(-1, 8).copy()
        x, z = v[:, 0]/16., v[:, 2]/16.          # height-grid index (island_terrain.read_meshes)
        d = map_coordinates(delta, [z, x], order=1, mode='nearest')
        hit = d >= .5
        if not hit.any():
            continue
        v[hit, 1] = np.clip(np.rint(v[hit, 1] + d[hit]), 0, 65535).astype('<u2')
        dx = map_coordinates(gx, [z[hit], x[hit]], order=1, mode='nearest')
        dz = map_coordinates(gz, [z[hit], x[hit]], order=1, mode='nearest')
        normal = np.column_stack((-dz, np.ones(int(hit.sum())), -dx))
        tangent = np.column_stack((np.zeros(int(hit.sum())), -dx, -np.ones(int(hit.sum()))))
        packed = v.view('u1').reshape(-1, 16)
        for axis, field in ((8, normal), (12, tangent)):
            nf = field/np.linalg.norm(field, axis=1)[:, None]
            packed[hit, axis:axis+3] = np.rint(127.5*(1 + nf)).astype('u1')
        replace(doc, i, v.tobytes())
        edited += int(hit.sum())
    if not edited:
        return None, 0
    return db.build(doc), edited


def page_points(path):
    col, row = map(int, Path(path).stem.split('x'))
    span = 16*2**int(Path(path).parent.name)
    ext = (np.arange(66) - .5)*span/64
    zz, xx = np.meshgrid(row*span + ext, col*span + ext, indexing='ij')
    return zz*2, xx*2          # height-grid index


def patch_page(raw, delta):
    from native_io import attributes, db, replace
    zz, xx = page_points_cache['p']
    d = map_coordinates(delta, [zz, xx], order=1, mode='nearest')
    if not (d >= .5).any():
        return None
    doc = db.parse(zlib.decompress(raw[8:]))
    for i, n, b, s in attributes(doc):
        if n == 'map' and s[-1:] == ('Downsampled',):
            data = np.frombuffer(b, '<u2').reshape(66, 66).astype(float)
            data = np.where(d >= .5, np.clip(np.rint(data + d), 0, 65535), data)
            replace(doc, i, data.astype('<u2').tobytes())
            break
    else:
        raise ValueError('no Downsampled map')
    body = db.build(doc)
    return b'_CTT' + struct.pack('<I', len(body)) + zlib.compress(body, 6)


page_points_cache = {}


def patch_assets(gamedata_dir, h_old_i16, h_new_i16):
    """{relative path: new bytes} for the mesh tiles and height pages the change touches."""
    delta = h_new_i16.astype(float) - h_old_i16.astype(float)
    ch = delta != 0
    if not ch.any():
        return {}
    rows, cols = np.nonzero(ch)
    lo = np.array([cols.min(), rows.min()])/2. - 2          # tiles (x, z)
    hi = np.array([cols.max(), rows.max()])/2. + 2
    hnew = h_new_i16.astype(float)
    out = {}
    g = Path(gamedata_dir)
    for f in sorted(g.glob('meshes/*/*.tmc')):
        new, k = patch_mesh(f.read_bytes(), delta, hnew)
        if new is not None:
            out[f.relative_to(g).as_posix()] = new
    for f in sorted(g.glob('normalmaps/*/*.ctt')):
        col, row = map(int, f.stem.split('x'))
        span = 16*2**int(f.parent.name)
        if col*span > hi[0] + 1 or (col+1)*span < lo[0] - 1 or row*span > hi[1] + 1 or (row+1)*span < lo[1] - 1:
            continue
        page_points_cache['p'] = page_points(f)
        new = patch_page(f.read_bytes(), delta)
        if new is not None:
            out[f.relative_to(g).as_posix()] = new
    return out


# ---- island ----------------------------------------------------------------------------------------------------

def lake_covered(game):
    """River numbers (apply_game order) whose head already lies in a lake object - the same test as
    spring_s1.apply_game, which skips such craters."""
    from river_surface import _read_inner, _curve_records
    out, number = set(), 0
    for _index, doc in _read_inner(game):
        present = L.existing_lakes(doc)
        for _start, _end, curve in _curve_records(doc):
            head = curve.p[0, [0, 2]] - 2.*L.RS_unit(curve)
            if any(L.inside(poly, head[None])[0] for poly in present):
                out.add(number)
            number += 1
    return out


def patch_island(a7m_path, data=None):
    """(new .a7m bytes or None, {asset rel path: bytes}, reports) for one island .a7m (read-only).  data = archive
    bytes to patch (default: the file); the mesh tiles / height pages are read from <a7m dir>/_gamedata/<stem>."""
    if not enabled():
        return None, {}, []
    import rda_writer
    import ogdata
    import river_surface as RS
    from native_io import db
    data = Path(a7m_path).read_bytes() if data is None else data
    parts = rda_writer.read_rda(data)
    game = db.parse(parts['gamedata.data'])
    render = db.parse(parts['rd3d.data'])
    dims = tuple(int.from_bytes(ogdata.field(render, a, 'CoarseHeightMap'), 'little') for a in ('height', 'width'))
    h_i16 = np.frombuffer(ogdata.field(render, 'map', 'CoarseHeightMap'), '<i2').reshape(dims).copy()
    h = h_i16/256.
    curves = RS.read_rivers(game)
    plans = []
    h_work = h.copy()
    covered = lake_covered(game)
    for k, curve in enumerate(curves):
        if k in covered:
            # hotfix 0.12.4 (GitHub #3, XL-0007 river 1): S1 already put a lake into this crater.  The outline raster
            # sees a few more rim cells than S1 and could call it a breach; apply_game would then skip the crater
            # ('a lake object already covers the crater') and the closed plan would have no lake -> ValueError.
            pl = dict(status='no-breach', reason='S1 lake already covers the crater', h2=None, crater=None)
        else:
            with outline_cells():
                pl = plan(h_work, curve, curves)
        pl['river'] = k
        pl['head_xyz'] = [round(float(v), 3) for v in curve.p[0]]
        plans.append(pl)
        if pl['status'] == 'closed':
            h_work = pl['h2']
    new_i16 = quantise(h_work, h_i16)
    if not (new_i16 != h_i16).any():
        return None, {}, plans
    patch_render(render, new_i16)
    patch_gameplay(game, h_i16, new_i16)
    with outline_cells():
        reports = L.apply_game(game, new_i16/256.)
    lakes = {r['river']: r for r in reports}
    for pl in plans:
        r = lakes.get(pl['river'])
        pl['lake_added'] = bool(r and r.get('changed'))
        if r and r.get('changed'):
            pl['lake_id'] = r['id']
            pl['lake_report'] = {k: v for k, v in r.items() if not k.startswith('_') and k != 'outline'}
            pl['_lake'] = r['_lake']
    if any(pl['status'] == 'closed' and not pl['lake_added'] for pl in plans):
        raise ValueError('closed breach without lake after quantisation')
    parts['gamedata.data'] = db.build(game)
    parts['rd3d.data'] = db.build(render)
    binary = rda_writer.write_rda(parts)
    if rda_writer.read_rda(binary) != parts:
        raise ValueError('archive round-trip failed')
    gd = Path(a7m_path).parent/'_gamedata'/Path(a7m_path).stem
    assets = patch_assets(gd, h_i16, new_i16)
    return binary, assets, plans


def after_s1(path, binary, reports, write=True):
    """Generator hook (island_terrain.patch_island, after spring_s1.patch_bytes): close the rim breaches of the
    spring craters S1 could not fill, write the changed mesh tiles / height pages next to the island and return
    (archive bytes or None, reports) like spring_s1.  SPRING_S2_OFF=1 returns the S1 result unchanged."""
    if not enabled():
        return binary, reports
    new, assets, plans = patch_island(path, binary)
    if new is None:
        return binary, reports
    gd = Path(path).parent/'_gamedata'/Path(path).stem
    keep = None
    if not write:
        # hotfix 0.12.4: a read-only caller (zusatzinsel.check_island patches the SOURCE build to compare) must not
        # change the build's mesh tiles / height pages - a later export of that build failed the terrain check.
        # The caller gets the new files as {'s2_assets': {rel: bytes}} in the reports instead.
        keep, assets = assets, {}
    old = {rel: (gd/rel).read_bytes() for rel in assets if (gd/rel).is_file()}
    try:
        for rel, b in assets.items():
            (gd/rel).write_bytes(b)
    except Exception:
        # hotfix 0.12.4 (#3): the caller drops the basins and keeps the unpatched archive - mesh / pages back too
        for rel in assets:
            try:
                if rel in old:
                    (gd/rel).write_bytes(old[rel])
                else:
                    (gd/rel).unlink()
            except OSError:
                pass
        raise
    if keep:
        reports = list(reports) + [dict(s2_assets=keep)]
    return new, list(reports) + [{k: v for k, v in p.items() if k in (
        'river', 'status', 'reason', 'gaps', 'ring', 'strip_vertices', 'strip_max_raise', 'lake_added', 'lake_id')}
        for p in plans]
