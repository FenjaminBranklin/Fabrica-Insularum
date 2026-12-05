"""Spring S1: fill the round spring crater behind the waterfall lip with a SECOND water object - nothing else.

the tester 05.12.: the existing pool water fills only the front of the crater (flat cap of the river head), the back is
dry sand.  OG (roman_island_large_01, donor of the spring module L01-q2) covers that very pool with a LAKE object
(guid 1001607, closed Bezier outline at constant height, x 268-292 z 255-284, level 28.70) under the river head
(level 29.00).  The generator keeps only the river.  This step adds one lake object per spring crater:

  crater   Ship Q1 crater detection (spring_crater.survey): bed below the head water level behind the cap line, inside a
           closed rim (or cut at a breach neck / the module template).
  level    head water level minus DROP.  OG puts every lake slightly below the river heads inside it (+0.02..+0.40 m,
           XL-03 pool +0.05..+0.08 m, results/og_lake_survey.txt); 5 cm reads as the same height, but is not coplanar.
  outline  star polygon around the crater: rays from its centre stop at the first cell that is neither crater, the
           first OVERLAP tile of the old river water (seam, hidden under the river surface), nor ground above the
           lake level (bank, hides the lake).  Smooth closed Bezier (Catmull-Rom handles), all points at the level.
  proof    rasterised outline: 0 cells outside that allowed area, 0 wall cells (visible lake next to lower ground that
           is neither lake nor old river), visible new water only inside the crater mask.
The existing river object and every other node stay byte-identical; only the new object (and, if the document lacks
them, the names 'Lake' / 'ScatterStrength' in its name tables) is added.  SPRING_S1_OFF=1 disables the step.
"""
import os
import struct

import numpy as np
from scipy.ndimage import binary_dilation

import spring_crater as Q

ENV = 'SPRING_S1_OFF'
VERSION = 's1.1'
STEP = Q.STEP
DROP = float(os.environ.get('S1_LAKE_DROP', '0.05'))   # m below the head water level
OVERLAP = 1.0        # tiles of old river water (downstream of the cap) the lake reaches under the river
DRY = .02            # m: ground this much above the lake level hides it (bank)
EPS = Q.EPS          # m: water this much above the terrain is visible
WALL_TOL = .05       # m: lower ground next to visible lake that is at most this much below the lake is not a wall
BANK = 1.5           # tiles: the outline reaches at most this far beyond the crater / seam along a ray
RAYS = 72
SAMPLES = 8          # Bezier samples per outline segment for the raster proof
ITER = 60
MIN_COVER = .80      # share of the fillable crater the lake must cover, else no lake
LAKE_GUID = 1001607
ID_BASE = 0x5100     # counter of new object ids (generator objects use 0x2000+, V18 reid 0x300+, slots 0xE00+)
EIGHT = np.ones((3, 3), bool)

# OG lake object of pool L01-q2 (roman_island_large_01, AreaManagerData node 45627, og_lake_template.py), without
# its control points.  ID, Position, Minimum and Maximum are replaced; the control points go into BezierCurve.
LAKE_TEMPLATE = (
    ('open', None, ''),
    ('attr', 'guid', '87480f00'),
    ('attr', 'ID', 'e612000001009080'),
    ('attr', 'Position', '35da9143af97e541d03b8643'),
    ('attr', 'OwnerProfile', '22000000'),
    ('open', 'Mesh', ''),
    ('open', 'Flags', ''),
    ('attr', 'flags', '01000000'),
    ('close', None, ''),
    ('attr', 'DyeColorDetail', 'ad68a0ff'),
    ('open', 'SequenceData', ''),
    ('attr', 'CurrentSequenceStartTime', '0000000000000000'),
    ('open', 'CurrentSequenceID', ''),
    ('close', None, ''),
    ('open', 'IdleSequenceID', ''),
    ('close', None, ''),
    ('close', None, ''),
    ('attr', 'Orientation', '0000000000000000000000000000803f'),
    ('close', None, ''),
    ('open', 'BezierPath', ''),
    ('open', 'Path', ''),
    ('attr', 'Minimum', 'c70c8643fa95e541141e7f43'),
    ('attr', 'Maximum', '35da914304ade5412a0e8e43'),
    ('open', 'BezierCurve', ''),
    ('close', None, ''),
    ('close', None, ''),
    ('close', None, ''),
    ('open', 'Lake', ''),
    ('attr', 'WaveIntensity', '3333333f'),
    ('attr', 'ShallowDepth', 'cdcccc3e'),
    ('attr', 'AbsorptionShallow', '9a99993e'),
    ('attr', 'ColorShallow', 'd9d8583fd7d6563fcccb4b3f'),
    ('attr', 'ColorDeep', 'bbbaba3e8685053fd5d4543f'),
    ('attr', 'ScatterStrength', '9a99193f'),
    ('attr', 'ScatterColor', '8f8e8e3e0000803ff1f0703f'),
    ('attr', 'ViewDepth', '00008040'),
    ('attr', 'AbsorptionSmoothness', '9a99193f'),
    ('close', None, ''),
    ('close', None, ''),
)


def enabled():
    return os.environ.get(ENV) != '1'


def ring(points):
    """Closed Catmull-Rom Bezier through points (n,2): (p, i, o) handles in the plane."""
    p = np.asarray(points, float)
    o = (np.roll(p, -1, 0) - np.roll(p, 1, 0))/6.
    return p, -o, o


def dense_ring(p, i, o, n=SAMPLES):
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    m = len(p)
    for k in range(m):
        a, b, c, d = p[k], p[k] + o[k], p[(k+1) % m] + i[(k+1) % m], p[(k+1) % m]
        out.append(((1-t)**3)*a + 3*((1-t)**2)*t*b + 3*(1-t)*t*t*c + t**3*d)
    return np.vstack(out)


def inside(poly, pts):
    """Even-odd point-in-polygon test."""
    x, y = pts[:, 0], pts[:, 1]
    out = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for k in range(len(poly)):
        xi, yi = poly[k]
        xj, yj = poly[j]
        cross = (yi > y) != (yj > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xs = (xj - xi)*(y - yi)/(yj - yi) + xi
        out ^= cross & (x < xs)
        j = k
    return out


def raster_points(points, poly):
    """inside() limited to the bounding box of poly."""
    lo, hi = poly.min(0) - STEP, poly.max(0) + STEP
    near = ((points >= lo) & (points <= hi)).all(1)
    out = np.zeros(len(points), bool)
    out[near] = inside(poly, points[near])
    return out


def raster(crater, poly_st):
    s, t = crater.s, crater.t
    pts = np.column_stack([np.repeat(s, len(t)), np.tile(t, len(s))])
    return raster_points(pts, poly_st).reshape(len(s), len(t))


class Lake:
    def __init__(self, crater, level, p_st, i_st, o_st, lake, allowed, report):
        self.crater, self.level, self.lake, self.allowed, self.report = crater, level, lake, allowed, report
        c = crater

        def vec(q):
            return q[:, :1]*c.direction + q[:, 1:2]*c.cross

        xz, ixz, oxz = c.origin + vec(p_st), vec(i_st), vec(o_st)
        n = len(xz)
        self.p = np.column_stack([xz[:, 0], np.full(n, level), xz[:, 1]]).astype('f4')
        self.i = np.column_stack([ixz[:, 0], np.zeros(n), ixz[:, 1]]).astype('f4')
        self.o = np.column_stack([oxz[:, 0], np.zeros(n), oxz[:, 1]]).astype('f4')
        self.outline_st = dense_ring(p_st, i_st, o_st)


def outline_xz(p, i, o):
    """Dense outline (m,2) of a stored lake curve (world x, z)."""
    return dense_ring(np.asarray(p, float)[:, [0, 2]], np.asarray(i, float)[:, [0, 2]],
                      np.asarray(o, float)[:, [0, 2]])


def regions(crater, level):
    c = crater
    s = np.broadcast_to(c.s[:, None], c.floor.shape)
    front = s <= OVERLAP + 1e-6
    seam = c.old & front & (s >= -1e-6)
    dry = c.floor >= level + DRY
    fill = c.mask & (c.floor < level - EPS)
    allowed = front & (c.mask | seam | dry)
    return seam, dry, fill, allowed


def check(crater, level, lake, allowed):
    """(cells outside the allowed area, wall cells, visible new water outside the crater mask) - bool rasters."""
    c = crater
    visible = lake & (c.floor < level - EPS) & ~c.old
    foreign = ~lake & (c.floor < level - WALL_TOL) & ~c.old
    wall = visible & binary_dilation(foreign, EIGHT)
    return lake & ~allowed, wall, visible & ~c.mask


def fit_lake(h, curve, debug=None):
    """(Lake, crater, report) or (None, crater or None, reason) for one river head."""
    crater = Q.survey(h, curve)
    if crater is None:
        return None, None, 'no dry bed behind the head'
    if not crater.mask.any() or crater.tiles < Q.MIN_TILES or \
            float((crater.level - crater.floor[crater.mask]).max()) < Q.MIN_DEPTH:
        return None, crater, 'no pool: dry bed below %g tiles or shallower than %g m' % (Q.MIN_TILES, Q.MIN_DEPTH)
    if not crater.closed:
        return None, crater, 'bed behind the head is open (no closed rim, no template crater)'
    level = crater.level - DROP
    seam, dry, fill, allowed = regions(crater, level)
    if not fill.any():
        return None, crater, 'no crater bed below the lake level'
    s, t = crater.s, crater.t
    core = fill | (seam & np.broadcast_to(s[:, None] <= STEP/2, seam.shape))
    ii, jj = np.nonzero(core)
    centre = np.array([s[ii].mean(), t[jj].mean()])
    ang = np.linspace(0, 2*np.pi, RAYS, endpoint=False)
    dirs = np.column_stack([np.cos(ang), np.sin(ang)])
    steps = np.arange(0, np.hypot(np.ptp(s), np.ptp(t)), STEP/2)

    def cell(q):
        a = np.round((q[..., 0] - s[0])/STEP).astype(int)
        b = np.round((q[..., 1] - t[0])/STEP).astype(int)
        ok = (a >= 0) & (a < len(s)) & (b >= 0) & (b < len(t))
        return a.clip(0, len(s)-1), b.clip(0, len(t)-1), ok

    radius = np.zeros(RAYS)
    for k, d in enumerate(dirs):
        a, b, ok = cell(centre + steps[:, None]*d)
        good = ok & allowed[a, b]
        stop = len(steps) if good.all() else int(np.argmin(good))
        reach = core[a[:stop], b[:stop]] | crater.mask[a[:stop], b[:stop]]
        last = steps[np.flatnonzero(reach)[-1]] if reach.any() else 0.
        r_exit = steps[stop-1] if stop > 0 else 0.
        radius[k] = max(STEP, min(r_exit - STEP/2, last + BANK))
    for it in range(ITER):
        p_st, i_st, o_st = ring(centre + radius[:, None]*dirs)
        lake = raster(crater, dense_ring(p_st, i_st, o_st))
        outside, wall, stray = check(crater, level, lake, allowed)
        bad = outside | stray          # fixed by pulling the outline in; a wall is not (it sits at the crater edge)
        if debug is not None:
            if it == 0:
                debug.update(first_lake=lake, first_wall=wall)
            debug.update(lake=lake, wall=wall, outside=outside, allowed=allowed, fill=fill, seam=seam, level=level)
        if not bad.any():
            break
        bi, bj = np.nonzero(bad)
        th = np.arctan2(t[bj] - centre[1], s[bi] - centre[0]) % (2*np.pi)
        for k in np.unique(np.round(th/(2*np.pi/RAYS)).astype(int) % RAYS):
            for q in (k-1, k, k+1):
                radius[q % RAYS] = max(STEP, radius[q % RAYS] - STEP/2)
    else:
        return None, crater, 'no outline inside the basin (%d outside, %d stray cells)' % (
            int(outside.sum()), int(stray.sum()))
    if wall.any():
        drop = float((level - crater.floor[binary_dilation(wall, EIGHT) & ~lake & ~crater.old]).max())
        return None, crater, 'rim breach: lake would end in a wall over lower ground (%.2f tiles, up to %.2f m)' % (
            float(wall.sum()*STEP), drop)
    cover = float((fill & lake).sum())/max(int(fill.sum()), 1)
    report = dict(level=round(float(level), 4), head_level=round(float(crater.level), 4), drop=DROP,
                  crater_tiles=round(crater.tiles, 3), fillable_tiles=round(float(fill.sum()*STEP**2), 3),
                  filled_tiles=round(float((fill & lake).sum()*STEP**2), 3), cover=round(cover, 4),
                  dry_left_tiles=round(float((fill & ~lake).sum()*STEP**2), 3),
                  seam_tiles=round(float((lake & seam).sum()*STEP**2), 3),
                  lake_tiles=round(float(lake.sum()*STEP**2), 3), points=RAYS, iterations=it,
                  neck=float(crater.neck), open_edge=round(float(crater.open_edge), 2))
    if cover < MIN_COVER:
        return None, crater, 'outline covers only %.0f %% of the crater bed' % (100*cover)
    return Lake(crater, level, p_st, i_st, o_st, lake, allowed, report), crater, report


def RS_unit(curve):
    """Unit flow direction of a river head (as crater_q1.frame)."""
    return Q.frame(curve)[1]


# ---- FileDB ----------------------------------------------------------------------------------------------------

def _tag(doc, name):
    if name is None:
        return 1
    for k, n in doc.tags.items():
        if n == name:
            return k
    k = max([t for t in doc.tags if t < 32768] + [1]) + 1
    doc.tags[k] = name
    return k


def _attr(doc, name):
    for k, n in doc.attrs.items():
        if n == name:
            return k
    k = max(list(doc.attrs) + [32767]) + 1
    doc.attrs[k] = name
    return k


def used_ids(game):
    """Every 8-byte attribute value of the gamedata document and of its AreaManagerData blobs."""
    from native_io import attributes, db
    out = set()
    for _, n, b, s in attributes(game):
        if len(b) == 8:
            out.add(bytes(b))
        if n == 'Data' and s and 'AreaManagerData' in s:
            for _, _, v, _ in attributes(db.parse(b)):
                if len(v) == 8:
                    out.add(bytes(v))
    return out


def lake_nodes(doc, lake, oid):
    """Node list of one new lake object in the tag / attribute ids of doc (missing names are added)."""
    nodes = []
    p = lake.p
    for kind, name, data in LAKE_TEMPLATE:
        if kind == 'close':
            nodes.append(('close', 0, b''))
            continue
        if kind == 'open':
            nodes.append(('open', _tag(doc, name), b''))
            if name == 'BezierCurve':
                for k in range(len(p)):
                    nodes.append(('open', 1, b''))
                    for nm, v in (('p', p[k]), ('i', lake.i[k]), ('o', lake.o[k])):
                        nodes.append(('attr', _attr(doc, nm), struct.pack('<3f', *v)))
                    nodes.append(('close', 0, b''))
            continue
        value = bytes.fromhex(data)
        if name == 'ID':
            value = struct.pack('<Q', oid)
        elif name == 'Position':
            value = struct.pack('<3f', *p[0])
        elif name == 'Minimum':
            value = struct.pack('<3f', *p.min(0))
        elif name == 'Maximum':
            value = struct.pack('<3f', *p.max(0))
        nodes.append(('attr', _attr(doc, name), value))
    return nodes


def object_span(doc, curve_start):
    """(first, last) node of the object that holds the BezierCurve at curve_start."""
    from native_io import end
    gid = doc.attr_id('guid')
    k = curve_start
    while not (doc.nodes[k][0] == 'open' and doc.nodes[k+1][0] == 'attr' and doc.nodes[k+1][1] == gid):
        k -= 1
    return k, end(doc, k)


def existing_lakes(doc):
    """Outlines (x, z) of the lake objects already in an AreaManagerData document."""
    out = []
    if 'guid' not in doc.attrs.values():
        return out
    gid = doc.attr_id('guid')
    from native_io import end
    for k, (kind, tag, data) in enumerate(doc.nodes):
        if kind == 'attr' and tag == gid and struct.unpack('<i', data)[0] == LAKE_GUID:
            stop = end(doc, k-1)
            pts = [struct.unpack('<3f', d)[::2] for kd, t, d in doc.nodes[k:stop]
                   if kd == 'attr' and doc.attrs.get(t) == 'p']
            if len(pts) >= 3:
                out.append(np.array(pts))
    return out


def apply_game(game, h, side=None):
    """Add one lake per spring crater to a parsed gamedata document in place.  -> list of per-river reports
    (keys starting with '_' hold the Lake / Crater objects for renders)."""
    from native_io import db, replace
    from river_surface import _read_inner, _curve_records
    import sector_ids

    side = side or sector_ids.world_side(game, 512)
    taken = used_ids(game)
    counter = ID_BASE
    reports = []
    number = 0
    for index, doc in _read_inner(game):
        todo = []
        present = existing_lakes(doc)
        for start, _end, curve in _curve_records(doc):
            head = curve.p[0, [0, 2]] - 2.*RS_unit(curve)
            if any(inside(poly, head[None])[0] for poly in present):
                reports.append(dict(river=number, head=[round(float(v), 3) for v in curve.p[0]], changed=False,
                                    reason='a lake object already covers the crater', _lake=None, _crater=None))
                number += 1
                continue
            lake, crater, info = fit_lake(h, curve)
            row = dict(river=number, head=[round(float(v), 3) for v in curve.p[0]], w0=round(float(curve.w[0]), 2))
            number += 1
            if lake is None:
                row.update(changed=False, reason=info, crater_tiles=round(crater.tiles, 3) if crater else 0.)
            else:
                while True:
                    oid = sector_ids.new_id(counter, float(lake.p[0, 0]), float(lake.p[0, 2]), side)
                    counter += 1
                    if struct.pack('<Q', oid) not in taken:
                        break
                taken.add(struct.pack('<Q', oid))
                row.update(changed=True, id='%016x' % oid, **info,
                           outline=[[round(float(v), 3) for v in q] for q in lake.p])
                todo.append((start, lake, oid))
            row['_lake'], row['_crater'] = lake, crater
            reports.append(row)
        for start, lake, oid in sorted(todo, key=lambda r: -r[0]):
            first, last = object_span(doc, start)
            doc.nodes[last+1:last+1] = lake_nodes(doc, lake, oid)
        if todo:
            payload = db.build(doc)
            replace(game, index, payload)
            replace(game, index-1, struct.pack('<I', len(payload)))
    return reports


def patch_bytes(data):
    """(replacement archive bytes or None, reports) for the bytes of one island .a7m."""
    if not enabled():
        return None, []
    import rda_writer
    from native_io import db
    import ogdata
    parts = rda_writer.read_rda(data)
    game = db.parse(parts['gamedata.data'])
    render = db.parse(parts['rd3d.data'])
    dims = tuple(int.from_bytes(ogdata.field(render, a, 'CoarseHeightMap'), 'little') for a in ('height', 'width'))
    h = np.frombuffer(ogdata.field(render, 'map', 'CoarseHeightMap'), '<i2').reshape(dims)/256.
    reports = apply_game(game, h)
    if not any(r['changed'] for r in reports):
        return None, reports
    parts['gamedata.data'] = db.build(game)
    binary = rda_writer.write_rda(parts)
    if rda_writer.read_rda(binary) != parts:
        raise ValueError('archive round-trip failed')
    return binary, reports
