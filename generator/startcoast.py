"""SC: Coastline_StartCoast for generated islands (tester 02.12.: "generierte XL muessen echte Startinseln sein koennen").

The game spawns the start Kontor and the start ship at the Coastline_StartCoast object (AreaManagerData GUID 32617)
of the start island (task d15bd65571, <project>/source/generator-startkontor/README.md).  Generated XL islands (built on
OG roman_island_extralarge_04, which has 4 plain Coastline curves and no start coast) and VS islands have none, M
islands neither; generated L / S / VM inherit one from their OG template.  Measured on OG
(<project>/source/generator-startcoast/README.md): the start coast of OG XL01 / XL02 / every OG L is one of the
island's harbour curves - the same object layout as a Coastline (1003910), only the guid differs (no other reference
to it in the a7m, rd3d or a7minfo) - and it lies at the harbour bay with the most flat building land behind it.

So the island side fix converts ONE harbour curve per island into the start coast (guid 1003910 -> 32617, 4 bytes in
the AreaManagerData payload; object id, curve, terrain and every other byte of the island stay as they are):
  * candidates = harbour curves that are a usable Kontor site by the startkontor.py rule (median of the curve 0.5-6
    tiles inland of the waterline, 10th percentile >= -1, >= 60 % of the points with open sea 12 tiles out) and
    have at least one Kontor pad of vulkan_b4.harbours (6 x 6 flat building land + quay water + open sea);
  * among them the one with the most flat building land (area 8193, dry, grade <= .25, off the river) within
    HINTER_R tiles of the curve (Kontor + road + first houses), ties: more Kontor pads, longer curve;
  * an island that already has a usable start coast is left unchanged; a start coast that is no usable site is
    turned back into a Coastline when another curve is usable;
  * the a7minfo StartCoastDirection is set to the seaward direction of the new start coast with the OG offset
    (measured on the OG start islands, SCD_OFFSET).
Classes: XL, L (SC_CLASSES, comma list; R1: VS keeps its plain Coastline); OG M islands are IslandType Normal (never Starter), so M is not
converted by default.  Switch: SC_OFF=1 = old export (no start coast written).

    python startcoast.py measure [--og] [a7m ...] [--json out]   harbour-curve table (OG start islands / files)
    python startcoast.py island <a7m> [...]                     choice per island (dry run)
    python startcoast.py retrofit <island mod folder | package zip | folder of mods> <out> [--only XL-0139,...]
                                                                existing island mods get the start coast: a7m
                                                                decoded -> guid -> encoded, a7minfo direction;
                                                                terrain payloads checked identical
"""
import json
import math
import os
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
VERSION = 'sc.1'
ON = os.environ.get('SC_OFF') != '1'
# R1 (04.12.): VS dropped from the default.  A generated VS has ONE harbour curve; converting it left the island
# without a plain Coastline (OG VS small_01: one Coastline, no start coast) and the tester got no Kontor button at
# the volcanic islands.  IslandType VolcanicIsland is never a start island, so VS needs no start coast.
CLASSES = tuple(c.strip() for c in os.environ.get('SC_CLASSES', 'XL,L').split(',') if c.strip())
# V10 (04.12.): VS with only a plain Coastline (R1) and VS with only a start coast (before R1) both gave no Kontor.
# Every volcanic island that gave one (OG small_02 in V5 C, VM-0943 in V8) has BOTH objects.  PAIR_CLASSES get the
# OG small_02 pair: a Coastline_StartCoast added as a clone of their best plain Coastline (new id, same curve); the
# Coastline and every other byte stay.  OG StartCoast = OG Coastline except the guid (shipv10/objcmp.py), so the clone
# is a real object.  Switch: SC_PAIR_CLASSES= (empty) = R1 behaviour.
PAIR_CLASSES = tuple(c.strip() for c in os.environ.get('SC_PAIR_CLASSES', 'VS').split(',') if c.strip())
COAST, START_COAST = 1003910, 32617
SEA_PROBE = 12.                 # tiles seaward that must be open sea (startkontor.py rule)
SD_MIN, SD_MAX = .5, 6.         # curve median inland of the waterline (tiles; OG 1.7-2.9)
SD_P10_MIN = -1.                # 10th percentile: the curve may not run out into the sea
SEA_SHARE_MIN = .6              # share of curve points with open sea SEA_PROBE tiles out
HINTER_R = 30.                  # tiles around the curve: Kontor (8 x 7) + road + first houses (OG start area, README)
PAD_GRADE = .25                 # m/half-tile max grade of building land (vulkan_b4.harbours pad)
SCD_OFFSET = .42                # a7minfo StartCoastDirection = seaward angle + offset (OG circular mean, 10 start
                                # islands, spread -.8..+.74, README)
SHAPE = os.environ.get('SC_SHAPE_OFF') != '1'
SC_SEG = 11.5                   # tiles between start-coast control points (OG start coasts 7.6-19.8, median 11.5;
                                # generated K2 curves 6): the chosen curve is re-stationed on its own track
TRIM_MIN = 30.                  # tiles: shortest trimmed start coast (OG start coasts 37-83, OG coasts >= 25)
SHAPE_P10_MIN = 1.              # re-stationed curve kept only when its 10th percentile stays >= 1 tile inland (OG
                                # start coasts >= 1.22), else the K2 stations stay


def _ws():
    sys.path[:0] = [p for p in (str(BASE), str(BASE/'work/r3')) if p not in sys.path]
    import ogdata  # noqa: F401  (sys.path for native_io / rda_writer)
    import vulkan_b4
    return vulkan_b4


# ============================================================================================ curves of one island
def _amd(G):
    """[(index of the Data attribute, parsed AreaManagerData doc)] of an island gamedata doc."""
    _ws()
    from native_io import attributes, db
    return [(i, db.parse(b)) for i, n, b, s in attributes(G)
            if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]


def harbour_objects(G, docs=None):
    """[dict(oid, guid, doc_no, guid_node, P control points, H out handles, pts sampled 1 tile)] in document order."""
    B = _ws()
    import slots_r3b as S3
    from native_io import attributes
    out = []
    for k, (_, doc) in enumerate(docs or _amd(G)):
        rows = list(attributes(doc))
        for oid, (j, fin, guid) in S3._object_ranges(doc).items():
            if guid not in (COAST, START_COAST):
                continue
            data = [r for r in rows if j < r[0] < fin]
            gnode = next(r[0] for r in data if r[1] == 'guid' and len(r[2]) == 4)
            cur = [r for r in data if r[3] and 'BezierCurve' in r[3]]
            P = np.array([struct.unpack('<fff', r[2]) for r in cur if r[1] == 'p'], float)
            Hd = np.array([struct.unpack('<fff', r[2]) for r in cur if r[1] in ('i', 'o') and len(r[2]) == 12], float)
            O = np.array([struct.unpack('<fff', r[2]) for r in cur if r[1] == 'o' and len(r[2]) == 12], float)
            D = np.array([struct.unpack('<ff', r[2]) for r in cur if r[1] == 'd' and len(r[2]) == 8], float)
            if len(P) < 2:
                continue
            import kontor_k2 as K
            out.append(dict(oid=oid, guid=guid, doc_no=k, guid_node=gnode, P=P, D=D,
                            O=O if len(O) == len(P) else K.handles(P),
                            pts=B.sample_bezier(P, Hd)))
    return out


def island_fields(G):
    """Grids of one island (tile grid n x n unless noted): hg (half-tile heights), sd (half-tile signed waterline
    distance, tiles, + inland), sea (half-tile open sea), pad (flat building land), river distance."""
    B = _ws()
    from scipy.ndimage import distance_transform_edt as edt, label, maximum_filter
    hg = B.heights(G)
    dry2 = hg > 0
    sd = (edt(dry2)-edt(~dry2))*.5
    lab, _ = label(~dry2)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sea = np.isin(lab, edge[edge > 0]).astype(np.float32)
    area = B.area_ids(G)
    n = area.shape[0]
    river = B.river_mask(G, n)
    hc = hg[1::2, 1::2][:n, :n]
    gz, gx = np.gradient(hg, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]
    rd = edt(~river) if river.any() else np.full((n, n), 99.)
    pad = (area == 8193) & (hc > 0) & (grade <= PAD_GRADE) & (rd >= 4)
    return dict(hg=hg, sd=sd, sea=sea, gz_gx=np.gradient(sd), area=area, river=river, pad=pad, n=n)


def _smp(f, x, z, order=1):
    from scipy.ndimage import map_coordinates
    return map_coordinates(f, [np.asarray(z, float)*2, np.asarray(x, float)*2], order=order, mode='nearest')


def curve_rows(G, F=None, objs=None):
    """Kontor-site values of every harbour curve: startkontor.coast_rows values (sd_med / sd_p10 / sea_share /
    kontor_site_ok), shape (control points, length, control spacing), Kontor pads (vulkan_b4.harbours), flat
    building land within HINTER_R tiles (hinter_tiles) and the seaward angle (radians, atan2(z, x))."""
    B = _ws()
    from scipy.ndimage import binary_dilation
    F = F or island_fields(G)
    objs = objs if objs is not None else harbour_objects(G)
    gz, gx = F['gz_gx']
    n = F['n']
    curves = [(o['oid'], o['guid'], o['pts'], []) for o in objs]
    try:
        hb = {r['id']: r for r in B.harbours(curves, F['hg'], F['area'], F['river'])['b4_harbour_detail']}
    except Exception as e:                                   # the pad test is informative, never fatal
        hb = {}
        print('startcoast: harbours() failed:', e)
    rows = []
    for o in objs:
        pts = o['pts']
        x, z = pts[:, 0], pts[:, 2]
        s = _smp(F['sd'], x, z)
        nx, nz = -_smp(gx, x, z), -_smp(gz, x, z)
        nn = np.hypot(nx, nz)+1e-9
        ahead = _smp(F['sea'], x+SEA_PROBE*nx/nn, z+SEA_PROBE*nz/nn, 0) > .5
        seg = np.hypot(*np.diff(pts[:, [0, 2]], axis=0).T)
        cseg = np.hypot(*np.diff(o['P'][:, [0, 2]], axis=0).T)
        near = np.zeros((n, n), bool)
        near[np.clip(z.astype(int), 0, n-1), np.clip(x.astype(int), 0, n-1)] = True
        zone = binary_dilation(near, iterations=int(HINTER_R)) if HINTER_R else near
        r = dict(id=hex(o['oid']), guid=o['guid'], start=o['guid'] == START_COAST, ctrl=len(o['P']),
                 length=round(float(seg.sum()), 1), ctrl_spacing=round(float(np.median(cseg)), 1),
                 sd_med=round(float(np.median(s)), 2), sd_p10=round(float(np.percentile(s, 10)), 2),
                 sea_share=round(float(ahead.mean()), 2),
                 kontor_pads=int(hb.get(str(o['oid']), {}).get('away_from_mouth', -1)),
                 mouth_dist=hb.get(str(o['oid']), {}).get('mouth_dist'),
                 hinter_tiles=int((F['pad'] & zone).sum()),
                 seaward=round(float(math.atan2(np.mean(nz/nn), np.mean(nx/nn))), 3),
                 mid=[round(float(pts[len(pts)//2, 0]), 1), round(float(pts[len(pts)//2, 2]), 1)])
        r['kontor_site_ok'] = bool(SD_MIN <= r['sd_med'] <= SD_MAX and r['sd_p10'] >= SD_P10_MIN
                                   and r['sea_share'] >= SEA_SHARE_MIN)
        rows.append(r)
    return rows


def usable(r):
    return r['kontor_site_ok']


def score(rows):
    """Start-coast score per curve: Kontor pads / island max + flat building land within HINTER_R / island max
    (the biggest harbour bay with the most flat hinterland; picks the OG start coast on 9 of 10 OG start islands)."""
    mp = max([r['kontor_pads'] for r in rows]+[1])
    mh = max([r['hinter_tiles'] for r in rows]+[1])
    return [max(r['kontor_pads'], 0)/mp+r['hinter_tiles']/mh for r in rows]


def choose(rows):
    """Index of the harbour curve that becomes the start coast (None = none usable): usable Kontor site (startkontor
    rule), curves with a Kontor pad first, then the highest score."""
    cand = [k for k, r in enumerate(rows) if usable(r)]
    if not cand:
        return None
    sc = score(rows)
    return max(cand, key=lambda k: (rows[k]['kontor_pads'] > 0, round(sc[k], 4), rows[k]['length']))


# ============================================================================================ apply
def _curve(doc, oid):
    """(attribute rows of the object, P, O handles, D directions, p/i/o/d group layout) of one harbour curve."""
    import kontor_k2 as K
    from native_io import attributes
    import slots_r3b as S3
    j, fin, _ = S3._object_ranges(doc)[oid]
    data = [r for r in attributes(doc) if j < r[0] < fin]
    cur = [r for r in data if r[3] and 'BezierCurve' in r[3]]
    P = np.array([struct.unpack('<fff', r[2]) for r in cur if r[1] == 'p'], float)
    O = np.array([struct.unpack('<fff', r[2]) for r in cur if r[1] == 'o' and len(r[2]) == 12], float)
    D = np.array([struct.unpack('<ff', r[2]) for r in cur if r[1] == 'd' and len(r[2]) == 8], float)
    return data, P, O if len(O) == len(P) else K.handles(P), D, K._groups(doc, data)


def _track(P, O):
    """Old Bezier track (~.25 tile steps) and its arc length."""
    import kontor_k2 as K
    B = K.bezier(P, O)
    return B, np.r_[0, np.cumsum(np.hypot(*np.diff(B[:, [0, 2]], axis=0).T))]


def restation(P, O, D, F, window=None, segs=(SC_SEG,)):
    """Control points every ~seg tiles on the old track (inside window = (arc from, arc to) if given), handles like
    kontor_k2, 'd' of the nearest old control point.  First seg whose curve keeps p10 >= SHAPE_P10_MIN wins.
    (Q, H, DQ, info) or (None, None, None, info)."""
    import kontor_k2 as K
    B, arc = _track(P, O)
    a0, a1 = window or (0., arc[-1])
    info = {}
    for seg in segs:
        m = max(3, int(math.ceil((a1-a0)/seg))+1)
        Q = np.column_stack([np.interp(np.linspace(a0, a1, m), arc, B[:, c]) for c in range(3)])
        if window is None and len(Q) >= len(P):
            return None, None, None, dict(why='already at OG spacing', ctrl=len(P))
        H = K.handles(Q)
        pts = K.bezier(Q, H, 1.)
        p10 = float(np.percentile(_smp(F['sd'], pts[:, 0], pts[:, 2]), 10))
        info = dict(seg=seg, ctrl=len(Q), p10=round(p10, 2))
        if p10 >= SHAPE_P10_MIN:
            near = np.argmin(np.hypot(*(Q[:, None, [0, 2]]-P[None, :, [0, 2]]).transpose(2, 0, 1)), axis=1)
            return Q, H, D[near], info
    return None, None, None, dict(info, why='re-stationed curve would leave the shore band')


def trim_window(P, O, F, min_len=None):
    """Longest stretch of a curve that is a Kontor site (>= SD_MIN inland, open sea SEA_PROBE out): (from, to) arc
    length with 1 tile margin, or None when shorter than TRIM_MIN."""
    gz, gx = F['gz_gx']
    B, arc = _track(P, O)
    x, z = B[:, 0], B[:, 2]
    s = _smp(F['sd'], x, z)
    nx, nz = -_smp(gx, x, z), -_smp(gz, x, z)
    nn = np.hypot(nx, nz)+1e-9
    good = (s >= SD_MIN) & (_smp(F['sea'], x+SEA_PROBE*nx/nn, z+SEA_PROBE*nz/nn, 0) > .5)
    best, k = None, 0
    while k < len(good):
        if not good[k]:
            k += 1
            continue
        e = k
        while e+1 < len(good) and good[e+1]:
            e += 1
        if best is None or arc[e]-arc[k] > best[1]-best[0]:
            best = (float(arc[k]), float(arc[e]))
        k = e+1
    if best is None or best[1]-best[0]-2 < (min_len or TRIM_MIN):
        return None
    return best[0]+1, best[1]-1


def plan_game(G, F=None):
    """(objs, rows, plan) for one island gamedata doc.  plan action: 'keep' (a usable start coast exists), 'convert'
    (start = curve index, demote = start coasts that are no Kontor site, window = trimmed stretch or None), 'none'."""
    objs = harbour_objects(G)
    rows = curve_rows(G, F, objs)
    starts = [k for k, r in enumerate(rows) if r['start']]
    if any(rows[k]['kontor_site_ok'] for k in starts):
        return objs, rows, dict(action='keep', start=next(k for k in starts if rows[k]['kontor_site_ok']))
    k = choose([dict(r, kontor_site_ok=r['kontor_site_ok'] and not r['start']) for r in rows])
    if k is not None:
        return objs, rows, dict(action='convert', start=k, demote=starts, window=None)
    # fallback: no whole harbour curve is a Kontor site (part of it runs over the water) -> the start coast is the
    # longest good stretch of the best curve (the bad rest of that curve is no usable harbour anyway)
    F = F or island_fields(G)
    sc = score(rows)
    best = None
    for k, o in enumerate(objs):
        w = trim_window(o['P'], o['O'], F)
        if w is not None and (best is None or (w[1]-w[0], sc[k]) > (best[1][1]-best[1][0], sc[best[0]])):
            best = (k, w)
    if best is None:
        return objs, rows, dict(action='none')
    return objs, rows, dict(action='convert', start=best[0], demote=[s for s in starts if s != best[0]], window=best[1])


def apply_game(G, F=None):
    """Write the start coast into an island gamedata doc in place.  Report dict (rows, chosen curve, shape)."""
    _ws()
    from native_io import attributes, db, replace
    docs = _amd(G)
    F = F or island_fields(G)
    objs, rows, plan = plan_game(G, F)
    rep = dict(version=VERSION, on=ON, action=plan['action'], rows=[dict(r) for r in rows])
    if plan['action'] == 'keep':
        rep['start_coast'] = rows[plan['start']]
    if plan['action'] != 'convert' or not ON:
        return rep
    o = objs[plan['start']]
    data, P, O, D, grp = _curve(docs[o['doc_no']][1], o['oid'])
    Q = None
    if plan['window'] is not None:                   # trimmed stretch: must be re-stationed
        info = dict(why='curve layout is not p/i/o/d groups')
        if grp:
            Q, H, DQ, info = restation(P, O, D, F, plan['window'], (SC_SEG, 8., 6., 4.))
        if Q is None:
            rep['action'] = 'none'
            rep['why'] = 'trimmed stretch: ' + info.get('why', '')
            return rep
        info['trimmed'] = [round(plan['window'][0], 1), round(plan['window'][1], 1)]
    elif SHAPE and grp:
        Q, H, DQ, info = restation(P, O, D, F)
    else:
        info = dict(why='SC_SHAPE_OFF' if not SHAPE else 'curve layout is not p/i/o/d groups')
    edits = {k: COAST for k in plan['demote']}
    if o['guid'] != START_COAST:
        edits[plan['start']] = START_COAST
    touched = {o['doc_no']}
    for k, guid in edits.items():                   # guid flips first: same node count, indices stay valid
        x = objs[k]
        doc = docs[x['doc_no']][1]
        kind, tag, v = doc.nodes[x['guid_node']]
        assert kind == 'attr' and doc.attrs.get(tag) == 'guid' and int.from_bytes(v, 'little') == x['guid']
        doc.nodes[x['guid_node']] = (kind, tag, guid.to_bytes(4, 'little'))
        touched.add(x['doc_no'])
    if Q is not None:
        write_curve(docs[o['doc_no']][1], data, grp, Q, H, DQ)
        info['done'] = True
        info['spacing'] = round(float(np.median(np.hypot(*np.diff(Q[:, [0, 2]], axis=0).T))), 1)
    rep['shape'] = info
    data_idx = [i for i, n, b, s in attributes(G) if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]
    for no in sorted(touched, reverse=True):
        i = data_idx[no]
        payload = db.build(docs[no][1])
        replace(G, i, payload)
        replace(G, i-1, struct.pack('<I', len(payload)))
    new_rows = curve_rows(G, F)                       # values of the written curves
    rep['rows'] = new_rows
    rep['start_coast'] = next(r for r in new_rows if r['id'] == rows[plan['start']]['id'])
    rep['demoted'] = [rows[k]['id'] for k in plan['demote']]
    if not rep['start_coast']['kontor_site_ok']:
        rep['action'] = 'failed'
    return rep


def write_curve(doc, data, grp, Q, H, DQ):
    """Write control points Q (handles +-H, directions DQ) into one harbour-curve object (kontor_k2 layout), with
    object Position = first point and the Path Minimum / Maximum."""
    from native_io import replace
    for idx, nm, v, sc in data:
        if nm == 'Position' and sc and sc[-1] == '1' and 'BezierCurve' not in sc and len(v) == 12:
            replace(doc, idx, struct.pack('<fff', *Q[0]))
        elif nm == 'Minimum' and len(v) == 12:
            replace(doc, idx, struct.pack('<fff', *np.min(np.r_[Q-H, Q+H], 0)))
        elif nm == 'Maximum' and len(v) == 12:
            replace(doc, idx, struct.pack('<fff', *np.max(np.r_[Q-H, Q+H], 0)))
    bc, stop, group0 = grp
    aid = doc.attr_id
    nodes = []
    for k in range(len(Q)):
        nodes += [group0[0], ('attr', aid('p'), struct.pack('<fff', *Q[k])),
                  ('attr', aid('i'), struct.pack('<fff', *(-H[k]))), ('attr', aid('o'), struct.pack('<fff', *H[k])),
                  ('attr', aid('d'), struct.pack('<ff', *DQ[k])), group0[-1]]
    doc.nodes[bc+1:stop] = nodes


def start_coast_direction(seaward):
    return (seaward+SCD_OFFSET) % (2*math.pi)


def apply_meta(meta, seaward):
    """a7minfo doc: StartCoastDirection = seaward angle of the start coast + SCD_OFFSET.  Old / new value."""
    _ws()
    from native_io import attributes, replace
    old = new = None
    for i, n, b, s in list(attributes(meta)):
        if 'StartCoastDirection' in s and len(b) == 4:
            old = struct.unpack('<f', b)[0]
            new = start_coast_direction(seaward)
            replace(meta, i, struct.pack('<f', new))
    return dict(old=None if old is None else round(old, 4), new=None if new is None else round(new, 4))


def island_class(stem):
    """'XL' / 'L' / 'M' / 'S' / 'VM' / 'VS' / None from a generated island file stem (roman_island_*_r5xl0139)."""
    tail = stem.rsplit('_', 1)[-1].lower()
    for c in ('xl', 'vm', 'vs', 'l', 'm', 's'):
        if tail.startswith('r5'+c) or tail.startswith(c) and tail[len(c):].isdigit():
            return c.upper()
    w = stem.lower()
    return 'XL' if 'extralarge' in w else 'L' if '_large' in w else 'M' if 'medium' in w else 'S' if 'small' in w else None


def pair_id(G, x, z):
    """Unused OG-style object id for a new object at (x, z): low u32 = max low u32 of the AreaManagerData ids + 1,
    then 0x0001, then 0x8000 | 4*sector (as ship V6 coastfill.new_id)."""
    from native_io import attributes
    ids = [int.from_bytes(v, 'little') for _, d in _amd(G) for _, n, v, s in attributes(d) if n == 'ID' and len(v) == 8]
    low = max([x_ & 0xFFFFFFFF for x_ in ids] + [0x3000]) + 1
    import sector_ids                       # V18: OG sectors per row from the island WorldSize
    oid = sector_ids.new_id(low, x, z, sector_ids.world_side(G))
    assert oid not in ids
    return oid


def pair_game(G):
    """Add one Coastline_StartCoast next to the island's plain Coastlines (in place): a node-for-node clone of the best
    plain Coastline (choose(); else the longest) with guid 32617 and a new id.  'keep' when a start coast exists."""
    _ws()
    import slots_r3b as S3
    from native_io import db, replace
    docs = _amd(G)
    objs = harbour_objects(G, docs)
    if any(o['guid'] == START_COAST for o in objs):
        return dict(version=VERSION, action='keep')
    coast = [k for k, o in enumerate(objs) if o['guid'] == COAST]
    if not coast:
        return dict(version=VERSION, action='none')
    try:
        rows = curve_rows(G, None, objs)
        k = choose([r if i in coast else dict(r, kontor_site_ok=False) for i, r in enumerate(rows)])
    except Exception:                                 # noqa: BLE001  (no ranking -> longest curve)
        k = None
    if k is None:
        k = max(coast, key=lambda i: float(np.hypot(*np.diff(objs[i]['P'][:, [0, 2]], axis=0).T).sum()))
    o = objs[k]
    i_data, doc = docs[o['doc_no']]
    j, fin, guid = S3._object_ranges(doc)[o['oid']]
    assert guid == COAST
    oid = pair_id(G, o['P'][0][0], o['P'][0][2])
    aid_guid, aid_id = doc.attr_id('guid'), doc.attr_id('ID')
    nodes, got_g, got_i = list(doc.nodes[j:fin+1]), False, False
    for q, (kind, tag, v) in enumerate(nodes):
        if kind == 'attr' and tag == aid_guid and len(v) == 4 and not got_g:
            nodes[q], got_g = (kind, tag, START_COAST.to_bytes(4, 'little')), True
        elif kind == 'attr' and tag == aid_id and len(v) == 8 and not got_i:
            nodes[q], got_i = (kind, tag, oid.to_bytes(8, 'little')), True
    assert got_g and got_i
    doc.nodes[fin+1:fin+1] = nodes
    payload = db.build(doc)
    replace(G, i_data, payload)
    replace(G, i_data-1, struct.pack('<I', len(payload)))
    return dict(version=VERSION, action='pair', template=hex(o['oid']), start_coast=hex(oid))


def export_hook(game, meta, size):
    """Export hook (island exporters, after the last harbour-curve edit = kontor_k2.refit_game): start coast for the
    classes in CLASSES.  game / meta = parsed gamedata / a7minfo docs, changed in place.  Gate values."""
    if ON and size in PAIR_CLASSES and size not in CLASSES:
        rep = pair_game(game)
        return dict(sc_version=VERSION, sc_class=size, sc_action=rep['action'], sc_curve=rep.get('start_coast'))
    if not ON or size not in CLASSES:
        return dict(sc_version=VERSION if ON else None, sc_class=size, sc_action='off' if not ON else 'class skipped')
    rep = apply_game(game)
    st = rep.get('start_coast')
    if st is not None and meta is not None and rep['action'] == 'convert':
        rep['meta'] = apply_meta(meta, st['seaward'])
    return gate_row(rep, size)


def gate_row(rep, size):
    st = rep.get('start_coast')
    ok = st is not None and bool(st['kontor_site_ok']) and rep['action'] in ('keep', 'convert')
    return dict(sc_version=VERSION, sc_class=size, sc_action=rep['action'], sc_start_coast_ok=ok,
                sc_curve=None if st is None else st['id'],
                sc_sd_med=None if st is None else st['sd_med'], sc_sd_p10=None if st is None else st['sd_p10'],
                sc_sea_share=None if st is None else st['sea_share'],
                sc_hinter_tiles=None if st is None else st['hinter_tiles'])


def gate_values(a7m, size):
    """Gate rows of an exported island file (read only): a Coastline_StartCoast that is a usable Kontor site."""
    if not ON or size not in CLASSES:
        return dict(sc_version=VERSION if ON else None, sc_class=size)
    try:
        _, rows, plan = plan_game(read_a7m(Path(a7m).read_bytes())[1])
    except Exception as e:                           # noqa: BLE001  (a crash fails the gate)
        return dict(sc_version=VERSION, sc_class=size, sc_error=repr(e), sc_start_coast_ok=False)
    rep = dict(action=plan['action'] if plan['action'] == 'keep' else 'missing',
               start_coast=rows[plan['start']] if plan['action'] == 'keep' else None)
    return gate_row(rep, size)


def gate_limits(size):
    """SC gate: every island of CLASSES has a usable start coast (empty for other classes / SC_OFF=1)."""
    return {'sc_start_coast_ok': ('==', True)} if ON and size in CLASSES else {}


def retrofit_in_place(a7m, a7minfo, size):
    """Exported island files (package export of cached builds): start coast written into a7m / a7minfo in place when
    the island has none; files untouched otherwise ('keep' = already there, byte-identical).  Gate row."""
    if not ON or size not in CLASSES:
        return dict(sc_version=VERSION if ON else None, sc_class=size, sc_action='off' if not ON else 'class skipped')
    a7m, a7minfo = Path(a7m), Path(a7minfo)
    new, meta, rep = retrofit_files(a7m.read_bytes(), a7minfo.read_bytes() if a7minfo.is_file() else None)
    if new is not None:
        a7m.write_bytes(new)
        if meta is not None:
            a7minfo.write_bytes(meta)
    return gate_row(rep, size)


# ============================================================================================ files
def read_a7m(raw):
    _ws()
    import rda_writer
    from native_io import db
    p = rda_writer.read_rda(bytes(raw))
    return p, db.parse(p['gamedata.data'])


def write_a7m(payloads, G):
    _ws()
    import rda_writer
    from native_io import db
    out = dict(payloads)
    out['gamedata.data'] = db.build(G)
    binary = rda_writer.write_rda(out)
    assert rda_writer.read_rda(binary) == out
    return binary, out


def _amd_split(payload):
    """({object id: [(name, value)]}, [(name, value) outside the objects]) of one AreaManagerData payload."""
    from native_io import attributes, db
    import slots_r3b as S3
    doc = db.parse(payload)
    rng = sorted((j, fin, oid) for oid, (j, fin, _) in S3._object_ranges(doc).items())
    objs, rest = {oid: [] for _, _, oid in rng}, []
    k = 0
    for i, n, b, s in attributes(doc):
        while k < len(rng) and i > rng[k][1]:
            k += 1
        (objs[rng[k][2]] if k < len(rng) and rng[k][0] < i < rng[k][1] else rest).append((n, b))
    return objs, rest


SHAPE_FIELDS = ('guid', 'Position', 'Minimum', 'Maximum', 'p', 'i', 'o', 'd')


def terrain_identical(before, after):
    """Island payloads after the start-coast edit: rd3d.data byte-identical; every gamedata attribute outside the
    AreaManagerData payloads byte-identical (HeightMap, AreaIDs, RiverGrid, grids, ...); inside AreaManagerData every
    object byte-identical except the converted harbour curves, whose changes are limited to the guid (1003910 <->
    32617) and, for the new start coast, its curve fields (Position / Minimum / Maximum / p / i / o / d)."""
    from native_io import attributes, db
    if before.keys() != after.keys() or any(before[k] != after[k] for k in before if k != 'gamedata.data'):
        return False, 'payload other than gamedata.data changed'
    amd = ('GameSessionManager', 'AreaManagerData', '1')
    ra = list(attributes(db.parse(before['gamedata.data'])))
    rb = list(attributes(db.parse(after['gamedata.data'])))
    if len(ra) != len(rb):
        return False, 'attribute count changed'
    pairs = []
    for k, (x, y) in enumerate(zip(ra, rb)):
        if x[1] != y[1] or x[3] != y[3]:
            return False, f'attribute layout changed at {x[1]}'
        if x[2] == y[2]:
            continue
        if x[1] == 'Data' and x[3] == amd:
            pairs.append((x[2], y[2]))
        elif k+1 < len(ra) and ra[k+1][1] == 'Data' and ra[k+1][3] == amd:
            continue                                  # size prefix of the AreaManagerData payload
        else:
            return False, f'attribute outside AreaManagerData changed: {x[1]} {"/".join(x[3][-2:])}'
    flips = shaped = same = 0
    for pa, pb in pairs:
        (oa, sa), (ob, sb) = _amd_split(pa), _amd_split(pb)
        if sa != sb or oa.keys() != ob.keys():
            return False, 'AreaManagerData outside the objects changed'
        for oid in oa:
            if oa[oid] == ob[oid]:
                same += 1
                continue
            ga = next(int.from_bytes(v, 'little') for n, v in oa[oid] if n == 'guid')
            gb = next(int.from_bytes(v, 'little') for n, v in ob[oid] if n == 'guid')
            if {ga, gb} != {COAST, START_COAST}:
                return False, f'object {oid:#x} changed without a coast guid flip'
            flips += 1
            fa = [(n, v) for n, v in oa[oid] if n not in SHAPE_FIELDS]
            fb = [(n, v) for n, v in ob[oid] if n not in SHAPE_FIELDS]
            if fa != fb:
                return False, f'object {oid:#x}: fields other than guid / curve changed'
            if [x for x in oa[oid] if x[0] != 'guid'] != [x for x in ob[oid] if x[0] != 'guid']:
                if gb != START_COAST:
                    return False, f'object {oid:#x}: curve of a demoted coast changed'
                shaped += 1
    return True, (f'rd3d + every gamedata attribute outside AreaManagerData identical; {same} objects identical, '
                  f'{flips} guid flip(s), {shaped} start-coast curve(s) re-stationed')


def retrofit_files(a7m_raw, meta_raw):
    """(new a7m bytes | None, new a7minfo bytes | None, report) for one island; None = unchanged."""
    _ws()
    from native_io import db
    payloads, G = read_a7m(a7m_raw)
    rep = apply_game(G)
    if rep['action'] != 'convert' or not ON:
        return None, None, rep
    binary, new_payloads = write_a7m(payloads, G)
    ok, why = terrain_identical(payloads, new_payloads)
    rep['terrain_identical'], rep['terrain_check'] = ok, why
    assert ok, why
    meta_out = None
    if meta_raw is not None:
        meta = db.parse(meta_raw)
        rep['meta'] = apply_meta(meta, rep['start_coast']['seaward'])
        meta_out = db.build(meta)
    return binary, meta_out, rep


def _mods(src):
    """{mod folder name: {relative path: bytes}} of the island mods in a package zip / mods folder / single mod."""
    src = Path(src)
    out = {}
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                top = n.split('/')[0]
                if top.startswith('[Island]') and not n.endswith('/'):
                    out.setdefault(top, {})[n[len(top)+1:]] = n
        return out, src
    roots = [src] if (src/'modinfo.json').is_file() else sorted(p for p in src.iterdir()
                                                                 if p.is_dir() and p.name.startswith('[Island]'))
    for r in roots:
        out[r.name] = {p.relative_to(r).as_posix(): p for p in r.rglob('*') if p.is_file()}
    return out, None


def retrofit(src, out, only=None, log=print):
    """Copy every island mod of src whose island class is in CLASSES and that needs a start coast to out (whole mod
    folder, a7m / a7minfo replaced, modinfo patch version +1); others are not copied.  Report list."""
    mods, zpath = _mods(src)
    z = zipfile.ZipFile(zpath) if zpath else None
    read = (lambda v: z.read(v)) if z else (lambda v: Path(v).read_bytes())
    out = Path(out)
    reps = []
    try:
        for name, files in sorted(mods.items()):
            tag = name.replace('[Island] Inselgenerator ', '').strip()
            if only and tag not in only:
                continue
            a7ms = [k for k in files if k.endswith('.a7m')]
            if len(a7ms) != 1:
                continue
            stem = Path(a7ms[0]).stem
            cls = island_class(stem)
            if cls not in CLASSES:
                continue
            info = a7ms[0][:-4]+'.a7minfo'
            a7m, meta, rep = retrofit_files(read(files[a7ms[0]]), read(files[info]) if info in files else None)
            row = dict(mod=name, island=tag, stem=stem, cls=cls, action=rep['action'],
                       start_coast=rep.get('start_coast'), meta=rep.get('meta'), terrain=rep.get('terrain_check'),
                       shape=rep.get('shape'),
                       rows=rep['rows'])
            reps.append(row)
            log(f"{tag:10s} {cls:3s} {rep['action']:8s} " + ('' if not rep.get('start_coast') else
                '{id} sd_med {sd_med} p10 {sd_p10} sea {sea_share} pads {kontor_pads} hinter {hinter_tiles}'.format(
                    **rep['start_coast'])))
            if a7m is None:
                continue
            dest = out/name
            if dest.exists():
                shutil.rmtree(dest)
            for rel, v in files.items():
                p = dest/rel
                p.parent.mkdir(parents=True, exist_ok=True)
                data = a7m if rel == a7ms[0] else meta if rel == info and meta is not None else read(v)
                if rel == 'modinfo.json':
                    data = bump_modinfo(data)
                p.write_bytes(data)
    finally:
        if z:
            z.close()
    return reps


def bump_modinfo(raw):
    """Patch version +1 and one sentence in the English / German description; everything else as it was."""
    info = json.loads(raw.decode('utf-8-sig'))
    v = [int(x) for x in str(info.get('Version', '1.0.0')).split('.')[:3]]
    v += [0]*(3-len(v))
    info['Version'] = f'{v[0]}.{v[1]}.{v[2]+1}'
    add = ' Start coast (Coastline_StartCoast) added: the start Kontor and the start ship spawn on this island.'
    for k in ('English', 'German'):
        if isinstance(info.get('Description'), dict) and isinstance(info['Description'].get(k), str) \
                and add not in info['Description'][k]:
            info['Description'][k] += add
    return (json.dumps(info, indent=2, ensure_ascii=False)+'\n').encode('utf-8')


# ============================================================================================ OG measurement
def og_names():
    _ws()
    import ogdata
    return sorted(p.name for p in ogdata.DECODED.iterdir() if (p/'gamedata.data').is_file())


def og_meta_value(name):
    """StartCoastDirection of an OG island from the newest a7minfo (patch rda order)."""
    _ws()
    from native_io import attributes, db
    root = BASE/'work/og-minfo'
    cands = sorted(root.glob(f'*/data/*/provinces/roman/islands/pool/{name}/{name}.a7minfo'),
                   key=lambda p: (p.parts[-8].startswith('zz_'), p.parts[-8]))
    if not cands:
        return None
    meta = db.parse(cands[-1].read_bytes())
    return next((struct.unpack('<f', b)[0] for i, n, b, s in attributes(meta)
                 if 'StartCoastDirection' in s and len(b) == 4), None)


def measure_og():
    """Harbour-curve table of every decoded OG roman island + start-coast summary (README numbers)."""
    import ogdata
    from native_io import db
    out = {}
    for name in og_names():
        G = db.parse((ogdata.DECODED/name/'gamedata.data').read_bytes())
        rows = curve_rows(G)
        scd = og_meta_value(name)
        st = [r for r in rows if r['start']]
        out[name] = dict(rows=rows, scd=None if scd is None else round(scd, 4),
                         scd_minus_seaward=None if scd is None or not st else
                         round((scd-st[0]['seaward']) % (2*math.pi), 3),
                         choose_matches_og=None if not st else rows[choose(rows)]['start'] if choose(rows) is not None
                         else False)
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    js = None
    if '--json' in rest:
        k = rest.index('--json')
        js = Path(rest[k+1])
        rest = rest[:k]+rest[k+2:]
    if cmd == 'measure':
        res = measure_og() if '--og' in rest or not rest else {}
        for f in [a for a in rest if a != '--og']:
            res[Path(f).stem] = dict(rows=curve_rows(read_a7m(Path(f).read_bytes())[1]))
        for name, r in res.items():
            print(name, 'scd-seaward', r.get('scd_minus_seaward'), 'choice=OG start', r.get('choose_matches_og'))
            for x in r['rows']:
                print('   ', 'START' if x['start'] else 'coast', x['id'], 'ctrl', x['ctrl'], 'len', x['length'],
                      'sp', x['ctrl_spacing'], 'sd', x['sd_med'], x['sd_p10'], 'sea', x['sea_share'],
                      'pads', x['kontor_pads'], 'hinter', x['hinter_tiles'], 'ok', x['kontor_site_ok'])
    elif cmd == 'island':
        res = {}
        for f in rest:
            objs_rows_plan = plan_game(read_a7m(Path(f).read_bytes())[1])
            res[Path(f).stem] = dict(plan=objs_rows_plan[2], rows=objs_rows_plan[1])
            print(Path(f).stem, objs_rows_plan[2])
    elif cmd == 'retrofit':
        only = None
        if '--only' in rest:
            k = rest.index('--only')
            only = set(rest[k+1].split(','))
            rest = rest[:k]+rest[k+2:]
        res = retrofit(rest[0], rest[1], only)
    else:
        print(__doc__)
        return 2
    if js:
        js.parent.mkdir(parents=True, exist_ok=True)
        js.write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
