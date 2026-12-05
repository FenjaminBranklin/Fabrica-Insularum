"""Ship V6 (tester 04.12.: Kontor only on the right part of the beach): plain Coastline objects along ALL flat,
open-sea beaches. A ship offers the Kontor only along a harbour curve; generated islands kept the template's 1-4
curves on 1.3-2x longer beaches (coverage 0.53-0.79 on VS/VM, OG 0.94-1.0, numbers in generator-shipv6).

Rules from OG / K2: curves 2.2 tiles inland of the waterline (kontor_k2.INLAND), control points every ~6 tiles
(kontor_k2.SEG), 'd' snapped to 8 directions, open sea in front (kontor_k2.refit_points), one curve per 12..60 tiles
of beach (OG plain coasts 21-60 tiles), object id in OG layout (counter | 1 << 32 | (0x8000 | 4*sector) << 48).
CF_OFF=1 = old export (no new curves)."""
import math
import os
import struct
import numpy as np

ON = os.environ.get('CF_OFF') != '1'
VERSION = 'cf.1'
COAST, START_COAST = 1003910, 32617
REACH = 4.            # tiles: beach this close to a harbour curve is covered (OG curves 1.4-3.2 tiles inland)
FLAT_R = 3            # tiles: flat building land (startcoast pad) this close behind the shore tile
RIVER_R = 3           # tiles: no new curve at a river mouth
MIN_LEN = 12.         # tiles: shortest new curve (Kontor footprint 8 x 7 plus margin)
MAX_LEN = 60.         # tiles: longest new curve (OG plain coasts <= 60)
COVER_MIN = .85       # gate: covered share of the buildable beach after the fill (OG all curves 0.86-1.0, median .97)


def _libs():
    import startcoast as SC
    SC._ws()
    import kontor_k2 as K
    return SC, K


def beach(F):
    """Shore land tiles (n x n) on open sea with flat building land behind them and no river mouth."""
    from scipy.ndimage import binary_dilation
    n = F['n']
    hc = F['hg'][1::2, 1::2][:n, :n]
    sea = F['sea'][1::2, 1::2][:n, :n] > .5
    shore = (hc > 0) & binary_dilation(sea, iterations=1)
    riv = binary_dilation(F['river'], iterations=RIVER_R) if F['river'].any() else np.zeros_like(shore)
    return shore & binary_dilation(F['pad'], iterations=FLAT_R) & ~riv


def covered(objs, n, guids):
    from scipy.ndimage import distance_transform_edt as edt
    m = np.zeros((n, n), bool)
    for o in objs:
        if o['guid'] in guids:
            x, z = o['pts'][:, 0], o['pts'][:, 2]
            m[np.clip(z.astype(int), 0, n-1), np.clip(x.astype(int), 0, n-1)] = True
    return edt(~m) <= REACH if m.any() else np.zeros((n, n), bool)


def coverage(G, count_start=False):
    SC, _ = _libs()
    F = SC.island_fields(G)
    b = beach(F)
    cov = covered(SC.harbour_objects(G), F['n'], (COAST, START_COAST) if count_start else (COAST,))
    c = int((b & cov).sum())
    return dict(beach=int(b.sum()), covered=c, share=round(c/max(int(b.sum()), 1), 3))


def _paths(mask):
    """Ordered tile paths (k, 2) as (x, z) through the 8-connected components of mask (double-sweep BFS)."""
    from collections import deque
    from scipy.ndimage import label
    lab, k = label(mask, structure=np.ones((3, 3)))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    out = []
    for c in range(1, k+1):
        cells = set(map(tuple, np.argwhere(lab == c).tolist()))
        if len(cells) < MIN_LEN:
            continue

        def bfs(src):
            par, q, last = {src: None}, deque([src]), src
            while q:
                last = q.popleft()
                for dz, dx in nb:
                    t = (last[0]+dz, last[1]+dx)
                    if t in cells and t not in par:
                        par[t] = last
                        q.append(t)
            return last, par
        a, _ = bfs(next(iter(cells)))
        b, par = bfs(a)
        path = []
        while b is not None:
            path.append((b[1]+.5, b[0]+.5))
            b = par[b]
        out.append(np.array(path, float))
    return out


def _split(path):
    """Pieces of MIN_LEN..MAX_LEN tiles (arc length) of one ordered path."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if s[-1] < MIN_LEN:
        return []
    m = int(math.ceil(s[-1]/MAX_LEN))
    edges = np.linspace(0, s[-1], m+1)
    return [path[(s >= a) & (s <= b)] for a, b in zip(edges[:-1], edges[1:]) if b-a >= MIN_LEN]


def _ids(doc):
    from native_io import attributes
    return [int.from_bytes(v, 'little') for _, n, v, s in attributes(doc) if n == 'ID' and len(v) == 8]


def new_id(counter, x, z):
    """OG object id: low u32 counter, then 0x0001, then 0x8000 | 4*sector (objects_v111.reid_sectors)."""
    import sector_ids                       # V18: OG sectors per row (side / 64), not 8
    return sector_ids.new_id(counter, x, z, sector_ids.build_side())


def _stations(seg, K):
    """Control-point stations every ~K.SEG tiles along one beach path (y = 0, refit_points sets the height)."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]
    m = max(3, int(math.ceil(s[-1]/K.SEG))+1)
    t = np.linspace(0, s[-1], m)
    x, z = np.interp(t, s, seg[:, 0]), np.interp(t, s, seg[:, 1])
    return np.c_[x, np.zeros(m), z]


def _grp(doc, data):
    """(BezierCurve open, close, [point-group open, point-group close]) for curves whose point groups carry more
    than p/i/o/d (write_curve only takes the group's open / close nodes; the clone gets the kontor_k2 layout)."""
    from native_io import end
    first = next(r[0] for r in data if r[1] == 'p' and r[3] and 'BezierCurve' in r[3])
    g0 = first-1
    while doc.nodes[g0][0] != 'open':
        g0 -= 1
    bc = g0-1
    while not (doc.nodes[bc][0] == 'open' and doc.tags.get(doc.nodes[bc][1]) == 'BezierCurve'):
        bc -= 1
    return bc, end(doc, bc), [doc.nodes[g0], doc.nodes[end(doc, g0)]]


def fill_doc(doc, hg, fields, segs, counter):
    """Clone the first harbour curve of doc once per segment (as plain Coastline) and write the refitted curve
    into it. Returns [(new id, control points)]."""
    SC, K = _libs()
    import slots_r3b as S3
    rng = S3._object_ranges(doc)
    tpl = next((oid for oid, (_, _, g) in rng.items() if g == COAST), None) or \
        next((oid for oid, (_, _, g) in rng.items() if g == START_COAST), None)
    if tpl is None:
        return []
    made = []
    aid_guid, aid_id = doc.attr_id('guid'), doc.attr_id('ID')
    for seg in segs:
        res = K.refit_points(_stations(seg, K), hg, fields)
        if res is None or len(res[0]) < 3:
            continue
        Q, D, _ = res
        if float(np.hypot(*np.diff(Q[:, [0, 2]], axis=0).T).sum()) < MIN_LEN:
            continue
        H = K.handles(Q)
        j, fin, _ = S3._object_ranges(doc)[tpl]
        nodes = list(doc.nodes[j:fin+1])
        oid = new_id(counter, Q[0][0], Q[0][2])
        counter += 1
        got_g = got_i = False
        for k, (kind, tag, v) in enumerate(nodes):
            if kind != 'attr':
                continue
            if tag == aid_guid and len(v) == 4 and not got_g:
                nodes[k] = ('attr', tag, struct.pack('<i', COAST))
                got_g = True
            elif tag == aid_id and len(v) == 8 and not got_i:
                nodes[k] = ('attr', tag, struct.pack('<Q', oid))
                got_i = True
        doc.nodes[fin+1:fin+1] = nodes
        data, _, _, _, grp = SC._curve(doc, oid)
        SC.write_curve(doc, data, grp or _grp(doc, data), Q, H, D)
        made.append((oid, len(Q)))
    return made


def fill_game(G, count_start=False):
    """Add plain Coastline curves on every uncovered buildable beach of one island gamedata doc (in place)."""
    if not ON:
        return dict(version=VERSION, on=False)
    SC, K = _libs()
    from native_io import attributes, db, replace
    F = SC.island_fields(G)
    n = F['n']
    guids = (COAST, START_COAST) if count_start else (COAST,)
    before = coverage(G, count_start)
    open_beach = beach(F) & ~covered(SC.harbour_objects(G), n, guids)
    segs = [s for p in _paths(open_beach) for s in _split(p)]
    hg, _ = K.heightmap(G)
    fields = K.shore_fields(hg)
    made = []
    amd = [(i, db.parse(v)) for i, nm, v, s in attributes(G)
           if nm == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]
    top = max([x & 0xFFFFFFFF for _, d in amd for x in _ids(d)] + [0x3000])
    for i, doc in amd:
        if not any(g in (COAST, START_COAST) for _, _, g in __import__('slots_r3b')._object_ranges(doc).values()):
            continue                            # the area that holds the island's harbour curves
        made = fill_doc(doc, hg, fields, segs, top+1)
        if made:
            payload = db.build(doc)
            replace(G, i, payload)
            replace(G, i-1, struct.pack('<I', len(payload)))
        break
    after = coverage(G, count_start)
    return dict(version=VERSION, on=True, segments=len(segs), added=len(made), ids=[hex(o) for o, _ in made],
                before=before, after=after, gate_ok=after['share'] >= COVER_MIN or after['beach'] == 0)


def export_hook(game, klass):
    """Generator export (after kontor_k2.refit_game and startcoast.export_hook): start coasts count as covered only
    on start-island classes (startcoast.CLASSES); volcanic islands are never Starter, so they need plain curves."""
    import startcoast as SC
    return fill_game(game, count_start=klass in SC.CLASSES)
