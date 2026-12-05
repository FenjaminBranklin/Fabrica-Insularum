"""K2 (tester 23.11.2026, XL-0001: 'der Kontor ist nicht ganz an Land'): harbour curves on the OG shore position.

The game builds the Kontor (the start Kontor of 'Start mit Kontor' as well as a hand-built one) on the island's
harbour curves (AreaManagerData objects CoastLine 1003910 / Coastline_StartCoast 32617).  The Kontor IFO
(GUID 3402, kontor_01.ifo) blocks local X [-1, 7], Z [-3.5, 3.5] with the loading pier dummy at X 9.54, local +X
along the curve's per-point direction 'd' (seaward).  So the curve fixes how much of the Kontor stands on land.

Measured (source/generator-k2/tools/coastline_probe.py, all 43 harbour curves of the 12 OG roman islands vs the
generated L-0001 / XL-0001 / XL-0008 of the test world xl1-l1-xl8):
  OG   control points 1.7-2.9 tiles (median 2.2) INLAND of the waterline, ground .3-.45 m; whole curve inland
       (10th percentile of the sampled curve >= 1.2 tiles); 'd' always one of the 8 unit directions (45 deg).
  ours control points ~1.0 tile inland at .12-.2 m (build_sinus_viridis_15.harbour_paths takes the .12 m contour of
       the PRE-slot heights); single points and the Bezier between them down to 6 tiles out in the water (the
       later slot / mouth pastes change the shore under a fixed curve); 'd' a free beach vector (.879, -.477).
  With blocker X >= -1 the Kontor then has at most ~2 tiles, often 0, on land: it stands in the water and the game
  adds a jetty to the beach (the tester's picture).

Root fix (default ON, K2_OFF=1 = old curves): after all terrain edits, every harbour curve control point is refitted on
the FINAL game HeightMap: re-stationed every SEG tiles along the old curve (the old control points were up to 42
tiles apart, the chords cut through the sea), each station projected along the shore normal onto the contour INLAND
tiles inside the waterline (OG median), y = ground, handles (next - previous) / 6 like the writer, 'd' = the normal snapped to
45 deg like OG, Path Minimum/Maximum and object Position follow.  A station that cannot reach the contour within MAX_MOVE or has no
open water in front (river bank, enclosed pool) is left out.
"""
import math
import os
import struct

import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, map_coordinates

ON = os.environ.get('K2_OFF') != '1'
VERSION = 'k2.1'
COAST, START_COAST = 1003910, 32617      # CoastLine / Coastline_StartCoast object guids
INLAND = 2.2          # tiles: OG median distance of the harbour-curve control points from the waterline (1.7-2.9)
SEG = 6.              # tiles between the refitted control points (the old ones were up to 42 apart: chords in the sea)
MAX_MOVE = 10.        # tiles: a station farther from the contour belongs to other water (old points: <= 6.5 out)
NORMAL_SIGMA = 3.     # tiles: smoothing of the land/sea field for the shore normal (OG d is a 45 deg class anyway)


def heightmap(game):
    """Final game HeightMap (half-tile grid, metres) and its doc index."""
    from native_io import attributes
    for i, n, b, s in attributes(game):
        if n == 'HeightMap' and s and s[-1] == 'HeightMap':
            h = np.frombuffer(b, '<i2')
            m = int(round(len(h)**.5))
            return h.reshape(m, m).astype(np.float64)/128, i
    raise KeyError('HeightMap')


def shore_fields(hg):
    """Signed land distance (tiles, + on land), the seaward unit normal of its smoothed field and the open sea (water
    connected to the map border), half-tile grid."""
    from scipy.ndimage import label
    dry = hg > 0
    sd = (edt(dry)-edt(~dry))*.5
    sm = gf(np.clip(sd, -30, 30), NORMAL_SIGMA*2)
    gz, gx = np.gradient(sm)
    nrm = np.hypot(gx, gz)+1e-9
    lab, _ = label(~dry)
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())-{0}
    return sd, -gx/nrm, -gz/nrm, np.isin(lab, list(edge)).astype(np.float32)


def _at(f, x, z):
    return map_coordinates(f, [np.atleast_1d(z)*2, np.atleast_1d(x)*2], order=1, mode='nearest')


def snap8(v):
    """Unit vector snapped to the 8 directions of the OG 'd' values."""
    a = round(math.atan2(v[1], v[0])/(math.pi/4))*(math.pi/4)
    c, s = math.cos(a), math.sin(a)
    return (0. if abs(c) < 1e-9 else c, 0. if abs(s) < 1e-9 else s)


def project(q, fields, inland=INLAND, steps=12):
    """Newton steps along the shore normal onto the 'inland' contour of the land distance; (point, ok)."""
    sd, nx, nz = fields[:3]
    q = np.array(q, np.float64)
    for _ in range(steps):
        n = np.array([_at(nx, q[0], q[1])[0], _at(nz, q[0], q[1])[0]])
        q -= (inland-float(_at(sd, q[0], q[1])[0]))*n
    return q, abs(float(_at(sd, q[0], q[1])[0])-inland) < .6


def refit_points(P, hg, fields=None, inland=INLAND):
    """Control points P (k, 3) -> refitted points (m <= k, 3) on the 'inland' contour, 'd' per point (m, 2).
    A point is kept when it reaches the contour within MAX_MOVE and the water in front of it (inland+1 to inland+5
    tiles out along the normal) is open sea connected to the map border: no river bank or enclosed pool."""
    sd, nx, nz, sea = shore_fields(hg) if fields is None else fields
    P = np.asarray(P, np.float64)
    out, d = [], []
    for p in P:
        q, ok = project(p[[0, 2]], (sd, nx, nz), inland)
        if not ok or np.hypot(*(q-p[[0, 2]])) > MAX_MOVE:
            continue
        n = np.array([_at(nx, q[0], q[1])[0], _at(nz, q[0], q[1])[0]])
        t = np.arange(inland+1, inland+5.01, .5)
        if (_at(sea, q[0]+t*n[0], q[1]+t*n[1]) < .5).mean() > .1:
            continue
        out.append((q[0], float(_at(hg, q[0], q[1])[0]), q[1]))
        d.append(snap8(n))
    if len(out) < 2:
        return None
    return np.array(out), np.array(d), len(P)-len(out)


def handles(P):
    prev = np.r_[0, np.arange(len(P)-1)]
    post = np.r_[np.arange(1, len(P)), len(P)-1]
    return (P[post]-P[prev])/6


def _coast_objects(doc):
    """[(guid, open index, close index, [attribute rows of the object])] of the harbour curves in one AreaManagerData
    doc, in document order."""
    from native_io import attributes, end
    rows = list(attributes(doc))
    out = []
    for i, (kind, tag, _) in enumerate(doc.nodes):
        if kind != 'open' or doc.tags.get(tag) != 'objects':
            continue
        stop = end(doc, i)
        j = i+1
        while j < stop:
            kind, tag, _ = doc.nodes[j]
            if kind != 'open':
                j += 1
                continue
            finish = end(doc, j)
            data = [r for r in rows if j < r[0] < finish]
            guid = next((int.from_bytes(v, 'little') for _, nm, v, sc in data if nm == 'guid' and len(v) == 4), None)
            if guid in (COAST, START_COAST):
                out.append((guid, j, finish, data))
            j = finish+1
    return out


def bezier(P, H, step=.25):
    """Points every ~step tiles along the cubic Bezier through P with handles +-H (the writer's / OG layout)."""
    out = []
    for k in range(len(P)-1):
        a, b = P[k], P[k+1]
        c1, c2 = a+H[k], b-H[k+1]
        L = max(2, int(np.hypot(*(b-a)[[0, 2]])/step)+1)
        t = np.linspace(0, 1, L, endpoint=k == len(P)-2)[:, None]
        out.append(((1-t)**3)*a+3*((1-t)**2)*t*c1+3*(1-t)*t*t*c2+t**3*b)
    return np.vstack(out)


def stations(P, H, seg=SEG):
    """Control-point stations every ~seg tiles (arc length) along the current curve, never fewer than before."""
    B = bezier(P, H)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(B[:, [0, 2]], axis=0).T))]
    m = max(len(P), int(math.ceil(s[-1]/seg))+1)
    t = np.linspace(0, s[-1], m)
    return np.column_stack([np.interp(t, s, B[:, j]) for j in range(3)])


def _groups(doc, data):
    """(BezierCurve open index, close index, template group nodes) when every point group is exactly p, i, o, d."""
    from native_io import end
    first = next((r[0] for r in data if r[1] == 'p' and r[3] and 'BezierCurve' in r[3]), None)
    if first is None:
        return None
    g0 = first-1
    while doc.nodes[g0][0] != 'open':
        g0 -= 1
    bc = g0-1
    while not (doc.nodes[bc][0] == 'open' and doc.tags.get(doc.nodes[bc][1]) == 'BezierCurve'):
        bc -= 1
        if bc <= 0:
            return None
    stop = end(doc, bc)
    group0 = doc.nodes[g0:end(doc, g0)+1]
    names = [doc.attrs.get(t) if k == 'attr' else None for k, t, _ in group0]
    if names[1:-1] != ['p', 'i', 'o', 'd']:
        return None
    j = bc+1
    while j < stop:                              # only point groups of the same layout inside the curve
        if doc.nodes[j][0] != 'open' or doc.nodes[j][1] != group0[0][1]:
            return None
        e = end(doc, j)
        if [doc.attrs.get(t) if k == 'attr' else None for k, t, _ in doc.nodes[j:e+1]][1:-1] != ['p', 'i', 'o', 'd']:
            return None
        j = e+1
    return bc, stop, group0


def refit_doc(doc, hg, fields=None, inland=INLAND, seg=SEG):
    """Rewrite every harbour curve of one AreaManagerData doc in place (densified to ~seg tiles); per-curve stats."""
    from native_io import replace
    fields = shore_fields(hg) if fields is None else fields
    stats = []
    for guid, j, finish, data in reversed(_coast_objects(doc)):     # back to front: node edits keep earlier indices
        curve = [r for r in data if r[3] and 'BezierCurve' in r[3]]
        P = np.array([struct.unpack('<fff', r[2]) for r in curve if r[1] == 'p'], np.float64)
        O = np.array([struct.unpack('<fff', r[2]) for r in curve if r[1] == 'o' and len(r[2]) == 12], np.float64)
        if len(P) < 2:
            continue
        H0 = O if len(O) == len(P) else handles(P)
        grp = _groups(doc, data) if seg else None
        S = stations(P, H0, seg) if grp else P
        res = refit_points(S, hg, fields, inland)
        if res is None:
            stats.insert(0, dict(guid=guid, points=len(P), refit=False))
            continue
        Q, D, dropped = res
        if not grp and len(Q) != len(P):         # fixed point count: resample the refitted points
            ii = np.linspace(0, len(Q)-1, len(P))
            Q = np.column_stack([np.interp(ii, np.arange(len(Q)), Q[:, j]) for j in range(3)])
            D = D[np.rint(ii).astype(int)]
        H = handles(Q)
        for idx, nm, v, sc in data:
            if nm == 'Position' and sc and sc[-1] == '1' and 'BezierCurve' not in sc and len(v) == 12:
                replace(doc, idx, struct.pack('<fff', *Q[0]))
            elif nm == 'Minimum' and len(v) == 12:
                replace(doc, idx, struct.pack('<fff', *np.min(np.r_[Q-H, Q+H], 0)))
            elif nm == 'Maximum' and len(v) == 12:
                replace(doc, idx, struct.pack('<fff', *np.max(np.r_[Q-H, Q+H], 0)))
        if grp:
            bc, stop, group0 = grp
            aid = doc.attr_id
            nodes = []
            for k in range(len(Q)):
                nodes += [group0[0], ('attr', aid('p'), struct.pack('<fff', *Q[k])),
                          ('attr', aid('i'), struct.pack('<fff', *(-H[k]))), ('attr', aid('o'), struct.pack('<fff', *H[k])),
                          ('attr', aid('d'), struct.pack('<ff', *D[k])), group0[-1]]
            doc.nodes[bc+1:stop] = nodes
        else:
            k = -1
            for idx, nm, v, sc in curve:
                if nm == 'p':
                    k += 1
                    replace(doc, idx, struct.pack('<fff', *Q[k]))
                elif nm in ('i', 'o') and len(v) == 12:
                    replace(doc, idx, struct.pack('<fff', *((-1 if nm == 'i' else 1)*H[k])))
                elif nm == 'd' and len(v) == 8:
                    replace(doc, idx, struct.pack('<ff', *D[k]))
        shore = curve_shore(Q, hg)
        stats.insert(0, dict(guid=guid, points=len(P), new_points=len(Q), refit=True, dropped=int(dropped),
                             shore_min=round(float(shore.min()), 2), shore_med=round(float(np.median(shore)), 2)))
    return stats


def refit_game(game, inland=INLAND):
    """Harbour curves of an island's gamedata doc onto the final HeightMap (call after the last height edit)."""
    from native_io import attributes, db, replace
    if not ON:
        return dict(version=VERSION, on=False)
    hg, _ = heightmap(game)
    fields = shore_fields(hg)
    stats = []
    for i, n, b, s in list(attributes(game)):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        st = refit_doc(doc, hg, fields, inland)
        if st:
            payload = db.build(doc)
            replace(game, i, payload)
            replace(game, i-1, struct.pack('<I', len(payload)))
            stats += st
    return dict(version=VERSION, on=True, curves=stats)


def curve_shore(P, hg, step=1.):
    """Signed waterline distance (tiles, + inland) along the cubic Bezier through P with the writer's handles."""
    P = np.asarray(P, np.float64)
    pts = bezier(P, handles(P), step)
    dry = hg > 0
    sd = (edt(dry)-edt(~dry))*.5
    return _at(sd, pts[:, 0], pts[:, 2])


def gate_values(a7m):
    """Gate rows of an exported island: version and the waterline distance of every harbour curve (tiles, + inland;
    OG 12 roman islands: curve medians 1.7-2.9, 10th percentiles >= .7)."""
    import rda_writer
    from native_io import attributes, db
    G = db.parse(rda_writer.read_rda(open(a7m, 'rb').read())['gamedata.data'])
    hg, _ = heightmap(G)
    lo, med = [], []
    for i, n, b, s in attributes(G):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        for guid, j, fin, data in _coast_objects(db.parse(b)):
            P = np.array([struct.unpack('<fff', r[2]) for r in data if r[1] == 'p' and r[3] and 'BezierCurve' in r[3]])
            if len(P) >= 2:
                sh = curve_shore(P, hg)
                lo.append(float(np.percentile(sh, 10)))
                med.append(float(np.median(sh)))
    return dict(k2_version=VERSION if ON else None,
                k2_curve_shore_p10_min=round(min(lo), 2) if lo else None,
                k2_curve_shore_med_min=round(min(med), 2) if med else None)
