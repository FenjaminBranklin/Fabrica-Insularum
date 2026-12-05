"""Ship V7: no harbour curve may cross water.  kontor_k2.refit_points drops every station that does not reach the
2.2-tile contour (bay, river mouth, enclosed pool) and the kept neighbours are joined by one Bezier segment: a
chord over the bay, up to 40+ tiles out in the sea.  The game offers the Kontor on that chord (tester 04.12., VM-0943).

Rule (OG, measured in source/generator-shipv7/results/rule.log): stored p = tile units, origin = island corner
(x = column, z = row, HeightMap sample (2x, 2z)); OG curves run 2.0-2.9 tiles inland (median 2.2), never in water.

Fix: walk every Coastline / StartCoast, cut it at each segment that leaves the beach band (sd < SD_MIN anywhere on
the drawn segment or chord > MAX_GAP), keep the longest run in the object (same id, guid) and write every other
run >= MIN_LEN tiles as a cloned plain Coastline (coastfill rules).  Points, handles and 'd' of the kept runs are
unchanged; nothing else in the island changes.  CS_OFF=1 restores the old export."""
import os
import struct
import numpy as np

ON = os.environ.get('CS_OFF') != '1'
VERSION = 'cs.1'
SD_MIN = .5          # tiles: the drawn curve stays at least this far inland (OG p10 >= 1.1)
MAX_GAP = 1e9        # control-point gap is NOT a criterion: OG Latium gaps reach 24+ tiles on land (measure-og.log)
MAX_DEV = 1.5        # tiles: a control point farther than this from the 2.2 contour gets the OG rule (OG p10 1.0-2.9)
MIN_LEN = 12.        # tiles: shortest extra run worth a clone (coastfill MIN_LEN)
COAST, START_COAST = 1003910, 32617


def _libs():
    import startcoast as SC
    SC._ws()
    import kontor_k2 as K
    return SC, K, __import__(__name__)


def _grp(doc, data):
    """(BezierCurve open, close, [point-group open, close]) - copy of coastfill._grp (patch stays standalone)."""
    from native_io import end
    first = next(r[0] for r in data if r[1] == 'p' and r[3] and 'BezierCurve' in r[3])
    g0 = first - 1
    while doc.nodes[g0][0] != 'open':
        g0 -= 1
    bc = g0 - 1
    while not (doc.nodes[bc][0] == 'open' and doc.tags.get(doc.nodes[bc][1]) == 'BezierCurve'):
        bc -= 1
    return bc, end(doc, bc), [doc.nodes[g0], doc.nodes[end(doc, g0)]]


def _ids(doc):
    from native_io import attributes
    return [int.from_bytes(v, 'little') for _, n, v, s in attributes(doc) if n == 'ID' and len(v) == 8]


def new_id(counter, x, z):
    """OG object id: low u32 counter, 0x0001, 0x8000 | 4*sector (V18: sector_ids, OG sectors per row)."""
    import sector_ids
    return sector_ids.new_id(counter, x, z, sector_ids.build_side())


def seg_sd(P, H, sd, K):
    """Minimum land distance (tiles) along each drawn Bezier segment k -> k+1."""
    out = []
    for k in range(len(P) - 1):
        B = K.bezier(P[k:k + 2], H[k:k + 2], .25)
        out.append(float(K._at(sd, B[:, 0], B[:, 2]).min()))
    return np.array(out)


def runs(P, H, sd, K):
    bad = (seg_sd(P, H, sd, K) < SD_MIN) | (np.hypot(*np.diff(P[:, [0, 2]], axis=0).T) > MAX_GAP)
    out, cur = [], [0]
    for k in range(len(P) - 1):
        if bad[k]:
            out.append(cur)
            cur = [k + 1]
        else:
            cur.append(k + 1)
    out.append(cur)
    return out, int(bad.sum())


def reposition(P, H, fields, K):
    """OG rule: stations every K.SEG tiles along the drawn curve, each moved onto the K.INLAND (2.2 tiles) contour
    with kontor_k2.project and 'd' = snapped seaward normal.  A station that fails (no contour within MAX_MOVE,
    no open sea in front) does NOT get bridged: the curve is cut there.  Returns [(Q, D)] runs, >= 2 points each."""
    sd, nx, nz, sea = fields
    S = K.stations(P, H, K.SEG)
    out, cur = [], []
    for p in S:
        q, ok = K.project(p[[0, 2]], (sd, nx, nz), K.INLAND)
        good = ok and np.hypot(*(q - p[[0, 2]])) <= K.MAX_MOVE
        if good:
            n = np.array([K._at(nx, q[0], q[1])[0], K._at(nz, q[0], q[1])[0]])
            t = np.arange(K.INLAND + 1, K.INLAND + 5.01, .5)
            good = (K._at(sea, q[0] + t * n[0], q[1] + t * n[1]) < .5).mean() <= .1
        if good:
            cur.append(((q[0], 0., q[1]), K.snap8(n)))
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    res = []
    for r in out:
        if len(r) < 2:
            continue
        Q = np.array([a for a, _ in r], float)
        D = np.array([b for _, b in r], float)
        res.append((Q, D))
    return res


def pieces(P, H, fields, hg, K):
    """reposition + cut at every drawn segment still under SD_MIN; heights from the HeightMap (as refit_points)."""
    out = []
    for Q, D in reposition(P, H, fields, K):
        Q[:, 1] = K._at(hg, Q[:, 0], Q[:, 2])
        rr, _ = runs(Q, K.handles(Q), fields[0], K)
        out += [(Q[r], D[r]) for r in rr if len(r) >= 2]
    return out


def _len(Q):
    return float(np.hypot(*np.diff(Q[:, [0, 2]], axis=0).T).sum()) if len(Q) > 1 else 0.


def split_doc(doc, fields, hg, counter):
    """Cut every harbour curve of one AreaManagerData doc at its water crossings (in place); per-curve stats."""
    SC, K, CF = _libs()
    import slots_r3b as S3
    sd = fields[0]
    stats = []
    oids = [oid for oid, (_, _, g) in S3._object_ranges(doc).items() if g in (COAST, START_COAST)]
    for oid in oids:
        data, P, O, D, grp = SC._curve(doc, oid)
        if len(P) < 2:
            continue
        H = O if len(O) == len(P) else K.handles(P)
        rr0, nbad = runs(P, H, sd, K)
        dev = float(np.abs(K._at(sd, P[:, 0], P[:, 2]) - K.INLAND).max())
        if not nbad and dev <= MAX_DEV:
            continue
        pcs = sorted(pieces(P, H, fields, hg, K), key=lambda x: -_len(x[0]))
        how = 'og-rule'
        if not pcs and nbad:          # no station reaches the open-sea 2.2 contour: keep the points, cut the water
            pcs = sorted([(P[r], D[r] if len(D) == len(P) else np.tile([[1., 0.]], (len(r), 1))) for r in rr0
                          if len(r) >= 2], key=lambda x: -_len(x[0]))
            pcs = [(Q_, D_) for Q_, D_ in pcs if runs(Q_, K.handles(Q_), sd, K)[1] == 0] or pcs
            how = 'cut-only'
        if not pcs:
            stats.append(dict(id=hex(oid), points=len(P), bad_segments=nbad, kept=0, note='no beach run, left as is'))
            continue
        Q, DQ = pcs[0]
        SC.write_curve(doc, data, grp or CF._grp(doc, data), Q, K.handles(Q), DQ)
        made = []
        for Qr, Dr in pcs[1:]:
            if len(Qr) < 3 or _len(Qr) < MIN_LEN:
                continue
            j, fin, _ = S3._object_ranges(doc)[oid]
            nodes = list(doc.nodes[j:fin + 1])
            nid = CF.new_id(counter, Qr[0][0], Qr[0][2])
            counter += 1
            aid_guid, aid_id = doc.attr_id('guid'), doc.attr_id('ID')
            got_g = got_i = False
            for k, (kind, tag, v) in enumerate(nodes):
                if kind != 'attr':
                    continue
                if tag == aid_guid and len(v) == 4 and not got_g:
                    nodes[k] = ('attr', tag, struct.pack('<i', COAST)); got_g = True
                elif tag == aid_id and len(v) == 8 and not got_i:
                    nodes[k] = ('attr', tag, struct.pack('<Q', nid)); got_i = True
            doc.nodes[fin + 1:fin + 1] = nodes
            d2, _, _, _, g2 = SC._curve(doc, nid)
            SC.write_curve(doc, d2, g2 or CF._grp(doc, d2), Qr, K.handles(Qr), Dr)
            made.append(hex(nid))
        stats.append(dict(id=hex(oid), points=len(P), bad_segments=nbad, max_dev=round(dev, 2), how=how, kept=len(Q),
                          runs=len(pcs), clones=made))
    return stats, counter


def split_game(G):
    """Cut the water crossings of every harbour curve of one island gamedata doc (in place)."""
    if not ON:
        return dict(version=VERSION, on=False)
    SC, K, CF = _libs()
    from native_io import attributes, db, replace
    import slots_r3b as S3
    hg, _ = K.heightmap(G)
    fields = K.shore_fields(hg)
    amd = [(i, db.parse(v)) for i, nm, v, s in attributes(G)
           if nm == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]
    counter = max([x & 0xFFFFFFFF for _, d in amd for x in CF._ids(d)] + [0x3000]) + 1
    out = []
    for i, doc in amd:
        if not any(g in (COAST, START_COAST) for _, _, g in S3._object_ranges(doc).values()):
            continue
        st, counter = split_doc(doc, fields, hg, counter)
        if st:
            payload = db.build(doc)
            replace(G, i, payload)
            replace(G, i - 1, struct.pack('<I', len(payload)))
            out += st
    return dict(version=VERSION, on=True, cut=out)


def export_hook(game, klass=None):
    return split_game(game)
