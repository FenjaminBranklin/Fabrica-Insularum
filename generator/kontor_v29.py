"""Ship V29 (tester 05.12. 18:54, V28 confirmed in game): the Kontor button per harbour curve follows the RE2 settle
rule (Anno117.exe, source/research-re2):

  A = AreaID of the raster tile under the coast Position (pivot, = first control point);
  the coast is registered only if A is eligible: A >= 0x2000 and A & 0x3f != 0 (generated islands: 8193);
  only track samples whose tile AreaID == A are kept; the ship looks for a kept sample within 30 tiles.
  Raster reading s0x0z0: row = floor(z), col = floor(x).

V28 set 1 -> 8193 under the pivot and track of the failing curves of three live islands; in game every target got
the button and VM-0943 curve 8 (pivot on AreaID 1, untouched) lost it.  the tester 19:12 (directive da3b348): a curve
on a ROCKY headland (XL-0074 east) has no Kontor, the sand beach next to it does - Kontor curves belong on flat
beaches as in OG.  The pass, for EVERY Coastline / Coastline_StartCoast of every exported island (S/M/L/XL/VS/VM):
  1. beach test: >= FLAT_MIN of the land band within 6 tiles at Kontor-pad slope and a 6x6 flat pad (OG 59/59);
  2. V29b (tester 05.12. 21:40: after V29 removed XL-0074 curve 7 NO curve of that island had a Kontor any more):
     NO object edit.  Rocky curves stay exactly as they are (same object, same guid, StartCoast stays) and are only
     REPORTED (rep['rocky']); removal / StartCoast move only with V29_SITES_EDIT=1 (research, never in exports);
  3. the pivot tile and every tile under the 0.1-tile track of each remaining curve get the curve's A (8193 when
     the pivot is not eligible); only AreaIDs blocks that change are rewritten in place.

Gate (island_terrain.check, patch_island): every harbour curve of a generated island has an
eligible pivot and keeps every 1-tile and 0.1-tile sample.  OG files (og=True): beach test + RE2 registration
(eligible pivot, >= 1 kept sample): all 59 OG dlc01 / Latium pool curves PASS; 6 OG curves lose a few samples onto
AreaID 1, so 'every sample' is the generator's own stricter rule.

  python -B kontor_v29.py check A7M ...           RE2 table per curve, exit 1 if a curve fails the gate
  python -B kontor_v29.py repair A7M OUT_DIR      V29 pass on a copy, report json on stdout
Default (V29b) = stamp only, beach test reports.  V29_SITES_EDIT=1 = V29 removal / move (broke XL-0074).  V29_OFF=1 = old behaviour (no stamp, no gate).
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

ON = os.environ.get('V29_OFF') != '1'
# V29b: object edits (removal / StartCoast move, directive da3b348) are OFF by default - in V29 the removal of
# XL-0074 curve 7 cost every Kontor of that island.  Opt-in for research only.
SITES = os.environ.get('V29_SITES_EDIT') == '1'
VERSION = 'v29b.1'
AREA = 8193
COAST, START_COAST = 1003910, 32617
AMD = ('GameSessionManager', 'AreaManagerData', '1')
EDGE_EPS = .06                   # tile: pivot edge tolerance of the stamp (not of the gate)
DENSE = 10                       # sub-steps between 1-tile Bezier samples (0.1 tile, as verify28)


def eligible(a):
    a = int(a)
    return a >= 0x2000 and (a & 0x3F) != 0


def _nio():
    import ogdata  # noqa: F401  (sys.path for native_io)
    import native_io
    return native_io


def positions(game):
    """{oid: (x, z)} - first Position after the ID of every AreaManagerData object."""
    N = _nio()
    out = {}
    for _, n, b, s in N.attributes(game):
        if n != 'Data' or s != AMD:
            continue
        cur = None
        for _, nm, v, sc in N.attributes(N.db.parse(bytes(b))):
            if nm == 'guid' and len(v) == 4:
                cur = {}
            elif cur is not None and nm == 'ID' and len(v) == 8 and 'id' not in cur:
                cur['id'] = int.from_bytes(v, 'little')
            elif cur is not None and nm == 'Position' and len(v) == 12 and 'id' in cur:
                x, _, z = struct.unpack('<fff', bytes(v))
                out.setdefault(cur['id'], (x, z))
                cur = None
    return out


def dense(xz, sub=DENSE):
    if len(xz) < 2:
        return xz
    t = np.linspace(0, 1, sub, endpoint=False)[:, None]
    return np.vstack([a + t * (b - a) for a, b in zip(xz[:-1], xz[1:])] + [xz[-1:]])


def _cells(x, z, n):
    zi = np.clip(np.floor(np.asarray(z, float)).astype(int), 0, n - 1)
    xi = np.clip(np.floor(np.asarray(x, float)).astype(int), 0, n - 1)
    return zi, xi


def curves(game):
    """[dict(oid, kind, pivot (x, z), pts (1-tile samples x, z), dense (0.1-tile x, z))] in document order."""
    import startcoast
    pos = positions(game)
    out = []
    for o in startcoast.harbour_objects(game):
        pts = np.asarray(o['pts'], float)[:, [0, 2]]
        pv = pos.get(o['oid'])
        if pv is None:
            pv = (float(o['P'][0][0]), float(o['P'][0][2]))
        out.append(dict(oid=o['oid'], kind='StartCoast' if o['guid'] == START_COAST else 'Coastline',
                        pivot=(float(pv[0]), float(pv[1])), pts=pts, dense=dense(pts)))
    return out


def evaluate(area, cv):
    """RE2 values of one curve on a raster."""
    n = area.shape[0]
    a = int(area[_cells(cv['pivot'][0], cv['pivot'][1], n)])
    kept = area[_cells(cv['pts'][:, 0], cv['pts'][:, 1], n)] == a
    dk = area[_cells(cv['dense'][:, 0], cv['dense'][:, 1], n)]
    lost = dk[dk != a]
    return dict(A=a, eligible=eligible(a), kept=int(kept.sum()), samples=int(len(kept)),
                dense_all=bool((dk == a).all()), lost_into_eligible=bool(len(lost) and all(eligible(v) for v in lost)))


PAD_GRADE = .25                  # startcoast / vulkan_b4 Kontor pad slope limit (m per half tile)
BAND = 6.                        # tiles of land beside the curve that a Kontor + quay use


def fields(game):
    """tile grids of one island: dry (ground > 0), grade (pad slope, max filtered), height (m), n."""
    import startcoast
    from scipy.ndimage import maximum_filter
    B = startcoast._ws()
    hg = B.heights(game)
    n = N_of(game)
    hc = hg[1::2, 1::2][:n, :n]
    gz, gx = np.gradient(hg, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]
    return dict(dry=hc > 0, grade=grade, h=hc, n=n)


def N_of(game):
    return _nio().sparse_decode(game, 'AreaIDs').shape[0]


def beach(F, cv):
    """flatness of the land band within BAND tiles of the curve (dry tiles): flat share, median height, 6x6 pad."""
    from scipy.ndimage import binary_erosion
    n = F['n']
    zi, xi = _cells(cv['pts'][:, 0], cv['pts'][:, 1], n)
    z0, z1 = max(int(zi.min() - BAND - 1), 0), min(int(zi.max() + BAND + 2), n)
    x0, x1 = max(int(xi.min() - BAND - 1), 0), min(int(xi.max() + BAND + 2), n)
    zz, xx = np.mgrid[z0:z1, x0:x1]
    d = np.full(zz.shape, 1e9)
    for qz, qx in zip(cv['pts'][:, 1], cv['pts'][:, 0]):
        d = np.minimum(d, np.hypot(zz + .5 - qz, xx + .5 - qx))
    dry = F['dry'][z0:z1, x0:x1]
    band = (d <= BAND) & dry
    flat = dry & (F['grade'][z0:z1, x0:x1] <= PAD_GRADE)
    if not band.any():
        return dict(flat=0., h_p50=0., pad=0)
    pad = binary_erosion(flat, np.ones((6, 6), bool), border_value=0)
    near_pad = bool((pad & (d <= BAND + 3)).any())
    return dict(flat=round(float(flat[band].mean()), 3), h_p50=round(float(np.median(F['h'][z0:z1, x0:x1][band])), 2),
                pad=int(near_pad))


def gate_errors(game, og=False, area=None):
    """['curve k: reason'] - generated files: eligible pivot and EVERY sample (1-tile and 0.1-tile) kept.
    og=True (OG reference files, never stamped): the RE2 registration itself - eligible pivot and at least one kept
    sample.  59/59 OG dlc01 + Latium pool curves have an eligible pivot; 6 of them lose 1-15 samples onto AreaID 1
    (track ends / continental_01 curve 1 keeps 5/20), so 'every sample' is the generator's stricter own rule."""
    N = _nio()
    area = N.sparse_decode(game, 'AreaIDs') if area is None else area
    bad = []
    cvs = curves(game)
    if SITES and cvs:
        # directive da3b348: Kontor curves only on flat beaches (OG 59/59); a rocky curve is allowed only as the
        # single curve an island keeps when it has no beach curve at all
        F = fields(game)
        rocky = [k for k, cv in enumerate(cvs, 1) if not beach_ok(beach(F, cv))]
        if rocky and not (len(cvs) == 1 and og is False):
            bad += [f"curve {k}: rocky / steep (no flat beach, directive da3b348)" for k in rocky]
    for k, cv in enumerate(cvs, 1):
        e = evaluate(area, cv)
        if not e['eligible']:
            bad.append(f"curve {k} ({cv['kind']}): pivot AreaID {e['A']} not eligible")
        elif og:
            if e['kept'] == 0:
                bad.append(f"curve {k} ({cv['kind']}): no kept sample")
        elif e['kept'] != e['samples'] or not e['dense_all']:
            bad.append(f"curve {k} ({cv['kind']}): {e['kept']}/{e['samples']} samples kept (dense {e['dense_all']})")
    return bad


def plan(game, area=None):
    """(new raster, report) - pivot + dense track tiles of every curve get the curve's eligible A."""
    N = _nio()
    area = N.sparse_decode(game, 'AreaIDs') if area is None else area
    n = area.shape[0]
    want = {}
    conflicts = []
    cvs = curves(game)
    for k, cv in enumerate(cvs, 1):
        a = int(area[_cells(cv['pivot'][0], cv['pivot'][1], n)])
        a = a if eligible(a) else AREA
        # pivot +- EDGE_EPS: a Position within 0.06 tile of a tile edge stamps both tiles (V28 / other readers round
        # positions to 0.1 tile; 5 live pivots lie that close to an edge)
        off = np.array([-EDGE_EPS, 0., EDGE_EPS])
        pvx = (cv['pivot'][0] + off[:, None] + 0 * off[None, :]).ravel()
        pvz = (cv['pivot'][1] + 0 * off[:, None] + off[None, :]).ravel()
        zi, xi = _cells(np.r_[pvx, cv['dense'][:, 0]], np.r_[pvz, cv['dense'][:, 1]], n)
        for zx in set(zip(zi.tolist(), xi.tolist())):
            if want.setdefault(zx, a) != a:
                conflicts.append([k, list(zx), want[zx], a])
    new = area.copy()
    frm = {}
    for zx, a in want.items():
        if int(area[zx]) != a:
            frm[str(int(area[zx]))] = frm.get(str(int(area[zx])), 0) + 1
            new[zx] = a
    rep = dict(version=VERSION, curves=len(cvs), tiles_set=int((new != area).sum()), from_values=frm,
               conflicts=conflicts)
    return new, rep


def _blocks(G):
    N = _nio()
    lo, hi = N.element(G, 'AreaIDs')
    out, i = [], lo + 1
    while i < hi:
        k, t, _ = G.nodes[i]
        if k == 'open' and G.tags.get(t) == 'block':
            stop = N.end(G, i)
            out.append((i, stop))
            i = stop + 1
        else:
            i += 1
    return out


def _fields(G, i, stop):
    return {G.attrs.get(t): (j, b) for j, (k, t, b) in enumerate(G.nodes[i + 1:stop], i + 1) if k == 'attr'}


def write_area(G, new):
    """Patch AreaIDs blocks in place (build28): a 'values' block gets new bytes; a uniform (mode 2 + default) block
    that must change becomes x / y / values (OG layout of mixed blocks).  Returns the number of changed blocks."""
    N = _nio()
    blocks = _blocks(G)
    bs = None
    for i, stop in blocks:
        f = _fields(G, i, stop)
        if 'mode' in f and f['mode'][1] == b'\x01':
            bs = int.from_bytes(f['x'][1], 'little')
    if bs is None:
        raise RuntimeError('AreaIDs: no header block')
    changed = 0
    for i, stop in reversed(blocks):
        f = _fields(G, i, stop)
        if 'mode' in f and f['mode'][1] in (b'\x00', b'\x01'):
            continue
        x = int.from_bytes(f['x'][1], 'little') if 'x' in f else 0
        z = int.from_bytes(f['y'][1], 'little') if 'y' in f else 0
        tile = np.ascontiguousarray(new[z:z + bs, x:x + bs]).astype('<u2')
        if 'values' in f:
            if tile.tobytes() != f['values'][1]:
                N.replace(G, f['values'][0], tile.tobytes())
                changed += 1
            continue
        if (tile == int.from_bytes(f['default'][1], 'little')).all():
            continue
        nodes = [G.nodes[i]] + [G.nodes[f[key][0]] for key in ('x', 'y') if key in f]
        nodes += [('attr', G.attr_id('values'), tile.tobytes()), G.nodes[stop]]
        G.nodes[i:stop + 1] = nodes
        changed += 1
    return changed


FLAT_MIN = .45                   # beach: >= 45 % of the land band at Kontor-pad slope (OG minimum 0.49, 59/59 OG pass)


def beach_ok(b):
    return b['flat'] >= FLAT_MIN and b['pad'] == 1


def classify(game, F=None):
    """[dict(n, oid, kind, beach, ok, mid)] - directive da3b348 (tester 19:12, XL-0074 east): a curve on a rocky
    headland / steep coast (land band not flat, no 6x6 Kontor pad) is no Kontor site; OG curves all pass."""
    F = F or fields(game)
    out = []
    for k, cv in enumerate(curves(game), 1):
        b = beach(F, cv)
        out.append(dict(n=k, oid=cv['oid'], kind=cv['kind'], beach=b, ok=beach_ok(b),
                        mid=cv['pts'][len(cv['pts']) // 2].tolist()))
    return out


def edit_objects(game, remove, to_start):
    """Delete the harbour objects in `remove`; objects in `to_start` become Coastline_StartCoast (guid only).
    Same edit as kontinent_r4 (del doc.nodes[j:finish+1], doc rebuilt into its Data attribute)."""
    N = _nio()
    import slots_r3b as S3
    done = 0
    for i, n, b, s in list(N.attributes(game)):
        if n != 'Data' or s != AMD:
            continue
        doc = N.db.parse(bytes(b))
        hit = False
        for oid, (j, fin, guid) in sorted(S3._object_ranges(doc).items(), key=lambda kv: -kv[1][0]):
            if oid in remove and guid in (COAST, START_COAST):
                del doc.nodes[j:fin + 1]
                hit = True
                done += 1
            elif oid in to_start and guid == COAST:
                g = next(q for q in range(j + 1, fin) if doc.nodes[q][0] == 'attr'
                         and doc.attrs.get(doc.nodes[q][1]) == 'guid')
                N.replace(doc, g, START_COAST.to_bytes(4, 'little'))
                hit = True
                done += 1
        if hit:
            N.replace(game, i, N.db.build(doc))
    return done


def site_report(game):
    """V29b default: beach test per curve, report only - no object is removed, moved or re-guided."""
    rows = classify(game)
    return dict(removed=[], moved=[], kept_rocky=[], rocky=[r['n'] for r in rows if not r['ok']],
                rows=[dict(n=r['n'], kind=r['kind'], ok=r['ok'], **r['beach']) for r in rows])


def site_pass(game):
    """(V29_SITES_EDIT=1 only) Rocky curves: a Coastline is removed; a StartCoast moves to the nearest beach Coastline of the island (that
    object becomes the StartCoast, the rocky one is removed).  An island keeps at least its best curve."""
    rows = classify(game)
    if not rows:
        return dict(removed=[], moved=[], kept_rocky=[], rows=rows)
    bad = [r for r in rows if not r['ok']]
    good = [r for r in rows if r['ok']]
    keep_rocky = []
    if not good:                                   # never leave an island without a Kontor curve
        best = max(rows, key=lambda r: r['beach']['flat'])
        keep_rocky.append(best['n'])
        bad = [r for r in bad if r is not best]
    remove, to_start, moved = set(), set(), []
    for r in bad:
        if r['kind'] == 'StartCoast':
            cands = [g for g in good if g['kind'] == 'Coastline' and g['oid'] not in to_start]
            if not cands:
                keep_rocky.append(r['n'])
                continue
            tgt = min(cands, key=lambda g: np.hypot(g['mid'][0] - r['mid'][0], g['mid'][1] - r['mid'][1]))
            to_start.add(tgt['oid'])
            moved.append(dict(start=r['n'], to=tgt['n'], dist=round(float(np.hypot(
                tgt['mid'][0] - r['mid'][0], tgt['mid'][1] - r['mid'][1])), 1)))
        remove.add(r['oid'])
    if remove or to_start:
        edit_objects(game, remove, to_start)
    return dict(removed=[r['n'] for r in bad if r['kind'] == 'Coastline' and r['oid'] in remove],
                moved=moved, kept_rocky=keep_rocky,
                rows=[dict(n=r['n'], kind=r['kind'], ok=r['ok'], **r['beach']) for r in rows])


def stamp_game(game):
    """V29b pass on a parsed gamedata doc in place: beach test reported (rocky curves stay untouched), then AreaIDs
    1 -> 8193 under the pivot + track of EVERY curve (rocky ones included).  Returns the report (blocks_changed 0 = AreaIDs unchanged)."""
    N = _nio()
    site = site_pass(game) if SITES else site_report(game)
    new, rep = plan(game)
    rep['blocks_changed'] = write_area(game, new) if rep['tiles_set'] else 0
    if rep['tiles_set'] and not np.array_equal(N.sparse_decode(game, 'AreaIDs'), new):
        raise RuntimeError('V29: AreaIDs write/decode mismatch')
    rep.update(removed=site['removed'], moved=site['moved'], kept_rocky=site['kept_rocky'], sites=site['rows'],
               rocky=site.get('rocky', [r['n'] for r in site['rows'] if not r['ok']]),
               objects_changed=bool(site['removed'] or site['moved']))
    return rep


def stamp_bytes(binary):
    """(new .a7m bytes or None, report) - stamped archive; every payload except gamedata.data byte-identical."""
    N = _nio()
    import rda_writer
    parts = rda_writer.read_rda(binary)
    game = N.db.parse(parts['gamedata.data'])
    rep = stamp_game(game)
    rep['gate'] = gate_errors(game)
    if not rep['tiles_set'] and not rep['objects_changed']:
        return None, rep
    parts = dict(parts)
    parts['gamedata.data'] = N.db.build(game)
    out = rda_writer.write_rda(parts)
    if rda_writer.read_rda(out) != parts:
        raise RuntimeError('V29: RDA round trip failed')
    return out, rep


def is_og(path):
    """OG reference file: a roman_* pool stem that is no generator build (generator stems carry _r5 / _v / slots)."""
    path = Path(path)
    return path.stem.startswith('roman_') and '_r5' not in path.stem and 'Inselgenerator' not in str(path)         and '/inselgenerator/' not in path.as_posix().lower()


def file_errors(path, og=None):
    """Gate errors of one .a7m file (og=None: OG when the file is not under an 'Inselgenerator' mod / build)."""
    N = _nio()
    import rda_writer
    path = Path(path)
    if og is None:
        og = is_og(path)
    game = N.db.parse(rda_writer.read_rda(path.read_bytes())['gamedata.data'])
    return gate_errors(game, og=og)


def table(path):
    N = _nio()
    import rda_writer
    game = N.db.parse(rda_writer.read_rda(Path(path).read_bytes())['gamedata.data'])
    area = N.sparse_decode(game, 'AreaIDs')
    return [dict(n=k, kind=cv['kind'], pivot=[round(v, 2) for v in cv['pivot']], **evaluate(area, cv))
            for k, cv in enumerate(curves(game), 1)]


def main(argv):
    if len(argv) >= 3 and argv[1] == 'check':
        bad = 0
        for p in argv[2:]:
            err = file_errors(p)
            for r in table(p):
                print(Path(p).stem, json.dumps(r))
            print(Path(p).stem, 'PASS' if not err else 'FAIL ' + '; '.join(err), flush=True)
            bad += bool(err)
        return 1 if bad else 0
    if len(argv) == 4 and argv[1] == 'repair':
        src, out = Path(argv[2]), Path(argv[3])
        binary, rep = stamp_bytes(src.read_bytes())
        out.mkdir(parents=True, exist_ok=True)
        (out / src.name).write_bytes(binary if binary is not None else src.read_bytes())
        print(json.dumps(rep))
        return 0 if not rep['gate'] else 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
