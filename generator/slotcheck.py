"""v1.9: compare river / mine slot placement of OG islands and Sinus Viridis exports.

For every RandomSlotObjects entry: asset, terrain height, slope, area id, distance to the river grid,
whether the gamedata object exists and sits at the same position.
    python slotcheck.py og:roman_island_extralarge_01 sv:1.6 sv:1.8
"""
import struct
import sys
from pathlib import Path

import numpy as np

import ogdata
from ogdata import db, attributes, field, sparse_decode
from scipy.ndimage import distance_transform_edt as edt

ROOT = Path(__file__).resolve().parent
MINFO = ROOT/'work/og-minfo'
NAMES = {2969: 'river', 38471: 'riverF', 2882: 'mine', 37926: 'mineF'}


def load(spec):
    if spec.startswith('og:'):
        name = spec[3:]
        game = db.parse((ogdata.DECODED/name/'gamedata.data').read_bytes())
        cands = sorted(MINFO.rglob(name+'.a7minfo'), key=lambda p: p.parts[-9] if len(p.parts) > 9 else '')
        meta = db.parse(cands[-1].read_bytes())          # newest patch wins (zz_patchfiles_* > provinces)
        return game, meta
    v = spec[3:]
    stem = 'roman_island_extralarge_04'
    d = ROOT/f'Sinus Viridis {v}/[Map] Sinus Viridis (TAMPER)/data/sinus_viridis/v{v.replace(".", "")}/{stem}'
    import rda_writer
    pay = rda_writer.read_rda((d/(stem+'.a7m')).read_bytes())
    return db.parse(pay['gamedata.data']), db.parse((d/(stem+'.a7minfo')).read_bytes())


def slots(meta):
    out, asset, obj = [], None, None
    for i, n, b, s in attributes(meta):
        if 'RandomSlotObjects' not in s:
            continue
        if n == '32768':
            asset = int.from_bytes(b, 'little')
        elif n == 'ObjectId':
            obj = int.from_bytes(b, 'little')
        elif n == 'Position':
            out.append((asset, obj, struct.unpack('<fff', b)))
    return out


def objects(game):
    res = {}
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        cur = {}
        for _, nm, v, sc in attributes(doc):
            if nm == 'guid' and len(v) == 4:
                cur = {'guid': int.from_bytes(v, 'little')}
            elif nm == 'ID' and len(v) == 8 and 'guid' in cur and 'id' not in cur:
                cur['id'] = int.from_bytes(v, 'little')
                res[cur['id']] = cur
            elif nm == 'Position' and len(v) == 12 and 'id' in cur and 'pos' not in cur:
                cur['pos'] = struct.unpack('<fff', v)
            elif nm == 'ObjectFolderID' and 'id' in cur:
                cur['folder'] = int.from_bytes(v, 'little')
    return res


def report(spec):
    game, meta = load(spec)
    hw = int(round(np.sqrt(len(field(game, 'HeightMap', 'HeightMap'))/2)))
    n = (hw-1)//2
    gh = np.frombuffer(field(game, 'HeightMap', 'HeightMap'), '<i2').reshape(hw, hw)/128
    area = sparse_decode(game, 'AreaIDs').reshape(n, n)
    river = ogdata.bits(game, 'RiverGrid', n)
    rdist = edt(~river) if river.any() else np.full((n, n), 99.)
    gz, gx = np.gradient(gh, .5)
    slope = np.hypot(gx, gz)
    objs = objects(game)
    rows = []
    for asset, oid, (x, y, z) in slots(meta):
        r, c = int(z), int(x)
        o = objs.get(oid)
        moved = None if o is None or 'pos' not in o else float(np.hypot(o['pos'][0]-x, o['pos'][2]-z))
        rows.append(dict(kind=NAMES.get(asset, asset), id=hex(oid), x=round(x, 1), z=round(z, 1), y=round(y, 2),
                         ground=round(float(gh[2*r+1, 2*c+1]), 2), slope=round(float(slope[2*r+1, 2*c+1]), 2),
                         area=int(area[r, c]), rgrid=round(float(rdist[r, c]), 1), onriver=bool(river[r, c]),
                         obj=o is not None, guid=o and o.get('guid'), moved=moved and round(moved, 2),
                         folder=o and o.get('folder')))
    return rows


if __name__ == '__main__':
    for spec in sys.argv[1:]:
        rows = report(spec)
        print('==', spec, len(rows), 'entries')
        for k in ('river', 'riverF', 'mine', 'mineF'):
            sel = [r for r in rows if r['kind'] == k]
            if not sel:
                continue
            arr = lambda key: np.array([r[key] for r in sel], float)
            print(f'  {k:6s} n={len(sel):2d}  ground {np.median(arr("ground")):6.2f} [{arr("ground").min():.1f}..{arr("ground").max():.1f}]'
                  f'  slope {np.median(arr("slope")):.2f}  rgrid {np.median(arr("rgrid")):.1f} [{arr("rgrid").min():.1f}..{arr("rgrid").max():.1f}]'
                  f'  onriver {sum(r["onriver"] for r in sel)}  area {sorted({r["area"] for r in sel})}'
                  f'  obj {sum(r["obj"] for r in sel)}  guid {sorted({r["guid"] for r in sel if r["guid"]})}'
                  f'  moved>0.1 {sum((r["moved"] or 0) > .1 for r in sel)}  folders {sorted({r["folder"] for r in sel if r["folder"] is not None})}')
        if '-v' in sys.argv:
            for r in rows:
                print('   ', r)


def river_geometry(spec):
    """Per river slot: distance to the river Bezier centre line, local width w, angle of Direction vs. the river."""
    import annoscene
    game, meta = load(spec)
    curves = annoscene.rivers_of(game)
    pts, ws = [], []
    for c in curves:
        P, O, I, W = c['p'], c['o'], c['i'], c['w']
        for k in range(len(P)-1):
            a, b, cc, d = P[k], P[k]+O[k], P[k+1]+I[k+1], P[k+1]
            for t in np.linspace(0, 1, 12, endpoint=False):
                pts.append((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t**2*cc+t**3*d)
                ws.append((1-t)*W[k]+t*W[k+1])
    pts, ws = np.array(pts), np.array(ws)
    objs = objects(game)
    out = []
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        cur = None
        for _, nm, v, sc in attributes(doc):
            if nm == 'guid' and len(v) == 4:
                cur = int.from_bytes(v, 'little')
                pos = None
            elif nm == 'Position' and len(v) == 12 and cur == 2969 and pos is None:
                pos = struct.unpack('<fff', v)
            elif nm == 'Direction' and len(v) == 4 and cur == 2969 and pos is not None:
                yaw = struct.unpack('<f', v)[0]
                d = np.hypot(pts[:, 0]-pos[0], pts[:, 2]-pos[2])
                k = int(np.argmin(d))
                to = np.arctan2(pts[k, 2]-pos[2], pts[k, 0]-pos[0])
                out.append((round(float(d[k]), 2), round(float(ws[k]), 1), round(float(d[k]-ws[k]/2), 2),
                            round(float(np.degrees((yaw-to+np.pi) % (2*np.pi)-np.pi))), round(pos[1], 2),
                            round(float(pts[k, 1]), 2)))
                cur = None
    return out
