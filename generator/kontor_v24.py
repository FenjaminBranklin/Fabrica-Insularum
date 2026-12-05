"""Ship V24 (tester 05.12. 16:15): the Kontor works per harbour curve (coast section), not per island.  VM-0943:
Kontor at one coast, none at the other; the M grid fix (OG row stride) is confirmed (ship stops at every fixed M).

1. EVERY Coastline / Coastline_StartCoast object id names the sector of its own Position (= first curve point):
   OG id = counter | 1 << 32 | (0x8000 | 4*sector) << 48, sector = (z // 64) * ceil(side / 64) + x // 64
   (sector_ids, V18).  The V18 pass (objects_v111.reid_sectors) skips ids without the 0x8000 flag / 0x0001 marker
   and runs before late curve moves in retrofits; this pass covers every curve and is the build gate.
2. ActiveMapGrid in the a7minfo uses the OG row stride (raender_b2.grid_stride, V4).  repair_grid re-packs a
   tightly packed grid (old builds / rollbacks) without changing the mask.

Only S / M / VS / VM (side < 512); L / XL / K keep their ids.  V24_OFF=1 = old behaviour.
  python -B kontor_v24.py check A7M ...        report: curves in own sector, grid land blocks outside (exit 1 = bad)
  python -B kontor_v24.py repair A7M OUT_DIR   writes repaired .a7m / .a7minfo copies (only the two fields differ)
"""
import os
import struct
import sys
from pathlib import Path

import numpy as np

ON = os.environ.get('V24_OFF') != '1'
VERSION = 'v24.1'
COAST, START_COAST = 1003910, 32617
AMD = ('GameSessionManager', 'AreaManagerData', '1')
SMALL_SIDES = (256, 320)


def cols(side):
    return max(1, (int(side) + 63) // 64)


def sector(x, z, side):
    w = cols(side)
    return min(max(int(z // 64), 0), w - 1) * w + min(max(int(x // 64), 0), w - 1)


def id_sector(oid):
    return ((oid >> 48) & 0x7FFF) // 4


def og_style(oid):
    return bool((oid >> 48) & 0x8000) and (oid >> 32) & 0xFFFF == 1


def own_id(oid, sec):
    return (oid & 0xFFFFFFFF) | 1 << 32 | (0x8000 | 4 * sec) << 48


def world_side(game):
    from native_io import attributes
    for _, n, b, s in attributes(game):
        if n == 'WorldSize' and len(b) == 8:
            return max(struct.unpack('<ii', bytes(b)))
    raise ValueError('no WorldSize')


def objects(game):
    """[(oid, guid, x, z)] of every AreaManagerData object (first Position after its ID)."""
    from native_io import attributes, db
    out = []
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != AMD:
            continue
        cur = None
        for _, nm, v, sc in attributes(db.parse(bytes(b))):
            if nm == 'guid' and len(v) == 4:
                cur = dict(guid=int.from_bytes(v, 'little'))
            elif cur is not None and nm == 'ID' and len(v) == 8 and 'id' not in cur:
                cur['id'] = int.from_bytes(v, 'little')
            elif cur is not None and nm == 'Position' and len(v) == 12 and 'id' in cur:
                x, _, z = struct.unpack('<fff', bytes(v))
                out.append((cur['id'], cur['guid'], x, z))
                cur = None
    return out


def plan(objs, side):
    """{old id: new id} for every harbour curve whose id does not name its own sector (counter kept if free)."""
    used = {o[0] for o in objs}
    remap, counters = {}, {}
    for oid, guid, x, z in objs:
        if guid not in (COAST, START_COAST):
            continue
        sec = sector(x, z, side)
        if og_style(oid) and id_sector(oid) == sec:
            continue
        new = own_id(oid, sec)
        while new in used:
            new = own_id(0x300 + counters.get(sec, 0), sec)
            counters[sec] = counters.get(sec, 0) + 1
        used.add(new)
        remap[oid] = new
    return remap


def rewrite(game, meta, remap):
    """Every 8-byte value equal to an old id -> new id (AreaManager blobs, gamedata, a7minfo).  Reference counts."""
    from native_io import attributes, db, replace
    old8 = {k.to_bytes(8, 'little'): v.to_bytes(8, 'little') for k, v in remap.items()}
    hits = dict(blob=0, game=0, meta=0)
    for index, n, b, s in list(attributes(game)):
        if n != 'Data' or s != AMD:
            continue
        doc = db.parse(bytes(b))
        changed = False
        for i, nm, v, sc in list(attributes(doc)):
            if len(v) == 8 and bytes(v) in old8:
                replace(doc, i, old8[bytes(v)])
                hits['blob'] += 1
                changed = True
        if changed:
            payload = db.build(doc)
            assert len(payload) == len(b), 'AreaManagerData blob changed length'
            replace(game, index, payload)
    for doc, key in ((game, 'game'), (meta, 'meta')):
        if doc is None:
            continue
        for i, nm, v, sc in list(attributes(doc)):
            if len(v) == 8 and bytes(v) in old8:
                replace(doc, i, old8[bytes(v)])
                hits[key] += 1
    return hits


def curve_errors(game, side=None):
    """['0x.. (sector a, own b)'] of harbour curves outside their own sector (S / M / VS / VM only)."""
    side = side or world_side(game)
    if side not in SMALL_SIDES:
        return []
    return [f'{oid:#x} (id sector {id_sector(oid)}, own {sector(x, z, side)})'
            for oid, guid, x, z in objects(game)
            if guid in (COAST, START_COAST) and not (og_style(oid) and id_sector(oid) == sector(x, z, side))]


def export_hook(game, meta, side=None):
    """Build gate (build_sinus_viridis_16 after V18): re-id every remaining curve, then assert none is left."""
    if not ON:
        return 'off'
    side = side or world_side(game)
    if side not in SMALL_SIDES:
        return dict(side=side, skipped='L / XL / K')
    remap = plan(objects(game), side)
    refs = rewrite(game, meta, remap) if remap else dict(blob=0, game=0, meta=0)
    bad = curve_errors(game, side)
    assert not bad, f'V24: harbour curves outside their own sector: {bad}'
    return dict(side=side, reassigned=len(remap), refs=refs, version=VERSION)


# ------------------------------------------------------------------ ActiveMapGrid (a7minfo) with OG row stride
def land_blocks(game):
    """Blocks of 8 x 8 tiles holding land (gamedata Water grid, set = land), shape (side/8, side/8)."""
    import ogdata
    side = int(np.frombuffer(ogdata.field(game, 'x', 'Water'), '<i4')[0])
    raw = np.frombuffer(ogdata.field(game, 'bits', 'Water'), 'u1')
    land = np.unpackbits(raw, bitorder='little').reshape(side, -1)[:, :side].astype(bool)
    nb = side // 8
    return land[:nb * 8, :nb * 8].reshape(nb, 8, nb, 8).any(axis=(1, 3))


def _grid(meta):
    from native_io import attributes
    v = {}
    for i, n, b, s in attributes(meta):
        if s and s[-1] == 'ActiveMapGrid' and n in ('x', 'y', 'bits'):
            v[n] = (i, bytes(b))
    gx, gy = (int.from_bytes(v[k][1], 'little') for k in ('x', 'y'))
    return gx, gy, v['bits'][0], v['bits'][1]


def _read(raw, gx, gy, stride):
    bits = np.unpackbits(np.frombuffer(raw, 'u1'), bitorder='little')
    return bits[:gy * stride].reshape(gy, stride)[:, :gx].astype(bool)


def grid_land_out(meta, blocks):
    """Land blocks the game (OG stride reading) sees as inactive."""
    gx, gy, _, raw = _grid(meta)
    og = _read(raw, gx, gy, (gx + 31) // 32 * 32)
    n = min(blocks.shape[0], gy)
    return int((blocks[:n, :n] & ~og[:n, :n]).sum())


def repair_grid(meta, blocks):
    """Tight rows (old raender_b2) -> OG stride, mask unchanged.  dict(fixed, land_out_before, ...)."""
    import raender_b2 as R
    from native_io import replace
    gx, gy, i, raw = _grid(meta)
    stride = (gx + 31) // 32 * 32
    before = grid_land_out(meta, blocks)
    if stride == gx or before == 0:
        return dict(fixed=False, land_out=before)
    tight = _read(raw, gx, gy, gx)
    n = min(blocks.shape[0], gy)
    if (blocks[:n, :n] & ~tight[:n, :n]).any():
        raise ValueError('ActiveMapGrid is neither OG-stride nor tight: land outside both readings')
    replace(meta, i, R.pack_active_grid(tight.astype(np.uint8), len(raw)))
    return dict(fixed=True, land_out_before=before, land_out=grid_land_out(meta, blocks))


# ------------------------------------------------------------------ files (retrofit of existing islands)
def _load(a7m):
    import rda_writer
    from native_io import db
    a7m = Path(a7m)
    parts = rda_writer.read_rda(a7m.read_bytes())
    return parts, db.parse(parts['gamedata.data']), db.parse(a7m.with_suffix('.a7minfo').read_bytes())


def check_file(a7m):
    parts, game, meta = _load(a7m)
    side = world_side(game)
    return dict(side=side, curve_errors=curve_errors(game, side),
                grid_land_out=grid_land_out(meta, land_blocks(game)) if side in SMALL_SIDES else 0)


def repair_file(a7m, out_dir):
    """Repaired copies of A7M / A7MINFO in out_dir (only curve ids + references and the grid bits change)."""
    import rda_writer
    from native_io import db
    a7m, out_dir = Path(a7m), Path(out_dir)
    parts, game, meta = _load(a7m)
    side = world_side(game)
    if side not in SMALL_SIDES:
        return dict(side=side, skipped='L / XL / K')
    remap = plan(objects(game), side)
    refs = rewrite(game, meta, remap) if remap else dict(blob=0, game=0, meta=0)
    grid = repair_grid(meta, land_blocks(game))
    out_dir.mkdir(parents=True, exist_ok=True)
    if remap:
        parts = dict(parts, **{'gamedata.data': db.build(game)})
        blob = rda_writer.write_rda(parts)
        assert rda_writer.read_rda(blob) == parts
        (out_dir / a7m.name).write_bytes(blob)
    if refs['meta'] or grid['fixed']:
        (out_dir / a7m.with_suffix('.a7minfo').name).write_bytes(db.build(meta))
    return dict(side=side, reassigned=len(remap), refs=refs, grid=grid)


def main(argv):
    import ogdata  # noqa: F401  (path setup)
    if len(argv) >= 2 and argv[0] == 'check':
        bad = 0
        for p in argv[1:]:
            r = check_file(p)
            bad += bool(r['curve_errors'] or r['grid_land_out'])
            print(Path(p).name, r)
        return 1 if bad else 0
    if len(argv) == 3 and argv[0] == 'repair':
        print(repair_file(argv[1], argv[2]))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
