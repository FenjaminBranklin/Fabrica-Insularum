"""Verify the stored terrain layers used by the game and by the B2 gate."""

import hashlib
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from scipy.ndimage import map_coordinates
from os import environ as _environ

# Ship R1 (tester 04.12.): the river fit of 02.12. (be8d765) and Ship W1 water left lakes hanging in steps on the
# slope, beds dry and the ground visible under the water.  Off by default = islands as built before 02.12.
# R1_RIVERFIT=1 switches the fit (and the W1 water_fit chained into patch_island) back on.
RIVER_FIT = _environ.get('R1_RIVERFIT') == '1'


def decode(path):
    import ogdata
    import rda_writer
    from native_io import db

    parts = rda_writer.read_rda(path.read_bytes())
    game = db.parse(parts['gamedata.data'])
    render = db.parse(parts['rd3d.data'])
    dims = tuple(int.from_bytes(ogdata.field(render, axis, 'CoarseHeightMap'), 'little')
                 for axis in ('height', 'width'))
    height = np.frombuffer(ogdata.field(render, 'map', 'CoarseHeightMap'), '<i2').reshape(dims)
    gameplay = np.frombuffer(ogdata.field(game, 'HeightMap', 'HeightMap'), '<i2').reshape(dims)
    return parts, game, render, height, gameplay


def errors_for_metadata(path, height, render):
    import ogdata
    from raender_b2 import read_minfo
    from native_io import attributes, db

    info_path = path.with_suffix('.a7minfo')
    info = db.parse(info_path.read_bytes())
    md = read_minfo(info)
    n = (height.shape[0]-1)//2
    errors = []
    if height.shape != (2*n+1, 2*n+1) or md['size'] != (n, n):
        errors.append('A7M and A7MINFO grid dimensions disagree')
    source = ogdata.field(info, 'SourceMap').decode('utf-16-le').replace('\\', '/')
    if source.split('/')[-1] != path.with_suffix('.a7me').name:
        errors.append('A7MINFO SourceMap refers to a different editor asset')
    meta = ET.parse(path.with_suffix('.a7me'))
    if tuple(int(meta.findtext(f'Dimensions/{axis}')) for axis in ('X', 'Z')) != (n, n):
        errors.append('A7ME has the wrong Dimensions')
    grid = tuple(int.from_bytes(ogdata.field(render, 'Grid'+axis, 'Terrain'), 'little')
                 for axis in ('Width', 'Height'))
    scale = struct.unpack('<f', ogdata.field(render, 'UnitScale', 'Terrain'))[0]
    if tuple(s*scale for s in grid) != (n, n):
        errors.append('rd3d grid dimensions and UnitScale disagree with MapSize')

    x0, z0, x1, z1 = md['rect']
    if 0 <= x0 < x1 <= n and 0 <= z0 < z1 <= n:
        active = np.zeros((n, n), dtype=bool)
        active[z0:z1, x0:x1] = True
        if md['bits'] is None or md['bits'].shape != (n//8, n//8):
            errors.append('missing or invalid A7MINFO ActiveMapGrid')
        else:
            active &= md['bits'].repeat(8, axis=0).repeat(8, axis=1)
            if ((height[1::2, 1::2] > 0) & ~active).any():
                errors.append('A7MINFO ActiveMapGrid excludes positive terrain')
    else:
        errors.append('A7MINFO ActiveMapRect lies outside the heightfield')
    for i, key, raw, scope in attributes(render):
        if key != 'bits' or scope[-1:] not in (('ActiveMap',), ('HasMeshArray',)):
            continue
        width, rows = (int.from_bytes(render.nodes[k][2], 'little') for k in (i-2, i-1))
        stride = (width+31)//32*4
        if len(raw) != stride*rows:
            errors.append(f'{scope[-1]} {width}x{rows} has invalid row stride')
            continue
        bits = np.unpackbits(np.frombuffer(raw, 'u1').reshape(rows, stride), axis=1, bitorder='little')
        if not bits[:, :width].all() or bits[:, width:].any():
            errors.append(f'{scope[-1]} {width}x{rows} has hidden cells or occupied padding')
    return errors, md['rect']


def _tile_paths(gamedata, folder, axis):
    path = gamedata / folder
    files = {f.stem: f for f in path.glob('*.tmc' if folder.startswith('meshes') else '*.ctt')}
    expected = {f'{x}x{z}' for x in range(axis) for z in range(axis)}
    missing = expected-files.keys()
    if missing:
        raise ValueError(f'{folder}: {len(missing)} required tiles missing')
    return {name: files[name] for name in sorted(expected)}


def read_height_pages(gamedata, height, exhaustive=False):
    """Validate page coordinates and decoded sample heights against the final CoarseHeightMap."""
    import ogdata
    from native_io import db

    n = (height.shape[0]-1)//2
    peak_error = 0.
    pages = 0
    for lod in range(6):
        span = 16 * 2**lod
        side = n//span
        files = _tile_paths(gamedata, f'normalmaps/{lod}', side)
        chosen = files if exhaustive else {
            key: files[key] for key in {f'0x0', f'{side//2}x{side//2}', f'{side-1}x{side-1}'}
            if key in files
        }
        coordinates = (np.arange(66)-.5)*span/64
        for key, path in chosen.items():
            x, z = map(int, key.split('x'))
            binary = path.read_bytes()
            payload = zlib.decompress(binary[8:])
            if binary[:4] != b'_CTT' or int.from_bytes(binary[4:8], 'little') != len(payload):
                raise ValueError(f'{path.name}: invalid CTT header')
            doc = db.parse(payload)
            values = np.frombuffer(ogdata.field(doc, 'map', 'Downsampled'), '<u2').reshape(66, 66)
            zz, xx = np.meshgrid(z*span+coordinates, x*span+coordinates, indexing='ij')
            expected = map_coordinates(height, [zz*2, xx*2], output='f4',
                                       order=1, mode='nearest')
            peak_error = max(peak_error, float(np.max(np.abs(values.astype('i4')-32768-expected))))
            pages += 1
    return peak_error, pages


def read_meshes(gamedata, height, exhaustive=False):
    """Validate mesh cluster names and level-2 vertices against CoarseHeightMap."""
    from native_io import attributes, db

    n = (height.shape[0]-1)//2
    peak_error = 0.
    measured = 0
    lod_count = 9 if n == 256 else 10
    for lod in range(lod_count):
        chunks = max(1, n//(32 * 2**lod))
        files = _tile_paths(gamedata, f'meshes/{lod}', chunks)
        if lod < 2:
            continue
        inputs = files.values() if exhaustive or lod == 2 else [files['0x0']]
        for path in inputs:
            doc = db.parse(path.read_bytes())
            verts = [np.frombuffer(raw, '<u2').reshape(-1, 8)[:, :3] for _, name, raw, _ in attributes(doc)
                     if name == 'Vertices' and raw]
            if not verts:
                raise ValueError(f'mesh level {lod}/{path.name} has no encoded vertices')
            vertices = np.concatenate(verts).astype('i4')
            if (vertices[:, [0, 2]] > n*32*2).any():
                raise ValueError(f'mesh level {lod}/{path.name} has invalid vertex coordinates')
            x = vertices[:, 0]/16.
            z = vertices[:, 2]/16.
            expected = map_coordinates(height, [z, x], output='f4', order=1, mode='nearest')
            # Geometry past the grid in the last very coarse tile is clamped by the exporter.
            peak_error = max(peak_error, float(np.max(np.abs(vertices[:, 1]-32768-expected))))
            measured += 1
    return peak_error, measured


def check(path, exhaustive=False, kontor_gate=True):
    parts, game, render, height, gameplay = decode(path)
    md_errors, rect = errors_for_metadata(path, height, render)
    errors = list(md_errors)
    import kontor_v29
    if kontor_v29.ON and kontor_gate:
        # V29 (tester 05.12. 18:54, RE2 rule confirmed): every harbour curve pivot eligible + every sample kept
        bad = kontor_v29.gate_errors(game, og=kontor_v29.is_og(path))
        if bad:
            errors.append(f'{len(bad)} harbour curves fail the RE2 Kontor gate (V29): '+', '.join(bad[:4]))
    import kontor_v24
    if kontor_v24.ON:
        # V24 (tester 05.12.: Kontor per harbour curve): S / M / VS / VM curve ids in their own sector
        bad = kontor_v24.curve_errors(game)
        if bad:
            errors.append(f'{len(bad)} harbour curve ids outside their own sector (V24): '+', '.join(bad[:4]))
    dry = height[1::2, 1::2] > 0
    if not dry.any() or dry.all() or height.min() >= height.max():
        errors.append('CoarseHeightMap lacks both dry land and sea')
    if np.max(np.abs(height.astype('i4')-2*gameplay)) > 2:
        errors.append('gameplay HeightMap disagrees with CoarseHeightMap')
    gamedata = path.parent / '_gamedata' / path.stem
    summary = {}
    for key, read in (('mesh', read_meshes), ('height_page', read_height_pages)):
        try:
            diff, count = read(gamedata, height, exhaustive)
            summary[key+'_error_m'] = round(diff/256, 5)
            summary[key+'_count'] = count
            if diff > 2:
                errors.append(f'{key} heights disagree with CoarseHeightMap by up to {diff/256:.3f} m')
        except (ValueError, StopIteration, zlib.error, OSError) as exc:
            errors.append(f'{key}: {exc}')
    x0, z0, x1, z1 = rect
    mask = height[:-1:2, :-1:2] > 0
    land = np.argwhere(mask)
    if len(land):
        lo, hi = land.min(0), land.max(0)+1
        normalized = height[2*lo[0]:2*hi[0], 2*lo[1]:2*hi[1]]
        height_hash = hashlib.sha256(np.asarray(normalized.shape, '<i4').tobytes()+normalized.tobytes()).hexdigest()
    else:
        height_hash = None
    result = dict(land_pct=round(float(dry.mean()*100), 3),
                  min_m=round(float(height.min()/256), 3), max_m=round(float(height.max()/256), 3),
                  gameplay_min_m=round(float(gameplay.min()/128), 3), gameplay_max_m=round(float(gameplay.max()/128), 3),
                  rect=list(rect), grid_tiles=(height.shape[0]-1)//2, errors=errors,
                  payload_sha256=hashlib.sha256(parts['gamedata.data']+parts['rd3d.data']).hexdigest(),
                  heightfield_sha256=height_hash, **summary)
    return result, parts, game, height/256.


def springs(path, write=True):
    """Spring S1 + S2 on one island archive -> (bytes or None, reports).  Hotfix 0.12.4 (GitHub #3): an exception in
    spring_s1 / spring_s2 never aborts the export any more - the island keeps no spring basins (the unpatched
    archive, the S2 mesh / page writes rolled back by after_s1), a warning is logged and the export continues."""
    import os
    import spring_s1
    import spring_s2
    try:
        binary, reports = spring_s1.patch_bytes(open(path, 'rb').read())
        # Spring S2 (tester 05.12.): close ONLY the rim breach of the craters S1 could not fill, then the S1 lake;
        # writes the changed mesh tiles / height pages in _gamedata.  SPRING_S2_OFF=1 = the S1 result.
        return spring_s2.after_s1(path, binary, reports, write)
    except Exception as e:
        import traceback
        tail = traceback.format_exc().strip().splitlines()[-4:]
        print('WARNING spring S1/S2 failed on %s, spring basins left out for this island: %s: %s | %s' % (
            os.path.basename(str(path)), type(e).__name__, e, ' | '.join(tail)), flush=True)
        return None, [dict(spring_error='%s: %s' % (type(e).__name__, e))]


def patch_island(path, verify_terrain=False, write_assets=True):
    """Return a verified replacement archive for the affected river splines.

    While RIVER_FIT is off (R1) the river splines stay unchanged; verify_terrain still runs the stored-terrain check.
    Spring S1 (tester 05.12.): every closed spring crater gets a second water object, a lake under the river head as in
    OG pool L01-q2 (spring_s1.py); every other node stays byte-identical.  SPRING_S1_OFF=1 = (None, []) as before."""
    if not RIVER_FIT:
        import kontor_v29
        if verify_terrain:
            # the V29 Kontor gate runs below on the stamped bytes (the stamp is the last write)
            report = check(path, kontor_gate=not kontor_v29.ON)[0]
            if report['errors']:
                raise ValueError(f'{path}: ' + '; '.join(report['errors']))
        binary, changed = springs(path, write_assets)
        if kontor_v29.ON:
            # V29 (tester 05.12. 18:54): AreaIDs 1 -> 8193 under pivot + track of every harbour curve, then the gate
            stamped, rep = kontor_v29.stamp_bytes(binary if binary is not None else path.read_bytes())
            print('v29 kontor stamp', {k: v for k, v in rep.items() if k != 'gate'}, flush=True)
            if rep['gate']:
                raise ValueError(f'{path}: V29 Kontor gate: ' + '; '.join(rep['gate'][:4]))
            if stamped is not None:
                binary = stamped
                changed = list(changed or []) + [dict(v29=rep)]
        return binary, changed
    import rda_writer
    from native_io import db

    import river_surface as river

    if verify_terrain:
        report, parts, game, height = check(path)
        if report['errors']:
            raise ValueError(f'{path}: ' + '; '.join(report['errors']))
    else:
        parts, game, _, height, _ = decode(path)
        height = height/256.
    before = river.read_rivers(game)
    changed = river.repair_game(game, height)
    if changed:
        parts['gamedata.data'] = db.build(game)
        binary = rda_writer.write_rda(parts)
        roundtrip = rda_writer.read_rda(binary)
        if roundtrip != parts:
            raise ValueError(f'{path}: archive round-trip failed')
        after = river.read_rivers(db.parse(roundtrip['gamedata.data']))
    else:
        binary = None
        after = before
    coast = river.coast_surface(height)
    if len(before) != len(after):
        raise ValueError(f'{path}: river count changed')
    for i, (old, new) in enumerate(zip(before, after)):
        basin = river.spring_basin(height, old)
        if basin is not None:
            repaired = river.spring_basin(height, new, basin)
            if repaired.summary()['uncovered_tiles']:
                raise ValueError(f'{path}: basin {i} is still clipped')
        mouth = river.mouth(height, new, coast)
        if mouth and mouth['overhang_tiles'] > river.MOUTH_LIMIT:
            raise ValueError(f'{path}: mouth {i} still projects into open water')
    return binary, changed
