"""R1b first-start step: the three OG-derived tables the A1 pipeline (all sizes L/M/S) needs and that are not
built on demand.  They are measured on the user's own installation after prepare_data has read the islands:

  * work/r3/og-sizes.json   per-island size statistics (same code as the developer's work/r3/og_sizes.py)
  * work/b3/og-b3-sm.json   aqueduct/terrace statistics of the S/M (and, if read, volcanic) islands
                            (same code as work/b3/og_sm.py, plateau_b3.measure)
  * work/m1/lib/            M1 module library (module_m1.py analyse + build)

Nothing of this ships with the package; every value is recomputed from the local game files.

    python derive_og.py [--only sizes|sm|m1] [--force]
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import appenv  # noqa: E402

XL = ['roman_island_extralarge_0%d' % i for i in (1, 2, 3, 4)]
SM = ['roman_island_medium_0%d' % i for i in range(1, 9)] + ['roman_island_small_0%d' % i for i in range(1, 8)]
DLC = ['roman_dlc01_island_medium_01', 'roman_dlc01_island_medium_02', 'roman_dlc01_island_medium_03',
       'roman_dlc01_island_small_02', 'roman_dlc_01_island_small_01']


def emit(**kw):
    print('@@' + json.dumps(kw, ensure_ascii=False), flush=True)


def _dirs():
    w = appenv.WORK
    return dict(og_dec=w / 'og-decoded', og_cache=w / 'og-cache', og_raw=w / 'og-islands', minfo=w / 'og-minfo',
                r3=w / 'r3', r4a=w / 'r4a')


# ------------------------------------------------------------------ og-sizes (work/r3/og_sizes.py)
def _use(ogdata, name):
    d = _dirs()
    if 'extralarge' in name:
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = d['og_dec'], d['og_cache'], d['og_raw']
    elif name in DLC:                                   # R2: volcanic islands (work/r4/og_vulkan.py)
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = d['r4a'] / 'decoded', d['r4a'] / 'cache', d['r4a'] / 'og'
    else:
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = d['r3'] / 'decoded', d['r3'] / 'cache', d['r3'] / 'og'
    ogdata.CACHE.mkdir(exist_ok=True, parents=True)


def _meta_of(db, name):
    d = _dirs()
    if name in DLC:
        c = sorted((d['r4a'] / 'og').rglob(name + '.a7minfo'))
    elif 'extralarge' in name:
        c = sorted(d['minfo'].rglob(name + '.a7minfo'), key=lambda p: p.parts[-9] if len(p.parts) > 9 else '')
    else:
        c = sorted((d['r3'] / 'og').rglob(name + '.a7minfo'))
    if not c:
        raise RuntimeError('a7minfo fehlt: ' + name)
    return db.parse(c[-1].read_bytes())


def _size_one(name):
    import ogdata
    import numpy as np
    from native_io import db, attributes
    _use(ogdata, name)
    import makro_v2 as M
    import generator_v3 as g3
    import slots_v112 as S
    from scipy.ndimage import maximum_filter, label
    I = ogdata.Island(name)
    game = db.parse((ogdata.DECODED / name / 'gamedata.data').read_bytes())
    meta = _meta_of(db, name)
    msize = next(struct.unpack('<ii', v) for _, n, v, s in attributes(meta) if n == 'MapSize')
    gh, area, water, river = g3.island_fields(game)
    hc = gh[1::2, 1::2]
    dry = hc > 0
    grade = np.hypot(*np.gradient(gh, .5))
    steep = maximum_filter(grade, size=3)[1::2, 1::2] > .25
    el = (area == 8193) & dry & ~steep & ~maximum_filter(river, size=3)
    g, _ = label(el)
    pop = np.bincount(g.ravel())
    pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    build = int(np.isin(g, order[pop[order] > 220]).sum())
    objs, wa = S._objects(game)
    cnt = {}
    for o in objs.values():
        if o['guid'] in (2882, 37926, 2969, 38471):
            cnt[o['guid']] = cnt.get(o['guid'], 0) + 1
    lines = S._river_lines(game)
    mines = [(o['pos'][0], o['pos'][2], o.get('dir', 0)) for o in objs.values() if o['guid'] in S.MINE_G and 'pos' in o]
    rivs = [(o['pos'][0], o['pos'][2], o.get('dir', 0)) for o in objs.values() if o['guid'] in S.RIVER_G and 'pos' in o]
    th = I.th.astype(np.float64)
    land = th > 0
    zone = land & M.disk_open(land & (I.area == 1), 1)
    d = dict(th=th, land=land, zone=zone, slope=I.slope.astype(np.float64), lines=[L for L in lines], mines=mines,
             rivslots=rivs, river=I.river)
    m = M.all_metrics(d, [])
    m['harbours'] = m['harbour_bays']
    m.update(g3.slope_metrics(gh, area, river))
    m.update(g3.waterway(gh, water, area)[0])
    m.update(name=name, map=int(msize[0]), n=int(I.n), dry=int(dry.sum()),
             area1_frac=round(float((area[dry] == 1).mean()), 3),
             a8193_dry=int(((area == 8193) & dry).sum()), buildable=build, build_ratio=round(build / max(1, int(dry.sum())), 3),
             river_tiles=int(river.sum()), river_curves=len(lines),
             river_curve_len=[round(float(M.line_length(L[:, :2])), 1) for L in lines],
             slot_obj=cnt, mine_slots=len(mines), river_slots_obj=len(rivs))
    return m


def sizes(force=False):
    import ogdata
    out = _dirs()['r3'] / 'og-sizes.json'
    if out.is_file() and not force:
        return dict(skipped=True)
    names = XL + sorted(p.name for p in (_dirs()['r3'] / 'decoded').iterdir() if p.is_dir())
    old = ogdata.DECODED, ogdata.CACHE, ogdata.RAW
    res, errors = {}, {}
    try:
        for i, n in enumerate(names):
            try:
                res[n] = _size_one(n)
            except Exception as e:                               # noqa: BLE001  (reported, table stays partial)
                errors[n] = repr(e)
            emit(stage='derive-sizes', done=i + 1, total=len(names), island=n)
    finally:
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = old
    if errors:
        raise RuntimeError('og-sizes: %d Inseln fehlgeschlagen: %s' % (len(errors), errors))
    tmp = out.with_name(out.name + '.part')
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(out)
    return dict(islands=len(res))


# ------------------------------------------------------------------ og-b3-sm (work/b3/og_sm.py)
def sm(force=False):
    import ogdata
    import plateau_b3 as P
    out = appenv.WORK / 'b3' / 'og-b3-sm.json'
    if out.is_file() and not force:
        return dict(skipped=True)
    d = _dirs()
    sets = [(d['r3'], SM)]
    if (d['r4a'] / 'decoded').is_dir():                          # volcanic DLC islands only if they were read
        sets.append((d['r4a'], [n for n in DLC if (d['r4a'] / 'decoded' / n).is_dir()]))
    res = {'_version': P.MEASURE_VERSION}
    old = ogdata.DECODED, P.MINFO
    total = sum(len(x[1]) for x in sets)
    k = 0
    try:
        for root, names in sets:
            ogdata.DECODED, P.MINFO = root / 'decoded', root / 'og'
            for n in names:
                if not (root / 'decoded' / n).is_dir():
                    continue
                try:
                    res[n] = P.measure('og:' + n)
                except Exception as e:                           # noqa: BLE001  (same as the developer script)
                    res[n] = {'error': repr(e)}
                k += 1
                emit(stage='derive-b3', done=k, total=total, island=n)
    finally:
        ogdata.DECODED, P.MINFO = old
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out)
    return dict(islands=len(res) - 1, errors=sorted(n for n, v in res.items() if isinstance(v, dict) and 'error' in v))


# ------------------------------------------------------------------ M1 module library
def m1(force=False):
    import module_m1
    if (module_m1.LIB / 'index.json').is_file() and not force:
        return dict(skipped=True)
    emit(stage='derive-m1', step='analyse')
    module_m1.analyse()
    emit(stage='derive-m1', step='build')
    module_m1.build()
    if not (module_m1.LIB / 'index.json').is_file():
        raise RuntimeError('M1-Bibliothek nicht erzeugt (work/m1/lib/index.json fehlt)')
    return dict(modules=len(list(module_m1.LIB.glob('*.npz'))))

# ------------------------------------------------------------------ og-vulkan (work/r4/og_vulkan.py)
def vulkan(force=False):
    """R2: size statistics of the 5 volcanic DLC islands (VS / VM gates of vulkan_r4), same code as og-sizes."""
    import ogdata
    out = appenv.WORK / 'r4' / 'og-vulkan.json'
    if out.is_file() and not force:
        return dict(skipped=True)
    dec = _dirs()['r4a'] / 'decoded'
    names = [n for n in DLC if (dec / n / 'gamedata.data').is_file()]
    if not names:
        return dict(skipped=True, note='no volcano DLC islands read (DLC not installed?)')
    old = ogdata.DECODED, ogdata.CACHE, ogdata.RAW
    res = {}
    try:
        for i, n in enumerate(names):
            res[n] = _size_one(n)
            emit(stage='derive-vulkan', done=i + 1, total=len(names), island=n)
    finally:
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = old
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(out)
    return dict(islands=len(res))


STEPS = (('sizes', sizes), ('sm', sm), ('m1', m1), ('vulkan', vulkan))


def derive(force=False, only=None):
    appenv.setup()
    rep = {}
    for name, fn in STEPS:
        if only and name != only:
            continue
        t = time.time()
        r = fn(force)
        r['seconds'] = round(time.time() - t, 1)
        rep[name] = r
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description='OG-abgeleitete Tabellen aus der lokalen Installation messen')
    ap.add_argument('--only', choices=[s for s, _ in STEPS])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    print(json.dumps(derive(a.force, a.only), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
