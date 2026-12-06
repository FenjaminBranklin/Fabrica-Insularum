"""First start: read the original game data the generator needs from the LOCAL Anno 117 installation.

The release contains no Ubisoft file.  refdata/game_files.json lists path, archive, size and SHA-256 of every
original file the pipeline reads (12 roman OG islands as exemplars, island infos, assets.xml, the textures and
prop configs of the offline renderer, the material set).  This script

  1. finds the game (appenv: Ubisoft Connect / Steam / usual paths / explicit choice),
  2. extracts exactly these files (read-only access to the archives) into work/ and checks every hash,
  3. unpacks the 12 island archives (.a7m) into work/og-decoded and the export template (XL04) payload,
  4. copies the generator's own reference tables (refdata/work/...) into work/,
  5. optionally (--warm) builds the per-island caches (work/og-cache) that the pipeline would otherwise build
     on the first seed.

    python prepare_data.py [--game-dir <folder>] [--check] [--warm] [--json]

Progress lines start with '@@' + JSON (same convention as the GUI worker).  Exit code 0 = ready.
A hash mismatch (other game version) is reported, the file is still used: the pipeline works, but a seed can
then produce a slightly different island than on the developer PC.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import appenv            # noqa: E402
import gamefiles         # noqa: E402

REFDATA = HERE / 'refdata'
MANIFEST = REFDATA / 'game_files.json'
STAMP = appenv.WORK / 'prepared.json'
# R1: files the user's game version ships differently (game update after the manifest was made): extracted from the
# installation anyway, recorded here with their own size/SHA-256 and accepted by check() - otherwise a patched game
# would never become "ready" (found on 24.11.2026: assets.xml changed with a game update).
VERSIONS = appenv.WORK / 'game-version-files.json'
OG_ISLANDS_POOL = 'data/base/provinces/roman/islands/pool/'
# own derived tables shipped in refdata/work (no game data); listed explicitly so a broken package is detected
DERIVED = ['r3/og-sizes.json', 'b3/og-b3-sm.json', 'm1/lib/index.json']     # derive_og (L/M/S pipeline)
REQUIRED_REFDATA = ['gen2/og-stats.json', 'gen3/og-gates.json', 'v16-table.npy', 'og-cache/tint-classes.npy']


def emit(**kw):
    kw['t'] = round(time.time(), 2)
    sys.stdout.write('@@' + json.dumps(kw, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def target_path(f):
    base = appenv.WORK / f['target']
    if f.get('layout_archive'):
        base = base / f['archive']
    return base / f['path']


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def og_names(m):
    return sorted({f['path'].split('/')[6] for f in m['files']
                   if f['target'] == 'og-islands' and f['path'].startswith(OG_ISLANDS_POOL) and f['path'].endswith('.a7m')})


def accepted_versions():
    try:
        return json.loads(VERSIONS.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def file_ok(f, p, acc, deep=False):
    """Manifest file f present at p - the reference version or the recorded version of the user's game."""
    if not p.is_file():
        return False
    ok = [(f['size'], f['sha256'])]
    if f['path'] in acc:
        ok.append((acc[f['path']]['size'], acc[f['path']]['sha256']))
    size = p.stat().st_size
    if not any(size == s for s, _ in ok):
        return False
    return not deep or sha_file(p) in {h for s, h in ok if s == size}


def check(m=None, deep=False):
    """State of work/: missing / wrong files (deep = hash every file, otherwise size)."""
    m = m or manifest()
    acc = accepted_versions()
    bad = []
    for f in m['files']:
        if not file_ok(f, target_path(f), acc, deep):
            bad.append(f)
    names = og_names(m)
    dec = [n for n in names if not ((appenv.WORK / 'og-decoded' / n / 'gamedata.data').is_file()
                                    and (appenv.WORK / 'og-decoded' / n / 'rd3d.data').is_file())]
    pay = [f for f in m.get('payloads', []) if not (appenv.WORK / f['target'] / f['member']).is_file()]
    bad += pay
    ref = [p for p in REFDATA.joinpath('work').rglob('*') if p.is_file()
           and not (appenv.WORK / p.relative_to(REFDATA / 'work')).is_file()]
    ref += [REFDATA / 'work' / r for r in REQUIRED_REFDATA
            if not (appenv.WORK / r).is_file() and not (REFDATA / 'work' / r).is_file()]
    pool = pool_ready()
    # R2: map templates, TAMPER skeleton terrain and the S/M/L export templates belong to the first start too (an
    # installation prepared by an older version re-runs only these quick steps)
    r2 = dict(templates=tamper_ready(), skeleton=skeleton_ready(), size_templates=size_templates_ready())
    # R2b: the measured L/M/S tables belong to 'ready' (0.12.0 called a first start with a failed derivation ready;
    # such installations re-run the quick missing steps once)
    derived = [r for r in DERIVED if not (appenv.WORK / r).exists()]
    stray = stray_decoded()
    return dict(missing_game_files=len(bad), missing_decoded=dec, missing_refdata=[str(p) for p in ref],
                pool_islands=pool, r2=r2, missing_derived=derived, stray_decoded=stray,
                warnings=['work/og-decoded: %d entr%s that %s no island folder (ignored by the generator): %s'
                          % (len(stray), 'y' if len(stray) == 1 else 'ies', 'is' if len(stray) == 1 else 'are',
                             ', '.join(stray[:8]) + (' ...' if len(stray) > 8 else ''))] if stray else [],
                ready=not bad and not dec and not ref and pool and all(r2.values()) and not derived)


def stray_decoded():
    """Hotfix 0.12.4 (GitHub #2): entries of work/og-decoded that are no OG island folder (no gamedata.data), e.g.
    .DS_Store, desktop.ini, Thumbs.db.  ogdata.py ignores them; --check lists them as a warning, 'ready' unchanged."""
    root = appenv.WORK / 'og-decoded'
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if not (p.is_dir() and (p / 'gamedata.data').is_file()))


def extract(m, game_dir):
    maindata = Path(game_dir) / 'maindata'
    order = gamefiles.load_order(maindata)
    by_name = {p.name: p for p in order}
    acc = accepted_versions()
    todo = [f for f in m['files'] if not file_ok(f, target_path(f), acc)]
    emit(stage='extract', total=len(m['files']), todo=len(todo))
    if not todo:
        return dict(extracted=0, mismatch=sorted(acc), fallback=[])
    # index the needed archives once: wanted path -> entries (in load order)
    wanted = defaultdict(list)
    for f in todo:
        wanted[f['path'].lower()].append(f)
    found = defaultdict(dict)                    # path -> {archive name: Entry}
    for arc in order:
        for e in gamefiles.entries(arc):
            k = e.name.lower()
            if k in wanted:
                found[k][arc.name] = e
    jobs = defaultdict(list)                     # archive -> [(file, entry)]
    fallback, missing = [], []
    for f in todo:
        cands = found.get(f['path'].lower(), {})
        e = cands.get(f['archive'])
        if e is None and not f.get('layout_archive') and cands:
            # other game version: take the newest archive that has the file (load order), report it
            e = [cands[a.name] for a in order if a.name in cands][-1]
            fallback.append(dict(path=f['path'], wanted=f['archive'], used=e.archive.name))
        if e is None:
            missing.append(f['path'])
            continue
        jobs[e.archive.name].append((f, e))
    if missing:
        raise RuntimeError('%d Originaldateien nicht in der Installation gefunden, z. B. %s' % (len(missing), missing[0]))
    mismatch = []
    done = 0
    for arc, items in sorted(jobs.items()):
        with gamefiles.Reader(by_name[arc]) as r:
            for f, e in sorted(items, key=lambda x: (x[1].block, x[1].fo)):
                data = r.read(e)
                p = target_path(f)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.name + '.part')
                tmp.write_bytes(data)
                tmp.replace(p)
                h = hashlib.sha256(data).hexdigest()
                if h != f['sha256']:
                    mismatch.append(f['path'])
                    acc[f['path']] = dict(size=len(data), sha256=h, archive=e.archive.name,
                                          reference=dict(size=f['size'], sha256=f['sha256']))
                done += 1
                if done % 50 == 0 or done == len(todo):
                    emit(stage='extract', done=done, total=len(todo), archive=arc)
    if mismatch:
        VERSIONS.write_text(json.dumps(acc, indent=1, ensure_ascii=False), encoding='utf-8')
    return dict(extracted=done, mismatch=sorted(set(mismatch) | set(acc)), fallback=fallback)


def decode(m):
    names = og_names(m)
    out = []
    for i, n in enumerate(names):
        d = appenv.WORK / 'og-decoded' / n
        if (d / 'gamedata.data').is_file() and (d / 'rd3d.data').is_file():
            continue
        a7m = appenv.WORK / 'og-islands' / OG_ISLANDS_POOL / n / (n + '.a7m')
        tmp = d.with_name(n + '.part')
        if tmp.exists():
            shutil.rmtree(str(tmp))                      # our own half-written temp folder
        gamefiles.extract_all(a7m, tmp)
        tmp.rename(d)
        out.append(n)
        emit(stage='decode', done=i + 1, total=len(names), island=n)
    return out


# R1: since N2/SM the pipeline cuts its module libraries (muendung_g2, module_m1, ...) lazily from ALL Latium pool
# islands - also for XL.  Same selection as the developer's <WS>/work/r3/extract_og.py: roman L/M/S pool islands
# (.a7m + .a7minfo) from provinces_roman.rda and the zz_patchfiles overlays (later archive wins), decoded payloads in
# work/r3/decoded.  Read-only from the user's installation; nothing of it is shipped.
POOL_RX = r'^data/base/provinces/roman/islands/pool/roman_island_(large|medium|small)_\d+/[^/]+\.a7m(info)?$'
POOL_STAMP = appenv.WORK / 'r3' / 'pool.json'


def pool_ready(caches=True):
    try:
        names = json.loads(POOL_STAMP.read_text(encoding='utf-8'))['islands']
    except (OSError, ValueError, KeyError):
        return False
    dec, cache = appenv.WORK / 'r3' / 'decoded', appenv.WORK / 'r3' / 'cache'
    return bool(names) and all((dec / n / 'gamedata.data').is_file() and (dec / n / 'rd3d.data').is_file()
                               and (not caches or ((cache / (n + '.npz')).is_file()
                                                   and (cache / (n + '-extra.npz')).is_file())) for n in names)


def pool_caches():
    """Per-island grids of the pool islands in work/r3/cache (<name>.npz, <name>-extra.npz): module_m1 / muendung_g2
    read them directly.  Same code as the XL/L caches (ogdata.Island), pointed at work/r3 - as the developer's
    work/r3 scripts do."""
    appenv.setup()
    import ogdata
    names = json.loads(POOL_STAMP.read_text(encoding='utf-8'))['islands']
    r3 = appenv.WORK / 'r3'
    old = ogdata.DECODED, ogdata.CACHE, ogdata.RAW
    ogdata.DECODED, ogdata.CACHE, ogdata.RAW = r3 / 'decoded', r3 / 'cache', r3 / 'og'
    try:
        for i, n in enumerate(names):
            ogdata.Island(n)
            emit(stage='pool-cache', done=i + 1, total=len(names), island=n)
    finally:
        ogdata.DECODED, ogdata.CACHE, ogdata.RAW = old
    return len(names)


def pool_islands(game_dir):
    import re
    if pool_ready(caches=False):
        return dict(islands=json.loads(POOL_STAMP.read_text(encoding='utf-8'))['islands'], extracted=0)
    rx = re.compile(POOL_RX, re.I)
    order = [a for a in gamefiles.load_order(Path(game_dir) / 'maindata')
             if a.name.lower() == 'provinces_roman.rda' or a.name.lower().startswith('zz_patchfiles')]
    newest = {}                                  # path -> (archive, entry); later archive in load order wins
    for arc in order:
        for e in gamefiles.entries(arc):
            if rx.search(e.name):
                newest[e.name.lower()] = (arc, e)
    if not newest:
        raise RuntimeError('Keine Latium-Poolinseln (L/M/S) in der Installation gefunden')
    og = appenv.WORK / 'r3' / 'og'
    by_arc = defaultdict(list)
    for arc, e in newest.values():
        by_arc[arc].append(e)
    done = 0
    for arc, items in sorted(by_arc.items(), key=lambda x: x[0].name):
        with gamefiles.Reader(arc) as r:
            for e in sorted(items, key=lambda e: (e.block, e.fo)):
                p = og / e.name
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.name + '.part')
                tmp.write_bytes(r.read(e))
                tmp.replace(p)
                done += 1
        emit(stage='pool', done=done, total=len(newest), archive=arc.name)
    names = []
    a7ms = sorted(og.rglob('*.a7m'))
    for i, a7m in enumerate(a7ms):
        d = appenv.WORK / 'r3' / 'decoded' / a7m.stem
        if not ((d / 'gamedata.data').is_file() and (d / 'rd3d.data').is_file()):
            tmp = d.with_name(a7m.stem + '.part')
            if tmp.exists():
                shutil.rmtree(str(tmp))                  # our own half-written temp folder
            gamefiles.extract_all(a7m, tmp)
            if d.exists():
                shutil.rmtree(str(d))                    # incomplete earlier decode of this island (own data)
            tmp.rename(d)
        names.append(a7m.stem)
        emit(stage='pool-decode', done=i + 1, total=len(a7ms), island=a7m.stem)
    POOL_STAMP.write_text(json.dumps(dict(islands=names, archives=sorted(a.name for a in by_arc)), indent=1),
                          encoding='utf-8')
    return dict(islands=names, extracted=done)


MAT_RX = (r'^data/base/provinces/roman/islands/pool/(roman_island_(medium|small)_\d+)/_gamedata/\1/materialmaps/0/'
          r'mat(alpha|id)\.dds$')


def pool_matmaps(game_dir):
    """R1b: full-resolution material maps of the M/S pool islands (matalpha/matid.dds) below work/m1/og-raw, the
    place module_m1.OG.matdir reads them from (the XL/L ones come with the island files of the manifest)."""
    import re
    rx = re.compile(MAT_RX, re.I)
    root = appenv.WORK / 'm1' / 'og-raw'
    order = [a for a in gamefiles.load_order(Path(game_dir) / 'maindata')
             if a.name.lower() == 'provinces_roman.rda' or a.name.lower().startswith('zz_patchfiles')]
    newest = {}                                  # path -> (archive, entry); later archive in load order wins
    for arc in order:
        for e in gamefiles.entries(arc):
            if rx.search(e.name):
                newest[e.name.lower()] = (arc, e)
    todo = [(a, e) for a, e in newest.values() if not (root / e.name).is_file()]
    by_arc = defaultdict(list)
    for arc, e in todo:
        by_arc[arc].append(e)
    done = 0
    for arc, items in sorted(by_arc.items(), key=lambda x: x[0].name):
        with gamefiles.Reader(arc) as r:
            for e in sorted(items, key=lambda e: (e.block, e.fo)):
                q = root / e.name
                q.parent.mkdir(parents=True, exist_ok=True)
                tmp = q.with_name(q.name + '.part')
                tmp.write_bytes(r.read(e))
                tmp.replace(q)
                done += 1
        emit(stage='pool-mat', done=done, total=len(todo), archive=arc.name)
    return dict(found=len(newest), extracted=done)


def payloads(m, game_dir):
    """Unpacked payload of one island archive (e.g. XL04 gamedata.data / rd3d.data, the export template)."""
    todo = [f for f in m.get('payloads', []) if not (appenv.WORK / f['target'] / f['member']).is_file()]
    mismatch = []
    groups = defaultdict(list)
    for f in todo:
        groups[(f['archive'], f['a7m'])].append(f)
    for (arc, a7m), items in groups.items():
        archive = Path(game_dir) / 'maindata' / arc
        e = next((x for x in gamefiles.entries(archive) if x.name.lower() == a7m.lower()), None) if archive.is_file() else None
        if e is None:                                    # other game version: newest archive with this island
            for a in gamefiles.load_order(Path(game_dir) / 'maindata'):
                e = next((x for x in gamefiles.entries(a) if x.name.lower() == a7m.lower()), e)
        if e is None:
            raise RuntimeError('Inselarchiv nicht gefunden: %s' % a7m)
        with gamefiles.Reader(e.archive) as r:
            data = r.read(e)
        out = appenv.WORK / items[0]['target']
        tmp_a7m = out.with_name(out.name + '.a7m.part')
        tmp_a7m.parent.mkdir(parents=True, exist_ok=True)
        tmp_a7m.write_bytes(data)
        try:
            with gamefiles.Reader(tmp_a7m) as rr:
                members = {x.name: x for x in gamefiles.entries(tmp_a7m)}
                out.mkdir(parents=True, exist_ok=True)
                for f in items:
                    b = rr.read(members[f['member']])
                    (out / f['member']).write_bytes(b)
                    if hashlib.sha256(b).hexdigest() != f['sha256']:
                        mismatch.append(f['target'] + '/' + f['member'])
        finally:
            tmp_a7m.unlink()                              # our own temporary copy
        emit(stage='payload', target=items[0]['target'], files=len(items))
    return mismatch


# ------------------------------------------------------------------ R2 (0.12.0): volcano DLC islands + map templates
# VS / VM (vulkan_r4) use an OG volcanic island as export template and the decoded DLC islands as reference
# (developer: <WS>/work/r4a/extract_dlc.py -> work/r4a/og, unpack -> work/r4a/decoded).  Same files, read-only from
# the user's installation (dlc01_provinces.rda + zz_patchfiles overlays, later archive wins).  Without the DLC the
# step reports 'no-dlc' and VS / VM / DLC maps stay off; nothing of it is shipped.
DLC_NAMES = ['roman_dlc01_island_medium_01', 'roman_dlc01_island_medium_02', 'roman_dlc01_island_medium_03',
             'roman_dlc01_island_small_02', 'roman_dlc_01_island_small_01']
DLC_RX = r'^data/dlc01/provinces/roman/islands/pool/(%s)/' % '|'.join(DLC_NAMES)
DLC_STAMP = appenv.WORK / 'r4a' / 'dlc.json'
# Map path (karte_r5 / tamper_bridge / startkontor): the province templates (.a7tinfo) and the asset list, which the
# developer gets from TAMPER's "Import from Game".  R2: read by the first start itself into work/tamper/extracted
# (same layout as TAMPER's %APPDATA%/Anno117MapEditor/extracted; tamper_bridge points there in the release).
TAMPER_RX = (r'^data/(base|dlc01)/provinces/(roman|celtic)/templates/pool/[^/]+/[^/]+\.a7tinfo$|'   # map: Latium + Albion
             r'^data/base/config/export/[^/]+$')
TAMPER_STAMP = appenv.WORK / 'tamper' / 'extracted.json'


def _newest(game_dir, rx, archive_ok):
    import re
    rx = re.compile(rx, re.I)
    newest = {}
    for arc in gamefiles.load_order(Path(game_dir) / 'maindata'):
        if not archive_ok(arc.name.lower()):
            continue
        for e in gamefiles.entries(arc):
            if rx.search(e.name):
                newest[e.name.lower()] = (arc, e)
    return newest


def _write_newest(newest, root, stage):
    by_arc = defaultdict(list)
    for arc, e in newest.values():
        by_arc[arc].append(e)
    done = 0
    for arc, items in sorted(by_arc.items(), key=lambda x: x[0].name):
        with gamefiles.Reader(arc) as r:
            for e in sorted(items, key=lambda e: (e.block, e.fo)):
                p = root / e.name
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.name + '.part')
                tmp.write_bytes(r.read(e))
                tmp.replace(p)
                done += 1
        emit(stage=stage, done=done, total=len(newest), archive=arc.name)
    return sorted(a.name for a in by_arc)


def dlc_ready():
    try:
        names = json.loads(DLC_STAMP.read_text(encoding='utf-8'))['islands']
    except (OSError, ValueError, KeyError):
        return False
    dec = appenv.WORK / 'r4a' / 'decoded'
    return bool(names) and all((dec / n / 'gamedata.data').is_file() and (dec / n / 'rd3d.data').is_file()
                               for n in names)


def dlc_islands(game_dir):
    if dlc_ready():
        return dict(islands=json.loads(DLC_STAMP.read_text(encoding='utf-8'))['islands'], extracted=0)
    newest = _newest(game_dir, DLC_RX, lambda a: a == 'dlc01_provinces.rda' or a.startswith('zz_patchfiles'))
    if not newest:
        emit(stage='dlc', state='no-dlc')
        return dict(islands=[], extracted=0, note='no-dlc')
    og = appenv.WORK / 'r4a' / 'og'
    archives = _write_newest(newest, og, 'dlc')
    names = []
    for i, n in enumerate(DLC_NAMES):
        a7m = og / 'data/dlc01/provinces/roman/islands/pool' / n / (n + '.a7m')
        if not a7m.is_file():
            continue
        d = appenv.WORK / 'r4a' / 'decoded' / n
        if not ((d / 'gamedata.data').is_file() and (d / 'rd3d.data').is_file()):
            tmp = d.with_name(n + '.part')
            if tmp.exists():
                shutil.rmtree(str(tmp))                  # our own half-written temp folder
            gamefiles.extract_all(a7m, tmp)
            if d.exists():
                shutil.rmtree(str(d))                    # incomplete earlier decode of this island (own data)
            tmp.rename(d)
        names.append(n)
        emit(stage='dlc-decode', done=i + 1, total=len(DLC_NAMES), island=n)
    DLC_STAMP.write_text(json.dumps(dict(islands=names, archives=archives), indent=1), encoding='utf-8')
    return dict(islands=names, extracted=len(newest))


def tamper_ready():
    try:
        st = json.loads(TAMPER_STAMP.read_text(encoding='utf-8'))
        return st['files'] > 0 and st.get('rx') == TAMPER_RX and \
            (appenv.WORK / 'tamper/extracted/data/base/config/export/assets.xml').is_file()
    except (OSError, ValueError, KeyError):
        return False


def tamper_data(game_dir):
    if tamper_ready():
        return dict(files=json.loads(TAMPER_STAMP.read_text(encoding='utf-8'))['files'], extracted=0)
    newest = _newest(game_dir, TAMPER_RX, lambda a: a.endswith('.rda'))
    root = appenv.WORK / 'tamper' / 'extracted'
    archives = _write_newest(newest, root, 'templates')
    TAMPER_STAMP.write_text(json.dumps(dict(files=len(newest), archives=archives, rx=TAMPER_RX), indent=1),
                            encoding='utf-8')
    return dict(files=len(newest), extracted=len(newest))


# R2: TAMPER's map-mod skeletons ('[Map] $ModName (TAMPER)', '... Enlarged (TAMPER)'), which its exporter fills.  The
# pre-baked terrain files (.a7t) in TAMPER's repository are byte-identical copies of game templates (checked by
# SHA-256: Latium = roman_province_corners_01_<d>, enlarged = dlc01 roman_province_donut_01_<d>_dlc01expanded,
# Albion = celtic_province_default_01_<d>), so the package ships the skeleton WITHOUT them and the first start reads
# them from the user's installation.  The .a7te, assets.xml, texts and modinfo.json are TAMPER's own files (MIT).
SKELETONS = ('[Map] $ModName (TAMPER)', '[Map] $ModName Enlarged (TAMPER)')
SKELETON_STAMP = appenv.WORK / 'tamper' / 'skeleton.json'


def _skeleton_source(name):
    import re
    m = re.match(r'\$ModName_(latium|albion)_(easy|medium|hard)(_enlarged)?\.a7t$', name)
    if m is None:
        return None
    reg, d, enl = m.groups()
    if enl:
        s = 'roman_province_donut_01_%s_dlc01expanded' % d
        return 'data/dlc01/provinces/roman/templates/pool/%s/%s.a7t' % (s, s)
    s = ('roman_province_corners_01_%s' if reg == 'latium' else 'celtic_province_default_01_%s') % d
    return 'data/base/provinces/%s/templates/pool/%s/%s.a7t' % ('roman' if reg == 'latium' else 'celtic', s, s)


def skeleton_ready():
    try:
        return json.loads(SKELETON_STAMP.read_text(encoding='utf-8')).get('missing') == []
    except (OSError, ValueError):
        return False


def tamper_skeleton(game_dir):
    import re
    import zipfile
    if skeleton_ready():
        return dict(skipped=True)
    root = appenv.long_path(appenv.WORK / 'tamper' / 'skeleton')    # inner paths ~110 characters
    want = {}
    with zipfile.ZipFile(str(appenv.VENDOR / 'tamper-skeleton.zip')) as z:   # TAMPER's own skeleton files (no .a7t)
        for info in z.infolist():
            if info.is_dir():
                continue
            dst = root.joinpath(*info.filename.split('/'))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(info))
            if dst.suffix == '.a7te':                    # every terrain template has its .a7t next to the .a7te
                t = dst.with_suffix('.a7t')
                game = _skeleton_source(t.name)
                if game is not None:
                    want.setdefault(game.lower(), []).append(t)
    rx = '^(%s)$' % '|'.join(re.escape(g) for g in sorted(want))
    newest = _newest(game_dir, rx, lambda a: a.endswith('.rda'))
    by_arc = defaultdict(list)
    for arc, e in newest.values():
        by_arc[arc].append(e)
    done = 0
    for arc, items in sorted(by_arc.items(), key=lambda x: x[0].name):
        with gamefiles.Reader(arc) as r:
            for e in items:
                data = r.read(e)
                for t in want[e.name.lower()]:
                    tmp = t.with_name(t.name + '.part')
                    tmp.write_bytes(data)
                    tmp.replace(t)
                    done += 1
    missing = sorted(t.name for ts in want.values() for t in ts if not t.is_file())
    SKELETON_STAMP.write_text(json.dumps(dict(files=done, missing=missing), indent=1), encoding='utf-8')
    emit(stage='templates', skeleton=done, missing=len(missing))
    return dict(files=done, missing=missing)


# R2: export templates of the A1 sizes (groessen_r3 SIZES: S small_06, M medium_01, L large_01 -> work/r3/tpl; karte_r5
# SF: small_07 -> work/r5/tpl), complete island folders (.a7m/.a7me/.a7minfo/_gamedata) read from the user's game.
# The developer had them from an earlier extraction; without them every L/M build stopped in its terrain step.
SIZE_TEMPLATES = {'r3': ('roman_island_small_06', 'roman_island_medium_01', 'roman_island_large_01'),
                  'r5': ('roman_island_small_07',)}
SIZE_TPL_STAMP = appenv.WORK / 'r3' / 'tpl.json'


def size_templates_ready():
    try:
        return json.loads(SIZE_TPL_STAMP.read_text(encoding='utf-8')).get('templates') == \
            {k: list(v) for k, v in SIZE_TEMPLATES.items()}
    except (OSError, ValueError):
        return False


def size_templates(game_dir):
    if size_templates_ready():
        return dict(skipped=True)
    out = {}
    for sub, names in SIZE_TEMPLATES.items():
        rx = r'^data/base/provinces/roman/islands/pool/(%s)/' % '|'.join(names)
        newest = _newest(game_dir, rx, lambda a: a.endswith('.rda'))
        root = appenv.long_path(appenv.WORK / sub / 'tpl')
        _write_newest(newest, root, 'size-templates')
        out[sub] = len(newest)
    SIZE_TPL_STAMP.parent.mkdir(parents=True, exist_ok=True)
    SIZE_TPL_STAMP.write_text(json.dumps(dict(templates={k: list(v) for k, v in SIZE_TEMPLATES.items()}, files=out),
                                         indent=1), encoding='utf-8')
    return dict(files=out)


def copy_refdata():
    out = []
    for p in sorted(REFDATA.joinpath('work').rglob('*')):
        if p.is_file():
            dst = appenv.WORK / p.relative_to(REFDATA / 'work')
            if not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(p), str(dst))
                out.append(dst.relative_to(appenv.WORK).as_posix())
    return out


def derive_tables():
    """R1b: og-sizes, og-b3-sm and the M1 module library, measured on the islands just read (derive_og.py).
    Without them the A1 pipeline (L/M/S) stays off; a failure is reported, the XL path keeps working."""
    # R2b (0.12.1): some generator modules read sys.argv[1] as their seed at import time; started as
    # 'prepare_data.py --warm' (the GUI's first start) every island failed with "int('--warm')" and the L/M/S tables
    # were never written (0.12.0, the tester's test: 'Neue Inseln' then refused L/M/S)
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        import derive_og
        return derive_og.derive()
    except Exception as e:                                   # noqa: BLE001  (shown in the GUI)
        emit(stage='derive-error', error=repr(e))
        return dict(error=repr(e))
    finally:
        sys.argv = argv


def warm(m):
    """Per-island caches (og-cache/*.npz, *-extra.npz), as the pipeline builds them on first use."""
    appenv.setup()
    import ogdata
    names = og_names(m)
    for i, n in enumerate(names):
        ogdata.Island(n)
        emit(stage='warm', done=i + 1, total=len(names), island=n)


def prepare(game_dir=None, do_warm=False):
    t = time.time()
    if game_dir:
        game = appenv.set_game_dir(game_dir)
    else:
        game = appenv.find_game_dir()
    if game is None:
        raise RuntimeError('Anno 117 wurde nicht gefunden (Ubisoft Connect, Steam, uebliche Pfade). Spielordner mit '
                           '--game-dir "<Ordner>" angeben oder in der Oberflaeche waehlen.')
    emit(stage='game', game_dir=str(game))
    m = manifest()
    appenv.WORK.mkdir(parents=True, exist_ok=True)
    rep = dict(game_dir=str(game), game_archives_checked={})
    for name, size in m['archives'].items():
        p = game / 'maindata' / name
        rep['game_archives_checked'][name] = 'same size' if p.is_file() and p.stat().st_size == size else \
            ('other size (other game version?)' if p.is_file() else 'missing')
    # R2b (0.12.1): every step announces its start (stage without counts) - the GUI shows the step that really
    # runs instead of the last count of the previous one (0.12.0: 'Materialkarten 30 von 30' during the DLC step)
    emit(stage='extract')
    rep.update(extract(m, game))
    emit(stage='decode')
    rep['decoded'] = decode(m)
    emit(stage='pool')
    rep['pool'] = pool_islands(game)
    emit(stage='pool-cache')
    rep['pool']['caches'] = pool_caches()
    emit(stage='pool-mat')
    rep['pool']['matmaps'] = pool_matmaps(game)
    emit(stage='dlc')
    rep['dlc'] = dlc_islands(game)                    # R2: VS / VM (volcano DLC), before derive (og-vulkan)
    emit(stage='templates')
    rep['templates'] = tamper_data(game)              # R2: map templates + asset list (map path)
    rep['skeleton'] = tamper_skeleton(game)           # R2: TAMPER map-mod skeleton terrain (.a7t) from the game
    emit(stage='size-templates')
    rep['size_templates'] = size_templates(game)      # R2: export templates of S / M / L (work/r3/tpl, r5/tpl)
    emit(stage='payload')
    rep['mismatch'] += payloads(m, game)
    rep['refdata_copied'] = copy_refdata()
    emit(stage='derive-sizes')
    rep['derived'] = derive_tables()
    if do_warm:
        emit(stage='warm')
        warm(m)
    rep['check'] = check(m)
    rep['seconds'] = round(time.time() - t, 1)
    rep['identical_to_reference'] = not rep['mismatch'] and not rep['fallback']
    STAMP.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
    emit(stage='done', ready=rep['check']['ready'], identical=rep['identical_to_reference'], seconds=rep['seconds'])
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description='Originaldaten aus der lokalen Anno-117-Installation vorbereiten')
    ap.add_argument('--game-dir')
    ap.add_argument('--check', action='store_true', help='nur pruefen (Groesse; mit --deep Pruefsumme)')
    ap.add_argument('--deep', action='store_true')
    ap.add_argument('--warm', action='store_true', help='Insel-Caches gleich mit erzeugen')
    a = ap.parse_args(argv)
    if a.check:
        r = check(deep=a.deep)
        print(json.dumps(r, indent=1, ensure_ascii=False))
        for w in r.get('warnings') or []:
            print('WARNUNG / WARNING:', w, file=sys.stderr)
        return 0 if r['ready'] else 1
    try:
        r = prepare(a.game_dir, a.warm)
    except Exception as e:                                   # clear message for the GUI / console
        emit(stage='error', error=str(e))
        print('FEHLER:', e)
        return 2
    print(json.dumps({k: v for k, v in r.items() if k != 'game_archives_checked'}, indent=1, ensure_ascii=False))
    return 0 if r['check']['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())
