"""SK: start Kontor on generated maps (tester 02.12.: "no start Kontor when a generated map starts").

Cause (measured, reports in <project>/source/generator-startkontor/README.md): the game spawns the start Kontor and the
start ship at the Coastline_StartCoast object (GUID 32617, AreaManagerData) of the start island.  Every generated XL
(OG template roman_island_extralarge_04, like OG XL03/XL04) and every VS has NO such object; generated L, M, S and VM have
one.  The map builders put generated XLs FIXED on every Starter place (karte_r5, the 3072 map) or make island 1 = the
largest island (XL) the only Starter (debug_testmodus), so the human start island never has a start coast.  The OG maps
keep their Starter places random, and the game fills them from the Starter pool (OG XL01/XL02 and all OG L have one).

Fix (islands unchanged, map template only): the Starter role follows the start coast.  A fixed island keeps or gets
the role Starter only when its own file has a Coastline_StartCoast that is a usable Kontor site (curve on the beach,
open sea in front, same rule for OG and generated islands).  Fixed Starters without one become Normal; fixed L/XL islands
with one become Starter until the template has its original number of Starters again (base places only, so the map
without the DLC keeps the same Starters).  Positions, islands and every other element stay unchanged.

    python startkontor.py check <package zip | package folder | map mod folder> [--islands <zip|folder> ...] [--json out]
    python startkontor.py check --vanilla [chain]      OG pool template (random Starter places, OG Starter pool)
    python startkontor.py fix <package zip | folder> <out folder> [--islands ...]
                                                       retrofit: same map mod with the Starter roles fixed (a7tinfo
                                                       decoded -> roles -> recompressed, everything else byte-identical)
    python startkontor.py island <a7m> [...]           start coast rows of single island files

Switch: SK_OFF=1 = old behaviour in karte_r5 / debug_testmodus (no role change, check reported but not gating).
"""
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

BASE = Path(os.environ.get('ANNO_WS') or Path(__file__).resolve().parent)   # generator workspace (WS)
VERSION = 'sk.1'
ON = os.environ.get('SK_OFF') != '1'
START_COAST, COAST = 32617, 1003910            # assets.xml: Coastline_StartCoast / Coastline (template Coastline)
STARTER_SIZES = ('ExtraLarge', 'Large')         # TAMPER mod_exporter: L is the smallest Starter size
SEA_PROBE = 12.                                 # tiles seaward of the curve that must be open sea (K2 d_profile -12..+12)
SD_MIN, SD_MAX = .5, 6.                         # curve median distance inland of the waterline (tiles; OG 1.7-2.9)
SD_P10_MIN = -1.                                # 10th percentile: the curve may not run out into the water (pre-K2 -5.5)
SEA_SHARE_MIN = .6                              # share of curve points with open sea SEA_PROBE tiles out
GAME_EXPORT = BASE/'work/tamper/extracted/data/base/config/export'   # release: first start (prepare_data)      # read-only copies of the game's assets/properties
LATIUM_SESSION = 3245                           # SessionMeta "Province Roman Italia" (log: Creating session ... (3245))
_CACHE = {}


def _b4():
    import vulkan_b4 as B
    return B


# ============================================================================================ island files
def coast_rows(G):
    """Harbour curves (Coastline / Coastline_StartCoast) of one island gamedata document with the Kontor-site values:
    sd_* = signed distance of the curve points to the waterline (tiles, + = inland), sea_share = share of the points
    with open sea (water connected to the file border) SEA_PROBE tiles out along the seaward normal."""
    from scipy.ndimage import distance_transform_edt as edt, label, map_coordinates
    B = _b4()
    hg = B.heights(G)
    dry = hg > 0
    sd = (edt(dry)-edt(~dry))*.5                                     # height map: 2 samples per tile
    lab, _ = label(~dry)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sea = np.isin(lab, edge[edge > 0]).astype(np.float32)
    gz, gx = np.gradient(sd)

    def smp(f, x, z, order=1):
        return map_coordinates(f, [np.asarray(z, float)*2, np.asarray(x, float)*2], order=order, mode='nearest')
    rows = []
    for oid, guid, P, _ in B.curve_objects(G, (COAST, START_COAST)):
        x, z = P[:, 0], P[:, 2]
        s = smp(sd, x, z)
        nx, nz = -smp(gx, x, z), -smp(gz, x, z)                     # seaward = down the signed distance
        nn = np.hypot(nx, nz)+1e-9
        ahead = smp(sea, x+SEA_PROBE*nx/nn, z+SEA_PROBE*nz/nn, 0) > .5
        r = dict(id=hex(oid), guid=guid, start=guid == START_COAST, points=len(P),
                 sd_med=round(float(np.median(s)), 2), sd_p10=round(float(np.percentile(s, 10)), 2),
                 sea_share=round(float(ahead.mean()), 2))
        r['kontor_site_ok'] = bool(SD_MIN <= r['sd_med'] <= SD_MAX and r['sd_p10'] >= SD_P10_MIN
                                   and r['sea_share'] >= SEA_SHARE_MIN)
        rows.append(r)
    return rows


def island_check(src):
    """Start-coast verdict of one island: src = .a7m path, bytes of an .a7m, or 'og:<name>' (work/og-decoded).
    ok = at least one Coastline_StartCoast that is a usable Kontor site."""
    key = src if isinstance(src, str) else None
    if isinstance(src, Path):
        st = src.stat()
        key = (str(src), st.st_size, st.st_mtime_ns)
    if key is not None and key in _CACHE:
        return _CACHE[key]
    from native_io import db
    if isinstance(src, str) and src.startswith('og:'):
        import ogdata
        G = db.parse((ogdata.DECODED/src[3:]/'gamedata.data').read_bytes())
    else:
        import rda_writer
        raw = src if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
        G = db.parse(rda_writer.read_rda(bytes(raw))['gamedata.data'])
    rows = coast_rows(G)
    start = [r for r in rows if r['start']]
    res = dict(start_coasts=len(start), start_coasts_ok=sum(r['kontor_site_ok'] for r in start),
               coast_lines=len(rows)-len(start), rows=rows)
    res['ok'] = res['start_coasts_ok'] > 0
    res['why'] = ('' if res['ok'] else 'no Coastline_StartCoast (GUID 32617) in the island file' if not start else
                  'Coastline_StartCoast is no usable Kontor site ' + ', '.join(
                      f"(sd_med {r['sd_med']}, sd_p10 {r['sd_p10']}, sea {r['sea_share']})" for r in start))
    if key is not None:
        _CACHE[key] = res
    return res


# ============================================================================================ packages
class Package:
    """A map package as the game sees it: zip (Modpaket) or folder with '[Map] ...' and '[Island] ...' mods, or a
    single map mod folder; extra island sources (zip / folder / mods folder) resolve MapFilePaths of fixed islands."""

    def __init__(self, path, islands=()):
        self.path = Path(path)
        self.sources = [self.path] + [Path(p) for p in islands]
        self._zips = {}

    def _zip(self, p):
        if p not in self._zips:
            self._zips[p] = zipfile.ZipFile(p)
        return self._zips[p]

    def close(self):
        for z in self._zips.values():
            z.close()

    def map_mod_files(self):
        """{relative path inside the map mod: bytes} of the a7tinfo/assets/modinfo files + the map mod folder name."""
        out, name = {}, None
        if self.path.is_file():
            z = self._zip(self.path)
            for n in z.namelist():
                top = n.split('/')[0]
                if top.startswith('[Map]') and not n.endswith('/'):
                    name = top
                    out[n[len(top)+1:]] = z.read(n)
        else:
            root = self.path if (self.path/'modinfo.json').is_file() and any(self.path.rglob('*.a7tinfo')) else None
            if root is None:
                maps = sorted(p for p in self.path.iterdir() if p.is_dir() and p.name.startswith('[Map]'))
                assert len(maps) == 1, f'{self.path}: expected exactly one [Map] mod folder, found {len(maps)}'
                root = maps[0]
            name = root.name
            for p in root.rglob('*'):
                if p.is_file():
                    out[p.relative_to(root).as_posix()] = p.read_bytes()
        assert name, f'{self.path}: no [Map] mod'
        return name, out

    def a7m(self, data_path):
        """bytes or Path of the island file behind a template MapFilePath (None = not in any source)."""
        for src in self.sources:
            if src.is_file() and src.suffix.lower() == '.zip':
                z = self._zip(src)
                hit = [n for n in z.namelist() if n.endswith('/'+data_path) and n.count('/') >= data_path.count('/')+1]
                if hit:
                    return z.read(hit[0])
            elif src.is_dir():
                for cand in [src/data_path] + sorted(src.glob('*/'+data_path)):
                    if cand.is_file():
                        return cand
        return None


def decode_templates(files, tmp):
    """{stem: (TAMPER MapTemplate, xml text)} of every Latium .a7tinfo in map-mod files (FileDBReader via TAMPER)."""
    import tamper_bridge as TB
    out = {}
    tmp = Path(tmp)
    with TB._Tamper() as T:
        for rel, data in sorted(files.items()):
            if not rel.endswith('.a7tinfo') or '_latium_' not in rel:
                continue
            stem = Path(rel).stem
            (tmp/(stem+'.a7tinfo')).write_bytes(data)
            xml = tmp/(stem+'.xml')
            T.fdb.decompress(str(tmp/(stem+'.a7tinfo')), output_path=str(xml))
            out[stem] = (T.xml_io.load_xml(str(xml), region='Latium'), xml.read_text(encoding='utf-8'), rel)
    return out


def og_starter_pool(size):
    """OG Roman pool islands that the game may put on a random Starter place of this size (assets.xml RandomIsland
    IslandType contains Starter), as 'og:<name>' (work/og-decoded)."""
    import ogdata
    word = {'ExtraLarge': 'extralarge', 'Large': 'large'}[size]
    txt = (GAME_EXPORT/'assets.xml').read_text(encoding='utf-8')
    out = []
    for m in re.finditer(r'<Template>RandomIsland</Template>(.*?)</Asset>', txt, re.S):
        b = m.group(1)
        fp, it = re.search(r'<FilePath>([^<]*)', b), re.search(r'<IslandType>([^<]*)', b)
        if not (fp and it and 'Starter' in it.group(1)):
            continue
        stem = fp.group(1).split('/')[-1].rsplit('.', 1)[0]
        if re.fullmatch(rf'roman_island_{word}_\d+', stem) and stem in ogdata.NAMES:
            out.append('og:'+stem)
    return sorted(set(out))


def game_rules():
    """The game's own start-Kontor rules (read-only copies under work/gen1/game): every DifficultySetup preset
    SetupStartWithKontor = Standard, Session default SpawnStartShipAndKontor = 1, Latium session not overridden."""
    a = (GAME_EXPORT/'assets.xml').read_text(encoding='utf-8')
    p = (GAME_EXPORT/'properties.xml').read_text(encoding='utf-8')
    presets = re.findall(r'<SetupStartWithKontor>([^<]*)</SetupStartWithKontor>', a)
    default = re.findall(r'<Session>\s*<SpawnStartShipAndKontor>(\d)</SpawnStartShipAndKontor>', p)
    m = re.search(rf'<GUID>{LATIUM_SESSION}</GUID>(.*?)</Asset>', a, re.S)
    session = re.findall(r'<SpawnStartShipAndKontor>(\d)', m.group(1)) if m else None
    r = dict(difficulty_presets=presets, session_default=default, latium_session_override=session)
    r['ok'] = bool(presets and all(v == 'Standard' for v in presets) and default == ['1'] and session is not None
                   and '0' not in session)
    return r


def mod_rules(files):
    """The map mod must not switch the start Kontor / start ship off (no ModOp on those properties or the session)."""
    hits = []
    for rel, data in files.items():
        if rel.endswith('.xml'):
            t = data.decode('utf-8', 'ignore')
            for k in ('SpawnStartShipAndKontor', 'SetupStartWithKontor', 'StartWithKontor', 'SetupStartShips'):
                if k in t:
                    hits.append(f'{rel}: {k}')
            if re.search(rf'GUID="{LATIUM_SESSION}"|<GUID>{LATIUM_SESSION}</GUID>', t):
                hits.append(f'{rel}: touches session {LATIUM_SESSION}')
    return dict(overrides=hits, ok=not hits)


def starter_rows(tm, resolve):
    """One row per Starter element: fixed -> the island's own start coast; random -> the OG Starter pool of the size."""
    rows = []
    for e in tm.islands:
        if e.island_type != 'Starter':
            continue
        r = dict(pos=list(e.position), size=e.size, fixed=bool(e.is_fixed), island=None)
        if e.is_fixed:
            r['island'] = (e.map_file_path or '').split('/')[-1]
            src = resolve(e.map_file_path) if e.map_file_path else None
            if src is None:
                r.update(ok=False, why=f'island file {e.map_file_path} not found in the package')
            else:
                c = island_check(src)
                r.update(start_coasts=c['start_coasts'], start_coasts_ok=c['start_coasts_ok'], ok=c['ok'], why=c['why'],
                         sites=[{k: v for k, v in x.items() if k != 'guid'} for x in c['rows'] if x['start']])
            if e.size not in STARTER_SIZES:
                r.update(ok=False, why=(r.get('why') or '')+f' size {e.size} is no Starter size')
        else:
            pool = og_starter_pool(e.size) if e.size in STARTER_SIZES else []
            good = [p[3:] for p in pool if island_check(p)['ok']]
            r.update(pool=[p[3:] for p in pool], pool_with_start_coast=good, ok=bool(good),
                     why='' if good else f'no {e.size} Starter pool island with a start coast')
        rows.append(r)
    return rows


def check_templates(templates, resolve):
    """{stem: verdict} for TAMPER Latium templates: >= 1 Starter, every Starter start-Kontor capable."""
    out = {}
    for stem, tm in templates.items():
        rows = starter_rows(tm, resolve)
        out[stem] = dict(starters=len(rows), ship_spawns=len(tm.ship_spawns), rows=rows,
                         ok=bool(rows) and all(r['ok'] for r in rows))
    return out


def check_package(path, islands=(), vanilla=None):
    """Offline start-Kontor check of a finished map package (or the OG template with vanilla='chain' ...)."""
    rep = dict(version=VERSION, source=str(path) if path else f'vanilla {vanilla}', game_rules=game_rules())
    if vanilla:
        import tamper_bridge as TB
        stem = f'roman_province_{vanilla}_01_medium'
        files = {'base': BASE/'work/r7/vanilla'/(stem+'.xml'), 'dlc': BASE/'work/r4a/tplxml'/(stem+'_dlc01expanded.xml')}
        with TB._Tamper() as T:
            tpls = {k: T.xml_io.load_xml(str(v), region='Latium') for k, v in files.items() if v.is_file()}
        rep['mod_rules'] = dict(overrides=[], ok=True, note='OG template, no map mod')
        rep['templates'] = check_templates(tpls, lambda p: None)
    else:
        pkg = Package(path, islands)
        try:
            name, files = pkg.map_mod_files()
            rep['map_mod'] = name
            rep['mod_id'] = json.loads(files['modinfo.json'].decode('utf-8-sig')).get('ModID')
            rep['mod_rules'] = mod_rules(files)
            with TemporaryDirectory(prefix='sk-check-') as tmp:
                dec = decode_templates(files, tmp)
            rep['templates'] = check_templates({k: v[0] for k, v in dec.items()}, pkg.a7m)
        finally:
            pkg.close()
    rep['latium_templates'] = len(rep['templates'])
    rep['ok'] = bool(rep['templates'] and rep['game_rules']['ok'] and rep['mod_rules']['ok']
                     and all(v['ok'] for v in rep['templates'].values()))
    rep['causes'] = sorted({f"{r['island'] or 'random ' + r['size']}: {r['why']}" for v in rep['templates'].values()
                            for r in v['rows'] if not r['ok']} |
                           ({'no Starter element'} if any(not v['rows'] for v in rep['templates'].values()) else set()) |
                           set(rep['mod_rules']['overrides']) | (set() if rep['game_rules']['ok'] else {'game rules'}))
    return rep


# ============================================================================================ Starter roles
def plan_starters(templates, resolve, want=None, log=print):
    """Starter positions for a set of templates of ONE map (base, enlarged ...): fixed Starters keep the role when their
    island has a start coast; free roles go to fixed L/XL islands with one (present in EVERY template, so the map without
    the DLC has the same Starters), XL before L, then nearest to the original Starters (the OG layout's start area).
    Returns (keep/new Starter positions, Starter positions to drop, report)."""
    first = templates[0]
    common = None
    for tm in templates:
        here = {(tuple(e.position), e.map_file_path) for e in tm.islands if e.is_fixed}
        common = here if common is None else common & here
    old = [e for e in first.islands if e.island_type == 'Starter']
    want = len(old) if want is None else want
    keep, drop = [], []
    for e in old:
        if not e.is_fixed:
            keep.append(tuple(e.position))           # random Starter: the game fills it from the Starter pool
            continue
        src = resolve(e.map_file_path)
        (keep if src is not None and island_check(src)['ok'] and e.size in STARTER_SIZES else drop).append(
            tuple(e.position))
    cx = np.mean([e.position[0] for e in old]) if old else 0.
    cz = np.mean([e.position[1] for e in old]) if old else 0.
    cand = []
    for e in first.islands:
        pos = tuple(e.position)
        if (not e.is_fixed or e.island_type not in ('Normal', 'Starter') or pos in keep or e.size not in STARTER_SIZES
                or (pos, e.map_file_path) not in common or e.island_label
                or (getattr(first, 'is_enlarged', False) and not e.locked)):    # enlarged only: base places
            continue
        src = resolve(e.map_file_path)
        if src is not None and island_check(src)['ok']:
            cand.append((STARTER_SIZES.index(e.size), float(np.hypot(pos[0]-cx, pos[1]-cz)), pos))
    new = [c[2] for c in sorted(cand)][:max(0, want-len(keep))]
    if not keep and not new:                         # never leave a map without any Starter: keep the old roles
        keep, drop = drop, []
        hopeless = True
    else:
        hopeless = False
    rep = dict(version=VERSION, starters_before=len(old), kept=[list(p) for p in keep], dropped=[list(p) for p in drop],
               added=[list(p) for p in new], starters_after=len(keep)+len(new), wanted=want,
               ok=not hopeless and len(keep)+len(new) > 0)
    if drop or new:
        log(f'SK start Kontor: Starter role moved to islands with a start coast: dropped {len(drop)} (no '
            f'Coastline_StartCoast), added {len(new)}, Starters {len(old)} -> {len(keep)+len(new)}')
    if not rep['ok']:
        log('SK start Kontor: WARNING no fixed L/XL island of this map has a usable start coast - the map would start '
            'without the start Kontor')
    return keep+new, drop, rep


def apply_starters(templates, starters, drop):
    """Set the planned roles on TAMPER templates (elements matched by position; fixed islands only)."""
    starters, drop = set(map(tuple, starters)), set(map(tuple, drop))
    n = 0
    for tm in templates:
        for e in tm.islands:
            pos = tuple(e.position)
            if not e.is_fixed:
                continue
            if pos in starters and e.island_type != 'Starter':
                e.island_type = 'Starter'
                n += 1
            elif pos in drop and e.island_type == 'Starter':
                e.island_type = 'Normal'
                n += 1
        tm.modified = True
    return n


def fix_templates(templates, resolve, log=print):
    """karte_r5 / debug hook: plan + apply on the templates of one map (SK_OFF=1: report only)."""
    keep, drop, rep = plan_starters(templates, resolve, log=log)
    rep['changed_elements'] = apply_starters(templates, keep, drop) if ON else 0
    rep['active'] = ON
    return rep


_STARTER_XML = re.compile(r'(\n[ \t]*)<Type>\s*<id>Starter</id>\s*</Type>')
_NORMAL_XML = re.compile(r'(\n[ \t]*)<Type />')


def retype_xml(text, starters, drop):
    """Change the RandomIslandConfig Type of fixed elements in a decoded .a7tinfo XML (Starter <-> Normal = <Type />,
    exactly as TAMPER xml_io writes them).  Positions as 'x z'.  Returns (text, changes)."""
    starters = {f'{p[0]} {p[1]}' for p in starters}
    drop = {f'{p[0]} {p[1]}' for p in drop}
    parts = re.split(r'(<TemplateElement>.*?</TemplateElement>)', text, flags=re.S)
    n = 0
    for i, part in enumerate(parts):
        if not part.startswith('<TemplateElement>') or '<MapFilePath>' not in part:
            continue
        pos = re.search(r'<Position>([^<]*)</Position>', part).group(1).strip()
        if pos in starters and not _STARTER_XML.search(part):
            new, k = _NORMAL_XML.subn(lambda m: f'{m.group(1)}<Type>{m.group(1)}  <id>Starter</id>{m.group(1)}</Type>',
                                      part, count=1)
        elif pos in drop and _STARTER_XML.search(part):
            new, k = _STARTER_XML.subn(lambda m: f'{m.group(1)}<Type />', part, count=1)
        else:
            continue
        assert k == 1, (pos, part[:200])
        parts[i], n = new, n+k
    return ''.join(parts), n


def element_diff(stem, old, new):
    """Unified diff of the changed <TemplateElement> blocks only (blocks pair 1:1, only the Type lines change)."""
    import difflib
    split = lambda t: re.findall(r'[ \t]*<TemplateElement>.*?</TemplateElement>\n?', t, flags=re.S)
    a, b = split(old), split(new)
    assert len(a) == len(b), stem
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            pos = re.search(r'<Position>([^<]*)</Position>', x).group(1)
            out.append(''.join(difflib.unified_diff(x.splitlines(True), y.splitlines(True),
                                                    f'vorher/{stem}.xml TemplateElement {i} @{pos}',
                                                    f'nachher/{stem}.xml TemplateElement {i} @{pos}', n=20)))
    return ''.join(out)


def fix_package(path, out, islands=(), log=print):
    """Retrofit an existing map package: the map mod again, only the Latium .a7tinfo Starter roles changed (decode ->
    retype -> FileDBReader compress); the island mods are not touched (and not copied).  Writes <out>/<map mod folder>,
    <out>/<zip of the map mod>, <out>/startkontor-fix.json with the XML diff."""
    import tamper_bridge as TB
    out = Path(out)
    pkg = Package(path, islands)
    try:
        name, files = pkg.map_mod_files()
        with TemporaryDirectory(prefix='sk-fix-') as tmp:
            tmp = Path(tmp)
            dec = decode_templates(files, tmp)
            plan_on = [dec[k][0] for k in sorted(dec)]
            keep, drop, rep = plan_starters(plan_on, pkg.a7m, log=log)
            assert rep['ok'], 'no fixed L/XL island with a usable start coast in this map - nothing to give the start to'
            diffs, new_files = [], dict(files)
            with TB._Tamper() as T:
                for stem, (tm, text, rel) in sorted(dec.items()):
                    new_text, n = retype_xml(text, keep, drop)
                    x = tmp/(stem+'.fixed.xml')
                    x.write_text(new_text, encoding='utf-8')
                    b = tmp/(stem+'.fixed.a7tinfo')
                    T.fdb.compress(str(x), str(b))
                    check = tmp/(stem+'.check.xml')
                    T.fdb.decompress(str(b), output_path=str(check))
                    assert check.read_text(encoding='utf-8') == new_text, f'{stem}: FileDB roundtrip differs'
                    new_files[rel] = b.read_bytes()
                    diffs.append(element_diff(stem, text, new_text))
                    rep.setdefault('changed', {})[stem] = n
        info = json.loads(new_files['modinfo.json'].decode('utf-8-sig'))
        v = [int(x) for x in str(info.get('Version', '1.0.0')).split('.')[:3]] + [0, 0, 0]
        info['Version'] = f'{v[0]}.{v[1]}.{v[2]+1}'
        note_en = (' Start Kontor fix (sk.1): the Starter places are the islands with a start coast '
                   '(Coastline_StartCoast); islands unchanged.')
        note_de = ' Startkontor-Fix (sk.1): Startplaetze = Inseln mit Startkueste (Coastline_StartCoast); Inseln unveraendert.'
        desc = info.setdefault('Description', {})
        desc['English'] = (desc.get('English') or '') + note_en
        desc['German'] = (desc.get('German') or '') + note_de
        new_files['modinfo.json'] = (json.dumps(info, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
        if out.exists():
            raise FileExistsError(f'{out} exists - move it aside first (nothing is deleted)')
        mod = out/name
        for rel, data in new_files.items():
            (mod/rel).parent.mkdir(parents=True, exist_ok=True)
            (mod/rel).write_bytes(data)
        zname = out/(re.sub(r'[^A-Za-z0-9.-]+', '-', name.replace('[Map]', '').replace('(TAMPER)', '')).strip('-')
                     + '-fix-startkontor.zip')
        with zipfile.ZipFile(zname, 'w', zipfile.ZIP_DEFLATED) as z:      # fixed dates: byte-identical re-runs
            for rel in sorted(new_files):
                zi = zipfile.ZipInfo(f'{name}/{rel}', date_time=(2026, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, new_files[rel])
        rep.update(map_mod=name, zip=zname.name, version=info['Version'], unchanged_files=sorted(
            r for r in files if files[r] == new_files[r]), changed_files=sorted(r for r in files if files[r] != new_files[r]))
        (out/'xml-vorher-nachher.diff').write_text(''.join(diffs), encoding='utf-8', newline='\n')
        (out/'startkontor-fix.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
        return rep
    finally:
        pkg.close()


# ============================================================================================ CLI
def _islands_opt(argv):
    out = []
    while '--islands' in argv:
        i = argv.index('--islands')
        out.append(argv[i+1])
        del argv[i:i+2]
    return out


def summary(rep):
    lines = [f"start Kontor check {rep['version']}: {rep['source']}",
             f"  game rules: {'PASS' if rep['game_rules']['ok'] else 'FAIL'} (presets {rep['game_rules']['difficulty_presets']},"
             f" session default {rep['game_rules']['session_default']}, Latium override {rep['game_rules']['latium_session_override']})",
             f"  map mod rules: {'PASS' if rep['mod_rules']['ok'] else 'FAIL'} {rep['mod_rules']['overrides'] or ''}"]
    for stem, v in sorted(rep['templates'].items()):
        lines.append(f"  {stem}: {'PASS' if v['ok'] else 'FAIL'} - {v['starters']} Starter, {v['ship_spawns']} ship spawn")
        for r in v['rows']:
            what = (f"{r['island']} start coasts {r.get('start_coasts')} usable {r.get('start_coasts_ok')}" if r['fixed']
                    else f"random {r['size']}: pool {len(r['pool'])}, with start coast {r['pool_with_start_coast']}")
            lines.append(f"    {'ok ' if r['ok'] else 'RED'} Starter {r['size']} @{r['pos'][0]},{r['pos'][1]}: {what}"
                         + (f" -> {r['why']}" if not r['ok'] else ''))
    lines.append(f"RESULT {'PASS' if rep['ok'] else 'FAIL'}" + ('' if rep['ok'] else ' - cause: ' + '; '.join(rep['causes'])))
    return '\n'.join(lines)


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd, argv = argv[0], list(argv[1:])
    isl = _islands_opt(argv)
    jout = None
    if '--json' in argv:
        i = argv.index('--json')
        jout = argv[i+1]
        del argv[i:i+2]
    if cmd == 'check':
        if argv and argv[0] == '--vanilla':
            rep = check_package(None, vanilla=(argv[1] if len(argv) > 1 else 'chain'))
        else:
            rep = check_package(argv[0], isl)
        print(summary(rep))
        if jout:
            Path(jout).write_text(json.dumps(rep, indent=1), encoding='utf-8')
        return 0 if rep['ok'] else 1
    if cmd == 'fix':
        rep = fix_package(argv[0], argv[1], isl)
        print(json.dumps({k: rep[k] for k in ('starters_before', 'kept', 'dropped', 'added', 'starters_after', 'changed',
                                              'map_mod', 'zip', 'version', 'changed_files')}, indent=1))
        return 0
    if cmd == 'island':
        for p in argv:
            print(p, json.dumps(island_check(Path(p))))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.path.insert(0, str(BASE))
    import ogdata  # noqa: F401  path setup (python-packages, native_io, TAMPER)
    sys.exit(main(sys.argv[1:]))
