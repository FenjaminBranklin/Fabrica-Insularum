"""N1: Vulkan-DLC compatibility of the generator map exports (cause, export guard, test packages, offline matrix).

From <WS>:

    python dlc_n1.py ursache                 game logs + OG/TAMPER asset evidence      -> work/n1/ursache.json
    python dlc_n1.py selftest                guard on TAMPER's export templates + OG assets -> work/n1/selftest.json
    python dlc_n1.py pakete [a,b,c,d,x]      test packages (NOT installed)              -> work/n1/pakete/
    python dlc_n1.py matrix [a,b,c,d,x]      offline structure/reference matrix         -> work/n1/matrix.json
    python dlc_n1.py repair <map mod> <dest> guarded copy of an existing non-enlarged TAMPER map mod

Cause (17.11. 22:56 and every other DLC hang in the logs): TAMPER's NON-enlarged export template
('[Map] $ModName (TAMPER)/data/base/config/export/assets.xml') declares every Latium MapTemplate as DLC-enlargeable
(<EnlargeDLC>67902</EnlargeDLC>) but points <EnlargedTemplateFilename> back at the base 2304/2048 template itself,
with no Caecilia (145051) in <EnlargedAdditionalPreplacedParticipants> and 4 <EnlargedAdditionalDecoIslands>.
All 16 OG Roman MapTemplates with EnlargeDLC point at a separate *_dlc01expanded template that holds the DLC
continent and carry Caecilia; OG templates without a DLC variant (Celtic, Egyptian, Roman benchmark/press) carry no
EnlargeDLC at all.  With the DLC active the game loads the false "enlarged" variant and never reaches the map generator.

Fix (export): install(mod_exporter) wraps TAMPER's mod_exporter._substitute (zusatzinsel._tamper() calls it, so every
WS export - R5 map, R13 debug world, pool test world, seed templates - is covered): a MapTemplate whose EnlargeDLC has
no own enlarged file loses EnlargeDLC and the four Enlarged* companions, i.e. it becomes a template without DLC variant
exactly like the OG non-DLC templates.  Real enlarged exports (karte_r5 --dlc, own *_enlarged file + Caecilia) are
untouched.  DLC maps of the generator are built on an OG dlc01expanded template (karte_r5 --dlc, packages a/c/d).
"""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

WORK = BASE / 'work/n1'
OUT = WORK / 'pakete'
KARTEN = BASE / 'Generator Karten'
SEEDS = BASE / 'Generator Seeds'
R5_DLC = KARTEN / 'Karte-001-DLC'
POOL = KARTEN / 'Pool-001-S2-M2-L2-XL2'
DEBUG_WORLD = SEEDS / 'Debug-Testwelt-xl145-l86-vm587'
OG_ASSETS = BASE / 'work/gen1/game/data/base/config/export/assets.xml'
OG_TPLXML = BASE / 'work/r4a/tplxml'
OG_ISLANDS = [BASE / 'work/r4a/decoded', BASE / 'work/og-decoded']
GAME_LOGS = Path.home() / 'Documents/Anno 117 - Pax Romana/log'
GAME_MODS = Path.home() / 'Documents/Anno 117 - Pax Romana/mods'
TAMPER_TEMPLATES = ('[Map] $ModName (TAMPER)', '[Map] $ModName Enlarged (TAMPER)')

DLC = '67902'
CAECILIA = '145051'
CONT_LABEL = 'roman_dlc01_island_continental_01'
OG_DLC_ASSET = '44421'          # Map Template Roman Default 01 - Medium (OG reference for the MapTemplate field set)
ENL_TAGS = ('EnlargeDLC', 'EnlargedTemplateFilename', 'EnlargedAdditionalDecoIslands', 'EnlargedHorizonIslands',
            'EnlargedAdditionalPreplacedParticipants')
DLC_MANAGERS = ('CameraSequenceManager', 'GameObjectLabelMap', 'SessionParticipantManager', 'VolcanoEruptionManager')
OG_ISLAND_REF = {'VM': 'roman_dlc01_island_medium_01', 'VS': 'roman_dlc_01_island_small_01',
                 'K': 'roman_dlc01_island_continental_01', 'M': 'roman_island_medium_01', 'S': 'roman_island_small_01',
                 'L': 'roman_island_large_01', 'XL': 'roman_island_extralarge_01'}
PACKAGES = {
    'a': ('a-latium-voll-dlc', 'Volle Latium-Karte 001 mit DLC-Option (R5 karte 1 --dlc)'),
    'b': ('b-pool-dlc', 'Pool-Modus mit DLC: Pool 001 (S/M/L/XL) + Vulkan-Pool VM/VS, OG-Karten'),
    'c': ('c-vulkaninseln-vs-vm', 'Vulkaninseln VS/VM fest auf den OG-Vulkanplaetzen, sonst OG-DLC-Karte'),
    'd': ('d-kontinent-k', 'Kontinent K-0066 auf dem OG-Kontinentplatz, sonst OG-DLC-Karte'),
    'x': ('x-kontrolle-debugwelt-vm587', 'Kontrolle: Debug-Testwelt xl145-l86-vm587 (Haenger 17.11.) mit Guard'),
}


# ================================================================== guard (the export fix)
_MT = re.compile(r'<Asset>\s*<Template>MapTemplate</Template>.*?</Asset>', re.S)
_ENL = re.compile(r'[ \t]*<(%s)\s*/>[ \t]*\r?\n?|[ \t]*<(%s)>.*?</\2>[ \t]*\r?\n?' % ('|'.join(ENL_TAGS),
                                                                                    '|'.join(ENL_TAGS)), re.S)


def _field(block, tag):
    m = re.search(r'<%s>([^<]*)</%s>' % (tag, tag), block)
    return m.group(1).strip() if m else None


def false_dlc_variant(block):
    """MapTemplate that claims a DLC variant without having one: EnlargeDLC set, enlarged file missing or = base."""
    return bool(_field(block, 'EnlargeDLC')) and _field(block, 'EnlargedTemplateFilename') in (
        None, '', _field(block, 'TemplateFilename'))


def guard_text(text):
    """Return (text, fixed TemplateFilenames): false DLC variants lose EnlargeDLC and the Enlarged* companions."""
    found = []

    def fix(m):
        block = m.group(0)
        if not false_dlc_variant(block):
            return block
        found.append(_field(block, 'TemplateFilename'))
        return _ENL.sub('', block)
    return _MT.sub(fix, text), found


def install(mod_exporter):
    """Wrap TAMPER's mod_exporter._substitute once (build_mod_zip renders assets.xml/modinfo/texts through it)."""
    if getattr(mod_exporter._substitute, '_n1_guard', False):
        return
    orig = mod_exporter._substitute

    def _substitute(text, *a, **k):
        return guard_text(orig(text, *a, **k))[0]
    _substitute._n1_guard = True
    _substitute._n1_orig = orig
    mod_exporter._substitute = _substitute


def repair(map_mod, dest):
    """Guarded copy of an existing map mod (the original stays untouched)."""
    map_mod, dest = Path(map_mod), Path(dest)
    assert not dest.exists(), f'{dest} exists'
    shutil.copytree(map_mod, dest)
    ax = dest / 'data/base/config/export/assets.xml'
    text, found = guard_text(ax.read_text(encoding='utf-8'))
    ax.write_text(text, encoding='utf-8')
    return found


# ================================================================== OG references
_og_cache = {}


def og_assets_text():
    if 'assets' not in _og_cache:
        _og_cache['assets'] = OG_ASSETS.read_text(encoding='utf-8', errors='replace')
    return _og_cache['assets']


def og_asset_block(guid):
    t = og_assets_text()
    k = t.index(f'<GUID>{guid}</GUID>')
    return t[t.rindex('<Asset>', 0, k):t.index('</Asset>', k) + len('</Asset>')]


def child_tags(block):
    """Direct children of <MapTemplate> in an asset block."""
    import xml.etree.ElementTree as ET
    node = ET.fromstring(block).find('Values/MapTemplate')
    return [c.tag for c in node]


def og_map_templates():
    rows = []
    for b in _MT.findall(og_assets_text()):
        rows.append(dict(guid=_field(b, 'GUID'), name=_field(b, 'Name'), region=_field(b, 'TemplateRegion'),
                         used=_field(b, 'IsUsedByMapGenerator'), file=_field(b, 'TemplateFilename'),
                         enlarge_dlc=_field(b, 'EnlargeDLC'), enlarged=_field(b, 'EnlargedTemplateFilename'),
                         deco=_field(b, 'EnlargedAdditionalDecoIslands'), caecilia=f'<Profile>{CAECILIA}</Profile>' in b,
                         false_variant=false_dlc_variant(b)))
    return rows


def og_random_islands():
    out = set()
    for b in re.findall(r'<Asset>\s*<Template>RandomIsland</Template>.*?</Asset>', og_assets_text(), re.S):
        out.add((_field(b, 'IslandRegion'), _field(b, 'IslandType'), _field(b, 'IslandPlaceholderSize')))
    return out


def game_guids():
    if 'guids' not in _og_cache:
        import tamper_bridge as TB
        _og_cache['guids'] = TB._game_guids() | set(int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', og_assets_text()))
    return _og_cache['guids']


# ================================================================== island session data (a7m -> gamedata.data)
def _np(p):
    return p.replace('\\', '/').lower()


def session_summary(raw):
    """Manager paths (depth 2), object GUIDs, ConfigFilenames and DLC-manager attributes of a gamedata.data FileDB."""
    import generate_sinus_viridis  # noqa: F401  (sets sys.path for native_io)
    from native_io import db, attributes
    doc = db.parse(raw)
    paths, guids, files, dlc = set(), set(), set(), {}
    for i, name, payload, stack in attributes(doc):
        paths.add('/'.join(stack[:2]))
        if len(stack) > 1 and stack[1] in DLC_MANAGERS:
            dlc.setdefault(stack[1], []).append((name, bytes(payload), stack))
        if name == 'Data' and 'AreaManagerData' in stack:
            try:
                sub = db.parse(payload)
            except Exception:
                continue
            for j, n2, p2, st2 in attributes(sub):
                if n2 in ('guid', 'SkinGuid') and len(p2) == 4:
                    g = struct.unpack('<i', p2)[0]
                    if g:
                        guids.add(g)
                elif n2 == 'ConfigFilename' and p2:
                    files.add(_np(bytes(p2).decode('utf-16-le', 'replace').rstrip('\x00')))
    return dict(paths=paths, guids=guids, files=files, dlc=dlc)


def og_island(name):
    key = 'isl:' + name
    if key not in _og_cache:
        for root in OG_ISLANDS:
            p = root / name / 'gamedata.data'
            if p.is_file():
                _og_cache[key] = session_summary(p.read_bytes())
                break
        else:
            raise AssertionError(f'OG island {name} not decoded')
    return _og_cache[key]


def og_config_files():
    if 'files' not in _og_cache:
        files = set()
        for root in OG_ISLANDS:
            for d in sorted(root.iterdir()):
                if (d / 'gamedata.data').is_file():
                    files |= og_island(d.name)['files']
        _og_cache['files'] = files
    return _og_cache['files']


CORE_MANAGERS = {'', 'GameSessionManager/AreaIDs', 'GameSessionManager/AreaManagerData', 'GameSessionManager/SessionSettings',
                 'GameSessionManager/TerrainManager', 'GameSessionManager/WorldManager'}


def og_manager_union():
    if 'union' not in _og_cache:
        u = set()
        for root in OG_ISLANDS:
            for d in sorted(root.iterdir()):
                if (d / 'gamedata.data').is_file():
                    u |= og_island(d.name)['paths']
        _og_cache['union'] = u
    return _og_cache['union']


def island_class(stem):
    if '_continental_' in stem:
        return 'K'
    m = re.search(r'_r5(vm|vs|xl|l|m|s)\d{4}', stem)
    if m:
        return m.group(1).upper()
    for word, cls in (('extralarge', 'XL'), ('large', 'L'), ('medium', 'M'), ('small', 'S')):
        if f'_{word}_' in stem:
            return cls
    return None


def check_island_file(a7m, pkg_files):
    import rda_writer
    raw = rda_writer.read_rda(Path(a7m).read_bytes())['gamedata.data']
    s = session_summary(raw)
    cls = island_class(Path(a7m).stem)
    og = og_island(OG_ISLAND_REF[cls])
    ref_files = og_config_files()
    missing_guids = sorted(s['guids'] - game_guids())
    missing_files = sorted(f for f in s['files'] if f not in ref_files and f not in pkg_files)
    r = dict(cls=cls, og_reference=OG_ISLAND_REF[cls], object_guids=len(s['guids']), guids_missing_in_game=missing_guids,
             config_files=len(s['files']), config_files_not_in_og_sessions=missing_files[:20],
             config_files_not_in_og_sessions_n=len(missing_files),
             og_manager_paths_missing=sorted(og['paths'] - s['paths']), extra_manager_paths=sorted(s['paths'] - og['paths']),
             a7minfo=Path(a7m).with_suffix('.a7minfo').is_file(), a7me=Path(a7m).with_suffix('.a7me').is_file())
    r['dlc_managers'] = {}
    for m in DLC_MANAGERS:
        if m not in og['dlc'] and m not in s['dlc']:
            continue
        # a DLC manager the same-class OG island lacks is compared with the OG volcanic island (OG DLC session)
        ref = og if m in og['dlc'] else og_island(OG_ISLAND_REF['VM'])
        r['dlc_managers'][m] = dict(og=len(ref['dlc'].get(m, [])), gen=len(s['dlc'].get(m, [])),
                                    reference=OG_ISLAND_REF[cls] if ref is og else OG_ISLAND_REF['VM'],
                                    names_equal=sorted(x[0] for x in ref['dlc'].get(m, [])) == sorted(x[0] for x in s['dlc'].get(m, [])),
                                    identical=ref['dlc'].get(m, []) == s['dlc'].get(m, []))
    dlc_ok = all(v['names_equal'] for v in r['dlc_managers'].values())
    if cls in ('VM', 'VS', 'K'):
        # DLC classes: manager tree exactly the OG DLC island's; K keeps volcano area, cameras and labels original
        managers_ok = not r['og_manager_paths_missing'] and not r['extra_manager_paths']
        if cls == 'K':
            dlc_ok = dlc_ok and all(v['identical'] for v in r['dlc_managers'].values())
    else:
        # normal classes: core managers present, no manager unknown to the OG sessions (deviations are reported)
        r['unknown_managers'] = sorted(s['paths'] - og_manager_union())
        r['core_missing'] = sorted(CORE_MANAGERS - s['paths'])
        managers_ok = not r['unknown_managers'] and not r['core_missing']
    r['managers_ok'] = managers_ok
    r['ok'] = bool(not missing_guids and not missing_files and managers_ok and dlc_ok and r['a7minfo'] and r['a7me'])
    return r


# ================================================================== map mod checks
def _empty(block, tag):
    """Extra field TAMPER writes beyond the OG asset is only accepted when empty (e.g. <FixedPreplacedParticipants />)."""
    return bool(re.search(r'<%s\s*/>' % tag, block)) or bool(re.search(r'<%s>\s*</%s>' % (tag, tag), block))


def audit_assets(text, mod_dir):
    """Every MapTemplate against the OG rules (field set of OG 44421; DLC variant = own file + Caecilia)."""
    og_tags = child_tags(og_asset_block(OG_DLC_ASSET))
    og_deco = _field(og_asset_block(OG_DLC_ASSET), 'EnlargedAdditionalDecoIslands')
    out = []
    for b in _MT.findall(text):
        tf, ef = _field(b, 'TemplateFilename'), _field(b, 'EnlargedTemplateFilename')
        tags = child_tags(b)
        r = dict(guid=_field(b, 'GUID'), name=_field(b, 'Name'), region=_field(b, 'TemplateRegion'),
                 enlarge_dlc=_field(b, 'EnlargeDLC'), template=tf, enlarged=ef, false_variant=false_dlc_variant(b))
        files = [tf] + ([ef] if ef and ef != tf else [])
        r['files_present'] = all((Path(mod_dir) / f).is_file() and (Path(mod_dir) / f).with_suffix('.a7te').is_file()
                                 and (Path(mod_dir) / f).with_suffix('.a7tinfo').is_file() for f in files)
        if r['region'] == 'Roman' and r['enlarge_dlc']:
            r['kind'] = 'DLC variant'
            r['caecilia'] = f'<Profile>{CAECILIA}</Profile>' in b
            r['deco_equals_og'] = _field(b, 'EnlargedAdditionalDecoIslands') == og_deco
            r['og_fields_missing'] = sorted(set(og_tags) - set(tags))
            r['extra_fields'] = sorted(set(tags) - set(og_tags))
            r['field_set_equals_og'] = not r['og_fields_missing'] and all(_empty(b, x) for x in r['extra_fields'])
            r['ok'] = (not r['false_variant'] and r['enlarge_dlc'] == DLC and r['caecilia'] and r['deco_equals_og']
                       and r['field_set_equals_og'] and r['files_present'])
        else:
            r['kind'] = 'no DLC variant'
            r['enlarged_tags'] = [t for t in tags if t in ENL_TAGS]
            want = set(og_tags) - set(ENL_TAGS)
            r['og_fields_missing'] = sorted(want - set(tags)) if r['region'] == 'Roman' else []
            r['extra_fields'] = sorted(set(tags) - want) if r['region'] == 'Roman' else []
            r['field_set_equals_og_without_dlc'] = not r['og_fields_missing'] and all(_empty(b, x) for x in r['extra_fields'])
            r['ok'] = not r['false_variant'] and not r['enlarged_tags'] and r['files_present'] and \
                r['field_set_equals_og_without_dlc']
        out.append(r)
    return out


def og_template_refs(T):
    """MapFilePaths of the OG DLC templates (16 decoded dlc01expanded) + OG base templates of the five layouts."""
    if 'tplrefs' in _og_cache:
        return _og_cache['tplrefs']
    import tamper_bridge as TB
    refs = set()
    for x in sorted(OG_TPLXML.glob('*.xml')):
        t = T.xml_io.load_xml(str(x), region='Latium')
        refs |= {_np(e.map_file_path) for e in t.islands if e.map_file_path}
    for region in ('Latium', 'Albion'):
        for base in ('corners_01', 'default_01', 'chain_01', 'donut_01', 'rift_01'):
            try:
                t, _ = TB.load_vanilla(T, region, base)
            except Exception:
                continue
            refs |= {_np(e.map_file_path) for e in t.islands if e.map_file_path}
    _og_cache['tplrefs'] = refs
    return refs


def check_map_mod(T, map_mod, pkg_files, ref_enl=None):
    import karte_r5 as KR
    from tempfile import TemporaryDirectory
    map_mod = Path(map_mod)
    text = (map_mod / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
    rep = dict(map_mod=map_mod.name, templates=audit_assets(text, map_mod), a7tinfo={})
    refs = og_template_refs(T)
    has_variant = any(t['kind'] == 'DLC variant' for t in rep['templates'])
    with TemporaryDirectory(prefix='n1-check-') as tmp:
        for stem, (tm, txt, binary) in KR._decode_all(T, map_mod, tmp).items():
            paths = sorted({e.map_file_path for e in tm.islands if e.map_file_path})
            unresolved = [p for p in paths if _np(p) not in pkg_files and _np(p) not in refs]
            r = dict(elements=len(tm.elements), size=list(tm.size), fixed_paths=len(paths), unresolved=unresolved,
                     a7t=binary.with_suffix('.a7t').is_file(), a7te=binary.with_suffix('.a7te').is_file())
            if stem.endswith('_enlarged'):
                r['continent_label'] = any(e.island_label == CONT_LABEL and e.is_fixed for e in tm.islands)
                r['vulcan_places'] = sum(1 for e in tm.islands if KR._vulcan(e))
                if ref_enl is not None:
                    r['og_vulcan_places'] = sum(1 for e in ref_enl.islands if KR._vulcan(e))
                    r['geometry_equals_og_dlc_template'] = KR._geometry(tm) == KR._geometry(ref_enl)
                    r['size_equals_og'] = tuple(tm.size) == tuple(ref_enl.size)
                r['ok'] = bool(not unresolved and r['a7t'] and r['a7te'] and r['continent_label']
                               and r.get('geometry_equals_og_dlc_template', True) and r.get('size_equals_og', True)
                               and r['vulcan_places'] == r.get('og_vulcan_places', r['vulcan_places']))
            else:
                r['dlc_paths'] = len(re.findall(r'data/dlc01|_continental_|r5vm|r5vs', txt)) if '_latium_' in stem else None
                # the base part of a DLC map must load without the DLC: no DLC island in it (maps without a DLC
                # variant, e.g. debug worlds, may hold VS/VM on purpose - reported only)
                r['ok'] = bool(not unresolved and r['a7t'] and r['a7te'] and not (has_variant and r['dlc_paths']))
            rep['a7tinfo'][stem] = r
    enl = [t for t in rep['templates'] if t['kind'] == 'DLC variant']
    rep['latium_dlc_variants'] = len(enl)
    rep['ok'] = all(t['ok'] for t in rep['templates']) and all(r['ok'] for r in rep['a7tinfo'].values()) \
        and bool(rep['a7tinfo'])
    return rep


def _mods(pkg):
    return sorted(p for p in Path(pkg).iterdir() if p.is_dir() and (p / 'modinfo.json').is_file())


def check_package(T, pkg, ref_enl=None):
    """Structure/reference check of one package against the OG DLC session data."""
    pkg = Path(pkg)
    mods = _mods(pkg)
    infos = {m.name: json.loads((m / 'modinfo.json').read_text(encoding='utf-8')) for m in mods}
    ids = [i['ModID'] for i in infos.values()]
    pkg_files = set()
    for m in mods:
        for p in m.rglob('*'):
            if p.is_file() and p.suffix in ('.a7m', '.a7t', '.a7te', '.a7tinfo', '.a7minfo', '.a7me'):
                pkg_files.add(_np(p.relative_to(m).as_posix()))
    rep = dict(package=pkg.name, mods=[m.name for m in mods], modids_unique=len(ids) == len(set(ids)))
    rep['dependencies'] = {}
    for name, info in infos.items():
        dep = info.get('Dependencies', {})
        miss = [d for d in dep.get('Require', []) if d not in ids]
        rep['dependencies'][name] = dict(require=len(dep.get('Require', [])), missing=miss,
                                         load_after_equals_require=sorted(dep.get('LoadAfter', [])) == sorted(dep.get('Require', [])))
    rep['dependencies_ok'] = all(not v['missing'] and v['load_after_equals_require'] for v in rep['dependencies'].values())
    # GUIDs of all assets of the package
    guids, ri_ok, anchors = [], [], []
    og_ri = og_random_islands()
    for m in mods:
        ax = m / 'data/base/config/export/assets.xml'
        if not ax.is_file():
            continue
        t = ax.read_text(encoding='utf-8')
        guids += [int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', re.sub(r'<ModOp[^>]*>', '', t))]
        anchors += [int(g) for g in re.findall(r'<ModOp[^>]*GUID="(\d+)"', t)]
        for b in re.findall(r'<Asset>\s*<Template>RandomIsland</Template>.*?</Asset>', t, re.S):
            fp = _field(b, 'FilePath')
            key = (_field(b, 'IslandRegion'), _field(b, 'IslandType'), _field(b, 'IslandPlaceholderSize'))
            ri_ok.append(dict(guid=_field(b, 'GUID'), file=fp, type=key[1], size=key[2],
                              file_present=(m / fp).is_file(), a7minfo=(m / fp).with_suffix('.a7minfo').is_file(),
                              og_pool_exists=key in og_ri))
    game = game_guids()
    rep['guids'] = len(guids)
    rep['guids_unique'] = len(guids) == len(set(guids))
    rep['guids_free_in_game'] = not (set(guids) & game)
    rep['modop_anchors_in_game'] = all(a in game for a in anchors)
    rep['random_islands'] = ri_ok
    rep['random_islands_ok'] = all(r['file_present'] and r['a7minfo'] and r['og_pool_exists'] for r in ri_ok)
    # island session data
    rep['islands'] = {}
    for m in mods:
        for a7m in sorted(m.rglob('*.a7m')):
            rep['islands'][a7m.stem] = check_island_file(a7m, pkg_files)
    rep['islands_ok'] = all(r['ok'] for r in rep['islands'].values())
    # map mods
    rep['maps'] = [check_map_mod(T, m, pkg_files, ref_enl) for m in mods if m.name.startswith('[Map]')]
    rep['maps_ok'] = all(r['ok'] for r in rep['maps'])
    longest = max(len(str(GAME_MODS / p.relative_to(pkg)).replace('\\', '/')) for m in mods for p in m.rglob('*'))
    rep['longest_installed_path'] = longest
    rep['ok'] = bool(rep['modids_unique'] and rep['dependencies_ok'] and rep['guids_unique'] and rep['guids_free_in_game']
                     and rep['modop_anchors_in_game'] and rep['random_islands_ok'] and rep['islands_ok'] and rep['maps_ok']
                     and longest < 240)
    return rep


# ================================================================== packages
def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def _move_aside(path):
    if path.exists():
        path.rename(path.with_name(path.name + '.alt-' + time.strftime('%m%d%H%M%S')))


def _zip(pkg):
    from zipfile import ZipFile, ZIP_DEFLATED
    z = pkg / f'N1-{pkg.name}.zip'
    with ZipFile(str(z) + '.building', 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        for m in _mods(pkg):
            for p in sorted(m.rglob('*')):
                if p.is_file():
                    archive.write(p, p.relative_to(pkg))
    Path(str(z) + '.building').replace(z)
    return z


def _r5_meta():
    return json.loads((R5_DLC / 'karte-r5.json').read_text(encoding='utf-8'))


def _taken_guids():
    """GUIDs of the game, every generator package and every installed mod (read only)."""
    used = set(game_guids())
    for root in (KARTEN, SEEDS, GAME_MODS, OUT):
        if root.is_dir():
            for ax in root.glob('**/data/base/config/export/assets.xml'):
                used |= set(int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', ax.read_text(encoding='utf-8', errors='replace')))
    return used


def build_dlc_map(key, select, display, desc_de, desc_en):
    """DLC test map on the OG enlarged template of the R5 map 001 (corners_01), only `select` islands fixed."""
    import karte_r5 as KR
    import tamper_bridge as TB
    import zusatzinsel as Z
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    meta = _r5_meta()
    dest = OUT / PACKAGES[key][0]
    _move_aside(dest)
    dest.mkdir(parents=True)
    chosen = {(p['cls'], tuple(p['pos'])): p['seed'] for p in meta['places'] if p['cls'] in select and p['seed']}
    slug = 'n1-' + {'c': 'vulkan', 'd': 'kontinent'}[key]
    guid = KR.GUID_MAP0 + 10 * (zlib.crc32(slug.encode()) % 2000)
    clash = [g for g in range(guid, guid + 7) if g in _taken_guids()]
    assert not clash, f'template GUIDs {clash} already used'
    with TB._Tamper() as T:
        install(T.mod_exporter)
        tpls = KR.load_templates(T, meta['seed'], True)
        assert tpls['base'] == meta['layout'], (tpls['base'], meta['layout'])
        pl = KR.places(tpls)
        assigned = [dict(p, seed=chosen.get((p['cls'], tuple(p['pos'])))) for p in pl]
        paths, mods, isl = {}, [], {}
        for a in assigned:
            if a['seed'] is None:
                continue
            k = f"{a['cls']}-{a['seed']}"
            info = meta['islands'][k]
            paths[(a['cls'], a['seed'])] = info['path']
            src = R5_DLC / info['mod_folder']
            _copy(src, dest / src.name)
            mods.append(src.name)
            isl[k] = dict(path=info['path'], mod_id=info['mod_id'], mod_folder=info['mod_folder'], pos=list(a['pos']))
        assert len(isl) == len(chosen), (isl, chosen)
        n_enl = KR.fix_places(tpls['enl'], assigned, paths)
        assert n_enl == len(chosen), n_enl
        with TemporaryDirectory(prefix='n1-map-') as tmp:
            zpath = Path(tmp) / 'map.zip'
            T.mod_exporter.build_mod_zip([tpls['enl'], tpls['alb']], slug, display, desc_en, guid, str(zpath), T.app,
                                         debug_xml=True, progress=lambda v: None)
            with ZipFile(zpath) as archive:
                archive.extractall(Path(tmp) / 'map')
            source = next((Path(tmp) / 'map').iterdir())
            shutil.copytree(source, dest / source.name)
            shutil.copytree(Path(tmp) / 'map_debug_xml', dest / 'TAMPER-Projekt')
        map_mod = dest / source.name
        shutil.copy2(Z.EDITOR / 'LICENSE', map_mod / 'LICENSE-TAMPER.txt')
    info = json.loads((map_mod / 'modinfo.json').read_text(encoding='utf-8'))
    req = [v['mod_id'] for v in isl.values()]
    info['Version'] = '1.0.0'
    info.setdefault('Dependencies', {})['Require'] = req
    info['Dependencies']['LoadAfter'] = req
    info['Description']['English'] = desc_en + ' ' + TB.ATTRIBUTION
    info['Description']['German'] = desc_de + ' Karte mit TAMPER von Taludas erstellt (MIT-Lizenz).'
    info['CreatorName'] = 'Anno 117 Inselgenerator N1 (built with TAMPER by Taludas)'
    (map_mod / 'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pmeta = dict(kind='n1-dlc-map', key=key, slug=slug, display=display, guids=list(range(guid, guid + 7)),
                 layout=meta['layout'], enlarged=tpls['enl_src'], map_mod=map_mod.name, island_mods=mods, islands=isl,
                 fixed_enlarged=n_enl)
    (dest / 'n1-paket.json').write_text(json.dumps(pmeta, indent=1), encoding='utf-8')
    return dest


def build_a():
    dest = OUT / PACKAGES['a'][0]
    _move_aside(dest)
    dest.mkdir(parents=True)
    meta = _r5_meta()
    for name in [meta['map_mod']] + meta['island_mods']:
        _copy(R5_DLC / name, dest / name)
    for f in ('karte-r5.json', 'Kartenuebersicht.png'):
        if (R5_DLC / f).is_file():
            shutil.copy2(R5_DLC / f, dest / f)
    shutil.copy2(R5_DLC / 'LIESMICH.md', dest / 'LIESMICH-R5.md')
    (dest / 'n1-paket.json').write_text(json.dumps(dict(kind='n1-r5-copy', source=str(R5_DLC), map_mod=meta['map_mod'],
                                                        island_mods=meta['island_mods']), indent=1), encoding='utf-8')
    return dest


def build_b():
    dest = OUT / PACKAGES['b'][0]
    _move_aside(dest)
    dest.mkdir(parents=True)
    pool_mods = [m for m in _mods(POOL)]
    assert len(pool_mods) == 1, pool_mods
    _copy(pool_mods[0], dest / pool_mods[0].name)
    meta = _r5_meta()
    vul = sorted(k for k in meta['islands'] if k.split('-')[0] in ('VM', 'VS'))
    for k in vul:
        src = R5_DLC / meta['islands'][k]['mod_folder']
        _copy(src, dest / src.name)
    (dest / 'n1-paket.json').write_text(json.dumps(dict(kind='n1-pool', pool=pool_mods[0].name, volcanic=vul), indent=1),
                                        encoding='utf-8')
    return dest


def build_c():
    return build_dlc_map('c', ('VM', 'VS'), 'Inselgenerator N1 Vulkantest',
                         'N1-Test: OG-Vulkan-DLC-Karte (Corners, vergroessert) mit den generierten Vulkaninseln VM-0587, '
                         'VM-0806, VS-0132, VS-0457 fest auf den OG-Vulkanplaetzen; alles andere wie im Spiel.',
                         'N1 test: OG volcano DLC map (corners, enlarged) with the generated volcanic islands VM-0587, '
                         'VM-0806, VS-0132, VS-0457 fixed on the OG volcano places; everything else as in the game.')


def build_d():
    return build_dlc_map('d', ('K',), 'Inselgenerator N1 Kontinenttest',
                         'N1-Test: OG-Vulkan-DLC-Karte (Corners, vergroessert) mit dem generierten Kontinent K-0066 auf '
                         'dem OG-Kontinentplatz (Caecilia, Vulkan, Labels original); alles andere wie im Spiel.',
                         'N1 test: OG volcano DLC map (corners, enlarged) with the generated continent K-0066 on the OG '
                         'continent place (Caecilia, volcano, labels original); everything else as in the game.')


def build_x():
    dest = OUT / PACKAGES['x'][0]
    _move_aside(dest)
    dest.mkdir(parents=True)
    found = []
    for m in _mods(DEBUG_WORLD):
        if m.name.startswith('[Map]'):
            found = repair(m, dest / m.name)
        else:
            _copy(m, dest / m.name)
    assert found, 'debug world had no false DLC variant'
    (dest / 'n1-paket.json').write_text(json.dumps(dict(kind='n1-guarded-debug-world', source=str(DEBUG_WORLD),
                                                        guarded_templates=found), indent=1), encoding='utf-8')
    return dest


BUILD = dict(a=build_a, b=build_b, c=build_c, d=build_d, x=build_x)


# ================================================================== evidence (cause)
def scan_logs():
    rows = []
    for log in sorted(GAME_LOGS.glob('Anno117_LOGFILE_*.log')):
        t = log.read_text(encoding='utf-8', errors='replace')
        if 'Creating new session' not in t:
            continue
        maps = re.findall(r'Load "\[Map\][^"]*" ((?:tamper-(?:enlarged)?map|insula)[^@ ]*)@', t)
        dlc = 'Activating DLC 67902' in t
        r = dict(log=log.name, dlc=dlc, map_mods=sorted(set(maps)),
                 mapgen_started='CMapGenerator::CreateRandomMapInternal' in t,
                 session_loaded='Session load complete: 3245' in t, caecilia_created='Create [145051]' in t)
        r['hang'] = dlc and not r['mapgen_started'] and not r['session_loaded']
        r['non_enlarged_map_mods'] = [m for m in r['map_mods'] if not m.startswith('tamper-enlargedmap-')]
        rows.append(r)
    return rows


def ursache():
    import tamper_bridge as TB  # noqa: F401
    import zusatzinsel as Z
    rows = scan_logs()
    og = og_map_templates()
    roman_dlc = [r for r in og if r['region'] == 'Roman' and r['enlarge_dlc']]
    tam = {}
    for name in TAMPER_TEMPLATES:
        t = (Z.EDITOR / name / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
        tam[name] = [dict(name=_field(b, 'Name'), enlarge_dlc=_field(b, 'EnlargeDLC'), template=_field(b, 'TemplateFilename'),
                          enlarged=_field(b, 'EnlargedTemplateFilename'), caecilia=f'<Profile>{CAECILIA}</Profile>' in b,
                          false_variant=false_dlc_variant(b)) for b in _MT.findall(t) if _field(b, 'TemplateRegion') == 'Roman']
    exports = {}
    for root in (GAME_MODS, SEEDS, KARTEN):
        for ax in sorted(root.glob('*/data/base/config/export/assets.xml')) + sorted(root.glob('*/*/data/base/config/export/assets.xml')):
            t = ax.read_text(encoding='utf-8', errors='replace')
            if '<Template>MapTemplate</Template>' in t:
                bl = _MT.findall(t)
                exports[str(ax.parent.parent.parent.parent.parent.relative_to(BASE.parent) if BASE.parent in ax.parents
                            else ax.parent.parent.parent.parent.parent)] = dict(
                    templates=len(bl), false_variants=sum(false_dlc_variant(b) for b in bl))
    hang = [r for r in rows if r['hang']]
    ok_dlc = [r for r in rows if r['dlc'] and r['session_loaded']]
    a = rows and next(r for r in rows if r['log'].endswith('2026-11-17-18-00-14.log'))
    b = rows and next(r for r in rows if r['log'].endswith('2026-11-17-22-56-49.log'))
    rep = dict(
        logs=rows,
        hangs=[r['log'] for r in hang],
        every_hang_has_non_enlarged_map_mod=all(r['non_enlarged_map_mods'] for r in hang),
        dlc_sessions_loaded=[r['log'] for r in ok_dlc],
        loaded_dlc_sessions_with_caecilia=all(r['caecilia_created'] for r in ok_dlc),
        pair_17_11=dict(ok=a['log'], hang=b['log'], only_in_hang=sorted(set(b['map_mods']) - set(a['map_mods']))),
        og_map_templates=og,
        og_roman_dlc_templates=len(roman_dlc),
        og_roman_dlc_all_own_file_and_caecilia=all(r['enlarged'] != r['file'] and r['caecilia'] for r in roman_dlc),
        og_false_variants=sum(r['false_variant'] for r in og),
        tamper_export_templates=tam,
        exports=exports)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'ursache.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    return rep


def selftest():
    import zusatzinsel as Z
    res = {}
    for name in TAMPER_TEMPLATES:
        t = (Z.EDITOR / name / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
        g, found = guard_text(t)
        res[name] = dict(before_false=sum(false_dlc_variant(b) for b in _MT.findall(t)), fixed=len(found),
                         after_false=sum(false_dlc_variant(b) for b in _MT.findall(g)),
                         enlarged_tags_left=len(re.findall(r'<Enlarge', g)), unchanged=g == t,
                         other_assets_equal=re.sub(r'<Asset>\s*<Template>MapTemplate</Template>.*?</Asset>', '', g, flags=re.S)
                         == re.sub(r'<Asset>\s*<Template>MapTemplate</Template>.*?</Asset>', '', t, flags=re.S))
    og = og_assets_text()
    blocks = _MT.findall(og)
    res['og_assets_unchanged'] = all(guard_text(b)[0] == b for b in blocks)
    # export path: the wrapper sits in TAMPER's module once zusatzinsel._tamper() ran
    cwd, config, fdb, mod_exporter, models, xml_io = Z._tamper()
    import os
    os.chdir(cwd)
    res['hook_installed'] = bool(getattr(mod_exporter._substitute, '_n1_guard', False))
    std = (Z.EDITOR / TAMPER_TEMPLATES[0] / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
    rendered = mod_exporter._substitute(std, 'n1selftest', 'N1 Selftest', 'x', 1947000000)
    res['rendered_standard_false_variants'] = sum(false_dlc_variant(b) for b in _MT.findall(rendered))
    res['rendered_standard_enlarge_dlc'] = rendered.count('<EnlargeDLC>')
    enl = (Z.EDITOR / TAMPER_TEMPLATES[1] / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
    rendered_e = mod_exporter._substitute(enl, 'n1selftest', 'N1 Selftest', 'x', 1947000000)
    res['rendered_enlarged_unchanged'] = rendered_e == mod_exporter._substitute._n1_orig(enl, 'n1selftest', 'N1 Selftest',
                                                                                          'x', 1947000000)
    res['ok'] = bool(res[TAMPER_TEMPLATES[0]]['before_false'] == 3 and res[TAMPER_TEMPLATES[0]]['after_false'] == 0
                     and res[TAMPER_TEMPLATES[0]]['enlarged_tags_left'] == 0
                     and res[TAMPER_TEMPLATES[0]]['other_assets_equal']
                     and res[TAMPER_TEMPLATES[1]]['unchanged'] and res['og_assets_unchanged'] and res['hook_installed']
                     and res['rendered_standard_false_variants'] == 0 and res['rendered_standard_enlarge_dlc'] == 0
                     and res['rendered_enlarged_unchanged'])
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'selftest.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    return res


def matrix(keys):
    import karte_r5 as KR
    import tamper_bridge as TB
    out = {}
    path = WORK / 'matrix.json'
    if path.is_file():
        out = json.loads(path.read_text(encoding='utf-8'))
    with TB._Tamper() as T:
        ref = KR.load_templates(T, _r5_meta()['seed'], True)['enl']
        for k in keys:
            pkg = OUT / PACKAGES[k][0]
            t0 = time.time()
            rep = check_package(T, pkg, ref_enl=ref if k in ('a', 'c', 'd') else None)
            rep['case'] = PACKAGES[k][1]
            rep['seconds'] = round(time.time() - t0, 1)
            (pkg / 'Pruefbericht-N1.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
            out[k] = dict(case=rep['case'], package=str(pkg), ok=rep['ok'],
                          summary={x: rep[x] for x in ('modids_unique', 'dependencies_ok', 'guids', 'guids_unique',
                                                       'guids_free_in_game', 'modop_anchors_in_game', 'random_islands_ok',
                                                       'islands_ok', 'maps_ok', 'longest_installed_path')},
                          islands={s: dict(cls=r['cls'], ok=r['ok'], guids=r['object_guids'], files=r['config_files'],
                                           missing_guids=len(r['guids_missing_in_game']),
                                           missing_files=r['config_files_not_in_og_sessions_n'])
                                   for s, r in rep['islands'].items()},
                          maps=[dict(map_mod=m['map_mod'], ok=m['ok'], dlc_variants=m['latium_dlc_variants'],
                                     templates=[(t['name'], t['kind'], t['ok']) for t in m['templates']],
                                     a7tinfo={s: r['ok'] for s, r in m['a7tinfo'].items()}) for m in rep['maps']])
            print(k, 'ok' if rep['ok'] else 'FAIL', rep['seconds'], 's', flush=True)
            path.write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    keys = (argv[2].split(',') if len(argv) > 2 else list(PACKAGES))
    if cmd == 'ursache':
        r = ursache()
        print(json.dumps({k: r[k] for k in ('hangs', 'every_hang_has_non_enlarged_map_mod', 'pair_17_11',
                                             'og_roman_dlc_templates', 'og_roman_dlc_all_own_file_and_caecilia',
                                             'og_false_variants')}, indent=1))
    elif cmd == 'selftest':
        r = selftest()
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    elif cmd == 'pakete':
        OUT.mkdir(parents=True, exist_ok=True)
        for k in keys:
            t0 = time.time()
            d = BUILD[k]()
            z = _zip(d)
            print(k, d, z.stat().st_size, round(time.time() - t0, 1), 's', flush=True)
    elif cmd == 'matrix':
        r = matrix(keys)
        bad = [k for k in keys if not r[k]['ok']]
        print('matrix', 'GREEN' if not bad else f'RED {bad}')
        return 1 if bad else 0
    elif cmd == 'repair':
        print(repair(argv[2], argv[3]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
