"""Generator 1: export a built island as an ADDITIONAL island of the Anno 117 random island pool.

Format (from the game files, see reports/generator/1-zusatzinsel.md):
  * The pool is the set of all assets with <Template>RandomIsland</Template> in data/base/config/export/assets.xml
    (config.rda). The map generator fills every random template element (<Size>ExtraLarge</Size>, <Type>Starter</Type>)
    with a pool island of matching IslandRegion / IslandType / IslandPlaceholderSize, drawn without replacement.
  * A pool island = one RandomIsland asset (own GUID, FilePath to the .a7m) + the island files
    <dir>/<stem>.a7m, <stem>.a7minfo, <stem>.a7me and <dir>/_gamedata/<stem>/ (map images, material maps, meshes ...).
  * The stem appears only in the file/folder names and in the a7minfo attribute MapSource/SourceMap (UTF-16 path of
    the .a7me); the a7m payloads (gamedata.data, rd3d.data) carry no path.

So an additional island needs no replaced original: new stem + new folder + new GUID, inserted with
<ModOp Type="addNextSibling" GUID="108749"> right after the XL04 pool asset (same group as XL01-04). Nothing under
data/base/provinces is touched.

Usage (after 'import ogdata' / the normal 1.12 pipeline has built 'Sinus Viridis 1.12'):
    python zusatzinsel.py            -> <WS>/Generator Zusatzinsel (island mod, pool test map, zips, Pruefbericht.json)
    python zusatzinsel.py --check    -> only re-run the offline checks on an existing package

Reusable entry points for the later exporter:
    export_island(source_dir, source_stem, mod_root, island)   copy + rename + SourceMap rewrite
    random_island_asset(island) / write_island_mod(...)        RandomIsland asset + modinfo
    simulate_pool(game_assets, mod_assets)                     apply the ModOp to the real assets.xml offline
    build_pool_test_map(...)                                   TAMPER world with N random XL placeholders
"""

from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import generate_sinus_viridis as native          # sets sys.path (python-packages, new-island-generator)
from native_io import db, attributes, replace
import rda_writer
import rda_read

BASE = Path(__file__).resolve().parent
OUT = BASE / 'Generator Zusatzinsel'
EDITOR = native.ORIGINAL / 'tamper-source/Anno-117-Map-Editor-main'
GAME_CACHE = BASE / 'work/gen1/game'                   # read-only copies extracted from the game archives

# Source: the Sinus Viridis 1.12 build accepted in game (built by build_sinus_viridis_16.py 7 1.12)
SOURCE_VERSION = '1.12'
SOURCE_STEM = 'roman_island_extralarge_04'
SOURCE_DIR = (BASE / f'Sinus Viridis {SOURCE_VERSION}' / '[Map] Sinus Viridis (TAMPER)' /
              f'data/sinus_viridis/v{SOURCE_VERSION.replace(".", "")}' / SOURCE_STEM)

# The additional pool island (own GUID, own stem, own path). GUIDs next to the Sinus Viridis world (1947892600-06).
ISLAND = {
    'guid': 1947892700,
    'name': 'roman_extralarge_sv01',
    'stem': 'roman_island_extralarge_sv01',
    'dir': 'data/sinus_viridis/pool/roman_island_extralarge_sv01',
    'region': 'Roman',
    'difficulty': 'Normal;Hard',
    'type': 'Normal;Starter',
    'placeholder': 'XL',
    'anchor_guid': 108749,                              # roman_extralarge04: insert right after it, do not modify it
    'mod_id': 'sinus-viridis-zusatzinsel',
    'mod_folder': '[Island] Sinus Viridis XL',
    'version': SOURCE_VERSION + '.0',
}
ISLAND['path'] = ISLAND['dir'] + '/' + ISLAND['stem'] + '.a7m'

TEST = {
    'slug': 'zusatzinsel-pooltest',
    'display': 'Zusatzinsel Pooltest',
    'guid': 1947892710,
    'description': 'Test world: 5 random XL starter placeholders (XL01-04 + Sinus Viridis pool island)',
}
XL_POSITIONS = ((128, 128), (1664, 128), (128, 1664), (1664, 1664), (896, 896))


# ---------------------------------------------------------------------------------------------- island files

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_map(island):
    """a7minfo MapSource/SourceMap: backslash path of the .a7me, UTF-16-LE (as in the OG XL04 a7minfo)."""
    return (island['dir'] + '/' + island['stem'] + '.a7me').replace('/', '\\').encode('utf-16-le')


def export_island(source_dir, source_stem, mod_root, island):
    """Copy a built island into mod_root under the island's own stem/path. Only names and SourceMap change."""
    source_dir, dest = Path(source_dir), Path(mod_root) / island['dir']
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    stem = island['stem']
    shutil.copy2(source_dir / (source_stem + '.a7m'), dest / (stem + '.a7m'))
    shutil.copy2(source_dir / (source_stem + '.a7me'), dest / (stem + '.a7me'))
    shutil.copytree(source_dir / '_gamedata' / source_stem, dest / '_gamedata' / stem)
    meta = db.parse((source_dir / (source_stem + '.a7minfo')).read_bytes())
    hits = [i for i, n, b, s in attributes(meta) if n == 'SourceMap']
    assert len(hits) == 1, hits
    replace(meta, hits[0], source_map(island))
    (dest / (stem + '.a7minfo')).write_bytes(db.build(meta))
    return dest


def check_island(source_dir, source_stem, mod_root, island, fit_surface=False):
    """Compare against the source build, including the deterministic river fit when used."""
    source_dir, dest, stem = Path(source_dir), Path(mod_root) / island['dir'], island['stem']
    res = {}
    s2_assets = {}
    a, b = (rda_writer.read_rda(p.read_bytes()) for p in (source_dir / (source_stem + '.a7m'), dest / (stem + '.a7m')))
    if fit_surface:
        from island_terrain import patch_island
        fitted, changed = patch_island(source_dir / (source_stem + '.a7m'), write_assets=False)   # 0.12.4: build untouched
        if fitted is not None:
            a = rda_writer.read_rda(fitted)
        for r in changed or []:                     # 0.12.4: the S2 mesh / page files the export wrote (in memory)
            if isinstance(r, dict) and r.get('s2_assets'):
                s2_assets.update(r['s2_assets'])
    res['a7m_payloads_identical'] = a == b and sorted(a) == ['gamedata.data', 'rd3d.data']
    res['a7m_payloads_contain_no_stem'] = not any(re.search(rb'extralarge|e\x00x\x00t\x00r\x00a\x00l', v) for v in b.values())
    res['a7me_identical'] = _sha(source_dir / (source_stem + '.a7me')) == _sha(dest / (stem + '.a7me'))
    src_gd, dst_gd = source_dir / '_gamedata' / source_stem, dest / '_gamedata' / stem
    sf = sorted(p.relative_to(src_gd).as_posix() for p in src_gd.rglob('*') if p.is_file())
    df = sorted(p.relative_to(dst_gd).as_posix() for p in dst_gd.rglob('*') if p.is_file())
    res['gamedata_files'] = len(df)
    # R2 speed: ~3,100 small files; each open costs ~8 ms on Windows (virus scan of fresh files), so the
    # hashes are read by 16 threads (same comparison, ~50 s -> a few s)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        hs = list(ex.map(_sha, [src_gd / f for f in sf]+[dst_gd / f for f in sf])) if sf == df else []
    for k, f in enumerate(sf if hs else []):
        if f in s2_assets:
            hs[k] = hashlib.sha256(s2_assets[f]).hexdigest()
    res['gamedata_identical'] = sf == df and hs[:len(sf)] == hs[len(sf):]
    ma = list(attributes(db.parse((source_dir / (source_stem + '.a7minfo')).read_bytes())))
    mb = list(attributes(db.parse((dest / (stem + '.a7minfo')).read_bytes())))
    diff = [(x[1], y[2].decode('utf-16-le', 'replace')) for x, y in zip(ma, mb) if x[1:] != y[1:]]
    res['a7minfo_attributes'] = len(mb)
    res['a7minfo_only_sourcemap_changed'] = len(ma) == len(mb) and diff == [('SourceMap', source_map(island).decode('utf-16-le'))]
    res['a7minfo_sourcemap'] = source_map(island).decode('utf-16-le')
    names = [p.as_posix() for p in Path(mod_root).rglob('*')]
    res['no_old_stem_in_paths'] = not any(source_stem in n for n in names)
    return res


# ---------------------------------------------------------------------------------------------- assets / modinfo

def random_island_asset(island):
    return f"""<Asset>
      <Template>RandomIsland</Template>
      <Values>
        <Standard>
          <GUID>{island['guid']}</GUID>
          <Name>{island['name']}</Name>
        </Standard>
        <RandomIsland>
          <FilePath>{island['path']}</FilePath>
          <IslandRegion>{island['region']}</IslandRegion>
          <IslandDifficulty>{island['difficulty']}</IslandDifficulty>
          <IslandType>{island['type']}</IslandType>
          <IslandPlaceholderSize>{island['placeholder']}</IslandPlaceholderSize>
        </RandomIsland>
      </Values>
    </Asset>"""


def island_assets_xml(island):
    return f"""<ModOps>
  <!-- Additional pool island (does not replace any original island). Inserted directly after the original
       RandomIsland asset {island['anchor_guid']} (roman_extralarge04), i.e. into the same group as XL01-XL04.
       The anchor asset itself is not modified. -->
  <ModOp Type="addNextSibling" GUID="{island['anchor_guid']}">
    {random_island_asset(island)}
  </ModOp>
</ModOps>
"""


def island_assets_xml_toplevel(island):
    """Plan B (only if mod-loader.log rejects addNextSibling): new asset directly under ModOps like TAMPER does."""
    return f"<ModOps>\n  {random_island_asset(island)}\n</ModOps>\n"


def _languages(text):
    keys = ('Chinese', 'English', 'French', 'German', 'Italian', 'Japanese', 'Korean', 'Polish', 'Russian', 'Spanish', 'Taiwanese')
    return {k: text for k in keys}


def island_modinfo(island, german, english):
    info = {
        'Version': island['version'], 'Anno': 8, 'ModID': island['mod_id'], 'Difficulty': 'unchanged',
        'GameSetup': {'RequiresNewGame': True, 'SafeToRemove': False, 'Multiplayer': True, 'Campaign': False},
        'Dependencies': {'Require': [], 'Optional': [], 'LoadAfter': [], 'Deprecate': [], 'Incompatible': []},
        'Category': _languages('Map'),
        'ModName': _languages('Sinus Viridis - Zusatzinsel (XL-Pool)'),
        'Description': dict(_languages(english), German=german),
        'CreatorName': 'the tester', 'CreatorContact': '', 'Image': None,
    }
    return json.dumps(info, ensure_ascii=False, indent=2) + '\n'


def write_island_mod(mod_root, island, source_dir, source_stem):
    mod_root = Path(mod_root)
    if mod_root.exists():
        shutil.rmtree(mod_root)
    export_island(source_dir, source_stem, mod_root, island)
    assets = mod_root / 'data/base/config/export/assets.xml'
    assets.parent.mkdir(parents=True)
    assets.write_text(island_assets_xml(island), encoding='utf-8')
    german = (f'Sinus Viridis {SOURCE_VERSION} als ZUSAETZLICHE XL-Insel im Latium-Inselpool (eigene GUID {island["guid"]}, '
              f'eigener Pfad {island["dir"]}). Ersetzt keine Originalinsel; XL01-XL04 bleiben unveraendert im Pool. '
              'Erscheint in Zufallswelten auf XL-Starterplaetzen (Latium, leicht/mittel).')
    english = (f'Sinus Viridis {SOURCE_VERSION} as an ADDITIONAL XL island in the Latium random island pool '
               f'(own GUID {island["guid"]}, own path). Replaces no original island.')
    (mod_root / 'modinfo.json').write_text(island_modinfo(island, german, english), encoding='utf-8')
    return mod_root


# ---------------------------------------------------------------------------------------------- game data (read only)

def game_assets():
    """Current assets.xml of the installed game (config.rda), extracted once into work/gen1/game (read only)."""
    target = GAME_CACHE / 'data/base/config/export/assets.xml'
    if not target.is_file():
        rda_read.extract(rda_read.GAME / 'config.rda', r'data/base/config/export/assets\.xml$', GAME_CACHE)
    return target


def _pool(root):
    pool = []
    for asset in root.iter('Asset'):
        if asset.findtext('Template') != 'RandomIsland':
            continue
        ri = asset.find('Values/RandomIsland')
        pool.append({'guid': int(asset.findtext('Values/Standard/GUID')), 'name': asset.findtext('Values/Standard/Name'),
                     'path': ri.findtext('FilePath'), 'region': ri.findtext('IslandRegion') or '',
                     'type': (ri.findtext('IslandType') or 'Normal').split(';'),
                     'size': ri.findtext('IslandPlaceholderSize') or 'Small',
                     'difficulty': (ri.findtext('IslandDifficulty') or '').split(';'),
                     'xml': ET.tostring(asset)})
    return pool


def simulate_pool(game_assets_xml, mod_assets_xml):
    """Apply the mod's addNextSibling ModOp to the real assets.xml in memory and list the Latium XL starter pool."""
    tree = ET.parse(game_assets_xml)
    root = tree.getroot()
    before = _pool(root)
    mods = ET.parse(mod_assets_xml).getroot()
    applied = []
    for op in mods.findall('ModOp'):
        assert op.get('Type') == 'addNextSibling', op.attrib
        guid = op.get('GUID')
        parents = {c: p for p in root.iter() for c in p}
        anchor = [a for a in root.iter('Asset') if a.findtext('Values/Standard/GUID') == guid]
        assert len(anchor) == 1, (guid, len(anchor))
        parent = parents[anchor[0]]
        index = list(parent).index(anchor[0])
        for k, child in enumerate(op):
            parent.insert(index + 1 + k, child)
        applied.append(guid)
    after = _pool(root)
    xl = lambda pool: [p for p in pool if p['region'] == 'Roman' and p['size'] == 'XL' and 'Starter' in p['type']]
    by_guid = {p['guid']: p for p in before}
    unchanged = all(by_guid[p['guid']]['xml'] == p['xml'] for p in after if p['guid'] in by_guid)
    guids = [p['guid'] for p in after]
    return {
        'random_island_assets_game': len(before), 'random_island_assets_with_mod': len(after),
        'latium_xl_starter_pool_game': [p['name'] for p in xl(before)],
        'latium_xl_starter_pool_with_mod': [p['name'] for p in xl(after)],
        'original_assets_unchanged': unchanged, 'guid_unique': len(guids) == len(set(guids)),
        'new_guid_free_in_game': not re.search(rb'>%d<' % ISLAND['guid'], Path(game_assets_xml).read_bytes()),
        'anchor_ops_applied': applied,
        'new_asset_group_neighbours': [p['name'] for p in after if p['region'] == 'Roman' and p['size'] == 'XL'],
    }


# ---------------------------------------------------------------------------------------------- pool test world

def _tamper():
    os.environ['DOTNET_ROLL_FORWARD'] = 'Major'
    cwd = os.getcwd()
    os.chdir(EDITOR)
    if str(EDITOR) not in sys.path:
        sys.path.insert(0, str(EDITOR))
    import config, filedb_handler, mod_exporter, models, xml_io
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    import dlc_n1                  # N1: non-enlarged exports must not declare a DLC variant (DLC loading-screen hang)
    dlc_n1.install(mod_exporter)
    import raster8                 # Ship G2: no packer writes a template position off the 8 grid (GridError)
    raster8.install(mod_exporter, filedb_handler)
    return cwd, config, filedb_handler, mod_exporter, models, xml_io


def check_layout(config, template):
    sizes = {**config.ISLAND_SIZE_PX, 'ExtraLarge': 512}       # XL04 and Sinus Viridis are 512 x 512 tiles
    lo, hi = template.playable_area[0], template.playable_area[2]
    boxes = []
    for island in template.islands:
        x, z = island.position
        span = sizes[island.size]
        box = (x, z, x + span, z + span)
        assert all(lo <= v <= hi for v in box), (island.position, island.size)
        boxes.append((island.position, box))
    for i, (left, a) in enumerate(boxes):
        for right, b in boxes[i + 1:]:
            overlap = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            assert min(overlap) <= 0, (template.region, left, right, overlap)


def pool_test_templates(models, config):
    """Latium: 5 random XL starter placeholders (no MapFilePath anywhere) - with a 5-island XL pool drawn without
    replacement every XL island, also XL04 and the new one, must appear exactly once. Albion: plain layout."""
    MapTemplate, IslandElement = models.MapTemplate, models.IslandElement
    lat = MapTemplate(region='Latium', size=(2304, 2304), playable_area=(64, 64, 2240, 2240))
    for position in XL_POSITIONS:
        lat.add_element(IslandElement(position=position, size='ExtraLarge', island_type='Starter'))
    for position in ((896, 128), (896, 1728), (128, 896), (1728, 896)):
        lat.add_element(IslandElement(position=position, size='Large'))
    lat.add_element(IslandElement(position=(1408, 640), size='Small'))
    lat.add_element(IslandElement(position=(640, 1408), size='Small'))
    lat.add_element(IslandElement(position=(640, 640), size='Small', island_type='ThirdParty'))
    lat.add_element(IslandElement(position=(1408, 1408), size='Small', island_type='ThirdParty'))
    lat.add_element(IslandElement(position=(1160, 704), element_type=2))
    # Albion as in the Sinus Viridis world (random islands only)
    alb = MapTemplate(region='Albion', size=(2304, 2304), playable_area=(64, 64, 2240, 2240))
    for position in ((128, 128), (1600, 128), (128, 1600), (1600, 1600)):
        alb.add_element(IslandElement(position=position, size='Large', island_type='Starter'))
    for position, size in (((744, 184), 'Medium'), ((1232, 168), 'Small'), ((152, 696), 'Medium'), ((1672, 714), 'Small'),
                           ((648, 648), 'Large'), ((1168, 632), 'Medium'), ((688, 1200), 'Medium'), ((1160, 1120), 'Large'),
                           ((1720, 1184), 'Small'), ((176, 1216), 'Small'), ((728, 1680), 'Medium'), ((1216, 1704), 'Small')):
        alb.add_element(IslandElement(position=position, size=size))
    alb.add_element(IslandElement(position=(432, 1088), size='Small', island_type='ThirdParty'))
    alb.add_element(IslandElement(position=(1984, 960), size='Small', island_type='ThirdParty'))
    alb.add_element(IslandElement(position=(584, 548), element_type=2))
    for template in (lat, alb):
        for element in template.elements:      # Ship G2: ship spawns too (OG: every position on the 8 grid)
            element.snap_position()
        check_layout(config, template)
    return [lat, alb]


def build_pool_test_map(out_dir, island):
    cwd, config, fdb, mod_exporter, models, xml_io = _tamper()
    try:
        templates = pool_test_templates(models, config)

        class XMLWriter:
            _resolve_and_save_xml = staticmethod(xml_io.save_xml)

        with TemporaryDirectory(prefix='zusatzinsel-') as work:
            work = Path(work)
            mod_exporter.build_mod_zip(templates, TEST['slug'], TEST['display'], TEST['description'], TEST['guid'],
                                       str(work / 'map.zip'), XMLWriter(), progress=lambda v: print(v, flush=True))
            with ZipFile(work / 'map.zip') as archive:
                archive.extractall(work / 'map')
            source = next((work / 'map').iterdir())
            target = Path(out_dir) / source.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        info = json.loads((target / 'modinfo.json').read_text(encoding='utf-8'))
        info['Version'] = island['version']
        info['Dependencies']['Require'] = [island['mod_id']]
        info['Dependencies']['LoadAfter'] = [island['mod_id']]
        info['Description']['German'] = ('Testwelt fuer die Zusatzinsel: Latium mit 5 zufaelligen XL-Starterplaetzen. Mit der Mod '
            f'"{island["mod_id"]}" hat der XL-Pool 5 Inseln (XL01-XL04 + Sinus Viridis); jede muss genau einmal erscheinen.')
        (target / 'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return target
    finally:
        os.chdir(cwd)


def check_pool_test_map(map_root):
    cwd, config, fdb, mod_exporter, models, xml_io = _tamper()
    res = {}
    try:
        with TemporaryDirectory(prefix='zusatzinsel-check-') as work:
            for binary in sorted(Path(map_root).rglob('*.a7tinfo')):
                xml = Path(work) / (binary.stem + '.xml')
                fdb.decompress(str(binary), output_path=str(xml))
                text = xml.read_text(encoding='utf-8')
                region = 'Latium' if '_latium_' in binary.stem else 'Albion'
                template = xml_io.load_xml(str(xml), region=region)
                check_layout(config, template)
                res[binary.stem] = {
                    'random_xl_starter': sum(i.size == 'ExtraLarge' and i.island_type == 'Starter' and not i.map_file_path
                                             for i in template.islands),
                    'map_file_paths': len(re.findall('<MapFilePath>', text)), 'elements': len(template.islands)}
    finally:
        os.chdir(cwd)
    return res


# ---------------------------------------------------------------------------------------------- package

def zip_folder(folder, target):
    folder, target = Path(folder), Path(target)
    draft = target.with_suffix('.building')
    with ZipFile(draft, 'w', ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(folder.parent))
    with ZipFile(draft) as archive:
        assert archive.testzip() is None
    os.replace(draft, target)
    return target.stat().st_size


def run_checks(island_mod, test_map):
    report = {'source': str(SOURCE_DIR.relative_to(BASE)), 'island': {k: v for k, v in ISLAND.items()}}
    report['island_files'] = check_island(SOURCE_DIR, SOURCE_STEM, island_mod, ISLAND)
    report['pool'] = simulate_pool(game_assets(), island_mod / 'data/base/config/export/assets.xml')
    report['pool_test_map'] = check_pool_test_map(test_map)
    files = [p.relative_to(OUT).as_posix() for p in OUT.rglob('*') if p.is_file()]
    report['xl04_untouched'] = {
        'files_under_data_base_provinces': [f for f in files if '/data/base/provinces/' in f],
        'files_named_extralarge_04': [f for f in files if 'extralarge_04' in f],
        'modops_touching_108749': re.findall(r'<ModOp[^>]*GUID="108749"[^>]*>', (island_mod / 'data/base/config/export/assets.xml').read_text()),
    }
    ok = (all(v for k, v in report['island_files'].items() if k.endswith(('identical', 'changed', 'no_stem', 'paths')))
          and report['pool']['original_assets_unchanged'] and report['pool']['guid_unique']
          and report['pool']['new_guid_free_in_game']
          and report['pool']['latium_xl_starter_pool_with_mod'] == report['pool']['latium_xl_starter_pool_game'][:] + [ISLAND['name']]
          and all(v['map_file_paths'] == 0 for v in report['pool_test_map'].values())
          and all(v['random_xl_starter'] == 5 for k, v in report['pool_test_map'].items() if '_latium_' in k)
          and not report['xl04_untouched']['files_under_data_base_provinces']
          and not report['xl04_untouched']['files_named_extralarge_04'])
    # Windows MAX_PATH: longest file path once installed in the user mods folder
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    longest = max((p for p in OUT.rglob('*') if p.is_file() and p.parent != OUT), key=lambda p: len(p.relative_to(OUT).as_posix()))
    report['longest_installed_path'] = len(game_mods + longest.relative_to(OUT).as_posix())
    ok = ok and report['longest_installed_path'] < 240
    report['all_checks_passed'] = bool(ok)
    report['live_game_tested'] = False
    return report


def main():
    check_only = '--check' in sys.argv
    island_mod, test_map = OUT / ISLAND['mod_folder'], OUT / f'[Map] {TEST["display"]} (TAMPER)'
    if not check_only:
        assert (SOURCE_DIR / (SOURCE_STEM + '.a7m')).is_file(), SOURCE_DIR
        OUT.mkdir(exist_ok=True)
        write_island_mod(island_mod, ISLAND, SOURCE_DIR, SOURCE_STEM)
        (OUT / 'Plan-B-assets-toplevel.xml').write_text(island_assets_xml_toplevel(ISLAND), encoding='utf-8')
        build_pool_test_map(OUT, ISLAND)
    report = run_checks(island_mod, test_map)
    for name in ('Sinus-Viridis-Zusatzinsel-Mod.zip', 'Zusatzinsel-Pooltest-Karte.zip'):
        if (OUT / name).is_file():
            report['zip_' + name] = (OUT / name).stat().st_size
    if not check_only:
        report['zip_island_mod'] = zip_folder(island_mod, OUT / 'Sinus-Viridis-Zusatzinsel-Mod.zip')
        report['zip_pool_test_map'] = zip_folder(test_map, OUT / 'Zusatzinsel-Pooltest-Karte.zip')
    (OUT / 'Pruefbericht.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert report['all_checks_passed']


if __name__ == '__main__':
    main()
