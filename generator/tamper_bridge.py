"""R7: drive TAMPER (Taludas' Anno 117 Map Editor, MIT) from code - single island export and template export.

TAMPER has no command line (main.py only opens the Tk window), but its modules form a usable headless API; this file
wraps them (nothing in TAMPER is changed):
    xml_io.load_xml / save_xml          template XML <-> MapTemplate / IslandElement (models.py)
    filedb_handler.decompress/compress  .a7tinfo <-> XML (FileDBReader)
    mod_exporter.build_mod_zip          complete [Map] mod (3 difficulties, a7t/a7te terrain, assets.xml, texts)
    island_registry.IslandRegistry      island picker = RandomIsland assets in the extracted assets.xml
    MapEditorApp._resolve_and_save_xml  the editor's own pre-save step (used unbound; it does not touch self)

Usage (from <WS>, 'import ogdata' happens first):
    python tamper_bridge.py island <seed>                     (a) island for the editor -> Generator TAMPER/Insel Seed-nnn/
    python tamper_bridge.py register <seeds> [--assets X] [--ui DIR|--no-ui]
                                                              add islands to the TAMPER island picker (backup first)
    python tamper_bridge.py unregister <seeds> [--assets X]   remove them again (backup first)
    python tamper_bridge.py template <seeds> [--base corners_01] [--name TEXT] [--guid N] [--max-overhang 16]
                                                              (b) vanilla template + generated islands fixed on the XL
                                                              starter places -> [Map] mod + island mods, one ZIP
    python tamper_bridge.py fit <seeds>                       land overhang vs. the OG XL envelope (template gate)
    python tamper_bridge.py check <folder>                    re-run the offline checks of an export folder
<seeds> = 13 or 13,10 or 9-13. Islands must be published (Generator Seeds/Seed-nnn); otherwise generator_v3.publish runs.
"""

import ogdata                                   # noqa: F401  path setup (python-packages, native_io, TAMPER) - first
import json
import os
import re
import shutil
import sys
import time
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import zusatzinsel as Z

BASE = Path(__file__).resolve().parent
OUT = BASE / 'Generator TAMPER'
SEEDS = BASE / 'Generator Seeds'
WORK = BASE / 'work/r7'
TAMPER_HOME = __import__('appenv').WORK / 'tamper'      # release: own extraction (prepare_data.tamper_data)
EXTRACTED = TAMPER_HOME / 'extracted'
TAMPER_ASSETS = EXTRACTED / 'data/base/config/export/assets.xml'
TAMPER_UI = Z.EDITOR / 'data/ui/islands/roman'          # thumbnails of the source-code TAMPER (EXE: not writable)
MAX_OVERHANG = 16                                         # tiles = generator coast margin (scale_plan)
TEMPLATE_GUID0 = 1947894000                               # 1947894000-1947903999: free in the game (checked per export)
MARK = 'anno-inselgenerator'
VERSION = '1.0.0'
ATTRIBUTION = ('Map template built with TAMPER - Anno 117 Map Editor by Taludas (MIT License, '
               'https://github.com/taludas/anno-117-map-editor); islands by the Anno 117 island generator.')
CULTURE = {'Latium': 'roman', 'Albion': 'celtic'}


# ---------------------------------------------------------------------------------------------- TAMPER access

class _Tamper:
    """Imports the TAMPER modules once (TAMPER resolves its data folder from the cwd, so cwd = editor while used)."""

    def __enter__(self):
        self.cwd, self.config, self.fdb, self.mod_exporter, self.models, self.xml_io = Z._tamper()
        import app_window
        import island_registry
        self.registry = island_registry
        resolve = app_window.MapEditorApp._resolve_and_save_xml

        class App:                                 # build_mod_zip only calls app._resolve_and_save_xml(tmpl, path)
            def _resolve_and_save_xml(self, tmpl, xml_path):
                resolve(None, tmpl, xml_path)
        self.app = App()
        return self

    def __exit__(self, *exc):
        os.chdir(self.cwd)
        return False


def _seeds(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(part))
    return out


def _stamp():
    return time.strftime('%Y%m%d-%H%M%S')


def _move_aside(path):
    """Rule 6: never delete - an existing output folder is moved to work/r7/old/."""
    path = Path(path)
    if path.exists():
        old = WORK / 'old'
        old.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(old / f'{path.name} {_stamp()}'))


# N2: the XL island comes from the current generator pipeline A1 -> F3 (karte_r5 / konstrukt_a1 seed folder, island mod
# like the GUI single export in Generator Seeds/Insel-XL-<nnnn>); N2_PIPELINE_OFF=1 = old generator_v3 seeds.
A1 = __import__('os').environ.get('N2_PIPELINE_OFF') != '1'


def _a1_build(seed, name):
    import karte_r5 as K
    return K.work_dir('XL', seed) / 'build' / name


def island_info(seed, a1=None):
    if A1 if a1 is None else a1:
        import karte_r5 as K
        return K.island_def('XL', seed)
    import generator_v3 as G
    return G.island_def(seed)


def island_mod(seed, a1=None):
    """Published island mod folder (own RandomIsland asset, own stem/GUID - Generator 1/3). Publishes if missing."""
    a1 = A1 if a1 is None else a1
    isl = island_info(seed, a1)
    if a1:
        import karte_r5 as K
        mod = SEEDS / f'Insel-XL-{seed:04d}' / isl['mod_folder']
        if not (mod / isl['path']).is_file():
            g = K.cached('XL', seed)
            assert g and g.get('passed'), f'XL-{seed}: no passed build of the current generator (A1 -> F3) - generate first'
            mod.parent.mkdir(parents=True, exist_ok=True)
            K.export_island_mod(mod.parent, isl)
        assert (mod / isl['path']).is_file(), f'island file missing: {mod / isl["path"]}'
        return mod, isl
    mod = SEEDS / f'Seed-{seed:03d}' / isl['mod_folder']
    if not (mod / isl['path']).is_file():
        import generator_v3 as G
        print(f'Seed {seed} not published yet -> generator_v3.publish({seed})', flush=True)
        G.publish(seed)
    assert (mod / isl['path']).is_file(), f'island file missing: {mod / isl["path"]}'
    return mod, isl


def pool_asset(mod):
    """The RandomIsland <Asset> of an island mod as text (single source of truth for the TAMPER picker entry)."""
    root = ET.parse(Path(mod) / 'data/base/config/export/assets.xml').getroot()
    found = [a for a in root.iter('Asset') if (a.findtext('Template') or '').strip() == 'RandomIsland']
    assert len(found) == 1, f'{mod}: expected one RandomIsland asset, found {len(found)}'
    asset = found[0]
    ri = asset.find('Values/RandomIsland')
    info = {'guid': int(asset.findtext('Values/Standard/GUID')), 'name': asset.findtext('Values/Standard/Name'),
            'file_path': ri.findtext('FilePath'), 'region': ri.findtext('IslandRegion'), 'type': ri.findtext('IslandType'),
            'placeholder': ri.findtext('IslandPlaceholderSize')}
    asset.tail = None
    return ET.tostring(asset, encoding='unicode'), info


def thumbnail(seed, target):
    """258 px JPG like TAMPER's data/ui/islands images (from the build top view, north up like the game map)."""
    from PIL import Image
    srcs = (SEEDS / f'Seed-{seed:03d}' / 'Inselvorschau.png', BASE / f'work/gen3/s{seed:03d}/build/Inselvorschau.png')
    for src in ((_a1_build(seed, 'Inselvorschau.png'),) if A1 else srcs):
        if src.is_file():
            Image.open(src).convert('RGB').resize((258, 258), Image.LANCZOS).save(target, quality=90)
            return target
    return None


# ---------------------------------------------------------------------------------------------- (a) TAMPER picker

def _block_re(stem):
    return re.compile(r'[ \t]*<!-- %s:%s -->.*?<!-- /%s:%s -->\r?\n?' % (MARK, re.escape(stem), MARK, re.escape(stem)), re.S)


def _backup(path):
    bdir = Path(path).parent / 'inselgenerator-backup'
    bdir.mkdir(exist_ok=True)
    target = bdir / f'{Path(path).name}.{_stamp()}'
    shutil.copy2(path, target)
    return target


def register(seeds, assets=TAMPER_ASSETS, ui_dir=TAMPER_UI):
    """Add the islands' RandomIsland assets to TAMPER's extracted assets.xml (copy kept in inselgenerator-backup/),
    so 'Place Custom Island...' and the Island Properties picker list them. Idempotent; game files untouched."""
    assets = Path(assets)
    assert assets.is_file(), f'TAMPER assets.xml not found: {assets} (TAMPER: File -> Import from Game once)'
    text = assets.read_text(encoding='utf-8')
    backup = _backup(assets)
    done = []
    for seed in seeds:
        mod, isl = island_mod(seed)
        asset_xml, info = pool_asset(mod)
        text = _block_re(isl['stem']).sub('', text)
        if re.search(r'<GUID>%d</GUID>' % info['guid'], text):
            raise SystemExit(f'GUID {info["guid"]} already used in {assets} - not registered')
        block = f'<!-- {MARK}:{isl["stem"]} -->\n{asset_xml}\n<!-- /{MARK}:{isl["stem"]} -->\n'
        end = text.rstrip().rfind('</')                 # inside the root element (</AssetList>)
        text = text[:end] + block + text[end:]
        thumb = None
        if ui_dir and Path(ui_dir).is_dir() and os.access(ui_dir, os.W_OK):
            thumb = thumbnail(seed, Path(ui_dir) / (isl['stem'].replace('roman_island_', '') + '.jpg'))
        done.append(dict(seed=seed, stem=isl['stem'], guid=info['guid'], file_path=info['file_path'],
                         thumbnail=str(thumb) if thumb else None))
    draft = assets.with_name(assets.name + '.inselgenerator-tmp')
    draft.write_text(text, encoding='utf-8')
    os.replace(draft, assets)
    ui_root = Path(ui_dir).parent if ui_dir else None
    return dict(assets=str(assets), backup=str(backup), islands=done, picker=verify_registry(assets, seeds, ui_root))


def unregister(seeds, assets=TAMPER_ASSETS):
    assets = Path(assets)
    text = assets.read_text(encoding='utf-8')
    backup = _backup(assets)
    removed = []
    for seed in seeds:
        stem = island_info(seed)['stem']
        text, n = _block_re(stem).subn('', text)
        removed += [stem] * n
    draft = assets.with_name(assets.name + '.inselgenerator-tmp')
    draft.write_text(text, encoding='utf-8')
    os.replace(draft, assets)
    return dict(assets=str(assets), backup=str(backup), removed=removed)


def verify_registry(assets, seeds, ui_root=None):
    """Load TAMPER's own IslandRegistry from *assets* (thumbnails from *ui_root*, default TAMPER's data/ui/islands)
    and report what the picker would show for each island."""
    with _Tamper() as T:
        old = T.config.ASSETS_XML, T.config.UI_ISLANDS_DIR
        T.config.ASSETS_XML = str(assets)
        if ui_root:
            T.config.UI_ISLANDS_DIR = str(ui_root)
        try:
            reg = T.registry.IslandRegistry()
            assert reg.load(force=True)
        finally:
            T.config.ASSETS_XML, T.config.UI_ISLANDS_DIR = old
        res = {}
        for seed in seeds:
            isl = island_info(seed)
            a = reg.find_by_name(isl['stem'])
            res[isl['stem']] = None if a is None else dict(
                guid=a.guid, name=a.name, file_path=a.file_path, size=a.size, type=a.island_type, region=a.region,
                image=a.image_path, in_latium_list=a in reg.for_region('Latium', include_other_regions=False),
                in_latium_xl_list=a in reg.for_region_size_type('Latium', 'ExtraLarge', a.island_type))
        res['islands_total'] = len(reg.all_islands())
    return res


# ---------------------------------------------------------------------------------------------- templates

def load_vanilla(T, region, base='corners_01', difficulty='medium'):
    """A game template from TAMPER's own extraction cache (read only, decoded into work/r7/vanilla/)."""
    stem = f'{CULTURE[region]}_province_{base}_{difficulty}'
    src = EXTRACTED / 'data/base/provinces' / CULTURE[region] / 'templates/pool' / stem / (stem + '.a7tinfo')
    assert src.is_file(), f'{src} missing (TAMPER: File -> Import from Game once)'
    xml = WORK / 'vanilla' / (stem + '.xml')
    if not xml.is_file():
        xml.parent.mkdir(parents=True, exist_ok=True)
        T.fdb.decompress(str(src), output_path=str(xml))
    tmpl = T.xml_io.load_xml(str(xml), region=region)
    tmpl.difficulty, tmpl.difficulty_asked = difficulty, True
    return tmpl, stem


def require_template_codec(T, vanilla_stem):
    """Verify native template compression before selecting seeds or publishing assets."""
    from tempfile import TemporaryDirectory

    xml = WORK/'vanilla'/(vanilla_stem+'.xml')
    with TemporaryDirectory(prefix='karte-codec-') as tmp:
        binary = Path(tmp)/'probe.a7tinfo'
        decoded = Path(tmp)/'probe.xml'
        try:
            T.fdb.compress(str(xml), str(binary))
            T.fdb.decompress(str(binary), output_path=str(decoded))
        except T.fdb.FileDBError as exc:
            raise RuntimeError(f'Map export requires a working FileDBReader: {exc}') from exc
        if not decoded.is_file() or decoded.stat().st_size == 0:
            raise RuntimeError('FileDBReader did not decode its template export')


def xl_starter_slots(tmpl):
    """Random XL starter places in a fixed order (by position) - deterministic assignment of the islands."""
    slots = [e for e in tmpl.islands if e.size == 'ExtraLarge' and e.island_type == 'Starter' and not e.is_fixed]
    return sorted(slots, key=lambda e: (e.position[1], e.position[0]))


def place(tmpl, isls):
    slots = xl_starter_slots(tmpl)
    assert len(slots) >= len(isls), f'template has only {len(slots)} random XL starter places'
    placed = []
    for slot, isl in zip(slots, isls):
        slot.element_type = 0                   # fixed island (TAMPER: is_fixed)
        slot.map_file_path = isl['path']
        slot.island_type = 'Starter'
        slot.rotation90 = 0
        slot.randomize_fertilities = True       # the game draws the fertilities, as for the Sinus Viridis worlds
        slot.fertility_guids = []
        slot.island_label = None
        placed.append(dict(stem=isl['stem'], position=list(slot.position)))
    tmpl.modified = True
    return placed


def editor_collisions(tmpl):
    """TAMPER's own placement rule (canvas_view: drag/drop validity): AABB of size_pixels must not overlap another
    island or cover a ship spawn, and must stay inside the playable area. Vanilla templates pass it by design;
    the plain 512-tile frame test of zusatzinsel.check_layout does not (vanilla XL/L frames overlap by up to 80 tiles)."""
    bad = []
    x1, y1, x2, y2 = tmpl.playable_area
    for e in tmpl.islands:
        sz = e.size_pixels
        px, py = e.position
        if (tmpl.islands_overlap_or_too_close((px, py), sz, size_str=e.size, exclude_eid=e._eid)
                or tmpl.island_covers_spawn((px, py), sz)
                or not (x1 <= px and y1 <= py and px + sz <= x2 and py + sz <= y2)):
            bad.append([e.size, list(e.position), e.map_file_path])
    return bad


def _og_xl_envelope():
    """Union of the land bounding boxes (height > 0 m, a7m tile frame) of the Latium pool islands XL01-04 - the land
    the game itself may put on an XL place. Measured from the OG cache (work/og-cache, ogdata)."""
    import numpy as np
    box = None
    for n in range(1, 5):
        f = BASE / f'work/og-cache/roman_island_extralarge_0{n}.npz'
        if not f.is_file():
            return None
        h = np.load(f)['h'][:-1:2, :-1:2]
        ys, xs = np.nonzero(h > 0)
        b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
    return box


def land_fit(seed):
    """How far the generated island's land (height > 0 m) reaches beyond the OG XL envelope, in tiles (0 = fits
    wherever an OG XL island fits). Source: work/gen3/s<seed>/build/layers.npz (hc) written by the generator build."""
    import numpy as np
    env = _og_xl_envelope()
    f = _a1_build(seed, 'layers.npz') if A1 else BASE / f'work/gen3/s{seed:03d}/build/layers.npz'
    if env is None or not f.is_file():
        return dict(seed=seed, overhang=None, note='no height data')
    ys, xs = np.nonzero(np.load(f)['hc'] > 0)
    b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    over = max(env[0] - b[0], env[1] - b[1], b[2] - env[2], b[3] - env[3], 0)
    return dict(seed=seed, land_bbox=b, og_xl_envelope=env, overhang=int(over))


def _geometry(tmpl):
    return sorted((e.element_type == 2, e.size if e.element_type != 2 else '-', tuple(e.position)) for e in tmpl.elements)


def check_template(T, tmpl, expected_paths, base):
    """Expected fixed islands, and the geometry (size + position of every element, spawns, map size, playable area) is
    exactly the game template's: only random XL places became fixed, so no spacing changes. TAMPER's drag/drop rule
    is reported for information - the vanilla templates themselves break it (XL/L frames overlap by a few tiles)."""
    ref, _ = load_vanilla(T, tmpl.region, base)
    fixed = sorted(e.map_file_path for e in tmpl.islands if e.is_fixed)
    assert fixed == sorted(expected_paths), (fixed, expected_paths)
    same = (_geometry(tmpl) == _geometry(ref) and tuple(tmpl.size) == tuple(ref.size)
            and tuple(tmpl.playable_area) == tuple(ref.playable_area))
    assert same, (tmpl.region, 'geometry differs from', base)
    bad, ref_bad = editor_collisions(tmpl), editor_collisions(ref)
    assert len(bad) == len(ref_bad), (bad, ref_bad)
    return dict(elements=len(tmpl.elements), fixed=fixed, geometry_equals_game_template=same,
                editor_rule_flags=len(bad), editor_rule_flags_game_template=len(ref_bad),
                ship_spawns=len(tmpl.ship_spawns))


# ---------------------------------------------------------------------------------------------- (a) island export

LIESMICH_ISLAND = """# {stem} fuer den TAMPER-Editor (Seed {seed})

Generierte Latium-XL-Insel, GUID {guid}, Datei `{path}`.
Generated Latium XL island for Taludas' map editor TAMPER (English below).

## Inhalt
- `{mod_folder}/` und `{zip}`: die Insel-Mod (eigenes RandomIsland-Asset, ersetzt keine OG-Insel). Sie muss im Spiel
  installiert sein, sonst findet eine Karte die Insel nicht.
- `TAMPER/{asset_file}`: der Eintrag fuer die Inselliste von TAMPER; `TAMPER/{thumb}`: Vorschaubild.
- `{vorlage}`: TAMPER-Vorlage (Latium, Spiel-Layout `{base}`), die Insel ist schon auf einen XL-Starterplatz gesetzt.
- `In TAMPER registrieren.cmd` / `Aus TAMPER entfernen.cmd`.

## In TAMPER einsetzen
1. TAMPER einmal mit *File -> Import from Game* eingerichtet haben (legt `%APPDATA%\\Anno117MapEditor\\extracted` an).
2. `In TAMPER registrieren.cmd` ausfuehren (= `python tamper_bridge.py register {seed}`). Das traegt die Insel in
   TAMPERs Inselliste ein; vorher wird `assets.xml` nach `...\\export\\inselgenerator-backup\\` kopiert. Nach einem neuen
   *Import from Game* den Schritt wiederholen.
3. TAMPER (neu) starten -> *Place Custom Island...* -> Filter `{name}` -> Place. Groesse ExtraLarge, Typ im
   Eigenschaften-Dialog auf *Starter* stellen, wenn sie ein Startplatz sein soll.
   Alternativ `{vorlage}` ueber *File -> Open XML* in den Latium-Tab laden.
4. Karte wie gewohnt als Mod exportieren. Die Karten-Mod braucht die Insel-Mod: in deren `modinfo.json` unter
   `Dependencies.Require` und `LoadAfter` `"{mod_id}"` eintragen (macht `python tamper_bridge.py template ...` automatisch).

## English
Run `In TAMPER registrieren.cmd` once (adds the island to TAMPER's island picker, backup of assets.xml first), restart
TAMPER, *Place Custom Island...*, search `{name}`. Install `{mod_folder}` in the game and list `{mod_id}` as
Require/LoadAfter dependency of your map mod. Or open `{vorlage}` via *File -> Open XML*.

TAMPER: Copyright (c) 2026 Taludas, MIT License. Diese Dateien enthalten keinen TAMPER-Code; die Vorlage wurde mit
TAMPERs eigenem XML-Schreiber erzeugt.
"""


def export_island(seed, base='corners_01'):
    mod, isl = island_mod(seed)
    asset_xml, info = pool_asset(mod)
    dest = OUT / f'Insel Seed-{seed:03d}'
    _move_aside(dest)
    (dest / 'TAMPER').mkdir(parents=True)
    shutil.copytree(mod, dest / mod.name)
    zips = sorted(mod.parent.glob('*.zip'))
    if zips:
        shutil.copy2(zips[0], dest / zips[0].name)
    asset_file = f'RandomIsland-{isl["stem"]}.xml'
    (dest / 'TAMPER' / asset_file).write_text(
        f'<!-- TAMPER island picker entry, inserted by "python tamper_bridge.py register {seed}" -->\n{asset_xml}\n',
        encoding='utf-8')
    thumb = isl['stem'].replace('roman_island_', '') + '.jpg'
    thumbnail(seed, dest / 'TAMPER' / thumb)
    vorlage = f'TAMPER-Vorlage Latium Seed-{seed:03d}.xml'
    with _Tamper() as T:
        lat, src = load_vanilla(T, 'Latium', base)
        placed = place(lat, [isl])
        check_template(T, lat, [isl['path']], base)
        T.app._resolve_and_save_xml(lat, str(dest / vorlage))
    for name, cmd in (('In TAMPER registrieren.cmd', 'register'), ('Aus TAMPER entfernen.cmd', 'unregister')):
        (dest / name).write_text('@echo off\r\ncd /d "%~dp0..\\.."\r\n'
                                 f'python tamper_bridge.py {cmd} {seed}\r\npause\r\n', encoding='ascii')
    (dest / 'LIESMICH.md').write_text(LIESMICH_ISLAND.format(
        seed=seed, stem=isl['stem'], guid=info['guid'], path=isl['path'], mod_folder=mod.name,
        zip=zips[0].name if zips else '-', asset_file=asset_file, thumb=thumb, vorlage=vorlage, base=src,
        name=info['name'], mod_id=isl['mod_id']), encoding='utf-8')
    meta = dict(kind='island', seed=seed, island=isl, asset=info, base=base, template_source=src, placed=placed,
                land_fit=land_fit(seed),
                files=dict(mod=mod.name, asset=asset_file, thumbnail=thumb, vorlage=vorlage))
    (dest / 'tamper-export.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    report = check_island_export(dest)
    print(json.dumps(report, indent=2), flush=True)
    return dest, report


def check_island_export(dest):
    """Offline proof: the picker entry works with TAMPER's own registry (on a COPY of TAMPER's assets.xml), the template
    XML loads back in TAMPER with the island fixed, the island mod contains the referenced file."""
    dest = Path(dest).resolve()
    meta = json.loads((dest / 'tamper-export.json').read_text(encoding='utf-8'))
    seed, isl = meta['seed'], meta['island']
    mod = dest / meta['files']['mod']
    rep = {'island_file_in_mod': (mod / isl['path']).is_file()}
    copy = WORK / 'registry-test' / 'assets.xml'
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TAMPER_ASSETS, copy)
    ui = WORK / 'registry-test' / 'ui' / 'roman'                      # stands in for TAMPER's data/ui/islands/roman
    ui.mkdir(parents=True, exist_ok=True)
    reg = register([seed], assets=copy, ui_dir=ui)
    entry = reg['picker'].get(isl['stem'])
    rep['picker_thumbnail_resolved'] = bool(entry and entry['image'] and Path(entry['image']).is_file())
    rep['picker_entry_on_copy'] = entry
    rep['picker_ok'] = bool(entry and entry['size'] == 'ExtraLarge' and entry['region'] == 'Latium'
                            and entry['file_path'] == isl['path'] and entry['in_latium_xl_list'])
    again = register([seed], assets=copy, ui_dir=None)                 # idempotent: still exactly one entry
    rep['register_idempotent'] = copy.read_text(encoding='utf-8').count(f'<!-- {MARK}:{isl["stem"]} -->') == 1 and \
        again['picker'].get(isl['stem']) is not None
    unreg = unregister([seed], assets=copy)
    rep['unregister_restores_original'] = copy.read_bytes() == TAMPER_ASSETS.read_bytes() and unreg['removed'] == [isl['stem']]
    with _Tamper() as T:
        tmpl = T.xml_io.load_xml(str(dest / meta['files']['vorlage']), region='Latium')
        rep['vorlage'] = check_template(T, tmpl, [isl['path']], meta['base'])
    rep['thumbnail'] = (dest / 'TAMPER' / meta['files']['thumbnail']).is_file()
    rep['all_checks_passed'] = bool(rep['island_file_in_mod'] and rep['picker_ok'] and rep['register_idempotent']
                                    and rep['picker_thumbnail_resolved']
                                    and rep['unregister_restores_original'] and rep['thumbnail'])
    rep['live_editor_tested'] = False
    rep['live_game_tested'] = False
    (dest / 'Pruefbericht.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    assert rep['all_checks_passed'], rep
    return rep


# ---------------------------------------------------------------------------------------------- (b) template export

def _game_guids():
    return set(int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', TAMPER_ASSETS.read_text(encoding='utf-8')))


def export_template(seeds, base='corners_01', name=None, guid=None, max_overhang=MAX_OVERHANG):
    """Load a game template, set the generated islands FIXED on its random XL starter places (MapFilePath, as in the
    Sinus Viridis worlds 1.6-1.12), export through TAMPER's build_mod_zip and bundle map mod + island mods."""
    seeds = list(seeds)
    fits = [land_fit(s) for s in seeds]
    wide = [f for f in fits if f['overhang'] is None or f['overhang'] > max_overhang]
    assert not wide, (f'land reaches more than {max_overhang} tiles beyond the OG XL envelope - would crowd the '
                      f'neighbours of a vanilla XL place: {wide} (override: --max-overhang N)')
    mods = [island_mod(s) for s in seeds]
    isls = [i for _, i in mods]
    slug = 'inselgenerator-' + '-'.join(f'{s:03d}' for s in seeds)
    display = name or ('Inselgenerator ' + ' + '.join(f'Seed {s}' for s in seeds))
    if guid is None:
        guid = TEMPLATE_GUID0 + 10 * (zlib.crc32(slug.encode()) % 1000)     # only depends on the seeds (rule 1)
    used = _game_guids() | {i['guid'] for i in isls}
    clash = [g for g in range(guid, guid + 7) if g in used]
    assert not clash, f'template GUIDs {clash} already used'
    desc_en = (f'Latium map ({base} layout) with generated XL islands fixed on the starter places: '
               + ', '.join(f'seed {s} ({i["stem"]})' for s, i in zip(seeds, isls))
               + '. Needs the bundled island mods. ' + ATTRIBUTION)
    desc_de = (f'Latium-Karte (Layout {base}) mit generierten XL-Inseln fest auf den Starterplaetzen: '
               + ', '.join(f'Seed {s} ({i["stem"]})' for s, i in zip(seeds, isls))
               + '. Braucht die mitgelieferten Insel-Mods. Karte mit TAMPER von Taludas erstellt (MIT-Lizenz).')
    dest = OUT / f'Karte {"-".join(f"{s:03d}" for s in seeds)}'
    _move_aside(dest)
    dest.mkdir(parents=True)
    with _Tamper() as T:
        lat, lat_src = load_vanilla(T, 'Latium', base)
        alb, alb_src = load_vanilla(T, 'Albion', base)
        placed = place(lat, isls)
        layout = {'Latium': check_template(T, lat, [i['path'] for i in isls], base),
                  'Albion': check_template(T, alb, [], base)}
        with TemporaryDirectory(prefix='tamper-bridge-') as tmp:
            zpath = Path(tmp) / 'map.zip'
            T.mod_exporter.build_mod_zip([lat, alb], slug, display, desc_en, guid, str(zpath), T.app,
                                         debug_xml=True, progress=lambda v: print('  TAMPER:', v, flush=True))
            with ZipFile(zpath) as archive:
                archive.extractall(Path(tmp) / 'map')
            source = next((Path(tmp) / 'map').iterdir())
            shutil.copytree(source, dest / source.name)
            shutil.copytree(Path(tmp) / 'map_debug_xml', dest / 'TAMPER-Projekt')
        map_mod = dest / source.name
        shutil.copy2(Z.EDITOR / 'LICENSE', map_mod / 'LICENSE-TAMPER.txt')
    info = json.loads((map_mod / 'modinfo.json').read_text(encoding='utf-8'))
    info['Version'] = VERSION
    info['Dependencies']['Require'] = [i['mod_id'] for i in isls]
    info['Dependencies']['LoadAfter'] = [i['mod_id'] for i in isls]
    info['Description']['English'] = desc_en
    info['Description']['German'] = desc_de
    info['CreatorName'] = 'Anno 117 Inselgenerator (built with TAMPER by Taludas)'
    (map_mod / 'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for mod, _ in mods:
        shutil.copytree(mod, dest / mod.name)
    meta = dict(kind='template', seeds=seeds, slug=slug, display=display, guid=guid, guids=list(range(guid, guid + 7)),
                base_name=base, base={'Latium': lat_src, 'Albion': alb_src}, placed=placed, land_fit=fits, layout=layout, map_mod=map_mod.name,
                island_mods=[m.name for m, _ in mods], islands=isls)
    (dest / 'tamper-export.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    report = check_template_export(dest)
    zname = f'{slug}-Modpaket.zip'
    with ZipFile(dest / (zname + '.building'), 'w', ZIP_DEFLATED, compresslevel=3) as archive:
        for folder in [map_mod] + [dest / m.name for m, _ in mods]:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(dest))
    with ZipFile(dest / (zname + '.building')) as archive:
        assert archive.testzip() is None
    os.replace(dest / (zname + '.building'), dest / zname)
    report['zip'] = zname
    report['zip_bytes'] = (dest / zname).stat().st_size
    (dest / 'Pruefbericht.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (dest / 'LIESMICH.md').write_text(_liesmich_template(meta, zname), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return dest, report


def _liesmich_template(meta, zname):
    rows = '\n'.join(f'| Seed {s} | `{i["stem"]}` | {i["guid"]} | {p["position"]} | `{i["mod_id"]}` |'
                     for s, i, p in zip(meta['seeds'], meta['islands'], meta['placed']))
    return f"""# {meta['display']} - automatisch erzeugte TAMPER-Karte

Erzeugt mit `python tamper_bridge.py template {','.join(str(s) for s in meta['seeds'])}`: Spielvorlage
`{meta['base']['Latium']}` geladen, die generierten Inseln fest auf die zufaelligen XL-Starterplaetze gesetzt und mit
TAMPERs eigenem Exporter (`mod_exporter.build_mod_zip`, leicht/mittel/schwer) als Mod gebaut. Albion = `{meta['base']['Albion']}` unveraendert.

| Insel | Stamm | GUID | Platz (TAMPER-Koordinaten) | Insel-Mod |
|---|---|---|---|---|
{rows}

## Installation
`{zname}` in den Mod-Ordner entpacken (`Dokumente\\Anno 117 - Pax Romana\\mods`): das ergibt `{meta['map_mod']}` und
{len(meta['island_mods'])} Insel-Mods. Die Karten-Mod verlangt die Insel-Mods (`Require` + `LoadAfter`). Vorhandene
gleichnamige Ordner vorher verschieben, nicht loeschen. Neues Spiel, Latium-Kartentyp der Karten-Mod waehlen.

## Weiter bearbeiten
`TAMPER-Projekt/*.xml` sind die Vorlagen vor der Kompression - in TAMPER ueber *File -> Open XML* oeffnen, Inseln
verschieben und neu exportieren (vorher die Inseln mit `python tamper_bridge.py register <seeds>` in TAMPERs Inselliste
eintragen, sonst ersetzt der Eigenschaften-Dialog den Pfad).

Template-GUIDs {meta['guids'][0]}-{meta['guids'][-1]}. TAMPER: Copyright (c) 2026 Taludas, MIT-Lizenz
(`LICENSE-TAMPER.txt` in der Karten-Mod).
"""


def check_template_export(dest):
    """Offline proof: decode every exported .a7tinfo with FileDBReader, load it with TAMPER's xml_io, check fixed
    islands/paths/layout, that every MapFilePath exists in a bundled island mod, modinfo dependencies, GUIDs."""
    dest = Path(dest).resolve()
    meta = json.loads((dest / 'tamper-export.json').read_text(encoding='utf-8'))
    map_mod = dest / meta['map_mod']
    paths = [i['path'] for i in meta['islands']]
    rep = {'a7tinfo': {}}
    with _Tamper() as T, TemporaryDirectory(prefix='tamper-bridge-check-') as tmp:
        for binary in sorted(map_mod.rglob('*.a7tinfo')):
            xml = Path(tmp) / (binary.stem + '.xml')
            T.fdb.decompress(str(binary), output_path=str(xml))
            region = 'Latium' if '_latium_' in binary.stem else 'Albion'
            tmpl = T.xml_io.load_xml(str(xml), region=region)
            rep['a7tinfo'][binary.stem] = check_template(T, tmpl, paths if region == 'Latium' else [],
                                                         meta['base_name'])
            for side in ('.a7t', '.a7te'):
                assert binary.with_suffix(side).is_file(), binary.with_suffix(side)
    rep['latium_files'] = sum('_latium_' in k for k in rep['a7tinfo'])
    rep['albion_files'] = len(rep['a7tinfo']) - rep['latium_files']
    rep['paths_in_island_mods'] = {p: any((dest / m / p).is_file() for m in meta['island_mods']) for p in paths}
    info = json.loads((map_mod / 'modinfo.json').read_text(encoding='utf-8'))
    ids = [i['mod_id'] for i in meta['islands']]
    rep['modinfo'] = dict(ModID=info['ModID'], Require=info['Dependencies']['Require'],
                          LoadAfter=info['Dependencies']['LoadAfter'])
    island_ids = [json.loads((dest / m / 'modinfo.json').read_text(encoding='utf-8'))['ModID'] for m in meta['island_mods']]
    assets = (map_mod / 'data/base/config/export/assets.xml').read_text(encoding='utf-8')
    map_guids = sorted(set(int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', assets)))
    rep['map_guids'] = map_guids
    rep['map_guids_in_reserved_block'] = all(g in meta['guids'] for g in map_guids)
    rep['map_guids_free_in_game'] = not (set(map_guids) & _game_guids())
    rep['license_tamper'] = (map_mod / 'LICENSE-TAMPER.txt').is_file()
    rep['no_game_paths_in_map_mod'] = not any('/data/base/provinces/' in p.relative_to(map_mod).as_posix()
                                              for p in map_mod.rglob('*') if p.is_file())
    ok = (rep['latium_files'] == 3 and rep['albion_files'] == 3
          and all(v['fixed'] == sorted(paths) for k, v in rep['a7tinfo'].items() if '_latium_' in k)
          and all(rep['paths_in_island_mods'].values())
          and sorted(rep['modinfo']['Require']) == sorted(ids) == sorted(island_ids)
          and rep['modinfo']['LoadAfter'] == rep['modinfo']['Require']
          and rep['map_guids_in_reserved_block'] and rep['map_guids_free_in_game'] and rep['license_tamper']
          and rep['no_game_paths_in_map_mod'])
    rep['all_checks_passed'] = bool(ok)
    rep['live_game_tested'] = False
    (dest / 'Pruefbericht.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    assert ok, rep
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def _opt(argv, key, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    cmd, arg = argv[0], argv[1]
    if cmd == 'island':
        export_island(int(arg), base=_opt(argv, '--base', 'corners_01'))
    elif cmd == 'register':
        ui = None if '--no-ui' in argv else _opt(argv, '--ui', TAMPER_UI)
        print(json.dumps(register(_seeds(arg), assets=_opt(argv, '--assets', TAMPER_ASSETS), ui_dir=ui), indent=2))
    elif cmd == 'unregister':
        print(json.dumps(unregister(_seeds(arg), assets=_opt(argv, '--assets', TAMPER_ASSETS)), indent=2))
    elif cmd == 'template':
        g = _opt(argv, '--guid')
        export_template(_seeds(arg), base=_opt(argv, '--base', 'corners_01'), name=_opt(argv, '--name'),
                        guid=int(g) if g else None, max_overhang=int(_opt(argv, '--max-overhang', MAX_OVERHANG)))
    elif cmd == 'fit':
        print(json.dumps([land_fit(s) for s in _seeds(arg)], indent=2))
    elif cmd == 'check':
        dest = Path(arg).resolve()
        kind = json.loads((dest / 'tamper-export.json').read_text(encoding='utf-8'))['kind']
        rep = check_island_export(dest) if kind == 'island' else check_template_export(dest)
        print(json.dumps(rep, indent=2))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
