"""R13/R13b debug test mode: a separate test world or a debug retrofit for a whole generated map + a separate debug mod.

    python debug_testmodus.py testworld XL-0145,L-0086,VM-0587 [--kontore XL-0145,L-0086|start] [--no-build]
                     -> Generator Seeds/Debug-Testwelt-xl145-l86-vm587/ (map mod, debug mod, island mods, ZIP)
                     island IDs of every class: XL, L, M, S, VM, VS, K (continent, never the first = start island),
                     current generator state from the karte_r5 cache (built when missing); G3-9 = old generator_v3 XL;
                     a bare number is XL (145 = XL-0145).  Island 1 = start, Kontors on all (or --kontore subset).
    python debug_testmodus.py karte "Generator Karten/Karte-001-DLC" [--kontore ...]
                     -> Generator Karten/Karte-001-DLC-Debug/ (separate debug mod; the map package stays unchanged)
    python karte_r5.py karte <seed> [--dlc] --debug [--kontore ...]   same, right after building the map
    python debug_testmodus.py check "<debug folder>"  offline checks again (world or map debug)
    python debug_testmodus.py refresh "Generator Seeds/Debug-Testwelt-xl145-l261-l86"
                     D1: rebuild only the debug mod (current Lua script) of an existing debug test world; map and
                     island mods stay byte-identical (checked), old debug mod -> work/r13/old/
    python debug_testmodus.py selftest XL-0145,L-0086 [--no-start-kontor]   Lua logic test without a package
    python debug_testmodus.py unlocks                 unlock set (statistics) from the game's assets.xml
    python generator_v3.py testworld 9 --debug       old generator_v3 XL seeds (G3-009), as in R13

What the debug world does (evidence: reports/generator/r13-debug.md):
  1. Start   - TAMPER map (Latium, 2304 layout of zusatzinsel.pool_test_templates): the first generated island is
               FIXED on an XL place and is the ONLY Starter element, so the game's start (StartWithKontor = Standard,
               start ship) lands there; the ship spawn sits in the channel in front of it.  SK: the game spawns the
               start Kontor at the start island's Coastline_StartCoast, so island 1 is the largest island WITH one
               (generated XL / VS have none; check_start_coast gates it, SK_OFF=1 = old order).  D1: the Lua script does
               NOT move the camera (camera=False) and runs its setup once per session (latched world detection).
  2. Kontor  - every generated island gets the IslandLabel GEN_DEBUG_nn.  D1b: NO Lua build call - no mod and no
               game script calls BuildMode:SetBuildModeScript/SetBuildMode/ProcessMouseEvent, so the signature is
               not guessed (check_lua_evidence fails on any unproven build call).  Island 1 gets the game's own start
               Kontor; the other islands are claimed by hand at the Kontor spot computed offline from the island's
               own files (harbour bay, 6x6 pad, quay water, open sea; Testplan), free with IgnoreBuildingCosts.  The
               script reports the ownership per island camera-free and logs the engine's cheat names for research.
  3. Money   - Lua: meta storage money (1010017) kept at 1e9 and every construction material (all <Cost>
               ingredients of the game except money) kept at warehouse capacity in all player areas.
  4. Unlocks - assets.xml ModOps: every constructible Roman building (and locked build-menu category) gets
               Locked/DefaultLockedState 0 (the game's own "unlocked from start" value); the Lua script also calls
               Unlock:UnlockNet for the same GUIDs and falls back to GlobalCheats:ToggleUnlockAllForHumans when the
               aqueduct basin is still locked.
The island mods stay unchanged (Require); nothing is installed, no save game is touched.  Interface for the GUI
(R8): build_debug_world(ids, ...) and build_map_debug(package, ...) -> dict (see reports/generator/r13b-debug-karten.md).
"""
import json
import math
import os
import re
import shutil
import sys
import time
import zlib
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import ogdata                                   # path setup (python-packages, native_io, TAMPER) - first
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, maximum_filter

BASE = Path(__file__).resolve().parent
SEEDS_OUT = BASE / 'Generator Seeds'
WORK = BASE / 'work/r13'
GAME_CACHE = BASE / 'work/gen1/game'                      # read-only copies from the game archives
VERSION = '1.3.0'                                        # R13b: all classes, map debug; D1: latch; D1b: no build call
N = 512                                                   # XL island grid (tiles)
LABEL = 'GEN_DEBUG_{:02d}'
TEMPLATE_GUID0 = 1947894000                               # same free block and rule as tamper_bridge (R7)
KONTOR_GUID = 3402                                        # HarborWarehouse "Harbor Warehouse Roman 01" (specialguids LatiumKontor1)
MONEY_GUID = 1010017                                      # "Money" (meta storage, as in Ubisoft's infinite-money example)
PROBE_GUID = 19691                                        # "Aqueduct Roman Basin" - unlock probe
SHIP_SPAWN = (704, 352)                                   # channel east of the first XL place (128,128)-(640,640)
DEFAULTS = dict(money=1_000_000_000, materials=True, unlock_assets=True, unlock_lua=True, kontors=False, camera=False,
                ignore_building_costs=True, unlock_all_fallback=True, setup_minutes=20, regions=('Roman',),
                cheat_names=False, allow_gate_fail=False, start_largest=True)      # N2 allow_gate_fail: debug look at a gate-FAIL island; D1: camera trip off; D1b: Kontor = status/guidance only, cheat names logged
CHEAT_KEYS = ('kontor', 'warehouse', 'island', 'area', 'owner', 'claim', 'take', 'spawn', 'build', 'settle',
              'participant', 'object')                    # D1b: cheat names worth a look (logged, never triggered)
DIR8 = ('MaxX', 'MaxX_MaxZ', 'MaxZ', 'MinX_MaxZ', 'MinX', 'MinX_MinZ', 'MinZ', 'MaxX_MinZ')   # rdsdk.Direction8


def _say(progress, text):
    print(text, flush=True)
    if progress:
        progress(text)


def _move_aside(path):
    """Rule 6: never delete - an existing output folder is moved to work/r13/old/."""
    path = Path(path)
    if path.exists():
        old = WORK / 'old'
        old.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(old / f'{path.name} {time.strftime("%Y%m%d-%H%M%S")}'))


# ============================================================================================ game data (read only)

def game_xml(name):
    """assets.xml / templates.xml / properties.xml of the installed game (config.rda), extracted once (read only)."""
    import rda_read
    target = GAME_CACHE / f'data/base/config/export/{name}'
    if not target.is_file():
        rda_read.extract(rda_read.GAME / 'config.rda', r'data/base/config/export/%s$' % re.escape(name), GAME_CACHE)
    return target


class Assets:
    """Effective property values of game assets: asset -> BaseAssetGUID chain -> template -> properties.xml."""

    def __init__(self):
        self.root = ET.parse(game_xml('assets.xml')).getroot()
        self.by_guid = {}
        for a in self.root.iter('Asset'):
            g = a.findtext('Values/Standard/GUID')
            if g:
                self.by_guid[int(g)] = a
        self.templates = {}
        for t in ET.parse(game_xml('templates.xml')).getroot().iter('Template'):
            name, props = t.findtext('Name'), t.find('Properties')
            if name and props is not None:
                self.templates[name] = props
        default = ET.parse(game_xml('properties.xml')).getroot().find('.//Locked/DefaultLockedState')
        self.locked_default = default.text if default is not None else '1'

    def base(self, a):
        g = a.findtext('BaseAssetGUID')
        return self.by_guid.get(int(g)) if g else None

    def template(self, a):
        seen = 0
        while a is not None and seen < 20:
            t = a.findtext('Template')
            if t:
                return t
            a, seen = self.base(a), seen + 1
        return None

    def value(self, a, path):
        """First hit of Values/<path> along the base chain, then in the template's Properties."""
        cur, seen = a, 0
        while cur is not None and seen < 20:
            hit = cur.find('Values/' + path)
            if hit is not None:
                return hit
            cur, seen = self.base(cur), seen + 1
        props = self.templates.get(self.template(a))
        return props.find(path) if props is not None else None

    def has(self, a, prop):
        return self.value(a, prop) is not None

    def locked(self, a):
        if not self.has(a, 'Locked'):
            return False                                   # no Locked property -> always available
        cur, seen = a, 0
        while cur is not None and seen < 20:
            s = cur.findtext('Values/Locked/DefaultLockedState')
            if s is not None:
                return s.strip() != '0'
            cur, seen = self.base(cur), seen + 1
        props = self.templates.get(self.template(a))
        s = props.findtext('Locked/DefaultLockedState') if props is not None else None
        return (s if s is not None else self.locked_default).strip() != '0'


# never unlocked: purchase / reward / edition content (cosmetic DLC, Hall of Fame, Ubisoft Connect, editions, Twitch),
# DLC-trigger content, campaign/story objects, deprecated or NPC/pirate objects, other regions' build menus
EXCLUDE_NAME = re.compile(r'^(HoF|Connect|BuildersEdition|DayOne|Twitch)\b|^c?DLC\d*|Campaign|DEPRECATED|\(TBD\)'
                          r'|Pirate|Placeholder|Celtic|Egyptian|Greco|Isis|Sobek|Thoth', re.I)
EXCLUDE_TEMPLATES = {'HarborNPCBuilding', 'DEPRECATEDProvinceStoryRuin'}


def dlc_unlocks(A):
    """GUIDs (pools expanded) unlocked by triggers that test ConditionIsDLCActive - paid content stays untouched."""
    pool = {g: [int(x.text) for x in a.iter('Asset') if x.text and x.text.isdigit()]
            for g, a in A.by_guid.items() if A.template(a) == 'AssetPool'}

    def expand(g, seen):
        if g not in seen:
            seen.add(g)
            for m in pool.get(g, ()):
                expand(m, seen)
        return seen
    out = set()
    for a in A.by_guid.values():
        acts = list(a.iter('ActionUnlockAsset'))
        if acts and a.find('.//ConditionIsDLCActive') is not None:
            for act in acts:
                for x in act.iter('Asset'):
                    if x.text and x.text.isdigit():
                        expand(int(x.text), out)
    return out


def unlock_set(regions=('Roman',), assets=None):
    """GUIDs the debug mod unlocks: every constructible building (Building + Constructable + Locked, default locked)
    whose AssociatedRegions name one of `regions` (or none), plus the locked build-menu categories - without
    purchase/reward/DLC/campaign content (EXCLUDE_NAME, EXCLUDE_TEMPLATES, dlc_unlocks)."""
    A = assets or Assets()
    dlc = dlc_unlocks(A)
    rows = []
    for guid, a in sorted(A.by_guid.items()):
        t = A.template(a)
        name = a.findtext('Values/Standard/Name') or ''
        if not A.locked(a) or guid in dlc or t in EXCLUDE_TEMPLATES or EXCLUDE_NAME.search(name):
            continue
        if t == 'ConstructionCategory':
            rows.append(dict(guid=guid, template=t, name=name, kind='category'))
            continue
        if not (A.has(a, 'Building') and A.has(a, 'Constructable')):
            continue
        reg = A.value(a, 'Building/AssociatedRegions')
        reg = set((reg.text or '').split(';')) if reg is not None and reg.text else set()
        if regions and reg and not reg & set(regions):
            continue
        rows.append(dict(guid=guid, template=t, name=name, kind='building', regions=sorted(reg)))
    return rows


def construction_materials(assets=None):
    """Every <Cost> ingredient of the game except money, most used first (own list, derived from assets.xml)."""
    A = assets or Assets()
    count = {}
    for costs in A.root.iter('Costs'):
        for ing in costs.iter('Ingredient'):
            g = int(ing.text)
            if g != MONEY_GUID:
                count[g] = count.get(g, 0) + 1
    return [g for g, _ in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))]


def unlock_modops(rows, assets=None):
    """assets.xml of the debug mod: Locked/DefaultLockedState -> 0 (replace an existing Locked node with a copy that
    keeps its other children, or add one to /Values).  Classic Type/Path syntax as in TAMPER's working map mods."""
    A = assets or Assets()
    lines = ['<ModOps>',
             '  <!-- Generator debug test mode (R13): constructible buildings + build-menu categories unlocked from the',
             '       start (Locked/DefaultLockedState = 0, the game\'s own value for assets available from the start).',
             '       Generated from the installed game\'s assets.xml; contains no game assets. -->']
    ops = []
    for r in rows:
        a = A.by_guid[r['guid']]
        own = a.find('Values/Locked')
        if own is not None:
            node = deepcopy(own)
            node.tail = None
            st = node.find('DefaultLockedState')
            if st is None:
                st = ET.SubElement(node, 'DefaultLockedState')
            st.text = '0'
            body = ET.tostring(node, encoding='unicode').strip()
            ops.append(('replace', r['guid']))
            lines.append(f'  <ModOp Type="replace" GUID="{r["guid"]}" Path="/Values/Locked">{body}</ModOp>'
                         f'<!-- {_xml_comment(r["name"])} -->')
        else:
            ops.append(('add', r['guid']))
            lines.append(f'  <ModOp Type="add" GUID="{r["guid"]}" Path="/Values"><Locked><DefaultLockedState>0'
                         f'</DefaultLockedState></Locked></ModOp><!-- {_xml_comment(r["name"])} -->')
    lines.append('</ModOps>')
    return '\n'.join(lines) + '\n', ops


def _xml_comment(text):
    return (text or '').replace('--', '- -')


def simulate_modops(xml_text, assets=None):
    """Apply the generated ModOps to copies of the game assets (offline) and report the effective lock state."""
    A = assets or Assets()
    root = ET.fromstring(xml_text)
    changed, problems = {}, []
    for op in root.iter('ModOp'):
        guid = int(op.get('GUID'))
        a = deepcopy(A.by_guid[guid])
        values = a.find('Values')
        content = list(op)
        if op.get('Type') == 'replace':
            old = values.find('Locked')
            if old is None:
                problems.append((guid, 'replace target missing'))
                continue
            idx = list(values).index(old)
            values.remove(old)
            for k, c in enumerate(content):
                values.insert(idx + k, deepcopy(c))
        elif op.get('Type') == 'add':
            if values.find('Locked') is not None:
                problems.append((guid, 'add would duplicate Locked'))
            for c in content:
                values.append(deepcopy(c))
        else:
            problems.append((guid, 'unknown type ' + str(op.get('Type'))))
        changed[guid] = a
    still = []
    for guid, a in changed.items():
        A.by_guid[guid], keep = a, A.by_guid[guid]
        try:
            if A.locked(a):
                still.append(guid)
        finally:
            A.by_guid[guid] = keep
    return dict(modops=len(changed), problems=problems, still_locked_after=still)


# ============================================================================================ Kontor spots (offline)

def island_mod(seed):
    import tamper_bridge as TB
    return TB.island_mod(seed, a1=False)                # legacy generator_v3 XL: published island mod (G3-nnn)


# ============================================================================================ island IDs (R13b)
ID_RE = re.compile(r'(G3|XL|VM|VS|L|M|S|K)?-?0*(\d+)')


def parse_id(spec):
    """'XL-0145', 'xl145', 'K-66', 'VM-0587' -> (class, seed).  A bare number is an XL island of the CURRENT generator
    (stadtkern_r3b r3b.2, like the map islands); 'G3-9' addresses the old generator_v3 XL islands of R13."""
    if isinstance(spec, (int, np.integer)):
        return 'XL', int(spec)
    m = ID_RE.fullmatch(str(spec).strip().upper().replace('_', '-').replace(' ', ''))
    if not m:
        raise ValueError(f'unknown island ID {spec!r} (expected e.g. XL-0145, L-0086, M-0084, S-0074, VM-0587, '
                         f'VS-0132, K-0066 or G3-9)')
    return (m.group(1) or 'XL'), int(m.group(2))


def island_id(cls, seed):
    return f'G3-{seed:03d}' if cls == 'G3' else f'{cls}-{seed:04d}'


def parse_ids(spec):
    """'XL-0145,L-0086' or a list -> list of IDs; '9-13' (bare range) -> XL-0009 ... XL-0013."""
    if isinstance(spec, (list, tuple)):
        return [island_id(*parse_id(x)) for x in spec]
    out = []
    for part in str(spec).split(','):
        part = part.strip()
        if re.fullmatch(r'\d+-\d+', part):
            a, b = part.split('-')
            out += [island_id('XL', k) for k in range(int(a), int(b) + 1)]
        elif part:
            out.append(island_id(*parse_id(part)))
    return out


def island_source(spec, build=True, progress=None, allow_fail=False):
    """Island of any class with the CURRENT generator state, from the karte_r5 cache (work/r3b, work/r4, work/r5);
    not cached (or other generator version) -> built now in a child process (karte_r5.build_island, minutes).
    Returns the island definition (stem, path, ModID, mod folder, GUID) + gate.json + an export function."""
    cls, seed = parse_id(spec)
    iid = island_id(cls, seed)
    if cls == 'G3':
        mod, isl = island_mod(seed)
        return dict(isl, id=iid, cls='G3', seed=seed, size_class='XL', generator='generator_v3', reused=True,
                    gate=SEEDS_OUT / f'Seed-{seed:03d}' / 'gate.json', export=lambda dest, mod=mod: Path(mod))
    import karte_r5 as KR
    g = KR.cached(cls, seed)
    reused = g is not None
    if g is None:
        if not build:
            raise RuntimeError(f'{iid}: not in the cache and building is disabled')
        _say(progress, f'    {iid}: not in the cache (or older generator version) -> building now (several minutes)')
        row = KR.build_island(cls, seed)
        g = KR.cached(cls, seed)
        if g is None:
            raise RuntimeError(f'{iid}: build failed: {row.get("failed")}')
    waived = waived_sha = None
    if not g.get('passed'):
        # N2: allow_fail (debug test mode only, opt-in) keeps the last built attempt of a gate-FAIL island so it can be
        # looked at in the game; the failed rows go into the Pruefbericht (gate_waived), never silently.
        a7 = KR.build_src(cls, seed) / (KR.XL_STEM + '.a7m') if hasattr(KR, 'build_src') else None
        if not (allow_fail and a7 is not None and a7.is_file()):
            raise RuntimeError(f'{iid}: island did not pass its gate {g.get("failed")} - choose another seed')
        waived = list(g.get('failed') or ['?'])
        import hashlib                  # the failed build is pruned by cleanup_work after karte/pool runs: keep its hash
        waived_sha = hashlib.sha256(a7.read_bytes()).hexdigest()
        _say(progress, f'    {iid}: gate FAIL {waived} - kept for the debug look (allow_gate_fail)')
    import plateau_b3 as PB3            # B3: terraces XL / L, aqueduct reach every class but K (b3.7)
    b3 = ' + plateau_b3 '+PB3.VERSION
    gen = {'XL': 'stadtkern_r3b r3b.7'+b3, 'L': 'stadtkern_r3b r3b.7'+b3, 'M': 'stadtkern_r3b r3b.7'+b3,
           'S': f'karte_r5 SF {KR.SF_VERSION}'+b3, 'VM': 'vulkan_r4'+b3, 'VS': 'vulkan_r4'+b3, 'K': 'kontinent_r4'}[cls]
    if getattr(KR, 'a1_class', None) and KR.a1_class(cls):     # N2: XL / L (SM: M / S) from the A1 -> F3 pipeline
        import f1_export
        gen = f'konstrukt_a1 {g.get("a1")} ({f1_export.VERSION}, {g.get("k1")})'+b3
    if cls == 'K':
        import kontinent_r4 as KK
        info = dict(path=KK.path_of(seed), stem=KK.stem_of(seed), mod_id=f'inselgenerator-k-{seed:04d}',
                    mod_folder=f'[Island] Inselgenerator K-{seed:04d}', guid=None)
        export = lambda dest: KR.export_continent_mod(dest, seed)[0]
    else:
        info = KR.island_def(cls, seed)
        export = lambda dest, info=info: KR.export_island_mod(dest, info)
    return dict(info, id=iid, cls=cls, seed=seed, size_class=cls, generator=gen, reused=reused,
                gate=KR.work_dir(cls, seed) / ('gate.json'), export=export, gate_waived=waived, build_a7m_sha256=waived_sha)


def kontor_spots(seed, per_bay=1):
    """Legacy generator_v3 XL seed (R13): Kontor spots of the published island mod (Generator Seeds/Seed-NNN)."""
    mod, isl = island_mod(seed)
    res = kontor_spots_a7m(mod / isl['path'], gate_bays(SEEDS_OUT / f'Seed-{seed:03d}' / 'gate.json'), per_bay)
    return dict(res, seed=seed, stem=isl['stem'], path=isl['path'])


def gate_bays(gate_json):
    """Harbour bay centres (a7m tile frame) from a gate.json, [] if the file or the list is missing."""
    try:
        g = json.loads(Path(gate_json).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return [tuple(b['centre']) for b in (g.get('values', {}).get('kontor') or []) if b.get('centre')]


def kontor_spots_a7m(a7m, bays=(), per_bay=1, max_global=4, min_gap=64):
    """Kontor cursor positions in a7m tile coordinates for an island of ANY grid size (S 256 ... K 768): shore tile
    with a 6 x 6 dry pad (AreaID 8193, grade <= .25) behind it, 6 x 4 tiles of quay water (8193, 0..-4.5 m) in front
    and open sea 12 tiles out - same rule as generator_v3.kontor_sites, but returning the positions.
    With bay centres (gate.json): the best spot within 40 tiles of each bay.  Without bays (continent) or when no bay
    yields a spot: global scan of the whole shore, the best spots at least `min_gap` tiles apart (at most max_global).
    dir = Direction8 index of the outward normal (towards the sea).  pad/quay = share of good tiles (>= .9)."""
    import generator_v3 as G
    game, _ = G._load_a7m(a7m)
    gh, area, water, river = G.island_fields(game)
    n = area.shape[0]
    _, ocean = G.waterway(gh, water, area)
    hc = gh[1::2, 1::2]
    dry = hc > 0
    gz, gx = np.gradient(gh, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2]
    pad_ok = (area == 8193) & dry & (grade <= .25)
    quay_ok = (area == 8193) & ~dry & (hc >= -4.5)
    shore = dry & (edt(~dry) <= 1) & (area == 8193)
    sm = gf(ogdata.sd(dry), 2)
    vz, vx = np.gradient(sm)
    nrm = np.hypot(vz, vx) + 1e-9
    a = np.arange(-2.5, 3.0, 1.)
    dl, ds = np.arange(.5, 6.5, 1.), np.arange(1.5, 5.5, 1.)
    land_off = np.array([(d, s) for d in dl for s in a])
    sea_off = np.array([(d, s) for d in ds for s in a])

    def score(z, x):
        ux, uz = -vx[z, x] / nrm[z, x], -vz[z, x] / nrm[z, x]
        tx, tz = -uz, ux
        land = np.clip(np.c_[x + .5 - ux * land_off[:, 0] + tx * land_off[:, 1],
                             z + .5 - uz * land_off[:, 0] + tz * land_off[:, 1]].astype(int), 0, n - 1)
        sea = np.clip(np.c_[x + .5 + ux * sea_off[:, 0] + tx * sea_off[:, 1],
                            z + .5 + uz * sea_off[:, 0] + tz * sea_off[:, 1]].astype(int), 0, n - 1)
        lf, sf = pad_ok[land[:, 1], land[:, 0]].mean(), quay_ok[sea[:, 1], sea[:, 0]].mean()
        ax, az = int(np.clip(x + ux * 12, 0, n - 1)), int(np.clip(z + uz * 12, 0, n - 1))
        if lf >= .9 and sf >= .9 and ocean[az, ax]:
            return float(lf), float(sf), float(ux), float(uz)
        return None

    def spot(bay, x, z, sc, cand, centre, mode):
        lf, sf, ux, uz = sc
        d8 = int(round(math.atan2(uz, ux) / (math.pi / 4))) % 8
        return dict(bay=bay, x=x + .5, z=z + .5, y=round(max(float(hc[z, x]), 0.), 2), dir=d8, dir_name=DIR8[d8],
                    normal=[round(ux, 3), round(uz, 3)], pad=round(lf, 3), quay=round(sf, 3),
                    bay_centre=list(centre) if centre else None, candidates=cand, mode=mode,
                    dist_to_centre=round(math.hypot(x + .5 - centre[0], z + .5 - centre[1]), 1) if centre else None)

    zz_all, xx_all = np.nonzero(shore)
    spots = []
    bays = [b for b in (bays or ()) if 0 <= b[0] < n and 0 <= b[1] < n]
    for b, (cx, cz) in enumerate(bays):
        near = np.hypot(xx_all + .5 - cx, zz_all + .5 - cz) < 40
        cand = []
        for z, x in zip(zz_all[near], xx_all[near]):
            sc = score(z, x)
            if sc:
                cand.append((-(sc[0] + sc[1]), math.hypot(x + .5 - cx, z + .5 - cz), int(x), int(z), sc))
        cand.sort(key=lambda c: c[:4])
        for c in cand[:per_bay]:
            spots.append(spot(b, c[2], c[3], c[4], len(cand), (cx, cz), 'bay'))
    mode = 'bays'
    if not spots:                                     # continent / unknown bays: whole shore (every 2nd tile)
        mode = 'global'
        cand = []
        for z, x in zip(zz_all[::2], xx_all[::2]):
            sc = score(z, x)
            if sc:
                cand.append((-(sc[0] + sc[1]), int(x), int(z), sc))
        cand.sort(key=lambda c: c[:3])
        for c in cand:
            if len(spots) >= max_global:
                break
            if all(math.hypot(c[1] + .5 - s['x'], c[2] + .5 - s['z']) >= min_gap for s in spots):
                spots.append(spot(len(spots), c[1], c[2], c[3], len(cand), None, 'global'))
    # the bay with the most room first (start Kontor fallback / camera target)
    spots.sort(key=lambda s: (-s['candidates'], s['bay']))
    # B2: islands carry a real ActiveMapRect now (OG-like, <= 416 for L/XL); the Lua maps the spot relative to it when
    # the game's BoundingRect has the rect's size (and relative to the whole grid when it has the grid's size)
    import raender_b2
    rect = list(raender_b2.read_minfo(Path(a7m).with_suffix('.a7minfo'))['rect'])
    for s in spots:
        s['rect'] = rect
    return dict(n=int(n), mode=mode, bays=len(bays), spots=spots, rect=rect)


# ============================================================================================ Lua (debug mod)

LUA = r'''-- Generator debug test mode (R13/R13b of the Anno 117 island generator) - generated, do not edit.
-- Acts ONLY in its own world (debug test world: island label; generated map: its generated islands by file name),
-- otherwise it does nothing.
-- API: Anno 117 mod loader Lua (names checked against data/script/types/generated of the installed game).
local CFG = @CFG@

local M = {}
-- D1: active is LATCHED (once detected it stays on for the Lua session, a short 'no' never resets it); setup runs at
-- most once per world (setup_done), only a confirmed world change (other island count, several 'no' in a row) unlatches
local D = { ticks = 0, active = false, job = nil, unlocked = false, setup_done = false, world_n = -1, misses = 0,
            detections = 0, owned = {}, kontor_watch = false, kontor_key = nil }

local function log(text) print('[GeneratorDebug] ' .. tostring(text)) end

local function try(what, f)
  local ok, res = pcall(f)
  if not ok then log(what .. ' failed: ' .. tostring(res)) return nil end
  return res
end

local function valid(obj)
  if obj == nil then return false end
  local ok, res = pcall(function() return obj:isValid() end)
  if ok then return res == true end
  return true
end

local function wait(ticks) for _ = 1, ticks do coroutine.yield() end end

-- islands -------------------------------------------------------------------------------------------------------
local function allIds()
  local ok, ids = pcall(function() return Island.AllIslandIDs end)
  if ok and ids then return ids end
  return nil
end

local function byStem(i, ids)
  local stem = CFG.islands[i].stem
  if not ids then return nil end
  for _, id in ipairs(ids) do
    local ok2, cand = pcall(function() return Island:GetIsland(id) end)
    if ok2 and valid(cand) then
      local ok3, file = pcall(function() return cand.IslandFilename end)
      if ok3 and file and string.find(string.lower(tostring(file)), stem, 1, true) then return cand end
    end
  end
  return nil
end

local function byLabel(i)
  local label = CFG.islands[i].label
  if label == nil or label == '' then return nil end
  local ok, isl = pcall(function() return Island:GetIslandByLabel(label) end)
  if ok and valid(isl) then return isl end
  return nil
end

local function findIsland(i) return byLabel(i) or byStem(i, allIds()) end

-- island ID of island i (label first, then file name) - for Area:GetArea(id) without moving the camera
local function islandId(i)
  local ids = allIds()
  if not ids then return nil end
  local spec = CFG.islands[i]
  for _, id in ipairs(ids) do
    local ok, cand = pcall(function() return Island:GetIsland(id) end)
    if ok and valid(cand) then
      local okl, label = pcall(function() return cand.IslandLabel end)
      if okl and spec.label ~= '' and label == spec.label then return id end
      local okf, file = pcall(function() return cand.IslandFilename end)
      if okf and file and string.find(string.lower(tostring(file)), spec.stem, 1, true) then return id end
    end
  end
  return nil
end

local function countIds(ids)
  local n = 0
  if ids then for _ in ipairs(ids) do n = n + 1 end end
  return n
end

-- own world?  label of island 1 (debug test world) or at least detect_min generated islands found by file name in a
-- world with at most max_world_islands islands (0 = no limit) - so a single generated island drawn into another map
-- (pool) never switches the script on
local function isDebugWorld()
  if byLabel(1) then return true end
  local ids = allIds()
  if CFG.max_world_islands > 0 and countIds(ids) > CFG.max_world_islands then return false end
  local found = 0
  for i = 1, #CFG.islands do
    if byStem(i, ids) then
      found = found + 1
      if found >= CFG.detect_min then return true end
    end
  end
  return false
end

local function worldPos(i, isl, spot, swap)
  local r = isl.BoundingRect
  local scale = 1
  local ok, w = pcall(function() return r:Width() end)
  if ok and w and w > 0 then scale = w / CFG.islands[i].size end
  local lx, lz = spot.x, spot.z
  if swap then lx, lz = spot.z, spot.x end
  local rc = spot.rect                               -- B2: ActiveMapRect {x0, y0, x1, y1} of the island file
  if rc and ok and w and w > 0 then
    local rw = rc[3] - rc[1]
    if swap then rw = rc[4] - rc[2] end
    if math.abs(w - rw) < math.abs(w - CFG.islands[i].size) then
      local ox, oz = rc[1], rc[2]
      if swap then ox, oz = rc[2], rc[1] end
      return r.MinX + (lx - ox) * (w / rw), spot.y, r.MinZ + (lz - oz) * (w / rw)
    end
  end
  return r.MinX + lx * scale, spot.y, r.MinZ + lz * scale
end

-- money and material --------------------------------------------------------------------------------------------
local function topUpMoney()
  local have = Economy.MetaStorage:GetStorageAmount(CFG.money_guid)
  if have < CFG.money then Economy.MetaStorage:AddAmount(CFG.money_guid, CFG.money - have) end
end

local function topUpArea(area)
  if not valid(area) or area.HasAreaEconomy == false then return end
  local eco = area.Economy
  for _, g in ipairs(CFG.materials) do
    local cap = eco:GetStorageCapacity(g)
    local have = eco:GetStorageAmount(g)
    if cap and have and have < cap then eco:AddAmount(g, cap - have) end
  end
end

local function topUpMaterials()
  local list = nil
  pcall(function() list = Participants.ControlledAreaList end)
  if type(list) == 'table' then
    for _, area in ipairs(list) do try('material', function() topUpArea(area) end) end
  end
  local cur = Area.Current
  if valid(cur) and cur.AreaOwnerIsCurrentParticipant then topUpArea(cur) end
end

-- unlocks -------------------------------------------------------------------------------------------------------
local function isUnlocked(g)
  local ok, res = pcall(function() return Unlock:IsUnlocked(g) end)
  return ok and res == true
end

local function unlockAll()
  local n = 0
  for i, g in ipairs(CFG.unlock) do
    if not isUnlocked(g) then
      try('UnlockNet ' .. g, function() Unlock:UnlockNet(g) end)
      n = n + 1
    end
    if i % 40 == 0 then coroutine.yield() end
  end
  log('unlock: ' .. n .. ' of ' .. #CFG.unlock .. ' assets were still locked and got UnlockNet')
  wait(30)
  if not isUnlocked(CFG.probe) and CFG.unlock_all_fallback then
    log('aqueduct basin still locked -> Cheat.GlobalCheats:ToggleUnlockAllForHumans()')
    try('ToggleUnlockAllForHumans', function() Cheat.GlobalCheats:ToggleUnlockAllForHumans() end)
    wait(30)
  end
  log('aqueduct basin ' .. CFG.probe .. ' unlocked: ' .. tostring(isUnlocked(CFG.probe)))
end

local function ignoreCosts()
  local gc = Cheat.GlobalCheats
  if gc and gc.IgnoreBuildingCosts == false then
    gc:ToggleIgnoreBuildingCosts()
    log('GlobalCheats.IgnoreBuildingCosts on')
  end
end

-- camera (only the optional final camera trip, CFG.camera = false by default) ------------------------------------
local function look(x, y, z, seconds, far)
  local s = far or 3
  SessionCamera:SetCameraFx(rdgs.CameraFxBlend(rdmath.Vector3(x + 18 * s, y + 24 * s, z + 18 * s),
    rdmath.Vector3(x, y, z), rdmath.Vector3(0, 1, 0), seconds))
  for _ = 1, 600 do
    local ok, running = pcall(function() return SessionCamera.HasRunningCameraFx end)
    if not ok or not running then break end
    coroutine.yield()
  end
end

-- Kontor --------------------------------------------------------------------------------------------------------
-- D1b: NO Lua build call.  No installed mod, no Ubisoft example and no game script calls BuildMode:SetBuildModeScript,
-- SetBuildMode or ProcessMouseEvent (only the generated type file declares them), so their signature is not guessed.
-- The start island gets the game's own start Kontor (DifficultySetup SetupStartWithKontor = Standard, session
-- property SpawnStartShipAndKontor = 1); every other island is claimed by hand (free with IgnoreBuildingCosts).
-- The script only REPORTS ownership - camera-free, it never moves the camera for this.
local function areaOf(i)
  local id = islandId(i)
  if id == nil then return nil end
  local ok, a = pcall(function() return Area:GetArea(id) end)
  if ok and a ~= nil and valid(a) then return a end
  return nil
end

local function islandOwned(i)                  -- true / false / nil (unknown: no area for this island ID)
  local a = areaOf(i)
  if not a then return nil end
  local ok, res = pcall(function() return a.IsOwnedByCurrentParticipant end)
  if ok and type(res) == 'boolean' then return res end
  return nil
end

local function playerAreas()                   -- CityName of every player area (camera-free)
  local out = {}
  local ok, list = pcall(function() return Participants.ControlledAreaList end)
  if ok and type(list) == 'table' then
    for _, a in ipairs(list) do
      local okn, name = pcall(function() return a.CityName end)
      table.insert(out, (okn and name ~= nil) and tostring(name) or '?')
    end
  end
  return out
end

local function spotText(i)
  local s = CFG.islands[i].kontor[1]
  if not s then return 'no Kontor spot computed' end
  return string.format('Testplan spot bay %s, island grid x %.1f / z %.1f, quay side %s', tostring(s.bay), s.x, s.z,
    CFG.dir_names[s.dir + 1] or tostring(s.dir))
end

-- first = true: one line per island; afterwards only changes.  Returns true when every island is owned.
local function reportKontors(first)
  local owned, unknown = 0, 0
  for i = 1, #CFG.islands do
    local spec = CFG.islands[i]
    local o = islandOwned(i)
    if o == nil and not first then o = D.owned[i] end  -- a lookup miss (flicker) keeps the last known state
    if o == true then owned = owned + 1 elseif o == nil then unknown = unknown + 1 end
    local tag = 'island ' .. i .. ' (' .. spec.id .. ')'
    if first then
      if o == true then
        log(tag .. ': owned by the player (Kontor present)' .. (spec.starter and ' - start Kontor of the game' or ''))
      elseif spec.starter and o == false then
        log(tag .. ': start island WITHOUT the start Kontor of the game - place the Kontor by hand (' .. spotText(i) .. ')')
      elseif spec.build or spec.starter then
        log(tag .. ': ' .. (o == false and 'no Kontor yet' or 'ownership unknown (no area for this island ID)')
          .. ' - place the Kontor by hand (' .. spotText(i) .. '; free with IgnoreBuildingCosts)')
      end
    elseif o == true and D.owned[i] ~= true then
      log(tag .. ': now owned by the player')
    end
    D.owned[i] = o
  end
  local areas = playerAreas()
  local key = owned .. '/' .. unknown .. '/' .. #areas
  if first or key ~= D.kontor_key then
    D.kontor_key = key
    log(string.format('Kontor status: %d of %d islands owned by the player (%d unknown), player areas %d: %s',
      owned, #CFG.islands, unknown, #areas, table.concat(areas, ', ')))
  end
  return owned >= #CFG.islands or (owned + unknown >= #CFG.islands and #areas >= #CFG.islands)
end

local function kontors()
  if reportKontors(true) then
    log('Kontor step: every island is owned by the player')
  else
    D.kontor_watch = true                        -- M.Tick re-checks every CFG.kontor_watch_ticks (camera-free)
    log('Kontor step: no Kontor is built by script (no proven build call); waiting for the hand-placed Kontors')
  end
end

-- research aid: the engine's cheat names (Cheat.CheatNames) - logged once, NOTHING is triggered
local function cheatNames()
  local names = Cheat.CheatNames
  local all, hit = {}, {}
  for _, nm in ipairs(names) do
    local s = tostring(nm)
    table.insert(all, s)
    local l = string.lower(s)
    for _, k in ipairs(CFG.cheat_keys) do
      if string.find(l, k, 1, true) then table.insert(hit, s) break end
    end
  end
  log('cheat names (logged for research, none triggered): ' .. #all .. ' in total; island/Kontor/build related: '
    .. table.concat(hit, ', '))
  for k = 1, #all, 40 do
    log('cheat names ' .. k .. '-' .. math.min(k + 39, #all) .. ': ' .. table.concat(all, ', ', k, math.min(k + 39, #all)))
  end
end

-- setup job -----------------------------------------------------------------------------------------------------
local function freshGame()
  local ok, ms = pcall(function() return tonumber(tostring(Game.PlayTime)) end)
  if ok and ms then return ms < CFG.setup_minutes * 60000 end
  return true
end

local function setup()
  wait(CFG.start_delay_ticks)
  log('debug world ' .. CFG.world .. ' detected (latched for this session, setup runs once)')
  if CFG.unlock_lua then try('unlock', unlockAll) end
  if CFG.ignore_building_costs then try('IgnoreBuildingCosts', ignoreCosts) end
  if CFG.cheat_names then try('cheat names', cheatNames) end
  if CFG.kontors then try('Kontor status', kontors) end
  if CFG.camera and freshGame() then             -- optional camera trip to the start island (off by default)
    local isl = findIsland(1)
    if isl and CFG.islands[1].kontor[1] then
      local x, y, z = worldPos(1, isl, CFG.islands[1].kontor[1], false)
      try('camera', function() look(x, y, z, 1.5, 4) end)
    end
  end
  log('setup finished')
  return 'done'
end

local function worldCount() return countIds(allIds()) end

function M.Tick()
  D.ticks = D.ticks + 1
  if D.ticks % 300 == 1 then                       -- (re)check the world every 300 ticks
    local ok, yes = pcall(isDebugWorld)
    yes = ok and yes == true
    if yes then
      D.misses = 0
      if not D.active then
        D.active = true
        D.world_n = worldCount()
        if not D.setup_done then
          D.setup_done, D.detections, D.owned = true, D.detections + 1, {}
          D.job = coroutine.wrap(setup)
        end
      end
    elseif D.active then
      -- the answer depends on the island in view: a short 'no' never resets.  Only 10 checks in a row (3000 ticks)
      -- AND a different island count (another world was loaded) unlatch; setup may then run for the new world.
      D.misses = D.misses + 1
      local n = worldCount()
      if D.misses >= 10 and n > 0 and n ~= D.world_n then
        D.active, D.job, D.misses, D.setup_done, D.kontor_watch = false, nil, 0, false, false
        log('left the debug world (' .. n .. ' islands instead of ' .. D.world_n .. ')')
      end
    end
  end
  if not D.active then return end
  if D.job then
    local ok, res = pcall(D.job)
    if not ok then log('setup stopped: ' .. tostring(res)) D.job = nil
    elseif res == 'done' then D.job = nil end
  end
  if D.kontor_watch and not D.job and D.ticks % CFG.kontor_watch_ticks == 0 then
    local ok, all = pcall(reportKontors, false)
    if not ok then log('Kontor status failed: ' .. tostring(all)) D.kontor_watch = false
    elseif all then D.kontor_watch = false log('Kontor step: every island is owned by the player') end
  end
  if D.ticks % 10 == 0 then
    try('money', topUpMoney)
    if CFG.materials_on then try('materials', topUpMaterials) end
  end
end

M._D = D            -- for the offline test
return M
'''


def _lua_value(v, indent=''):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(round(float(v), 3))
    if isinstance(v, str):
        return "'" + v.replace('\\', '\\\\').replace("'", "\\'") + "'"
    if isinstance(v, dict):
        inner = indent + '  '
        return '{\n' + ',\n'.join(f'{inner}{k} = {_lua_value(x, inner)}' for k, x in v.items()) + '\n' + indent + '}'
    if isinstance(v, (list, tuple)):
        if all(isinstance(x, (int, np.integer)) for x in v):
            items = [str(int(x)) for x in v]
            return '{ ' + ', '.join(items) + ' }' if len(items) < 20 else (
                '{\n' + ',\n'.join(indent + '  ' + ', '.join(items[i:i + 12]) for i in range(0, len(items), 12))
                + '\n' + indent + '}')
        inner = indent + '  '
        return '{\n' + ',\n'.join(inner + _lua_value(x, inner) for x in v) + '\n' + indent + '}'
    raise TypeError(type(v))


def lua_script(world, islands, unlock, materials, opt, detect_min=1, max_world_islands=0):
    """islands: dicts with id, stem, size (a7m grid), spots, optional label ('' = find by file name), build (place a
    Kontor), starter (possible start island: probed for the start Kontor even when build is off)."""
    cfg = dict(world=world, money_guid=MONEY_GUID, money=int(opt['money']),
               materials_on=bool(opt['materials']), materials=materials if opt['materials'] else [],
               unlock_lua=bool(opt['unlock_lua']), unlock=unlock if opt['unlock_lua'] else [], probe=PROBE_GUID,
               unlock_all_fallback=bool(opt['unlock_all_fallback']), ignore_building_costs=bool(opt['ignore_building_costs']),
               kontors=bool(opt['kontors']), camera=bool(opt['camera']), kontor_guid=KONTOR_GUID,
               cheat_names=bool(opt.get('cheat_names', DEFAULTS['cheat_names'])), cheat_keys=list(CHEAT_KEYS),
               kontor_watch_ticks=600, dir_names=list(DIR8),
               setup_minutes=int(opt['setup_minutes']), start_delay_ticks=60, detect_min=int(detect_min),
               max_world_islands=int(max_world_islands),
               islands=[dict(id=i.get('id', i['stem']), label=i.get('label') or '', stem=i['stem'].lower(),
                             size=int(i.get('n', N)), build=bool(i.get('build', True)),
                             starter=bool(i.get('starter', False)),
                             kontor=[dict(x=s['x'], z=s['z'], y=s['y'], dir=s['dir'], bay=s['bay'],
                                          rect=s.get('rect') or [0, 0, int(i.get('n', N)), int(i.get('n', N))])
                                     for s in i['spots']])
                        for i in islands])
    return LUA.replace('@CFG@', _lua_value(cfg))


LUA_API = {   # call in the script -> binding file in data/script/types/generated/rdgs (or types/*.lua) that declares it
    'Island:GetIslandByLabel': ('cislandmanagerluabindings.lua', 'CIslandManager.GetIslandByLabel'),
    'Island:GetIsland': ('cislandmanagerluabindings.lua', 'CIslandManager.GetIsland'),
    'Island.AllIslandIDs': ('cislandmanagerluabindings.lua', '@field AllIslandIDs'),
    'cand.IslandFilename': ('cislandluabindings.lua', '@field IslandFilename'),
    'isl.BoundingRect': ('cislandluabindings.lua', '@field BoundingRect'),
    'r:Width': ('../../rdsdk.lua', 'function rdsdk.CRDRect:Width'),
    'r.MinX': ('../../rdsdk.lua', '@field MinX'),
    'r.MinZ': ('../../rdsdk.lua', '@field MinZ'),
    'Economy.MetaStorage:GetStorageAmount': (None, 'Ubisoft infinite-money-ubi'),
    'Economy.MetaStorage:AddAmount': (None, 'Ubisoft infinite-money-ubi'),
    'eco:GetStorageCapacity': (None, 'Ubisoft infinite-material-ubi'),
    'eco:AddAmount': (None, 'Ubisoft infinite-material-ubi'),
    'area.HasAreaEconomy': ('cconstructionarealuabindings.lua', '@field HasAreaEconomy'),
    'area.Economy': ('cconstructionarealuabindings.lua', '@field Economy'),
    'Participants.ControlledAreaList': ('cparticipantmanagerluabindings.lua', '@field ControlledAreaList'),
    'Area.Current': ('carealoaderluabindings.lua', '@field Current'),
    'Area.IsCurrentAreaValidIsland': ('carealoaderluabindings.lua', '@field IsCurrentAreaValidIsland'),
    'cur.AreaOwnerIsCurrentParticipant': ('cconstructionarealuabindings.lua', '@field AreaOwnerIsCurrentParticipant'),
    'cur.IsOwnedByCurrentParticipant': ('cconstructionarealuabindings.lua', '@field IsOwnedByCurrentParticipant'),
    'Unlock:IsUnlocked': ('cunlockmanagerluabindings.lua', 'CUnlockManager.IsUnlocked'),
    'Unlock:UnlockNet': ('cunlockmanagerluabindings.lua', 'CUnlockManager.UnlockNet'),
    'Cheat.GlobalCheats': ('ccheatmanagerluabindings.lua', '@field GlobalCheats'),
    'GlobalCheats:ToggleUnlockAllForHumans': ('cglobalcheatsluabindings.lua', 'CGlobalCheats.ToggleUnlockAllForHumans'),
    'gc.IgnoreBuildingCosts': ('cglobalcheatsluabindings.lua', '@field IgnoreBuildingCosts'),
    'gc:ToggleIgnoreBuildingCosts': ('cglobalcheatsluabindings.lua', 'CGlobalCheats.ToggleIgnoreBuildingCosts'),
    'SessionCamera:SetCameraFx': ('../../../benchmark/perf_island_survey.lua', 'SessionCamera:SetCameraFx(rdgs.CameraFxBlend('),
    'SessionCamera.HasRunningCameraFx': ('../../../benchmark/perf_island_survey.lua', 'SessionCamera.HasRunningCameraFx'),
    'Area:GetArea': ('carealoaderluabindings.lua', 'CAreaLoader.GetArea'),
    'cand.IslandLabel': ('cislandluabindings.lua', '@field IslandLabel'),
    'a.IsOwnedByCurrentParticipant': ('cconstructionarealuabindings.lua', '@field IsOwnedByCurrentParticipant'),
    'a.CityName': ('cconstructionarealuabindings.lua', '@field CityName'),
    'Cheat.CheatNames': ('ccheatmanagerluabindings.lua', '@field CheatNames'),
    'Game.PlayTime': ('../../../version/press.lua', 'int64(Game.PlayTime)'),
}


def check_lua_api(lua_text):
    """Every engine call of the script is declared by the game's own Lua type files (or used by Ubisoft's examples)."""
    root = WORK / 'game/data/script/types/generated/rdgs'
    if not root.is_dir():
        import rda_read
        rda_read.extract(rda_read.GAME / 'script.rda', r'.*', WORK / 'game')
    ubi = Path(r'C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Anno 117 - Pax Romana/mods/.ubi')
    res = {}
    for call, (fname, needle) in LUA_API.items():
        used = call.split('.')[-1].split(':')[-1] in lua_text
        if fname is None:
            texts = ''.join(p.read_text(encoding='utf-8', errors='replace') for p in ubi.rglob('*.lua')) if ubi.is_dir() else ''
            member = call.split(':')[-1].split('.')[-1]
            res[call] = dict(used=used, declared=member in texts, source=needle)
        else:
            p = (root / fname).resolve()
            res[call] = dict(used=used, declared=p.is_file() and needle in p.read_text(encoding='utf-8', errors='replace'),
                             source=str(p.relative_to((WORK / 'game').resolve())).replace('\\', '/'))
    return res


# D1: overload arities (without self) the ENGINE accepts, as reported by its own error message in the game log
# (Anno117_LOGFILE_HOSTPC_2026-11-18-18-35-18.log: "All 2 overloads of SetBuildModeScript returned an error: Skipped
# overload #0 with unmatched arity of 3 instead of 1; Skipped overload #1 with unmatched arity of 2 instead of 1").
# The type file additionally declares SetBuildModeScript(self) - that overload does not exist in the engine.
ENGINE_ARITY = {'SetBuildModeScript': {2, 3}}
GAME_LOGS = Path.home() / 'Documents/Anno 117 - Pax Romana/log'
_OVERLOAD_RE = re.compile(r'All (\d+) overloads? of (\w+) returned an error:(.*)')


def engine_arities(log_dir=GAME_LOGS):
    """Overload arities per method from engine overload errors in the game logs + ENGINE_ARITY (kept as evidence)."""
    out = {k: set(v) for k, v in ENGINE_ARITY.items()}
    src = {k: 'ENGINE_ARITY (game log 2026-11-18)' for k in ENGINE_ARITY}
    if Path(log_dir).is_dir():
        for p in sorted(Path(log_dir).glob('*.log')):
            try:
                with open(p, encoding='utf-8', errors='replace') as f:
                    for line in f:
                        if 'overload' not in line:
                            continue
                        m = _OVERLOAD_RE.search(line)
                        if m:
                            ar = {int(a) for a in re.findall(r'arity of (\d+)', m.group(3))}
                            if len(ar) == int(m.group(1)):          # every overload listed -> complete set
                                out[m.group(2)] = ar
                                src[m.group(2)] = p.name
            except OSError:
                pass
    return out, src


def _call_args(text, start):
    """Number of top-level arguments of the call whose '(' is at text[start]; None when unbalanced."""
    depth, n, has, i, q = 0, 0, False, start, None
    while i < len(text):
        c = text[i]
        if q:
            if c == chr(92):                          # backslash escape inside a string
                i += 1
            elif c == q:
                q = None
        elif c in '\'"':
            q, has = c, True
        elif c in '([{':
            depth += 1
            if depth > 1:
                has = True
        elif c in ')]}':
            depth -= 1
            if depth == 0:
                return n + 1 if has else 0
        elif c == ',' and depth == 1:
            n += 1
        elif not c.isspace() and depth >= 1:
            has = True
        i += 1
    return None


def check_lua_arity(lua_text, log_dir=GAME_LOGS):
    """Every method call `Obj:Method(...)` of the script that is declared in a binding file: its argument count must
    match one declared overload (type file) and, where the engine reported its overloads (game log), one ENGINE
    overload.  This is the check that would have caught SetBuildModeScript(guid) (1 argument; engine: 2 or 3)."""
    root = WORK / 'game/data/script/types/generated/rdgs'
    code = re.sub(r'--[^\n]*', '', lua_text)                  # no comments
    eng, eng_src = engine_arities(log_dir)
    res, ok = {}, True
    for call, (fname, needle) in LUA_API.items():
        if ':' not in call or not fname or not re.fullmatch(r'C\w+\.\w+', needle):
            continue
        p = (root / fname).resolve()
        decl = p.read_text(encoding='utf-8', errors='replace') if p.is_file() else ''
        doc = set()
        for m in re.finditer(r'function ' + re.escape(needle) + r'\(self\s*(?:,([^)]*))?\)', decl):
            doc.add(len([a for a in (m.group(1) or '').split(',') if a.strip()]))
        method = needle.split('.')[-1]
        sites = []
        for m in re.finditer(re.escape(call) + r'\(', code):
            sites.append(_call_args(code, m.end() - 1))
        if not sites:
            continue
        good = [a is not None and a in doc and (method not in eng or a in eng[method]) for a in sites]
        res[call] = dict(arities=sites, declared=sorted(doc), engine=sorted(eng.get(method, [])),
                         engine_source=eng_src.get(method), ok=all(good))
        ok = ok and all(good)
    return dict(ok=ok, calls=res)


# D1b: a call is only PROVEN by a real call site - not by a type declaration and not by an engine error message.
# Sources: game scripts of script.rda outside types/, the Lua <Command> strings of the game's assets.xml, Ubisoft's
# example mods and every other installed mod (our own generated debug mods excluded).  Build-mode / spawn calls
# without a real call site with the same argument count are forbidden in the script (no guessed signature).
BUILD_CALLS = ('SetBuildModeScript', 'SetBuildMode', 'ProcessMouseEvent', 'CheatSetScriptingBuildModeActive',
               'StartBuildModeFromPicking', 'StartBuild', 'SpawnGameObject', 'SetDirection', 'ReplaceSelected')
UBI_MODS = Path(r'C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Anno 117 - Pax Romana/mods/.ubi')
_CALL_RE = re.compile(r'([A-Za-z_][\w.]*)\s*:\s*([A-Za-z_]\w*)\s*\(')


def real_call_sites(user_mods=None):
    """{method: [(source:line, receiver, argument count), ...]} of every real colon call found offline."""
    user_mods = Path(user_mods or __import__('appenv').find_mods_dir() or BASE/'work'/'mods')
    files = []
    root = WORK / 'game/data/script'
    if root.is_dir():
        files += [(p, 'script.rda:data/script/' + p.relative_to(root).as_posix(), False) for p in sorted(root.rglob('*.lua'))
                  if 'types' not in p.relative_to(root).parts]
    assets = GAME_CACHE / 'data/base/config/export/assets.xml'
    if assets.is_file():
        files.append((assets, 'assets.xml (game, <Command>)', True))
    for base, tag in ((UBI_MODS, 'mods/.ubi/'), (user_mods, 'Documents mods/')):
        if base.is_dir():
            files += [(p, tag + p.relative_to(base).as_posix(), False) for p in sorted(base.rglob('*.lua'))
                      if not p.relative_to(base).parts[0].startswith('[Debug] Generator')]
    out = {}
    for p, label, commands_only in files:
        with open(p, encoding='utf-8', errors='replace') as f:
            for no, line in enumerate(f, 1):
                if commands_only:
                    m = re.search(r'<Command>([^<]*)</Command>', line)
                    if not m:
                        continue
                    line = m.group(1)
                line = line.split('--')[0]
                for m in _CALL_RE.finditer(line):
                    out.setdefault(m.group(2), []).append((f'{label}:{no}', m.group(1), _call_args(line, m.end() - 1)))
    return out


def check_lua_evidence(lua_text, sites=None):
    """Every colon call of the script against real call sites: proven (same method + argument count somewhere real)
    or declared only.  ok = no build-mode / spawn call (BUILD_CALLS) without proof.  Also lists the real call sites
    of the build API itself, so the report can show that SetBuildModeScript has none."""
    code = re.sub(r'--[^\n]*', '', lua_text)
    sites = real_call_sites() if sites is None else sites
    calls, ok = {}, True
    for m in _CALL_RE.finditer(code):
        recv, method = m.group(1), m.group(2)
        if re.match(r'function\s*$', code[max(0, m.start() - 9):m.start()]):
            continue                                            # a definition, not a call
        n = _call_args(code, m.end() - 1)
        c = calls.setdefault(recv + ':' + method, dict(arities=[], real=[], proven=False, build_call=method in BUILD_CALLS))
        c['arities'].append(n)
    for key, c in calls.items():
        method = key.split(':')[1]
        real = sites.get(method, [])
        c['real'] = [f'{s} {r}:{method}({a} args)' for s, r, a in real[:3]]
        c['proven'] = bool(real) and all(any(a == n for _, _, a in real) for n in c['arities'])
        if c['build_call'] and not c['proven']:
            ok = False
    build_api = {b: [f'{s} {r}:{b}({a} args)' for s, r, a in sites.get(b, [])[:5]] for b in BUILD_CALLS}
    return dict(ok=ok, build_calls_in_script=sorted(k for k, c in calls.items() if c['build_call']),
                declared_only=sorted(k for k, c in calls.items() if not c['proven']), calls=calls,
                build_api_real_sites=build_api,
                sources=sorted({s.rsplit(':', 1)[0] for v in sites.values() for s, _, _ in v}))

# ============================================================================================ map (TAMPER)

CLASS_RANK = {'S': 0, 'VS': 1, 'M': 2, 'VM': 3, 'L': 4, 'XL': 5, 'G3': 5, 'K': 6}   # e59a: size order of the classes
MAP_SIZE = 2304                                           # Latium 2304 layout of zusatzinsel.pool_test_templates


def island_land_tiles(gate):
    """Dry land tiles of a built island (gate.json values.dry_tiles), 0 when not measured (old builds, K series)."""
    try:
        v = json.loads(Path(gate).read_text(encoding='utf-8')).get('values') or {}
        return int(v.get('dry_tiles') or 0)
    except (OSError, ValueError, TypeError):
        return 0


def start_order(classes, sizes=None, starts=None):
    """e59a: island order of a debug world with the LARGEST generated island first (= the start island; a VS as start
    got no start Kontor).  The continent K never starts (testworld_slots), so it is the largest non-K island: by the
    measured dry land tiles when every island has them, else by class (XL > L > VM > M > VS > S, then dry tiles);
    ties keep the given order.  SK: starts = per island True when its file has a usable Coastline_StartCoast (the
    game spawns the start Kontor there; generated XL and VS have none) - such islands come first.  Returns the index
    list."""
    sizes = list(sizes or [0] * len(classes))
    starts = list(starts or [False] * len(classes))
    cand = [k for k, c in enumerate(classes) if c != 'K']
    if not cand:
        return list(range(len(classes)))
    measured = all(sizes[k] > 0 for k in cand)
    key = ((lambda k: (bool(starts[k]), sizes[k], CLASS_RANK.get(classes[k], 0), -k)) if measured else
           (lambda k: (bool(starts[k]), CLASS_RANK.get(classes[k], 0), sizes[k], -k)))
    best = max(cand, key=key)
    return [best] + [k for k in range(len(classes)) if k != best]


def start_coast_ok(src):
    """SK: True when the cached build of an island_source() row has a usable Coastline_StartCoast (startkontor.py)."""
    import karte_r5 as KR
    import startkontor as SK
    if not SK.ON or src.get('cls') == 'K' or not hasattr(KR, 'build_src'):
        return False
    try:
        a7m = KR.build_src(src['cls'], src['seed']) / (KR.XL_STEM + '.a7m')
        if not a7m.is_file():
            return False
        if SK.island_check(a7m)['ok']:
            return True
        import startcoast as SC          # SC: a cached XL / L / VS build without one gets it on the island export
        return SC.ON and src.get('cls') in SC.CLASSES and SC.plan_game(        # (karte_r5.write_island_files)
            SC.read_a7m(a7m.read_bytes())[1])[2]['action'] in ('keep', 'convert')
    except Exception as exc:                             # unknown -> not preferred, never fatal
        print(f'    start coast of {src.get("id")}: not measured ({exc})', flush=True)
        return False


def check_start_coast(map_mod, island_dirs):
    """SK: the Starter of every Latium template can get the game's start Kontor (startkontor.check_package)."""
    import startkontor as SK
    sk = SK.check_package(map_mod, islands=[str(d) for d in island_dirs])
    return dict(ok=bool(sk['ok'] or not SK.ON), start_kontor=sk['ok'], causes=sk['causes'], gating=SK.ON,
                starters={k: [r['island'] or 'random' for r in v['rows']] for k, v in sk['templates'].items()})


def lage(position, size=512, map_size=MAP_SIZE):
    """Where a template place lies on the map seen north up (+z = top/north, +x = right/east, as the GUI map and
    Inselvorschau.png): 'Ecke unten/links', 'Mitte', 'unten Mitte' ... (thirds of the map, frame centre)."""
    cx, cz = position[0] + size / 2., position[1] + size / 2.
    third = map_size / 3.
    v = 'unten' if cz < third else ('oben' if cz > 2 * third else '')
    h = 'links' if cx < third else ('rechts' if cx > 2 * third else '')
    if v and h:
        return f'Ecke {v}/{h}'
    return f'{v or h} Mitte' if (v or h) else 'Mitte'


def testworld_slots(classes):
    """XL place index (zusatzinsel.XL_POSITIONS) per island: in order, the continent (768 tiles) always on the centre
    place (896,896) - the only place with room for it.  Island 1 (start) cannot be the continent."""
    assert 1 <= len(classes) <= 5, 'a debug test world holds 1 to 5 islands'
    assert classes[0] != 'K', 'the start island (first ID) cannot be the continent K - put K later in the list'
    assert classes.count('K') <= 1, 'at most one continent per debug test world'
    out = [4 if c == 'K' else None for c in classes]
    free = [k for k in range(5) if k not in out]
    return [o if o is not None else free.pop(0) for o in out]


def _frame(e, sizes):
    x, z = e.position
    return x, z, x + sizes[e.size], z + sizes[e.size]


def debug_templates(models, config, isls):
    """Latium 2304 layout (zusatzinsel.pool_test_templates, no overlapping 512 frames -> any island up to XL fits):
    generated islands FIXED on the XL places (testworld_slots), island 1 the only Starter, labels GEN_DEBUG_nn, ship
    spawn in front of island 1.  A continent takes the centre place; random places its 768 frame covers are removed."""
    import zusatzinsel as Z
    lat, alb = Z.pool_test_templates(models, config)
    xl = [e for e in lat.islands if e.size == 'ExtraLarge']
    slots = testworld_slots([i.get('cls', 'XL') for i in isls])
    sizes = {**config.ISLAND_SIZE_PX, 'ExtraLarge': 512}
    for e in xl:
        e.island_type = 'Normal'
    removed = []
    for k, i in enumerate(isls):
        e = xl[slots[k]]
        e.element_type = 0
        e.map_file_path = i['path']
        e.island_label = i['label']
        e.rotation90 = 0
        e.island_type = 'Starter' if k == 0 else 'Normal'
        i['position'] = list(Z.XL_POSITIONS[slots[k]])
        if i.get('cls') == 'K':
            e.size = 'Continental'
            a = _frame(e, sizes)
            for o in list(lat.islands):
                b = _frame(o, sizes)
                if o is not e and min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0:
                    removed.append([o.size, list(o.position), o.island_type])
                    lat.remove_by_eid(o._eid)
    spawns = [e for e in lat.elements if e.element_type == 2]
    assert len(spawns) == 1
    spawns[0].position = SHIP_SPAWN
    Z.check_layout(config, lat)
    for e in lat.islands:
        x0, z0, x1, z1 = _frame(e, sizes)
        assert not (x0 <= SHIP_SPAWN[0] <= x1 and z0 <= SHIP_SPAWN[1] <= z1), 'spawn on island'
    return lat, alb, removed


def check_map(map_mod, isls):
    """Decode every .a7tinfo again (FileDBReader via TAMPER) and check the debug rules per Latium difficulty:
    exactly one Starter = island 1, every generated island fixed with its label on its place, ship spawn, no overlap."""
    import zusatzinsel as Z
    map_mod = Path(map_mod).resolve()                    # _tamper() changes the cwd
    cwd, config, fdb, mod_exporter, models, xml_io = Z._tamper()
    want = sorted((i['path'], i['label'], tuple(i.get('position') or Z.XL_POSITIONS[k])) for k, i in enumerate(isls))
    res = {}
    try:
        with TemporaryDirectory(prefix='r13-check-') as work:
            for binary in sorted(Path(map_mod).rglob('*.a7tinfo')):
                xml = Path(work) / (binary.stem + '.xml')
                fdb.decompress(str(binary), output_path=str(xml))
                text = xml.read_text(encoding='utf-8')
                region = 'Latium' if '_latium_' in binary.stem else 'Albion'
                t = xml_io.load_xml(str(xml), region=region)
                Z.check_layout(config, t)
                starters = [e for e in t.islands if e.island_type == 'Starter']
                fixed = [(e.map_file_path, e.island_label, e.island_type, tuple(e.position)) for e in t.islands if e.map_file_path]
                r = dict(region=region, elements=len(t.islands), starters=len(starters),
                         ship_spawns=[tuple(e.position) for e in t.ship_spawns], fixed=fixed,
                         labels_in_xml=re.findall(r'<IslandLabel>([^<]*)</IslandLabel>', text))
                if region == 'Latium':
                    r['ok'] = (len(starters) == 1 and starters[0].map_file_path == isls[0]['path']
                               and sorted((f[0], f[1], f[3]) for f in fixed) == want
                               and all(i['label'] in r['labels_in_xml'] for i in isls)
                               and r['ship_spawns'] == [SHIP_SPAWN])
                else:
                    r['ok'] = not fixed
                for ext in ('.a7t', '.a7te'):
                    r['has' + ext] = binary.with_suffix(ext).is_file()
                    r['ok'] = r['ok'] and r['has' + ext]
                res[binary.stem] = r
    finally:
        os.chdir(cwd)
    assert len(res) == 6, f'expected 6 .a7tinfo (Latium/Albion x 3 difficulties), found {len(res)} in {map_mod}'
    return res


def check_kontor_spots(isls):
    """Every island that gets a Kontor (build) or may hold the start (starter) has at least one spot that meets the
    rule (pad and quay share >= .9, inside the island grid)."""
    out, ok = {}, True
    for i in isls:
        n = int(i.get('n', N))
        good = [sp for sp in i['spots'] if sp.get('pad', 1) >= .9 and sp.get('quay', 1) >= .9
                and 0 <= sp['x'] < n and 0 <= sp['z'] < n]
        need = bool(i.get('build', True) or i.get('starter'))
        key = i.get('id', i['stem'])
        out[key] = dict(n=n, spots=len(i['spots']), valid=len(good), needs_kontor=need, mode=i.get('spot_mode'),
                        first=[good[0]['x'], good[0]['z'], good[0]['dir_name']] if good else None,
                        ok=bool(good) or not need)
        ok = ok and out[key]['ok']
    return dict(ok=ok, islands=out)


def check_modinfo(folders, debug_mod, external=()):
    """modinfo.json of every mod folder of the package: unique ModIDs, every Require/LoadAfter present in the package
    (or in `external` = ModIDs of an existing map package next to it), debug mod: Difficulty cheat, Lua module file
    present and referenced by Init/Tick, assets.xml present."""
    infos, problems = {}, []
    for f in folders:
        info = json.loads((Path(f) / 'modinfo.json').read_text(encoding='utf-8'))
        if info['ModID'] in infos:
            problems.append(f'duplicate ModID {info["ModID"]}')
        infos[info['ModID']] = (Path(f), info)
    known = set(infos) | set(external)
    deps = {}
    for mid, (f, info) in infos.items():
        dep = info.get('Dependencies', {})
        deps[mid] = dict(require=dep.get('Require', []), load_after=dep.get('LoadAfter', []))
        for r in dep.get('Require', []) + dep.get('LoadAfter', []):
            if r not in known:
                problems.append(f'{mid}: dependency {r} not in the package')
    dpath = Path(debug_mod)
    dinfo = json.loads((dpath / 'modinfo.json').read_text(encoding='utf-8'))
    mods = dinfo.get('Scripts', {}).get('Modules', [])
    if dinfo.get('Difficulty') != 'cheat':
        problems.append('debug mod is not marked Difficulty cheat')
    if not mods:
        problems.append('debug mod: no Lua module in Scripts')
    for m in mods:
        if not (dpath / m).is_file():
            problems.append(f'debug mod: Lua module {m} missing')
        g = _lua_global(Path(m).stem)
        if g not in dinfo['Scripts'].get('Init', '') or g not in dinfo['Scripts'].get('Tick', ''):
            problems.append(f'debug mod: Init/Tick do not use {g}')
    if not (dpath / 'data/base/config/export/assets.xml').is_file():
        problems.append('debug mod: assets.xml missing')
    return dict(ok=not problems, problems=problems, mods=sorted(infos), dependencies=deps, external=sorted(external))


# ============================================================================================ package

def _modinfo_debug(mod_id, display, ids, lua_module, kind='world', require=()):
    names = dict(English=f'[Debug] Generator test mode {display}', German=f'[Debug] Generator-Testmodus {display}')
    where_en = ('in the matching debug test world it also reports which generated islands the player owns and where '
                'to place the missing Kontors by hand (it builds none; the camera stays where it is)' if kind == 'world'
                else 'on the matching generated map it also reports which generated islands the player owns and where '
                'to place the missing Kontors by hand (it builds none; the camera stays where it is)')
    where_de = ('in der passenden Debug-Testwelt meldet sie ausserdem, welche generierten Inseln dem Spieler gehoeren und '
                'wo die fehlenden Kontore von Hand hinkommen (sie baut keine; die Kamera bleibt, wo sie ist)'
                if kind == 'world' else
                'auf der passenden generierten Karte meldet sie ausserdem, welche generierten Inseln dem Spieler gehoeren '
                'und wo die fehlenden Kontore von Hand hinkommen (sie baut keine; die Kamera bleibt, wo sie ist)')
    return {
        'Anno': 8, 'ModID': mod_id, 'Version': VERSION, 'Difficulty': 'cheat',
        'GameSetup': {'SafeToRemove': True, 'Multiplayer': False, 'Campaign': False},
        'Dependencies': {'Require': list(require), 'Optional': [], 'LoadAfter': list(require), 'Deprecate': [],
                         'Incompatible': []},
        'Category': {'English': 'Cheat', 'German': 'Cheat'},
        'ModName': names,
        'Description': {
            'English': ('ONLY FOR TESTS of generated islands. All constructible Roman buildings (incl. aqueducts) unlocked '
                        f'from the start, money and construction material infinite; {where_en}. '
                        'Disable it for normal games.'),
            'German': ('NUR FUER TESTS generierter Inseln. Alle baubaren roemischen Gebaeude (inkl. Aquaedukte) ab Start '
                       f'frei, Geld und Baumaterial unendlich; {where_de}. '
                       'Fuer normale Spiele deaktivieren. Inseln: ' + ', '.join(map(str, ids)))},
        'Scripts': {'Modules': [f'lua/{lua_module}.lua'],
                    'Init': f'{_lua_global(lua_module)} = require("{lua_module}")',
                    'Tick': f'{_lua_global(lua_module)}:Tick()'},
        'CreatorName': 'Anno 117 Inselgenerator (R13 debug test mode)', 'CreatorContact': '', 'Image': None}


def map_name(ids):
    return 'Gen Debug ' + world_tag(ids)


def world_tag(ids):
    """Short tag of a debug world ('xl145-l86-vm587'; > 16 characters -> crc32 hex): TAMPER puts the slug twice into
    every template path, the first R13b run with the long form failed at 260 characters."""
    compact = '-'.join(f'{c.lower()}{s}' for c, s in map(parse_id, ids))
    return compact if len(compact) <= 16 else '%08x' % zlib.crc32(compact.encode())





def check_paths(folders, limit=240):
    """Longest file path of the mods once installed (game mods folder) and here in the workspace (< 260)."""
    longest, here = 0, 0
    for f in folders:
        f = Path(f)
        for x in f.rglob('*'):
            if x.is_file():
                longest = max(longest, len(__import__('appenv').REFERENCE_MODS_PREFIX) + len(str(Path(f.name) / x.relative_to(f))))
                here = max(here, len(str(x)))
    return dict(installed_max=longest, workspace_max=here, limit=limit, ok=longest < limit and here < 259)


def _lua_global(module):
    return ''.join(p.capitalize() for p in module.split('_'))


def select_kontore(ids, spec):
    """Which islands get a Kontor by script: None / 'alle' / 'all' = every one; 'start' / 'keine' / 'none' = none
    (only the start Kontor of the game); otherwise a list or 'XL-0145,L-0086' (subset of ids)."""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ('', 'alle', 'all')):
        return set(ids)
    if isinstance(spec, str) and spec.strip().lower() in ('start', 'keine', 'none'):
        return set()
    want = set(parse_ids(spec))
    unknown = sorted(want - set(ids))
    if unknown:
        raise ValueError(f'--kontore: {unknown} not among the islands {list(ids)}')
    return want


def _unlock_parts(opt):
    """Unlock rows, materials, ModOps (+ offline simulation on the real assets) - shared by world and map debug."""
    A = Assets()
    rows = unlock_set(tuple(opt['regions']), A) if (opt['unlock_assets'] or opt['unlock_lua']) else []
    mats = construction_materials(A)
    modops_xml, ops = unlock_modops(rows, A) if opt['unlock_assets'] else ('<ModOps>\n</ModOps>\n', [])
    sim = simulate_modops(modops_xml, A) if ops else dict(modops=0, problems=[], still_locked_after=[])
    return A, rows, mats, modops_xml, ops, sim


def _unlock_report(rows, ops, sim, opt):
    return dict(count=len(rows), buildings=sum(r['kind'] == 'building' for r in rows),
                categories=sum(r['kind'] == 'category' for r in rows),
                aqueduct=[r for r in rows if 'queduct' in (r['name'] or '')], modops=len(ops), simulation=sim,
                probe_included=any(r['guid'] == PROBE_GUID for r in rows),
                ok=bool(not sim['problems'] and not sim['still_locked_after']
                        and (not opt['unlock_assets'] or any(r['guid'] == PROBE_GUID for r in rows))))


def _write_debug_mod(dbg, modops_xml, lua, modinfo):
    (dbg / 'data/base/config/export').mkdir(parents=True)
    (dbg / 'lua').mkdir()
    (dbg / 'data/base/config/export/assets.xml').write_text(modops_xml, encoding='utf-8')
    lua_module = modinfo['Scripts']['Modules'][0]
    (dbg / lua_module).write_text(lua, encoding='utf-8')
    (dbg / 'modinfo.json').write_text(json.dumps(modinfo, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dbg / lua_module


def _zip(dest, zname, folders):
    with ZipFile(dest / (zname + '.building'), 'w', ZIP_DEFLATED, compresslevel=3) as archive:
        for folder in folders:
            folder = Path(folder)
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    archive.write(path, Path(folder.name) / path.relative_to(folder))
    with ZipFile(dest / (zname + '.building')) as archive:
        assert archive.testzip() is None
    os.replace(dest / (zname + '.building'), dest / zname)
    return (dest / zname).stat().st_size


def _isl_report(i):
    keep = ('id', 'cls', 'seed', 'generator', 'reused', 'label', 'stem', 'guid', 'mod_id', 'mod_folder', 'path', 'n',
            'position', 'place', 'place_type', 'dlc', 'build', 'starter', 'spot_mode', 'gate_waived', 'build_a7m_sha256',
            'land_tiles')
    out = {k: (str(i[k]) if isinstance(i[k], Path) else i[k]) for k in keep if k in i}
    out['kontor_spots'] = i['spots']
    return out


def _isl_from_report(r):
    return dict(r, spots=r['kontor_spots'])


def world_checks(dest, rep):
    """All offline checks of a debug test world (also used by `check`)."""
    isls = [_isl_from_report(r) for r in rep['islands']]
    map_mod, dbg = dest / rep['map_mod'], dest / rep['debug_mod']
    lua_file = next((dbg / 'lua').glob('*.lua'))
    lua = lua_file.read_text(encoding='utf-8')
    folders = [map_mod, dbg] + [Path(r['mod_dir']) for r in rep['islands']]
    return dict(paths=check_paths(folders), map=check_map(map_mod, isls), kontor=check_kontor_spots(isls),
                start_coast=check_start_coast(map_mod, folders[2:]), lua_api=check_lua_api(lua), lua_arity=check_lua_arity(lua), lua_evidence=check_lua_evidence(lua),
                lua_test=lua_selftest(lua_file, isls, positions=[i['position'] for i in isls], start=1,
                                      options=rep.get('options')),
                modinfo=check_modinfo(folders, dbg))


def _all_ok(checks, unlock_ok):
    return bool(all(r['ok'] for r in checks['map'].values()) if 'map' in checks else True) and bool(
        all(v['declared'] for v in checks['lua_api'].values()) and checks['lua_test'].get('ok')
        and checks.get('lua_arity', {}).get('ok', True) and checks.get('lua_evidence', {}).get('ok', False)
        and checks['kontor']['ok'] and checks['modinfo']['ok'] and unlock_ok
        and all(c.get('ok', True) for k, c in checks.items() if k in ('start_places', 'map_unchanged', 'paths',
                                                                       'start_coast')))


def _waived_md(report):
    """N2: islands taken without gate PASS (allow_gate_fail) are named in the Testplan, not only in the JSON."""
    rows = [f'- **{i["id"]}**: Gate FAIL {", ".join(map(str, i["gate_waived"]))} - nur zum Anschauen im Debug-Testmodus '
            f'(letzter gebauter Versuch des aktuellen Generators), keine freigegebene Insel.'
            for i in report.get('islands', []) if i.get('gate_waived')]
    return ('\n## Inseln ohne Gate-PASS (Option "auch ohne Gate-PASS")\n\n' + '\n'.join(rows) + '\n') if rows else ''


def build_debug_world(seeds, dest_root=None, options=None, progress=None, kontore=None, build=True):
    """GUI/CLI entry point (R8 interface).  seeds: island IDs of any class ('XL-0145', 'L-0086', 'K-0066', 'VM-0587',
    'G3-9' = old generator_v3 XL; a bare number = XL of the current generator), 1-5, the first is the start island;
    cached builds are reused, missing ones are built (build=False: error instead).  kontore: islands that get a Kontor
    by script (None = all, 'start' = none, or a subset).  options: overrides of DEFAULTS.  progress: callback(text).
    Returns a dict (folder, zip, zip_bytes, map_mod, debug_mod, all_checks_passed, islands)."""
    import zusatzinsel as Z
    import tamper_bridge as TB
    ids = parse_ids(seeds)
    assert ids and len(set(ids)) == len(ids), f'1 to 5 different island IDs needed, got {ids}'
    opt = dict(DEFAULTS, **(options or {}))
    classes = ['XL' if parse_id(i)[0] == 'G3' else parse_id(i)[0] for i in ids]
    # layout check first (e59a: with start_largest the largest non-K island will be island 1, by class until measured)
    testworld_slots([classes[k] for k in start_order(classes)] if opt.get('start_largest') else classes)
    dest_root = Path(dest_root or SEEDS_OUT)
    _say(progress, f'[1/6] islands {" + ".join(ids)}: cache or build (current generator), island mods, Kontor spots')
    srcs = [island_source(i, build, progress, bool(opt.get('allow_gate_fail'))) for i in ids]
    if opt.get('start_largest'):                         # e59a: start island = largest generated island
        starts = [start_coast_ok(s) for s in srcs]       # SK: ... that has a start coast (start Kontor of the game)
        order = start_order(classes, [island_land_tiles(s['gate']) for s in srcs], starts)
        ids, srcs = [ids[k] for k in order], [srcs[k] for k in order]
        _say(progress, f'    start island (largest with a start coast): {ids[0]}' if starts[order[0]] else
             f'    start island (largest): {ids[0]} - WARNING no island of this world has a Coastline_StartCoast, '
             'the game will not spawn the start Kontor (SC_OFF=1 or no usable harbour curve; add an L)')
    want_k = select_kontore(ids, kontore)
    tag = world_tag(ids)
    slug = f'gdbg-{tag}'                                   # short: TAMPER paths must stay < 260 chars
    display = ' + '.join(ids)
    debug_id = f'generator-debug-testmodus-{tag}'
    lua_module = f'generator_debug_{tag.replace("-", "_")}'
    dest = dest_root / f'Debug-Testwelt-{tag}'
    t0 = time.time()
    _move_aside(dest)
    dest.mkdir(parents=True)
    isls = []
    for k, src in enumerate(srcs):
        mod = Path(src['export'](dest))
        ks = kontor_spots_a7m(mod / src['path'], gate_bays(src['gate']))
        assert ks['spots'], f'{src["id"]}: no Kontor spot found'
        isls.append(dict({x: v for x, v in src.items() if x not in ('export', 'gate')}, label=LABEL.format(k + 1),
                         mod=mod, spots=ks['spots'], n=ks['n'], spot_mode=ks['mode'], build=src['id'] in want_k,
                         starter=k == 0, land_tiles=island_land_tiles(src['gate'])))

    _say(progress, '[2/6] unlock set and materials from the game\'s assets.xml')
    A, rows, mats, modops_xml, ops, sim = _unlock_parts(opt)
    guid = TEMPLATE_GUID0 + 10 * (zlib.crc32(slug.encode()) % 1000)
    used = set(A.by_guid) | {i['guid'] for i in isls if i.get('guid')}
    clash = [g for g in range(guid, guid + 7) if g in used]
    assert not clash, f'map GUIDs {clash} already used'
    del A

    _say(progress, '[3/6] debug map via TAMPER (Latium 2304, island 1 = only starter)')
    with TB._Tamper() as T:
        lat, alb, removed = debug_templates(T.models, T.config, isls)
        desc_en = (f'DEBUG test world (R13b): Latium, generated islands {display} fixed on the large places, island 1 is '
                   'the only starter. Needs the island mods and the debug mod (all bundled). Only for tests. '
                   + TB.ATTRIBUTION)
        with TemporaryDirectory(prefix='r13-') as tmp:
            zpath = Path(tmp) / 'map.zip'
            T.mod_exporter.build_mod_zip([lat, alb], slug, map_name(ids), desc_en, guid,
                                         str(zpath), T.app, progress=lambda v: None)
            with ZipFile(zpath) as archive:
                archive.extractall(Path(tmp) / 'map')
            source = next((Path(tmp) / 'map').iterdir())
            shutil.copytree(source, dest / source.name)
        map_mod = dest / source.name
        shutil.copy2(Z.EDITOR / 'LICENSE', map_mod / 'LICENSE-TAMPER.txt')
    info = json.loads((map_mod / 'modinfo.json').read_text(encoding='utf-8'))
    info['Version'] = VERSION
    info['Dependencies']['Require'] = [i['mod_id'] for i in isls] + [debug_id]
    info['Dependencies']['LoadAfter'] = [i['mod_id'] for i in isls] + [debug_id]
    info['Description']['English'] = desc_en
    info['Description']['German'] = (f'DEBUG-Testwelt (R13b): Latium, generierte Inseln {display} fest auf den grossen '
                                     'Plaetzen, Insel 1 ist der einzige Startplatz. Braucht die Insel-Mods und die '
                                     'Debug-Mod (alle im Paket). Nur fuer Tests. Karte mit TAMPER von Taludas erstellt '
                                     '(MIT-Lizenz).')
    info['CreatorName'] = 'Anno 117 Inselgenerator (built with TAMPER by Taludas)'
    (map_mod / 'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    _say(progress, '[4/6] debug mod (assets.xml unlocks + Lua: money, material, Kontor status)')
    dbg = dest / f'[Debug] Generator Testmodus {tag}'
    lua = lua_script(slug, isls, [r['guid'] for r in rows], mats, opt, detect_min=len(isls),
                     max_world_islands=len(lat.islands))
    _write_debug_mod(dbg, modops_xml, lua, _modinfo_debug(debug_id, display, ids, lua_module))

    _say(progress, '[5/6] offline checks')
    report = dict(kind='r13b-debug-world', version=VERSION, ids=ids, slug=slug, map_guids=list(range(guid, guid + 7)),
                  options={k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.items()},
                  map_mod=map_mod.name, map_name=map_name(ids), debug_mod=dbg.name, debug_mod_id=debug_id,
                  islands=[dict(_isl_report(i), mod_dir=str(i['mod'])) for i in isls],
                  removed_for_continent=removed, ship_spawn=list(SHIP_SPAWN),
                  unlock=_unlock_report(rows, ops, sim, opt), materials=mats)
    report['checks'] = world_checks(dest, report)
    report['all_checks_passed'] = _all_ok(report['checks'], report['unlock']['ok'])

    _say(progress, '[6/6] ZIP + Testplan')
    zname = f'Generator-Debug-Testwelt-{tag}.zip'
    report['zip'] = zname
    report['zip_bytes'] = _zip(dest, zname, [map_mod, dbg] + [i['mod'] for i in isls])
    report['seconds'] = round(time.time() - t0, 1)
    (dest / 'Pruefbericht.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    (dest / 'Testplan.md').write_text(testplan(report) + _waived_md(report), encoding='utf-8')
    return dict(folder=str(dest), zip=zname, zip_bytes=report['zip_bytes'], map_mod=map_mod.name, debug_mod=dbg.name,
                all_checks_passed=report['all_checks_passed'], islands=ids)


def refresh_debug_world(dest, progress=None):
    """D1: rebuilds ONLY the debug mod (Lua script, assets.xml unlocks, modinfo) of an existing debug test world with
    the current script and re-runs all offline checks, ZIP and Testplan.  The map mod and the island mods stay
    byte-identical (proved by _tree_state before/after) - for a world whose islands the tester already tested, or when an
    island no longer passes the current generator gate so that `testworld` refuses to rebuild it.  Rule 6: the old
    debug mod, Pruefbericht.json and Testplan.md are moved to work/r13/old/, nothing is deleted."""
    dest = Path(dest)
    rep = json.loads((dest / 'Pruefbericht.json').read_text(encoding='utf-8'))
    assert rep.get('kind') == 'r13b-debug-world', f'{dest}: not a debug test world (map debug: karte_r5 ... --debug)'
    t0 = time.time()
    ids = rep['ids']
    tag = world_tag(ids)
    display = ' + '.join(ids)
    lua_module = f'generator_debug_{tag.replace("-", "_")}'
    map_mod, dbg = dest / rep['map_mod'], dest / rep['debug_mod']
    isls = [dict(_isl_from_report(r), mod=Path(r['mod_dir'])) for r in rep['islands']]
    keep = [map_mod] + [i['mod'] for i in isls]
    before = {str(p): _tree_state(p) for p in keep}
    old_lua = next((dbg / 'lua').glob('*.lua')).read_text(encoding='utf-8')
    m = re.search(r'\bmax_world_islands = (\d+)', old_lua)
    assert m, 'max_world_islands not found in the old debug script'
    # D1 policy for camera (off; build_camera of 1.2.0 is gone), every other option as built
    opt = dict(DEFAULTS, **{k: (tuple(v) if k == 'regions' else v) for k, v in rep['options'].items()
                            if k not in ('camera', 'build_camera')})

    _say(progress, f'[1/4] {display}: unlock set and materials from the game\'s assets.xml')
    A, rows, mats, modops_xml, ops, sim = _unlock_parts(opt)
    del A
    _say(progress, '[2/4] debug mod (new Lua script), old one -> work/r13/old')
    old = WORK / 'old' / f'{dest.name} {time.strftime("%Y%m%d-%H%M%S")} before-{VERSION}'
    old.mkdir(parents=True)
    shutil.move(str(dbg), str(old / dbg.name))
    for name in ('Pruefbericht.json', 'Testplan.md'):
        if (dest / name).exists():
            shutil.move(str(dest / name), str(old / name))
    lua = lua_script(rep['slug'], isls, [r['guid'] for r in rows], mats, opt, detect_min=len(isls),
                     max_world_islands=int(m.group(1)))
    _write_debug_mod(dbg, modops_xml, lua, _modinfo_debug(rep['debug_mod_id'], display, ids, lua_module))

    _say(progress, '[3/4] offline checks')
    rep.update(version=VERSION, options={k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.items()},
               unlock=_unlock_report(rows, ops, sim, opt), materials=mats)
    rep['checks'] = world_checks(dest, rep)
    after = {str(p): _tree_state(p) for p in keep}
    rep['checks']['map_unchanged'] = dict(ok=before == after, kept=list(before), before=before, after=after)
    rep['all_checks_passed'] = _all_ok(rep['checks'], rep['unlock']['ok'])
    _say(progress, '[4/4] ZIP + Testplan')
    rep['zip_bytes'] = _zip(dest, rep['zip'], [map_mod, dbg] + [i['mod'] for i in isls])
    rep['d1_refresh'] = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), old=str(old), seconds=round(time.time() - t0, 1),
                             note='only the debug mod was rebuilt (D1b script, no build call); map and island mods unchanged')
    (dest / 'Pruefbericht.json').write_text(json.dumps(rep, indent=2, default=str), encoding='utf-8')
    (dest / 'Testplan.md').write_text(testplan(rep), encoding='utf-8')
    return dict(folder=str(dest), zip=rep['zip'], zip_bytes=rep['zip_bytes'], map_mod=map_mod.name, debug_mod=dbg.name,
                all_checks_passed=rep['all_checks_passed'], islands=ids, old=str(old))


# ============================================================================================ debug for a whole map (R13b)

def _tree_state(folder):
    """(files, bytes, newest mtime) of a package - proof that the map package is not touched (ZIPs being written,
    *.building, are ignored)."""
    n = size = 0
    newest = 0.
    for f in Path(folder).rglob('*'):
        if f.is_file() and not f.name.endswith('.building'):
            st = f.stat()
            n, size, newest = n + 1, size + st.st_size, max(newest, st.st_mtime)
    return dict(files=n, bytes=size, newest=round(newest, 3))


def check_start_places(map_mod, isls):
    """Every Starter element of every Latium .a7tinfo (base and enlarged, 3 difficulties) is FIXED with a generated
    island of the package -> whatever start place the game picks, the player starts on a generated island."""
    import tamper_bridge as TB
    import karte_r5 as KR
    gen_paths = {i['path'] for i in isls}
    files = {}
    with TB._Tamper() as T, TemporaryDirectory(prefix='r13b-start-') as tmp:
        for stem, (tm, txt, binary) in KR._decode_all(T, Path(map_mod).resolve(), tmp).items():
            if '_latium_' not in stem:
                continue
            st = [e for e in tm.islands if e.island_type == 'Starter']
            gen = [e for e in st if e.is_fixed and e.map_file_path in gen_paths]
            files[stem] = dict(starters=len(st), generated_starters=len(gen),
                               start_islands=sorted({e.map_file_path.rsplit('/', 1)[-1] for e in gen}),
                               ok=len(st) >= 1 and len(gen) == len(st))
    return dict(ok=bool(files) and all(f['ok'] for f in files.values()), files=files)


def map_checks(dest, rep, package):
    isls = [_isl_from_report(r) for r in rep['islands']]
    dbg = dest / rep['debug_mod']
    map_mod = package / rep['map_mod']
    lua_file = next((dbg / 'lua').glob('*.lua'))
    lua = lua_file.read_text(encoding='utf-8')
    starters = [k + 1 for k, i in enumerate(isls) if i.get('starter')]
    start = starters[1] if len(starters) > 1 else (starters[0] if starters else 1)   # not simply island 1
    island_mods = [package / m for m in rep['package_island_mods']]
    return dict(paths=check_paths([dbg]), start_places=check_start_places(map_mod, isls), kontor=check_kontor_spots(isls),
                start_coast=check_start_coast(map_mod, [package]),
                lua_api=check_lua_api(lua), lua_arity=check_lua_arity(lua), lua_evidence=check_lua_evidence(lua),
                lua_test=lua_selftest(lua_file, isls, positions=[i['place'] for i in isls], start=start, extra_islands=4,
                                      options=rep.get('options')),
                modinfo=check_modinfo([dbg, map_mod] + island_mods, dbg),
                map_unchanged=dict(rep['package_state_before'], after=_tree_state(package),
                                   ok=_tree_state(package) == rep['package_state_before']))


def build_map_debug(package, kontore=None, options=None, progress=None, dest_root=None):
    """Debug retrofit for an existing map package of karte_r5 (e.g. 'Generator Karten/Karte-001-DLC'): a SEPARATE
    debug mod in '<package>-Debug/' (the map package stays byte-identical).  The map already fixes a generated island
    on every Starter place (checked), so the game's start (Start mit Kontor) lands on a generated island; the script
    finds that start island, builds a Kontor on every generated island (or the `kontore` subset: list of IDs, 'start'
    = none), keeps money/material full and unlocks all Roman buildings (ModOps + Lua).  Returns a dict like
    build_debug_world.  Interface for the GUI (R8) and for `karte_r5.py karte <seed> [--dlc] --debug`."""
    import karte_r5 as KR
    package = Path(package).resolve()
    meta = json.loads((package / 'karte-r5.json').read_text(encoding='utf-8'))
    assert meta.get('kind') == 'karte', f'{package} is not a map package of karte_r5 (pool packages have no map)'
    opt = dict(DEFAULTS, **(options or {}))
    t0 = time.time()
    state = _tree_state(package)
    map_mod = package / meta['map_mod']
    map_id = json.loads((map_mod / 'modinfo.json').read_text(encoding='utf-8'))['ModID']
    code, slug = meta['code'], meta['slug']
    placed = [a for a in meta['places'] if a['seed'] is not None]
    placed.sort(key=lambda a: a['type'] != 'Starter')                    # stable: start places first
    order = []
    for a in placed:
        if island_id(a['cls'], a['seed']) not in [island_id(o['cls'], o['seed']) for o in order]:
            order.append(a)
    ids = [island_id(a['cls'], a['seed']) for a in order]
    want_k = select_kontore(ids, kontore)
    debug_id = f'inselgenerator-debug-{slug}'
    lua_module = 'inselgenerator_debug_' + slug.replace('-', '_')
    dest = Path(dest_root or package.parent) / f'{package.name}-Debug'

    _say(progress, f'[1/5] Kontor spots of the {len(ids)} generated islands of {package.name}')
    isls = []
    for a, iid in zip(order, ids):
        info = meta['islands'][f'{a["cls"]}-{a["seed"]}']
        ks = kontor_spots_a7m(package / info['mod_folder'] / info['path'],
                              gate_bays(KR.work_dir(a['cls'], a['seed']) / 'gate.json'))
        isls.append(dict(id=iid, cls=a['cls'], seed=a['seed'], stem=info['stem'], path=info['path'],
                         mod_id=info['mod_id'], mod_folder=info['mod_folder'], guid=info.get('guid'),
                         place=list(a['pos']), place_type=a['type'], dlc=a['dlc'], label='', n=ks['n'],
                         spots=ks['spots'], spot_mode=ks['mode'], build=iid in want_k, starter=a['type'] == 'Starter'))

    _say(progress, '[2/5] unlock set and materials from the game\'s assets.xml')
    A, rows, mats, modops_xml, ops, sim = _unlock_parts(opt)
    del A

    _say(progress, '[3/5] debug mod (separate; the map package is not changed)')
    _move_aside(dest)
    dest.mkdir(parents=True)
    dbg = dest / f'[Debug] Inselgenerator Testmodus {code}'
    lua = lua_script(f'map:{slug}', isls, [r['guid'] for r in rows], mats, opt, detect_min=min(3, len(isls)))
    _write_debug_mod(dbg, modops_xml, lua, _modinfo_debug(debug_id, f'Karte {code}', ids, lua_module, kind='map',
                                                         require=[map_id]))

    _say(progress, '[4/5] offline checks (start places, Kontor spots, unlocks, Lua, modinfo, map unchanged)')
    report = dict(kind='r13b-map-debug', version=VERSION, package=str(package), code=code, map_slug=slug,
                  dlc=meta.get('dlc'), map_mod=meta['map_mod'], map_mod_id=map_id, debug_mod=dbg.name,
                  debug_mod_id=debug_id, kontore='alle' if want_k == set(ids) else sorted(want_k),
                  options={k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.items()},
                  islands=[_isl_report(i) for i in isls], package_island_mods=meta['island_mods'],
                  package_state_before=state, unlock=_unlock_report(rows, ops, sim, opt), materials=mats)
    report['checks'] = map_checks(dest, report, package)
    report['all_checks_passed'] = _all_ok(report['checks'], report['unlock']['ok'])

    _say(progress, '[5/5] ZIP (debug mod only) + Testplan')
    zname = f'Inselgenerator-Karte-{code}-Debug.zip'
    report['zip'] = zname
    report['zip_bytes'] = _zip(dest, zname, [dbg])
    report['seconds'] = round(time.time() - t0, 1)
    (dest / 'Pruefbericht.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    (dest / 'Testplan.md').write_text(testplan_map(report, meta), encoding='utf-8')
    return dict(folder=str(dest), zip=zname, zip_bytes=report['zip_bytes'], map_mod=meta['map_mod'], debug_mod=dbg.name,
                all_checks_passed=report['all_checks_passed'], islands=ids)


# ============================================================================================ offline Lua test

SELFTEST_VARIANTS = {   # D1/D1b: engine behaviours the script must cope with (all with flickering world detection)
    'debug': dict(area_api=True, start_kontor=True),            # Area:GetArea(islandID) works, start Kontor present
    'debug_noarea': dict(area_api=False, start_kontor=True),    # no area lookup: status by ControlledAreaList count
    'debug_nostart': dict(area_api=True, start_kontor=False),   # the game placed NO start Kontor (tester 18.11.)
    'normal': dict(area_api=True, start_kontor=True),           # other world: nothing may happen
}
HAND_TICK = 9000      # mock: the tester places the missing Kontors by hand at this tick


def lua_selftest(lua_path, isls, start_owned=True, positions=None, start=None, extra_islands=0, options=None):
    """Runs the generated script in Lua 5.4 (lupa) against a mock of the game API: own world -> unlocks, money,
    material, cheat-name dump, camera-free Kontor status per island; other world -> no action.  isls: dicts with
    stem/path, label, n, spots, build, starter (as for lua_script).  positions: world position of each island (default:
    XL places of the debug world); start: 1-based index of the island that owns the start Kontor (default 1, 0 = none).
    extra_islands: OG islands without generated file (map worlds).
    D1: the world detection flickers (every 2nd check 'no', later 3400 ticks of 'no' in the same world): setup must
    run exactly once, the camera must not move.  D1b: EVERY access to BuildMode / CheatBindings and every
    Cheat:TriggerCheat* counts as a forbidden build call (must stay 0); the script must not own any island by itself;
    at HAND_TICK the mock places the missing Kontors 'by hand' and the script must report every island as owned.
    Proves the script logic, not the engine behaviour."""
    sys.path.insert(0, str(WORK / 'pylib'))
    try:
        from lupa import LuaRuntime
    except ImportError:
        return dict(ok=False, error='lupa missing (python -m pip install --target work/r13/pylib lupa)')
    import zusatzinsel as Z
    opt = dict(DEFAULTS, **(options or {}))
    positions = [tuple(p) for p in (positions or Z.XL_POSITIONS[:len(isls)])]
    if start is None:
        start = 1 if start_owned else 0
    out = {}
    for world, var in SELFTEST_VARIANTS.items():
        st = start if var['start_kontor'] else 0
        lua = LuaRuntime(unpack_returned_tuples=True)
        lua.execute(MOCK_LUA)
        lua.execute(f"MOCK.world = '{'normal' if world == 'normal' else 'debug'}'; MOCK.start = {int(st)}; "
                    f"MOCK.area_api = {'true' if var['area_api'] else 'false'}")
        for k, i in enumerate(isls):
            x, z = positions[k]
            lua.execute(f"MOCK.add_island('{i.get('label') or ''}', '{i['path']}', {x}, {z}, {int(i.get('n', N))})")
        for k in range(extra_islands):
            lua.execute(f"MOCK.add_island('', 'data/base/og_{k}.a7m', {-5000 - 1000 * k}, -5000, 256)")
        lua.execute(f'MOCK.hand_n = {len(isls)}')
        mod = lua.execute(Path(lua_path).read_text(encoding='utf-8'))
        lua.globals().M_UNDER_TEST = mod
        # phase 1: until setup finished (short flicker), phase 2: long 'no' in the same world, phase 3: hand placement
        lua.execute(f'''
          local t = 0
          local function run(n) for _ = 1, n do t = t + 1 MOCK.t = t
            if t == {HAND_TICK} then MOCK.place_by_hand() end
            M_UNDER_TEST:Tick() end end
          while not MOCK.setup_finished and t < 40000 do run(100) end
          run(600)
          MOCK.long_flicker = true run(3400) MOCK.long_flicker = false
          if t < {HAND_TICK} then run({HAND_TICK} - t) end
          run(1500)''')
        res = lua.eval('MOCK.result()')
        out[world] = {k: (list(v.values()) if hasattr(v, 'values') else v) for k, v in dict(res).items()}
        out[world]['start'] = st

    def judge(d, area_api):
        logs = [str(t) for t in d.get('logs', [])]
        st = d['start']
        need = [(k + 1, i.get('id', i['stem'])) for k, i in enumerate(isls)
                if (i.get('build', True) or i.get('starter')) and k + 1 != st]
        hand_hint = all(any(f'island {k} ({iid}):' in t and 'place the Kontor by hand' in t for t in logs)
                        for k, iid in need)
        now_owned = (not area_api) or all(any(f'island {k} ({iid}): now owned' in t for t in logs) for k, iid in need)
        all_owned = any('every island is owned by the player' in t for t in logs)
        start_ok = (not st or any(f'island {st} (' in t and 'owned by the player (Kontor present)' in t for t in logs)
                    or not area_api)
        nostart_ok = st or not isls[0].get('starter') or not area_api or any(
            'island 1 (' in t and 'WITHOUT the start Kontor' in t for t in logs)
        cheats = any('cheat names (logged for research, none triggered): 3 in total' in t
                     and 'TakeOverIsland' in t for t in logs)
        if not opt['kontors']:
            # With guidance disabled, the mock still places warehouses at HAND_TICK.
            # The script must leave that placement alone and emit no guidance/status lines.
            quiet = not any(t.startswith(('island ', 'Kontor step:')) for t in logs)
            hand_hint = now_owned = all_owned = start_ok = nostart_ok = quiet
        if not opt['cheat_names']:
            cheats = not any('cheat names (logged for research' in t for t in logs)
        once = d['detected'] == 1 and d['left'] == 0 and d['setup_finished'] == 1
        r = dict(no_build_call=d['build_calls'] == 0 and d['cheat_triggers'] == 0,
                 script_owned_nothing=d['owned_before_hand'] == (1 if st else 0),
                 camera_still=d['camera'] == 0, setup_once=once, hand_hint=hand_hint, now_owned=now_owned,
                 all_owned_logged=all_owned, start_status=bool(start_ok), nostart_logged=bool(nostart_ok),
                 cheat_names=cheats)
        r['ok'] = bool(all(r.values()) and d['errors'] == 0 and d['money'] >= 1e9 and d['unlocked'] > 0
                       and d['material_adds'] > 0 and d['owned'] == len(isls))
        return r
    n = out['normal']
    verdict = {w: judge(out[w], SELFTEST_VARIANTS[w]['area_api']) for w in SELFTEST_VARIANTS if w != 'normal'}
    d = out['debug']
    res = dict(debug=d, variants={w: out[w] for w in SELFTEST_VARIANTS if w not in ('debug', 'normal')}, normal=n,
               verdict=verdict, start=start, hand_tick=HAND_TICK,
               ok=bool(all(v['ok'] for v in verdict.values())
                       and n['unlocked'] == 0 and n['build_calls'] == 0 and n['money_adds'] == 0 and n['errors'] == 0
                       and n['detected'] == 0 and n['camera'] == 0 and not n['logs']))
    return res


MOCK_LUA = r'''
MOCK = { islands = {}, unlocked = {}, n_unlock = 0, money = 1000, money_adds = 0, material_adds = 0,
         camera = 0, errors = 0, owned = {}, look = nil, logs = {}, toggles = 0, t = 0, detected = 0, left = 0,
         setup_finished_n = 0, build_calls = 0, cheat_triggers = 0, owned_before_hand = -1, hand_n = 0 }
function print(s)
  table.insert(MOCK.logs, s)
  if string.find(s, 'failed') or string.find(s, 'refused') then MOCK.errors = MOCK.errors + 1 end
  if string.find(s, 'detected', 1, true) and string.find(s, 'debug world', 1, true) then MOCK.detected = MOCK.detected + 1 end
  if string.find(s, 'left the debug world', 1, true) then MOCK.left = MOCK.left + 1 end
  if string.find(s, 'setup finished', 1, true) then MOCK.setup_finished = true MOCK.setup_finished_n = MOCK.setup_finished_n + 1 end
end
-- world detection flickers like in the game (answer depends on the island in view): every 2nd 300-tick check and the
-- long_flicker phase see no generated island, the island list itself (count) stays the same
local function flicker() return MOCK.long_flicker or (MOCK.t % 600 == 301) end
local function rect(x, z, n) return { MinX = x, MinZ = z, MaxX = x + n, MaxZ = z + n,
  Width = function(self) return n end } end
Island = { AllIslandIDs = {} }
local eco = { store = {} }
function eco:GetStorageCapacity(g) return 50 end
function eco:GetStorageAmount(g) return self.store[g] or 0 end
function eco:AddAmount(g, n) self.store[g] = (self.store[g] or 0) + n MOCK.material_adds = MOCK.material_adds + 1 end
local function newArea(i) return { HasAreaEconomy = true, Economy = eco, isValid = function() return true end,
  AreaOwnerIsCurrentParticipant = true, CityName = 'City ' .. i } end
Participants = { ControlledAreaList = {} }
local function own(i)
  if MOCK.owned[i] then return end
  MOCK.owned[i] = true
  table.insert(Participants.ControlledAreaList, newArea(i))
end
function MOCK.add_island(label, path, x, z, n)
  if MOCK.world ~= 'debug' then label = 'OTHER_' .. label; path = 'data/other.a7m' end
  local isl = { IslandLabel = label, IslandFilename = path, BoundingRect = rect(x, z, n),
                isValid = function() return true end, x = x, z = z, n = n }
  table.insert(MOCK.islands, isl)
  table.insert(Island.AllIslandIDs, #MOCK.islands)
  -- the start island is owned from the start (start Kontor of the game)
  if #MOCK.islands == MOCK.start and MOCK.world == 'debug' then own(MOCK.start) end
end
-- the tester places the missing Kontors by hand (generated islands only)
function MOCK.place_by_hand()
  local n = 0
  for i = 1, #MOCK.islands do if MOCK.owned[i] then n = n + 1 end end
  MOCK.owned_before_hand = n
  if MOCK.world == 'debug' then for i = 1, MOCK.hand_n do own(i) end end
end
local function islandAt(x, z)
  for i, isl in ipairs(MOCK.islands) do
    if x >= isl.x and x < isl.x + isl.n and z >= isl.z and z < isl.z + isl.n then return i end
  end
  return nil
end
local INVALID = { isValid = function() return false end }
function Island:GetIslandByLabel(label)
  if flicker() then return INVALID end
  for _, isl in ipairs(MOCK.islands) do if label ~= '' and isl.IslandLabel == label then return isl end end
  return INVALID
end
function Island:GetIsland(id) if flicker() then return INVALID end return MOCK.islands[id] end
Unlock = {}
function Unlock:IsUnlocked(g) return MOCK.unlocked[g] == true end
function Unlock:UnlockNet(g) MOCK.unlocked[g] = true MOCK.n_unlock = MOCK.n_unlock + 1 end
Economy = { MetaStorage = {} }
function Economy.MetaStorage:GetStorageAmount(g) return MOCK.money end
function Economy.MetaStorage:AddAmount(g, n) MOCK.money = MOCK.money + n MOCK.money_adds = MOCK.money_adds + 1 end
Area = { IsCurrentAreaValidIsland = true }
setmetatable(Area, { __index = function(t, k)
  if k == 'Current' then
    local i = MOCK.look and islandAt(MOCK.look[1], MOCK.look[3])
    return { isValid = function() return i ~= nil end, IsOwnedByCurrentParticipant = i ~= nil and MOCK.owned[i] == true,
             AreaOwnerIsCurrentParticipant = i ~= nil and MOCK.owned[i] == true, HasAreaEconomy = true, Economy = eco }
  end end })
-- area of an island by island ID (only in the area_api variants)
function Area:GetArea(id)
  if not MOCK.area_api then error('GetArea: no area for this id') end
  return { isValid = function() return MOCK.islands[id] ~= nil end, IsOwnedByCurrentParticipant = MOCK.owned[id] == true }
end
local function forbidden(name)
  return setmetatable({}, { __index = function(t, k)
    MOCK.build_calls = MOCK.build_calls + 1
    return function() error(name .. '.' .. k .. ' is forbidden (no proven call)') end
  end })
end
BuildMode = forbidden('BuildMode')
CheatBindings = forbidden('CheatBindings')
Cheat = { GlobalCheats = { IgnoreBuildingCosts = false }, CheatNames = { 'AddMoney', 'TakeOverIsland', 'SpawnShip' } }
function Cheat.GlobalCheats:ToggleIgnoreBuildingCosts() self.IgnoreBuildingCosts = not self.IgnoreBuildingCosts MOCK.toggles = MOCK.toggles + 1 end
function Cheat.GlobalCheats:ToggleUnlockAllForHumans() MOCK.toggles = MOCK.toggles + 1 end
function Cheat:TriggerCheatByName(n) MOCK.cheat_triggers = MOCK.cheat_triggers + 1 end
function Cheat:TriggerCheat(n) MOCK.cheat_triggers = MOCK.cheat_triggers + 1 end
function Cheat:TriggerCheatByNameWithArgs(n, a) MOCK.cheat_triggers = MOCK.cheat_triggers + 1 end
rdmath = { Vector3 = function(x, y, z) return { x, y, z } end }
rdgs = { CameraFxBlend = function(eye, at, up, d) return { at = at } end }
SessionCamera = { HasRunningCameraFx = false }
function SessionCamera:SetCameraFx(fx) MOCK.look = fx.at MOCK.camera = MOCK.camera + 1 end
Game = { PlayTime = 120000 }
function MOCK.result()
  local owned = 0
  for i = 1, #MOCK.islands do if MOCK.owned[i] then owned = owned + 1 end end
  return { money = MOCK.money, money_adds = MOCK.money_adds, unlocked = MOCK.n_unlock, material_adds = MOCK.material_adds,
           camera = MOCK.camera, owned = owned, errors = MOCK.errors, toggles = MOCK.toggles, logs = MOCK.logs,
           detected = MOCK.detected, left = MOCK.left, setup_finished = MOCK.setup_finished_n,
           build_calls = MOCK.build_calls, cheat_triggers = MOCK.cheat_triggers, owned_before_hand = MOCK.owned_before_hand }
end
'''


# ============================================================================================ Testplan (German)

def _install_steps(n_ids):
    return f"""## Installation (von Hand, nur fuer den Test)
1. Alle Ordner aus dem ZIP nach `Dokumente\\Anno 117 - Pax Romana\\mods\\` kopieren (vorhandene gleichnamige Ordner
   vorher wegschieben, nicht loeschen).
2. Im aktiven Profil (`mods\\profiles\\<ActiveProfile>.txt`) die {n_ids} ModIDs aktivieren (kein `#` davor).
3. Anno komplett neu starten.
"""


TROUBLE = """## Wenn etwas nicht klappt (bitte melden, mit Bild)
- Log: `Dokumente\\Anno 117 - Pax Romana\\log\\` bzw. `mods\\mod-loader.log`, Zeilen mit `[GeneratorDebug]`
  (z. B. `unlock: ... UnlockNet`, `island 2 (L-0086): no Kontor yet - place the Kontor by hand`,
  `Kontor status: ...`, `start island WITHOUT the start Kontor of the game`, `island ... not found`).
- **Bitte die Zeilen `cheat names ...` woertlich mitschicken** (Liste der Spiel-Cheats, nur protokolliert, nichts
  ausgeloest) - daraus wird geprueft, ob es einen belegbaren Weg gibt, Inseln ohne Handarbeit zu uebernehmen.
- Das Skript baut KEINEN Kontor (kein belegter Lua-Bauaufruf, siehe reports/generator/d1-debugskript.md). Kontore auf
  den Inseln 2..n: mit dem Schiff hinfahren und von Hand bauen - kostet dank Debug-Mod nichts. Die Kontorstellen
  (lokal in Kacheln) stehen in der Tabelle oben und in `Pruefbericht.json` -> `islands[].kontor_spots`.
- Aquaedukt gesperrt: Log-Zeile `aqueduct basin ... unlocked: false` melden.
- Immer nur EINE Debug-Mod gleichzeitig aktiv lassen. Debug-Mod nach dem Test im Profil wieder deaktivieren (`#`
  davor): ihre Freischaltungen (assets.xml) wirken sonst in JEDEM Spiel (Geld/Kontore nur in ihrer Welt).
"""


def _expect_common(rep):
    aq = ', '.join(f'{r["guid"]} {r["name"]}' for r in rep['unlock']['aqueduct'][:8])
    return f"""- **Geld:** oben ca. 1.000.000.000 Denare, sinkt nicht dauerhaft (wird alle ~10 Ticks aufgefuellt).
- **Material:** im Kontor-Lager Holz, Ziegel, Beton, Mosaike, Marmor, Granit usw. immer am Lagerlimit (auf jeder
  Insel mit Kontor).
- **Bau-Menue:** alle {rep['unlock']['count']} roemischen Gebaeude/Menues ohne Bevoelkerungsstufe baubar, **insbesondere
  Aquaedukt** (Becken, Leitung, Verteiler: {aq}).
- Test: Aquaedukt-Becken an einen Fluss setzen, Leitung ziehen - ohne vorher Einwohner zu haben.
"""


def lage_rows(rep):
    """e59a: Testplan table 'Insel | Klasse | Lage in Spielrichtung | Kontor' (template place -> map side, Kontor:
    start Kontor of the game on island 1, else the first spot by hand in world coordinates)."""
    out = []
    for k, i in enumerate(rep['islands']):
        pos = tuple(i['position'])
        size = 768 if i['cls'] == 'K' else 512
        s = i['kontor_spots'][0] if i.get('kontor_spots') else None
        if k == 0:
            kontor = 'Start-Kontor des Spiels (Start mit Kontor = Standard)'
        elif s is not None:
            kontor = (f'von Hand: Bucht {s.get("bay", "?")}, Welt {pos[0] + s["x"]:.0f}/{pos[1] + s["z"]:.0f} '
                      f'(lokal {s["x"]:.1f}/{s["z"]:.1f})')
        else:
            kontor = 'von Hand (keine Stelle gemessen)'
        land = f', {i["land_tiles"]} Land-Kacheln' if i.get('land_tiles') else ''
        out.append(f'| {k + 1} `{i["label"]}` {i["id"]}{" (Start, groesste Insel)" if k == 0 else ""} | '
                   f'{i["cls"]}{land} | {lage(pos, size)} (Platz {pos}) | {kontor} |')
    return '\n'.join(out)


def testplan(rep):
    isls = rep['islands']
    first = isls[0]
    rows = '\n'.join(f'| {k + 1} | {i["id"]} | {i["generator"]} | `{i["label"]}` | {tuple(i["position"])} | '
                     f'{"ja" if i["build"] or k == 0 else "nein"} | {len(i["kontor_spots"])} '
                     f'({i["spot_mode"]}), erste lokal {i["kontor_spots"][0]["x"]:.1f}/{i["kontor_spots"][0]["z"]:.1f} |'
                     for k, i in enumerate(isls))
    dlc = any(i['cls'] in ('VM', 'VS', 'K') for i in isls)
    mods = ''.join(f"| `{i['mod_folder']}` | `{i['mod_id']}` | Insel-Mod {i['id']} ({'aus dem Cache' if i['reused'] else 'neu gebaut'}) |\n"
                   for i in isls)
    return f"""# Debug-Testwelt {' + '.join(i['id'] for i in isls)} - Testplan (R13b)

**Nur zum Testen generierter Inseln.** Nicht installiert. Paket: `{rep['zip']}` ({rep['zip_bytes'] / 1e6:.1f} MB).
Offline-Pruefungen: `Pruefbericht.json` (`all_checks_passed = {rep['all_checks_passed']}`).

## Inhalt
| Ordner | ModID | Zweck |
|---|---|---|
| `{rep['map_mod']}` | `{rep['slug']}` | Karte (TAMPER, Latium 2304): generierte Inseln fest, Insel 1 einziger Startplatz |
| `{rep['debug_mod']}` | `{rep['debug_mod_id']}` | Debug-Mod: alles freigeschaltet, Geld/Material unendlich, Kontor-Status |
{mods}
| Nr. | Insel | Generator | Label | Platz (Vorlage) | Kontor gewuenscht | Kontorstellen |
|---|---|---|---|---|---|---|
{rows}
{"" if not rep.get('removed_for_continent') else chr(10) + "Fuer den Kontinent entfernte Zufallsplaetze: " + str(rep['removed_for_continent']) + chr(10)}
## Wo liegt welche Insel
Startinsel = **groesste generierte Insel** ({first['id']}; der Kontinent K startet nie). Lage auf der Karte genordet
(+z = oben/Norden, +x = rechts/Osten, wie GUI-Karte und Inselvorschau; die Spielkamera kann gedreht sein).

| Insel | Klasse | Lage in Spielrichtung | Kontor |
|---|---|---|---|
{lage_rows(rep)}

{_install_steps(2 + len(isls))}
{"**Vulkan-DLC noetig:** VM/VS/K-Inseln benutzen DLC-Material (Prophecies of Ash). Ohne DLC diese Inseln nicht in die Testwelt nehmen." + chr(10) if dlc else ""}
## Spielstart
- *Neues Spiel -> Sandbox*, Karte **"{rep['map_name']}"**, Region Latium.
- **KI-Gegner: keine** (die Karte hat nur einen Startplatz). Piraten egal.
- Schwierigkeit: *Start mit Kontor* = **Standard** (an), *Startschiffe* = Standard, *Startinselgroesse* = **Gross**.

## Was du nach dem Start sehen musst (in dieser Reihenfolge)
1. **Start auf Insel 1 ({first['id']}):** das Spiel startet mit Kontor und Schiff auf/an `{first['label']}`
   (Vorlagenplatz {tuple(first['position'])}); das Startschiff liegt im Kanal davor (Spawnpunkt {tuple(rep['ship_spawn'])}).
   Den Start-Kontor setzt das SPIEL (Regel *Start mit Kontor*), nicht das Skript.
2. **Nach ca. 5-10 Sekunden** meldet das Debug-Skript genau EINMAL `debug world ... detected (latched ...)`, schaltet
   frei und protokolliert pro Insel den Besitz: `island 1 (...): owned by the player (Kontor present) - start Kontor of
   the game` bzw. `island <n> (<ID>): no Kontor yet - place the Kontor by hand (Testplan spot bay ...)`, dazu
   `Kontor status: <k> of <n> islands owned`.  Die Kamera bewegt sich dabei NICHT und springt auch spaeter nie.
3. **Kontore 2..n von Hand:** mit dem Startschiff zu jeder weiteren Insel fahren und an der Kontorstelle (Tabelle oben,
   erste Stelle lokal) bzw. jeder Kuestenstelle mit gruener Bauvorschau einen Kontor bauen (kostenlos).  Danach meldet
   das Log `island <n> (<ID>): now owned by the player` und zum Schluss `every island is owned by the player`.
{_expect_common(rep)}
{TROUBLE}"""


def testplan_map(rep, meta):
    isls = rep['islands']
    st = rep['checks']['start_places']
    rows = '\n'.join(f'| {k + 1} | {i["id"]} | {i["place_type"]}{" (DLC)" if i["dlc"] else ""} | {tuple(i["place"])} | '
                     f'{"ja" if i["build"] else "nein"} | {len(i["kontor_spots"])} ({i["spot_mode"]}) |'
                     for k, i in enumerate(isls))
    starters = [i['id'] for i in isls if i['starter']]
    return f"""# Debug-Testmodus fuer die Karte {rep['code']} - Testplan (R13b)

**Nur zum Testen.** Nicht installiert. Die normale Karte `{Path(rep['package']).name}` bleibt unveraendert (Pruefung
`map_unchanged`); der Debug-Modus ist eine **eigene Mod** `{rep['debug_mod_id']}` im ZIP `{rep['zip']}`
({rep['zip_bytes'] / 1e6:.2f} MB). Offline-Pruefungen: `Pruefbericht.json` (`all_checks_passed = {rep['all_checks_passed']}`).

## Inhalt
| Ordner | ModID | Zweck |
|---|---|---|
| `{rep['debug_mod']}` | `{rep['debug_mod_id']}` | Debug-Mod (`Require` = Karten-Mod `{rep['map_mod_id']}`): alles frei, Geld/Material unendlich, Kontore |
| (aus `{Path(rep['package']).name}`) `{rep['map_mod']}` + {len(rep['package_island_mods'])} Insel-Mods | `{rep['map_mod_id']}` | Karte unveraendert |

Startplaetze der Karte (alle mit generierten Inseln belegt, geprueft in {len(st['files'])} Latium-Dateien): {', '.join(starters)}.
Kontore gewuenscht (von Hand, Skript meldet den Besitz): {rep['kontore'] if rep['kontore'] != 'alle' else 'auf allen ' + str(len(isls)) + ' generierten Inseln'}.

| Nr. | Insel | Platz | Position | Kontor gewuenscht | Kontorstellen |
|---|---|---|---|---|---|
{rows}

## Installation (von Hand, nur fuer den Test)
1. Das normale Kartenpaket wie im Testplan der Karte installieren (Karten-Mod + alle Insel-Mods aus
   `{Path(rep['package']).name}`), zusaetzlich den Ordner `{rep['debug_mod']}` aus `{rep['zip']}` nach
   `Dokumente\\Anno 117 - Pax Romana\\mods\\` kopieren.
2. Im aktiven Profil die Karten-Mod, alle Insel-Mods und `{rep['debug_mod_id']}` aktivieren.
3. Anno komplett neu starten.
{"4. Vulkan-DLC: Mit DLC laedt die grosse Karte (Kontinent + Vulkaninseln); ohne DLC nur der Grundteil - das Skript ueberspringt fehlende Inseln (`not found` im Log)." if rep.get('dlc') else ""}

## Spielstart
- *Neues Spiel -> Sandbox*, Karte **"{meta['display']}"**, Region Latium.
- **KI-Gegner: keine** (sonst belegen KI-Spieler Startinseln, auf denen du dann kein Kontor bauen kannst).
- Schwierigkeit: *Start mit Kontor* = **Standard** (an), *Startschiffe* = Standard.

## Was du nach dem Start sehen musst
1. **Start auf einer generierten Insel:** das Spiel waehlt einen der {len(starters)} Startplaetze ({', '.join(starters)}) -
   alle tragen generierte Inseln; das Start-Kontor steht dort.
2. **Nach ca. 5-10 Sekunden** protokolliert das Debug-Skript pro Insel den Besitz (`owned by the player` bzw.
   `no Kontor yet - place the Kontor by hand`), ohne die Kamera zu bewegen; danach springt sie nie.
3. **Kontore von Hand:** das Skript baut keinen Kontor (kein belegter Lua-Bauaufruf).  Mit dem Schiff zu den Inseln
   mit "Kontor gewuenscht = ja" fahren und von Hand bauen (kostenlos); das Log meldet `now owned by the player`.
{_expect_common(rep)}
{TROUBLE}"""


# ============================================================================================ CLI

def selftest(seeds, start_owned=True):
    """Lua logic test for any island list without building a package (e.g. XL-0145,L-0086: Kontor status, no build)."""
    import zusatzinsel as Z
    isls = []
    ids = parse_ids(seeds)
    slots = testworld_slots(['XL' if parse_id(i)[0] == 'G3' else parse_id(i)[0] for i in ids])
    for k, iid in enumerate(ids):
        src = island_source(iid, build=False)
        cls, seed = parse_id(iid)
        a7m = (Path(src['export'](None)) / src['path']) if cls == 'G3' else None
        if a7m is None:
            import karte_r5 as KR
            if cls == 'K':
                a7m = KR.work_dir('K', seed) / 'k768' / src['path']
            else:
                a7m = KR.build_src(cls, seed) / (KR.XL_STEM + '.a7m')
        ks = kontor_spots_a7m(a7m, gate_bays(src['gate']))
        isls.append(dict({x: v for x, v in src.items() if x not in ('export', 'gate')}, label=LABEL.format(k + 1),
                         spots=ks['spots'], n=ks['n'], build=True, starter=k == 0,
                         position=list(Z.XL_POSITIONS[slots[k]])))
    tag = world_tag(ids)
    path = WORK.parent / 'r13b' / 'selftest' / f'generator_debug_{tag.replace("-", "_")}.lua'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lua_script(f'gen-debug-{tag}', isls, [PROBE_GUID, 19723], [2174, 2176], dict(DEFAULTS),
                               detect_min=len(isls), max_world_islands=13), encoding='utf-8')
    return lua_selftest(path, isls, positions=[i['position'] for i in isls], start=1 if start_owned else 0)


def check(package_dir):
    """Offline checks of a debug folder again (world or map debug); rewrites nothing."""
    package_dir = Path(package_dir).resolve()
    rep = json.loads((package_dir / 'Pruefbericht.json').read_text(encoding='utf-8'))
    if rep.get('kind') == 'r13b-map-debug':
        checks = map_checks(package_dir, rep, Path(rep['package']))
    elif rep.get('kind') == 'r13b-debug-world':
        checks = world_checks(package_dir, rep)
    else:
        raise ValueError(f'{package_dir}: old R13 report ({rep.get("kind")}) - rebuild it with testworld')
    checks['modops'] = simulate_modops((package_dir / rep['debug_mod'] / 'data/base/config/export/assets.xml')
                                       .read_text(encoding='utf-8'))
    unlock_ok = not checks['modops']['problems'] and not checks['modops']['still_locked_after']
    return dict(all_checks_passed=_all_ok(checks, unlock_ok), checks=checks)


def _opt(argv, key, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    if argv[0] == 'testworld':
        res = build_debug_world(argv[1], kontore=_opt(argv, '--kontore'), build='--no-build' not in argv)
        print(json.dumps(res, indent=2))
        return 0 if res['all_checks_passed'] else 2
    if argv[0] == 'refresh':
        res = refresh_debug_world(argv[1])
        print(json.dumps(res, indent=2))
        return 0 if res['all_checks_passed'] else 2
    if argv[0] == 'karte':
        res = build_map_debug(argv[1], kontore=_opt(argv, '--kontore'))
        print(json.dumps(res, indent=2))
        return 0 if res['all_checks_passed'] else 2
    if argv[0] == 'selftest':
        res = selftest(argv[1], start_owned='--no-start-kontor' not in argv)
        print(json.dumps({k: v for k, v in res.items() if k in ('ok', 'verdict')} |
                         dict(debug={k: v for k, v in res['debug'].items()}), indent=2, default=str))
        return 0 if res['ok'] else 2
    if argv[0] == 'check':
        res = check(argv[1])
        print(json.dumps(res, indent=2, default=str))
        return 0 if res['all_checks_passed'] else 2
    if argv[0] == 'unlocks':
        A = Assets()
        rows = unlock_set(('Roman',), A)
        by = {}
        for r in rows:
            by[r['template']] = by.get(r['template'], 0) + 1
        print(json.dumps(dict(count=len(rows), by_template=dict(sorted(by.items(), key=lambda kv: -kv[1])),
                              aqueduct=[r for r in rows if 'queduct' in (r['name'] or '')],
                              materials=construction_materials(A)), indent=2))
        return 0
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
