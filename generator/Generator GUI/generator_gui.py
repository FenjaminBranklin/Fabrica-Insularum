"""Generator 4 / R8: Windows GUI of the island generator (seed -> island -> gate -> mod package), all modes.

    python generator_gui.py                       start the GUI
    python generator_gui.py --seed 13 [--size L]  start with a seed loaded
    python generator_gui.py --seed 13 --screenshot out.png    load, save a screenshot of the window, exit
    python generator_gui.py --seed 22 --generate [--all-layers] [--screenshot a.png,b.png --shot-delay 200,500]
    python generator_gui.py --seed 22 --oneclick --mods-dir <test mods folder>   R1: "Generate + install" for tests
    options for tests/screenshots: --tab single|modes|gallery|testworld|mods  --lang de|en  --dlc
                                   --mods-dir <folder> (not saved)  --mode karte|pool|tamper  --mode-seed n  --start-mode
                                   --cancel-after <s> (N5: press Cancel after s seconds)

Views (R8): single island (region, size XL/L/M/S, VM/VS with the volcano DLC tick, layers, gate, export), map / pool /
TAMPER modes, night batch + gallery with favourites, test world (R13 debug tick), installed generator mods.
Language German/English (R12, settings 'lang').  Seed codes to share (seedcode.py).

Long work runs in a worker process (gui_worker.py, its output read by a background thread); the GUI stays usable.
Install into the game only on request: an existing mod folder is MOVED to a backup folder, never deleted.
"""
import datetime
import glob
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gui_i18n                    # noqa: E402
import gui_theme                   # noqa: E402
import gui_mods                    # noqa: E402
import gui_tabs                    # noqa: E402
import gui_p5e_tk                  # noqa: E402  P5E: map-build progress rows + live gallery
import gui_preview                 # noqa: E402
import seedcode                    # noqa: E402
import update_check                # noqa: E402
from gui_i18n import T, num, yesno  # noqa: E402

FROZEN = getattr(sys, 'frozen', False)
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
SETTINGS = APP_DIR/'settings.json'
GAME_NAME = 'Anno 117 - Pax Romana'
MAP = 720                                   # map view size in pixels
TILES = 512                                 # XL; other classes use the size of their layers
NO_WINDOW = 0x08000000 if os.name == 'nt' else 0
SIZES = gui_tabs.CLASSES
from product import NAME, TAGLINE, VERSION as APP_VERSION

# expected seconds per pipeline stage (Generator 3 report, section 5) - only for the progress bar
EXPECT = {'makro': 120., 'makro_cached': 2., 'terrain': 95., 'build': 195., 'package': 40., 'package_check': 35.,
          'gate': 6., 'render': 6., 'publish': 75., 'layers': 8., 'island': 500., 'tamper': 40., 'testworld': 90.,
          'favexport': 120.}


def stage_text(name):
    return {'start': T('Starte Python ...', 'Starting Python ...'),
            'makro': T('Makroplan (Umriss, Buchten, Gebirge, Abfluss)', 'Macro plan (outline, bays, mountains, drainage)'),
            'terrain': T('Gelände (OG-Quilt, Flüsse, Küsten, OG-Slots)', 'Terrain (OG quilt, rivers, coasts, OG slots)'),
            'build': T('Build (a7m, Materialien, Props, Gitter)', 'Build (a7m, materials, props, grids)'),
            'package': T('Export / Paket', 'Export / package'),
            'package_check': T('Paketprüfung (Pool-Simulation)', 'Package check (pool simulation)'),
            'gate': T('Qualitäts-Gate', 'Quality gate'), 'render': T('Offline-Render', 'Offline render'),
            'publish': T('Mod-Paket + ZIP', 'Mod package + ZIP'), 'layers': T('Kartenlayer berechnen', 'Computing map layers'),
            'island': T('Insel bauen (Plan, Gelände, Build, Gate)', 'Building island (plan, terrain, build, gate)'),
            'tamper': T('TAMPER-Export', 'TAMPER export'), 'select': T('Inselwahl', 'Choosing islands'),
            'batch': T('Nacht-Batch', 'Night batch'), 'zip': 'ZIP',
            'testworld': T('Testwelt bauen', 'Building test world')}.get(name, name)


def step_names():
    """N5: the steps shown as chips for every island build (worker gui_worker.island_step)."""
    return (('plan', 'Plan'), ('terrain', T('Gelände', 'Terrain')), ('coast', T('Küste', 'Coast')),
            ('export', T('Export', 'Export')), ('gate', T('Prüfung', 'Check')))


def step_text(key):
    return dict(step_names()).get(key, T('fertig', 'done') if key == 'done' else key)


# N5: share of one build attempt per step (A1 ledgers XL-0001/L-0001/M-1062: terrain incl. coast ~55 %, build ~25 %,
# package + gate ~15 %) - only for the remaining-time estimate of a single island
STEP_SHARE = {'plan': .05, 'terrain': .33, 'coast': .22, 'export': .25, 'gate': .15}
CLASS_SECONDS = {'XL': 800., 'L': 800., 'M': 582., 'S': 573., 'VM': 814., 'VS': 700., 'K': 596.}   # = gui_worker


def kind_text(kind):
    return {'generate': T('Generieren', 'generate'), 'publish': T('Export', 'export'), 'layers': 'Layer',
            'island': T('Insel', 'island'), 'export_island': T('Export', 'export'), 'karte': T('Karte', 'map'),
            'pool': 'Pool', 'tamper': 'TAMPER', 'batch': 'Batch', 'favexport': T('Favoriten-Export', 'favourites export'),
            'testworld': T('Testwelt', 'test world')}.get(kind, kind)


GATE = [  # key, German, English (order of the table)
    ('city_compact_tiles', 'Stadtkern: größtes Rechteck (Kacheln)', 'City core: largest rectangle (tiles)'),
    ('buildable_land_tiles', 'Bauflächen Land (Kacheln)', 'Building land (tiles)'),
    ('harbour_curves', 'Häfen (Hafenkurven)', 'Harbours (harbour curves)'),
    ('kontor_bays', 'Buchten mit Kontor-Stelle', 'Bays with a Kontor site'),
    ('og_river_sites', 'Flussplätze als OG-Standort', 'River slots on OG sites'),
    ('og_mine_sites', 'Bergbauplätze als OG-Standort', 'Mine slots on OG sites'),
    ('plain_grade_p90', 'Steigung Ebene p90 (m/Kachel)', 'Plain slope p90 (m/tile)'),
    ('plain_steep_share', 'Anteil steile Baufläche', 'Share of steep building land'),
    ('wall_share', 'Anteil Wände Inland', 'Share of inland walls'),
    ('dune', 'Dünenanteil Küste', 'Dune share of the coast'),
    ('land_blocked', 'Wasserweg-Sperre Land', 'Waterway block land'),
    ('open_sea_blocked', 'Wasserweg-Sperre offenes Meer', 'Waterway block open sea'),
    ('land_in_ocean', 'Sperr-Lücken am Meer', 'Block gaps at sea'),
    ('package_valid', 'Mod-Paket gültig', 'Mod package valid'),
    ('optik_shallow_seams', 'Gerade Ausschnittkanten Flachwasser (je 100 Kacheln Küste)',
     'Straight cut edges in shallow water (per 100 coast tiles)'),
    ('river_dams_per_100', 'Sanddämme quer im Fluss (je 100 Kacheln)', 'Sand dams across the river (per 100 tiles)'),
    ('river_core_hump', 'Buckel im Flussbett (Anteil)', 'Humps in the river bed (share)'),
    ('river_mouth_flare', 'Mündung: Aufweitung', 'Mouth: widening'),
    ('river_junction_ratio', 'Zusammenfluss: Breite Neben-/Hauptfluss', 'Junction: width tributary/main river'),
    ('river_mouth_out', 'Mündung: Fluss läuft ins Meer hinaus (Kacheln)', 'Mouth: river runs out into the sea (tiles)'),
    ('dry_tiles_min', 'Landfläche mindestens', 'Land area at least'),
    ('dry_tiles_max', 'Landfläche höchstens', 'Land area at most'),
    ('map_size', 'Kartengröße wie OG', 'Map size like OG'),
    ('structure_like_template', 'Aufbau wie OG-Vorlage', 'Structure like the OG template'),
    ('og_mine_sites_min', 'Bergbauplätze OG-Standort >= OG-Maximum der Klasse', 'Mine slots on OG sites >= OG class maximum'),
    ('og_river_sites_min', 'Flussplätze OG-Standort >= OG-Maximum der Klasse', 'River slots on OG sites >= OG class maximum'),
    ('own_river_fill_zero', 'Flussplätze ohne OG-Standort (Rest, muss 0 sein)', 'River slots without OG site (rest, must be 0)'),
    ('slot_objects_mine', 'Bergbau-Slotobjekte in der Insel', 'Mine slot objects in the island'),
    ('slot_objects_river', 'Fluss-Slotobjekte in der Insel', 'River slot objects in the island'),
    ('volcanic_material_set', 'Vulkan: Materialset', 'Volcanic: material set'),
    ('volcanic_old_role_ids', 'Vulkan: alte Material-IDs', 'Volcanic: old material ids'),
    ('volcanic_tree_share', 'Vulkan: Baumanteil', 'Volcanic: tree share'),
    ('volcanic_dlc_rock_props', 'Vulkan: DLC-Felsen', 'Volcanic: DLC rocks'),
    ('volcanic_buildable_min', 'Vulkan: Bauland mindestens', 'Volcanic: building land at least'),
    ('plateau_steps', 'Plateaus: Terrassenstufen im Bauland', 'Plateaus: terrace steps in the building land'),
    ('step_share', 'Plateaus: Anteil Terrassenhang', 'Plateaus: share of terrace slopes'),
    ('reach_share', 'Aquädukt: Bauland mit Wasser von einem Bergplatz', 'Aqueduct: building land reached from a mountain slot'),
    ('reach_fed', 'Aquädukt: Bauland am Wasserkanal (S, M, Vulkan)', 'Aqueduct: building land next to a channel (S, M, volcanic)'),
    # N2: F1 / F2 / F3 rows of the A1 -> F3 pipeline (XL, L)
    ('f1_mine_count', 'F1: Bergbauplätze (Anzahl)', 'F1: mine slots (count)'),
    ('f1_mine_gap', 'F1: Abstand der Bergbauplätze', 'F1: gap between mine slots'),
    ('f1_mine_flanks', 'F1: Minen je Bergflanke', 'F1: mines per mountain flank'),
    ('f1_mine_relief', 'F1: Minen ohne Bergrelief', 'F1: mines without mountain relief'),
    ('f1_massif_sources', 'F1: Flussquellen nicht im Massiv', 'F1: river sources outside a massif'),
    ('f1_og_waterfalls', 'F1: Quellen ohne OG-Wasserfall', 'F1: sources without OG waterfall'),
    ('f1_one_source_per_system', 'F1: Quellen je Flusssystem', 'F1: sources per river system'),
    ('f1_raster_system_sources', 'F1: Flusssysteme ohne Quelle', 'F1: river systems without source'),
    ('f1_coastal_length', 'F1: Flusslänge an der Küste (Anteil)', 'F1: river length along the coast (share)'),
    ('f1_coastal_cells', 'F1: Flusszellen an der Küste (Anteil)', 'F1: river cells along the coast (share)'),
    ('f1_steep_green', 'F1: grüne Steilwände (je 1000)', 'F1: green steep walls (per 1000)'),
    ('f1_steep_nonrock', 'F1: Steilhang ohne Fels (Kacheln)', 'F1: steep slope without rock (tiles)'),
    ('f2_river_course', 'F2: Flussverlauf durchs Landesinnere', 'F2: river course through the interior'),
    ('f3_mine_own_body', 'F3: Minen ohne eigenen echten Berg', 'F3: mines without their own real mountain'),
    ('f3_mine_access', 'F3: Minen ohne Zugang vom Bauland', 'F3: mines without access from the building land'),
    ('f3_river_access', 'F3: Flussplätze ohne Zugang vom Bauland', 'F3: river slots without access from the building land'),
]


def gate_text(key):
    for k, de, en in GATE:
        if k == key:
            return T(de, en)
    return key


def layers_def():   # key, label, colour (RGBA) - masks; markers are drawn as canvas items
    return [('build', T('Bauflächen Land', 'Building land'), (70, 215, 70, 125)),
            ('maritime', T('Bauflächen am Wasser', 'Building land at the water'), (0, 215, 255, 150)),
            ('zone', T('Berge', 'Mountains'), (150, 90, 40, 120)),
            ('river', T('Flüsse', 'Rivers'), (20, 70, 255, 230)),
            ('mines', T('Bergbauplätze', 'Mine slots'), (235, 60, 40, 255)),
            ('rivslots', T('Flussplätze', 'River slots'), (255, 255, 255, 255)),
            ('ports', T('Häfen', 'Harbours'), (255, 210, 0, 255)),
            ('city', T('Stadtkern (größtes Rechteck)', 'City core (largest rectangle)'), (255, 120, 0, 255))]


# N2: XL and L are built by the current generator pipeline A1 -> A4 -> K1 -> V2/V3 -> F1 -> F2 -> F3 (konstrukt_a1,
# the same child and seed folder as `python konstrukt_a1.py generate <cls> <seed>`); N2_PIPELINE_OFF=1 = R8 behaviour.
A1_GUI = os.environ.get('N2_PIPELINE_OFF') != '1'


def island_type(seed, size='XL'):
    """R3b island type from the seed - identical to stadtkern_r3b.island_type (sha256, share XL .7 / L .5 / M .1),
    copied here because the GUI process does not import the generator modules."""
    import hashlib
    share = {'XL': .7, 'L': .5, 'M': .1}.get(size, 0.)
    h = hashlib.sha256(f'r3b-island-type:{size}:{int(seed)}'.encode()).digest()
    return 'stadtkern' if int.from_bytes(h[:8], 'little')/2.**64 < share else 'zerklueftet'


def type_text(kind):
    return {'stadtkern': T('Stadtkern', 'city core'), 'zerklueftet': T('zerklüftet', 'rugged')}.get(kind, kind)


# ------------------------------------------------------------------ settings, folders, interpreter
def load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_settings(s):
    try:
        SETTINGS.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding='utf-8')
    except OSError:
        return False
    return True


def find_ws(settings):
    """<WS> = folder with generator_v3.py: the parent of the GUI folder (script or EXE), else the saved choice."""
    for p in [APP_DIR.parent, APP_DIR, APP_DIR.parent.parent, Path(settings.get('ws', ''))]:
        if p and (p/'generator_v3.py').is_file():
            return p
    return None


def _documents_dirs():
    out = []
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r'Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders') as k:
            out.append(Path(os.path.expandvars(winreg.QueryValueEx(k, 'Personal')[0])))
    except OSError:
        pass
    home = Path.home()
    out += [home/'Documents', home/'Dokumente', home/'OneDrive'/'Documents', home/'OneDrive'/'Dokumente']
    return out


def find_mods_dir():
    for d in _documents_dirs():
        p = d/GAME_NAME/'mods'
        if p.is_dir() or (d/GAME_NAME).is_dir():
            return p
    return None


def _steam_libraries():
    libs = []
    for base in (Path('C:/Program Files (x86)/Steam'), Path('C:/Program Files/Steam')):
        vdf = base/'steamapps/libraryfolders.vdf'
        if vdf.is_file():
            libs.append(base)
            try:
                import re
                for m in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(encoding='utf-8', errors='replace')):
                    libs.append(Path(m.group(1).replace('\\\\', '\\')))
            except OSError:
                pass
    return libs


def find_game_dir():
    cands = []
    try:
        import winreg
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Ubisoft\Launcher\Installs', 0,
                                    winreg.KEY_READ | view) as k:
                    for i in range(winreg.QueryInfoKey(k)[0]):
                        with winreg.OpenKey(k, winreg.EnumKey(k, i)) as sub:
                            cands.append(Path(winreg.QueryValueEx(sub, 'InstallDir')[0]))
            except OSError:
                pass
    except ImportError:
        pass
    cands.append(Path('C:/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games')/GAME_NAME)
    cands += [lib/'steamapps/common'/GAME_NAME for lib in _steam_libraries()]
    for c in cands:
        if (c/'maindata/config.rda').is_file():
            return c
    return None


def child_env():
    """Environment for pipeline processes: without the PyInstaller/Tcl variables of the EXE."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(('_PYI', '_MEI', 'TCL_', 'TK_'))}
    env.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    return env


def python_ok(exe, ws):
    """The interpreter must import the pipeline's packages (scipy lives in <WS>/work/python-packages via ogdata)."""
    try:
        r = subprocess.run([str(exe), '-c', 'import sys; sys.path.insert(0, %r); import ogdata, numpy, scipy, PIL' % str(ws)],
                           capture_output=True, timeout=90, cwd=str(ws), env=child_env(), creationflags=NO_WINDOW)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_python(settings, ws):
    """Interpreter for the pipeline (needs numpy/scipy/PIL).  As a script: the running one; as EXE: search."""
    cands = []
    if not FROZEN:
        exe = Path(sys.executable)
        cands.append(exe.with_name('python.exe') if exe.name.lower() == 'pythonw.exe' else exe)
    if settings.get('python'):
        cands.append(Path(settings['python']))
    for name in ('python', 'python3', 'py'):
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
    cands += [Path(p) for p in sorted(glob.glob('C:/Python3*/python.exe'), reverse=True)]
    cands += [Path(p) for p in sorted(glob.glob(os.path.expandvars(r'%LOCALAPPDATA%\Programs\Python\Python3*\python.exe')), reverse=True)]
    seen = set()
    for c in cands:
        key = str(c).lower()
        if key in seen or 'windowsapps' in key:
            continue
        seen.add(key)
        if c.is_file() and (not FROZEN or python_ok(c, ws)):
            return c
    return None


# ------------------------------------------------------------------ install with backup (never deletes)
def install_mod(src_mod, mods_dir, backup_root, log=None):
    """Copy the mod folder into the game's mods folder.  An existing folder of the same name is MOVED to
    <backup_root>/<name> <timestamp> first (project rule like work/installed-backup-1.x: move, never delete).
    Enabling in the active mod profile is done by the caller (gui_mods.activate_mod)."""
    src_mod, mods_dir, root = Path(src_mod).resolve(), Path(mods_dir), Path(backup_root)
    if not (src_mod/'modinfo.json').is_file():
        raise RuntimeError(T(f'kein Mod-Ordner (modinfo.json fehlt): {src_mod}', f'not a mod folder (modinfo.json missing): {src_mod}'))
    mods_dir.mkdir(parents=True, exist_ok=True)
    target = mods_dir/src_mod.name
    backup = None
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    if target.exists():
        root.mkdir(parents=True, exist_ok=True)
        backup = root/f'{src_mod.name} {stamp}'
        n = 1
        while backup.exists():
            backup = root/f'{src_mod.name} {stamp}-{n}'
            n += 1
        shutil.move(str(target), str(backup))
    tmp = mods_dir/f'.{src_mod.name}.installing'
    if tmp.exists():                                   # left over from an aborted install: keep it, as backup
        root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(root/f'{tmp.name} {stamp}'))
    shutil.copytree(src_mod, tmp)
    tmp.rename(target)
    files = sum(1 for p in target.rglob('*') if p.is_file())
    entry = dict(time=stamp, source=str(src_mod), target=str(target), backup=str(backup) if backup else None, files=files)
    if log is not None:
        with open(log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False)+'\n')
    return entry


# ------------------------------------------------------------------ worker process
DISK_RESERVE_GB = 5.


def need_gb(kind, args):
    """Rough disk need of a job in GiB (island build ~0.6 GiB: terrain.pkl 140 MB + build/package; map package +
    ZIP ~3 GiB, R8: the DLC map ZIP step stopped at 41 GiB free)."""
    a = [str(x) for x in (args or [])]

    def opt(k, d):
        return a[a.index(k)+1] if k in a else d
    if kind in ('island', 'generate'):
        return 1.
    if kind in ('export_island', 'publish', 'tamper'):
        return .6
    if kind == 'batch':
        try:
            lo, hi = a[1].split('-')
            return .6*(int(hi)-int(lo)+1)
        except (IndexError, ValueError):
            return 2.
    if kind == 'pool':
        return 1.5+.8*int(opt('--n', 2))*len(opt('--sizes', 'S,M,L,XL').split(','))
    if kind == 'karte':
        return 14. if '--dlc' in a else 10.
    if kind == 'testworld':
        return 3.
    if kind == 'favexport':
        return .3*max(1, len(a[0].split(','))) if a else 1.
    return .5


def disk_free_gb(path):
    try:
        return shutil.disk_usage(str(path)).free/2**30
    except OSError:
        return None


DLC_TEMPLATES = ('roman_dlc01_island_medium_01', 'roman_dlc_01_island_small_01')   # R2: continent stays OG, its files are not needed


def dlc_missing(ws, game_dir=None):
    """What the volcano DLC options need but is not there: the OG volcanic templates read from the installation
    (<WS>/work/r4a/og/.../pool/<template>/*.a7m, used by vulkan_r4 / kontinent_r4) and, if the game folder is known,
    DLC01 data in the installation."""
    miss = []
    if ws is not None:
        pool = Path(ws)/'work/r4a/og/data/dlc01/provinces/roman/islands/pool'
        for tpl in DLC_TEMPLATES:
            gone = [ext for ext in ('.a7m', '.a7minfo') if not (pool/tpl/(tpl+ext)).is_file()]
            if gone:
                miss.append(T(f'{tpl}: {"/".join(gone)} fehlt in {pool/tpl} (aus dem Spiel neu extrahieren)',
                              f'{tpl}: {"/".join(gone)} missing in {pool/tpl} (extract again from the game)'))
    if game_dir is not None and Path(game_dir).is_dir():
        md = Path(game_dir)/'maindata'
        if md.is_dir() and not any('dlc01' in f.name.lower() or 'dlc_01' in f.name.lower() for f in md.iterdir()):
            miss.append(T(f'keine DLC01-Daten in {md}', f'no DLC01 data in {md}'))
    return miss


class Job:
    """One worker process; a background thread reads its stdout into a queue (the GUI polls it)."""

    def __init__(self, python, ws, args):
        self.q = queue.Queue()
        self.args = args
        env = child_env()
        self.proc = subprocess.Popen([str(python), '-u', str(ws/'Generator GUI'/'gui_worker.py')]+[str(a) for a in args],
                                     cwd=str(ws), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.PIPE if args[:1] == ['karte'] else subprocess.DEVNULL,   # P5E: 'compose'
                                     env=env, creationflags=NO_WINDOW, text=True, encoding='utf-8', errors='replace')
        self.cancelled = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip('\n')
            if line.startswith('@@'):
                try:
                    self.q.put(('event', json.loads(line[2:])))
                    continue
                except ValueError:
                    pass
            self.q.put(('line', line))
        self.q.put(('exit', self.proc.wait()))

    def cancel(self):
        """N5: stop the worker and every descendant (the island builds run 3 levels deep: worker -> konstrukt_a1 ->
        run_v16 / build).  The tree is listed BEFORE the kill (Toolhelp snapshot), killed with taskkill /T, and every
        listed process that survives is killed alone - so no orphaned build keeps running or writing."""
        self.cancelled = True
        if self.proc.poll() is not None:
            return
        self.cancelling = True
        tree = process_tree(self.proc.pid)
        subprocess.run(['taskkill', '/PID', str(self.proc.pid), '/T', '/F'], capture_output=True, creationflags=NO_WINDOW)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        left = []
        for _ in range(10):
            left = [p for p in tree if pid_alive(p)]
            if not left:
                break
            for p in left:
                subprocess.run(['taskkill', '/PID', str(p), '/F'], capture_output=True, creationflags=NO_WINDOW)
            time.sleep(.5)
        self.kill_report = T(f'{len(tree)+1} Prozesse beendet, {len(left)} übrig.', f'{len(tree)+1} processes stopped, {len(left)} left.')


def process_tree(pid):
    """PIDs of all descendants of pid (Windows Toolhelp32 snapshot; empty elsewhere)."""
    if os.name != 'nt':
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class PE(ctypes.Structure):
            _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                        ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD),
                        ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                        ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_char*260)]
        k32 = ctypes.windll.kernel32
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = k32.CreateToolhelp32Snapshot(2, 0)
        pe = PE()
        pe.dwSize = ctypes.sizeof(PE)
        kids = {}
        ok = k32.Process32First(wintypes.HANDLE(snap), ctypes.byref(pe))
        while ok:
            kids.setdefault(pe.th32ParentProcessID, []).append(pe.th32ProcessID)
            ok = k32.Process32Next(wintypes.HANDLE(snap), ctypes.byref(pe))
        k32.CloseHandle(wintypes.HANDLE(snap))
        out, stack = [], [pid]
        while stack:
            for c in kids.get(stack.pop(), []):
                if c not in out and c != pid:
                    out.append(c)
                    stack.append(c)
        return out
    except Exception:
        return []


def pid_alive(pid):
    if os.name != 'nt':
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))         # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                             # STILL_ACTIVE
    except Exception:
        return False


# ------------------------------------------------------------------ the window
class App(gui_tabs.TabsMixin, gui_p5e_tk.P5EMixin):
    def __init__(self, root, seed=None, screenshot=None, generate=False, shot_delay=6., all_layers=False, opts=None):
        self.root = root
        self.opts = opts = dict(opts or {})
        self.settings = load_settings()
        gui_i18n.set_lang(opts.get('lang') or self.settings.get('lang', 'en'))
        self.app_dir = APP_DIR
        self.thumb_dir = APP_DIR/'thumbs'
        self.ws = find_ws(self.settings)
        root.title(NAME+f' ({APP_VERSION})')
        if not getattr(root, '_n5_placed', False):          # N5: fits 1680x1050 (zoomed) and larger screens
            root._n5_placed = True
            root.geometry(self.settings.get('geometry') or '1600x1000+20+5')
            if self.settings.get('zoomed', root.winfo_screenheight() < 1100):
                try:
                    root.state('zoomed')
                except tk.TclError:
                    pass
        root.minsize(1250, 820)
        gui_theme.apply(root, APP_DIR)                     # N5: Anno 117 blue (TAMPER palette), gold accents, fonts
        gui_theme.set_icon(root, APP_DIR)
        self.islands = {}                                   # N5: running islands {id: step event}
        self.job_results = []                               # N5: islands finished in this job [(id, passed)]
        self.job = None
        self.job_kind = None
        self.job_seed = None
        self.job_size = None
        self.python = None
        self.seed = None
        self.view_dir = None
        self.layers = None
        self.gate = None
        self.base = {}
        self.layer_vars = {}
        self.photo = None
        self.render_photo = None
        self.tiles = TILES
        self.progress = dict(stage=None, t0=0., done=0., total=1., expect=1., start=0.)
        self.after_publish_install = False
        self.mods_dir = Path(opts['mods_dir']) if opts.get('mods_dir') else (
            Path(self.settings['mods_dir']) if self.settings.get('mods_dir') else find_mods_dir())
        self.game_dir = Path(self.settings['game_dir']) if self.settings.get('game_dir') else find_game_dir()
        self._build_ui()
        gui_theme.panelize_all(root)
        if opts.get('dlc'):
            self.dlc_var.set(True)
        if opts.get('size'):
            self.size_var.set(opts['size'])
        self._dlc_changed()
        if opts.get('mode_seed'):
            self.mode_seed.set(str(opts['mode_seed']))
        if opts.get('mode'):
            self.mode_var.set(opts['mode'])
            self._mode_changed()
        if self.ws is None:
            self.root.after(200, self.ask_ws)
        else:
            self.python = find_python(self.settings, self.ws)
            self.refresh_seeds()
        self._show_dirs()
        self.refresh_mods()
        self.root.after(150, self.poll)
        self.root.after(0, self._start_update_check)
        self.root.after(400, self.refresh_gallery)
        if seed is not None and self.ws is not None:
            self.seed_var.set(str(seed))
            self.root.after(300, lambda: self.load_seed(seed) if self.seed is None else None)
        root.protocol('WM_DELETE_WINDOW', self.close)
        if opts.get('tab'):
            self.main_tabs.select(self.tab_index.get(opts['tab'], 0))
        if generate and seed is not None and self.ws is not None:
            self.root.after(800, lambda: self._start_generate(seed))
        if opts.get('oneclick') and seed is not None and self.ws is not None:   # R1 test hook: press "Generate + install"
            self.root.after(1500, self.generate_install)
        if opts.get('start_mode'):
            self.root.after(800, {'testworld': self.start_testworld, 'gallery': self.start_batch}.get(opts.get('tab'), self.start_mode))
        if screenshot:
            paths = screenshot.split(',')
            delays = [float(v) for v in str(shot_delay).split(',')]
            for i, (pth, dl) in enumerate(zip(paths, delays)):
                self.root.after(int(dl*1000), lambda pth=pth, last=(i == len(paths)-1): self.screenshot(pth, last))
        if all_layers:
            self.root.after(200, lambda: self._all_layers(True))
        if opts.get('cancel_after'):                 # N5 test hook: press Cancel after n seconds (no question)
            self.root.after(int(float(opts['cancel_after'])*1000), lambda: self.cancel(ask=False))

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        r = self.root
        # N5 header band (TAMPER-like): title, region, volcano DLC, seed code, language
        head = ttk.Frame(r, style='Head.TFrame', padding=(14, 4, 12, 4))
        head.pack(side='top', fill='x')
        ttk.Label(head, text=NAME, style='Title.TLabel').pack(side='left')
        ttk.Label(head, text=TAGLINE, style='Sub.TLabel').pack(side='left', padx=(6, 22), pady=(8, 0))
        ttk.Label(head, text=T('Region:', 'Region:'), style='PHead.TLabel').pack(side='left')
        self.region_var = tk.StringVar(value='LAT')
        ttk.Radiobutton(head, text='Latium', value='LAT', variable=self.region_var, style='Panel.TRadiobutton').pack(side='left', padx=(6, 2))
        alb = ttk.Radiobutton(head, text='Albion', value='ALB', variable=self.region_var, state='disabled',
                              style='Panel.TRadiobutton')
        alb.pack(side='left', padx=(6, 16))
        gui_theme.tip(alb, T('Albion kommt mit Release 2.', 'Albion is coming with release 2.'))
        self.dlc_var = tk.BooleanVar(value=bool(self.settings.get('dlc', False)))
        dlc_cb = ttk.Checkbutton(head, text=T('Vulkan-DLC (Prophecies of Ash)', 'Volcano DLC (Prophecies of Ash)'), variable=self.dlc_var,
                                 command=self._dlc_changed, style='Panel.TCheckbutton')
        dlc_cb.pack(side='left', padx=(0, 4))
        self.dlc_warn = ttk.Label(head, text='', style='PWarn.TLabel')
        self.dlc_warn.pack(side='left', padx=(0, 12))
        self._dlc_tip = gui_theme.Tooltip(self.dlc_warn, '')
        gui_theme.tip(dlc_cb, T('Schaltet die Vulkaninseln VM/VS und die Karte mit Kontinent frei. Braucht das DLC und die '
                                'daraus gelesenen Vorlagen (wird beim Einschalten geprüft).',
                                'Unlocks volcano islands VM/VS and the map with the continent. Needs the DLC and the templates '
                                'read from it (checked when switched on).'))
        lang = ttk.Frame(head, style='Head.TFrame')
        lang.pack(side='right')
        ttk.Label(lang, text=T('Sprache:', 'Language:'), style='Panel.TLabel').pack(side='left')
        self.lang_var = tk.StringVar(value='Deutsch' if gui_i18n.LANG == 'de' else 'English')
        lc = ttk.Combobox(lang, textvariable=self.lang_var, values=('Deutsch', 'English'), width=9, state='readonly')
        lc.pack(side='left', padx=4)
        lc.bind('<<ComboboxSelected>>', lambda e: self.switch_lang())
        cf = ttk.Frame(head, style='Head.TFrame')
        cf.pack(side='right', padx=(0, 18))
        ttk.Label(cf, text=T('Seed-Code:', 'Seed code:'), style='PHead.TLabel').pack(side='left')
        self.code_var = tk.StringVar(value='')
        ce = ttk.Entry(cf, textvariable=self.code_var, width=25, font='AnnoCode')
        ce.pack(side='left', padx=6)
        ce.bind('<Return>', lambda ev: self.apply_code())
        gui_theme.tip(ce, T('Region-Größe-Seed-Version-Prüfzeichen. Einfügen + Übernehmen stellt alles ein.',
                            'Region-size-seed-version-check characters. Paste + Apply sets everything.'))
        ttk.Button(cf, text=T('Übernehmen', 'Apply'), command=self.apply_code).pack(side='left')
        ttk.Button(cf, text=T('Kopieren', 'Copy'), command=lambda: self.copy_text(self.code_var.get())).pack(side='left', padx=4)
        ttk.Frame(r, style='Separator.TFrame', height=2).pack(side='top', fill='x')

        # row 2: size, seed, generate (single island) | progress panel shared by all jobs
        top = ttk.Frame(r, padding=(12, 5, 12, 4))
        top.pack(side='top', fill='x')
        ctl = ttk.Frame(top)
        ctl.pack(side='left', anchor='n', pady=(4, 0))
        ttk.Label(ctl, text=T('Größe:', 'Size:'), style='Big.TLabel').pack(side='left')
        self.size_var = tk.StringVar(value=self.settings.get('size', 'XL'))
        self.size_cb = ttk.Combobox(ctl, textvariable=self.size_var, values=SIZES, width=4, state='readonly', font='AnnoField')
        self.size_cb.pack(side='left', padx=(6, 12))
        self.size_cb.bind('<<ComboboxSelected>>', lambda e: self._size_changed())
        gui_theme.tip(self.size_cb, T('Inselklasse: XL/L/M/S (Latium), VM/VS/K (Vulkaninseln, Kontinent) nur mit Vulkan-DLC.',
                                      'Island class: XL/L/M/S (Latium), VM/VS/K (volcanic islands, continent) only with '
                                      'the volcano DLC.'))
        ttk.Label(ctl, text='Seed:', style='Big.TLabel').pack(side='left')
        self.seed_var = tk.StringVar()
        e = ttk.Combobox(ctl, textvariable=self.seed_var, width=7, font='AnnoField', values=self._history())
        e.pack(side='left', padx=(6, 4))
        e.bind('<Return>', lambda ev: self.load_seed_from_field())
        e.bind('<<ComboboxSelected>>', lambda ev: self.load_seed_from_field())
        self.seed_cb = e
        gui_theme.tip(e, T('Seed-Verlauf: die zuletzt geladenen/erzeugten Seeds dieser Größe (Liste aufklappen).',
                           'Seed history: the seeds of this size loaded/generated last (open the list).'))
        ttk.Button(ctl, text=T('Zufallsseed', 'Random seed'), command=self.random_seed).pack(side='left', padx=4)
        self.btn_gen = ttk.Button(ctl, text=T('Generieren', 'Generate'), command=self.generate, style='Accent.TButton')
        self.btn_gen.pack(side='left', padx=4, ipadx=8)
        # R1: one click = generate -> export -> install into the mods folder + own mod profile
        self.btn_oneclick = ttk.Button(ctl, text=T('Erzeugen + installieren', 'Generate + install'),
                                       command=self.generate_install, style='Accent.TButton')
        self.btn_oneclick.pack(side='left', padx=4, ipadx=8)
        gui_theme.tip(self.btn_oneclick, T('Ein Klick: Insel bauen, als Mod exportieren, in den Mod-Ordner kopieren und im '
                                           'Mod-Profil aktivieren (eigenes Profil "inselgenerator", siehe Export). '
                                           'Danach nur Anno starten und eine neue Partie beginnen.',
                                           'One click: build the island, export it as a mod, copy it into the mods folder '
                                           'and enable it in the mod profile (own profile "inselgenerator", see Export). '
                                           'Then just start Anno and begin a new game.'))
        gui_theme.tip(self.btn_gen, T('Baut die Insel im Hintergrund (Plan, Gelände, Küste, Export, Prüfung). Die Oberfläche '
                                      'bleibt bedienbar; Abbrechen stoppt den ganzen Prozessbaum.',
                                      'Builds the island in the background (plan, terrain, coast, export, check). The window '
                                      'stays usable; Cancel stops the whole process tree.'))
        self.btn_load = ttk.Button(ctl, text=T('Laden', 'Load'), command=self.load_seed_from_field)
        self.btn_load.pack(side='left', padx=4)
        self._build_progress(top)

        logf = ttk.Frame(r, padding=(12, 2, 12, 6))
        logf.pack(side='bottom', fill='x')
        self.log = tk.Text(logf, height=3, font='AnnoMono', bg=gui_theme.LOG_BG, fg=gui_theme.LOG_FG, state='disabled',
                           relief='flat', padx=6, pady=3, highlightthickness=1, highlightbackground=gui_theme.BORDER)
        self.log.pack(fill='x')

        self.main_tabs = ttk.Notebook(r, padding=(10, 0, 10, 2))
        self.main_tabs.pack(side='top', fill='both', expand=True)
        self.tab_index = {}
        self.build_modes_tab(self.main_tabs)       # R2 (0.12.0): island pool first (main user path), then single island
        self.tab_index['modes'] = 0
        body = ttk.Frame(self.main_tabs, padding=(0, 6, 0, 0))
        self.main_tabs.add(body, text=T('Einzelinsel', 'Single island'))
        self.tab_index['single'] = 1
        self._build_single(body)
        self.build_gallery_tab(self.main_tabs)
        self.tab_index['gallery'] = 2
        self.build_testworld_tab(self.main_tabs)
        self.tab_index['testworld'] = 3
        self.build_mods_tab(self.main_tabs)
        self.tab_index['mods'] = 4
        self.main_tabs.bind('<<NotebookTabChanged>>', lambda e: self._tab_changed())
        self._update_header = head
        self._update_banners = []
        self._build_update_settings()

    def _build_update_settings(self):
        menu = tk.Menu(self.root, tearoff=False)
        settings_menu = tk.Menu(menu, tearoff=False)
        self._check_updates = tk.BooleanVar(master=self.root, value=self.settings.get(update_check.ENABLED_KEY, True))
        settings_menu.add_checkbutton(label=T('Nach Updates suchen', 'Check for updates'),
                                      variable=self._check_updates, command=self._toggle_update_check)
        menu.add_cascade(label=T('Einstellungen', 'Settings'), menu=settings_menu)
        self.root.configure(menu=menu)

    def _toggle_update_check(self):
        self.settings[update_check.ENABLED_KEY] = self._check_updates.get()
        save_settings(self.settings)
        self._show_update_notice()

    def _start_update_check(self):
        # The release overlay sets APP_VERSION from the package's VERSION file.
        if not hasattr(self, '_update_results'):
            self._update_results = queue.SimpleQueue()
            self._available_update = None
            version = '0.12.2' if APP_VERSION == 'N5' else APP_VERSION
            update_check.start_check(version, self.settings, save_settings, self._update_results)
        self._show_update_notice()

    def _poll_update_check(self):
        if not hasattr(self, '_update_results'):
            return
        try:
            kind, data = self._update_results.get_nowait()
        except queue.Empty:
            return
        if kind == 'error':
            self.log_line(T('Update-Prüfung fehlgeschlagen: ', 'Update check failed: ') + data)
        else:
            self._available_update = data
            self._show_update_notice()

    def _dismiss_update_notice(self):
        self._available_update = None
        self._show_update_notice()

    def _show_update_notice(self):
        for banner in self._update_banners:
            banner.destroy()
        self._update_banners.clear()
        release = getattr(self, '_available_update', None)
        if release is None or not self.settings.get(update_check.ENABLED_KEY, True):
            return
        version, url = release
        parents = [self._update_header]
        start_page = getattr(self, 'start_page', None)
        if start_page is not None:
            parents.append(start_page.frame)
        for parent in parents:
            banner = ttk.Frame(parent, style='Panel.TFrame')
            banner.pack(side='top', fill='x', before=parent.pack_slaves()[0])
            self._update_banners.append(banner)
            title = T('Update verfügbar', 'Update available')
            ttk.Label(banner, style='Panel.TLabel', text=f'{title}: {version} -').pack(side='left')
            ttk.Button(banner, text=T('Herunterladen', 'Download'), style='PLink.TButton',
                       command=lambda: webbrowser.open(url)).pack(side='left')
            close = ttk.Button(banner, text='x', width=2, style='PLink.TButton', command=self._dismiss_update_notice)
            close.pack(side='left', padx=(6, 0))
            gui_theme.tip(close, T('Update-Hinweis ausblenden', 'Dismiss update notice'))

    # ---------------------------------------------------------------- N5 progress panel
    def _build_progress(self, parent):
        """Shared progress for every job: headline ('island 4 of N done'), step chips Plan > Terrain > Coast > Export >
        Check, elapsed + remaining time, bar, detail line (running islands / messages), Cancel."""
        pf = ttk.Frame(parent, style='Prog.TFrame', padding=(12, 4, 12, 4))
        pf.pack(side='left', fill='x', expand=True, padx=(16, 0))
        l1 = ttk.Frame(pf, style='Prog.TFrame')
        l1.pack(side='top', fill='x')
        self.prog_title = tk.StringVar(value=T('Bereit.', 'Ready.'))
        title_lbl = ttk.Label(l1, textvariable=self.prog_title, style='ProgBig.TLabel')
        self.btn_cancel = ttk.Button(l1, text=T('✕ Abbrechen', '✕ Cancel'), command=self.cancel, state='disabled',
                                     style='Danger.TButton')
        self.btn_cancel.pack(side='right', padx=(10, 0))
        gui_theme.tip(self.btn_cancel, T('Beendet den Vorgang mit allen Kindprozessen. Fertige Inseln bleiben im Cache und '
                                         'werden beim nächsten Lauf wiederverwendet; eine halb gebaute Insel zählt nicht.',
                                         'Stops the job with all child processes. Finished islands stay in the cache and are '
                                         'reused next time; a half-built island does not count.'))
        self.prog_time = tk.StringVar(value='')
        ttk.Label(l1, textvariable=self.prog_time, style='Prog.TLabel').pack(side='right')
        chips = ttk.Frame(l1, style='Prog.TFrame')
        chips.pack(side='right', padx=(12, 14))          # packed before the headline: a long headline is clipped, not the chips
        self.step_lbls = {}
        for i, (key, txt) in enumerate(step_names()):
            if i:
                ttk.Label(chips, text='›', style='ProgDim.TLabel').pack(side='left', padx=2)
            lb = ttk.Label(chips, text=txt, style='StepTodo.TLabel')
            lb.pack(side='left')
            self.step_lbls[key] = lb
        title_lbl.pack(side='left', fill='x', expand=True)
        self.pbar = ttk.Progressbar(pf, maximum=1000, length=400, style='Horizontal.TProgressbar')
        self.pbar.pack(side='top', fill='x', pady=(4, 2))
        l3 = ttk.Frame(pf, style='Prog.TFrame')
        l3.pack(side='top', fill='x')
        self.stage_var = tk.StringVar(value=T('Bereit.', 'Ready.'))
        ttk.Button(l3, text=T('Log kopieren', 'Copy log'), style='PLink.TButton',
                   command=lambda: self.copy_text(self.log.get('1.0', 'end-1c'))).pack(side='right')
        ttk.Button(l3, text=T('Logordner öffnen', 'Open log folder'), style='PLink.TButton',
                   command=self.open_log_dir).pack(side='right')
        ttk.Label(l3, textvariable=self.stage_var, style='ProgDim.TLabel').pack(side='left', anchor='w')

    def _set_steps(self, cur=None, bad=False):
        order = [k for k, _ in step_names()]
        idx = order.index(cur) if cur in order else (len(order) if cur == 'done' else -1)
        for i, k in enumerate(order):
            st = 'StepTodo.TLabel'
            if i < idx:
                st = 'StepDone.TLabel'
            elif i == idx:
                st = 'StepBad.TLabel' if bad else 'StepNow.TLabel'
            self.step_lbls[k].configure(style=st)

    def _build_single(self, body):
        # left: seed list
        left = ttk.Frame(body)
        left.pack(side='left', fill='y')
        self.seed_list_lbl = ttk.Label(left, text='')
        self.seed_list_lbl.pack(anchor='w')
        self.seed_tree = ttk.Treeview(left, columns=('seed', 'res', 'build'), show='headings', height=28, selectmode='browse')
        for c, t, w in (('seed', 'Seed', 50), ('res', 'Gate', 95), ('build', T('Baufl.', 'Land'), 60)):
            self.seed_tree.heading(c, text=t)
            self.seed_tree.column(c, width=w, anchor='center')
        self.seed_tree.tag_configure('pass', foreground=gui_theme.OK)
        self.seed_tree.tag_configure('fail', foreground=gui_theme.BAD)
        self.seed_tree.pack(side='top', fill='y', expand=True)
        self.seed_tree.bind('<<TreeviewSelect>>', self._seed_selected)
        ttk.Button(left, text=T('Liste aktualisieren', 'Refresh list'), command=self.refresh_seeds).pack(side='top', fill='x', pady=(4, 0))

        # centre: map with layers
        mid = ttk.Frame(body, padding=(10, 0))
        mid.pack(side='left', fill='both')
        self.tabs = ttk.Notebook(mid, style='Sub.TNotebook')
        self.tabs.pack(side='top')
        mapf = ttk.Frame(self.tabs)
        self.canvas = tk.Canvas(mapf, width=MAP, height=MAP, bg=gui_theme.CANVAS, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind('<Motion>', self._hover)
        self.tabs.add(mapf, text=T('Karte (wie Spielkarte, Norden oben)', 'Map (like the game map, north up)'))
        rendf = ttk.Frame(self.tabs)
        self.render_label = ttk.Label(rendf, text=T('Kein Render vorhanden.', 'No render available.'), anchor='center')
        self.render_label.pack(fill='both', expand=True)
        self.tabs.add(rendf, text=T('Offline-Render', 'Offline render'))
        self.hover_var = tk.StringVar(value='')
        ttk.Label(mid, textvariable=self.hover_var).pack(side='top', anchor='w')

        # right: layers, gate, export
        right = ttk.Frame(body)
        right.pack(side='left', fill='both', expand=True)
        lf = ttk.LabelFrame(right, text='Layer', padding=6)
        lf.pack(side='top', fill='x')
        bf = ttk.Frame(lf)
        bf.pack(side='top', fill='x')
        ttk.Label(bf, text=T('Grundbild:', 'Base image:')).pack(side='left')
        self.base_var = tk.StringVar(value='top')
        for key, t in (('top', T('Draufsicht', 'Top view')), ('relief', 'Relief'), ('off', T('Aus', 'Off'))):
            ttk.Radiobutton(bf, text=t, value=key, variable=self.base_var, command=self.redraw).pack(side='left', padx=4)
        self.layer_labels = {}
        grid = ttk.Frame(lf)
        grid.pack(side='top', fill='x', pady=(4, 0))
        for i, (key, label, col) in enumerate(layers_def()):
            v = tk.BooleanVar(value=key not in ('zone',))
            self.layer_vars[key] = v
            sw = tk.Canvas(grid, width=14, height=14, highlightthickness=0)
            sw.create_rectangle(1, 1, 13, 13, fill='#%02x%02x%02x' % col[:3], outline=gui_theme.BRONZE)
            sw.grid(row=i//2, column=(i % 2)*2, sticky='w', padx=(0, 3), pady=1)
            cb = ttk.Checkbutton(grid, text=label, variable=v, command=self.redraw)
            cb.grid(row=i//2, column=(i % 2)*2+1, sticky='w', padx=(0, 18))
            self.layer_labels[key] = cb
        lb = ttk.Frame(lf)
        lb.pack(side='top', fill='x', pady=(4, 0))
        ttk.Button(lb, text=T('Alle an', 'All on'), command=lambda: self._all_layers(True)).pack(side='left')
        ttk.Button(lb, text=T('Alle aus', 'All off'), command=lambda: self._all_layers(False)).pack(side='left', padx=4)

        gf = ttk.LabelFrame(right, text=T('Qualitäts-Gate (Grenzen aus den OG-Inseln der Klasse)',
                                          'Quality gate (limits from the OG islands of the class)'), padding=6)
        gf.pack(side='top', fill='both', expand=True, pady=(8, 0))
        self.gate_var = tk.StringVar(value=T('Kein Seed geladen.', 'No seed loaded.'))
        self.gate_label = ttk.Label(gf, textvariable=self.gate_var, style='Big.TLabel', wraplength=600)
        self.gate_label.pack(side='top', anchor='w')
        self.gate_tree = ttk.Treeview(gf, columns=('k', 'v', 'r', 'ok'), show='headings', height=9)
        for c, t, w, a in (('k', T('Kriterium', 'Criterion'), 250, 'w'), ('v', T('Wert', 'Value'), 90, 'e'),
                           ('r', T('Grenze', 'Limit'), 90, 'center'), ('ok', '', 60, 'center')):
            self.gate_tree.heading(c, text=t)
            self.gate_tree.column(c, width=w, anchor=a)
        self.gate_tree.tag_configure('ok', foreground=gui_theme.OK)
        self.gate_tree.tag_configure('bad', foreground=gui_theme.BAD, background=gui_theme.BAD_BG)
        self.gate_tree.pack(side='top', fill='both', expand=True)
        self.info_var = tk.StringVar(value='')
        ttk.Label(gf, textvariable=self.info_var, wraplength=600, justify='left').pack(side='bottom', anchor='w', pady=(4, 0),
                                                                                   before=self.gate_tree)  # N5: table shrinks first

        ef = ttk.LabelFrame(right, text='Export', padding=6)
        ef.pack(side='bottom', fill='x', pady=(8, 0), before=gf)      # N5: export row always visible
        self.install_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ef, text=T('danach installieren + im aktiven Mod-Profil aktivieren (Altes wird verschoben, nie gelöscht)',
                                   'then install + enable in the active mod profile (old folder moved, never deleted)'),
                        variable=self.install_var).pack(side='top', anchor='w')
        self.own_profile_var = tk.BooleanVar(value=bool(self.settings.get('own_profile', True)))
        ttk.Checkbutton(ef, text=T('eigenes Mod-Profil "inselgenerator" verwenden und aktiv setzen (vorheriges Profil wird gemerkt)',
                                   'use the own mod profile "inselgenerator" and make it active (previous profile is remembered)'),
                        variable=self.own_profile_var,
                        command=lambda: (self.settings.__setitem__('own_profile', bool(self.own_profile_var.get())),
                                         self.save())).pack(side='top', anchor='w')
        dirs = ttk.Frame(ef)
        dirs.pack(side='top', fill='x', pady=(4, 0))
        self.mods_var = tk.StringVar()
        self.game_var = tk.StringVar()
        ttk.Label(dirs, text=T('Mod-Ordner:', 'Mods folder:')).grid(row=0, column=0, sticky='w')
        ttk.Label(dirs, textvariable=self.mods_var, width=62).grid(row=0, column=1, sticky='w')
        ttk.Button(dirs, text=T('Ändern ...', 'Change ...'), command=self.ask_mods).grid(row=0, column=2, padx=4)
        ttk.Label(dirs, text=T('Spielordner:', 'Game folder:')).grid(row=1, column=0, sticky='w')
        ttk.Label(dirs, textvariable=self.game_var, width=62).grid(row=1, column=1, sticky='w')
        ttk.Button(dirs, text=T('Ändern ...', 'Change ...'), command=self.ask_game).grid(row=1, column=2, padx=4)
        eb = ttk.Frame(ef)
        eb.pack(side='top', fill='x', pady=(6, 0))
        self.btn_export = ttk.Button(eb, text=T('Exportieren', 'Export'), command=self.export, state='disabled',
                                     style='Accent.TButton')
        self.btn_export.pack(side='left', ipadx=10)
        self.btn_open = ttk.Button(eb, text=T('Paketordner öffnen', 'Open package folder'), command=self.open_package, state='disabled')
        self.btn_open.pack(side='left', padx=6)
        self.btn_fav = ttk.Button(eb, text=T('☆ Favorit', '☆ Favourite'), command=self.toggle_current_fav, state='disabled')
        self.btn_fav.pack(side='left', padx=6)
        self.export_var = tk.StringVar(value='')
        ttk.Label(ef, textvariable=self.export_var, wraplength=600, justify='left').pack(side='top', anchor='w', pady=(4, 0))

    # ---------------------------------------------------------------- language, DLC, size, seed code
    def switch_lang(self):
        lang = 'en' if self.lang_var.get() == 'English' else 'de'
        if lang == gui_i18n.LANG:
            return
        if self.job is not None:
            messagebox.showinfo(T('Sprache', 'Language'), T('Bitte erst den laufenden Vorgang abwarten.',
                                                            'Please wait for the running job first.'))
            self.lang_var.set('Deutsch' if gui_i18n.LANG == 'de' else 'English')
            return
        self.settings['lang'] = lang
        save_settings(self.settings)
        self.rebuild()

    def rebuild(self):
        """Rebuild the whole window in the new language (state that matters is in settings.json)."""
        seed, size, tab = self.seed, self.size_var.get(), self.main_tabs.index('current')
        if getattr(self, '_poll_id', None):
            self.root.after_cancel(self._poll_id)
        for w in self.root.winfo_children():
            w.destroy()
        opts = dict(self.opts, lang=None, size=size, tab=None, mode=None, start_mode=False, cancel_after=None)
        type(self).__init__(self, self.root, seed, opts=opts)
        self.main_tabs.select(tab)

    def _check_dlc(self, ask):
        miss = dlc_missing(self.ws, self.game_dir) if self.dlc_var.get() else []
        self.dlc_warn.configure(text=T('⚠ Daten fehlen', '⚠ data missing') if miss else '')
        self._dlc_tip.text = '\n'.join(miss)
        if miss and ask and not getattr(self, '_screenshot_mode', False):
            messagebox.showwarning(T('Vulkan-DLC', 'Volcano DLC'),
                                   T('Die Vulkan-DLC-Option ist an, aber es fehlen Daten:\n\n', 'The volcano DLC option is on, but data '
                                     'is missing:\n\n')+'\n'.join(miss)+T('\n\nVM/VS und die DLC-Karte werden so scheitern.',
                                                                           '\n\nVM/VS and the DLC map will fail like this.'))
        return miss

    def _dlc_changed(self, ask=True):
        dlc = bool(self.dlc_var.get())
        if hasattr(self, 'dlc_warn'):
            self._check_dlc(ask=ask and dlc and self.settings.get('dlc') is False)
        self.settings['dlc'] = dlc
        save_settings(self.settings)
        self.size_cb.configure(values=SIZES if dlc else tuple(s for s in SIZES if s not in gui_tabs.DLC_CLASSES))
        if not dlc and self.size_var.get() in gui_tabs.DLC_CLASSES:
            self.size_var.set('XL')
            self._size_changed()
        self._mode_changed()
        self._update_code()

    def _size_changed(self):
        self.settings['size'] = self.size_var.get()
        save_settings(self.settings)
        if hasattr(self, 'seed_cb'):
            self.seed_cb.configure(values=self._history())
        self.seed = None
        self.view_dir = None
        self.layers, self.gate, self.base = None, None, {}
        self.refresh_seeds()
        self.show_gate()
        self.redraw()
        self.show_render()
        self._export_state()
        self._update_code()

    def size(self):
        return self.size_var.get()

    def _update_code(self):
        if self.seed is not None:
            self.code_var.set(seedcode.make(self.size(), self.seed))

    def apply_code(self):
        try:
            c = seedcode.parse(self.code_var.get())
        except ValueError as e:
            messagebox.showerror(T('Seed-Code', 'Seed code'), T(f'Ungültiger Seed-Code: {e}', f'Invalid seed code: {e}'))
            return
        if c['region'] != 'LAT':
            messagebox.showinfo(T('Seed-Code', 'Seed code'), T('Albion kommt mit Release 2.', 'Albion comes with release 2.'))
            return
        if not c['version_ok']:
            messagebox.showwarning(T('Seed-Code', 'Seed code'),
                                   T(f'Der Code stammt von Generator-Version {c["version_token"]}, aktuell ist {c["current"]}. '
                                     'Das Ergebnis kann vom geteilten abweichen.',
                                     f'The code comes from generator version {c["version_token"]}, current is {c["current"]}. '
                                     'The result may differ from the shared one.'))
        k = c['kind']
        if k in ('VM', 'VS', 'KARTEDLC', 'K') or (k == 'POOL' and set(c['sizes']) & set(gui_tabs.DLC_CLASSES)):
            self.dlc_var.set(True)
        elif k == 'KARTE':
            self.dlc_var.set(False)
        self._dlc_changed()
        if k in SIZES:
            self.size_var.set(k)
            self._size_changed()
            self.seed_var.set(str(c['seed']))
            self.main_tabs.select(self.tab_index['single'])
            self.load_seed(c['seed'])
        else:
            self.mode_var.set('pool' if k == 'POOL' else 'karte')
            self.mode_seed.set(str(c['seed']))
            if k == 'POOL':
                self.pool_n.set(str(c['n']))
                for s, v in self.pool_sizes.items():
                    v.set(s in c['sizes'])
            self._mode_changed()
            self.main_tabs.select(self.tab_index['modes'])
        self.stage_var.set(T(f'Seed-Code übernommen: {k} Seed {c["seed"]}', f'Seed code applied: {k} seed {c["seed"]}'))

    def _tab_changed(self):
        try:
            i = self.main_tabs.index('current')
        except tk.TclError:
            return
        if i == self.tab_index.get('mods'):
            self.refresh_mods()
        elif i == self.tab_index.get('gallery') and not self.gal_inner.winfo_children():
            self.refresh_gallery()

    # ---------------------------------------------------------------- helpers
    def log_line(self, text):
        try:
            d = self.log_dir()
            d.mkdir(parents=True, exist_ok=True)
            f = d/'generator-gui.log'
            if f.is_file() and f.stat().st_size > 4*2**20:
                f.replace(d/'generator-gui.1.log')
            with open(f, 'a', encoding='utf-8') as fh:
                fh.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}\n')
        except OSError:
            pass
        self.log.configure(state='normal')
        self.log.insert('end', text+'\n')
        lines = int(self.log.index('end-1c').split('.')[0])
        if lines > 600:
            self.log.delete('1.0', f'{lines-600}.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def log_dir(self):
        return APP_DIR/'logs'

    def open_log_dir(self):
        try:
            os.startfile(str(self.log_dir()))
        except OSError:
            pass

    def _show_dirs(self):
        self.mods_var.set(str(self.mods_dir) if self.mods_dir else T('(nicht gefunden - beim Installieren wird gefragt)',
                                                                      '(not found - asked when installing)'))
        self.game_var.set(str(self.game_dir) if self.game_dir else T('(nicht gefunden)', '(not found)'))

    def ask_ws(self):
        messagebox.showinfo(T('Arbeitsordner', 'Working folder'),
                            T('generator_v3.py nicht gefunden. Bitte den Arbeitsordner ("Anno 117" mit generator_v3.py) wählen.',
                              'generator_v3.py not found. Please choose the working folder ("Anno 117" with generator_v3.py).'))
        d = filedialog.askdirectory(title=T('Arbeitsordner mit generator_v3.py', 'Working folder with generator_v3.py'))
        if d and (Path(d)/'generator_v3.py').is_file():
            self.ws = Path(d)
            self.settings['ws'] = d
            save_settings(self.settings)
            self.python = find_python(self.settings, self.ws)
            self.refresh_seeds()
        else:
            self.stage_var.set(T('Kein Arbeitsordner - Generieren nicht möglich.', 'No working folder - cannot generate.'))

    def ask_mods(self):
        d = filedialog.askdirectory(title=T('Mod-Ordner von Anno 117 (…/Anno 117 - Pax Romana/mods)',
                                            'Mods folder of Anno 117 (…/Anno 117 - Pax Romana/mods)'),
                                    initialdir=str(self.mods_dir or Path.home()))
        if d:
            self.mods_dir = Path(d)
            self.settings['mods_dir'] = d
            save_settings(self.settings)
            self._show_dirs()
            self.refresh_mods()

    def ask_game(self):
        d = filedialog.askdirectory(title=T('Installationsordner von Anno 117', 'Installation folder of Anno 117'),
                                    initialdir=str(self.game_dir or 'C:/'))
        if d:
            self.game_dir = Path(d)
            self.settings['game_dir'] = d
            save_settings(self.settings)
            self._show_dirs()

    def _all_layers(self, on):
        for v in self.layer_vars.values():
            v.set(on)
        self.redraw()

    def busy(self, on):
        st = 'disabled' if on else 'normal'
        for b in (self.btn_gen, self.btn_load, self.btn_mode, self.btn_oneclick):
            b.configure(state=st)
        self.btn_cancel.configure(state='normal' if on else 'disabled')
        self._export_state()

    def pub_dir(self, seed=None):
        seed = self.seed if seed is None else seed
        if self.ws is None or seed is None:
            return None
        if self.size() == 'XL' and not A1_GUI:
            return self.ws/'Generator Seeds'/f'Seed-{seed:03d}'
        return self.ws/'Generator Seeds'/f'Insel-{self.size()}-{seed:04d}'

    def _export_state(self):
        canonical = self.seed is not None and self.view_dir == self.seed_dir(self.seed)
        ok = canonical and self.job is None and self.gate is not None and self.gate.get('passed')
        self.btn_export.configure(state='normal' if ok else 'disabled')
        pkg = canonical and self.pub_dir() is not None and self.pub_dir().is_dir()
        self.btn_open.configure(state='normal' if pkg else 'disabled')
        if self.seed is not None:
            fav = self._fav_key(self.size(), self.seed) in self.favorites()
            self.btn_fav.configure(state='normal', text=('★ ' if fav else '☆ ')+T('Favorit', 'Favourite'))
        else:
            self.btn_fav.configure(state='disabled')

    def toggle_current_fav(self):
        if self.seed is None:
            return
        on = self._fav_key(self.size(), self.seed) not in self.favorites()
        self.set_favorite(self.size(), self.seed, on)
        self._export_state()
        self._update_fav_label()

    def seed_dir(self, seed):
        size = self.size()
        if size != 'XL' or A1_GUI:
            return gui_tabs.class_work_dir(self.ws, size, seed)
        r3b = self.ws/'work/r3b/XL'/f's{seed:03d}'
        if island_type(seed) == 'stadtkern' or r3b.is_dir():   # R3b: Stadtkern / r3b.2 (slot rule) seeds
            return r3b
        return self.ws/'work/gen3'/f's{seed:03d}'

    # ---------------------------------------------------------------- seeds
    def refresh_seeds(self):
        if self.ws is None:
            return
        size = self.size()
        self.seed_tree.delete(*self.seed_tree.get_children())
        if size == 'XL' and not A1_GUI:
            roots = (self.ws/'work/gen3', self.ws/'work/r3b/XL')
            self.seed_list_lbl.configure(text=T('Erzeugte XL-Seeds (K = Stadtkern, * = exportiert)',
                                                'Generated XL seeds (K = city core, * = exported)'))
        else:
            roots = (gui_tabs.class_root(self.ws, size),)
            self.seed_list_lbl.configure(text=T(f'Erzeugte {size}-Seeds (K = Stadtkern, * = exportiert)',
                                                f'Generated {size} seeds (K = city core, * = exported)'))
        dirs = {int(d.name[1:]): d for root in roots for d in root.glob('s[0-9][0-9][0-9]*') if d.name[1:].isdigit()}
        for seed in sorted(dirs):
            d = self.seed_dir(seed)
            try:
                g = json.loads(gui_preview.gate_file(d, size).read_text())
            except (OSError, ValueError):
                continue
            passed = bool(g.get('passed'))
            b = g.get('values', {}).get('buildable_land_tiles', '')
            pub = self.pub_dir(seed).is_dir()
            res = (T('bestanden', 'passed') if passed else T('verworfen', 'rejected'))+(' *' if pub else '')
            res += ' K' if g.get('island_type') == 'stadtkern' else ''
            self.seed_tree.insert('', 'end', iid=str(seed), values=(seed, res, b), tags=('pass' if passed else 'fail',))
        if self.seed is not None and self.seed_tree.exists(str(self.seed)):
            self.seed_tree.selection_set(str(self.seed))
            self.seed_tree.see(str(self.seed))

    def _seed_selected(self, ev):
        sel = self.seed_tree.selection()
        if sel and (self.seed is None or int(sel[0]) != self.seed):
            self.seed_var.set(sel[0])
            self.load_seed(int(sel[0]))

    def _parse_seed(self, allow_empty=False):
        t = self.seed_var.get().strip()
        if not t and allow_empty:
            return None
        hi = 999 if self.size() == 'XL' else 1999
        try:
            s = int(t)
        except ValueError:
            messagebox.showerror('Seed', T(f'Seed muss eine ganze Zahl sein (1-{hi}).', f'The seed must be a whole number (1-{hi}).'))
            return False
        if not 1 <= s <= hi or (s == 90 and self.size() == 'XL'):
            messagebox.showerror('Seed', T(f'Seed 1-{hi} (XL: 90 ist für die Testwelt-GUID reserviert).',
                                           f'Seed 1-{hi} (XL: 90 is reserved for the test world GUID).'))
            return False
        return s

    def random_seed(self):
        used = set(int(i) for i in self.seed_tree.get_children())
        if self.size() == 'XL' and self.ws and not A1_GUI:
            used |= {int(p.name[1:]) for p in (self.ws/'work/gen3').glob('s[0-9][0-9][0-9]')}
        free = [s for s in range(21, 1000) if s != 90 and s not in used]
        self.seed_var.set(str(random.choice(free or list(range(21, 90)))))

    def load_seed_from_field(self):
        s = self._parse_seed()
        if s:
            self._remember_seed(s)
            self.load_seed(s)

    def _history(self, size=None):
        size = size or (self.size_var.get() if hasattr(self, 'size_var') else 'XL')
        return [str(s) for s in self.settings.get('history', {}).get(size, [])]

    def _remember_seed(self, seed):
        h = self.settings.setdefault('history', {})
        lst = [s for s in h.get(self.size(), []) if s != seed]
        h[self.size()] = ([seed]+lst)[:15]
        save_settings(self.settings)
        if hasattr(self, 'seed_cb'):
            self.seed_cb.configure(values=self._history())

    def load_seed(self, seed, directory=None):
        """Show an existing result from the given gallery folder or the usual seed folder."""
        self.seed = seed
        sd = self.view_dir = directory if directory is not None else self.seed_dir(seed)
        self.layers, self.gate, self.base = None, None, {}
        self.tiles = TILES
        try:
            self.gate = json.loads(gui_preview.gate_file(sd, self.size()).read_text())     # K: series.json
        except (OSError, ValueError):
            self.gate = None
        self.show_gate()
        lay = sd/'build/layers.npz'
        if lay.is_file():
            self._load_layers(lay)
        elif (self.size() == 'XL' and self.job is None and sd == self.seed_dir(seed)
              and (sd/'build/Pruefbericht.json').is_file() and (sd/'terrain.pkl').is_file()):
            self.start_job('layers', seed)
        self.redraw()
        self.show_render()
        self._export_state()
        self._update_code()
        if self.seed_tree.exists(str(seed)) and self.seed_tree.selection() != (str(seed),):
            self.seed_tree.selection_set(str(seed))
            self.seed_tree.see(str(seed))

    def _load_layers(self, path):
        try:
            with np.load(path) as z:
                self.layers = {k: z[k] for k in z.files}
        except (OSError, ValueError) as e:
            self.layers = None
            self.log_line(T(f'Layer nicht lesbar: {e}', f'Layers not readable: {e}'))
            return
        L = self.layers
        self.tiles = int(L['hc'].shape[0])
        n_ports = len(np.unique(L['ports'][:, 2])) if len(L['ports']) else 0
        tl = T('Kacheln', 'tiles')
        counts = {'build': f'{num(int(L["build"].sum()))} {tl}', 'maritime': f'{num(int(L["maritime"].sum()))} {tl}',
                  'zone': f'{num(int((L["zone"] & (L["hc"] > 0)).sum()))} {tl}', 'river': f'{num(int(L["river"].sum()))} {tl}',
                  'mines': f'{len(L["og_mine"])} OG', 'rivslots': f'{len(L["og_river"])} OG + {len(L["fill_river"])} {T("Rest", "rest")}',
                  'ports': f'{n_ports}'}
        cc = (((self.gate or {}).get('values') or {}).get('city') or {}).get('compact')
        counts['city'] = f'{cc["w"]} x {cc["h"]} = {num(cc["area"])} {tl}' if cc else T('nicht gemessen', 'not measured')
        for key, label, _ in layers_def():
            self.layer_labels[key].configure(text=f'{label} ({counts[key]})')

    # ---------------------------------------------------------------- drawing
    def _base_image(self):
        mode = self.base_var.get()
        if mode in self.base:
            return self.base[mode]
        img = None
        sd = self.view_dir
        if mode == 'top' and sd is not None:
            if (gui_preview.volcanic_preview_state(sd, self.size())[1] and not self._job_matches_island()
                    and sd == self.seed_dir(self.seed)):
                self._volcanic_preview_bg(sd)
            for f in gui_preview.preview_sources(sd, self.size()):     # VS/VM/K: volcanic material set first
                if self._fresh(f):
                    img = Image.open(f).convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    break
        if (mode == 'relief' or img is None) and self.layers is not None and mode != 'off':
            hc = self.layers['hc']
            gz, gx = np.gradient(hc)
            shade = np.clip(.75+(gx-gz)*.35, .25, 1.25)
            land = hc > 0
            t = np.clip(hc/40., 0, 1)
            col = np.where(land[..., None], (np.array([118, 150, 82])*(1-t[..., None])+np.array([200, 190, 170])*t[..., None])*shade[..., None],
                           np.array([28, 70, 110])*(1+np.clip(hc, -20, 0)[..., None]/40.))
            img = Image.fromarray(np.clip(col, 0, 255).astype('u1')[::-1])
        if img is None:
            img = Image.new('RGB', (MAP, MAP), (8, 15, 26))
        img = img.resize((MAP, MAP), Image.Resampling.LANCZOS)
        self.base[mode] = img
        return img

    def _fresh(self, f):
        """File exists and, while this seed is being regenerated, was written by the running job (no stale images)."""
        if not f.is_file():
            return False
        if self.job_kind in ('generate', 'island') and self._job_matches_island():
            return f.stat().st_mtime >= self.progress['start']
        return True

    def _mask(self, m, rgba, grow=0):
        m = np.asarray(m, bool)[::-1]
        if grow:
            from PIL import ImageFilter
            a = Image.fromarray((m*255).astype('u1')).filter(ImageFilter.MaxFilter(2*grow+1))
        else:
            a = Image.fromarray((m*255).astype('u1'))
        a = a.resize((MAP, MAP), Image.Resampling.NEAREST).point(lambda v: rgba[3] if v > 127 else 0)
        layer = Image.new('RGBA', (MAP, MAP), rgba[:3]+(0,))
        layer.putalpha(a)
        return layer

    def redraw(self):
        c = self.canvas
        c.delete('all')
        img = self._base_image().convert('RGBA')
        L = self.layers
        on = {k: v.get() for k, v in self.layer_vars.items()}
        col = {k: rgba for k, _, rgba in layers_def()}
        if L is not None:
            if on['zone']:
                img = Image.alpha_composite(img, self._mask(L['zone'] & (L['hc'] > 0), col['zone']))
            if on['build']:
                img = Image.alpha_composite(img, self._mask(L['build'], col['build']))
            if on['maritime']:
                img = Image.alpha_composite(img, self._mask(L['maritime'], col['maritime']))
            if on['river']:
                img = Image.alpha_composite(img, self._mask(L['river'], col['river']))
        self.photo = ImageTk.PhotoImage(img)
        c.create_image(0, 0, anchor='nw', image=self.photo)
        if L is None:
            running = self._job_matches_island()
            msg = T('Kein Seed geladen', 'No seed loaded') if self.seed is None else (
                T('Layer werden berechnet ...', 'Computing layers ...') if self.job_kind == 'layers' and running else
                T('Wird erzeugt - Layer erscheinen nach dem Build', 'Being generated - layers appear after the build') if running else
                T('Noch kein Build für diesen Seed', 'No build for this seed yet'))
            preview = self.view_dir is not None and self._fresh(self.view_dir/'terrain-preview.png')
            if preview and self.base_var.get() == 'top':
                c.create_rectangle(0, MAP-44, MAP, MAP, fill='#000000', stipple='gray50', outline='')
                c.create_text(MAP//2, MAP-22, text=T('Geländevorschau  -  ', 'Terrain preview  -  ')+msg, fill='white',
                              font=('Segoe UI', 12, 'bold'))
            else:
                c.create_text(MAP//2, MAP//2, text=msg, fill='white', font=('Segoe UI', 16, 'bold'))
            return
        N = self.tiles
        k = MAP/N
        P = lambda x, z: (x*k, (N-z)*k)
        if on['ports'] and len(L['ports']):
            for i in np.unique(L['ports'][:, 2]).astype(int):
                pts = L['ports'][L['ports'][:, 2] == i]
                xy = [v for x, z, _ in pts for v in P(x, z)]
                if len(xy) >= 4:
                    c.create_line(*xy, fill='#000000', width=7)
                    c.create_line(*xy, fill='#ffd200', width=4)
                mx, my = P(*pts[len(pts)//2][:2])
                c.create_oval(mx-12, my-12, mx+12, my+12, fill='#ffd200', outline='black', width=2)
                c.create_text(mx, my, text=f'H{i+1}', font=('Segoe UI', 8, 'bold'))
        if on['rivslots']:
            for x, z in L['og_river']:
                px, py = P(x, z)
                c.create_oval(px-6, py-6, px+6, py+6, fill='#2a6cff', outline='white', width=2)
            for x, z in L['fill_river']:
                px, py = P(x, z)
                c.create_oval(px-6, py-6, px+6, py+6, fill='', outline='#9fd0ff', width=2, dash=(2, 2))
        city = ((self.gate or {}).get('values') or {}).get('city') if on.get('city') else None
        if city:
            for key, colour, width in (('square', '#ffd27a', 2), ('compact', '#ff7800', 4)):
                box = (city.get(key) or {}).get('box')
                if not box:
                    continue
                z0, x0, z1, x1 = box
                ax, ay = P(x0, z0)
                bx, by = P(x1, z1)
                c.create_rectangle(ax, ay, bx, by, outline='#000000', width=width+3)
                c.create_rectangle(ax, ay, bx, by, outline=colour, width=width)
            cc = city.get('compact')
            if cc and cc.get('box'):
                z0, x0, z1, x1 = cc['box']
                mx, my = P((x0+x1)/2, (z0+z1)/2)
                c.create_text(mx, my, text=T('Stadtkern ', 'City core ')+f'{cc["w"]} x {cc["h"]} = {num(cc["area"])}',
                              fill='white', font=('Segoe UI', 10, 'bold'))
        if on['mines']:
            for x, z in L['og_mine']:
                px, py = P(x, z)
                c.create_polygon(px, py-9, px+8, py+6, px-8, py+6, fill='#eb3c28', outline='white', width=2)
        c.create_text(8, MAP-8, anchor='sw', fill='white', font=('Segoe UI', 9),
                      text=T(f'{self.size()} Seed {self.seed}  -  {N} x {N} Kacheln, Norden oben wie die Spielkarte',
                             f'{self.size()} seed {self.seed}  -  {N} x {N} tiles, north up like the game map'))

    def _hover(self, ev):
        if self.layers is None:
            return
        N = self.tiles
        x = int(ev.x*N/MAP)
        z = N-1-int(ev.y*N/MAP)
        if not (0 <= x < N and 0 <= z < N):
            return
        L = self.layers
        what = []
        if L['build'][z, x]:
            what.append(T('Bauland', 'building land'))
        if L['maritime'][z, x]:
            what.append(T('Bau am Wasser', 'building at the water'))
        if L['river'][z, x]:
            what.append(T('Fluss', 'river'))
        if L['zone'][z, x] and L['hc'][z, x] > 0:
            what.append(T('Berge', 'mountains'))
        self.hover_var.set(T(f'Kachel x={x} z={z}   Höhe {L["hc"][z, x]:.1f} m   Gebiet {int(L["area"][z, x])}   ',
                             f'Tile x={x} z={z}   height {L["hc"][z, x]:.1f} m   area {int(L["area"][z, x])}   ')
                           + ', '.join(what))

    def show_render(self):
        f = self.view_dir/'render-overview.png' if self.view_dir is not None else None
        if f is not None and f.is_file():
            img = Image.open(f).convert('RGB')
            img.thumbnail((MAP, MAP))
            self.render_photo = ImageTk.PhotoImage(img)
            self.render_label.configure(image=self.render_photo, text='')
        else:
            self.render_photo = None
            self.render_label.configure(image='', text=T('Kein Render vorhanden (nur bestandene XL-Seeds werden gerendert).',
                                                         'No render available (only passed XL seeds are rendered).'))

    def _fmt(self, v):
        if isinstance(v, bool):
            return yesno(v)
        if isinstance(v, int):
            return num(v)
        if isinstance(v, float):
            return f'{v:g}'.replace('.', ',') if gui_i18n.LANG == 'de' else f'{v:g}'
        return str(v)

    def show_gate(self):
        t = self.gate_tree
        t.delete(*t.get_children())
        g = self.gate
        if g is None:
            self.gate_var.set(T('Kein Gate-Ergebnis für diesen Seed.', 'No gate result for this seed.') if self.seed is not None
                              else T('Kein Seed geladen.', 'No seed loaded.'))
            self.gate_label.configure(style='PBig.TLabel')
            self.info_var.set('')
            return
        name = f'{self.size()} Seed {g.get("seed", self.seed)}'
        if g.get('passed'):
            self.gate_var.set(f'{name}: ' + T('BESTANDEN', 'PASSED'))
            self.gate_label.configure(style='PPass.TLabel')
        else:
            self.gate_var.set(f'{name}: ' + T('VERWORFEN - ', 'REJECTED - ') + ', '.join(gate_text(f) for f in g.get('failed') or []))
            self.gate_label.configure(style='PFail.TLabel')
        kind = g.get('island_type') or (island_type(g.get('seed', self.seed), self.size()) if self.size() in ('XL', 'L', 'M') else None)
        if kind:
            t.insert('', 'end', values=(T('Inseltyp', 'Island type'), type_text(kind), T('aus dem Seed', 'from the seed'), ''), tags=('ok',))
        city = g.get('values', {}).get('city')
        if city and city.get('compact') and 'city_compact_tiles' not in g.get('gates', {}):
            c = city['compact']
            t.insert('', 'end', values=(gate_text('city_compact_tiles'), f'{num(c["area"])} ({c["w"]} x {c["h"]})',
                                        T('nur Messung', 'measured only'), ''), tags=('ok',))
        gates = g.get('gates', {})
        order = [k for k, _, _ in GATE if k in gates] + [k for k in gates if k not in {k for k, _, _ in GATE}]
        for key in order:
            r = gates[key]
            v = r.get('value')
            op, lim = r.get('rule', ('', ''))
            t.insert('', 'end', values=(gate_text(key), self._fmt(v), f'{op} {self._fmt(lim)}', 'OK' if r.get('ok') else T('NEIN', 'NO')),
                     tags=('ok' if r.get('ok') else 'bad',))
        info = []
        att = g.get('attempts') or []
        if att:
            parts = []
            for a in att:
                s = T('Variante ', 'Variant ')+f'{a.get("variant")}: ' + (T('bestanden', 'passed') if a.get('failed') == [] else
                                                                       (a.get('error') or T('durchgefallen (', 'failed (')
                                                                        + ', '.join(a.get('failed') or [])+')'))
                parts.append(s)
            info.append('; '.join(parts[:4]) + (' ...' if len(parts) > 4 else ''))
        tm = g.get('times') or {}
        if tm.get('island_s'):
            info.append(T(f'Laufzeit Insel {tm["island_s"]/60:.1f} min', f'Island run time {tm["island_s"]/60:.1f} min'))
        k = g.get('values', {}).get('kontor')
        if k:
            info.append(T('Kontor-Stellen je Bucht: ', 'Kontor sites per bay: ') + ' / '.join(str(b.get('kontor_positions')) for b in k))
        pub = self.pub_dir(g.get('seed', self.seed))
        if pub is not None and pub.is_dir():
            info.append(T(f'Exportiert: {pub}', f'Exported: {pub}'))
        self.info_var.set('\n'.join(info))

    # ---------------------------------------------------------------- jobs
    def _job_matches_island(self):
        return (self.job is not None and (self.job_size, self.job_seed) == (self.size(), self.seed)
                and self.view_dir == self.seed_dir(self.seed))

    def start_job(self, kind, seed, args=None):
        if self.ws is None:
            self.ask_ws()
            return False
        if self.job is not None:
            messagebox.showinfo(T('Läuft', 'Running'), T('Es läuft bereits ein Vorgang.', 'A job is already running.'))
            return False
        if self.python is None:
            self.python = find_python(self.settings, self.ws)
        if self.python is None:
            messagebox.showinfo('Python', T('Kein Python mit numpy/scipy/PIL gefunden. Bitte python.exe wählen.',
                                            'No Python with numpy/scipy/PIL found. Please choose python.exe.'))
            f = filedialog.askopenfilename(title='python.exe', filetypes=[('python.exe', 'python.exe')])
            if not f:
                return False
            self.python = Path(f)
            self.settings['python'] = f
            save_settings(self.settings)
        need = need_gb(kind, args if args is not None else [seed])
        free = disk_free_gb(self.ws)
        if free is not None and free < need+DISK_RESERVE_GB and not getattr(self, '_screenshot_mode', False):
            if not messagebox.askyesno(T('Wenig Speicherplatz', 'Low disk space'),
                                       T(f'Auf dem Laufwerk von {self.ws} sind nur {free:.1f} GB frei; {kind_text(kind)} braucht '
                                         f'ca. {need:.1f} GB (+ {DISK_RESERVE_GB:.0f} GB Reserve).\n\nTrotzdem starten?',
                                         f'Only {free:.1f} GB free on the drive of {self.ws}; {kind_text(kind)} needs about '
                                         f'{need:.1f} GB (+ {DISK_RESERVE_GB:.0f} GB reserve).\n\nStart anyway?'), icon='warning'):
                return False
        self.job = Job(self.python, self.ws, [kind] + (list(args) if args is not None else [seed]))
        self.job_kind = kind
        self.job_seed = seed
        self.job_size = self.size()
        now = time.time()
        total = {'generate': EXPECT['makro']+EXPECT['terrain']+EXPECT['build']+EXPECT['package']
                 + EXPECT['package_check']+EXPECT['gate']+EXPECT['render']}.get(kind, EXPECT.get(kind, 60.))
        if kind == 'export_island':
            total = EXPECT['publish']
        self.progress = dict(stage='start', t0=now, start=now, done=0., total=total, expect=3., ext=None)
        self.islands = {}
        self.job_results = []
        self.p5e_reset(kind)
        self._set_steps('plan')
        self.busy(True)
        self.log_line(f'--- {kind_text(kind)} {" ".join(str(a) for a in (args or [seed]))} ({self.python}) ---')
        return True

    def _stage(self, name, ev):
        p = self.progress
        now = time.time()
        p['done'] += min(now-p['t0'], p['expect'])
        if name == 'makro':
            p['expect'] = EXPECT['makro_cached'] if ev.get('cached') else EXPECT['makro']
            p['total'] += p['expect']-EXPECT['makro']
        elif name == 'island':
            p['expect'] = 2. if ev.get('cached') else float(ev.get('expect') or EXPECT['island'])
            p['island_expect'] = float(ev.get('expect') or EXPECT['island'])
            p['total'] = p['done']+p['expect']
        else:
            p['expect'] = EXPECT.get(name, 10.)
        if name == 'terrain' and ev.get('variant', 0) > 0:          # repair variant: one more terrain/build/package/gate
            p['total'] += sum(EXPECT[k] for k in ('terrain', 'build', 'package', 'package_check', 'gate'))
        p['stage'], p['t0'] = name, now
        p['variant'] = ev.get('variant', 0)

    def poll(self):
        try:
            self._poll_update_check()
            if self.job is not None:
                while True:
                    try:
                        kind, data = self.job.q.get_nowait()
                    except queue.Empty:
                        break
                    if kind == 'line':
                        if data.strip():
                            self.log_line(data)
                    elif kind == 'event':
                        self.p5e_feed(data)            # P5E: build rows, rejects, gallery (map / pool jobs only)
                        if 'stage' in data:
                            self._stage(data['stage'], data)
                            self.log_line('> '+stage_text(data['stage'])
                                          + (T(' (Variante ', ' (variant ')+f'{data["variant"]})' if data.get('variant') else '')
                                          + (f' - {data["text"]}' if data.get('text') else ''))
                            if data['stage'] == 'build' and self.job_kind == 'generate' and self._job_matches_island():
                                self.base = {}              # terrain preview of the new seed (once the terrain exists)
                                self.redraw()
                        elif 'step' in data:
                            self._on_step(data['step'])
                        elif 'progress' in data:
                            self.progress['ext'] = dict(data['progress'], at=time.time())
                            if data['progress'].get('text'):
                                self.log_line('  '+data['progress']['text'])
                        elif 'error' in data:
                            self.job.error = data['error']
                            self.job.trace = data.get('trace') or ''
                            self.log_line(T('FEHLER: ', 'ERROR: ')+data['error'])
                            for ln in (data.get('trace') or '').splitlines()[-6:]:
                                self.log_line('  '+ln)
                        elif 'result' in data:
                            self.job.result = data['result']
                    elif kind == 'exit':
                        self.job_done(data)
                        break
                self._tick()
        finally:
            self._poll_id = self.root.after(200, self.poll)

    # ---------------------------------------------------------------- N5: steps of the running islands
    def _on_step(self, s):
        now = time.time()
        iid = s.get('id') or f'{s.get("cls")}-{s.get("seed")}'
        prev = self.islands.get(iid)
        if s.get('step') == 'done':
            self.islands.pop(iid, None)
            if prev is not None:
                self.job_results.append((iid, s.get('passed')))
            if s.get('passed') is not None:
                self.log_line(f'  {iid}: '+(T('fertig - bestanden', 'done - passed') if s.get('passed')
                                             else T('fertig - verworfen', 'done - rejected')))
            return
        s = dict(s)
        s['start'] = prev['start'] if prev else now
        s['since'] = prev['since'] if prev and prev.get('step') == s.get('step') and prev.get('attempt') == s.get('attempt') else now
        s['att_start'] = prev.get('att_start', now) if prev and prev.get('attempt') == s.get('attempt') else now
        if prev and prev.get('attempt') and s.get('attempt', 0) > prev.get('attempt', 0):
            s['att_done'] = prev.get('att_done', [])+[now-prev.get('att_start', now)]
        elif prev:
            s['att_done'] = prev.get('att_done', [])
        self.islands[iid] = s
        if not prev or (prev.get('step'), prev.get('attempt'), prev.get('detail')) != (s.get('step'), s.get('attempt'), s.get('detail')):
            self.log_line(f'> {iid}: {step_text(s.get("step"))}{self._attempt_text(s)}')

    def _attempt_text(self, s):
        fin = T(' - Feinschliff (Slots, Terrassen, Wege)', ' - finishing (slots, terraces, roads)') if s.get('detail') == 'finish' else ''
        if (s.get('attempt') or 0) <= 1:
            return fin
        return fin+T(f' (Versuch {s["attempt"]}, Plan {s.get("plan", 0)} Variante {s.get("variant", 0)})',
                     f' (attempt {s["attempt"]}, plan {s.get("plan", 0)} variant {s.get("variant", 0)})')

    STAGE_STEP = {'start': 'plan', 'makro': 'plan', 'makro_cached': 'plan', 'select': 'plan', 'terrain': 'terrain',
                  'build': 'export', 'package': 'export', 'zip': 'export', 'publish': 'export', 'tamper': 'export',
                  'testworld': 'export', 'favexport': 'export', 'package_check': 'gate', 'gate': 'gate', 'render': 'gate',
                  'layers': 'gate'}

    def _single_estimate(self, isl, now, expect=None):
        """Remaining seconds of one island build from its step (STEP_SHARE of one attempt; attempt length = expected
        class time, after a retry blended with the measured attempts)."""
        A = float(expect or self.progress.get('island_expect') or self.progress.get('expect') or 600.)
        done = isl.get('att_done') or []
        if done:
            A = .5*A+.5*max(A*.4, sum(done)/len(done))
        order = [k for k, _ in step_names()]
        cur = isl.get('step') if isl.get('step') in order else 'plan'
        before = sum(STEP_SHARE[k] for k in order[:order.index(cur)])
        within = min(now-isl.get('since', now), STEP_SHARE[cur]*A*.95)
        return max(5., A*(1.-before)-within)

    def _tick(self):
        if self.job is None:
            return
        self.p5e_tick()
        p = self.progress
        now = time.time()
        el = now-p['start']
        x = p.get('ext')
        running = sorted(self.islands.values(), key=lambda i: i.get('start', 0))
        if getattr(self.job, 'cancelling', False):
            self.prog_title.set(T('Breche ab ...', 'Cancelling ...'))
            return
        if x:                                       # multi-island job: islands done / needed, ETA from the worker
            rest = max(0., x['eta_s']-(now-x['at']))
            if running:                             # an island slower than the class mean must not show '0 min left'
                rest = max(rest, max(self._single_estimate(i, now, CLASS_SECONDS.get(i.get('cls'), 600.)) for i in running))
            frac = min(.99, el/max(1., el+rest))
            self.pbar['value'] = int(frac*1000)
            if p.get('stage') in ('package', 'zip') and not running:
                self.prog_title.set(T(f'Paket: {x["done"]} von {x["total"]} Inseln generiert',
                                      f'Package: {x["done"]} of {x["total"]} islands generated'))
                self._set_steps('export')
            else:
                self.prog_title.set(T(f'Insel {x["done"]} von {x["total"]} fertig', f'Island {x["done"]} of {x["total"]} done'))
                self._set_steps(running[0].get('step') if running else self.STAGE_STEP.get(p.get('stage')))
            self.prog_time.set(T(f'{gui_tabs.fmt_min(el)} vergangen  ·  ca. {gui_tabs.fmt_min(rest)} übrig',
                                 f'{gui_tabs.fmt_min(el)} elapsed  ·  about {gui_tabs.fmt_min(rest)} left'))
            now_txt = '   ·   '.join(f'{i["id"]}: {step_text(i.get("step"))}{self._attempt_text(i)}' for i in running[:3])
            if len(running) > 3:
                now_txt += f'   (+{len(running)-3})'
            if self.job_results:
                now_txt += T('   |   fertig: ', '   |   done: ')+' '.join(
                    f'{i} {"✓" if ok else "✗"}' for i, ok in self.job_results[-5:])
            self.stage_var.set(T(f'{kind_text(self.job_kind)} - {x.get("built", 0)} neu gebaut, {x.get("builds", 0)} Versuche, '
                                 f'{len(running)} laufen' + (f'   |   {now_txt}' if now_txt else ''),
                                 f'{kind_text(self.job_kind)} - {x.get("built", 0)} newly built, {x.get("builds", 0)} attempts, '
                                 f'{len(running)} running' + (f'   |   {now_txt}' if now_txt else '')))
            return
        if running and self.job_kind in ('island', 'generate'):   # single island: step chips + step-based estimate
            isl = running[0]
            rest = self._single_estimate(isl, now)
            self.pbar['value'] = int(min(.99, el/max(1., el+rest))*1000)
            self._set_steps(isl.get('step'))
            self.prog_title.set(T(f'Insel {isl["id"]} (1 von 1): {step_text(isl.get("step"))}',
                                  f'Island {isl["id"]} (1 of 1): {step_text(isl.get("step"))}'))
            self.prog_time.set(T(f'{gui_tabs.fmt_min(el)} vergangen  ·  ca. {gui_tabs.fmt_min(rest)} übrig',
                                 f'{gui_tabs.fmt_min(el)} elapsed  ·  about {gui_tabs.fmt_min(rest)} left'))
            self.stage_var.set(T(f'Schritt seit {gui_tabs.fmt_min(now-isl.get("since", now))}{self._attempt_text(isl)}'
                                 f'   |   {stage_text("island")}',
                                 f'step running for {gui_tabs.fmt_min(now-isl.get("since", now))}{self._attempt_text(isl)}'
                                 f'   |   {stage_text("island")}'))
            return
        within = min(now-p['t0'], p['expect']*.97)
        frac = min(.99, (p['done']+within)/max(p['total'], 1.))
        self.pbar['value'] = int(frac*1000)
        rest = max(0., p['total']-p['done']-within)
        var = T(' - Variante ', ' - variant ')+str(p['variant']) if p.get('variant') else ''
        self._set_steps(self.STAGE_STEP.get(p.get('stage')))
        what = f'{kind_text(self.job_kind)}' + (f' {self.job_seed}' if self.job_seed is not None else '')
        self.prog_title.set(f'{what}: {stage_text(p["stage"])}{var}')
        self.prog_time.set(T(f'{gui_tabs.fmt_min(el)} vergangen  ·  ca. {gui_tabs.fmt_min(rest)} übrig',
                             f'{gui_tabs.fmt_min(el)} elapsed  ·  about {gui_tabs.fmt_min(rest)} left'))
        self.stage_var.set(T(f'{stage_text(p["stage"])}{var}   ({kind_text(self.job_kind)}, Seed {self.job_seed})',
                             f'{stage_text(p["stage"])}{var}   ({kind_text(self.job_kind)}, seed {self.job_seed})'))

    def job_done(self, code):
        job, kind, seed = self.job, self.job_kind, self.job_seed
        job_size = self.job_size
        reload_island = self._job_matches_island()
        self.job, self.job_kind = None, None
        if kind in ('karte', 'pool'):
            self.p5e_job_done()
        running = list(self.islands)
        last_step = (sorted(self.islands.values(), key=lambda i: i.get('start', 0)) or [{}])[0].get('step')
        self.islands = {}
        self.busy(False)
        err = getattr(job, 'error', None)
        res = getattr(job, 'result', None)
        if not err and kind in ('generate', 'island') and isinstance(res, dict) and res.get('error'):
            # hotfix 0.12.4 (GitHub #1): the island run ended with a crash - an error, not a rejected seed
            err = res['error']
            if res.get('error_tail') and not getattr(job, 'trace', ''):
                job.trace = res['error_tail']
        ok = not job.cancelled and code == 0 and not err
        el = time.time()-self.progress['start']
        self.prog_time.set(T(f'Dauer {gui_tabs.fmt_min(el)}', f'took {gui_tabs.fmt_min(el)}'))
        if job.cancelled:
            x = self.progress.get('ext') or {}
            self.prog_title.set(T('Abgebrochen', 'Cancelled')+(T(f' - {x["done"]} von {x["total"]} Inseln waren fertig',
                                                                 f' - {x["done"]} of {x["total"]} islands were done')
                                                               if x.get('total') else ''))
            self.stage_var.set(T(f'Abgebrochen ({kind_text(kind)}, Seed {seed}). ', f'Cancelled ({kind_text(kind)}, seed {seed}). ')
                               + getattr(job, 'kill_report', ''))
            self.pbar['value'] = 0
            self._set_steps(None)
            for iid in running:
                self.log_line(T(f'  {iid}: nicht fertig (abgebrochen) - zählt nicht, wird beim nächsten Lauf neu gebaut',
                                f'  {iid}: not finished (cancelled) - does not count, rebuilt next time'))
            self.log_line(T('--- abgebrochen ---', '--- cancelled ---')+' '+getattr(job, 'kill_report', ''))
        elif not ok:
            e = err or T('Exitcode ', 'exit code ')+str(code)
            self.prog_title.set(T(f'Fehler bei {kind_text(kind)}', f'Error in {kind_text(kind)}'))
            self.stage_var.set(T(f'Fehler bei {kind_text(kind)} (Seed {seed}): {e}', f'Error in {kind_text(kind)} (seed {seed}): {e}'))
            self.pbar['value'] = 0
            self._set_steps(last_step or self.STAGE_STEP.get(self.progress.get('stage')), bad=True)
            self.error_dialog(T(f'{kind_text(kind)} Seed {seed} fehlgeschlagen', f'{kind_text(kind)} seed {seed} failed'), e,
                              getattr(job, 'trace', ''), job.args)
        else:
            self.pbar['value'] = 1000
            self._set_steps('done')
            self.prog_title.set(T(f'{kind_text(kind)} fertig', f'{kind_text(kind)} done'))
            if kind in ('generate', 'island'):
                passed = res and res.get('passed')
                self.prog_title.set(T(f'Insel {job_size}-{seed} fertig: ', f'Island {job_size}-{seed} done: ')
                                    + (T('BESTANDEN', 'PASSED') if passed else T('verworfen', 'rejected')))
                self.stage_var.set(T(f'{job_size} Seed {seed} fertig nach {gui_tabs.fmt_min(el)}: ', f'{job_size} seed {seed} done after {gui_tabs.fmt_min(el)}: ')
                                   + (T('BESTANDEN', 'PASSED') if passed else T('verworfen', 'rejected')))
            elif kind in ('publish', 'export_island'):
                self.stage_var.set(T(f'Seed {seed} exportiert ({el:.0f} s)', f'Seed {seed} exported ({el:.0f} s)'))
                self.export_var.set(T('Paket: ', 'Package: ')+f'{res.get("folder_abs")}\\{res.get("mod_folder")}\n'
                                    f'ZIP: {res.get("zip")} ({res.get("zip_bytes", 0)/1e6:.1f} MB)'
                                    + (f', GUID {res.get("guid")}' if res.get('guid') else '')
                                    + (T('\nSeed-Code: ', '\nSeed code: ')+res['seed_code'] if res.get('seed_code') else ''))
            elif kind == 'layers':
                self.stage_var.set(T(f'Layer für Seed {seed} berechnet.', f'Layers for seed {seed} computed.'))
            else:
                x = self.progress.get('ext') or {}
                if x.get('total'):
                    self.prog_title.set(T(f'{kind_text(kind)} fertig - {x["done"]} von {x["total"]} Inseln generiert',
                                          f'{kind_text(kind)} done - {x["done"]} of {x["total"]} islands generated'))
                msg = self.ext_job_done(kind, res or {}, True)
                self.stage_var.set(msg or T(f'{kind_text(kind)} fertig nach {gui_tabs.fmt_min(el)}.',
                                            f'{kind_text(kind)} done after {gui_tabs.fmt_min(el)}.'))
        if not ok and kind in ('karte', 'pool', 'tamper', 'batch', 'favexport', 'testworld'):
            self.ext_job_done(kind, res or {}, False)
        if kind in ('generate', 'publish', 'layers', 'island', 'export_island'):
            self.refresh_seeds()
            if reload_island:
                self.load_seed(seed, self.view_dir)
        if kind in ('generate', 'island'):
            self.gallery_soon()
        if kind in ('publish', 'export_island') and ok and self.after_publish_install and res:
            # R1: 'publish' (generator_v3) names mod_folder, 'export_island' (gui_worker.export_islands) lists mods
            mods = [Path(res['folder_abs'])/res['mod_folder']] if res.get('mod_folder') else [Path(m) for m in res.get('mods') or []]
            if mods:
                self.install(mods[0])
            else:
                self.oneclick_install = False
        elif kind in ('publish', 'export_island'):
            self.oneclick_install = False
        if kind in ('generate', 'island') and getattr(self, 'oneclick', False):
            self.oneclick = False
            if ok and res and res.get('passed'):
                self.root.after(200, self._oneclick_export)
            elif ok:
                messagebox.showinfo(T('Erzeugen + installieren', 'Generate + install'),
                                    T(f'Seed {seed} hat die Prüfung nicht bestanden und wird nicht installiert. '
                                      f'Bitte einen anderen Seed wählen (Zufallsseed) und erneut klicken.',
                                      f'Seed {seed} did not pass the check and is not installed. '
                                      f'Please choose another seed (random seed) and click again.'))

    # ---------------------------------------------------------------- N5: error dialog with report + log file
    def error_report(self, title, err, trace='', args=None):
        lines = self.log.get('1.0', 'end-1c').splitlines()[-80:]
        return '\n'.join([f'{NAME} {APP_VERSION} - {datetime.datetime.now():%Y-%m-%d %H:%M:%S}',
                          f'{title}', f'Fehler/Error: {err}', 'Befehl/Command: gui_worker.py '+' '.join(str(a) for a in (args or [])),
                          f'Python: {self.python}', f'WS: {self.ws}', f'Sprache/Language: {gui_i18n.LANG}', '',
                          'Trace:', trace or '-', '', 'Log (letzte 80 Zeilen / last 80 lines):']+lines)

    def error_dialog(self, title, err, trace='', args=None):
        report = self.error_report(title, err, trace, args)
        path = None
        try:
            d = self.log_dir()
            d.mkdir(parents=True, exist_ok=True)
            path = d/f'fehler-{datetime.datetime.now():%Y%m%d-%H%M%S}.txt'
            path.write_text(report, encoding='utf-8')
        except OSError:
            path = None
        if getattr(self, '_screenshot_mode', False):
            return path
        w = tk.Toplevel(self.root)
        w.title(T('Fehler', 'Error'))
        w.configure(bg=gui_theme.PANEL)
        w.transient(self.root)
        f = ttk.Frame(w, style='Panel.TFrame', padding=14)
        f.pack(fill='both', expand=True)
        ttk.Label(f, text=title, style='PFail.TLabel').pack(anchor='w')
        ttk.Label(f, text=str(err), style='Panel.TLabel', wraplength=640, justify='left').pack(anchor='w', pady=(4, 8))
        txt = tk.Text(f, height=14, width=100, font='AnnoMono', bg=gui_theme.LOG_BG, fg=gui_theme.LOG_FG, relief='flat')
        txt.insert('1.0', report)
        txt.configure(state='disabled')
        txt.pack(fill='both', expand=True)
        if path:
            ttk.Label(f, text=T('Bericht gespeichert: ', 'Report saved: ')+str(path), style='PHint.TLabel').pack(anchor='w', pady=(6, 0))
        bf = ttk.Frame(f, style='Panel.TFrame')
        bf.pack(fill='x', pady=(10, 0))
        ttk.Button(bf, text=T('Bericht kopieren', 'Copy report'), style='Accent.TButton',
                   command=lambda: (self.root.clipboard_clear(), self.root.clipboard_append(report),
                                    self.stage_var.set(T('Fehlerbericht kopiert.', 'Error report copied.')))).pack(side='left')
        ttk.Button(bf, text=T('Logordner öffnen', 'Open log folder'), command=self.open_log_dir).pack(side='left', padx=6)
        ttk.Button(bf, text='OK', command=w.destroy).pack(side='right')
        w.bind('<Escape>', lambda e: w.destroy())
        return path

    def generate(self):
        s = self._parse_seed(allow_empty=True)
        if s is False:
            return
        if s is None:
            self.random_seed()
            s = int(self.seed_var.get())
        sd = self.seed_dir(s)
        if gui_preview.gate_file(sd, self.size()).exists():
            if self.size() != 'XL':
                self.load_seed(s)
                self.stage_var.set(T(f'{self.size()} Seed {s} ist schon gebaut (aktuelle Version) - geladen.',
                                     f'{self.size()} seed {s} is already built (current version) - loaded.'))
                return
            if not messagebox.askyesno(T('Seed neu erzeugen', 'Generate seed again'),
                                       T(f'Seed {s} wurde schon erzeugt. Neu generieren (überschreibt {sd.name})?',
                                         f'Seed {s} was generated already. Generate again (overwrites {sd.name})?')):
                return
        self._start_generate(s)

    def _start_generate(self, s):
        self._remember_seed(s)
        self.seed = s
        self.view_dir = self.seed_dir(s)
        self.seed_var.set(str(s))
        self.layers, self.gate, self.base = None, None, {}
        self.show_gate()
        self.export_var.set('')
        if self.size() == 'XL' and not A1_GUI:
            self.start_job('generate', s)
        else:                       # N2: every size through gui_worker island (XL/L = konstrukt_a1, A1 -> F3)
            self.start_job('island', s, [self.size(), s])
        self.redraw()
        self.show_render()

    def _volcanic_preview_bg(self, sd):
        """e59a: VS/VM/K preview in the volcanic material set colours is missing or stale -> render it in the
        background with the worker (`gui_worker.py preview`), then redraw; the Latium-coloured build preview is shown
        meanwhile."""
        key = str(sd)
        pending = self.__dict__.setdefault('_preview_pending', set())
        if key in pending or self.seed is None:
            return
        if self.python is None:
            self.python = find_python(self.settings, self.ws)
        if self.python is None:
            return
        pending.add(key)
        args = [str(self.python), '-u', str(self.ws/'Generator GUI'/'gui_worker.py'), 'preview', self.size(), str(self.seed)]

        def run():
            try:
                subprocess.run(args, cwd=str(self.ws), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               stdin=subprocess.DEVNULL, env=child_env(), creationflags=NO_WINDOW, timeout=300)
            except (OSError, subprocess.SubprocessError):
                pass

            def done():
                if self.view_dir == sd:
                    self.base.pop('top', None)
                    self.redraw()
            self.root.after(0, done)
        threading.Thread(target=run, daemon=True).start()

    def close(self):
        if self.job is not None:
            if not messagebox.askyesno(T('Beenden', 'Quit'), T('Ein Vorgang läuft noch. Abbrechen und beenden?',
                                                               'A job is still running. Cancel it and quit?')):
                return
            self.job.cancel()
        try:
            if self.root.state() == 'normal':
                self.settings['geometry'] = self.root.geometry()
            self.settings['zoomed'] = self.root.state() == 'zoomed'
        except tk.TclError:
            pass
        save_settings(self.settings)
        self.root.destroy()

    def cancel(self, ask=True):
        if self.job is None or getattr(self.job, 'cancelling', False):
            return
        x = self.progress.get('ext') or {}
        more = T(f'\n\n{x["done"]} von {x["total"]} Inseln sind fertig und bleiben im Cache (werden beim nächsten Lauf '
                 f'wiederverwendet). Inseln im Bau zählen nicht.',
                 f'\n\n{x["done"]} of {x["total"]} islands are done and stay in the cache (reused next time). Islands '
                 f'being built do not count.') if x.get('total') else ''
        if ask and not messagebox.askyesno(T('Abbrechen', 'Cancel'), T('Laufenden Vorgang abbrechen?', 'Cancel the running job?')+more):
            return
        if self.job is None:
            return
        self.job.cancelling = True
        self.btn_cancel.configure(state='disabled')
        self.prog_title.set(T('Breche ab ...', 'Cancelling ...'))
        threading.Thread(target=self.job.cancel, daemon=True).start()

    def generate_install(self):
        """R1 one-click path: generate (or reuse) the seed, then export + install + own profile without further questions."""
        if not self._ensure_mods_dir():
            return
        self.oneclick = True
        self.generate()
        if self.job is None and getattr(self, '_prep', None) is None:   # built already / said no (release: no first-start prep)
            self.oneclick = False
            if self.gate and self.gate.get('passed'):
                self._oneclick_export()

    def _oneclick_export(self):
        if self.seed is None or not (self.gate and self.gate.get('passed')):
            self.stage_var.set(T('Erzeugen + installieren: keine bestandene Insel geladen.',
                                 'Generate + install: no passed island loaded.'))
            return
        self.install_var.set(True)
        self.oneclick_install = True
        self.export()

    def export(self):
        if self.seed is None or not (self.gate and self.gate.get('passed')):
            return
        self.after_publish_install = bool(self.install_var.get())
        if self.after_publish_install and not self._ensure_mods_dir():
            self.after_publish_install = False
            return
        if self.size() == 'XL' and not A1_GUI:
            self.start_job('publish', self.seed)
        else:                       # N2: one island mod per class+seed (karte_r5.export_island_mod) for every size
            self.start_job('export_island', self.seed, [self.size(), self.seed])

    def _ensure_mods_dir(self):
        if self.mods_dir is None or not self.mods_dir.parent.is_dir():
            messagebox.showinfo(T('Mod-Ordner', 'Mods folder'),
                                T(f'Mod-Ordner von {GAME_NAME} nicht gefunden. Bitte wählen (normal: Dokumente/Anno 117 - Pax Romana/mods).',
                                  f'Mods folder of {GAME_NAME} not found. Please choose it (normally: Documents/Anno 117 - Pax Romana/mods).'))
            self.ask_mods()
        return self.mods_dir is not None and self.mods_dir.parent.is_dir()

    def install(self, src_mod):
        target = self.mods_dir/src_mod.name
        note = (T(f'\n\nVorhanden: {target}\nwird verschoben nach {self.backup_root()} (nicht gelöscht).',
                  f'\n\nExisting: {target}\nis moved to {self.backup_root()} (not deleted).') if target.exists() else '')
        oneclick, self.oneclick_install = getattr(self, 'oneclick_install', False), False
        if not oneclick and not messagebox.askyesno(T('Installieren', 'Install'),
                                   T(f'{src_mod.name}\nnach {self.mods_dir} kopieren und im aktiven Mod-Profil aktivieren?{note}\n\nAnno vorher beenden.',
                                     f'Copy {src_mod.name}\nto {self.mods_dir} and enable it in the active mod profile?{note}\n\nClose Anno first.')):
            self.export_var.set(self.export_var.get()+T('\nNicht installiert.', '\nNot installed.'))
            return
        self.btn_export.configure(state='disabled')

        def done(msg):
            self._export_state()
            self.export_var.set(self.export_var.get()+'\n'+msg)
        self.install_many([src_mod], done)

    def backup_root(self):
        return self.ws/'work'/'installed-backup-generator'

    def save(self):
        save_settings(self.settings)

    def do_install(self, src_mod, mods_dir, backup_root, log=None):
        return install_mod(src_mod, mods_dir, backup_root, log)     # module-level name: release override applies

    def open_package(self):
        p = self.pub_dir()
        if p is not None and p.is_dir():
            os.startfile(str(p))

    # ---------------------------------------------------------------- screenshot (report)
    def screenshot(self, path, last=True):
        from PIL import ImageGrab
        self._screenshot_mode = True
        self.root.update()
        self.root.lift()
        self.root.attributes('-topmost', True)
        self.root.update()
        time.sleep(.5)
        img = window_image(self.root)          # PrintWindow: also works when the window is covered or the screen locked
        if img is None:
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            w, h = self.root.winfo_width(), self.root.winfo_height()
            img = ImageGrab.grab(bbox=(x, y, x+w, y+h), all_screens=True)
        img.save(path)
        self.root.attributes('-topmost', False)
        if not last:
            return
        if getattr(self, '_poll_id', None):
            self.root.after_cancel(self._poll_id)
        if self.job is not None:
            self.job.cancel()
        self.root.destroy()


def window_image(root):
    """Client area of the Tk window via PrintWindow (PW_CLIENTONLY | PW_RENDERFULLCONTENT); None if not available."""
    try:
        import ctypes
        from ctypes import wintypes
        u32, g32 = ctypes.windll.user32, ctypes.windll.gdi32
        hwnd = u32.GetParent(root.winfo_id()) or root.winfo_id()
        rc = wintypes.RECT()
        u32.GetClientRect(hwnd, ctypes.byref(rc))
        w, h = rc.right-rc.left, rc.bottom-rc.top
        if w <= 0 or h <= 0:
            return None
        hdc = u32.GetDC(hwnd)
        mdc = g32.CreateCompatibleDC(hdc)
        bmp = g32.CreateCompatibleBitmap(hdc, w, h)
        g32.SelectObject(mdc, bmp)
        ok = u32.PrintWindow(hwnd, mdc, 1 | 2)

        class BIH(ctypes.Structure):
            _fields_ = [('biSize', wintypes.DWORD), ('biWidth', wintypes.LONG), ('biHeight', wintypes.LONG),
                        ('biPlanes', wintypes.WORD), ('biBitCount', wintypes.WORD), ('biCompression', wintypes.DWORD),
                        ('biSizeImage', wintypes.DWORD), ('biXPelsPerMeter', wintypes.LONG),
                        ('biYPelsPerMeter', wintypes.LONG), ('biClrUsed', wintypes.DWORD), ('biClrImportant', wintypes.DWORD)]
        bih = BIH(ctypes.sizeof(BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = ctypes.create_string_buffer(w*h*4)
        g32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bih), 0)
        g32.DeleteObject(bmp)
        g32.DeleteDC(mdc)
        u32.ReleaseDC(hwnd, hdc)
        if not ok:
            return None
        img = Image.frombuffer('RGBA', (w, h), buf.raw, 'raw', 'BGRA', 0, 1).convert('RGB')
        return img if img.getbbox() else None
    except Exception:
        return None



# ------------------------------------------------------------------ release overrides (tools/sync_from_workspace.py)
# Inserted by the release sync; the functions above stay as in <WS>.  Module-level names are looked up at call
# time, so these replacements apply everywhere in this file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # generator/ (appenv, prepare_data)
import appenv as _appenv
import release_gui as _release
find_game_dir = _appenv.find_game_dir
find_mods_dir = _appenv.find_mods_dir
find_ws = _release.make_find_ws(find_ws)
find_python = _release.make_find_python(find_python)
install_mod = _release.make_install_mod(install_mod)
App = _release.patch_app(App)
A1_GUI = A1_GUI and _release.a1_ready()     # R1: A1 pipeline only with its first-start data

def main(argv):
    def opt(key, default=None):
        return argv[argv.index(key)+1] if key in argv else default
    seed = int(opt('--seed')) if '--seed' in argv else None
    shot = opt('--screenshot')
    delay = opt('--shot-delay', '6')
    opts = dict(tab=opt('--tab'), lang=opt('--lang'), mods_dir=opt('--mods-dir'), size=opt('--size'), dlc='--dlc' in argv,
                mode=opt('--mode'), start_mode='--start-mode' in argv,
                mode_seed=opt('--mode-seed'), cancel_after=opt('--cancel-after'), oneclick='--oneclick' in argv)
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    global MAP
    if root.winfo_screenheight() < 1100:          # N5: 1680x1050 - the themed header + progress panel need ~50 px
        MAP = 664
    app = App(root, seed, shot, '--generate' in argv, delay, '--all-layers' in argv, opts=opts)

    def report(exc, val, tb):
        import traceback
        text = ''.join(traceback.format_exception(exc, val, tb))
        try:
            with open(APP_DIR/'gui-error.log', 'a', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ')+text+'\n')
            app.log_line(T('GUI-Fehler: ', 'GUI error: ')+text.strip().splitlines()[-1]+T(' (Details in gui-error.log)', ' (details in gui-error.log)'))
        except Exception:
            pass
    root.report_callback_exception = report
    root.mainloop()


if __name__ == '__main__':
    main(sys.argv[1:])
