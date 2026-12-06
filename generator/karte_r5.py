"""R5 + R6: complete new Latium map from the seed (optionally with the volcano DLC) and 'n islands into the pool'.

Report: reports/generator/r5-karte.md (project folder).  From <WS> ('import ogdata' happens first):

    python karte_r5.py karte <seed> [--dlc] [--jobs N]    R5: whole map -> 'Generator Karten/Karte-<code>/'
        P5D: --jobs N | auto (default auto = min(logical CPUs - 1, free RAM // 3.0 GB), plan workers per build
        = (CPUs - 1) // jobs, at least 2 while jobs < CPUs - 1); --gaming or env KARTE_GAMING=1 = 1 build, serial
        plan search, BelowNormal / nice 10, pause below 3 GB free RAM (all commands; P5D_OFF=1 = P1 behaviour)
    python karte_r5.py karte <seed> [--dlc] --debug [--kontore XL-0145,L-0086|start]
                                                         + R13b debug mod -> 'Generator Karten/Karte-<code>-Debug/'
    python karte_r5.py debug <folder> [--kontore ...]    R13b debug mod for an existing map package (retrofit)
    python karte_r5.py pool <seed> [--n 2] [--sizes S,M,L,XL] [--jobs N]
                                                         R6: n generated islands per size, ONE mod -> 'Generator Karten/Pool-<code>/'
    python karte_r5.py plan <seed> [--dlc]               layout + places + island candidates only (no build)
    python karte_r5.py inseln <cls> <seeds> [--jobs N]   build / reuse single islands of a class (cache warm-up, tests)
    python karte_r5.py check <folder>                    re-run the offline package checks
    python karte_r5.py vorrat [--ziel XL=6,L=4,M=10,S=8,VM=3,VS=3] [--gaming] [--max-gb 10] [--stunden H] | --status | --stop
        P5C (vorrat_p5c.py): build passing + fitting islands per class ahead (island stock); `karte` takes free stock
        islands first and builds only the rest; karte --zuordnung <Inselgenerator-Zuordnung.json> rebuilds a map with
        exactly the stored island per place; karte --ohne-vorrat / env P5C_OFF=1 = selection from the seed only

Everything depends on the seed only (rule 1):
  * layout   = one of the five Latium pool templates (corners/default/chain/donut/rift, medium), sha256(seed);
  * places   = every random island place of the template that the generator can fill (Starter/Normal XL/L/M/S;
               with --dlc also the Vulcan M/S places and the continent).  Pirate and third-party places stay random OG
               (they carry NPC islands, not pool islands);
  * islands  = per class a seed-ordered candidate list (sha256(map seed, class, island seed)); the first candidates that
               pass the class gate (unchanged gates of R3/R3b/R4 incl. the hard slot rule) AND fit the place (land at most
               16 tiles beyond the OG land envelope of the class, like the R7 template gate) are used, in candidate order -
               so parallel building cannot change the result.  Map islands use island seeds 1-999, pool islands 1000-1999
               (no shared GUID between a map package and a pool package).
Classes and generators (all existing, unchanged; nothing procedural added):
  N2 / SM: XL, L and (tester 23.11.) M, S are built by `konstrukt_a1.py generate <cls> <seed>` (A1_CLASSES below: A1 plan,
  K1, F1/F2/F3, G1/G2/T1/T2/T3/G3/K2; M / S with the OG parameters of their class, S = the river class SF).  The two
  lines below describe the generators underneath (and the old M / S entry with SM_A1_OFF=1):
  XL, L, M = stadtkern_r3b.generate (r3b.2: Stadtkern/zerklueftet from the seed, hard slot rule XL 18/13, L 12/12, M 9/7)
  S        = NEW class 'SF' here: groessen_r3 S with ONE river (OG template roman_island_small_07: 1 river curve, 2 river
             + 4 mine slot objects; like VS in vulkan_r4), hard slot rule S 5 mine / 2 river (OG small_02 / small_07).
             The R3 S generator is river-less and cannot meet the rule, so it is not used.
  VM, VS   = vulkan_r4 (r4.2, VM 6/8, VS 3/1)        K = kontinent_r4 (k5.1, 31/34 fixed, seed outline in E)
Cache: every class keeps its own work folder with gate.json (work/r3b, work/r4, work/r5/inseln); a passed seed is never
rebuilt.  Parallel: one child process per island (hooks are process-global), --jobs at a time, longest classes first.
Map export: TAMPER (R7 wrapper) - base template 2048 (no DLC paths at all) or, with --dlc, the enlarged DLC01 template
(TAMPER writes the pair: <stem>.a7tinfo = Locked base islands only, <stem>_enlarged.a7tinfo = all, EnlargeDLC 67902), so
the DLC map also runs without the DLC.  Every generated island is its own island mod (own RandomIsland asset + GUID,
rule 5; stable ModID per class+seed, so two map packages can share an island without duplicate GUIDs); the map mod
requires them.  Nothing is installed into the game; existing output folders are moved aside, never deleted (rule 6).
SK (startkontor.py, the tester 02.12.): the game spawns the start Kontor + ship at the start island's Coastline_StartCoast;
generated XLs have none, so after fix_places the Starter role goes to the fixed L/XL islands that have one (same count,
base places); check_map gates it (SK_OFF=1 = old roles).  Old packages: python startkontor.py fix <package> <out>.
"""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(1, str(BASE/'work/r3'))
import ogdata  # noqa: E402,F401
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import functools  # noqa: E402
import p5d_par as P5D  # noqa: E402  P5D: one plan for --jobs and the plan-search pools, gaming mode
import p8_fast as P8   # noqa: E402  P8: VS / VM map budget + fit, build order (P8_OFF=1: e732cdf)
import time  # noqa: E402
import zlib  # noqa: E402

WORK = BASE/'work/r5'
OUT = __import__('appenv').long_path(BASE/'Generator Karten')   # release: long paths (appenv.long_path)
ME = str(Path(__file__).resolve())
VERSION = 'r5.1'
SF_VERSION = 'r5s.3'               # r5s.2: B1 river / tint / seam fixes + B1 gate; r5s.3: B1 knots + site material blend


def B1_VERSION():
    import fluss_b1
    return fluss_b1.VERSION
LAYOUTS = ('corners_01', 'default_01', 'chain_01', 'donut_01', 'rift_01')
PLACE_CLASS = {'ExtraLarge': 'XL', 'Large': 'L', 'Medium': 'M', 'Small': 'S'}
VULCAN_CLASS = {'Medium': 'VM', 'Small': 'VS'}
CLS_IDX = {'XL': 0, 'L': 1, 'M': 2, 'S': 3, 'VM': 4, 'VS': 5}
WORD = {'XL': 'extralarge', 'L': 'large', 'M': 'medium', 'S': 'small', 'VM': 'medium', 'VS': 'small'}
OG_ENVELOPE = {'XL': 'extralarge', 'L': 'large', 'M': 'medium', 'S': 'small', 'VM': 'medium', 'VS': 'small'}
ORDER = ('K', 'VS', 'VM', 'XL', 'L', 'M', 'S')        # submit the long classes first (makespan)
SEED_RANGE = {'karte': (1, 999), 'pool': (1000, 1999), 'vorrat': (1, 999)}   # P5C: stock islands = map islands
K_RANGE = (1, 999)
MAX_OVERHANG = 16
GUID_ISLAND0 = 1947910000          # + 2000 * class index + island seed  (1947910000 - 1947921999)
GUID_MAP0 = 1947930000             # + 10 * (crc32(slug) % 2000): 7 TAMPER GUIDs per map / pool package
MAX_TRIES = int(os.environ.get('KARTE_MAX_TRIES', '6'))                      # extra candidates per class and needed island before a place stays OG-random  (N2: env KARTE_MAX_TRIES)
K_OG = os.environ.get('KARTE_K_OG') == '1'             # with --dlc: keep the OG continent (no generated K), the tester 28.11.
DROP_UNFILLED = os.environ.get('KARTE_DROP_UNFILLED') == '1'   # the tester 28.11.: unfilled player places leave the template
CACHE_ONLY = os.environ.get('KARTE_CACHE_ONLY') == '1'   # N2: candidates without a current cached build are skipped
TPL_SF = WORK/'tpl/data/base/provinces/roman/islands/pool'


# ================================================================== S with a river ('SF'), hooked into groessen_r3
SF = dict(N=256, template='roman_island_small_07', word='small', placeholder=None, type='Normal', anchor=42366,
          anchor_name='roman_small07', guid0=GUID_ISLAND0+2000*3, harbours=2, rivers=1, salt=9, pool_size='Small')
SF_SLOTS = dict(mine=5, river=2)    # hard slot rule S: OG maximum small_02 (5 mine) / small_07 (2 river)


SF_ARCHIVES = ('provinces_roman', 'zz_patchfiles_150', 'zz_patchfiles_151', 'zz_patchfiles_152', 'zz_patchfiles_160',
               'zz_patchfiles_161', 'zz_patchfiles_200', 'zz_patchfiles_210', 'zz_patchfiles_300')


def sf_template_restore():
    """SM: a work copy of small_07 without its .a7m / .a7minfo (WS 24.11.: only .a7me, .a7minfo.orig and _gamedata
    were left under work/r5/tpl, every new S build stopped in sf_template) is completed again: the kept original
    .a7minfo.orig when only the edited .a7minfo is gone, otherwise the template is read again from the local
    installation (read-only, patch overlays in load order - work/r5/extract_s07.py)."""
    d = TPL_SF/SF['template']
    a7m, info = d/(SF['template']+'.a7m'), d/(SF['template']+'.a7minfo')
    if a7m.is_file() and info.is_file():
        return False
    orig = info.with_name(info.name+'.orig')
    if a7m.is_file() and orig.is_file():
        shutil.copy2(orig, info)
        return True
    from rda_read import extract, GAME
    pat = r'^data/base/provinces/roman/islands/pool/(%s)/' % SF['template']
    for a in SF_ARCHIVES:
        p = GAME/(a+'.rda')
        if p.exists():
            extract(p, pat, str(WORK/'tpl'))
    if orig.is_file() and info.is_file():
        orig.unlink()                            # the fresh extract is the original again
    return True


def sf_template():
    """small_07 lists its two river slots under two assets (one random 2969, one fixed 38471); objects_v110 authors only
    the 2969 list (and turns it into 38471 at the end, make_fixed).  The work copy gets both river entries in the 2969
    list - same objects, same ids, same positions; the extracted original stays next to it as .orig."""
    from native_io import db
    import objects_v110 as O110
    sf_template_restore()
    f = TPL_SF/SF['template']/(SF['template']+'.a7minfo')
    meta = db.parse(f.read_bytes())
    lists = O110._slot_lists(meta)
    if 38471 not in lists:
        return False
    orig = f.with_name(f.name+'.orig')
    if not orig.exists():
        shutil.copy2(f, orig)
    lo, hi = lists[38471]
    entries = meta.nodes[lo+1:hi]
    lo69, hi69 = lists[O110.RIVER_ASSET]
    meta.nodes[hi69:hi69] = entries
    lo, hi = O110._slot_lists(meta)[38471]
    del meta.nodes[lo-1:hi+1]
    import build_sinus_viridis as bsv
    import collections
    cnt = collections.Counter(a for a, _ in bsv.entries(meta).values())
    assert cnt[O110.RIVER_ASSET] == 2 and 38471 not in cnt, cnt
    tmp = f.with_name(f.name+'.tmp')
    tmp.write_bytes(db.build(meta))
    os.replace(tmp, f)
    return True


def sf_hook():
    """groessen_r3 + slot rule for the class SF (parent and child processes), modelled on vulkan_r4.hook (VS)."""
    import groessen_r3 as r3
    import slots_r3b as S3
    if getattr(r3, '_r5_hooked', False):
        return r3
    import vulkan_r4 as V
    V.freeze_sources(('makro_v2', 'groessen_r3', 'generator_v3', 'slots_v112', 'slots_r3b'))
    r3._r5_hooked = True
    r3.WORK = WORK/'inseln'                    # plans / ref / seeds of SF under work/r5/inseln
    r3.SIZES['SF'] = dict(SF)
    r3.PLAN_RATIO['SF'], r3.TARGET_FROM['SF'], r3.MIN_MARGIN['SF'] = r3.PLAN_RATIO['S'], r3.TARGET_FROM['S'], r3.MIN_MARGIN['S']
    S3.SLOT_MIN['SF'] = dict(SF_SLOTS)
    orig_og = r3.og_by_size

    def og_by_size():
        out = orig_og()
        out['SF'] = out['S']                     # statistics and gates of the Latium S islands
        return out
    r3.og_by_size = og_by_size
    orig_pg = r3.plan_gates

    def plan_gates(size):
        G = orig_pg(size)
        if size == 'SF':
            # as VS: the makro plan draws a whole network of which the terrain keeps ONE system (one_river)
            G['rivers'] = [1., 2.]
            G['river_len'][1] = 2*max(G['river_len'][1], 86.9)      # OG small_07: 86.9 tiles
        return G
    r3.plan_gates = plan_gates
    orig_tp = r3.template_paths

    def template_paths(size):
        if size != 'SF':
            return orig_tp(size)
        t = SF['template']
        d = TPL_SF/t
        return dict(stem=t, dir=d, a7m=d/(t+'.a7m'), a7me=d/(t+'.a7me'), a7minfo=d/(t+'.a7minfo'), gd=d/'_gamedata'/t)
    r3.template_paths = template_paths
    orig_enter = r3.makro_size.__enter__

    def enter(self):
        import makro_v2 as mk
        for k in ('gates', 'params', 'harbour_bays_of', 'attempt'):
            if k in r3._ORIG:
                setattr(mk, k, r3._ORIG[k])
        return orig_enter(self)
    r3.makro_size.__enter__ = enter
    import stadtkern_r3b as SK
    SK._r3_slot_targets(r3)                      # template slot counts -> class targets (5 / 2), river min = target
    orig_gate = r3.gate

    def gate(size, seed, package_check=None):
        res = orig_gate(size, seed, package_check)
        if size == 'SF':
            res = SK._slot_gate(size, res)
            res['r5'] = SF_VERSION
        return res
    r3.gate = gate
    orig_export = r3.export
    r3.export = lambda size, seed, dest: sf_export(r3, size, seed, dest) if size == 'SF' else orig_export(size, seed, dest)
    import generator_v3 as g3
    orig_run = g3._run

    def run(cmd, log):
        cmd = [str(c) for c in cmd]
        if cmd[1].endswith('groessen_r3.py'):
            cmd = [cmd[0], ME, '_r3']+cmd[2:]
        return orig_run(cmd, log)
    g3._run = run
    return r3


def sf_export(r3, size, seed, dest_root):
    """Staging package of an SF island for the R3 package check / gate (as vulkan_r4.export; the map and pool packages
    are written later by island_def / export_island_mod with the r5 GUIDs)."""
    import zusatzinsel as Z
    isl = r3.island_def(size, seed)
    out, src, a7m = r3.build_paths(size, seed)
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    mod = dest_root/isl['mod_folder']
    if mod.exists():
        shutil.rmtree(mod)
    Z.export_island(src, r3.XL_STEM, mod, isl)
    assets = mod/'data/base/config/export/assets.xml'
    assets.parent.mkdir(parents=True)
    assets.write_text(r3.assets_xml(isl), encoding='utf-8')
    german = (f'Inselgenerator R5, Seed {seed}: eigenstaendige ZUSAETZLICHE kleine (S) Insel mit Fluss im Latium-Inselpool '
              f'(GUID {isl["guid"]}, Pfad {isl["dir"]}). Komplett aus dem Seed erzeugt. Ersetzt keine Originalinsel.')
    english = (f'Island generator R5, seed {seed}: additional small island with a river (own GUID {isl["guid"]}, own path), '
               'generated from the seed alone. Replaces no original island.')
    info = json.loads(Z.island_modinfo(isl, german, english))
    info['ModName'] = Z._languages(f'Generator Seed S-{seed:03d} - Zusatzinsel (S-Pool, Fluss)')
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return mod, isl


def sf_child(argv):
    """Child process of an SF terrain / build stage (argv = groessen_r3 stage arguments)."""
    import slots_r3b as S3
    import vulkan_r4 as V
    stage, size = argv[0], argv[1]
    r3 = sf_hook()
    import generator_v3 as g3
    if stage == '_terrain':
        orig_tc = r3.terrain_context

        def terrain_context(sz):
            orig_tc(sz)
            V.one_river(g3)                      # keep ONE river system (template carries one river curve)
            S3.install_terrain(sz)
        r3.terrain_context = terrain_context
    elif stage == '_build':
        S3.install_build(size)
    sys.argv = ['groessen_r3.py']+list(argv)
    r3.main(list(argv))


_SFT = threading.Lock()
_SFT_DONE = []


def sf_template_once():
    """sf_template in its own process (build_sinus_viridis_15 reads sys.argv on import)."""
    with _SFT:
        if not _SFT_DONE:
            subprocess.check_call([sys.executable, ME, '_sftpl'], cwd=str(BASE))
            _SFT_DONE.append(True)


def sf_generate(seed):
    r3 = sf_hook()
    return r3.generate('SF', seed)


# ================================================================== one island of a class (cache, build, fit)
# N2: XL and L come from the current generator pipeline A1 -> A4 -> K1 -> V2/V3 -> F1 -> F2 -> F3
# (konstrukt_a1.generate: A1 plan, A1 children, K1 coast, F1 export, F2 rivers, F3 mines/access) - the same entry,
# seed folder (konstrukt_a1.seed_dir, A1_SEED_ROOT respected) and gate as the direct generator run
# `python konstrukt_a1.py generate <cls> <seed>`.  VM/VS stay vulkan_r4.
# SM (tester 23.11.: "S und M Inseln sollen genauso funktionieren"): M and S run the same entry - M with the OG
# parameters of the M class, S as the river class SF (template small_07, konstrukt_a1.r3_size) - and get every
# root fix of XL / L (F1/F2/F3, G1/G1b, G2/G2b, T1, T2, T3, G3, K2).  Seed folders work/a1/M, work/a1/S: the old
# r3b M builds (work/r3b/M) and SF builds (work/r5/inseln/SF) are never reused.  SM_A1_OFF=1 = old state.
A1_CLASSES = ('XL', 'L')+(('M', 'S') if os.environ.get('SM_A1_OFF', '') != '1' else ())


def a1_class(cls):
    return cls in A1_CLASSES and os.environ.get('N2_PIPELINE_OFF') != '1'


def work_dir(cls, seed):
    if a1_class(cls):
        import konstrukt_a1
        return konstrukt_a1.seed_dir(cls, seed)
    if cls in ('XL', 'L', 'M'):
        return BASE/'work/r3b'/cls/f's{seed:03d}'
    if cls in ('VM', 'VS'):
        return BASE/'work/r4'/cls/f's{seed:03d}'
    if cls == 'S':
        return WORK/'inseln/SF'/f's{seed:03d}'
    return BASE/'work/r4/kontinent'/f's{seed:03d}'


XL_STEM = 'roman_island_extralarge_04'


def build_src(cls, seed):
    """Folder of the exported island (stem XL_STEM for every size) - same layout for generator_v3 and groessen_r3."""
    return work_dir(cls, seed)/'build'/'[Map] Sinus Viridis (TAMPER)'/'data/sinus_viridis/vg3'/XL_STEM


def cached(cls, seed):
    """Gate result of a finished seed, or None (not built / other generator version)."""
    d = work_dir(cls, seed)
    f = d/('series.json' if cls == 'K' else 'gate.json')
    if not f.is_file():
        return None
    try:
        g = json.loads(f.read_text())
    except ValueError:
        return None
    if g.get('passed') is None:
        return None
    import stadtkern_r3b
    if cls in ('XL', 'L', 'M') and g.get('r3b') != stadtkern_r3b.VERSION:
        return None
    if cls == 'S' and g.get('r5') != SF_VERSION:
        return None
    if a1_class(cls) and not a1_current(g, cls):
        return None              # N2: XL/L (SM: M/S) only from the current A1 -> F3 pipeline (A1 version, F3 rows in the gate)
    if cls != 'K' and g.get('b1') != B1_VERSION():
        return None              # B1: built before the river / tint / seam fixes or without the B1 gate
    import kueste_k1
    if cls in kueste_k1.GATED and g.get('k1') != kueste_k1.VERSION:
        return None              # K1: built before the OG coast profile (foot, shelf, rocks) or without the K1 gate
    import plateau_b3
    if cls in plateau_b3.REACH_SIZES and g.get('b3') != plateau_b3.VERSION:
        return None              # B3: built before the terraces / aqueduct-slot relief or without the B3 gate
    import raender_b2
    if cls != 'K' and (g.get('values') or {}).get('b2_version') != raender_b2.VERSION:
        return None              # B2: built before the ActiveMapRect / object / road fixes or without the B2 gate
    import f1_export
    if not f1_export.compatible(g, cls):
        return None
    import vulkan_b4
    if cls in ('K', 'VM', 'VS') and g.get('b4') != vulkan_b4.VERSION:
        return None              # B4: built before the volcano fixes (outline, water, slots, rocks) or without the B4 gate
    if cls in ('K', 'VM', 'VS'):
        import grund_g1
        if grund_g1.dlc_ground(cls) and g.get('vdlc') != grund_g1.DLC_VERSION:
            return None
    if g.get('passed'):
        ok = (d/'k768').is_dir() if cls == 'K' else (build_src(cls, seed)/(XL_STEM+'.a7m')).is_file()
        if not ok:
            return None
    return g


F3_GATES = ('f3_mine_own_body', 'f3_mine_access', 'f3_river_access')


def a1_current(g, cls=None):
    """N2: gate.json of a konstrukt_a1 build of the current version with the F3 gate rows (F3 on)."""
    import konstrukt_a1
    import minen_f3
    if g.get('a1') != konstrukt_a1.VERSION:
        return False
    if (cls or g.get('size')) in ('M', 'S') and g.get('sm') != konstrukt_a1.SM_VERSION:
        return False             # SM: M / S built by the old r3b / SF path or an older SM state
    import module_m1                                   # Supervisor 22.11.: G2/G2b springs and B3 terraces are part of
    import plateau_b3                                  # the island - a build of an older G2/B3 is not current
    if (g.get('g2') or {}).get('version') != module_m1.G2_VERSION or g.get('b3') != plateau_b3.VERSION:
        return False
    import kontor_k2                                   # K2: harbour curves of an older build stand in the water
    if kontor_k2.ON and (g.get('values') or {}).get('k2_version') != kontor_k2.VERSION:
        return False
    return not minen_f3.ON or all(k in (g.get('gates') or {}) for k in F3_GATES)


def _cmd(cls, seed):
    py = sys.executable
    if a1_class(cls):
        return [py, str(BASE/'konstrukt_a1.py'), 'generate', cls, str(seed)]
    if cls in ('XL', 'L', 'M'):
        return [py, str(BASE/'stadtkern_r3b.py'), 'generate', cls, str(seed)]
    if cls in ('VM', 'VS'):
        return [py, str(BASE/'vulkan_r4.py'), 'generate', cls, str(seed)]
    if cls == 'S':
        return [py, ME, '_sf', str(seed)]
    return [py, str(BASE/'kontinent_r4.py'), 'generate', str(seed)]


_ENV_CACHE = {}


def og_envelope(cls):
    """Union of the land boxes (height > 0, a7m tile frame) of the OG Latium islands of the class size."""
    import numpy as np
    word = OG_ENVELOPE[cls]
    if word in _ENV_CACHE:
        return _ENV_CACHE[word]
    box = None
    for d in (BASE/'work/og-cache', BASE/'work/r3/cache'):
        for f in sorted(d.glob(f'roman_island_{word}_0[0-9].npz')):
            h = np.load(f)['h'][:-1:2, :-1:2]
            ys, xs = np.nonzero(h > 0)
            b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
        if box is not None:
            break
    _ENV_CACHE[word] = box
    return box


def land_fit(cls, seed):
    """Tiles the island's land reaches beyond the OG envelope of its size (0 = fits wherever an OG island fits)."""
    import numpy as np
    if cls == 'K':
        return dict(overhang=0, note='continent: OG footprint outside the building area')
    env = og_envelope(cls)
    f = work_dir(cls, seed)/'build'/'layers.npz'
    if env is None or not f.is_file():
        return dict(overhang=None, note='no height data')
    ys, xs = np.nonzero(np.load(f)['hc'] > 0)
    b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    over = max(env[0]-b[0], env[1]-b[1], b[2]-env[2], b[3]-env[3], 0)
    return dict(land_bbox=b, og_envelope=env, overhang=int(over))


# P1: island processes run --jobs at a time and each spawns its own plan-search workers - one BLAS/OpenMP thread
# per process (no oversubscription; results unchanged, measured byte-identical a7m).  Explicit env values win.
CHILD_THREADS = {k: os.environ.get(k, '1') for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
JOB_RAM_GB = float(os.environ.get('KARTE_JOB_RAM_GB', '2.5'))     # P1: peak RAM of one island build (+ its workers)


def _free_ram_gb():
    """Available physical memory in GB (Windows GlobalMemoryStatusEx, else /proc/meminfo / sysconf), None = unknown."""
    try:
        if os.name == 'nt':
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys/2**30
            return None
        return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30
    except Exception:
        return None


def default_jobs():
    """P1: --jobs default = min(logical CPUs - 1, available RAM / JOB_RAM_GB), at least 1 (was a fixed 3).
    P5D: min(logical CPUs - 1, available RAM // (measured peak 2.5 GB + 0.5 GB)); gaming mode 1 (p5d_par.plan)."""
    if not P5D.off():
        return P5D.default_jobs()
    cpu = max(1, (os.cpu_count() or 2)-1)
    ram = _free_ram_gb()
    return max(1, min(cpu, int(ram//JOB_RAM_GB) if ram is not None else cpu))


def plan_jobs(jobs=None):
    """P5D: builds at once for a map / pool / batch run: an explicit --jobs is kept (gaming mode caps it to 1),
    None / 0 = automatic (cores and RAM)."""
    if P5D.off():
        return jobs or default_jobs()
    return P5D.plan(jobs=jobs or None, measure=not jobs)['jobs']


def makro_workers_for(jobs):
    """P5D: plan-search workers per build = (CPUs-1)//jobs, at least 2 while jobs < CPUs-1 (p5d_par.workers_rule)."""
    import makro_v2 as mk
    if P5D.off():
        return mk.batch_workers(jobs) if hasattr(mk, 'batch_workers') else None
    return P5D.workers_for(jobs)


def _child_error(log, code):
    """Hotfix 0.12.4 (GitHub #1): error fields (text + traceback tail) of an island process that ended with exit code
    != 0 and no gate result - the worker reports an error, not a rejected seed."""
    import p6_fast
    c = p6_fast.crash_of(log, code) or dict(error='exit code %s' % code, tail='')
    return dict(error=c['error'].replace('terrain process', 'island process'), error_tail=c['tail'])


def build_island(cls, seed, makro_workers=None):
    """Reuse or build one island in a child process; returns the ledger row (passed, fit, seconds, reused)."""
    t0 = time.time()
    g = cached(cls, seed)
    reused = g is not None
    err = None
    if g is None:
        if cls == 'S':
            sf_template_once()
        log = WORK/'logs'/f'{cls}-{seed:04d}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(CHILD_THREADS)                    # P1: one BLAS thread per island process (--jobs run in parallel)
        if makro_workers:
            env['MAKRO_WORKERS'] = str(makro_workers)
        env['P5B_MAP_FIT'] = '1'                     # P5B: OG-place fit on the plans before terrain (konstrukt_a1)
        if a1_class(cls) or P8.volcanic_map(cls):   # P8: VS / VM map candidates too (vulkan_r4; P8_OFF=1: A1 only)
            env['P6_MAP'] = '1'                      # P6: attempt budget per map candidate (konstrukt_a1, P6_OFF=1: off)
        t_child = time.time()
        with open(log, 'w', encoding='utf-8', errors='replace') as fh:
            # P5D: RAM admission, gaming priority + RAM pause (P5D_OFF=1: plain subprocess.call)
            code = (subprocess.call if P5D.off() else functools.partial(P5D.run_child, label=f'{cls}-{seed:04d}'))(
                _cmd(cls, seed), cwd=str(BASE), stdout=fh, stderr=subprocess.STDOUT, env=env)
        g = cached(cls, seed)
        if g is None and (a1_class(cls) or P8.volcanic_map(cls)):    # P8: VS / VM write the same markers
            import p5b_fit
            pre = p5b_fit.read_marker(work_dir(cls, seed), t_child-1) if p5b_fit.on() else None
            if pre is not None:                      # P5B: rejected after the plan, before terrain (not built)
                return dict(cls=cls, seed=seed, passed=False, fits=False, failed=[pre['reason']], reused=False,
                            seconds=round(time.time()-t0, 1), version=VERSION, p5b=pre)
            import p6_fast
            pre = p6_fast.read_marker(work_dir(cls, seed), t_child-1) if not p6_fast.off() else None
            if pre is not None:                      # P6: dropped after its terrain attempt budget (not built)
                return dict(cls=cls, seed=seed, passed=False, fits=False, failed=[pre['reason']], reused=False,
                            seconds=round(time.time()-t0, 1), version=VERSION,
                            p6=dict(cap=pre.get('cap'), attempts=len(pre.get('attempts') or []), version=pre.get('version'),
                                    **dict({'p7': pre['p7']} if pre.get('p7') else {},
                                           **({'p8': pre['p8']} if pre.get('p8') else {}))),
                            **p6_fast.error_fields(pre))     # hotfix 0.12.4 (#1): a crash is an error, not a reject
        if g is None:
            err = f'exit {code}, no gate result (log {log.relative_to(BASE)})'
            g = dict(passed=False, failed=[err])
            if code != 0:                            # hotfix 0.12.4 (#1, #3): the island process itself crashed
                return dict(cls=cls, seed=seed, passed=False, fits=False, failed=[err], reused=False,
                            seconds=round(time.time()-t0, 1), version=VERSION, **_child_error(log, code))
    row = dict(cls=cls, seed=seed, passed=bool(g.get('passed')), failed=g.get('failed'), reused=reused,
               seconds=round(time.time()-t0, 1), version=VERSION)
    if row['passed']:
        row['fit'] = land_fit(cls, seed)
        ov = row['fit'].get('overhang')
        row['fits'] = ov is not None and ov <= MAX_OVERHANG
        v = g.get('values', {})
        row['slots'] = dict(mine=v.get('og_mine_sites'), river=v.get('og_river_sites'),
                            mine_obj=(g.get('gates', {}).get('slot_objects_mine') or {}).get('value'),
                            river_obj=(g.get('gates', {}).get('slot_objects_river') or {}).get('value'))
        if cls == 'K':
            row['slots'] = dict(mine=(g.get('gates', {}).get('mine_slots_on_og_sites') or {}).get('value'),
                                river=(g.get('gates', {}).get('river_slots_on_og_sites') or {}).get('value'))
    else:
        row['fits'] = False
    return row


# ================================================================== seed -> candidates (deterministic)
def _h(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:8], 'big')


def candidates(kind, key, cls):
    lo, hi = K_RANGE if cls == 'K' else SEED_RANGE[kind]
    return sorted(range(lo, hi+1), key=lambda s: _h('r5', kind, key, cls, s))


class Ledger:
    """fsynced JSONL of island results (resumable; a row is reused only for the same class, seed and version)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        self.lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get('version') == VERSION:
                        self.rows[(r['cls'], r['seed'])] = r

    def add(self, row):
        with self.lock:
            self.rows[(row['cls'], row['seed'])] = row
            with open(self.path, 'a') as fh:
                fh.write(json.dumps(row, default=str)+'\n')
                fh.flush()
                os.fsync(fh.fileno())


def ledger_row(ledger, cls, seed):
    """N2: a ledger row only stands for the island when the current cache agrees (karte_r5.cached: same generator
    version and pipeline, same pass/fail) - rows of older generators (e.g. r3b XL/L before A1 -> F3) or of killed
    builds are rebuilt instead of being taken as a pass without a current build."""
    r = ledger.rows.get((cls, seed))
    if r is None:
        return None
    if r.get('p6') and (a1_class(cls) or P8.volcanic_map(cls)):   # P6: a budget-dropped candidate stays dropped
        import p6_fast                                              # for the same budget (P8: VS / VM as well)
        m = p6_fast.read_marker(work_dir(cls, seed))
        import p7_fast
        if a1_class(cls):
            import konstrukt_a1
            size = konstrukt_a1.r3_size(cls)
        else:
            size = cls
        ok = (m is not None and m.get('cap') == r['p6'].get('cap') == p6_fast.cap(size, True)
              and cached(cls, seed) is None and p7_fast.marker_ok(m)    # P7: a plan reject only for the same predictor
              and (not m.get('p8') or (P8.on() and m.get('p8') == P8.VERSION))   # P8: a P8 reject only for the same P8
              and (a1_class(cls) or bool(m.get('p8'))))                 # (VS / VM markers exist only with P8)
        return r if ok else None
    g = cached(cls, seed)
    if g is None or bool(g.get('passed')) != bool(r.get('passed')):
        return None
    return r


def select(needs, kind, key, jobs, ledger, log=print, skip=None, max_tries=None, stop=None, build=None):
    """needs = {cls: count}.  Builds candidates in order (parallel, --jobs at a time) until each class has `count`
    islands that pass the gate AND fit; the result = the first such candidates in candidate order (deterministic).
    P5C: skip = {cls: seeds} left out of the candidate order (islands a map already took from the stock); max_tries
    replaces MAX_TRIES; stop() -> True: no new build starts (running ones finish); build = build_island wrapper.
    Returns ({cls: [rows]}, {cls: missing}, timing)."""
    from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
    build = build or build_island
    tries = MAX_TRIES if max_tries is None else max_tries
    halt = stop or (lambda: False)
    mw = makro_workers_for(jobs)                 # P5D: p5d_par.workers_rule
    if not P5D.off():
        log(P5D.describe(dict(P5D.plan(jobs=jobs), workers=mw, procs=jobs*(mw or 1))))
    order = {c: [s for s in candidates(kind, key, c) if s not in (skip or {}).get(c, ())] for c in needs}
    limit = {c: n+tries*max(1, n) for c, n in needs.items()}
    nxt = {c: 0 for c in needs}
    known = {c: {} for c in needs}
    inflight = {c: set() for c in needs}
    t0 = time.time()

    def prefix_state(c):
        good, i = 0, 0
        while i < nxt[c] and order[c][i] in known[c]:
            if known[c][order[c][i]]['passed'] and known[c][order[c][i]]['fits']:
                good += 1
                if good == needs[c]:
                    return good, True, i+1
            i += 1
        return good, False, i

    def want_more(c):
        if prefix_state(c)[1] or nxt[c] >= min(limit[c], len(order[c])):
            return False
        good_known = sum(1 for s in order[c][:nxt[c]] if s in known[c] and known[c][s]['passed'] and known[c][s]['fits'])
        return good_known+len(inflight[c]) < needs[c]

    futs = {}
    with ThreadPoolExecutor(jobs) as ex:
        while True:
            # cached ledger rows first (no slot used)
            progressed = True
            while progressed:
                progressed = False
                for c in sorted(needs, key=ORDER.index):
                    while want_more(c):
                        s = order[c][nxt[c]]
                        nxt[c] += 1
                        r = ledger_row(ledger, c, s)
                        if r is not None:                  # ledger row = cached gate result (pass or fail)
                            known[c][s] = dict(r, reused=True)
                            progressed = True
                            continue
                        if CACHE_ONLY:                     # N2: map from the island cache only (no build)
                            known[c][s] = dict(cls=c, seed=s, passed=False, fits=False, reused=True, seconds=0,
                                               failed=['not built (KARTE_CACHE_ONLY=1)'], version=VERSION)
                            progressed = True
                            continue
                        if len(futs) >= jobs or halt():
                            nxt[c] -= 1
                            break
                        inflight[c].add(s)
                        futs[ex.submit(build, c, s, mw)] = (c, s)
                        progressed = True
            # free slots: build the next candidates of unfinished classes speculatively (the result stays the first
            # passing candidates in candidate order - an extra island only lands in the cache)
            while len(futs) < jobs and not halt():
                open_c = [c for c in sorted(needs, key=ORDER.index)
                          if not prefix_state(c)[1] and nxt[c] < min(limit[c], len(order[c]))]
                if not open_c:
                    break
                c = min(open_c, key=lambda k: len(inflight[k]))
                s = order[c][nxt[c]]
                nxt[c] += 1
                r = ledger_row(ledger, c, s)
                if r is not None:                  # ledger row = cached gate result (pass or fail)
                    known[c][s] = dict(r, reused=True)
                    continue
                if CACHE_ONLY:
                    known[c][s] = dict(cls=c, seed=s, passed=False, fits=False, reused=True, seconds=0,
                                       failed=['not built (KARTE_CACHE_ONLY=1)'], version=VERSION)
                    continue
                inflight[c].add(s)
                futs[ex.submit(build, c, s, mw)] = (c, s)
            if not futs:
                break
            done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for f in done:
                c, s = futs.pop(f)
                inflight[c].discard(s)
                try:
                    r = f.result()
                except Exception as e:                    # noqa: BLE001
                    r = dict(cls=c, seed=s, passed=False, fits=False, failed=[repr(e)], version=VERSION, seconds=None)
                known[c][s] = r
                ledger.add(r)
                log(f'  [{time.time()-t0:7.0f} s] {c}-{s:04d}: {"PASS" if r["passed"] else "FAIL"}'
                    f'{"" if r.get("fits", True) or not r["passed"] else " (passt nicht auf OG-Platz: %s)" % r.get("fit")}'
                    f' {"(Cache)" if r.get("reused") else ""} {r.get("seconds")} s {"" if r["passed"] else r.get("failed")}')
    chosen, missing = {}, {}
    for c in needs:
        good, ok, end = prefix_state(c)
        rows = [known[c][s] for s in order[c][:end] if s in known[c] and known[c][s]['passed'] and known[c][s]['fits']]
        chosen[c] = rows[:needs[c]]
        if len(chosen[c]) < needs[c]:
            missing[c] = needs[c]-len(chosen[c])
    tried = {c: [dict(seed=s, passed=known[c][s]['passed'], fits=known[c][s].get('fits'), reused=known[c][s].get('reused'),
                      seconds=known[c][s].get('seconds')) for s in order[c][:nxt[c]] if s in known[c]] for c in needs}
    return chosen, missing, dict(wall_s=round(time.time()-t0, 1), tried=tried)


# ================================================================== island mods (own asset + GUID per class+seed)
def island_def(cls, seed):
    import groessen_r3 as r3
    if cls == 'XL':
        p = dict(type='Normal;Starter', placeholder='XL', anchor=108749, anchor_name='roman_extralarge04')
    elif cls in ('VM', 'VS'):
        import vulkan_r4 as V
        p = V.VSIZES[cls]
    elif cls == 'S':
        p = SF
    else:
        p = r3.SIZES[cls]
    stem = f"roman_island_{WORD[cls]}_r5{cls.lower()}{seed:04d}"        # TAMPER derives the size from the stem word
    isl = {'guid': GUID_ISLAND0+2000*CLS_IDX[cls]+seed, 'name': f"inselgenerator_{cls.lower()}_{seed:04d}", 'stem': stem,
           'dir': f'data/inselgenerator/{stem}', 'region': 'Roman', 'difficulty': 'Normal;Hard',
           'type': p['type'], 'placeholder': p['placeholder'], 'anchor_guid': p['anchor'],
           'anchor_name': p.get('anchor_name', ''), 'mod_id': f'inselgenerator-{cls.lower()}-{seed:04d}',
           'mod_folder': f'[Island] Inselgenerator {cls}-{seed:04d}', 'version': VERSION, 'size': cls, 'seed': seed}
    isl['path'] = isl['dir']+'/'+isl['stem']+'.a7m'
    return isl


def assets_xml(isls):
    import groessen_r3 as r3
    ops = []
    for isl in isls:
        ops.append(f"""  <!-- {isl['size']} island seed {isl['seed']} (Inselgenerator {VERSION}): additional pool island, replaces no original.
       Inserted after the OG RandomIsland asset {isl['anchor_guid']} ({isl['anchor_name']}), which stays unchanged. -->
  <ModOp Type="addNextSibling" GUID="{isl['anchor_guid']}">
    {r3.random_island_asset(isl)}
  </ModOp>""")
    return '<ModOps>\n'+'\n'.join(ops)+'\n</ModOps>\n'


CLS_TEXT = {'XL': ('sehr grosse (XL)', 'extra large (XL)'), 'L': ('grosse (L)', 'large (L)'), 'M': ('mittlere (M)', 'medium (M)'),
            'S': ('kleine (S)', 'small (S)'), 'VM': ('mittlere Vulkan- (M)', 'medium volcanic (M)'),
            'VS': ('kleine Vulkan- (S)', 'small volcanic (S)')}


def _modinfo(mod_id, name, de, en, require=()):
    import zusatzinsel as Z
    info = json.loads(Z.island_modinfo(dict(mod_id=mod_id, version=VERSION.lstrip('r')+'.0', mod_folder=name), de, en))
    info['ModID'] = mod_id
    info['ModName'] = Z._languages(name)
    info['Version'] = '5.1.0'
    if require:
        info.setdefault('Dependencies', {})['Require'] = list(require)
        info['Dependencies']['LoadAfter'] = list(require)
    return info


def write_island_files(mod, isl):
    import zusatzinsel as Z
    Z.export_island(build_src(isl['size'], isl['seed']), XL_STEM, mod, isl)
    import startcoast                  # SC: cached builds without Coastline_StartCoast get it in the exported mod
    a7m = Path(mod)/isl['dir']/(isl['stem']+'.a7m')
    if a7m.is_file():
        sc = startcoast.retrofit_in_place(a7m, a7m.with_suffix('.a7minfo'), isl['size'])
        if sc.get('sc_action') not in ('keep', 'class skipped', 'off'):
            print(f"sc start coast {isl['mod_folder']}: {sc}", flush=True)
        import kontor_v19              # V19: StartCoastDirection inside the Kontor window (after the retrofit)
        if isl['size'] in kontor_v19.SIDE_OF_CLASS:
            v19 = kontor_v19.fix_file(a7m.with_suffix('.a7minfo'), kontor_v19.SIDE_OF_CLASS[isl['size']])
            if v19['changed']:
                print(f"v19 start coast direction {isl['mod_folder']}: {v19}", flush=True)


def finish_island_export(mod, isl):
    # Use the final packed heightfield, including for previously gated builds.
    from island_terrain import patch_island

    path = mod/isl['path']
    binary, _ = patch_island(path, verify_terrain=True)
    if binary is not None:
        draft = path.with_suffix('.a7m.tmp')
        draft.write_bytes(binary)
        os.replace(draft, path)


def export_island_mod(dest, isl):
    mod = Path(dest)/isl['mod_folder']
    mod.mkdir(parents=True)
    write_island_files(mod, isl)
    finish_island_export(mod, isl)
    ax = mod/'data/base/config/export/assets.xml'
    ax.parent.mkdir(parents=True)
    ax.write_text(assets_xml([isl]), encoding='utf-8')
    de_w, en_w = CLS_TEXT[isl['size']]
    vul = isl['size'] in ('VM', 'VS')
    de = (f'Inselgenerator {VERSION}: eigenstaendige ZUSAETZLICHE {de_w}Insel, Seed {isl["seed"]} (GUID {isl["guid"]}, '
          f'Pfad {isl["dir"]}). Komplett aus dem Seed erzeugt (Makroplan + OG-Ausschnitte, Berg- und Flussplaetze als '
          'komplette OG-Standorte). Ersetzt keine Originalinsel.' + (' Vulkan-Pool (Prophecies of Ash): nur auf Vulkan-Plaetzen '
                                                                     'der DLC-Karten.' if vul else ''))
    en = (f'Island generator {VERSION}: additional {en_w} island, seed {isl["seed"]} (own GUID {isl["guid"]}, own path), '
          'generated from the seed alone. Replaces no original island.' + (' Volcanic pool (Prophecies of Ash).' if vul else ''))
    info = _modinfo(isl['mod_id'], f'Inselgenerator {isl["size"]}-{isl["seed"]:04d} (Zusatzinsel)', de, en)
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return mod


def export_continent_mod(dest, kseed):
    """Generated continent (R4) under its own path, no asset (the continent is never a pool island)."""
    import kontinent_r4 as KR
    mod = Path(dest)/f'[Island] Inselgenerator K-{kseed:04d}'
    shutil.copytree(work_dir('K', kseed)/'k768', mod)
    de = (f'Inselgenerator {VERSION}: Kontinentalinsel des Vulkan-DLC, Seed {kseed}, mit NEU erzeugtem Baubereich (R4: '
          '31 Berg- / 34 Flussplaetze als komplette OG-Standorte); Vulkanbereich, Caecilia, Quests und Labels original. '
          f'Eigener Pfad {KR.path_of(kseed)}, ersetzt keine Originaldatei. Wird nur von Karten mit Vulkan-DLC geladen.')
    en = (f'Island generator {VERSION}: DLC continent, seed {kseed}, with a NEW building area generated from the seed; '
          'volcano area, Caecilia, quests and labels original. Own path, replaces no original file. Only loaded by DLC maps.')
    info = _modinfo(f'inselgenerator-k-{kseed:04d}', f'Inselgenerator K-{kseed:04d} (Kontinent)', de, en)
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return mod, dict(path=KR.path_of(kseed), mod_id=info['ModID'], mod_folder=mod.name, size='K', seed=kseed,
                     stem=KR.stem_of(kseed))


# ================================================================== templates (layout + places from the seed)
def _stamp():
    return time.strftime('%Y%m%d-%H%M%S')


def move_aside(path):
    """Rule 6: never delete - an existing output folder is moved to work/r5/old/."""
    path = Path(path)
    if path.exists():
        old = WORK/'old'
        old.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(old/f'{path.name} {_stamp()}'))


def layout_of(seed):
    return LAYOUTS[_h('r5', 'layout', seed) % len(LAYOUTS)]


def enlarged_xml(T, base):
    """Decoded DLC01 enlarged template (read-only from TAMPER's extraction of the local installation)."""
    import tamper_bridge as TB
    names = [f'roman_province_{base}_medium_dlc01expanded', f'roman_province_{base}_medium_dlc01_expanded']
    for n in names:
        x = BASE/'work/r4a/tplxml'/(n+'.xml')
        if x.is_file():
            return x, n
        src = TB.EXTRACTED/'data/dlc01/provinces/roman/templates/pool'/n/(n+'.a7tinfo')
        if src.is_file():
            x = WORK/'tplxml'/(n+'.xml')
            x.parent.mkdir(parents=True, exist_ok=True)
            T.fdb.decompress(str(src), output_path=str(x))
            return x, n
    raise AssertionError(f'enlarged template for {base} missing (TAMPER: File -> Import from Game)')


def load_templates(T, seed, dlc):
    import tamper_bridge as TB
    base = layout_of(seed)
    lat, lat_src = TB.load_vanilla(T, 'Latium', base)
    alb, alb_src = TB.load_vanilla(T, 'Albion', base)
    enl = enl_src = None
    if dlc:
        x, enl_src = enlarged_xml(T, base)
        enl = T.xml_io.load_xml(str(x), region='Latium')
        enl.difficulty, enl.difficulty_asked = 'medium', True
        assert enl.is_enlarged, enl_src
    return dict(base=base, lat=lat, lat_src=lat_src, alb=alb, alb_src=alb_src, enl=enl, enl_src=enl_src)


def _pos(e):
    return (e.position[1], e.position[0])


def places(tpls):
    """Fillable places in a fixed order.  Base places = random Starter/Normal XL/L/M/S of the base template (sorted by
    position); with the DLC template the same base places are its Locked elements at identical positions (checked),
    plus its unlocked extras: Normal M/S, Vulcan M/S and the fixed continent."""
    lat, enl = tpls['lat'], tpls['enl']
    base = sorted([e for e in lat.islands if not e.is_fixed and e.island_type in ('Starter', 'Normal')
                   and e.size in PLACE_CLASS], key=_pos)
    out = [dict(cls=PLACE_CLASS[e.size], pos=tuple(e.position), type=e.island_type, size=e.size, dlc=False) for e in base]
    if enl is None:
        return out
    locked = sorted([e for e in enl.islands if e.locked and not e.is_fixed and e.island_type in ('Starter', 'Normal')
                     and e.size in PLACE_CLASS], key=_pos)
    assert [(p['size'], p['pos'], p['type']) for p in out] == [(e.size, tuple(e.position), e.island_type) for e in locked], \
        'Locked base places of the enlarged template differ from the base template'
    extra = sorted([e for e in enl.islands if not e.locked], key=_pos)
    for e in extra:
        if e.is_fixed and e.size == 'Continental':
            if K_OG:      # the tester 28.11.: continent stays the OG fixed element, everything else generated
                continue
            out.append(dict(cls='K', pos=tuple(e.position), type=e.island_type, size=e.size, dlc=True,
                            label=e.island_label))
        elif not e.is_fixed and e.island_type == 'Vulcan' and e.size in VULCAN_CLASS:
            out.append(dict(cls=VULCAN_CLASS[e.size], pos=tuple(e.position), type=e.island_type, size=e.size, dlc=True))
        elif not e.is_fixed and e.island_type in ('Starter', 'Normal') and e.size in PLACE_CLASS:
            out.append(dict(cls=PLACE_CLASS[e.size], pos=tuple(e.position), type=e.island_type, size=e.size, dlc=True))
    return out


def needs_of(pl):
    n = {}
    for p in pl:
        n[p['cls']] = n.get(p['cls'], 0)+1
    return n


def assign(pl, chosen):
    """Islands to places: per class in candidate order onto the places in place order (base places first)."""
    it = {c: iter(rows) for c, rows in chosen.items()}
    out = []
    for p in pl:
        r = next(it[p['cls']], None)
        out.append(dict(p, seed=None if r is None else r['seed']))
    return out


def fix_places(tmpl, assigned, paths):
    """Set the chosen islands FIXED (MapFilePath) on their places of one template; elements matched by position."""
    by_pos = {}
    for e in tmpl.islands:
        by_pos.setdefault(tuple(e.position), []).append(e)
    n = 0
    for a in assigned:
        if a['seed'] is None:
            continue
        cand = [e for e in by_pos.get(a['pos'], []) if e.size == a['size']]
        if not cand:
            continue                           # DLC place, not in the base template
        assert len(cand) == 1, (a, len(cand))
        e = cand[0]
        e.map_file_path = paths[(a['cls'], a['seed'])]
        if a['cls'] == 'K':
            assert e.is_fixed and e.island_label, 'continent element must stay fixed with its OG IslandLabel'
        else:
            e.element_type = 0                 # fixed island (TAMPER: is_fixed)
            e.rotation90 = 0
            e.randomize_fertilities = True     # the game draws the fertilities (as in the Sinus Viridis worlds)
            e.fertility_guids = []
            e.island_label = None
        n += 1
    tmpl.modified = True
    return n


def drop_places(tmpl, assigned):
    """KARTE_DROP_UNFILLED=1 (tester 28.11.): player places without a generated island are removed from the template
    (no OG random island as a stand-in).  Elements matched by position and size like fix_places; only random
    (not fixed) Starter/Normal/Vulcan elements, so the OG continent and the pirate / trader (NPC) places stay."""
    by_pos = {}
    for e in tmpl.islands:
        by_pos.setdefault(tuple(e.position), []).append(e)
    n = 0
    for a in assigned:
        if a['seed'] is not None or a['cls'] == 'K':
            continue
        cand = [e for e in by_pos.get(tuple(a['pos']), []) if e.size == a['size'] and not e.is_fixed]
        if not cand:
            continue                           # DLC place, not in the base template
        assert len(cand) == 1, (a, len(cand))
        tmpl.elements.remove(cand[0])
        n += 1
    tmpl.modified = True
    return n


# ================================================================== package: map (R5)
def _code(seed, dlc):
    return f'{seed:03d}' + ('-DLC' if dlc else '')


def _log_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, 'a', encoding='utf-8')

    def log(*a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        fh.write(line+'\n')
        fh.flush()
    return log


def plan_map(seed, dlc, T=None):
    import tamper_bridge as TB
    own = T is None
    if own:
        T = TB._Tamper().__enter__()
    try:
        tpls = load_templates(T, seed, dlc)
        pl = places(tpls)
    finally:
        if own:
            T.__exit__(None, None, None)
    return tpls, pl


ZUORDNUNG = 'Inselgenerator-Zuordnung.json'      # P5C: island per place, inside the map mod (= inside the zip)


def replay_zuordnung(path, pl, seed, dlc, jobs, ledger, log=print):
    """P5C: islands exactly as stored in a package (Inselgenerator-Zuordnung.json or karte-r5.json): same island per
    place.  Islands missing from the cache are rebuilt (the build is deterministic from class + seed).
    Returns (assigned, chosen, missing, timing)."""
    from concurrent.futures import ThreadPoolExecutor
    z = json.loads(Path(path).read_text(encoding='utf-8'))
    zp = z['places']
    if int(z['seed']) != int(seed) or bool(z['dlc']) != bool(dlc):
        raise SystemExit(f'--zuordnung {path}: map {z["seed"]} dlc={z["dlc"]}, asked {seed} dlc={dlc}')
    if [(p['cls'], tuple(p['pos'])) for p in zp] != [(p['cls'], tuple(p['pos'])) for p in pl]:
        raise SystemExit(f'--zuordnung {path}: places differ from map {seed} (other KARTE_K_OG / template?)')
    want = sorted({(p['cls'], int(p['seed'])) for p in zp if p.get('seed') is not None},
                  key=lambda k: (ORDER.index(k[0]), k[1]))
    t0 = time.time()
    mw = makro_workers_for(jobs)
    with ThreadPoolExecutor(jobs) as ex:
        rows = dict(zip(want, ex.map(lambda k: build_island(k[0], k[1], mw), want)))
    for k, r in rows.items():
        if not r.get('reused'):
            ledger.add(r)
        log(f'  Zuordnung {k[0]}-{k[1]:04d}: {"PASS" if r["passed"] else "FAIL"} {"(Cache)" if r.get("reused") else ""}'
            f' {r.get("seconds")} s')
    assigned, chosen, missing = [], {}, {}
    for p, q in zip(pl, zp):
        r = rows.get((p['cls'], int(q['seed']))) if q.get('seed') is not None else None
        ok = r is not None and r['passed'] and r.get('fits')
        assigned.append(dict(p, seed=r['seed'] if ok else None))
        if ok and r not in chosen.setdefault(p['cls'], []):
            chosen[p['cls']].append(r)
        elif not ok:
            missing[p['cls']] = missing.get(p['cls'], 0)+1
    tried = {}
    for (c, s_), r in rows.items():
        tried.setdefault(c, []).append(dict(seed=s_, passed=r['passed'], fits=r.get('fits'), reused=r.get('reused'),
                                            seconds=r.get('seconds')))
    return assigned, chosen, missing, dict(wall_s=round(time.time()-t0, 1), tried=tried, source=str(path))


def select_with_stock(needs, seed, jobs, ledger, log=print):
    """P5C: free stock islands first (class + OG-place fit, vorrat_p5c.take in the map's candidate order), then
    select() builds only the rest, without the taken seeds.  Empty stock = exactly select(needs, 'karte', seed).
    Returns (chosen, missing, timing, source)."""
    import vorrat_p5c as VR
    taken = VR.take(needs, seed, log)
    stock = {c: [r for r in (build_island(c, s_) for s_ in seeds) if r['passed'] and r.get('fits')]
             for c, seeds in taken.items()}
    rest = {c: n-len(stock.get(c, [])) for c, n in needs.items() if n-len(stock.get(c, [])) > 0}
    busy = VR.busy_now()
    skip = {c: {r['seed'] for r in stock.get(c, [])} | {s_ for c2, s_ in busy if c2 == c} for c in rest}
    if rest:
        chosen, missing, timing = select(rest, 'karte', seed, jobs, ledger, log, skip=skip)
    else:
        chosen, missing, timing = {}, {}, dict(wall_s=0.0, tried={})
    for c in needs:
        chosen[c] = stock.get(c, [])+chosen.get(c, [])
    timing['stock'] = {c: [r['seed'] for r in rows] for c, rows in stock.items()}
    timing['rest'] = rest
    return chosen, missing, timing, ('vorrat' if any(stock.values()) else 'seed')


def karte(seed, dlc=False, jobs=None, zuordnung=None, vorrat=None):
    """P5C: vorrat None = on unless P5C_OFF=1 - free stock islands first (vorrat_p5c.take), select builds the rest;
    zuordnung = path of a stored assignment (replay, no selection).  The map run holds the stock map lock."""
    import vorrat_p5c as VR
    use = (not VR.off() if vorrat is None else vorrat) and zuordnung is None
    if not use:
        return _karte(seed, dlc, jobs, zuordnung, False)
    with VR.MapLock():
        return _karte(seed, dlc, jobs, None, True)


def _karte(seed, dlc, jobs, zuordnung, use_stock):
    import vorrat_p5c as VR
    jobs = plan_jobs(jobs)                       # P5D: auto / explicit, gaming mode 1
    import tamper_bridge as TB
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile, ZIP_DEFLATED
    t_all = time.time()
    code = _code(seed, dlc)
    log = _log_to(WORK/'logs'/f'karte-{code}.log')
    ledger = Ledger(WORK/'inseln.jsonl')
    with TB._Tamper() as T:
        tpls, pl = plan_map(seed, dlc, T)
        TB.require_template_codec(T, tpls['lat_src'])
    needs = needs_of(pl)
    log(f'Karte {code}: Layout {tpls["base"]} ({tpls["lat_src"]}{", " + tpls["enl_src"] if dlc else ""}), '
        f'{len(pl)} Plaetze {needs}')
    t_sel = time.time()
    if zuordnung is not None:                    # P5C: replay of a stored assignment
        assigned, chosen, missing, timing = replay_zuordnung(zuordnung, pl, seed, dlc, jobs, ledger, log)
        source = 'zuordnung'
    elif use_stock:                              # P5C: stock islands first, select builds only the rest
        chosen, missing, timing, source = select_with_stock(needs, seed, jobs, ledger, log)
        assigned = assign(pl, chosen)
    else:
        chosen, missing, timing = select(needs, 'karte', seed, jobs, ledger, log)
        source = 'seed'
        assigned = assign(pl, chosen)
    t_sel = time.time()-t_sel
    log(f'Inseln gewaehlt in {t_sel:.0f} s ({source}), fehlend {missing}')
    # short slug: TAMPER names the template files <slug>_latium_<difficulty>[_enlarged] (twice per path) - with the
    # long form the enlarged files reached 269 characters in 'Generator Karten' and ~260 in the game's mods folder
    slug = f'igkarte-{seed:03d}' + ('-dlc' if dlc else '')
    display = f'Inselgenerator Latium {code}'
    guid = GUID_MAP0 + 10*(zlib.crc32(slug.encode()) % 2000)
    dest = OUT/f'Karte-{code}'
    move_aside(dest)
    dest.mkdir(parents=True)
    t_pkg = time.time()
    isl_defs, paths, mods = {}, {}, []
    import p6_fast
    keys = list(dict.fromkeys((a['cls'], a['seed']) for a in assigned if a['seed'] is not None))
    done = {}
    if not p6_fast.off():                        # P6: island mods copied in threads (~3,100 small files each, the
        from concurrent.futures import ThreadPoolExecutor      # per-file open dominates); same files, same order below
        import zusatzinsel                       # noqa: F401  imported once here, not inside the threads
        infos = {k: island_def(k[0], k[1]) for k in keys if k[0] != 'K'}
        with ThreadPoolExecutor(max(1, min(8, len(infos)))) as ex:
            mods_t = list(ex.map(lambda k: export_island_mod(dest, infos[k]), list(infos)))
        done = {k: (m, infos[k]) for k, m in zip(infos, mods_t)}
    for key in keys:
        if key in done:
            mod, info = done[key]
        elif key[0] == 'K':
            mod, info = export_continent_mod(dest, key[1])
        else:
            info = island_def(key[0], key[1])
            mod = export_island_mod(dest, info)
        isl_defs[key], paths[key] = info, info['path']
        mods.append(mod.name)
    filled = sum(a['seed'] is not None for a in assigned)
    de_layout = f'Layout {tpls["base"]}'
    desc_en = (f'Completely new Latium map from seed {seed} ({de_layout}): {filled} of {len(assigned)} island places hold '
               'generated islands (pirate / trader places stay as in the game)' +
               ('; unfilled player places are removed' if DROP_UNFILLED else '') +
               ('; with the volcano DLC (Prophecies of Ash) the enlarged map adds the generated continent and volcanic '
                'islands, without the DLC the same map loads its base part.' if dlc else '.') +
               ' Needs the bundled island mods. ' + TB.ATTRIBUTION)
    desc_de = (f'Komplett neue Latium-Karte aus Seed {seed} ({de_layout}): {filled} von {len(assigned)} Inselplaetzen mit '
               'generierten Inseln (Piraten-/Haendlerplaetze wie im Spiel)' +
               ('; nicht gefuellte Spielerplaetze entfernt' if DROP_UNFILLED else '') +
               ('; mit Vulkan-DLC (Prophecies of Ash) zusaetzlich generierter Kontinent und Vulkaninseln auf der grossen '
                'Karte, ohne DLC laedt dieselbe Karte ihren Grundteil.' if dlc else '.') +
               ' Braucht die mitgelieferten Insel-Mods. Karte mit TAMPER von Taludas erstellt (MIT-Lizenz).')
    with TB._Tamper() as T:
        tpls = load_templates(T, seed, dlc)                  # fresh objects (plan_map's were only read)
        n_base = fix_places(tpls['lat'], assigned, paths)
        n_enl = fix_places(tpls['enl'], assigned, paths) if dlc else None
        if DROP_UNFILLED:
            assigned = [dict(a, dropped=True) if a['seed'] is None and a['cls'] != 'K' else a for a in assigned]
            n_drop_base = drop_places(tpls['lat'], assigned)
            n_drop_enl = drop_places(tpls['enl'], assigned) if dlc else None
            log(f'KARTE_DROP_UNFILLED: {sum(1 for a in assigned if a.get("dropped"))} unfilled player places removed '
                f'(base {n_drop_base}, enlarged {n_drop_enl})')
        # V8 (tester 04.12.: no Kontor on VS-0001 / VS-0427, L-0996's 512 grid covered their west beach): no island
        # grid / ActiveMapRect may reach into a neighbour - one island moves to the nearest free 8-grid spot in every
        # template (base + enlarged), `assigned` follows (meta, B2, SK); SLOTFREE_OFF=1 = old positions
        import slotfree
        sf_rep = slotfree.apply([tpls['lat']] + ([tpls['enl']] if dlc else []), assigned,
                                lambda a: next((dest/m/paths[(a['cls'], a['seed'])] for m in mods
                                                if (dest/m/paths[(a['cls'], a['seed'])]).is_file()), None), log=log)
        log(f'slotfree moves {sf_rep.get("moves")} unresolved {sf_rep.get("unresolved")}')
        # SK (tester 02.12.): the game spawns the start Kontor at the start island's Coastline_StartCoast; generated XLs
        # have none, so the Starter role goes to the fixed L/XL islands that have one (startkontor.py, SK_OFF=1 = off)
        import startkontor as SK
        sk_rep = SK.fix_templates([tpls['lat']] + ([tpls['enl']] if dlc else []),
                                  lambda p: next((dest/m/p for m in mods if (dest/m/p).is_file()), None), log=log)
        lat = tpls['enl'] if dlc else tpls['lat']
        used = TB._game_guids() | {i['guid'] for i in isl_defs.values() if 'guid' in i}
        clash = [g for g in range(guid, guid+7) if g in used]
        assert not clash, f'template GUIDs {clash} already used'
        with TemporaryDirectory(prefix='karte-r5-') as tmp:
            zpath = Path(tmp)/'map.zip'
            T.mod_exporter.build_mod_zip([lat, tpls['alb']], slug, display, desc_en, guid, str(zpath), T.app,
                                         debug_xml=True, progress=lambda v: None)
            with ZipFile(zpath) as archive:
                archive.extractall(Path(tmp)/'map')
            map_src = next((Path(tmp)/'map').iterdir())
            shutil.copytree(map_src, dest/map_src.name)
            shutil.copytree(Path(tmp)/'map_debug_xml', dest/'TAMPER-Projekt')
        map_mod = dest/map_src.name
        import zusatzinsel as Z
        shutil.copy2(Z.EDITOR/'LICENSE', map_mod/'LICENSE-TAMPER.txt')
    info = json.loads((map_mod/'modinfo.json').read_text(encoding='utf-8'))
    req = [i['mod_id'] for i in isl_defs.values()]
    info['Version'] = '5.1.0'
    info.setdefault('Dependencies', {})['Require'] = req
    info['Dependencies']['LoadAfter'] = req
    info['Description']['English'] = desc_en
    info['Description']['German'] = desc_de
    info['CreatorName'] = 'Anno 117 Inselgenerator (built with TAMPER by Taludas)'
    (map_mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    zu = dict(kind='zuordnung', p5c=VR.VERSION, generator=VERSION, seed=seed, dlc=dlc, k_og=K_OG,
              drop_unfilled=DROP_UNFILLED, layout=tpls['base'], source=source,
              places=[dict(i=i, cls=a['cls'], pos=list(a['pos']), seed=a['seed']) for i, a in enumerate(assigned)],
              islands={f'{c}-{r["seed"]}': dict(guid=isl_defs[(c, r['seed'])].get('guid'),
                                                mod_id=isl_defs[(c, r['seed'])].get('mod_id'))
                       for c, rows in chosen.items() for r in rows if (c, r['seed']) in isl_defs},
              replay=f'python karte_r5.py karte {seed}{" --dlc" if dlc else ""} --zuordnung <this file>'
                     + (' (env KARTE_K_OG=1)' if K_OG else '') + (' (env KARTE_DROP_UNFILLED=1)' if DROP_UNFILLED else ''))
    (map_mod/ZUORDNUNG).write_text(json.dumps(zu, indent=1, default=str)+'\n', encoding='utf-8')
    meta = dict(kind='karte', version=VERSION, seed=seed, dlc=dlc, code=code, slug=slug, display=display, guid=guid,
                guids=list(range(guid, guid+7)), layout=tpls['base'], base={'Latium': tpls['lat_src'], 'Albion': tpls['alb_src']},
                enlarged=tpls['enl_src'], places=[dict(a, pos=list(a['pos'])) for a in assigned], needs=needs, missing=missing,
                fixed_base=n_base, fixed_enlarged=n_enl, map_mod=map_mod.name, island_mods=mods,
                islands={f'{c}-{s}': v for (c, s), v in isl_defs.items()},
                rows={f'{c}-{r["seed"]}': r for c, rows in chosen.items() for r in rows}, selection=timing,
                drop_unfilled=DROP_UNFILLED, k_og=K_OG, source=source, zuordnung=f'{map_mod.name}/{ZUORDNUNG}',
                startkontor=sk_rep)
    (dest/'karte-r5.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    rep = check_map(dest)
    zname = f'Inselgenerator-Karte-{code}-Modpaket.zip'
    t_zip = time.time()
    import p6_fast
    if p6_fast.off():
        with ZipFile(dest/(zname+'.building'), 'w', ZIP_DEFLATED, compresslevel=3) as archive:
            for folder in [map_mod]+[dest/m for m in mods]:
                for path in sorted(folder.rglob('*')):
                    if path.is_file():
                        archive.write(path, path.relative_to(dest))
    else:                                        # P6: same archive bytes, members deflated in a thread pool
        p6_fast.zip_folders(dest/(zname+'.building'), dest, [map_mod]+[dest/m for m in mods], level=3)
    with ZipFile(dest/(zname+'.building')) as archive:
        assert archive.testzip() is None
    os.replace(dest/(zname+'.building'), dest/zname)
    rep['zip'] = zname
    rep['zip_bytes'] = (dest/zname).stat().st_size
    rep['timing_s'] = dict(total=round(time.time()-t_all, 1), islands=round(t_sel, 1),
                           package=round(t_zip-t_pkg, 1), zip=round(time.time()-t_zip, 1), jobs=jobs,
                           built=sum(1 for c in timing['tried'].values() for r in c if not r['reused']),
                           reused=sum(1 for c in timing['tried'].values() for r in c if r['reused']),
                           island_seconds_sum=round(sum((r['seconds'] or 0) for c in timing['tried'].values() for r in c
                                                              if not r['reused']), 1))
    (dest/'Pruefbericht.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    (dest/'LIESMICH.md').write_text(liesmich_map(meta, rep, zname), encoding='utf-8')
    overview(dest, meta)
    if not VR.off():                             # P5C: shipped islands no longer count as free stock
        try:
            VR.mark_used([(a['cls'], a['seed']) for a in assigned if a['seed'] is not None], code)
        except Exception as e:                   # noqa: BLE001  bookkeeping must never fail a map
            log(f'P5C: stock bookkeeping skipped: {e!r}')
    log(json.dumps(dict(all_checks_passed=rep['all_checks_passed'], timing=rep['timing_s'], missing=missing,
                        source=source)))
    cleanup(f'karte_r5 karte {code}', timing, log)
    return dest, rep


def _decode_all(T, map_mod, tmp):
    out = {}
    for binary in sorted(Path(map_mod).rglob('*.a7tinfo')):
        xml = Path(tmp)/(binary.stem+'.xml')
        T.fdb.decompress(str(binary), output_path=str(xml))
        region = 'Latium' if '_latium_' in binary.stem else 'Albion'
        out[binary.stem] = (T.xml_io.load_xml(str(xml), region=region), xml.read_text(encoding='utf-8'), binary)
    return out


def _vulcan(e):
    """TAMPER writes fixed Vulcan islands with an empty <Type/> (xml_io._FIXED_TYPE_XML: 'the game identifies them by
    file path') and reads them back as Vulcan only for dlc01 paths; a generated VM/VS island on its place counts too."""
    return e.island_type == 'Vulcan' or (e.is_fixed and bool(re.search(r'_r5v[ms]\d{4}', e.map_file_path or '')))


def _geometry(tmpl, dropped=()):
    """dropped = places removed by KARTE_DROP_UNFILLED (size, pos): left out of the reference geometry."""
    drop = {(a['size'], tuple(a['pos'])) for a in dropped}
    return sorted((e.size, tuple(e.position), 'Vulcan' if _vulcan(e) else '-') for e in tmpl.islands
                  if not (drop and not e.is_fixed and (e.size, tuple(e.position)) in drop))


def tamper_base_size(enl):
    """Size TAMPER gives the base (non-enlarged) file of an enlarged template (mod_exporter: far edge of the initial
    playable area + near border, rounded up to 8): 2040 for the Latium DLC templates, the game's base file has 2048
    with the same playable area 20-2020."""
    ipa = enl.computed_initial_pa
    raw = max(ipa[2], ipa[3])+max(ipa[0], ipa[1])
    return raw if raw % 8 == 0 else (raw//8+1)*8


def check_map(dest):
    """Offline proof of a map package: decode every .a7tinfo (FileDBReader) and load it with TAMPER's xml_io; fixed
    islands = assignment, geometry = game template, base files without any DLC path, every MapFilePath inside a bundled
    island mod, island mods = Require, GUIDs free / unique, hard slot rule values of every island."""
    import tamper_bridge as TB
    from tempfile import TemporaryDirectory
    dest = Path(dest).resolve()
    meta = json.loads((dest/'karte-r5.json').read_text(encoding='utf-8'))
    map_mod = dest/meta['map_mod']
    assigned = [a for a in meta['places'] if a['seed'] is not None]
    isl = meta['islands']
    path_of = lambda a: isl[f'{a["cls"]}-{a["seed"]}']['path']
    want_base = sorted(path_of(a) for a in assigned if not a['dlc'])
    want_enl = sorted(path_of(a) for a in assigned)
    dropped = [a for a in meta['places'] if a.get('dropped')]
    rep = dict(a7tinfo={}, dropped_places=len(dropped))
    import raster8                              # Ship G2: hard gate on the packed files (also after native rewrites)
    rep['raster8'] = raster8.require_folder(map_mod, f'map {dest.name}')
    with TB._Tamper() as T, TemporaryDirectory(prefix='karte-r5-check-') as tmp:
        dec = _decode_all(T, map_mod, tmp)
        ref = load_templates(T, meta['seed'], meta['dlc'])
        for stem, (tm, txt, binary) in dec.items():
            r = dict(elements=len(tm.elements), size=list(tm.size), playable_area=list(tm.playable_area),
                     ship_spawns=len(tm.ship_spawns), a7t=binary.with_suffix('.a7t').is_file(),
                     a7te=binary.with_suffix('.a7te').is_file())
            fixed = sorted(e.map_file_path for e in tm.islands if e.is_fixed)
            if '_latium_' not in stem:
                r['fixed'] = fixed
                r['ok'] = not fixed and r['a7t'] and r['a7te']
            elif stem.endswith('_enlarged'):
                gen = sorted(p for p in fixed if '/inselgenerator/' in p or '_continental_g' in p)
                r['generated_fixed'] = len(gen)
                r['geometry_equals_game_template'] = _geometry(tm) == _geometry(ref['enl'], dropped)
                r['continent_label_kept'] = any(e.island_label == 'roman_dlc01_island_continental_01' and e.is_fixed
                                                and '_continental_g' in (e.map_file_path or '') for e in tm.islands)
                r['ok'] = (gen == want_enl and r['geometry_equals_game_template'] and r['a7t'] and r['a7te']
                           and tuple(tm.size) == tuple(ref['enl'].size) and (r['continent_label_kept'] or not any(
                               a['cls'] == 'K' for a in assigned)))
            else:
                gen = sorted(p for p in fixed if '/inselgenerator/' in p)
                r['generated_fixed'] = len(gen)
                r['dlc_paths'] = len(re.findall(r'data/dlc01|_continental_|r5vm|r5vs', txt))
                r['geometry_equals_base_template'] = _geometry(tm) == _geometry(ref['lat'], dropped)
                r['playable_area_equals_base_template'] = tuple(tm.playable_area) == tuple(ref['lat'].playable_area)
                r['size_rule'] = ('game base template' if tuple(tm.size) == tuple(ref['lat'].size) else
                                  'TAMPER base of the enlarged template' if meta['dlc'] and
                                  tuple(tm.size) == (tamper_base_size(ref['enl']),)*2 else 'WRONG')
                r['ok'] = (gen == want_base and r['dlc_paths'] == 0 and r['geometry_equals_base_template']
                           and r['playable_area_equals_base_template'] and r['size_rule'] != 'WRONG'
                           and r['a7t'] and r['a7te'])
            rep['a7tinfo'][stem] = r
    rep['latium_files'] = sum('_latium_' in k for k in rep['a7tinfo'])
    rep['albion_files'] = len(rep['a7tinfo'])-rep['latium_files']
    rep['expected_latium_files'] = 6 if meta['dlc'] else 3
    rep['paths_in_island_mods'] = all(any((dest/m/path_of(a)).is_file() for m in meta['island_mods']) for a in assigned)
    info = json.loads((map_mod/'modinfo.json').read_text(encoding='utf-8'))
    ids = sorted(json.loads((dest/m/'modinfo.json').read_text(encoding='utf-8'))['ModID'] for m in meta['island_mods'])
    rep['require_equals_island_mods'] = sorted(info['Dependencies']['Require']) == ids == sorted(info['Dependencies']['LoadAfter'])
    assets = (map_mod/'data/base/config/export/assets.xml').read_text(encoding='utf-8')
    map_guids = sorted(set(int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', assets)))
    game = TB._game_guids()
    isl_guids = []
    for m in meta['island_mods']:
        ax = dest/m/'data/base/config/export/assets.xml'
        if ax.is_file():
            isl_guids += [int(g) for g in re.findall(r'<GUID>(\d+)</GUID>', ax.read_text(encoding='utf-8'))]
    rep['map_guids'] = map_guids
    rep['enlarge_dlc_in_asset'] = ('<EnlargeDLC>67902</EnlargeDLC>' in assets) if meta['dlc'] else None
    rep['guids_free_in_game'] = not ((set(map_guids) | set(isl_guids)) & game)
    rep['guids_unique'] = len(isl_guids) == len(set(isl_guids)) and not (set(map_guids) & set(isl_guids))
    rep['pool'] = simulate_pool([dest/m for m in meta['island_mods']])
    files = [p for m in [meta['map_mod']]+meta['island_mods'] for p in (dest/m).rglob('*') if p.is_file()]
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    rep['longest_installed_path'] = max(len(game_mods+p.relative_to(dest).as_posix()) for p in files)
    rep['files_under_data_base_provinces'] = [p.relative_to(dest).as_posix() for p in files
                                              if '/data/base/provinces/' in '/'+p.relative_to(dest).as_posix()]
    rep['slot_rule'] = {k: meta['rows'][k].get('slots') for k in meta['rows']}
    rep['license_tamper'] = (map_mod/'LICENSE-TAMPER.txt').is_file()
    import raender_b2                             # B2: ActiveMapRects of neighbouring islands must not overlap
    rep['b2'] = raender_b2.karte_values(dest, meta)
    import startkontor as SK                      # SK: every Starter can get the game's start Kontor (start coast)
    sk = SK.check_package(dest)
    rep['startkontor'] = dict(ok=sk['ok'], causes=sk['causes'], gating=SK.ON,
                              starters={k: [r['island'] or 'random' for r in v['rows']] for k, v in sk['templates'].items()})
    ok = (all(v['ok'] for v in rep['a7tinfo'].values()) and rep['latium_files'] == rep['expected_latium_files']
          and (rep['startkontor']['ok'] or not SK.ON)
          and rep['albion_files'] == 3 and rep['paths_in_island_mods'] and rep['require_equals_island_mods']
          and rep['guids_free_in_game'] and rep['guids_unique'] and rep['pool']['ok'] and rep['longest_installed_path'] < 240
          and not rep['files_under_data_base_provinces'] and rep['license_tamper']
          and (rep['enlarge_dlc_in_asset'] is not False) and rep['b2']['ok'])
    rep['all_checks_passed'] = bool(ok)
    rep['live_game_tested'] = False
    (dest/'Pruefbericht.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    return rep


def simulate_pool(mods):
    """Apply every island ModOp of the given mods offline to the real assets.xml (read-only copy): OG assets unchanged,
    GUIDs unique, every new island lands in the Latium pool group of its size/type."""
    import xml.etree.ElementTree as ET
    import zusatzinsel as Z
    root = ET.parse(Z.game_assets()).getroot()
    before = Z._pool(root)
    new = []
    for m in mods:
        ax = Path(m)/'data/base/config/export/assets.xml'
        if not ax.is_file():
            continue
        for op in ET.parse(ax).getroot().findall('ModOp'):
            if op.get('Type') != 'addNextSibling':
                return dict(ok=False, error=f'unexpected ModOp {op.attrib}')
            parents = {c: p for p in root.iter() for c in p}
            anchor = [a for a in root.iter('Asset') if a.findtext('Values/Standard/GUID') == op.get('GUID')]
            if len(anchor) != 1:
                return dict(ok=False, error=f'anchor {op.get("GUID")} found {len(anchor)}x')
            parent = parents[anchor[0]]
            index = list(parent).index(anchor[0])
            for k, child in enumerate(op):
                parent.insert(index+1+k, child)
                new.append(int(child.findtext('Values/Standard/GUID')))
    after = Z._pool(root)
    by_guid = {p['guid']: p for p in before}
    guids = [p['guid'] for p in after]
    added = [dict(guid=p['guid'], name=p['name'], size=p['size'], type=p['type'], region=p['region'])
             for p in after if p['guid'] in new]
    sizes = {}
    for p in added:
        sizes[f'{p["size"]}/{"+".join(p["type"])}'] = sizes.get(f'{p["size"]}/{"+".join(p["type"])}', 0)+1
    res = dict(added=len(added), by_pool=sizes, original_assets_unchanged=all(by_guid[p['guid']]['xml'] == p['xml']
                                                                                for p in after if p['guid'] in by_guid),
               guid_unique=len(guids) == len(set(guids)), all_roman=all(p['region'] == 'Roman' for p in added))
    res['ok'] = bool(res['original_assets_unchanged'] and res['guid_unique'] and res['all_roman'] and len(added) == len(new))
    return res


def _liesmich_source(meta):
    """P5C: where the islands came from and how to rebuild exactly this map."""
    src = meta.get('source', 'seed')
    z = meta.get('zuordnung') or ZUORDNUNG
    if src == 'seed':
        return f'Inseln aus dem Karten-Seed gewaehlt (Zuordnung je Platz zusaetzlich in `{z}`).'
    return (f'Inseln {"aus dem Insel-Vorrat" if src == "vorrat" else "aus einer gespeicherten Zuordnung"}: die Karte ist '
            f'NICHT allein aus dem Seed reproduzierbar, sondern ueber die Zuordnung je Platz in `{z}` '
            f'(`python karte_r5.py karte {meta["seed"]}{" --dlc" if meta.get("dlc") else ""} --zuordnung <Datei>`).')


def liesmich_map(meta, rep, zname):
    rows = []
    for a in meta['places']:
        k = f'{a["cls"]}-{a["seed"]}'
        r = meta['rows'].get(k, {})
        sl = r.get('slots') or {}
        rows.append(f'| {a["cls"]} | {a["type"]} | {a["pos"][0]}/{a["pos"][1]} | {"DLC" if a["dlc"] else "Basis"} | '
                    f'{a["seed"] if a["seed"] is not None else "- (OG zufaellig)"} | '
                    f'{(meta["islands"].get(k) or {}).get("mod_folder", "-")} | {sl.get("mine", "-")} / {sl.get("river", "-")} |')
    t = rep.get('timing_s', {})
    dlc = meta['dlc']
    return f"""# {meta['display']} - komplett neue Latium-Karte (Inselgenerator {VERSION})

Erzeugt mit `python karte_r5.py karte {meta['seed']}{' --dlc' if dlc else ''}`. Layout aus dem Seed: `{meta['layout']}`
(Spielvorlage `{meta['base']['Latium']}`{', DLC-Vorlage `' + str(meta['enlarged']) + '`' if dlc else ''}). Alle Insel-Plaetze
fuer Pool-Inseln (Starter/Normal{', Vulkan, Kontinent' if dlc else ''}) tragen generierte Inseln; Piraten- und Haendlerplaetze
bleiben wie im Spiel zufaellig. Fehlende Plaetze: {meta['missing'] or 'keine'}.
{_liesmich_source(meta)}

| Klasse | Typ | Platz | Teil | Insel-Seed | Insel-Mod | Berg / Fluss (OG-Standorte) |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

## Installation
`{zname}` in den Mod-Ordner entpacken (`Dokumente\\Anno 117 - Pax Romana\\mods`): `{meta['map_mod']}` und
{len(meta['island_mods'])} Insel-Mods. Im aktiven Mod-Profil alle einschalten. Vorhandene gleichnamige Ordner vorher
verschieben, nicht loeschen (gleichnamige Insel-Mods aus einem anderen Kartenpaket sind inhaltsgleich).
Neues Spiel -> Latium-Kartentyp **{meta['display']}** waehlen.
{'Mit Vulkan-DLC laedt das Spiel die grosse Karte (2688, Kontinent + Vulkaninseln), ohne DLC dieselbe Karte als Grundteil (TAMPER schreibt ihn als 2040er-Datei mit derselben spielbaren Flaeche 20-2020 wie die 2048er-Spielvorlage).' if dlc else 'Die Karte enthaelt keine DLC-Pfade und laeuft ohne DLC.'}

## Zeit
Gesamt {t.get('total')} s (Inseln {t.get('islands')} s mit {t.get('jobs')} parallelen Jobs, {t.get('built')} neu gebaut,
{t.get('reused')} aus dem Cache; Paket {t.get('package')} s, ZIP {t.get('zip')} s).
{('Kaltstart (leerer Cache): ' + t['cold']) if t.get('cold') else ''}

Pruefbericht: `Pruefbericht.json` (alle Pruefungen bestanden: {rep['all_checks_passed']}). Template-GUIDs
{meta['guids'][0]}-{meta['guids'][-1]}. TAMPER: Copyright (c) 2026 Taludas, MIT-Lizenz (`LICENSE-TAMPER.txt`).
"""


def slot_marks(cls, seed):
    """N2: mine and river slot positions (tiles x/z, map size n) of a built island from build/layers.npz (written by
    the build next to Inselvorschau.png: og_mine / og_river / fill_river), or None."""
    import numpy as np
    if seed is None or cls == 'K':
        return None
    f = work_dir(cls, seed)/'build'/'layers.npz'
    if not f.is_file():
        return None
    L = np.load(f)
    riv = [tuple(map(float, p[:2])) for k in ('og_river', 'fill_river') if k in L.files for p in L[k]]
    return dict(n=int(L['hc'].shape[0]), mine=[tuple(map(float, p[:2])) for p in L['og_mine']], river=riv)


def overview(dest, meta):
    """Map overview: template frame, places, generated island top views (from the build previews)."""
    try:
        from PIL import Image, ImageDraw
        S = 2688 if meta['dlc'] else 2048
        px = 900
        f = px/S
        img = Image.new('RGB', (px, px), (24, 52, 84))
        d = ImageDraw.Draw(img)
        marks = []
        if meta['dlc']:
            d.rectangle([20*f, (S-2020)*f, 2020*f, (S-20)*f], outline=(200, 200, 90))     # base part (y up)
        for a in meta['places']:
            x, y = a['pos']
            sz = {'XL': 435, 'L': 435, 'M': 320, 'S': 256, 'VM': 320, 'VS': 256, 'K': 768}[a['cls']]
            box = [x*f, (S-y-sz)*f, (x+sz)*f, (S-y)*f]
            col = (230, 120, 40) if a['cls'] in ('K', 'VM', 'VS') else (90, 200, 90)
            pv = None
            if a['seed'] is not None and a['cls'] != 'K':
                p = work_dir(a['cls'], a['seed'])/'build'/'Inselvorschau.png'
                if p.is_file():
                    pv = Image.open(p).convert('RGB').resize((max(1, int(sz*f)), max(1, int(sz*f))))
            if pv is not None:
                img.paste(pv, (int(box[0]), int(box[1])))
            d.rectangle(box, outline=col if a['seed'] is not None else (160, 160, 160), width=2)
            d.text((box[0]+3, box[1]+3), f'{a["cls"]} {a["seed"] if a["seed"] is not None else ("removed" if a.get("dropped") else "OG")}',
                   fill=(255, 255, 255))
            if pv is not None:                     # N2: mine / river slots of the island on its preview
                sl = slot_marks(a['cls'], a['seed'])
                if sl is not None:
                    w = box[2]-box[0]
                    for kind, fill in (('river', (60, 170, 255)), ('mine', (235, 40, 40))):
                        for x, z in sl[kind]:
                            cx, cy = box[0]+x/sl['n']*w, box[1]+(1.-z/sl['n'])*w
                            d.ellipse([cx-2.5, cy-2.5, cx+2.5, cy+2.5], fill=fill, outline=(0, 0, 0))
                    marks.append(dict(cls=a['cls'], seed=a['seed'], mines=len(sl['mine']), rivers=len(sl['river'])))
        d.rectangle([8, 8, 250, 52], fill=(24, 52, 84))
        d.ellipse([12, 14, 20, 22], fill=(235, 40, 40))
        d.text((26, 12), 'Bergbauplatz / mine slot', fill=(255, 255, 255))
        d.ellipse([12, 34, 20, 42], fill=(60, 170, 255))
        d.text((26, 32), 'Flussplatz / river slot', fill=(255, 255, 255))
        img.save(dest/'Kartenuebersicht.png')
        (dest/'Kartenuebersicht-Slots.json').write_text(json.dumps(marks, indent=1))
    except Exception as e:                         # noqa: BLE001  (picture only)
        print('overview failed:', e)


# ================================================================== package: pool (R6)
POOL_SIZES = ('S', 'M', 'L', 'XL')


def pool(seed, n=2, sizes=POOL_SIZES, jobs=None):
    jobs = plan_jobs(jobs)                       # P5D: auto / explicit, gaming mode 1
    """R6: n generated islands per size (island seeds 1000-1999 from the pool seed) in ONE island mod; each island has
    its own RandomIsland asset in the OG pool group of its size (mixed with the OG islands, nothing replaced)."""
    from zipfile import ZipFile, ZIP_DEFLATED
    t_all = time.time()
    needs = {}                                   # R2: 'S=3' = 3 islands of S (home page mix), plain 'S' = n
    for s in sizes:
        c, _, k = str(s).partition('=')
        needs[c] = int(k) if k else n
    sizes = [s for s in needs if needs[s] > 0]
    needs = {s: needs[s] for s in sizes}
    code = f'{seed:03d}-' + '-'.join(f'{s}{needs[s]}' for s in sizes)
    log = _log_to(WORK/'logs'/f'pool-{code}.log')
    ledger = Ledger(WORK/'inseln.jsonl')
    log(f'Pool {code}: {needs}')
    t_sel = time.time()
    chosen, missing, timing = select(needs, 'pool', seed, jobs, ledger, log)
    t_sel = time.time()-t_sel
    dest = OUT/f'Pool-{code}'
    move_aside(dest)
    dest.mkdir(parents=True)
    t_pkg = time.time()
    isls = [island_def(c, r['seed']) for c in sizes for r in chosen[c]]
    mod_id = f'inselgenerator-pool-{seed:03d}'
    mod = dest/f'[Island] Inselgenerator Pool {code}'
    mod.mkdir(parents=True)
    for isl in isls:
        write_island_files(mod, isl)
        finish_island_export(mod, isl)
    ax = mod/'data/base/config/export/assets.xml'
    ax.parent.mkdir(parents=True)
    ax.write_text(assets_xml(isls), encoding='utf-8')
    lst = ', '.join(f'{i["size"]} {i["seed"]}' for i in isls)
    de = (f'Inselgenerator {VERSION}, Pool-Seed {seed}: {len(isls)} eigenstaendige ZUSAETZLICHE Inseln im Latium-Inselpool '
          f'({n} je Groesse {"/".join(sizes)}: {lst}), gemischt mit den Originalinseln (jede Insel eigene GUID, eigener '
          'Pfad, ersetzt keine Originalinsel). Berg- und Flussplaetze als komplette OG-Standorte.')
    en = (f'Island generator {VERSION}, pool seed {seed}: {len(isls)} additional islands in the Latium random pool ({n} per '
          f'size {"/".join(sizes)}), mixed with the original islands; own GUIDs and paths, nothing replaced.')
    info = _modinfo(mod_id, f'Inselgenerator Pool {code}', de, en)
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    meta = dict(kind='pool', version=VERSION, seed=seed, n=n, sizes=sizes, code=code, mod=mod.name, mod_id=mod_id,
                islands=isls, missing=missing, rows={f'{c}-{r["seed"]}': r for c, rows in chosen.items() for r in rows},
                selection=timing)
    meta['river_surface_fit'] = True
    (dest/'pool-r6.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    rep = check_pool(dest)
    zname = f'Inselgenerator-Pool-{code}-Mod.zip'
    t_zip = time.time()
    import zusatzinsel as Z
    Z.zip_folder(mod, dest/zname)
    rep['zip'] = zname
    rep['zip_bytes'] = (dest/zname).stat().st_size
    rep['timing_s'] = dict(total=round(time.time()-t_all, 1), islands=round(t_sel, 1), package=round(t_zip-t_pkg, 1),
                           zip=round(time.time()-t_zip, 1), jobs=jobs,
                           built=sum(1 for c in timing['tried'].values() for r in c if not r['reused']),
                           reused=sum(1 for c in timing['tried'].values() for r in c if r['reused']))
    (dest/'Pruefbericht.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    rows = '\n'.join(f'| {i["size"]} | {i["seed"]} | `{i["stem"]}` | {i["guid"]} | '
                     f'{(meta["rows"][i["size"]+"-"+str(i["seed"])].get("slots") or {}).get("mine")} / '
                     f'{(meta["rows"][i["size"]+"-"+str(i["seed"])].get("slots") or {}).get("river")} |' for i in isls)
    (dest/'LIESMICH.md').write_text(f"""# Inselgenerator Pool {code} ({VERSION})

Erzeugt mit `python karte_r5.py pool {seed} --n {n} --sizes {','.join(sizes)}`. Ein Mod `{mod.name}` mit {len(isls)}
generierten Inseln; jede hat ein eigenes RandomIsland-Asset in der OG-Poolgruppe ihrer Groesse und wird vom Spiel
**zusaetzlich** zu den Originalinseln gezogen (nichts ersetzt). Fehlend: {missing or 'nichts'}.

| Groesse | Insel-Seed | Stamm | GUID | Berg / Fluss (OG-Standorte) |
|---|---|---|---|---|
{rows}

Installation: `{zname}` in `Dokumente\\Anno 117 - Pax Romana\\mods` entpacken, im Mod-Profil einschalten, neues Spiel auf
einer beliebigen Latium-Karte. Zeit: {rep['timing_s']['total']} s. Pruefungen bestanden: {rep['all_checks_passed']}.
""", encoding='utf-8')
    log(json.dumps(dict(all_checks_passed=rep['all_checks_passed'], timing=rep['timing_s'], missing=missing)))
    cleanup(f'karte_r5 pool {code}', timing, log)
    return dest, rep


def cleanup(source, timing=None, log=None, seeds=()):
    """C1: at the end of a map / pool / island run remove the regenerable intermediate builds (failed seeds, older
    generator versions; cleanup_work.py tier A).  Passed seeds of the current version stay (this cache reads them).
    The islands this run tried are finished, so they skip the age guard.  GENERATOR_NO_CLEANUP=1 disables it."""
    fresh = [work_dir(c, s) for c, s in seeds]
    for c, rows in ((timing or {}).get('tried') or {}).items():
        fresh += [work_dir(c, r['seed']) for r in rows]
    try:
        import cleanup_work
        return cleanup_work.auto(source, fresh=fresh, say=log)
    except Exception as ex:                            # cleanup must never fail a generator run
        print(f'cleanup_work skipped: {ex!r}', flush=True)


def check_pool(dest):
    import zusatzinsel as Z
    dest = Path(dest).resolve()
    meta = json.loads((dest/'pool-r6.json').read_text(encoding='utf-8'))
    mod = dest/meta['mod']
    rep = dict(islands={})
    import raster8                              # Ship G2: a pool mod carries no template; if one appears it is gated
    rep['raster8'] = raster8.require_folder(dest, f'pool {dest.name}')
    for isl in meta['islands']:
        chk = Z.check_island(build_src(isl['size'], isl['seed']), XL_STEM, mod, isl,
                             fit_surface=meta.get('river_surface_fit', False))
        rep['islands'][f'{isl["size"]}-{isl["seed"]}'] = dict(
            files_ok=all(v for k, v in chk.items() if k.endswith(('identical', 'changed', 'no_stem', 'paths'))),
            slots=meta['rows'][f'{isl["size"]}-{isl["seed"]}'].get('slots'))
    rep['pool'] = simulate_pool([mod])
    rep['per_size'] = {s: sum(1 for i in meta['islands'] if i['size'] == s) for s in meta['sizes']}
    from xml.etree import ElementTree as ET
    import tamper_bridge as TB
    game = TB._game_guids()
    g = [int(a.findtext('Values/Standard/GUID')) for a in ET.parse(mod/'data/base/config/export/assets.xml').getroot().iter('Asset')]
    rep['guids'] = g
    rep['guids_free_in_game'] = not (set(g) & game)
    files = [p for p in mod.rglob('*') if p.is_file()]
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    rep['longest_installed_path'] = max(len(game_mods+mod.name+'/'+p.relative_to(mod).as_posix()) for p in files)
    ok = (all(v['files_ok'] for v in rep['islands'].values()) and rep['pool']['ok']
          and all(v == meta['n'] for v in rep['per_size'].values()) and rep['guids_free_in_game']
          and rep['longest_installed_path'] < 240)
    rep['all_checks_passed'] = bool(ok)
    rep['live_game_tested'] = False
    (dest/'Pruefbericht.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    return rep


# ================================================================== CLI
def _opt(argv, key, default=None):
    return argv[argv.index(key)+1] if key in argv else default


def _seeds(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += range(int(a), int(b)+1)
        else:
            out.append(int(part))
    return out


def cli_jobs(argv):
    """P5D: --jobs N (explicit) or --jobs auto / 0 / missing = None (automatic)."""
    v = _opt(argv, '--jobs')
    return None if v in (None, '', 'auto', '0') else int(v)


def main(argv):
    argv = list(argv)
    if P5D.gaming(argv):                               # P5D: --gaming / KARTE_GAMING=1: BelowNormal / nice 10, 1 build
        P5D.lower_priority()
    cmd = argv[1] if len(argv) > 1 else 'help'
    WORK.mkdir(parents=True, exist_ok=True)
    import stadtkern_r3b, raender_b2, fluss_b1, plateau_b3, kueste_k1  # noqa: F401  B2: import before any thread pool (cached() imports race)
    if cmd == '_r3':                                   # child stage of the SF class
        sf_child(argv[2:])
    elif cmd == '_sftpl':
        sys.argv = [sys.argv[0]]
        print('small_07 river lists merged:', sf_template())
    elif cmd == '_sf':
        r = sf_generate(int(argv[2]))
        print(json.dumps(dict(passed=r.get('passed'), failed=r.get('failed')), default=str))
    elif cmd == 'karte':
        dest, rep = karte(int(argv[2]), dlc='--dlc' in argv, jobs=cli_jobs(argv), zuordnung=_opt(argv, '--zuordnung'),
                          vorrat=False if '--ohne-vorrat' in argv else None)
        print(dest, rep['all_checks_passed'])
        if '--debug' in argv:                          # R13b: separate debug mod, the map package stays unchanged
            import debug_testmodus as DT
            res = DT.build_map_debug(dest, kontore=_opt(argv, '--kontore'))
            print(res['folder'], res['all_checks_passed'])
    elif cmd == 'debug':                               # R13b: debug retrofit for an existing map package
        import debug_testmodus as DT
        res = DT.build_map_debug(Path(argv[2]), kontore=_opt(argv, '--kontore'))
        print(res['folder'], res['all_checks_passed'])
    elif cmd == 'pool':
        dest, rep = pool(int(argv[2]), n=int(_opt(argv, '--n', 2)), sizes=_opt(argv, '--sizes', ','.join(POOL_SIZES)).split(','),
                         jobs=cli_jobs(argv))
        print(dest, rep['all_checks_passed'])
    elif cmd == 'vorrat':                              # P5C: island stock service (--gaming: P5D gaming mode)
        import vorrat_p5c
        sys.exit(vorrat_p5c.cli(argv, log=_log_to(WORK/'logs'/'vorrat.log')))
    elif cmd == 'plan':
        tpls, pl = plan_map(int(argv[2]), '--dlc' in argv)
        print(tpls['base'], tpls['lat_src'], tpls['enl_src'], needs_of(pl))
        for p in pl:
            print(p)
        for c in needs_of(pl):
            print(c, candidates('karte', int(argv[2]), c)[:8])
    elif cmd == 'inseln':
        ledger = Ledger(WORK/'inseln.jsonl')
        from concurrent.futures import ThreadPoolExecutor
        import makro_v2 as mk
        jobs = plan_jobs(cli_jobs(argv))
        with ThreadPoolExecutor(jobs) as ex:
            for r in ex.map(lambda s: build_island(argv[2], s, makro_workers_for(jobs)), _seeds(argv[3])):
                ledger.add(r)
                print(json.dumps(r, default=str), flush=True)
        cleanup(f'karte_r5 inseln {argv[2]} {argv[3]}', seeds=[(argv[2], s) for s in _seeds(argv[3])])
    elif cmd == 'check':
        d = Path(argv[2]).resolve()
        old = d/'Pruefbericht.json'
        keep = {k: v for k, v in json.loads(old.read_text(encoding='utf-8')).items()
                if k in ('zip', 'zip_bytes', 'timing_s')} if old.is_file() else {}
        is_map = (d/'karte-r5.json').exists()
        rep = check_map(d) if is_map else check_pool(d)
        rep.update(keep)
        (d/'Pruefbericht.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
        if is_map and keep.get('zip'):
            meta = json.loads((d/'karte-r5.json').read_text(encoding='utf-8'))
            (d/'LIESMICH.md').write_text(liesmich_map(meta, rep, keep['zip']), encoding='utf-8')
            overview(d, meta)
        print(json.dumps(dict(all_checks_passed=rep['all_checks_passed']), default=str))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv)
