"""R4a-Umsetzung (R4): Vulkaninseln (DLC01 'Prophecies of Ash') aus dem Seed, Groessen M und S.

Report: reports/generator/r4-vulkan.md.  From <WS> (this module does 'import ogdata'):

    python vulkan_r4.py og                      OG volcanic statistics (work/r4/og-vulkan.json, via work/r4/og_vulkan.py)
    python vulkan_r4.py generate VM 7 [--export]
    python vulkan_r4.py batch VM,VS 1-10 --jobs 3 --ledger work/r4/batch.jsonl
    python vulkan_r4.py publish VM 7            package -> 'Generator Seeds/Seed-VM-007'

Size classes VM / VS = groessen_r3 sizes M / S with
  * an OG VOLCANIC island as export template (read-only copy in work/r4a/og, extracted from the local installation):
    VM = roman_dlc01_island_medium_01 (320, 3 coast lines, 1 river curve, 6 mine / 8 river slot objects),
    VS = roman_dlc_01_island_small_01 (256, 1 coast line, 1 river curve, 2 mine / 1 river slot objects).
    Its payload carries the volcanic terrain material set roman_materialset_02_volcanic (Terrain/MaterialSetFileName)
    and every other field the build does not rewrite;
  * plan statistics = OG Latium islands of the size + the OG volcanic islands of the size (same metric functions);
  * hard slot rule per class (tester): at least the maximum of the OG volcanic islands of the size
    (VM 6 mine / 8 river: medium_01; VS 3 mine (small_02) / 1 river (small_01)); only complete OG sites (slots_r3b);
  * volcanic detail in the build, all from OG material:
      - material IDs re-keyed to the volcanic roles (r4a, matset.py): 5 grass_lavender -> 30, 19 flow_sand -> 16;
      - rock / cliff props of the quilted OG patches swapped to the DLC01 rock of the closest bounding box
        (roman_cliff_01_x -> roman_dlc_01_cliff_02_x, roman_rock_* -> roman_dlc_01_rock_*), share as on the OG
        volcanic islands;
      - vegetation thinned to the OG volcanic tree share (OG 5.9-9.2 % of the land, Latium 10-13 %) with a
        seed noise field (clearings: forest grid tiles and tree props together);
  * pool asset like the OG volcanic islands: RandomIsland, IslandType VolcanicIsland, VM IslandPlaceholderSize
    Medium, VS without (= Small), Region Roman, Normal;Hard, inserted after 149374 (roman_volcanic_small01),
    GUIDs VM 1947907000+, VS 1947908000+.  Only Vulcan places of the DLC templates draw this pool.
groessen_r3 / slots_r3b / build files stay byte-identical (run-time hooks, child processes via this file).
"""
import sys
import os
import json
import math
import time
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(1, str(BASE/'work/r3'))        # structcheck (gate) lives there
import ogdata  # noqa: E402,F401
import numpy as np  # noqa: E402

WORK = BASE/'work/r4'
R4A = BASE/'work/r4a'
DLC_POOL = R4A/'og/data/dlc01/provinces/roman/islands/pool'
VERSION = 'r4.2'                 # r4.2 = B4: all Latium rocks swapped or dropped, flow_sand not to pale 16
N4_ON = os.environ.get('N4_DLC_OFF', '') != '1'
if N4_ON:                        # r4.3 = N4: F1-F3 + F2 river choice + K1 rocks swapped + DLC gate rows (N4_CLASS)
    VERSION = 'r4.3'
ME = str(Path(__file__).resolve())

VSIZES = {
    'VM': dict(N=320, template='roman_dlc01_island_medium_01', word='medium', placeholder='Medium', type='VolcanicIsland',
               anchor=149374, anchor_name='roman_volcanic_small01', guid0=1947907000, harbours=3, rivers=1, salt=7,
               pool_size='Medium', base='M'),
    'VS': dict(N=256, template='roman_dlc_01_island_small_01', word='small', placeholder=None, type='VolcanicIsland',
               anchor=149374, anchor_name='roman_volcanic_small01', guid0=1947908000, harbours=1, rivers=1, salt=8,
               pool_size='Small', base='S'),
}
OG_VOLCANIC = {'VM': ('roman_dlc01_island_medium_01', 'roman_dlc01_island_medium_02', 'roman_dlc01_island_medium_03'),
               'VS': ('roman_dlc01_island_small_02', 'roman_dlc_01_island_small_01')}
COAST_LAVA = {'VM': .27, 'VS': .06}     # V-DLC: lava patch share of the shore band (OG lava 29: M .000-.015, S .002-.022)
SLOT_TARGET = {'VM': dict(mine=6, river=8), 'VS': dict(mine=3, river=1)}     # max over OG volcanic of the size
TREE_SHARE = .07                 # target tree tiles / land (OG volcanic 5.9-9.2 %, median 6.9 %)
TREE_MAX = .095                  # gate: OG volcanic maximum 9.2 % (+ rounding)
DLC_ROCK_SHARE = 1.              # B4: every Latium rock / cliff prop swapped (r4.1: .65 -> white limestone rocks in game)
REMAP = {5: 30}                  # volcanic set: lavender 5 -> 30 (r4a matset.py); B4: flow_sand stays 19 (dark
                                 # gravel_02_volcanic_a) - r4.1 moved it to 16 (pale gravel_03_volcanic, 5-5.7 % pale land)
VOLCANIC_SET = 'data/dlc01/graphics/library/environment/material_sets/roman_materialset_02_volcanic.xml'


def og_vulkan():
    return json.loads((WORK/'og-vulkan.json').read_text())


# ================================================================== hook groessen_r3 (parent and child processes)
def freeze_sources(names=('makro_v2', 'groessen_r3', 'generator_v3', 'slots_v112', 'slots_r3b', 'stadtkern_r3b',
                           'run_v16', 'build_sinus_viridis_16', 'build_sinus_viridis_15', 'objects_v110',
                           'generate_sinus_viridis', 'ground_v19', 'optik_r1')):
    """Shared <WS> modules can be edited by other tasks while a long run is going on: inspect.getsource (used by the
    checked run-time patches) must keep returning the text the LOADED code came from.  linecache entries with
    mtime None are never revalidated -> snapshot each module's file right after its import."""
    import importlib
    import linecache
    for n in names:
        try:
            m = importlib.import_module(n)
        except Exception:                   # noqa: BLE001  (module needs argv etc.: patched later, from its own file)
            continue
        f = getattr(m, '__file__', None)
        if f and f not in FROZEN:
            lines = Path(f).read_text(encoding='utf-8').splitlines(True)
            linecache.cache[f] = (sum(len(x) for x in lines), None, lines, f)
            FROZEN[f] = m.__name__


FROZEN = {}


def hook():
    import groessen_r3 as r3
    import slots_r3b as S3
    if getattr(r3, '_r4_hooked', False):
        return r3
    freeze_sources(('makro_v2', 'groessen_r3', 'generator_v3', 'slots_v112', 'slots_r3b'))
    # R1 optics gate (straight seams) colours materials by ID with the NORMAL set roles: the re-keyed volcanic IDs
    # keep their role (30 = lavender 5, 16 = flow_sand 19) -> measure them with the colour / sand class of the role
    import optik_r1
    for a, b in REMAP.items():
        optik_r1.COLORS.setdefault(b, optik_r1.COLORS[a])
    if 16 not in optik_r1.SAND:
        optik_r1.SAND = tuple(optik_r1.SAND)+(16,)
    r3._r4_hooked = True
    r3.WORK = WORK                                  # plans / seeds / ref of VM, VS under work/r4
    for k, p in VSIZES.items():
        r3.SIZES[k] = {kk: v for kk, v in p.items() if kk != 'base'}
        b = p['base']
        r3.PLAN_RATIO[k], r3.TARGET_FROM[k], r3.MIN_MARGIN[k] = r3.PLAN_RATIO[b], r3.TARGET_FROM[b], r3.MIN_MARGIN[b]
        S3.SLOT_MIN[k] = dict(SLOT_TARGET[k])
    orig_og = r3.og_by_size
    ogv = og_vulkan()

    def og_by_size():
        out = orig_og()
        for k, p in VSIZES.items():
            out[k] = dict(out[p['base']], **{n: ogv[n] for n in OG_VOLCANIC[k]})
        return out
    r3.og_by_size = og_by_size
    orig_pg = r3.plan_gates

    def plan_gates(size):
        G = orig_pg(size)
        if size == 'VS':
            # only 3 of 9 OG S islands have a river (42-87 tiles, 1 system); the makro plan draws a whole network
            # of which the terrain keeps ONE system (one_river): allow 2 plan systems and twice the OG length
            G['rivers'] = [1., 2.]
            G['river_len'][1] = 2*G['river_len'][1]
        return G
    r3.plan_gates = plan_gates
    orig_tp = r3.template_paths

    def template_paths(size):
        if size not in VSIZES:
            return orig_tp(size)
        t = VSIZES[size]['template']
        d = DLC_POOL/t
        return dict(stem=t, dir=d, a7m=d/(t+'.a7m'), a7me=d/(t+'.a7me'), a7minfo=d/(t+'.a7minfo'), gd=d/'_gamedata'/t)
    r3.template_paths = template_paths
    orig_enter = r3.makro_size.__enter__

    import makro_v2 as mk0
    orig_outline, orig_zones, orig_exit = mk0.outline, mk0.zones, r3.makro_size.__exit__

    def enter(self):
        import makro_v2 as mk
        for k in ('gates', 'params', 'harbour_bays_of', 'attempt'):     # always patch the pristine makro_v2 functions
            if k in r3._ORIG:
                setattr(mk, k, r3._ORIG[k])
        CALDERA_STATE.clear()
        CALDERA_STATE['size'] = self.size
        return orig_enter(self)

    def exit_(self, *a):
        CALDERA_STATE.clear()
        return orig_exit(self, *a)

    def outline(rng, area):
        # V-DLC: the caldera bay belongs to the VM / VS outline (before the coast gates and the massif / rim zones)
        land, bays = orig_outline(rng, area)
        CALDERA_STATE.pop('ring', None)
        if CALDERA_ON and CALDERA_STATE.get('size') in VSIZES:
            land, ring = caldera(land, bays, rng)
            if ring is not None:
                CALDERA_STATE['ring'] = ring
        return land, bays

    def zones(rng, land, bays, P):
        zone, massif, mlab, anchors = orig_zones(rng, land, bays, P)
        ring = CALDERA_STATE.get('ring')
        if ring is not None and ring.shape == land.shape:
            zone = zone | (ring & land)         # the caldera ring is rock rim (cliff hills), never plain
            if CALDERA_CONE:
                massif, mlab = caldera_cone(ring & land, massif, mlab)
        return zone, massif, mlab, anchors
    mk0.outline, mk0.zones = outline, zones
    r3.makro_size.__enter__ = enter
    r3.makro_size.__exit__ = exit_
    orig_pc = r3.par_ctx
    # P1: VS / VM plan search in the R2b worker pool (was serial: 600+ s).  Attempt k depends only on (seed, k) and
    # the workers rebuild this hook + makro_size(size) (par_context), so the plan is the serial one; no early
    # outline check (groessen_r3._own_par stays False for the patched context, as in the serial search).
    r3.par_ctx = lambda size: ('vulkan_r4', 'par_context', (size,)) if size in VSIZES and VPAR_ON else orig_pc(size)
    orig_pv = r3.plan_version
    r3.plan_version = lambda size: orig_pv(size)+'-'+CALDERA_VERSION if size in VSIZES and CALDERA_ON else orig_pv(size)
    import stadtkern_r3b as SK
    SK._r3_slot_targets(r3)                       # template slot counts -> class targets, river min = target
    orig_id = r3.island_def
    r3.island_def = lambda size, seed: island_def(size, seed) if size in VSIZES else orig_id(size, seed)
    orig_export = r3.export
    r3.export = lambda size, seed, dest: export(size, seed, dest) if size in VSIZES else orig_export(size, seed, dest)
    orig_gate = r3.gate

    def gate(size, seed, package_check=None):
        res = orig_gate(size, seed, package_check)
        if size in VSIZES:
            res = SK._slot_gate(size, res)
            res = volcanic_gate(size, seed, res)
        return res
    r3.gate = gate
    import generator_v3 as g3
    orig_run = g3._run

    def run(cmd, log):
        cmd = [str(c) for c in cmd]
        if cmd[1].endswith('groessen_r3.py'):
            cmd = [cmd[0], ME, '_r3']+cmd[2:]
        return orig_run(cmd, log)
    g3._run = run
    return r3


CALDERA_ON = True                # V-DLC: OG volcanic islands (medium_01, small_01) carry a round caldera bay ringed by rock
CALDERA_R = .30                  # lagoon radius / equivalent island radius (virtual plan scale)
CALDERA_IN = .45                 # lagoon centre inside the coast, in lagoon radii
CALDERA_W = .6                   # rock ring width / lagoon radius
CALDERA_OPEN = 40.               # half angle (deg) of the ring opening towards the open sea
CALDERA_BAY_GAP = 10.            # tiles between the ring and a harbour bay (VM: three bays leave room at 10)
CALDERA_CONE = True              # the ring is a massif (crater wall), not rim hills
CALDERA_VERSION = 'cal4'
CALDERA_STATE = {}


def caldera(land, bays, rng):
    """Plan-stage caldera bay (virtual 512 plan): a round lagoon centred on the coast, closed by a crescent rock
    ring that opens towards the sea, kept clear of the harbour bays.  -> (land, ring) or (land, None).
    It is part of the outline, so massifs, rim zone, rivers, relief and every later stage see it as OG coast."""
    import makro_v2 as mk
    from scipy.ndimage import distance_transform_edt as edt
    n = land.shape[0]
    rr = math.sqrt(land.sum()/math.pi)
    rc = CALDERA_R*rr
    w = CALDERA_W*rc
    pts, nrm = mk._coast_pts(land)
    dc = edt(land)
    zz, xx = np.mgrid[:n, :n]+.5
    sub = np.random.default_rng(rng.integers(1 << 30))
    order = sub.permutation(len(pts))
    for j in order[:400]:
        p, nv = pts[j], nrm[j]
        c = p-nv*CALDERA_IN*rc                   # most of the lagoon cut into the island (OG medium_01 / small_01)
        if not (rc+w+10 <= c[0] <= n-rc-w-10 and rc+w+10 <= c[1] <= n-rc-w-10):
            continue
        if any(math.hypot(*(c-b['c'])) < b['r']+rc+w+CALDERA_BAY_GAP for b in bays):
            continue
        q = (p-nv*(rc+w)).astype(int)            # the island behind the ring must stay thick (no cut-through)
        if not (0 <= q[0] < n and 0 <= q[1] < n) or dc[q[1], q[0]] < 1.2*w:
            continue
        d = np.hypot(xx-c[0], zz-c[1])
        cosang = ((xx-c[0])*nv[0]+(zz-c[1])*nv[1])/np.maximum(d, 1e-6)
        opening = cosang > math.cos(math.radians(CALDERA_OPEN))
        ring = (d >= rc) & (d <= rc+w) & ~opening
        new = (land | ring) & (d >= rc)
        new = mk.disk_open(mk.disk_close(new, 3), 3)
        new = mk.main_component(new)
        if new.sum() < .9*land.sum() or (new & (d < rc)).any():
            continue
        lagoon = d < rc
        sea = mk.main_component(~new)            # the lagoon must be open sea, not a lake
        if not (sea & lagoon).sum() >= .9*lagoon.sum():
            continue
        CALDERA_STATE.update(c=(float(c[0]), float(c[1])), r=round(rc, 1), w=round(w, 1))
        return new, ring & new
    return land, None


def caldera_cone(ring, massif, mlab):
    """The caldera ring is the drowned volcano cone (OG medium_01: the crater wall is the high rock massif): it gets
    its own massif label, so the makro relief gives it a massif peak instead of the low rim hills."""
    cone = ring & ~massif
    if not cone.any():
        return massif, mlab
    return massif | cone, np.where(cone, int(mlab.max())+1, mlab)


def one_river(g3):
    """VM / VS keep ONE river system (OG volcanic M: 1/0/1 rivers, the templates carry one river curve): the
    mouth river with the most slot-usable length."""
    from scipy.ndimage import distance_transform_edt as edt

    def choose(plan):
        lines = plan['lines']
        par = g3._parents(lines)
        dc = edt(plan['land'])
        best = None
        cost = [0.]*len(lines)
        if N4_ON:
            # N4: the same F1 / F2 costs as generator_v3.choose_rivers (spring in a real massif, no course parallel
            # to a coastal wall: fluss_f2 score, penalty when the course does not cross the inland)
            import fluss_f1
            if fluss_f1.ON:
                cost = [fluss_f1.plan_coast_cost(L, dc)+1000.*(not fluss_f1.plan_good(plan, L)) for L in lines]
            cost = [c+f for c, f in zip(cost, g3._f2_costs(plan, lines, par))]
        for a in range(len(lines)):
            if par[a] is not None:
                continue
            u = g3._usable(lines[a], dc, 26)-cost[a]
            if best is None or u > best[0]:
                best = (u, a)
        if best is None:
            return [], [], 0.
        return [best[1]], [None], best[0]
    g3.choose_rivers = choose


# ================================================================== volcanic detail in the build (child process)
def _bounds(path):
    import re
    if not path.exists():
        return None
    t = path.read_text(encoding='utf-8', errors='replace')[:4000]
    try:
        return np.array([float(re.search(rf'<Extent.{a}>([-\d.eE]+)<', t).group(1)) for a in 'xyz'])
    except AttributeError:
        return None


def rock_map():
    """roman rock / cliff cfg -> DLC01 rock cfg with the closest bounding box (cached work/r4/rockmap.json)."""
    f = WORK/'rockmap.json'
    if f.exists():
        return json.loads(f.read_text())
    base = BASE/'work/render-props'
    dlc = sorted((R4A/'props').rglob('*.cfg'))
    dlc_rock_all = [p for p in dlc if '/roman_dlc_01_rock_0' in p.as_posix() and '/roman_dlc_01_rock_05/' not in p.as_posix()]
    dlc_cliff = {p.name.replace('roman_dlc_01_cliff_02', ''): p for p in dlc if '/roman_dlc_01_cliff_02/' in p.as_posix()}
    rel = lambda p, root: 'data/'+p.relative_to(root/'data').as_posix()
    out = {}
    for p in sorted((base/'data/base/graphics/roman/environment/props/rocks').rglob('*.cfg')):
        b = _bounds(p)
        if b is None:
            continue
        if '/roman_cliff_01/' in p.as_posix():
            q = dlc_cliff.get(p.name.replace('roman_cliff_01', ''))
            if q is not None:
                out[rel(p, base)] = rel(q, R4A/'props')
            continue
        best = None
        flat = '_flat_' in p.name
        for q in dlc_rock_all:
            if ('_flat_' in q.name) != flat:
                continue
            c = _bounds(q)
            if c is None:
                continue
            e = float(np.abs(np.log(np.maximum(c, .05)/np.maximum(b, .05))).max())
            if best is None or e < best[0]:
                best = (e, q)
        if best is not None and best[0] < math.log(1.4):     # bounding box within +-40 % on every axis
            out[rel(p, base)] = rel(best[1], R4A/'props')
    WORK.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def _noise(shape, seed, cell=24):
    """Smooth seed noise in [0, 1) (bilinear upsampled random lattice) for clearings."""
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed)
    n = shape[0]//cell+2
    lat = rng.random((n, n))
    big = zoom(lat, cell, order=1)
    return big[:shape[0], :shape[1]]


VSTATE = {}


def remap_ids(ids):
    out = ids.copy()
    for k in range(6):
        m = (ids >> (5*k)) & 31
        m2 = m.copy()
        for a, b in REMAP.items():
            m2[m == a] = b
        out = (out & ~np.uint32(31 << (5*k))) | (m2.astype(np.uint32) << (5*k))
    return out.astype(ids.dtype)


def volcanic_rank(rank):
    rank = np.array(rank, float)
    for source, target in REMAP.items():
        rank[target] = rank[source]
    return rank


def volcanic_materials(d, rank, seed, active=None, coast_lava=0.):
    """Transfer weight to native ash on inland soil and lava gravel on the rock faces.

    V-DLC fix: OG volcanic islands carry most lava rock (29) on the coastal band (medium_01: 58 % of its lava weight
    lies within 6 tiles of the shore, on every grade) and about half our ash (24) weight.  coast_lava is the class
    patch share of the coastal lava band (COAST_LAVA), the ash and black-shore amounts are cut to the OG level."""
    import boden_t1
    import grund_g1
    from scipy.ndimage import distance_transform_edt, zoom

    ids, alpha = d['ids'], d['alpha']
    h = d['h']
    hc = h[1::2, 1::2]
    n = hc.shape[0]
    scale = ids.shape[0]//n
    inland = distance_transform_edt(hc > .3)
    noise = _noise(hc.shape, [seed, 290], cell=12)
    smooth = grund_g1._smooth
    ash = .10*smooth((inland-5)/14)*(.45+.55*noise)
    gz, gx = np.gradient(h, .5)
    grade = np.hypot(gz[1::2, 1::2], gx[1::2, 1::2])
    lava = .10*smooth((inland-8)/16)*smooth((grade-.38)/.65)*noise
    # Black sand follows the shallow beach. Ash and gravel take over on
    # sloping land above it, with the material weights changing continuously.
    shore = .30*smooth((grade-.23)/.28)*smooth((9-inland)/5)*(hc > .25)
    # coastal lava: patches of .30 weight on the shore band covering the class share coast_lava of the band (a low
    # uniform weight would vanish in the 1/31 alpha steps, OG small_01 too shows the lava as shore patches)
    band = smooth((14-inland)/12)*(hc > .25)
    coast = np.zeros_like(band)
    if coast_lava > 0 and (band > 0).any():
        patch = _noise(hc.shape, [seed, 291], cell=6)
        coast = .30*smooth((patch-np.quantile(patch[band > 0], 1-coast_lava))/.08)*band
    ash, lava, shore, coast = (zoom(field, scale, order=1) for field in (ash, lava, shore, coast))
    select = (ash+lava+shore+coast) > .005
    if active is not None:
        select &= active
    yy, xx = np.nonzero(select)
    for start in range(0, len(yy), 32768):
        y, x = yy[start:start+32768], xx[start:start+32768]
        ay = 2*y[:, None]+np.array([0, 0, 1, 1])
        ax = 2*x[:, None]+np.array([0, 1, 0, 1])
        raw = boden_t1.raw32(alpha[ay, ax], ids[y, x][:, None].repeat(4, 1))
        total = raw.sum(-1)
        mix = raw/np.maximum(total[..., None], 1e-6)
        for sources, material, amount in (((1, 7, 13, 22, 23, 28), 24, ash[y, x]),
                                           ((3, 6, 7, 11), 24, shore[y, x]),
                                           ((2, 14, 15, 17), 29, lava[y, x]),
                                           (tuple(range(32)), 29, coast[y, x])):
            moved = mix[..., sources]*amount[:, None, None]
            mix[..., sources] -= moved
            mix[..., material] += moved.sum(-1)
        ids[y, x], alpha[ay, ax] = boden_t1.encode_cells(ids[y, x], mix, total, rank)
    scree = ((15, .50), (17, .25), (24, .20), (29, .05))
    return grund_g1.slope_materials(d, rank, seed, scree=scree, active=active,
                                   vegetation=(1, 13, 20, 22, 23, 28, 30))


def install_volcanic_build(r3, size, seed):
    """Wrap groessen_r3.build_context: after its patches, the module gets the volcanic detail hooks."""
    orig_bc = r3.build_context

    def build_context(sz, sd, pkl, out):
        B = orig_bc(sz, sd, pkl, out)
        orig_load = B.load

        def load():
            d, terrain = orig_load()
            land = d['h'][1::2, 1::2] > 0
            trees = d['trees'] & land
            noise = _noise(trees.shape, 4000000+1000*VSIZES[size]['salt']+seed)
            n_tree = int(trees.sum())
            want = TREE_SHARE*int(land.sum())
            keep_frac = min(1., want/max(1, n_tree))
            thr = np.quantile(noise[trees], 1-keep_frac) if n_tree and keep_frac < 1 else -1.
            keep = noise >= thr
            d['trees'] = d['trees'] & keep
            VSTATE.update(keep=keep, trees_before=n_tree, trees_after=int((d['trees'] & land).sum()),
                          land=int(land.sum()), keep_frac=round(keep_frac, 3))
            print('r4 vegetation', n_tree, '->', VSTATE['trees_after'], 'tree tiles of', VSTATE['land'], flush=True)
            return d, terrain
        B.load = load
        orig_rank = B.material_rank

        def material_rank():
            return volcanic_rank(orig_rank())
        B.material_rank = material_rank
        orig_em = B.export_materials

        def export_materials(d):
            ids = d['ids']
            before = {a: int(sum((((ids >> (5*k)) & 31) == a).sum() for k in range(6))) for a in REMAP}
            d['ids'] = remap_ids(ids)
            VSTATE['remapped_fields'] = before
            import boden_t1
            import grund_g1
            if grund_g1.DLC_ON and boden_t1.ON:
                import waende_f1
                VSTATE['slope_material_cells'] = volcanic_materials(d, material_rank(), seed, None, COAST_LAVA[size])
                if (d.get('gen3', {}).get('f1_walls') or {}).get('version'):
                    VSTATE['steep_rock_cells'] = waende_f1.recolor_final(d)
            return orig_em(d)
        B.export_materials = export_materials
        rm = rock_map()

        def props(out_list):
            keep = VSTATE['keep']
            rng = np.random.default_rng(5000000+1000*VSIZES[size]['salt']+seed)
            import vulkan_b4
            res, st = [], dict(trees_dropped=0, rocks_swapped=0, rocks_kept=0)
            for fn, pos, q, scale, color in out_list:
                low = fn.lower()
                X, Z = int(pos[0]), int(pos[2])
                if '/vegetation/trees/' in low and 'dead' not in low and 0 <= Z < keep.shape[0] and 0 <= X < keep.shape[1] \
                        and not keep[Z, X]:
                    st['trees_dropped'] += 1
                    continue
                if fn in rm:
                    if rng.random() < DLC_ROCK_SHARE:
                        fn = rm[fn]
                        st['rocks_swapped'] += 1
                    else:
                        st['rocks_kept'] += 1
                elif vulkan_b4.is_latium_rock(fn):       # B4: no DLC rock of that size -> dropped, not kept white
                    st['rocks_dropped'] = st.get('rocks_dropped', 0)+1
                    continue
                res.append((fn, pos, q, scale, color))
            VSTATE['props'] = st
            print('r4 props', st, flush=True)
            return res
        if N4_ON:     # N4: the K1 coast rocks (OG Latin rocks in the shallow water) are swapped / dropped too
            r3.patch_source(B, 'transfer_props', [("    out += kueste_k1.build_props(d, h)\n",
                                                   "    out += kueste_k1.build_props(d, h)\n    out = R4_PROPS(out)\n")],
                            dict(R4_PROPS=props))
        else:
            r3.patch_source(B, 'transfer_props', [("    out += river_window_props(d, h)\n",
                                                   "    out += river_window_props(d, h)\n    out = R4_PROPS(out)\n")],
                            dict(R4_PROPS=props))
        orig_main = B.main

        def main():
            orig_main()
            rep = B.OUT/'Pruefbericht.json'
            st = json.loads(rep.read_text())
            st['r4_volcanic'] = {k: v for k, v in VSTATE.items() if k != 'keep'}
            st['r4_volcanic'].update(template=VSIZES[size]['template'], version=VERSION)
            rep.write_text(json.dumps(st, indent=2)+'\n', encoding='utf-8')
        B.main = main
        # the OG volcanic M template ships an EMPTY activemapimage.png (0 bytes in dlc01_provinces.rda, the DDS is
        # used): write the generated picture only where the template has one, an empty file like OG otherwise.
        # V11: VS gets an empty activemapimage.png like VM (vs_layout.empty_activemap_png; V11_OFF=1 = old)
        import vs_layout
        r3.patch_source(B.bsv, 'write_art', [(
            "        preview.resize(Image.open(png).size,Image.Resampling.LANCZOS).save(GD/png.name)",
            "        if png.stat().st_size == 0 or (V11_EMPTY_PNG and png.name == 'activemapimage.png'):\n"
            "            native.write(GD/png.name, b'')\n        else:\n"
            "            preview.resize(Image.open(png).size,Image.Resampling.LANCZOS).save(GD/png.name)")],
                        dict(V11_EMPTY_PNG=vs_layout.empty_activemap_png(size)))
        return B
    r3.build_context = build_context


# ================================================================== pool island of the volcanic class
def island_def(size, seed):
    p = VSIZES[size]
    stem = f"roman_island_{p['word']}_gv{seed:03d}"
    isl = {'guid': p['guid0']+seed, 'name': f"roman_volcanic_{p['word']}_g{seed:03d}", 'stem': stem,
           'dir': f'data/sinus_viridis/gen/{stem}', 'region': 'Roman', 'difficulty': 'Normal;Hard',
           'type': p['type'], 'placeholder': p['placeholder'], 'anchor_guid': p['anchor'],
           'mod_id': f'generator-seed-{size.lower()}-{seed:03d}', 'mod_folder': f'[Island] Generator Vulkan {size}-{seed:03d}',
           'version': '4.1.0', 'size': size}
    isl['path'] = isl['dir']+'/'+isl['stem']+'.a7m'
    return isl


def export(size, seed, dest_root):
    import groessen_r3 as r3
    import zusatzinsel as Z
    isl = island_def(size, seed)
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
    word = {'VM': 'mittlere (M)', 'VS': 'kleine (S)'}[size]
    german = (f'Inselgenerator R4, Seed {seed}: eigenstaendige ZUSAETZLICHE {word} VULKANINSEL im Vulkan-Inselpool '
              f'(Prophecies of Ash, GUID {isl["guid"]}, Pfad {isl["dir"]}). Komplett aus dem Seed erzeugt (Makroplan + '
              'OG-Ausschnitte, Vulkan-Materialset, DLC-Felsen). Ersetzt keine Originalinsel. Wird nur auf Vulkan-Plaetzen '
              'der DLC-Karten gezogen.')
    english = (f'Island generator R4, seed {seed}: additional volcanic {size[1]} island in the volcanic random pool '
               f'(Prophecies of Ash, own GUID {isl["guid"]}, own path), generated from the seed alone. Replaces no '
               'original island. Drawn only on Vulcan places of the DLC maps.')
    info = json.loads(Z.island_modinfo(isl, german, english))
    info['ModName'] = Z._languages(f'Generator Vulkan {size}-{seed:03d} - Zusatzinsel (Vulkan-Pool)')
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    if (out/'Inselvorschau.png').exists():
        shutil.copy2(out/'Inselvorschau.png', dest_root/'Inselvorschau.png')
    return mod, isl


# ================================================================== volcanic gate rows
def volcanic_values(a7m, rep):
    import struct
    import rda_writer
    from native_io import db, attributes
    pay = rda_writer.read_rda(Path(a7m).read_bytes())
    render = db.parse(pay['rd3d.data'])
    veg = [b for _, n, b, s in attributes(db.parse(pay['gamedata.data'])) if n == 'VegetationPropSetName']
    veg = veg[0].decode('latin1') if veg else None
    matset, names = None, []
    for _, n, b, s in attributes(render):
        if n == 'MaterialSetFileName':
            matset = b.decode('utf-16le', errors='replace') if len(b) % 2 == 0 and b[1:2] == b'\0' else b.decode('latin1')
        elif n == '32768' and s[-1:] == ('FileNames',):
            names.append(b.decode('utf-16le'))
    ids = np.frombuffer((Path(a7m).parent/'_gamedata'/Path(a7m).stem/'materialmaps/0/matid.dds').read_bytes()[148:], '<u4')
    used = {}
    for k in range(6):
        m = (ids >> (5*k)) & 31
        for a in (5, 19, 30, 16):
            used[a] = used.get(a, 0)+int((m == a).sum())
    v = rep.get('r4_volcanic', {})
    st = v.get('props', {})
    rocks = st.get('rocks_swapped', 0)+st.get('rocks_kept', 0)
    return dict(vegetation_set=veg, vegetation_set_volcanic=bool(veg and 'volcanic' in veg),
                material_set=matset, material_set_volcanic=bool(matset and 'volcanic' in matset.lower()),
                material_old_role_ids=sum(used[a] for a in REMAP), material_volcanic_ids=sum(used[b] for b in REMAP.values()),
                tree_share=round(rep['forest_tiles']/max(1, rep['dry_tiles']), 4),
                dlc_rock_share=round(st.get('rocks_swapped', 0)/max(1, rocks), 3), rock_props=rocks,
                dlc_prop_files=sum('/dlc01/' in n for n in names), trees_dropped=st.get('trees_dropped'))


def volcanic_gate(size, seed, res):
    import groessen_r3 as r3
    out, src, a7m = r3.build_paths(size, seed)
    rep = json.loads((out/'Pruefbericht.json').read_text())
    v = volcanic_values(a7m, rep)
    ogv = og_vulkan()
    build_min = int(.95*min(ogv[n]['buildable'] for n in OG_VOLCANIC[size]))
    rows = dict(
        volcanic_material_set=dict(value=v['material_set_volcanic'], rule=['==', True]),
        volcanic_vegetation_set=dict(value=v['vegetation_set_volcanic'], rule=['==', True]),
        volcanic_old_role_ids=dict(value=v['material_old_role_ids'], rule=['==', 0]),
        volcanic_tree_share=dict(value=v['tree_share'], rule=['<=', TREE_MAX]),
        volcanic_dlc_rock_props=dict(value=v['dlc_prop_files'], rule=['>=', 1]),
        volcanic_buildable_min=dict(value=res.get('values', {}).get('buildable_land_tiles'), rule=['>=', build_min]))
    import vulkan_b4                     # B4 (report b4-vulkan): no Latium rocks, pale volcanic material <= OG + .5
    b4 = vulkan_b4.gate_values(a7m)
    b4.pop('b4_harbour_detail', None)
    v['b4'] = b4
    for k in ('b4_latium_rock_props', 'b4_pale_material_share', 'b4_harbours_unbuildable'):
        if k in b4:
            rows['volcanic_'+k] = dict(value=b4[k], rule=list(vulkan_b4.gate_limits()[k]))
    if N4_ON:
        rows.update(n4_rows(size, seed, a7m, res))
    for r in rows.values():
        val, (op, lim) = r['value'], r['rule']
        r['ok'] = bool(val is not None and (val >= lim if op == '>=' else val <= lim if op == '<=' else val == lim))
    res.setdefault('gates', {}).update(rows)
    res.setdefault('values', {})['volcanic'] = v
    bad = [k for k, r in rows.items() if not r['ok']]
    if bad:
        res['failed'] = list(res.get('failed', []))+bad
        res['passed'] = False
    res['r4'] = VERSION
    import grund_g1
    if grund_g1.dlc_ground(size):
        res['vdlc'] = grund_g1.DLC_VERSION
    res['b4'] = vulkan_b4.VERSION
    return res


# N4 (report n4-dlc-qualitaet): limits from the OG DLC01 islands of the class (work/n4/og-dlc.json).
# F2 river course on the carved stems (fluss_f2.measure_build): OG VM medium_01 wall .189 / par .27 (medium_03 0):
# the Latin limits (wall .20, par .40) hold for the OG DLC rivers -> same score <= 1.  VS rivers are short (OG small_01
# 20-40 tiles): short window (head 6 / mouth 12 tiles, >= 20 tiles), wall <= .20, par <= .47 (OG small_01 .462 on the
# native spline).
# V3 coast (K1 values on the export): foot / shelf / wall into deep water / shallow platform like the OG class.
N4_COAST = {'VM': dict(k1_saum_p50=('>=', 2.0), k1_shelf_p50=('>=', 4.5), k1_wall_deep_share=('<=', .015),
                       k1_shallow12_share=('>=', .29), k1_depth16_p50=('>=', -2.189), k1_saum_lt1_share=('<=', .004)),
            'VS': dict(k1_saum_p50=('>=', 1.5), k1_shelf_p50=('>=', 6.0), k1_wall_deep_share=('<=', .046),
                       k1_shallow12_share=('>=', .394), k1_depth16_p50=('>=', -1.801), k1_saum_lt1_share=('<=', .055))}
N4_COAST_SLACK = dict(k1_saum_p50=0., k1_shelf_p50=0., k1_wall_deep_share=.02, k1_shallow12_share=.05,
                      k1_depth16_p50=.25, k1_saum_lt1_share=.03)   # measurement noise, 1-3 OG islands per class
N4_VS_PAR = .47
N4_MINE_RESERVE = {'VM': 3, 'VS': 3}   # extra OG mine windows for the F1/F3 prune (like konstrukt_a1.F3_MINE_RESERVE)


def n4_rows(size, seed, a7m, res):
    import groessen_r3 as r3
    import fluss_f2
    import kueste_k1
    rows = {}
    sd = r3.seed_dir(size, seed)
    try:
        if size == 'VS':
            hc, riv = fluss_f2.load_native(a7m)
            sea = fluss_f2.sea_of((hc <= 0) & ~riv)
            F = fluss_f2.Field(sea, hc, fluss_f2.massif_of(hc, ~sea))
            st = fluss_f2.build_stems(sd, sea)
            m = [fluss_f2.stem_metrics(p, F, mouth_cut=12., head_cut=6.) for p in st]
            m = [r for r in m if r.get('L', 0) >= 20]
            rows['n4_f2_wall'] = dict(value=round(max((r['wall'] for r in m), default=0.), 3), rule=['<=', fluss_f2.WALL_MAX])
            rows['n4_f2_par'] = dict(value=round(max((r['par'] for r in m), default=0.), 3), rule=['<=', N4_VS_PAR])
        else:
            m = fluss_f2.measure_build(sd, a7m)['rivers']
            rows['n4_f2_score'] = dict(value=round(max((fluss_f2.score(r) for r in m), default=0.), 3), rule=['<=', 1.])
    except Exception as e:              # noqa: BLE001 (a crash fails the row)
        rows['n4_f2_score'] = dict(value=None, rule=['<=', 1.], error=repr(e))
    k = (res.get('values') or {}).get('k1') or {}
    if not all(key in k for key in N4_COAST[size]):
        k = kueste_k1.gate_values(a7m, 'XL')
    for key, (op, lim) in N4_COAST[size].items():
        lim = lim-N4_COAST_SLACK[key] if op == '>=' else lim+N4_COAST_SLACK[key]
        rows['n4_coast_'+key[3:]] = dict(value=k.get(key), rule=[op, round(lim, 3)])
    return rows


# ================================================================== driver
VPAR_ON = os.environ.get('P1_VPAR_OFF', '') != '1'      # P1_VPAR_OFF=1: old serial VS / VM plan search


def par_context(size):
    """P1 worker side of the VS / VM par_ctx: this module's hook and the patched makro_size(size) entered for good,
    then the same accept hook as groessen_r3.run_plan builds in the parent (no outline_check, as serial)."""
    r3 = hook()
    r3.makro_size(size).__enter__()
    return r3.plan_accept(size)


def generate(size, seed, do_export=False):
    if N4_ON:
        os.environ['N4_CLASS'] = size          # N4: F1-F3 DLC limits in every child process of this build
    try:
        return _generate(size, seed, do_export)
    finally:
        if N4_ON:
            os.environ.pop('N4_CLASS', None)


def _generate(size, seed, do_export=False):
    r3 = hook()
    rr = int(os.environ.get('R4_REPAIR_RANKS', '0'))
    if rr:
        # repair run: only the plan ranks not tried in the series (r3.PLAN_RANKS = 3 -> ranks 3 .. rr-1)
        # R4_REPAIR_RANK0 / R4_PLAN_ATTEMPTS (optional): later first rank and a larger plan-search budget (runtime only;
        # makro_v2.generate is deterministic per (seed, attempt), so a larger budget only adds plans, never changes ranks < it)
        if os.environ.get('R4_PLAN_ATTEMPTS'):
            r3.PLAN_ATTEMPTS = int(os.environ['R4_PLAN_ATTEMPTS'])
        if not getattr(r3.generate, '_r4_repair', False):
            r3.patch_source(r3, 'generate', [('for rank in range(ranks):', 'for rank in range(R4_RANK0, ranks):')],
                            dict(R4_RANK0=int(os.environ.get('R4_REPAIR_RANK0', r3.PLAN_RANKS))))
            r3.generate._r4_repair = True
        return r3.generate(size, seed, do_export=do_export, ranks=rr)
    import p6_fast as P6
    import p8_fast as P8
    sd = r3.seed_dir(size, seed)
    if P8.on() and P6.map_mode():
        # P8: map build only (P6_MAP=1, set by karte_r5 for VS / VM) - OG-place fit of every plan rank the budgeted
        # build can use, then the plan predictor, both before any terrain (no gate.json: the island is not built)
        import p5b_fit
        if p5b_fit.map_mode():
            import karte_r5
            rej = p5b_fit.fit_check(size, size, seed, r3.run_plan, P8.v_ranks(size), karte_r5.MAX_OVERHANG)
            if rej is not None:
                rej['p8'] = P8.VERSION
                p5b_fit.write_marker(sd, rej)
                print(rej['reason'], flush=True)
                return dict(seed=seed, size=size, passed=False, failed=[rej['reason']], attempts=[], p5b=rej)
        plan = r3.run_plan(size, seed, 0)
        import p7_fast
        why = P8.v_plan_reject(size, plan) if p7_fast.predict_on() else None
        if why is not None:
            rej = dict(reason=why, cap=P6.cap(size), cls=size, seed=int(seed), attempts=[], p7=p7_fast.PRED_VERSION,
                       p8=P8.VERSION, plan_s=plan.get('seconds'))
            P6.write_marker(sd, rej)
            print(why, flush=True)
            return dict(seed=seed, size=size, passed=False, failed=[why], attempts=[], p6=rej)
    res = r3.generate(size, seed, do_export=do_export)
    if (P8.on() or res.get('error')) and P6.capped(res):   # P8: VS / VM budget used up - P6 marker, no gate.json
        rej = dict(reason=res['failed'][0], cap=res.get('p6_cap'), cls=size, seed=int(seed), attempts=res.get('attempts'),
                   times=res.get('times'), p8=P8.VERSION, **P6.error_fields(res))   # hotfix 0.12.4 (#1): the error
        P6.write_marker(sd, rej)
        print(rej['reason'], flush=True)
        res['p6'] = rej
    return res


def _batch_one(args):
    size, seed = args
    t = time.time()
    try:
        r = generate(size, seed)
        row = dict(size=size, seed=seed, passed=bool(r.get('passed')), failed=r.get('failed'),
                   seconds=round(time.time()-t, 1))
        g = r.get('gates', {})
        for k in ('og_mine_sites', 'og_river_sites', 'buildable_land_tiles', 'dry_tiles_min', 'kontor_bays',
                  'volcanic_tree_share'):
            if k in g:
                row[k] = g[k]['value']
        row['volcanic'] = r.get('values', {}).get('volcanic')
    except Exception as e:                       # noqa: BLE001  (ledger keeps going)
        row = dict(size=size, seed=seed, passed=False, failed=['exception: %r' % e], seconds=round(time.time()-t, 1))
    return row


def batch(jobs_list, jobs, ledger):
    from concurrent.futures import ProcessPoolExecutor
    led = Path(ledger)
    led.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if led.exists():
        for line in led.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r['size'], r['seed']))
    todo = [j for j in jobs_list if j not in done]
    with ProcessPoolExecutor(jobs) as ex:
        for row in ex.map(_batch_one, todo):
            with open(led, 'a') as f:
                f.write(json.dumps(row, default=str)+'\n')
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps(row, default=str), flush=True)


def _seeds(spec):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b)+1))
        else:
            out.append(int(part))
    return out


def main(argv):
    argv = list(argv)                        # r3.main rewrites sys.argv in place
    cmd = argv[1] if len(argv) > 1 else 'help'
    WORK.mkdir(parents=True, exist_ok=True)
    if cmd == '_r3':                         # child: groessen_r3 terrain / build stage of a volcanic class
        import slots_r3b as S3
        stage, size = argv[2], argv[3]
        r3 = hook()
        import generator_v3 as g3
        if stage == '_terrain':
            orig_tc = r3.terrain_context

            def terrain_context(sz):
                orig_tc(sz)
                if VSIZES[sz]['rivers'] == 1:
                    one_river(g3)
                import grund_g1
                if N4_ON and not grund_g1.dlc_ground(sz):  # legacy F3 reserve for post-export pruning
                    S3.SLOT_MIN[sz] = dict(S3.SLOT_MIN[sz], mine=S3.SLOT_MIN[sz]['mine']+N4_MINE_RESERVE[sz])
                S3.install_terrain(sz)
            r3.terrain_context = terrain_context
        elif stage == '_build':
            S3.install_build(size)
            install_volcanic_build(r3, size, int(argv[4]))
        sys.argv = ['groessen_r3.py']+argv[2:]
        r3.main(argv[2:])
    elif cmd == 'og':
        import subprocess
        subprocess.check_call([sys.executable, str(WORK/'og_vulkan.py')])
    elif cmd == 'generate':
        for sd in _seeds(argv[3]):
            r = generate(argv[2], sd, do_export='--export' in argv)
            print(json.dumps(dict(size=argv[2], seed=sd, passed=r.get('passed'), failed=r.get('failed')), default=str))
    elif cmd == 'publish':
        r3 = hook()
        for sd in _seeds(argv[3]):
            print(r3.publish(argv[2], sd))
    elif cmd == 'batch':
        jl = [(sz, sd) for sd in _seeds(argv[3]) for sz in argv[2].split(',')]
        jobs = int(argv[argv.index('--jobs')+1]) if '--jobs' in argv else 3
        led = argv[argv.index('--ledger')+1] if '--ledger' in argv else str(WORK/'batch.jsonl')
        batch(jl, jobs, led)
    elif cmd == 'repair':                    # repair <ledger> <ranks>: failed seeds get plan ranks 3..ranks-1 (as XL)
        led, ranks = argv[2], int(argv[3])
        rows = [json.loads(x) for x in Path(led).read_text().splitlines() if x.strip()]
        jl = [(r['size'], r['seed']) for r in rows if not r['passed']]
        jobs = int(argv[argv.index('--jobs')+1]) if '--jobs' in argv else 3
        out = argv[argv.index('--out')+1] if '--out' in argv else str(WORK/'repair.jsonl')
        os.environ['R4_REPAIR_RANKS'] = str(ranks)       # inherited by the pool workers
        batch(jl, jobs, out)
    elif cmd == 'vtable':                    # report table of all seeds in the ledger (values re-read from the builds)
        r3 = hook()
        led = argv[2] if len(argv) > 2 else str(WORK/'batch.jsonl')
        rows = [json.loads(x) for x in Path(led).read_text().splitlines() if x.strip()]
        out = []
        for r in sorted(rows, key=lambda r: (r['size'], r['seed'])):
            sz, sd = r['size'], r['seed']
            o, src, a7m = r3.build_paths(sz, sd)
            g = json.loads((r3.seed_dir(sz, sd)/'gate.json').read_text()) if (r3.seed_dir(sz, sd)/'gate.json').exists() else {}
            row = dict(size=sz, seed=sd, passed=r['passed'], failed=r.get('failed'))
            if r['passed'] and a7m.exists():
                rep = json.loads((o/'Pruefbericht.json').read_text())
                v = volcanic_values(a7m, rep)
                gv = g.get('values', {})
                row.update(dry=rep['dry_tiles'], build=rep['buildable_land_tiles'], mine=gv.get('og_mine_sites'),
                           river=gv.get('og_river_sites'), kontor=gv.get('kontor_bays'), area1=gv.get('area1_share'),
                           peak=round(rep['terrain_peak_m'], 1), tree=v['tree_share'], veg=v['vegetation_set_volcanic'],
                           matset=v['material_set_volcanic'], old_ids=v['material_old_role_ids'],
                           dlc_rock=v['dlc_rock_share'], rocks=v['rock_props'],
                           seconds=r.get('seconds'), attempts=len(g.get('attempts', [])))
            out.append(row)
            print(json.dumps(row, default=str), flush=True)
        (WORK/'vtable.json').write_text(json.dumps(out, indent=1, default=str))
    elif cmd == 'rockmap':
        print(json.dumps(rock_map(), indent=1))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv)
