"""R3: all Latium island sizes (S, M, L; XL = generator_v3 unchanged) from the seed.

Report: reports/generator/r3-groessen.md.  Call after 'import ogdata' (this module does it), from <WS>:

    python groessen_r3.py og-gates                      per-size OG ranges (work/r3/og-sizes.json -> work/r3/size-gates.json)
    python groessen_r3.py plan M 1-10                   macro plans only (cache work/r3/plans/<size>/)
    python groessen_r3.py generate M 7 [--export]       seed -> plan -> terrain -> build -> gate [-> package]
    python groessen_r3.py batch M 1-10 --jobs 3 --ledger work/r3/batch-M.jsonl
    python groessen_r3.py publish M 7                   package of a passed seed -> 'Generator Seeds/Seed-M-007'
    python groessen_r3.py sheet r3.png                  overview image (all sizes, all built seeds)

How a size is made (same rules as XL, nothing procedural added):
  1. Macro plan: the unchanged makro_v2 attempt at XL scale (outline, bays, massifs, relief, drainage) with
     size-specific parameters, then an ISOTROPIC zoom by f = sqrt(target land / plan land) (heights scaled
     too, so slopes stay XL-like; OG peaks shrink with size the same way) into the size's map window.
     Gate: every makro_v2 metric against the OG islands of THIS size (work/r3/og-sizes.json).
  2. Terrain: generator_v3.terrain + run_v16.detail unchanged on the 512 canvas (island in the top-left N x N
     window for M/S), OG quilt, OG coasts, OG slot sites (count = slots of the size template).  M/S are then
     cropped to N x N (pure slicing - the window starts at 0/0, no coordinate changes).
  3. Build: build_sinus_viridis_16 unchanged, with SIZE = N and an OG island of the size as template
     (its payload, a7minfo, LOD layout, slot objects, river curves, coast lines).  Size literals of the
     exporter are generalised by checked source patches at run time; the shared files stay untouched.
  4. Gate per size + package as own pool island (zusatzinsel, own GUID block, IslandPlaceholderSize of the size).
"""
import sys
import os
import json
import math
import time
import pickle
import shutil
import struct
import inspect
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import ogdata  # noqa: E402  (path setup: native_io, scipy)
import numpy as np  # noqa: E402
from scipy.ndimage import (distance_transform_edt as edt, map_coordinates, maximum_filter,  # noqa: E402
                           label)

WORK = BASE/'work/r3'
SEEDS_OUT = BASE/'Generator Seeds'
OG_SIZES = WORK/'og-sizes.json'
TPL_ROOT = WORK/'tpl/data/base/provinces/roman/islands/pool'
XL_STEM = 'roman_island_extralarge_04'     # internal build stem (renamed on export, like XL)
VERSION = 'r3.2'
# R2b fix: M plan version m2 - peak / massif_frac / river length of the zerklueftet M plans are drawn so that they
# land in the OG M range after the zoom (gate limits unchanged).  New seed -> island mapping for M only: plan cache
# key plan_version('M') and mod version '3.2.0' (S/L/VM/VS and Stadtkern-M keep VERSION and '3.1.0')
M_PLAN = 'm2'
M_ZOOM = dict(peak=.96, massif_frac=.72)
M2 = dict(land_from=.55, zone=(.40, .50), peak=(.25, .25), massif_frac=(.2, .35))     # median zoomed metric / (drawn value x f) resp. drawn value (R2b diag)


def plan_version(size):
    return VERSION+'-'+M_PLAN if size == 'M' else VERSION


def _stadtkern_on():
    sk = sys.modules.get('stadtkern_r3b')
    return bool(sk is not None and getattr(sk, 'R3B', {}).get('on'))

# Asset fields per size: exactly as the OG RandomIsland assets of that size (game assets.xml, work/r3/slotcounts.json)
SIZES = {
    'S': dict(N=256, template='roman_island_small_06', word='small', placeholder=None, type='Normal',
              anchor=42366, anchor_name='roman_small07', guid0=1947906000, harbours=2, rivers=0, salt=1,
              pool_size='Small'),
    'M': dict(N=320, template='roman_island_medium_01', word='medium', placeholder='Medium', type='Normal',
              anchor=77691, anchor_name='roman_medium08', guid0=1947905000, harbours=3, rivers=2, salt=2,
              pool_size='Medium'),
    'L': dict(N=512, template='roman_island_large_01', word='large', placeholder='Large', type='Normal;Starter',
              anchor=82146, anchor_name='roman_large09', guid0=1947904000, harbours=4, rivers=3, salt=3,
              pool_size='Large'),
}
CLS = {'small': 'S', 'medium': 'M', 'large': 'L', 'extralarge': 'XL'}


def size_of(name):
    return CLS[name.split('_')[2]]



# ================================================================== checked run-time source patches
def patch_source(module, name, edits, extra=None):
    """Re-define module.<name> from its own source with exact text edits (each must occur exactly once).
    The shared file stays untouched; returns the original object (for restoring)."""
    import textwrap
    orig = getattr(module, name)
    src = textwrap.dedent(inspect.getsource(orig))
    for old, new in edits:
        n = src.count(old)
        assert n == 1, (module.__name__, name, old, n)
        src = src.replace(old, new)
    g = module.__dict__
    if extra:
        g.update(extra)
    exec(compile(src, f'<r3 patch {module.__name__}.{name}>', 'exec'), g)
    return orig


# ================================================================== OG statistics per size
ONE_SIDED_HI = {'tight', 'plain_slope', 'foot_slope'}
LOWER_ONLY = {'mines', 'river_slots'}
NOT_GATED = {'mine_spacing_min', 'mine_coast_min', 'harbour_bays', 'harbours', 'name', 'map', 'n', 'slot_obj',
             'river_curve_len', 'mine_slots', 'river_slots_obj', 'river_tiles', 'river_curves', 'dry', 'area1_frac',
             'a8193_dry', 'buildable', 'build_ratio', 'plain_grade_p50', 'plain_grade_p90', 'plain_steep_share',
             'wall_share', 'peak_m', 'land_blocked', 'open_sea_blocked', 'land_in_ocean', 'ocean_free_share'}
RIVER_KEYS = ('rivers', 'sinuosity', 'river_len', 'river_longest', 'width_p50', 'width_p90', 'to_sea',
              'src_at_mountain', 'src_h50', 'river_slots', 'rslot_line_d50')


def og_by_size():
    d = json.loads(OG_SIZES.read_text())
    out = {}
    for n, m in d.items():
        out.setdefault(size_of(n), {})[n] = m
    return out


def og_range(size, key):
    v = [m[key] for m in og_by_size()[size].values()]
    return float(min(v)), float(max(v))


# Gated per size (task: area, outline statistics, harbours, mountains, rivers, building land); all other makro_v2
# metrics are measured and reported only - with 7-8 OG islands per size their min..max of ~38 metrics together
# accepted almost no plan (first test: 0 of ~30 attempts per size)
GATED = ('land', 'convexity', 'straight', 'concave', 'ellipse_iou', 'elong',      # area + outline
         'zone_frac', 'massifs', 'massif_frac', 'peak',                           # mountains / unbuildable rim
         'build_frac',                                                             # building land (plan)
         'rivers', 'river_len',                                                    # rivers (not S)
         'mines')                                                                  # mine candidates >= OG minimum


def plan_gates(size):
    """Zoomed plan against the OG islands of the size (min..max of the same makro_v2 metric, report 2)."""
    og = og_by_size()[size]
    G = {}
    for k in GATED:
        vals = [m[k] for m in og.values()]
        G[k] = [float(min(vals)), float(max(vals))]
    G['mines'][1] = 999.
    if SIZES[size]['rivers'] == 0:               # no river is the OG norm for S (5 of 7): river metrics not gated
        G.pop('rivers'), G.pop('river_len')
    else:                                        # M/L keep rivers: at least one (OG M07 has none)
        G['rivers'][0] = max(1., G['rivers'][0])
        G['river_len'][0] = min(m['river_len'] for m in og.values() if m['river_len'] > 0)
    return G


def size_targets(size):
    og = og_by_size()[size]
    land = [m['land'] for m in og.values()]
    build = [m['buildable'] for m in og.values()]
    dry = [m['dry'] for m in og.values()]
    return dict(land=(min(land), max(land)), build_min=int(.95*min(build)), dry=(min(dry), max(dry)),
                build=(min(build), max(build)))


# ================================================================== macro plan (zoom of an XL-scale attempt)
def _virtual_gates(size):
    """Gates of the XL-scale attempt itself: only the outline shape (land in the XL range = virtual scale) and the
    bay count; everything else is gated after the zoom against the OG islands of the size."""
    import makro_v2 as mk
    og = og_by_size()[size]
    G = {}
    for k in SCALE_FREE:
        v = [m[k] for m in og.values()]
        G[k] = [float(min(v)), float(max(v))]
    h = SIZES[size]['harbours']
    G['harbours'] = [h, h]
    return G


_ORIG = {}
SCALE_FREE = ('convexity', 'concave', 'ellipse_iou', 'radial_cv', 'elong')   # outline metrics independent of the zoom


def _params(size):
    import makro_v2 as mk
    og = og_by_size()[size]
    tl = size_targets(size)['land']

    def params(rng):
        P = _ORIG['params'](rng)
        m2 = size == 'M' and not _stadtkern_on()          # R2b fix: zerklueftet M plan version m2 (M_PLAN)
        lo = M2['land_from'] if m2 else TARGET_FROM[size]
        P['target_land'] = float(rng.uniform(tl[0]+lo*(tl[1]-tl[0]), tl[1]-.05*(tl[1]-tl[0])))
        f = math.sqrt(P['target_land']/P['area'])
        P['n_massifs'] = int(rng.choice([max(1, m['massifs']) for m in og.values()]))
        mf = sorted(m['massif_frac'] for m in og.values() if m['massif_frac'] > 0)
        P['massif_frac'] = float(rng.uniform(max(.06, mf[0]), max(.08, mf[-1]*.9)))
        zf = sorted(m['zone_frac'] for m in og.values())
        P['zone_frac'] = float(rng.uniform(zf[0], zf[len(zf)//2]))     # lower half: the OG coast band adds rim
        if m2:
            P['zone_frac'] = float(rng.uniform(*M2['zone']))
        rl = sorted(m['river_len'] for m in og.values() if m['river_len'] > 0) or [100.]
        P['river_len'] = float(rng.uniform(rl[0], rl[-1]))/f
        ts = sorted(int(m['to_sea']) for m in og.values() if m['to_sea'] > 0) or [1]
        P['n_mouths'] = int(rng.choice(ts))
        w50 = sorted(m['width_p50'] for m in og.values() if m['width_p50'] > 0) or [5.]
        w90 = sorted(m['width_p90'] for m in og.values() if m['width_p90'] > 0) or [8.]
        P['wmin'] = float(rng.uniform(.75, .9))*float(np.median(w50))
        P['wmax'] = float(rng.uniform(.95, 1.1))*float(np.median(w90))
        P['plain_top'] = P['plain_top']/math.sqrt(f)       # the zoom scales heights by f: keep OG-like plain heights
        if m2:                                             # aim at the OG M range after the zoom
            lo, hi = og_range(size, 'peak')
            a, b = M2['peak']
            P['peak'] = float(rng.uniform(lo+a*(hi-lo), hi-b*(hi-lo)))/f/M_ZOOM['peak']
            lo, hi = og_range(size, 'massif_frac')
            a, b = M2['massif_frac']
            P['massif_frac'] = float(rng.uniform(lo+a*(hi-lo), hi-b*(hi-lo)))/M_ZOOM['massif_frac']
            P['river_len'] = float(rng.uniform(rl[0], float(np.median(rl))))/f
        return P
    return params


def _harbour_bays_of(size):
    h = SIZES[size]['harbours']

    def hb(land, rng, want=None):
        return _ORIG['harbour_bays_of'](land, rng, want=h)
    return hb


class makro_size:
    """Context: makro_v2 with the size's parameters and virtual gates (restored on exit)."""
    def __init__(self, size):
        self.size = size

    def __enter__(self):
        import makro_v2 as mk
        for k in ('gates', 'params', 'harbour_bays_of', 'attempt'):
            _ORIG.setdefault(k, getattr(mk, k))
        patch_source(mk, 'attempt', [('not 3 <= len(bays) <= 4', 'len(bays) != R3_BAYS'),
                                      ('{g: G[g] for g in COAST_KEYS}', '{g: G[g] for g in COAST_KEYS if g in G}')],
                     extra={'R3_BAYS': SIZES[self.size]['harbours']})
        mk.gates = lambda: _virtual_gates(self.size)
        mk.params = _params(self.size)
        mk.harbour_bays_of = _harbour_bays_of(self.size)
        return self

    def __exit__(self, *a):
        import makro_v2 as mk
        for k in ('gates', 'params', 'harbour_bays_of', 'attempt'):
            setattr(mk, k, _ORIG[k])


def _zoom_grid(land0, target_land, size, f=None):
    """Sample grid of zoom (R2b: shared with the early outline check)."""
    N = 512
    Nw = SIZES[size]['N']
    zz, xx = np.nonzero(land0)
    pc = np.array([(xx.min()+xx.max()+1)/2, (zz.min()+zz.max()+1)/2])     # bbox centre (x, z) -> window centre
    ext = max(xx.max()+1-xx.min(), zz.max()+1-zz.min())
    f_fit = (Nw-2*MIN_MARGIN[size]-2)/ext
    if f is None:
        f = min(math.sqrt(target_land/land0.sum()), f_fit)
    cd = Nw/2
    Z, X = np.meshgrid((np.arange(N)+.5-cd)/f+pc[1]-.5, (np.arange(N)+.5-cd)/f+pc[0]-.5, indexing='ij')
    return f, pc, cd, Z, X


def _zoom_land_fix(land):
    import makro_v2 as mk
    return mk.binary_fill_holes(mk.main_component(land))


def zoom_land(land0, target_land, size):
    """R2b: only the land mask of zoom(plan, size) - same grid, same resampling, same clean-up."""
    _, _, _, Z, X = _zoom_grid(land0, target_land, size)
    z = map_coordinates(np.asarray(land0.astype(np.float32), np.float32), [Z, X], order=1, mode='constant', cval=0.)
    return _zoom_land_fix(z > .5)


def outline_check(size, G):
    """R2b: the outline-only part of plan_accept(size), evaluated by makro_v2.attempt right after the outline.
    accept rejects a plan whose zoomed land breaks the margin or an outline gate (land, convexity, straight,
    concave, ellipse_iou, elong) - the zoomed land depends only on the outline and P['target_land'], so the
    same functions give the same values here.  It only rejects what accept would reject: same plan chosen."""
    import makro_v2 as mk
    keys = [k for k in mk.COAST_KEYS if k in G]
    Nw = SIZES[size]['N']

    def check(land, bays, P):
        zl = zoom_land(land, P['target_land'], size)
        zz, xx = np.nonzero(zl)
        mg = int(min(zz.min(), xx.min(), Nw-1-zz.max(), Nw-1-xx.max()))
        if mg < MIN_MARGIN[size]-1:
            return 'margin %d' % mg
        if len(bays) != SIZES[size]['harbours']:
            return '%d bays' % len(bays)
        cm, _ = mk.coast_metrics(zl)
        bad = [k for k in keys if not G[k][0]-1e-9 <= cm[k] <= G[k][1]+1e-9]
        return 'size gate: '+','.join(bad) if bad else None
    return check


def zoom(plan, size, f=None):
    """Isotropic zoom of a virtual (XL-scale, centred) plan by f into the size window (M/S: top-left N x N of the
    512 canvas, L: centred).  Heights (and river water levels) scale with f: slopes stay as planned."""
    import makro_v2 as mk
    N = 512
    Nw = SIZES[size]['N']
    land0 = plan['land']
    f, pc, cd, Z, X = _zoom_grid(land0, plan['P']['target_land'], size, f)
    rs = lambda a, o=1: map_coordinates(np.asarray(a, np.float32), [Z, X], order=o, mode='constant', cval=0.)
    out = dict(plan)
    for k in ('land', 'zone', 'massif', 'river'):
        out[k] = rs(plan[k].astype(np.float32)) > .5
    out['land'] = _zoom_land_fix(out['land'])
    for k in ('zone', 'massif', 'river'):
        out[k] &= out['land']
    H = rs(plan['H'])*f
    out['H'] = np.where(out['land'], np.maximum(H, .3*f), np.maximum(-1-.35*edt(~out['land']), -12)).astype(np.float32)
    A = lambda p: cd+f*(np.asarray(p, float)-pc)
    out['lines'] = [np.c_[A(L[:, :2]), L[:, 2]*f, L[:, 3]] for L in plan['lines']]
    out['bays'] = [dict(b, c=A(b['c']), r=b['r']*f, depth=b.get('depth', 0)*f) for b in plan['bays']]
    out['beaches'] = [(b['c'].copy(), b['n'].copy()) for b in out['bays']]
    out['mines'] = [(*A(m[:2]), m[2]) for m in plan['mines']]
    out['rslots'] = [(*A(m[:2]), m[2]) for m in plan['rslots']]
    out['harbours'] = [(*A(m[:2]), m[2]) for m in plan['harbours']]
    gz, gx = np.gradient(out['H'])
    out['slope'] = np.hypot(gx, gz).astype(np.float32)
    out['build'] = out['land'] & ~out['zone'] & (out['slope'] <= .24)
    out['zoom'] = round(float(f), 4)
    out['size'] = size
    out['window'] = Nw
    out.pop('acc', None)
    return out


def plan_metrics(zp, size):
    import makro_v2 as mk
    lines = [] if SIZES[size]['rivers'] == 0 else zp['lines']
    rivs = [] if SIZES[size]['rivers'] == 0 else zp['rslots']
    m = mk.all_metrics(dict(th=zp['H'].astype(np.float64), land=zp['land'], zone=zp['zone'],
                            slope=zp['slope'].astype(np.float64), lines=lines, mines=zp['mines'], rivslots=rivs,
                            river=zp['river'] if lines else np.zeros_like(zp['land'])), zp['harbours'])
    return m


def plan_margin(zp):
    zz, xx = np.nonzero(zp['land'])
    Nw = zp['window']
    return int(min(zz.min(), xx.min(), Nw-1-zz.max(), Nw-1-xx.max()))


PLAN_PLAIN_RATIO = 43000/36000     # R2 (XL): plan plain >= 43000 <-> final building land >= 36000
# R3: the absolute-width OG coast band (cliff plateau, bay flanks) costs small islands a larger share of their plain:
# final building land / plan plain measured S .63, M .70, L .84 (seed 1 each) -> plan plain needed per size
PLAN_RATIO = {'S': 1.6, 'M': 1.45, 'L': 1.2}
TARGET_FROM = {'S': .4, 'M': .3, 'L': .1}     # target land drawn from this fraction of the OG range upwards
MIN_MARGIN = {'S': 16, 'M': 12, 'L': 56}   # B2: L 16 -> 56 (land <= 400 for the 432 ActiveMapRect, raender_b2);      # OG margins to the map edge: S 9-36, M 6-42 (median 12), L 10-76


def plan_accept(size):
    G = plan_gates(size)
    t = size_targets(size)

    def accept(plan):
        zp = zoom(plan, size)
        if plan_margin(zp) < MIN_MARGIN[size]-1:
            return 'margin %d' % plan_margin(zp)
        if len(zp['bays']) != SIZES[size]['harbours']:
            return '%d bays' % len(zp['bays'])
        m = plan_metrics(zp, size)
        bad = [k for k, (lo, hi) in G.items() if k in m and not lo-1e-9 <= m[k] <= hi+1e-9]
        plan['r3_metrics'] = m
        if bad:
            return 'size gate: '+','.join(bad)
        pp = int(zp['build'].sum())
        plan['r3_plain'] = pp
        need = int(t['build_min']*PLAN_RATIO[size])
        if pp < need:
            return 'plain %d < %d' % (pp, need)
        return None
    if _own_par(size):                    # R2b: own sizes only (a patched size context keeps the late check)
        accept.outline_check = outline_check(size, G)
    return accept


def makro_seed(size, seed):
    """Own random streams per size (the XL plan of the same seed is a different island)."""
    return 1000000*SIZES[size]['salt']+seed


PLAN_ATTEMPTS = 600


def plan_dir(size):
    return WORK/'plans'/size


R2B_SIZES = ('S', 'M', 'L')
_MAKRO_SIZE_ENTER = makro_size.__enter__


def _own_par(size):
    return size in R2B_SIZES and makro_size.__enter__ is _MAKRO_SIZE_ENTER


def par_ctx(size):
    """R2b: context of the parallel plan search (makro_v2.generate ctx) - only for the own sizes with the
    unpatched makro_size; a caller that patched the size context (e.g. vulkan_r4) keeps the serial search unless it
    replaces par_ctx with its own worker context (P1: vulkan_r4.par_context for VS / VM)."""
    if _own_par(size):
        return ('groessen_r3', 'par_context', (size,))
    return None


def par_context(size):
    """Worker side of par_ctx: enter makro_size(size) for good and return the accept hook (as run_plan)."""
    makro_size(size).__enter__()
    return plan_accept(size)


def run_plan(size, seed, rank=0):
    """Accepted virtual plan of rank `rank` (cache work/r3/plans/<size>/seed-<n>[-r<k>].pkl) -> zoomed plan."""
    import makro_v2 as mk
    d = plan_dir(size)
    d.mkdir(parents=True, exist_ok=True)
    f = d/(f'seed-{seed}.pkl' if rank == 0 else f'seed-{seed}-r{rank}.pkl')
    if f.exists():
        o = pickle.loads(f.read_bytes())
        if o.get('r3') == plan_version(size):
            return o
    t0 = time.time()
    start, log = 0, []
    if rank > 0:
        prev = run_plan(size, seed, rank-1)
        start, log = prev['attempt']+1, list(prev.get('attempt_log', []))
    with makro_size(size):
        o = mk.generate(makro_seed(size, seed), PLAN_ATTEMPTS, accept=plan_accept(size),
                        need_bays=SIZES[size]['harbours'], start=start, log=log, ctx=par_ctx(size))
    o = {k: o[k] for k in mk.KEEP+('r3_plain', 'r3_metrics') if k in o}
    z = zoom(o, size)
    z.update(r3=plan_version(size), rank=rank, seconds=round(time.time()-t0, 1), virtual_attempt=o['attempt'],
             seed_size=seed, makro_seed=makro_seed(size, seed))
    z['metrics'] = plan_metrics(z, size) if not o.get('gate_fail') else o.get('r3_metrics')
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(pickle.dumps(z))
    tmp.replace(f)
    return z


def plan_cli(size, seeds):
    for s in seeds:
        t = time.time()
        z = run_plan(size, s)
        print(size, s, 'attempt', z['attempt'], 'fail', z.get('gate_fail'), 'zoom', z['zoom'], 'land',
              int(z['land'].sum()), 'plain', int(z['build'].sum()), 'margin', plan_margin(z),
              'lines', len(z['lines']), round(time.time()-t, 1), 's', flush=True)


# ================================================================== template of a size (OG island, read-only copy)
def template_paths(size):
    t = SIZES[size]['template']
    d = TPL_ROOT/t
    return dict(stem=t, dir=d, a7m=d/(t+'.a7m'), a7me=d/(t+'.a7me'), a7minfo=d/(t+'.a7minfo'), gd=d/'_gamedata'/t)


def template_slots(size):
    """Slot objects of the size template (a7minfo RandomSlotObjects): {asset guid: count}, river / mine totals."""
    from native_io import db, attributes
    meta = db.parse(template_paths(size)['a7minfo'].read_bytes())
    cnt, cur = {}, None
    for _, n, b, sc in attributes(meta):
        if sc == ('ObjectMetaInfo', 'RandomSlotObjects') and n.isdigit():
            cur = int.from_bytes(b, 'little')
        elif n == 'ObjectId' and 'RandomSlotObjects' in sc and cur is not None:
            cnt[cur] = cnt.get(cur, 0)+1
    river = cnt.get(2969, 0)+cnt.get(38471, 0)
    mine = cnt.get(2882, 0)+cnt.get(37926, 0)
    return dict(by_guid=cnt, river=river, mine=mine)


def levels(size):
    gd = template_paths(size)['gd']
    return {k: len([p for p in (gd/k).iterdir() if p.is_dir()]) for k in ('meshes', 'normalmaps', 'tintmaps')}


# ================================================================== terrain stage (child process)
def crop_terrain(d, N):
    """Terrain pickle of the 512 canvas -> N x N window at the origin (every grid is a k*512 or k*512+1 raster)."""
    def crop(a):
        if isinstance(a, np.ndarray) and a.ndim >= 2 and a.shape[0] == a.shape[1]:
            n = a.shape[0]
            if n % 512 == 0:
                k = n//512
                return a[:k*N, :k*N].copy()
            if (n-1) % 512 == 0:
                k = (n-1)//512
                return a[:k*N+1, :k*N+1].copy()
        if isinstance(a, dict):
            return {kk: crop(v) for kk, v in a.items()}
        return a
    land = d['h'][1::2, 1::2] > 0
    assert not land[N:, :].any() and not land[:, N:].any(), 'island outside the window'
    out = {}
    for k, v in d.items():
        if k == 'og_site_patch':
            idx = v['idx'].astype(np.int64)
            z, x = idx//512, idx % 512
            keep = (z < N) & (x < N)
            out[k] = {kk: (vv[keep] if len(vv) == len(idx) else vv) for kk, vv in v.items()}
            out[k]['idx'] = (z*N+x)[keep].astype(v['idx'].dtype)
        else:
            out[k] = crop(v)
    return out


def terrain_context(size):
    import makro_v2 as mk
    import generator_v3 as g3
    import slots_v112 as S112
    mk.run_seed = lambda seed, rank=0: run_plan(size, seed, rank)
    g3.scale_plan = lambda plan: dict(plan, scale=plan['zoom'])
    if SIZES[size]['rivers'] >= 3:
        orig_choose = g3.choose_rivers

        def choose(plan):
            """generator_v3 pair + the next river with the most slot-usable length (an own sea-mouth river or a
            tributary of a kept river) - OG L has 3-9 river curves, the L template 5 River objects."""
            keep, parents, usable = orig_choose(plan)
            lines = plan['lines']
            par = g3._parents(lines)
            dc = edt(plan['land'])
            while len(keep) < SIZES[size]['rivers']:
                best = None
                import fluss_f1                    # F1: no tributary (second spring), no low plan spring
                for c in range(len(lines)):
                    if c in keep or (par[c] is not None and par[c] not in keep):
                        continue
                    if fluss_f1.ON and (par[c] is not None or not fluss_f1.plan_good(plan, lines[c])):
                        continue
                    u = g3._usable(lines[c], dc, 26 if par[c] is None else 14)
                    if best is None or u > best[0]:
                        best = (u, c)
                if best is None or best[0] < 30:
                    break
                c = best[1]
                keep = keep+[c]
                parents = parents+[None if par[c] is None else keep.index(par[c])]
                usable += best[0]
            return keep, parents, usable
        g3.choose_rivers = choose
    if SIZES[size]['rivers'] == 0:
        g3.choose_rivers = lambda plan: ([], [], 0.)
        orig_carve = g3.carve_lines

        def carve(out, paths, widths, parents, mouth_level=0.):
            if paths:
                return orig_carve(out, paths, widths, parents, mouth_level)
            out['river_dist'] = np.full(out['h'].shape, 99.)
            out['river_paths'] = []
            return out
        g3.carve_lines = carve
        import optik_r1
        orig_fin = optik_r1.finish_rivers
        optik_r1.finish_rivers = lambda out, seed: orig_fin(out, seed) if out['river_paths'] else dict(rivers=0)
        patch_source(g3, 'fill_dropped', [(
            "kd, kw, _ = mk.rasterize_lines([plan['lines'][i] for i in keep], 80.)",
            "kd, kw, _ = mk.rasterize_lines([plan['lines'][i] for i in keep], 80.) if keep else "
            "(np.full(H.shape, 80.), np.zeros(H.shape), None)")])
    ts = template_slots(size)
    orig_tr = S112.transplant
    S112.transplant = lambda out, rng, n_river=None, n_mine=None: orig_tr(out, rng, ts['river'], ts['mine'])


def terrain_cli(size, seed, variant, rank, out_pkl):
    sys.argv = ['run_v16.py', str(seed), '--variant', str(variant), '--plan', str(rank), '--out', str(out_pkl)]
    terrain_context(size)
    import run_v16
    run_v16.main(size)
    N = SIZES[size]['N']
    d = pickle.loads(Path(out_pkl).read_bytes())
    d['r3'] = dict(size=size, window=N, template=SIZES[size]['template'], slots=template_slots(size))
    if N < 512:
        d = crop_terrain(d, N)
    Path(out_pkl).write_bytes(pickle.dumps(d))
    print('r3 terrain', size, seed, 'window', N, 'land', int((d['h'][1::2, 1::2] > 0).sum()), flush=True)


# ================================================================== build stage (child process)
def build_context(size, seed, pkl, out):
    """build_sinus_viridis_16 with SIZE = N and the OG island of the size as template."""
    N = SIZES[size]['N']
    tp = template_paths(size)
    lv = levels(size)
    sys.argv = ['build_sinus_viridis_16.py', str(seed), 'g3', '--pkl', str(pkl), '--out', str(out)]
    import rda_writer
    from native_io import db
    import generate_sinus_viridis as native
    native.SIZE = N
    import build_sinus_viridis as bsv
    bsv.SIZE = N
    ref = WORK/'ref'/size
    ref.mkdir(parents=True, exist_ok=True)
    if not (ref/(XL_STEM+'.a7me')).exists():
        tmp = ref/(XL_STEM+'.a7me.%d' % os.getpid())   # S1: atomic (an early build of the next variant may start
        shutil.copy2(tp['a7me'], tmp)                    # at the same time and must not read a half copy)
        os.replace(tmp, ref/(XL_STEM+'.a7me'))
    bsv.REFERENCE, bsv.ASSETS, bsv.META_SCHEMA = ref, tp['gd'], tp['a7minfo']
    import build_sinus_viridis_15 as b15
    b15.SIZE = N
    import objects_v19 as O19
    import objects_v110 as O110
    import objects_v111 as O111
    import slots_v112 as S112
    import terrain_v14 as T14
    import ground_v19
    O19.SIZE = O110.SIZE = O111.SIZE = T14.SIZE = N
    S112.N = N
    pay = rda_writer.read_rda(tp['a7m'].read_bytes())
    native.parse_payloads = lambda: (db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data']))
    extra = dict(R3_MESH_LEVELS=lv['meshes'], R3_NORMAL_LEVELS=lv['normalmaps'], R3_TINT_LEVELS=lv['tintmaps'])
    patch_source(native, 'export_meshes', [
        ('for lvl in range(10):', 'for lvl in range(R3_MESH_LEVELS):'),
        ('chunks = max(1, SIZE // (32 * span))', 'chunks = max(1, -(-SIZE // (32 * span)))')], extra)
    patch_source(native, 'export_pages', [
        ('for lvl in range(6):', 'for lvl in range(R3_NORMAL_LEVELS):'),
        ('for row in range(SIZE // span):', 'for row in range(-(-SIZE // span)):'),
        ('for col in range(SIZE // span):', 'for col in range(-(-SIZE // span)):')], extra)
    patch_source(ground_v19, 'write_tints', [
        ('for lvl in range(6):', 'for lvl in range(R3_TINT_LEVELS):'),
        ('for row in range(SIZE//span):', 'for row in range(-(-SIZE//span)):'),
        ('for col in range(SIZE//span):', 'for col in range(-(-SIZE//span)):'),
        ('return dds(img.resize((512, 512), Image.Resampling.LANCZOS))[128:]',
         'return dds(img.resize((SIZE, SIZE), Image.Resampling.LANCZOS))[128:]')], extra)
    patch_source(O110, 'author_objects', [
        ('curves = [c[:, [0, 2, 1]] for c in (main, branch) if c is not None]',
         'curves = [c[:, [0, 2, 1]] for c in (R3_ALL_PATHS or [x for x in (main, branch) if x is not None])]')], dict(R3_ALL_PATHS=[]))
    import island_v16 as iv
    iv.N = N                                   # ground_v19.quilt_tint takes the tile grid size from island_v16
    patch_source(b15, 'harbour_paths', [('assert len(results) >= 3, [len(p) for p, _ in results]',
                                         'assert len(results) >= min(3, R3_HARBOURS), [len(p) for p, _ in results]')],
                 dict(R3_HARBOURS=SIZES[size]['harbours']))
    if SIZES[size]['rivers'] == 0:                # template without river slots (S06): no 2969 list to convert
        patch_source(O110, 'make_fixed', [(
            "    lo, hi = lists[RIVER_ASSET]\n    k, tag, _ = meta.nodes[lo-1]\n"
            "    meta.nodes[lo-1] = (k, tag, struct.pack('<I', FIXED[RIVER_ASSET]))",
            "    if RIVER_ASSET in lists:\n        lo, hi = lists[RIVER_ASSET]\n        k, tag, _ = meta.nodes[lo-1]\n"
            "        meta.nodes[lo-1] = (k, tag, struct.pack('<I', FIXED[RIVER_ASSET]))")])
    import build_sinus_viridis_16 as B
    assert B.SIZE == N, (B.SIZE, N)
    # river curves of the template may sit in both AreaManagerData blobs (L01): hand them out in object order
    # (the order author_objects kept the River objects in) instead of all curves in the first blob
    patch_source(B, 'rebuild_rivers', [
        ('rng = np.random.default_rng(SEED+11)', 'rng = np.random.default_rng(SEED+11); R3_K[0] = 0'),
        ('assert len(found) == len(curves), (len(found), len(curves))',
         'r3_mine = curves[R3_K[0]:R3_K[0]+len(found)]; R3_K[0] += len(found); assert len(r3_mine) == len(found), (len(found), len(curves))'),
        ('zip(found, curves)', 'zip(found, r3_mine)'),
        ('        return [len(c[0]) for c in curves]',
         '        if R3_K[0] >= len(curves):\n            return [len(c[0]) for c in curves]')], dict(R3_K=[0]))
    patch_source(B, 'load', [
        ("    paths = d['river_paths']", "    paths = d['river_paths']; O110.R3_ALL_PATHS[:] = list(paths)   # all rivers (L: 3)"),
        ('np.mgrid[:1025, :1025]', 'np.mgrid[:2*SIZE+1, :2*SIZE+1]')])
    return B


def build_cli(size, seed, pkl, out):
    B = build_context(size, seed, pkl, out)
    B.main()


# ================================================================== export: own pool island of the size (Generator 1 rules)
def seed_dir(size, seed):
    return WORK/size/f's{seed:03d}'


def build_paths(size, seed):
    out = seed_dir(size, seed)/'build'
    src = out/'[Map] Sinus Viridis (TAMPER)'/'data/sinus_viridis/vg3'/XL_STEM
    return out, src, src/(XL_STEM+'.a7m')


def mod_version(size, seed):
    """R2b fix: '3.2.0' marks the M plan version m2 (zerklueftet M seeds); Stadtkern-M keeps its r3b plan."""
    if size == 'M':
        import stadtkern_r3b as SK
        if SK.island_type(size, seed) != 'stadtkern':
            return '3.2.0'
    return '3.1.0'


def island_def(size, seed):
    p = SIZES[size]
    stem = f"roman_island_{p['word']}_g{seed:03d}"           # TAMPER derives the size from the stem word
    isl = {'guid': p['guid0']+seed, 'name': f"roman_{p['word']}_g{seed:03d}", 'stem': stem,
           'dir': f'data/sinus_viridis/gen/{stem}', 'region': 'Roman', 'difficulty': 'Normal;Hard',
           'type': p['type'], 'placeholder': p['placeholder'], 'anchor_guid': p['anchor'],
           'mod_id': f'generator-seed-{size.lower()}-{seed:03d}', 'mod_folder': f'[Island] Generator Seed {size}-{seed:03d}',
           'version': mod_version(size, seed), 'size': size}
    isl['path'] = isl['dir']+'/'+isl['stem']+'.a7m'
    return isl


def random_island_asset(isl):
    """Same fields as the OG RandomIsland assets of the size; S omits IslandPlaceholderSize like roman_small01-07
    (default Small, properties.xml)."""
    ph = (f"\n          <IslandPlaceholderSize>{isl['placeholder']}</IslandPlaceholderSize>" if isl['placeholder'] else '')
    return f"""<Asset>
      <Template>RandomIsland</Template>
      <Values>
        <Standard>
          <GUID>{isl['guid']}</GUID>
          <Name>{isl['name']}</Name>
        </Standard>
        <RandomIsland>
          <FilePath>{isl['path']}</FilePath>
          <IslandRegion>{isl['region']}</IslandRegion>
          <IslandDifficulty>{isl['difficulty']}</IslandDifficulty>
          <IslandType>{isl['type']}</IslandType>{ph}
        </RandomIsland>
      </Values>
    </Asset>"""


def assets_xml(isl):
    p = SIZES[isl['size']]
    return f"""<ModOps>
  <!-- Additional {isl['size']} pool island (does not replace any original island). Inserted directly after the original
       RandomIsland asset {p['anchor']} ({p['anchor_name']}), i.e. into the same group as the OG {isl['size']} islands.
       The anchor asset itself is not modified. -->
  <ModOp Type="addNextSibling" GUID="{p['anchor']}">
    {random_island_asset(isl)}
  </ModOp>
</ModOps>
"""


def simulate_pool(isl, mod_assets_xml):
    """Apply the ModOp offline to the real assets.xml (read-only copy) and list the Latium pool of the size."""
    import re
    import xml.etree.ElementTree as ET
    import zusatzinsel as Z
    game = Z.game_assets()
    root = ET.parse(game).getroot()
    before = Z._pool(root)
    applied = []
    for op in ET.parse(mod_assets_xml).getroot().findall('ModOp'):
        assert op.get('Type') == 'addNextSibling', op.attrib
        parents = {c: p for p in root.iter() for c in p}
        anchor = [a for a in root.iter('Asset') if a.findtext('Values/Standard/GUID') == op.get('GUID')]
        assert len(anchor) == 1, (op.get('GUID'), len(anchor))
        parent = parents[anchor[0]]
        index = list(parent).index(anchor[0])
        for k, child in enumerate(op):
            parent.insert(index+1+k, child)
        applied.append(op.get('GUID'))
    after = Z._pool(root)
    ps = SIZES[isl['size']]['pool_size']
    want_type = SIZES[isl['size']]['type'].split(';')
    pool = lambda P: [p['name'] for p in P if p['region'] == 'Roman' and p['size'] == ps and p['type'] == want_type]
    by_guid = {p['guid']: p for p in before}
    guids = [p['guid'] for p in after]
    new = [p for p in after if p['guid'] == isl['guid']]
    return {'random_island_assets_game': len(before), 'random_island_assets_with_mod': len(after),
            'latium_pool_game': pool(before), 'latium_pool_with_mod': pool(after),
            'new_asset': dict(size=new[0]['size'], type=new[0]['type'], difficulty=new[0]['difficulty'],
                              region=new[0]['region']) if new else None,
            'original_assets_unchanged': all(by_guid[p['guid']]['xml'] == p['xml'] for p in after if p['guid'] in by_guid),
            'guid_unique': len(guids) == len(set(guids)),
            'new_guid_free_in_game': not re.search(rb'>%d<' % isl['guid'], Path(game).read_bytes()),
            'anchor_ops_applied': applied}


def export(size, seed, dest_root):
    import zusatzinsel as Z
    isl = island_def(size, seed)
    out, src, a7m = build_paths(size, seed)
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    mod = dest_root/isl['mod_folder']
    if mod.exists():
        shutil.rmtree(mod)
    Z.export_island(src, XL_STEM, mod, isl)
    assets = mod/'data/base/config/export/assets.xml'
    assets.parent.mkdir(parents=True)
    assets.write_text(assets_xml(isl), encoding='utf-8')
    word = {'S': 'kleine (S)', 'M': 'mittlere (M)', 'L': 'grosse (L)'}[size]
    german = (f'Inselgenerator R3, Seed {seed}: eigenstaendige ZUSAETZLICHE {word} Insel im Latium-Inselpool '
              f'(GUID {isl["guid"]}, Pfad {isl["dir"]}). Komplett aus dem Seed erzeugt (Makroplan + OG-Ausschnitte). '
              'Ersetzt keine Originalinsel.')
    english = (f'Island generator R3, seed {seed}: additional {size} island in the Latium random pool (own GUID '
               f'{isl["guid"]}, own path), generated from the seed alone. Replaces no original island.')
    info = json.loads(Z.island_modinfo(isl, german, english))
    info['ModName'] = Z._languages(f'Generator Seed {size}-{seed:03d} - Zusatzinsel ({size}-Pool)')
    (mod/'modinfo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    if (out/'Inselvorschau.png').exists():
        shutil.copy2(out/'Inselvorschau.png', dest_root/'Inselvorschau.png')
    return mod, isl


def check_package(size, seed, mod, isl):
    import re
    import zusatzinsel as Z
    _, src, a7m = build_paths(size, seed)
    res = {'island_files': Z.check_island(src, XL_STEM, mod, isl)}
    res['pool'] = simulate_pool(isl, mod/'data/base/config/export/assets.xml')
    files = [p for p in mod.rglob('*') if p.is_file()]
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    res['longest_installed_path'] = max(len(game_mods+mod.name+'/'+p.relative_to(mod).as_posix()) for p in files)
    res['files_under_data_base_provinces'] = [p.as_posix() for p in files if '/data/base/provinces/' in p.as_posix()]
    anchor = SIZES[size]['anchor']
    res['modops_not_addnextsibling'] = re.findall(r'<ModOp\b(?![^>]*Type="addNextSibling")[^>]*>',
                                                  (mod/'data/base/config/export/assets.xml').read_text())
    pl = res['pool']
    want = dict(size=SIZES[size]['pool_size'], type=SIZES[size]['type'].split(';'), difficulty=['Normal', 'Hard'],
                region='Roman')
    pool_ok = (pl['original_assets_unchanged'] and pl['guid_unique'] and pl['new_guid_free_in_game']
               and pl['latium_pool_with_mod'] == pl['latium_pool_game']+[isl['name']] and pl['new_asset'] == want
               and pl['anchor_ops_applied'] == [str(anchor)])
    files_ok = all(v for k, v in res['island_files'].items() if k.endswith(('identical', 'changed', 'no_stem', 'paths')))
    res['all_checks_passed'] = bool(pool_ok and files_ok and res['longest_installed_path'] < 240
                                    and not res['files_under_data_base_provinces'] and not res['modops_not_addnextsibling'])
    return res


# ================================================================== gate per size
def river_min(size):
    """OG river sites the gate demands: XL 7 of 13 template objects (report 3) -> same share of the size template."""
    n = template_slots(size)['river']
    return int(math.floor(7/13*n+.5)) if n else 0


def B3_SIZES():
    import plateau_b3
    return plateau_b3.GATE_SIZES


def B3_REACH_SIZES():
    import plateau_b3
    return plateau_b3.REACH_SIZES


# SM: dune share (dunecheck) of the OG Latium M / S islands on the native files - M .077-.195 (medium_03 .195,
# medium_07 .186, medium_08 .183), S .119-.163 (small_07 .163, small_01 .156).  The XL limit .156 rejects three OG M
# islands and OG small_07; S-0001 / S-0002 lost first builds to 'dune' .16.  Like the other size-specific keys below
# M / S take the larger of the XL limit and the OG maximum of the class.
SM_DUNE = {'M': .195, 'SF': .163}


def gate_limits(size):
    """XL gate (generator_v3.gate_limits: OG XL + accepted 1.12, R1 optics) with the size-specific keys from the OG
    islands of the size; upper limits never below the XL limit (the detail is cut from the same OG islands)."""
    import generator_v3 as g3
    L = dict(g3.gate_limits())
    og = og_by_size()[size]
    t = size_targets(size)
    mx = lambda k: max(m[k] for m in og.values())
    mn = lambda k: min(m[k] for m in og.values())
    h = SIZES[size]['harbours']
    L.update({
        'buildable_land_tiles': ('>=', t['build_min']),
        'dry_tiles_min': ('>=', int(.95*t['dry'][0])),
        'dry_tiles_max': ('<=', int(1.05*t['dry'][1])),
        'harbour_curves': ('==', h),
        'kontor_bays': ('==', h),
        'og_river_sites': ('>=', river_min(size)),
        'og_mine_sites': ('==', template_slots(size)['mine']),
        'map_size': ('==', SIZES[size]['N']),
        'plain_grade_p90': ('<=', max(L['plain_grade_p90'][1], mx('plain_grade_p90'))),
        'plain_steep_share': ('<=', max(L['plain_steep_share'][1], mx('plain_steep_share'))),
        'wall_share': ('<=', max(L['wall_share'][1], mx('wall_share'))),
        'land_blocked': ('>=', min(L['land_blocked'][1], mn('land_blocked'))),
        'open_sea_blocked': ('<=', max(L['open_sea_blocked'][1], mx('open_sea_blocked'))),
        'land_in_ocean': ('<=', max(L['land_in_ocean'][1], mx('land_in_ocean'))),
        'structure_like_template': ('==', True),
    })
    import plateau_b3                         # B3: terraces gated for XL / L (OG XL + L); b3.7 (tester 18.11.): aqueduct
    for k in plateau_b3.GATE_KEYS:            # reach for S / M / VM / VS too, limit = min of the OG islands of the class
        L.pop(k, None)
    if size in plateau_b3.REACH_SIZES:
        L.update(plateau_b3.gate_limits(size))
    import fluss_b1                           # SM: river-course keys of B1 with the OG M / S rivers (fluss_b1.SM_RIVER)
    for k, v in fluss_b1.sm_limits(size).items():
        L[k] = ('<=', max(L[k][1], v))
    import f1_export
    if f1_export.SM_ON and size in SM_DUNE and 'dune' in L:
        L['dune'] = ('<=', max(L['dune'][1], SM_DUNE[size]))
    return L


def gate(size, seed, package_check=None):
    import generator_v3 as g3
    out, src, a7m = build_paths(size, seed)
    rep = json.loads((out/'Pruefbericht.json').read_text())
    d = pickle.loads((seed_dir(size, seed)/'terrain.pkl').read_bytes())
    game, _ = g3._load_a7m(a7m)
    gh, area, water, river = g3.island_fields(game)
    N = SIZES[size]['N']
    vals = dict(buildable_land_tiles=rep['buildable_land_tiles'], harbour_curves=rep['harbour_curves'],
                og_river_sites=rep['slots']['og_river'], og_mine_sites=rep['slots']['og_mine'],
                own_river_fill=rep['slots'].get('own_river_fill', 0), maritime_build_tiles=rep['maritime_build_tiles'],
                area_8193_dry_tiles=rep['area_8193_dry_tiles'], dry_tiles=rep['dry_tiles'],
                dry_tiles_min=rep['dry_tiles'], dry_tiles_max=rep['dry_tiles'], map_size=int(gh.shape[0]//2),
                rivers=len(d.get('river_paths') or []), area1_share=round(float((area[gh[1::2, 1::2] > 0] == 1).mean()), 3))
    vals.update(g3.slope_metrics(gh, area, river))
    w, ocean = g3.waterway(gh, water, area)
    vals.update(w)
    vals.update(g3.dune(a7m))
    oldN = g3.N
    g3.N = N                                  # kontor_sites samples on the module grid
    try:
        k = g3.kontor_sites(gh, area, d['lay']['beaches'], ocean)
    finally:
        g3.N = oldN
    vals['kontor'] = k
    vals['kontor_bays'] = sum(b['kontor_positions'] > 0 for b in k)
    vals['slot_objects'] = rep['slots'].get('slot_lists')
    import optik_r1
    vals.update(optik_r1.gate_values(a7m))
    vals.update(g3.b2_values(a7m))
    import fluss_b1                     # B1 (report b1-fluesse)
    vals.update(fluss_b1.gate_values(a7m))
    import kueste_k1                    # K1 (report k1-kueste): gated for L (XL/L OG limits), values only for M/S/VM/VS
    vals.update(kueste_k1.gate_values(a7m, size))
    vals.update(g3.b3_values(a7m))      # B3 (report b3-plateaus); terraces L, reach every size (gate_limits)
    vals.update(g3.b4_values(a7m))      # B4 (report b4-vulkan): harbours vs mouths, slot lists, volcanic rocks/material
    import kontor_k2                    # K2: harbour curves on land like OG (Kontor half on the shore)
    vals.update(kontor_k2.gate_values(a7m))
    import minen_f3
    import startcoast                   # SC: Coastline_StartCoast on a usable Kontor site (XL / L / VS)
    vals.update(startcoast.gate_values(a7m, minen_f3.klass(size)))
    sys.path.insert(0, str(WORK))
    import structcheck
    tp = template_paths(size)
    sc = structcheck.check(a7m, src/(XL_STEM+'.a7minfo'), tp['a7m'], tp['a7minfo'], src/'_gamedata'/XL_STEM, tp['gd'])
    import vs_layout
    if vs_layout.ON and minen_f3.klass(size) in vs_layout.CLASSES:
        # Compare the new VM-shaped gamedata against the same VS-sized template
        # after V11 alignment. The renderer and sidecars still use the VS template.
        expected_game, _ = g3._load_a7m(tp['a7m'])
        vs_layout.align_game(expected_game, vs_layout.ref_game())
        actual, expected = structcheck.sig(game), structcheck.sig(expected_game)
        sc['gamedata.data'] = dict(fields_equal=list(actual) == list(expected),
                                   len_mismatch=[name for name in actual
                                                 if name in expected and actual[name] != expected[name]][:10])
        sc['ok'] = (all(sc[name]['fields_equal'] and not sc[name]['len_mismatch']
                        for name in ('gamedata.data', 'rd3d.data'))
                    and sc['map_size'][0] == sc['map_size'][1]
                    and sc['lod_levels_equal'] and sc['art'])
    vals['structure'] = sc
    vals['structure_like_template'] = bool(sc['ok'])
    if package_check is not None:
        vals['package'] = package_check
        vals['package_valid'] = bool(package_check.get('all_checks_passed'))
    lim = gate_limits(size)
    lim.update(startcoast.gate_limits(minen_f3.klass(size)))
    res = {key: dict(value=vals[key], rule=list(rule), ok=bool(g3._ok(vals[key], rule)))
           for key, rule in lim.items() if key in vals and vals[key] is not None}
    failed = [key for key, r in res.items() if not r['ok']]
    result = dict(size=size, seed=seed, passed=not failed and 'package_valid' in vals, failed=failed, gates=res,
                  values=vals, terrain=d.get('gen3'), b1=vals.get('b1_version'), k1=vals.get('k1_version'),
                  b3=vals.get('b3_version') if size in B3_REACH_SIZES() else None)
    import f1_export
    return f1_export.apply_gate(result, size, a7m, d, game, gh, area, river)


# ================================================================== driver
ONE_BUILD = [False]         # A2 (konstrukt_a1): stop after the first full build
VARIANTS = (0, 1, 2, 3)
PLAN_RANKS = 5                  # b3.7: 3 -> 5 (B3 reach / terrace pre-gate rejects more terrains, report b3-plateaus)
BUILD_NEAR = .97                # b3.7: buildable-land pre-gate misses above this x build_min keep the plan's variants


def generate(size, seed, do_export=False, variants=VARIANTS, ranks=PLAN_RANKS, verbose=True):
    """Seed -> gate result, like generator_v3.generate (variants repair the detail streams, ranks the plan)."""
    import generator_v3 as g3
    import p6_fast as P6                 # P6: identical plan ranks skipped, map attempt budget (P6_OFF=1: off)
    sd = seed_dir(size, seed)
    sd.mkdir(parents=True, exist_ok=True)
    import s1_fast as S1                 # S1: next terrain variants start ahead (S1_OFF=1: off)
    S1.begin(variants)
    t = size_targets(size)
    times = dict(makro_s=0.)
    attempts = []
    res = None
    p6r, p6b, p6_stop = P6.Ranks(), P6.Budget(size), False
    import p8_fast as P8
    p6c = P6.Crashes()                                       # hotfix 0.12.4 (#1): a crash is an error, not a reject
    for rank in range(ranks):
        if P8.stop_before_plan(p6b, rank):                   # P8: budget used up - no search for a plan rank
            p6_stop = True                                   # that no terrain attempt is left for
            break
        t0 = time.time()
        plan = run_plan(size, seed, rank)
        times['makro_s'] = round(times['makro_s']+plan.get('seconds', time.time()-t0), 1)
        if plan.get('gate_fail'):
            if res is None:
                res = dict(size=size, seed=seed, passed=False, failed=['makro: %s' % plan['gate_fail']])
            break
        r0 = p6r.same_as(rank, plan)
        if r0 is not None:                                   # P6: same plan -> same attempts, same failures
            attempts.append(p6r.skip_row(rank, r0))
            if r0 in p6r.res:
                res = p6r.res[r0]
            continue
        fails = {}
        built = False
        for v in variants:
            if P6.check_last(p6c, attempts, sd, p6b):        # #1: same terrain error twice in a row - stop
                break
            if not p6b.take(attempts):                       # P6: map candidate out of terrain attempts
                p6_stop = True
                break
            tag = f'p{rank}v{v}'
            at = dict(plan=rank, variant=v)
            code, at['terrain_s'] = g3._run([sys.executable, str(BASE/'groessen_r3.py'), '_terrain', size, str(seed),
                                             str(v), str(rank), str(sd/'terrain.pkl')], sd/f'run-{tag}.log')
            if code != 0:
                at['error'] = 'terrain: '+' | '.join(g3._tail(sd/f'run-{tag}.log', 3))
                attempts.append(at)
                continue
            d = pickle.loads((sd/'terrain.pkl').read_bytes())
            sites = d.get('og_slot_sites', [])
            at['og_river_sites'] = sum(s['kind'] == 'river' for s in sites)
            at['og_mine_sites'] = sum(s['kind'] == 'mine' for s in sites)
            at['est_build_tiles'] = (d.get('gen3') or {}).get('est_build_tiles')
            if at['og_river_sites'] < river_min(size) or at['og_mine_sites'] < template_slots(size)['mine']:
                at['error'] = f'slots: {at["og_river_sites"]} OG river / {at["og_mine_sites"]} OG mine sites'
                attempts.append(at)
                continue
            if at['est_build_tiles'] is not None and at['est_build_tiles'] < t['build_min']:
                at['error'] = f'pre-gate: buildable land {at["est_build_tiles"]} < {t["build_min"]}'
                attempts.append(at)
                # b3.7: a near miss (>= BUILD_NEAR x the minimum: the B3 risers cost a few hundred tiles, L-0234
                # p0v1 missed by 32 tiles with reach .974) does not count - the next variant may pass
                if at['est_build_tiles'] < BUILD_NEAR*t['build_min']:
                    fails['buildable_land_tiles'] = fails.get('buildable_land_tiles', 0)+1
                if fails.get('buildable_land_tiles', 0) >= 2:
                    break
                continue
            import plateau_b3                   # B3 pre-gate on the terrain (terraces / aqueduct reach), saves the build
            b3f = plateau_b3.pregate(sd/'terrain.pkl', size) if plateau_b3.B3['on'] and size in B3_REACH_SIZES() else []
            if b3f:
                at['error'] = 'B3 pre-gate: '+','.join(b3f)
                attempts.append(at)
                if 'reach_share' in b3f and (plan.get('P') or {}).get('f2_route'):
                    fails['reach_share'] = fails.get('reach_share', 0)+1
                    if fails['reach_share'] >= 2:
                        break
                continue
            code, at['build_s'] = g3._run([sys.executable, str(BASE/'groessen_r3.py'), '_build', size, str(seed),
                                           str(sd/'terrain.pkl'), str(sd/'build')], sd/f'build-{tag}.log')
            if code != 0:
                at['error'] = 'build: '+' | '.join(g3._tail(sd/f'build-{tag}.log', 3))
                attempts.append(at)
                continue
            t1 = time.time()
            mod, isl = export(size, seed, sd/'package')
            pk = check_package(size, seed, mod, isl)
            at['package_s'] = round(time.time()-t1, 1)
            t1 = time.time()
            res = gate(size, seed, pk)
            at['gate_s'] = round(time.time()-t1, 1)
            # the staging package is a byte copy of the build (checked above); publish() exports again -> free the disk
            shutil.rmtree(sd/'package', ignore_errors=True)
            at['failed'] = res['failed']
            attempts.append(at)
            built = True
            if res['passed'] or ONE_BUILD[0]:     # A2: one full build per island, terrain
                break                             # variants only before the first build
            for k in res['failed']:
                fails[k] = fails.get(k, 0)+1
            if max(list(fails.values())+[0]) >= 2:
                break
        p6r.done(rank, res, built)
        if p6_stop or P6.check_last(p6c, attempts, sd, p6b) or (res is not None and res.get('passed')):
            break
    S1.end()                                                 # S1: unused prefetched variants killed + removed
    if p6_stop:
        res = dict(size=size, seed=seed, passed=False, failed=[p6b.reason()], p6_cap=p6b.cap)
    P6.check_last(p6c, attempts, sd)
    err = p6c.result(dict(size=size, seed=seed), attempts, p6b.cap)   # #1: repeated crash / every attempt crashed
    if err is not None and not (res is not None and res.get('passed')):
        res = err
    if res is None:
        res = dict(size=size, seed=seed, passed=False, failed=['no variant reached the gate'])
    res['attempts'] = attempts
    times.update({k: round(sum(a.get(k, 0) for a in attempts), 1) for k in ('terrain_s', 'build_s', 'package_s', 'gate_s')})
    times['island_s'] = round(sum(times[k] for k in ('terrain_s', 'build_s', 'package_s', 'gate_s')), 1)
    res['times'] = times
    if res.get('passed') and do_export:
        res['export'] = publish(size, seed)
    if not P6.capped(res):                # P6: a budget-dropped map candidate is not built (no gate.json)
        (sd/'gate.json').write_text(json.dumps(res, indent=2, default=str))
    if verbose:
        print(f'{size} seed {seed}: {"PASS" if res.get("passed") else "FAIL"} {res.get("failed")} {json.dumps(times)}', flush=True)
    return res


def publish(size, seed):
    """Validated package of a passed seed -> <WS>/Generator Seeds/Seed-<size>-<nnn>/ (+ ZIP)."""
    import zusatzinsel as Z
    dest = SEEDS_OUT/f'Seed-{size}-{seed:03d}'
    if dest.exists():
        shutil.rmtree(dest)
    mod, isl = export(size, seed, dest)
    pk = check_package(size, seed, mod, isl)
    z = dest/f'Generator-Seed-{size}-{seed:03d}-Mod.zip'
    zbytes = Z.zip_folder(mod, z)
    sd = seed_dir(size, seed)
    if (sd/'gate.json').exists():
        shutil.copy2(sd/'gate.json', dest/'gate.json')
    (dest/'Pruefbericht.json').write_text(json.dumps(dict(package=pk, zip=z.name, zip_bytes=zbytes, island=isl), indent=2))
    assert pk['all_checks_passed'], pk
    return dict(folder=str(dest.relative_to(BASE)), zip=z.name, zip_bytes=zbytes, guid=isl['guid'], stem=isl['stem'])


def _batch_one(args):
    size, seed = args
    t = time.time()
    try:
        r = generate(size, seed, verbose=False)
        return dict(size=size, seed=seed, passed=bool(r.get('passed')), failed=r.get('failed'), times=r.get('times'),
                    wall_s=round(time.time()-t, 1))
    except Exception as e:                       # one seed must not stop the batch
        import traceback
        return dict(size=size, seed=seed, passed=False, failed=['exception: %r' % e], trace=traceback.format_exc()[-800:],
                    wall_s=round(time.time()-t, 1))


def batch(jobs_list, jobs, ledger):
    """Process pool over (size, seed) pairs; one fsynced JSONL line per finished seed (resumable: done pairs skipped)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r['size'], r['seed']))
            except Exception:
                pass
    todo = [j for j in jobs_list if j not in done]
    import makro_v2 as mk
    mk.set_batch_workers(jobs)                   # R2b: plan-search workers per seed process
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_batch_one, j) for j in todo]
        for f in as_completed(futs):
            r = f.result()
            with open(ledger, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(r, default=str)+'\n')
                fh.flush()
                os.fsync(fh.fileno())
            print(json.dumps(r, default=str)[:300], flush=True)


# ================================================================== overview image
OG_SHOW = {'S': ('roman_island_small_06', 'roman_island_small_02'), 'M': ('roman_island_medium_01', 'roman_island_medium_08'),
           'L': ('roman_island_large_01', 'roman_island_large_03')}


def _font(sz):
    from PIL import ImageFont
    for f in ('arial.ttf', 'C:/Windows/Fonts/arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def _hillshade(h, N, px):
    """Own simple render of an OG height field (no game image is used): sea blue, land shaded by slope/height."""
    from PIL import Image
    th = h[:-1:2, :-1:2] if h.shape[0] > N else h
    gz, gx = np.gradient(th)
    shade = np.clip(.75+.9*(gx-gz)/np.sqrt(1+gx**2+gz**2), .25, 1.25)
    land = th > 0
    hn = np.clip(th/40., 0, 1)
    rgb = np.zeros(th.shape+(3,), np.float32)
    rgb[..., 0] = np.where(land, (95+90*hn)*shade, 38)
    rgb[..., 1] = np.where(land, (120+60*hn)*shade, 78+np.clip(th+8, 0, 8)*6)
    rgb[..., 2] = np.where(land, (70+60*hn)*shade, 125+np.clip(th+8, 0, 8)*8)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((px, px))


def sheet(out_png, seeds=range(1, 11), scale=.7, per_row=6):
    from PIL import Image, ImageDraw
    f1, f2, f3 = _font(20), _font(13), _font(30)
    rows = []
    for size in ('S', 'M', 'L'):
        N = SIZES[size]['N']
        px = int(N*scale)
        cells = []
        for s in seeds:
            sd = seed_dir(size, s)
            g = json.loads((sd/'gate.json').read_text()) if (sd/'gate.json').exists() else None
            im = None
            if g is not None and g.get('attempts') and (sd/'build'/'Inselvorschau.png').exists():
                # Inselvorschau.png is stored flipped (north up like the game map) - shown as is
                im = Image.open(sd/'build'/'Inselvorschau.png').convert('RGB').resize((px, px))
            cap = [f'{size}-{s:03d}  ' + ('PASS' if g and g.get('passed') else 'FAIL')]
            if g and g.get('values'):
                v = g['values']
                cap.append(f"Land {v['dry_tiles']:,}  Bau {v['buildable_land_tiles']:,}".replace(',', '.'))
                cap.append(f"Berg {v['og_mine_sites']}  Fluss {v['og_river_sites']}+{v.get('own_river_fill', 0)}  "
                           f"Hafen {v['harbour_curves']}  Fl.{v.get('rivers', 0)}")
            if g and not g.get('passed'):
                cap.append(('x ' + ','.join(g.get('failed', [])))[:40])
            cells.append((im, cap, bool(g and g.get('passed'))))
        og = json.loads(OG_SIZES.read_text())
        for name in OG_SHOW[size]:
            with np.load(WORK/'cache'/f'{name}.npz') as z:
                h = z['h']
            m = og[name]
            im = _hillshade(h, m['map'], int(m['map']*scale))
            canvas = Image.new('RGB', (px, px), (38, 78, 125))
            canvas.paste(im, ((px-im.size[0])//2, (px-im.size[1])//2))
            cap = [f'OG {name[13:]} (Karte {m["map"]})', f"Land {m['dry']:,}  Bau {m['buildable']:,}".replace(',', '.'),
                   f"Berg {m['mine_slots']}  Fluss {m['river_slots_obj']}  Fl.{m['river_curves']}"]
            cells.append((canvas.transpose(Image.Transpose.FLIP_TOP_BOTTOM), cap, None))
        rows.append((size, px, cells))
    capw = 66
    nl = lambda c: -(-len(c)//per_row)
    W = max(min(len(c), per_row)*(max(px, 250)+10) for _, px, c in rows)+20
    H = 60+sum(nl(c)*(px+capw+20)+30 for _, px, c in rows)
    sheet_im = Image.new('RGB', (W, H), (245, 243, 238))
    dr = ImageDraw.Draw(sheet_im)
    dr.text((14, 12), 'R3 Inselgroessen Latium: je Groesse Seeds 1-10 (Generator, Draufsicht aus dem Build) und 2 OG-Inseln '
            f'derselben Groesse (eigenes Relief aus OG-Hoehen); gleicher Massstab ({scale} px/Kachel)', fill=(0, 0, 0), font=f1)
    y = 50
    for size, px, cells in rows:
        p = SIZES[size]
        dr.text((14, y), f"{size}  (Karte {p['N']}, Vorlage {p['template'][13:]}, IslandPlaceholderSize "
                f"{p['placeholder'] or 'Small (Standard)'}, IslandType {p['type']})", fill=(0, 0, 0), font=f1)
        y += 30
        x = 14
        cw = max(px, 250)
        for i, (im, cap, ok) in enumerate(cells):
            if i and i % per_row == 0:
                x = 14
                y += px+capw+20
            if im is not None:
                sheet_im.paste(im, (x, y))
            else:
                dr.rectangle([x, y, x+px, y+px], outline=(150, 150, 150))
                dr.text((x+8, y+px//2), 'nicht gebaut', fill=(120, 120, 120), font=f2)
            col = (0, 120, 0) if ok else (180, 0, 0) if ok is False else (60, 60, 60)
            if ok is not None:
                dr.rectangle([x-2, y-2, x+px+1, y+px+1], outline=col, width=3)
            for i, line in enumerate(cap):
                dr.text((x, y+px+4+i*15), line, fill=col if i == 0 else (30, 30, 30), font=f2)
            x += cw+10
        y += px+capw+20
    sheet_im.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out_png, optimize=True)
    return out_png


def _seeds(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b)+1))
        elif part:
            out.append(int(part))
    return out


def main(argv):
    cmd = argv[0]
    del sys.argv[1:]          # build_sinus_viridis_15 reads sys.argv[1] as a seed at import
    if cmd == 'plan':
        plan_cli(argv[1], _seeds(argv[2]))
    elif cmd == '_terrain':          # internal (child process): size seed variant rank out.pkl
        terrain_cli(argv[1], int(argv[2]), int(argv[3]), int(argv[4]), argv[5])
    elif cmd == '_build':            # internal (child process): size seed terrain.pkl out_dir
        build_cli(argv[1], int(argv[2]), argv[3], argv[4])
    elif cmd == 'generate':
        for sd in _seeds(argv[2]):
            generate(argv[1], sd, do_export='--export' in argv)
    elif cmd == 'publish':
        for sd in _seeds(argv[2]):
            print(publish(argv[1], sd))
    elif cmd == 'batch':          # batch S,M,L 1-10 --jobs 3 --ledger work/r3/batch.jsonl
        jobs = int(argv[argv.index('--jobs')+1]) if '--jobs' in argv else 3
        led = argv[argv.index('--ledger')+1] if '--ledger' in argv else str(WORK/'batch.jsonl')
        batch([(z, sd) for sd in _seeds(argv[2]) for z in argv[1].split(',')], jobs, led)
    elif cmd == 'sheet':
        print(sheet(argv[1]))
    elif cmd == 'og-gates':
        res = {s: dict(plan=plan_gates(s), targets=size_targets(s)) for s in SIZES}
        (WORK/'size-gates.json').write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
