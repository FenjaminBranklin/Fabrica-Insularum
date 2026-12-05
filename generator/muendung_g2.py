"""G2 (tester 21.11.2026): waterfall mouths - OG river mouths that fall over a cliff into the sea.

OG measurement (27 Latium pool islands, report g2-og-bausteine): 59 river splines end at the sea, 9 of them
(15.3 %) drop >= 2 m on a 5-tile window that ends <= 8 tiles before the spline end and <= 4 tiles from the sea,
with a visible native water effect at the fall (falls 2.1-6.8 m).  This module

  measure()  -> work/g2/mouths.json         (the measurement above, every sea mouth with its fall + effects)
  build()    -> work/g2/lib/index.json + <id>.npz  (module class 'muendung': cliff + fall + sea + effects,
                same npz layout as module_m1, module centre = foot of the fall, heights absolute (ref = 0 = sea))
  apply(out, seed, size)  generator stage: at our sea mouths whose coast is a cliff bay, paste a mouth module so
                often as OG does (seed-driven stochastic rounding of RATE x sea mouths), splice the OG fall into
                the river line, clone the OG fall effects (out['f1_src_objects']).

    python muendung_g2.py measure | build
"""
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import module_m1 as M
import numpy as np
from scipy.ndimage import label, distance_transform_edt as edt, map_coordinates

BASE = Path(__file__).resolve().parent
WORK = BASE/'work/g2'
LIB = WORK/'lib'
VERSION = M.G2_VERSION
ON = os.environ.get('G2_MOUTHS', '') != '0'          # feature on by default
SIZES = ('XL', 'L', 'M', 'S', 'SF')                 # Latium sizes, including the river template used for S
TAIL = 26.             # tiles of OG centre line examined before the spline end
WIN = 5.               # fall window (tiles)
FALL_MIN = 2.          # m water level difference on the window
END_MAX = 8.           # lower window end at most this far (along the line) before the spline end
SEA_MAX = 4.           # lower window end at most this far (top view) from the sea
FX_R = 2.              # visible water effect within this distance of the fall stretch
R = 18                 # module half-width (tiles)
CORE, FADE = 9., 16.
SEC_UP = 12.           # tiles of OG centre line kept above the fall top
# OG share of sea mouths with a waterfall over the cliff (9 / 59; per class XL 1/15, L 5/30, M 3/12, S 0/2 - the
# class samples are too small to differ significantly, the generator uses the pooled share)
RATE = 9/59.
FX_GUIDS = (37676, 69133, 69134)
STATS = {}


# ------------------------------------------------------------------ OG measurement
def basin_springs(size):
    """Use the shared basin donors for VM's waterfall source.

    The continent keeps its N4 source mix and VS uses its native small-island
    spring policy. Selection of coastal waterfalls remains class-specific.
    """
    from f1_export import klass
    from grund_g1 import DLC_ON
    size = klass(size)
    return M.SPRINGS_ON and (size in SIZES or (DLC_ON and size == 'VM'))


def sea_mask(I):
    th = I.th
    wet = (th <= 0) & ~I.river.astype(bool)
    lab, n = label(wet)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return np.isin(lab, edge[edge > 0])


def _resample(L, step=.125):
    s = M._arc(L)
    st = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(st, s, L[:, q]) for q in range(L.shape[1])]), st


def measure_island(name):
    I = M.OG(name)
    sea = sea_mask(I)
    dsea = edt(~sea)
    objs = M.og_objects(I.game)
    fx = [o for o in objs if M.is_water_fx(o)]
    lines = M._river_lines(I.game)
    rows = []
    for li, L in enumerate(lines):
        e = L[-1, :2]
        d_end = float(map_coordinates(dsea, [[e[1]-.5], [e[0]-.5]], order=1, mode='nearest')[0])
        if d_end > 1.:
            continue
        Q, st = _resample(L)
        s_end = st[-1]
        sel = st >= s_end-TAIL
        Qt, stt = Q[sel], st[sel]
        best = None
        for a in range(len(Qt)):
            if stt[a] < s_end-17.-1e-6:              # windows beginning at most 17 tiles before the spline end
                continue
            b = int(np.searchsorted(stt, stt[a]+WIN))
            if b >= len(Qt):
                break
            drop = float(Qt[a, 2]-Qt[b, 2])
            if best is None or drop > best[0]:
                best = (drop, a, b)
        rec = dict(island=name, cls=I.cls, line=li, end=[round(float(v), 2) for v in L[-1, :3]], fall=False)
        if best is not None:
            drop, a, b = best
            lo = Qt[b, :2]
            d_lo = float(map_coordinates(dsea, [[lo[1]-.5], [lo[0]-.5]], order=1, mode='nearest')[0])
            ext = Qt[(stt >= stt[a]-2.) & (stt <= stt[b]+3.)]
            near = [o for o in fx if np.min(np.hypot(ext[:, 0]-o['pos'][0], ext[:, 1]-o['pos'][2])) <= FX_R]
            visible = [o for o in near if o['guid'] == 37676]
            rec.update(drop5=round(drop, 2), top_s=round(float(s_end-stt[a]), 2), foot_s=round(float(s_end-stt[b]), 2),
                       foot_sea=round(d_lo, 2), to_end=round(float(Qt[a, 2]-L[-1, 2]), 2),
                       fx=sorted(M._cfgname(o) for o in near), visible=len(visible))
            rec['fall'] = bool(drop >= FALL_MIN and s_end-stt[b] <= END_MAX
                               and d_lo <= SEA_MAX and visible)
        rows.append(rec)
    return rows


def measure(work=WORK):
    rows = []
    for name in M.og_names():
        r = measure_island(name)
        rows += r
        print(name, 'sea mouths', len(r), 'falls', sum(x['fall'] for x in r), flush=True)
    work.mkdir(parents=True, exist_ok=True)
    falls = [r for r in rows if r['fall']]
    res = dict(version=VERSION, sea_mouths=len(rows), falls=len(falls), share=round(len(falls)/max(len(rows), 1), 4),
               by_class={c: [sum(1 for r in rows if r['cls'] == c), sum(1 for r in falls if r['cls'] == c)]
                         for c in ('XL', 'L', 'M', 'S')},
               drop5=[r['drop5'] for r in falls], rows=rows)
    (work/'mouths.json').write_text(json.dumps(res, indent=1))
    print('sea mouths', len(rows), 'falls', len(falls), res['share'], res['by_class'], flush=True)
    return res


# ------------------------------------------------------------------ cut-out
def build(work=WORK, lib=LIB):
    res = json.loads((work/'mouths.json').read_text())
    lib.mkdir(parents=True, exist_ok=True)
    index = []
    for r in [x for x in res['rows'] if x['fall']]:
        I = M.OG(r['island'])
        objs = M.og_objects(I.game)
        L = M._river_lines(I.game)[r['line']]
        Q, st = _resample(L, .5)
        s_end = st[-1]
        top = int(np.searchsorted(st, s_end-r['top_s']))
        foot = int(np.searchsorted(st, s_end-r['foot_s']))
        a0 = int(np.searchsorted(st, max(st[top]-SEC_UP, 0.)))
        sec = Q[a0:].copy()
        C = np.rint(Q[foot, :2]).astype(int)
        try:
            d = M._cut(I, C, R)                   # heights absolute: ref = 0 = sea level
        except FileNotFoundError as e:            # M material maps no longer extracted under work/m1/og-raw
            print('skip', r['island'], r['line'], 'no OG material maps', e.filename, flush=True)
            continue
        fall = Q[max(top-4, 0):min(foot+6, len(Q))]
        near = [o for o in objs if (o['guid'] in FX_GUIDS and M.is_water_fx(o)) and
                np.min(np.hypot(fall[:, 0]-o['pos'][0], fall[:, 1]-o['pos'][2])) <= FX_R+1.
                and abs(o['pos'][0]-C[0]) < R-1 and abs(o['pos'][2]-C[1]) < R-1]
        mid = '%s%s-w%d' % (I.cls, r['island'].rsplit('_', 1)[-1], r['line'])
        d['section'] = np.column_stack([sec[:, 0]-C[0], sec[:, 1]-C[1], sec[:, 2], sec[:, 3]]).astype(np.float32)
        d['sea'] = sea_mask(I)[C[1]-R:C[1]+R, C[0]-R:C[0]+R].astype(np.uint8)
        np.savez_compressed(lib/f'{mid}.npz', **d)
        hv = d['h']
        land = hv[::2, ::2][:-1, :-1] > .3
        flow = sec[-1, :2]-sec[0, :2]
        index.append(dict(id=mid, type='muendung', src=r['island'], cls=I.cls, line=r['line'], C=C.tolist(), R=R, ref=0.,
                          core=CORE, fade=FADE, objects=[M._rel_obj(o, C, 0.) for o in near], slots=[],
                          anchor=dict(top=[round(float(Q[top, 0]-C[0]), 3), round(float(Q[top, 1]-C[1]), 3), round(float(Q[top, 2]), 3)],
                                      foot=[round(float(Q[foot, 0]-C[0]), 3), round(float(Q[foot, 1]-C[1]), 3), round(float(Q[foot, 2]), 3)],
                                      end=[round(float(Q[-1, 0]-C[0]), 3), round(float(Q[-1, 1]-C[1]), 3), round(float(Q[-1, 2]), 3)],
                                      flow=[round(float(v), 4) for v in flow/max(np.linalg.norm(flow), 1e-6)]),
                          orients=M._orients(near), drop=r['drop5'], to_end=r['to_end'], fx=r['fx'],
                          land_share=round(float(land.mean()), 3), cliff_m=round(float(np.percentile(hv[hv > .3], 75)) if (hv > .3).any() else 0., 2)))
        print(mid, 'objects', len(near), 'drop', r['drop5'], 'orients', index[-1]['orients'], flush=True)
    (lib/'index.json').write_text(json.dumps(dict(version=VERSION, modules=index), indent=1))
    return index


# ------------------------------------------------------------------ loader
_INDEX = {}


def index():
    if not _INDEX and (LIB/'index.json').exists():
        _INDEX.update({m['id']: m for m in json.loads((LIB/'index.json').read_text())['modules']})
    return _INDEX


def library():
    """Prepare the read-only library for normal builds if the native cutouts are not cached yet."""
    if not index():
        WORK.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='mouths-', dir=WORK) as temp:
            scratch = Path(temp)
            cached = WORK/'mouths.json'
            if cached.exists():
                (scratch/'mouths.json').write_bytes(cached.read_bytes())
            else:
                measure(scratch)
            stage = scratch/'lib'
            if not build(scratch, stage):
                raise RuntimeError('G2 requires native OG mouth material maps')
            try:
                stage.rename(LIB)
            except OSError:
                if not (LIB/'index.json').is_file():
                    raise
    return index()


class MouthModule(M.Module):
    def __init__(self, mid):
        self.meta = index()[mid]
        self.id, self.type, self.R = mid, self.meta['type'], self.meta['R']
        with np.load(LIB/f'{mid}.npz') as z:
            self.a = {k: z[k] for k in z.files}


def settings():
    return dict(version=VERSION, springs=M.SPRINGS_ON, mouths=ON)


def _window_mask(out, shape):
    springs = out.get('gen3', {}).get('f1_waterfall') or {}
    zones = [(d['spring'], M.SEC) for d in springs.get('done', [])] if springs.get('g2') else []
    zones += [(d['T'], FADE) for d in out.get('g2_mouths', [])]
    if not zones:
        return None
    zz, xx = np.ogrid[:shape[0], :shape[1]]
    inside = np.zeros(shape, bool)
    for (x, z), radius in zones:
        inside |= (xx+.5-x)**2+(zz+.5-z)**2 <= radius**2
    return inside


def detached_river_cells(out, river):
    """Gameplay raster pieces wholly inside a G2 window that touch no fitted river spline."""
    inside = _window_mask(out, river.shape)
    curves = out.get('river_curves')
    if inside is None or not curves:
        return None
    from optik_r1 import _bezier

    labels, _ = label(river, np.ones((3, 3)))
    keep = set(np.unique(labels[~inside])) | {0}
    for curve in curves:
        xyz, _, _ = _bezier(curve['P'], curve['T'], .25)
        x, z = np.floor(xyz[:, [0, 2]]).astype(int).T
        keep.update(labels[np.clip(z, 0, river.shape[0]-1), np.clip(x, 0, river.shape[1]-1)])
    stray = sorted(set(np.unique(labels[inside]))-keep)
    return np.isin(labels, stray) if stray else None


def spline_tiles(out, shape):
    curves = out.get('river_curves')
    lines = []
    if curves:
        from optik_r1 import _bezier
        lines = [_bezier(c['P'], c['T'], .1)[0][:, [0, 2]] for c in curves]
    elif out.get('river_paths'):
        lines = [np.asarray(P)[:, :2] for P in out['river_paths']]
    if not lines:
        return None
    spline = np.zeros(shape, bool)
    for xz in lines:
        x, z = np.clip(np.floor(xz).astype(int), 0, shape[0]-1).T
        spline[z, x] = True
    return spline


def bridge_orphan_river_cells(out, river, editable=None):
    """G2b: join a raster piece to the fitted spline where the flare misses it by one tile."""
    from scipy.ndimage import binary_dilation
    spline = spline_tiles(out, river.shape)
    if spline is None:
        return 0
    labels, _ = label(river, np.ones((3, 3)))
    orphan = ~np.isin(labels, np.unique(labels[spline])) & (labels > 0)
    add = spline & ~river & binary_dilation(orphan, np.ones((3, 3), bool))
    if editable is not None:
        add &= editable
    river[add] = True
    return int(add.sum())


def volcanic_river_grid(lines, river, ford, editable=None):
    """Assemble the authored river components before saving gameplay bits.

    Rotated slot and spring donors can contribute a separate wet patch. Keep
    native components with a spline and, on the continent, any component that
    reaches protected original terrain.
    """
    paths = dict(river_paths=lines)
    spline = spline_tiles(paths, river.shape)
    if spline is None:
        return 0, 0
    added = bridge_orphan_river_cells(paths, river, editable)
    labels, _ = label(river, np.ones((3, 3)))
    keep = {0, *np.unique(labels[spline])}
    if editable is not None:
        keep.update(np.unique(labels[~editable]))
    outside = ~np.isin(labels, tuple(keep))
    river[outside] = ford[outside] = False
    return added, int(outside.sum())


def cliff_area_ids(out, h, area):
    """Keep native AreaIDs on the donor's terraces and label steep blended faces as rocky land."""
    inside = _window_mask(out, area.shape)
    if inside is None:
        return 0
    from minen_f3 import grade_of
    from terrassen_a2 import STEEP_G, STEEP_KEEP
    zz, xx = np.ogrid[:area.shape[0], :area.shape[1]]
    for site in out.get('og_slot_sites', []):
        x, _, z = site['pos']
        inside &= (xx+.5-x)**2+(zz+.5-z)**2 >= STEEP_KEEP**2
    h = np.rint(h*128)/128
    cliff = inside & (area == 8193) & (h[1::2, 1::2] > 0) & (grade_of(h) > STEEP_G)
    area[cliff] = 1
    return int(cliff.sum())


def export_gate(result, size, game, terrain):
    """Check the native spline endpoints and cloned effects for every G2 placement."""
    if size not in SIZES:
        return
    from scipy.spatial import cKDTree
    from slots_v112 import _river_lines
    from quelle_f1 import _og_objects, _water_obj

    result['g2'] = settings()
    if not (M.SPRINGS_ON or ON):
        return
    lines = _river_lines(game)
    effects = [pos for _, guid, pos, cfg in _og_objects(game) if guid == 37676 and _water_obj(guid, cfg)]
    native = cKDTree(effects) if effects else None
    specs = [ob for ob in terrain.get('f1_src_objects', []) if ob['guid'] == 37676]
    meta = terrain['gen3']
    checks = {}
    if M.SPRINGS_ON:
        springs = (meta.get('f1_waterfall') or {}).get('done', [])
        # Match against the native heads, since the writer may emit the lines in a different order.
        matches = set()
        for d in springs:
            xz = np.array(d['spring'])
            heads = [i for i, p in enumerate(lines) if np.linalg.norm(p[0, :2]-xz) < 1.5]
            if len(heads) == 1 and any(ob.get('m1') == d['module'] and not ob.get('g2')
                    and np.linalg.norm(np.array(ob['pos'])[[0, 2]]-xz) <= M.OBJ_R
                    and native is not None and native.query(ob['pos'])[0] < .1 for ob in specs):
                matches.add(heads[0])
        checks['g2_m1_heads'] = (len(matches), len(lines))
    if ON:
        plan = meta.get('g2_plan') or {}
        mouths = (meta.get('g2_mouths') or {}).get('done', [])
        falls = []
        for d in mouths:
            m = index()[d['module']]
            o, center = d['orient'], np.array(d['T'])
            end = M.xf(np.array(m['anchor']['end'][:2]), o)+center
            line = next((p for p in lines if np.linalg.norm(p[-1, :2]-end) < 1.), None)
            if line is None:
                continue
            top = M.xf(np.array(m['anchor']['top'][:2]), o)+center
            start = np.argmin(np.linalg.norm(line[:, :2]-top, axis=1))
            drop = float(line[start, 2]-line[-1, 2])
            if drop >= FALL_MIN and any(ob.get('g2') == d['module']
                    and np.linalg.norm(np.array(ob['pos'])[[0, 2]]-end) < R and native is not None
                    and native.query(ob['pos'])[0] < .1 for ob in specs):
                falls.append(dict(module=d['module'], path=d['path'], to_sea_m=round(drop, 2)))
        result['g2_native_falls'] = falls
        checks['g2_waterfall_mouths'] = (len(falls), plan.get('target', 0))
    for key, (count, expected) in checks.items():
        ok = count == expected
        result['gates'][key] = dict(value=count, rule=['==', expected], ok=ok)
        if not ok:
            result['failed'].append(key)
    result['passed'] = result['passed'] and not result['failed']


# ------------------------------------------------------------------ generator stage
def sea_mouths(out):
    """Indices of our rivers whose line ends at the sea (main rivers, end within 3 tiles of water < -0.2 m)."""
    th = out['h'][1::2, 1::2]
    dsea = edt(th > -.2)
    parents = out.get('gen3', {}).get('kept_parents') or [None]+[0]*(len(out['river_paths'])-1)
    res = []
    for i, P in enumerate(out['river_paths']):
        if parents[i] is not None or len(P) < 40:
            continue
        x, z = P[-1, :2]
        if float(map_coordinates(dsea, [[z-.5], [x-.5]], order=1, mode='nearest')[0]) <= 3.:
            res.append(i)
    return res


def coast_index(out, P):
    """Last point of our river line with land on a bank (optik_r1 rule: banks at 0.7 half widths)."""
    h = out['h']
    dd = np.gradient(P[:, :2], axis=0)
    dd /= np.linalg.norm(dd, axis=1, keepdims=True)+1e-9
    nx, nz = -dd[:, 1], dd[:, 0]
    half = .7*P[:, 3]
    bank = np.max([map_coordinates(h, [2*(P[:, 1]+sg*nz*half), 2*(P[:, 0]+sg*nx*half)], order=1, mode='nearest')
                   for sg in (-1, 1)], 0)
    land = np.flatnonzero(bank > 0)
    return int(land[-1]) if len(land) else len(P)-1


def _fit(out, P, m, mod, o, k, why):
    """Fit of mouth module m in orientation o, its OG spline end on point k of our river P -> dict or None."""
    N = out['area'].shape[0]
    a = m['anchor']
    end_l = np.array(a['end'][:2])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:k+1, :2], axis=0).T))]
    j = int(np.searchsorted(s, s[-1]-14.))
    ours = P[k, :2]-P[j, :2]
    fl = M.xf(np.array(a['flow']), o)
    cos = float(np.dot(fl, ours)/max(np.linalg.norm(ours), 1e-6))
    if cos < .7:
        why['direction'] = why.get('direction', 0)+1
        return None
    T = np.rint(P[k, :2]-M.xf(end_l, o))
    if not (R+2 < T[0] < N-R-2 and R+2 < T[1] < N-R-2):
        return None
    ii, jj = np.mgrid[int(2*(T[1]-FADE)):int(2*(T[1]+FADE))+1:2, int(2*(T[0]-FADE)):int(2*(T[0]+FADE))+1:2]
    q = np.stack([jj/2., ii/2.], -1)
    inside = np.hypot(q[..., 0]-T[0], q[..., 1]-T[1]) <= FADE
    hv = out['h'][ii, jj][inside]
    og = mod.sample('h', M.xf_inv(q-T, o))[inside]
    og_land, our_land = og > .3, hv > .3
    agree = float((og_land == our_land).mean())
    both = og_land & our_land
    if both.sum() < 20 or agree < .7:
        why['coast shape'] = why.get('coast shape', 0)+1
        return None
    resid = float(np.sqrt(np.mean((hv[both]-og[both])**2)))
    # cliff bay: our land at the fall top stands high, our water above the module's fall foot by >= FALL_MIN
    top = M.xf(np.array(a['top'][:2]), o)+T
    h_top = float(map_coordinates(out['h'], [[2*top[1]], [2*top[0]]], order=1, mode='nearest')[0])
    if h_top < .7*float(a['top'][2]):
        why['low coast'] = why.get('low coast', 0)+1
        return None
    j0 = int(np.argmin(np.linalg.norm(P[:, :2]-(M.xf(mod.a['section'][0, :2], o)+T), axis=1)))
    if float(P[j0, 2])-float(a['foot'][2]) < FALL_MIN:
        why['low water'] = why.get('low water', 0)+1
        return None
    score = resid+12.*(1-agree)+4.*(1-cos)
    return dict(score=score, T=T, cos=cos, resid=resid, agree=agree, h_top=h_top, k=int(k))


def _splice_end(out, pi, mod, o, T):
    """Replace the lower course of river pi by the transformed OG mouth section (absolute water levels)."""
    P = out['river_paths'][pi]
    sec = mod.a['section']
    Sx = M.xf(sec[:, :2], o)+T
    j0 = max(int(np.argmin(np.linalg.norm(P[:, :2]-Sx[0], axis=1))), 2)
    wl = sec[:, 2].astype(float)
    w = sec[:, 3].astype(float)
    ss = np.r_[0, np.cumsum(np.hypot(*np.diff(sec[:, :2], axis=0).T))]
    # first part bends from our line onto the OG section (no kink, no step at the join)
    b = 1-np.clip(ss/max(ss[-1]*.35, 1e-6), 0, 1)
    bb = b*b*(3-2*b)
    src = P[j0]
    Sx = Sx*(1-bb[:, None])+src[:2]*bb[:, None]
    lvl0 = float(src[2])
    top = int(np.argmin(np.abs(ss-SEC_UP)))
    # above the fall top the water may not rise over our level: hold it at min(ours, OG) before the fall
    wl[:top+1] = np.minimum(wl[:top+1]*(1-bb[:top+1])+lvl0*bb[:top+1], max(lvl0, float(wl[top])))
    w = w*(1-bb)+float(src[3])*bb
    new = np.column_stack([Sx, wl, w])
    sn = np.r_[0, np.cumsum(np.hypot(*np.diff(new[:, :2], axis=0).T))]
    st = np.arange(0, sn[-1], .5)
    new = np.column_stack([np.interp(st, sn, new[:, q]) for q in range(4)])
    P2 = np.vstack([P[:j0], new])
    P2[:, 2] = np.minimum.accumulate(P2[:, 2])
    ok = out.get('river_point_ok')
    if ok is not None and len(ok) > pi and len(ok[pi]) == len(P):
        ok = list(ok)
        ok[pi] = np.r_[np.asarray(ok[pi], bool)[:j0], np.zeros(len(new), bool)]   # no slot inside the mouth window
        out['river_point_ok'] = ok
    out['river_paths'][pi] = P2
    return dict(replaced_points=int(len(P)-j0), new_points=len(new), join_level=round(lvl0, 2))


HOLD_TOP = 12          # plan: water held on the plateau until this many points (0.5 tile) before the coast
HOLD_LEN = 60          # plan: the lower course must reach this many points above the hold start
HOLD_MIN = 2.5         # plan: plateau level >= this (OG fall foot 0.1-1.3 m, OG falls >= 2.07 m)


PLATEAU_MIN = 3.2      # plan: preferred lowest plateau (OG lowest fall top 2.8 m + margin) where the course allows
UP_MAX = 140           # plan: the plateau reaches at most this many points (0.5 tile) upstream of the hold start
LIFT_R, LIFT_FADE = 10., 10.     # plan: plateau half-width beyond the river half-width + fade (tiles)


def _lift(out, p, w, u, c, lvl):
    """Raise the land around the lower course p[u:c+3] to a plateau at lvl+0.8 m (smooth fade, sea untouched)."""
    from scipy.spatial import cKDTree
    import slots_v112 as S
    h = out['h']
    seg = p[u:c+3, :2]
    half = float(np.median(np.asarray(w, float)[u:c+3]))/2
    lo = np.floor(seg.min(0)-half-LIFT_R-LIFT_FADE-1).astype(int)
    hi = np.ceil(seg.max(0)+half+LIFT_R+LIFT_FADE+1).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, (h.shape[0]-1)//2)
    zz, xx = np.mgrid[2*lo[1]:2*hi[1]+1, 2*lo[0]:2*hi[0]+1]
    q = np.column_stack([xx.ravel()/2., zz.ravel()/2.])
    d, j = cKDTree(seg).query(q)
    d = d.reshape(zz.shape)
    wgt = 1-S.smooth((d-half-LIFT_R)/LIFT_FADE)
    cur = h[zz, xx]
    tgt = lvl+.8+.03*np.maximum(d-half, 0)
    land = cur > .3
    new = np.where(land & (cur < tgt), cur*(1-wgt)+tgt*wgt, cur)
    raised = float(((new-cur) > .05).sum())/4
    h[zz, xx] = new
    return raised


def plan(out, paths, parents, seed, widths=None):
    """G2 plan stage (before the river carve): which sea-mouth rivers end in a waterfall over a cliff.  The number is
    the OG share of the sea mouths (seed-driven).  The plateau level is drawn from the OG falls (seed); the river with
    the highest lower course takes it.  The land around its lower course is raised to a plateau (land only - the
    coast line stays), and the carve (generator_v3.carve_lines) keeps the water on that plateau up to the cliff
    instead of the 20-tile taper to the sea, so the mouth module of the detail stage finds a real fall."""
    from scipy.ndimage import gaussian_filter as gf
    import rivers_v16 as rv
    st = dict(on=ON, version=VERSION, rate=round(RATE, 4), sea_mouths=0, target=0, planned=[], candidates=0)
    out['g2_plan'] = {}
    if not ON or not paths:
        out['gen3']['g2_plan'] = st
        return st
    h = out['h']
    g = gf(h, 3)
    mains = [i for i, p in enumerate(paths) if parents[i] is None and len(p) >= 80]
    rng = np.random.default_rng([int(seed), 4117])
    target = target_count(len(mains), rng)
    st.update(sea_mouths=len(mains), expect=round(RATE*len(mains), 2), target=target)
    if not target:
        out['gen3']['g2_plan'] = st
        return st
    falls = sorted(m['anchor']['top'][2] for m in library().values())       # OG fall tops above the sea
    cand, info = [], []
    for i in mains:
        p = paths[i]
        ground = gf(map_coordinates(g, [p[:, 1]*2, p[:, 0]*2], order=1), 8, mode='nearest')
        land = np.flatnonzero(ground > .3)
        if not len(land) or land[-1] < HOLD_LEN+HOLD_TOP+10:
            continue
        c = int(land[-1])
        water = np.minimum.accumulate(np.minimum(rv.isotonic_down(ground-.55), ground-.3))   # = carve_lines water
        a = c-HOLD_TOP
        u0 = max(a-HOLD_LEN-UP_MAX, 0)
        lvl_max = float(water[u0])
        info.append((i, c, round(lvl_max, 2)))
        if lvl_max >= HOLD_MIN:
            cand.append((lvl_max, i, c, water))
    st['candidates'] = len(cand)
    st['levels'] = info
    order = rng.permutation(len(cand))
    cand = sorted([cand[k] for k in order], key=lambda x: -x[0])
    for lvl_max, i, c, water in cand[:target]:
        want = float(np.clip(falls[int(rng.integers(len(falls)))], HOLD_MIN, 8.))
        lvl = min(max(want, PLATEAU_MIN), lvl_max)      # margin: F3 / bed conform lower the plateau a little
        a = c-HOLD_TOP
        u = int(np.flatnonzero(water[:a+1] >= lvl)[-1])                    # plateau starts where the water is lvl
        w = widths[i] if widths is not None else np.full(len(paths[i]), 6.)
        raised = _lift(out, paths[i], w, u, c, lvl)
        out['g2_plan'][i] = dict(coast=c, level=round(lvl, 2), start=u)
        st['planned'].append(dict(path=i, coast_point=c, plateau_m=round(lvl, 2), og_top_m=round(want, 2),
                                  plateau_tiles=round((c-u)/2., 1), raised_tiles=raised))
    if len(st['planned']) < target:
        st['shortfall'] = target-len(st['planned'])
    out['gen3']['g2_plan'] = st
    return st


def target_count(n_mouths, rng):
    """Waterfall mouths for n sea mouths: stochastic rounding of RATE x n (expectation = the OG share)."""
    return int(math.floor(RATE*n_mouths+rng.random()))


def _river_patch_on_line(out, pi, patch, start=0):
    """OG river / ford raster cells of the mouth window only on our spliced line (the OG river upstream of the
    section and beside the blend would stay as an orphan river system without spline - f1_raster_system_sources)."""
    from scipy.spatial import cKDTree
    N = out['area'].shape[0]
    P = out['river_paths'][pi]
    tree = cKDTree(P[:, :2])
    dropped = 0
    for k in range(start, len(patch['idx'])):
        idx = patch['idx'][k]
        ci, cj = np.divmod(np.asarray(idx), N)
        d, j = tree.query(np.column_stack([cj+.5, ci+.5]))
        far = d > P[j, 3]/2+1.5
        for key in ('river', 'ford'):
            a = np.array(patch[key][k])
            dropped += int(((a != 0) & far).sum()) if key == 'river' else 0
            a[far] = 0
            patch[key][k] = a
    return dropped


def apply(out, seed, size):
    """Waterfall mouths at cliff bays, OG share of the sea mouths (seed-driven)."""
    st = dict(on=ON, version=VERSION, rate=round(RATE, 4), sea_mouths=0, target=0, done=[], skipped=[], objects=0)
    out.setdefault('g2_mouths', [])
    if not ON or not out.get('river_paths') or not index():
        STATS['mouths'] = st
        return st
    mouths = [i for i in sea_mouths(out) if i in out.get('g2_plan', {})]     # the plan chose them (cliff bays)
    pl = out['gen3'].get('g2_plan') or {}
    target = len(mouths)
    st.update(sea_mouths=pl.get('sea_mouths', 0), expect=pl.get('expect', 0.), target=pl.get('target', 0), planned=target)
    if len(mouths) < len(out.get('g2_plan', {})):
        st['skipped'] += [(i, 'planned river does not end at the sea') for i in out['g2_plan'] if i not in mouths]
    if not target:
        STATS['mouths'] = st
        return st
    lib = list(index().values())
    mods = {m['id']: MouthModule(m['id']) for m in lib}
    cand = []
    for pi in mouths:
        P = out['river_paths'][pi]
        kc = coast_index(out, P)
        best, why = None, {}
        for k in range(max(kc-16, 20), min(kc+8, len(P)-1)+1, 2):      # OG spline end near our coast point
            for m in lib:
                for o in m['orients']:
                    f = _fit(out, P, m, mods[m['id']], o, k, why)
                    if f is not None and (best is None or f['score'] < best[0]['score']):
                        best = (f, m, o)
        if best is None:
            st['skipped'].append((pi, 'no mouth module fits the cliff bay', why))
        else:
            cand.append((best[0]['score'], pi, best))
    taken = []
    for score, pi, (f, m, o) in cand:
        mod = mods[m['id']]
        T = f['T']
        info = _splice_end(out, pi, mod, o, T)
        tmp = {k: [] for k in ('idx', 'area', 'river', 'ford', 'tree', 'env')}
        mod.paste(out, o, T, 0., CORE, FADE, tmp)
        info['river_cells_dropped'] = _river_patch_on_line(out, pi, tmp)
        if out.get('f1_src_patch') is not None:
            for key in tmp:
                out['f1_src_patch'][key].extend(tmp[key])
        objs = [ob for ob in mod.objects(o, T, 0.) if ob['guid'] in FX_GUIDS]
        for ob in objs:
            ob['g2'] = m['id']
        out.setdefault('f1_src_objects', []).extend(objs)
        out['g2_mouths'].append(dict(path=pi, T=[float(T[0]), float(T[1])], module=m['id']))
        taken.append(pi)
        st['done'].append(dict(path=pi, module=m['id'], src=m['src'], cls=m['cls'], orient=int(o), rot=int(o % 4)*90,
                               mirror=bool(o >= 4), T=[int(T[0]), int(T[1])], fall_m=m['drop'], objects=len(objs),
                               score=round(score, 2), resid_m=round(f['resid'], 2), sea_agree=round(f['agree'], 3),
                               dir_cos=round(f['cos'], 2), top_h=round(f['h_top'], 2), fx=m['fx'], **info))
    if len(taken) < st['target']:
        st['shortfall'] = st['target']-len(taken)
    st['objects'] = sum(d['objects'] for d in st['done'])
    STATS['mouths'] = st
    return st


if __name__ == '__main__':
    {'measure': measure, 'build': build}[sys.argv[1]]()
