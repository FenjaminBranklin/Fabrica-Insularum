"""M1 (tester + Orchestrator 20.11.2026): module library cut from the OG Latium islands (XL/L/M/S).

Ubisoft reuses the same building blocks several times, rotated.  M1 catalogues three module types in all 27
roman pool islands and cuts each into a self-contained, rotatable/mirrorable piece:

  quelle  spring = rock wall with waterfall / spray / basin at the head of an OG river: heights, displacement,
          materials, the waterfall/spray/audio objects, the first SEC tiles of the OG centre line
          (anchor: river start + flow direction)
  massiv  massif core = peak / ridge window with its rock material and the OG mine slots at its foot
          (anchor: foot ring = 32 rays at the foot level)
  fels    rock formation on a slope / edge / river bank (rock-material relief blob; OG has no rock prop
          objects - rocks are terrain + displacement + material, plus cliffcave decals)

Library format (work/m1/lib/, documented in reports/generator/m1-module.md):
  index.json           list of module records (metadata, objects, slots, anchors, valid orientations)
  <id>.npz             arrays in module-local coordinates, module centre = integer OG tile C, half-width R tiles
     h      (4R+1)^2 float32  vertex heights (0.5 tile) relative to the module reference level `ref`
     gdisp  (4R+1)^2 int16    game displacement      rdisp (4R+1)^2 uint8  render displacement
     area, trees, river, ford, rockw, env            (2R)^2 tile grids
     grit   (4R)^2 uint8       ids (8R)^2 uint32 packed 6-layer material ids    alpha (16R)^2 uint32
Orientation o = 0..7: o >= 4 mirrors local x first, then rotates by (o % 4)*90 deg (slots_v112.rot sense).
Module(...).paste(out, o, T, c, core, fade, patch) blends the module into a generator terrain dict exactly like
slots_v112.paste (hard core, smooth fade = seam zone at the slope foot, like the coast).

    python module_m1.py analyse      -> work/m1/analyse.json  (catalogue + repetition check)
    python module_m1.py build        -> work/m1/lib/
"""
import json
import math
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import ogdata                     # first: puts work/python-packages (scipy) + native_io on sys.path
import numpy as np
from native_io import db, attributes
from scipy.ndimage import gaussian_filter as gf, maximum_filter, label, binary_dilation, distance_transform_edt as edt

BASE = Path(__file__).resolve().parent
WORK = BASE/'work/m1'
LIB = WORK/'lib'
VERSION = 'm1.1'
ON = os.environ.get('M1_MODULES', '') == '1'      # probe switch: massif core (not accepted yet, M1 report 4)
# G2: library springs at every river head in the normal build (GUI / map path) - on by default
SPRINGS_ON = os.environ.get('M1_SPRINGS', '') != '0'
G2_VERSION = 'g2b.3'      # T2: the spring paste keeps the donor's whole OG pool (bed + rim); later slot windows keep it too
# G2 relaxation passes for heads the strict M1 fit leaves without a module: (min path points, cos, source spacing,
# distance to other rivers, module filter) - the strict pass first, a head stays without module only if none fits
PASSES = ((4*26, .5, 40., 25., 'strict', .32), (2*26+10, .2, 30., 17., 'all', .27), (2*26, -.2, 28., 15., 'all', 0.))

SEC = 26.              # tiles of OG centre line kept with a spring
OBJ_R = 15.            # water objects this close to an OG spring belong to it
SPRING_R = 22          # half-width of a spring module (tiles; >= paste fade 20 + 2)
MASSIF_R = 30          # half-width of a massif module
FELS_R = 12            # half-width of a rock formation module
MINE_G = (2882, 37926)
RIVER_G = (2969, 38471)
CLASS = {'extralarge': 'XL', 'large': 'L', 'medium': 'M', 'small': 'S'}


# ------------------------------------------------------------------ OG islands (all 27)
def og_names():
    names = list(ogdata.NAMES)                    # hotfix 0.12.4 (#2): island folders only
    names += sorted(p.name for p in (BASE/'work/r3/decoded').iterdir() if p.name not in names)
    return [n for n in names if n.startswith('roman_island_')]


def cls_of(name):
    return CLASS[name.split('_')[2]]


class OG:
    """Light OG island: cached grids + gamedata + full-resolution material maps."""
    def __init__(self, name):
        self.name, self.cls = name, cls_of(name)
        dec = ogdata.DECODED/name
        self.dec = dec if dec.exists() else BASE/'work/r3/decoded'/name
        cache = ogdata.CACHE/f'{name}.npz'
        if not cache.exists():
            cache = BASE/'work/r3/cache'/f'{name}.npz'
        with np.load(cache) as z:
            self.__dict__.update({k: z[k] for k in z.files})
        extra = cache.with_name(f'{name}-extra.npz')
        with np.load(extra) as z:
            self.grit2 = z['grit2']
        self.n = self.h.shape[0]//2
        self.th = self.h[:-1:2, :-1:2]
        self._game = None

    @property
    def game(self):
        if self._game is None:
            self._game = db.parse((self.dec/'gamedata.data').read_bytes())
        return self._game

    def matdir(self):
        hit = list(ogdata.RAW.rglob(self.name+'.a7m'))
        if hit:
            return hit[0].parent/'_gamedata'/self.name/'materialmaps'
        return WORK/'og-raw'/'data/base/provinces/roman/islands/pool'/self.name/'_gamedata'/self.name/'materialmaps'

    def mats(self):
        d = self.matdir()/'0'
        return ogdata.dds_u4(d/'matalpha.dds'), ogdata.dds_u4(d/'matid.dds')

    def env(self):
        e = np.frombuffer(ogdata.field(self.game, 'val', 'EnvironmentGRid'), 'u1')
        m = int(round(np.sqrt(len(e))))
        return e[:m*m].reshape(m, m)


def og_objects(game):
    """All OG objects with pose: dict(oid, guid, pos (x, y, z), dir, quat, scale, cfg)."""
    import slots_r3b as S3
    out = []
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        for oid, (j, fin, guid) in S3._object_ranges(doc).items():
            rec = dict(oid=int(oid), guid=int(guid), pos=None, dir=None, quat=None, scale=None, cfg=None)
            for r in rows:
                if not j < r[0] < fin:
                    continue
                if r[1] == 'Position' and len(r[2]) == 12 and rec['pos'] is None:
                    rec['pos'] = struct.unpack('<fff', r[2])
                elif r[1] == 'Direction' and len(r[2]) == 4 and rec['dir'] is None:
                    rec['dir'] = struct.unpack('<f', r[2])[0]
                elif r[1] == 'Orientation' and len(r[2]) == 16 and rec['quat'] is None:
                    rec['quat'] = struct.unpack('<ffff', r[2])
                elif r[1] in ('Scale', 'Scaling') and len(r[2]) in (4, 12) and rec['scale'] is None:
                    rec['scale'] = struct.unpack('<%df' % (len(r[2])//4), r[2])
                elif r[1] == 'ConfigFilename' and rec['cfg'] is None:
                    c = r[2]
                    rec['cfg'] = c.decode('utf-16-le', 'replace') if len(c) > 1 and c[1] == 0 else c.decode('latin1')
            if rec['pos'] is not None:
                out.append(rec)
    return out


def _cfgname(o):
    c = (o.get('cfg') or '').replace(chr(92), '/').lower()
    return c.rsplit('/', 1)[-1].replace('.cfg', '') if c else 'guid%d' % o['guid']


def is_water_fx(o):
    c = (o.get('cfg') or '').replace(chr(92), '/').lower()
    return o['guid'] in (69133, 69134) or (o['guid'] == 37676 and 'effects/water' in c)


def is_rock_decal(o):
    c = (o.get('cfg') or '').replace(chr(92), '/').lower()
    return o['guid'] == 37676 and ('cliffcave' in c or '/rock' in c or 'cliff' in c or 'stone' in c)


# ------------------------------------------------------------------ orientation transforms
def xf(v, o):
    """Module-local (x, z) -> oriented (x, z)."""
    import slots_v112 as S
    v = np.array(v, float)
    if o >= 4:
        v[..., 0] = -v[..., 0]
    return S.rot(v, o % 4)


def xf_inv(v, o):
    import slots_v112 as S
    v = S.rot(np.asarray(v, float), -(o % 4))
    if o >= 4:
        v = v.copy()
        v[..., 0] = -v[..., 0]
    return v


def xf_dir(a, o):
    """Direction angle (from +x towards +z) under the orientation."""
    if o >= 4:
        a = math.pi-a
    return (a+(o % 4)*math.pi/2) % (2*math.pi)


def yaw_only(q):
    return q is None or (abs(q[0]) < 1e-3 and abs(q[2]) < 1e-3)


# ------------------------------------------------------------------ analysis
def _river_lines(game):
    import slots_v112 as S
    return S._river_lines(game)


def _arc(L):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(L[:, :2], axis=0).T))]


def find_springs(I, objs, lines):
    """OG river heads with a visible waterfall / spray / basin (water effect objects at the spring)."""
    fx = [o for o in objs if is_water_fx(o)]
    res = []
    for li, L in enumerate(lines):
        s = _arc(L)
        if s[-1] < 30:
            continue
        sp = L[0, :2]
        near = [o for o in fx if math.hypot(o['pos'][0]-sp[0], o['pos'][2]-sp[1]) <= OBJ_R]
        sel = s <= SEC
        drop = float(L[0, 2]-L[sel][-1, 2])
        x, z = int(sp[0]), int(sp[1])
        win = I.th[max(z-20, 0):z+21, max(x-20, 0):x+21]
        relief = float(win.max()-np.percentile(win[win > 0], 10)) if (win > 0).any() else 0.
        res.append(dict(line=li, spring=[round(float(v), 2) for v in L[0, :3]], length=round(float(s[-1]), 1),
                        drop26=round(drop, 2), relief40=round(relief, 1), fx=len(near),
                        fx_names=sorted(_cfgname(o) for o in near),
                        waterfall=bool(near) and any(o['guid'] == 37676 for o in near) and drop >= 1.,
                        dir=[round(float(v), 3) for v in (L[min(int(np.searchsorted(s, SEC)), len(L)-1), :2]-sp)]))
    return res


def find_massifs(I, objs):
    """Peaks: maxima of the smoothed tile height (41-tile neighbourhood), high and prominent."""
    th = np.where(I.th > 0, I.th, 0.)
    sm = gf(th, 3)
    top = float(sm.max())
    peaks = (sm == maximum_filter(sm, size=41)) & (sm >= max(9., .55*top))
    mines = [o for o in objs if o['guid'] in MINE_G]
    coast = edt(I.th > 0)
    res = []
    for z, x in np.argwhere(peaks):
        win = th[max(z-40, 0):z+41, max(x-40, 0):x+41]
        foot = float(np.percentile(win[win > 0], 20)) if (win > 0).any() else 0.
        if sm[z, x]-foot < 8:
            continue
        near = [o for o in mines if math.hypot(o['pos'][0]-x-.5, o['pos'][2]-z-.5) <= MASSIF_R+6]
        rw = I.rockw[max(z-12, 0):z+13, max(x-12, 0):x+13]
        res.append(dict(peak=[int(x), int(z)], h=round(float(th[z, x]), 2), foot=round(foot, 2),
                        prominence=round(float(sm[z, x]-foot), 2), rock=round(float(rw.mean()), 3),
                        coast_dist=round(float(coast[z, x]), 1), mines=len(near)))
    res.sort(key=lambda r: -r['prominence'])
    return res


def find_rocks(I, objs, massifs):
    """Rock formations: rock-material steep blobs on slopes / edges / river banks (not coast, not massif core)."""
    land = I.th > .5
    coast = edt(land)
    rock = (I.rockw > .55) & (I.slope > .8) & land & (coast > 10)
    for m in massifs:
        x, z = m['peak']
        zz, xx = np.ogrid[:I.n, :I.n]
        rock &= np.hypot(xx-x, zz-z) > 22
    lab, nl = label(binary_dilation(rock, iterations=1))
    decals = [o for o in objs if is_rock_decal(o)]
    res = []
    for k in range(1, nl+1):
        m = lab == k
        a = int(m.sum())
        if not 25 <= a <= 500:
            continue
        zz, xx = np.nonzero(m)
        cx, cz = int(round(xx.mean())), int(round(zz.mean()))
        if not FELS_R+2 < cx < I.n-FELS_R-2 or not FELS_R+2 < cz < I.n-FELS_R-2:
            continue
        rd = float(I.rdist[cz, cx]) if hasattr(I, 'rdist') else float(np.min(edt(~I.river)[zz, xx]) if I.river.any() else 40)
        smax = float(I.slope[m].max())
        kind = 'ufer' if rd < 8 else ('kante' if smax > 2.5 else 'hang')
        nd = sum(1 for o in decals if abs(o['pos'][0]-cx) < FELS_R and abs(o['pos'][2]-cz) < FELS_R)
        res.append(dict(centre=[cx, cz], area=a, kind=kind, slope_max=round(smax, 2), river_dist=round(rd, 1),
                        relief=round(float(I.th[m].max()-I.th[m].min()), 2), decals=nd))
    res.sort(key=lambda r: -r['relief'])
    return res


def analyse():
    rows = {}
    for name in og_names():
        I = OG(name)
        I.rdist = np.minimum(edt(~I.river), 40) if I.river.any() else np.full(I.th.shape, 40.)
        objs = og_objects(I.game)
        lines = _river_lines(I.game)
        springs = find_springs(I, objs, lines)
        massifs = find_massifs(I, objs)
        rocks = find_rocks(I, objs, massifs)
        fx = [o for o in objs if is_water_fx(o)]
        rows[name] = dict(cls=I.cls, n=I.n, rivers=len(lines), springs=springs, massifs=massifs, rocks=rocks,
                          water_fx=len(fx), rock_decals=sum(is_rock_decal(o) for o in objs), objects=len(objs),
                          mines=sum(o['guid'] in MINE_G for o in objs), river_slots=sum(o['guid'] in RIVER_G for o in objs))
        print(name, I.cls, 'rivers', len(lines), 'springs/wf', len(springs), sum(s['waterfall'] for s in springs),
              'massifs', len(massifs), 'rocks', len(rocks), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK/'analyse.json').write_text(json.dumps(rows, indent=1))
    return rows


# ------------------------------------------------------------------ cut-out
def _cut(I, C, R, mats=True):
    """Arrays of the square window (half-width R tiles) around integer OG tile C in module-local layout."""
    cx, cz = int(C[0]), int(C[1])
    n = I.n

    def win(a, res, pad=0):
        lo_z, lo_x = res*(cz-R), res*(cx-R)
        size = res*2*R+pad
        out = np.zeros((size, size), a.dtype)
        z0, x0 = max(lo_z, 0), max(lo_x, 0)
        z1, x1 = min(lo_z+size, a.shape[0]), min(lo_x+size, a.shape[1])
        out[z0-lo_z:z1-lo_z, x0-lo_x:x1-lo_x] = np.asarray(a[z0:z1, x0:x1])
        return out
    d = dict(h=win(I.gh.astype(np.float32), 2, 1), gdisp=win(I.gdisp, 2, 1), rdisp=win(I.rdisp, 2, 1),
             area=win(I.area, 1), trees=win(I.trees, 1), river=win(I.river, 1), ford=win(I.ford, 1),
             rockw=win(I.rockw.astype(np.float32), 1), grit=win(I.grit2, 2))
    e = I.env()
    em = e.shape[0]
    ii, jj = np.mgrid[cz-R:cz+R, cx-R:cx+R]
    d['env'] = e[np.clip(ii*em//n, 0, em-1), np.clip(jj*em//n, 0, em-1)]
    if mats:
        A, D = I.mats()
        d['ids'] = win(D, D.shape[0]//n)
        d['alpha'] = win(A, A.shape[0]//n)
    return d


def _rel_obj(o, C, ref):
    return dict(oid=o['oid'], guid=o['guid'], cfg=_cfgname(o), x=round(o['pos'][0]-C[0], 3), y=round(o['pos'][1]-ref, 3),
                z=round(o['pos'][2]-C[1], 3), dir=o['dir'], quat=o['quat'], scale=o['scale'])


FOOT_SLOT_R = 1.8


def _dry_r(habs, R):
    """Largest radius (tiles) around the module centre that is OG land (> .3 m) everywhere: no sea is pasted."""
    n = habs.shape[0]
    ii, jj = np.mgrid[:n, :n]
    d = np.hypot(ii-(n-1)/2, jj-(n-1)/2)/2
    wet = d[habs <= .3]
    return round(float(min(wet.min() if len(wet) else R, R)), 1)


def _orients(objs):
    """Rotations are always valid; mirrors only when every object is upright (yaw-only orientation)."""
    return list(range(8)) if all(yaw_only(o['quat']) for o in objs) else [0, 1, 2, 3]


def build():
    rows = json.loads((WORK/'analyse.json').read_text())
    LIB.mkdir(parents=True, exist_ok=True)
    index = []
    for name, row in rows.items():
        I = OG(name)
        objs = og_objects(I.game)
        lines = _river_lines(I.game)
        slots = [o for o in objs if o['guid'] in MINE_G+RIVER_G]
        short = I.cls+name.rsplit('_', 1)[-1]
        # springs with a real waterfall
        for sp in [s for s in row['springs'] if s['waterfall']]:
            L = lines[sp['line']]
            s = _arc(L)
            sec = L[s <= SEC].copy()
            jc = int(np.searchsorted(s, 9.))
            C = np.rint(L[jc, :2]).astype(int)
            ref = float(sec[-1, 2])                       # reference = water level at the foot of the fall
            R = SPRING_R
            near = [o for o in objs if (is_water_fx(o) or is_rock_decal(o)) and abs(o['pos'][0]-C[0]) <= R-1
                    and abs(o['pos'][2]-C[1]) <= R-1 and (is_rock_decal(o) or
                    math.hypot(o['pos'][0]-L[0, 0], o['pos'][2]-L[0, 1]) <= OBJ_R)]
            mid = '%s-q%d' % (short, sp['line'])
            d = _cut(I, C, R)
            d['h'] -= ref
            d['section'] = np.column_stack([sec[:, 0]-C[0], sec[:, 1]-C[1], sec[:, 2]-ref, sec[:, 3]]).astype(np.float32)
            np.savez_compressed(LIB/f'{mid}.npz', **d)
            fdir = sec[-1, :2]-sec[0, :2]
            index.append(dict(id=mid, type='quelle', src=name, cls=I.cls, C=C.tolist(), R=R, ref=round(ref, 3),
                              core=13., fade=20., objects=[_rel_obj(o, C, ref) for o in near],
                              slots=[dict(kind='mine' if o['guid'] in MINE_G else 'river', guid=o['guid'], x=round(o['pos'][0]-C[0], 2),
                                          z=round(o['pos'][2]-C[1], 2), dir=o['dir']) for o in slots
                                     if abs(o['pos'][0]-C[0]) < R and abs(o['pos'][2]-C[1]) < R],
                              anchor=dict(spring=[round(float(sec[0, 0]-C[0]), 3), round(float(sec[0, 1]-C[1]), 3),
                                                  round(float(sec[0, 2]-ref), 3)],
                                          flow=[round(float(v), 4) for v in fdir/max(np.linalg.norm(fdir), 1e-6)],
                                          foot=[round(float(sec[-1, 0]-C[0]), 3), round(float(sec[-1, 1]-C[1]), 3)]),
                              dry_r=_dry_r(d['h']+ref, R), orients=_orients(near), drop=round(float(sec[0, 2]-sec[-1, 2]), 2),
                              spring_wl=round(float(sec[0, 2]), 2), fx=sp['fx_names']))
        # massif cores (up to 3 per island, most prominent)
        for k, m in enumerate(row['massifs'][:3]):
            C = np.array(m['peak'])
            R = MASSIF_R
            if not R < C[0] < I.n-R or not R < C[1] < I.n-R:
                continue
            ref = m['foot']
            d = _cut(I, C, R)
            d['h'] -= ref
            hh = d['h'][::2, ::2]
            ring = []
            for a in np.linspace(0, 2*math.pi, 32, endpoint=False):
                rr = R-1
                for r in np.arange(2, R-1, .5):
                    x, z = int(R+r*math.cos(a)), int(R+r*math.sin(a))
                    if hh[z, x] <= .25*m['prominence']:
                        rr = r
                        break
                ring.append([round(rr*math.cos(a), 2), round(rr*math.sin(a), 2)])
            near = [o for o in objs if is_rock_decal(o) and abs(o['pos'][0]-C[0]) < R and abs(o['pos'][2]-C[1]) < R]
            mid = '%s-m%d' % (short, k)
            np.savez_compressed(LIB/f'{mid}.npz', **d)
            rr = [math.hypot(*p) for p in ring]
            index.append(dict(id=mid, type='massiv', src=name, cls=I.cls, C=C.tolist(), R=R, ref=round(ref, 3),
                              core=float(min(R-8, max(14., np.percentile(rr, 50)))), fade=float(R-1),
                              objects=[_rel_obj(o, C, ref) for o in near],
                              # OG mines sit 35-50 tiles from the summit: foot slots up to FOOT_SLOT_R*R (inside=False
                              # = outside the pasted window, a planned position for the slot stage)
                              slots=[dict(kind='mine' if o['guid'] in MINE_G else 'river', guid=o['guid'], x=round(o['pos'][0]-C[0], 2),
                                          z=round(o['pos'][2]-C[1], 2), dir=o['dir'],
                                          inside=bool(math.hypot(o['pos'][0]-C[0], o['pos'][2]-C[1]) < R)) for o in slots
                                     if math.hypot(o['pos'][0]-C[0], o['pos'][2]-C[1]) < FOOT_SLOT_R*R],
                              anchor=dict(peak=[0, 0, round(m['h']-ref, 2)], foot_ring=ring),
                              dry_r=_dry_r(d['h']+ref, R),
                              orients=_orients(near), prominence=m['prominence'], rock=m['rock'], coast_dist=m['coast_dist']))
        # rock formations (up to 4 per island)
        for k, r in enumerate(row['rocks'][:4]):
            C = np.array(r['centre'])
            R = FELS_R
            win = I.th[C[1]-R:C[1]+R, C[0]-R:C[0]+R]
            ref = float(np.percentile(win, 20))
            d = _cut(I, C, R)
            d['h'] -= ref
            near = [o for o in objs if is_rock_decal(o) and abs(o['pos'][0]-C[0]) < R and abs(o['pos'][2]-C[1]) < R]
            mid = '%s-f%d' % (short, k)
            np.savez_compressed(LIB/f'{mid}.npz', **d)
            index.append(dict(id=mid, type='fels', kind=r['kind'], src=name, cls=I.cls, C=C.tolist(), R=R, ref=round(ref, 3),
                              core=7., fade=float(R-1), objects=[_rel_obj(o, C, ref) for o in near], slots=[],
                              anchor=dict(base=[0, 0]), dry_r=_dry_r(d['h']+ref, R), orients=_orients(near), relief=r['relief'], area=r['area']))
        print(name, 'modules', sum(1 for m in index if m['src'] == name), flush=True)
    (LIB/'index.json').write_text(json.dumps(dict(version=VERSION, modules=index), indent=1))
    return index


# ------------------------------------------------------------------ loader
_INDEX = {}


def index():
    if not _INDEX:
        _INDEX.update({m['id']: m for m in json.loads((LIB/'index.json').read_text())['modules']})
    return _INDEX


# T2 (tester 22.11. g2b-1 "der see ist noch ohne ruecken"): the spring paste kept the exact OG terrain only inside the
# SPRING_CORE disc (13 tiles) around the module centre and cross-faded to our relief up to SPRING_FADE.  The spliced
# OG water spline (_splice keeps the first 60 % of the section in place, with its OG widths) and the OG pool are not
# centred on the module: L01-q2's 20 m pool reaches 19.5 tiles from the centre and its bed continues 10 tiles
# upstream of the spline head, so the back half of the bed and its rim lay in the fade ring.  Wherever our relief
# was lower the rim was blended away and the water plane hung over open ground.  The paste weight now also covers
# the donor's own water body - the ribbon of the unbent section plus the pool upstream of the spline head - with
# POOL_RIM tiles of OG bank around it, fading to our relief over POOL_FADE tiles (inside the module window).
POOL_KEEP_ON = os.environ.get('T2_POOL_OFF', '') != '1'
POOL_RIM = 2.5         # tiles of exact OG bank around the water body (OG rims rise 1.5-3 m within 2-3 tiles)
POOL_FADE = 4.         # tiles: bank -> our relief
SPLICE_BEND = .6       # quelle_f1._splice: the section stays in its OG place up to this share of its length


class Module:
    def __init__(self, mid):
        self.meta = index()[mid]
        self.id, self.type, self.R = mid, self.meta['type'], self.meta['R']
        with np.load(LIB/f'{mid}.npz') as z:
            self.a = {k: z[k] for k in z.files}
        self._keep = None

    def water_body(self):
        """T2: module-local vertex mask (h grid) of the donor's own OG water: the ribbon (half width) of the section
        part that stays in place after the splice and the pool's continuation upstream of the spline head."""
        h = self.a['h']
        s = np.array(self.a['section'], float)
        if len(s) > 1 and s[0, 3] == 10.:
            s[0, 3] = s[1, 3]
        n, R = h.shape[0], self.R
        ii, jj = np.mgrid[:n, :n]
        v = np.stack([jj/2.-R, ii/2.-R], -1).reshape(-1, 2)
        route = np.r_[0., np.cumsum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1))]
        keep = route <= SPLICE_BEND*route[-1]
        st = np.arange(0., route[keep][-1]+1e-6, .25)
        dense = np.column_stack([np.interp(st, route, s[:, q]) for q in range(4)])
        from scipy.spatial import cKDTree
        d, j = cKDTree(dense[:, :2]).query(v, k=min(16, len(dense)))
        d, j = np.atleast_2d(d.T).T, np.atleast_2d(j.T).T
        ribbon = ((d-dense[j, 3]/2) <= 0).any(1).reshape(n, n)
        # the OG pool continues upstream of the spline head by about its half width (L01-q2: bed -0.9 m for 9 tiles
        # behind the head, rim 10-12 tiles behind it): a round cap of the head width
        cap = (np.hypot(v[:, 0]-s[0, 0], v[:, 1]-s[0, 1]) <= s[0, 3]/2).reshape(n, n)
        return ribbon | cap

    def keep_weight(self):
        """T2: paste weight (module-local h grid) that holds the OG water body with its bank; 0 near the window edge
        (the module arrays end there)."""
        if getattr(self, '_keep', None) is None:       # (muendung_g2.MouthModule has its own __init__)
            n, R = self.a['h'].shape[0], self.R
            if not POOL_KEEP_ON or self.type != 'quelle':
                self._keep = np.zeros((n, n), np.float32)
            else:
                import slots_v112 as S
                dist = edt(~self.water_body())/2.
                ii, jj = np.mgrid[:n, :n]
                cheb = np.maximum(np.abs(jj/2.-R), np.abs(ii/2.-R))
                w = (1-S.smooth((dist-POOL_RIM)/POOL_FADE))*(1-S.smooth((cheb-(R-4.))/3.))
                self._keep = w.astype(np.float32)
        return self._keep

    def sample_keep(self, u):
        """T2 keep weight at module-local points u (bilinear on the vertex grid, 0 outside the window)."""
        from scipy.ndimage import map_coordinates
        u = np.asarray(u, float)
        if not u.size:
            return np.zeros(u.shape[:-1], np.float32)
        return map_coordinates(self.keep_weight(), [(u[..., 1]+self.R)*2, (u[..., 0]+self.R)*2], order=1,
                               mode='constant', cval=0.)

    # vertex / cell lookups in module-local coordinates (x, z) relative to the module centre
    def sample(self, key, u):
        a = self.a[key]
        res = a.shape[0]/(2*self.R) if key not in ('h', 'gdisp', 'rdisp') else 2
        if key in ('h', 'gdisp', 'rdisp'):
            i = np.clip(np.rint((u[..., 1]+self.R)*2).astype(int), 0, a.shape[0]-1)
            j = np.clip(np.rint((u[..., 0]+self.R)*2).astype(int), 0, a.shape[1]-1)
        else:
            i = np.clip(np.floor((u[..., 1]+self.R)*res).astype(int), 0, a.shape[0]-1)
            j = np.clip(np.floor((u[..., 0]+self.R)*res).astype(int), 0, a.shape[1]-1)
        return a[i, j]

    def oriented(self, o):
        """Arrays and metadata rotated / mirrored (for catalogue and checks): np-array layout [z, x]."""
        k = o % 4
        out = {}
        for key, v in self.a.items():
            if v.ndim != 2 or key == 'section':
                continue
            w = v[:, ::-1] if o >= 4 else v
            out[key] = np.rot90(w, -k) if k else w   # rot +90 in the Direction sense = (x,z)->(-z,x)
        return out

    def objects(self, o, T, c):
        """Object specs for quelle_f1.clone_objects (new pose in target coordinates)."""
        res = []
        for ob in self.meta['objects']:
            q = xf(np.array([ob['x'], ob['z']]), o)+T
            res.append(dict(src=self.meta['src'], oid=ob['oid'], guid=ob['guid'], dk=(o % 4)*math.pi/2, mirror=o >= 4,
                            pos=[float(q[0]), float(ob['y']+c), float(q[1])], m1=self.id))
        return res

    def paste(self, out, o, T, c, core, fade, patch):
        """Blend the oriented module (centre at target tile T, height offset c) into the terrain dict `out`."""
        import slots_v112 as S
        N = out['area'].shape[0]
        T = np.asarray(T, float)
        R = int(fade)+2
        i0 = np.arange(max(0, int(2*(T[1]-R))), min(2*N+1, int(2*(T[1]+R))+1))
        j0 = np.arange(max(0, int(2*(T[0]-R))), min(2*N+1, int(2*(T[0]+R))+1))
        ii, jj = np.meshgrid(i0, j0, indexing='ij')
        q = np.stack([jj/2., ii/2.], -1)
        d = np.hypot(q[..., 0]-T[0], q[..., 1]-T[1])
        u = xf_inv(q-T, o)
        kp = self.sample_keep(u)
        w = np.maximum(1-S.smooth((d-core)/(fade-core)), kp)      # T2: + the OG pool and its rim
        out['h'][ii, jj] = out['h'][ii, jj]*(1-w)+(self.sample('h', u)+c)*w
        if kp.any():              # T2: slots_v112.paste (later) keeps these heights - its window must not cut the rim
            K = out.setdefault('m1_pool_keep', np.zeros(out['h'].shape, np.float32))
            K[ii, jj] = np.maximum(K[ii, jj], kp)
        hard = w > .5
        out['gdisp'][ii[hard], jj[hard]] = self.sample('gdisp', u[hard])
        out['rdisp'][ii[hard], jj[hard]] = self.sample('rdisp', u[hard])
        self._paste_mats(out, o, T, core, fade)
        cells = None
        for key, res, mkey in (('area', 1, 'area'), ('trees', 1, 'trees'), ('grit', 2, 'grit')):
            lim = out[key].shape[0]
            lo_z, hi_z = max(0, int((T[1]-fade-1)*res)), min(lim, int((T[1]+fade+1)*res)+1)
            lo_x, hi_x = max(0, int((T[0]-fade-1)*res)), min(lim, int((T[0]+fade+1)*res)+1)
            ci, cj = np.meshgrid(np.arange(lo_z, hi_z), np.arange(lo_x, hi_x), indexing='ij')
            qq = np.stack([(cj+.5)/res, (ci+.5)/res], -1)
            dd = np.hypot(qq[..., 0]-T[0], qq[..., 1]-T[1])
            uall = xf_inv(qq-T, o)
            sel = np.maximum(1-S.smooth((dd-core)/(fade-core)), self.sample_keep(uall)) > .5
            uu = uall[sel]
            out[key][ci[sel], cj[sel]] = self.sample(mkey, uu).astype(out[key].dtype)
            if key == 'area':
                cells = (ci[sel], cj[sel], uu)
        if patch is not None and cells is not None:
            ci, cj, uu = cells
            patch['idx'].append(ci*N+cj)
            patch['area'].append(self.sample('area', uu).astype('<u2'))
            patch['river'].append(self.sample('river', uu))
            patch['ford'].append(self.sample('ford', uu))
            patch['tree'].append(self.sample('trees', uu))
            patch['env'].append(self.sample('env', uu))
        return T

    def _paste_mats(self, out, o, T, core, fade):
        import slots_v112 as S
        lim = out['ids'].shape[0]
        lo_z, hi_z = max(0, int((T[1]-fade-1)*4)), min(lim, int((T[1]+fade+1)*4)+1)
        lo_x, hi_x = max(0, int((T[0]-fade-1)*4)), min(lim, int((T[0]+fade+1)*4)+1)
        ci, cj = np.meshgrid(np.arange(lo_z, hi_z), np.arange(lo_x, hi_x), indexing='ij')
        ci, cj = ci.ravel(), cj.ravel()
        ti = (2*ci[:, None]+np.array([0, 0, 1, 1])).ravel()
        tj = (2*cj[:, None]+np.array([0, 1, 0, 1])).ravel()
        qt = np.stack([(tj+.5)/8, (ti+.5)/8], -1)
        wt = np.maximum(1-S.smooth((np.hypot(qt[:, 0]-T[0], qt[:, 1]-T[1])-core)/(fade-core)),
                        self.sample_keep(xf_inv(qt-T, o)))
        use = wt.reshape(-1, 4).max(1) > 1e-3
        if not use.any():
            return
        ci, cj = ci[use], cj[use]
        sel = np.repeat(use, 4)
        ti, tj, qt, wt = ti[sel], tj[sel], qt[sel], wt[sel]
        uq = xf_inv(qt-T, o)
        gid, gal = self.sample('ids', uq), self.sample('alpha', uq)
        # T2: the ring in the engine's weight model (boden_t1), like the slot windows
        ids, alpha = S.blend_encode(np.repeat(np.asarray(out['ids'])[ci, cj], 4), np.asarray(out['alpha'])[ti, tj],
                                    gid, gal, wt)
        full = wt.reshape(-1, 4).min(1) >= .999
        ids = np.where(full, gid.reshape(-1, 4)[:, 0], ids)
        alpha = np.where(full[:, None], gal.reshape(-1, 4), alpha)
        out['ids'][ci, cj] = ids.astype(out['ids'].dtype)
        out['alpha'][ti, tj] = alpha.ravel().astype(out['alpha'].dtype)


def modules(kind=None):
    return [m for m in index().values() if kind is None or m['type'] == kind]



# ------------------------------------------------------------------ probe / generator use
SPRING_CORE, SPRING_FADE = 13., 20.
DROP_MIN = 2.
DRY_MIN = .5
STATS = {}


def _spring_fit(out, P, m, mod, o, lift=0., fit_join=False):
    """quelle_f1._fit for a library module in orientation o -> (score, T, c, cos, resid, section) or None."""
    from fluss_f1 import SRC_ABOVE_MIN, SRC_BANK_MIN
    import quelle_f1 as Q
    N = out['area'].shape[0]
    a = m['anchor']
    sp_l = np.array(a['spring'][:2])
    T = np.rint(P[0, :2]-xf(sp_l, o))
    R = SPRING_CORE
    if not (R+2 < T[0] < N-R-2 and R+2 < T[1] < N-R-2):
        return None
    ii, jj = np.mgrid[int(2*(T[1]-R)):int(2*(T[1]+R))+1:2, int(2*(T[0]-R)):int(2*(T[0]+R))+1:2]
    q = np.stack([jj/2., ii/2.], -1)
    inside = np.hypot(q[..., 0]-T[0], q[..., 1]-T[1]) <= R
    ours = out['h'][ii, jj][inside]
    if (ours < DRY_MIN).any():
        return None
    og = mod.sample('h', xf_inv(q-T, o))[inside]
    c = float(np.median(ours-og))
    x, z = np.floor(P[0, :2]).astype(int)
    hc = out['h'][1::2, 1::2]
    zz, xx = np.ogrid[max(z-40, 0):min(z+41, len(hc)), max(x-40, 0):min(x+41, len(hc))]
    land = hc[max(z-40, 0):min(z+41, len(hc)), max(x-40, 0):min(x+41, len(hc))]
    lower = land[(land > 0) & (np.hypot(xx-x, zz-z) <= 40)]
    spt = xf(sp_l, o)+T
    bank = og[np.hypot(*(q[inside]-spt).T) <= 4.5]
    if not len(lower) or not len(bank):
        return None
    sec = mod.a['section']
    section = xf(sec[:, :2], o)+T
    required = max(SRC_BANK_MIN, np.percentile(lower, 10)+SRC_ABOVE_MIN+1.)-float(bank.max())
    target_level = P[Q._join_index(P, section[-1]), 2]
    c = max(c, required, SRC_BANK_MIN-float(sec[0, 2]), target_level+DROP_MIN+.5-float(sec[0, 2]))
    if fit_join:
        # Fit the donor's bed and water together. A low donor foot would otherwise be
        # inundated when the spline meets the preserved downstream water level.
        c = max(c, target_level-float(sec[:, 2].min()))
    c += lift
    resid = float(np.sqrt(np.mean((ours-og-c)**2)))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
    j = min(len(P)-1, int(np.searchsorted(s, SEC)))
    av, bv = section[-1]-section[0], P[j, :2]-P[0, :2]
    cos = float(np.dot(av, bv)/max(np.linalg.norm(av)*np.linalg.norm(bv), 1e-6))
    # G2: F1 massif share after the paste (fluss_f1.Massif.hi: 25-tile box around the spring higher than the plain
    # base + SRC_ABOVE_MIN) - the finished-terrain audit removes rivers whose spring fails it
    from fluss_f1 import SRC_ABOVE_MIN as AB
    sx, sz = int(spt[0]), int(spt[1])
    bz, bx = np.mgrid[max(sz-12, 0):min(sz+13, len(hc)), max(sx-12, 0):min(sx+13, len(hc))]
    qb = np.stack([bx+.5, bz+.5], -1).astype(float)
    wb = 1-_smooth_s((np.hypot(qb[..., 0]-T[0], qb[..., 1]-T[1])-R)/(SPRING_FADE-R))
    hb = hc[bz, bx]*(1-wb)+(mod.sample('h', xf_inv(qb-T, o))+c)*wb
    hi = float((hb > np.percentile(lower, 10)+AB).mean())
    return resid+6.*(1-cos), T, c, cos, resid, section, hi


def _smooth_s(t):
    import slots_v112 as S
    return S.smooth(t)


def spring_basin(section):
    """Measure the donor's near-level upper pool before the first half-metre of drop."""
    route = np.r_[0., np.cumsum(np.linalg.norm(np.diff(section[:, :2], axis=0), axis=1))]
    drop = np.maximum.accumulate(section[0, 2]-section[:, 2])
    pool = route <= min(8., np.interp(.5, drop, route))
    s, w = route[pool], section[pool, 3]
    area = float(np.sum(np.diff(s)*(w[:-1]+w[1:])*.5))
    return float(w.max()), area


# G2b: only donors that look like pos-og-quelle (L01-q2) in the normal build - a wide near-level pool on the plateau,
# a visible fall of >= 5 m right after it and native spray objects. Narrow cascades (L04-q4, M04-q0) read as a milled
# channel, low donors (L07-q2, 3.2 m) as a dark hole in the slope; they stay in the M1 library for other uses.
BASIN_MED_W = 7.       # median pool width before the first half metre of drop (m)
BASIN_AREA = 40.       # pool area (tiles)
BASIN_FALL = 5.        # donor fall (m), whole section
BASIN_FALL12 = 3.5     # drop within 12 tiles after the pool (m): the fall sits in the paste core, not far downstream
BASIN_SPRAY = 2        # native waterfall spray objects of the donor


def basin_profile(m, section):
    """G2b donor measure: (median pool width, pool area, drop after the pool within 12 tiles, spray objects).
    The first section point of many OG splines carries a placeholder width of 10 m; it takes its neighbour's."""
    s = np.array(section, float)
    if len(s) > 1 and s[0, 3] == 10.:
        s[0, 3] = s[1, 3]
    route = np.r_[0., np.cumsum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1))]
    drop = np.maximum.accumulate(s[0, 2]-s[:, 2])
    end = min(8., float(np.interp(.5, drop, route)))
    pool = route <= end
    w = s[pool, 3]
    area = float(np.sum(np.diff(route[pool])*(w[:-1]+w[1:])*.5)) if pool.sum() > 1 else 0.
    fall12 = float(np.interp(end+12., route, drop)-np.interp(end, route, drop))
    spray = sum('waterfall' in (o.get('cfg') or '') for o in m.get('objects', []))
    return float(np.median(w)) if len(w) else 0., area, fall12, spray


def strong_basin(m, section):
    w, area, fall12, spray = basin_profile(m, section)
    return (w >= BASIN_MED_W and area >= BASIN_AREA and m['drop'] >= BASIN_FALL and fall12 >= BASIN_FALL12
            and spray >= BASIN_SPRAY)


def apply_springs(out, require_basin=False):
    """Generator probe: one library spring module (any OG class, 8 orientations where valid) at the head of every
    river - the quelle_f1.apply contract (f1_src_objects / f1_src_taken / f1_src_patch, same stats keys)."""
    import quelle_f1 as Q
    from scipy.spatial import cKDTree
    out['f1_src_objects'] = []
    out['f1_src_taken'] = []
    out['f1_src_patch'] = {k: [] for k in ('idx', 'area', 'river', 'ford', 'tree', 'env')}
    out.pop('m1_pool_keep', None)       # T2: pool weights of this run's springs only
    st = dict(on=True, version=Q.VERSION, m1=VERSION, g2=G2_VERSION, sources=0, skipped=[], done=[], objects=0,
              heads=len(out.get('river_paths', [])), heads_with_module=0)
    if not out.get('river_paths'):
        return st
    loose = [m for m in modules('quelle') if m.get('dry_r', 0) >= SPRING_CORE+2]
    mods = {m['id']: Module(m['id']) for m in loose}
    basins = {mid: spring_basin(mod.a['section']) for mid, mod in mods.items()}
    if require_basin:
        # G2b: wide headwater pool + >= 5 m fall + spray (strong_basin). The narrower native cascades and the low
        # donors remain in the M1 library.
        loose = [m for m in loose if strong_basin(m, mods[m['id']].a['section'])]
        st['basin_candidates'] = sorted(m['id'] for m in loose)
    strict = [m for m in loose if m['drop'] >= DROP_MIN+.5 and m.get('dry_r', 0) >= SPRING_FADE]
    used = {}
    for pi, P in enumerate(out['river_paths']):
        lift = (out.get('g2_spring_lift') or {}).get(pi, 0.)
        best, why = None, None
        for npt, cmin, gap, other_d, kind, hi_min in PASSES:
            if len(P) < npt:
                why = 'short'
                continue
            if any(math.hypot(*(P[0, :2]-q)) < gap for q in out['f1_src_taken']):
                why = 'near other source'
                continue
            others = [q[:, :2] for j, q in enumerate(out['river_paths']) if j != pi]
            tree = cKDTree(np.concatenate(others)) if others else None
            for m in (strict if kind == 'strict' else loose):
                for o in m['orients']:
                    f = _spring_fit(out, P, m, mods[m['id']], o, lift, fit_join=require_basin)
                    if f is None or f[3] < cmin or f[6] < hi_min:
                        continue
                    T = f[1]
                    if any(np.linalg.norm(T-q) < gap for q in out['f1_src_taken']):
                        continue
                    if tree is not None and tree.query(T)[0] < other_d:
                        continue
                    # prefer the high, visible falls of pos-og-quelle (drop bonus) and spread the designs
                    score = f[0]+3.*used.get(m['id'], 0)-.15*min(m['drop'], 20.)
                    if best is None or score < best[0]:
                        best = (score, m, o, f, kind)
            if best is not None:
                break
            why = 'no fitting library spring'
        if best is None:
            st['skipped'].append((pi, why))
            continue
        st.setdefault('passes', []).append(best[4])
        best = best[:4]
        _, m, o, (_, T, c, cos, resid, section, hi) = best
        mod = mods[m['id']]
        used[m['id']] = used.get(m['id'], 0)+1
        sec = mod.a['section']
        rs = dict(section=np.column_stack([section, sec[:, 2], sec[:, 3]]))
        P_old = out['river_paths'][pi]
        info = Q._splice(out, pi, rs, 0, np.zeros(2), c)
        if require_basin or pi in (out.get('g2_plan') or {}):
            # A local graft must preserve the downstream profile, including any planned coastal
            # plateau. The fitted head stands above the join, so the native section can meet it downhill.
            Pn, n = out['river_paths'][pi], info['new_points']
            tail = P_old[info['replaced_points']:, 2]
            if len(tail) == len(Pn)-n and len(tail):
                Pn[n:, 2] = tail
                Pn[:n, 2] = np.minimum.accumulate(np.maximum(Pn[:n, 2], tail[0]))
                info['g2_level_kept'] = round(float(tail[0]), 2)
        patch = out['f1_src_patch']
        start = len(patch['idx'])
        mod.paste(out, o, T, c, SPRING_CORE, SPRING_FADE, patch)
        # A neighbouring OG water patch can be inside the cut without belonging to this source spline.
        # Keep the native raster around the actual embedded spring, including its connected basin.
        import muendung_g2
        muendung_g2._river_patch_on_line(out, pi, patch, start=start)
        out['f1_src_taken'].append(np.asarray(T, float))
        objs = [ob for ob in mod.objects(o, T, c) if ob['guid'] in (37676, 69133, 69134)]
        out['f1_src_objects'].extend(objs)
        fl = section[-1]-section[0]
        bw, ba = basins[m['id']]
        st['done'].append(dict(path=pi, module=m['id'], src=m['src'], cls=m['cls'], orient=int(o), mirror=bool(o >= 4),
                               rot=int(o % 4)*90, T=[int(T[0]), int(T[1])], offset_m=round(c, 2), resid_m=round(resid, 2),
                               dir_cos=round(cos, 2), fall_m=m['drop'], objects=len(objs), massif_hi=round(hi, 2),
                               basin_width=round(bw, 2), basin_tiles=round(ba, 2),
                               spring=[round(float(v), 2) for v in section[0]],
                               flow=[round(float(v), 3) for v in fl/max(np.linalg.norm(fl), 1e-6)], **info))
    Q._river_dist(out)
    st.update(library=len(mods), sources=len(st['done']), objects=len(out['f1_src_objects']),
              heads=len(out['river_paths']), heads_with_module=len(st['done']))
    STATS['springs'] = st
    return st


def apply_massif(out, prefer=None):
    """Generator probe: one library massif core at the strongest massif anchor of our terrain (highest smoothed
    peak whose paste disc stays off rivers, spring windows and the V3 coast).  Seam = fade ring at the slope foot;
    height offset from the seam ring, the module must not lower our peak."""
    hc = np.asarray(out['h'][1::2, 1::2], float)
    N = hc.shape[0]
    land = hc > 0
    sea_d = edt(land)
    sm = gf(np.where(land, hc, 0.), 3)
    rd = out.get('river_dist')
    rd_t = np.asarray(rd[1::2, 1::2] if rd is not None else np.full(hc.shape, 99.), float)
    peaks = np.argwhere((sm == maximum_filter(sm, size=31)) & land & (sm > 4))
    peaks = sorted(peaks, key=lambda p: -sm[p[0], p[1]])
    lib = [m for m in modules('massiv') if m['prominence'] >= 12 and (prefer is None or m['id'] in prefer)]
    mods = {m['id']: Module(m['id']) for m in lib}
    st = dict(on=True, version=VERSION, anchors_checked=0, done=None, skipped=[])
    zz, xx = np.mgrid[:N, :N]
    for z, x in peaks[:12]:
        st['anchors_checked'] += 1
        best = None
        for m in lib:
            mod = mods[m['id']]
            core = float(m['core'])
            fade = float(min(m['fade'], core+12., m.get('dry_r', 0)-1.))     # never paste OG sea / coast inland
            if fade < core+6:
                continue
            d = np.hypot(xx+.5-x-.5, zz+.5-z-.5)
            disc = d <= fade
            if sea_d[z, x] < fade+8 or (rd_t[disc] < 3.).any():
                continue
            if any(math.hypot(x-q[0], z-q[1]) < fade+SPRING_FADE+2 for q in out.get('f1_src_taken', [])):
                continue
            ring = disc & (d >= core)
            q = np.stack([xx[ring]+.5, zz[ring]+.5], -1)
            T = np.array([x, z], float)
            for o in m['orients']:
                og = mod.sample('h', xf_inv(q-T, o))
                ours = hc[ring]
                c = float(np.median(ours-og))
                peak_rel = float(m['anchor']['peak'][2])
                c = max(c, float(sm[z, x])-peak_rel+1.)          # never lower our massif
                if (og+c).min() < DRY_MIN:
                    continue
                resid = float(np.sqrt(np.mean((ours-og-c)**2)))
                score = resid-.1*m['prominence']
                if best is None or score < best[0]:
                    best = (score, m, o, T, c, core, fade, resid)
        if best is None:
            st['skipped'].append(([int(x), int(z)], 'no module fits the free disc'))
            continue
        _, m, o, T, c, core, fade, resid = best
        before = float(hc[int(T[1]), int(T[0])])
        patch = out.setdefault('f1_src_patch', {k: [] for k in ('idx', 'area', 'river', 'ford', 'tree', 'env')})
        mods[m['id']].paste(out, o, T, c, core, fade, patch)
        after = float(out['h'][2*int(T[1])+1, 2*int(T[0])+1])
        st['done'] = dict(module=m['id'], src=m['src'], cls=m['cls'], orient=int(o), T=[int(T[0]), int(T[1])],
                          offset_m=round(c, 2), seam_resid_m=round(resid, 2), core=core, fade=fade,
                          peak_before_m=round(before, 2), peak_after_m=round(after, 2),
                          og_mines_in_module=sum(s['kind'] == 'mine' for s in m['slots']))
        break
    STATS['massif'] = st
    return st

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'analyse':
        analyse()
    elif cmd == 'build':
        build()
    else:
        print(__doc__)
