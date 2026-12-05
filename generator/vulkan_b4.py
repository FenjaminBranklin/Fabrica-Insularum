"""B4: Vulkan-DLC fixes after the tester's in-game test of 17.11.2026 (report reports/generator/b4-vulkan.md).

Measurements first (each one red on the builds the tester played, Karte-001-DLC), then the fixes; the measurements are part
of the gates of kontinent_r4 (continent K), vulkan_r4 (VM / VS) and generator_v3 / groessen_r3 (every class, via
gate_values) and therefore of karte_r5 (cache check: g['b4'] == VERSION for K, VM, VS).

    python vulkan_b4.py measure <a7m> [<a7m> ...]   island rows (harbour mouth, stale / floating water, slots,
                                                    Latium rocks, pale volcanic material) of any exported island
    python vulkan_b4.py kontinent <seed>            continent rows of work/r4/kontinent/s<nnn> (k768 export)
    python vulkan_b4.py og                          the same rows on the OG islands (limits come from here)
    python vulkan_b4.py hull                        editable region E of the continent (work/b4/hull_e.npy + png)

the tester's findings -> measurement (row) -> cause -> fix:
  * 'Aussensilhouette voellig dieselbe, sogar der OG-Felsbogen' (continent): b4_coast_og_share = share of the coast
    inside the editable region that lies within 3 tiles of the OG coast (old k4.1: the outline WAS the OG land of the
    hull, only 2 bays carved) -> new editable region E (hull + coastal band + water footprints, minus the DLC / ruin /
    quest / Caecilia keep zone) and a seed outline inside E (kontinent_r4 k5).  b4_og_relief_deco_in_e = OG relief
    deco objects (rocks, cliff pieces, waterfall effects) left on regenerated ground.
  * 'Hafen nicht baubar, Fluss muendet im Hafen': b4_harbour_mouths = harbour curves (Coastline objects) with a river
    mouth closer than MOUTH_DIST tiles -> plan gate row + harbour curve choice away from mouths.
  * 'Wasserfall buggt in der Luft': b4_stale_water = River / Lake objects whose curve crosses regenerated ground but
    kept the OG curve; b4_water_float_max = largest height of a water surface over the ground below it -> every water
    object touching E is rewritten or removed (k5), waterfall effects in E removed.
  * 'weisse geometrische Formen in Vulkantexturen': b4_latium_rock_props = Latium limestone rock / cliff props on a
    volcanic island (OG volcanic islands: 0; they use DLC rocks and celtic basalt) and b4_pale_material_share =
    land share of the pale IDs of the volcanic material set (OG 2.5-3.5 %) -> all Latium rocks swapped to DLC rocks or
    dropped, flow_sand stays 19 (dark gravel_02_volcanic_a) instead of 16 (pale gravel_03_volcanic).
  * 'nur 18 Berg / 20 Fluss statt 30+': b4_slots_fixed_mine / _river = slot objects that are always active (Fixed
    Slot 37926 / FixedSlot 38471).  The continent kept the OG mix (12 + 4 fixed, 19 + 30 random); the game draws the
    random ones (MapGeneratorSlotCount Continental Medium 16-18 / 19-21) -> the tester's 18 / 20.  k5 makes all 31 / 34
    fixed like every other generated class (make_fixed since 1.10).
"""
import sys
import json
import math
import struct
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import ogdata  # noqa: E402,F401  (sys.path for native_io / rda_writer)
import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt as edt, binary_dilation, binary_erosion, gaussian_filter as gf, \
    label as cc_label, binary_fill_holes  # noqa: E402

VERSION = 'b4.1'
WORK = BASE/'work/b4'
RIVER, LAKE, COAST, START_COAST = 1001608, 1001607, 1003910, 32617
MINE_RANDOM, MINE_FIXED, RIVER_RANDOM, RIVER_FIXED = 2882, 37926, 2969, 38471
MOUTH_DIST = 30.            # tiles: river mouth to harbour curve (OG L/XL/continent: min 41, see report)
FLOAT_TOL = 3.0             # m: water surface over the lowest ground within 2 tiles (OG max 2.4 m, see report)
PALE = (10, 12, 16, 18, 21, 25, 26, 27)     # bright textures of roman_materialset_02_volcanic (atlas mean >= 82)
PALE_MAX = 4.0              # % of land (OG volcanic islands 2.46-3.53 %)
COAST_OG_SHARE_MAX = .45    # continent: share of the E coast within 3 tiles of the OG coast (old k4.1 ~ .9)
BEACH_OG_E = 2034           # OG continent: beach tiles in E farther than 30 tiles from a usable harbour curve (k4.1 K66: 2114)
BAY_MOUTH_MIN = 50.         # continent plan: harbour bay centre to river mouth (tiles; makro_v2 plans mouths >= 55)


# ------------------------------------------------------------------ file access
def _imports():
    """build_sinus_viridis_15 / _16 read sys.argv at import (as kontinent_r4._b16)."""
    keep = list(sys.argv)
    sys.argv = ['build_sinus_viridis_16.py', '1', 'g3']
    try:
        import build_sinus_viridis_16  # noqa: F401
        import objects_v110  # noqa: F401
        import build_sinus_viridis  # noqa: F401
    finally:
        sys.argv = keep


def load_a7m(a7m):
    import rda_writer
    from native_io import db
    pay = rda_writer.read_rda(Path(a7m).read_bytes())
    return db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data'])


def heights(G):
    h = np.frombuffer(ogdata.field(G, 'HeightMap', 'HeightMap'), '<i2')
    m = int(round(len(h)**.5))
    return h.reshape(m, m).astype(np.float32)/128


def curve_objects(G, guids=(RIVER, LAKE, COAST, START_COAST)):
    """[(object id, guid, points (n, 3) x/y/z, widths)] of the Bezier objects (rivers, lakes, coast lines)."""
    from native_io import db, attributes
    _imports()
    import slots_r3b as S3
    out = []
    for _, n, b, s in attributes(G):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        for oid, (j, fin, guid) in S3._object_ranges(doc).items():
            if guid not in guids:
                continue
            data = [r for r in rows if j < r[0] < fin]
            ps = [struct.unpack('<fff', r[2]) for r in data if r[1] == 'p' and r[3] and 'BezierCurve' in r[3]]
            hs = [struct.unpack('<fff', r[2]) for r in data if r[1] in ('i', 'o') and r[3] and 'BezierCurve' in r[3]]
            ws = [struct.unpack('<f', r[2])[0] for r in data if r[1] == 'w' and r[3] and 'BezierCurve' in r[3]]
            if len(ps) >= 2:
                out.append((oid, guid, sample_bezier(np.array(ps, float), np.array(hs, float)), ws))
    return out


def sample_bezier(P, Hd, step=1.):
    """Points every ~step tiles along the cubic Bezier through control points P (handles i/o alternate in Hd)."""
    if len(Hd) != 2*len(P):
        Hd = np.zeros((2*len(P), 3))
    out = []
    for k in range(len(P)-1):
        a, b = P[k], P[k+1]
        c1, c2 = a+Hd[2*k+1], b+Hd[2*(k+1)]
        L = max(2, int(np.hypot(*(b-a)[[0, 2]])/step)+1)
        t = np.linspace(0, 1, L, endpoint=k == len(P)-2)[:, None]
        out.append(((1-t)**3)*a+3*((1-t)**2)*t*c1+3*(1-t)*t*t*c2+t**3*b)
    return np.vstack(out)


def _ground(hg, pts, r=2):
    """Lowest ground (m) within r tiles of every point (half-tile height grid)."""
    from scipy.ndimage import minimum_filter
    lo = minimum_filter(hg, size=4*r+1)
    n = hg.shape[0]
    z = np.clip((pts[:, 2]*2).astype(int), 0, n-1)
    x = np.clip((pts[:, 0]*2).astype(int), 0, n-1)
    return lo[z, x], hg[z, x]


# ------------------------------------------------------------------ rows usable on every island
def river_mask(G, n):
    from native_io import attributes
    b = next((b for _, nm, b, s in attributes(G) if nm == 'bits' and s and s[-1] == 'RiverGrid'), None)
    if b is None or len(b)*8 < n*n:
        return np.zeros((n, n), bool)
    return np.unpackbits(np.frombuffer(b, 'u1'), bitorder='little').reshape(n, -1)[:, :n].astype(bool)


def area_ids(G):
    from native_io import sparse_decode
    return sparse_decode(G, 'AreaIDs')


def river_mouths(curves, hg):
    out = []
    for _, g, P, _ in curves:
        if g != RIVER:
            continue
        for end in (P[0], P[-1]):
            g0, _ = _ground(hg, end[None], 3)
            if g0[0] <= .3:
                out.append(end[[0, 2]])
    return out


def harbours(curves, hg, area, river, region=None, mouth_dist=MOUTH_DIST):
    """Kontor test per harbour curve (Coastline / Coastline_StartCoast object): shore tiles within 6 tiles of the
    curve where a 6 x 6 tile pad (area 8193, dry, grade <= .25, >= 4 tiles off the RiverGrid) meets 6 x 4 tiles of
    maritime building water (area 8193, 0..-4.5 m, off the RiverGrid) in front, the open sea within 12 tiles, and
    the pad >= mouth_dist tiles from every river mouth (a widened mouth in the bay is no harbour: the tester 17.11.2026).
    Curves outside region (e.g. Caecilia on the continent) are skipped."""
    from scipy.ndimage import maximum_filter
    n = hg.shape[0]//2
    hc = hg[1::2, 1::2][:n, :n]
    dry = hc > 0
    gz, gx = np.gradient(hg, .5)
    grade = maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]
    rd = edt(~river) if river.any() else np.full((n, n), 99.)
    pad_ok = (area == 8193) & dry & (grade <= .25) & (rd >= 4)
    lab_b, _ = cc_label(pad_ok)                  # the pad must reach real building land (not a beach under a cliff)
    sizes = np.bincount(lab_b.ravel())
    sizes[0] = 0
    pad_ok &= sizes[lab_b] >= 1500
    quay_ok = (area == 8193) & ~dry & (hc >= -4.5) & (rd >= 2)
    deep = ~dry & (hc < -1)
    lab, _ = cc_label(deep)
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist()) - {0}
    ocean = np.isin(lab, list(edge))
    shore = dry & (edt(dry) <= 1)
    sm = gf(ogdata.sd(dry).astype(np.float64), 2)
    vz, vx = np.gradient(sm)
    nrm = np.hypot(vz, vx)+1e-9
    mouths = river_mouths(curves, hg)
    res = []
    for oid, g, P, _ in curves:
        if g not in (COAST, START_COAST):
            continue
        mid = P[len(P)//2]
        if region is not None and not region[int(np.clip(mid[2], 0, n-1)), int(np.clip(mid[0], 0, n-1))]:
            continue
        near = np.zeros((n, n), bool)
        zi = np.clip(P[:, 2].astype(int), 0, n-1)
        xi = np.clip(P[:, 0].astype(int), 0, n-1)
        near[zi, xi] = True
        near = binary_dilation(near, iterations=6)
        fits, fits_far = 0, 0
        for z, x in zip(*np.nonzero(shore & near)):
            ux, uz = -vx[z, x]/nrm[z, x], -vz[z, x]/nrm[z, x]
            tx, tz = -uz, ux
            a = np.arange(-2.5, 3.0, 1.)
            lp = np.array([(x+.5-ux*d+tx*t, z+.5-uz*d+tz*t) for d in np.arange(.5, 6.5, 1.) for t in a]).astype(int)
            sp = np.array([(x+.5+ux*d+tx*t, z+.5+uz*d+tz*t) for d in np.arange(1.5, 5.5, 1.) for t in a]).astype(int)
            lp, sp = np.clip(lp, 0, n-1), np.clip(sp, 0, n-1)
            ax, az = int(np.clip(x+ux*12, 0, n-1)), int(np.clip(z+uz*12, 0, n-1))
            if pad_ok[lp[:, 1], lp[:, 0]].mean() >= .9 and quay_ok[sp[:, 1], sp[:, 0]].mean() >= .9 and ocean[az, ax]:
                fits += 1
                if all(math.hypot(x+.5-m[0], z+.5-m[1]) >= mouth_dist for m in mouths):
                    fits_far += 1
        dm = min((float(np.hypot(*(P[:, [0, 2]]-m).T).min()) for m in mouths), default=999.)
        res.append(dict(id=str(oid), start=g == START_COAST, kontor_positions=fits, away_from_mouth=fits_far,
                        mouth_dist=round(dm, 1)))
    # beaches (dry, < 1.5 m, at the water) farther than 30 tiles from every usable harbour curve: rule 4 says beach
    # only in reachable harbour bays, else cliff (the tester's arch bay: beach under cliffs with a river mouth, no harbour)
    good = np.zeros((n, n), bool)
    for (oid, g, P, _), r in zip([c for c in curves if c[1] in (COAST, START_COAST) and (region is None or region[
            int(np.clip(c[2][len(c[2])//2][2], 0, n-1)), int(np.clip(c[2][len(c[2])//2][0], 0, n-1))])], res):
        if r['away_from_mouth'] > 0:
            good[np.clip(P[:, 2].astype(int), 0, n-1), np.clip(P[:, 0].astype(int), 0, n-1)] = True
    beach = dry & (hc < 1.5) & (edt(dry) <= 3) & ~binary_dilation(river, iterations=2)
    if region is not None:
        beach &= region
    far = beach & ((edt(~good) > 30) if good.any() else True)
    lab_f, nf = cc_label(far)
    sz = np.bincount(lab_f.ravel())
    sz[0] = 0
    stray = int(sz[sz >= 25].sum())
    return dict(b4_harbour_curves=len(res), b4_harbours_unbuildable=sum(r['away_from_mouth'] == 0 for r in res),
                b4_beach_outside_harbours=stray,
                b4_harbour_mouth_min=min((r['mouth_dist'] for r in res), default=999.), b4_harbour_detail=res)


def water_float(curves, hg, region=None):
    """Water objects (River / Lake): largest height of the surface over the lowest ground within 2 tiles, and the
    number of objects whose surface floats more than FLOAT_TOL (only points inside region if given)."""
    worst, bad = 0., 0
    for _, g, P, _ in curves:
        if g not in (RIVER, LAKE):
            continue
        n = hg.shape[0]//2
        inside = (P[:, 0] >= 0) & (P[:, 2] >= 0) & (P[:, 0] < n) & (P[:, 2] < n)
        if region is not None:
            inside &= region[np.clip(P[:, 2].astype(int), 0, n-1), np.clip(P[:, 0].astype(int), 0, n-1)]
        if not inside.any():
            continue
        lo, _ = _ground(hg, P[inside], 2)
        f = float(np.max(P[inside, 1]-np.maximum(lo, -2.)))
        worst = max(worst, f)
        bad += f > FLOAT_TOL
    return dict(b4_water_float_max=round(worst, 2), b4_water_floating=int(bad))


def slot_counts(meta):
    _imports()
    import build_sinus_viridis as bsv
    from collections import Counter
    c = Counter(a for a, _ in bsv.entries(meta).values())
    return dict(b4_slots_fixed_mine=c.get(MINE_FIXED, 0), b4_slots_fixed_river=c.get(RIVER_FIXED, 0),
                b4_slots_random_mine=c.get(MINE_RANDOM, 0), b4_slots_random_river=c.get(RIVER_RANDOM, 0))


def prop_files(R, mask=None, shift=(0, 0)):
    """Counter of prop file names (forward slashes) of the PropGrid instances (inside mask if given)."""
    from native_io import attributes
    from collections import Counter
    names, out = [], Counter()
    idx = None                                   # instance = Index, Position, Rotation, Scale, Color (Index first)
    for _, k, b, s in attributes(R):
        if k == '32768' and s and s[-1] == 'FileNames':
            names.append(b.decode('utf-16-le', 'replace').rstrip(chr(0)).replace(chr(92), '/'))
        elif k == 'Index' and s and 'Instances' in s and len(b) == 4:
            idx = struct.unpack('<i', b)[0]
        elif k == 'Position' and s and 'Instances' in s and len(b) == 12 and idx is not None:
            i, idx = idx, None
            if not 0 <= i < len(names):
                continue
            if mask is not None:
                pos = struct.unpack('<fff', b)
                x, z = int(pos[0])+shift[0], int(pos[2])+shift[1]
                if not (0 <= z < mask.shape[0] and 0 <= x < mask.shape[1] and mask[z, x]):
                    continue
            out[names[i]] += 1
    return out


def is_latium_rock(fn):
    f = fn.lower().replace(chr(92), '/')
    return '/roman/environment/props/rocks/' in f and '/dlc' not in f


def latium_rocks(R, mask=None):
    c = prop_files(R, mask)
    return dict(b4_latium_rock_props=int(sum(v for k, v in c.items() if is_latium_rock(k))),
                b4_rock_props=int(sum(v for k, v in c.items() if '/rocks/' in k.lower())))


def pale_share(gd, G, mask=None):
    """Land share (%) covered by the pale IDs of the volcanic material set (level-0 material map, layer blend)."""
    d = Path(gd)/'materialmaps'/'0'
    ids = np.frombuffer((d/'matid.dds').read_bytes()[148:], '<u4')
    al = np.frombuffer((d/'matalpha.dds').read_bytes()[148:], '<u4')
    n, na = int(len(ids)**.5), int(len(al)**.5)
    I = ogdata.unpack(ids[:n*n].reshape(n, n))
    A = ogdata.unpack(al[:na*na].reshape(na, na)[::na//n, ::na//n]).astype(np.float32)/31
    pale = np.zeros((n, n), np.float32)
    for j in range(6):
        pale = pale*(1-A[..., j])+A[..., j]*np.isin(I[..., j], PALE)
    hg = heights(G)
    land = hg[1::2, 1::2] > 0
    if mask is not None:
        land = land & mask[:land.shape[0], :land.shape[1]]
    f = n//land.shape[0]
    L = land.repeat(f, 0).repeat(f, 1)[:n, :n]
    return dict(b4_pale_material_share=round(float(pale[L].mean()*100), 2) if L.any() else 0.)


def material_set(R):
    from native_io import attributes
    for _, n, b, s in attributes(R):
        if n == 'MaterialSetFileName':
            return b.decode('utf-16le', 'replace') if len(b) % 2 == 0 and b[1:2] == b'\0' else b.decode('latin1')
    return ''


def gate_values(a7m):
    """B4 rows of any exported island (generator_v3 / groessen_r3 gate): harbour mouths, floating water, slot lists;
    on volcanic-set islands also Latium rocks and pale material."""
    from native_io import db
    a7m = Path(a7m)
    G, R = load_a7m(a7m)
    hg = heights(G)
    curves = curve_objects(G)
    v = dict(b4_version=VERSION)
    n = hg.shape[0]//2
    v.update(harbours(curves, hg, area_ids(G), river_mask(G, n)))
    v.update(water_float(curves, hg))
    info = a7m.with_suffix('.a7minfo')
    if info.is_file():
        v.update(slot_counts(db.parse(info.read_bytes())))
    volc = 'volcanic' in material_set(R).lower()
    v['b4_volcanic_set'] = volc
    if volc:
        v.update(latium_rocks(R))
        gd = a7m.parent/'_gamedata'/a7m.stem
        if gd.is_dir():
            v.update(pale_share(gd, G))
    return v


def gate_limits(v=None):
    """Limits of the island rows (only rows present in v are gated)."""
    lim = dict(b4_harbours_unbuildable=('==', 0), b4_slots_random_mine=('==', 0),
               b4_slots_random_river=('==', 0), b4_latium_rock_props=('==', 0),
               b4_pale_material_share=('<=', PALE_MAX))
    if v is not None:
        lim = {k: r for k, r in lim.items() if k in v}
    return lim


def check(v, lim=None):
    lim = gate_limits(v) if lim is None else lim
    ok = {'>=': lambda a, b: a >= b, '<=': lambda a, b: a <= b, '==': lambda a, b: a == b, '>': lambda a, b: a > b}
    rows = {k: dict(value=v[k], rule=list(r), ok=bool(ok[r[0]](v[k], r[1]))) for k, r in lim.items() if k in v}
    return rows, [k for k, r in rows.items() if not r['ok']]


# ------------------------------------------------------------------ continent: editable region E and seed outline
RELIEF_CFG = ('/environment/props/', '/library/effects/water', '/props/decals/', '/environment/decals/',
              '/library/environment/', '/vegetation/')
COAST_BAND = 64             # tiles around the OG coast that become editable (land and sea side)
KEEP_R = 18                 # tiles around every DLC / quest / ruin / Caecilia object (keep zone)
MAX_H_BAND = 35.            # m: OG land higher than this outside the hull stays (volcano massif, ridges)


def og_objects():
    """[(id, guid, (x, y, z), cfg path)] of the OG continent (cached work/b4/og_objects.json)."""
    f = WORK/'og_objects.json'
    if f.is_file():
        return [(int(a), g, p, c) for a, g, p, c in json.loads(f.read_text())]
    _imports()
    import kontinent_r4 as K
    import slots_r3b as S3
    from native_io import db, attributes
    G, _ = K._load768(K.OGDIR/(K.CONT+'.a7m'))
    out = []
    for _, n, b, s in attributes(G):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        for oid, (j, fin, guid) in S3._object_ranges(doc).items():
            data = [r for r in rows if j < r[0] < fin]
            pos = next((struct.unpack('<fff', r[2]) for r in data if r[1] == 'Position' and len(r[2]) == 12), None)
            cfg = next((r[2] for r in data if r[1] == 'ConfigFilename'), None)
            if cfg is not None:
                cfg = cfg.decode('utf-16-le', 'replace') if len(cfg) > 1 and cfg[1] == 0 else cfg.decode('latin1')
            out.append((oid, guid, pos, cfg))
    WORK.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([(str(a), g, p, c) for a, g, p, c in out]))
    return out


def is_relief_object(guid, cfg):
    if guid in (RIVER, LAKE, 69133, 69134, 102416):
        return True
    if guid == 37676 and cfg:
        c = cfg.replace(chr(92), '/').lower()
        return any(k in c for k in RELIEF_CFG)
    return False


def editable_hull(force=False):
    """E (768 x 768 bool): the k4 hull H (building area 8193 closed + 12) plus the coastal band (COAST_BAND tiles
    around the OG coast, land below MAX_H_BAND m) plus the footprint of every OG water object that touches H, inside
    the plan window, minus the keep zone (KEEP_R tiles around every non-relief object outside H: Caecilia, quests,
    ash spawn points, volcano markers, ruins, walkable feedback paths).  Everything outside E stays OG."""
    f = WORK/'hull_e.npy'
    if f.is_file() and not force:
        return np.load(f)
    import kontinent_r4 as K
    O = K.og_k4()
    th, area, H0 = O['th'], O['area'], O['hull']
    land = th > 0
    W = np.zeros_like(H0)
    W[K.WZ+3:K.WZ+509, K.WX+3:K.WX+509] = True
    keep = np.zeros_like(H0)
    wf = np.zeros_like(H0)
    curves = None
    for oid, guid, pos, cfg in og_objects():
        if pos is None:
            continue
        z, x = int(pos[2]), int(pos[0])
        if not (0 <= z < 768 and 0 <= x < 768) or H0[z, x]:
            continue
        if not (is_relief_object(guid, cfg) or guid == 1001908):     # position markers do not block E
            keep[z, x] = True
    # water objects touching H: their whole footprint becomes editable (no OG river left over new ground)
    G, _ = K._load768(K.OGDIR/(K.CONT+'.a7m'))
    for oid, g, P, _ in curve_objects(G, (RIVER, LAKE)):
        zi, xi = np.clip(P[:, 2].astype(int), 0, 767), np.clip(P[:, 0].astype(int), 0, 767)
        if H0[zi, xi].any():
            wf[zi, xi] = True
    wf = binary_dilation(wf, iterations=10)
    coast = land & binary_dilation(~land)
    band = edt(~coast) <= COAST_BAND
    band &= ~land | (th < MAX_H_BAND)
    X = binary_dilation(keep, iterations=KEEP_R) | binary_dilation(area == 16385, iterations=30)
    E = (H0 | band | wf) & W & ~X
    E = binary_fill_holes(E)
    lab, n = cc_label(E)
    if n > 1:
        big = np.bincount(lab.ravel())
        big[0] = 0
        E = lab == int(np.argmax(big))
    E = binary_erosion(binary_dilation(E, iterations=3), iterations=3) & W & ~X
    np.save(f, E)
    try:
        from PIL import Image
        img = np.zeros((768, 768, 3), np.uint8)
        img[~land] = (30, 60, 110)
        img[land] = (110, 130, 90)
        img[land & H0] = (70, 150, 60)
        img[E & ~H0] = (img[E & ~H0]*.5+np.array([120, 100, 0])).astype(np.uint8)
        img[keep] = (255, 0, 255)
        edge = E ^ binary_erosion(E)
        img[edge] = (255, 255, 0)
        Image.fromarray(img[::-1]).save(WORK/'hull_e.png')
    except Exception as e:  # noqa: BLE001
        print('hull png', e)
    return E


def seeded_outline(rng, Lw, Ew, seam):
    """New land of the window inside Ew from the seed: OG signed distance + two octaves of smooth seed noise
    (40 / 14 tiles), faded in over 28 tiles from the E border (there the coast meets the kept OG coast), land area
    of E held at OG x U(.95, 1.05), opened / closed (radius 4) and smoothed so coasts stay straight at large."""
    n = Lw.shape[0]
    sd0 = ogdata.sd(Lw).astype(np.float32)
    noise = np.zeros((n, n), np.float32)
    for sig, amp in ((40., 34.), (14., 7.)):
        z = gf(rng.normal(size=(n, n)).astype(np.float32), sig)
        noise += amp*z/(z.std()+1e-9)
    d = edt(Ew)
    t = np.clip((d-4.)/28., 0, 1)
    t = t*t*(3-2*t)
    want = float((Lw & Ew).sum())*rng.uniform(.95, 1.05)

    def make(off):
        phi = sd0+t*(noise+off)
        new = np.where(Ew, phi > 0, Lw)
        return new
    lo, hi = -40., 40.
    for _ in range(18):
        mid = (lo+hi)/2
        if (make(mid) & Ew).sum() > want:
            hi = mid
        else:
            lo = mid
    new = make((lo+hi)/2)
    sm = gf(new.astype(np.float32), 3.) > .5
    new = np.where(Ew & (t > 0), sm, new)
    from scipy.ndimage import binary_closing, binary_opening
    k = np.ones((9, 9), bool)
    inner = Ew & (t > .3)
    new = np.where(inner, binary_opening(binary_closing(new, k), k), new)
    new = binary_fill_holes(new)
    lab, m = cc_label(new | seam)
    if m > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        new &= lab == int(np.argmax(sizes))
    return new & (Ew | Lw)


def coast_og_share(new_land, og_land, region, tol=3):
    """Share of the coast tiles of new_land inside region that lie within tol tiles of the OG coast."""
    c_new = new_land & binary_dilation(~new_land) & region
    c_og = og_land & binary_dilation(~og_land)
    if not c_new.any():
        return 1.
    return round(float((edt(~c_og)[c_new] <= tol).mean()), 3)


# ------------------------------------------------------------------ continent: slots, water, props, gate rows
FIXED_OF = {MINE_RANDOM: MINE_FIXED, RIVER_RANDOM: RIVER_FIXED}


def make_fixed_all(meta):
    """a7minfo RandomSlotObjects: the entries of the random lists (2882 / 2969) move into the fixed lists (37926 /
    38471, created from the random list if missing) - every slot is always active (generator rule since 1.10)."""
    _imports()
    from objects_v17 import _slot_lists
    for src, dst in FIXED_OF.items():
        lists = _slot_lists(meta)
        if src not in lists:
            continue
        if dst not in lists:
            lo, hi = lists[src]
            k, tag, _ = meta.nodes[lo-1]
            meta.nodes[lo-1] = (k, tag, struct.pack('<I', dst))
            continue
        lo, hi = lists[src]
        entries = meta.nodes[lo+1:hi]
        _, hd = lists[dst]
        meta.nodes[hd:hd] = entries
        lo, hi = _slot_lists(meta)[src]
        del meta.nodes[lo-1:hi+1]
    out = {}
    for a, (lo, hi) in _slot_lists(meta).items():
        out[a] = sum(1 for kk, t, _ in meta.nodes[lo+1:hi] if kk == 'attr' and meta.attrs.get(t) == 'ObjectId')
    return out


def fix_slot_doc(doc):
    """Slot objects 2882 / 2969 of one AreaManagerData doc -> 37926 / 38471 (guid + the ObjectFolderID the fixed
    objects of the same doc use).  Returns the number of objects changed."""
    import slots_r3b as S3
    from native_io import attributes
    rows = list(attributes(doc))
    ranges = S3._object_ranges(doc)
    folder = {}
    for oid, (j, fin, guid) in ranges.items():
        if guid in (MINE_FIXED, RIVER_FIXED) and guid not in folder:
            f = next((r for r in rows if j < r[0] < fin and r[1] == 'ObjectFolderID'), None)
            if f is not None:
                folder[guid] = f[2]
    n = 0
    for oid, (j, fin, guid) in ranges.items():
        if guid not in FIXED_OF:
            continue
        dst = FIXED_OF[guid]
        for i, nm, v, sc in rows:
            if not j < i < fin:
                continue
            if nm == 'guid' and len(v) == 4 and int.from_bytes(v, 'little') == guid:
                doc.nodes[i] = (doc.nodes[i][0], doc.nodes[i][1], struct.pack('<I', dst))
            elif nm == 'ObjectFolderID' and dst in folder:
                doc.nodes[i] = (doc.nodes[i][0], doc.nodes[i][1], folder[dst])
        n += 1
    return n


def volcanic_prop(fn, rm):
    """Prop file of a volcanic island: Latium limestone rocks / cliffs -> the DLC01 rock of the closest bounding box
    (vulkan_r4.rock_map), None (dropped) if there is no such DLC rock; everything else unchanged.  fn is a str or
    the raw utf-16-le name of a PropGrid FileNames entry (returned in the same form)."""
    raw = isinstance(fn, (bytes, bytearray))
    txt = bytes(fn).decode('utf-16-le', 'replace').rstrip(chr(0)) if raw else fn
    if not is_latium_rock(txt):
        return fn
    key = txt.replace(chr(92), '/')
    hit = rm.get(key) or rm.get(key.lower())
    if hit is None or not raw:
        return hit
    if chr(92) in txt:
        hit = hit.replace('/', chr(92))
    return hit.encode('utf-16-le')


def k_values(G, R, meta, OG_G, region, gd=None):
    """B4 rows of an exported continent (768 file G / R / a7minfo meta, OG file OG_G) on region (the editable
    region E minus Caecilia - the same region for the old k4.1 builds and the new k5 builds)."""
    hg = heights(G)
    og_h = heights(OG_G)
    land, og_land = hg[1::2, 1::2] > 0, og_h[1::2, 1::2] > 0
    changed = np.abs(hg-og_h)[1::2, 1::2] > .5
    v = dict(b4_version=VERSION)
    v['b4_coast_og_share'] = coast_og_share(land, og_land, region)
    cur, cur_og = curve_objects(G), curve_objects(OG_G)
    og_pts = {oid: P for oid, g, P, _ in cur_og if g in (RIVER, LAKE)}
    on = lambda P, m: m[np.clip(P[:, 2].astype(int), 0, 767), np.clip(P[:, 0].astype(int), 0, 767)]
    stale = [str(oid) for oid, g, P, _ in cur if g in (RIVER, LAKE) and on(P, changed).sum() >= 3 and oid in og_pts
             and og_pts[oid].shape == P.shape and np.allclose(og_pts[oid], P, atol=.01)]
    v['b4_stale_water'] = len(stale)
    v['b4_stale_water_ids'] = stale
    v.update({k+'_e': x for k, x in water_float([c for c in cur if on(c[2], changed).any()], hg, changed).items()})
    v.update(harbours(cur, hg, area_ids(G), river_mask(G, 768), region))
    v.update(slot_counts(meta))
    v.update(latium_rocks(R, region))
    if gd is not None and Path(gd).is_dir():
        v.update(pale_share(gd, G, region))
    _imports()
    import objects_v110 as O110
    objs, _ = O110.template_objects(G)
    og_ids = {oid for oid, guid, pos, cfg in og_objects() if is_relief_object(guid, cfg) and guid not in (RIVER, LAKE)}
    v['b4_og_relief_objects_on_new_ground'] = sum(
        1 for oid, x in objs.items() if oid in og_ids and x.get('pos') is not None
        and 0 <= int(x['pos'][2]) < 768 and 0 <= int(x['pos'][0]) < 768 and changed[int(x['pos'][2]), int(x['pos'][0])])
    return v


def k_limits(og_pale_h=None):
    lim = dict(b4_coast_og_share=('<=', COAST_OG_SHARE_MAX), b4_stale_water=('==', 0),
               b4_water_floating_e=('==', 0), b4_harbours_unbuildable=('==', 0), b4_harbour_curves=('>=', 2),
               b4_slots_random_mine=('==', 0), b4_slots_random_river=('==', 0), b4_slots_fixed_mine=('>=', 31),
               b4_slots_fixed_river=('>=', 34), b4_latium_rock_props=('==', 0), b4_og_relief_objects_on_new_ground=('==', 0),
               b4_beach_outside_harbours=('<=', BEACH_OG_E))
    if og_pale_h is not None:
        lim['b4_pale_material_share'] = ('<=', round(og_pale_h+.5, 2))
    return lim


def preview(a7m, out_png, region=None, crop=None, title=''):
    """Top-down hillshade of an exported island (north up): sea blue, land shaded, River / Lake objects cyan,
    harbour curves red, region border yellow, OG coast (continent) white; crop = (x0, z0, x1, z1) in tiles."""
    from PIL import Image, ImageDraw
    G, R = load_a7m(a7m)
    hg = heights(G)
    h = hg[1::2, 1::2]
    n = h.shape[0]
    gz, gx = np.gradient(h)
    shade = np.clip(.75+(-gx-gz)*.35, .3, 1.3)
    img = np.zeros((n, n, 3), np.float32)
    land = h > 0
    v = np.clip(h/60., 0, 1)[..., None]
    img[:] = np.array([40, 75, 125], np.float32)
    lc = (np.array([96, 128, 70])*(1-v)+np.array([170, 160, 140])*v)*shade[..., None]
    img[land] = lc[land]
    if region is not None:
        e = region & ~binary_erosion(region)
        img[e] = (240, 220, 40)
    if 'continental' in str(a7m) or n == 768:
        import kontinent_r4 as K
        og_land = K.og_k4()['th'] > 0
        c = og_land & binary_dilation(~og_land)
        img[c] = (255, 255, 255)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for oid, g, P, _ in curve_objects(G):
        col = (0, 230, 255) if g in (RIVER, LAKE) else (255, 40, 40)
        pts = [(float(p[0]), float(p[2])) for p in P[::2]]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2 if g in (RIVER, LAKE) else 4)
    im = im.transpose(Image.FLIP_TOP_BOTTOM)
    if crop:
        x0, z0, x1, z1 = crop
        im = im.crop((x0, n-z1, x1, n-z0))
    if title:
        ImageDraw.Draw(im).text((6, 6), title, fill=(255, 255, 255))
    im.save(out_png)
    return out_png


def volcanic_preview(a7m, out_png, title='', px=2):
    """Albedo of the volcanic material set (level-1 material map, layer blend, atlas mean colours) with the pale IDs
    outlined in white and the rock props: Latium limestone red, DLC / basalt yellow (north up)."""
    from PIL import Image, ImageDraw
    a7m = Path(a7m)
    G, R = load_a7m(a7m)
    Z = np.load(BASE/'work/r4a/atlas-volcanic.npz')['rgba'][..., :3].reshape(32, -1, 3).mean(1)
    d = a7m.parent/'_gamedata'/a7m.stem/'materialmaps'/'1'
    ids = np.frombuffer((d/'matid.dds').read_bytes()[148:], '<u4')
    al = np.frombuffer((d/'matalpha.dds').read_bytes()[148:], '<u4')
    n, na = int(len(ids)**.5), int(len(al)**.5)
    I = ogdata.unpack(ids[:n*n].reshape(n, n)).repeat(na//n, 0).repeat(na//n, 1)
    A = ogdata.unpack(al[:na*na].reshape(na, na)).astype(np.float32)/31
    col = np.zeros((na, na, 3), np.float32)
    pale = np.zeros((na, na), np.float32)
    for j in range(6):
        a = A[..., j:j+1]
        col = col*(1-a)+a*Z[I[..., j]]
        pale = pale*(1-a[..., 0])+a[..., 0]*np.isin(I[..., j], PALE)
    img = np.clip(col*1.7, 0, 255).astype(np.uint8)
    img[pale > .5] = (255, 255, 255)
    hg = heights(G)
    tiles = hg.shape[0]//2
    f = na/tiles
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    from native_io import attributes
    names, pos = [], None
    for _, k, b, sc in attributes(R):
        if k == '32768' and sc and sc[-1] == 'FileNames':
            names.append(b.decode('utf-16-le', 'replace').rstrip(chr(0)))
        elif k == 'Position' and sc and 'Instances' in sc and len(b) == 12:
            pos = struct.unpack('<fff', b)
        elif k == 'Index' and sc and 'Instances' in sc and len(b) == 4 and pos is not None:
            i = struct.unpack('<i', b)[0]
            nm = names[i].lower() if 0 <= i < len(names) else ''
            if '/rocks/' in nm.replace(chr(92), '/'):
                x, z = pos[0]*f, pos[2]*f
                c = (255, 0, 0) if is_latium_rock(nm) else (255, 220, 0)
                dr.ellipse([x-3, z-3, x+3, z+3], outline=c, width=2)
    im = im.transpose(Image.FLIP_TOP_BOTTOM)
    if px and im.size[0] > 640:
        im = im.resize((640, 640))
    if title:
        ImageDraw.Draw(im).text((6, 6), title, fill=(255, 255, 0))
    im.save(out_png)
    return out_png


# ------------------------------------------------------------------ OG reference values
def og_values():
    """The rows on the OG islands (L / XL Latium, volcanic M / S, continent) -> work/b4/og.json."""
    from native_io import db
    res = {}
    dec = BASE/'work/og-decoded'
    names = sorted(p.name for p in dec.iterdir() if p.is_dir() and ('large' in p.name or 'medium' in p.name))
    for nm in names:
        G = db.parse((dec/nm/'gamedata.data').read_bytes())
        hg = heights(G)
        cv = curve_objects(G)
        res[nm] = dict(harbours(cv, hg, area_ids(G), river_mask(G, hg.shape[0]//2)), **water_float(cv, hg))
    r4a = BASE/'work/r4a'
    for nm in ('roman_dlc01_island_medium_01', 'roman_dlc01_island_medium_02', 'roman_dlc01_island_medium_03',
               'roman_dlc01_island_small_02', 'roman_dlc_01_island_small_01', 'roman_dlc01_island_continental_01'):
        d = r4a/'decoded'/nm
        G = db.parse((d/'gamedata.data').read_bytes())
        R = db.parse((d/'rd3d.data').read_bytes())
        hg = heights(G)
        cv = curve_objects(G)
        reg = None
        if 'continental' in nm:
            import kontinent_r4 as K
            reg = K.og()['hull']
        v = dict(harbours(cv, hg, area_ids(G), river_mask(G, hg.shape[0]//2), reg), **water_float(cv, hg))
        v.update(latium_rocks(R))
        gd = next((r4a/'og/data/dlc01/provinces/roman/islands/pool'/nm/'_gamedata').glob('*'), None)
        if gd is not None:
            v.update(pale_share(gd, G))
        info = r4a/'og/data/dlc01/provinces/roman/islands/pool'/nm/(nm+'.a7minfo')
        if info.is_file():
            v.update(slot_counts(db.parse(info.read_bytes())))
        res[nm] = v
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK/'og.json').write_text(json.dumps(res, indent=1))
    return res


def main(argv):
    cmd = argv[0] if argv else 'og'
    if cmd == 'og':
        for k, v in og_values().items():
            print(k, json.dumps(v))
    elif cmd == 'measure':
        for p in argv[1:]:
            v = gate_values(p)
            rows, failed = check(v)
            v.pop('b4_harbour_detail', None)
            print(Path(p).name, json.dumps(v), 'FAILED' if failed else 'ok', failed, flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
