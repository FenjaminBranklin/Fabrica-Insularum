"""B2: island edge (ActiveMapRect), objects only on existing terrain, no single rocks in plains, road reachability.

Report: reports/generator/b2-raender.md (project folder).  From <WS> ('import ogdata' happens first):

    python raender_b2.py og                      OG reference values (Latium pool islands) -> work/b2/og-ref.json
    python raender_b2.py island <a7m> [layers]   B2 values of one exported island (prints JSON)
    python raender_b2.py builds <glob>           B2 values of cached builds (work/r3b/XL/s*, ...) -> table
    python raender_b2.py karte <map folder>      map check: ActiveMapRects of neighbouring islands must not overlap

the tester's in-game test 17.11.2026 (docs/ai/feedback/2026-11-17-generator): an island 'cut off along a line, trees
flying in the air'.  Cause: every generated island wrote ActiveMapRect = (0, 0, N, N) and an all-ones ActiveMapGrid
(build_sinus_viridis_16).  OG islands carry a tight, 8-aligned rect (L/XL at most 416 x 416 for the 435 slot; the
templates place neighbours 432 tiles apart) and a block mask of the island; land, shallow water and all objects lie
inside.  A 512 rect overlaps the neighbour's slot by 80 tiles - there the neighbour's sea floor wins, the island ends
in a straight line and its trees stand in the air.

Gate values (all classes, generator_v3.gate / groessen_r3.gate):
  rand_rect_max_side      longest side of the ActiveMapRect            <= RECT_CAP (L/XL 432 = smallest slot distance)
  rand_land_outside       land tiles (h > 0) outside rect or block mask == 0
  rand_shallow_outside    tiles shallower than -3 m outside the rect    <= OG maximum
  rand_rect_ring_max      highest point on the 2-tile inner ring of the rect (sea floor at the cut) <= OG maximum
  rand_objects_outside    render props + slot objects outside rect / mask == 0
  objekte_in_water        trees / bushes / land props standing on ground below the waterline == 0
  objekte_floating        props whose base hovers > .6 m above the ground == 0
  fels_single_in_plain    big rock / cliff props alone on flat building land == 0
  strasse_slots_cut       mine + river slots without a road path to the main harbour == 0
  strasse_build_cut       building tiles (build components) without a road path to the main harbour == 0
"""
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import ogdata  # noqa: E402,F401   path setup first
import numpy as np  # noqa: E402
from scipy.ndimage import (binary_dilation, distance_transform_edt as edt, label, maximum_filter,  # noqa: E402
                           map_coordinates)
from native_io import db, attributes, element  # noqa: E402

VERSION = 'b2.1'
WORK = BASE/'work/b2'
OG_REF = WORK/'og-ref.json'
BLOCK = 8                      # ActiveMapGrid block (tiles)
SHALLOW_RECT = -6.             # block belongs to the island if any tile is shallower (OG fit IoU .91-.98)
SHALLOW_OUT = -3.              # 'visible' shallow water for the outside check
ROAD_GRADE = .35               # road-capable slope (m per tile, 3x3 max of the half-tile gradient)
SLOT_REACH = 5.                # a road tile of the main network within this distance of the slot foot
ROCK_R = 2.5                   # big rock / cliff body: footprint radius in tiles
WATER_PROPS = ('/effects/', 'sandbank', 'river_weeds', 'waterplant', 'reed', 'water_lil', 'seaweed', 'coral',
               '/fish', 'shell')
CLASS_RECT = {'XL': 432, 'L': 432, 'M': 320, 'S': 256, 'SF': 256, 'VM': 320, 'VS': 256}
MINE_G = (2882, 37926)
RIVER_G = (2969,)


# ================================================================== reading
# V4 (Ship V4, Kontor on volcanic islands): OG stores the A7MINFO ActiveMapGrid row by row, every row padded to a
# multiple of 32 bits (the 40 x 40 grid of a 320-tile M / VM island: 64-bit rows, 320 bytes; 32 x 32 and 64 x 64
# need no padding).  B2 packed the rows without padding, so the game read stripes and an inactive lower third on
# every 320-tile island.  V4_GRID_TIGHT=1 restores the old (wrong) packing.
GRID_TIGHT = __import__('os').environ.get('V4_GRID_TIGHT') == '1'


def grid_stride(gx):
    return gx if GRID_TIGHT else (gx+31)//32*32


def pack_active_grid(bits, size):
    """Block mask (gy x gx) -> ActiveMapGrid blob of `size` bytes, rows padded like OG."""
    gy, gx = bits.shape
    rows = np.zeros((gy, grid_stride(gx)), np.uint8)
    rows[:, :gx] = bits
    packed = np.packbits(rows.ravel(), bitorder='little').tobytes()
    assert len(packed) <= size, (len(packed), size)
    return packed+bytes(size-len(packed))


def unpack_active_grid(raw, gx, gy):
    """ActiveMapGrid blob -> block mask (gy x gx), read like the game (OG row padding)."""
    bits = np.unpackbits(np.frombuffer(raw, 'u1'), bitorder='little')
    return bits[:gy*grid_stride(gx)].reshape(gy, grid_stride(gx))[:, :gx].astype(bool)


def read_minfo(path_or_doc):
    doc = db.parse(Path(path_or_doc).read_bytes()) if not hasattr(path_or_doc, 'nodes') else path_or_doc
    out, asset, slots = {}, None, []
    for _, n, b, s in attributes(doc):
        if 'RandomSlotObjects' in s:
            if n == '32768':
                asset = int.from_bytes(b, 'little')
            elif n == 'Position':
                slots.append((asset, struct.unpack('<fff', b)))
            continue
        if n in ('MapSize', 'ActiveMapRect', 'x', 'y', 'bits') and n not in out:
            out[n] = b
    size = struct.unpack('<2i', out['MapSize'])
    rect = struct.unpack('<4i', out['ActiveMapRect'])
    gx, gy = struct.unpack('<i', out['x'])[0], struct.unpack('<i', out['y'])[0]
    bits = None
    if 'bits' in out:
        bits = unpack_active_grid(out['bits'], gx, gy)
    return dict(size=size, rect=rect, grid=(gx, gy), bits=bits, slots=slots)


def props_of(render):
    """Render instances: (file name, x, y, z, max scale)."""
    names = [b.decode('utf-16le') for _, n, b, s in attributes(render) if n == '32768' and s[-1:] == ('FileNames',)]
    lo, hi = element(render, 'Instances')
    rec, cur = [], {}
    for kind, tag, b in render.nodes[lo+1:hi]:
        if kind == 'attr':
            cur[render.attrs.get(tag)] = b
        elif kind == 'close' and cur:
            if 'Index' in cur and 'Position' in cur:
                sc = cur.get('Scale', b'')
                sc = float(np.frombuffer(sc, '<f4').max()) if len(sc) in (4, 12) else 1.
                x, y, z = struct.unpack('<fff', cur['Position'])
                rec.append((names[struct.unpack('<I', cur['Index'])[0]], x, y, z, sc))
            cur = {}
    return rec


@lru_cache(maxsize=None)
def prop_radius(name):
    from render_island import prop_bounds
    b = prop_bounds(name)
    return 1. if b is None else float(np.hypot(b[1][0], b[1][2]))


def kind_of(name):
    n = name.lower()
    if any(s in n for s in WATER_PROPS):
        return 'water'
    if 'roman_cliff' in n:
        return 'cliff'
    if '/rocks/' in n:
        return 'rock'
    if '/trees/' in n:
        return 'tree'
    if '/bushes/' in n:
        return 'bush'
    return 'other'


def load_generated(a7m, layers=None):
    """Fields of an exported island (a7m + a7minfo next to it; layers.npz of the build for slots/harbours)."""
    import rda_writer
    a7m = Path(a7m)
    pay = rda_writer.read_rda(a7m.read_bytes())
    game, render = db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data'])
    raw = np.frombuffer(ogdata.field(game, 'HeightMap', 'HeightMap'), '<i2')
    hw = int(round(raw.size**.5))
    n = (hw-1)//2
    gh = raw.reshape(hw, hw)/128
    from native_io import sparse_decode
    area = sparse_decode(game, 'AreaIDs').reshape(n, n)
    river = ogdata.bits(game, 'RiverGrid', n)
    try:
        ford = ogdata.bits(game, 'FordGrid', n)
    except StopIteration:
        ford = np.zeros((n, n), bool)
    mi = read_minfo(a7m.with_suffix('.a7minfo'))
    out = dict(name=a7m.stem, gh=gh, area=area, river=river, ford=ford, props=props_of(render), minfo=mi)
    lay = Path(layers) if layers else None
    if lay is not None and lay.is_file():
        z = np.load(lay)
        out['build'] = z['build']
        out['ports'] = z['ports']
    return out


def og_minfo(name):
    c = sorted((BASE/'work/og-minfo').rglob(name+'.a7minfo'), key=lambda p: str(p))
    zz = [p for p in c if 'zz_patchfiles' in str(p)]
    return read_minfo((zz or c)[-1])


def load_og(name):
    I = ogdata.Island(name)
    render = db.parse((ogdata.DECODED/name/'rd3d.data').read_bytes())
    return dict(name=name, gh=I.gh, area=I.area.reshape(I.n, I.n), river=I.river, ford=I.ford, props=props_of(render),
                minfo=og_minfo(name))


# ================================================================== measurements
def _grade(gh):
    gz, gx = np.gradient(gh, .5)
    return maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2]


def _sample(gh, x, z):
    return map_coordinates(gh, [np.asarray(z)*2, np.asarray(x)*2], order=1, mode='nearest')


def rect_mask(mi, n):
    x0, y0, x1, y1 = mi['rect']
    m = np.zeros((n, n), bool)
    m[max(0, y0):y1, max(0, x0):x1] = True
    if mi.get('bits') is not None:
        b = mi['bits']
        bm = np.repeat(np.repeat(b, BLOCK, 0), BLOCK, 1)[:n, :n]
        if bm.shape == m.shape:
            m &= bm
    return m


def rand_values(F):
    gh = F['gh']
    hc = gh[1::2, 1::2]
    n = hc.shape[0]
    mi = F['minfo']
    x0, y0, x1, y1 = mi['rect']
    inside = rect_mask(mi, n)
    box = np.zeros((n, n), bool)
    box[y0:y1, x0:x1] = True
    ring = box.copy()
    ring[y0+2:y1-2, x0+2:x1-2] = False
    grid_ring = np.ones((n, n), bool)
    grid_ring[2:-2, 2:-2] = False
    land = hc > 0
    ld = edt(box)
    out = dict(rand_rect=list(mi['rect']), rand_rect_max_side=int(max(x1-x0, y1-y0)),
               rand_land_outside=int((land & ~inside).sum()),
               rand_shallow_outside=int(((hc > SHALLOW_OUT) & ~box).sum()),
               rand_rect_ring_max=round(float(hc[ring].max()), 2),
               rand_grid_ring_max=round(float(hc[grid_ring].max()), 2),
               rand_land_margin=int(ld[land].min()) if land.any() else None)
    bad = 0
    for name, x, y, z, sc in F['props']:
        xi, zi = int(np.floor(x)), int(np.floor(z))
        if not (0 <= xi < n and 0 <= zi < n) or not inside[zi, xi]:
            bad += 1
    sl = 0
    for asset, (x, y, z) in mi['slots']:
        xi, zi = int(np.floor(x)), int(np.floor(z))
        if not (0 <= xi < n and 0 <= zi < n) or not inside[zi, xi]:
            sl += 1
    out['rand_objects_outside'] = bad+sl
    return out


def objekt_flags(props, gh):
    """Per prop: (in_water, floating).  OG trees sit on the ground at their centre (|y - ground| p1-p99 <= .04 m)."""
    if not props:
        return np.zeros(0, bool), np.zeros(0, bool)
    x = np.array([p[1] for p in props]); y = np.array([p[2] for p in props]); z = np.array([p[3] for p in props])
    k = np.array([kind_of(p[0]) for p in props])
    g = _sample(gh, x, z)
    veg = np.isin(k, ('tree', 'bush'))
    wet = veg & (g < 0.)
    floating = np.isin(k, ('tree', 'bush', 'other')) & (y-g > .5)
    return wet, floating


def objekt_values(F):
    wet, fl = objekt_flags(F['props'], F['gh'])
    ex = [dict(name=F['props'][i][0].split('/')[-1], x=round(F['props'][i][1], 1), z=round(F['props'][i][3], 1))
          for i in np.flatnonzero(wet | fl)[:8]]
    return dict(objekte_in_water=int(wet.sum()), objekte_floating=int(fl.sum()), objekte_examples=ex)


def single_rocks(F, grade=None, strict=True):
    """'Random rock in der Mitte' (tester 17.11.2026): big rock / cliff props (radius >= ROCK_R tiles) on land that
    (a) stand on flat building land (no ground steeper than .5 within radius+4 tiles, at least half of it buildable:
    area 8193, dry, grade <= .25) or (b) stand alone: no wall (grade > .6) within radius+4 and no other rock / cliff
    prop within radius+10 tiles.  OG Latium L/XL: 0-1 per island (and 0-3 for (a) on gentle OG plains)."""
    from scipy.spatial import cKDTree
    gh = F['gh']
    hc = gh[1::2, 1::2]
    n = hc.shape[0]
    g = _grade(gh) if grade is None else grade
    flat = (F['area'] == 8193) & (hc > 0) & (g <= .25)
    steep = g > .5
    wall = g > .6
    rk = [i for i, p in enumerate(F['props']) if kind_of(p[0]) in ('rock', 'cliff')]
    if not rk:
        return []
    tree = cKDTree(np.array([[F['props'][i][1], F['props'][i][3]] for i in rk]))
    res = []
    for i in rk:
        name, x, y, z, sc = F['props'][i]
        r = prop_radius(name)*sc
        if r < (ROCK_R if strict else ROCK_R-.3):
            continue
        R = int(np.ceil(r+4))
        xi, zi = int(x), int(z)
        if not (0 <= xi < n and 0 <= zi < n) or hc[zi, xi] <= 0:
            continue
        z0, z1, x0, x1 = max(0, zi-R), min(n, zi+R+1), max(0, xi-R), min(n, xi+R+1)
        zz, xx = np.mgrid[z0:z1, x0:x1]
        disk = np.hypot(zz+.5-z, xx+.5-x) <= R
        if not disk.any():
            continue
        on_plain = (steep[z0:z1, x0:x1][disk].mean() < (.05 if strict else .08)
                    and flat[z0:z1, x0:x1][disk].mean() >= (.5 if strict else .4))
        alone = (wall[z0:z1, x0:x1][disk].mean() < (.03 if strict else .05)
                 and len(tree.query_ball_point([x, z], r+10)) <= 1)    # V2 fix 2: same radius as the gate (r+12
                                                                       # let a gate-single rock pass the prune)
        if on_plain or alone:
            res.append(i)
    return res


def fels_values(F):
    idx = single_rocks(F)
    ex = [dict(name=F['props'][i][0].split('/')[-1], x=round(F['props'][i][1], 1), z=round(F['props'][i][3], 1))
          for i in idx[:8]]
    return dict(fels_single_in_plain=len(idx), fels_examples=ex)


def road_mask(F, grade=None):
    gh = F['gh']
    g = _grade(gh) if grade is None else grade
    return _road(gh[1::2, 1::2], g, F['area'], F['river'], F['ford'])


def build_mask_og(F, grade):
    """Building land from the island data (OG and generated alike): the generator's rule - area 8193, dry,
    grade <= .25, off the river, the 14 largest components > 220 tiles."""
    return _build_mask(F['gh'][1::2, 1::2], grade, F['area'], F['river'])


def _build_mask(hc, grade, area, river):
    el = (area == 8193) & (hc > 0) & (grade <= .25) & (edt(~river) > 2.2)
    lab, k = label(el)
    pop = np.bincount(lab.ravel()); pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    return np.isin(lab, order[pop[order] > 220])


def strasse_values(F):
    gh = F['gh']
    hc = gh[1::2, 1::2]
    n = hc.shape[0]
    g = _grade(gh)
    road = road_mask(F, g)
    if not road.any():
        return dict(strasse_slots_cut=None, strasse_build_cut=None)
    build = build_mask_og(F, g)          # from the exported game data (not the terrain-stage mask of layers.npz)
    # main network = the road component with the most building land; it has to reach a harbour (port curves of
    # the build, OG: any coast)
    hm = harbour_mask(n, F.get('ports'), hc)
    lab, main = main_network(road, build)
    harbour = bool(((lab == main) & hm).any())
    net = harbour_net(road, build, hm)            # every road network that reaches one of the island's harbours
    dnet = edt(~net)
    cut = []
    for asset, (x, y, z) in F['minfo']['slots']:
        if asset not in MINE_G+RIVER_G:
            continue
        xi, zi = int(np.clip(x, 0, n-1)), int(np.clip(z, 0, n-1))
        if dnet[zi, xi] > SLOT_REACH:
            cut.append(dict(kind='mine' if asset in MINE_G else 'river', x=round(x, 1), z=round(z, 1),
                            dist=round(float(dnet[zi, xi]), 1)))
    blab, bk = label(build)
    cut_tiles, cut_parts = 0, []
    for i in range(1, bk+1):
        m = blab == i
        if not (m & net).any():
            cut_tiles += int(m.sum())
            zz, xx = np.nonzero(m)
            cut_parts.append(dict(tiles=int(m.sum()), x=round(float(xx.mean()), 1), z=round(float(zz.mean()), 1)))
    return dict(strasse_slots_cut=len(cut), strasse_build_cut=cut_tiles, strasse_slot_examples=cut[:8],
                strasse_build_parts=cut_parts[:8], strasse_net_tiles=int(net.sum()), strasse_main_harbour=harbour)


def values(F):
    v = {}
    v.update(rand_values(F))
    v.update(objekt_values(F))
    v.update(fels_values(F))
    v.update(strasse_values(F))
    return v


def gate_values(a7m, layers=None):
    """B2 values of an exported island; layers = build/layers.npz (default: next to the build folder)."""
    a7m = Path(a7m)
    if layers is None:
        for p in a7m.parents:
            if (p/'layers.npz').is_file():
                layers = p/'layers.npz'
                break
    v = values(load_generated(a7m, layers))
    v['b2_version'] = VERSION
    return v


# ================================================================== fixes (used by the build, see install_build)
TAPER_DEPTH = -6.5             # sea floor at the edge of the active area (OG rect ring: -4.5 .. -7.7 m)
TAPER_W = 10.                  # tiles over which the shelf is lowered towards the edge (underwater only)
RECT_CAP = 432                 # L / XL ActiveMapRect side: smallest neighbour distance of all 5 Latium layouts (corners_01
                               # 432; TAMPER slot 435; OG maximum 416) - the rect never reaches a neighbour's slot
LAND_SIDE_MAX = 408            # XL plan: land box side (terrain growth + shelf still fit the 432 rect; OG XL04 412 x 387)


def active_area(h, cap):
    """ActiveMapRect (x0, y0, x1, y1) and ActiveMapGrid bits (g x g) like OG: blocks of 8 tiles that hold land or
    sea floor above -6 m, grown by one block; rect = their box, at most `cap` tiles per side (window centred on the
    land box when the island would be larger - the gate then reports what lies outside)."""
    hc = h[1::2, 1::2]
    n = hc.shape[0]
    g = n//BLOCK
    bm = hc[:g*BLOCK, :g*BLOCK].reshape(g, BLOCK, g, BLOCK).max(axis=(1, 3)) > SHALLOW_RECT
    bits = binary_dilation(bm, iterations=1)
    by, bx = np.nonzero(bits)
    lo = [int(bx.min()), int(by.min())]
    hi = [int(bx.max())+1, int(by.max())+1]
    cb = cap//BLOCK
    zz, xx = np.nonzero(hc > 0)
    cen = [(xx.min()+xx.max()+1)/2/BLOCK, (zz.min()+zz.max()+1)/2/BLOCK]
    for a in (0, 1):
        if hi[a]-lo[a] > cb:
            s = int(round(cen[a]-cb/2))
            s = min(max(s, lo[a]), hi[a]-cb)
            lo[a], hi[a] = s, s+cb
    win = np.zeros_like(bits)
    win[lo[1]:hi[1], lo[0]:hi[0]] = True
    bits &= win
    rect = (lo[0]*BLOCK, lo[1]*BLOCK, hi[0]*BLOCK, hi[1]*BLOCK)
    return rect, bits


def active_mask(rect, bits, n):
    return rect_mask(dict(rect=rect, bits=bits), n)


def edge_taper(h, rect, bits):
    """Lower the sea floor towards the edge of the active area (only cells below the waterline): the island never
    ends in visible shallow water (tester 17.11.2026: 'die Insel cutted weg ... wie eine Linie')."""
    n = (h.shape[0]-1)//2
    m = np.zeros((n+2, n+2), bool)
    m[1:-1, 1:-1] = active_mask(rect, bits, n)
    d = edt(m)[1:-1, 1:-1]-.5                                   # tiles to the outside (grid edge = outside)
    zz, xx = np.mgrid[:h.shape[0], :h.shape[1]]*.5
    dh = map_coordinates(d, [np.clip(zz-.5, 0, n-1), np.clip(xx-.5, 0, n-1)], order=1, mode='nearest')
    lim = TAPER_DEPTH*np.clip(1-dh/TAPER_W, 0, 1)
    lim[dh <= 0] = TAPER_DEPTH
    out = h.copy()
    wet = h < 0
    out[wet] = np.minimum(h[wet], lim[wet])
    return out


def keep_props(recs, h, area, active):
    """Per render instance: keep?  Drops props outside the active area, trees / bushes standing in the water or
    hovering above the ground, and big rocks / cliffs alone on flat building land (stricter than the gate)."""
    n = active.shape[0]
    keep = np.ones(len(recs), bool)
    why = {}
    if not recs:
        return keep, why
    for i, (name, x, y, z, sc) in enumerate(recs):
        xi, zi = int(np.floor(x)), int(np.floor(z))
        if not (0 <= xi < n and 0 <= zi < n) or not active[zi, xi]:
            keep[i] = False
            why['outside'] = why.get('outside', 0)+1
    x = np.array([r[1] for r in recs]); y = np.array([r[2] for r in recs]); z = np.array([r[3] for r in recs])
    k = np.array([kind_of(r[0]) for r in recs])
    g = _sample(h, x, z)
    veg = np.isin(k, ('tree', 'bush'))
    wet = veg & (g < .05)
    fl = np.isin(k, ('tree', 'bush', 'other')) & (y-g > .4)
    for m, key in ((wet, 'in_water'), (fl, 'floating')):
        why[key] = int((m & keep).sum())
        keep &= ~m
    why['single_rock'] = 0
    for _ in range(8):      # V2 fix 2: repeat on the kept props until stable - removing one rock can leave its
        idx = np.nonzero(keep)[0]    # neighbour alone (XL-0007 fels_single_in_plain 1 after a single pass)
        rocks = [idx[j] for j in single_rocks(dict(gh=h, area=area, props=[recs[i] for i in idx]), strict=False)]
        if not rocks:
            break
        why['single_rock'] += len(rocks)
        keep[rocks] = False
    return keep, why


def filter_instances(render, h, area, active):
    """Rewrite the render Instances element without the dropped props (FileNames stay)."""
    recs = props_of(render)
    keep, why = keep_props(recs, h, area, active)
    lo, hi = element(render, 'Instances')
    body = render.nodes[lo+1:hi]
    groups, cur, depth = [], [], 0
    for node in body:
        cur.append(node)
        if node[0] == 'open':
            depth += 1
        elif node[0] == 'close':
            depth -= 1
            if depth == 0:
                groups.append(cur)
                cur = []
    assert not cur and len(groups) == len(recs), (len(groups), len(recs))
    render.nodes[lo+1:hi] = [nd for gp, kp in zip(groups, keep) for nd in gp if kp]
    why['kept'] = int(keep.sum())
    return why


def _road(hc, grade, area, river, ford):
    return (area == 8193) & (hc > 0) & ((grade <= ROAD_GRADE) | ford) & ~(river & ~ford)


def main_network(road, build):
    """Main road network = the road component with the most building land (the harbour city)."""
    lab, k = label(road)
    if k == 0:
        return lab, 0
    bl = np.bincount(lab[build & (lab > 0)].ravel(), minlength=k+1)
    bl[0] = -1
    if bl.max() <= 0:
        pop = np.bincount(lab.ravel()); pop[0] = 0
        return lab, int(np.argmax(pop))
    return lab, int(np.argmax(bl))


def harbour_mask(n, ports=None, hc=None):
    """Harbour tiles: the harbour curves of the build (layers 'ports' x/z, or the build's port arcs) grown by 4
    tiles; without ports (OG islands) every dry coast tile."""
    m = np.zeros((n, n), bool)
    if ports is not None and len(ports):
        P = np.clip(np.asarray(ports, float)[:, :2].astype(int), 0, n-1)
        m[P[:, 1], P[:, 0]] = True
        return binary_dilation(m, iterations=4)
    if hc is not None:
        return (hc > 0) & (edt(hc > 0) <= 2)
    return m


def harbour_net(road, build, hm):
    """Union of the road networks that reach a harbour (each harbour bay can carry a Kontor); the main network
    (most building land) always counts, the gate checks separately that it reaches a harbour."""
    lab, main = main_network(road, build)
    ids = np.unique(lab[hm & (lab > 0)])
    return np.isin(lab, ids[ids > 0]) | (lab == main)


def unreached(road, build, slots, n, hm=None):
    """Targets without road access: build components outside every harbour network, slot feet farther than
    SLOT_REACH from them."""
    if hm is None:
        lab, main = main_network(road, build)
        net = lab == main
    else:
        net = harbour_net(road, build, hm)
    dnet = edt(~net)
    out = []
    blab, bk = label(build)
    for i in range(1, bk+1):
        m = blab == i
        if not (m & net).any():
            out.append(('build', m))
    zz, xx = np.mgrid[:n, :n]
    for x, z in slots:
        xi, zi = int(np.clip(x, 0, n-1)), int(np.clip(z, 0, n-1))
        if dnet[zi, xi] > SLOT_REACH:
            out.append(('slot', np.hypot(zz+.5-z, xx+.5-x) <= SLOT_REACH))
    return net, out


def road_repair(h, area, river, ford, build, slots, max_new=120, rounds=16, hm=None):
    """Connect building areas and slot feet to the main road network: least-cost path over dry land with road
    slope (area IDs -> 8193) and across rivers (FordGrid, like the OG fords).  Changes area / ford in place."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    hc = h[1::2, 1::2]
    n = hc.shape[0]
    grade = _grade(h)
    st = dict(paths=0, new_tiles=0, ford_tiles=0, failed=0)
    dry_ok = (hc > 0) & (grade <= ROAD_GRADE)
    wet_ok = river & (hc > -1.5)
    passable = dry_ok | wet_ok
    idx = np.arange(n*n).reshape(n, n)
    bad = set()
    for _ in range(rounds):
        road = _road(hc, grade, area, river, ford)
        build = _build_mask(hc, grade, area, river)          # building land as the game data offers it
        net, todo = unreached(road, build, slots, n, hm)
        todo = [t for t in todo if (t[1] & passable).any() and t[1].tobytes().__hash__() not in bad]
        if not todo:
            break
        cost = np.where(road, 1., np.where(wet_ok & ~dry_ok, 8., 4.))
        cost[~passable] = np.inf
        rows, cols, w = [], [], []
        for dz, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            a = idx[max(0, -dz):n-max(0, dz), max(0, -dx):n-max(0, dx)]
            b = idx[max(0, dz):n+min(0, dz), max(0, dx):n+min(0, dx)]
            cb = cost.ravel()[b.ravel()]
            ca = cost.ravel()[a.ravel()]
            ok = np.isfinite(ca) & np.isfinite(cb)
            rows.append(a.ravel()[ok]); cols.append(b.ravel()[ok]); w.append(cb[ok])
        G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n*n, n*n)).tocsr()
        src = np.flatnonzero((net & passable).ravel())
        dist, pred, _ = dijkstra(G, indices=src, min_only=True, return_predecessors=True)
        fixed = False
        for kind, tm in todo:
            tgt = np.flatnonzero((tm & passable).ravel())
            j = tgt[np.argmin(dist[tgt])]
            if not np.isfinite(dist[j]):
                st['failed'] += 1
                bad.add(tm.tobytes().__hash__())
                continue
            path = []
            netr = net.ravel()
            while j >= 0 and not netr[j]:
                path.append(j)
                j = pred[j]
            P = np.zeros(n*n, bool)
            P[path] = True
            P = P.reshape(n, n)
            new = P & ~road
            if new.sum() > max_new:
                st['failed'] += 1
                bad.add(tm.tobytes().__hash__())
                continue
            W = (binary_dilation(P) & passable & ~road) | new
            area[W & (hc > 0)] = 8193
            ford[W & river] = True
            st['paths'] += 1
            st['new_tiles'] += int((W & (hc > 0)).sum())
            st['ford_tiles'] += int((W & river).sum())
            fixed = True
            break
        if not fixed:
            break
    # building pockets that no road reaches (plateau without a ramp): no building land there (AreaID 1, like the
    # unbuildable OG mountain plateaus) - the game must never offer a 'Bauflaeche ohne Strassenanschluss'
    st['dropped_tiles'] = 0
    for _ in range(6):                                   # a dropped pocket can move a smaller one into the top 14
        road = _road(hc, grade, area, river, ford)
        build = _build_mask(hc, grade, area, river)
        lab, main = main_network(road, build)
        net = harbour_net(road, build, hm) if hm is not None else lab == main
        cut = [tm for kind, tm in unreached(road, build, slots, n, hm)[1] if kind == 'build']
        if not cut:
            break
        for tm in cut:
            comps = np.unique(lab[tm & (lab > 0) & ~net])
            m = np.isin(lab, comps[comps > 0]) & (area == 8193)
            area[m] = 1
            st['dropped_tiles'] += int(m.sum())
    road = _road(hc, grade, area, river, ford)
    st['left'] = len(unreached(road, _build_mask(hc, grade, area, river), slots, n, hm)[1])
    return st


STATE = {}


def main_land(out):
    """Terrain stage: the connected building land (area 8193, dry, road slope) of the main network, grown by 4
    (the build stage connects the last tiles, see road_repair)."""
    h = out['h']
    hc = h[1::2, 1::2]
    land = (out['area'] == 8193) & (hc > 0) & (_grade(h) <= ROAD_GRADE)
    lab, k = label(land)
    if k == 0:
        return land
    pop = np.bincount(lab.ravel()); pop[0] = 0
    return binary_dilation(lab == int(np.argmax(pop)), iterations=4)


def install_terrain_stage():
    """Child process, terrain stage (called from slots_r3b.install_terrain): OG mine sites only at the foot of the
    connected building land - no 'Bergzugang' in an 8193 pocket that no road reaches (tester 17.11.2026)."""
    import slots_v112 as S112
    if getattr(S112.mine_sites, '_b2', False):
        return
    inner = S112.mine_sites

    def mine_sites(out, lib, want, taken, rng, *a, **kw):
        area = out['area']
        cut = (area == 8193) & ~main_land(out)
        out['area'] = np.where(cut, 0, area).astype(area.dtype)
        try:
            return inner(out, lib, want, taken, rng, *a, **kw)
        finally:
            out['area'] = area
    mine_sites._b2 = True
    S112.mine_sites = mine_sites


def _build_module():
    for name in ('build_sinus_viridis_16', '__main__'):
        m = sys.modules.get(name)
        if m is not None and hasattr(m, 'transfer_props') and hasattr(m, 'SIZE'):
            return m
    raise RuntimeError('build_sinus_viridis_16 not loaded')


def install_build_stage():
    """Child process, build stage (called from slots_r3b.install_build, before build_sinus_viridis_16 is imported):
    the hooks go in when the slot objects are authored (main(), right after load / marine layers):
      * ActiveMapRect + block mask like OG, sea floor lowered towards its edge (in place, underwater only);
      * render props: none outside the active area, no trees in the water / in the air, no single big rocks on
        flat building land;
      * AreaIDs / FordGrid: road connections from building areas and slot feet to the main network;
      * .a7minfo: the rect and the mask are written."""
    import slots_v112 as S112
    if getattr(S112.author_objects, '_b2', False):
        return
    inner = S112.author_objects

    def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
        B = _build_module()
        h = terrain[0]
        n = (h.shape[0]-1)//2
        rect, bits = active_area(h, min(n, RECT_CAP))
        old = h.copy()
        h[...] = edge_taper(h, rect, bits)
        STATE.update(rect=rect, bits=bits, n=n, h=h, build=np.asarray(terrain[1], bool),
                     ports=[(float(p[0]), float(p[2])) for arc, _ in ports for p in arc])
        print('b2 active area', rect, 'blocks', int(bits.sum()), 'taper cells', int((h < old).sum()), flush=True)
        _hook_late(B, S112)
        return inner(game, meta, terrain, ports, river_dist, channel, zone, rng)
    author_objects._b2 = True
    S112.author_objects = author_objects


def _hook_late(B, S112):
    if getattr(B, '_b2_late', False):
        return
    B._b2_late = True
    orig_tp = B.transfer_props

    def transfer_props(d, render, h, build):
        res = orig_tp(d, render, h, build)
        act = active_mask(STATE['rect'], STATE['bits'], STATE['n'])
        why = filter_instances(render, h, d['area'], act)
        STATE['props'] = why
        STATE['slots'] = [(s['pos'][0], s['pos'][2]) for s in d.get('og_slot_sites', [])]
        print('b2 props', why, flush=True)
        return res
    B.transfer_props = transfer_props

    orig_rw = S112.rewrite_grids

    def rewrite_grids(game, area, river, ford):
        slots = [(s['pos'][0], s['pos'][2]) for s in S112.SITES]
        try:
            st = road_repair(STATE['h'], area, river, ford, STATE['build'], slots,
                             hm=harbour_mask(STATE['n'], STATE.get('ports'), STATE['h'][1::2, 1::2]))
        except Exception as e:                       # noqa: BLE001  (the gate reports what is left)
            st = dict(error=repr(e))
        STATE['roads'] = st
        print('b2 roads', st, flush=True)
        return orig_rw(game, area, river, ford)
    S112.rewrite_grids = rewrite_grids

    native = B.native
    orig_write = native.write

    def write(path, data):
        if str(path).endswith('.a7minfo') and 'rect' in STATE:
            data = set_active_area(data, STATE['rect'], STATE['bits'])
        return orig_write(path, data)
    native.write = write


def set_active_area(data, rect, bits):
    from native_io import replace
    meta = db.parse(data)
    for i, n, b, s in list(attributes(meta)):
        if n == 'ActiveMapRect':
            replace(meta, i, struct.pack('<iiii', *rect))
        elif n == 'bits' and s and s[-1] == 'ActiveMapGrid':
            replace(meta, i, pack_active_grid(bits.astype(np.uint8), len(b)))
    return db.build(meta)


# ================================================================== map check (karte_r5 check_map)
SLOT_SIDE = {'XL': 435, 'L': 435, 'M': 320, 'S': 256, 'VM': 320, 'VS': 256, 'K': 768}


def _overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])), max(0, min(a[3], b[3])-max(a[1], b[1]))


def karte_values(dest, meta=None):
    """Neighbouring islands of a map package must not share ground.  World rect of an island = its ActiveMapRect
    placed at the template position (model A: the game puts the active rect into the slot, like the OG pool islands
    whose rects are offset differently in every rotation); model B (whole grid at the position) only as info."""
    dest = Path(dest)
    meta = meta or json.loads((dest/'karte-r5.json').read_text(encoding='utf-8'))
    rows = []
    for a in meta['places']:
        if a.get('seed') is None:
            continue
        key = f'{a["cls"]}-{a["seed"]}'
        isl = meta['islands'].get(key)
        if isl is None:
            continue
        mi = None
        for m in meta['island_mods']:
            p = dest/m/isl['path']
            if p.with_suffix('.a7minfo').is_file():
                mi = read_minfo(p.with_suffix('.a7minfo'))
                break
        if mi is None:
            continue
        x, y = a['pos']
        x0, y0, x1, y1 = mi['rect']
        rows.append(dict(island=key, cls=a['cls'], pos=[x, y], rect=list(mi['rect']), side=max(x1-x0, y1-y0),
                         slot=SLOT_SIDE.get(a['cls']), A=(x, y, x+x1-x0, y+y1-y0), B=(x+x0, y+y0, x+x1, y+y1)))
    pairs, worst_a, worst_b = [], 0, 0
    for i, r in enumerate(rows):
        for s in rows[i+1:]:
            oa = min(_overlap(r['A'], s['A']))
            ob = min(_overlap(r['B'], s['B']))
            worst_a, worst_b = max(worst_a, oa), max(worst_b, ob)
            if oa or ob:
                pairs.append(dict(a=r['island'], b=s['island'], overlap_A=oa, overlap_B=ob))
    too_big = [r['island'] for r in rows if r['slot'] and r['side'] > r['slot']]
    return dict(karte_rect_overlap=worst_a, karte_rect_overlap_grid_model=worst_b, karte_rect_too_big=too_big,
                karte_pairs=pairs[:20], karte_islands=len(rows), ok=bool(worst_a == 0 and not too_big),
                b2_version=VERSION)


# ================================================================== before / after sheet (report)
def _shade(hc, px):
    from PIL import Image
    gz, gx = np.gradient(hc)
    sh = np.clip(.75-(gx*.6-gz*.6), .25, 1.1)
    rgb = np.zeros(hc.shape+(3,), np.float32)
    land = hc > 0
    rgb[..., 0] = np.where(land, 120+40*np.clip(hc/25, 0, 1), np.interp(hc, [-16, -6, -3, 0], [20, 40, 70, 110]))
    rgb[..., 1] = np.where(land, 140+20*np.clip(hc/25, 0, 1), np.interp(hc, [-16, -6, -3, 0], [55, 90, 140, 170]))
    rgb[..., 2] = np.where(land, 80+60*np.clip(hc/25, 0, 1), np.interp(hc, [-16, -6, -3, 0], [95, 140, 175, 190]))
    rgb[land] *= sh[land, None]
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    return img.resize((px, px), Image.Resampling.BILINEAR)


def _panel(hc, rect, vals, title, px=420):
    from PIL import ImageDraw
    n = hc.shape[0]
    img = _shade(hc, px)
    d = ImageDraw.Draw(img)
    f = px/n
    x0, y0, x1, y1 = rect
    d.rectangle([x0*f, y0*f, x1*f-1, y1*f-1], outline=(255, 60, 60) if max(x1-x0, y1-y0) > RECT_CAP else (60, 255, 60), width=2)
    for e in vals.get('strasse_slot_examples') or []:
        cx, cz = e['x']*f, e['z']*f
        d.ellipse([cx-6, cz-6, cx+6, cz+6], outline=(255, 0, 255), width=3)
    for e in vals.get('strasse_build_parts') or []:
        cx, cz = e['x']*f, e['z']*f
        d.rectangle([cx-6, cz-6, cx+6, cz+6], outline=(255, 140, 0), width=3)
    for e in vals.get('fels_examples') or []:
        cx, cz = e['x']*f, e['z']*f
        d.line([cx-6, cz-6, cx+6, cz+6], fill=(255, 255, 0), width=3)
        d.line([cx-6, cz+6, cx+6, cz-6], fill=(255, 255, 0), width=3)
    lines = [title, 'rect %dx%d  ring %.1f m' % (x1-x0, y1-y0, vals.get('rand_rect_ring_max', 0)),
             'slots cut %s  build cut %s' % (vals.get('strasse_slots_cut'), vals.get('strasse_build_cut')),
             'trees water %s air %s  rocks %s' % (vals.get('objekte_in_water'), vals.get('objekte_floating'),
                                                  vals.get('fels_single_in_plain'))]
    d.rectangle([0, 0, px, 14*len(lines)+4], fill=(0, 0, 0))
    for i, t in enumerate(lines):
        d.text((4, 2+14*i), t, fill=(255, 255, 255))
    return img


def sheet(items, out_png, px=420):
    """items: [(label, before_layers_npz or None, before_vals, before_rect, after_layers_npz, after_vals, after_rect)]."""
    from PIL import Image
    W = Image.new('RGB', (2*px+12, (px+6)*len(items)+4), (30, 30, 30))
    for r, (lab, bl, bv, br, al, av, ar) in enumerate(items):
        if bl is not None and Path(bl).is_file():
            hb = np.load(bl)['hc']
            W.paste(_panel(hb, br, bv, lab+' VORHER', px), (4, 4+r*(px+6)))
        elif bl is not None and (Path(bl).parent/'Inselvorschau.png').is_file():
            from PIL import ImageDraw
            im = Image.open(Path(bl).parent/'Inselvorschau.png').convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im = im.resize((px, px))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, px-1, px-1], outline=(255, 60, 60), width=2)
            d.rectangle([0, 0, px, 18], fill=(0, 0, 0))
            d.text((4, 2), lab+' VORHER (Vorschau, rect %s)' % bv.get('rand_rect_max_side'), fill=(255, 255, 255))
            W.paste(im, (4, 4+r*(px+6)))
        if al is not None and Path(al).is_file():
            ha = np.load(al)['hc']
            W.paste(_panel(ha, ar, av, lab+' NACHHER', px), (px+8, 4+r*(px+6)))
    W.save(out_png)
    return out_png


# ================================================================== limits
def og_reference(force=False):
    """B2 values of the Latium pool islands (decoded OG data) - cached."""
    if OG_REF.is_file() and not force:
        return json.loads(OG_REF.read_text())
    ref = {}
    for name in ogdata.NAMES:
        if not name.startswith('roman_island_') or not (ogdata.DECODED/name/'rd3d.data').is_file():
            continue
        try:
            F = load_og(name)
        except Exception as e:                       # noqa: BLE001
            ref[name] = dict(error=repr(e))
            continue
        ref[name] = {k: v for k, v in values(F).items()}
        print(name, json.dumps({k: v for k, v in ref[name].items() if not isinstance(v, list)}), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    OG_REF.write_text(json.dumps(ref, indent=1, default=str))
    return ref


def gate_limits(cls=None):
    """Hard B2 rules.  Rect side = OG maximum of the class; ring / shallow from the OG islands; the rest 0."""
    lim = {
        'rand_land_outside': ('==', 0),
        'rand_objects_outside': ('==', 0),
        'rand_shallow_outside': ('<=', 0),
        'rand_rect_ring_max': ('<=', -3.0),
        'objekte_in_water': ('==', 0),
        'objekte_floating': ('==', 0),
        'fels_single_in_plain': ('==', 0),
        'strasse_slots_cut': ('==', 0),
        'strasse_build_cut': ('==', 0),
        'strasse_main_harbour': ('==', True),
    }
    if cls in CLASS_RECT:
        lim['rand_rect_max_side'] = ('<=', CLASS_RECT[cls])
    return lim


def check(vals, cls=None):
    rows = {}
    for key, (op, lim) in gate_limits(cls).items():
        v = vals.get(key)
        if v is None:
            continue
        ok = {'<=': v <= lim, '==': v == lim, '>=': v >= lim}[op]
        rows[key] = dict(value=v, rule=[op, lim], ok=bool(ok))
    return rows


def main(argv):
    if argv[:1] == ['og']:
        og_reference(force=True)
    elif argv[:1] == ['karte']:
        print(json.dumps(karte_values(argv[1]), indent=1, default=str))
    elif argv[:1] == ['island']:
        v = gate_values(argv[1], argv[2] if len(argv) > 2 else None)
        print(json.dumps(v, indent=1, default=str))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
