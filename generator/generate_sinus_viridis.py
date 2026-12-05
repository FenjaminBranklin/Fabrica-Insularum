"""Generate and export Sinus Viridis, a 512-tile Anno 117 island."""

import io
import json
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
WORK = BASE / 'work'
sys.path.insert(0, str(BASE))
import appenv; appenv.setup()            # release: bundled helpers (vendor/), no developer paths
ORIGINAL = appenv.VENDOR

from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.interpolate import CubicSpline
from native_io import db, attributes, element, end, replace, sparse_encode, sparse_decode
import rda_writer

SIZE = 512
TARGET = 41686
PATH = 'data/sinus_viridis/relief/roman_island_extralarge_04/roman_island_extralarge_04.a7m'
OUT = BASE / 'Sinus Viridis 1.1'
MOD = OUT / '[Map] Sinus Viridis (TAMPER)'
DEST = MOD / Path(PATH).parent
STEM = Path(PATH).stem
GD = DEST / '_gamedata' / STEM
MATERIAL_IDS = (1, 13, 23, 5, 15, 7)
MATERIAL_BITS = sum(1 << i for i in MATERIAL_IDS)
HARBOUR_ID = 9261652637982392321
RIVER_ID = 9280792936398717161
RIVER_SLOTS = {9271785737143976271, 9271785737143976272, 9271785737143976273}
RIVER_DETAILS = {9271785737143976203, 9271785737143976205, 9271785737143976207}
RIVER_BANK_PROPS = range(9271785737143976212, 9271785737143976270)
RIVER_SLOT_POSITIONS = ((226, 373), (243.16667175, 364.16665649), (206.33332825, 370.3333435))


def read_field(doc, name, scope=None):
    return next(b for _, n, b, s in attributes(doc) if n == name and (scope is None or s[-1] == scope))


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def sample(array, x, z, step=0.5):
    x, z = np.broadcast_arrays(x, z)
    points = [z.ravel() / step, x.ravel() / step]
    return map_coordinates(array, points, order=1, mode='nearest').reshape(x.shape)


def bit_grid(doc, scope):
    return np.unpackbits(np.frombuffer(read_field(doc, 'bits', scope), 'u1'), bitorder='little').reshape(SIZE, SIZE).astype(bool)


def bit_bytes(grid):
    return np.packbits(grid, axis=-1, bitorder='little').tobytes()


def signed_distance(mask):
    return (distance_transform_edt(mask) - distance_transform_edt(~mask)) * .5


def write_ref(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# P4 (task f5bfd18914): the build / export write thousands of pages into a few folders; mkdir(exist_ok) per file cost
# ~21 s per K build stage on Windows.  Write first, create the folder only when it is missing (same files, same bytes).
import os  # noqa: E402  (P4 switch only)
P4_OFF = os.environ.get('P4_OFF', '') == '1'


def write(path, data):
    if P4_OFF:
        return write_ref(path, data)
    try:
        path.write_bytes(data)
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def parse_payloads():
    return tuple(db.parse((WORK / 'xl04-current-payload' / filename).read_bytes())
                 for filename in ('gamedata.data', 'rd3d.data'))


def native_path(game, key):
    for _, name, payload, stack in attributes(game):
        if (name, stack) != ('Data', ('GameSessionManager', 'AreaManagerData', '1')):
            continue
        doc = db.parse(payload)
        for i, n, b, _ in attributes(doc):
            if n != 'ID' or int.from_bytes(b, 'little') != key:
                continue
            result = []
            for _, pn, pb, ps in attributes(db.FileDB(doc.nodes[i:], doc.tags, doc.attrs, doc.version)):
                if pn == 'p' and len(pb) == 12:
                    result.append(struct.unpack('<fff', pb))
                if pn in ('RenderFlags', 'RenderOrder', 'ColorShallow', 'CoastWidth'):
                    break
            return np.array(result)
    raise ValueError(f'Missing native path {key}')


def river_channel_distance(game, x, z):
    points = native_path(game, RIVER_ID)
    distances = np.full(x.shape, np.inf)
    for (ax, _, az), (bx, _, bz) in zip(points, points[1:]):
        dx, dz = bx-ax, bz-az
        t = np.clip(((x-ax)*dx + (z-az)*dz)/(dx*dx + dz*dz), 0, 1)
        distances = np.minimum(distances, np.hypot(x-ax-t*dx, z-az-t*dz))
    return distances


def authored_coast():
    # Latium L03 and XL02 use asymmetric headlands around broad bays.
    points = np.array([
        (145, 309), (144, 297), (130, 287), (135, 275), (124, 264),
        (126, 252), (145, 236), (150, 220), (172, 218), (182, 211),
        (201, 217), (214, 210), (236, 216), (245, 228), (260, 228),
        (277, 239), (292, 237), (308, 244), (330, 246), (341, 257),
        (362, 260), (373, 269), (368, 278), (343, 278), (330, 272),
        (316, 284), (300, 280), (292, 290), (270, 292), (251, 308),
        (247, 324), (252, 340), (269, 344), (284, 351), (305, 346),
        (319, 354), (341, 349), (350, 357), (368, 360), (379, 374),
        (376, 384), (387, 397), (382, 412), (366, 422), (369, 439),
        (358, 446), (351, 463), (335, 469), (324, 461), (298, 453),
        (283, 460), (258, 458), (237, 469), (218, 464), (212, 455),
        (189, 450), (171, 434), (154, 432), (144, 417), (128, 413),
        (118, 402), (127, 393), (124, 383), (145, 371), (158, 356),
        (154, 340), (146, 327), (145, 309),
    ])
    steps = np.arange(len(points))
    coast = CubicSpline(steps, points, bc_type='periodic')(np.linspace(0, steps[-1], 1200))
    from PIL import ImageDraw
    mask = Image.new('1', (2 * SIZE + 1, 2 * SIZE + 1))
    ImageDraw.Draw(mask).polygon([tuple(p * 2) for p in coast], fill=1)
    return gaussian_filter(signed_distance(np.asarray(mask)), 1.5)


def limit_grade(values, axis, per_sample):
    array = np.moveaxis(values, axis, -1)
    ramp = np.arange(array.shape[-1]) * per_sample
    forward = np.minimum.accumulate(array - ramp, axis=-1) + ramp
    backward = np.minimum.accumulate((array + ramp)[..., ::-1], axis=-1)[..., ::-1] - ramp
    return np.moveaxis(np.minimum(forward, backward), -1, axis)


def geometry(game):
    old = np.frombuffer(read_field(game, 'HeightMap', 'HeightMap'), '<i2').reshape(1025, 1025) / 128
    z, x = np.mgrid[:1025, :1025] * .5
    rng = np.random.default_rng(11704)
    coast = authored_coast()
    abrasions = gaussian_filter(rng.normal(size=x.shape), (2, 4.2))
    coves = gaussian_filter(rng.normal(size=x.shape), (9, 6))
    coast += .68 * abrasions / abrasions.std() + 1.42 * coves / coves.std()
    harbours = native_path(game, HARBOUR_ID)[:7]
    segments = [a + (b-a)*t for a, b in zip(harbours, harbours[1:]) for t in np.linspace(0, 1, 8)]
    hd = np.min([np.hypot(x - px, z - pz) for px, _, pz in segments], axis=0)
    mouth = np.hypot(x-252, z-340)
    original_river = bit_grid(game, 'RiverGrid') & (np.arange(SIZE)[:, None] >= 337)
    path_distance = river_channel_distance(game, x, z)
    river = original_river | ((path_distance[1::2, 1::2] <= 1.5) & (z[1::2, 1::2] >= 340))
    ford = bit_grid(game, 'FordGrid') & river
    river_hd = np.pad(np.repeat(np.repeat(original_river, 2, axis=0), 2, axis=1), ((0, 1), (0, 1)))
    rd = np.minimum(distance_transform_edt(~river_hd) * .5, np.maximum(path_distance-1.2, 0))
    river_neighbourhood = smooth((16-rd)/9) * smooth((z-329)/12)
    influence = np.maximum.reduce((smooth((20-hd)/13), smooth((18-mouth)/12), river_neighbourhood))
    scores = coast * (1-influence) + np.clip(old * 10, -18, 18)*influence
    # Keep the anchor bays open to the sea as the land area is fitted.
    western_bay = (np.hypot((x-99)/66, (z-333-.18*(x-99))/37)-1)*35 + .65*coves/coves.std()
    reach = np.maximum(x-251, 0)
    inlet_axis = 340 - .10*reach - 19*smooth(reach/142) + 5.2*np.sin(reach/16)*smooth(reach/44)
    inlet_width = 3 + 31*smooth(reach/118) + 5*smooth(reach/230)
    estuary = np.maximum(251-x, np.abs(z-inlet_axis)-inlet_width + .42*coves/coves.std())
    slot_distance = np.min([np.hypot(x-px, z-pz) for px,pz in RIVER_SLOT_POSITIONS], axis=0)
    precious = np.maximum.reduce((smooth((29-rd)/20), smooth((19-slot_distance)/11), smooth((14-mouth)/9))) * smooth((z-331)/9)
    watershed = smooth((40-np.hypot(x-183,z-412))/22) * smooth((z-382)/16)*smooth((x-155)/20)
    precious = np.maximum(precious, watershed)
    bank = (rd[1::2,1::2] < 3.0) | river
    massifs = native_relief(old, x, z)
    soil = gaussian_filter(rng.normal(size=x.shape), 7.5)
    soil *= .11 / max(soil.std(), 1e-7)
    waves = .36*np.sin(x*.032+z*.057) + .33*np.cos(z*.079-x*.044)
    low, high = -42.0, 30.0
    best = None
    for _ in range(23):
        cutoff = (low+high)*.5
        score = np.minimum.reduce((scores-cutoff*(1-influence), western_bay, estuary))
        islands, _ = label(score>0)
        land = islands == (1 + np.argmax(np.bincount(islands.ravel())[1:]))
        d = signed_distance(land)
        # Buildable shelves alternate with authentic raised rock, with the river
        # valley and its original work areas protected during the surface fit.
        terrace = np.clip(d*.091, -14, 7.6) + smooth((d-5)/37)*(1.7 + waves + soil)
        baseline = limit_grade(limit_grade(terrace, 0, .073), 1, .073)
        rock = massifs * smooth((d-1)/11) * (1-smooth((42-hd)/24))
        h = (baseline+rock)*(1-precious) + old*precious
        h = np.where(land, np.maximum(h,.025), np.minimum(h,-.025))
        h = np.rint(h*128).astype('<i2').astype(float)/128
        hc = h[1::2,1::2]
        slope = np.hypot(*np.gradient(h,.5))
        steep = np.maximum.reduce((slope[:-2:2,:-2:2], slope[2::2,:-2:2], slope[:-2:2,2::2],
                                   slope[2::2,2::2], slope[1::2,1::2])) > .24
        groups, _ = label((hc>0)&~bank&~steep)
        build = groups == (1 + np.argmax(np.bincount(groups.ravel())[1:]))
        count = int(build.sum())
        if count >= TARGET and (best is None or count < best[0]):
            best = count, h, hc, build, steep
        if count == TARGET:
            break
        if count < TARGET:
            high = cutoff
        else:
            low = cutoff
    assert best is not None
    count, h, hc, build, steep = best
    assert count-TARGET <= 12, count
    # An integer coast contour can add two cells in one step. Trim only a
    # boundary tile so the main continuous building footprint stays exact.
    for _ in range(count-TARGET):
        from scipy.ndimage import minimum_filter
        edges = build & ~minimum_filter(build, size=3) & (hd[1::2,1::2]>32) & (rd[1::2,1::2]>11)
        row,col = np.unravel_index(np.argmin(np.where(edges, hc, np.inf)), hc.shape)
        build[row,col] = False
    assert build.sum() == TARGET and label(build)[1] == 1
    return h, hc, build, river, ford, bank, steep, hd, mouth, rd


def native_relief(old, x, z):
    def ridge(cx, cz, ax, az, width, depth, turn, gain):
        dx, dz = x-cx, z-cz
        xx = dx*math.cos(turn) - dz*math.sin(turn)
        zz = dx*math.sin(turn) + dz*math.cos(turn)
        direction = np.arctan2(zz/depth, xx/width)
        rim = 1 + .15*np.sin(direction*3+turn*3) + .11*np.cos(direction*5-turn) + .055*np.sin(direction*8)
        distance = np.hypot(xx/width, zz/depth)/rim
        donor = np.maximum(sample(old, ax+xx, az+zz)-4.5-4*smooth(distance), 0)
        return donor*smooth((1-distance)/.64)*gain
    north = ridge(173, 239, 77.8, 223.5, 60, 66, -.55, .97)
    coast = ridge(369, 421, 94.6, 279, 48, 61, .48, .81)
    headwater = ridge(195, 426, 94.6, 279, 44, 42, .1, .80)*smooth((x-171)/24)
    return np.maximum.reduce((north, coast, headwater))


def preview(terrain, hc, build, river, forest, channels=None, river_distance=None):
    # A shaded terrain preview uses this same export heightmap.
    hz, hx = np.gradient(terrain, .5)
    illumination = (.32 * hx + .37 * hz + .7) / np.sqrt(1 + hx * hx + hz * hz)
    light = illumination[1::2, 1::2]
    dry = hc > 0
    if channels is None:
        channels, _ = material_channels(terrain, np.full(terrain.shape, 40.0), np.full(terrain.shape, 40.0))
    rgb = np.broadcast_to(np.array([187, 166, 126]), (SIZE, SIZE, 3)).astype(float).copy()
    for alpha, color in zip(channels, ([129, 145, 75], [75, 102, 62], [168, 157, 102], [133, 110, 126], [159, 149, 134])):
        opacity = alpha[1::2, 1::2, None]
        rgb = rgb*(1-opacity) + np.array(color)*opacity
    rgb = np.where((~dry)[:, :, None], np.stack((31 + np.maximum(hc, -14), 82 + 2.25 * hc, 100 + 2.55 * hc), -1), rgb)
    rgb[forest > 0] *= [.65, .74, .60]
    if river_distance is not None:
        rz, rx = np.mgrid[:SIZE, :SIZE]+.5
        width = .85 + 1.65*smooth((rx-194)/59)
        river = river_distance <= width
    rgb[river & dry] = [70, 125, 124]
    rgb *= ((.94 + .55 * (light - .6)))[:, :, None]
    image = Image.fromarray(np.clip(rgb, 0, 255).astype('u1'))
    rows, cols = np.nonzero(dry)
    crop = (int(cols.min())-23, int(rows.min())-23, int(cols.max())+24, int(rows.max())+24)
    clipped = image.crop(crop)
    clipped.resize((clipped.width*2, clipped.height*2), Image.Resampling.LANCZOS).save(OUT / 'Inselvorschau.png')
    return image


def filter_native_objects(doc, terrain):
    required = RIVER_SLOTS | RIVER_DETAILS | {RIVER_ID, HARBOUR_ID}
    keep = required | set(RIVER_BANK_PROPS)
    found = set()
    for index, name, payload, stack in list(attributes(doc)):
        if (name, stack) != ('Data', ('GameSessionManager', 'AreaManagerData', '1')):
            continue
        child = db.parse(payload)
        values = list(attributes(child))
        ranges = []
        for i, (kind, tag, _) in enumerate(child.nodes):
            if kind != 'open' or child.tags.get(tag) != 'objects':
                continue
            final = end(child, i)
            j = i + 1
            while j < final:
                kind, tag, _ = child.nodes[j]
                if kind != 'open' or tag >= 32768:
                    j += 1
                    continue
                stop = end(child, j)
                ids = {int.from_bytes(b, 'little') for q, n, b, s in values if j < q < stop and n == 'ID'}
                if ids & keep:
                    found.update(ids & keep)
                    if RIVER_ID in ids:
                        endpoint, _, coords = max((q,n,b) for q,n,b,_ in values if j<q<stop and n=='p')
                        xx, _, zz = struct.unpack('<fff', coords)
                        replace(child, endpoint, struct.pack('<fff', xx, 0., zz))
                    elif HARBOUR_ID in ids:
                        for q,n,b,_ in values:
                            if j < q < stop and n in ('Position','p') and len(b)==12:
                                xx, _, zz = struct.unpack('<fff', b)
                                replace(child, q, struct.pack('<fff', xx, float(sample(terrain, xx, zz)), zz))
                else:
                    ranges.append((j, stop + 1))
                j = stop + 1
        for begin, finish in reversed(ranges):
            del child.nodes[begin:finish]
        binary = db.build(child)
        replace(doc, index, binary)
        replace(doc, index - 1, struct.pack('<I', len(binary)))
    assert required <= found, required-found


def vegetation(render, h, hc, build, harbour_distance, river_distance):
    rng = np.random.default_rng(25913)
    pos = np.mgrid[:SIZE, :SIZE] + .5
    z, x = pos
    field = gaussian_filter(rng.random((SIZE, SIZE)), 6.0)
    field = (field - np.mean(field)) / np.std(field)
    foothill = smooth((hc-4)/8)*(1-smooth((hc-18)/12))
    riparian = smooth((22-river_distance[1::2,1::2])/12)
    canopy = smooth((field+.15)/1.4)
    density = np.clip(.025 + .62*canopy + .22*foothill + .14*riparian, 0, .84)
    slopes = np.hypot(*np.gradient(h,.5))[1::2,1::2]
    allowed = (hc>1.45) & (hc<30) & (slopes<.37) & (harbour_distance[1::2,1::2]>25) & (river_distance[1::2,1::2]>5)
    forest = (allowed & (rng.random((SIZE, SIZE)) < density)).astype('u1')
    names = [b.decode('utf-16le') for _, n, b, s in attributes(render) if n == '32768' and s[-1:] == ('FileNames',)]
    species = [[i for i, name in enumerate(names) if term in name] for term in ('maritime_pine', 'laurus', 'cypress', 'stonepine')]
    assert all(species)
    records = []
    for row, col in zip(*np.nonzero(forest)):
        index = int(rng.choice(species[rng.choice(4, p=(.53, .25, .15, .07))]))
        tx = col + rng.uniform(.17, .83)
        tz = row + rng.uniform(.17, .83)
        records.append((tx, tz, index, rng.uniform(.83, 1.16), rng.uniform(-math.pi, math.pi)))
    ground = sample(h, np.array([p[0] for p in records]), np.array([p[1] for p in records]))
    node = lambda n, data: ('attr', render.attr_id(n), data)
    instances = []
    for (tx, tz, index, scale, yaw), ty in zip(records, ground):
        instances.extend([('open', 1, b''), node('Index', struct.pack('<I', index)),
                          node('Position', struct.pack('<fff', tx, ty, tz)),
                          node('Rotation', struct.pack('<ffff', 0, math.sin(yaw / 2), 0, math.cos(yaw / 2))),
                          node('Scale', struct.pack('<fff', scale, scale, scale)),
                          node('Color', struct.pack('<ffff', 1, 1, 1, 1)), ('close', 0, b'')])
    lo, hi = element(render, 'Instances')
    render.nodes[lo + 1:hi] = instances
    return forest


def export_game(game, h, build, river, ford, forest, hd, river_exclusion):
    native_area = sparse_decode(game, 'AreaIDs')
    hz = h[1::2, 1::2]
    harbour = hd[1::2, 1::2] < 16
    coast_water = harbour & (hz <= 0) & ((native_area == 8193) | (hd[1::2, 1::2] < 9))
    z,x = np.mgrid[:SIZE,:SIZE]+.5
    slot_distance = np.min([np.hypot(x-px,z-pz) for px,pz in RIVER_SLOT_POSITIONS],axis=0)
    special = (slot_distance<7) & river_exclusion & (native_area==8193)
    area = np.where(build | coast_water | river | special, 8193, 1).astype('<u2')
    corner_h = np.maximum.reduce((h[:-2:2, :-2:2], h[2::2, :-2:2], h[:-2:2, 2::2], h[2::2, 2::2], hz))
    from scipy.ndimage import maximum_filter
    water = maximum_filter(corner_h > -.2, size=3)
    shore = harbour & (hz <= 0)
    water[shore] = bit_grid(game, 'Water')[shore]
    assert np.all(water[hz > 0])
    grids = {'Water': water, 'RiverGrid': river, 'FordGrid': ford,
             'TreeMap': forest > 0, 'HerdGrid': np.zeros_like(river)}
    for i, n, b, s in list(attributes(game)):
        if n == 'HeightMap' and s[-1:] == ('HeightMap',):
            replace(game, i, np.rint(h * 128).astype('<i2').tobytes())
        elif n == 'HeightMap' and s[-1:] == ('DisplacementHeightMap',):
            replace(game, i, bytes(len(b)))
        elif n == 'bits' and s[-1] in grids:
            replace(game, i, bit_bytes(grids[s[-1]]))
    filter_native_objects(game, h)
    sparse_encode(game, 'AreaIDs', area)
    sparse_encode(game, 'ForestChunkMap', forest)
    try:
        lo, hi = element(game, 'HerdAreas')
        del game.nodes[lo + 1:hi]
    except StopIteration:
        pass
    assert np.array_equal(sparse_decode(game, 'AreaIDs'), area)
    assert np.count_nonzero((area == 8193) & (hz > 0) & ~river_exclusion) == TARGET
    return area


def export_meshes(h, reference):
    hz, hx = np.gradient(h, .5)
    cells = np.arange(81, dtype='<u2').reshape(9, 9)[:-1, :-1].ravel()
    indices = np.column_stack((cells, cells + 9, cells + 1, cells + 1, cells + 9, cells + 10)).astype('<u2').tobytes()
    count = 0
    for lvl in range(10):
        template = db.parse(next((reference / 'meshes' / str(lvl)).glob('*.tmc')).read_bytes())
        span = 2 ** lvl
        chunks = max(1, SIZE // (32 * span))
        tag, attr = template.tag_id, template.attr_id
        op = lambda n: ('open', tag(n), b'')
        at = lambda n, b: ('attr', attr(n), b)
        close = ('close', 0, b'')
        local = np.linspace(0, span, 9)
        zz, xx = (v.ravel() for v in np.meshgrid(local, local, indexing='ij'))
        uv_x, uv_z = [np.rint(v * 65535 / span).astype('<u2') for v in (xx, zz)]
        for cz in range(chunks):
            for cx in range(chunks):
                nodes = [op('Meshes'), at('width', struct.pack('<I', 32)), at('height', struct.pack('<I', 32)), op('map')]
                for j in range(1024):
                    row, col = divmod(j, 32)
                    x0, z0 = (cx * 32 + col) * span, (cz * 32 + row) * span
                    nodes.append(('open', 1, b''))
                    inside = x0 < SIZE and z0 < SIZE
                    if inside and lvl >= 2:
                        vx, vz = x0 + xx, z0 + zz
                        height = sample(h, vx, vz)
                        dx, dz = sample(hx, vx, vz), sample(hz, vx, vz)
                        normal = np.column_stack((-dz, np.ones(81), -dx))
                        tangent = np.column_stack((np.zeros(81), -dx, -np.ones(81)))
                        vertices = np.zeros((81, 8), '<u2')
                        vertices[:, 0] = np.rint(vx * 32)
                        vertices[:, 1] = np.rint(height * 256 + 32768)
                        vertices[:, 2] = np.rint(vz * 32)
                        vertices[:, 3] = uv_x
                        raw = vertices.view('u1').reshape(81, 16)
                        raw[:, 8:11] = np.rint(127.5 * (1 + normal / np.linalg.norm(normal, axis=1)[:, None])).astype('u1')
                        raw[:, 12:15] = np.rint(127.5 * (1 + tangent / np.linalg.norm(tangent, axis=1)[:, None])).astype('u1')
                        raw[:, 11], raw[:, 15] = uv_z & 255, uv_z >> 8
                        nodes.extend((at('Indices', indices), at('Vertices', vertices.tobytes())))
                    else:
                        nodes.extend((('open', attr('Indices'), b''), ('open', attr('Vertices'), b'')))
                    nodes.extend((at('UsedMaterialBits', struct.pack('<I', MATERIAL_BITS if inside else 0)), op('GroundObjects'), close, close))
                nodes.extend((close, close, close))
                binary = db.build(db.FileDB(nodes, template.tags, template.attrs, template.version))
                write(GD / 'meshes' / str(lvl) / f'{cx}x{cz}.tmc', binary)
                count += 1
    return count


def export_pages(h, reference):
    count = 0
    for lvl in range(6):
        span = 16 * 2 ** lvl
        sample_grid = (np.arange(66) - .5) * span / 64
        source = next((reference / 'normalmaps' / str(lvl)).glob('*.ctt'))
        raw = zlib.decompress(source.read_bytes()[8:])
        doc = db.parse(raw)
        height_index = next(i for i, n, _, s in attributes(doc) if n == 'map' and s[-1:] == ('Downsampled',))
        attrs = list(attributes(doc))
        for i, n, b, s in attrs:
            if n == 'map' and 'Deltas' in s:
                bits = next((int.from_bytes(bb, 'little') for j, nn, bb, _ in attrs if i < j < i + 6 and nn == 'QuantBits'), 8)
                replace(doc, i, bytes([1 << (bits - 1)]) * len(b))
        for row in range(SIZE // span):
            for col in range(SIZE // span):
                values = sample(h, col * span + sample_grid[None, :], row * span + sample_grid[:, None])
                replace(doc, height_index, np.rint(values * 256 + 32768).astype('<u2').tobytes())
                blob = db.build(doc)
                write(GD / 'normalmaps' / str(lvl) / f'{col}x{row}.ctt', b'_CTT' + struct.pack('<I', len(blob)) + zlib.compress(blob, 3))
                count += 1
    return count


def material_channels(h, hd, rd, original_render=None):
    z, x = np.mgrid[:1025, :1025] * .5
    rng = np.random.default_rng(31013)
    field = gaussian_filter(rng.standard_normal(h.shape), 10)
    field /= field.std()
    speckle = gaussian_filter(rng.standard_normal(h.shape), 2.4)
    speckle /= speckle.std()
    lz, lx = np.gradient(h, .5)
    grade = np.hypot(lx, lz)
    shore_sand_line = .28 + .48*smooth((24-hd)/24) + .19*field + .13*speckle
    grass = smooth((h - shore_sand_line)/1.45)
    dark_grass = grass*np.clip(.16 + .22*field + .22*smooth((19-rd)/14),0,.73)
    dry = smooth((-.48*field+.16*speckle+.4*np.sin(x*.03-z*.053)-.12)/.8)
    purple = smooth((.61*field+.22*speckle+.36*np.sin(x*.048+z*.033)-.84)/.68)
    if original_render is not None:
        colours = np.frombuffer(read_field(original_render,'MaterialIDs2'),'<u4').reshape(256,256)
        colours = np.repeat(np.repeat(colours,2,axis=0),2,axis=1)
        opacities = np.frombuffer(read_field(original_render,'MaterialAlphas2'),'<u4').reshape(512,512)
        for code, signal in ((23,dry),(5,purple)):
            pattern = np.zeros((512,512),float)
            for layer in range(6):
                pattern = np.maximum(pattern, ((colours>>(layer*5))&31==code)*((opacities>>(layer*5))&31)/31)
            signal *= .75
            signal += .25*sample(pattern,x-25,z-36,step=1.)
    earth = grass*dry*.77
    lavender = grass*purple*.81*smooth((h-1.6)/2)
    # Rock follows a steep physical face. Beaches can mix sand with grass
    # and dry soil above the tide line, but do not get isolated rock decals.
    rocky_face = gaussian_filter(grade,2.1)
    stone = smooth((rocky_face-.22)/.40)*smooth((h-1.8)/4.1)*(1-smooth((7-rd)/4))
    return (grass, dark_grass, earth, lavender, stone), field


def export_materials(render, reference, channels):
    ids = sum(mat << (5*k) for k, mat in enumerate(MATERIAL_IDS))

    def pixels(width, height):
        scale = np.arange(width)[None, :] * SIZE/width + SIZE/(2*width)
        packed = np.empty((height, width), dtype='<u4')
        for start in range(0, height, 96):
            stop = min(height, start + 96)
            zv = (np.arange(start, stop)[:, None]+.5) * SIZE/height
            band = np.full((stop-start, width), 31 << 25, dtype='<u4')
            for k, channel in enumerate(channels):
                band |= np.rint(np.clip(sample(channel, scale, zv), 0, 1)*31).astype('<u4') << (5*k)
            packed[start:stop] = band
        return packed

    for source in (reference / 'materialmaps').glob('*/*.dds'):
        raw = source.read_bytes()
        height, width = struct.unpack_from('<II', raw, 12)
        assert raw[84:88] == b'DX10' and len(raw) == 148 + height * width * 4
        grid = pixels(width, height) if source.stem == 'matalpha' else np.full((height, width), ids, '<u4')
        write(GD / source.relative_to(reference), raw[:148] + grid.tobytes())
    encoded = {}
    for name in ('MaterialIDs2', 'MaterialAlphas2'):
        side = math.isqrt(len(read_field(render, name))//4)
        grid = pixels(side, side) if name == 'MaterialAlphas2' else np.full((side, side), ids, '<u4')
        encoded[name] = grid.tobytes()
    return encoded


def dds(im):
    buffer = io.BytesIO()
    im.save(buffer, format='DDS', pixel_format='DXT1')
    return buffer.getvalue()


def export_tints(h, field):
    z, x = np.mgrid[:1025, :1025] * .5
    greenness = np.clip(124 + 3.6*field + 2*np.sin(x*.21 + z*.09), 113, 135)
    red = np.clip(126 + field*3, 115, 137)
    blue = np.clip(125 + field*2, 117, 134)
    tint = Image.fromarray(np.stack((red, greenness, blue), axis=-1).astype('u1'))
    for lvl in range(6):
        span = 16 * 2 ** lvl
        for row in range(SIZE // span):
            for col in range(SIZE // span):
                bounds = (col*span*2, row*span*2, (col+1)*span*2, (row+1)*span*2)
                img = tint.crop(bounds).resize((512, 512), Image.Resampling.BILINEAR)
                write(GD / 'tintmaps' / str(lvl) / f'{col}x{row}.dds', dds(img))
    return dds(tint.resize((512, 512), Image.Resampling.BILINEAR))[128:]


def export_render(render, h, embedded_materials, base_tint, hd, rd, mouth):
    for i, n, b, s in list(attributes(render)):
        scope = s[-1] if s else ''
        if scope == 'CoarseHeightMap' and n == 'map':
            replace(render, i, np.rint(h*256).astype('<i2').tobytes())
        elif scope == 'CoarseDisplacementMap' and n == 'map':
            replace(render, i, bytes([128])*len(b))
        elif n == 'bits' and scope in ('ActiveMap', 'HasMeshArray'):
            width, height = (int.from_bytes(render.nodes[k][2], 'little') for k in (i-2, i-1))
            padded = np.zeros((height, ((width+31)//32)*32), dtype=bool)
            padded[:, :width] = True
            data = bit_bytes(padded)
            assert len(data) == len(b)
            replace(render, i, data)
        elif n == 'map' and scope == 'Flags':
            replace(render, i, bytes([1])*len(b))
        elif n == 'map' and scope in ('MinYArray', 'MaxYArray'):
            extreme = math.floor(h.min())-1 if scope == 'MinYArray' else math.ceil(h.max())+1
            replace(render, i, np.full(len(b)//2, extreme, '<i2').tobytes())
        elif n in embedded_materials:
            replace(render, i, embedded_materials[n])
        elif n == 'UsedMaterialBits':
            replace(render, i, np.full(len(b)//4, MATERIAL_BITS, '<u4').tobytes())
        elif n == 'map' and scope in ('WaterInfos', 'WaterFlow'):
            width, height = (int.from_bytes(render.nodes[k][2], 'little') for k in (i-2, i-1))
            z, x = np.mgrid[:height, :width]
            x, z = (x+.5)*SIZE/width, (z+.5)*SIZE/height
            dry = sample(h, x, z) > 0
            keep = (sample(rd, x, z) < 5) | (sample(mouth, x, z) < 11) | (sample(hd, x, z) < 7)
            values = np.where(dry, 65280, 65535).astype('<u4') if scope == 'WaterInfos' else np.full(dry.shape, 0x00ff8080, '<u4')
            values[keep] = np.frombuffer(b, '<u4').reshape(values.shape)[keep]
            replace(render, i, values.tobytes())
        elif n == 'map' and scope == 'GritMap2':
            replace(render, i, bytes(len(b)))
        elif n == 'map' and scope == 'BaseTextureData':
            assert len(b) == len(base_tint)
            replace(render, i, base_tint)


def export_metadata(reference, art, hc):
    info_file = next((WORK / 'xl04-zz_patchfiles_300.rda').rglob(STEM + '.a7minfo'))
    info = db.parse(info_file.read_bytes())
    for i, n, b, s in list(attributes(info)):
        if n == 'SourceMap':
            replace(info, i, (PATH+'e').replace('/', '\\').encode('utf-16-le'))
        elif n == 'bits':
            replace(info, i, bytes([255])*len(b))
        elif n == 'ActiveMapRect':
            replace(info, i, struct.pack('<iiii', 0, 0, SIZE, SIZE))
    lo, hi = element(info, 'RandomSlotObjects')
    ranges = []
    for i, n, b, s in attributes(info):
        if lo < i < hi and n == 'ObjectId' and int.from_bytes(b, 'little') not in RIVER_SLOTS:
            begin = i-1
            assert info.nodes[begin][0] == 'open'
            ranges.append((begin, end(info, begin)+1))
    for begin, finish in reversed(ranges):
        del info.nodes[begin:finish]
    groups_end = end(info,lo)
    for i in reversed(range(lo+1,groups_end)):
        kind, tag, _ = info.nodes[i]
        if kind=='attr' and tag==32768 and end(info,i+1)==i+2:
            del info.nodes[i:i+3]
    actual = {int.from_bytes(b,'little') for _,n,b,s in attributes(info) if n=='ObjectId' and 'RandomSlotObjects' in s}
    assert actual == RIVER_SLOTS
    write(DEST / info_file.name, db.build(info))
    editor = reference / (STEM + '.a7me')
    write(DEST / editor.name, editor.read_bytes())
    shown = Image.new('RGB', (SIZE, SIZE))
    shown.paste(art, (0, 0), Image.fromarray(((hc > 0)*255).astype('u1')))
    shown = shown.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    asset_root = reference / '_gamedata' / STEM
    for stem in ('mapimage', 'gamemapimage', 'provincemapimage', 'activemapimage'):
        source_png, source_dds = asset_root / (stem+'.png'), asset_root / (stem+'_0.dds')
        shown.resize(Image.open(source_png).size, Image.Resampling.LANCZOS).save(GD / source_png.name)
        write(GD / source_dds.name, dds(shown.resize(Image.open(source_dds).size, Image.Resampling.LANCZOS)))


def main():
    reference = next((WORK / 'xl04-reference').rglob('*.a7m')).parent
    assets = reference / '_gamedata' / STEM
    OUT.mkdir(exist_ok=True)
    game, render = parse_payloads()
    h, hc, build, river, ford, bank, steep, hd, mouth, rd = geometry(game)
    assert label(build)[1] == 1
    path = native_path(game, RIVER_ID)
    px, py, pz = path.T
    water_heights = py.copy()
    water_heights[-1] = 0
    assert np.all(np.diff(water_heights)<0) and sample(h, px[-1], pz[-1]) < 0
    assert abs(sample(h, px[0],pz[0])-water_heights[0]) < .5
    forest = vegetation(render, h, hc, build, hd, rd)
    channels, field = material_channels(h, hd, rd, render)
    zz, xx = np.mgrid[:SIZE, :SIZE] + .5
    art = preview(h, hc, build, river, forest, channels, river_channel_distance(game, xx, zz))
    area = export_game(game, h, build, river, ford, forest, hd, bank)
    print('Terrain and gameplay grids', int(build.sum()), 'buildable tiles', int(forest.sum()), 'trees', flush=True)
    mesh_count = export_meshes(h, assets)
    page_count = export_pages(h, assets)
    print('Meshes and height pages', mesh_count, page_count, flush=True)
    materials = export_materials(render, assets, channels)
    base = export_tints(h, field)
    export_render(render, h, materials, base, hd, rd, mouth)
    print('Materials, tint and water', flush=True)
    payloads = {'gamedata.data': db.build(game), 'rd3d.data': db.build(render)}
    binary = rda_writer.write_rda(payloads)
    assert rda_writer.read_rda(binary) == payloads
    write(DEST / (STEM + '.a7m'), binary)
    export_metadata(reference, art, hc)
    stats = {'reference': 'Latium extralarge_04', 'reference_buildable_tiles': TARGET,
             'custom_buildable_tiles': int(build.sum()), 'connected_buildable_components': int(label(build)[1]),
             'dry_non_river_tiles': int(np.count_nonzero((hc>0)&~bank)), 'build_tiles_over_slope_limit': int(np.count_nonzero(build & steep)),
             'native_river_tiles': int(river.sum()), 'river_bank_exclusion_tiles': int(bank.sum()), 'ford_tiles': int(ford.sum()),
             'river_source_elevation_m': float(water_heights[0]), 'river_mouth_elevation_m': 0,
             'river_slots': sorted(RIVER_SLOTS), 'mountain_tiles_above_15m': int(np.count_nonzero(hc>15)),
             'river_mouth_terrain_m': float(sample(h, px[-1], pz[-1])),
             'forest_trees': int(forest.sum()), 'terrain_max_m': float(h.max()), 'meshes': mesh_count,
             'height_pages': page_count, 'runtime_verified': False}
    (OUT / 'Pruefbericht.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    np.savez_compressed(WORK / 'sinus-verified-geometry.npz', height=np.rint(h*128).astype('<i2'), area=area, build=build, river=river)
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
