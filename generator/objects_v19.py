"""v1.9 gameplay slots placed like on the OG islands (measured with slotcheck.py).

In-game 1.8: no river slots at all, only 3 mine slots.  Findings (OG XL01/XL02/XL04/L01 vs 1.6/1.8):
  * The game does not show every RandomSlotObjects entry: per island size it activates a random count
    (assets.xml MapGeneratorSlotCount, XL: river 7-11, 'Slot Roman Mountain' 2882 5-9, plus all
    'Fixed Slot Roman Mountain' 37926).  More entries than that do not add visible slots, so 1.9 does
    not clone slot objects any more (1.7/1.8 cloning was never confirmed to work in game) and keeps the
    template's 13 river + 5 + 5 mine entries (= OG XL04).
  * River slots: OG slots sit IN the river band (1.7-3.7 tiles from the centre line, tile on the river
    grid, y ~ ground) and are turned ~90 deg against the direction to the water (yaw = to_river + 90,
    multiple of 45).  1.8 put them 1-2.8 tiles outside the river grid, turned towards the water (0 deg).
  * Mine slots: OG mines stand on flat pads at the massif foot (slope 0.0-0.25, height spread 0.3-1.3 m
    within 2 tiles, |zone distance| <= 3), positions snapped to the build grid: tile centres (.5) for
    axis-aligned yaws, tile corners +-0.03 for diagonal yaws.  1.6/1.8 mines stood on 0.55 slopes and
    diagonal mines on tile centres.
"""
import math
import struct

import numpy as np
import ogdata  # noqa: F401
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, maximum_filter, minimum_filter

import build_sinus_viridis as bsv
import generate_sinus_viridis as native
from native_io import db, attributes, replace, end

RIVER_ASSET, MINE_ASSETS = 2969, (2882, 37926)
SIZE = 512


def yaw45(v):
    return round(math.degrees(math.atan2(v[1], v[0]))/45) % 8*45


def snap(x, z, yaw):
    """OG build-grid snapping of mine slots."""
    if yaw % 90 == 0:
        return math.floor(x)+.5, math.floor(z)+.5
    dx = .03 if yaw in (45, 315) else -.03
    dz = .03 if yaw in (45, 135) else -.03
    return round(x)+dx, round(z)+dz


def river_sites(path, stations, h, build, river_dist, channel, taken):
    """Slots in the river band like OG: 1.8-3.0 tiles from the centre, on the river grid, dry-ish bank."""
    result = []
    for fraction, bank in stations:
        best = None
        for minor in np.linspace(-.03, .03, 9):
            i = int(np.clip(fraction+minor, .02, .97)*(len(path)-1))
            cx, cz, wl = path[i][:3]
            dx, dz = path[i+1, :2]-path[i-1, :2]
            ln = math.hypot(dx, dz)
            for side in (bank, -bank):
                nx, nz = -dz/ln*side, dx/ln*side
                for s in np.arange(1.8, 3.05, .1):
                    x, z = cx+nx*s, cz+nz*s
                    if not (8 < x < SIZE-8 and 8 < z < SIZE-8):
                        continue
                    y = float(native.sample(h, x, z))
                    rd = float(native.sample(river_dist, x, z))
                    rt = float(river_dist[2*int(z)+1, 2*int(x)+1])
                    if rd >= channel or rt >= channel or y <= 0:
                        continue                                   # tile must be on the river grid
                    if any(math.hypot(x-p[0], z-p[2]) < 8 for p in taken+[r[0] for r in result]):
                        continue
                    hood = build[int(z)-9:int(z)+10, int(x)-9:int(x)+10].sum()
                    score = hood/40-abs(s-2.4)*6-abs(minor)*80+3*(side == bank)-abs(y-(wl+.35))*4
                    if best is None or score > best[0]:
                        best = (score, x, y, z, -nx, -nz)
        assert best is not None, (fraction, bank)
        _, x, y, z, vx, vz = best
        result.append((np.array([x, y+.1, z]), np.array([-vz, vx])))      # yaw = direction to river + 90
    return result


def mining_sites(h, build, zone, dj, count, rng):
    """Mine slots on flat pads at the massif foot, spread over the massifs.  Where the foot band has
    no OG-flat spot left, a pad of r~3 tiles is levelled (OG pads: height spread <= ~1.3 m in r=2)."""
    th = h[1::2, 1::2]
    zsd = ogdata.sd(zone)
    gz, gx = np.gradient(h, .5)
    slope = np.hypot(gz, gx)[1::2, 1::2]
    hmax = maximum_filter(th, size=5)
    hmin = minimum_filter(th, size=5)
    ptp2 = hmax-hmin
    walk = edt(~build)
    foot = (np.abs(zsd) <= 3) & (th > 4) & (dj[1::2, 1::2] > 11) & (walk < 12) & (walk > 1)
    good = foot & (ptp2 < 1.3) & (slope < .3)
    fixable = foot & (ptp2 < 2.6) & (slope < .7)
    cz, cx = np.mgrid[:SIZE, :SIZE]+.5
    coarse = gf(th, 6)
    ugz, ugx = np.gradient(coarse)
    picked, levelled = [], 0
    for k in range(count):
        cand = good if good.any() else fixable
        q = np.where(cand, 1., 0.)
        score = np.full((SIZE, SIZE), -np.inf)
        dmin = np.full((SIZE, SIZE), 90.)
        for (px, pz) in picked:
            dmin = np.minimum(dmin, np.hypot(cx-px, cz-pz))
        quality = -ptp2*2-slope*6-np.abs(walk-5)*.3+(good*3.)
        score = np.where((cand) & (dmin > 14), np.minimum(dmin, 90)+quality*2+rng.uniform(0, .5, dmin.shape), -np.inf)
        r, c = np.unravel_index(np.argmax(score), score.shape)
        assert np.isfinite(score[r, c]), ('no mine site', k)
        if True:                       # OG pads are levelled (XL04 slopes 0.0-0.17)
            # level a pad: blend towards the pad mean within 3 tiles, fade out by 5.5 tiles
            zz, xx = np.mgrid[:2*SIZE+1, :2*SIZE+1]*.5
            rr = np.hypot(xx-cx[r, c], zz-cz[r, c])
            w = 1-np.clip((rr-3.2)/2.3, 0, 1)
            w = w*w*(3-2*w)
            lvl = float(np.median(th[r-2:r+3, c-2:c+3]))
            h[:] = h*(1-w)+lvl*w
            levelled += int(not good[r, c])
        picked.append((cx[r, c], cz[r, c]))
        good[max(0, r-14):r+15, max(0, c-14):c+15] = False
        fixable[max(0, r-14):r+15, max(0, c-14):c+15] = False
    result = []
    for (x, z) in picked:
        r, c = int(z), int(x)
        up = np.array([ugx[r, c], ugz[r, c]])
        up = up/(np.linalg.norm(up)+1e-9)
        yaw = yaw45(up)
        sx, sz = snap(x, z, yaw)
        y = float(native.sample(h, sx, sz))
        ang = math.radians(yaw)
        result.append((np.array([sx, y, sz]), np.array([math.cos(ang), math.sin(ang)])))
    return result, levelled


def stations(count, lo=.07, hi=.9, rng=None):
    f = np.linspace(lo, hi, count)
    if rng is not None:
        f = np.clip(f+rng.uniform(-.012, .012, count), lo, hi)
    return [(float(x), 1 if i % 2 == 0 else -1) for i, x in enumerate(f)]


def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
    """Place the template's slot objects (no cloning) and write rivers / harbours like bsv."""
    slot_defs = bsv.entries(meta)
    river_ids = [obj for obj, (asset, _) in slot_defs.items() if asset == RIVER_ASSET]
    mine_ids = [obj for obj, (asset, _) in slot_defs.items() if asset in MINE_ASSETS]
    h, build, _, _, _, _, _, _, _, dj, _, main, branch = terrain
    n_trib = max(3, round(len(river_ids)*len(branch)/(len(main)+len(branch))))
    n_main = len(river_ids)-n_trib
    mines, levelled = mining_sites(h, build, zone, dj, len(mine_ids), rng)
    taken = []
    river_positions = river_sites(main, stations(n_main, rng=rng), h, build, river_dist, channel, taken)
    river_positions += river_sites(branch, stations(n_trib, .1, .82, rng), h, build, river_dist, channel,
                                   [p for p, _ in river_positions])
    locations = dict(zip(river_ids+mine_ids, river_positions+mines))
    for obj, (point, _) in locations.items():
        replace(meta, slot_defs[obj][1], struct.pack('<fff', *point))
    curves = [main[:, [0, 2, 1]], branch[:, [0, 2, 1]]]
    placed, shape_count, port_count = set(), 0, 0
    for index, n, b, s in list(attributes(game)):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        remove = []
        for i, (kind, tag, _) in enumerate(doc.nodes):
            if kind != 'open' or doc.tags.get(tag) != 'objects':
                continue
            stop = end(doc, i)
            j = i+1
            while j < stop:
                kind, tag, _ = doc.nodes[j]
                if kind != 'open' or tag >= 32768:
                    j += 1
                    continue
                finish = end(doc, j)
                data = [item for item in rows if j < item[0] < finish]
                obj = next((int.from_bytes(v, 'little') for _, name, v, _ in data if name == 'ID'), None)
                names = {doc.tags.get(t) for k, t, _ in doc.nodes[j:finish] if k == 'open'}
                if obj in locations:
                    point, direction = locations[obj]
                    yaw, orientation = bsv.render_pose(direction, data)
                    for k, name, v, scope in data:
                        if name == 'Position':
                            replace(doc, k, struct.pack('<fff', *point))
                        elif name == 'Direction':
                            replace(doc, k, yaw)
                        elif name == 'Orientation':
                            replace(doc, k, orientation)
                    placed.add(obj)
                elif 'River' in names and shape_count < len(curves):
                    bsv.write_shape(doc, data, finish, curves[shape_count], None, True)
                    shape_count += 1
                elif 'CoastLine' in names and port_count < len(ports):
                    points, direction = ports[port_count]
                    bsv.write_shape(doc, data, finish, points, direction, False)
                    port_count += 1
                else:
                    remove.append((j, finish+1))
                j = finish+1
        for start, finish in reversed(remove):
            del doc.nodes[start:finish]
        payload = db.build(doc)
        replace(game, index, payload)
        replace(game, index-1, struct.pack('<I', len(payload)))
    assert placed == set(locations) and port_count == len(ports) and shape_count == 2, (len(placed), len(locations))
    return locations, dict(river=len(river_ids), river_main=n_main, river_trib=n_trib, mines=len(mine_ids),
                           mine_pads_levelled=levelled)
