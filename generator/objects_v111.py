"""v1.11 slot placement after the 1.10 savegame diagnosis (reports/sv-1.10/Slot-Diagnose.md).

Diagnosis (proven): all 23 slots of our island are ACTIVATED, but 18 fail when the game places them at
map creation (mines -> 'Slot Blocker Roman Mountain' in island area 65, river slots deleted).  The
criterion of that placement check is NOT proven.  What is proven is where our slots deviate from the OG
pattern (13/13 + 5/5 survive on the original XL04 in 8 instances):
  mines   OG: at the edge of the building area, island area 1 (mountain) 0.75-2.75 tiles AHEAD of the
          slot, none behind it within 12 tiles (49 of 51), the WorkArea on area 1.
          1.10: in an 8193 pocket inside the mountain - build_sinus_viridis_15.encode_game made a
          4-tile disc around EVERY slot buildable, so area 1 started only 3.75-4.25 tiles ahead and
          4 of 10 mines had area 1 behind them as well.
  rivers  OG: 1.7-3.7 tiles from the river centre, about half of them beside the RiverGrid, positions
          on the OG raster (sixths, x-z or x+z integer).  1.10: all on the grid, arbitrary floats.
v1.11 removes exactly these deviations (no guessed extra rule):
  mining_sites  slot on a building tile at the building-area edge; the first area-1 tile ahead lies
                0.75-2.75 tiles out (a wedge of the foot is turned into area 1 if the natural edge is
                farther), no area 1 behind within 12 tiles; the pad is smaller (flat 1.6, fade 1.6) so
                the flank ahead keeps its shape.  The 1.10 profile/monotony rules for aqueducts stay.
  river_sites   1.7-3.7 tiles from the centre, alternating on / beside the RiverGrid, OG raster snap.
  MINE_OBJS     ids of the mine slots - the build passes only river sites to encode_game's
                'make buildable' disc.
"""
import math

import numpy as np
import ogdata
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, map_coordinates, \
    maximum_filter, minimum_filter

import build_sinus_viridis as bsv
import generate_sinus_viridis as native
import objects_v110 as O110
from objects_v19 import snap, yaw45

SIZE = 512
MINE_OBJS = set()
STATS = {}


# ------------------------------------------------------------------ rivers
def og_raster(x, z):
    """OG river-slot raster: sixths, with x-z or x+z integer (e.g. 282.667 / 183.667)."""
    x6 = round(x*6)/6
    z1 = x6-round(x6-z)
    z2 = round(x6+z)-x6
    return x6, (z1 if abs(z1-z) <= abs(z2-z) else z2)


def river_sites(path, stations_, h, build, river_dist, channel, taken):
    result = []
    for n_st, (fraction, bank) in enumerate(stations_):
        beside = n_st % 2 == 1                    # about half of the OG slots lie next to the RiverGrid
        best = None
        for shift in (0, .015, -.015, .03, -.03, .045, -.045, .06, -.06):
            for minor in np.linspace(-.03, .03, 9):
                i = int(np.clip(fraction+shift+minor, .02, .97)*(len(path)-1))
                cx, cz, wl = path[i][:3]
                dx, dz = path[i+1, :2]-path[i-1, :2]
                ln = math.hypot(dx, dz)
                for side in (bank, -bank):
                    nx, nz = -dz/ln*side, dx/ln*side
                    for s in np.arange(1.7, 3.71, .1):
                        x, z = og_raster(cx+nx*s, cz+nz*s)
                        if not (8 < x < SIZE-8 and 8 < z < SIZE-8):
                            continue
                        s_true = (x-cx)*nx+(z-cz)*nz
                        if not 1.7 <= s_true <= 3.7:
                            continue
                        y = float(native.sample(h, x, z))
                        rt = float(river_dist[2*int(z)+1, 2*int(x)+1])
                        on = rt < channel
                        if y <= 0 or rt > channel+1.5:
                            continue
                        if any(math.hypot(x-p[0], z-p[2]) < 8 for p in taken+[r[0] for r in result]):
                            continue
                        hood = build[int(z)-9:int(z)+10, int(x)-9:int(x)+10].sum()
                        score = hood/40-abs(s_true-(3.1 if beside else 2.3))*4-abs(minor)*80-abs(shift)*60 + \
                            3*(side == bank)-abs(y-(wl+.35))*4+3*(on != beside)
                        if best is None or score > best[0]:
                            best = (score, x, y, z, -nx, -nz, on)
            if best is not None:
                break
        assert best is not None, ('no river slot site', fraction, bank)
        _, x, y, z, vx, vz, on = best
        result.append((np.array([x, y+.1, z]), np.array([-vz, vx])))      # yaw = direction to river + 90
        STATS.setdefault('river_on_grid', 0)
        STATS['river_on_grid'] += int(on)
    return result


# ------------------------------------------------------------------ mines
def mining_sites(h, build, zone, dj, count, rng):
    """Mines like OG: building-area edge, mountain (area 1) 0.75-2.75 tiles ahead, nothing behind."""
    th = h[1::2, 1::2]
    land = th > 0
    zsd = ogdata.sd(zone)
    slope_h = np.hypot(*np.gradient(h, .5))
    ptp2 = maximum_filter(th, size=5)-minimum_filter(th, size=5)
    sea = edt(land)
    coarse = gf(h, 8)
    gz, gx = np.gradient(coarse, .5)
    gz, gx = gz[1::2, 1::2], gx[1::2, 1::2]
    gl = np.hypot(gx, gz)+1e-9
    cz, cx = np.mgrid[:SIZE, :SIZE]+.5
    mount = land & ~build                        # what encode_game writes as area 1 (rivers / water aside)
    inner = minimum_filter(build.astype(np.uint8), size=3).astype(bool)        # 3x3 footprint on building tiles
    near = edt(~mount) <= 6
    cand = inner & near & (np.abs(zsd) <= 10) & (th > 2.5) & (sea > 12) & (dj[1::2, 1::2] > 11) & (ptp2 < 3) & (gl > .06)
    r, c = np.nonzero(cand)
    x, z = cx[r, c], cz[r, c]
    ux, uz = gx[r, c]/gl[r, c], gz[r, c]/gl[r, c]
    h0 = th[r, c]

    def first_mount(px, pz, fx, fz, dmax):
        for d in np.arange(.25, dmax+.01, .25):
            qx, qz = int(px+fx*d), int(pz+fz*d)
            if 0 <= qx < SIZE and 0 <= qz < SIZE and mount[qz, qx]:
                return d
        return None

    g4 = O110.profile(h, x, z, ux, uz, 4)-h0
    g8 = O110.profile(h, x, z, ux, uz, 8)-h0
    back = np.max([O110.profile(h, x, z, ux, uz, -d) for d in np.arange(1, 12.1, 1)], 0)-h0
    quality = -np.abs(g8-3.8)-1.5*np.abs(g4-.9)-.5*ptp2[r, c]
    ok = (g8 > 2.0) & (g8 < 8) & (g4 > .2) & (g4 < 2.2) & (back < .05)
    picked, rejected, carved = [], 0, 0
    for k in range(count):
        dmin = np.full(len(x), 80.)
        for (px, pz, _, _) in picked:
            dmin = np.minimum(dmin, np.hypot(x-px, z-pz))
        score = np.where(ok & (dmin > 16), quality+.06*np.minimum(dmin, 80)+rng.uniform(0, .3, len(x)), -np.inf)
        while True:
            j = int(np.argmax(score))
            assert np.isfinite(score[j]), ('no mine site', k, int(ok.sum()))
            score[j] = -np.inf
            yaw = yaw45((ux[j], uz[j]))
            sx, sz = snap(x[j], z[j], yaw)
            a = math.radians(yaw)
            fx, fz = math.cos(a), math.sin(a)
            ahead = first_mount(sx, sz, fx, fz, 6.)
            behind = [first_mount(sx, sz, math.cos(a+math.pi+t), math.sin(a+math.pi+t), 12.)
                      for t in (-.5, 0, .5)]
            if ahead is None or any(b is not None for b in behind):
                rejected += 1
                continue
            new = O110.level_pad(h, sx, sz, 1.6, 1.6)
            ray = O110.profile(new, sx, sz, fx, fz, np.arange(10, -15.01, -.25))       # walking downhill
            rise = float(np.max(np.maximum(np.diff(ray), 0)))
            low = float(O110.profile(new, sx, sz, fx, fz, -np.arange(6, 8.1, .5)).min())
            if rise <= .1 and O110.profile(new, sx, sz, 0, 0, 0)[0] >= low-.05:
                h[:] = new
                picked.append((sx, sz, yaw, ahead))
                break
            rejected += 1
    # the mountain begins 0.75-2.75 tiles ahead like OG: turn the foot wedge in front of each mine into area 1
    for sx, sz, yaw, ahead in picked:
        if ahead <= 2.75:
            continue
        a = math.radians(yaw)
        fx, fz = math.cos(a), math.sin(a)
        rel_x, rel_z = cx-sx, cz-sz
        along = rel_x*fx+rel_z*fz
        lat = np.abs(-rel_x*fz+rel_z*fx)
        wedge = (along >= 1.6) & (along <= ahead+.5) & (lat <= 1.5+.6*(along-1.6)) & land & build
        build[wedge] = False
        mount[wedge] = True
        carved += int(wedge.sum())
    result, edge = [], []
    for sx, sz, yaw, _ in picked:
        y = float(native.sample(h, sx, sz))
        a = math.radians(yaw)
        result.append((np.array([sx, y, sz]), np.array([math.cos(a), math.sin(a)])))
        edge.append(first_mount(sx, sz, math.cos(a), math.sin(a), 6.))
    STATS.update(mine_rejected=rejected, mine_wedge_tiles=carved,
                 mine_area1_ahead=[round(e, 2) for e in edge])
    return result, rejected


def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
    """objects_v110.author_objects with the v1.11 site rules swapped in."""
    STATS.clear()
    MINE_OBJS.clear()
    old = O110.mining_sites, O110.river_sites
    O110.mining_sites, O110.river_sites = mining_sites, river_sites
    try:
        locations, stats = O110.author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng)
    finally:
        O110.mining_sites, O110.river_sites = old
    slot_defs = bsv.entries(meta)
    MINE_OBJS.update(obj for obj in locations if slot_defs[obj][0] in O110.MINE_ASSETS+(37926,))
    stats.update(STATS)
    return locations, stats


# ------------------------------------------------------------------ EnvironmentGrid
def environment_grid(game, h, area, forest):
    """Recompute the 128x128 EnvironmentGrid (4x4 tiles per cell) from OUR terrain - up to 1.10 it was
    XL04's grid byte for byte.  Classes and rules from the 12 OG roman islands (majority match 79 %):
    20 deep sea (< -9.5 m), 21 shallow sea, 1 rocky shore, 2 sandy/buildable shore, 9 mountain
    (area 1), 10 high mountain (> 26 m), 4 forest (> 25 % trees), 8 open land."""
    from native_io import replace, attributes
    th = h[1::2, 1::2]
    g = 4
    n = SIZE//g
    blk = lambda a, fn=np.mean: fn(a.reshape(n, g, n, g), axis=(1, 3))
    dry = blk(th > 0); hm = blk(th); hmin = blk(th, np.min)
    a1 = blk(area == 1); a8 = blk(area == 8193); trees = blk(forest.astype(float))
    coast = blk(np.clip(ogdata.sd(th > 0), -40, 60))
    e = np.full((n, n), 8, np.uint8)
    water = dry < .5
    e[water] = np.where(hm[water] < -9.5, 20, 21)
    shore = ((dry > 0) & (dry < 1)) | ((np.abs(coast) < 4) & (hmin < .5))
    e[shore] = np.where(a8[shore] > .3, 2, 1)
    land = ~water & ~shore
    e[land & (a1 > .5)] = 9
    e[land & (a1 > .5) & (hm > 26)] = 10
    e[land & (a1 <= .5) & (trees > .25)] = 4
    done = 0
    for i, nm, b, s in list(attributes(game)):
        if s and s[-1] == 'EnvironmentGRid':
            if nm in ('x', 'y'):
                assert int.from_bytes(b, 'little') == n, (nm, b)
            elif nm == 'val':
                assert len(b) == n*n
                replace(game, i, e.tobytes())
                done += 1
    assert done == 1
    return {int(k): int(v) for k, v in zip(*np.unique(e, return_counts=True))}


# ------------------------------------------------------------------ sector-consistent object ids
def sector_of(x, z, side=None):
    # V18: sectors per row = island side / 64 like OG (was 8 for every size); V18_OFF=1 = old
    import sector_ids
    return sector_ids.sector(x, z, SIZE if side is None else side)


def reid_sectors(game, meta, base=0x300):
    """Give every gamedata object whose position left the 64x64-tile sector encoded in its id a new id
    in its actual sector, and rewrite every reference (blobs, top level, a7minfo).
    OG ids: low u32 = counter, then 0x0001, then 0x8000 | 4*sector, sector = (z // 64)*8 + x // 64.
    OG XL04: 291 of 300 objects and 23 of 23 slots carry their own sector; 1.10: 3 of 52 (1 of 23 slots)."""
    from native_io import db, attributes, replace
    import struct as st
    blobs = [(i, b) for i, n, b, s in attributes(game) if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]
    objs, used = [], set()
    for _, b in blobs:
        doc = db.parse(b)
        cur = None
        for _, nm, v, sc in attributes(doc):
            if nm == 'guid' and len(v) == 4:
                cur = {}
            elif cur is not None and nm == 'ID' and len(v) == 8 and 'id' not in cur:
                cur['id'] = int.from_bytes(v, 'little'); used.add(cur['id'])
            elif cur is not None and nm == 'Position' and len(v) == 12 and 'id' in cur and 'pos' not in cur:
                cur['pos'] = st.unpack('<fff', v); objs.append(cur); cur = None
    import sector_ids
    side = sector_ids.world_side(game, SIZE)
    remap, counters = {}, {}
    for o in objs:
        oid = o['id']
        hi = oid >> 48
        if hi & 0x8000 == 0 or (oid >> 32) & 0xFFFF != 1:
            continue
        sec = sector_of(o['pos'][0], o['pos'][2], side)
        if (hi & 0x7FFF)//4 == sec:
            continue
        while True:
            cnt = base+counters.get(sec, 0)
            counters[sec] = counters.get(sec, 0)+1
            new = (0x8000 | 4*sec) << 48 | 1 << 32 | cnt
            if new not in used:
                break
        used.add(new)
        remap[oid] = new
    hits = {'blob': 0, 'game': 0, 'meta': 0}
    old8 = {k.to_bytes(8, 'little'): v.to_bytes(8, 'little') for k, v in remap.items()}
    for index, b in blobs:
        doc = db.parse(b)
        changed = False
        for i, nm, v, sc in list(attributes(doc)):
            if len(v) == 8 and v in old8:
                replace(doc, i, old8[v]); changed = True; hits['blob'] += 1
        if changed:
            payload = db.build(doc)
            replace(game, index, payload)
            replace(game, index-1, st.pack('<I', len(payload)))
    for doc, key in ((game, 'game'), (meta, 'meta')):
        for i, nm, v, sc in list(attributes(doc)):
            if len(v) == 8 and v in old8:
                replace(doc, i, old8[v]); hits[key] += 1
    return dict(reassigned=len(remap), refs=hits, objects=len(objs))
