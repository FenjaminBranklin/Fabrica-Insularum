"""v1.10 gameplay slots: WorkAreas kept, all slots fixed (ActivateAll), mines at the mountain flank.

In-game 1.9 (savegame 'Ianus Surplus', read only): the game had ACTIVATED 20 of our 23 slots
(MineSlotActivation 11 river, 4 + 5 mine), yet only 2 river, 1 + 1 mine slots existed in the session;
8 mines had become 'Slot Blocker Roman Mountain' 37660, 9 river slots were gone.  On the three OG XL
islands of the same save every activated slot exists.  Difference: every OG slot is paired in an
ObjectGroup (river_group_NN / mountain_group_NN) with its WorkArea object - 'Workareaslot Roman River'
27877 resp. 'Workareaslot Mountain' 26668, which the Slot asset names in <Slot><WorkArea>.  Up to 1.9
the build deleted every gamedata object that was not a slot, so all 23 groups pointed to missing
WorkAreas (their ids show up unresolved/garbled in the save).
  1.10: the template's WorkAreas are kept and moved rigidly with their slot (OG offset and turn:
        river WA ~2.6 tiles towards the water, mine WA 2-3.8 tiles uphill, facing back).
  Counts: 'Slot Roman River' 2969 is drawn 7-11 of 13 on XL; mountains 2882 + fixed 37926 together 5-9
  (OG XL in the same save: 2+5, 2+6, 3+6).  1.10 makes every river slot 'FixedSlot Roman River' 38471
  and every mine 'Fixed Slot Roman Mountain' 37926 (both RandomMapObject ActivateAll=1, BaseAsset
  2969 / 2882; 38471 is used in OG RandomSlotObjects, e.g. large_07, continental_01) -> 13 + 10, always.

Mines (user: "ein bischen zu weit weg vom tatsaechlichen Berg"; minecheck.py):
  OG: 4 tiles ahead (uphill) +0.6-0.8 m, 8 tiles ahead +3.3-4.1 m, steep flank 5.8 tiles ahead.
  1.9: +0.06 / +0.81 m, three mines faced falling ground.  1.10 picks pads by exactly that profile,
  levels a smaller pad (flat r 2.2, fade to 4.4) and rejects any site where the ground does not fall
  monotonously from the mountain over the pad into the plain (aqueducts: water only runs downhill).
"""
import math
import struct

import numpy as np
import ogdata
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, map_coordinates, \
    maximum_filter, minimum_filter

import build_sinus_viridis as bsv
import generate_sinus_viridis as native
from native_io import db, attributes, replace, end
from objects_v17 import _slot_lists
from objects_v19 import river_sites as river_sites_v19, snap, stations, yaw45

RIVER_ASSET, MINE_ASSETS = 2969, (2882, 37926)
FIXED = {2969: 38471, 2882: 37926}
WORKAREAS = (26668, 27877)
SIZE = 512


# ------------------------------------------------------------------ rivers
def river_sites(path, stations_, h, build, river_dist, channel, taken):
    """objects_v19.river_sites per station; a station where the path runs off the carved river grid
    (seen at 0.553 of the main river in 1.10) is shifted by +-1.5 % steps instead of aborting."""
    out = []
    for fraction, bank in stations_:
        for shift in (0, .015, -.015, .03, -.03, .045, -.045, .06, -.06):
            try:
                out += river_sites_v19(path, [(fraction+shift, bank)], h, build, river_dist, channel,
                                       taken+[p for p, _ in out])
                break
            except AssertionError:
                continue
        else:
            raise AssertionError(('no river slot site', fraction))
    return out


# ------------------------------------------------------------------ mines
def profile(h, x, z, ux, uz, d):
    zz, xx = np.broadcast_arrays(np.atleast_1d(z+uz*np.asarray(d, float)), np.atleast_1d(x+ux*np.asarray(d, float)))
    return map_coordinates(h, [2*zz, 2*xx], order=1, mode='nearest')


def mining_sites(h, build, zone, dj, count, rng):
    th = h[1::2, 1::2]
    zsd = ogdata.sd(zone)
    slope_h = np.hypot(*np.gradient(h, .5))
    slope = slope_h[1::2, 1::2]
    ptp2 = maximum_filter(th, size=5)-minimum_filter(th, size=5)
    walk = edt(~build)
    sea = edt(th > 0)
    coarse = gf(h, 8)                                           # sigma 4 tiles
    gz, gx = np.gradient(coarse, .5)
    gz, gx = gz[1::2, 1::2], gx[1::2, 1::2]
    gl = np.hypot(gx, gz)+1e-9
    cz, cx = np.mgrid[:SIZE, :SIZE]+.5
    cand = (np.abs(zsd) <= 8) & (th > 2.5) & (sea > 12) & (dj[1::2, 1::2] > 11) & (walk < 8) & (ptp2 < 3) & (gl > .08)
    r, c = np.nonzero(cand)
    x, z = cx[r, c], cz[r, c]
    ux, uz = gx[r, c]/gl[r, c], gz[r, c]/gl[r, c]
    h0 = th[r, c]
    g4 = profile(h, x, z, ux, uz, 4)-h0
    g8 = profile(h, x, z, ux, uz, 8)-h0
    back = np.max([profile(h, x, z, ux, uz, -d) for d in np.arange(1, 12.1, 1)], 0)-h0      # never above the pad
    steps = np.arange(3, 9.01, .5)
    sl = np.array([map_coordinates(slope_h, [2*(z+uz*d), 2*(x+ux*d)], order=1, mode='nearest') for d in steps])
    steep = np.where((sl > .6).any(0), steps[np.argmax(sl > .6, 0)], 12.)
    quality = -np.abs(g8-3.8)-1.5*np.abs(g4-.9)-.4*np.abs(steep-5.75)-.5*ptp2[r, c]-.2*np.abs(walk[r, c]-3)
    ok = (g8 > 2.4) & (g8 < 7.5) & (g4 > .2) & (g4 < 1.7) & (back < .05) & (steep < 8.5)
    picked, rejected = [], 0
    for k in range(count):
        dmin = np.full(len(x), 80.)
        for (px, pz, _) in picked:
            dmin = np.minimum(dmin, np.hypot(x-px, z-pz))
        score = np.where(ok & (dmin > 16), quality+.06*np.minimum(dmin, 80)+rng.uniform(0, .3, len(x)), -np.inf)
        while True:
            j = int(np.argmax(score))
            assert np.isfinite(score[j]), ('no mine site', k, int(ok.sum()))
            yaw = yaw45((ux[j], uz[j]))
            sx, sz = snap(x[j], z[j], yaw)
            new = level_pad(h, sx, sz)
            a = math.radians(yaw)
            fx, fz = math.cos(a), math.sin(a)
            ray = profile(new, sx, sz, fx, fz, np.arange(10, -15.01, -.25))       # walking downhill
            rise = float(np.max(np.maximum(np.diff(ray), 0)))
            low = float(profile(new, sx, sz, fx, fz, -np.arange(6, 8.1, .5)).min())
            if rise <= .1 and profile(new, sx, sz, 0, 0, 0)[0] >= low-.05:
                h[:] = new
                picked.append((sx, sz, yaw))
                break
            score[j] = -np.inf
            rejected += 1
    result = []
    for sx, sz, yaw in picked:
        y = float(native.sample(h, sx, sz))
        a = math.radians(yaw)
        result.append((np.array([sx, y, sz]), np.array([math.cos(a), math.sin(a)])))
    return result, rejected


def level_pad(h, sx, sz, flat=2.2, fade=2.2):
    """OG-like small pad: blend to the pad height within `flat` tiles, back to the ground by flat+fade.
    On a monotone slope this keeps the ground monotone along the fall line (cut above, fill below)."""
    zz, xx = np.mgrid[:2*SIZE+1, :2*SIZE+1]*.5
    rr = np.hypot(xx-sx, zz-sz)
    w = 1-np.clip((rr-flat)/fade, 0, 1)
    w = w*w*(3-2*w)
    lvl = float(native.sample(h, sx, sz))
    return h*(1-w)+lvl*w


# ------------------------------------------------------------------ gamedata helpers
def template_objects(game):
    """id -> dict(guid, pos, dir) over all AreaManagerData blobs, and WorkArea id -> slot id from the ObjectGroups."""
    objs, pairs = {}, {}
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        cur = None
        group = []
        for _, nm, v, sc in rows:
            if sc[-1:] == ('ObjectGroups',):
                group = []
            elif sc[-1:] == ('GameObjects',) and 'ObjectGroupCollection' in sc:
                group.append(int.from_bytes(v, 'little'))
                if len(group) == 2:
                    pairs.setdefault(tuple(group), True)
            if sc[-1:] != ('1',) or sc[-2:-1] != ('objects',):
                continue
            if nm == 'guid' and len(v) == 4:
                cur = dict(guid=int.from_bytes(v, 'little'), dir=0.)
            elif cur is not None and nm == 'ID' and len(v) == 8 and 'id' not in cur:
                cur['id'] = int.from_bytes(v, 'little')
                objs[cur['id']] = cur
            elif cur is not None and nm == 'Position' and len(v) == 12 and 'pos' not in cur:
                cur['pos'] = struct.unpack('<fff', v)
            elif cur is not None and nm == 'Direction' and len(v) == 4:
                cur['dir'] = struct.unpack('<f', v)[0]
    wa_of = {}
    for a, b in pairs:
        ga, gb = objs.get(a, {}).get('guid'), objs.get(b, {}).get('guid')
        if ga in WORKAREAS and gb is not None:
            wa_of[a] = b
        elif gb in WORKAREAS and ga is not None:
            wa_of[b] = a
    return objs, wa_of


def rot(v, d):
    c, s = math.cos(d), math.sin(d)
    return np.array([v[0]*c-v[1]*s, v[0]*s+v[1]*c])


def quat_turn(q, delta):
    """Same convention as bsv.render_pose: turn the mesh orientation by `delta` (radians, yaw)."""
    a, b, c, d = q
    half = -delta/2
    k, w = math.sin(half), math.cos(half)
    return (w*a+k*c, w*b+k*d, w*c-k*a, w*d-k*b)


def move_workarea(doc, data, start, slot_old, slot_new, h):
    """Rigidly move a WorkArea object with its slot: (pos0, yaw0) -> (pos1, yaw1)."""
    (p0, y0), (p1, y1) = slot_old, slot_new
    delta = y1-y0
    t = lambda q: p1[[0, 2]]+rot(np.array([q[0]-p0[0], q[2]-p0[2]]), delta)
    pts = []
    has_dir = False
    for k, name, v, scope in data:
        if name == 'Position' and scope[-2:] == ('objects', '1'):
            q = struct.unpack('<fff', v)
            xz = t(q)
            replace(doc, k, struct.pack('<fff', xz[0], float(native.sample(h, *xz)), xz[1]))
            pos_at = k
        elif name == 'Direction' and scope[-2:] == ('objects', '1'):
            has_dir = True
            replace(doc, k, struct.pack('<f', (struct.unpack('<f', v)[0]+delta) % (2*math.pi)))
        elif name == 'Orientation':
            replace(doc, k, struct.pack('<ffff', *quat_turn(struct.unpack('<ffff', v), delta)))
        elif name == 'p' and 'BezierCurve' in scope:
            xz = t(struct.unpack('<fff', v))
            pts.append(np.array([xz[0], float(native.sample(h, *xz)), xz[1]]))
            replace(doc, k, struct.pack('<fff', *pts[-1]))
        elif name in ('i', 'o') and 'BezierCurve' in scope:
            q = struct.unpack('<fff', v)
            xz = rot(np.array([q[0], q[2]]), delta)
            replace(doc, k, struct.pack('<fff', xz[0], q[1], xz[1]))
    for k, name, v, scope in data:
        if name in ('Minimum', 'Maximum') and 'BezierPath' in scope:
            base = np.array(pts) if pts else np.array([struct.unpack('<fff', doc.nodes[pos_at][2])])
            box = base.min(0)-.5 if name == 'Minimum' else base.max(0)+.5
            replace(doc, k, struct.pack('<fff', *box))
    if not has_dir and abs(delta) > 1e-6:
        # the template object had the default Direction 0: add the attribute after its Position
        doc.nodes.insert(pos_at+1, ('attr', doc.attr_id('Direction'), struct.pack('<f', delta % (2*math.pi))))
        return 1
    return 0


def make_fixed(meta):
    """a7minfo RandomSlotObjects: 2969 list -> 38471, 2882 entries moved into the 37926 list."""
    lists = _slot_lists(meta)
    lo, hi = lists[RIVER_ASSET]
    k, tag, _ = meta.nodes[lo-1]
    meta.nodes[lo-1] = (k, tag, struct.pack('<I', FIXED[RIVER_ASSET]))
    if 2882 in lists:
        lo, hi = lists[2882]
        entries = meta.nodes[lo+1:hi]
        lo37, hi37 = _slot_lists(meta)[37926]
        meta.nodes[hi37:hi37] = entries
        lo, hi = _slot_lists(meta)[2882]
        del meta.nodes[lo-1:hi+1]
    out = {a: 0 for a in _slot_lists(meta)}
    for a, (lo, hi) in _slot_lists(meta).items():
        out[a] = sum(1 for kk, t, _ in meta.nodes[lo+1:hi] if kk == 'attr' and meta.attrs.get(t) == 'ObjectId')
    return out


# ------------------------------------------------------------------ main entry
def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
    slot_defs = bsv.entries(meta)
    river_ids = [obj for obj, (asset, _) in slot_defs.items() if asset == RIVER_ASSET]
    mine_ids = [obj for obj, (asset, _) in slot_defs.items() if asset in MINE_ASSETS]
    h, build, _, _, _, _, _, _, _, dj, _, main, branch = terrain
    n_trib = 0 if main is None or branch is None else max(3, round(len(river_ids)*len(branch)/(len(main)+len(branch))))
    n_main = len(river_ids)-n_trib
    mines, rejected = mining_sites(h, build, zone, dj, len(mine_ids), rng)
    river_positions = river_sites(main, stations(n_main, rng=rng), h, build, river_dist, channel, [])
    river_positions += river_sites(branch, stations(n_trib, .1, .82, rng), h, build, river_dist, channel,
                                   [p for p, _ in river_positions])
    locations = dict(zip(river_ids+mine_ids, river_positions+mines))
    for obj, (point, _) in locations.items():
        replace(meta, slot_defs[obj][1], struct.pack('<fff', *point))
    tobjs, wa_of = template_objects(game)
    assert set(wa_of.values()) == set(locations), (len(wa_of), len(set(wa_of.values())), len(locations))
    # the slot's new pose (yaw snapped to 45 deg exactly like bsv.render_pose) - WorkAreas follow it
    new_pose = {obj: (np.asarray(p, float), round(math.atan2(d[1], d[0])/(math.pi/4)) % 8*math.pi/4)
                for obj, (p, d) in locations.items()}
    curves = [c[:, [0, 2, 1]] for c in (main, branch) if c is not None]
    placed, moved, inserted, shape_count, port_count = set(), set(), 0, 0, 0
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
                    has_dir, pos_at = False, None
                    for k, name, v, scope in data:
                        if name == 'Position' and pos_at is None:
                            replace(doc, k, struct.pack('<fff', *point))
                            pos_at = k
                        elif name == 'Direction':
                            has_dir = True
                            replace(doc, k, yaw)
                        elif name == 'Orientation':
                            replace(doc, k, orientation)
                        elif name == 'guid' and len(v) == 4:
                            g = int.from_bytes(v, 'little')
                            replace(doc, k, struct.pack('<I', FIXED.get(g, g)))
                    assert abs(struct.unpack('<f', yaw)[0]-new_pose[obj][1]) < 1e-5
                    if not has_dir and struct.unpack('<f', yaw)[0] != 0:
                        # template slot without Direction (= 0): 1.9 left such mines facing east, whatever the slope
                        doc.nodes.insert(pos_at+1, ('attr', doc.attr_id('Direction'), yaw))
                        inserted += 1
                        rows = list(attributes(doc))
                        stop = end(doc, i)
                        finish = end(doc, j)
                    placed.add(obj)
                elif obj in wa_of and wa_of[obj] in locations:
                    slot = tobjs[wa_of[obj]]
                    if move_workarea(doc, data, j, (np.array(slot['pos']), slot['dir']), new_pose[wa_of[obj]], h):
                        inserted += 1
                        rows = list(attributes(doc))            # one node was inserted after j
                        stop = end(doc, i)
                        finish = end(doc, j)
                    moved.add(obj)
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
    assert placed == set(locations) and moved == set(wa_of), (len(placed), len(moved), len(wa_of))
    assert port_count == len(ports) and shape_count == len(curves)
    counts = make_fixed(meta)
    return locations, dict(river=len(river_ids), river_main=n_main, river_trib=n_trib, mines=len(mine_ids),
                           mine_sites_rejected_nonmonotone=rejected, workareas_kept=len(moved),
                           direction_attrs_added=inserted, slot_lists=counts)
