"""v1.7 gameplay objects: more river / mine slots (OG XL01 has 13 river + 18 mine slots, XL04 13 + 10).

The slot objects of the XL04 template are cloned (new unique object ids) in both the island
gamedata (AreaManagerData objects) and the a7minfo RandomSlotObjects lists, then every slot is
placed on the generated terrain like before.
"""
import math
import struct

import numpy as np

import build_sinus_viridis as bsv
import build_sinus_viridis_15 as b15
from native_io import db, attributes, replace, end

RIVER_ASSET, MINE_ASSETS = 2969, (2882, 37926)


def _slot_lists(meta):
    """{asset: (list_open_index, list_close_index)} inside RandomSlotObjects."""
    out = {}
    nodes = meta.nodes
    for i, (kind, tag, data) in enumerate(nodes):
        if kind == 'open' and meta.tags.get(tag) == 'RandomSlotObjects':
            stop = meta.matching_close(i)
            j = i+1
            while j < stop:
                k2, t2, d2 = nodes[j]
                if k2 == 'attr' and len(d2) == 4 and nodes[j+1][0] == 'open':
                    lo = j+1
                    out[int.from_bytes(d2, 'little')] = (lo, meta.matching_close(lo))
                    j = meta.matching_close(lo)+1
                else:
                    j += 1
            break
    return out


def _all_ids(game):
    ids = []
    for index, n, b, s in attributes(game):
        if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1'):
            doc = db.parse(b)
            ids += [int.from_bytes(v, 'little') for _, nm, v, _ in attributes(doc) if nm == 'ID' and len(v) == 8]
    return ids


def clone_slots(game, meta, asset, extra):
    """Add `extra` copies of the first slot object of `asset` (gamedata object + a7minfo entry)."""
    if extra <= 0:
        return []
    lists = _slot_lists(meta)
    lo, hi = lists[asset]
    nodes = meta.nodes
    entry = nodes[lo+1:meta.matching_close(lo+1)+1]           # open, ObjectId, Position, close
    oid_pos = next(i for i, (k, t, _) in enumerate(entry) if k == 'attr' and meta.attrs.get(t) == 'ObjectId')
    template = int.from_bytes(entry[oid_pos][2], 'little')
    used = _all_ids(game)
    low = max(i & 0xffffffff for i in used)+1
    new_ids = [(template & ~0xffffffff) | (low+k) for k in range(extra)]
    assert not set(new_ids) & set(used)
    added = []
    for oid in new_ids:
        e = list(entry)
        e[oid_pos] = (e[oid_pos][0], e[oid_pos][1], struct.pack('<Q', oid))
        added += e
    meta.nodes[hi:hi] = added
    # gamedata: clone the template object right after itself
    for index, n, b, s in list(attributes(game)):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        hit = next((i for i, (k, t, d) in enumerate(doc.nodes)
                    if k == 'attr' and doc.attrs.get(t) == 'ID' and len(d) == 8 and int.from_bytes(d, 'little') == template), None)
        if hit is None:
            continue
        j = hit
        while doc.nodes[j][0] != 'open':
            j -= 1
        stop = end(doc, j)
        body = doc.nodes[j:stop+1]
        id_at = hit-j
        clones = []
        for oid in new_ids:
            c = list(body)
            c[id_at] = (c[id_at][0], c[id_at][1], struct.pack('<Q', oid))
            clones += c
        doc.nodes[stop+1:stop+1] = clones
        payload = db.build(doc)
        replace(game, index, payload)
        replace(game, index-1, struct.pack('<I', len(payload)))
        return new_ids
    raise AssertionError('template slot object not found in gamedata')


def stations(count, lo=.07, hi=.9, rng=None):
    f = np.linspace(lo, hi, count)
    if rng is not None:
        f = np.clip(f+rng.uniform(-.012, .012, count), lo, hi)
    return [(float(x), 1 if i % 2 == 0 else -1) for i, x in enumerate(f)]


def author_objects(game, meta, terrain, ports, river_sites, n_main, n_trib, n_mines):
    """bsv.author_objects with variable slot counts (the original asserts XL04's 13 + 10)."""
    slot_defs = bsv.entries(meta)
    river_ids = [obj for obj, (asset, _) in slot_defs.items() if asset == RIVER_ASSET]
    mine_ids = [obj for obj, (asset, _) in slot_defs.items() if asset in MINE_ASSETS]
    assert len(river_ids) == n_main+n_trib and len(mine_ids) == n_mines, (len(river_ids), len(mine_ids))
    h, build, _, _, _, _, _, _, _, dj, _, main, branch = terrain
    rng = np.random.default_rng(len(main))
    river_positions = river_sites(main, stations(n_main, rng=rng), h, build, dj) + \
        river_sites(branch, stations(n_trib, .1, .82, rng), h, build, dj)
    locations = dict(zip(river_ids+mine_ids, river_positions+b15.mining_sites(terrain, n_mines)))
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
    return locations
