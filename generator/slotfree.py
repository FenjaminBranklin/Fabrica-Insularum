"""Resolve sub-eight-tile gaps between placed grids and ActiveMapRects.

Runs after fix_places and before the starter-role pass. Ship V9 uses the full
map if a local move is unavailable. Starter, continental and northernmost
volcano slots are fixed. SLOTFREE_OFF=1 retains the original placement.

Ship V13 (tester 04.12.: VS-0001 / VS-0427 at the east edge of the 3072-DLC map offer no Kontor, their grid ended
6 tiles before the PlayableArea): every generated island grid keeps the original-template edge margin
slotfree_search.EDGE (left/top/right/bottom) to tmpl.playable_area, volcano slots included. EDGE_OFF=1 disables it.
"""
import os
import struct
from pathlib import Path

import slotfree_search

ON = os.environ.get('SLOTFREE_OFF') != '1'
GAP, GRID = slotfree_search.GAP, slotfree_search.GRID
SLOT_SIDE = {'XL': 435, 'L': 435, 'M': 320, 'S': 256, 'VM': 320, 'VS': 256, 'K': 768}
SIZE_SIDE = {'ExtraLarge': 435, 'Large': 435, 'Medium': 320, 'Small': 256, 'Continental': 768}


def grid_of(a7m):
    """(grid side n, ActiveMapRect x0, y0, x1, y1) of an island from its .a7minfo."""
    from native_io import attributes, db
    meta = db.parse(Path(a7m).with_suffix('.a7minfo').read_bytes())
    rect, dims = None, {}
    for _, key, b, scope in attributes(meta):
        if key == 'ActiveMapRect':
            rect = struct.unpack('<4i', b)
        elif key in ('x', 'y') and scope[-1:] == ('ActiveMapGrid',):
            dims[key] = int.from_bytes(b, 'little')
    n = max(dims.values()) * 8 if dims else max(rect[2], rect[3])
    return n, tuple(rect or (0, 0, n, n))


def boxes(pos, n, rect):
    x, y = pos
    return (x, y, x + n, y + n), (x, y, x + rect[2] - rect[0], y + rect[3] - rect[1])


def hit(p, q, gap=0):
    return min(p[2], q[2]) + gap > max(p[0], q[0]) and min(p[3], q[3]) + gap > max(p[1], q[1])


def clash(a, b, gap=0):
    A, B = boxes(a['pos'], a['n'], a['rect']), boxes(b['pos'], b['n'], b['rect'])
    return hit(A[0], B[0], gap) or hit(A[1], B[1], gap)


def identity(element):
    return tuple(element.position), Path(getattr(element, 'map_file_path', None) or '').name.casefold()


def items_of(tmpl, assigned, find_file):
    """Measure generated grids and keep original slots and the spawn as blockers."""
    out, taken = [], set()
    for i, a in enumerate(assigned):
        if a.get('seed') is None or a.get('dropped'):
            continue
        file = find_file(a)
        if file is None:
            raise ValueError(f'no generated geometry for {a["cls"]}-{a["seed"]}')
        element_id = (tuple(a['pos']), Path(file).name.casefold())
        match = [e for e in tmpl.elements if identity(e) == element_id]
        if len(match) != 1:
            raise ValueError(f'expected one template element for {element_id}, got {len(match)}')
        element = match[0]
        n, rect = grid_of(file)
        fixed = a['cls'] == 'K' or 'Starter' in (a.get('type'), element.island_type)
        out.append(dict(key=i, cls=a['cls'], pos=element_id[0], n=n, rect=rect,
                        movable=not fixed, identity=element_id))
        taken.add(element_id)
    for e in tmpl.elements:
        element_id = identity(e)
        if element_id in taken:
            continue
        n = 0 if e.is_ship_spawn else SIZE_SIDE.get(e.size, 256)
        out.append(dict(key=None, cls='og', pos=element_id[0], n=n, rect=(0, 0, n, n),
                        movable=False, identity=element_id))
    return out


def apply(templates, assigned, find_file, log=print):
    """Move shared slots together and report the conflicts still present."""
    if not ON or not templates:
        return dict(on=ON, moves=[], unresolved=[])
    tmpl = templates[-1]
    items = items_of(tmpl, assigned, find_file)
    indexed = [dict(item, key=i) for i, item in enumerate(items)]
    area = getattr(tmpl, 'playable_area', None)
    plan_report = {}
    positions, unresolved = slotfree_search.plan(indexed, tuple(tmpl.size), boxes, clash,
                                                 tuple(area) if area is not None else None, plan_report)
    edge_left = [items[i]['identity'] for i in plan_report.get('edge_unresolved', [])]
    if edge_left:
        log(f'slotfree: edge rule unresolved for {edge_left}')
    moves, changes = [], {}
    for index, new in positions.items():
        item = items[index]
        key, old = item['key'], item['pos']
        changes[item['identity']] = new
        assigned[key] = dict(assigned[key], pos=new, slotfree_from=old)
        moves.append(dict(cls=item['cls'], seed=assigned[key]['seed'], old=old, new=new))
        log(f'slotfree: {item["cls"]}-{assigned[key]["seed"]} {old} -> {new}')
    for t in templates:
        for element in t.elements:
            new = changes.get(identity(element))
            if new is not None:
                element.position = type(element.position)(new)
                t.modified = True
    final_positions = {i: positions.get(i, item['pos']) for i, item in enumerate(items)}
    blocked = [(final_positions[a], final_positions[b]) for a, b in unresolved]
    return dict(on=ON, moves=moves, unresolved=blocked, edge=list(slotfree_search.EDGE),
                edge_unresolved=edge_left)
