"""V8 placement geometry with a full-map fallback, fixed boundary slots and the V13 edge rule.

Ship V13 edge rule: every movable island grid keeps the original-template minimum margin to the
PlayableArea (EDGE, left/top/right/bottom). Measured over all Latium DLC01 pool templates with the
largest island of each size class (continent excluded, it overhangs by design): 4/4/32/32 tiles.
The edge pass runs before the clearance pass; EDGE_OFF=1 disables it.
"""
import os
from collections import Counter
from itertools import combinations, product

GRID = GAP = 8
REACH = 160
VOLCANO = ('VS', 'VM')
EDGE = (4, 4, 32, 32)
EDGE_ON = os.environ.get('EDGE_OFF') != '1'


def floor_grid(value):
    return value // GRID * GRID


def ceil_grid(value):
    return -floor_grid(-value)


def edge_bounds(item, area, edge=EDGE):
    """Lattice range [(xlo, ylo), (xhi, yhi)] of positions whose full grid keeps the edge margins."""
    n = item['n']
    lower = [ceil_grid(area[0] + edge[0]), ceil_grid(area[1] + edge[1])]
    upper = [floor_grid(area[2] - edge[2] - n), floor_grid(area[3] - edge[3] - n)]
    return lower, upper


def edge_ok(item, area, edge=EDGE):
    if area is None or not item.get('n'):
        return True
    x, y = item['pos']
    n = item['n']
    return (x - area[0] >= edge[0] and y - area[1] >= edge[1]
            and area[2] - (x + n) >= edge[2] and area[3] - (y + n) >= edge[3])


def nearest_free(item, neighbours, extent, boxes, clash, reach=None, area=None, north_lock=True):
    origin = item['pos']
    grid, active = boxes((0, 0), item['n'], item['rect'])
    limits = [floor_grid(extent[i] - max(grid[i + 2], active[i + 2])) for i in range(2)]
    if north_lock and item['cls'] in VOLCANO:
        limits[1] = min(limits[1], floor_grid(origin[1]))
    lower = [0, 0]
    if area is not None and EDGE_ON:
        e_lo, e_hi = edge_bounds(item, area)
        lower = [max(a, b) for a, b in zip(lower, e_lo)]
        limits = [min(a, b) for a, b in zip(limits, e_hi)]
    if reach is not None:
        lower = [max(lo, ceil_grid(pos - reach)) for lo, pos in zip(lower, origin)]
        limits = [min(limit, floor_grid(pos + reach)) for pos, limit in zip(origin, limits)]
    if any(lo > hi for lo, hi in zip(lower, limits)):
        return None

    # A nearest legal lattice point is at the origin on each axis or one step
    # from a blocking rectangle or search edge on that axis.
    coords = [{lo, hi, max(lo, min(hi, floor_grid(pos))), max(lo, min(hi, ceil_grid(pos)))}
              for pos, lo, hi in zip(origin, lower, limits)]
    for other in neighbours:
        for own, obstacle in zip((grid, active), boxes(other['pos'], other['n'], other['rect'])):
            for axis, values in enumerate(coords):
                values.update((floor_grid(obstacle[axis] - own[axis + 2] - GAP),
                               ceil_grid(obstacle[axis + 2] - own[axis] + GAP)))
    choices = product(*(sorted(v for v in values if lo <= v <= hi)
                        for values, lo, hi in zip(coords, lower, limits)))
    ordered = sorted(choices, key=lambda p: ((p[0] - origin[0]) ** 2 + (p[1] - origin[1]) ** 2, p))
    for pos in ordered:
        probe = dict(item, pos=pos)
        if all(not clash(probe, other, GAP) for other in neighbours):
            return pos
    return None


def edge_pass(items, extent, boxes, clash, area, moved):
    """Move every edge violator inward to the nearest free legal slot (else clamp). Returns unresolved keys.

    Items may set edge_movable (default: movable). Volcano slots may leave the northern band
    only as far as the edge rule requires (north lock lifted for this pass only).
    """
    unresolved = []
    if area is None or not EDGE_ON:
        return unresolved
    for index, item in enumerate(items):
        if item['cls'] in ('K', 'og') or edge_ok(item, area):
            continue  # continent overhangs in the original templates too; untouched OG slots stay
        if not item.get('edge_movable', item['movable']):
            unresolved.append(item['key'])
            continue
        others = items[:index] + items[index + 1:]
        pos = nearest_free(item, others, extent, boxes, clash, REACH, area, north_lock=False)
        if pos is None:
            # No free legal slot nearby: clamp inward and let the clearance pass move the neighbour
            # (keeps volcano slots in their band instead of sending them across the map).
            lower, upper = edge_bounds(item, area)
            if any(lo > hi for lo, hi in zip(lower, upper)):
                unresolved.append(item['key'])
                continue
            pos = tuple(max(lo, min(hi, floor_grid(p))) for p, lo, hi in zip(item['pos'], lower, upper))
        item['pos'] = moved[item['key']] = pos
    return unresolved


def plan(items, extent, boxes, clash, area=None, report=None):
    """Return {key: position} and final unresolved pairs. Keep all blockers in the search.

    area = PlayableArea (x0, y0, x1, y1) enables the V13 edge rule; report (dict) receives
    'edge_unresolved' with the keys of fixed or unplaceable edge violators.
    """
    items = [dict(item) for item in items]
    moved = {}
    edge_left = edge_pass(items, extent, boxes, clash, area, moved)
    if report is not None:
        report['edge_unresolved'] = edge_left
    north = max((i['pos'][1] + i['n'] for i in items if i['cls'] in VOLCANO), default=None)
    while True:
        pairs = [(a, b) for a, b in combinations(range(len(items)), 2) if clash(items[a], items[b], GAP)]
        counts = Counter(index for pair in pairs for index in pair)
        candidates = [i for i in counts if items[i]['movable']
                      and (items[i]['cls'] not in VOLCANO or items[i]['pos'][1] + items[i]['n'] < north)]
        candidates.sort(key=lambda i: (items[i]['cls'] in VOLCANO, -counts[i], -items[i]['n'], i))
        for index in candidates:
            item = items[index]
            others = items[:index] + items[index + 1:]
            keep_area = area if edge_ok(item, area) else None
            pos = nearest_free(item, others, extent, boxes, clash, REACH, keep_area)
            if pos is None:
                pos = nearest_free(item, others, extent, boxes, clash, None, keep_area)
            if pos is not None:
                item['pos'] = moved[item['key']] = pos
                break
        else:
            return moved, [(items[a]['key'], items[b]['key']) for a, b in pairs]
