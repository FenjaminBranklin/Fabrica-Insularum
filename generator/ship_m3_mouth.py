"""Read and fit only the marine ends of Anno 117 river splines."""

from dataclasses import dataclass
from hashlib import sha256
import os
import struct

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from native_io import attributes, db, replace
from river_surface import Curve, arc, sample, surface_at


ENABLED = os.environ.get('M3_OFF') != '1'
END_FADE = 2
BRIDGE_RADIUS = 9.0
# 0.23..3.07 tiles past the bridged contour in the OG sample. Preserve
# the complete crossing interval and use its first offshore knot as a floor.
MAX_RUNOUT = 3.25
TARGET_RUNOUT = 2.0
MIN_TERMINAL_SEGMENT = .35
# Width and stage envelope of the surveyed Latium outlets.
MAX_WIDTH = 21.2
MIN_STAGE, MAX_STAGE = -.33, .43
VECTOR = struct.Struct('<3f')
FLOAT = struct.Struct('<f')
UINT = struct.Struct('<I')
FIELDS = {'p': VECTOR, 'i': VECTOR, 'o': VECTOR, 'w': FLOAT, 'u0': VECTOR}
DEFAULTS = {'i': (0., 0., 0.), 'o': (0., 0., 0.), 'w': (4.,), 'u0': (1., 1., 1.)}
AREA = ('GameSessionManager', 'AreaManagerData', '1')


def heightmap(render):
    fields = {name: raw for _, name, raw, scope in attributes(render)
              if scope and scope[-1] == 'CoarseHeightMap'}
    shape = tuple(UINT.unpack(fields[axis])[0] for axis in ('height', 'width'))
    return np.frombuffer(fields['map'], '<i2').reshape(shape).astype('f4') / 256


def area_docs(game):
    for index, name, raw, scope in attributes(game):
        if name == 'Data' and scope == AREA:
            yield index, db.parse(raw)


def objects(doc):
    """Yield the anonymous ID-bearing object record and its component indices."""
    stack = []
    for index, (kind, tag, raw) in enumerate(doc.nodes):
        if kind == 'close':
            start, group, components, fields = stack.pop()
            if group is None and 'ID' in fields and 'Position' in fields:
                yield start, index + 1, components, fields
        elif kind == 'open':
            name = doc.tags.get(tag)
            if stack and name is not None:
                stack[-1][2][name] = index
            stack.append((index, name, {}, {}))
        elif stack:
            stack[-1][3][doc.attrs.get(tag)] = index


@dataclass
class River:
    object_start: int
    start: int
    end: int
    component: int
    flag_index: int | None
    flags: int
    rows: list
    curve: Curve


def read_river(doc, obj):
    object_start, _, components, _ = obj
    river = components['River']
    path = components['BezierPath']
    start = next(index for index in range(path + 1, doc.matching_close(path))
                 if doc.nodes[index][:2] == ('open', doc.tag_id('BezierCurve')))
    end = doc.matching_close(start)
    flag_index = next((index for index in range(river + 1, doc.matching_close(river))
                       if doc.nodes[index][0] == 'attr'
                       and doc.attrs.get(doc.nodes[index][1]) == 'RenderFlags'), None)
    flags = 3 if flag_index is None else UINT.unpack(doc.nodes[flag_index][2])[0]
    rows = []
    points = []
    index = start + 1
    while index < end:
        stop = doc.matching_close(index) + 1
        row = doc.nodes[index:stop]
        values = {name: FIELDS[name].unpack(raw) for kind, tag, raw in row
                  if kind == 'attr' and (name := doc.attrs.get(tag)) in FIELDS}
        if 'p' not in values:
            raise ValueError(f'river point without a position at node {index}')
        rows.append(row)
        points.append({**DEFAULTS, **values})
        index = stop
    if len(points) < 2:
        raise ValueError(f'river has fewer than two points at node {start}')
    data = {field: np.array([point[field] for point in points], dtype=float) for field in FIELDS}
    data['w'] = data['w'][:, 0]
    if any(not np.isfinite(values).all() for values in data.values()):
        raise ValueError(f'river contains non-finite fields at node {start}')
    return River(object_start, start, end, river, flag_index, flags, rows, Curve(**data))


def rivers(doc, records=None):
    return [read_river(doc, obj) for obj in (objects(doc) if records is None else records)
            if 'River' in obj[2]]


@dataclass
class Coast:
    height: np.ndarray
    closed: np.ndarray
    ocean: np.ndarray
    inland_distance: np.ndarray

    @classmethod
    def from_height(cls, height):
        land = height > 0
        water, _ = label(~land)
        edge = np.unique(np.concatenate((water[0], water[-1], water[:, 0], water[:, -1])))
        ocean = np.isin(water, edge[edge != 0]).astype('f4')
        # Bridge river cuts using the banks of the 0 m contour. Inland lakes
        # have no marine shoreline. Keep the unbridged height for evidence.
        dilated = distance_transform_edt(~land) <= 2 * BRIDGE_RADIUS
        closed = land | (distance_transform_edt(dilated) > 2 * BRIDGE_RADIUS)
        marine = (ocean != 0) & ~closed
        return cls(height, closed.astype('f4'), ocean,
                   (distance_transform_edt(~marine) / 2.).astype('f4'))


@dataclass
class Reach:
    p: np.ndarray
    w: np.ndarray
    params: np.ndarray
    station: np.ndarray
    shore: float | None
    terminal_floor: float
    state: str
    shore_method: str | None = None
    nearest_marine_tiles: float | None = None

    @property
    def runout(self):
        return None if self.shore is None else float(self.station[-1] - self.shore)


def reach(coast, curve):
    p, w, params = curve.dense()
    xz = p[:, [0, 2]]
    station = arc(xz)
    projected = sample(coast.closed, xz)
    wet = sample(coast.ocean, xz)
    floor = sample(coast.height, xz)
    exits = np.flatnonzero((projected[:-1] >= .5) & (projected[1:] < .5))
    shore = None
    state = 'inland'
    method = None
    inland = float(sample(coast.inland_distance, xz[-1:])[0])
    if len(exits) and projected[-1] < .5 and wet[-1] >= .5:
        k = exits[-1]
        u = (projected[k] - .5) / (projected[k] - projected[k + 1])
        shore = float(station[k] + u * (station[k + 1] - station[k]))
        state = 'mouth'
        method = 'spline crossing'
    elif projected[-1] >= .5 and wet[-1] >= .5 and abs(p[-1, 1]) <= .65:
        if inland <= 9:
            previous = np.searchsorted(station, max(0., station[-1] - 1.))
            along = xz[-1] - xz[previous]
            norm = np.linalg.norm(along)
            if norm > 1e-6:
                steps = np.arange(0., 12.25, .25)
                projected_ray = sample(coast.closed, xz[-1] + steps[:, None] * along / norm)
                crossings = np.flatnonzero(projected_ray < .5)
                if len(crossings):
                    i = crossings[0]
                    u = (projected_ray[i - 1] - .5) / (projected_ray[i - 1] - projected_ray[i])
                    shore = float(station[-1] + steps[i - 1] + u * .25)
                    method = 'terminal tangent projection'
            if shore is None:
                shore = float(station[-1] + inland)
                method = 'nearest bridged contour'
            state = 'tidal end inside shoreline'
    elif wet[-1] >= .5 and projected[-1] < .5:
        state = 'marine without a crossing'
    return Reach(p, w, params, station, shore, float(floor[-1]), state, method, inland)


def measurement(river, result):
    curve = river.curve
    return dict(state=result.state, end_xyz=curve.p[-1].tolist(), points=len(curve.p),
                last_heights_m=curve.p[-4:, 1].tolist(), end_width=float(curve.w[-1]),
                terminal_floor_m=result.terminal_floor, offshore_tiles=result.runout,
                terminal_distance_to_open_sea_tiles=result.nearest_marine_tiles,
                shore_method=result.shore_method,
                shore_width=None if result.shore is None else float(
                    np.interp(result.shore, result.station, result.w)),
                flags=river.flags, flags_stored=river.flag_index is not None,
                end_fade=bool(river.flags & END_FADE))


@dataclass
class Fit:
    anchor: int
    curve: Curve
    crossing_fraction: float | None = None


def fit(river, result):
    """Preserve the inland reach, splitting a mixed terminal cubic only when needed."""
    if result.state != 'mouth' or result.runout <= MAX_RUNOUT:
        return None, 'in range'
    curve = river.curve
    knots = np.interp(np.arange(len(curve.p)), result.params, result.station)
    anchor = int(np.searchsorted(knots, result.shore + .02))
    desired = result.shore + TARGET_RUNOUT
    if anchor == len(knots) - 1 or knots[anchor] - result.shore > MAX_RUNOUT:
        # The target lies on the cubic spanning the shore. Its outgoing
        # handle is local to this interval. Subdivision retains exactly the
        # original prefix, including stage, width and flow along that curve.
        param = float(np.interp(desired, result.station, result.params))
        start = anchor - 1
        if not start < param < anchor:
            raise ValueError('offshore cut is outside the shoreline-crossing interval')
        return Fit(start, curve.prefix(param), param - start), 'trimmed'
    if desired - knots[anchor] < MIN_TERMINAL_SEGMENT:
        trimmed = curve.prefix(float(anchor))
    else:
        param = float(np.interp(desired, result.station, result.params))
        trimmed = curve.prefix(param)
        trimmed.w[-1] = min(trimmed.w[-1], MAX_WIDTH)
        trimmed.p[-1, 1] = np.clip(trimmed.p[-1, 1], MIN_STAGE, MAX_STAGE)
    return Fit(anchor, trimmed), 'trimmed'


@dataclass(frozen=True)
class Edit:
    start: int
    stop: int
    nodes: list


def edit_nodes(doc, edits):
    original = list(doc.nodes)
    untouched_old = []
    untouched_new = []
    offset = 0
    last = 0
    edits = sorted(edits, key=lambda a: a.start)
    for edit in edits:
        if not last <= edit.start <= edit.stop <= len(original):
            raise ValueError('overlapping or invalid FileDB edits')
        untouched_old.extend(original[last:edit.start])
        untouched_new.append((last + offset, edit.start + offset))
        offset += len(edit.nodes) - (edit.stop - edit.start)
        last = edit.stop
    untouched_old.extend(original[last:])
    untouched_new.append((last + offset, len(original) + offset))
    for edit in reversed(edits):
        doc.nodes[edit.start:edit.stop] = edit.nodes
    actual = [node for start, stop in untouched_new for node in doc.nodes[start:stop]]
    if untouched_old != actual:
        raise ValueError('FileDB changed outside edited spans')
    check = sha256()
    for kind, tag, raw in actual:
        check.update(struct.pack('<cII', kind[0].encode('ascii'), tag, len(raw)))
        check.update(raw)
    return {'preserved_nodes': len(actual), 'preserved_sha256': check.hexdigest()}


def row_with(doc, row, fields):
    output = list(row)
    for name, value in fields.items():
        codec = FIELDS[name]
        payload = codec.pack(value) if name == 'w' else codec.pack(*value)
        tag = doc.attr_id(name)
        for i, node in enumerate(output):
            if node[:2] == ('attr', tag):
                output[i] = ('attr', tag, payload)
                break
        else:
            output.insert(-1, ('attr', tag, payload))
    return output


def fit_edits(doc, river, fitted):
    curve = fitted.curve
    anchor = fitted.anchor
    rows = river.rows[:len(curve.p)]
    replacement = []
    for i, row in enumerate(rows):
        if i < len(rows) - 2 or (len(rows) == anchor + 1 and i <= anchor):
            replacement.append(row)
        elif i == len(rows) - 1:
            replacement.append(row_with(doc, row, {name: getattr(curve, name)[i] for name in FIELDS}))
        else:
            replacement.append(row_with(doc, row, {'o': curve.o[i]}))
    if replacement[:anchor] != river.rows[:anchor]:
        raise ValueError('upstream control rows changed')
    before_anchor = river.rows[anchor]
    after_anchor = replacement[anchor]
    out_tag = doc.attr_id('o')
    protected = lambda row: [node for node in row if node[:2] != ('attr', out_tag)]
    if protected(before_anchor) != protected(after_anchor):
        raise ValueError('shoreline crossing endpoint changed')
    start = river.start + 1 + sum(map(len, river.rows[:anchor]))
    edits = [Edit(start, river.end, [node for row in replacement[anchor:] for node in row])]
    if not river.flags & END_FADE:
        index = river.flag_index
        edits.append(Edit(index, index + 1, [('attr', doc.attr_id('RenderFlags'),
                                             UINT.pack(river.flags | END_FADE))]))
    return edits


def render_props(render):
    names = [raw.decode('utf-16-le').replace('\\', '/') for _, name, raw, scope in attributes(render)
             if name == '32768' and scope == ('PropGrid', 'FileNames')]
    parent = next((i for i, (kind, tag, _) in enumerate(render.nodes)
                   if kind == 'open' and render.tags.get(tag) == 'Instances'), None)
    if parent is None:
        return
    index = parent + 1
    end = render.matching_close(parent)
    while index < end:
        stop = render.matching_close(index) + 1
        fields = {render.attrs.get(tag): raw for kind, tag, raw in render.nodes[index:stop]
                  if kind == 'attr'}
        if 'Index' in fields and 'Position' in fields:
            yield index, stop, names[UINT.unpack(fields['Index'])[0]], VECTOR.unpack(fields['Position'])
        index = stop


def stranding(coast, retired, before, fitted):
    """Return pivots in the removed ribbon footprint and in connected open sea."""
    positions = np.asarray([row[-1] for row in retired], dtype=float)
    hit = np.zeros(len(positions), dtype=bool)
    if not len(positions):
        return hit
    keep = before.station >= before.shore - 2
    tail = before.p[keep]
    widths = before.w[keep]
    margin = max(widths) / 2 + 1
    xz = positions[:, [0, 2]]
    nearby = ((xz >= tail[:, [0, 2]].min(axis=0) - margin)
              & (xz <= tail[:, [0, 2]].max(axis=0) + margin)).all(axis=1)
    ii = np.flatnonzero(nearby)
    pts = xz[ii]
    offshore = ((sample(coast.ocean, pts) >= .5) & (sample(coast.closed, pts) < .5)
                & (sample(coast.height, pts) < 0))
    ii = ii[offshore]
    pts = xz[ii]
    if len(pts):
        p_after, w_after, _ = fitted.curve.dense()
        # Skip the long inland reach while retaining a generous guard against
        # a rapidly meandering terminal segment and its inner bank.
        tail_after = arc(p_after[:, [0, 2]])
        short = tail_after >= tail_after[-1] - (margin * 2 + 4)
        removed = np.isfinite(surface_at(pts, tail, widths))
        retained = np.isfinite(surface_at(pts, p_after[short], w_after[short]))
        hit[ii] = removed & ~retained
    return hit


def survey(game, coast):
    """Return each original river's control records and measured terminal reach."""
    return [(river, reach(coast, river.curve)) for _, doc in area_docs(game) for river in rivers(doc)]


def patch(game, render, coast=None):
    """Apply M3 to an export. All writes are terminal records and stranded render props."""
    docs = [(index, doc, rivers(doc)) for index, doc in area_docs(game)]
    if not any(records for _, _, records in docs):
        return {'rivers': [], 'removed_props': [], 'proof': {}}
    if coast is None:
        coast = Coast.from_height(heightmap(render))
    audit = []
    proof = {'areas': []}
    removed = {}
    props = None
    outer_edits = []
    for index, doc, records in docs:
        edits = []
        for river in records:
            measured = reach(coast, river.curve)
            fitted, status = fit(river, measured)
            entry = {'river': len(audit), 'status': status, 'before': measurement(river, measured)}
            audit.append(entry)
            if fitted is None:
                continue
            edits.extend(fit_edits(doc, river, fitted))
            if props is None:
                props = list(render_props(render))
            for hit in np.flatnonzero(stranding(coast, props, measured, fitted)):
                start, stop, name, xyz = props[hit]
                removed[start] = (stop, name, xyz, entry['river'])
            entry['preserved_upstream_rows'] = fitted.anchor
            entry['preserved_crossing_endpoint'] = fitted.crossing_fraction is None
            if fitted.crossing_fraction is not None:
                entry['crossing_split_fraction'] = fitted.crossing_fraction
        if edits:
            before = game.nodes[index][2]
            if db.build(doc) != before:
                raise ValueError('original area has a noncanonical FileDB encoding')
            proof['areas'].append(edit_nodes(doc, edits))
            payload = db.build(doc)
            k, t, size = game.nodes[index - 1]
            if k != 'attr' or size != UINT.pack(len(before)):
                raise ValueError('missing stored area length')
            outer_edits.append(Edit(index - 1, index + 1, [
                (k, t, UINT.pack(len(payload))), game.nodes[index][:2] + (payload,)
            ]))
    if outer_edits:
        proof['game'] = edit_nodes(game, outer_edits)
        disk_records = (river for _, doc in area_docs(game) for river in rivers(doc))
        for entry, river in zip(audit, disk_records, strict=True):
            if entry['status'] != 'trimmed':
                continue
            after = reach(coast, river.curve)
            if after.state != 'mouth' or not 0 < after.runout <= MAX_RUNOUT + .01:
                raise ValueError(f'cap read-back outside the allowed offshore range: {after.runout}')
            if not river.flags & END_FADE:
                raise ValueError('cap read-back has no end fade')
            entry['after'] = measurement(river, after)
    if removed:
        proof['render'] = edit_nodes(render, [Edit(start, stop, []) for start, (stop, _, _, _) in removed.items()])
    return {'rivers': audit,
            'removed_props': [{'asset': name, 'xyz': xyz, 'river': river}
                              for _, name, xyz, river in removed.values()],
            'proof': proof}
