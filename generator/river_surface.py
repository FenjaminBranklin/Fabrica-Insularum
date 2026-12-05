"""Fit the exported river surface to spring basins and the final sea coast."""

import struct
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates


STEP = .25
SEA_TOLERANCE = .04
# Radius chosen to bridge narrow tidal channels while retaining the shape of the bay.
COAST_RADIUS = 9.
# 3.1 tiles on 33 original Latium outlets, rounded up to one sample interval.
MOUTH_LIMIT = 3.25


def sample(h, xz):
    return map_coordinates(h, [2 * xz[..., 1], 2 * xz[..., 0]],
                           order=1, mode='nearest')


def unit(v):
    return v / max(np.linalg.norm(v), 1e-10)


def arc(xz):
    return np.r_[0., np.linalg.norm(np.diff(xz, axis=0), axis=1).cumsum()]


def cubic(a, b, c, d, t):
    ab = a + t * (b - a)
    bc = b + t * (c - b)
    cd = c + t * (d - c)
    abc = ab + t * (bc - ab)
    bcd = bc + t * (cd - bc)
    return abc + t * (bcd - abc), ab, abc


@dataclass
class Curve:
    p: np.ndarray
    i: np.ndarray
    o: np.ndarray
    w: np.ndarray
    u0: np.ndarray

    def control(self, k):
        return self.p[k], self.p[k] + self.o[k], self.p[k+1] + self.i[k+1], self.p[k+1]

    def dense(self):
        """Sample the Bezier and retain the segment parameter for exact endpoint trimming."""
        xyz, width, params = [], [], []
        for k in range(len(self.p) - 1):
            a, b, c, d = self.control(k)
            reach = np.linalg.norm(np.diff([a, b, c, d], axis=0)[:, [0, 2]], axis=1).sum()
            t = np.linspace(0, 1, max(2, int(np.ceil(reach / STEP))), endpoint=False)
            xyz.append(cubic(a, b, c, d, t[:, None])[0])
            width.append(self.w[k] + t * (self.w[k+1] - self.w[k]))
            params.append(k + t)
        p = np.concatenate([*xyz, self.p[-1:]])
        w = np.concatenate([*width, self.w[-1:]])
        t = np.concatenate([*params, [len(self.p) - 1.]])
        return p, w, t

    def prefix(self, param):
        """Keep the upstream part of a cubic using De Casteljau subdivision."""
        k = min(int(param), len(self.p) - 2)
        t = param - k
        if t < 1e-7:
            return Curve(*(v[:k+1].copy() for v in (self.p, self.i, self.o, self.w, self.u0)))
        p, ab, abc = cubic(*self.control(k), t)
        result = Curve(np.vstack([self.p[:k+1], p]),
                       np.vstack([self.i[:k+1], abc - p]),
                       np.vstack([self.o[:k+1], np.zeros(3)]),
                       np.r_[self.w[:k+1], (1-t)*self.w[k] + t*self.w[k+1]],
                       np.vstack([self.u0[:k+1], (1-t)*self.u0[k] + t*self.u0[k+1]]))
        result.o[k] = ab - self.p[k]
        return result


def strip(p, w):
    """Return left and right vertices of each sampled cross section. End caps are flat."""
    xz = p[:, [0, 2]]
    direction = np.gradient(xz, axis=0)
    normal = direction[:, ::-1] * [-1, 1]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
    return xz - normal*w[:, None]/2, xz + normal*w[:, None]/2, normal


def surface_at(points, p, w):
    """Water height at each test point. Rasterize the two triangles of each strip section."""
    left, right, _ = strip(p, w)
    water = np.full(len(points), -np.inf)
    for k in range(len(p)-1):
        corners = np.array([left[k], right[k], left[k+1], right[k+1]])
        near = np.flatnonzero(((points >= corners.min(0)) & (points <= corners.max(0))).all(1))
        if not len(near):
            continue
        for ids, y in (((0, 1, 2), [p[k, 1], p[k, 1], p[k+1, 1]]),
                       ((1, 2, 3), [p[k, 1], p[k+1, 1], p[k+1, 1]])):
            a, b, c = corners[list(ids)]
            transform = np.column_stack([b-a, c-a])
            if abs(np.linalg.det(transform)) < 1e-9:
                continue
            u, v = ((points[near]-a) @ np.linalg.inv(transform).T).T
            hit = (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1.+1e-8)
            water[near[hit]] = np.maximum(water[near[hit]],
                                         y[0] + u[hit]*(y[1]-y[0]) + v[hit]*(y[2]-y[0]))
    return water


@dataclass
class Basin:
    xz: np.ndarray
    s: np.ndarray
    t: np.ndarray
    floor: np.ndarray
    mask: np.ndarray
    covered: np.ndarray
    origin: np.ndarray
    direction: np.ndarray
    cross: np.ndarray
    level: float

    def summary(self):
        return dict(basin_tiles=round(float(self.mask.sum()*STEP**2), 3),
                    covered_tiles=round(float((self.mask & self.covered).sum()*STEP**2), 3),
                    uncovered_tiles=round(float((self.mask & ~self.covered).sum()*STEP**2), 3))


def spring_basin(h, curve, anchor=None):
    """Flood-fill the source head at its water level, uphill of the waterfall lip.

    Keep the survey frame fixed when comparing a repaired curve with its input.
    A narrow channel or an open hillside without a closed uphill rim is not a lake.
    """
    p, w, _ = curve.dense()
    if anchor is None:
        j = min(3, len(p)-1)
        origin = p[0, [0, 2]]
        direction = unit(p[j, [0, 2]] - origin)
        size = float(np.clip(w[0]/2+5, 9, 20))
        if p[0, 1] <= .5 or w[0] < 6:
            return None
        route = arc(p[:, [0, 2]])
        drop = np.flatnonzero(p[:, 1] < p[0, 1] - .35)
        lip = min(1., route[drop[0]] if len(drop) else 1.)
        s = np.arange(-size, lip+STEP/2, STEP)
        t = np.arange(-size, size+STEP/2, STEP)
        cross = direction[::-1] * [-1, 1]
        xz = origin + s[:, None, None]*direction + t[None, :, None]*cross
        floor = sample(h, xz)
        level = p[0, 1]
        # A pasted donor basin can drain into lower terrain through a break
        # in its outer bank. Limit the survey to the source bowl, defined by
        # the same upstream head-width cap as module_m1.water_body().
        radius = w[0]/2+1.
        local = np.hypot(np.minimum(s[:, None], 0), t[None, :]) <= radius
        labels, _ = label(local & (floor <= level-SEA_TOLERANCE))
        seeds = labels[(abs(s[:, None]) < 1.5) & (abs(t[None, :]) < 2.)]
        seeds = seeds[seeds != 0]
        if not len(seeds):
            return None
        mask = labels == np.bincount(seeds).argmax()
        if mask.sum()*STEP**2 < 10.:
            return None
        if not (mask & (s[:, None] < -1.)).any():
            return None
    else:
        xz, s, t, floor, mask = anchor.xz, anchor.s, anchor.t, anchor.floor, anchor.mask
        origin, direction, cross, level = anchor.origin, anchor.direction, anchor.cross, anchor.level
    head_end = min(len(p), int(np.searchsorted(arc(p[:, [0, 2]]), 2*(s[-1]-s[0])+4))+1)
    water = np.full(mask.shape, -np.inf)
    water[mask] = surface_at(xz[mask], p[:head_end], w[:head_end])
    return Basin(xz, s, t, floor, mask, water >= floor + .005, origin, direction, cross, level)


def extend_spring(curve, basin, margin):
    """Extend and widen the head at the measured stage. Put the new cap inside the uphill bank."""
    # Start slightly into the rim, so the water is clipped by rising land.
    rows = np.flatnonzero(basin.mask.any(1))
    start = basin.s[rows[0]] - margin
    positions = np.arange(start, -.1, .75)
    if not len(positions):
        positions = np.array([-.75])
    widths = []
    centers = []
    for pos in positions:
        band = abs(basin.s - pos) <= .9
        cols = np.flatnonzero(basin.mask[band].any(0))
        if not len(cols):
            cols = np.flatnonzero(basin.mask[rows[0]])
        lo, hi = basin.t[cols[[0, -1]]]
        # Keep the transition centered on the unmodified waterfall.
        center = 0.
        centers.append(center)
        widths.append(2*max(abs(lo-center), abs(hi-center)) + 2*margin)
    xz = basin.origin + positions[:, None]*basin.direction + np.asarray(centers)[:, None]*basin.cross
    points = np.column_stack([xz[:, 0], np.full(len(xz), basin.level), xz[:, 1]])
    widths = np.r_[widths, curve.w].astype(float)
    p = np.vstack([points, curve.p])
    i = np.vstack([np.zeros_like(points), curve.i])
    o = np.vstack([np.zeros_like(points), curve.o])
    u0 = np.vstack([np.tile(curve.u0[0], (len(points), 1)), curve.u0])
    j = len(points)
    d = (p[1:j+1] - p[:j])/3
    o[:j] = d
    i[1:j+1] = -d
    # Widen only the near-level basin section. The downstream slope and waterfall remain native.
    st = arc(curve.p[:, [0, 2]])
    for k in np.flatnonzero((st <= basin.s[-1]+1.) & (curve.p[:, 1] >= basin.level-.35)):
        cols = np.flatnonzero(basin.mask[abs(basin.s-st[k]) < 1.75].any(0))
        if len(cols):
            widths[j+k] = max(widths[j+k], 2*np.abs(basin.t[cols]).max()+2*margin)
    return Curve(p, i, o, widths, u0)


def mouth(h, curve, coast_data):
    """Measure the last reach beyond the shoreline with narrow river cuts bridged.

    Using the last bank alongside the curve alone misses ribbons that run along
    the outside of a sloped headland. Close the land shoreline first, then take
    the last transition of the actual spline from it into open water.
    """
    sea_distance, coast = coast_data
    p, w, params = curve.dense()
    xz = p[:, [0, 2]]
    if sample(h, xz[-1:])[0] > -.2 and sample(sea_distance, xz[-1:])[0] > 6.:
        return None
    land = np.flatnonzero(sample(coast, xz) > .5)
    if not len(land):
        return None
    last = land[-1]
    station = arc(xz)
    upstream = (station >= station[last]-45) & (station <= station[last]-18)
    base = float(np.median(w[upstream] if upstream.any() else w))
    return dict(p=p, w=w, params=params, station=station, coast=last, base=base,
                overhang_tiles=float(station[-1]-station[last]),
                end_width=float(w[-1]), flare=float(w[-1]/max(.1, base)))


def fit_mouth(h, curve, coast_data, limit):
    detail = mouth(h, curve, coast_data)
    if detail is None or detail['overhang_tiles'] <= limit:
        return curve
    k = detail['coast']
    if k < 2:
        return curve
    result = curve.prefix(detail['params'][k])
    if len(result.p) < 2:
        return curve
    # Broaden the final reach using the measured approach width, and merge its stage into the sea.
    st = arc(result.p[:, [0, 2]])
    ramp = np.clip(1.-(st[-1]-st)/12., 0, 1)**2
    end = max(float(result.w[-1]), min(21., max(8.3, 1.8*detail['base'])))
    result.w = np.maximum(result.w, result.w*(1-ramp)+end*ramp)
    result.p[:, 1] = result.p[:, 1]*(1-ramp) - SEA_TOLERANCE*ramp
    result.o[-1] = 0.
    result.i[-1, 1] = 0.
    return result


def coast_surface(h):
    outer = distance_transform_edt(h <= 0)/2.
    closed = distance_transform_edt(outer <= COAST_RADIUS)/2. > COAST_RADIUS
    return distance_transform_edt(h > -1.)/2., closed.astype('f4')


def hold_head(curve, station, level):
    """Insert a control point `station` tiles down the spline and keep the water flat at `level` up to it.

    De Casteljau split of the cubic, so the horizontal path is unchanged.  The drop of the first segment
    starts at the inserted point instead of at the head (the waterfall moves to the lip of the bowl).
    """
    p, _, params = curve.dense()
    st = arc(p[:, [0, 2]])
    if station >= st[-1]:
        return None
    param = float(np.interp(station, st, params))
    k = min(int(param), len(curve.p) - 2)
    t = param - k
    if t < 1e-6 or t > 1 - 1e-6:
        return None
    a, b, c, d = curve.control(k)
    ab, bc, cd = a + t*(b-a), b + t*(c-b), c + t*(d-c)
    abc, bcd = ab + t*(bc-ab), bc + t*(cd-bc)
    m = abc + t*(bcd-abc)
    P = np.vstack([curve.p[:k+1], m, curve.p[k+1:]])
    I = np.vstack([curve.i[:k+1], abc-m, curve.i[k+1:]])
    O = np.vstack([curve.o[:k+1], bcd-m, curve.o[k+1:]])
    O[k] = ab - curve.p[k]
    I[k+2] = cd - curve.p[k+1]
    W = np.r_[curve.w[:k+1], (1-t)*curve.w[k] + t*curve.w[k+1], curve.w[k+1:]]
    U = np.vstack([curve.u0[:k+1], (1-t)*curve.u0[k] + t*curve.u0[k+1], curve.u0[k+1:]])
    P[:k+2, 1] = np.maximum(P[:k+2, 1], level)
    I[:k+2, 1] = 0.
    O[:k+2, 1] = 0.
    return Curve(P, I, O, W.astype(float), U)


def fit_rivers(h, curves, mouth_limit=MOUTH_LIMIT):
    """Return changed curves and the independent before/after survey anchors."""
    coast = coast_surface(h)
    result = {}
    for j, curve in enumerate(curves):
        pool = spring_basin(h, curve)
        fitted = curve
        if pool is not None and (pool.mask & ~pool.covered).any():
            missing = (pool.mask & ~pool.covered).sum()
            for margin in (.5, .85, 1.25, 1.75, 2.5):
                candidate = extend_spring(curve, pool, margin)
                new = spring_basin(h, candidate, pool)
                remaining = (new.mask & ~new.covered).sum()
                if remaining < missing:
                    fitted, missing = candidate, remaining
                if missing == 0:
                    break
            if missing:
                # Fallback (d18debd scan): the bowl floor reaches the lip, but the head segment already drops there.
                # Hold the stage to just past the lip, then widen as above.  Only used when the plain fit leaves
                # floor uncovered, so every island the plain fit repairs keeps its result byte for byte.
                for hold in (pool.s[-1] + STEP, pool.s[-1] + 2*STEP, pool.s[-1] + 1.):
                    held = hold_head(curve, hold, pool.level)
                    if held is None:
                        continue
                    for margin in (.5, .85, 1.25, 1.75, 2.5):
                        candidate = extend_spring(held, pool, margin)
                        new = spring_basin(h, candidate, pool)
                        remaining = (new.mask & ~new.covered).sum()
                        if remaining < missing:
                            fitted, missing = candidate, remaining
                        if missing == 0:
                            break
                    if missing == 0:
                        break
        fitted = fit_mouth(h, fitted, coast, mouth_limit)
        if fitted is not curve:
            result[j] = fitted
    return result


def _read_inner(game):
    from native_io import attributes, db

    return [(i, db.parse(b)) for i, n, b, s in attributes(game)
            if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]


def _curve_records(doc):
    for index, (kind, tag, _) in enumerate(doc.nodes):
        if kind != 'open' or doc.tags.get(tag) != 'BezierCurve':
            continue
        end = doc.matching_close(index)
        fields = {name: [] for name in ('p', 'i', 'o', 'w', 'u0')}
        for kind, tag, data in doc.nodes[index+1:end]:
            name = doc.attrs.get(tag)
            if kind == 'attr' and name in fields:
                values = struct.unpack('<f' if name == 'w' else '<3f', data)
                fields[name].append(values[0] if name == 'w' else values)
        if fields['w']:
            if len(fields['p']) < 2 or any(len(v) != len(fields['p']) for v in fields.values()):
                raise ValueError('incomplete river Bezier')
            yield index, end, Curve(*(np.asarray(fields[k], dtype=float) for k in fields))


def read_rivers(game):
    return [curve for _, doc in _read_inner(game) for _, _, curve in _curve_records(doc)]


def repair_game(game, h, mouth_limit=MOUTH_LIMIT):
    """Change only width-bearing river splines and their path bounds."""
    from native_io import db, replace

    changed = []
    offset = 0
    for index, doc in _read_inner(game):
        size, rows = _repair_document(game, index, doc, h, mouth_limit)
        changed.extend(offset+j for j in rows)
        offset += size
    return changed


def _repair_document(game, index, doc, h, mouth_limit):
    from native_io import db, replace

    records = list(_curve_records(doc))
    replacements = fit_rivers(h, [row[2] for row in records], mouth_limit)
    for j, curve in reversed(list(replacements.items())):
        start, end, _ = records[j]
        group = doc.nodes[start+1:doc.matching_close(start+1)+1]
        nodes = []
        for values in zip(curve.p, curve.i, curve.o, curve.w, curve.u0):
            nodes.append(group[0])
            for name, value in zip(('p', 'i', 'o', 'w', 'u0'), values):
                data = struct.pack('<f', value) if name == 'w' else struct.pack('<3f', *value)
                nodes.append(('attr', doc.attr_id(name), data))
            nodes.append(group[-1])
        doc.nodes[start+1:end] = nodes
        path = start-1
        while doc.nodes[path][:2] != ('open', doc.tag_id('Path')):
            path -= 1
        for k in range(path+1, start):
            kind, tag, data = doc.nodes[k]
            name = doc.attrs.get(tag)
            if kind != 'attr' or name not in ('Minimum', 'Maximum'):
                continue
            original = np.asarray(struct.unpack('<3f', data))
            points = np.vstack([curve.p, curve.p+curve.i, curve.p+curve.o])
            delta = np.array([curve.w.max()/2, 0., curve.w.max()/2])
            bound = (np.minimum(original, points.min(0)-delta) if name == 'Minimum'
                     else np.maximum(original, points.max(0)+delta))
            doc.nodes[k] = ('attr', tag, struct.pack('<3f', *bound))
    if replacements:
        payload = db.build(doc)
        replace(game, index, payload)
        replace(game, index-1, struct.pack('<I', len(payload)))
    return len(records), sorted(replacements)
