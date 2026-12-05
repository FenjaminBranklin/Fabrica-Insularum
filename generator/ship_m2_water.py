"""Feather the saved marine depth raster of generated Latium islands."""

import os
import struct
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates

from native_io import attributes, db, replace
from sea_edge import active_tiles, field, sea_context, smooth


ENABLED = os.environ.get('M2_OFF') != '1'
SHORE_KEEP = 4.0
SHORE_BLEND = 5.0
SHORE_RUNOUT = 26.0
FOOTPRINT_BAND = 40.0
FOOTPRINT_BLEND = 14.0
NATIVE_BLEND_SCALE = .65
OUTLET_RUNOUT = 32.0
OPEN = 255
DEPTH_FULL = 5.2
# Upper quartile from 31 original Latium outlets, rounded and monotone.
OUTLET_PROFILE = PchipInterpolator(
    (0, 2, 4, 8, 12, 16, 20, 24, 28, OUTLET_RUNOUT),
    (14, 18, 23, 34, 56, 93, 162, 197, 233, OPEN),
)


@dataclass(frozen=True)
class Outlet:
    position: tuple
    direction: tuple
    width: float
    y: float
    flags: int


def _outlet(doc, path_index, river_index):
    """Read the river's last cross-section, including files with omitted handles or flow."""
    end = doc.matching_close(path_index)
    points = []
    for kind, tag, raw in doc.nodes[path_index + 1:end]:
        if kind != 'attr':
            continue
        name = doc.attrs.get(tag)
        if name == 'p' and len(raw) == 12:
            points.append([struct.unpack('<3f', raw), 4.0])
        elif name == 'w' and len(raw) == 4 and points:
            points[-1][1] = struct.unpack('<f', raw)[0]
    if len(points) < 2:
        return None
    xyz = np.asarray([point for point, _ in points], dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(points[-1][1]):
        return None
    pos = xyz[-1, [0, 2]]
    previous = xyz[:-1, [0, 2]]
    course = pos - previous
    length = np.linalg.norm(course, axis=1)
    upstream = np.flatnonzero(length > 0.5)
    if not len(upstream):
        return None
    direction = course[upstream[-1]] / length[upstream[-1]]
    end = doc.matching_close(river_index)
    stored = next((raw for kind, tag, raw in doc.nodes[river_index + 1:end]
                   if kind == 'attr' and doc.attrs.get(tag) == 'RenderFlags'), None)
    flags = 3 if stored is None else int.from_bytes(stored, 'little')
    return Outlet(tuple(pos), tuple(direction), points[-1][1], xyz[-1, 1], flags)


def river_ends(game):
    """Find each River and its own BezierPath in the same editor object."""
    for _, name, raw, scope in attributes(game):
        if name != 'Data' or scope != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(raw)
        parents = []
        paths = {}
        for index, (kind, tag, _) in enumerate(doc.nodes):
            if kind == 'close':
                paths.pop(parents.pop(), None)
            if kind != 'open':
                continue
            name = doc.tags.get(tag)
            if name == 'BezierPath':
                paths[parents[-1]] = index
            elif name == 'River' and parents[-1] in paths:
                outlet = _outlet(doc, paths[parents[-1]], index)
                if outlet is not None:
                    yield outlet
            parents.append(index)


def _at(a, x, z, step, order=1):
    row, col = (np.asarray(z) / step - .5), (np.asarray(x) / step - .5)
    coords = np.array([row, col])
    return map_coordinates(a, coords.reshape(2, -1), order=order, mode='nearest').reshape(row.shape)


def coastal_bounds(sea, coast, inside, step):
    """Allow the narrowest changes near the footprint and keep the original coast detail."""
    inside_distance = distance_transform_edt(np.pad(inside, 1), sampling=step)[1:-1, 1:-1]
    distance = np.maximum(coast - SHORE_KEEP, 0)
    index = np.arange(inside.shape[0])
    edge = step * np.minimum(index, index[::-1])
    # Original WaterInfos carries the shelf across ActiveMapGrid. Reach deep
    # water at the native texture border, where the depth raster actually ends.
    remaining = NATIVE_BLEND_SCALE * np.minimum(edge[:, None], edge[None, :])
    normal = distance / (SHORE_RUNOUT - SHORE_KEEP)
    by_edge = distance / np.maximum(distance + remaining, 1e-6)
    target = OPEN * smooth(np.maximum(normal, by_edge))
    weight = (smooth(distance / SHORE_BLEND)
              * smooth((FOOTPRINT_BAND - inside_distance) / FOOTPRINT_BLEND) * sea)
    slack = OPEN * (1 - weight)
    return tuple(np.rint(value).clip(0, OPEN).astype('u1') for value in (target - slack, target + slack))


def outlet_limits(depth, sea, h, inside, floor, coverage, step, outlets):
    """Carry the terminal shallows into the open-water side with a rounded falloff."""
    result = depth.copy()
    touched = []
    size = h.shape[0] // 2
    for outlet in outlets:
        x, z = outlet.position
        if not (0 <= x < size and 0 <= z < size and 0 < outlet.width <= 40):
            continue
        if not (-.5 <= outlet.y <= .6) or outlet.flags & 4:
            continue
        terminal_bed = h[round(2 * z), round(2 * x)]
        if not (-2.0 < terminal_bed <= 0) or not _at(sea, x, z, step, order=0):
            continue
        tx, tz = outlet.direction
        width = max(outlet.width, 4)
        radius = OUTLET_RUNOUT + width
        lo_x, hi_x = max(0, int((x-radius)/step)), min(depth.shape[1], int((x+radius)/step)+1)
        lo_z, hi_z = max(0, int((z-radius)/step)), min(depth.shape[0], int((z+radius)/step)+1)
        roi = np.s_[lo_z:hi_z, lo_x:hi_x]
        zz, xx = np.mgrid[lo_z:hi_z, lo_x:hi_x]
        dx, dz = (xx+.5)*step-x, (zz+.5)*step-z
        along = dx*tx + dz*tz
        across = np.abs(dx*tz - dz*tx)
        # Approximate OG near-shore coding anchored to the unchanged bed at the cap.
        station = np.clip(along, 0, OUTLET_RUNOUT)
        terminal = min(14, OPEN * (-terminal_bed / DEPTH_FULL)**1.5)
        profile = OUTLET_PROFILE(station)
        center = profile - (14-terminal)*(OPEN-profile)/(OPEN-14)
        sides = 1 - smooth((across - .35*width) / (.15*width + 6))
        upstream = smooth((along + 2*step) / (2*step))
        limit = OPEN - (OPEN-center)*sides*upstream*coverage[roi]
        prior = result[roi]
        limited = np.maximum(np.minimum(prior, np.rint(limit)), floor[roi])
        updated = np.where(sea[roi] & inside[roi], limited, prior).astype('u1')
        changed = int(np.count_nonzero(updated != prior))
        if changed:
            result[roi] = updated
            touched.append(dict(x=round(float(x), 2), z=round(float(z), 2), cells=changed, flags=outlet.flags))
    return result, touched


def feather(render, game, height, rect, bits, outlet_region=None):
    """Update only byte 0 of each selected WaterInfos pixel."""
    index, blob = field(render, 'map', 'WaterInfos')
    width = int.from_bytes(field(render, 'width', 'WaterInfos')[1], 'little')
    rows = int.from_bytes(field(render, 'height', 'WaterInfos')[1], 'little')
    size = height.shape[0] // 2
    if rows != width or height.shape != (2*size+1, 2*size+1) or size != 2*width:
        raise ValueError(f'WaterInfos raster {width} x {rows} does not match island {height.shape}')
    step = size // width
    native = np.frombuffer(blob, 'u1').reshape(rows, width, 4)
    old = native[..., 0]
    sea, coast = sea_context(height)
    sea, coast = sea[step::2*step, step::2*step], coast[step::2*step, step::2*step]
    inside = active_tiles(size, rect, bits)[step//2::step, step//2::step]
    coverage = np.ones(inside.shape)
    if outlet_region is not None:
        allowed = outlet_region[step//2::step, step//2::step]
        coverage = smooth(distance_transform_edt(allowed, sampling=step) / FOOTPRINT_BLEND)
    floor, ceiling = coastal_bounds(sea, coast, inside, step)
    coastal = np.clip(old, floor, ceiling)
    shallow, outlets = outlet_limits(coastal, sea, height, inside, floor, coverage, step, river_ends(game))
    changed = int(np.count_nonzero(shallow != old))
    if changed:
        updated = native.copy()
        updated[..., 0] = shallow
        replace(render, index, updated.tobytes())
    return dict(cells=changed, deeper=int((shallow > old).sum()), shallower=int((shallow < old).sum()),
                outlets=outlets)
