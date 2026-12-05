"""M1: depth runout at the render footprint, sampled on the half-tile grid."""

import os
import struct

import numpy as np


DEEP = -16.0
RUNOUT = 24.0
COAST_KEEP = 6.0
COAST_BLEND = 13.0
RIVER_KEEP = 6.0
ENABLED = os.environ.get('M1_OFF') != '1'


def field(doc, name, scope):
    from native_io import attributes

    return next((i, b) for i, key, b, scopes in attributes(doc)
                if key == name and scopes[-1:] == (scope,))


def footprint(meta, size, dry_tiles=None):
    from native_io import attributes

    rect = next(struct.unpack('<4i', b) for _, key, b, _ in attributes(meta)
                if key == 'ActiveMapRect')
    dims = tuple(int.from_bytes(field(meta, axis, 'ActiveMapGrid')[1], 'little')
                 for axis in ('y', 'x'))
    if dims != (size // 8, size // 8):
        raise ValueError(f'active grid {dims} does not match island size {size}')
    _, raw = field(meta, 'bits', 'ActiveMapGrid')
    bits = np.unpackbits(np.frombuffer(raw, 'u1'), bitorder='little')
    rows, cols = dims
    packed = bits[:rows * cols].reshape(dims).astype(bool)
    stride = (cols + 31) // 32 * 32
    if stride > cols and len(bits) == rows * stride:
        aligned = bits.reshape(rows, stride)
        if not aligned[:, cols:].any():
            native = aligned[:, :cols].astype(bool)
            # OG aligns each row. B2 packs rows together and pads the end
            # of the blob. Dry coverage resolves a sparse ambiguous mask.
            if dry_tiles is None:
                return rect, native
            native_misses = (dry_tiles & ~active_tiles(size, rect, native)).sum()
            packed_misses = (dry_tiles & ~active_tiles(size, rect, packed)).sum()
            if native_misses <= packed_misses:
                return rect, native
    return rect, packed


def active_tiles(size, rect, bits):
    x0, z0, x1, z1 = rect
    if not (0 <= x0 < x1 <= size and 0 <= z0 < z1 <= size):
        raise ValueError(f'invalid active rectangle {rect} for {size}')
    active = np.zeros((size, size), dtype=bool)
    active[z0:z1, x0:x1] = True
    return active & bits.repeat(8, axis=0).repeat(8, axis=1)


def active_distance(active):
    """Distance at mesh vertices to the inactive area, including the native border."""
    from scipy.ndimage import distance_transform_edt

    cells = active.repeat(2, axis=0).repeat(2, axis=1)
    padded = np.pad(cells, 1)
    # A vertex on an edge touches at least one inactive half-tile.
    vertices = padded[:-1, :-1] & padded[1:, :-1] & padded[:-1, 1:] & padded[1:, 1:]
    return distance_transform_edt(vertices, sampling=0.5)


def sea_context(height):
    """Sea connects to the native border. Depth below zero in inland basins is excluded."""
    from scipy.ndimage import distance_transform_edt, label

    wet = height < 0
    groups, _ = label(wet)
    border = np.unique(np.concatenate((groups[0], groups[-1], groups[:, 0], groups[:, -1])))
    sea = wet & np.isin(groups, border[border != 0])
    return sea, distance_transform_edt(wet, sampling=0.5)


def smooth(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def eased_ramp(value):
    """Linear midsection and quadratic ends keep the shore buffer angle bounded."""
    t = np.clip(value, 0.0, 1.0)
    ease = 0.125
    low = np.maximum(ease - t, 0.0) ** 2 / (2 * ease)
    high = np.maximum(t - 1 + ease, 0.0) ** 2 / (2 * ease)
    return (t - ease / 2 + low - high) / (1 - ease)


def river_buffer(game, shape):
    """Protect RiverGrid and the full width of every stored river spline, including mouths."""
    from river_surface import Curve, _read_inner
    from scipy.ndimage import distance_transform_edt

    river = np.zeros(shape, dtype=bool)
    size = (shape[0] - 1) // 2
    _, raw = field(game, 'bits', 'RiverGrid')
    stride = len(raw) // size
    if len(raw) != stride * size or stride * 8 < size:
        raise ValueError('invalid RiverGrid stride')
    tiles = np.unpackbits(np.frombuffer(raw, 'u1').reshape(size, stride),
                         axis=1, bitorder='little')[:, :size]
    river[:-1, :-1] = tiles.repeat(2, axis=0).repeat(2, axis=1)
    river[-1] = river[-2]
    river[:, -1] = river[:, -2]
    for _, doc in _read_inner(game):
        for index, (kind, tag, _) in enumerate(doc.nodes):
            if kind != 'open' or doc.tags.get(tag) != 'BezierCurve':
                continue
            end = doc.matching_close(index)
            fields = {name: [] for name in ('p', 'i', 'o', 'w')}
            for kind, tag, data in doc.nodes[index + 1:end]:
                name = doc.attrs.get(tag)
                if kind == 'attr' and name in fields:
                    values = struct.unpack('<f' if name == 'w' else '<3f', data)
                    fields[name].append(values[0] if name == 'w' else values)
            count = len(fields['w'])
            if not count:
                continue
            if count < 2 or any(len(values) != count for values in fields.values()):
                raise ValueError('incomplete river spline')
            curve = Curve(*(np.asarray(values) for values in fields.values()), np.zeros(count))
            points, widths, _ = curve.dense()
            # Width is treated as a radius conservatively. Rasterize each radius
            # separately so a wide mouth cannot be hidden behind a narrow sample.
            centers = np.rint(points[:, [2, 0]] * 2).astype(int)
            radii = np.ceil(np.maximum(widths, 0) * 2 + 2).astype(int)
            for radius in np.unique(radii):
                samples = centers[radii == radius]
                for z, x in np.unique(samples, axis=0):
                    z0, z1 = max(0, z - radius), min(shape[0], z + radius + 1)
                    x0, x1 = max(0, x - radius), min(shape[1], x + radius + 1)
                    if z0 < z1 and x0 < x1:
                        dz, dx = np.ogrid[z0 - z:z1 - z, x0 - x:x1 - x]
                        river[z0:z1, x0:x1] |= dx * dx + dz * dz <= radius * radius
    if river.any():
        return distance_transform_edt(~river, sampling=0.5)
    return np.full(shape, np.inf, dtype=np.float32)


def taper(height, rect, bits, river_distance):
    """Lower open sea with a smooth depth cap. Coast, land and river beds stay fixed."""
    size = (height.shape[0] - 1) // 2
    active = active_tiles(size, rect, bits)
    distance = active_distance(active)
    sea, coast = sea_context(height)
    coast_weight = 1 - eased_ramp((coast - COAST_KEEP) / COAST_BLEND)
    river_weight = 1 - eased_ramp((river_distance - RIVER_KEEP) / COAST_BLEND)
    weight = np.maximum.reduce((smooth(distance / RUNOUT), coast_weight, river_weight))
    cap = DEEP * (1 - weight)
    return np.where(sea, np.minimum(height, cap), height)
