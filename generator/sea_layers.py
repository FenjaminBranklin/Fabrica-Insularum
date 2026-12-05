"""Write an offshore height change to the island's native terrain layers."""

from pathlib import Path
import struct
import zlib

import numpy as np

from sea_edge import field, smooth


# The deep, far-from-coast medians in the generator's OG water_v111 tables.
WATER_CODES = {'WaterInfos': (255, 255, 0, 0), 'WaterFlow': (127, 127, 255, 0)}


def quantize(height):
    return np.rint(height * 256).astype('<i2')


def update_water(render, old, new):
    from native_io import replace

    counts = {}
    for scope, code in WATER_CODES.items():
        index, blob = field(render, 'map', scope)
        width = int(np.sqrt(len(blob) / 4))
        stride, remainder = divmod(old.shape[0] - 1, width)
        if remainder or stride % 2:
            raise ValueError(f'{scope} cells do not align with the heightfield')
        centers = slice(stride // 2, None, stride)
        before, after = old[centers, centers], new[centers, centers]
        touched = after < before
        raster = np.frombuffer(blob, 'u1').reshape(width, width, 4).copy()
        weight = smooth((-after[touched].astype(float) / 256 - 3) / 4)[:, None]
        raster[touched] = np.rint(raster[touched] * (1 - weight) + np.asarray(code) * weight)
        output = raster.tobytes()
        if output != blob:
            replace(render, index, output)
        counts[scope] = int(touched.sum())
    return counts


def update_game_height(game, old, new):
    from native_io import replace

    changed = new != old
    index, blob = field(game, 'HeightMap', 'HeightMap')
    play = np.frombuffer(blob, '<i2').reshape(old.shape).copy()
    play[changed] = np.rint(new[changed] / 2).astype('<i2')
    replace(game, index, play.tobytes())
    return play


def update_documents(game, render, old, new):
    """Only gameplay heights, render heights, min bounds and marine raster cells."""
    from native_io import attributes, replace

    changed = new != old
    play = update_game_height(game, old, new)
    replace(render, field(render, 'map', 'CoarseHeightMap')[0], new.tobytes())
    counts = update_water(render, old, new)

    # Each MinY entry covers a square of terrain quads plus their shared vertices.
    cell_min = np.minimum.reduce((new[:-1, :-1], new[1:, :-1], new[:-1, 1:], new[1:, 1:]))
    cell_changed = (changed[:-1, :-1] | changed[1:, :-1] | changed[:-1, 1:] | changed[1:, 1:])
    for index, name, blob, scope in list(attributes(render)):
        if name != 'map' or scope[-1:] != ('MinYArray',):
            continue
        saved = np.frombuffer(blob, '<i2')
        side = int(np.sqrt(saved.size))
        width = cell_min.shape[0]
        stride = (width + side - 1) // side
        # 320- and 768-tile grids can have a partial cluster at coarse LODs.
        if width % side:
            stride = 1 << (stride - 1).bit_length()
        if side * side == saved.size and (width + stride - 1) // stride == side:
            pad = side * stride - width
            shape = (side, stride, side, stride)
            cells = np.pad(cell_min, (0, pad), constant_values=np.iinfo('<i2').max)
            bounds = np.floor(cells.reshape(shape).min((1, 3)) / 256).astype('<i2')
            update = np.pad(cell_changed, (0, pad)).reshape(shape).any((1, 3))
            values = saved.reshape(side, side).copy()
            values[update] = np.minimum(values[update], bounds[update])
        else:
            # Unknown padding layouts still have a conservative lower envelope,
            # as in the original generator's export_render.
            values = np.minimum(saved, np.floor(new.min() / 256)).astype('<i2')
        replace(render, index, values.tobytes())
    return play, counts


class Geometry:
    """Use the generator's CTT coordinates and TMC packed vertex layout."""

    def __init__(self, old, new):
        self.size = old.shape[0] // 2
        self.old = old
        self.new = new
        hit = old != new
        self.changed = np.pad(hit.cumsum(0, dtype='i4').cumsum(1, dtype='i4'), ((1, 0), (1, 0)))
        self.gz, self.gx = np.gradient(new / 256, 0.5)
        self.stats = dict(pages=0, meshes=0, empty_pages=0, page_error_m=0.0, mesh_error_m=0.0,
                          page_before_error_m=0.0, mesh_before_error_m=0.0)

    def touches(self, x, z, span, pad):
        """Check the closed sample rectangle, plus filtering and rounding margins."""
        high = self.new.shape[0]
        z0, x0 = max(0, z * span * 2 - pad), max(0, x * span * 2 - pad)
        z1 = min(high, (z + 1) * span * 2 + pad + 1)
        x1 = min(high, (x + 1) * span * 2 + pad + 1)
        if x1 <= x0 or z1 <= z0:
            return False
        a = self.changed
        return bool(a[z1, x1] - a[z0, x1] - a[z1, x0] + a[z0, x0])

    @staticmethod
    def sample(data, z, x):
        from scipy.ndimage import map_coordinates

        return map_coordinates(data, [z, x], output='f8', order=1, mode='nearest')

    def page(self, data, span, x, z):
        from native_io import db, replace

        grid = (np.arange(66) - 0.5) * span / 64
        zz, xx = np.meshgrid((z * span + grid) * 2, (x * span + grid) * 2, indexing='ij')
        before = self.sample(self.old, zz, xx)
        after = self.sample(self.new, zz, xx)
        hit = np.rint(before) != np.rint(after)
        if not hit.any():
            return None
        if not data:
            self.stats['empty_pages'] += 1
            return None
        raw = zlib.decompress(data[8:])
        if data[:4] != b'_CTT' or int.from_bytes(data[4:8], 'little') != len(raw):
            raise ValueError('invalid height page header')
        doc = db.parse(raw)
        index, blob = field(doc, 'map', 'Downsampled')
        samples = np.frombuffer(blob, '<u2').copy().reshape(66, 66)
        old_error = np.max(np.abs(samples[hit] - 32768.0 - before[hit])) / 256
        self.stats['page_before_error_m'] = max(self.stats['page_before_error_m'], float(old_error))
        samples[hit] = np.rint(after[hit] + 32768).astype('<u2')
        error = np.max(np.abs(samples[hit] - 32768.0 - after[hit])) / 256
        self.stats['page_error_m'] = max(self.stats['page_error_m'], float(error))
        replace(doc, index, samples.tobytes())
        raw = db.build(doc)
        self.stats['pages'] += 1
        return b'_CTT' + struct.pack('<I', len(raw)) + zlib.compress(raw, 3)

    def mesh(self, data):
        from native_io import attributes, db, replace

        doc = db.parse(data)
        edited = False
        for index, name, blob, _ in list(attributes(doc)):
            if name != 'Vertices' or not blob:
                continue
            vertices = np.frombuffer(blob, '<u2').reshape(-1, 8).copy()
            x, z = vertices[:, 0] / 16.0, vertices[:, 2] / 16.0
            before, after = self.sample(self.old, z, x), self.sample(self.new, z, x)
            hit = np.rint(before) != np.rint(after)
            if not hit.any():
                continue
            old_error = np.max(np.abs(vertices[hit, 1] - 32768.0 - before[hit])) / 256
            self.stats['mesh_before_error_m'] = max(self.stats['mesh_before_error_m'], float(old_error))
            vertices[hit, 1] = np.rint(after[hit] + 32768).astype('<u2')
            dx = self.sample(self.gx, z[hit], x[hit])
            dz = self.sample(self.gz, z[hit], x[hit])
            packed = vertices.view('u1').reshape(-1, 16)
            normal = np.column_stack((-dz, np.ones_like(dx), -dx))
            tangent = np.column_stack((np.zeros_like(dx), -dx, -np.ones_like(dx)))
            for offset, direction in ((8, normal), (12, tangent)):
                unit = direction / np.linalg.norm(direction, axis=1)[:, None]
                packed[hit, offset:offset + 3] = np.rint(127.5 * (1 + unit)).astype('u1')
            error = np.max(np.abs(vertices[hit, 1] - 32768.0 - after[hit])) / 256
            self.stats['mesh_error_m'] = max(self.stats['mesh_error_m'], float(error))
            replace(doc, index, vertices.tobytes())
            edited = True
        if edited:
            self.stats['meshes'] += 1
            return db.build(doc)
        return None

    def rewrite(self, paths, read, write):
        available = {'normalmaps': 0, 'meshes': 0}
        for path in paths:
            family, level, _ = path.parts
            x, z = map(int, path.stem.split('x'))
            lod = int(level)
            available[family] += 1
            if family == 'normalmaps':
                span = 16 * 2 ** lod
                result = self.page(read(path), span, x, z) if self.touches(x, z, span, span // 64 + 2) else None
            else:
                span = 32 * 2 ** lod
                # OG chunks can use the other order in the file name.
                hit = self.touches(x, z, span, 2) or self.touches(z, x, span, 2)
                result = self.mesh(read(path)) if hit else None
            if result is not None:
                write(path, result)
        if not all(available.values()):
            raise ValueError(f'incomplete terrain assets {available}')
        return self.stats


def geometry_paths(root):
    for folder, ext in (('normalmaps', '*.ctt'), ('meshes', '*.tmc')):
        yield from (path.relative_to(root) for path in sorted((root / folder).glob(f'[0-9]*/{ext}')))


def update_geometry(root, old, new):
    root = Path(root)
    geometry = Geometry(old, new)
    return geometry.rewrite(geometry_paths(root), lambda p: (root / p).read_bytes(),
                            lambda p, blob: (root / p).write_bytes(blob))


def taper_build(height, game, rect, bits):
    """Fresh builds encode the corrected mesh, pages, render and coastal water together."""
    from sea_edge import river_buffer, taper

    old = quantize(height)
    new = quantize(taper(height, rect, bits, river_buffer(game, height.shape)))
    changed = new != old
    if changed.any():
        update_game_height(game, old, new)
        height[changed] = new[changed] / 256
    return int(changed.sum())


def taper_continent(height, gameplay, game, render, meta, root):
    """The continent starts from composed OG assets, so update the affected layers in place."""
    from sea_edge import footprint, river_buffer, taper

    old = quantize(height)
    rect, bits = footprint(meta, height.shape[0] // 2, height[1::2, 1::2] > 0)
    new = quantize(taper(height, rect, bits, river_buffer(game, height.shape)))
    changed = new != old
    if not changed.any():
        return {'changed_vertices': 0}
    play, water = update_documents(game, render, old, new)
    geometry = update_geometry(root, old, new)
    height[changed] = new[changed] / 256
    gameplay[changed] = play[changed] / 128
    return {'changed_vertices': int(changed.sum()), 'geometry': geometry, 'water': water}
