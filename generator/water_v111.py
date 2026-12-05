"""v1.11: rd3d WaterInfos like OG (the shallow turquoise shelf in the game).

Up to 1.10 bsv.bathymetry wrote 0x0000FFFF into every water cell of WaterInfos (256x256, 2 tiles per
cell) - byte 0 = 255 means 'deep' to the renderer, so the water looked deep right at the shore
(tester on 1.10: 'Wasser sofort tief'), whatever the real depth.  OG XL04: byte 0 rises with depth
(~11 at -1 m, 41 at -2 m, 89 at -3 m, 217 at -5 m, 255 from -8 m), byte 2 falls with depth (86 at -1 m,
0 from -5 m), byte 1/3 vary near the shore.  The table here is the per-byte median of all 12 OG roman
islands over (depth, distance to land) bins and is applied to our own depths.

T3 (spring lakes see-through in the game): river and pool cells stay LAND (0x0000FF00) in WaterInfos, and
WaterFlow is written like OG instead of the old constant 0x00FF8080.  OG measured over all 12 roman islands:
WaterFlow byte 2 is an 'open sea' factor - 0 on every land cell (all rivers and spring pools included), ~24
within 2 cells of the shore, 96..255 further out, 255 in deep water; bytes 0/1 are a flow vector, 0x7F/0x7F
on land.  bsv.bathymetry wrote byte 2 = 255 everywhere and the STREAM code (byte 2 = 255) under every river
ribbon, which OG never does (STREAM sits on dry shore/upland cells, <= 8 % of them near a river).  So every
generated river and spring lake sat on 'deep open sea' and was drawn as opaque sea water without a bed.
"""
import math

import numpy as np
import ogdata
from native_io import db, attributes, replace
from scipy.ndimage import distance_transform_edt as edt, map_coordinates

DEPTH = np.arange(0, 16.01, .25)
DIST = np.array([0, 1, 2, 3, 5, 8, 1e9])          # cells (2 tiles) to the nearest land cell
LAND, STREAM = 0x0000FF00, 0x00FFFF00
FLOW_LAND = 0x00007F7F                             # OG WaterFlow of every land cell: no flow, open-sea factor 0


def _cells(h, n, w):
    z, x = (np.mgrid[:w, :w]+.5)*n/w
    return map_coordinates(h, [2*z, 2*x], order=1, mode='nearest')


def table(key='WaterInfos'):
    """Per-byte OG median of rd3d map `key` over (depth, distance to land) bins of the wet cells."""
    f = ogdata.CACHE/('waterinfos-table-v111.npy' if key == 'WaterInfos' else 'waterflow-table-t3.npy')
    if f.exists():
        return np.load(f)
    acc = [[[] for _ in range(len(DIST)-1)] for _ in range(len(DEPTH))]
    for name in ogdata.NAMES:
        r = db.parse((ogdata.DECODED/name/'rd3d.data').read_bytes())
        b = next(b for _, n, b, s in attributes(r) if n == 'map' and s[-1:] == (key,))
        a = np.frombuffer(b, '<u4'); w = math.isqrt(len(a)); a = a.reshape(w, w)
        I = ogdata.Island(name)
        hh = _cells(I.h, I.n, w)
        wet = hh <= 0
        dl = edt(wet)
        di = np.clip(np.searchsorted(DIST, dl, 'right')-1, 0, len(DIST)-2)
        de = np.clip(np.rint(-hh/.25).astype(int), 0, len(DEPTH)-1)
        for r_, c_ in zip(*np.nonzero(wet)):
            acc[de[r_, c_]][di[r_, c_]].append(a[r_, c_])
    T = np.zeros((len(DEPTH), len(DIST)-1, 4), np.uint8)
    for i in range(len(DEPTH)):
        for j in range(len(DIST)-1):
            v = np.array(acc[i][j], np.uint32)
            if len(v) < 5:                                 # sparse bin: borrow the depth row / deeper rows
                v = np.array(sum((acc[i][jj] for jj in range(len(DIST)-1)), []), np.uint32)
            if len(v) == 0:
                T[i, j] = T[i-1, j]
                continue
            T[i, j] = [np.median((v >> (8*k)) & 255) for k in range(4)]
    np.save(f, T)
    return T


def _coded(T, wet, hh):
    dl = edt(wet)
    di = np.clip(np.searchsorted(DIST, dl, 'right')-1, 0, len(DIST)-2)
    de = np.clip(np.rint(-hh/.25).astype(int), 0, len(DEPTH)-1)
    v = T[de, di].astype(np.uint32)
    return v[..., 0] | v[..., 1] << 8 | v[..., 2] << 16 | v[..., 3] << 24


def water_infos(render, h, dj, size):
    """Replace WaterInfos with OG-like depth coding; every land cell, rivers and spring pools included, is LAND
    like OG (T3: no STREAM code under the river ribbons any more; `dj` is kept for the call signature)."""
    T = table()
    for i, n, b, s in list(attributes(render)):
        if n != 'map' or s[-1:] != ('WaterInfos',):
            continue
        w = math.isqrt(len(b)//4)
        hh = _cells(h, size, w)
        wet = hh <= 0
        out = np.where(wet, _coded(T, wet, hh), LAND).astype('<u4')
        replace(render, i, out.tobytes())
        shallow = wet & (hh > -3)
        return dict(cells=int(wet.sum()), shallow_cells=int(shallow.sum()),
                    byte0_at_1m=int(T[4, 1, 0]), byte0_at_3m=int(T[12, 1, 0]), byte0_at_8m=int(T[32, 3, 0]))
    raise AssertionError('no WaterInfos')


def water_flow(render, h, size):
    """Replace WaterFlow (bsv.bathymetry: constant 0x00FF8080 = 'open deep sea' everywhere, also under every
    river and spring lake) with the OG coding: land 0x00007F7F, sea cells from the OG (depth, distance) table."""
    T = table('WaterFlow')
    for i, n, b, s in list(attributes(render)):
        if n != 'map' or s[-1:] != ('WaterFlow',):
            continue
        w = math.isqrt(len(b)//4)
        hh = _cells(h, size, w)
        wet = hh <= 0
        out = np.where(wet, _coded(T, wet, hh), FLOW_LAND).astype('<u4')
        replace(render, i, out.tobytes())
        b2 = (out >> 16) & 255
        return dict(cells=int(wet.sum()), land_open_sea=int((b2[~wet] > 0).sum()),
                    shore_b2=int(T[4, 0, 2]), deep_b2=int(T[32, 5, 2]))
    raise AssertionError('no WaterFlow')
