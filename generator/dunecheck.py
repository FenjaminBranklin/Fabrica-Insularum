"""v1.9: beach vs dune vs cliff at the sea, OG islands against Sinus Viridis exports.

Sand tiles near the open sea: height, slope, buildable share.  Coast profile: for every shoreline
tile the ground height 2 / 4 / 6 tiles inland, classified as flat beach (< 1.5 m at 4 tiles),
cliff (> 4.5 m at 4 tiles) or 'ramp' (in between: the dune slopes the user rejected in 1.8).
    python dunecheck.py og:roman_island_extralarge_01 sv:1.8
"""
import sys

import numpy as np

import ogdata
from ogdata import sparse_decode
import coastcheck as C
import slotcheck
from scipy.ndimage import distance_transform_edt as edt, label, map_coordinates, gaussian_filter as gf


def area_of(spec, n):
    game, _ = slotcheck.load(spec)
    return sparse_decode(game, 'AreaIDs').reshape(n, n)


def measure(spec):
    s = C.R.load(spec)
    n = s.n
    hc = s.h[1::2, 1::2]
    sea = hc < 0
    lab, _ = label(sea)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sea = np.isin(lab, border[border > 0])
    d = edt(~sea)
    cov = C.coverage(s)
    gz, gx = np.gradient(s.h, .5)
    g = np.hypot(gz, gx)[1::2, 1::2]
    area = area_of(spec, n)
    sand = (cov[..., 1] > .5) & (hc > 0) & (d < 14) & ~s.river_grid
    res = dict(sand_tiles=int(sand.sum()))
    if sand.any():
        res.update(sand_h50=round(float(np.median(hc[sand])), 2), sand_h90=round(float(np.percentile(hc[sand], 90)), 2),
                   sand_slope50=round(float(np.median(g[sand])), 2), sand_slope90=round(float(np.percentile(g[sand], 90)), 2),
                   sand_steep=round(float((g[sand] > .2).mean()), 3), sand_high=round(float((hc[sand] > 1.8).mean()), 3),
                   sand_build=round(float((area[sand] == 8193).mean()), 3))
    # coast profile along the inward normal of the smoothed distance field
    shore = (d > 0) & (d <= 1.5) & ~binary_river(s)
    sm = gf(d, 2)
    vz, vx = np.gradient(sm)
    nrm = np.hypot(vz, vx)+1e-9
    zz, xx = np.nonzero(shore)
    prof = []
    for k in (2, 4, 6):
        Z = zz+.5+k*vz[zz, xx]/nrm[zz, xx]
        X = xx+.5+k*vx[zz, xx]/nrm[zz, xx]
        prof.append(map_coordinates(s.h, [2*Z, 2*X], order=1, mode='nearest'))
    h4 = prof[1]
    beach = h4 < 1.5
    cliff = h4 > 4.5
    ramp = ~beach & ~cliff
    sandy = cov[zz, xx, 1] > .5
    res.update(coast=len(zz), beach=round(float(beach.mean()), 3), cliff=round(float(cliff.mean()), 3),
               ramp=round(float(ramp.mean()), 3), sandy_ramp=round(float((ramp & sandy).mean()), 3),
               sandy_cliff=round(float((cliff & sandy).mean()), 3))
    return res, s


def binary_river(s):
    from scipy.ndimage import binary_dilation
    return binary_dilation(s.river_grid, iterations=6)


if __name__ == '__main__':
    for spec in sys.argv[1:]:
        print(spec, measure(spec)[0], flush=True)


def dune_share(spec):
    """Share of the coastal land (<= 6 tiles from the open sea) that is sand on a dune slope
    (0.25-1.2 m/tile): sand that is neither a flat beach nor a cliff face."""
    s = C.R.load(spec)
    hc = s.h[1::2, 1::2]
    sea = hc < 0
    lab, _ = label(sea)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sea = np.isin(lab, border[border > 0])
    d = edt(~sea)
    cov = C.coverage(s)
    gz, gx = np.gradient(s.h, .5)
    g = np.hypot(gz, gx)[1::2, 1::2]
    band = (d > 0) & (d <= 6) & (hc > 0) & ~binary_river(s)
    sand = cov[..., 1] > .5
    dune = band & sand & (g > .25) & (g < 1.2)
    flat = band & sand & (g <= .25) & (hc < 1.5)
    face = band & (g >= 1.2)
    return dict(dune=round(float(dune.sum()/band.sum()), 3), flat_beach=round(float(flat.sum()/band.sum()), 3),
                face=round(float(face.sum()/band.sum()), 3))
