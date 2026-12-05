"""v1.7 shoreline rule: at the sea there is either a beach or a cliff - never meadow.

Beaches are only wanted in the four harbour bays (wide sand), elsewhere the terrain target already
makes a cliff coast; any soft (non-rock) ground still touching the open sea gets the narrow sand
strip the OG islands have at the foot of their cliffs.  Sand is written into the top material layer
at the material-id resolution (4 per tile) with a ragged, noise-modulated edge.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, label, map_coordinates

from island_v16 import N, smooth

SAND_A, SAND_B = 7, 11          # beach_04, beach_05
ROCK = (2, 4, 9, 10, 14, 15)    # cliff / rock limestone, roman cliff


def open_sea(h):
    sea = h < 0
    lab, _ = label(sea)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return np.isin(lab, border[border > 0])


def coverage(alpha, ids, mats):
    """Lerp-over coverage of a material set per quarter-tile cell (alpha sampled at [1::2, 1::2])."""
    a = alpha[1::2, 1::2]
    cov = np.zeros(ids.shape, np.float32)
    for k in range(6):
        A = ((a >> (5*k)) & 31).astype(np.float32)/31
        cov = cov*(1-A)+np.isin((ids >> (5*k)) & 31, mats)*A
    return cov


def _open(m, r):
    return edt(~(edt(m) > r)) <= r+.5


def tidy_shoreline(out, r=11):
    """v1.8: no knobs, spikes, notches or mini islands at the waterline (r in half tiles: features
    narrower than ~r tiles go).  Small capes are lowered below the sea, small notches filled up to a
    low shore, tiny islets that are not part of the layout removed; the river mouth is left alone."""
    h = out['h']
    L = h > 0
    opened = _open(L, r)
    closed = ~_open(~L, r)
    rd = out['river_dist']
    lab, n = label(L)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    main = lab == np.argmax(sz)
    near_islet = edt(~(L & ~main)) < 2*r+6                  # never bridge the strait to an islet
    cape = L & ~opened & (rd > 7)
    notch = ~L & closed & (rd > 7) & ~near_islet
    tiny = L & (sz[lab] < 160)                              # < 40 tiles of dry land
    h = np.where(cape | tiny, np.minimum(h, -.6), h)
    h = np.where(notch, np.maximum(h, .35), h)
    band = gf((cape | notch | tiny).astype(np.float32), 2.) > .02
    out['h'] = np.where(band & (rd > 7), gf(h, 1.), h)
    return dict(cape=int(cape.sum()), notch=int(notch.sum()), tiny=int(tiny.sum()))


def smooth_bays(out):
    """Clean crescent beaches: inside the harbour bays the shore band (-3..3.5 m) is relaxed towards a
    smooth surface, which removes the lagoons, spits and notches the OG beach patches brought along."""
    h = out['h']
    zz, xx = np.mgrid[:2*N+1, :2*N+1]*.5
    r = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in out['lay']['beaches']], 0)
    bay = 1-smooth((r-34)/20)
    band = smooth((3.5-np.abs(h-.25))/1.5)
    soft = gf(h, 5)
    rd = out['river_dist']
    b = bay*band*smooth((rd-6)/4)
    out['h'] = h*(1-b)+soft*b
    return float((b > .5).sum())/4


def shore(out, rng):
    h = out['h']
    Q, M = 4, 4*N
    sea = open_sea(h)                                         # (2N+1)^2, half-tile spacing
    ds = edt(~sea)*.5                                        # tiles to the open sea
    q = (np.arange(M)+.5)/2                                  # quarter cell centres in half-tile index units
    grid = np.meshgrid(q, q, indexing='ij')
    dsq = map_coordinates(ds, grid, order=1, mode='nearest').astype(np.float32)
    hq = map_coordinates(h, grid, order=1, mode='nearest').astype(np.float32)
    gz, gx = np.gradient(gf(h, 1.), .5)
    slope = map_coordinates(np.hypot(gz, gx), grid, order=1, mode='nearest').astype(np.float32)
    zz, xx = (np.mgrid[:M, :M]+.5)/Q
    r = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in out['lay']['beaches']], 0)
    bay = 1-smooth((r-30)/22)                                # 1 inside the harbour bays
    n1 = gf(rng.standard_normal((M, M)).astype(np.float32), 5, mode='wrap'); n1 /= n1.std()
    n2 = gf(rng.standard_normal((M, M)).astype(np.float32), 14, mode='wrap'); n2 /= n2.std()
    alpha, ids = out['alpha'], out['ids']
    rock = coverage(alpha, ids, ROCK)
    # bay beaches: 2.5-5 tiles of sand above the waterline, ragged inland edge
    width = (1.3+(8.5+2.5*n2)*bay)+.5*n1
    soft = (rock < .55) | (slope < .6)
    w = smooth((width-dsq)/1.8)*(dsq > 0)*smooth((2.6+1.6*bay-hq)/.8)*soft
    w = np.where(dsq > 0, w, 0)
    rd = map_coordinates(out['river_dist'], grid, order=1, mode='nearest')
    w *= smooth((rd-3.5)/2)                                   # the river mouth keeps its own bank materials
    paint = w > .04
    mat = np.where(n1 > -1.3, SAND_A, SAND_B).astype(np.uint32)
    ids[paint] = (ids[paint] & ~np.uint32(31 << 25)) | (mat[paint] << 25)
    a5 = np.rint(31*np.clip(w, 0, 1)).astype(np.uint32)
    p8 = paint.repeat(2, 0).repeat(2, 1)
    a8 = a5.repeat(2, 0).repeat(2, 1)
    alpha[p8] = (alpha[p8] & ~np.uint32(31 << 25)) | (a8[p8] << 25)
    g = out['grit']                                           # no rock grit on the fresh sand
    wg = w[1::2, 1::2]
    out['grit'] = (g*(1-np.clip(wg*1.4, 0, 1))).astype(np.uint8)
    # trees do not stand on the beach
    wt = w.reshape(N, Q, N, Q).mean((1, 3))
    out['trees'][wt > .35] = False
    soft_shore = (dsq > 0) & (dsq < 1.0) & (rock < .5)
    return dict(sand_cells=int(paint.sum()), bay_sand=int((paint & (bay > .5)).sum()),
                soft_shore_after=float((soft_shore & (w < .5)).sum()/max(1, ((dsq > 0) & (dsq < 1.0)).sum())))
