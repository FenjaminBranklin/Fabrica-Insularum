"""v1.10: cliff flank steepness, OG islands vs Sinus Viridis exports.

Along the shore normals (coast_og.shoreline) every cliff sample (> 3.5 m four tiles inland, > 0.6 m at one tile,
no beach / river mouth) gets its profile h(d), d = 0..14 tiles from the waterline:
  H       plateau height (median h over d = 10..14)
  w1090   width over which the profile climbs from 10 % to 90 % of H (tiles)
  flank   mean slope over that width, (0.8 H) / w1090  (m per tile)
  peak    steepest 1-tile step of the profile (m per tile)
  chute   share of along-shore samples where the flank is > 1.6x steeper than its +-6-sample neighbourhood
          (a narrow, steep 'Rutsche' down the cliff)
    python cliffcheck.py og sv:1.9 sv:1.10       ('og' = the 12 library islands)
"""
import sys

import numpy as np

import ogdata
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

from coast_og import shoreline

D = np.arange(0, 14.01, .25)


def profiles(h, rdist=None):
    P, T, Nn = shoreline(h)
    ray = P[:, None, :]+D[None, :, None]*Nn[:, None, :]
    hs = map_coordinates(h, [2*ray[..., 1], 2*ray[..., 0]], order=1, mode='nearest')
    k1, k4 = np.searchsorted(D, 1), np.searchsorted(D, 4)
    ok = (hs[:, k4] > 3.5) & (hs[:, k1] > .6) & (hs[:, 2:].min(1) > .2)
    if rdist is not None:
        rd = map_coordinates(rdist.astype(np.float32), [P[:, 1], P[:, 0]], order=0, mode='nearest')
        ok &= rd > 10
    ok = gaussian_filter1d(ok.astype(float), 3, mode='wrap') > .7
    return P, hs, ok


def metrics(hs):
    H = np.median(hs[:, D >= 10], 1)
    frac = hs/np.maximum(H, .1)[:, None]
    d10 = np.array([D[np.argmax(f >= .1)] for f in frac])
    d90 = np.array([D[np.argmax(f >= .9)] for f in frac])
    w = np.maximum(d90-d10, .25)
    flank = .8*H/w
    step = np.abs(np.diff(hs[:, ::4], axis=1)).max(1)          # 1-tile steps
    return H, w, flank, step


def report(name, h, rdist=None):
    P, hs, ok = profiles(h, rdist)
    H, w, flank, peak = metrics(hs[ok])
    loc = median_filter(flank, 13, mode='wrap')
    chute = flank > 1.6*loc
    q = lambda a: f'{np.median(a):5.2f} [p10 {np.percentile(a, 10):4.2f} p90 {np.percentile(a, 90):4.2f}]'
    print(f'{name:34s} n={ok.sum():5d}  H {q(H)}  w10-90 {q(w)}  flank {q(flank)}  peak {q(peak)}  chute {chute.mean():.3f}')
    return dict(H=H, w=w, flank=flank, peak=peak, chute=chute.mean(), P=P[ok])


DL = np.arange(0, 30.01, .5)
MARKS = (2, 4, 6, 8, 10, 12, 15, 20, 25, 30)


def long_profile(name, h, rdist=None):
    """Median cliff profile out to 30 tiles; 'shelf' = flattest 3-tile slope between 5 and 14 tiles
    followed by a further rise > 2 m within 30 tiles (a step instead of one rolling flank)."""
    P, T, Nn = shoreline(h)
    ray = P[:, None, :]+DL[None, :, None]*Nn[:, None, :]
    hs = map_coordinates(h, [2*ray[..., 1], 2*ray[..., 0]], order=1, mode='nearest')
    _, _, ok = profiles(h, rdist)
    hs = hs[ok]
    m = np.median(hs, 0)
    g = np.diff(hs, axis=1)/.5
    k5, k14 = np.searchsorted(DL, 5), np.searchsorted(DL, 14)
    g3 = np.array([np.convolve(r, np.ones(6)/6, 'valid') for r in g])
    flat = g3[:, k5:k14].min(1)
    later = hs[:, -1]-hs[:, k14]
    shelf = (flat < .12) & (later > 2)
    print(f'{name:34s} h(d) ' + ' '.join(f'{d}:{np.interp(d, DL, m):.1f}' for d in MARKS)
          + f'   shelf+rise {shelf.mean():.2f}   rise 14->30 {np.median(later):.1f} m')
    gm = np.median(g, 0)
    knee = np.interp(3, DL[:-1], gm)/max(np.interp(7, DL[:-1], gm), .02)
    print(f'{"":34s} slope(d) ' + ' '.join(f'{d}:{np.interp(d, DL[:-1], gm):.2f}' for d in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12))
          + f'   knee slope(3)/slope(7) {knee:.1f}')
    return m, shelf.mean()


def load_h(spec):
    import slotcheck
    import minecheck
    game, _ = slotcheck.load(spec)
    return minecheck.heights(game)


if __name__ == '__main__':
    allog = []
    for spec in sys.argv[1:]:
        if spec == 'og':
            for I in ogdata.islands():
                allog.append(report('og:'+I.name, I.h, I.rdist))
                long_profile('og:'+I.name, I.h, I.rdist)
            cat = {k: np.concatenate([r[k] for r in allog]) for k in ('H', 'w', 'flank', 'peak')}
            print(f'{"OG all":34s} H {np.median(cat["H"]):.2f}  w10-90 {np.median(cat["w"]):.2f}  flank {np.median(cat["flank"]):.2f}'
                  f' [p90 {np.percentile(cat["flank"], 90):.2f}]  peak {np.median(cat["peak"]):.2f}')
        elif spec.endswith('.pkl'):
            import pickle
            h = pickle.load(open(spec, 'rb'))['h']
            report(spec, h)
            long_profile(spec, h)
        else:
            h = load_h(spec)
            report(spec, h)
            long_profile(spec, h)
