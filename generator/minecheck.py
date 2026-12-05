"""v1.10: mine slot geometry - how far from the mountain, orientation, monotone fall (aqueducts).

Per mine slot (2882 / 37926) along its Direction (OG: points uphill, the WorkArea sits 2-3.8 tiles ahead):
  gain4 / gain8   height gain 4 / 8 tiles ahead (into the mountain)
  steep           distance ahead to the first tile with slope > 0.6 (the mountain flank)
  turn            angle between Direction and the local uphill gradient (sigma 2 tiles)
  rise            largest height RISE when walking the ray downhill from +10 to -15 tiles
                  (0 = monotone fall mountain -> pad -> plain; > 0 = dam / pit in the way)
  pit             pad lower than the lowest tile 6-8 tiles downhill (a basin water cannot leave)
    python minecheck.py og:roman_island_extralarge_01 sv:1.9 sv:1.10
"""
import math
import struct
import sys

import numpy as np

import ogdata  # noqa: F401  (sets up scipy / native_io)
from ogdata import field
from scipy.ndimage import gaussian_filter, map_coordinates

import slotcheck


def heights(game):
    hw = int(round(np.sqrt(len(field(game, 'HeightMap', 'HeightMap'))/2)))
    return np.frombuffer(field(game, 'HeightMap', 'HeightMap'), '<i2').reshape(hw, hw)/128


def mines(game):
    out = []
    for _, n, b, s in slotcheck.attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = slotcheck.db.parse(b)
        cur = None
        for _, nm, v, sc in slotcheck.attributes(doc):
            if nm == 'guid' and len(v) == 4:
                if cur and cur['guid'] in (2882, 37926) and 'pos' in cur:     # no Direction attribute = 0
                    out.append(dict(cur, dir=0.))
                cur = dict(guid=int.from_bytes(v, 'little'))
            elif cur and nm == 'Position' and len(v) == 12 and 'pos' not in cur:
                cur['pos'] = struct.unpack('<fff', v)
            elif cur and nm == 'Direction' and len(v) == 4 and 'dir' not in cur:
                cur['dir'] = struct.unpack('<f', v)[0]
                if cur['guid'] in (2882, 37926):
                    out.append(cur)
                cur = None
    return out


def measure(spec):
    game, _ = slotcheck.load(spec)
    gh = heights(game)
    sample = lambda x, z: (lambda r: r if np.ndim(x) else r[0])(map_coordinates(gh, [np.atleast_1d(z)*2., np.atleast_1d(x)*2.], order=1, mode='nearest'))
    smooth = gaussian_filter(gh, 4)
    gz, gx = np.gradient(smooth, .5)
    slope = np.hypot(*np.gradient(gh, .5))
    rows = []
    for m in mines(game):
        x, _, z = m['pos']
        d = m.get('dir', 0.)
        f = np.array([math.cos(d), math.sin(d)])
        t = np.arange(-15, 10.01, .25)
        ray = sample(x+f[0]*t, z+f[1]*t)
        h0 = float(sample(x, z))
        down = ray[::-1]                                     # walking downhill: +10 -> -15
        rise = float(np.max(np.maximum(np.diff(down), 0)))
        ahead = t >= 0
        sl = map_coordinates(slope, [(z+f[1]*t[ahead])*2, (x+f[0]*t[ahead])*2], order=1)
        steep = float(t[ahead][np.argmax(sl > .6)]) if (sl > .6).any() else 99.
        ux, uz = float(map_coordinates(gx, [[z*2], [x*2]], order=1)[0]), float(map_coordinates(gz, [[z*2], [x*2]], order=1)[0])
        turn = abs((math.degrees(math.atan2(uz, ux)-d)+180) % 360-180) if math.hypot(ux, uz) > .02 else float('nan')
        low = float(sample(x-f[0]*np.arange(6, 8.1, .5), z-f[1]*np.arange(6, 8.1, .5)).min())
        rows.append(dict(guid=m['guid'], x=round(x, 1), z=round(z, 1), h=round(h0, 2),
                         gain4=round(float(sample(x+4*f[0], z+4*f[1]))-h0, 2), gain8=round(float(sample(x+8*f[0], z+8*f[1]))-h0, 2),
                         steep=steep, turn=turn if math.isnan(turn) else round(turn), rise=round(rise, 2), pit=bool(h0 < low-.05)))
    return rows


def summary(spec, rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    print(f'== {spec}: {len(rows)} mines  gain4 {np.median(a("gain4")):.2f} [{a("gain4").min():.2f}..{a("gain4").max():.2f}]'
          f'  gain8 {np.median(a("gain8")):.2f}  steep-ahead {np.median(a("steep")):.2f} [{a("steep").min():.1f}..{a("steep").max():.1f}]'
          f'  turn {np.nanmedian(a("turn")):.0f} deg (max {np.nanmax(a("turn")):.0f})  rise max {a("rise").max():.2f}  pits {int(a("pit").sum())}')


if __name__ == '__main__':
    for spec in [s for s in sys.argv[1:] if not s.startswith('-')]:
        rows = measure(spec)
        summary(spec, rows)
        if '-v' in sys.argv:
            for r in rows:
                print('   ', r)
