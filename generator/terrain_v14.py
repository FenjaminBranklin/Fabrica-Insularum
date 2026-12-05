"""Sinus Viridis 1.4 terrain: authored layout, eroded massifs, harbour-only beaches.

Layout rules measured on Latium XL04 (see Pruefbericht):
  * one connected settlement plain at 6-10 m with piedmont uplands up to ~25 m
  * rugged massifs along most of the rim (~55 % of dry land is not buildable)
  * sand only in the harbour bays, rock or grass-to-bluff everywhere else
  * mountain relief has drainage-carved valleys and spurs (median slope ~0.65)
"""

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import (distance_transform_edt, gaussian_filter, label, map_coordinates,
                           maximum_filter, minimum_filter, zoom)
from scipy.spatial import cKDTree

SIZE = 512
N = 2*SIZE+1

# Authored layouts live in layouts_v14.py; set_layout() scales one about the
# map centre so every concept has comparable land area.
from layouts_v14 import LAYOUTS
PEAK_SCALE = .86
LAND_TARGET = 118000
LAYOUT_NAME = None


def _scale(points, s):
    out = []
    for p in points:
        if isinstance(p, dict):
            q = dict(p); q['c'] = tuple(256+(v-256)*s for v in p['c']); q['r'] = p['r']*s
            out.append(q)
        elif isinstance(p, list):
            out.append(_scale(p, s))
        else:
            out.append((256+(p[0]-256)*s, 256+(p[1]-256)*s, *[v*s if i == 0 and len(p) == 4 else v
                                                             for i, v in enumerate(p[2:])]))
    return out


def _scale_hole(hole, s):
    kind, *v = hole
    c = lambda a: 256+(a-256)*s
    if kind == 'ellipse':
        return (kind, c(v[0]), c(v[1]), v[2]*s, v[3]*s)
    return (kind, c(v[0]), c(v[1]), c(v[2]), c(v[3]), v[4]*s)


def hole_mask(holes, x, z):
    mask = np.zeros(x.shape, bool)
    for kind, *v in holes:
        if kind == 'ellipse':
            mask |= ((x-v[0])/v[2])**2+((z-v[1])/v[3])**2 < 1
        else:
            ax, az, bx, bz, w = v
            t = np.clip(((x-ax)*(bx-ax)+(z-az)*(bz-az))/((bx-ax)**2+(bz-az)**2), 0, 1)
            mask |= np.hypot(x-ax-t*(bx-ax), z-az-t*(bz-az)) < w
    return mask


def set_layout(name):
    global LAYOUT_NAME, COAST, HOLES, ISLET, BEACHES, SMALL_BEACHES, MASSIFS, SPURS
    global ISLET_HILL, HILLS, RIVER_MAIN, RIVER_TRIB, LAYOUT_SCALE
    raw = LAYOUTS[name]
    z, x = np.mgrid[:N, :N]*.5
    area = (polygon_mask(raw['COAST']) & ~hole_mask(raw['HOLES'], x, z)).sum()/4
    s = math.sqrt(LAND_TARGET/area)
    pts = np.array(raw['COAST'])
    span = max(256-pts.min(), pts.max()-256)
    s = min(s, 232/span)
    LAYOUT_NAME, LAYOUT_SCALE = name, s
    COAST = _scale(raw['COAST'], s)
    HOLES = [_scale_hole(hh, s) for hh in raw['HOLES']]
    ISLET = _scale(raw['ISLET'], s) if raw['ISLET'] else []
    BEACHES = _scale(raw['BEACHES'], s)
    SMALL_BEACHES = _scale(raw['SMALL_BEACHES'], s)
    MASSIFS, SPURS, ISLET_HILL = (_scale(raw[k], s) for k in ('MASSIFS', 'SPURS', 'ISLET_HILL'))
    HILLS = [(256+(hx-256)*s, 256+(hz-256)*s, a, sig*s) for hx, hz, a, sig in raw['HILLS']]
    RIVER_MAIN, RIVER_TRIB = _scale(raw['RIVER_MAIN'], s), _scale(raw['RIVER_TRIB'], s)



def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def sample(array, x, z, step=.5):
    x, z = np.broadcast_arrays(x, z)
    return map_coordinates(array, [z.ravel()/step, x.ravel()/step], order=1, mode='nearest').reshape(x.shape)


def noise(rng, sigma, shape=(N, N)):
    field = gaussian_filter(rng.standard_normal(shape), sigma, mode='wrap')
    return field/field.std()


def curve(points, samples, closed=False):
    points = np.array(points, dtype=float)
    step = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    u = np.linspace(0., step[-1], samples)
    if closed:
        return CubicSpline(step, points, bc_type='periodic')(u)
    xy = CubicSpline(step, points[:, :2], bc_type='natural')(u)
    if points.shape[1] == 2:
        return xy
    return np.column_stack((xy, PchipInterpolator(step, points[:, 2:])(u)))


def polygon_mask(points, samples=1600):
    image = Image.new('1', (N, N))
    ImageDraw.Draw(image).polygon([tuple(p*2) for p in curve(points, samples, True)], fill=1)
    return np.asarray(image, dtype=bool)


def signed_distance(mask):
    return (distance_transform_edt(mask) - distance_transform_edt(~mask))*.5


def nearest(path, x, z):
    dist, ids = cKDTree(path[:, :2]).query(np.column_stack((x.ravel(), z.ravel())))
    return dist.reshape(x.shape), ids.reshape(x.shape)


def limit_grade(values, per_sample):
    for axis in (0, 1):
        array = np.moveaxis(values, axis, -1)
        ramp = np.arange(array.shape[-1])*per_sample
        forward = np.minimum.accumulate(array-ramp, axis=-1)+ramp
        backward = np.minimum.accumulate((array+ramp)[..., ::-1], axis=-1)[..., ::-1]-ramp
        values = np.moveaxis(np.minimum(forward, backward), -1, axis)
    return values


def limit_slope(values, slope, iters=400):
    """Isotropic grade limiter: lower cells until no 8-neighbour drop exceeds slope."""
    h = values.copy()
    step, diag = slope*.5, slope*.5*math.sqrt(2)
    for _ in range(iters):
        p = np.pad(h, 1, mode='edge')
        lim = np.minimum.reduce([
            p[:-2, 1:-1]+step, p[2:, 1:-1]+step, p[1:-1, :-2]+step, p[1:-1, 2:]+step,
            p[:-2, :-2]+diag, p[:-2, 2:]+diag, p[2:, :-2]+diag, p[2:, 2:]+diag])
        new = np.minimum(h, lim)
        if np.max(h-new) < 1e-4:
            break
        h = new
    return h


# --------------------------------------------------------------------------
# Landscape evolution (implicit stream power, Braun & Willett 2013)
# --------------------------------------------------------------------------

OFFSETS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def stream_power(active, uplift, h0, iters=40, K=.012, m=.5, dt=40., diffusion=.2):
    rows, cols = active.shape
    size = rows*cols
    index = np.arange(size).reshape(rows, cols)
    h = h0.copy()
    for _ in range(iters):
        padded = np.pad(h, 1, constant_values=np.inf)
        best = np.zeros((rows, cols))
        receiver = index.copy()
        length = np.ones((rows, cols))
        for dz, dx in OFFSETS:
            neighbour = padded[1+dz:1+dz+rows, 1+dx:1+dx+cols]
            span = math.hypot(dz, dx)
            slope = (h-neighbour)/span
            better = slope > best
            best = np.where(better, slope, best)
            receiver = np.where(better, index+dz*cols+dx, receiver)
            length = np.where(better, span, length)
        receiver[~active] = index[~active]
        rec = receiver.ravel()
        span = length.ravel()
        depth = exact_depth(rec)
        order = np.argsort(depth, kind='stable')
        bounds = np.searchsorted(depth[order], np.arange(depth.max()+2))
        area = np.ones(size)
        for level in range(depth.max(), 0, -1):
            cells = order[bounds[level]:bounds[level+1]]
            np.add.at(area, rec[cells], area[cells])
        flat = h.ravel().copy()
        lift = (uplift*dt).ravel()
        factor = np.ravel(K)*dt*area**m/span if np.ndim(K) else K*dt*area**m/span
        for level in range(1, depth.max()+1):
            cells = order[bounds[level]:bounds[level+1]]
            f = factor[cells]
            flat[cells] = (flat[cells]+lift[cells]+f*flat[rec[cells]])/(1+f)
        h = flat.reshape(rows, cols)
        lap = (np.roll(h, 1, 0)+np.roll(h, -1, 0)+np.roll(h, 1, 1)+np.roll(h, -1, 1)-4*h)
        for _ in range(2):
            lap = (np.roll(h, 1, 0)+np.roll(h, -1, 0)+np.roll(h, 1, 1)+np.roll(h, -1, 1)-4*h)
            h = np.where(active, h+diffusion*lap, h)
        h[~active] = 0
    return h, area.reshape(rows, cols)


def exact_depth(rec):
    size = rec.size
    root = rec == np.arange(size)
    depth = np.where(root, 0, -1)
    frontier = np.flatnonzero(root)
    # Breadth-first from the roots over the inverted receiver tree.
    order = np.argsort(rec, kind='stable')
    starts = np.searchsorted(rec[order], np.arange(size+1))
    level = 0
    while frontier.size:
        level += 1
        lo, hi = starts[frontier], starts[frontier+1]
        counts = hi-lo
        total = counts.sum()
        if total == 0:
            break
        offsets = np.repeat(lo-np.r_[0, np.cumsum(counts)[:-1]], counts)+np.arange(total)
        children = order[offsets]
        children = children[~root[children]]
        children = children[depth[children] < 0]
        depth[children] = level
        frontier = children
    depth[depth < 0] = 0
    return depth


# --------------------------------------------------------------------------

def ridge_field(spines, x, z, width_scale=1.):
    """Envelope (0..1) and target peak height around a set of ridge spines."""
    envelope = np.zeros(x.shape)
    peak = np.zeros(x.shape)
    for spine in spines:
        plan = np.atleast_2d(np.asarray(spine, float))
        if len(plan) == 1:
            cx, cz, w, p = plan[0]
            w = w*width_scale
            e = np.clip(1-np.hypot(x-cx, z-cz)/w, 0, 1)
            pk = np.full(x.shape, p)
        else:
            path = curve(plan, 240)
            dist, ids = nearest(path, x, z)
            st = ids/(len(path)-1)
            knots = np.linspace(0, 1, len(plan))
            w = np.interp(st, knots, plan[:, 2])*width_scale
            pk = np.interp(st, knots, plan[:, 3])
            e = np.clip(1-dist/w, 0, 1)
        better = e > envelope
        peak = np.where(better, pk, peak)
        envelope = np.maximum(envelope, e)
    return envelope, peak


def build_mask(h, river_distance, mountain=None):
    hc = h[1::2, 1::2]
    grade = np.hypot(*np.gradient(h, .5))
    steep = maximum_filter(grade, size=3)[1::2, 1::2] > .24
    banks = (river_distance[1::2, 1::2] < 1.1) & (hc > 0)
    eligible = (hc > 0) & ~steep & ~banks
    if mountain is not None:
        eligible &= mountain[1::2, 1::2] < .1
    groups, _ = label(eligible)
    populations = np.bincount(groups.ravel())
    populations[0] = 0
    order = np.argsort(populations)[::-1][:12]
    large = order[populations[order] > 220]
    return np.isin(groups, large)


class Terrain:
    pass


def design(spread=1.0, seed=1471, verbose=True):
    rng = np.random.default_rng(seed)
    z, x = np.mgrid[:N, :N]*.5
    broad, medium, fine, micro = noise(rng, 26), noise(rng, 9), noise(rng, 3.2), noise(rng, 1.2)
    warp_x, warp_z = noise(rng, 18), noise(rng, 18)

    big = noise(rng, 55)
    # ---------------- coast ----------------
    land_shape = polygon_mask(COAST) & ~hole_mask(HOLES, x, z)
    if ISLET:
        land_shape |= polygon_mask(ISLET, 200)
    d0 = signed_distance(land_shape)
    beach = np.zeros(x.shape)
    harbour_clear = np.zeros(x.shape)
    beach_axis = []
    for b in BEACHES+SMALL_BEACHES:
        (cx, cz), (nx, nz), r = b['c'], b['n'], b['r']
        along = (x-cx)*(-nz)+(z-cz)*nx
        across = (x-cx)*nx+(z-cz)*nz          # >0 towards the sea
        w = smooth((r-np.abs(along))/(r*.5))*smooth((26+across)/12)*smooth((32-across)/14)
        beach = np.maximum(beach, w)
        beach_axis.append((cx, cz, nx, nz, r))
        if b in BEACHES:
            harbour_clear = np.maximum(harbour_clear, smooth((r*1.25-np.abs(along))/(r*.6))
                                       * smooth((75+across)/35)*smooth((12-across)/8))
    beach = gaussian_filter(beach, 5)
    rocky = 1-beach
    d = sample(d0, x+3.5*warp_x*rocky, z+3.5*warp_z*rocky)
    d += rocky*(1.9*medium+.9*fine+.35*micro)+.5*beach*broad
    land = d > 0
    groups, count = label(land)
    sizes = np.bincount(groups.ravel()); sizes[0] = 0
    land = sizes[groups] > 600
    d = np.where(land, np.maximum(d, .01), np.minimum(d, -.01))

    # ---------------- river paths ----------------
    main = curve(RIVER_MAIN, 520)
    trib = curve(RIVER_TRIB, 260)
    dm, im = nearest(main, x, z)
    dt_, it = nearest(trib, x, z)
    wm = np.interp(im/(len(main)-1), (0, .3, .7, 1), (1.1, 2.0, 3.0, 4.6))
    wt = np.interp(it/(len(trib)-1), (0, 1), (.9, 1.7))
    river_distance = np.minimum(dm-wm, dt_-wt)
    on_main = (dm-wm) <= (dt_-wt)

    # ---------------- mountain zone ----------------
    wx = x+9*warp_x+3*medium
    wz = z+9*warp_z-3*medium
    env, peak = ridge_field(MASSIFS+SPURS, wx, wz, spread)
    islet_env, islet_peak = ridge_field(ISLET_HILL, x, z)
    threshold = .28
    raw_zone = np.clip((env-threshold)/(1-threshold), 0, 1)
    keep_clear = smooth((river_distance-4)/14)*(1-smooth(np.maximum(beach*1.6, harbour_clear)))
    mountain_zone = raw_zone*keep_clear
    islet_zone = np.clip((islet_env-.05)/.95, 0, 1)
    mountain_zone = np.maximum(mountain_zone, islet_zone)
    near_mountain = gaussian_filter(distance_transform_edt(mountain_zone <= .02)*.5, 5)

    # ---------------- settlement plain ----------------
    sea_beach = (~land) & (beach > .5) & (d > -8)
    to_beach = gaussian_filter(distance_transform_edt(~sea_beach)*.5, 3)
    inland = smooth(to_beach/35)
    plain = (.25 + 9.0*smooth(to_beach/95)
             + (1.6*big+.55*broad+.18*medium)*inland
             + 8.0*smooth((60-near_mountain)/60)*smooth((to_beach-10)/80))
    for hx, hz, amp, sig in HILLS:
        plain += amp*np.exp(-((x-hx)**2+(z-hz)**2)/(2*sig*sig))*smooth(to_beach/30)
    plain = gaussian_filter(plain, 4)
    plain = limit_slope(plain, .165)

    # River valley: water surface plus graded banks.
    water_m = main[im, 2]
    water_t = trib[it, 2]
    # The plain drains towards the rivers: a broad valley with buildable sides.
    def section(water, r, w):
        # channel bed, a low 3-tile bank, then a gently rising valley floor
        bed = water-.9+.55*np.clip(r/w, 0, 1)**2
        bank = water-.25+.6*smooth((r-w)/3)
        floor = far+.35+.07*np.maximum(r-w-3, 0)
        floor = np.where(r < w+12, water+(floor-far)*1+(far-water)*smooth((r-w-3)/9), floor)
        return np.where(r < w, bed, np.where(r < w+3, bank, floor))
    k = .8
    far = gaussian_filter(water_m, 24)
    sec_m = section(water_m, dm, wm)
    far = gaussian_filter(water_t, 24)
    sec_t = section(water_t, dt_, wt)
    valley = -k*np.logaddexp(-sec_m/k, -sec_t/k)
    near_river = np.minimum(dm-wm, dt_-wt)
    plain = np.where(near_river < 4, np.minimum(plain, valley), -k*np.logaddexp(-plain/k, -valley/k))

    # ---------------- massifs (erosion) ----------------
    tz, tx = np.mgrid[:SIZE, :SIZE]+.5
    coarse = SIZE//2
    zone_t = mountain_zone[2::4, 2::4]
    active = (zone_t > 0) & land[2::4, 2::4]
    uplift = (.35+.65*zone_t**.7)*(.85+.15*broad[2::4, 2::4])
    h0 = zone_t*20+rng.random((coarse, coarse))*.6
    relief, area = stream_power(active, uplift, h0)
    # Normalise to the authored peak heights while keeping the drainage shapes.
    local = gaussian_filter(maximum_filter(relief, 41), 10)+1e-6
    target = PEAK_SCALE*peak*raw_zone**.8*keep_clear**.5
    target = np.maximum(target, islet_peak*islet_zone**.35)
    target_t = gaussian_filter(target, 6)[2::4, 2::4]
    rel = np.clip(relief/local, 0, 1.15)*target_t
    rel = zoom(rel, (N/coarse), order=3)[:N, :N]
    rel = np.maximum(rel, 0)
    rel = gaussian_filter(rel, .8)
    # Limestone banding and fine rock texture on steep parts.
    grade_r = np.hypot(*np.gradient(rel, .5))
    rough = smooth((grade_r-.25)/.6)*smooth(rel/3)
    band = 2.6
    stepped = np.floor(rel/band+.12*fine)*band
    rel = rel+.28*rough*(stepped+band*.5-rel)
    rel += rough*(.55*np.abs(micro)+.35*fine)
    # Mountain foot: talus rises out of the plain instead of a sharp seam.
    foot = smooth(mountain_zone/.18)
    h = plain+rel*foot

    # ---------------- coast profile ----------------
    lip = .35+.25*fine
    cliff_width = 1.0+5.0*rocky
    h = np.where(land, lip+(h-lip)*smooth(d/cliff_width), h)
    shelf = 9+85*beach                       # e-folding of the sea floor
    depth = 16*(1-np.exp(-np.maximum(-d, 0)/shelf))+(.15+1.4*rocky)*smooth(-d/(1+3*beach))
    h = np.where(land, h, -depth+.25*fine)
    h = np.where(land, np.maximum(h, .03), np.minimum(h, -.05))
    # River bed below the banks and continued into the bay.
    channel = (river_distance < 0)
    h = np.where(channel & land, np.minimum(h, np.maximum(valley, .02)), h)
    h = np.rint(np.clip(h, -23, 85)*128)/128

    build = build_mask(h, river_distance, mountain_zone)
    t = Terrain()
    t.__dict__.update(h=h, build=build, d=d, x=x, z=z, beach=beach, rocky=rocky, broad=broad,
                      medium=medium, fine=fine, micro=micro, river_distance=river_distance,
                      channel=channel, main=main, trib=trib, land=land, mountain=mountain_zone,
                      relief=rel, area=area, beach_axis=beach_axis)
    if verbose:
        dry = h[1::2, 1::2] > 0
        print(f'spread {spread:.3f}: dry {int(dry.sum())} build {int(build.sum())} peak {h.max():.1f}', flush=True)
    return t


def fit(target, seed=1471):
    lo, hi = .9, 2.4
    best = None
    for _ in range(9):
        spread = (lo+hi)/2
        t = design(spread, seed)
        count = int(t.build.sum())
        if count >= target and (best is None or count < best[0]):
            best = (count, t, spread)
        if count > target:
            lo = spread
        else:
            hi = spread
        if best and best[0]-target < target*.012:
            break
    assert best is not None
    return best[1]


set_layout('corona')
