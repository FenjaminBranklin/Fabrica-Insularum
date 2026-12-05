"""Rivers for v16: routing on the synthesized terrain, OG-like shallow channel, OG river-corridor materials."""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, map_coordinates, zoom
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import ogdata
from island_v16 import N, dihedral, noise, smooth


def river_windows(isl, R=10):
    """OG river windows centred on channel mid-lines: clipped river-distance fields, 8 orientations."""
    W = 2*R+1
    idx = np.arange(W*W).reshape(W, W)
    maps = [dihedral(idx, o).ravel() for o in range(8)]
    desc, meta = [], []
    for k, I in enumerate(isl):
        if not I.river.any():
            continue
        dist = np.minimum(edt(~I.river), 8).astype(np.float32)
        inner = edt(I.river)
        cz, cx = np.nonzero(inner >= 2)
        ok = (cz >= R) & (cx >= R) & (cz < I.n-R-1) & (cx < I.n-R-1)
        cz, cx = cz[ok][::2], cx[ok][::2]
        for o in range(8):
            lz, lx = np.divmod(maps[o], W)
            flat = (cz[:, None]-R+lz[None])*I.n+(cx[:, None]-R+lx[None])
            desc.append(dist.ravel()[flat])
            meta.append(np.column_stack([np.full(len(cz), k), cz, cx, np.full(len(cz), o)]))
    return np.concatenate(desc), np.concatenate(meta)


def _route(cost, start, targets):
    rows, cols = cost.shape
    idx = np.arange(rows*cols).reshape(rows, cols)
    src, dst, w = [], [], []
    for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[0:rows-dz, max(0, -dx):cols-max(0, dx)]
        b = idx[dz:rows, max(0, dx):cols+min(0, dx)]
        c = (cost.ravel()[a.ravel()]+cost.ravel()[b.ravel()])*.5*math.hypot(dz, dx)
        src += [a.ravel(), b.ravel()]; dst += [b.ravel(), a.ravel()]; w += [c, c]
    g = coo_matrix((np.concatenate(w), (np.concatenate(src), np.concatenate(dst))), shape=(rows*cols,)*2).tocsr()
    dist, pred = dijkstra(g, indices=idx[start], return_predecessors=True)
    tf = idx[targets]
    end = tf[np.argmin(dist[tf])]
    path = [end]
    while path[-1] != idx[start]:
        path.append(pred[path[-1]])
    path = np.array(path[::-1])
    return np.column_stack((path % cols+.5, path//cols+.5))


def route_rivers(out, lay, rng):
    h = out['h']; hc = h[1::2, 1::2]; dry = hc > 0
    zone = lay['zone']
    dc = edt(dry)
    zsd = ogdata.sd(zone)
    sl = np.hypot(*np.gradient(gf(h, 2), .5))[1::2, 1::2]
    zz, xx = np.mgrid[:N, :N]+.5
    beach_d = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in lay['beaches']], 0)
    cost = 1+25*sl**2+80*smooth((zsd+3)/4)+60*smooth((24-dc)/14)
    cost += 2.2*smooth((noise(rng, 16)+.3)/1.4)+.6*smooth((noise(rng, 6)+1)/2)
    cost[~dry] = 1e3
    foot = dry & (zsd > -4) & (zsd < -1) & (dc > 40)
    s0 = np.unravel_index(np.argmax(np.where(foot, dc+.15*hc, -1)), foot.shape)
    # mouths only where the plain meets the sea head-on (inland probe 22 tiles deep is open plain)
    gy, gx = np.gradient(gf(dc, 3))
    gn = np.hypot(gx, gy)+1e-9
    pz_ = np.clip((zz+22*gy/gn).astype(int), 0, N-1); px_ = np.clip((xx+22*gx/gn).astype(int), 0, N-1)
    mouth = dry & (dc <= 1.5) & (beach_d > 50) & (zsd < -6) & (dc[pz_, px_] > 16) & (zsd[pz_, px_] < -8)
    main = _route(cost, s0, mouth)
    n = len(main)
    mid = main[n//5:4*n//5]
    mid = mid[[dc[int(z), int(x)] > 35 for x, z in mid]]
    pz, px = np.nonzero(foot)
    dmid = cKDTree(mid).query(np.column_stack([px+.5, pz+.5]))[0]
    dsrc = np.hypot(px+.5-main[0, 0], pz+.5-main[0, 1])
    ok = (dmid > 45) & (dmid < 140) & (dsrc > 90)
    k = int(np.argmax(np.where(ok, np.minimum(dsrc, 160)+.5*dc[pz, px], -1)))
    join = np.zeros((N, N), bool)
    for x, z in mid:
        join[int(z), int(x)] = True
    trib = _route(cost, (pz[k], px[k]), join)
    return main, trib


def isotonic_down(y):
    """Best non-increasing least-squares fit (pool adjacent violators)."""
    v = list(-np.asarray(y, float)); w = [1.]*len(v); blocks = []
    for val in v:
        blocks.append([val, 1.])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b2 = blocks.pop(); b1 = blocks.pop()
            n = b1[1]+b2[1]; blocks.append([(b1[0]*b1[1]+b2[0]*b2[1])/n, n])
    return -np.concatenate([np.full(int(n), val) for val, n in blocks])


def resample(path, spacing=.5, sigma=3.):
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    u = np.arange(0, seg[-1], spacing)
    pts = np.column_stack([np.interp(u, seg, path[:, k]) for k in range(2)])
    pts = np.column_stack([gf(pts[:, k], sigma/spacing, mode='nearest') for k in range(2)])
    pts[0], pts[-1] = path[0], path[-1]
    return pts


def meander(path, rng, ok, amp=8., wave=80., spacing=.5):
    """Smooth a routed path into broad bends and add a sinuous meander; ok(x,z) must stay true."""
    base = resample(path, spacing, 12.)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(base, axis=0).T))]
    tz = np.gradient(base, axis=0); tz /= np.linalg.norm(tz, axis=1)[:, None]+1e-9
    nrm = np.column_stack([-tz[:, 1], tz[:, 0]])
    taper = smooth(seg/25)*smooth((seg[-1]-seg)/25)
    phase = rng.uniform(0, 2*np.pi)
    # v1.7: irregular OG-like bends - a drifting long wave, a shorter secondary wave with its own
    # drifting amplitude and a small along-path wiggle (a pure sine read as a drawn rope in game)
    ds = np.r_[0, np.diff(seg)]
    drift = gf(rng.standard_normal(len(seg)), 60/spacing, mode='nearest'); drift /= drift.std()+1e-9
    lam = wave*np.clip(1+.35*drift, .55, 1.6)
    ampv = gf(rng.standard_normal(len(seg)), 40/spacing, mode='nearest'); ampv /= ampv.std()+1e-9
    off = np.sin(2*np.pi*np.cumsum(ds/lam)+phase)*np.clip(1+.35*ampv, .4, 1.5)
    lam2 = wave*.36*np.clip(1+.3*drift[::-1], .6, 1.5)
    amp2 = gf(rng.standard_normal(len(seg)), 25/spacing, mode='nearest'); amp2 /= amp2.std()+1e-9
    off += .38*np.sin(2*np.pi*np.cumsum(ds/lam2)+rng.uniform(0, 6))*np.clip(.7+.6*amp2, 0, 1.6)
    wig = gf(rng.standard_normal(len(seg)), 5/spacing, mode='nearest'); wig /= wig.std()+1e-9
    off = off*taper+(1.1/max(amp, 1.))*wig*smooth(seg/10)*smooth((seg[-1]-seg)/10)
    for a in (amp, amp*.6, amp*.3, 0.):
        pts = base+nrm*(a*off)[:, None]
        if all(ok(x, z) for x, z in pts[::8]):
            break
    return resample(pts, spacing, 1.)


# median OG cross-section (terrain minus water level) against distance from the river centre line,
# measured on all 12 shipped roman islands (render_island/annoscene, 4381 samples)
PROF_R = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
PROF_H = np.array([-.25, -.10, .20, .43, .56, .66, .75, .82, .87, .93, .95, .97])
CHANNEL = 2.6          # river grid half width (OG median inner distance 1.9, p90 2.9)


def width_profile(path, rng, mouth=False):
    """Full river width along a path (tiles): OG median 5, p10 3.4, p90 9 - varying over ~15-40 tiles."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]
    f = gf(rng.standard_normal(len(s)), 9/.5, mode='nearest'); f /= f.std()+1e-9
    g = gf(rng.standard_normal(len(s)), 3/.5, mode='nearest'); g /= g.std()+1e-9
    w = np.clip(5*np.exp(.30*f+.10*g), 3.2, 9.)
    w *= .85+.15*smooth(s/30)                     # narrow near the spring
    if mouth:
        w += 4.*smooth((s-(s[-1]-22))/22)
    return w


# G3 (tester t2-1, XL-0001: 'two mini hills that do not belong there' in the plain between the Kontor bay and the
# river): the levee clamp of the carve ('never lower than a low levee', lower = wl + prof - ...) raises the ground
# wherever the plain beside the river lies below the river level - and ended HARD at rr = 11 river widths (~25 tiles
# beside the wide main river).  There the embankment stopped in a step of up to 2-3 m: a long steep arc parallel to
# the river, far from the water, that later coast steps cut into lone mini hills.
# Now the levee END FOLLOWS THE PLAIN: between the bank top (rr = G3_LEVEE_BANK, unchanged) and rr 11 the embankment
# is never higher than the straight line from the bank top down to the plain at rr 11 (height h + (top - h) * s,
# s = (11 - rr) / 7).  Continuous at the bank (no wall at rr 4) and at rr 11 (no step), nothing is filled beyond rr 11;
# where the plain lies higher than this line nothing changes.  Bed/bank (rr < G3_LEVEE_BANK) and every cut stay
# exactly as before.  (Rejected: a fixed cap of the raise - left a bank wall at rr 4, river corridor steeper; an outer
# 12 % face beyond rr 11 - fills the plain for 20+ tiles where the plain itself falls away from a perched river.)
G3_LEVEE_ON = __import__('os').environ.get('G3_LEVEE_OFF', '') != '1'
G3_LEVEE_BANK = 4.
G3_LEVEE_END = 11.
G3_LEVEE_SEA = 6.           # tiles: no change within 6 tiles of the sea (shoreline sampling), full from 12 tiles


def _g3_levee_face(h, hb, rr, tiles_per_rr, wl):
    """Levee end that follows the plain (h/hb/rr/wl on the half-tile grid; tiles_per_rr kept for the call sites):
    in G3_LEVEE_BANK <= rr < G3_LEVEE_END the old levee hb is limited to h + (top - h) * (11 - rr) / 7,
    top = the bank height at rr = G3_LEVEE_BANK (the 'lower' clamp there)."""
    from scipy.ndimage import distance_transform_edt
    zone = (rr >= G3_LEVEE_BANK) & (rr < G3_LEVEE_END) & (hb > h)
    if not zone.any():
        return hb
    top = wl+np.interp(G3_LEVEE_BANK, PROF_R, PROF_H)-(.05+.12*(G3_LEVEE_BANK-2.5))
    s = np.clip((G3_LEVEE_END-rr)/(G3_LEVEE_END-G3_LEVEE_BANK), 0., 1.)
    line = h+np.maximum(top-h, 0.)*s
    out = np.where(zone, np.maximum(h, np.minimum(hb, line)), hb)
    # not at the coast: the shoreline sampling of the coast passes (OG massifs, K1) stays exactly as before
    land = h > 0
    win = 1. if land.all() else smooth((distance_transform_edt(land)*.5-G3_LEVEE_SEA)/6.)
    return hb+(out-hb)*win


def carve(out, paths, mouth_level=0., widths=None):
    """OG-style creek: water ~3 tiles wide, bed 0.25 m under the surface, banks rising to ~0.9 m at 9 tiles."""
    h = out['h']
    zz, xx = np.mgrid[:2*N+1, :2*N+1]*.5
    g = gf(h, 3)
    levels = []
    for i, p in enumerate(paths):
        ground = gf(map_coordinates(g, [p[:, 1]*2, p[:, 0]*2], order=1), 8, mode='nearest')
        water = isotonic_down(ground-.55)
        if i == 0:
            m = min(40, len(water)-1)
            water[-m:] = np.minimum(water[-m:], np.linspace(water[-m], mouth_level+.05, m))
        else:
            _, j = cKDTree(paths[0]).query(p[-1])
            water = np.minimum.accumulate(np.maximum(water, levels[0][j]))
        water = np.maximum(gf(water, 6, mode='nearest'), mouth_level)
        water = np.minimum.accumulate(water)
        levels.append(water)
    allp, allw = np.concatenate(paths), np.concatenate(levels)
    rng = np.random.default_rng(len(allp))
    if widths is None:
        widths = [np.full(len(p), 5.) for p in paths]
    allk = np.concatenate(widths)/5.               # the OG profile is the median (5 tile) river
    r, j = cKDTree(allp).query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=40)
    r, j = r.reshape(xx.shape), j.reshape(xx.shape)
    near = np.isfinite(r)
    jj = np.minimum(j, len(allw)-1)
    wl = np.where(near, allw[jj], 0)
    rr = np.where(near, r/allk[jj], 99.)
    prof = np.interp(rr, PROF_R, PROF_H)
    # bed and lower banks are forced to the OG section; further out the terrain may stay higher
    # (valley sides) but never lower than a low levee, and it blends back to the untouched relief
    upper = wl+prof+np.where(rr < 2.5, 0, .22*(rr-2.5)+.02*np.maximum(rr-6, 0)**2)
    lower = wl+prof-np.where(rr < 2.5, 0, .05+.12*(rr-2.5))
    upper = np.where(rr < 16, upper, np.inf)
    lower = np.where(rr < 11, lower, -np.inf)
    lower = np.where(h > .2, lower, np.minimum(lower, h))          # no levees out in the sea at the mouth
    newh = np.clip(h, lower, upper)
    blend = smooth((rr-12)/4)
    hb = np.where(near, newh*(1-blend)+h*blend, h)
    if G3_LEVEE_ON:
        hb = _g3_levee_face(h, hb, rr, np.where(near, allk[jj], 1.), wl)
    out['h'] = hb
    out['river_dist'] = rr
    out['river_paths'] = [np.column_stack([p, w, wd]) for p, w, wd in zip(paths, levels, widths)]
    return out


def paint_rivers(out, isl, rng, R=10):
    desc, meta = river_windows(isl, R)
    # same semantics as the OG descriptor: distance to the river grid, not to the centre line
    dist = np.clip(out['river_dist'][1::2, 1::2]-CHANNEL, 0, 8).astype(np.float32)
    # windows are blended at the material-id resolution (4 per tile) with ragged, noisy borders:
    # no straight Voronoi edges, no box edges, no tile staircase
    Q, M = 4, 4*N
    def field(sigma):
        f = gf(rng.standard_normal((M, M)).astype(np.float32), sigma*Q, mode='wrap'); return f/(f.std()+1e-9)
    dist4 = zoom(dist, Q, order=1)
    rmask = (dist4+1.3*field(2.) < 6.5) & (zoom(out['h'][1::2, 1::2], Q, order=1) > -.6)
    jitter = field(1.8)
    best_d = np.full((M, M), np.inf, np.float32)
    owner = np.full((M, M), -1, np.int16)
    windows = []
    centers = [(int(z), int(x)) for p in out['river_paths'] for x, z, *_ in p[::14]]
    mats, used = {}, []
    alpha, ids = out['alpha'], out['ids']
    for cz, cx in centers:
        if not (R <= cz < N-R-1 and R <= cx < N-R-1):
            continue
        q = dist[cz-R:cz+R+1, cx-R:cx+R+1].ravel()
        d = ((desc-q)**2).mean(1)
        for k2, z2, x2 in used[-6:]:
            d[(meta[:, 0] == k2) & (np.abs(meta[:, 1]-z2) < 12) & (np.abs(meta[:, 2]-x2) < 12)] += 2
        k, sz, sx, o = meta[int(np.argmin(d+.02*rng.random(len(d))))]
        used.append((k, sz, sx))
        I = isl[k]
        if k not in mats:
            mats.clear(); mats[k] = I.mats()
        A, D = mats[k]
        zz, xx = np.mgrid[Q*(cz-R):Q*(cz+R+1), Q*(cx-R):Q*(cx+R+1)]
        oz, ox = rng.integers(0, M, 2)
        dd = np.hypot((zz+.5)/Q-cz-.5, (xx+.5)/Q-cx-.5)+2.5*jitter[(zz+oz) % M, (xx+ox) % M]
        win = (slice(Q*(cz-R), Q*(cz+R+1)), slice(Q*(cx-R), Q*(cx+R+1)))
        take = rmask[win] & (dd < best_d[win]) & (dd < R-.5)
        best_d[win][take] = dd[take]
        owner[win][take] = len(windows)
        windows.append((int(k), int(sz), int(sx), int(o), cz, cx))
        a = dihedral(np.asarray(A[8*(sz-R):8*(sz+R+1), 8*(sx-R):8*(sx+R+1)]), o)
        b = dihedral(np.asarray(D[4*(sz-R):4*(sz+R+1), 4*(sx-R):4*(sx+R+1)]), o)
        t8 = take.repeat(2, 0).repeat(2, 1)
        alpha[8*(cz-R):8*(cz+R+1), 8*(cx-R):8*(cx+R+1)][t8] = a[t8]
        ids[4*(cz-R):4*(cz+R+1), 4*(cx-R):4*(cx+R+1)][take] = b[take]
        tile = take.reshape(2*R+1, Q, 2*R+1, Q).mean((1, 3)) > .5
        tw = (slice(cz-R, cz+R+1), slice(cx-R, cx+R+1))
        out['trees'][tw][tile & (dist[tw] < 5)] = False
    out['river_windows'] = dict(windows=windows, owner=owner, R=R)
    river_grit(out, rng)
    return out


# OG grit along rivers (all 12 islands): mean 17/255 right at the river-grid edge, ~10 % of the texels
# above 0.3, falling to the 5.5/255 background 3 tiles out (double rock lines along the banks)
GRIT_D = np.array([-3., -1.5, -.5, .5, 1., 1.5, 2., 3., 4.])
GRIT_B = np.array([0., .5, 1., 1., .8, .55, .35, .1, 0.])


def river_grit(out, rng):
    """Replace the copied grit near the rivers by an OG-profile band of small streaky rock patches."""
    grit = out['grit']
    S = grit.shape[0]
    sdist = out['river_dist'][:S, :S]-CHANNEL                   # tiles from the river-grid edge, 0.5 tile texels
    band = np.interp(sdist, GRIT_D, GRIT_B).astype(np.float32)
    n = gf(rng.standard_normal((S, S)), 1.3, mode='wrap'); n /= n.std()+1e-9
    # threshold so that P(grit > 0.3) runs from ~3 % (background) to ~10 % at the edge, as in OG
    t = 1.5-.6*band
    proc = np.clip((n-t)*200, 0, 220)
    fade = smooth((sdist-3.)/1.5)                                # copied / quilted grit fades out next to the river
    near = sdist < 4.5
    grit[near] = np.maximum(grit[near]*fade[near], proc[near]*(band[near] > 0)).astype(np.uint8)
    return out
