"""Sinus Viridis v16: OG-exemplar terrain synthesis.

Macro layout (coastline of candidate #2, a new rim-massif arrangement, rivers) is
authored here; everything below ~10 tiles - rock faces, boulders, beaches,
material painting, trees, displacement - is quilted from 12 original roman
islands (rotated/mirrored 40-tile patches matched on guidance fields), so the
surface reads exactly like the shipped maps without reproducing any of them.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import ogdata
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, label, binary_fill_holes,
                           binary_opening, binary_closing, map_coordinates, binary_dilation)

BASE = Path(__file__).resolve().parent
WORK = BASE/'work'
N = 512
P, STEP = 40, 30            # patch size / step in tiles (overlap 10)
OV = P-STEP
COAST_FLOW = 30          # curvature-flow iterations for the coastline (v1.8)
# perf task note: quilt()'s `for _ in range(int(near[j])): score += 1.5` is NOT worth changing.  cProfile charges it
# 4.6 s because it is pure bytecode, but it runs ~200k times in total - some 50 ms.  Measured on S-0196 with the
# terrain pickle compared array by array: gen3.seconds 17.5 s with `score += 1.5*n` versus 17.3 s with the loop, and
# every array identical either way.  Do not "optimise" it on the strength of a cProfile number.


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def noise(rng, sigma, shape=(N, N)):
    f = gf(rng.standard_normal(shape), sigma, mode='wrap')
    return f/f.std()


# ---------------------------------------------------------------- layout
def layout(seed=7, zone_frac=.51, verbose=True):
    src = pickle.loads((WORK/'v15-2.pkl').read_bytes())
    land = src['h'][:-1:2, :-1:2] > 0
    lab, n = label(land)
    land = lab == np.argmax(np.bincount(lab.ravel())[1:])+1
    land = binary_fill_holes(land)
    islets = (lab > 0) & ~land & (np.bincount(lab.ravel())[lab] > 30)
    # v1.8: OG coastlines run in long, calm lines - no small noses, hooks, notches or mini coves.
    # Curvature flow on the signed distance (small blur + re-initialisation, repeated): wiggles shorter
    # than ~40 tiles die out, straight stretches stay put, peninsulas and bays keep their width.
    # (run at 4x resolution so that gentle bends, which move less than a tile per step, still move)
    up = map_coordinates(ogdata.sd(land).astype(np.float32), np.meshgrid(*(2*[(np.arange(4*N)+.5)/4-.5]), indexing='ij'),
                         order=1, mode='nearest') > 0
    for _ in range(COAST_FLOW):
        up = gf(np.where(up, edt(up), -edt(~up)).astype(np.float32), 10.) > 0
    land = up.reshape(N, 4, N, 4).mean((1, 3)) > .5
    lab2, _ = label(land)
    land = lab2 == np.argmax(np.bincount(lab2.ravel())[1:])+1
    land = binary_fill_holes(land)
    islets = gf(islets.astype(float), 3) > .5
    islets &= edt(~land) > 8
    rng = np.random.default_rng(seed)
    dc = edt(land)
    zz, xx = np.mgrid[:N, :N]+.5
    wx, wz = xx+18*noise(rng, 30), zz+18*noise(rng, 30)
    rough = noise(rng, 20)
    big = map_coordinates(noise(rng, 28), [wz.ravel() % N, wx.ravel() % N], mode='wrap').reshape(N, N)
    score = 1.15*np.exp(-dc/26)+.55*big+.25*rough
    # plains open to the four harbour bays and to the river mouth
    for (c, nrm) in src['beaches']:
        r = np.hypot(xx-c[0], zz-c[1])
        score -= 1.6*np.exp(-(r/52)**2)
    # broad central lowland like the shipped islands
    score -= .55*smooth((dc-30)/50)
    order = np.sort(score[land])[::-1]
    thr = order[int(zone_frac*len(order))]
    zone = (score > thr) & land
    zone = binary_opening(binary_closing(zone, iterations=3), iterations=4) & land
    lab, n = label(zone)
    sizes = np.bincount(lab.ravel())
    zone = (sizes[lab] > 400) & (lab > 0)
    # v1.7: no massif tongues reaching deep into the building plain (narrower than ~32 tiles and more
    # than 22 tiles from the coast) - in game they read as rock heaps blocking the plain
    core = edt(~(edt(zone) > 18)) <= 18.5                 # opening with a disk of radius 18
    tongue = zone & ~core & (dc > 22)
    tl, tn = label(tongue)
    tsz = np.bincount(tl.ravel())
    zone &= ~((tsz[tl] > 250) & (tl > 0))
    lab, n = label(zone)
    sizes = np.bincount(lab.ravel())
    zone = (sizes[lab] > 400) & (lab > 0)
    plain = land & ~zone
    lab, n = label(plain)
    sizes = np.bincount(lab.ravel())
    zone |= land & (sizes[lab] < 900) & (lab > 0)       # pockets become mountain meadows
    zone |= islets
    land |= islets
    if verbose:
        print(f'layout: land {land.sum()} zone {zone.sum()} ({zone.sum()/land.sum():.2f}) '
              f'coast-zone {((dc <= 2) & zone & land).sum()/((dc <= 2) & land).sum():.2f}')
    return dict(land=land, zone=zone, beaches=src['beaches'], rng=rng)


# ---------------------------------------------------------------- statistics from OG
def height_table(isl):
    """Median coarse height as a function of (coast distance, zone signed distance)."""
    cb = np.arange(-40, 62, 2); zb = np.arange(-40, 42, 2)
    acc = [[[] for _ in zb] for _ in cb]
    for I in isl:
        c = np.clip(((I.coast+40)//2).astype(int), 0, len(cb)-1)
        z = np.clip(((I.zsd+40)//2).astype(int), 0, len(zb)-1)
        co = I.coarse[:-1:2, :-1:2]
        idx = c*len(zb)+z
        for k in np.unique(idx):
            acc[k//len(zb)][k % len(zb)].append(co[idx == k])
    T = np.full((len(cb), len(zb)), np.nan)
    cnt = np.zeros_like(T)
    for i in range(len(cb)):
        for j in range(len(zb)):
            if acc[i][j]:
                v = np.concatenate(acc[i][j]); cnt[i, j] = len(v)
                if len(v) > 40:
                    T[i, j] = np.median(v)
    # fill gaps by nearest valid
    bad = np.isnan(T)
    _, (ii, jj) = edt(bad, return_indices=True)
    T = T[ii, jj]
    return T, cnt


def lookup(T, coast, zsd):
    c = np.clip((np.clip(coast, -40, 60)+40)/2, 0, T.shape[0]-1)
    z = np.clip((np.clip(zsd, -40, 40)+40)/2, 0, T.shape[1]-1)
    return map_coordinates(T, [c.ravel(), z.ravel()], order=1, mode='nearest').reshape(coast.shape)


def target(lay, T):
    """Coarse relief from the OG height table.

    v1.6: the massif rise is ramped in from the zone boundary and the whole land is capped at the
    OG coarse grade (p95 ~0.55), so the plain runs into foothills instead of a wall (v1.5 capped
    only the plain, which left a 0.6-1.9 grade step at every massif foot)."""
    land, zone, rng = lay['land'], lay['zone'], lay['rng']
    coast = np.clip(ogdata.sd(land), -40, 60)
    zsd = np.clip(ogdata.sd(zone), -40, 40)
    base = lookup(T, coast, zsd)
    plain_part = lookup(T, coast, np.full_like(zsd, -40.))
    vary = np.clip(1.25+.3*noise(rng, 45), .9, 1.6)
    ramp = smooth((zsd+2)/18)
    tgt = gf(plain_part+(base-plain_part)*(1+(vary-1)*ramp), 5)
    # grade cap: OG plain grade deep in the plain, rising through the foothill band to the massif cap
    gcap = .12+(.55-.12)*smooth((zsd+8)/10)
    zz, xx = np.mgrid[:N, :N]+.5
    r = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in lay['beaches']], 0)
    beach = .8*np.exp(-(r/38)**2)*(np.abs(coast) < 10)
    # v1.7: the sea is met by a beach (only in the four harbour bays) or by a cliff - never by a low
    # meadow.  Outside the bays the coast rises 3.5-8 m within ~3.5 tiles to a plateau that runs
    # out slowly into the plain (OG cliff coasts), so the quilting picks OG rock-coast patches there.
    cliff = smooth((r-34)/22)
    ch = np.clip(5.5+1.4*noise(rng, 12), 3.5, 8.)
    plateau = cliff*ch*smooth(coast/3.5)*(1-smooth((coast-6)/70))
    tgt = np.where(land, np.maximum(tgt, plateau), tgt)
    gcap = np.maximum(gcap, 2.4*cliff*(coast < 5))
    tgt = np.where(land, lipschitz(tgt, land, gcap), tgt)
    return dict(coast=coast, zsd=zsd, coarse=gf(tgt, 1.5), beach=gf(beach, 2), cliff=cliff)


# LIP (perf task, plan.md 3e): the chamfer relaxation below allocates a padded copy and ~10 temporaries of the
# full grid on every one of its 56-93 iterations (measured: 41 ms per iteration at 1025^2, where the arithmetic
# is ~6 ms - the rest is allocation).  The buffers are hoisted out of the loop and every step writes into one of
# them with `out=`, which computes the same values in the same order: the same minimum over the same 8
# neighbours, the same `+g` / `+g*sqrt(2)`, the same `min(out, cand)` and the same convergence test.  Switch
# LIPSCHITZ_FAST_OFF=1 restores the allocating loop.
LIP_FAST = __import__('os').environ.get('LIPSCHITZ_FAST_OFF', '') != '1'


def lipschitz(f, mask, g):
    """Lower envelope min_y f(y)+g|x-y| over the mask (8-neighbour chamfer relaxation); g may vary per cell."""
    out = np.where(mask, f, np.inf)
    g = np.broadcast_to(np.asarray(g, float), f.shape)
    d2 = g*np.sqrt(2)
    if not LIP_FAST:
        for _ in range(600):
            prev = out
            p = np.pad(out, 1, constant_values=np.inf)
            cand = np.minimum.reduce([np.minimum.reduce([p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]])+g,
                                      np.minimum.reduce([p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]])+d2])
            out = np.where(mask, np.minimum(out, cand), np.inf)
            if np.array_equal(out, prev):
                break
        return np.where(mask, out, f)
    # Hoisted buffers: cur/nxt alternate (integer min is exact, so the interleaving changes nothing), p is the
    # padded view cur needs, t4/t8/cand are the temporaries the original allocated per iteration.
    p = np.full((f.shape[0]+2, f.shape[1]+2), np.inf)
    t4 = np.empty(f.shape)
    t8 = np.empty(f.shape)
    cand = np.empty(f.shape)
    inv = ~mask                                    # out stays inf outside the mask, so it is written there once
    cur = out
    nxt = np.empty(f.shape)
    nxt[inv] = np.inf
    for _ in range(600):
        p[1:-1, 1:-1] = cur                        # np.pad(cur, 1, constant_values=np.inf)
        np.minimum(p[1:-1, :-2], p[1:-1, 2:], out=t4)
        np.minimum(p[:-2, 1:-1], p[2:, 1:-1], out=t8)
        np.minimum(t4, t8, out=t4)
        np.add(t4, g, out=t4)                      # min4 + g
        np.minimum(p[:-2, :-2], p[:-2, 2:], out=t8)
        np.minimum(p[2:, :-2], p[2:, 2:], out=cand)
        np.minimum(t8, cand, out=t8)
        np.add(t8, d2, out=t8)                     # min8 + g*sqrt(2)
        np.minimum(t4, t8, out=cand)
        np.minimum(cur, cand, out=nxt)             # min(out, cand)
        nxt[inv] = np.inf                          # the reference keeps inf outside the mask every iteration
        same = np.array_equal(nxt, cur)
        cur, nxt = nxt, cur
        if same:
            break
    return np.where(mask, cur, f)


if __name__ == '__main__':
    from PIL import Image
    t = time.time()
    isl = ogdata.islands()
    T, cnt = height_table(isl)
    np.save(WORK/'v16-table.npy', T)
    lay = layout(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    tg = target(lay, T)
    img = np.zeros((N, N, 3), 'u1')
    img[:] = (20, 40, 90); img[lay['land']] = (110, 170, 90); img[lay['zone']] = (150, 135, 115)
    sh = np.clip(tg['coarse']*4, 0, 255).astype('u1')
    Image.fromarray(np.concatenate([img, np.stack([sh]*3, -1)], 1)).save(WORK/'v16-layout.png')
    print('peak', tg['coarse'].max(), time.time()-t)


# ---------------------------------------------------------------- quilting
PTS = np.arange(3, P, 7)[:6]


def dihedral(a, o):
    a = np.rot90(a, o % 4, axes=(0, 1))
    return a[:, ::-1] if o >= 4 else a


def features(coast, zsd, coarse, beach):
    return np.stack([np.clip(coast, -16, 24)/5., np.clip(zsd, -14, 16)/4., coarse/5., beach/.2], -1)


class Library:
    def __init__(self, isl, stride=8):
        self.isl = isl
        idx = np.arange(P*P).reshape(P, P)
        maps = [dihedral(idx, o)[PTS][:, PTS].ravel() for o in range(8)]
        desc, meta = [], []
        for k, I in enumerate(isl):
            n = I.n
            F = features(I.coast, I.zsd, I.coarse[1::2, 1::2], I.beach).reshape(n*n, 4)
            pos = np.arange(0, n-P+1, stride)
            z0, x0 = np.meshgrid(pos, pos, indexing='ij')
            z0, x0 = z0.ravel(), x0.ravel()
            # reject windows containing a source river (rivers are carved separately)
            ri = np.pad(np.cumsum(np.cumsum(I.river, 0), 1), ((1, 0), (1, 0)))
            rc = ri[z0+P, x0+P]-ri[z0, x0+P]-ri[z0+P, x0]+ri[z0, x0]
            keep = rc == 0
            z0, x0 = z0[keep], x0[keep]
            for o in range(8):
                lz, lx = divmod(maps[o], P)
                flat = (z0[:, None]+lz[None])*n+(x0[:, None]+lx[None])
                desc.append(F[flat].reshape(len(z0), -1))
                meta.append(np.column_stack([np.full(len(z0), k), z0, x0, np.full(len(z0), o)]))
        self.desc = np.concatenate(desc).astype(np.float32)
        self.meta = np.concatenate(meta)
        self.norm = (self.desc**2).sum(1)
        self.res = [((I.h-I.coarse)[1::2, 1::2]).astype(np.float32) for I in isl]
        self.col = []
        for I in isl:
            A, D = I.mats()
            self.col.append((material_rgb(np.asarray(A[4::8, 4::8]), np.asarray(D[2::4, 2::4]), 1)/30).astype(np.float32))
        print('library', self.desc.shape)

    def patch(self, arrname, m, scale=1):
        k, z0, x0, o = m
        I = self.isl[k]
        a = getattr(I, arrname) if isinstance(arrname, str) else arrname[k]
        s = scale
        sub = a[z0*s:(z0+P)*s+(1 if a.shape[0] % 2 else 0), x0*s:(x0+P)*s+(1 if a.shape[0] % 2 else 0)]
        return dihedral(sub, o)


def min_cut(err, axis):
    """Minimum-error boundary through an overlap strip; returns mask of cells taken from the new patch."""
    e = err if axis == 1 else err.T            # seam runs top->bottom through columns
    rows, cols = e.shape
    cost = e.copy()
    for r in range(1, rows):
        prev = cost[r-1]
        best = np.minimum(prev, np.minimum(np.r_[np.inf, prev[:-1]], np.r_[prev[1:], np.inf]))
        cost[r] += best
    take = np.zeros_like(e, bool)
    c = int(np.argmin(cost[-1]))
    for r in range(rows-1, -1, -1):
        take[r, c:] = True
        if r:
            lo, hi = max(c-1, 0), min(c+2, cols)
            c = lo+int(np.argmin(cost[r-1, lo:hi]))
    return take if axis == 1 else take.T


def _gather_maps(lib):
    """R2 speed: flat buffers of the three quilt layers and the dihedral index maps, so the 80 candidate patches of
    a quilt cell are fetched with one fancy index each (same values as Library.patch, cached on the library)."""
    g = getattr(lib, '_r2_gather', None)
    if g is not None:
        return g
    idx = np.arange(P*P).reshape(P, P)
    LZ, LX = np.divmod(np.stack([dihedral(idx, o) for o in range(8)]), P)

    def flat(arrs):
        offs, ws, parts, o = [], [], [], 0
        for a in arrs:
            if a.shape[0] % 2 or a.shape[0] != a.shape[1]:
                return None                       # Library.patch would cut P+1 windows: keep the reference path
            offs.append(o)
            ws.append(a.shape[1])
            parts.append(a.reshape((a.shape[0]*a.shape[1],)+a.shape[2:]))
            o += a.shape[0]*a.shape[1]
        return np.concatenate(parts), np.array(offs, np.int64), np.array(ws, np.int64)
    bufs = dict(res=flat(lib.res), rockw=flat([I.rockw for I in lib.isl]), col=flat(lib.col))
    g = None if any(b is None for b in bufs.values()) else (LZ, LX, bufs)
    lib._r2_gather = g
    return g


def _gather(g, name, meta):
    LZ, LX, bufs = g
    buf, off, w = bufs[name]
    k, z0, x0 = (meta[:, i][:, None, None] for i in range(3))
    o = meta[:, 3]
    return buf[off[k]+(z0+LZ[o])*w[k]+x0+LX[o]]


def quilt(lib, tg, rng, verbose=True):
    """OG patch quilt.  R2: same candidates, same scores and the same rng draws as the reference loop
    (quilt_reference), but the 80 candidate patches per cell are gathered and compared in one batch."""
    g = _gather_maps(lib)
    if g is None:
        return quilt_reference(lib, tg, rng, verbose)
    grid = list(range(0, N-P+STEP, STEP))
    size = grid[-1]+P
    pad = lambda a: np.pad(a, ((0, size-N), (0, size-N)), mode='edge')
    F = features(pad(tg['coast']), pad(tg['zsd']), pad(tg['coarse']), pad(tg['beach']))
    zsd_p, coast_p = pad(tg['zsd']), pad(tg['coast'])
    # float32 desc @ float64 q casts the whole 300k x 144 library on every cell (~70 ms); cast once instead
    # (same float64 product, bit-identical; +345 MB while quilting)
    desc64 = lib.desc.astype(np.float64) if F.dtype == np.float64 else None
    res_out = np.zeros((size, size), np.float32)
    rock_out = np.zeros((size, size), np.float32)
    col_out = np.zeros((size, size, 3), np.float32)
    filled = np.zeros((size, size), bool)
    labels = np.full((size, size), -1)
    placed, used = [], []
    for gz in grid:
        for gx in grid:
            q = F[gz:gz+P, gx:gx+P][PTS][:, PTS].reshape(-1)
            d = lib.norm-2*(desc64@q if q.dtype == np.float64 else lib.desc@q)+(q**2).sum()
            cand = np.argpartition(d, 80)[:80]
            best, bscore = None, np.inf
            region = (slice(gz, gz+P), slice(gx, gx+P))
            ov = filled[region]
            plain_t = (zsd_p[region] < -5) & (coast_p[region] > 6)
            meta = lib.meta[cand]
            pt_any, ov_any = plain_t.any(), ov.any()
            RW = _gather(g, 'rockw', meta) if (pt_any or ov_any) else None
            if pt_any:
                t_plain = [row.mean() for row in RW[:, plain_t]]
            if ov_any:
                R = _gather(g, 'res', meta)
                C = _gather(g, 'col', meta)
                E = (R-res_out[region])**2/4+(RW-rock_out[region])**2*2+((C-col_out[region])**2).sum(-1)
                t_ov = [row.mean() for row in E[:, ov]]
            if used:
                U = np.array(used)
                near = ((U[None, :, 0] == meta[:, None, 0]) & (np.abs(U[None, :, 1]-meta[:, None, 1]) < 36) &
                        (np.abs(U[None, :, 2]-meta[:, None, 2]) < 36)).sum(1)
            for j, c in enumerate(cand):
                m = meta[j]
                score = d[c]/len(q)
                if pt_any:
                    score += 6*t_plain[j]
                if ov_any:
                    score += 3*t_ov[j]
                if used:
                    for _ in range(int(near[j])):
                        score += 1.5
                score += .05*rng.random()
                if score < bscore:
                    best, bscore = m, score
            m = best
            r = lib.patch(lib.res, m)
            rw = lib.patch('rockw', m)
            cl = lib.patch(lib.col, m)
            e = (r-res_out[region])**2/4+(rw-rock_out[region])**2*2+((cl-col_out[region])**2).sum(-1)
            take = np.ones((P, P), bool)
            if gx > 0:
                take[:, :OV] &= min_cut(e[:, :OV], 1)
            if gz > 0:
                take[:OV, :] &= min_cut(e[:OV, :], 0)
            take |= ~ov
            idx = len(placed)
            labels[region][take] = idx
            res_out[region][take] = r[take]
            rock_out[region][take] = rw[take]
            col_out[region][take] = cl[take]
            filled[region] = True
            placed.append(tuple(int(v) for v in m)+(gz, gx))
            used.append(tuple(int(v) for v in m[:3]))
        if verbose:
            print('row', gz, f'{bscore:.2f}', flush=True)
    return labels, placed, size


def quilt_reference(lib, tg, rng, verbose=True):
    """The 1.6-1.12 / Generator 3 quilt loop (reference for the R2 batch version)."""
    grid = list(range(0, N-P+STEP, STEP))
    size = grid[-1]+P
    pad = lambda a: np.pad(a, ((0, size-N), (0, size-N)), mode='edge')
    F = features(pad(tg['coast']), pad(tg['zsd']), pad(tg['coarse']), pad(tg['beach']))
    res_out = np.zeros((size, size), np.float32)
    rock_out = np.zeros((size, size), np.float32)
    col_out = np.zeros((size, size, 3), np.float32)
    filled = np.zeros((size, size), bool)
    labels = np.full((size, size), -1)
    placed, used = [], []
    for gz in grid:
        for gx in grid:
            q = F[gz:gz+P, gx:gx+P][PTS][:, PTS].reshape(-1)
            d = lib.norm-2*lib.desc@q+(q**2).sum()
            cand = np.argpartition(d, 80)[:80]
            best, bscore = None, np.inf
            region = (slice(gz, gz+P), slice(gx, gx+P))
            ov = filled[region]
            plain_t = tg['zsd'][gz:gz+P, gx:gx+P] if gz+P <= N and gx+P <= N else np.pad(tg['zsd'], ((0, size-N), (0, size-N)), mode='edge')[gz:gz+P, gx:gx+P]
            plain_t = (plain_t < -5) & ((np.pad(tg['coast'], ((0, size-N), (0, size-N)), mode='edge')[gz:gz+P, gx:gx+P]) > 6)
            for c in cand:
                m = lib.meta[c]
                score = d[c]/len(q)
                if plain_t.any():          # v1.7: no rocky knolls / rock bands inside the building plains
                    score += 6*lib.patch('rockw', m)[plain_t].mean()
                if ov.any():
                    r = lib.patch(lib.res, m)
                    rw = lib.patch('rockw', m)
                    e = (r-res_out[region])**2/4+(rw-rock_out[region])**2*2+((lib.patch(lib.col, m)-col_out[region])**2).sum(-1)
                    score += 3*e[ov].mean()
                for (k2, z2, x2) in used:
                    if k2 == m[0] and abs(z2-m[1]) < 36 and abs(x2-m[2]) < 36:
                        score += 1.5
                score += .05*rng.random()
                if score < bscore:
                    best, bscore = m, score
            m = best
            r = lib.patch(lib.res, m)
            rw = lib.patch('rockw', m)
            cl = lib.patch(lib.col, m)
            e = (r-res_out[region])**2/4+(rw-rock_out[region])**2*2+((cl-col_out[region])**2).sum(-1)
            take = np.ones((P, P), bool)
            if gx > 0:
                take[:, :OV] &= min_cut(e[:, :OV], 1)
            if gz > 0:
                take[:OV, :] &= min_cut(e[:OV, :], 0)
            take |= ~ov
            idx = len(placed)
            labels[region][take] = idx
            res_out[region][take] = r[take]
            rock_out[region][take] = rw[take]
            col_out[region][take] = cl[take]
            filled[region] = True
            placed.append(tuple(int(v) for v in m)+(gz, gx))
            used.append(tuple(int(v) for v in m[:3]))
        if verbose:
            print('row', gz, f'{bscore:.2f}', flush=True)
    return labels, placed, size


# ---------------------------------------------------------------- composition
def compose(lib, labels, placed, size, tg):
    isl = lib.isl
    S2 = 2*size+1
    num = {k: np.zeros((S2, S2)) for k in ('res', 'gdisp', 'rdisp')}
    den = np.zeros((S2, S2))
    alpha = np.zeros((8*size, 8*size), np.uint32)
    ids = np.zeros((4*size, 4*size), np.uint32)
    grit = np.zeros((2*size, 2*size), np.uint8)       # decoded GritMap2 red channel, 2 texels per tile
    trees = np.zeros((size, size), bool)
    rockw = np.zeros((size, size), np.float32)
    zone_src = np.zeros((size, size), bool)
    area = np.zeros((size, size), np.uint16)
    res_s = [(I.h-I.coarse).astype(np.float32) for I in isl]
    mats = {}
    # v1.7: material / grit seams between patches are decided at the material-id resolution
    # (4 per tile) with a smooth weight plus noise - no tile staircases along beaches and rock edges
    Q = 4
    rngq = np.random.default_rng(len(placed))
    jit = gf(rngq.standard_normal((Q*size, Q*size)).astype(np.float32), 2.4, mode='wrap'); jit /= jit.std()
    best4 = np.full((Q*size, Q*size), -np.inf, np.float32)
    q = np.arange(2*P+1)/2-.5
    # CO (perf task): the two sampling grids depend only on Q, P and size, but were rebuilt with np.meshgrid for
    # every one of the ~289 patches - 30k + 105k float64 coordinates each.  Built once here; identical values.
    GQ = np.meshgrid((np.arange(Q*P)+.5)/Q-.5, (np.arange(Q*P)+.5)/Q-.5, indexing='ij')
    GH = np.meshgrid(q, q, indexing='ij')
    for p, (k, z0, x0, o, gz, gx) in enumerate(placed):
        I = isl[k]
        if k not in mats:
            mats.clear(); mats[k] = I.mats()
        A, D = mats[k]
        reg = (slice(gz, gz+P), slice(gx, gx+P))
        take = labels[reg] == p
        if not take.any():
            continue
        m = (k, z0, x0, o)
        # hard-copied layers, ragged sub-tile seams
        ind = np.zeros((P+8, P+8), np.float32); ind[4:-4, 4:-4] = take
        wq = gf(ind, 1.0)[4:-4, 4:-4]
        wq = map_coordinates(wq, GQ, order=1, mode='nearest')
        r4 = (slice(Q*gz, Q*(gz+P)), slice(Q*gx, Q*(gx+P)))
        wq = wq+.22*jit[r4]
        t4 = wq > best4[r4]
        best4[r4][t4] = wq[t4]
        sub = dihedral(np.asarray(A[8*z0:8*(z0+P), 8*x0:8*(x0+P)]), o)
        t8 = t4.repeat(2, 0).repeat(2, 1)
        alpha[8*gz:8*(gz+P), 8*gx:8*(gx+P)][t8] = sub[t8]
        sub = dihedral(np.asarray(D[4*z0:4*(z0+P), 4*x0:4*(x0+P)]), o)
        ids[4*gz:4*(gz+P), 4*gx:4*(gx+P)][t4] = sub[t4]
        sub = dihedral(I.grit2[2*z0:2*(z0+P), 2*x0:2*(x0+P)], o)
        t2 = t4[1::2, 1::2]
        grit[2*gz:2*(gz+P), 2*gx:2*(gx+P)][t2] = sub[t2]
        for arr, name in ((trees, 'trees'), (rockw, 'rockw'), (zone_src, 'zone'), (area, 'area')):
            arr[reg][take] = lib.patch(name, m)[take]
        # feathered sample layers
        ind = np.zeros((P+8, P+8)); ind[4:-4, 4:-4] = take
        w = gf(ind, 1.2)[4:-4, 4:-4]
        ws = map_coordinates(w, GH, order=1, mode='nearest')
        ws *= map_coordinates(take.astype(float), np.meshgrid(q, q, indexing='ij'), order=1, mode='nearest') > 0 if False else 1
        sl = (slice(2*gz, 2*(gz+P)+1), slice(2*gx, 2*(gx+P)+1))
        den[sl] += ws
        num['res'][sl] += ws*lib.patch(res_s, m, 2)
        num['gdisp'][sl] += ws*lib.patch('gdisp', m, 2)
        num['rdisp'][sl] += ws*lib.patch('rdisp', m, 2)
    den = np.maximum(den, 1e-6)
    n2 = 2*N+1
    zz = np.arange(n2)/2-.5
    coarse = map_coordinates(tg['coarse'], np.meshgrid(zz, zz, indexing='ij'), order=1, mode='nearest')
    # open sea: no OG residual (patches from the edges of the source maps carried ridges/shelves)
    cz = map_coordinates(tg['coast'], np.meshgrid(zz, zz, indexing='ij'), order=1, mode='nearest')
    # v1.8: the OG residual is faded out within ~4 tiles of the waterline, so the shoreline follows the
    # smooth layout contour instead of the source patches' own little capes and notches (cliff coasts
    # keep 40 % of it for rocky faces - too little to move the waterline on their steep rise)
    cl = map_coordinates(tg['cliff'], np.meshgrid(zz, zz, indexing='ij'), order=1, mode='nearest')
    att = smooth((np.abs(cz)-.5)/4)
    att = att+(1-att)*.4*cl
    h = coarse+(num['res']/den)[:n2, :n2]*smooth((cz+34)/16)*att
    return dict(h=h, gdisp=np.rint(num['gdisp']/den)[:n2, :n2].astype('<i2'),
                rdisp=np.clip(np.rint(num['rdisp']/den), 0, 255)[:n2, :n2].astype('u1'),
                alpha=alpha[:8*N, :8*N], ids=ids[:4*N, :4*N], grit=grit[:2*N, :2*N], trees=trees[:N, :N],
                rockw=rockw[:N, :N], zone_src=zone_src[:N, :N], area=area[:N, :N], labels=labels[:N, :N], placed=placed)


COLORS = {7: (196, 178, 140), 11: (214, 196, 152), 6: (170, 160, 140), 3: (160, 150, 130), 24: (140, 112, 78),
          0: (110, 95, 70), 14: (186, 178, 162), 2: (204, 196, 182), 1: (96, 138, 58), 5: (120, 92, 140),
          13: (62, 100, 44), 15: (160, 152, 140), 4: (120, 120, 120), 10: (150, 150, 150), 22: (150, 150, 82),
          23: (162, 152, 92), 19: (182, 166, 130), 17: (150, 140, 120), 8: (140, 135, 125), 21: (140, 140, 130),
          25: (130, 130, 120), 9: (132, 126, 116), 20: (60, 90, 70)}


def material_rgb(alpha, ids, step=4):
    """Approximate albedo by sequential alpha blending of the six layers (layer 0 at the bottom)."""
    a = alpha[::step, ::step]
    if ids.shape == alpha.shape:
        i = ids[::step, ::step]
    else:
        i = ids[::step//2, ::step//2] if step >= 2 else ids.repeat(2, 0).repeat(2, 1)
    lut = np.zeros((32, 3)); [lut.__setitem__(k, v) for k, v in COLORS.items()]
    rgb = np.zeros(a.shape+(3,))
    for layer in range(6):
        al = ((a >> (5*layer)) & 31)[..., None]/31
        rgb = rgb*(1-al)+lut[(i >> (5*layer)) & 31]*al
    return rgb


def preview_rgb(out, light=(1, -1)):
    """Preview pixels as a uint8 (H, W, 3) array.  PV (perf task, plan.md 2b): split out of preview() so a caller
    that has to keep drawing on the preview need not save it to PNG and decode it again (see
    build_sinus_viridis_16.preview_image).  The values are exactly the ones preview() used to write."""
    h = out['h']
    gz, gx = np.gradient(h, .5)
    nx, nz = -gx, -gz
    shade = np.clip(.75+.35*(nx*light[0]+nz*light[1])/np.sqrt(1+gx**2+gz**2), .2, 1.3)
    rgb = material_rgb(out['alpha'], out['ids'], 4)          # 2 px per tile
    s = map_coordinates(shade, np.meshgrid(np.arange(rgb.shape[0])+.5, np.arange(rgb.shape[1])+.5, indexing='ij'), order=1)
    rgb = rgb*s[..., None]
    sea = map_coordinates(h, np.meshgrid(np.arange(rgb.shape[0])+.5, np.arange(rgb.shape[1])+.5, indexing='ij'), order=1)
    deep = np.clip(-sea/12, 0, 1)[..., None]
    water = sea[..., None] < 0
    rgb = np.where(water, rgb*.35*(1-deep)+np.array([30, 70, 110])*(.65+.35*deep), rgb)
    tr = out['trees'].repeat(2, 0).repeat(2, 1)
    rgb[tr] = rgb[tr]*.55+np.array([30, 60, 25])*.45
    return np.clip(rgb, 0, 255).astype('u1')


def preview(out, path, light=(1, -1)):
    from PIL import Image
    Image.fromarray(preview_rgb(out, light)).save(path)


def run(seed=7, verbose=True):
    isl = ogdata.islands()
    T = np.load(WORK/'v16-table.npy') if (WORK/'v16-table.npy').exists() else height_table(isl)[0]
    lay = layout(seed, verbose=verbose)
    tg = target(lay, T)
    lib = Library(isl)
    rng = np.random.default_rng(seed*7+1)
    t = time.time()
    labels, placed, size = quilt(lib, tg, rng, verbose=False)
    if verbose:
        print('quilt', round(time.time()-t, 1), 's,', len(placed), 'patches')
    out = compose(lib, labels, placed, size, tg)
    out.update(lay=lay, tg=tg)
    return out
