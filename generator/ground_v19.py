"""v1.9: ground tint (tintmaps) like the OG islands instead of procedural noise blotches.

Up to 1.8 the tint maps were a random Gaussian noise field (pink/green blotches 5-10 tiles across,
unrelated to the ground) - the in-game "fleckige Bodentexturen".  The offline renderer never showed
it because it does not apply tints.  OG tint maps follow the terrain: plains greenish with a fine
grain, massifs cooler/blue, dark lines along coasts and rivers.

1.9 tint = smooth class colours measured on the OG islands (plain / massif rock / beach / sea, blended
with the same weights our terrain uses) + the fine grain (< ~2 tiles) of the quilted OG patches,
with the source coast/river lines masked out of that grain.
"""
from pathlib import Path

import numpy as np
from PIL import Image

import ogdata  # noqa: E402  (puts scipy / native_io on sys.path)
from scipy.ndimage import gaussian_filter as gf, zoom

ROOT = Path(__file__).resolve().parent
PX = 8
# OG land tint, pooled over the ten consistently painted sources (mean / std per channel)
POOL_MU, POOL_SD = np.array([117.6, 132.7, 134.1]), np.array([7.0, 11.0, 4.7])
ODD = {'roman_island_large_07': 'match', 'roman_island_large_09': None}                                  # tint texels per tile at level 2 (512 px per 64 tiles)
CACHE = ROOT/'work/og-cache'


def og_tint(name):
    """Assembled level-2 tint map of an OG island, (8n, 8n, 3) uint8, row = z."""
    f = CACHE/f'{name}-tint2.npy'
    if f.exists():
        return np.load(f)
    d = next((ROOT/'work/og-islands').rglob(f'{name}/tintmaps/2'))
    I = ogdata.Island(name)
    k = I.n//64
    out = np.zeros((k*512, k*512, 3), np.uint8)
    have = np.zeros((k*512, k*512), bool)
    for col in range(k):
        for row in range(k):
            f2 = d/f'{col}x{row}.dds'
            if f2.exists():           # open-sea blocks have no tint file
                out[row*512:(row+1)*512, col*512:(col+1)*512] = np.asarray(Image.open(f2).convert('RGB'))
                have[row*512:(row+1)*512, col*512:(col+1)*512] = True
    deep = (I.th <= -4).repeat(PX, 0).repeat(PX, 1) & have
    out[~have] = np.median(out[deep], 0).astype(np.uint8)
    np.save(f, out)
    return out


def classes(I):
    """Per-tile class weights of an OG island (plain, rock, beach, sea) - the same cues our terrain has."""
    th = I.th
    sea = th <= 0
    rock = np.clip((I.rockw-.2)/.5, 0, 1)*~sea
    beach = np.clip(I.beach*3, 0, 1)*~sea*(1-rock)
    plain = (~sea)*(1-rock)*(1-beach)
    return np.stack([plain, rock, beach, sea.astype(float)], -1)


def measure(names=None):
    """Class colours (weighted least squares of the 1-tile mean tint on the class weights) and the
    fine-grain amplitude, per OG island and pooled."""
    names = names or [n for n in ogdata.NAMES if n not in ODD]
    A, B, rows = [], [], []
    for nm in names:
        I = ogdata.Island(nm)
        t = og_tint(nm).astype(np.float32)
        n = I.n
        tile = t.reshape(n, PX, n, PX, 3).mean((1, 3))
        W = classes(I)
        A.append(W.reshape(-1, 4)); B.append(tile.reshape(-1, 3))
        fine = t-zoom(gf(tile, (1.5, 1.5, 0)), (PX, PX, 1), order=1)
        land = (I.th > 0) & (I.coast > 4) & (I.rdist > 5)
        m = land.repeat(PX, 0).repeat(PX, 1)
        rows.append((nm, fine[m].std(0).round(2).tolist()))
    A, B = np.concatenate(A), np.concatenate(B)
    C = np.linalg.lstsq(A, B, rcond=None)[0]
    return C, rows


def _save_once(f, a):
    """Atomic cache write; parallel workers may race, the first complete file wins (same content anyway)."""
    import os
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp.npy')
    np.save(tmp, a)
    try:
        tmp.replace(f)
    except OSError:                                       # target exists and is memory-mapped elsewhere
        tmp.unlink()


def tint_source(name):
    """R2 speed: the OG tint and its 8x zoomed coast/river mask of one source island as read-only memory maps
    (disk cache work/og-cache/<name>-tint2.npy, <name>-tintok.npy), plus the large_07 recolouring (mu, sd).
    quilt_tint used to reload the island and re-zoom the mask on every source switch (~270 times per build,
    2/3 of the build time).  Values are the same arrays as before, only cached; each patch reads its window."""
    og_tint(name)                                         # builds <name>-tint2.npy if missing
    t = np.load(CACHE/f'{name}-tint2.npy', mmap_mode='r')
    f = CACHE/f'{name}-tintok.npy'
    fn = CACHE/f'{name}-tintnorm.npy'
    if not f.exists() or (ODD.get(name) == 'match' and not fn.exists()):
        I = ogdata.Island(name)
        ok = np.clip((np.minimum(I.coast, I.rdist)-4)/3, 0, 1)
        if name in ODD and ODD[name] is None:            # large_09 is not painted at all
            ok = ok*0
        if ODD.get(name) == 'match':                     # large_07 is tinted magenta
            tf = np.asarray(t).astype(np.float32)
            land = ((I.th > 0) & (I.coast > 4)).repeat(PX, 0).repeat(PX, 1)
            _save_once(fn, np.stack([tf[land].mean(0), tf[land].std(0)]))
            del tf
        _save_once(f, zoom(ok.astype(np.float32), PX, order=1))
    norm = np.load(fn) if ODD.get(name) == 'match' else None
    return t, np.load(f, mmap_mode='r'), norm


def quilt_tint_ref(d, C):
    """Tint for the new island (8 px per tile): class colours from our own terrain + OG fine grain."""
    import island_v16 as iv
    N = iv.N
    h = d['h']
    th = h[1::2, 1::2]
    sea = th <= 0
    rock = np.clip((d['rockw']-.2)/.5, 0, 1)*~sea
    beach = np.clip(d.get('beachw', np.zeros_like(th))*3, 0, 1)*~sea*(1-rock)
    plain = (~sea)*(1-rock)*(1-beach)
    W = np.stack([plain, rock, beach, sea.astype(float)], -1)
    W = gf(W, (1.2, 1.2, 0))
    base = (W.reshape(-1, 4)@C).reshape(N, N, 3)
    base = zoom(base, (PX, PX, 1), order=1)
    # the OG tint of the quilted patches - the same patches and transforms as the materials, so tint
    # and ground match like on the OG islands (OG plain tint varies MORE than our 1.8 noise, G std ~9
    # vs 4 at 2-tile blocks, but it follows the materials).  Source coast / river lines are masked out.
    num = np.zeros((PX*N, PX*N, 3), np.float32)
    den = np.zeros((PX*N, PX*N), np.float32)
    vnum = np.zeros((PX*N, PX*N), np.float32)
    cache = {}
    labels = d['labels']
    P = iv.P
    for p, (k, z0, x0, o, gz, gx) in enumerate(d['placed']):
        if gz >= N or gx >= N:
            continue
        take = np.zeros((P, P), bool)
        lt = labels[gz:gz+P, gx:gx+P] == p
        take[:lt.shape[0], :lt.shape[1]] = lt
        if not take.any():
            continue
        nm = ogdata.NAMES[k]
        if nm not in cache:
            cache[nm] = tint_source(nm)
        src, ok, norm = cache[nm]
        win = (slice(PX*z0, PX*(z0+P)), slice(PX*x0, PX*(x0+P)))
        sub = src[win].astype(np.float32)
        if norm is not None:
            sub = (sub-norm[0])/norm[1]*POOL_SD+POOL_MU
        sub = iv.dihedral(sub, o)
        oks = iv.dihedral(ok[win], o)
        hz, wx = min(P, N-gz), min(P, N-gx)
        ind = np.zeros((P+8, P+8), np.float32); ind[4:-4, 4:-4] = take
        w = zoom(gf(ind, 1.2)[4:-4, 4:-4], PX, order=1)[:PX*hz, :PX*wx]
        sl = (slice(PX*gz, PX*(gz+hz)), slice(PX*gx, PX*(gx+wx)))
        num[sl] += w[..., None]*sub[:PX*hz, :PX*wx]
        den[sl] += w
        vnum[sl] += w*oks[:PX*hz, :PX*wx]
    og = num/np.maximum(den, 1e-6)[..., None]
    v = vnum/np.maximum(den, 1e-6)
    vraw = v
    # our own coast, river and repainted shore: class colours there (no source lines, no sea tint on land)
    from scipy.ndimage import distance_transform_edt as edt
    away = np.clip((np.minimum(edt(~sea), d['river_dist'][1::2, 1::2])-4)/3, 0, 1)
    v = gf(v*zoom(away.astype(np.float32), PX, order=1), PX*.6)
    tint = base*(1-v[..., None])+og*v[..., None]
    if B1_TINT['on']:
        tint = tint+(1-v[..., None])*b1_grain_fill(og, vraw, ~sea)
    return np.clip(np.rint(tint), 0, 255).astype(np.uint8)


# P4 (task f5bfd18914): the continent K computes this tint twice - in the build stage (build_sinus_viridis_16) and
# again in the export stage (kontinent_r4.export768), both from the same terrain.pkl fields and class colours.  For
# class K the result is kept in the P2b cache folder (p2b_cache.folder()/p4-tint, newest P4_TINT_KEEP files) under a
# blake2b key over every input quilt_tint reads (d fields, C, module constants, the source of this module and of
# island_v16); the second call with the same key loads it (np.save / np.load: the same bytes).  Other classes and
# P4_OFF=1 compute as before.
import os  # noqa: E402
P4_OFF = os.environ.get('P4_OFF', '') == '1'
P4_TINT_KEEP = 2
P4_STATS = {'tint_hit': 0, 'tint_miss': 0}


def _p4_tint_key(d, C):
    import hashlib
    import pickle
    import island_v16 as iv
    hb = hashlib.blake2b(digest_size=20)

    def arr(a):
        a = np.ascontiguousarray(a)
        hb.update(repr((a.dtype.str, a.shape)).encode())
        hb.update(memoryview(a).cast('B'))
    for k in ('h', 'rockw', 'labels', 'river_dist'):
        arr(d[k])
    if 'beachw' in d:
        arr(d['beachw'])
    else:
        hb.update(b'beachw: default')
    hb.update(pickle.dumps(d['placed'], protocol=4))    # complete (repr would elide long arrays)
    arr(np.asarray(C))
    hb.update(repr((PX, iv.N, iv.P, B1_TINT['on'], B1_SHIFTS, POOL_MU.tolist(), POOL_SD.tolist(), sorted(ODD.items()),
                    list(ogdata.NAMES), str(CACHE))).encode())
    for f in (__file__, iv.__file__):
        hb.update(Path(f).read_bytes())
    return hb.hexdigest()


def _p4_tint_dir():
    try:
        import p2b_cache
        f = Path(p2b_cache.folder())/'p4-tint'
        f.mkdir(parents=True, exist_ok=True)
        return f
    except Exception:
        return None


def quilt_tint(d, C):
    """Tint for the new island (8 px per tile): class colours from our own terrain + OG fine grain."""
    if P4_OFF or os.environ.get('N4_CLASS') != 'K':
        return quilt_tint_ref(d, C)
    folder = _p4_tint_dir()
    if folder is None:
        return quilt_tint_ref(d, C)
    key = _p4_tint_key(d, C)
    f = folder/f'{key}.npy'
    if f.exists():
        try:
            out = np.load(f)
        except Exception:                                 # torn / foreign file: computed again below
            out = None
        if out is not None:
            P4_STATS['tint_hit'] += 1
            try:
                os.utime(f)
            except OSError:
                pass
            return out
    out = quilt_tint_ref(d, C)
    P4_STATS['tint_miss'] += 1
    try:
        tmp = f.with_name(f'{key}.{os.getpid()}.tmp.npy')
        np.save(tmp, out)
        os.replace(tmp, f)
        keep = sorted((q for q in folder.glob('*.npy') if not q.name.endswith('.tmp.npy')),
                      key=lambda q: q.stat().st_mtime, reverse=True)
        for q in keep[P4_TINT_KEEP:]:
            if q != f:
                q.unlink()
    except OSError:
        pass
    return out


# B1 (report b1-fluesse): where the OG tint grain is masked (v < 1: patches from the unpainted large_09, the source
# coast / river lines, our own coast and river band) the tint was the bare class colour - flat, untextured areas
# in the shape of whole quilt patches next to grainy ground (tester: 'geometrische quadratische Flecken').  The
# deficit (1 - v) now carries the grain and mottling (< ~4 tiles) of valid OG tint from shifted positions of the same
# quilted map (deterministic shifts), so the grain runs everywhere like on the painted OG islands.
B1_TINT = {'on': True}
B1_SHIFTS = ((37, 11), (-23, 41), (53, -29), (-47, -17), (19, -61), (71, 5), (-67, 33), (29, 79))


def b1_grain_fill(og, vraw, land):
    full = og.shape[0]
    valid = (vraw > .9).astype(np.float32)
    fill = np.zeros(og.shape, np.float32)
    have = np.zeros(valid.shape, np.float32)
    ws = []
    for dz, dx in B1_SHIFTS:                    # donor weights first (shared by the three channels)
        sh = (dz*PX % full, dx*PX % full)
        w = np.roll(valid, sh, (0, 1))*(1-have)
        ws.append((sh, w))
        have += w
        if have.min() > .99:
            break
    for c in range(3):                          # float32, one channel at a time (memory: parallel builds)
        ch = og[..., c].astype(np.float32)
        grain = (ch-gf(ch, PX*4.))*valid
        for sh, w in ws:
            fill[..., c] += np.roll(grain, sh, (0, 1))*w
        del grain, ch
    landp = zoom(land.astype(np.float32), PX, order=1)
    m = gf(have*landp, PX*.5)
    return fill*m[..., None]


def write_tints(tint, GD, write, dds, SIZE=512):
    """All six tint levels (level k: 16*2^k tiles per 512 px image) and the embedded 512 px base map."""
    img = Image.fromarray(tint)
    full = tint.shape[0]
    for lvl in range(6):
        span = 16*2**lvl
        px = span*full//SIZE
        for row in range(SIZE//span):
            for col in range(SIZE//span):
                crop = img.crop((col*px, row*px, (col+1)*px, (row+1)*px)).resize((512, 512), Image.Resampling.BILINEAR)
                write(GD/'tintmaps'/str(lvl)/f'{col}x{row}.dds', dds(crop))
    return dds(img.resize((512, 512), Image.Resampling.LANCZOS))[128:]


def patchiness(img, mask, scales=(2, 4, 8, 16, 32), px=1):
    """Std of block means (luminance) at several block sizes in tiles, inside mask (fraction >= .9)."""
    a = np.asarray(img, np.float32)
    lum = a[..., :3]@np.array([.299, .587, .114], np.float32) if a.ndim == 3 else a
    out = {}
    for s in scales:
        b = s*px
        H = lum.shape[0]//b*b
        L = lum[:H, :H].reshape(H//b, b, H//b, b).mean((1, 3))
        M = mask[:H, :H].reshape(H//b, b, H//b, b).mean((1, 3)) >= .9
        out[s] = round(float(L[M].std()), 2) if M.sum() > 8 else None
    return out
