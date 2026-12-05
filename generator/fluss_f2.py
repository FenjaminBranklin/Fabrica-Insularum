"""F2: river course metrics (inland crossing vs. running parallel along a coastal massif wall).

One metric core works on any island representation:
  stem_metrics(path, sea, height, massif) with path = (z, x) tile points ordered source -> mouth.

Per main river (stem = geodesic longest path of a river system from its mouth to its farthest source):
  L        stem length in tiles
  par_c    share of the stem length whose flow direction is within 30 deg of the local coast tangent
           (|t . n_coast| < 0.5), counted only where the coast direction is defined (dsea <= 90 and |grad dsea| > .35)
  par_f    share running within 30 deg of a massif flank contour within 20 tiles of the massif
  riegel   share of the stem behind a massif wall: the straight line to the nearest sea crosses >= 3 massif tiles
  riegel_h (info) same with a height wall: the line rises >= 6 m above the river point
  wall     MAIN: share running coast- or flank-parallel (30 deg) while a massif stands between river and sea
  par      share that is coast-parallel AND (behind a wall OR along a flank OR <= 30 tiles from the sea)
           <- the the tester picture f1-1 / f1-3 (and the plain coast-parallel run of the task title)
  eff      net approach to the sea per length: (dsea(source) - dsea(mouth+25)) / length
  src_in   dsea(source) / max dsea of the island (how far inland the source sits)
The mouth (last 25 tiles) and the source head (first 10 tiles) are excluded from the shares.
A stem is 'quer' (crosses the inland) when wall <= WALL_MAX and par <= PAR_MAX (score() <= 1).

Massif placement per island: peak_coast = mean dsea of the massif tiles / max dsea, coast_massif = share of the
coastline (land tiles <= 3 from the sea) that touches massif within 12 tiles.

usage: python fluss_f2.py og                 -> all 27 OG Latium pool islands
       python fluss_f2.py <dir|a7m> ...      -> exported builds
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE/'work/python-packages'))
import numpy as np  # noqa: E402
from scipy.ndimage import (binary_opening, distance_transform_edt as edt, gaussian_filter, label,
                           map_coordinates, maximum_filter)

BASE = Path(__file__).resolve().parent
PAR_MAX = .40          # OG max .353 (L01, flank-parallel only); F1 XL-0001/XL-0008 .46/1.0
WALL_MAX = .20         # main limit: OG max .087 (L02); the tester f1-1 XL-0008 N .556, f1-3 XL-0001 W/E .313/.312,
                       # f1-2 XL-0008 E ('halbwegs gut') .129
RIEGEL_MAX = .30       # reported only: OG max .30 (L05); a river leaving the inland side of a coastal massif
                       # (the wanted course) also has riegel > 0 near its source
EFF_MIN = .25          # reported only (OG has negative values on bay mouths)
MIN_STEM = 60.
NEAR_COAST = 30.       # tiles: a coast-parallel run this close to the sea counts without a wall (OG max share .028)


# ------------------------------------------------------------------ geometry helpers
def sea_of(water):
    lab, _ = label(water)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    return np.isin(lab, list(border))


def massif_of(h, land, thr=12.):
    """High ground: land above thr m (smoothed), opened, components >= 300 tiles."""
    hs = gaussian_filter(np.where(land, h, 0.), 2.)
    m = binary_opening((hs >= thr) & land, iterations=2)
    lab, k = label(m)
    if k == 0:
        return m
    cnt = np.bincount(lab.ravel())
    keep = np.flatnonzero(cnt >= 300)
    keep = keep[keep > 0]
    return np.isin(lab, keep)


class Field:
    """Precomputed island fields shared by all stems of one island."""
    def __init__(self, sea, height, massif):
        self.sea, self.h, self.massif = sea, height, massif
        self.dsea, ind = edt(~sea, return_indices=True)
        self.near = ind                           # nearest sea cell per tile
        ds = gaussian_filter(self.dsea, 4.)
        gz, gx = np.gradient(ds)
        self.gs = (gz, gx, np.hypot(gz, gx))
        self.dm = edt(~massif) if massif.any() else np.full(sea.shape, 1e9)
        dm = gaussian_filter(np.minimum(self.dm, 60.), 2.)
        gz, gx = np.gradient(dm)
        self.gm = (gz, gx, np.hypot(gz, gx))
        land = ~sea
        self.dmax = float(self.dsea[land].max()) if land.any() else 1.

    def at(self, a, z, x):
        return map_coordinates(a, [z, x], order=1, mode='nearest')


def resample(path, step=2.):
    p = np.asarray(path, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < step*3:
        return p, s
    t = np.arange(0, s[-1], step)
    q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    return q, t


def stem_metrics(path, F, mouth_cut=25., head_cut=10.):
    q, s = resample(path)
    L = float(s[-1]) if len(s) else 0.
    if L < 20:
        return dict(L=round(L, 1))
    k = 4                                     # +-4 samples = 16-tile chord
    qs = np.c_[gaussian_filter(q[:, 0], 1.5, mode='nearest'), gaussian_filter(q[:, 1], 1.5, mode='nearest')]
    i0 = np.clip(np.arange(len(qs))-k, 0, len(qs)-1)
    i1 = np.clip(np.arange(len(qs))+k, 0, len(qs)-1)
    t = qs[i1]-qs[i0]
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    z, x = q[:, 0], q[:, 1]
    use = (s >= head_cut) & (s <= L-mouth_cut)
    if use.sum() < 3:
        use = np.ones(len(s), bool)
    w = use.astype(float)
    gz, gx, gn = (F.at(a, z, x) for a in F.gs)
    ds = F.at(F.dsea, z, x)
    cdef = (ds <= 90) & (gn > .35)
    cosc = np.abs(t[:, 0]*gz+t[:, 1]*gx)/np.maximum(gn, 1e-6)
    coast_par = cdef & (cosc < .5)
    mz, mx, mn = (F.at(a, z, x) for a in F.gm)
    dmv = F.at(np.minimum(F.dm, 1e3), z, x)
    fdef = (dmv <= 20) & (mn > .2)
    cosf = np.abs(t[:, 0]*mz+t[:, 1]*mx)/np.maximum(mn, 1e-6)
    flank_par = fdef & (cosf < .5)
    # wall between river and the nearest sea
    zi = np.clip(np.round(z).astype(int), 0, F.h.shape[0]-1)
    xi = np.clip(np.round(x).astype(int), 0, F.h.shape[1]-1)
    nz, nx = F.near[0][zi, xi], F.near[1][zi, xi]
    riegel = np.zeros(len(z), bool)
    riegel_h = np.zeros(len(z), bool)
    h0 = F.at(F.h, z, x)
    for i in np.flatnonzero(use):
        n = int(max(abs(nz[i]-z[i]), abs(nx[i]-x[i])))+1
        if n < 3:
            continue
        lz = np.linspace(z[i], nz[i], n)
        lx = np.linspace(x[i], nx[i], n)
        riegel_h[i] = F.at(F.h, lz, lx).max() >= h0[i]+6.
        mz_ = np.clip(np.round(lz).astype(int), 0, F.h.shape[0]-1)
        mx_ = np.clip(np.round(lx).astype(int), 0, F.h.shape[1]-1)
        riegel[i] = F.massif[mz_, mx_].sum() >= 3
    par = coast_par & (riegel | flank_par | (ds <= NEAR_COAST))
    wall = (coast_par | flank_par) & riegel   # along a massif that stands between the river and the sea
    wall_f = flank_par & riegel
    W = max(w.sum(), 1.)
    jm = np.searchsorted(s, max(L-mouth_cut, 0.))
    eff = (ds[0]-ds[min(jm, len(ds)-1)])/max(s[min(jm, len(s)-1)], 1.)
    return dict(L=round(L, 1), par_c=round(float((coast_par*w).sum()/W), 3),
                par_f=round(float((flank_par*w).sum()/W), 3), riegel=round(float((riegel*w).sum()/W), 3), riegel_h=round(float((riegel_h*w).sum()/W), 3),
                par=round(float((par*w).sum()/W), 3), wall=round(float((wall*w).sum()/W), 3),
                wall_f=round(float((wall_f*w).sum()/W), 3), eff=round(float(eff), 3),
                src_in=round(float(ds[0]/F.dmax), 3), src=(round(float(z[0]), 1), round(float(x[0]), 1)))


def score(m):
    """F2 course score: <= 1 crosses the inland (quer), > 1 runs parallel along a coastal wall / the coast."""
    return max(m.get('par', 0.)/PAR_MAX, m.get('wall', 0.)/WALL_MAX)


def quer(m):
    return score(m) <= 1.


def placement(F, land):
    m = F.massif & land
    out = dict(massif_tiles=int(m.sum()))
    if not m.any():
        return dict(out, peak_coast=None, coast_massif=0.)
    out['peak_coast'] = round(float(F.dsea[m].mean()/F.dmax), 3)
    hm = np.where(m, F.h, -99.)
    peaks = (hm >= maximum_filter(hm, size=31)) & m & (F.h >= 14)
    out['peak_dsea'] = round(float(np.median(F.dsea[peaks]/F.dmax)), 3) if peaks.any() else None
    shore = land & (F.dsea <= 3)
    out['coast_massif'] = round(float((F.dm[shore] <= 12).mean()), 3) if shore.any() else 0.
    return out


# ------------------------------------------------------------------ raster river systems (native exports)
def stems_from_grid(riv, sea, min_cells=30):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    dsea = edt(~sea)
    lab, k = label(riv, np.ones((3, 3)))
    stems = []
    n0, n1 = riv.shape
    for c in range(1, k+1):
        m = lab == c
        if m.sum() < min_cells:
            continue
        zz, xx = np.nonzero(m)
        idx = -np.ones(m.shape, int)
        idx[zz, xx] = np.arange(len(zz))
        rows, cols, w = [], [], []
        for dz, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            z2, x2 = zz+dz, xx+dx
            ok = (z2 < n0) & (x2 >= 0) & (x2 < n1)
            j = np.full(len(zz), -1)
            j[ok] = idx[z2[ok], x2[ok]]
            ok = j >= 0
            rows += list(np.flatnonzero(ok)); cols += list(j[ok]); w += [np.hypot(dz, dx)]*int(ok.sum())
        G = coo_matrix((w, (rows, cols)), shape=(len(zz), len(zz))).tocsr()
        mouth = dsea[zz, xx] <= 3
        if not mouth.any():
            mouth = dsea[zz, xx] <= dsea[zz, xx].min()+1
        D, pred, _ = dijkstra(G, directed=False, indices=np.flatnonzero(mouth), min_only=True,
                              return_predecessors=True)
        D = np.where(np.isfinite(D), D, -1)
        j = int(np.argmax(D))
        path = []
        while j >= 0:
            path.append((zz[j], xx[j]))
            j = pred[j]
        stems.append(np.asarray(path, float))          # source -> mouth
    return stems


def island_metrics(h, sea, stems, massif=None):
    land = ~sea
    if massif is None:
        massif = massif_of(h, land)
    F = Field(sea, h, massif)
    rows = [stem_metrics(p, F) for p in stems]
    rows = [r for r in rows if r.get('L', 0) >= MIN_STEM]
    for r in rows:
        r['quer'] = quer(r)
    out = dict(rivers=rows, n=len(rows), n_par=sum(not r['quer'] for r in rows),
               all_quer=all(r['quer'] for r in rows))
    out.update(placement(F, land))
    return out


# ------------------------------------------------------------------ loaders
def _decoded(name):
    import ogdata
    d = ogdata.DECODED/name
    return d if d.exists() else BASE/'work/r3/decoded'/name


def og_names():
    import module_m1
    return module_m1.og_names()


def load_native(spec):
    import ogdata
    from native_io import db
    spec = str(spec)
    if spec.startswith('og:'):
        game = db.parse((_decoded(spec[3:])/'gamedata.data').read_bytes())
    else:
        import rda_writer
        p = Path(spec)
        if p.is_dir():
            p = next(p.rglob('*.a7m'))
        game = db.parse(rda_writer.read_rda(p.read_bytes())['gamedata.data'])
    raw = np.frombuffer(ogdata.field(game, 'HeightMap', 'HeightMap'), '<i2')
    hw = int(round(raw.size**.5))
    n = (hw-1)//2
    gh = raw.reshape(hw, hw)/128
    hc = gh[1::2, 1::2][:n, :n]
    riv = np.asarray(ogdata.bits(game, 'RiverGrid', n))[:n, :n] > 0
    return hc, riv


def measure_native(spec):
    hc, riv = load_native(spec)
    sea = sea_of((hc <= 0) & ~riv)
    return island_metrics(hc, sea, stems_from_grid(riv, sea))


def build_stems(d, sea):
    """Generated build folder: the carved river centre lines of terrain.pkl (river_paths, (x, z, ...), source
    first) - the exported RiverGrid has gaps at the OG river sections, so its components are only pieces."""
    import pickle
    t = pickle.loads((Path(d)/'terrain.pkl').read_bytes())
    return sea_stems([np.asarray(P, float)[:, [1, 0]] for P in t['river_paths']], sea)


def measure_build(d, a7m=None):
    """Build folder (with terrain.pkl): heights / sea from the exported .a7m, stems from the river paths."""
    d = Path(d)
    if not (d/'terrain.pkl').exists():
        return measure_native(str(d))
    hc, riv = load_native(a7m if a7m is not None else d)
    sea = sea_of((hc <= 0) & ~riv)
    return island_metrics(hc, sea, build_stems(d, sea))


def summary(r):
    rv = r['rivers']
    return dict(n=r['n'], n_par=r['n_par'], all_quer=r['all_quer'], peak_coast=r.get('peak_coast'),
                peak_dsea=r.get('peak_dsea'), coast_massif=r.get('coast_massif'),
                par=[x['par'] for x in rv], par_c=[x['par_c'] for x in rv], riegel=[x['riegel'] for x in rv],
                eff=[x['eff'] for x in rv], L=[x['L'] for x in rv])


# ------------------------------------------------------------------ debug picture
def picture(h, sea, stems, massif=None, size=420, title=''):
    """Hillshade, massif tint, river stems: green = quer, red = parallel; per stem label par/riegel."""
    from PIL import Image, ImageDraw
    land = ~sea
    if massif is None:
        massif = massif_of(h, land)
    F = Field(sea, h, massif)
    gy, gx = np.gradient(h)
    sh = np.clip(.6+(-gx*.7-gy*.7)*.5, 0, 1)
    rgb = np.stack([sh*.55, sh*.75, sh*.45], -1)
    rgb[massif] = np.stack([sh*.7, sh*.62, sh*.55], -1)[massif]
    rgb[sea] = (.1, .2, .45)
    n = h.shape[0]
    im = Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    f = size/n
    for p in stems:
        m = stem_metrics(p, F)
        if m.get('L', 0) < MIN_STEM:
            continue
        ok = quer(m)
        col = (60, 230, 255) if ok else (255, 40, 40)
        dr.line([(x*f, z*f) for z, x in p], fill=col, width=3)
        z0, x0 = p[0]
        dr.ellipse([x0*f-4, z0*f-4, x0*f+4, z0*f+4], fill=(255, 255, 0))
        dr.text((x0*f+5, z0*f), 's%.2f w%.2f p%.2f' % (score(m), m['wall'], m['par']), fill=(255, 255, 255))
    dr.text((4, 4), title, fill=(255, 255, 255))
    return im


def sheet(items, path, cols=4, size=420):
    from PIL import Image
    ims = [picture(*it[:3], massif=(it[4] if len(it) > 4 else None), title=it[3], size=size) for it in items]
    rows = (len(ims)+cols-1)//cols
    out = Image.new('RGB', (cols*size, rows*size))
    for i, im in enumerate(ims):
        out.paste(im, ((i % cols)*size, (i//cols)*size))
    out.save(path, quality=85)
    return path


def native_item(spec, title):
    hc, riv = load_native(spec)
    sea = sea_of((hc <= 0) & ~riv)
    if Path(spec).is_dir() and (Path(spec)/'terrain.pkl').exists():
        return hc, sea, build_stems(spec, sea), title
    return hc, sea, stems_from_grid(riv, sea), title


# ------------------------------------------------------------------ plans (makro_v2 / groessen_r3 pickles)
def plan_stems(o):
    """Plan river lines (x, z, h, ...) -> (z, x) stems ordered source (high end) -> mouth."""
    out = []
    for L in o.get('lines') or []:
        a = np.asarray(L, float)
        if len(a) < 2:
            continue
        p = a[:, [1, 0]]
        if a.shape[1] > 2 and a[0, 2] < a[-1, 2]:
            p = p[::-1]
        out.append(p)
    return out


def plan_fields(o):
    land = np.asarray(o['land'], bool)
    sea = sea_of(~land)
    h = np.asarray(o['H'], float)
    return h, sea, None                  # same height-based massif as for the exports (massif_of)


def sea_stems(stems, sea, reach=5.):
    """Only courses that reach the sea (main rivers); tributaries end on another course."""
    ds = edt(~sea)
    n = sea.shape[0]
    return [p for p in stems if ds[min(max(int(p[-1][0]), 0), n-1), min(max(int(p[-1][1]), 0), n-1)] <= reach]


def measure_plan(o):
    h, sea, massif = plan_fields(o)
    return island_metrics(h, sea, sea_stems(plan_stems(o), sea), massif)


def plan_item(o, title):
    h, sea, massif = plan_fields(o)
    return h, sea, sea_stems(plan_stems(o), sea), title, massif


if __name__ == '__main__':
    specs = sys.argv[1:]
    if specs[:1] == ['og']:
        specs = ['og:'+x for x in og_names()]
    for s in specs:
        r = measure_build(s) if Path(s).is_dir() and (Path(s)/'terrain.pkl').exists() else measure_native(s)
        print(json.dumps(dict(spec=s, **r)), flush=True)
