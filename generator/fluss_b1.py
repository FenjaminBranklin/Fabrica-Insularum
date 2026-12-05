"""B1: measurements for the tester's river / source / patch findings of 17.11.2026 (report reports/generator/b1-fluesse.md).

Works on the EXPORTED island (annoscene scene: render heights, material maps, river Bezier curves), so OG
islands and generated islands are measured with the same code (like optik_r1):

  river_shape   curvature roughness of the drawn curve ("gekrakelt") and the share of straight, axis-parallel
                runs ("Fluesse laufen wegen der Quadrat-Regel parallel zum Rand")
  river_banks   cross profile of the banks along the inland run and the share of the run where the water
                ribbon's edge lies on terrain at or below the water ("Krawatte, kein Ufer")
  river_ends    inland curve ends (sources, ends at a cliff): end width against the run width and the share of
                the end's ribbon border that is exposed ("Quellen sind randlose Rechtecke")
  hard_edges    crisp material steps on land per 100 land tiles and straight crisp material seams on land
                ("geometrische quadratische Flecken": hard patch / window borders in the ground material)

    python fluss_b1.py og                      OG reference (12 roman XL/L islands) -> work/b1/og-b1.json
    python fluss_b1.py seed <a7m>              one exported island -> JSON
    python fluss_b1.py map <a7m> <png>         diagnostic map (rivers, exposed ribbon edges, hard edges)
"""
import json
import sys
from pathlib import Path

import ogdata                  # noqa: F401  first: python-packages / native_io on sys.path
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter1d, map_coordinates, gaussian_filter as gf

import optik_r1 as O

BASE = Path(__file__).resolve().parent
OG_REF = BASE/'work/b1/og-b1.json'
VERSION = 'b1.3'                # b1.2: final B1 river code (b1.1 builds came from intermediate iterations); b1.3: river knots cut, site materials blended (metric unchanged)
STEP = .5                      # tiles between curve samples
AXIS_WIN = 20.                 # tiles: window for straight-run detection
AXIS_TOL = 6.                  # degrees from a map axis
STRAIGHT = .97                 # chord / arc length of a straight window
EXPOSED = .03                  # m: terrain this little above the water at the ribbon edge shows the ribbon border


def _resample(r):
    """Uniform samples (STEP tiles) of the drawn curve: xyz, unit dir, width, arc length."""
    P, d, W, seg = O.sample_curve(r, .25)
    if len(P) < 3 or seg[-1] < 2:
        return None
    s = np.arange(0, seg[-1], STEP)
    X = np.column_stack([np.interp(s, seg, P[:, k]) for k in range(3)])
    Wr = np.interp(s, seg, W)
    dd = np.gradient(X[:, [0, 2]], axis=0)
    dd /= np.linalg.norm(dd, axis=1, keepdims=True)+1e-9
    return X, dd, Wr, s


def _curves(sc):
    out = []
    for r in sc.rivers:
        if len(r['p']) < 2:
            continue
        c = _resample(r)
        if c is not None:
            out.append(c)
    return out


def _sea_d(sc):
    th = sc.h[:-1:2, :-1:2]
    return edt(th > -1.)


def river_shape(sc, C=None, sea_d=None):
    """Curvature roughness (rad/tile, high-pass of the curvature below ~6 tiles) and straight / axis-parallel
    share of the inland run (length-weighted over all curves)."""
    C = _curves(sc) if C is None else C
    sea_d = _sea_d(sc) if sea_d is None else sea_d
    rough_num = rough_den = 0.
    L = ax = st = 0.
    per = []
    for X, d, W, s in C:
        ds = map_coordinates(sea_d, [X[:, 2]-.5, X[:, 0]-.5], order=1, mode='nearest')
        inl = ds > 6
        if inl.sum()*STEP < 8:
            continue
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        k = np.gradient(th)/STEP
        hp = k-gaussian_filter1d(k, 6./STEP, mode='nearest')
        rough_num += float((hp[inl]**2).sum()); rough_den += float(inl.sum())
        n = int(round(AXIS_WIN/STEP))
        cov_ax = np.zeros(len(X), bool); cov_st = np.zeros(len(X), bool)
        for i in range(0, max(len(X)-n, 0), 2):
            a, b = X[i, [0, 2]], X[i+n, [0, 2]]
            chord = float(np.hypot(*(b-a)))
            if chord < STRAIGHT*AXIS_WIN:
                continue
            cov_st[i:i+n+1] = True
            ang = np.degrees(np.arctan2(b[1]-a[1], b[0]-a[0])) % 90.
            if min(ang, 90.-ang) <= AXIS_TOL:
                cov_ax[i:i+n+1] = True
        Li = float(inl.sum())*STEP
        L += Li; ax += float((cov_ax & inl).sum())*STEP; st += float((cov_st & inl).sum())*STEP
        per.append(dict(len=round(Li, 1), axis_share=round(float((cov_ax & inl).sum())/max(inl.sum(), 1), 3),
                        rough=round(float(np.sqrt((hp[inl]**2).mean())), 4)))
    if not L:
        return {}
    return dict(river_rough=round(float(np.sqrt(rough_num/max(rough_den, 1))), 4),
                river_axis_share=round(ax/L, 3), river_straight_share=round(st/L, 3),
                river_axis_max=max(p['axis_share'] for p in per), river_curves=per)


def _side(sc, X, nrm, W, f):
    """Terrain minus water at f half widths (positive f = left side)."""
    return map_coordinates(sc.h, [2*(X[:, 2]+nrm[:, 1]*f*W/2), 2*(X[:, 0]+nrm[:, 0]*f*W/2)], order=1) - X[:, 1]


def _junction_mask(C, ci):
    """Samples of curve ci within 1.5 widths of another curve (junctions: the ribbons overlap there)."""
    from scipy.spatial import cKDTree
    X, d, W, s = C[ci]
    m = np.zeros(len(X), bool)
    for cj, (Y, _, Wy, _) in enumerate(C):
        if cj == ci:
            continue
        dd, j = cKDTree(Y[:, [0, 2]]).query(X[:, [0, 2]])
        m |= dd < .75*(W+Wy[j])+1.
    return m


def river_banks(sc, C=None, sea_d=None):
    """Bank cross profile along the inland run and the bankless share (ribbon edge on terrain <= water)."""
    C = _curves(sc) if C is None else C
    sea_d = _sea_d(sc) if sea_d is None else sea_d
    prof = {f: [] for f in (1.0, 1.3, 1.6, 2.0, 3.0)}
    bankless = []; wide = []
    for ci, (X, d, W, s) in enumerate(C):
        ds = map_coordinates(sea_d, [X[:, 2]-.5, X[:, 0]-.5], order=1, mode='nearest')
        inl = (ds > 12) & ~_junction_mask(C, ci)
        if not inl.any():
            continue
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        for f in prof:
            prof[f].append(np.r_[_side(sc, X, nrm, W, f)[inl], _side(sc, X, nrm, W, -f)[inl]])
        e = np.minimum(_side(sc, X, nrm, W, 1.1), _side(sc, X, nrm, W, -1.1))
        bankless.append(e[inl] < EXPOSED)
        wide.append(W[inl])
    if not bankless:
        return {}
    cat = np.concatenate
    b = cat(bankless)
    return dict(river_bankless_share=round(float(b.mean()), 4),
                **{f'bank_{f}': round(float(np.median(cat(v))), 3) for f, v in prof.items()},
                bank_p10_13=round(float(np.percentile(cat(prof[1.3]), 10)), 3),
                river_w_p95=round(float(np.percentile(cat(wide), 95)), 2))


def river_ends(sc, C=None, sea_d=None):
    """Inland curve ends (not in the sea, not on another curve): width ratio and exposed ribbon border.
    The ribbon is a flat band with a straight end cap - where the terrain around the end does not rise above
    the water, the game draws exactly that: a borderless rectangle of water ('Quelle')."""
    from scipy.spatial import cKDTree
    C = _curves(sc) if C is None else C
    sea_d = _sea_d(sc) if sea_d is None else sea_d
    ends = []
    for ci, (X, d, W, s) in enumerate(C):
        ds = map_coordinates(sea_d, [X[:, 2]-.5, X[:, 0]-.5], order=1, mode='nearest')
        others = [Y[:, [0, 2]] for cj, (Y, *_r) in enumerate(C) if cj != ci]
        for end in (0, -1):
            if ds[end] <= 6:
                continue                                   # mouth
            if others and min(cKDTree(Y).query(X[end, [0, 2]])[0] for Y in others) < 3:
                continue                                   # junction
            sl = slice(0, int(6/STEP)) if end == 0 else slice(len(X)-int(6/STEP), len(X))
            Xe, de, We = X[sl], d[sl], W[sl]
            nrm = np.column_stack([-de[:, 1], de[:, 0]])
            side = np.r_[_side(sc, Xe, nrm, We, 1.1), _side(sc, Xe, nrm, We, -1.1)]
            # cap: just beyond the end point, across the ribbon
            p, t = X[end], (-d[0] if end == 0 else d[-1])
            nn = np.array([-t[1], t[0]])
            off = np.linspace(-.9, .9, 7)*W[end]/2
            cx = p[0]+t[0]*.6+nn[0]*off; cz = p[2]+t[1]*.6+nn[1]*off
            cap = map_coordinates(sc.h, [2*cz, 2*cx], order=1)-p[1]
            exp = np.r_[side < EXPOSED, cap < EXPOSED]
            base = float(np.median(W))
            ends.append(dict(at=[round(float(p[0]), 1), round(float(p[2]), 1)], w_end=round(float(W[end]), 2),
                             w_ratio=round(float(W[end])/max(base, .1), 2), exposed=round(float(exp.mean()), 3),
                             cap_exposed=round(float((cap < EXPOSED).mean()), 3)))
    if not ends:
        return dict(source_count=0, source_exposed_max=0., source_exposed_mean=0., source_flared=0,
                    source_w_ratio_max=0., sources=[])
    return dict(source_count=len(ends), source_exposed_max=max(e['exposed'] for e in ends),
                source_exposed_mean=round(float(np.mean([e['exposed'] for e in ends])), 3),
                source_flared=sum(e['w_ratio'] >= 1.6 and e['exposed'] >= .3 for e in ends),
                source_w_ratio_max=max(e['w_ratio'] for e in ends),
                source_rect=sum(e['exposed'] > .5 for e in ends), sources=ends)


def _plain(sc):
    """Open land at tile resolution: dry, > 12 tiles from the waterline, > 8 tiles from the river grid."""
    from scipy.ndimage import binary_dilation
    th = sc.h[:-1:2, :-1:2][:sc.n, :sc.n]
    land = th > .3
    riv = binary_dilation(sc.river_grid, iterations=8) if sc.river_grid.any() else np.zeros_like(land)
    return land & (edt(land) > 12) & ~riv, land


def hard_edges(sc, want_map=False):
    """Crisp material steps (texels at 4 px/tile whose albedo step happens within 2 px) per 100 tiles - on all
    land and on the open plain (OG: crisp edges sit along rivers / rocks, the open plain is painted soft; the
    quilt / window seams of the generator put them all over the plain) - and straight crisp seams (>= 6 tiles)."""
    n = sc.n
    rgb, sand, rock = O.mat_layers(sc.alpha, sc.ids, n)
    h4 = map_coordinates(sc.h, np.meshgrid((np.arange(4*n)+.5)/2, (np.arange(4*n)+.5)/2, indexing='ij'), order=1)
    land = h4 > .3
    G = rgb
    crisp = np.zeros(land.shape, bool)
    for ax in (0, 1):
        a = np.abs(np.roll(G, -1, ax)-np.roll(G, 1, ax)).sum(-1)/2      # step over 2 px
        b = np.abs(np.roll(G, -3, ax)-np.roll(G, 3, ax)).sum(-1)/2      # over 6 px
        crisp |= (a > 60) & (a >= .8*b)
    crisp &= land
    land_tiles = max(float(land.sum())/16, 1.)
    plain, _ = _plain(sc)
    p4 = plain.repeat(4, 0).repeat(4, 1)
    rgb2 = rgb.reshape(2*n, 2, 2*n, 2, 3).mean((1, 3))
    land2 = sc.h[:2*n, :2*n] > .3
    st = O.straight_runs(rgb2, 40., 2, min_tiles=6, angles=(0, 45)) & land2
    res = dict(hard_edge_texels_per_100=round(100*float(crisp.sum())/land_tiles, 2),
               plain_hard_edges_per_100=round(100*float((crisp & p4).sum())/max(float(plain.sum()), 1.), 2),
               straight_mat_seams_per_1000=round(1000*float(st.sum())/2/land_tiles, 3),
               plain_tiles=int(plain.sum()))
    if want_map:
        return res, crisp, st
    return res


def tint_of(spec):
    """Level-2 tint (8 px per tile, rgb uint8): OG from the game data cache, exported islands from tintmaps/2."""
    if spec.startswith('og:'):
        import ground_v19
        return ground_v19.og_tint(spec[3:])
    from PIL import Image
    a = Path(spec)
    d = a.parent/'_gamedata'/a.stem/'tintmaps'/'2'
    fs = list(d.glob('*.dds'))
    if not fs:
        return None
    k = max(int(f.stem.split('x')[0]) for f in fs)+1
    out = np.zeros((k*512, k*512, 3), np.uint8)
    for f in fs:
        c, r = map(int, f.stem.split('x'))
        out[r*512:(r+1)*512, c*512:(c+1)*512] = np.asarray(Image.open(f).convert('RGB'))
    return out


TINT_FLAT = 1.0          # luminance std inside one tile (8 x 8 tint texels) below this = flat, untextured tint
TINT_BLOCK = 16          # tiles: a connected flat region at least this large is a visible flat patch


def tint_patches(sc, spec):
    """Flat tint patches on the open plain: share of plain tiles in connected regions (>= TINT_BLOCK tiles) whose
    tint carries no grain (OG painted islands: the grain runs everywhere; the generator's tint quilt fell back to
    a single class colour inside whole quilt patches -> uniform squares next to grainy ground)."""
    from scipy.ndimage import label
    t = tint_of(spec)
    if t is None:
        return {}
    lum = t.astype(np.float32)@np.array([.299, .587, .114], np.float32)
    n = sc.n
    s = lum[:8*n, :8*n].reshape(n, 8, n, 8).std((1, 3))
    plain, _ = _plain(sc)
    flat = (s < TINT_FLAT) & plain
    lab, k = label(flat)
    big = np.zeros_like(flat)
    if k:
        sz = np.bincount(lab.ravel())
        keep = np.flatnonzero(sz >= TINT_BLOCK); keep = keep[keep > 0]
        big = np.isin(lab, keep)
    return dict(tint_flat_share=round(float(flat.sum())/max(float(plain.sum()), 1.), 4),
                tint_flat_patch_share=round(float(big.sum())/max(float(plain.sum()), 1.), 4))


def measure(spec):
    sc = O._scene(spec)
    C = _curves(sc)
    sd = _sea_d(sc)
    res = dict(name=sc.name, version=VERSION)
    res.update(river_shape(sc, C, sd))
    res.update(river_banks(sc, C, sd))
    res.update(river_ends(sc, C, sd))
    res.update(hard_edges(sc))
    res.update(tint_patches(sc, spec))
    return res


# ------------------------------------------------------------------ OG reference and gate
OG_NAMES = ('roman_island_extralarge_01', 'roman_island_extralarge_02', 'roman_island_extralarge_03',
            'roman_island_extralarge_04', 'roman_island_large_01', 'roman_island_large_02', 'roman_island_large_03',
            'roman_island_large_04', 'roman_island_large_05', 'roman_island_large_06', 'roman_island_large_07',
            'roman_island_large_09')
TINT_ODD = ('roman_island_large_07', 'roman_island_large_09')    # large_09 has no tint at all, large_07 magenta


def og_reference(force=False):
    if OG_REF.exists() and not force:
        ref = json.loads(OG_REF.read_text())
        if ref.get('_version') == VERSION:
            return ref
    ref = {'_version': VERSION}
    for name in OG_NAMES:
        ref[name] = measure('og:'+name)
        print(name, {k: v for k, v in ref[name].items() if not isinstance(v, (list, dict))}, flush=True)
    OG_REF.parent.mkdir(parents=True, exist_ok=True)
    OG_REF.write_text(json.dumps(ref, indent=1))
    return ref


GATE_KEYS = ('river_rough', 'river_axis_share', 'river_bankless_share', 'source_exposed_mean',
             'tint_flat_patch_share', 'hard_edge_texels_per_100', 'straight_mat_seams_per_1000')


def gate_limits():
    """B1 gate (report b1-fluesse), all from the 12 roman OG islands XL + L (work/b1/og-b1.json):
      river_rough            <= OG max      curvature roughness of the drawn river ('gekrakelt')
      river_axis_share       <= OG max      straight axis-parallel runs (rectangle walk around the city core)
      river_bankless_share   <= OG p75      ribbon edge on terrain <= water ('Krawatte, kein Ufer')
      source_exposed_mean    <= OG max      borderless springs / inland ends ('randlose Rechtecke')
      tint_flat_patch_share  <= OG max of the 10 painted islands   flat tint patches ('quadratische Flecken')
      hard_edge_texels_per_100, straight_mat_seams_per_1000 <= OG max   hard material edges (count, straight)"""
    ref = og_reference()
    og = [v for k, v in ref.items() if not k.startswith('_')]
    col = lambda key, rows=og: [r[key] for r in rows if r.get(key) is not None]
    painted = [v for k, v in ref.items() if not k.startswith('_') and k not in TINT_ODD]
    return {
        'river_rough': ('<=', round(max(col('river_rough')), 4)),
        'river_axis_share': ('<=', round(max(col('river_axis_share')), 3)),
        'river_bankless_share': ('<=', round(float(np.percentile(col('river_bankless_share'), 75)), 4)),
        'source_exposed_mean': ('<=', round(max(col('source_exposed_mean')), 3)),
        'tint_flat_patch_share': ('<=', round(max(col('tint_flat_patch_share', painted)), 4)),
        'hard_edge_texels_per_100': ('<=', round(max(col('hard_edge_texels_per_100')), 2)),
        'straight_mat_seams_per_1000': ('<=', round(max(col('straight_mat_seams_per_1000')), 3)),
    }


# SM (tester 23.11., M / S on the generator path of XL / L): the two river-COURSE keys of the B1 gate are measured on
# the 12 OG XL + L islands, whose rivers are 300-900 tiles long.  The one 80-230 tile river of an OG M / S island
# consists of a few 20-tile windows: three of the seven OG M rivers lie above the XL / L axis limit .303 (medium_01
# .388, medium_05 .326, medium_02 .616) and OG small_04 above the roughness limit .1468 (.1755; medium_06 .147).
# The first S / M builds lost 3 of 9 first builds to exactly these two rows (M-0001 / S-0003 river_axis_share
# .31-.36, M-0003 river_rough).  M / S take the larger of the XL / L limit and the OG maximum of the nine OG Latium
# M + S islands with a river (pooled like plateau_b3 reach_fed; same river_shape on the native files,
# source/generator-sm/results/og-rivers.txt).
SM_RIVER = dict(river_axis_share=.616, river_rough=.1755)


def sm_limits(size):
    import f1_export
    return dict(SM_RIVER) if f1_export.SM_ON and size in f1_export.SM else {}


def gate_values(a7m):
    """B1 gate values of an exported island (generator_v3.gate / groessen_r3.gate).  An island without rivers
    has no river values (not gated, like optik_r1)."""
    m = measure(str(a7m))
    v = {k: m.get(k) for k in GATE_KEYS}
    v['b1_version'] = VERSION
    v['b1'] = {k: x for k, x in m.items() if k not in GATE_KEYS}
    return v


def diag_map(spec, png, crop=None):
    """Material albedo with river ribbons (cyan), exposed ribbon edges (red) and crisp material edges (yellow)."""
    from PIL import Image, ImageDraw
    sc = O._scene(spec)
    n = sc.n
    rgb, _, _ = O.mat_layers(sc.alpha, sc.ids, n)
    rgb2 = rgb.reshape(2*n, 2, 2*n, 2, 3).mean((1, 3))
    h2 = sc.h[:2*n, :2*n]
    gy, gx = np.gradient(h2)
    img = rgb2*np.clip(1+(gx-gy)*.6, .5, 1.4)[..., None]
    sea = h2 < 0
    img[sea] = img[sea]*.4+np.array([20, 60, 110])
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for X, d, W, s in _curves(sc):
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        for sg in (1, -1):
            E = X[:, [0, 2]]+sg*nrm*W[:, None]/2
            dr.line([(float(x*2), float(z*2)) for x, z in E], fill=(0, 220, 255), width=1)
            e = _side(sc, X, nrm, W, sg*1.1) < EXPOSED
            for (x, z), bad in zip(E, e):
                if bad:
                    dr.point((float(x*2), float(z*2)), fill=(255, 0, 0))
    if crop:
        im = im.crop([c*2 for c in crop])
    im.save(png)


# ------------------------------------------------------------------ material weights (shared by metric and fix)
def mat_weights(alpha, ids, rows=None):
    """Per-texel material weights (alpha resolution, ids repeated 2x2) of the 6-layer lerp-over stack:
    w_k = a_k * prod_{j>k} (1 - a_j).  Returns (W float32 (r, c, M), mats list)."""
    a = np.asarray(alpha if rows is None else alpha[rows])
    i = np.asarray(ids if rows is None else ids[slice(rows.start//2, rows.stop//2)])
    f = a.shape[0]//i.shape[0]
    i = i.repeat(f, 0).repeat(f, 1)
    mats = sorted({int(v) for k in range(6) for v in np.unique((i >> (5*k)) & 31)})
    pos = {m: j for j, m in enumerate(mats)}
    lut = np.zeros(32, np.int32)
    for m, j in pos.items():
        lut[m] = j
    W = np.zeros(a.shape+(len(mats),), np.float32)
    rest = np.ones(a.shape, np.float32)
    rr, cc = np.indices(a.shape)
    for k in range(5, -1, -1):
        al = ((a >> (5*k)) & 31).astype(np.float32)/31
        m = lut[(i >> (5*k)) & 31]
        np.add.at(W, (rr, cc, m), al*rest) if False else None
        w = al*rest
        for j in range(len(mats)):
            hit = m == j
            if hit.any():
                W[..., j] += np.where(hit, w, 0)
        rest *= (1-al)
    return W, mats


def hard_seams(sc):
    """Hard material seams: neighbouring material-id cells (4 per tile) whose material mix changes by more than
    half (L1 weight difference > 1.0) - a copied window / patch border without blend.  Per 100 land tiles,
    land only, open plain separately."""
    n = sc.n
    a = np.asarray(sc.alpha)
    if a.shape[0] > 8*n:
        a = a[::a.shape[0]//(8*n), ::a.shape[0]//(8*n)]
    W, _ = mat_weights(a, sc.ids)
    f = W.shape[0]//(4*n)
    if f > 1:
        W = W.reshape(4*n, f, 4*n, f, -1).mean((1, 3))
    dx = np.abs(W[:, 1:]-W[:, :-1]).sum(-1) > 1.
    dz = np.abs(W[1:]-W[:-1]).sum(-1) > 1.
    hard = np.zeros(W.shape[:2], bool)
    hard[:, 1:] |= dx; hard[1:] |= dz
    h4 = map_coordinates(sc.h, np.meshgrid((np.arange(4*n)+.5)/2, (np.arange(4*n)+.5)/2, indexing='ij'), order=1)
    land = h4 > .3
    plain, _ = _plain(sc)
    p4 = plain.repeat(4, 0).repeat(4, 1)
    lt = max(float(land.sum())/16, 1.)
    return dict(hard_seams_per_100=round(100*float((hard & land).sum())/4/lt, 2),
                plain_hard_seams_per_100=round(100*float((hard & p4).sum())/4/max(float(plain.sum()), 1.), 2))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'seed':
        print(json.dumps(measure(sys.argv[2]), indent=1))
    elif cmd == 'og':
        og_reference(force=True)
        print(json.dumps(gate_limits(), indent=1))
    elif cmd == 'map':
        diag_map(sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else None)
