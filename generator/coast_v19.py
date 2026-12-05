"""v1.9 coast: flat beach OR cliff at the sea - nothing in between.

In-game feedback on 1.8: the "beaches" were dunes - sand on a gentle 0.5-1 m/tile ramp from the plain
or plateau down to the water (unbuildable), plus beaches nobody can reach.  Measured cause: outside the
harbour bays the coast target was a smooth 0 -> 3.5-8 m ramp over ~3.5 tiles, and the quilted OG coast
patches put their sandy materials on it (sand on 32 % of the coast ramps, OG 8-15 %).

    cliffs(out)       outside the bays the rise to the plateau is compressed into ~1.7 tiles (a cliff
                      face, OG-like rock material on it); gentle sandy slopes become grass
    bay_beaches(out)  inside the four harbour bays the ground near the water is capped to a flat beach
                      (0.2-0.9 m over ~8 tiles, then <= 0.22 m/tile into the plain - buildable)
    shore(out, rng)   sand only on flat ground (< 1.3 m, slope < 0.3) in the bays, connected to the
                      building plain; every other sand body at the sea is repainted (grass / rock)
"""
import numpy as np
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, label, map_coordinates,
                           binary_dilation)

from island_v16 import N, smooth
from coast_v17 import open_sea, coverage, SAND_A, SAND_B

SAND = (3, 6, 7, 11, 19)
GRASS_A, GRASS_B = 1, 22            # grass_01_e, grass_01_h_dry (OG cliff-top rim: 1, 7, 22, 13)
CLIFF = 15                          # cliff_limestone_01 (OG steep coast faces: beach_04 7 + cliff 15)
BAY_R = 30


def _bay(lay, shape, scale):
    zz, xx = (np.mgrid[:shape[0], :shape[1]]+.5)/scale
    r = np.min([np.hypot(xx-c[0], zz-c[1]) for c, _ in (lay.get('a3_relief_beaches') or lay['beaches'])], 0)
    return 1-smooth((r-BAY_R)/22)


def _sea_dist(h):
    sea = open_sea(h)
    return (edt(~sea)-edt(sea))*.5                         # tiles, + on land, - at sea (half-tile grid)


def cliff_weight(out):
    def wb_fn(h):
        bay = _bay(out['lay'], h.shape, 2)
        return (1-smooth(bay/.6))*smooth((out['river_dist']-8)/4)
    return wb_fn


def cliffs(out, rng):
    """Outside the harbour bays: plateau edge as an OG-like cliff coast (irregular, gullied), no sand ramp."""
    h = out['h']
    ds = _sea_dist(h)
    bay = _bay(out['lay'], h.shape, 2)
    rd = out['river_dist']
    wb = (1-smooth(bay/.6))*smooth((rd-8)/4)                 # outside bays, away from the river mouth
    # inward normal of the smoothed sea distance
    sm = gf(ds, 4)
    gz, gx = np.gradient(sm)
    nrm = np.hypot(gz, gx)+1e-9
    zz, xx = np.mgrid[:h.shape[0], :h.shape[1]].astype(np.float32)
    reach = np.clip(9-ds, 0, 9.5)*2                           # half-tile steps to the point 9 tiles inland
    top = map_coordinates(h, [zz+reach*gz/nrm, xx+reach*gx/nrm], order=1, mode='nearest')
    def nz(sig):
        f = gf(rng.standard_normal(h.shape).astype(np.float32), sig, mode='wrap')
        return f/(f.std()+1e-9)
    # v1.9b (user: "viel zu gerade, wie die Eiger-Nordwand"): OG cliff coasts rise ~1.4 m/tile over
    # 3-6 tiles (measured: 0.6 / 2.0 / 3.4 / 4.7 / 5.8 m at 0 / 1 / 2 / 3 / 4 tiles), their height and
    # width change all along the coast and the faces are cut by gullies running downhill - no wall.
    # (noise sigmas are in half tiles: the height grid has 2 samples per tile)
    top = np.maximum(gf(top, 2)+1.4*nz(16)+.6*nz(5), 2.8)
    width = np.clip(4.2*(1+.32*nz(40))*(1+.25*nz(8)), 2.2, 7.5)
    t = np.clip(ds/width, 0, 1)
    face = top*(.08+.92*(.6*t+.4*smooth(t)))*(ds > 0)
    # gullies: fine noise smeared along the downhill direction (streaks across the face)
    g0 = nz(2.4)
    ux, uz = gx/nrm, gz/nrm
    streak = np.zeros_like(g0)
    for k in range(-7, 8):
        streak += map_coordinates(g0, [zz+k*uz, xx+k*ux], order=1, mode='wrap')
    streak /= streak.std()+1e-9
    env = np.sin(np.pi*np.clip(t, 0, 1))**.7
    face += (1.0+.5*nz(10))*streak*env*np.clip(top/6, .5, 1.3)
    face += 1.2*(h-gf(h, 1.5))*smooth(ds/.6)*(1-smooth((ds-2.2)/1))      # keep the OG rock relief on the face
    band = (ds > 0)*(1-smooth((ds-width-1.5)/2))*wb
    lift = np.maximum(face-h, 0)*band
    h2 = h+lift
    # in front of the face the sea floor stays shallow like OG (-0.1..-0.3 m one tile out) - a deep
    # drop here showed as a straight underwater wall along the whole coast; only keep the waterline put
    shelf = (ds <= 0) & (ds > -1.5) & (wb > .5)
    h2 = np.where(shelf, np.minimum(h2, -.12+ds*.25), h2)
    out['h'] = h2
    out['cliff_w'] = wb
    return dict(lifted_tiles=float((lift > .3).sum()/4), max_lift=float(lift.max()))


def bay_beaches(out):
    """Inside the harbour bays: flat beach next to the water, gentle buildable rise into the plain."""
    h = out['h']
    ds = _sea_dist(h)
    bay = _bay(out['lay'], h.shape, 2)
    hz = np.arange(h.shape[0])/2-.5
    zsd = map_coordinates(out['tg']['zsd'], np.meshgrid(hz, hz, indexing='ij'), order=1, mode='nearest')
    rd = out['river_dist']
    cap = .2+.7*smooth(ds/8)+.22*np.maximum(ds-8, 0)
    w = smooth(bay/.8)*(ds > 0)*smooth((-zsd-1)/4)*smooth((rd-5)/3)
    h2 = np.where(w > 0, h*(1-w)+np.minimum(h, cap)*w, h)
    out['h'] = h2
    return dict(lowered_tiles=float(((h-h2) > .3).sum()/4))


def _paint(out, mask4, w4, mats4):
    """Write material ids into the top layer (quarter-tile cells) and alpha into the top alpha layer."""
    alpha, ids = out['alpha'], out['ids']
    ids[mask4] = (ids[mask4] & ~np.uint32(31 << 25)) | (mats4[mask4].astype(np.uint32) << 25)
    a5 = np.rint(31*np.clip(w4, 0, 1)).astype(np.uint32)
    p8 = mask4.repeat(2, 0).repeat(2, 1)
    a8 = a5.repeat(2, 0).repeat(2, 1)
    alpha[p8] = (alpha[p8] & ~np.uint32(31 << 25)) | (a8[p8] << 25)


def shore(out, rng):
    h = out['h']
    Q, M = 4, 4*N
    sea = open_sea(h)
    ds = edt(~sea)*.5
    q = (np.arange(M)+.5)/2
    grid = np.meshgrid(q, q, indexing='ij')
    dsq = map_coordinates(ds, grid, order=1, mode='nearest').astype(np.float32)
    hq = map_coordinates(h, grid, order=1, mode='nearest').astype(np.float32)
    gz, gx = np.gradient(gf(h, 1.), .5)
    slope = map_coordinates(np.hypot(gz, gx), grid, order=1, mode='nearest').astype(np.float32)
    bay = _bay(out['lay'], (M, M), Q)
    rdq = map_coordinates(out['river_dist'], grid, order=1, mode='nearest')
    n1 = gf(rng.standard_normal((M, M)).astype(np.float32), 5, mode='wrap'); n1 /= n1.std()
    n2 = gf(rng.standard_normal((M, M)).astype(np.float32), 14, mode='wrap'); n2 /= n2.std()
    alpha, ids = out['alpha'], out['ids']
    sand_cov = coverage(alpha, ids, SAND)
    flat = (hq > .05) & (hq < 1.3) & (slope < .3)
    # --- reachability: flat bay ground connected (at tile level) to the large building plain
    ht = h[1::2, 1::2]
    st = np.hypot(gz, gx)[1::2, 1::2]
    zsd = out['tg']['zsd']
    plain = (ht > .3) & (st < .3) & (zsd < -1)
    lab, _ = label(plain)
    big = np.bincount(lab.ravel()); big[0] = 0
    plain = np.isin(lab, np.flatnonzero(big > 2000))
    near_plain = binary_dilation(plain, iterations=2)
    flat_t = flat.reshape(N, Q, N, Q).mean((1, 3)) > .5
    lb, nb = label(flat_t & (ds[1::2, 1::2] < 14))
    touch = np.bincount(lb[near_plain].ravel(), minlength=nb+1); touch[0] = 0
    reach_t = np.isin(lb, np.flatnonzero(touch >= 6))
    reach = reach_t.repeat(Q, 0).repeat(Q, 1)
    r1 = bool(out.get('optik_r1'))
    if r1:      # R1 optics: no tile staircases at the end of the reachable beach (soft, slightly ragged edge)
        reach = np.clip(gf(reach.astype(np.float32), 3., mode='nearest')*1.25+.08*n1, 0, 1)
    # --- bay beaches: 2.5-8 tiles of sand, flat and reachable only
    width = (8.5+2.5*n2)+.5*n1
    w = smooth((width-dsq)/1.8)*(dsq > 0)*bay*flat*reach*smooth((rdq-3.5)/2)
    # v1.11: where a whole OG bay section was copied (coast_v111.bays) its sand, rim and shelf stay 1:1
    w = np.where(out.get('og_bay4', np.zeros((M, M), bool)), 0, w)
    paint = w > .04
    mat = np.where(n1 > -1.3, SAND_A, SAND_B)
    _paint(out, paint, w, mat)
    # --- every other sand body near the sea: steep -> cliff rock, gentle -> grass (no dunes)
    cliff_w = map_coordinates(out['cliff_w'], grid, order=1, mode='nearest')
    og4 = out.get('og_coast4', np.zeros((M, M), bool))       # v1.9b: OG cliff strips keep their materials
    og4w = np.zeros((M, M), np.float32)
    if r1:
        # R1 optics: the copied OG strips end with straight cuts across the coast (segment ends); a hard ~og4
        # exclusion turned that cut into a straight grass/sand or rock/sand edge ("gerade rechteckige Streifen").
        # The exclusion now has a ragged, noise-shifted border and the repaint fades in over ~1.5 tiles.
        og4s = gf(og4.astype(np.float32), 5., mode='nearest')
        og4 = (og4s+.2*n1) > .5
        og4w = og4s
    bad = (sand_cov > .3) & (dsq > 0) & (dsq < 12) & ~paint & (rdq > 5) & (hq > .05) & \
        ~(flat & (reach > .5) & (bay > .2)) & ~og4
    steep = slope > .8
    g = bad & ~steep & (dsq > 2.5)
    gmat = np.where(n1 > 0, GRASS_A, GRASS_B)
    _paint(out, g, np.clip(sand_cov*1.3, 0, 1)*(1-og4w), gmat)
    # cliff faces outside the bays: OG steep-coast materials (beach_04 ~55 %, cliff limestone ~30 %),
    # written into the two top layers; the soft rim within 2.5 tiles of the water joins the face
    face_w = np.clip((slope-.6)/.6, 0, 1)*cliff_w*(dsq > 0)*(dsq < 7)
    face_w = np.maximum(face_w, cliff_w*(dsq > 0)*(dsq < 2.5)*(bay < .2))
    fm = (face_w > .2) & ~og4
    alpha, ids = out['alpha'], out['ids']
    ids[fm] = (ids[fm] & ~np.uint32(31 << 20)) | np.uint32(SAND_A << 20)
    a4 = np.rint(31*np.clip(.9*face_w*(1-og4w), 0, 1)).astype(np.uint32).repeat(2, 0).repeat(2, 1)
    f8 = fm.repeat(2, 0).repeat(2, 1)
    alpha[f8] = (alpha[f8] & ~np.uint32(31 << 20)) | (a4[f8] << 20)
    _paint(out, fm, face_w*np.clip(.38+.22*n2+.18*n1, .1, .7)*(1-og4w), np.full((M, M), CLIFF))
    # v1.10: the OG strips are stretched along the normal (coast_og), their flanks now have OG slopes
    # (0.6-1.2 instead of >1.2) - so their beach_04 lay in the dune slope band (dune share 0.12 -> 0.20,
    # OG islands 0.11-0.185).  Blend the OG steep-coast rock (cliff_limestone) over the sandy flank.
    # The waterline rim stays OG sand (OG: 49-58 % of the shoreline is sand), only the dune slope band is covered.
    ogf = og4 & (not out.get('og_keep_mats', False)) & (sand_cov > .45) & (slope > .5) & (slope < 1.35) & (dsq > 1.5) & (dsq < 8) & (bay < .2) & (rdq > 5)
    _paint(out, ogf, np.clip(.45+.5*(slope-.5)+.12*n1, .35, .85), np.full((M, M), CLIFF))
    r = fm | ogf
    # grit: no rock grit on fresh sand; trees not on the beach or the cliff face
    gr = out['grit']
    wg = w[1::2, 1::2]
    out['grit'] = (gr*(1-np.clip(wg*1.4, 0, 1))).astype(np.uint8)
    wt = w.reshape(N, Q, N, Q).mean((1, 3))
    face = (slope > 1.0).reshape(N, Q, N, Q).mean((1, 3)) > .5
    out['trees'][(wt > .35) | face] = False
    # flat reachable bay beach is buildable like on the OG islands
    beach_t = (w.reshape(N, Q, N, Q).mean((1, 3)) > .3) & (ht > .12)
    out['area'] = np.where(beach_t, 8193, out['area']).astype(out['area'].dtype)
    out['beachw'] = gf(wt, 1.)
    return dict(beach_cells=int(paint.sum()), regrass_cells=int(g.sum()), rock_cells=int(r.sum()),
                unreachable_flat_tiles=int((flat_t & (ds[1::2, 1::2] < 14) & ~reach_t).sum()),
                beach_tiles=int(beach_t.sum()))
