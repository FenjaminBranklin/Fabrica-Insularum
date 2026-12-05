"""v1.12: whole OG slot sites transplanted as units (course change after 1.7-1.11).

1.7-1.11 rebuilt mine and river slots at positions of our own choosing; every version lost most of them at
map creation (savegames: 1.10 5/23 twice, deterministic; 1.11 6/23), while OG-XL04 never loses one.
No a7m feature around the slot separates survivors from losses (reports/sv-1.10, sv-1.12).  So 1.12 stops
building slot surroundings and copies them: for every mine / river slot a window of an OG island (XL01-04)
is taken over 1:1 - heights (+ one constant offset), gameplay/render displacement, materials, grit, trees,
AreaIDs, RiverGrid, FordGrid, EnvironmentGrid cells, the slot and its WorkArea (position, Direction)
in the same relative pose.  Allowed transforms are those that keep every grid exact: rotation by k*90
degrees and an integer tile translation (tile centres -> tile centres, half-tile vertices -> vertices,
OG slot raster -> OG slot raster).
  mines   window radius 9 tiles exact, fade to 14; placed where our mountain foot (area 1 vs 8193) and our
          relief match the OG window best.
  rivers  an OG river SECTION (+-12 tiles along the OG centre line around the slot) is matched to our river
          by direction and shape; our river path is replaced there by the OG centre line (water level of the
          OG section + offset, OG widths), the OG terrain is copied in radius 11 (fade to 15), so the slot
          keeps its OG distance and angle to the water.  Further OG slots of the same OG island that fall
          into the copied core come along (OG pairs).
transplant() runs at the end of run_v16 (terrain stage) and stores
  out['og_slot_sites']   list of dict(kind, pos, dir, wa, src, ...)  -> objects (build stage)
  out['og_site_patch']   tile indices + OG AreaIDs / RiverGrid / FordGrid / TreeMap / EnvironmentGrid values
                         -> applied after encode_game in the build, because the build re-derives AreaIDs.
"""
import math
import os
import struct

import ogdata          # first: puts work/python-packages (scipy) on sys.path
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree

N = 512
SRC = ['roman_island_extralarge_0%d' % i for i in (1, 2, 3, 4)]
MINE_G, RIVER_G, WA_G = (2882, 37926), (2969, 38471), (26668, 27877)
MINE_CORE, MINE_FADE = 9., 14.
RIVER_CORE, RIVER_FADE = 8., 11.
RIVER_FADE_MAX = 15.    # v1.12b: each river site fades out as wide as its neighbours' cores allow
SECTION = 8.           # tiles of OG centre line on each side of the slot foot point
STATS = {}


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def rot(v, k):
    """Rotate (x, z) vectors by k*90 degrees in the Direction sense (angle from +x towards +z)."""
    v = np.asarray(v, float)
    x, z = v[..., 0], v[..., 1]
    k %= 4
    if k == 0:
        r = (x, z)
    elif k == 1:
        r = (-z, x)
    elif k == 2:
        r = (-x, -z)
    else:
        r = (z, -x)
    return np.stack(r, -1)


# ------------------------------------------------------------------ OG library
def _objects(game):
    import objects_v110 as O110
    return O110.template_objects(game)


def _river_lines(game):
    """Dense OG centre lines: list of arrays (x, z, water level, width) at <= .25 tile spacing."""
    import annoscene
    lines = []
    for c in annoscene.rivers_of(game):
        P, W = c['p'], c['w']
        pts = []
        for k in range(len(P)-1):
            if len(c['o']) == len(P) and len(c['i']) == len(P):
                a, b, cc, d = P[k], P[k]+c['o'][k], P[k+1]+c['i'][k+1], P[k+1]
            else:
                a, d = P[k], P[k+1]
                b, cc = a+(d-a)/3, a+2*(d-a)/3
            m = max(2, int(np.hypot(*(d-a)[[0, 2]])*4)+1)
            for t in np.linspace(0, 1, m, endpoint=False):
                q = (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t**2*cc+t**3*d
                pts.append((q[0], q[2], q[1], (1-t)*W[k]+t*W[k+1]))
        pts.append((P[-1][0], P[-1][2], P[-1][1], W[-1]))
        L = np.array(pts)
        if L[0, 2] < L[-1, 2]:                      # flow direction = falling water level
            L = L[::-1]
        lines.append(L)
    return lines


def library():
    """S1: _library() built once per process (same inputs), every call gets its own deep copy (S1_OGCACHE=0: per call)."""
    import s1_fast
    if s1_fast.og_cache_on():
        key = ('library', tuple(SRC), MINE_G, RIVER_G, SECTION, id(_objects), id(_river_lines), id(ogdata.islands))
        return s1_fast.og_copy(key, _library)
    return _library()


def _library():
    """All OG mine / river slots of XL01-04 with their WorkArea pose, plus OG river SECTIONS (kind 'rsec'):
    the centre line +-SECTION tiles around one slot, or around two neighbouring slots of the same river
    (OG pair, 8-20 tiles apart along the line) - members keep their exact OG relation to the line."""
    import slotcheck
    sites = []
    isl = {I.name: I for I in ogdata.islands(SRC) if I.name in SRC}      # P6: only the 4 SRC islands are loaded
    for name in SRC:
        game, _ = slotcheck.load('og:'+name)
        objs, wa_of = _objects(game)
        slot_wa = {v: k for k, v in wa_of.items()}
        env = np.frombuffer(ogdata.field(game, 'val', 'EnvironmentGRid'), 'u1')
        m = int(round(np.sqrt(len(env))))
        env = env[:m*m].reshape(m, m)
        lines = _river_lines(game)
        on_line = {}
        for oid, o in objs.items():
            g = o['guid']
            if g not in MINE_G+RIVER_G or 'pos' not in o:
                continue
            wa = objs.get(slot_wa.get(oid))
            rec = dict(src=name, oid=oid, guid=g, kind='mine' if g in MINE_G else 'river',
                       pos=np.array(o['pos'], float), dir=float(o['dir']),
                       wa=None if wa is None else (np.array(wa['pos'], float), float(wa['dir']), wa['guid']),
                       I=isl[name], env=env)
            sites.append(rec)
            if rec['kind'] == 'river':
                best = None
                for li, L in enumerate(lines):
                    d = np.hypot(L[:, 0]-o['pos'][0], L[:, 1]-o['pos'][2])
                    j = int(np.argmin(d))
                    if best is None or d[j] < best[0]:
                        best = (d[j], li, j)
                if best[0] <= 6:
                    on_line.setdefault(best[1], []).append((best[2], rec))
        for li, members in on_line.items():
            L = lines[li]
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(L[:, :2], axis=0).T))]
            members.sort(key=lambda m: m[0])
            groups = [[m] for m in members]
            groups += [[a, b] for a, b in zip(members, members[1:]) if 8 <= s[b[0]]-s[a[0]] <= 20]
            for grp in groups:
                ja, jb = grp[0][0], grp[-1][0]
                lo, hi = s[ja]-SECTION, s[jb]+SECTION
                if lo < s[0]+1 or hi > s[-1]-1:
                    continue                      # spring / mouth: no full section on both sides
                sel = (s >= lo) & (s <= hi)
                jm = int(np.argmin(np.abs(s-(s[ja]+s[jb])/2)))
                sites.append(dict(kind='rsec', src=name, members=[g[1] for g in grp], I=isl[name], env=env,
                                  section=L[sel].copy(), foot=L[jm].copy(), s_a=float(s[ja]-lo), s_b=float(s[jb]-lo),
                                  tangent=(L[min(jm+8, len(L)-1), :2]-L[max(jm-8, 0), :2])))
    return sites


# ------------------------------------------------------------------ pasting
def _grids(out):
    return {'h': out['h'], 'gdisp': out['gdisp'], 'rdisp': out['rdisp'], 'area': out['area'], 'trees': out['trees'],
            'grit': out['grit'], 'ids': out['ids'], 'alpha': out['alpha']}


def _src_coords(q, k, t):
    """Target (x, z) -> OG (x, z) for the transform p' = rot(p, k) + t."""
    return rot(q-np.asarray(t, float), -k)


def paste(out, site, k, t, c, core, fade, patch, room=None):
    """Copy the OG window of `site` (transform rot k, translation t, height offset c) into `out`.
    G1: the height blend ring widens (grund_g1.seam_fade, up to `room`) so the seam stays plain-like."""
    I = site['I']
    centre = rot(site['pos'][[0, 2]], k)+t
    import grund_g1
    hfade = grund_g1.seam_fade(out, I, centre, k, t, c, core, fade, room, site.get('kind'))
    # vertex grids (2N+1, coordinate = index/2): heights blended, displacement copied in the hard core
    R = int(max(fade, hfade or 0))+2
    i0 = np.arange(max(0, int(2*(centre[1]-R))), min(2*N+1, int(2*(centre[1]+R))+1))
    j0 = np.arange(max(0, int(2*(centre[0]-R))), min(2*N+1, int(2*(centre[0]+R))+1))
    ii, jj = np.meshgrid(i0, j0, indexing='ij')
    q = np.stack([jj/2., ii/2.], -1)
    d = np.hypot(q[..., 0]-centre[0], q[..., 1]-centre[1])
    w = 1-smooth((d-core)/(fade-core))
    src = _src_coords(q, k, t)
    si = np.clip(np.rint(src[..., 1]*2).astype(int), 0, 2*I.n)
    sj = np.clip(np.rint(src[..., 0]*2).astype(int), 0, 2*I.n)
    og_h = I.gh[si, sj]+c
    h_old = out['h'][ii, jj].copy()
    if hfade:                     # G1: exact OG core, outside only the core-edge mismatch fades out (no OG relief)
        out['h'][ii, jj] = grund_g1.seam_blend(out, I, centre, k, t, c, core, hfade, ii, jj, q, d, og_h)
    else:
        out['h'][ii, jj] = out['h'][ii, jj]*(1-w)+og_h*w
    hard = (d <= core) if hfade else (w > .5)
    K = out.get('m1_pool_keep')
    if K is not None:             # T2: a spring pool pasted before (module_m1) keeps its OG bed and rim
        Kw = K[ii, jj]
        out['h'][ii, jj] = out['h'][ii, jj]*(1-Kw)+h_old*Kw
        hard &= Kw <= .5
    out['gdisp'][ii[hard], jj[hard]] = I.gdisp[si[hard], sj[hard]]
    out['rdisp'][ii[hard], jj[hard]] = I.rdisp[si[hard], sj[hard]]
    # cell grids (index i <-> centre (i+.5)/res): copied where the blend weight is > .5
    A, D = I.mats()
    cells = {}
    keys = [('area', 1, I.area), ('trees', 1, I.trees), ('grit', 2, I.grit2)]
    if B1_MATS['on']:
        b1_paste_mats(out, A, D, I.n, centre, k, t, core, fade)
    else:
        keys += [('ids', 4, D), ('alpha', 8, A)]
    for key, res, grid in keys:
        lim = out[key].shape[0]
        ring = organic_ring(fade, core) if key in ('trees', 'grit') else fade
        lo_z, hi_z = max(0, int((centre[1]-ring-1)*res)), min(lim, int((centre[1]+ring+1)*res)+1)
        lo_x, hi_x = max(0, int((centre[0]-ring-1)*res)), min(lim, int((centre[0]+ring+1)*res)+1)
        ci, cj = np.meshgrid(np.arange(lo_z, hi_z), np.arange(lo_x, hi_x), indexing='ij')
        qq = np.stack([(cj+.5)/res, (ci+.5)/res], -1)
        dd = np.hypot(qq[..., 0]-centre[0], qq[..., 1]-centre[1])
        # The native discrete grids end at the boundary of the unchanged
        # native height. The blended apron inherits the destination grids.
        if key in ('trees', 'grit'):      # T2: visible grids follow the organic material boundary
            sel = organic_w(qq, centre, core, fade) > .5
        else:
            sel = (dd <= core) if hfade and key == 'area' else ((1-smooth((dd-core)/(fade-core))) > .5)
        sq = _src_coords(qq[sel], k, t)
        sres = grid.shape[0]/I.n
        r = np.clip(np.floor(sq[:, 1]*sres).astype(int), 0, grid.shape[0]-1)
        cc = np.clip(np.floor(sq[:, 0]*sres).astype(int), 0, grid.shape[1]-1)
        out[key][ci[sel], cj[sel]] = np.asarray(grid[r, cc]).astype(out[key].dtype)
        if key == 'area':
            cells = dict(i=ci[sel], j=cj[sel], r=r, c=cc)
    # tile data the build re-derives: keep the OG values for the post-encode patch
    em = site['env'].shape[0]
    patch['idx'].append(cells['i']*N+cells['j'])
    patch['area'].append(I.area[cells['r'], cells['c']].astype('<u2'))
    patch['river'].append(I.river[cells['r'], cells['c']])
    patch['ford'].append(I.ford[cells['r'], cells['c']])
    patch['tree'].append(I.trees[cells['r'], cells['c']])
    patch['env'].append(site['env'][cells['r']*em//I.n, cells['c']*em//I.n])
    return centre


# B1 (report b1-fluesse): the ground materials of a site were copied with a hard cut where the height blend
# passes .5 (radius (core+fade)/2) - every mine / river site left a disc of OG ground with a crisp round border
# (L-0003: 23-tile discs, most of the straight / hard material seams of the zerklueftet islands).  Now the
# material stack is blended over the fade ring like the heights: OG weights * w + ours * (1-w), per texel, the
# 6 strongest materials of each id cell re-encoded as the lerp-over stack.  Core (w = 1) stays 1:1 OG.
B1_MATS = {'on': True}


def _mat_w32(idp, alp):
    """Per texel material weights (n, 32) of packed 6-layer ids / alpha (layer 0 bottom, 5 on top)."""
    idp = np.asarray(idp).astype(np.int64); alp = np.asarray(alp).astype(np.int64)
    W = np.zeros((len(idp), 32), np.float32)
    rest = np.ones(len(idp), np.float32)
    r = np.arange(len(idp))
    for L in range(5, -1, -1):
        al = ((alp >> (5*L)) & 31).astype(np.float32)/31
        np.add.at(W, (r, (idp >> (5*L)) & 31), al*rest)
        rest *= 1-al
    return W


def _mat_encode(Wb):
    """(cells, 4 texels, 32) weights -> packed ids (cells,) and alpha (cells, 4): the 6 strongest materials of
    the cell, the strongest at the bottom (alpha 31), lerp-over alphas from the cumulative weights."""
    S = Wb.sum(1)
    top = np.argsort(-S, axis=1, kind='stable')[:, :6]
    ws = np.take_along_axis(Wb, top[:, None, :], 2)
    tot = ws.sum(2, keepdims=True)
    ws = np.where(tot > 1e-6, ws/np.maximum(tot, 1e-6), np.eye(6, dtype=np.float32)[0])
    rem = np.cumsum(ws, 2)
    a = np.where(rem > 1e-6, ws/np.maximum(rem, 1e-6), 0.)
    q = np.clip(np.rint(a*31), 0, 31).astype(np.int64)
    q[..., 0] = 31
    sh = (5*np.arange(6)).astype(np.int64)
    alpha = (q << sh).sum(2)
    ids = (top.astype(np.int64) << sh).sum(1)
    return ids, alpha


# T2 (tester 22.11. g2b-3 / g2b-5 "geometrische Form um den Bergslot"): the B1 blend ran over a perfect circle and a
# narrow ring (river 8 -> 11 tiles, mine 9 -> 14), the grit decals and the tree grid were cut hard on the circle
# radius (core + fade) / 2, and the ring stack was re-encoded lerp-over, which the engine reads as weights
# (boden_t1): the majority material gets alpha 31 and the blend sharpens to a step at w = .5.  Every slot window
# therefore showed its OG ground as a round / polygonal pad with a crisp edge against our ground.  Now:
#   * the ring is at least SLOT_RING tiles wide and its distance is warped by smooth value noise (SLOT_WARP of the
#     ring width, lattice SLOT_NOISE_L tiles), so the window boundary has no geometric shape; the core stays 1:1 OG
#   * grit and trees take the OG grid inside the same organic boundary (w > .5)
#   * with boden_t1 on, the ring is blended and encoded in the weight model (boden_t1.raw32 / encode_cells)
# Heights (grund_g1.seam_blend) and AreaIDs keep their rules: they are not visible as a shape and carry the gate.
SLOT_ORGANIC = os.environ.get('T2_SLOT_OFF', '') != '1'
SLOT_RING = 6.         # tiles: minimum material ring width (core -> outer edge)
SLOT_WARP = .8         # share of the ring width the boundary moves in or out (noise std .34: ~1.6 tiles)
SLOT_NOISE_L = (7., 3.)   # tiles: value-noise lattice spacings (two octaves, weights 1 / .35)
_RANK = []


def _hash01(i, j, salt):
    v = np.sin(i*12.9898+j*78.233+salt*37.719)*43758.5453
    return v-np.floor(v)


def value_noise(q, salt=0.):
    """Smooth deterministic noise in [-1, 1] at world tile coordinates q (..., 2): two octaves of lattice value noise,
    the same at a point whichever window asks (overlapping windows stay coherent)."""
    q = np.asarray(q, float)
    tot, norm = 0., 0.
    for o, L in enumerate(SLOT_NOISE_L):
        x, z = q[..., 0]/L+o*.37, q[..., 1]/L+o*.61
        x0, z0 = np.floor(x), np.floor(z)
        fx, fz = smooth(x-x0), smooth(z-z0)
        v00, v10 = _hash01(x0, z0, salt+o), _hash01(x0+1, z0, salt+o)
        v01, v11 = _hash01(x0, z0+1, salt+o), _hash01(x0+1, z0+1, salt+o)
        v = (v00*(1-fx)+v10*fx)*(1-fz)+(v01*(1-fx)+v11*fx)*fz
        a = 1. if o == 0 else .35
        tot, norm = tot+a*(2*v-1), norm+a
    return tot/norm


def organic_ring(fade, core):
    """T2: outer radius of the material / grit / tree ring."""
    return max(float(fade), core+SLOT_RING) if SLOT_ORGANIC else float(fade)


def organic_w(q, centre, core, fade):
    """T2 blend weight of a window: 1 in the core, 0 beyond the noise-warped ring (the plain radial ring when off)."""
    q = np.asarray(q, float)
    d = np.hypot(q[..., 0]-centre[0], q[..., 1]-centre[1])
    if not SLOT_ORGANIC:
        return 1-smooth((d-core)/(fade-core))
    span = organic_ring(fade, core)-core
    g = d+SLOT_WARP*span*value_noise(q)*smooth((d-core)/2.)
    return 1-smooth((g-core)/span)


def material_rank():
    """Typical stacking position of each material in the shipped islands (= build_sinus_viridis_16.material_rank,
    which cannot be imported here: the build modules read sys.argv at import)."""
    if not _RANK:
        _, D = ogdata.Island('roman_island_extralarge_04').mats()
        ids = np.asarray(D[::4, ::4])
        pos, cnt = np.zeros(32), np.zeros(32)
        for k in range(6):
            m = (ids >> (5*k)) & 31
            np.add.at(pos, m.ravel(), k)
            np.add.at(cnt, m.ravel(), 1)
        _RANK.append(np.where(cnt > 0, pos/np.maximum(cnt, 1), 3))
    return _RANK[0]


def blend_encode(o_ids, o_alpha, g_ids, g_alpha, wt, rank=None):
    """Texel blend ours * (1-wt) + OG * wt of (cells*4) texels (ids repeated per texel) -> id words (cells,), alpha
    words (cells, 4).  T1 weight model (engine shares; every texel keeps the blended raw alpha sum, our cell keeps
    its slot order); the B1 lerp-over stack when T2 or boden_t1 is off."""
    import boden_t1
    if not (boden_t1.ON and (SLOT_ORGANIC or rank is not None)):
        Wo, Wg = _mat_w32(o_ids, o_alpha), _mat_w32(g_ids, g_alpha)
        return _mat_encode((Wo*(1-wt[:, None])+Wg*wt[:, None]).reshape(-1, 4, 32))
    Ro, Rg = boden_t1.raw32(o_alpha, o_ids), boden_t1.raw32(g_alpha, g_ids)
    So, Sg = Ro.sum(-1), Rg.sum(-1)
    Wo, Wg = Ro/np.maximum(So, 1e-6)[:, None], Rg/np.maximum(Sg, 1e-6)[:, None]
    W = (Wo*(1-wt[:, None])+Wg*wt[:, None]).reshape(-1, 4, 32)
    scale = np.maximum(So*(1-wt)+Sg*wt, 1.).reshape(-1, 4)
    return boden_t1.encode_cells(np.asarray(o_ids).reshape(-1, 4)[:, 0], W, scale,
                                 material_rank() if rank is None else rank)


def b1_paste_mats(out, A, D, n_src, centre, k, t, core, fade):
    lim = out['ids'].shape[0]
    ring = organic_ring(fade, core)
    lo_z, hi_z = max(0, int((centre[1]-ring-1)*4)), min(lim, int((centre[1]+ring+1)*4)+1)
    lo_x, hi_x = max(0, int((centre[0]-ring-1)*4)), min(lim, int((centre[0]+ring+1)*4)+1)
    ci, cj = np.meshgrid(np.arange(lo_z, hi_z), np.arange(lo_x, hi_x), indexing='ij')
    ci, cj = ci.ravel(), cj.ravel()
    ti = (2*ci[:, None]+np.array([0, 0, 1, 1])).ravel()           # the 2 x 2 alpha texels of each id cell
    tj = (2*cj[:, None]+np.array([0, 1, 0, 1])).ravel()
    qt = np.stack([(tj+.5)/8, (ti+.5)/8], -1)
    wt = organic_w(qt, centre, core, fade)
    wc = wt.reshape(-1, 4)
    use = wc.max(1) > 1e-3
    if not use.any():
        return
    ci, cj = ci[use], cj[use]
    sel = np.repeat(use, 4)
    ti, tj, qt, wt = ti[sel], tj[sel], qt[sel], wt[sel]
    sq = _src_coords(qt, k, t)
    ra = np.clip(np.floor(sq[:, 1]*A.shape[0]/n_src).astype(int), 0, A.shape[0]-1)
    ca = np.clip(np.floor(sq[:, 0]*A.shape[1]/n_src).astype(int), 0, A.shape[1]-1)
    rd = np.clip(np.floor(sq[:, 1]*D.shape[0]/n_src).astype(int), 0, D.shape[0]-1)
    cd = np.clip(np.floor(sq[:, 0]*D.shape[1]/n_src).astype(int), 0, D.shape[1]-1)
    ids, alpha = blend_encode(np.repeat(np.asarray(out['ids'])[ci, cj], 4), np.asarray(out['alpha'])[ti, tj],
                              np.asarray(D)[rd, cd], np.asarray(A)[ra, ca], wt)
    full = wt.reshape(-1, 4).min(1) >= .999                       # core: the OG cells 1:1 (exact stack)
    ids = np.where(full, np.asarray(D)[rd, cd].reshape(-1, 4)[:, 0], ids)
    alpha = np.where(full[:, None], np.asarray(A)[ra, ca].reshape(-1, 4), alpha)
    out['ids'][ci, cj] = ids.astype(out['ids'].dtype)
    out['alpha'][ti, tj] = alpha.ravel().astype(out['alpha'].dtype)


def _place(site, k, t, c):
    """Slot + WorkArea pose after the transform."""
    p = rot(site['pos'][[0, 2]], k)+t
    rec = dict(kind=site['kind'], src=site['src'], src_pos=site['pos'].round(3).tolist(), src_dir=round(math.degrees(site['dir'])) % 360,
               rot=int(k*90), t=[int(t[0]), int(t[1])], offset=round(float(c), 3),
               pos=[float(p[0]), float(site['pos'][1]+c), float(p[1])], dir=(site['dir']+k*math.pi/2) % (2*math.pi))
    if site['wa'] is not None:
        wp, wd, wg = site['wa']
        q = rot(wp[[0, 2]], k)+t
        rec['wa'] = dict(pos=[float(q[0]), float(wp[1]+c), float(q[1])], dir=(wd+k*math.pi/2) % (2*math.pi), guid=wg)
    return rec


# ------------------------------------------------------------------ mines
def _window(I, pos, k, frac, W=12):
    """OG tile-centre window (2W+1)^2 around the transformed slot: area==1, dry, height."""
    off = np.arange(-W, W+1)
    dz, dx = np.meshgrid(off, off, indexing='ij')
    q = np.stack([frac[0]+dx+.5, frac[1]+dz+.5], -1)          # relative to floor(new pos) - see mine_sites
    src = rot(q, -k)+np.asarray(pos, float)
    r = np.clip(np.floor(src[..., 1]).astype(int), 0, I.n-1)
    c = np.clip(np.floor(src[..., 0]).astype(int), 0, I.n-1)
    hc = I.gh[2*r+1, 2*c+1]
    return I.area[r, c] == 1, hc > 0, hc


B3_MINE_HIGH = {'on': True, 'w': float(__import__('os').environ.get('B3_MINE_W') or 1.)}     # B3: score bonus per 3 m of foot height above the median building land


# VK (task 930cc11d66): K mine flank groups as the export gate counts them (f1_export.mine_geometry: nearest mountain
# body of AreaID 1, facing of the smoothed slope, konstrukt_a1._f1_links <= 60 tiles / 60 deg, K limit 4).  The DLC
# mine choice had no flank rule: K-66 / K-1 exports carried groups of 5-10 mines on one flank.  The grouping uses
# the window's own AreaIDs (kontinent_r4 continent_area0), not the pseudo mountain of the non-core band, which would
# join every seam mine into one body.  VK_K_FLANK=0 = WS state.
K_FLANK_ON = os.environ.get('VK_K_FLANK', '1') == '1'
# one below the gate's K limit 4: the export groups on its own AreaIDs (pasted OG mine windows, seam blend) and joined
# one more mine than this model (K-66 first fix build: pick <= 4, export flank_max 5)
K_FLANK_MAX = int(os.environ.get('VK_K_FLANK_MAX', '3'))
# K-1 v0: with 3 per flank the arrangement stayed at 20-28 of 31 mines -> the refused candidates fill up to the gate
# limit when the margin costs the slot count.  K-66 fix2: the two mines the export cut off (w -1, flat pocket behind
# the blended foothill ramp) sat 17-20 tiles from the hull -> K feet within K_BAND_HD of the hull come last.
K_BAND_HD = 24.
# K-66 fix3 v1 / fix4 v1: the export joined hull-band mines (hull distance 10-12) to the group on the next core body
# (the blend joins the band to the kept OG massifs) -> in the flank model a band mine links to every mine within the
# link distance and angle, whatever its body.
# K-12 fix6 v1: the export chained 5 band mines (hull distance 10-12, 21-33 tiles apart) into one group while
# their window facings differed by 74-86 deg (the seam blend re-shapes the band slopes) -> two band mines within
# the link distance join one group whatever their facing.  VK_K_BAND_CHAIN=0 = fix6 state.
K_BAND_CHAIN = os.environ.get('VK_K_BAND_CHAIN', '1') == '1'


_P3_FLANK = []           # [(key, (mountain, mz, mx, gz, gx))] of _k_flank, last 2 terrains


def _p3_component_size(links):
    """Size of the connected component of the LAST node of the undirected graph of a dense matrix (edge wherever
    links[i, j] or links[j, i] is non-zero): what (lab == lab[-1]).sum() of scipy connected_components(links,
    directed=False) gives for a boolean matrix, without scipy's per-call graph validation (97 % of the test)."""
    a = np.asarray(links) != 0
    a = a | a.T
    n = a.shape[0]
    seen = np.zeros(n, bool)
    seen[n-1] = True
    front = np.array([n-1])
    while front.size:
        nb = a[front].any(0) & ~seen
        seen |= nb
        front = np.flatnonzero(nb)
    return int(seen.sum())


def _k_flank(out, hc, dry):
    """K only: test p (x, z) -> True while the flank group it joins stays within the limit; add(p) records it.
    P3: = _k_flank_ref; the label / edt / gradient fields are kept per input content (the finder is called up to 15
    times on one terrain) and the group size is a breadth-first search on the same link graph."""
    if not P3_ON:
        return _k_flank_ref(out, hc, dry)
    import minen_f3
    import f1_export
    area0 = out.get('continent_area0')
    if not K_FLANK_ON or area0 is None or minen_f3.klass(None) != 'K':
        return None
    from scipy.ndimage import label, gaussian_filter
    from konstrukt_a1 import _f1_links
    key = _p3_hash(np.asarray(area0), dry, hc)
    hit = [v for k_, v in _P3_FLANK if k_ == key]
    if hit:
        mountain, mz, mx, gz, gx = hit[0]
        P3_STATS['flank_hits'] = P3_STATS.get('flank_hits', 0)+1
    else:
        mountain, _ = label((area0 == 1) & dry)
        _, (mz, mx) = edt(mountain == 0, return_indices=True)
        gz, gx = np.gradient(gaussian_filter(hc, 6.))
        _P3_FLANK.append((key, (mountain, mz, mx, gz, gx)))
        del _P3_FLANK[:-2]
    limit = min(K_FLANK_MAX, f1_export.dlc('K', 'flank', f1_export.FLANK_MAX))
    test_gate = f1_export.dlc('K', 'flank', f1_export.FLANK_MAX)
    n = hc.shape[0]
    pts, faces, groups = [], [], []

    hd = out.get('continent_hd')

    bands = []

    def row(p):
        zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
        band = hd is not None and hd[zi, xi] < K_BAND_HD
        return float(np.arctan2(-gz[zi, xi], -gx[zi, xi])), int(mountain[mz[zi, xi], mx[zi, xi]]) or -len(pts)-1, band

    def test(p, commit=False, cap=None):
        face, group, band = row(p)
        M = np.asarray(pts+[list(p)], float).reshape(-1, 2)
        links = _f1_links(M, faces+[face], groups+[group])
        B = np.asarray(bands+[band], bool)
        if B.any():                                  # band mines: any body
            links = links | (_f1_links(M, faces+[face], [0]*len(M)) & (B[:, None] | B[None, :]))
            if K_BAND_CHAIN:                         # band to band: the seam blend re-shapes the facing
                links = links | (_f1_links(M, [0.]*len(M), [0]*len(M)) & B[:, None] & B[None, :])
        ok = _p3_component_size(links) <= (cap or limit)
        if ok and commit:
            pts.append(list(p))
            faces.append(face)
            groups.append(group)
            bands.append(band)
        return ok
    test.gate = test_gate
    return test


def _k_flank_ref(out, hc, dry):
    """P3: _k_flank before P3 (P3_OFF=1), unchanged.  K only: test p (x, z) -> True while the flank group it joins stays within the limit; add(p) records it."""
    import minen_f3
    import f1_export
    area0 = out.get('continent_area0')
    if not K_FLANK_ON or area0 is None or minen_f3.klass(None) != 'K':
        return None
    from scipy.ndimage import label, gaussian_filter
    from konstrukt_a1 import _f1_links
    mountain, _ = label((area0 == 1) & dry)
    _, (mz, mx) = edt(mountain == 0, return_indices=True)
    gz, gx = np.gradient(gaussian_filter(hc, 6.))
    limit = min(K_FLANK_MAX, f1_export.dlc('K', 'flank', f1_export.FLANK_MAX))
    test_gate = f1_export.dlc('K', 'flank', f1_export.FLANK_MAX)
    n = hc.shape[0]
    pts, faces, groups = [], [], []

    hd = out.get('continent_hd')

    bands = []

    def row(p):
        zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
        band = hd is not None and hd[zi, xi] < K_BAND_HD
        return float(np.arctan2(-gz[zi, xi], -gx[zi, xi])), int(mountain[mz[zi, xi], mx[zi, xi]]) or -len(pts)-1, band

    def test(p, commit=False, cap=None):
        face, group, band = row(p)
        M = np.asarray(pts+[list(p)], float).reshape(-1, 2)
        links = _f1_links(M, faces+[face], groups+[group])
        B = np.asarray(bands+[band], bool)
        if B.any():                                  # band mines: any body
            links = links | (_f1_links(M, faces+[face], [0]*len(M)) & (B[:, None] | B[None, :]))
            if K_BAND_CHAIN:                         # band to band: the seam blend re-shapes the facing
                links = links | (_f1_links(M, [0.]*len(M), [0]*len(M)) & B[:, None] & B[None, :])
        from scipy.sparse.csgraph import connected_components
        _, lab = connected_components(links, directed=False)
        ok = int((lab == lab[-1]).sum()) <= (cap or limit)
        if ok and commit:
            pts.append(list(p))
            faces.append(face)
            groups.append(group)
            bands.append(band)
        return ok
    test.gate = test_gate
    return test


def _k_band_last(out, cand, mines):
    """K: mine candidates within K_BAND_HD of the hull after all core candidates (score order kept in each part)."""
    hd = out.get('continent_hd')
    if hd is None:
        return cand
    n = hd.shape[0]

    def band(c):
        p = rot(mines[c[1]]['pos'][[0, 2]], c[2])+np.asarray(c[3])
        return hd[min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)] < K_BAND_HD
    return sorted(cand, key=band)



# P3 (task ef43dbe7ed): the same mine site choice, faster and byte-identical.  slots_r3b.mine_sites calls the
# derived finder up to 15 times per arrangement (5 B3 weights x 3 levels) on the SAME terrain: the window match of
# every (OG mine site, rotation, foot) does not depend on the B3 weight, and levels 0 / 1 share the foot set.  The
# per-(site, rotation) arrays are kept for the last terrains (key = content hash of every input of the match), the
# weight term is applied per call with the same float operations.  The distance test against `taken` is one
# vectorised hypot per taken position instead of a Python loop per candidate (same element operation).
# P3_OFF=1: mine_sites_ref, and every finder derived from the text (slots_r3b._derive, also via konstrukt_a1) reads
# the *_ref text (slots_r3b._function_source).  The P3 text keeps every snippet those derivations edit.
P3_ON = os.environ.get('P3_OFF', '') != '1'
_P3_SCORES = []          # [(key, mines, {(si, k): (b, t, A, cc, mis, rms, extra)})], most recent last
_P3_SCORES_MAX = 4
P3_STATS = {'score_hits': 0, 'score_miss': 0}


def _p3_hash(*parts):
    """Content key of numpy arrays / plain values (dtype, shape and bytes of every array)."""
    import hashlib
    h = hashlib.blake2b(digest_size=24)
    for p in parts:
        if isinstance(p, np.ndarray):
            p = np.ascontiguousarray(p)
            h.update(repr((p.dtype.str, p.shape)).encode())
            h.update(p.tobytes())
        else:
            h.update(repr(p).encode())
        h.update(b'\x00|')
    return h.digest()


def _p3_mine_scores(mines, mount, dry, hc, cz, cx, match_plain, W, off, disc, ring):
    """{(si, k): (b, t, A, cc, mis, rms, extra)} of mine_sites_ref's window match (A = 3*mis+.25*rms+1.*coastmis,
    extra = the g1_probe_optics plain rim term or None); computed exactly as there, kept per input content."""
    key = _p3_hash(hc, mount, dry, cz, cx, bool(match_plain), W, float(MINE_CORE), N,
                   tuple(id(s) for s in mines), *[np.asarray(s['pos']) for s in mines])
    for i, (k_, ms, val) in enumerate(_P3_SCORES):
        if k_ == key and len(ms) == len(mines) and all(a is b for a, b in zip(ms, mines)):
            _P3_SCORES.append(_P3_SCORES.pop(i))
            P3_STATS['score_hits'] += 1
            return val
    P3_STATS['score_miss'] += 1
    val = {}
    for si, s in enumerate(mines):
        for k in range(4):
            rp = rot(s['pos'][[0, 2]], k)
            t = np.rint(np.column_stack([cx+.5, cz+.5])-rp).astype(int)
            newp = rp+t
            base = np.floor(newp).astype(int)
            R = (base[:, 1, None]+off[None, :])
            C = (base[:, 0, None]+off[None, :])
            ok = (R.min(1) >= 0) & (R.max(1) < N) & (C.min(1) >= 0) & (C.max(1) < N)
            if not ok.any():
                continue
            R, C, b = R[ok], C[ok], np.flatnonzero(ok)
            our_a1 = mount[R[:, :, None], C[:, None, :]]
            our_dry = dry[R[:, :, None], C[:, None, :]]
            our_h = hc[R[:, :, None], C[:, None, :]]
            a1w, dryw, hw = _window(s['I'], s['pos'][[0, 2]], k, (base[0]-newp[0]), W)
            mis = ((our_a1 != a1w[None]) & disc[None]).sum((1, 2))/disc.sum()
            coastmis = ((our_dry != dryw[None]) & disc[None]).sum((1, 2))
            diff = our_h-hw[None]
            cc = np.median(diff[:, ring], 1)
            rms = np.sqrt((((diff-cc[:, None, None])**2)*disc[None]).sum((1, 2))/disc.sum())
            A = 3*mis+.25*rms+1.*coastmis
            extra = None
            if match_plain:
                plain_rim = ring[None] & our_dry & dryw[None] & ~our_a1 & ~a1w[None]
                mismatch = np.where(plain_rim, np.abs(diff-cc[:, None, None]), 0.)
                extra = mismatch.sum((1, 2))/np.maximum(plain_rim.sum((1, 2)), 1)
            val[si, k] = (b, t, A, cc, mis, rms, extra)
    _P3_SCORES.append((key, list(mines), val))
    del _P3_SCORES[:-_P3_SCORES_MAX]
    return val


def _p3_positions(cand, rp):
    """rot(site pos, k)+t of every candidate as one (n, 2) array (same element operations as the per-candidate
    rot(...)+t of mine_sites_ref / _k_band_last)."""
    if not cand:
        return np.zeros((0, 2))
    return np.array([rp[c[1], c[2]] for c in cand])+np.array([c[3] for c in cand])


def _p3_band_last(out, cand, P):
    """_k_band_last with the candidate positions given (stable: core candidates first, score order kept)."""
    hd = out.get('continent_hd')
    if hd is None or not cand:
        return cand, P
    n = hd.shape[0]
    zi = np.minimum(np.maximum(P[:, 1].astype(int), 0), n-1)
    xi = np.minimum(np.maximum(P[:, 0].astype(int), 0), n-1)
    band = hd[zi, xi] < K_BAND_HD
    order = [i for i in range(len(cand)) if not band[i]]+[i for i in range(len(cand)) if band[i]]
    return [cand[i] for i in order], P[order]


def mine_sites(out, lib, want, taken, rng):
    h = out['h']
    hc = h[1::2, 1::2]
    dry = hc > 0
    match_plain = out.get('g1_probe_optics', False)
    from grund_g1 import dlc_ground, mine_candidate_filter
    check_window = mine_candidate_filter(out, taken) if dlc_ground() else None
    flank = _k_flank(out, hc, dry) if dlc_ground() else None
    allowed = out.get('continent_slot_area')
    mount = (out['area'] == 1) & dry
    coast = edt(dry)
    rd = out['river_dist'][1::2, 1::2]
    keep = np.ones((N, N), bool)
    for key in ('og_coast4', 'og_bay4'):
        if key in out:
            keep &= ~out[key].reshape(N, 4, N, 4).any((1, 3))
    foot = (out['area'] == 8193) & dry & (edt(~mount) <= 1.5) & (coast > 22) & (rd > 16) & keep
    core = (out.get('lay') or {}).get('b3_core')
    import plateau_b3
    if core is not None and plateau_b3.B3_MINE_NOT_CORE:
        z0, x0, z1, x1 = [int(v) for v in core]
        foot[max(z0, 0):z1, max(x0, 0):x1] = False
    if allowed is not None:
        foot &= allowed
    cz, cx = np.nonzero(foot)
    pick = (cz % 2 == 0) & (cx % 2 == 0)
    cz, cx = cz[pick], cx[pick]
    b3_rel = np.zeros(len(cz))
    if B3_MINE_HIGH['on'] and len(cz):
        bl = hc[(out['area'] == 8193) & dry]
        b3_rel = np.clip((hc[cz, cx]-np.median(bl))/3., -1.5, 1.5) if bl.size else b3_rel
    W = 12
    off = np.arange(-W, W+1)
    disc = np.hypot(*np.meshgrid(off, off, indexing='ij')) <= W
    ring = disc & (np.hypot(*np.meshgrid(off, off, indexing='ij')) >= MINE_CORE)
    cand = []
    mines = [s for s in lib if s['kind'] == 'mine']
    scores = _p3_mine_scores(mines, mount, dry, hc, cz, cx, match_plain, W, off, disc, ring)
    for si in range(len(mines)):
        for k in range(4):
            e = scores.get((si, k))
            if e is None:
                continue
            b, t, A, cc, mis, rms, extra = e
            score = A-B3_MINE_HIGH['w']*b3_rel[b]
            if match_plain:
                score += extra
            for n in np.argsort(score)[:40]:
                cand.append((float(score[n]), si, k, tuple(t[b[n]]), float(cc[n]), float(mis[n]), float(rms[n])))
    cand.sort()
    rp = {(si, k): rot(mines[si]['pos'][[0, 2]], k) for si in range(len(mines)) for k in range(4)}
    P = _p3_positions(cand, rp)
    if flank is not None:
        cand, P = _p3_band_last(out, cand, P)
    # blocked[i]: candidate i lies closer than 2*MINE_FADE-4 to a position in `taken` (= the any(...) test of
    # mine_sites_ref; the derived finders edit that threshold), kept up to date for every position appended to
    # `taken` (by this loop or by anyone else)
    blocked = np.zeros(len(cand), bool)
    seen = 0
    chosen, used = [], set()
    refused = []
    for i, (score, si, k, t, c, mis, rms) in enumerate(cand):
        if len(chosen) >= want:
            break
        if si in used:
            continue
        if len(taken) != seen:
            if len(taken) < seen:             # `taken` only grows; if not, start over (stays exact)
                blocked[:] = False
                seen = 0
            blocked |= np.any([np.hypot(*(P-q).T) < 2*MINE_FADE-4 for q in taken[seen:]], 0)
            seen = len(taken)
        if blocked[i]:
            continue
        p = rot(mines[si]['pos'][[0, 2]], k)+t
        if flank is not None and not flank(p):
            refused.append((score, si, k, t, c, mis, rms))
            continue
        if check_window is not None and not check_window(mines[si], k, np.array(t), c):
            continue
        if flank is not None:
            flank(p, True)
        chosen.append((mines[si], k, np.array(t), c, dict(score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2))))
        used.add(si)
        taken.append(p)
    for score, si, k, t, c, mis, rms in refused:      # VK (K): fill up to the gate's flank limit (as mine_sites_ref)
        if len(chosen) >= want:
            break
        p = rot(mines[si]['pos'][[0, 2]], k)+t
        if si in used or min([np.hypot(*(p-q)) for q in taken]+[1e9]) < 2*MINE_FADE-4:
            continue
        if not flank(p, cap=flank.gate):
            continue
        if check_window is not None and not check_window(mines[si], k, np.array(t), c):
            continue
        flank(p, True, cap=flank.gate)
        chosen.append((mines[si], k, np.array(t), c, dict(score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2),
                                                          k_flank_fill=True)))
        used.add(si)
        taken.append(p)
    return chosen


def mine_sites_ref(out, lib, want, taken, rng):
    """P3: the mine site choice before P3 (P3_OFF=1), unchanged."""
    h = out['h']
    hc = h[1::2, 1::2]
    dry = hc > 0
    match_plain = out.get('g1_probe_optics', False)
    from grund_g1 import dlc_ground, mine_candidate_filter
    check_window = mine_candidate_filter(out, taken) if dlc_ground() else None
    flank = _k_flank(out, hc, dry) if dlc_ground() else None
    allowed = out.get('continent_slot_area')
    mount = (out['area'] == 1) & dry
    coast = edt(dry)
    rd = out['river_dist'][1::2, 1::2]
    keep = np.ones((N, N), bool)
    for key in ('og_coast4', 'og_bay4'):
        if key in out:
            keep &= ~out[key].reshape(N, 4, N, 4).any((1, 3))
    foot = (out['area'] == 8193) & dry & (edt(~mount) <= 1.5) & (coast > 22) & (rd > 16) & keep
    core = (out.get('lay') or {}).get('b3_core')
    import plateau_b3
    if core is not None and plateau_b3.B3_MINE_NOT_CORE:   # B3: no mine / aqueduct slot inside the Stadtkern plan
        z0, x0, z1, x1 = [int(v) for v in core]             # rectangle (the height bonus pulled slots onto needles in
        foot[max(z0, 0):z1, max(x0, 0):x1] = False         # the city plain: XL-0145 city_compact_tiles red)
    if allowed is not None:
        foot &= allowed
    cz, cx = np.nonzero(foot)
    pick = (cz % 2 == 0) & (cx % 2 == 0)
    cz, cx = cz[pick], cx[pick]
    # B3 (report b3-plateaus): prefer mountain feet ABOVE the settlement land - the aqueduct basin is built on
    # these slots and the water only flows downhill (OG: 46-97 % of the building land lies below the median slot)
    b3_rel = np.zeros(len(cz))
    if B3_MINE_HIGH['on'] and len(cz):
        bl = hc[(out['area'] == 8193) & dry]
        b3_rel = np.clip((hc[cz, cx]-np.median(bl))/3., -1.5, 1.5) if bl.size else b3_rel
    W = 12
    off = np.arange(-W, W+1)
    disc = np.hypot(*np.meshgrid(off, off, indexing='ij')) <= W
    ring = disc & (np.hypot(*np.meshgrid(off, off, indexing='ij')) >= MINE_CORE)
    cand = []
    mines = [s for s in lib if s['kind'] == 'mine']
    for si, s in enumerate(mines):
        for k in range(4):
            rp = rot(s['pos'][[0, 2]], k)
            t = np.rint(np.column_stack([cx+.5, cz+.5])-rp).astype(int)
            newp = rp+t
            base = np.floor(newp).astype(int)
            # sample positions in OG coordinates for tile centres floor(newp)+off+.5
            R = (base[:, 1, None]+off[None, :])
            C = (base[:, 0, None]+off[None, :])
            ok = (R.min(1) >= 0) & (R.max(1) < N) & (C.min(1) >= 0) & (C.max(1) < N)
            if not ok.any():
                continue
            R, C, b = R[ok], C[ok], np.flatnonzero(ok)
            our_a1 = mount[R[:, :, None], C[:, None, :]]
            our_dry = dry[R[:, :, None], C[:, None, :]]
            our_h = hc[R[:, :, None], C[:, None, :]]
            # OG window relative to the new slot (identical for all candidates of this site and k)
            a1w, dryw, hw = _window(s['I'], s['pos'][[0, 2]], k, (base[0]-newp[0]), W)
            mis = ((our_a1 != a1w[None]) & disc[None]).sum((1, 2))/disc.sum()
            coastmis = ((our_dry != dryw[None]) & disc[None]).sum((1, 2))
            diff = our_h-hw[None]
            cc = np.median(diff[:, ring], 1)
            rms = np.sqrt((((diff-cc[:, None, None])**2)*disc[None]).sum((1, 2))/disc.sum())
            score = 3*mis+.25*rms+1.*coastmis-B3_MINE_HIGH['w']*b3_rel[b]
            if match_plain:
                plain_rim = ring[None] & our_dry & dryw[None] & ~our_a1 & ~a1w[None]
                mismatch = np.where(plain_rim, np.abs(diff-cc[:, None, None]), 0.)
                score += mismatch.sum((1, 2))/np.maximum(plain_rim.sum((1, 2)), 1)
            for n in np.argsort(score)[:40]:
                cand.append((float(score[n]), si, k, tuple(t[b[n]]), float(cc[n]), float(mis[n]), float(rms[n])))
    cand.sort()
    if flank is not None:
        cand = _k_band_last(out, cand, mines)
    chosen, used = [], set()
    refused = []
    for score, si, k, t, c, mis, rms in cand:
        if len(chosen) >= want:
            break
        p = rot(mines[si]['pos'][[0, 2]], k)+t
        if si in used or any(np.hypot(*(p-q)) < 2*MINE_FADE-4 for q in taken):
            continue
        if flank is not None and not flank(p):
            refused.append((score, si, k, t, c, mis, rms))
            continue
        if check_window is not None and not check_window(mines[si], k, np.array(t), c):
            continue
        if flank is not None:
            flank(p, True)
        chosen.append((mines[si], k, np.array(t), c, dict(score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2))))
        used.add(si)
        taken.append(p)
    for score, si, k, t, c, mis, rms in refused:      # VK (K): fill up to the gate's flank limit
        if len(chosen) >= want:
            break
        p = rot(mines[si]['pos'][[0, 2]], k)+t
        if si in used or min([np.hypot(*(p-q)) for q in taken]+[1e9]) < 2*MINE_FADE-4:
            continue
        if not flank(p, cap=flank.gate):
            continue
        if check_window is not None and not check_window(mines[si], k, np.array(t), c):
            continue
        flank(p, True, cap=flank.gate)
        chosen.append((mines[si], k, np.array(t), c, dict(score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2),
                                                          k_flank_fill=True)))
        used.add(si)
        taken.append(p)
    return chosen


# ------------------------------------------------------------------ rivers
def _river_candidates(out, lib, fords, secs, check_blocked):
    paths = out['river_paths']
    hc = out['h'][1::2, 1::2]
    coast = edt(__import__('slots_a3').dry_or_river(out, hc))
    from grund_g1 import river_blocked, river_fit, river_rim
    distance = out.get('g1_plain_dist') if out.get('g1_rank_rims', True) else None
    rims = ({(id(m), k): river_rim(m, k, RIVER_CORE)
             for m in lib if m['kind'] == 'river' for k in range(4)} if distance is not None else {})
    cand = []
    ca = math.cos(math.radians(35))
    # P1c (speed, identical candidates): the rotated tangent / foot / section / member positions of every (section,
    # rotation) do not depend on the path point j -> computed once per call (rot is pure; same arrays as before).
    # rot_v@u is only a prefilter with a 1e-6 margin (it may round differently from u@v); every pair it keeps
    # passes the unchanged exact test float(u@v) < ca, so the kept set and the order are exactly the old ones.
    rots = []
    for si, rs in enumerate(secs):
        for k in range(4):
            v = rot(rs['tangent'], k)
            v = v/(np.linalg.norm(v)+1e-9)
            rots.append((si, rs, k, v, rot(rs['foot'][:2], k), rot(rs['section'][:, :2], k),
                         [rot(m['pos'][[0, 2]], k) for m in rs['members']]))
    rot_v = np.array([e[3] for e in rots], float).reshape(len(rots), -1)
    for pi, P in enumerate(paths):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
        tree = cKDTree(P[:, :2])
        others = [q[:, :2] for qi, q in enumerate(paths) if qi != pi]
        other = cKDTree(np.concatenate(others)) if others else None
        allowed = out.get('river_point_ok')            # generator 3: bank ring must fit an OG section
        # G1: at the strict slot levels the slot must reach the walkable plain; the relaxed levels (slots_r3b
        # P_ALLOWED False) drop it like the bank-ring test, the F3 access gate decides
        plain = None if locals().get('P_ALLOWED') is False else __import__('grund_g1').plain_mask(out, P)
        for j in range(8, len(P)-8, 2):
            x, z = P[j, :2]
            if allowed is not None and not allowed[pi][j]:
                continue
            if plain is not None and not plain[j]:
                continue
            if s[j] < 10 or s[-1]-s[j] < (26 if pi == 0 else 14):
                continue                                     # spring, mouth (main) / junction (tributary)
            if coast[int(z), int(x)] < 16 or (other is not None and other.query([x, z])[0] < 13):
                continue
            u = P[min(j+8, len(P)-1), :2]-P[max(j-8, 0), :2]
            u /= np.linalg.norm(u)+1e-9
            far = (rot_v@u < ca-1e-6).tolist() if rots else []
            for e, skip in zip(rots, far):
                if skip:
                    continue
                si, rs, k, v, foot_k, sec_k, mem_k = e
                if True:
                    if float(u@v) < ca:
                        continue
                    t = np.rint(P[j, :2]-foot_k).astype(int)
                    S = sec_k+t
                    dd, jj = tree.query(S)
                    # the joins (3 tiles at each end) must meet our line; inside the copied cores the
                    # OG channel replaces ours, so the middle may deviate more
                    ends = np.r_[dd[:12], dd[-12:]]
                    if ends.max() > 2. or dd.max() > 3.5 or not np.all(np.diff(jj[::4]) >= 0):
                        continue
                    if jj[0] < 4 or jj[-1] > len(P)-5:
                        continue
                    if check_blocked and any(river_blocked(m, k, t) for m in rs['members']):
                        continue
                    mem = [q+t for q in mem_k]
                    if any(coast[int(q[1]), int(q[0])] < 16 for q in mem):
                        continue
                    core = out.get('continent_slot_area')
                    if core is not None and any(not core[int(q[1]), int(q[0])] for q in mem):
                        continue
                    if any(np.hypot(q[0]-fx, q[1]-fz) < 14.4 for q in mem for fx, fz in fords):
                        continue
                    drop_og = rs['section'][0, 2]-rs['section'][-1, 2]
                    drop_our = P[jj[0], 2]-P[jj[-1], 2]
                    score = 2*ends.mean()+.3*dd.mean()+.8*abs(drop_og-drop_our)-.6*(len(mem)-1)
                    if rims:
                        rim = [rims[id(m), k] for m in rs['members']]
                        score += river_fit(out['h'], distance, rim, mem, t, P[j, 2]-rs['foot'][2])
                    cand.append((float(score), pi, j, si, k, tuple(t), int(jj[0]), int(jj[-1]),
                                 float(dd.mean()), float(dd.max()), float(drop_og), float(drop_our)))
    return cand



# P7 (speed, identical candidates): _river_candidates with the per (path point, section rotation) work done as
# batch array operations.  Same tuples, same order, same floats: the point filters, the direction vector u and the
# rot_v@u prefilter are the per-point code above; the exact angle test float(u@v) < ca runs for every pair inside
# the +-1e-6 band of the prefilter (outside it the prefilter decides, the same margin argument P1c uses); the shift
# t, the section points and their nearest path points (one cKDTree query over all pairs - each point is queried on
# its own, so dd / jj are the per-pair values) and the max / diff / index tests are element operations or exact
# reductions (max, all); every pair that passes them runs the unchanged per-pair code (blocked, coast, fords,
# score with dd.mean() / ends.mean() on the same 1-D arrays).  P7_OFF=1: _river_candidates_p6 (= the code above).
P7_ON = os.environ.get('P7_OFF', '') != '1'
P7_CHUNK = 1 << 21                       # section points per KD query batch (memory bound, no effect on results)


def _river_candidates_v(out, lib, fords, secs, check_blocked, P_END=2., P_MAX=3.5, P_COAST=16, P_OTHER=13,
                        P_ALLOWED=True, P_ANG=35, P_MOUTH=26, P_STEP=2):
    """= _river_candidates / slots_r3b's derived _river_candidates_p (the P_* defaults are the native levels)."""
    paths = out['river_paths']
    hc = out['h'][1::2, 1::2]
    coast = edt(__import__('slots_a3').dry_or_river(out, hc))
    from grund_g1 import river_blocked, river_fit, river_rim
    distance = out.get('g1_plain_dist') if out.get('g1_rank_rims', True) else None
    rims = ({(id(m), k): river_rim(m, k, RIVER_CORE)
             for m in lib if m['kind'] == 'river' for k in range(4)} if distance is not None else {})
    cand = []
    ca = math.cos(math.radians(P_ANG))
    rots = []
    for si, rs in enumerate(secs):
        for k in range(4):
            v = rot(rs['tangent'], k)
            v = v/(np.linalg.norm(v)+1e-9)
            rots.append((si, rs, k, v, rot(rs['foot'][:2], k), rot(rs['section'][:, :2], k),
                         [rot(m['pos'][[0, 2]], k) for m in rs['members']]))
    if not rots:
        return cand
    rot_v = np.array([e[3] for e in rots], float).reshape(len(rots), -1)
    groups = {}                                  # section length -> rotation indices (stackable section arrays)
    for ei, e in enumerate(rots):
        groups.setdefault(len(e[5]), []).append(ei)
    foot = np.array([e[4] for e in rots])
    for pi, P in enumerate(paths):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
        tree = cKDTree(P[:, :2])
        others = [q[:, :2] for qi, q in enumerate(paths) if qi != pi]
        other = cKDTree(np.concatenate(others)) if others else None
        allowed = out.get('river_point_ok') if P_ALLOWED else None
        plain = None if P_ALLOWED is False else __import__('grund_g1').plain_mask(out, P)
        pj, pe = [], []                          # the pairs that pass the angle test, in the per-pair loop order
        for j in range(8, len(P)-8, P_STEP):
            x, z = P[j, :2]
            if allowed is not None and not allowed[pi][j]:
                continue
            if plain is not None and not plain[j]:
                continue
            if s[j] < 10 or s[-1]-s[j] < (P_MOUTH if pi == 0 else 14):
                continue
            if coast[int(z), int(x)] < P_COAST or (other is not None and other.query([x, z])[0] < P_OTHER):
                continue
            u = P[min(j+8, len(P)-1), :2]-P[max(j-8, 0), :2]
            u /= np.linalg.norm(u)+1e-9
            ru = rot_v@u
            near = np.flatnonzero(ru >= ca-1e-6)
            if not len(near):
                continue
            sure = ru[near] >= ca+1e-6
            if sure.all():
                sel = near.tolist()
            else:
                sel = [ei for ei, ok in zip(near.tolist(), sure.tolist()) if ok or not float(u@rots[ei][3]) < ca]
            pj.extend([j]*len(sel))
            pe.extend(sel)
        if not pj:
            continue
        pj = np.array(pj)
        pe = np.array(pe)
        n = len(pj)
        T = np.rint(P[pj, :2]-foot[pe]).astype(int)
        res = [None]*n                           # per pair: (dd, jj) if it passes the fit tests
        Pn = len(P)
        slot = np.full(len(rots), -1)
        for L, eis in groups.items():
            idx = np.flatnonzero(np.isin(pe, eis))
            if not len(idx):
                continue
            sec = np.stack([rots[ei][5] for ei in eis])          # (len(eis), L, 2)
            slot[eis] = np.arange(len(eis))
            step = max(1, P7_CHUNK//max(L, 1))
            tips = sec[:, [0, L-1]]
            for a in range(0, len(idx), step):
                ix = idx[a:a+step]
                # stage 1 (same decisions): the two end points of the section are part of `ends` and carry jj[0] /
                # jj[-1] - a pair that fails there fails the full test; only the rest is queried point by point
                st = slot[pe[ix]]
                dt, jt = tree.query((tips[st]+T[ix][:, None, :]).reshape(-1, 2))
                dt = dt.reshape(len(ix), 2)
                jt = jt.reshape(len(ix), 2)
                keep = ~((dt[:, 0] > P_END) | (dt[:, 1] > P_END) | (jt[:, 0] < 4) | (jt[:, 1] > Pn-5))
                ix = ix[keep]
                if not len(ix):
                    continue
                S = sec[slot[pe[ix]]]+T[ix][:, None, :]
                dd, jj = tree.query(S.reshape(-1, 2))
                dd = dd.reshape(len(ix), L)
                jj = jj.reshape(len(ix), L)
                em = np.maximum(dd[:, :12].max(1), dd[:, -12:].max(1))
                ok = ~((em > P_END) | (dd.max(1) > P_MAX))
                ok &= (np.diff(jj[:, ::4], axis=1) >= 0).all(1)
                ok &= ~((jj[:, 0] < 4) | (jj[:, -1] > Pn-5))
                for r in np.flatnonzero(ok).tolist():
                    res[ix[r]] = (dd[r].copy(), jj[r].copy())
        for i in range(n):
            if res[i] is None:
                continue
            j = int(pj[i])
            si, rs, k, v, foot_k, sec_k, mem_k = rots[pe[i]]
            dd, jj = res[i]
            t = T[i].copy()
            ends = np.r_[dd[:12], dd[-12:]]
            if check_blocked and any(river_blocked(m, k, t) for m in rs['members']):
                continue
            mem = [q+t for q in mem_k]
            if any(coast[int(q[1]), int(q[0])] < P_COAST for q in mem):
                continue
            core = out.get('continent_slot_area')
            if core is not None and any(not core[int(q[1]), int(q[0])] for q in mem):
                continue
            if any(np.hypot(q[0]-fx, q[1]-fz) < 14.4 for q in mem for fx, fz in fords):
                continue
            drop_og = rs['section'][0, 2]-rs['section'][-1, 2]
            drop_our = P[jj[0], 2]-P[jj[-1], 2]
            score = 2*ends.mean()+.3*dd.mean()+.8*abs(drop_og-drop_our)-.6*(len(mem)-1)
            if rims:
                rim = [rims[id(m), k] for m in rs['members']]
                score += river_fit(out['h'], distance, rim, mem, t, P[j, 2]-rs['foot'][2])
            cand.append((float(score), pi, j, si, k, tuple(t), int(jj[0]), int(jj[-1]),
                         float(dd.mean()), float(dd.max()), float(drop_og), float(drop_our)))
    return cand


def _river_candidates_fast(out, lib, fords, secs, check_blocked):
    """P7: the native _river_candidates (river_sites / river_sites_ref look it up by this module name)."""
    import p7_fast
    return p7_fast.checked('_river_candidates', _river_candidates_p6, _river_candidates_v,
                           (out, lib, fords, secs, check_blocked), {})


_river_candidates_p6 = _river_candidates
if P7_ON:
    _river_candidates = _river_candidates_fast


def river_sites(out, lib, want, taken, fords, fit_cache=None):
    """Greedy choice of OG river sections along our rivers; `want` counts slots (pairs count twice).
    P3: = river_sites_ref; the blocked test of a (section, rotation, shift) is computed once per call (pass 2 meets
    every candidate of pass 1 again; grund_g1's block lists do not change inside the call) and the distance to
    `taken` is one vectorised hypot per member (same element operations)."""
    secs = [s for s in lib if s['kind'] == 'rsec']
    cand = None if fit_cache is None else fit_cache.get('candidates')
    if cand is None:
        cand = _river_candidates(out, lib, fords, secs, fit_cache is None)
        if fit_cache is not None:
            fit_cache['candidates'] = cand
    cand = sorted(cand)
    from grund_g1 import river_blocked
    chosen, used, spans, count = [], set(), [], 0
    memo = {}
    T, seen = np.zeros((0, 2)), [0]

    def near(mem):
        # the any(hypot) distance test of river_sites_ref over every member and every position in `taken`, with
        # `taken` as an array kept up to date (the derived finders edit the threshold)
        nonlocal T
        if len(taken) != seen[0]:
            T = np.array([np.asarray(q, float) for q in taken]).reshape(-1, 2) if taken else np.zeros((0, 2))
            seen[0] = len(taken)
        return bool(np.any([np.hypot(*(p-T).T) < RIVER_FADE+RIVER_CORE for p in mem]))
    # pass 1: every OG slot at most once; pass 2 (only if still short): an OG section may come a second
    # time in another rotation
    for score, pi, j, si, k, t, j0, j1, dm, dx, dro, dru in cand+[(c[0]+100,)+c[1:] for c in cand]:
        if count >= want:
            break
        rs = secs[si]
        if fit_cache is not None:
            b_ = memo.get((si, k, t))
            if b_ is None:
                b_ = memo[si, k, t] = any(river_blocked(m, k, t) for m in rs['members'])
            if b_:
                continue
        ids = [id(m) for m in rs['members']]
        mem = [rot(m['pos'][[0, 2]], k)+t for m in rs['members']]
        if count+len(mem) > want:
            continue
        if (score < 100 and any(i in used for i in ids)) or (si, k) in used:
            continue
        if near(mem):
            continue
        if any(pi == a and not (j1+6 < b0 or j0 > b1+6) for a, b0, b1 in spans):
            continue
        chosen.append((rs, k, np.array(t), pi, j, j0, j1, dict(score=round(score, 3), centre_dev_mean=round(dm, 2),
                                                               centre_dev_max=round(dx, 2), drop_og=round(dro, 2), drop_our=round(dru, 2),
                                                               slots_in_section=len(mem))))
        used.update(ids)
        used.add((si, k))
        spans.append((pi, j0, j1))
        taken.extend(mem)
        count += len(mem)
    return chosen


def river_sites_ref(out, lib, want, taken, fords, fit_cache=None):
    """P3: river_sites before P3 (P3_OFF=1), unchanged.  Greedy choice of OG river sections along our rivers; `want` counts slots (pairs count twice)."""
    secs = [s for s in lib if s['kind'] == 'rsec']
    cand = None if fit_cache is None else fit_cache.get('candidates')
    if cand is None:
        cand = _river_candidates(out, lib, fords, secs, fit_cache is None)
        if fit_cache is not None:
            fit_cache['candidates'] = cand
    cand = sorted(cand)
    from grund_g1 import river_blocked
    chosen, used, spans, count = [], set(), [], 0
    # pass 1: every OG slot at most once; pass 2 (only if still short): an OG section may come a second
    # time in another rotation
    for score, pi, j, si, k, t, j0, j1, dm, dx, dro, dru in cand+[(c[0]+100,)+c[1:] for c in cand]:
        if count >= want:
            break
        rs = secs[si]
        if fit_cache is not None and any(river_blocked(m, k, t) for m in rs['members']):
            continue
        ids = [id(m) for m in rs['members']]
        mem = [rot(m['pos'][[0, 2]], k)+t for m in rs['members']]
        if count+len(mem) > want:
            continue
        if (score < 100 and any(i in used for i in ids)) or (si, k) in used:
            continue
        if any(np.hypot(*(p-q)) < RIVER_FADE+RIVER_CORE for p in mem for q in taken):
            continue
        if any(pi == a and not (j1+6 < b0 or j0 > b1+6) for a, b0, b1 in spans):
            continue
        chosen.append((rs, k, np.array(t), pi, j, j0, j1, dict(score=round(score, 3), centre_dev_mean=round(dm, 2),
                                                               centre_dev_max=round(dx, 2), drop_og=round(dro, 2), drop_our=round(dru, 2),
                                                               slots_in_section=len(mem))))
        used.update(ids)
        used.add((si, k))
        spans.append((pi, j0, j1))
        taken.extend(mem)
        count += len(mem)
    return chosen


def splice(out, chosen):
    """Replace our centre line by the transformed OG sections; returns the water-level offset per section."""
    paths = [p.copy() for p in out['river_paths']]
    offsets = {}
    for pi in range(len(paths)):
        mine = sorted([c for c in chosen if c[3] == pi], key=lambda c: c[5], reverse=True)
        P = paths[pi]
        for rs, k, t, _, j, j0, j1, info in mine:
            sec = rs['section']
            S = rot(sec[:, :2], k)+t
            # joins: the outer 3 tiles of the section bend over onto our line (no kink, no gap)
            _, near = cKDTree(P[:, :2]).query(S)
            ramp = np.minimum(1, np.minimum(np.arange(len(S)), np.arange(len(S))[::-1])/12.)
            ramp = smooth(ramp)[:, None]
            S = S*ramp+P[near, :2]*(1-ramp)
            c = float(P[j, 2]-rs['foot'][2])
            wl = sec[:, 2]+c
            # tilt only outside the slot range [s_a, s_b] so both joins meet our water level
            ss = np.r_[0, np.cumsum(np.hypot(*np.diff(sec[:, :2], axis=0).T))]
            a = np.clip((rs['s_a']-ss)/max(rs['s_a'], 1e-6), 0, 1)
            b = np.clip((ss-rs['s_b'])/max(ss[-1]-rs['s_b'], 1e-6), 0, 1)
            tilt_in, tilt_out = float(P[j0, 2]-wl[0]), float(P[j1, 2]-wl[-1])
            wl = wl+a*tilt_in+b*tilt_out
            new = np.column_stack([S, wl, sec[:, 3]])
            sn = np.r_[0, np.cumsum(np.hypot(*np.diff(new[:, :2], axis=0).T))]
            st = np.arange(0, sn[-1], .5)
            new = np.column_stack([np.interp(st, sn, new[:, q]) for q in range(4)])
            P = np.vstack([P[:j0], new, P[j1+1:]])
            offsets[id(rs)] = c
            info['water_offset_m'] = round(c, 3)
            info['water_tilt_m'] = [round(tilt_in, 3), round(tilt_out, 3)]
        P[:, 2] = np.minimum.accumulate(P[:, 2])
        paths[pi] = P
    out['river_paths'] = paths
    # river_dist exactly like rivers_v16.carve (distance / (width/5))
    zz, xx = np.mgrid[:2*N+1, :2*N+1]*.5
    allp = np.concatenate([p[:, :2] for p in paths])
    allk = np.concatenate([p[:, 3] for p in paths])/5.
    r, jx = cKDTree(allp).query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=40)
    r, jx = r.reshape(xx.shape), jx.reshape(xx.shape)
    near = np.isfinite(r)
    out['river_dist'] = np.where(near, r/allk[np.minimum(jx, len(allk)-1)], 99.)
    return offsets


# ------------------------------------------------------------------ entry
def transplant(out, rng, n_river=13, n_mine=10):
    STATS.clear()
    lib = library()
    paths = out['river_paths']
    fords = ([paths[0][int(len(paths[0])*f), :2] for f in (.35, .62)] if len(paths) > 0 else [])
    fords += [paths[1][int(len(paths[1])*.55), :2]] if len(paths) > 1 else []
    taken = list(out.get('f1_src_taken', []))      # F1 waterfall springs (quelle_f1): keep slot windows out
    rchosen = river_sites(out, lib, n_river, taken, fords)
    offsets = splice(out, rchosen) if paths else {}
    finish_before_mines = out.get('g1_probe_optics', False)
    n_mine = out.get('g1_mine_target', n_mine)
    mchosen = [] if finish_before_mines else mine_sites(out, lib, n_mine, taken, rng)
    patch = {k: [] for k in ('idx', 'area', 'river', 'ford', 'tree', 'env')}
    for k, v in out.get('f1_src_patch', {}).items():   # F1 waterfall spring windows (quelle_f1) come first
        patch[k].extend(v)
    sites = []
    cores = [(rot(m['pos'][[0, 2]], k)+t, RIVER_CORE) for rs, k, t, *_ in rchosen for m in rs['members']] +             [(rot(s['pos'][[0, 2]], k)+t, MINE_CORE) for s, k, t, *_ in mchosen]
    import grund_g1
    grund_g1.set_cores(cores)                       # G1: directional seam rings (grund_g1.SEAM_DIR)
    for rs, k, t, pi, j, j0, j1, info in rchosen:
        c = offsets[id(rs)]
        for n, m in enumerate(rs['members']):
            p = rot(m['pos'][[0, 2]], k)+t
            # widest fade (<= RIVER_FADE_MAX) that stays out of every other copied core
            room = min([np.hypot(*(p-q))-r-.5 for q, r in cores if np.hypot(*(p-q)) > .1]+[RIVER_FADE_MAX])
            fade = float(np.clip(room, RIVER_FADE, RIVER_FADE_MAX))
            info['fade_tiles'] = round(fade, 2)
            paste(out, m, k, t, c, RIVER_CORE, fade, patch,
                  min([np.hypot(*(p-q))-r-.5 for q, r in cores if np.hypot(*(p-q)) > .1]+[99.]))
            rec = _place(m, k, t, c)
            rec.update(info, path=pi, member=n)
            sites.append(rec)
    if finish_before_mines:
        # Select mine windows against the river banks as they will be exported.
        # A bank or its grading can close a connection across the plain.
        STATS['bed_fix'] = fix_bed(out, [q for q, r in cores if r == RIVER_CORE], out.get('f1_src_taken', ()))
        out['og_slot_sites'] = list(sites)
        out['og_site_patch'] = {key: np.concatenate(v) if v else np.zeros(0) for key, v in patch.items()}
        if out.get('optik_r1'):
            import optik_r1
            out['gen3']['optik_r1_seabed'] = optik_r1.soften_seabed(out)
            out['gen3']['optik_r1'] = optik_r1.finish_rivers(out, out['g1_detail_seed'])
        mchosen = mine_sites(out, lib, n_mine, taken, rng)
        cores.extend((rot(s['pos'][[0, 2]], k)+t, MINE_CORE) for s, k, t, *_ in mchosen)
    for s, k, t, c, info in mchosen:
        p = rot(s['pos'][[0, 2]], k)+t
        room = min([np.hypot(*(p-q))-r-.5 for q, r in cores if np.hypot(*(p-q)) > .1]+[99.])
        paste(out, s, k, t, c, MINE_CORE, MINE_FADE, patch, room)
        rec = _place(s, k, t, c)
        rec.update(info)
        sites.append(rec)
    grund_g1.set_cores(None)
    if not finish_before_mines:
        STATS['bed_fix'] = fix_bed(out, [q for q, r in cores if r == RIVER_CORE], out.get('f1_src_taken', ()))
    out['og_slot_sites'] = sites
    out['og_site_patch'] = {k: np.concatenate(v) if v else np.zeros(0) for k, v in patch.items()}
    STATS.update(river_sites=sum(s['kind'] == 'river' for s in sites), mine_sites=sum(s['kind'] == 'mine' for s in sites),
                 river_sections=len(rchosen), river_pairs=sum(len(c[0]['members']) == 2 for c in rchosen),
                 mine_windows=len(mchosen), library=len(lib))
    return dict(STATS)


def fix_bed(out, protect, springs=()):
    import quelle_f1
    """Section joins (outside the copied cores): where the bent-over centre line runs over OG bank terrain,
    lower the bed to 0.22 m under the water surface (OG/our median), so the water surface has no dry gaps."""
    from scipy.ndimage import map_coordinates
    h = out['h']
    lowered, points, inside = 0, 0, 0
    for P in out['river_paths']:
        bed = map_coordinates(h, [P[:, 1]*2, P[:, 0]*2], order=1)
        for (x, z, wl, w), b in zip(P, bed):
            if wl-b >= .15:
                continue
            if any(np.hypot(x-q[0], z-q[1]) < RIVER_CORE+.5 for q in protect):
                inside += 1
                continue
            points += 1
            r = max(1., .3*w)
            i0, i1 = max(0, int(2*(z-r))), min(2*N, int(2*(z+r))+1)
            j0, j1 = max(0, int(2*(x-r))), min(2*N, int(2*(x+r))+1)
            zz, xx = np.mgrid[i0:i1+1, j0:j1+1]*.5
            d = np.hypot(xx-x, zz-z)/r
            target = wl-.22+.3*d**2
            sub = h[i0:i1+1, j0:j1+1]
            m = (d <= 1) & (sub > target)
            for sx, sz in springs:
                m &= np.hypot(xx-sx, zz-sz) >= quelle_f1.CORE
            sub[m] = target[m]
            lowered += int(m.sum())
    return dict(points=points, vertices_lowered=lowered, low_points_inside_cores=inside)


# ------------------------------------------------------------------ build stage
def apply_patch(patch, area, river, ford, forest):
    """Put the OG tile values back after encode_game re-derived them (AreaIDs, RiverGrid, FordGrid, trees)."""
    idx = patch['idx'].astype(int)
    a = area.reshape(-1)
    before = a[idx].copy()
    a[idx] = patch['area']
    river.reshape(-1)[idx] = patch['river'].astype(bool)
    ford.reshape(-1)[idx] = patch['ford'].astype(bool)
    forest.reshape(-1)[idx] = patch['tree'].astype(forest.dtype)
    return int((before != patch['area']).sum())


def apply_env(game, patch):
    """EnvironmentGrid cells (4x4 tiles) take the OG class where the copied core covers the cell."""
    from native_io import attributes, replace
    for i, n, b, s in list(attributes(game)):
        if n == 'val' and s and s[-1] == 'EnvironmentGRid':
            e = np.frombuffer(b, 'u1').copy()
            m = int(round(np.sqrt(len(e))))
            idx = patch['idx'].astype(int)
            r, c = idx//N*m//N, idx % N*m//N
            cell = r*m+c
            # majority of the OG values per cell
            changed = 0
            for u in np.unique(cell):
                v = np.bincount(patch['env'][cell == u].astype(int)).argmax()
                if (cell == u).sum() >= (N//m)**2//2 and e[u] != v:
                    e[u] = v
                    changed += 1
            replace(game, i, e.tobytes())
            return changed
    return 0


def sparse_encode_og(doc, name, array, blockside=16):
    """AreaIDs block layout like the OG files: uniform blocks 'mode 2 + default', mixed blocks only
    'x/y/values' WITHOUT a mode attribute (1.3-1.11 wrote mode=2 also on mixed blocks)."""
    from native_io import element
    a, t, dt = doc.attr_id, doc.tag_id, array.dtype
    attr = lambda n, b: ('attr', a(n), b)
    op = lambda n: ('open', t(n), b'')
    cl = ('close', 0, b'')
    nodes = [op(name), attr('SparseEnabled', b'\1'), attr('x', struct.pack('<I', array.shape[1])),
             attr('y', struct.pack('<I', array.shape[0])), op('block'), attr('mode', b'\1'),
             attr('x', struct.pack('<H', blockside)), attr('y', struct.pack('<H', blockside)),
             attr('default', np.array(0, dtype=dt).tobytes()), cl]
    for z in range(0, array.shape[0], blockside):
        for x in range(0, array.shape[1], blockside):
            tile = array[z:z+blockside, x:x+blockside]
            uniform = np.all(tile == tile.flat[0])
            nodes.append(op('block'))
            if uniform:
                nodes.append(attr('mode', b'\2'))
            if x:
                nodes.append(attr('x', struct.pack('<H', x)))
            if z:
                nodes.append(attr('y', struct.pack('<H', z)))
            nodes.append(attr('default', tile.flat[:1].tobytes()) if uniform else attr('values', tile.tobytes()))
            nodes.append(cl)
    nodes.extend([op('block'), attr('mode', b'\0'), cl, cl])
    lo, hi = element(doc, name)
    doc.nodes[lo:hi+1] = nodes


SITES = []
MINE_OBJS = set()


def rewrite_grids(game, area, river, ford):
    """Write the patched RiverGrid / FordGrid bits and the AreaIDs (OG block layout) back into gamedata."""
    from native_io import attributes, replace, sparse_decode
    import generate_sinus_viridis as native
    for i, n, b, s in list(attributes(game)):
        field = s[-1] if s else ''
        if n == 'bits' and field in ('RiverGrid', 'FordGrid'):
            replace(game, i, native.bit_bytes(river if field == 'RiverGrid' else ford))
    sparse_encode_og(game, 'AreaIDs', area.astype('<u2'))
    assert np.array_equal(sparse_decode(game, 'AreaIDs'), area)


def _fill_rivers(terrain, river_dist, channel, need, og_pos):
    """Template river slots beyond the OG sections: 1.11 rule (own positions), >= 13 tiles from every OG slot.
    Not expected to survive reliably (1.11: 2 of 13) - reported separately."""
    import objects_v111 as O111
    h, build = terrain[0], terrain[1]
    main, branch = terrain[11], terrain[12]
    found = []
    for path in (main, branch):
        for f in np.linspace(.08, .9, 40):
            for bank in (1, -1):
                try:
                    r = O111.river_sites(path, [(float(f), bank)], h, build, river_dist, channel,
                                         [np.asarray(p, float) for p in og_pos]+[p for p, _ in found])
                except AssertionError:
                    continue
                p, d = r[0]
                if min([np.hypot(p[0]-q[0], p[2]-q[2]) for q in og_pos]+[99]) < 13:
                    continue
                if min([np.hypot(p[0]-q[0], p[2]-q[2]) for q, _ in found]+[99]) < 11:
                    continue
                found.append((p, d))
    found.sort(key=lambda pd: -min([np.hypot(pd[0][0]-q[0], pd[0][2]-q[2]) for q in og_pos]+[99]))
    return found[:need]


def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
    """objects_v110.author_objects, but every slot gets its transplanted OG pose and its WorkArea the OG pose."""
    import objects_v110 as O110
    rivers = [s for s in SITES if s['kind'] == 'river']
    mines = [s for s in SITES if s['kind'] == 'mine']
    slot_defs = __import__('build_sinus_viridis').entries(meta)
    n_r = sum(1 for _, (a, _) in slot_defs.items() if a == O110.RIVER_ASSET)
    n_m = sum(1 for _, (a, _) in slot_defs.items() if a in O110.MINE_ASSETS)
    assert len(mines) >= n_m, ('not enough OG mine sites', len(mines), n_m)
    rivers, mines = rivers[:n_r], mines[:n_m]
    pose = lambda s: (tuple(s['pos']), np.array([math.cos(s['dir']), math.sin(s['dir'])]))
    river_poses = [pose(s) for s in rivers]
    fill = []
    if len(rivers) < n_r:
        fill = _fill_rivers(terrain, river_dist, channel, n_r-len(rivers), [s['pos'] for s in SITES])
        assert len(fill) == n_r-len(rivers), ('river fill', len(fill), n_r-len(rivers))
        river_poses += [(tuple(p), d) for p, d in fill]
    by_pos = {tuple(np.round(np.array(s['pos'])[[0, 2]], 3)): s for s in rivers+mines}
    calls = {'river': 0}

    def r_sites(*a, **kw):
        calls['river'] += 1
        return list(river_poses) if calls['river'] == 1 else []

    def m_sites(*a, **kw):
        return [pose(s) for s in mines], 0
    orig_move = O110.move_workarea

    def move_wa(doc, data, start, slot_old, slot_new, h):
        p1, y1 = slot_new
        s = by_pos.get(tuple(np.round(np.asarray(p1, float)[[0, 2]], 3)))
        if s is None or s.get('wa') is None:
            return orig_move(doc, data, start, slot_old, slot_new, h)
        wt = next(struct.unpack('<fff', v) for _, nm, v, sc in data if nm == 'Position' and sc[-2:] == ('objects', '1'))
        dt = next((struct.unpack('<f', v)[0] for _, nm, v, sc in data if nm == 'Direction' and sc[-2:] == ('objects', '1')), 0.)
        delta = s['wa']['dir']-dt
        q = np.array(s['wa']['pos'])[[0, 2]]
        p0 = np.array([wt[0], 0, wt[2]])
        back = O110.rot(q-np.asarray(p1, float)[[0, 2]], -delta)
        p0[0], p0[2] = wt[0]-back[0], wt[2]-back[1]
        return orig_move(doc, data, start, (p0, y1-delta), slot_new, h)
    old = O110.mining_sites, O110.river_sites, O110.move_workarea
    O110.mining_sites, O110.river_sites, O110.move_workarea = m_sites, r_sites, move_wa
    try:
        locations, stats = O110.author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng)
    finally:
        O110.mining_sites, O110.river_sites, O110.move_workarea = old
    MINE_OBJS.clear()
    MINE_OBJS.update(obj for obj in locations if slot_defs[obj][0] in O110.MINE_ASSETS)
    stats.update(og_river=len(rivers), og_mine=len(mines), own_river_fill=len(fill),
                 own_river_fill_pos=[[round(float(p[0]), 2), round(float(p[2]), 2)] for p, _ in fill])
    return locations, stats


# P3_OFF=1: the code before P3 for the direct callers (the derived finders read the *_ref text, slots_r3b)
if not P3_ON:
    mine_sites, river_sites = mine_sites_ref, river_sites_ref
