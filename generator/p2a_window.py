"""P2a: the G1 mine window probe (grund_g1.mine_candidate_filter.allowed) on a local window, exact.

The reference probe (grund_g1 allowed_ref) copies six full grids, pastes the OG window, then recomputes on the whole
map: AreaIDs (plateau_b3.build_area), RiverGrid (minen_f3.export_river), access (f1_export.slot_access) and the own
mountain row (grund_g1._own_mine_row with the pure-Python minen_f3 merge tree).  Every step is either pointwise, a
fixed-radius filter, or a connected-component / merge-tree query.  Here:

* paste: the same slots_v112.paste on scratch copies that are restored afterwards inside the paste box only;
* fixed-radius filters (np.gradient + 3x3 maximum_filter of build_area / grade_of, the river dilation, the
  binary_erosion / binary_dilation of minen_f3.main_land): computed once on the base terrain and recomputed only in
  the changed box plus the filter reach (same operations on a sub-array whose edges are either the real map edge or
  at least the filter reach away from every kept value);
* components (build_area groups, main_land largest component): the same scipy label call on the full grid (cheap),
  so the global choices (14 biggest groups, largest component, label order) are made exactly as before;
* the own body: Tree, the same merge tree answers (summit, key saddle, upper body, area) from threshold labels
  instead of a full Python union-find (proof in Tree.info).

P2_OFF=1 (grund_g1) switches back to the reference probe; P2_CHECK=1 runs both and compares.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label, maximum_filter

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
S8 = np.ones((3, 3), bool)


# ------------------------------------------------------------------ merge tree queries (minen_f3._MergeTree, exact)
class Tree(object):
    """minen_f3._MergeTree(hc) answers without the full union-find.

    The union-find processes the land cells in the order of argsort(-h, stable) (rank r: higher cell first, ties by
    flat index) and joins 8-neighbours.  Facts used (all from that code):
    1. A cell is a key of `saddle` (a summit) iff it is land and no 8-neighbour precedes it in the order (it starts
       its own component and is never a non-peak member: every other cell joins a processed neighbour as the size-1
       'lo' side, which records nothing; every peak is recorded once - as 'lo' of a merge or as a root at the end).
    2. Before cell m is processed the components are the 8-connected components of {rank < rank(m)}.  The component
       of summit c keeps c as its peak until the first cell m whose processing joins it with a component holding a
       cell above c; then it is 'lo' (peak c != m) and saddle[c] = h[m].  So rank(m) = min r with: the component of
       c in {rank <= r} holds a cell of rank < rank(c) (monotone in r -> binary search).  No such r: c is the peak
       of its land component, a root: saddle 0, up None.
    3. up[c] = peak of the 'hi' side when c's component is 'lo' at m.  The merges at m run over the processed
       neighbours of m in NB order, each a component of {rank < rank(m)} with its own peak (its first cell in the
       order); replaying them with the same hi/lo rule gives the same up[c].
    Connected components are computed on a window that grows until the component does not touch the window edge
    (or the window is the whole map), which is the component on the whole map."""

    def __init__(self, hc):
        h = np.where(hc > 0, hc, 0.).astype(float)
        self.h = h
        self.nz, self.nx = h.shape
        self.flat = h.ravel()
        self._rank = None
        self._info = {}
        self._areas = {}

    @property
    def rank(self):
        if self._rank is None:
            order = np.argsort(-self.flat, kind='stable')
            rank = np.empty(order.size, np.int64)
            rank[order] = np.arange(order.size)
            self.order = order
            self.n_land = int((self.flat > 0).sum())
            self._rank = rank.reshape(self.h.shape)
        return self._rank

    def is_key(self, c):
        z, x = divmod(c, self.nx)
        h = self.h
        hc = h[z, x]
        if not hc > 0:
            return False
        for dz, dx in NB:
            zz, xx = z+dz, x+dx
            if 0 <= zz < self.nz and 0 <= xx < self.nx:
                ho = h[zz, xx]
                if ho > hc or (ho == hc and zz*self.nx+xx < c):
                    return False
        return True

    def _win(self, z, x, w):
        return max(z-w, 0), min(z+w+1, self.nz), max(x-w, 0), min(x+w+1, self.nx)

    def _comp(self, mask_of, z, x, w=16):
        """Component (8-connected) of (z, x) in mask_of(window): (window, boolean component, complete?) - grows the
        window until complete or a caller test is decided (generator: yields after every window)."""
        while True:
            z0, z1, x0, x1 = self._win(z, x, w)
            sub = mask_of(z0, z1, x0, x1)
            lab, _ = label(sub, structure=S8)
            L = lab[z-z0, x-x0]
            comp = lab == L if L else np.zeros_like(sub)
            edge = ((z0 > 0 and comp[0].any()) or (z1 < self.nz and comp[-1].any())
                    or (x0 > 0 and comp[:, 0].any()) or (x1 < self.nx and comp[:, -1].any()))
            full = z0 == 0 and x0 == 0 and z1 == self.nz and x1 == self.nx
            yield (z0, z1, x0, x1), comp, not edge or full
            if not edge or full:
                return
            w *= 2

    def _joined(self, c, r):
        """Does the component of c in {rank <= r} hold a cell ranked before c?"""
        rank = self.rank
        rc = int(rank.flat[c])
        z, x = divmod(c, self.nx)
        for (z0, z1, x0, x1), comp, done in self._comp(lambda a, b, d, e: rank[a:b, d:e] <= r, z, x):
            if (rank[z0:z1, x0:x1][comp] < rc).any():
                return True
            if done:
                return False

    def info(self, c):
        """(saddle[c], up[c]) of the union-find for summit c."""
        if c in self._info:
            return self._info[c]
        rank = self.rank
        rc = int(rank.flat[c])
        lo, hi = rc, self.n_land-1             # _joined(c, lo) is False (c is a summit)
        if hi <= lo or not self._joined(c, hi):
            res = (0., None)
        else:
            while hi-lo > 1:
                mid = (lo+hi)//2
                if self._joined(c, mid):
                    hi = mid
                else:
                    lo = mid
            m = int(self.order[hi])
            res = (float(self.flat[m]), self._up(c, m, hi))
        self._info[c] = res
        return res

    def _up(self, c, m, rm):
        rank = self.rank
        mz, mx = divmod(m, self.nx)
        nbs = []
        for dz, dx in NB:
            zz, xx = mz+dz, mx+dx
            if 0 <= zz < self.nz and 0 <= xx < self.nx and rank[zz, xx] < rm:
                nbs.append((zz, xx))
        # components of {rank < rm} around m, complete (window grows until no neighbour component touches its edge)
        w = 16
        while True:
            z0, z1, x0, x1 = self._win(mz, mx, w)
            sub = rank[z0:z1, x0:x1] < rm
            lab, _ = label(sub, structure=S8)
            full = z0 == 0 and x0 == 0 and z1 == self.nz and x1 == self.nx
            ls = sorted(set(int(lab[zz-z0, xx-x0]) for zz, xx in nbs))
            ok = full
            if not full:
                edge = np.zeros(lab.max()+1, bool)
                for side, cut in ((z0 > 0, lab[0]), (z1 < self.nz, lab[-1]), (x0 > 0, lab[:, 0]), (x1 < self.nx, lab[:, -1])):
                    if side:
                        edge[cut] = True
                ok = not edge[ls].any()
            if ok:
                break
            w *= 2
        rw = rank[z0:z1, x0:x1]
        peak = {}
        for L in ls:
            cells = np.flatnonzero(lab == L)
            k = cells[int(np.argmin(rw.ravel()[cells]))]
            peak[L] = (z0+k//(x1-x0))*self.nx+x0+k % (x1-x0)
        merged, cur, single = set(), m, True
        for zz, xx in nbs:
            L = int(lab[zz-z0, xx-x0])
            if L in merged:
                continue
            pa, pb = cur, peak[L]
            if rank.flat[pa] < rank.flat[pb]:
                hi, lo, lo_cur = pa, pb, False
            else:
                hi, lo, lo_cur = pb, pa, True
            if not (lo_cur and single) and lo == c:
                return hi
            merged.add(L)
            cur, single = hi, False
        raise AssertionError('p2a merge replay: summit %d not joined at %d' % (c, m))

    def summit(self, x, z):
        """minen_f3._MergeTree.summit with the key test of fact 1 (same climb, same flood order)."""
        import minen_f3
        h = self.h
        nz, nx = h.shape
        zi, xi = int(np.clip(z, 0, nz-1)), int(np.clip(x, 0, nx-1))
        r = minen_f3.CLIMB_R
        z0, z1, x0, x1 = max(zi-r, 0), min(zi+r+1, nz), max(xi-r, 0), min(xi+r+1, nx)
        win = np.where(minen_f3._disc(r)[z0-zi+r:z1-zi+r, x0-xi+r:x1-xi+r], h[z0:z1, x0:x1], -1)
        k = np.unravel_index(int(np.argmax(win)), win.shape)
        cz, cx = z0+k[0], x0+k[1]
        while True:
            best = (h[cz, cx], cz, cx)
            for dz in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    zz, xx = cz+dz, cx+dx
                    if 0 <= zz < nz and 0 <= xx < nx and h[zz, xx] > best[0]:
                        best = (h[zz, xx], zz, xx)
            if best[1:] == (cz, cx):
                break
            cz, cx = best[1], best[2]
        c = cz*nx+cx
        if not self.is_key(c):
            top = h[cz, cx]
            seen, todo = {c}, [(cz, cx)]
            while todo and len(seen) < 200000:
                qz, qx = todo.pop()
                for dz in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        zz, xx = qz+dz, qx+dx
                        o = zz*nx+xx
                        if 0 <= zz < nz and 0 <= xx < nx and o not in seen and h[zz, xx] >= top:
                            if self.is_key(o):
                                return o
                            seen.add(o)
                            todo.append((zz, xx))
        return c

    def body(self, x, y, z):
        """minen_f3._MergeTree.body."""
        import minen_f3
        c = self.summit(x, z)
        if not self.is_key(c):
            return dict(height=float(self.h.ravel()[c]), prom=0., area=0, summit=c, steps=0)
        steps = 0
        flat = self.flat
        while True:
            sad, up = self.info(c)
            if up is None:
                break
            prom = flat[c]-sad
            if prom < minen_f3.NOISE or sad >= y+minen_f3.SADDLE_MARGIN or (prom < minen_f3.NOISE_NEAR and sad >= y-minen_f3.NEAR_TOL):
                c = up
                steps += 1
                continue
            break
        sad = self.info(c)[0]
        return dict(height=float(flat[c]), prom=float(flat[c]-sad), area=self.body_area(c, max(sad, y+minen_f3.AREA_MARGIN)),
                    summit=int(c), saddle=float(sad), steps=steps)

    def body_area(self, c, floor):
        """minen_f3._MergeTree.body_area: 8-connected tiles above floor joined to the summit."""
        key = (c, round(float(floor), 3))
        if key not in self._areas:
            z, x = divmod(c, self.nx)
            if not self.h[z, x] > floor:
                self._areas[key] = 0
            else:
                h = self.h
                for _, comp, done in self._comp(lambda a, b, d, e: h[a:b, d:e] > floor, z, x):
                    if done:
                        self._areas[key] = int(comp.sum())
        return self._areas[key]


# ------------------------------------------------------------------ the window probe
def gmax(gh):
    """maximum_filter(hypot(gradient(gh, .5)), 3): the grade field of plateau_b3.build_area and minen_f3.grade_of."""
    return maximum_filter(np.hypot(*np.gradient(gh, .5)), size=3)


def build_area(gh, area, rd_t, dj, grade_t, channel=2.6):
    """plateau_b3.build_area with the grade field and the river-distance tiles given (same expressions)."""
    n = (gh.shape[0]-1)//2
    hc = gh[1::2, 1::2][:n, :n]
    dry = hc > 0
    steep = grade_t > .25
    elig = (area[:n, :n] == 8193) & dry & ~steep & (dj > 1.2)
    groups, _ = label(elig)
    pop = np.bincount(groups.ravel())
    pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    build = np.isin(groups, order[pop[order] > 220])
    riv = (rd_t < channel) & dry if rd_t is not None else np.zeros((n, n), bool)
    return np.where(build | riv | ~dry & (area[:n, :n] == 8193), 8193, np.where(dry, 1, 0)).astype(area.dtype)


def mine_row(hc, area, position, size):
    """f1_export.mine_geometry(hc, area, [position], size)[0][0] (the values row of one mine).
    'mountain' (group > 0 and edt distance <= 14 to the nearest (area == 1) & dry tile) is the same as: such a tile
    within squared distance 196 (the nearest one then lies within 14; none at all gives group 0 = False)."""
    import f1_export
    import minen_f3
    R = f1_export.MINE_RADIUS
    x, y, z = np.asarray(position, float).reshape(-1, 3)[0]
    zi, xi = np.clip([int(z), int(x)], 0, hc.shape[0]-1)
    off = np.arange(-R, R+1)
    dz, dx = np.meshgrid(off, off, indexing='ij')
    disc = np.hypot(dz, dx) <= R
    dz, dx = dz[disc], dx[disc]
    zz, xx = zi+dz, xi+dx
    valid = (zz >= 0) & (xx >= 0) & (zz < hc.shape[0]) & (xx < hc.shape[1])
    win = hc[zz[valid], xx[valid]]
    dry = win[win > 0]
    peak = float(win.max())
    relief = peak-float(np.percentile(dry, 10)) if len(dry) else 0.
    z0, z1, x0, x1 = max(zi-14, 0), min(zi+15, hc.shape[0]), max(xi-14, 0), min(xi+15, hc.shape[1])
    mz, mx = np.nonzero((area[z0:z1, x0:x1] == 1) & (hc[z0:z1, x0:x1] > 0))
    mountain = bool(((mz+z0-zi)**2+(mx+x0-xi)**2 <= 196).any())
    v = dict(peak=peak, relief=relief, rise=peak-float(y), mountain=mountain)
    if minen_f3.ON:
        b = Tree(hc).body(x, y, z)
        v.update(body_prom=b['prom'], body_height=b['height'], body_area=b['area'], own=minen_f3.body_ok(b, minen_f3.limits(size)))
    return v


def own_mine_row(hc, area, position, size, crop):
    """grund_g1._own_mine_row (K: the square of `crop` tiles around the entrance)."""
    import minen_f3
    if minen_f3.klass(size) != 'K':
        return mine_row(hc, area, position, size)
    x, y, z = (float(v) for v in position)
    zi, xi = int(z), int(x)
    z0, x0 = max(zi-crop, 0), max(xi-crop, 0)
    z1, x1 = min(zi+crop+1, hc.shape[0]), min(xi+crop+1, hc.shape[1])
    return mine_row(hc[z0:z1, x0:x1], area[z0:z1, x0:x1], (x-x0, y, z-z0), size)


class Probe(object):
    """Base terrain of one mine_candidate_filter (the `out` its window calls see; the callers - slots_v112.mine_sites,
    konstrukt_a1, kontinent k10 - only extend `taken` between the calls, valid() / same() check it).  Every grid of
    the reference probe is kept for the unpasted base; a probe recomputes it only where its inputs differ from the
    base (the paste box plus the reach of each filter), components and their global choices on the full grid.
    Scratch grids are restored after every probe, so each probe starts from the base."""

    def __init__(self, out):
        import minen_f3
        import plateau_b3
        self.out = out
        self.h0 = out['h']
        self.area0 = out['area']
        self.rd0 = out.get('river_dist')
        self.sh = np.array(self.h0, copy=True)
        self.hh0 = np.rint(self.h0*128)/128
        self.hh = self.hh0.copy()
        self.G0 = gmax(self.hh0)
        self.G = self.G0.copy()
        n = (self.hh.shape[0]-1)//2
        self.n = n
        self.grade_t = self.G[1::2, 1::2][:n, :n]                 # view: follows the window updates of G
        self.grade0 = self.G0[1::2, 1::2][:n, :n]
        rd = self.rd0
        self.rd_t = rd[1::2, 1::2][:n, :n] if rd is not None else None
        self.dj = (self.rd_t-2.6) if rd is not None else np.full((n, n), 99.)
        self.junk = {}
        placed = out.get('og_site_patch')
        fields = ('idx', 'area', 'river', 'ford', 'tree', 'env')
        self.patch0 = ({field: [placed[field]] for field in fields} if placed
                       else {field: list(out.get('f1_src_patch', {}).get(field, ())) for field in fields})
        base = dict(out)
        base['og_site_patch'] = {field: np.concatenate(v) if v else np.zeros(0) for field, v in self.patch0.items()}
        hc0 = self.hh0[1::2, 1::2]
        self.dry0 = hc0[:n, :n] > 0
        a = self.area0
        self.elig0 = (a[:n, :n] == 8193) & self.dry0 & ~(self.grade0 > .25) & (self.dj > 1.2)
        self.riv0 = (self.rd_t < 2.6) & self.dry0 if rd is not None else np.zeros((n, n), bool)
        self.build0, self.ba0 = self._build_area(a, self.elig0, self.dry0, self.riv0, None)
        self.ref_ba = None
        self.area_f0 = plateau_b3.site_patch(base, self.ba0)
        self.river0 = minen_f3.export_river(base, hc0)
        river = np.asarray(self.river0)[:n, :n]
        self.rivd0 = binary_dilation(river, iterations=1) if river.any() else np.zeros(hc0[:n, :n].shape, bool)
        self.walk0 = minen_f3.walkable(hc0[:n, :n], self.grade0, np.asarray(self.area_f0), river)
        self.core0 = {}

    def valid(self, out):
        return out['h'] is self.h0 and out['area'] is self.area0 and out.get('river_dist') is self.rd0

    def same(self, out):
        """Content check (P2_CHECK): the base grids still equal `out`, the scratch grids are restored."""
        return (np.array_equal(out['h'], self.sh) and np.array_equal(self.hh, self.hh0) and np.array_equal(self.G, self.G0)
                and np.array_equal(np.rint(out['h']*128)/128, self.hh0) and np.array_equal(out['area'], self.area0)
                and (self.rd0 is None or np.array_equal(out['river_dist'], self.rd0)))

    def _box(self, centre, fade, core):
        import grund_g1
        import slots_v112 as slots
        Rm = max(float(fade), float(grund_g1.SEAM_MAX), float(grund_g1.SEAM_MAX_RIVER), slots.organic_ring(fade, core))+3
        V = self.hh.shape[0]
        a0 = max(0, int(np.floor(2*(centre[1]-Rm)))-2)
        a1 = min(V, int(np.ceil(2*(centre[1]+Rm)))+3)
        b0 = max(0, int(np.floor(2*(centre[0]-Rm)))-2)
        b1 = min(V, int(np.ceil(2*(centre[0]+Rm)))+3)
        return a0, a1, b0, b1

    def measure(self, site, k, t, offset, room, size, position, want_width, check_window, own_check, crop):
        """(width, row) of the reference probe: width = access width of the pasted window (None without the window
        check), row = own-mountain row (None unless the access passes and own_check)."""
        import slots_v112 as slots
        out = self.out
        probe = dict(out)
        probe['h'] = self.sh
        probe['area'] = out['area'].copy()
        scratch = ('gdisp', 'rdisp', 'trees', 'grit') + (() if slots.B1_MATS['on'] else ('ids', 'alpha'))
        for field in scratch:                 # written by paste, never read by the probe
            if field in out:
                if field not in self.junk:
                    self.junk[field] = np.empty_like(out[field])
                probe[field] = self.junk[field]
        patch = {field: list(v) for field, v in self.patch0.items()}
        centre = slots.rot(site['pos'][[0, 2]], k)+t
        box = self._box(centre, slots.MINE_FADE, slots.MINE_CORE)
        a0, a1, b0, b1 = box
        paste_materials = slots.b1_paste_mats
        slots.b1_paste_mats = lambda *a, **kw: None
        try:
            slots.paste(probe, site, k, t, offset, slots.MINE_CORE, slots.MINE_FADE, patch, room)
            return self._measure(probe, patch, size, position, want_width, check_window, own_check, crop, box)
        finally:
            slots.b1_paste_mats = paste_materials
            self.sh[a0:a1, b0:b1] = self.h0[a0:a1, b0:b1]
            self.hh[a0:a1, b0:b1] = self.hh0[a0:a1, b0:b1]
            V = self.G.shape[0]
            q0, q1, r0, r1 = max(a0-2, 0), min(a1+2, V), max(b0-2, 0), min(b1+2, V)
            self.G[q0:q1, r0:r1] = self.G0[q0:q1, r0:r1]

    def _build_area(self, area, elig, dry, riv, prev):
        """plateau_b3.build_area from its pointwise parts: the same groups / 14 biggest / > 220 choice (np.isin of
        the chosen labels = a lookup table of them).  prev = (build, result, changed tiles) of the base -> only the
        tiles whose build flag or inputs changed are re-evaluated."""
        n = self.n
        groups, nlab = label(elig, output=np.intp)
        pop = np.bincount(groups.ravel())
        pop[0] = 0
        order = np.argsort(pop)[::-1][:14]
        keep = np.zeros(nlab+1, bool)
        keep[order[pop[order] > 220]] = True
        build = keep[groups]
        a = area[:n, :n]
        if prev is None:
            res = np.where(build | riv | ~dry & (a == 8193), 8193, np.where(dry, 1, 0)).astype(area.dtype)
            return build, res
        build0, res0, box = prev
        ch = build != build0
        ch[box] = True
        idx = np.flatnonzero(ch)
        res = res0.copy()
        b, r, d, aa = build.ravel()[idx], riv.ravel()[idx], dry.ravel()[idx], a.ravel()[idx]
        res.ravel()[idx] = np.where(b | r | ~d & (aa == 8193), 8193, np.where(d, 1, 0)).astype(area.dtype)
        return build, res

    def _measure(self, probe, patch, size, position, want_width, check_window, own_check, crop, box):
        import minen_f3
        import plateau_b3
        a0, a1, b0, b1 = box
        n = self.n
        probe['og_site_patch'] = {field: np.concatenate(v) if v else np.zeros(0) for field, v in patch.items()}
        self.hh[a0:a1, b0:b1] = np.rint(self.sh[a0:a1, b0:b1]*128)/128
        V = self.G.shape[0]
        e0, e1, f0, f1 = max(a0-6, 0), min(a1+6, V), max(b0-6, 0), min(b1+6, V)
        q0, q1, r0, r1 = max(a0-2, 0), min(a1+2, V), max(b0-2, 0), min(b1+2, V)
        g = gmax(self.hh[e0:e1, f0:f1])
        self.G[q0:q1, r0:r1] = g[q0-e0:q1-e0, r0-f0:r1-f0]
        hh = self.hh
        hc = hh[1::2, 1::2]
        # tiles whose hc / grade / pasted AreaID can differ from the base: vertex box + 2 (grade reach) -> tiles
        tb = (slice(max((q0-1)//2, 0), min(q1//2+1, n)), slice(max((r0-1)//2, 0), min(r1//2+1, n)))
        dry = self.dry0.copy()
        dry[tb] = hc[:n, :n][tb] > 0
        a = probe['area']
        elig = self.elig0.copy()
        elig[tb] = (a[:n, :n][tb] == 8193) & dry[tb] & ~(self.grade_t[tb] > .25) & (self.dj[tb] > 1.2)
        riv = self.riv0.copy()
        if self.rd_t is not None:
            riv[tb] = (self.rd_t[tb] < 2.6) & dry[tb]
        area = plateau_b3.site_patch(probe, self._build_area(a, elig, dry, riv, (self.build0, self.ba0, tb))[1])
        if self.ref_ba is not None:            # test hook: the plain plateau_b3.build_area on the probe
            self.ref_ba.append((area, plateau_b3.site_patch(probe, plateau_b3.build_area(hh, a, self.rd0))))
        river = self.export_river(probe, hc, tb)
        if self.ref_ba is not None:            # test hook: the plain minen_f3.export_river on the probe
            self.ref_ba.append((river, minen_f3.export_river(probe, hc)))
        width = self.access(hc, area, river, position, tb) if check_window else None
        row = None
        if (width is None or width >= want_width) and own_check:
            row = own_mine_row(hc, area, position, size, crop)
        return width, row

    def export_river(self, probe, hc, tb):
        """minen_f3.export_river(probe, hc): the base RiverGrid outside the tile box tb (hc, the new patch cells and
        river_dist are the base there); inside tb the channel test and every patch entry that falls into tb, in
        the original order (the same writes per tile as the full pass)."""
        n = hc.shape[0]
        if self.rd0 is None:
            return np.zeros((n, n), bool)
        river = np.array(self.river0, copy=True)
        river[tb] = (self.rd_t[tb] < 2.6) & (hc[:n, :n][tb] > 0)
        pt = probe['og_site_patch']
        idx = np.asarray(pt['idx']).astype(int)
        z, x = idx//n, idx % n
        sel = (idx < n*n) & (z >= tb[0].start) & (z < tb[0].stop) & (x >= tb[1].start) & (x < tb[1].stop)
        c = river.reshape(-1)
        c[idx[sel]] = np.asarray(pt['river'])[sel].astype(bool) & (hc.reshape(-1)[idx[sel]] > 0)
        return river

    def access(self, hc, area, river, position, tb):
        """f1_export.slot_access(hh, area, river, [position])[0] = minen_f3.access for one slot."""
        import minen_f3
        if not minen_f3.ON:
            return minen_f3.LIMITS['width']
        n = self.n
        hc = hc[:n, :n]
        area = np.asarray(area)
        river = np.asarray(river)[:n, :n]
        # walkable land: pointwise in (AreaID, hc, grade, river dilated by 1) -> recompute on the box of changed
        # hc / grade / river (+1) and at the tiles whose AreaID changed
        z0, z1, x0, x1 = tb[0].start, tb[0].stop, tb[1].start, tb[1].stop    # river differs from the base in tb only
        z0, z1, x0, x1 = max(z0-1, 0), min(z1+1, n), max(x0-1, 0), min(x1+1, n)
        walk = self.walk0.copy()
        s0, s1, t0, t1 = max(z0-1, 0), min(z1+1, n), max(x0-1, 0), min(x1+1, n)
        sub = minen_f3.walkable(hc[s0:s1, t0:t1], self.grade_t[s0:s1, t0:t1], area[s0:s1, t0:t1], river[s0:s1, t0:t1])
        walk[z0:z1, x0:x1] = sub[z0-s0:z1-s0, x0-t0:x1-t0]
        ad = area != self.area_f0
        ad[z0:z1, x0:x1] = False
        idx = np.flatnonzero(ad)
        if len(idx):
            rv = self.rivd0.ravel()[idx]
            walk.ravel()[idx] = (((area.ravel()[idx] == 8193) & (hc.ravel()[idx] > .3) | rv)
                                 & ((self.grade_t.ravel()[idx] <= .24) | rv))
        diff = walk != self.walk0
        rows, cols = np.flatnonzero(diff.any(1)), np.flatnonzero(diff.any(0))
        x, y, z = position
        zi, xi = int(z), int(x)
        nz, nx = walk.shape
        R = minen_f3.SLOT_R
        disc = minen_f3._disc(R)
        z0, z1, x0, x1 = max(zi-R, 0), min(zi+R+1, nz), max(xi-R, 0), min(xi+R+1, nx)
        m = disc[z0-zi+R:z1-zi+R, x0-xi+R:x1-xi+R]
        if not (walk[z0:z1, x0:x1] & m).any():
            return -1                           # land (main land, dilated & walk) lies inside walk
        best = -1
        for w in minen_f3.WIDTHS:
            u0, u1, v0, v1 = max(z0-w, 0), min(z1+w, nz), max(x0-w, 0), min(x1+w, nx)
            if w:
                if w not in self.core0:
                    self.core0[w] = binary_erosion(self.walk0, minen_f3._disc(w))
                core = self.core0[w]
                if len(rows):
                    c0, c1 = max(rows[0]-w, 0), min(rows[-1]+1+w, nz)
                    d0, d1 = max(cols[0]-w, 0), min(cols[-1]+1+w, nx)
                    s0, s1 = max(c0-w, 0), min(c1+w, nz)
                    t0, t1 = max(d0-w, 0), min(d1+w, nx)
                    ero = binary_erosion(walk[s0:s1, t0:t1], minen_f3._disc(w))
                    core = core.copy()
                    core[c0:c1, d0:d1] = ero[c0-s0:c1-s0, d0-t0:d1-t0]
                if not core[u0:u1, v0:v1].any():
                    continue                    # no core tile within w of the slot box: nothing to dilate onto it
            else:
                core = walk
            lab, nlab = label(core, structure=S8, output=np.intp)     # same labels; intp: bincount without a copy
            if not nlab:
                continue
            pop = np.bincount(lab.ravel())
            pop[0] = 0
            big = int(np.argmax(pop))
            if w:
                land = (binary_dilation(lab[u0:u1, v0:v1] == big, minen_f3._disc(w))[z0-u0:z1-u0, x0-v0:x1-v0]
                        & walk[z0:z1, x0:x1])
            else:
                land = lab[z0:z1, x0:x1] == big
            if (land & m).any():
                best = w
        return best
