"""F3: mine slots only on their OWN real mountain + river/mine slots reachable from the main building land.

Own mountain (tester f1-5, XL-0001): F1 measured relief in a 40-tile disc, so a big massif next door let a small rock
hill pass.  Here the body is found from the slot uphill:
  1. climb: highest tile within CLIMB_R of the slot, then steepest ascent to a local summit;
  2. merge tree (descending union-find over the tile heights): a summit's body is the connected set above its key
     saddle (the height where it joins terrain with a higher summit) = watershed/prominence body;
  3. walk up the tree while the summit is noise (prominence < NOISE) or the key saddle lies above the slot
     (the slot flank is then part of the bigger connected body).
Metrics: height (summit), prominence (summit - key saddle), area (tiles of the body above the key saddle, capped
at the island).  Limits = smallest value at all OG mines (12 Latin XL/L islands).

Reachability: building land = AreaID 8193, dry, grade <= .24 (3x3 max, generator_v3 rule), off the river
(plateau_b3.fields).  Main land = largest component after opening with a disc of radius w (corridor >= 2w+1 tiles).
A slot is reachable when a tile of the opened main land lies within SLOT_R of it.  Access width = largest w that keeps
the slot reachable; limit = smallest such w over all OG slots.
"""
import os

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

VERSION = 'f3.1'
ON = os.environ.get('F3_OFF', '') != '1'
CLIMB_R = 6          # tiles: a mine entrance sits on the foot/flank, the body starts at the highest tile nearby
NOISE = 1.5          # m: summits with less prominence are bumps on a bigger body
SADDLE_MARGIN = 0.0  # m: key saddle at or above the slot -> slot flank belongs to the joined body
NOISE_NEAR = 4.0     # m: summits below this prominence whose key saddle lies within NEAR_TOL under the slot are
NEAR_TOL = 1.0       #    sub-summits of the massif the slot is cut into (OG large_06 mine 8: 3.7 m at 21 m height)
AREA_MARGIN = 1.0    # m: body area = tiles above max(key saddle, slot + AREA_MARGIN)
SLOT_R = 7           # tiles: slot footprint/door to the next building-land tile
WIDTHS = (0, 1, 2, 3, 4)
# OG limits (measured by f3_measure.py og, smallest OG case; filled in after calibration)
# f3.1 calibration (work/f3/og.jsonl, 129 OG mines, 12 islands), smallest OG case per value:
# prominence 8.80 m (roman_island_extralarge_02 mine 11), summit 13.88 m (roman_island_extralarge_01 mine 2),
# area 214 tiles above the slot level (roman_island_large_06 mine 6); access width: every OG mine/river slot reaches
# the main land at w >= 3 (smallest: roman_island_large_09, w = 3).
LIMITS = dict(prom=8.8, height=13.88, area=214, width=3)
# N4 (report n4-dlc-qualitaet): own-body limits of the volcanic DLC01 classes = smallest OG DLC01 case per value
# (work/n4/og-dlc.json, same MergeTree on the native heights): K continental_01 summit 11.98 m (Latium floor 13.88
# would reject one OG K mine), VM medium_02 prominence 6.29 m / summit 10.10 m; VS small_01/02 are above the Latin
# floor (15.09 / 15.09 / 1236).  Access width stays 3 (every OG DLC mine/river slot but one K mine and the VS river
# slot reaches the main land at w >= 3; the generator carves ramps to 3 like on XL/L).
LIMITS_DLC = {'K': dict(prom=8.8, height=11.97, area=214, width=3),
              'VM': dict(prom=6.28, height=10.10, area=214, width=3),
              'VS': dict(LIMITS)}
DLC_CLASSES = tuple(LIMITS_DLC)
# SM: own-body limits of the Latium M / S classes = smallest OG case per value (og_sm.py on medium_01..08 /
# small_01..07, same MergeTree on the native heights): M prominence 4.10 m / summit 7.49 m / area 144 (medium_02),
# S prominence 5.85 m / summit 8.88 m (small_06) / area 303 (small_01).  Access width stays 3 (OG M / S slots reach
# the main land at w = 4, two OG M mines at 2; the generator carves ramps to 3 like on XL / L).
LIMITS_SM = {'M': dict(prom=4.10, height=7.49, area=144, width=3),
             'SF': dict(prom=5.85, height=8.88, area=303, width=3)}


def klass(size=None):
    """N4: class of this build - N4_CLASS (set by vulkan_r4 / kontinent_r4 for their child processes; the continent
    terrain runs the XL pipeline) or the size argument."""
    if os.environ.get('N4_DLC_OFF', '') == '1':
        return size
    return os.environ.get('N4_CLASS') or size


def limits(size=None):
    k = klass(size)
    if k in LIMITS_SM and os.environ.get('SM_A1_OFF', '') != '1':
        return LIMITS_SM[k]
    return LIMITS_DLC.get(k, LIMITS)


def _disc(r):
    o = np.arange(-r, r+1)
    return np.hypot(*np.meshgrid(o, o, indexing='ij')) <= r


_TREES = []          # P1: (key, tree) of the last trees - f1_export.mine_geometry builds one per mine on the same map


def MergeTree(hc):
    """Merge tree of the height map hc, memoised on its bytes (a tree is only read: saddle/up/area plus the
    _areas memo of the same map, so a shared object answers exactly as a fresh one)."""
    import hashlib
    a = np.ascontiguousarray(hc)
    # MT (perf task, plan.md 3d-i): the memo hashed the whole map (sha1 over ~1 MB) on *every* call, including
    # asking for the very same array object again a moment later.  Object identity is checked first now and the
    # content hash is only computed on a miss; it still keys the entry, so a different array with equal content
    # hits exactly as before.  The entry holds the array itself, so its id cannot be recycled while it lives.
    # No switch: this can only change *which* identical read-only tree object comes back, never its contents.
    for src, k, t in _TREES:
        if src is a:
            return t
    key = (a.shape, a.dtype.str, hashlib.sha1(a.tobytes()).hexdigest())
    for src, k, t in _TREES:
        if k == key:
            return t
    t = _MergeTree(a)
    _TREES.insert(0, (a, key, t))
    del _TREES[4:]
    return t


class _MergeTree(object):
    """Descending union-find over the 8-connected tile heights (land only, sea = 0)."""

    def __init__(self, hc):
        h = np.where(hc > 0, hc, 0.).astype(float)
        self.h = h
        nz, nx = h.shape
        n = h.size
        order = np.argsort(-h.ravel(), kind='stable')
        # P1: plain Python lists instead of numpy scalar indexing (same union-find, same order: identical tree)
        parent = [-1]*n
        peak = [0]*n                       # per root: summit cell
        size = [0]*n
        saddle, up, area = {}, {}, {}
        self.saddle = saddle               # summit cell -> key saddle height
        self.up = up                       # summit cell -> summit cell of the body it joins
        self.area = area                   # summit cell -> body tiles at the key saddle
        flat = h.ravel().tolist()

        def find(a):
            r = a
            while parent[r] != r:
                r = parent[r]
            while parent[a] != r:
                parent[a], a = r, parent[a]
            return r
        nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        for c in order.tolist():
            fc = flat[c]
            if fc <= 0:
                break
            parent[c] = c
            peak[c] = c
            size[c] = 1
            z, x = divmod(c, nx)
            for dz, dx in nb:
                zz, xx = z+dz, x+dx
                if zz < 0 or xx < 0 or zz >= nz or xx >= nx:
                    continue
                o = zz*nx+xx
                if parent[o] < 0:
                    continue
                ra, rb = find(c), find(o)
                if ra == rb:
                    continue
                pa, pb = peak[ra], peak[rb]
                hi, lo = (ra, rb) if (flat[pa], -pa) > (flat[pb], -pb) else (rb, ra)
                if size[lo] > 1 or peak[lo] != c:
                    s = peak[lo]
                    saddle[s] = fc
                    up[s] = peak[hi]
                    area[s] = size[lo]
                parent[lo] = hi
                size[hi] += size[lo]
        roots = {find(c) for c in np.flatnonzero(h.ravel() > 0).tolist()}
        for r in roots:
            s = peak[r]
            saddle[s] = 0.
            up[s] = None
            area[s] = size[r]
        self.nx = nx
        self._areas = {}

    def summit(self, x, z):
        """Climb from a slot to a local summit."""
        h = self.h
        nz, nx = h.shape
        zi, xi = int(np.clip(z, 0, nz-1)), int(np.clip(x, 0, nx-1))
        r = CLIMB_R
        z0, z1, x0, x1 = max(zi-r, 0), min(zi+r+1, nz), max(xi-r, 0), min(xi+r+1, nx)
        win = np.where(_disc(r)[z0-zi+r:z1-zi+r, x0-xi+r:x1-xi+r], h[z0:z1, x0:x1], -1)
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
        # plateau tops: the cell may be a non-summit member of a flat top -> take the top's recorded summit (the
        # flat cell processed first). Flood fill over the equal-height top: the old neighbour walk cycled forever
        # between two flat cells of a carved plateau (f3 fix: L-0001 m p0v1 hung in prune_mines)
        if c not in self.saddle:
            top = h[cz, cx]
            seen, todo = {c}, [(cz, cx)]
            while todo and len(seen) < 200000:
                qz, qx = todo.pop()
                for dz in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        zz, xx = qz+dz, qx+dx
                        o = zz*nx+xx
                        if 0 <= zz < nz and 0 <= xx < nx and o not in seen and h[zz, xx] >= top:
                            if o in self.saddle:
                                return o
                            seen.add(o)
                            todo.append((zz, xx))
        return c

    def body(self, x, y, z):
        """Own body of a slot at (x, y, z): summit height, prominence, area, summit cell."""
        c = self.summit(x, z)
        if c not in self.saddle:
            return dict(height=float(self.h.ravel()[c]), prom=0., area=0, summit=c, steps=0)
        steps = 0
        flat = self.h.ravel()
        while self.up.get(c) is not None:
            prom = flat[c]-self.saddle[c]
            sad = self.saddle[c]
            if prom < NOISE or sad >= y+SADDLE_MARGIN or (prom < NOISE_NEAR and sad >= y-NEAR_TOL):
                c = self.up[c]
                steps += 1
                continue
            break
        return dict(height=float(flat[c]), prom=float(flat[c]-self.saddle[c]), area=self.body_area(c, max(self.saddle[c], y+AREA_MARGIN)),
                    summit=int(c), saddle=float(self.saddle[c]), steps=steps)

    def body_area(self, c, floor):
        """Tiles above `floor` (key saddle or the slot level + AREA_MARGIN, the higher one) connected to the
        summit: the flood fill from the slot uphill, so a plain around a small hill does not count."""
        key = (c, round(float(floor), 3))
        if key not in self._areas:
            lab, _ = label(self.h > floor, structure=np.ones((3, 3)))
            z, x = divmod(c, self.nx)
            self._areas[key] = int((lab == lab[z, x]).sum()) if lab[z, x] else 0
        return self._areas[key]


def own_bodies(hc, slots):
    tree = MergeTree(hc)
    return [tree.body(x, y, z) for x, y, z in slots]


def body_ok(v, lim=None):
    lim = lim or limits()
    return all(lim[k] is None or v[k] >= lim[k] for k in ('prom', 'height', 'area'))


def walkable(hc, grade, area, river):
    # roads cross the river (bridge/ford), so the river bed counts as passable; rock (AreaID 1), water and
    # grades above the building slope do not
    riv = binary_dilation(river, iterations=1) if river.any() else np.zeros(hc.shape, bool)
    return ((area == 8193) & (hc > .3) | riv) & ((grade <= .24) | riv)


def main_land(walk, w):
    """Largest component of the walkable land opened with a disc of radius w (dilated back)."""
    core = binary_erosion(walk, _disc(w)) if w else walk
    lab, n = label(core, structure=np.ones((3, 3)))
    if not n:
        return np.zeros_like(walk)
    pop = np.bincount(lab.ravel())
    pop[0] = 0
    big = lab == int(np.argmax(pop))
    return (binary_dilation(big, _disc(w)) & walk) if w else big


def access(hc, grade, area, river, slots):
    """Per slot: largest access width w (WIDTHS) with the slot connected to the opened main land, -1 = none."""
    walk = walkable(hc, grade, area, river)
    nz, nx = hc.shape
    disc = _disc(SLOT_R)
    out = [-1]*len(slots)
    for w in WIDTHS:
        land = main_land(walk, w)
        for i, (x, y, z) in enumerate(slots):
            zi, xi = int(z), int(x)
            z0, z1, x0, x1 = max(zi-SLOT_R, 0), min(zi+SLOT_R+1, nz), max(xi-SLOT_R, 0), min(xi+SLOT_R+1, nx)
            m = disc[z0-zi+SLOT_R:z1-zi+SLOT_R, x0-xi+SLOT_R:x1-xi+SLOT_R]
            if (land[z0:z1, x0:x1] & m).any():
                out[i] = w
    return out


def grade_of(gh):
    from scipy.ndimage import maximum_filter
    gz, gx = np.gradient(gh, .5)
    n = (gh.shape[0]-1)//2
    return maximum_filter(np.hypot(gz, gx), size=3)[1::2, 1::2][:n, :n]




def export_river(out, hc):
    """River cells as the build encodes the RiverGrid: channel (river_dist < 2.6) on land, but the copied OG windows
    keep their own RiverGrid (og_site_patch, slots_v112.apply_patch) - its gaps are no crossing at the export."""
    n = hc.shape[0]
    rd = out.get('river_dist')
    if rd is None:
        return np.zeros((n, n), bool)
    chan = (rd[1::2, 1::2][:n, :n] < 2.6) & (hc > 0)
    pt = out.get('og_site_patch')
    if pt is not None and 'river' in pt and len(pt.get('idx', [])):
        idx = np.asarray(pt['idx']).astype(int)
        ok = idx < n*n
        c = chan.reshape(-1)
        c[idx[ok]] = np.asarray(pt['river'])[ok].astype(bool) & (hc.reshape(-1)[idx[ok]] > 0)
    return chan
