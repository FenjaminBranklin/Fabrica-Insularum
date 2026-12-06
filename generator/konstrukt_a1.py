"""A1: constructive generator - layout plan first, one full build per island (report reports/generator/a1-konstruktiv.md).

the tester 18.11.2026: "nicht nur mehr Kriterien, sondern den Algorithmus aendern".  The R2/R3/R3b/B3 chain worked as
dice -> full terrain (~100 s) -> pre-gates -> full build (3-17 min) -> gate -> discard, up to 5 plans x 4 variants
per seed.  A1 turns this around:

  1 layout(size, seed)   seed -> island type (Vielfalt: stadtkern / zerklueftet / kuestengebirge / huegelland /
                          flusstal) -> layout plan: harbour bays (count fixed, angles planned), 3-5 mountain groups
                          spread around the island (angles planned, between the bays), mine-access groups of 1-3 on
                          different flanks, zone/plain budget so that the building land is reached, plateaus/terraces
                          (plateau_b3 terrace_plan, unchanged), city core (Stadtkern type), river mouths.
                          The makro relief / river network of makro_v2 is built AROUND these anchors (hooks below);
                          only cheap plan candidates (seconds) are compared, never a built island.
  2 preview(...)         coarse preview of every check that the plan can answer (bays, land, ActiveMapRect,
                          plan plain -> building land, mountain groups, mine flanks, makro OG metrics); seconds.
  3 build                ONE terrain (variant 0) + ONE full build, surface / slots / rivers from complete OG pieces
                          as before (slots_v112, rivers_v16, quilt).  Mine sites are chosen with the A1 spread rule
                          (mine_pick) instead of the best-fit-first greedy that stacked them on one range.
  4 gate                 the unchanged gate (B1/B2/B3/B4/optik/r3b) is the safety net and is only reported.

Coast profile: the cliff / beach profile stays in generator_v3.target / island_v16 (task K1 owns it); A1 never
touches it - the one exchangeable entry point is COAST_PROFILE (default None = kueste_k1.apply of K1).

    python konstrukt_a1.py og-mines                         OG mine-access distribution -> work/a1/og-mines.json
    python konstrukt_a1.py mines <a7m|og:name> ...          mine-access distribution of exported islands
    python konstrukt_a1.py plan <XL|L> <seeds>              layout plan + preview (no terrain) -> work/a1/plans
    python konstrukt_a1.py build <XL|L> <seeds> [--jobs n]  plan + one full build + gate -> work/a1/<G>/s<nnn>
    python konstrukt_a1.py sheet <png> <G:seed> ...         overview image of plans / builds
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import ogdata  # noqa: F401  (python-packages / native_io on sys.path)
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

BASE = Path(__file__).resolve().parent
WORK = BASE/'work/a1'
VERSION = 'a1.6+a2+f1+g1.3'
PLAN_VERSION = 'a1.3'       # layout plan code version (plans cached in work/a1/plans)
COAST_PROFILE = None       # K1 interface: callable(out, isl, seed) replacing kueste_k1.apply (the ONE coast-profile call
                           # in run_v16.detail); None = K1's own kueste_k1.apply.  A1 never edits the coast profile.

MINE_GUIDS = (2882, 37926)
# ------------------------------------------------------------------ mine-access distribution (measure)
MINE_LINK = 16.            # tiles: slots closer than this are "directly next to each other" (OG: largest such group
                           # = 3 on all 12 roman XL/L islands; at 20 tiles XL01 / L09 already chain to 3-4)
SECTORS = 8                # angular sectors around the land centroid
CHAIN_LINK = 30.           # tiles: generated mine windows cannot lie closer than ~20-24 tiles (MINE_CORE / MINE_FADE of
                           # the pasted OG windows), so "directly next to each other" for a build = within 30 tiles;
                           # mine_chain_max = largest group chained at this distance (tester: at most 3)
COVER_R = 60.              # tiles: share of the land within this distance of a mine access (spread over the island)


def _clusters(m, link=MINE_LINK):
    from scipy.sparse.csgraph import connected_components
    if len(m) == 0:
        return np.zeros(0, int)
    A = np.hypot(*(m[:, None, :]-m[None, :, :]).transpose(2, 0, 1)) <= link
    _, lab = connected_components(A)
    return lab


def mine_metrics(m, land):
    """m: (n, 2) mine slot (x, z) in tiles; land: (n, n) bool.  OG-comparable spread of the mountain accesses."""
    m = np.asarray(m, float).reshape(-1, 2)
    zz, xx = np.nonzero(land)
    c = np.array([xx.mean()+.5, zz.mean()+.5])
    lab = _clusters(m)
    sizes = np.bincount(lab) if len(m) else np.zeros(0, int)
    ang = np.arctan2(m[:, 1]-c[1], m[:, 0]-c[0])
    sec = set((((ang+math.pi)/(2*math.pi))*SECTORS).astype(int) % SECTORS)
    R = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())) if len(m) else 1.
    # largest share of the mines inside one 90-degree wedge (the tester's screenshot: all on one range)
    wedge = max([float((np.abs((ang-a+math.pi) % (2*math.pi)-math.pi) <= math.pi/4).mean())
                 for a in np.linspace(-math.pi, math.pi, 72, endpoint=False)]) if len(m) else 1.
    chain = np.bincount(_clusters(m, CHAIN_LINK)) if len(m) else np.zeros(1, int)
    mk = np.ones(land.shape, bool)
    for x, z in m:
        mk[min(max(int(z), 0), land.shape[0]-1), min(max(int(x), 0), land.shape[1]-1)] = False
    cover = float((edt(mk)[land] <= COVER_R).mean()) if len(m) else 0.
    return dict(mines=int(len(m)), mine_chain_max=int(chain.max()), mine_chains=int(len(chain)),
                mine_cover60=round(cover, 3), mine_clusters=int(len(sizes)), mine_cluster_max=int(sizes.max()) if len(m) else 0,
                mine_cluster_ratio=round(len(sizes)/max(len(m), 1), 3), mine_sectors=len(sec),
                mine_resultant=round(R, 3), mine_wedge_share=round(wedge, 3),
                mine_cluster_sizes=sorted(sizes.tolist(), reverse=True))


MOUNT_MIN = 400            # tiles: a mountain group (AreaIDs 1 component after a 3-tile closing)


def mountain_groups(mount):
    from scipy.ndimage import label, binary_closing
    lab, n = label(binary_closing(mount, np.ones((7, 7), bool)) & mount | mount)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    keep = np.flatnonzero(sz >= MOUNT_MIN)
    out = np.zeros_like(lab)
    for i, k in enumerate(keep):
        out[lab == k] = i+1
    return out, len(keep)


def group_metrics(m, groups):
    """Mines per mountain group (nearest group within 14 tiles): the tester's 18.11. screenshot = all accesses on ONE
    range.  mine_groups = groups that carry a mine, mine_group_top = share of the mines on the busiest group."""
    m = np.asarray(m, float).reshape(-1, 2)
    lab, n = groups
    if n == 0 or len(m) == 0:
        return dict(mount_groups=int(n), mine_groups=0, mine_group_top=1.)
    d, (iz, ix) = edt(lab == 0, return_indices=True)
    g = []
    for x, z in m:
        zi, xi = min(max(int(z), 0), lab.shape[0]-1), min(max(int(x), 0), lab.shape[1]-1)
        g.append(int(lab[iz[zi, xi], ix[zi, xi]]) if d[zi, xi] <= 14 else 0)
    g = np.array(g)
    cnt = np.bincount(g[g > 0], minlength=n+1)[1:]
    return dict(mount_groups=int(n), mine_groups=int((cnt > 0).sum()),
                mine_group_top=round(float(cnt.max()/len(m)), 3), mine_group_counts=sorted(cnt.tolist(), reverse=True))


def mines_of(spec):
    import plateau_b3 as pb
    d = pb.load(spec)
    land = d['gh'][1::2, 1::2][:d['n'], :d['n']] > 0
    mount = (np.asarray(d['area']) == 1) & land
    return np.array([(x, z) for x, _, z in d['mines']]).reshape(-1, 2), land, mount


OG_MINES = WORK/'og-mines.json'
MINE_VERSION = 'a1.1'      # mine-access measurement (unchanged since a1.1: OG reference stays valid)
MINE_KEYS = ('mine_chain_max', 'mine_cover60', 'mine_cluster_max', 'mine_cluster_ratio', 'mine_sectors', 'mine_resultant', 'mine_wedge_share',
             'mine_groups', 'mine_group_top')


def mine_values(spec):
    m, land, mount = mines_of(spec)
    v = mine_metrics(m, land)
    v.update(group_metrics(m, mountain_groups(mount)))
    return v


def og_mines(force=False):
    if OG_MINES.exists() and not force:
        ref = json.loads(OG_MINES.read_text())
        if ref.get('_version') == MINE_VERSION:
            return ref
    import plateau_b3 as pb
    ref = {'_version': MINE_VERSION, '_link': MINE_LINK}
    for name in pb.OG_NAMES:
        ref[name] = mine_values('og:'+name)
        print(name, ref[name], flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    OG_MINES.write_text(json.dumps(ref, indent=1))
    return ref


# SM: mine distribution of the OG Latium M (medium_01..08) and S (small_01..07) islands, measured with mine_values
# on the native files (source/generator-sm/tools/og_sm.py -> results/og-sm.json): smallest / largest OG case.
# the tester's group rule stays (at most 3 directly adjacent accesses, cluster <= 3); the 30-tile chain of OG S reaches 5
# (small_02: all five accesses on its one massif), OG M 3.
SM_MINE_LIMITS = {
    'M': {'mine_chain_max': ('<=', 3), 'mine_cover60': ('>=', .704), 'mine_cluster_max': ('<=', 3),
          'mine_cluster_ratio': ('>=', .667), 'mine_sectors': ('>=', 2), 'mine_resultant': ('<=', .536),
          'mine_wedge_share': ('<=', .8), 'mine_groups': ('>=', 2), 'mine_group_top': ('<=', .857)},
    'SF': {'mine_chain_max': ('<=', 5), 'mine_cover60': ('>=', .459), 'mine_cluster_max': ('<=', 3),
           'mine_cluster_ratio': ('>=', .2), 'mine_sectors': ('>=', 2), 'mine_resultant': ('<=', .988),
           'mine_wedge_share': ('<=', 1.), 'mine_groups': ('>=', 1), 'mine_group_top': ('<=', 1.)},
}


def mine_limits(size=None):
    """Gate of the mine distribution: groups of at most 3 directly adjacent accesses (tester 18.11.; OG: largest
    16-tile cluster = 3; builds: largest 30-tile chain <= 3), the rest = OG span of the 12 roman XL/L islands
    (SM: of the OG islands of the class, SM_MINE_LIMITS)."""
    if size in SM_MINE_LIMITS:
        return dict(SM_MINE_LIMITS[size])
    og = [v for k, v in og_mines().items() if not k.startswith('_')]
    col = lambda k: [v[k] for v in og]
    return {'mine_chain_max': ('<=', 3),
            'mine_cover60': ('>=', min(col('mine_cover60'))),
            'mine_cluster_max': ('<=', 3),
            'mine_cluster_ratio': ('>=', min(col('mine_cluster_ratio'))),
            'mine_sectors': ('>=', min(col('mine_sectors'))),
            'mine_resultant': ('<=', max(col('mine_resultant'))),
            'mine_wedge_share': ('<=', max(col('mine_wedge_share'))),
            'mine_groups': ('>=', min(col('mine_groups'))),
            'mine_group_top': ('<=', max(col('mine_group_top')))}


def _ok(v, rule):
    op, lim = rule
    return {'<=': v <= lim+1e-9, '>=': v >= lim-1e-9, '==': v == lim}[op]


def mine_gate(spec):
    v = mine_values(spec)
    lim = mine_limits()
    return v, [k for k, r in lim.items() if not _ok(v[k], r)]


# ------------------------------------------------------------------ mine-access groups (terrain stage)
F3_MINE_RESERVE = 3        # F3: extra mine windows picked as reserve (f1_export.prune_mines trims to the drawn count)
GROUP_MAX = 3              # accesses per group (tester / OG)
GROUP_GAP = 45.            # tiles: a new group keeps this distance to every other group in the spread passes
ROAD_D = 1.                # tiles outside B2 main_land (already grown by 4) a candidate may lie
W_BAL = 8.                 # balance weight (resultant after the pick) against the OG window fit score (~0.5-3)
W_CHAIN = 2.               # pass 4: joining a full group (chain > 3) costs this much extra
FILL_TAKE = 18.5           # tiles: pass 4 packs to the core distance (2 x MINE_CORE + .5, cores never overlap)
GROUP_TOP = .6             # at most this share of the target on one mountain group (OG max .78, the tester: not ONE range)
import slots_v2 as _v2      # V2 (#879): OG median share .55 per group, OG-measured minimum mine distance per class
if _v2.ON:
    GROUP_TOP = _v2.GROUP_TOP
STATS = {}


A2_SWAP = dict(on=os.environ.get('A2_SWAP_OFF') != '1', res=.36, iters=12, gain=.005)


A3_REUSE = os.environ.get('A3_REUSE') == '1'   # off: a duplicated OG mine window (same OG objects twice) is not
                                              # checked in the build / object ids - only the wider search is on


# F1 (tester 20.11.2026, Testwelt xl1-xl8-l1): a wall of FIVE mine accesses in a row (XL-0001: chain at 60 tiles = 8,
# accesses 24-30 tiles apart, i.e. just outside CHAIN_LINK) and a mine at a 5 m hill (L-0001 / XL-0008: local relief
# 5.8-7.2 m).  Hard rules in every pick pass and in the A2/A3 swaps (work/f1/og-mines.txt, og-relief.txt):
#   relief  local relief range in 40 tiles (max - 10th percentile of the dry land) >= OG minimum 8.2 m (12 roman
#           XL/L islands, 124 accesses) and top of the mountain group >= OG minimum 8.9 m; else no mine there
#   flank   at most F1_FLANK_MAX accesses on one flank: same mountain group, <= F1_FLANK_LINK apart (chained) and
#           facing the same side (downhill direction of the smoothed relief within F1_FLANK_ANG)
#   gap     OG class minimum of the mine-to-mine distance (slots_v2.mine_gap, hard floor)
# A draw that does not fit gets fewer mines (slots_v2.set_mine_cap, never below the OG class minimum).
F1_MINES = os.environ.get('F1_MINES_OFF') != '1'
F1_RELIEF_MIN = 8.2
F1_PEAK_MIN = 8.9
F1_FLANK_MAX = 2
F1_FLANK_LINK = 60.
F1_FLANK_ANG = 60.
_F1 = {}


def _f1_links(M, F, G):
    """Flank adjacency of positions M (n, 2) with facing angles F and mountain groups G."""
    M = np.asarray(M, float).reshape(-1, 2)
    D = np.hypot(M[:, None, 0]-M[None, :, 0], M[:, None, 1]-M[None, :, 1])
    da = np.abs((np.asarray(F)[:, None]-np.asarray(F)[None, :]+math.pi) % (2*math.pi)-math.pi)
    G = np.asarray(G)
    return (D <= F1_FLANK_LINK) & (da <= math.radians(F1_FLANK_ANG)) & (G[:, None] == G[None, :])


def _f1_flank_max(M):
    """Largest flank group of the positions M (needs the mine_pick context _F1)."""
    if not F1_MINES or not _F1 or len(M) == 0:
        return 0
    from scipy.sparse.csgraph import connected_components
    fg = [_F1['fg'](p) for p in np.asarray(M, float).reshape(-1, 2)]
    A = _f1_links(M, [f for f, _ in fg], [g for _, g in fg])
    _, lab = connected_components(A)
    return int(np.bincount(lab).max())


def _a2_best(M, ang, v, R, free, taken, P, CA, SA, take, cfg, best, allowed=None):
    for i in range(len(M)):
        vi = v-np.array([math.cos(ang[i]), math.sin(ang[i])])
        Rj = np.hypot(vi[0]+CA, vi[1]+SA)/len(M)
        others = [q for q in taken if not np.allclose(q, M[i])]
        T = np.array(others, float).reshape(-1, 2)
        dt = np.hypot(P[:, None, 0]-T[None, :, 0], P[:, None, 1]-T[None, :, 1]).min(1) if len(T) else np.full(len(P), 1e9)
        okj = free & (dt >= take) & (Rj < R-cfg['gain'])
        for j in np.flatnonzero(okj)[np.argsort(Rj[okj])][:A3_SWAP_TRY]:
            M2 = M.copy()
            M2[i] = P[j]
            if np.bincount(_clusters(M2, CHAIN_LINK)).max() > GROUP_MAX:
                continue
            if _f1_flank_max(M2) > F1_FLANK_MAX:                  # F1: no mine wall through the swap
                continue
            if allowed is not None and not allowed(j):
                continue
            if best is None or Rj[j] < best[0]:
                best = (float(Rj[j]), i, int(j))
            break
    return best


def _a2_swap(chosen, used, taken, mpos, rows, P, SI, CA, SA, c0, take, mines, allowed=None):
    """A2: the greedy spread can end above the OG resultant limit (A1: L-0004 .479, L-0019 .531, gate <= .415):
    one chosen access is swapped for a free candidate window (same OG windows / fit list, spacing `take` to every
    other slot, chain at CHAIN_LINK <= GROUP_MAX) while the resultant falls, until A2_SWAP['res']."""
    cfg = A2_SWAP
    swaps = 0
    R0 = None
    for _ in range(cfg['iters']):
        M = np.array(mpos, float)
        ang = np.arctan2(M[:, 1]-c0[1], M[:, 0]-c0[0])
        v = np.array([np.cos(ang).sum(), np.sin(ang).sum()])
        R = float(np.hypot(*v))/len(M)
        R0 = R if R0 is None else R0
        if R <= cfg['res']:
            break
        free = ~np.isin(SI, list(used))
        best = None
        for rnd in (0, 1):
            if rnd == 1:
                if best is not None or not A3_REUSE:
                    break
                # A3: no free OG window lowers the resultant (L-0008 / L-0019, XL-0005 .418): an OG mine window that is
                # already used may come a second time in ANOTHER rotation (as slots_v112 pass 2 does for river sections)
                have = {(id(ch[0]), int(ch[1])) for ch in chosen}
                free = np.array([(id(mines[r[1]]), int(r[2])) not in have for r in rows], bool)
            test = (lambda j: allowed(rows[j])) if allowed else None
            best = _a2_best(M, ang, v, R, free, taken, P, CA, SA, take, cfg, best, test)
        if best is None:
            break
        _, i, j = best
        score, si, k, t, c, mis, rms, p, g, sec = rows[j]
        old = chosen[i]
        meta = dict(old[4], score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2), a2_swap=True)
        chosen[i] = (mines[si], k, np.array(t), c, meta)
        si_old = next((x for x in used if mines[x] is old[0]), None)
        if si_old is not None:
            used.discard(si_old)
        used.add(si)
        for ti, q in enumerate(taken):
            if np.allclose(q, M[i]):
                taken[ti] = p
                break
        mpos[i] = p
        swaps += 1
    chain = _a3_chain(chosen, used, taken, mpos, rows, P, SI, c0, take, mines, allowed)
    M = np.array(mpos, float)
    ang = np.arctan2(M[:, 1]-c0[1], M[:, 0]-c0[0])
    return dict(swaps=swaps, a3_chain=chain, res_before=round(R0 or 0, 3), res_after=round(float(np.hypot(np.cos(ang).sum(), np.sin(ang).sum()))/len(M), 3))


A3_SWAP_TRY = 400         # A3: windows tried per access in the resultant swap (A2: 8)
A3_RES_CAP = .40          # A3: a chain swap never lifts the resultant above this (build gate .415)


def _a3_chain(chosen, used, taken, mpos, rows, P, SI, c0, take, mines, allowed=None):
    """A3: a chain longer than GROUP_MAX left by pass 4 (A2: XL-0001 / XL-0013 chain 4) - one of its members moves
    to a free OG window (spacing `take`, no chain > GROUP_MAX, resultant <= max(now, A3_RES_CAP))."""
    moved = 0
    for _ in range(6):
        M = np.array(mpos, float)
        lab = _clusters(M, CHAIN_LINK)
        cnt = np.bincount(lab)
        if cnt.max() <= GROUP_MAX:
            break
        ang = np.arctan2(M[:, 1]-c0[1], M[:, 0]-c0[0])
        R = float(np.hypot(np.cos(ang).sum(), np.sin(ang).sum()))/len(M)
        free = ~np.isin(SI, list(used))
        best = None
        for i in np.flatnonzero(cnt[lab] > GROUP_MAX):
            others = [q for q in taken if not np.allclose(q, M[i])]
            T = np.array(others, float).reshape(-1, 2)
            dt = np.hypot(P[:, None, 0]-T[None, :, 0], P[:, None, 1]-T[None, :, 1]).min(1) if len(T) else np.full(len(P), 1e9)
            for j in np.flatnonzero(free & (dt >= take)):
                M2 = M.copy()
                M2[i] = P[j]
                if np.bincount(_clusters(M2, CHAIN_LINK)).max() >= cnt.max():
                    continue
                if _f1_flank_max(M2) > F1_FLANK_MAX:              # F1: no mine wall through the chain move
                    continue
                a2 = np.arctan2(M2[:, 1]-c0[1], M2[:, 0]-c0[0])
                R2 = float(np.hypot(np.cos(a2).sum(), np.sin(a2).sum()))/len(M2)
                if R2 > max(R, A3_RES_CAP):
                    continue
                key = (R2, rows[j][0])
                if (best is None or key < best[0]) and (allowed is None or allowed(rows[j])):
                    best = (key, int(i), int(j))
        if best is None:
            break
        _, i, j = best
        score, si, k, t, c, mis, rms, p, g, sec = rows[j]
        old = chosen[i]
        meta = dict(old[4], score=round(score, 3), area_mismatch=round(mis, 3), rms_m=round(rms, 2), a3_chain=True)
        chosen[i] = (mines[si], k, np.array(t), c, meta)
        si_old = next((x for x in used if mines[x] is old[0]), None)
        if si_old is not None:
            used.discard(si_old)
        used.add(si)
        for ti, q in enumerate(taken):
            if np.allclose(q, M[i]):
                taken[ti] = p
                break
        mpos[i] = p
        moved += 1
    M = np.array(mpos, float)
    return dict(moved=moved, chain_after=int(np.bincount(_clusters(M, CHAIN_LINK)).max()) if len(M) else 0)


def mine_pick(cand, mines, want, taken, out, fade, take):
    """A1 replacement of the best-fit-first selection of slots_v112.mine_sites (same candidate windows and the same
    fit score, i.e. still complete OG pieces).  Groups of 1-3 accesses (members within CHAIN_LINK, never closer than
    the paste spacing `take`), groups more than CHAIN_LINK apart so that no chain grows beyond GROUP_MAX, the groups
    spread over the mountain groups (AreaIDs 1 components) and the flanks (8 sectors around the land centroid):
      pass 1  one group seed per (mountain group, sector), best fit first, GROUP_GAP to the other groups
      pass 2  fill groups to 2 / 3 members and further seeds at GROUP_GAP
      pass 3  further seeds at > CHAIN_LINK (chains still <= 3)
      pass 4  the slot count rule comes first (slots_r3b): plain spacing `take` - only if passes 1-3 stay short.
    Returns the chosen list in slots_v112 format and extends `taken`."""
    import slots_v112 as S112
    h = out['h']
    dry = h[1::2, 1::2] > 0
    mount = (out['area'] == 1) & dry
    glab, gn = mountain_groups(mount)
    d, (iz, ix) = edt(glab == 0, return_indices=True)
    zz, xx = np.nonzero(dry)
    c0 = np.array([xx.mean()+.5, zz.mean()+.5])
    n = mount.shape[0]

    def where(p):
        zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
        g = int(glab[iz[zi, xi], ix[zi, xi]]) if d[zi, xi] <= 14 else 0
        a = math.atan2(p[1]-c0[1], p[0]-c0[0])
        return g, int(((a+math.pi)/(2*math.pi))*SECTORS) % SECTORS

    import minen_f3
    if minen_f3.ON and F1_MINES:
        # F3: own-body/access losses after pasting and the access ramps are only known in f1_export.prune_mines;
        # reserve windows (trimmed back to the drawn count there) keep the set above the OG floor
        size_ = os.environ.get('F1_SIZE', os.environ.get('A1_SIZE', 'L'))
        if size_ in _v2.OG_SPAN:
            import grund_g1
            want = min(want+(F3_MINE_RESERVE if grund_g1.POSTFIX else 0), _v2.OG_SPAN[size_]['mine'][1])
    from grund_g1 import mine_candidate_filter
    taken0 = list(taken)
    g1_filter = mine_candidate_filter(out, taken0)
    def allowed(r):
        return g1_filter is None or g1_filter(mines[r[1]], r[2], r[3], r[4])
    chosen, used, mpos, mgrp = [], set(), [], []       # mpos: chosen mine positions, mgrp: their group index
    per_mount = {}
    cap = max(GROUP_MAX, int(math.ceil(GROUP_TOP*want)))
    info = dict(passes=[0, 0, 0, 0])
    rows = []
    for score, si, k, t, c, mis, rms in cand:
        p = S112.rot(mines[si]['pos'][[0, 2]], k)+np.asarray(t)
        rows.append((score, si, k, t, c, mis, rms, p)+where(p))

    def free(p, tk=None):
        return all(np.hypot(*(p-q)) >= (tk or take) for q in taken)

    def add(r, grp, pas):
        score, si, k, t, c, mis, rms, p, g, sec = r
        chosen.append((mines[si], k, np.array(t), c, dict(score=round(score, 3), area_mismatch=round(mis, 3),
                                                          rms_m=round(rms, 2), a1_group=grp, a1_pass=pas)))
        used.add(si)
        taken.append(p)
        mpos.append(p)
        mgrp.append(grp)
        per_mount[g] = per_mount.get(g, 0)+1
        info['passes'][pas-1] += 1

    def near_groups(p, dist):
        return {mgrp[i] for i, q in enumerate(mpos) if np.hypot(*(p-q)) <= dist}

    seeds_at = set()
    vec = [0., 0.]                                     # sum of the unit vectors centroid -> chosen access

    if not rows:
        pass
    # B2 road rule (strasse_slots_cut: a road tile of the harbour network within 5 tiles of the slot): the spread
    # passes reached far flanks whose feet only touch steep ground (XL-0001 / XL-0006 / L-0003: cut accesses 12-25
    # tiles from the road) -> only candidates at the connected road-capable building land (B2 main_land, grown by 4)
    try:
        import raender_b2
        dml = edt(~raender_b2.main_land(out))
        rows = [r for r in rows if dml[min(max(int(r[7][1]), 0), n-1), min(max(int(r[7][0]), 0), n-1)] <= ROAD_D]
    except Exception as e:                            # noqa: BLE001  (measurement helper missing: keep all)
        info['road_filter_error'] = repr(e)
    _F1.clear()
    if F1_MINES:
        from scipy.ndimage import gaussian_filter
        hc = h[1::2, 1::2][:n, :n]
        gmax = np.zeros(gn+1)
        np.maximum.at(gmax, glab.ravel(), hc.ravel())
        gmax[0] = 0.
        hs = gaussian_filter(hc, 6.)
        gz, gx = np.gradient(hs)
        rel_cache = {}

        def relief(p):
            zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
            if (zi, xi) not in rel_cache:
                z0, x0 = max(zi-40, 0), max(xi-40, 0)
                win = hc[z0:zi+41, x0:xi+41]
                yy, xw = np.mgrid[z0:z0+win.shape[0], x0:x0+win.shape[1]]
                disc = np.hypot(yy-zi, xw-xi) <= 40
                dw = win[disc & (win > 0)]
                rel_cache[(zi, xi)] = float(win[disc].max()-(np.percentile(dw, 10) if dw.size else 0.))
            return rel_cache[(zi, xi)]

        def fg(p):
            zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
            g = int(glab[iz[zi, xi], ix[zi, xi]]) if d[zi, xi] <= 14 else -1-zi*n-xi
            return math.atan2(-gz[zi, xi], -gx[zi, xi]), g
        _F1['fg'] = fg
        n0 = len(rows)
        rows = [r for r in rows if r[8] > 0 and gmax[r[8]] >= F1_PEAK_MIN and relief(r[7]) >= F1_RELIEF_MIN]
        info['f1_relief_drop'] = n0-len(rows)
        import minen_f3                # F3: the window's OWN mountain (merge-tree body uphill) has OG size, so the
        if minen_f3.ON and rows:       # final prune (f1_export.prune_mines) does not drop the picked set below the floor
            tree = minen_f3.MergeTree(hc)
            own_cache = {}

            def own(p):
                zi, xi = min(max(int(p[1]), 0), n-1), min(max(int(p[0]), 0), n-1)
                if (zi, xi) not in own_cache:
                    own_cache[(zi, xi)] = minen_f3.body_ok(tree.body(p[0], float(hc[zi, xi]), p[1]))
                return own_cache[(zi, xi)]
            n1 = len(rows)
            rows = [r for r in rows if own(r[7])]
            info['f3_own_drop'] = n1-len(rows)
    P = np.array([r[7] for r in rows], float).reshape(-1, 2)
    SC = np.array([r[0] for r in rows], float)
    SI = np.array([r[1] for r in rows])
    G = np.array([r[8] for r in rows])
    SEC = np.array([r[9] for r in rows])
    ANG = np.arctan2(P[:, 1]-c0[1], P[:, 0]-c0[0]) if len(P) else np.zeros(0)
    CA, SA = np.cos(ANG), np.sin(ANG)
    if F1_MINES:
        fgr = [_F1['fg'](p) for p in P]
        FAC, GF = np.array([f for f, _ in fgr], float), np.array([g for _, g in fgr], int)

    rejected = np.zeros(len(P), bool)
    for pas in (1, 2, 3, 4):
        while len(chosen) < want and len(P):
            ok = ~np.isin(SI, list(used)) if used else np.ones(len(P), bool)
            T = np.array(taken, float).reshape(-1, 2)
            dt = np.hypot(P[:, None, 0]-T[None, :, 0], P[:, None, 1]-T[None, :, 1]).min(1) if len(T) else np.full(len(P), 1e9)
            ok &= dt >= max(min(take, FILL_TAKE) if pas == 4 else take, _v2.mine_gap(os.environ.get('F1_SIZE', os.environ.get('A1_SIZE', 'L'))))
            M = np.array(mpos, float).reshape(-1, 2)
            gid = np.array(mgrp, int)
            dm = np.hypot(P[:, None, 0]-M[None, :, 0], P[:, None, 1]-M[None, :, 1]) if len(M) else np.zeros((len(P), 0))
            near = dm <= CHAIN_LINK
            # groups within CHAIN_LINK per candidate
            ngs = [set(gid[row].tolist()) for row in near] if len(M) else [set() for _ in range(len(P))]
            nn = np.array([len(x) for x in ngs])
            join = np.full(len(P), -1)
            for i in np.flatnonzero(nn == 1):
                join[i] = next(iter(ngs[i]))
            gsize = np.array([mgrp.count(j) if j >= 0 else 0 for j in join])
            extra = np.zeros(len(P))
            if pas == 4:
                ok &= nn <= 1
                nochain = ok & ~((join >= 0) & (gsize >= GROUP_MAX))
                if nochain.any():                      # a chain > 3 only when nothing else is left
                    ok = nochain
                if _v2.ON:                             # V2 #879: no mine wall - the group cap holds in the fill pass
                    cnt4 = np.array([per_mount.get(int(g), 0) for g in G])    # too, unless nothing else is left
                    if (ok & (cnt4 < cap)).any():
                        ok = ok & (cnt4 < cap)
            else:
                cnt = np.array([per_mount.get(int(g), 0) for g in G])
                ok &= (cnt < cap) & (nn <= 1)
                if pas == 1:
                    ok &= nn == 0
                else:
                    ok &= (nn == 0) | ((gsize < GROUP_MAX) & ((pas == 3) | (gsize < 2) | (len(chosen) >= .5*want)))
                gap = GROUP_GAP if pas <= 2 else CHAIN_LINK+.5
                newg = nn == 0
                if len(M):
                    ok &= ~newg | (dm.min(1) > gap)
                if pas == 1:
                    ok &= np.array([(int(g), int(q)) not in seeds_at for g, q in zip(G, SEC)])
            if F1_MINES and len(M) and ok.any():          # F1: at most F1_FLANK_MAX accesses on one flank
                from scipy.sparse.csgraph import connected_components
                fgm = [_F1['fg'](q) for q in M]
                FM, GM = np.array([f for f, _ in fgm]), np.array([g for _, g in fgm])
                _, flab = connected_components(_f1_links(M, FM, GM))
                fsz = np.bincount(flab)
                da = np.abs((FAC[:, None]-FM[None, :]+math.pi) % (2*math.pi)-math.pi)
                lk = (dm <= F1_FLANK_LINK) & (da <= math.radians(F1_FLANK_ANG)) & (GF[:, None] == GM[None, :])
                for i in np.flatnonzero(ok & lk.any(1)):
                    if 1+fsz[np.unique(flab[lk[i]])].sum() > F1_FLANK_MAX:
                        ok[i] = False
            ok &= ~rejected
            if not ok.any():
                break
            k1 = len(mpos)+1
            cst = SC+W_BAL*np.hypot(vec[0]+CA, vec[1]+SA)/k1+extra
            cst[~ok] = np.inf
            order = np.flatnonzero(ok)
            for i in order[np.argsort(cst[order], kind='stable')]:
                r = rows[i]
                if allowed(r):
                    break
                rejected[i] = True
            else:
                break
            seeds_at.add((r[8], r[9]))
            vec[0] += CA[i]
            vec[1] += SA[i]
            add(r, int(join[i]) if join[i] >= 0 else ((max(mgrp)+1) if mgrp else 0), pas)
    if A2_SWAP['on'] and len(mpos) >= 3 and len(P):
        try:
            info['a2_swap'] = _a2_swap(chosen, used, taken, mpos, rows, P, SI, CA, SA, c0, take, mines, allowed)
        except Exception as e:                        # noqa: BLE001  (reported; the gate decides)
            info['a2_swap'] = dict(error=repr(e))
        print('a2 swap', info['a2_swap'], flush=True)
    sizes = [mgrp.count(gi) for gi in set(mgrp)]
    if F1_MINES:
        info['f1_flank_max'] = _f1_flank_max(mpos)
    sizes = [mgrp.count(gi) for gi in set(mgrp)]
    info.update(want=want, chosen=len(chosen), groups=len(sizes), group_sizes=sorted(sizes, reverse=True),
                mount_groups=int(gn), per_mount=sorted(per_mount.values(), reverse=True), taken_before=len(taken0))
    STATS.clear()
    STATS.update(info)
    out.setdefault('a1_mines', []).append(info)
    return chosen


# B3 in the A1 terrain stage: the plateau_b3 shave / lobe corridors keep their b3.7 strength (a1.1 tried iters 10,
# max_dz 9, target .982: the extra lowering flattened the terraces - XL-0001 plateau_steps 0); the remaining reach gap
# is the 1-tile fringe of the 2 x 2 aqueduct cells along ragged plain edges -> edge_fix + a stronger despeck.
A1_SHAVE = dict()
A1_LOBE = dict()
A1_DESPECK = dict(max_tiles=80, iters=6)       # offline on L-0005 / L-0010: reach +.002 (fringe specks)


# Stadtkern + B3: the flat city floor (B3_CORE_FLAT) plus the large A1 plain left too few risers in the inner building
# land (XL-0001 / L-0006: plateau_steps 0-2).  A1 Stadtkern: 5 narrower rings (32-40 tiles) - XL-0001
# terrain: steps 0 -> 3, step_share .025 -> .035, reach .966 -> .975 (with edge_fix); a riser cap .19 (tried) made
# plain_steep_share red on XL-0001 / XL-0003 / L-0003.
A1_B3_STADT = dict(B3_MIN_STEPS=5, B3_SPACING=(32., 40.))
A1_B3_STADT_SIZES = ('L',)     # a1.4 on XL: XL-0001 B3 green but plain_steep_share red, XL-0003 lost (plain_steep_share)


A1_B3_OTHER = dict()      # other types keep b3.7 (a1.3 try MIN_STEPS 4 / spacing 40-52: L-0001 more mesas above the sources, shave flattened them: steps 0)


A1_B3_SIZE = {}          # a1.6: per-size plateau_b3 values on top of the type values (see report 3.2c)


def install_b3():
    import plateau_b3 as pb
    stadt = os.environ.get('R3B_KIND') == 'stadtkern' and os.environ.get('A1_SIZE', 'L') in A1_B3_STADT_SIZES
    for k, v in (A1_B3_STADT if stadt else A1_B3_OTHER).items():
        setattr(pb, k, v)
    for k, v in A1_B3_SIZE.get(os.environ.get('A1_SIZE', 'L'), {}).items():
        setattr(pb, k, v)
    if os.environ.get('A1_B3_TRY'):                 # experiments: JSON dict of plateau_b3 module values
        for k, v in json.loads(os.environ['A1_B3_TRY']).items():
            setattr(pb, k, tuple(v) if isinstance(v, list) else v)
    pb.B3_SHAVE.update(A1_SHAVE)
    pb.B3_LOBE.update(A1_LOBE)
    pb.B3_DESPECK.update(A1_DESPECK)
    install_edge()
    import terrassen_a2                   # A2: terrace floors from the source heights + deeper shave until B3 holds
    terrassen_a2.install()


EDGE = dict(iters=3, gmax=.32, keep_sites=16., keep_river=4.)


def edge_fix(out, cfg=EDGE):
    """A1 B3 repair after the shave: the aqueduct cells (2 x 2 tiles, >= 3 island tiles) miss the building land along
    a ragged plain edge - single steep / mountain tiles (quilt micro relief, grade <= .32) next to building land.
    Those edge tiles are smoothed (Gaussian blend, 1 tile) and become plain, never near an OG slot site or the river
    channel.  Offline L-0001 / XL-0001: reach .966 -> .970, building land +1.9 %, terraces unchanged."""
    from scipy.ndimage import binary_dilation, gaussian_filter as gf, maximum_filter
    import plateau_b3 as pb
    gh = out['h']
    n = (gh.shape[0]-1)//2
    rd = out.get('river_dist')
    if rd is None:
        return 0
    plan = out['area'][:n, :n]
    rdc = rd[1::2, 1::2][:n, :n]
    zz, xx = np.mgrid[:n, :n]+.5
    keep = rdc < cfg['keep_river']
    for s in out.get('og_slot_sites', []):
        keep |= np.hypot(xx-s['pos'][0], zz-s['pos'][2]) < cfg['keep_sites']
    tot = 0
    for _ in range(cfg['iters']):
        a = pb.build_area(gh, np.asarray(out['area']), rd)[:n, :n]
        hc = gh[1::2, 1::2][:n, :n]
        b = (a == 8193) & (hc > .3)
        grade = maximum_filter(np.hypot(*np.gradient(gh, .5)), size=3)[1::2, 1::2][:n, :n]
        cand = (a != 8193) & (hc > .3) & binary_dilation(b, np.ones((3, 3), bool)) & (grade <= cfg['gmax']) & ~keep
        if not cand.any():
            break
        tot += int(cand.sum())
        plan[cand] = 8193
        W = np.clip(gf(binary_dilation(cand, iterations=1).astype(float), 1.)*2, 0, 1)
        W2 = np.zeros_like(gh)
        W2[:2*n, :2*n] = np.repeat(np.repeat(W, 2, 0), 2, 1)
        gh[...] = gh*(1-W2)+gf(gh, 1.5)*W2
    return tot


def install_edge():
    import plateau_b3 as pb
    if getattr(pb.shave, '_a1', False):
        return
    inner = pb.shave

    def shave(out):
        info = inner(out)
        import grund_g1               # G1: no edge smoothing after the fact (G1_POSTFIX=1 = A1 behaviour)
        info['a1_edge_tiles'] = edge_fix(out) if grund_g1.POSTFIX else 0
        return info
    shave._a1 = True
    pb.shave = shave


def install_parent():
    """Parent: the B3 pre-gate margin (.003, saves a build when the emulation is close) is dropped - A1 builds every
    planned island once anyway, the build gate decides with the exact OG limit."""
    import plateau_b3 as pb
    pb.PREGATE_MARGIN = 0.


def install_terrain():
    """Child process, terrain stage, AFTER slots_r3b.install_terrain: the r3b mine function (count levels, B3 height
    weight, B2 main-land filter) keeps its candidates and fit scores, the selection becomes mine_pick."""
    import slots_r3b as S3
    if getattr(S3, '_a1', False):
        return
    import slots_v112 as S112
    fn = S3._derive(S112, 'mine_sites', 'mine_sites_p', [
        ('def mine_sites(out, lib, want, taken, rng):',
         'def mine_sites_p(out, lib, want, taken, rng, M_TAKE=2*MINE_FADE-4, M_COAST=22, M_RIVER=16):'),
        ('(coast > 22) & (rd > 16)', '(coast > M_COAST) & (rd > M_RIVER)'),
        ('< 2*MINE_FADE-4 for q in taken', '< M_TAKE for q in taken'),
        ('    cand.sort()\n', '    cand.sort()\n    return A1_PICK(cand, mines, want, taken, out, MINE_FADE, M_TAKE)\n')])
    fn.__globals__['A1_PICK'] = mine_pick
    S3._MINE[:] = [fn]
    S3._a1 = True
    sm_install()


def sm_install():
    """SM: the F1 mine rules of the pick ('real mountain' relief / peak, accesses per flank) with the OG values of
    the class (f1_export.SM_LIMITS M / SF) instead of the XL / L constants - this process builds one island."""
    global F1_RELIEF_MIN, F1_PEAK_MIN, F1_FLANK_MAX
    size = os.environ.get('A1_SIZE')
    if size in SM:
        import f1_export
        F1_RELIEF_MIN = f1_export.dlc(size, 'relief', F1_RELIEF_MIN)
        F1_PEAK_MIN = f1_export.dlc(size, 'peak', F1_PEAK_MIN)
        F1_FLANK_MAX = f1_export.dlc(size, 'flank', F1_FLANK_MAX)


# ================================================================== 1. layout plan (seed -> type -> anchors / budgets)
import hashlib
import pickle

TYPES = ('stadtkern', 'zerklueftet', 'kuestengebirge', 'gebirgsinsel', 'huegelland', 'flusstal')
# R3c (Vielfalt statt Einheitsinsel): the Stadtkern share drops from r3b XL 70 % / L 50 % to 30 % / 25 %; the rest is
# spread over five relief types.  Values are makro_v2.params ranges (XL-scale virtual plan, before scale / zoom).
TYPE_SHARE = {'XL': (.30, .14, .14, .14, .14, .14), 'L': (.25, .15, .15, .15, .15, .15),
              'M': (.10, .90, 0., 0., 0., 0.), 'SF': (0., 1., 0., 0., 0., 0.)}
# SM (tester 23.11.: "S und M Inseln sollen genauso funktionieren"): the Latium M and S islands run the same path
# (A1 plan -> A1 children -> K1 -> F1/F2/F3 -> G1/G2/T1/T2/T3/G3/K2) with the OG parameters of their class:
#   M  = groessen_r3 'M' (template medium_01, 320 map, 3 harbours), Stadtkern rare (r3b SHARE .1 -> 1 seed in 10)
#   S  = the river class 'SF' of karte_r5 (template small_07, 256 map, ONE river like OG small_04 / small_07, 2 river
#        slots); class name on the command line / in karte_r5 / in the seed folders stays 'S' (r3_size / DIR_OF).
# Relief of M / S is NOT one of the XL-scale relief types: groessen_r3._params already draws massif count / share,
# zone, river length and widths from the OG islands of the class (OG M 1-2 massifs, OG S 0-1) - TYPE_P is skipped,
# the island type of a non-Stadtkern M / S seed is 'zerklueftet' (= r3b kind for the hooks).
SM = ('M', 'SF')
SM_VERSION = 'sm.1'          # gate.json row 'sm' of M / S builds (karte_r5.a1_current): bump = rebuild M / S only
SM_PLAN = {'M': 'sm4', 'SF': 'sm5'}   # plan cache key of M / S (plan_version): XL / L plans keep PLAN_VERSION
# SM river of M: the template medium_01 carries 4 river slots, every one needs its own 20-tile stretch with a 3-tile
# access (F3).  groessen_r3 (m2) draws the M river from the LOWER half of the OG lengths (79-150 tiles): first builds
# M-0002 / M-0003 found 2 / 4 accessible stretches for 4 / 5 sites.  A1-M draws from the upper half of the OG M
# lengths (medium_04 142, _05 150, _06 157, _02 167 ... _08 327 tiles): 150-220 tiles after the zoom.
SM_RIVER_LEN = {'M': (150., 220.)}
# SM massif of S (tried, not kept - sm2 plans): summit 21-25 m and massif share .09-.116 from the upper OG S range.
# The plan summit does not reach the build (generator_v3.target smooths to the 10-tile scale and caps the slope from
# the plain: a 1500-2200 tile massif stays at 13-16 m whatever the plan says), and the larger massif swallowed the
# 80-90 tile river (S-0001 / S-0002: no river stretch left for the two river slots).  S keeps the OG draw of
# groessen_r3; SM_RELIEF stays as the hook for a class value (empty = off).
SM_RELIEF = {}
# SM plan rule "one building land": every OG Latium M / S island keeps >= 97.8 % of its walkable building land in
# ONE piece that a 3-tile road reaches (minen_f3.main_land, og-sm.json: M .983-.993, S .978-.989).  The zoomed
# XL-scale plan of a small island is cut into several plains by its hill zones and by a river that crosses it
# (first M-0001 build: 28 % in the main piece, all four river slots and three mines without the 3-tile access).
# The plan preview measures the same on the plan plain (land - zones, slope <= .24, opened by 3 tiles; the river
# bed counts as passable like in minen_f3.walkable: roads cross it) and the candidate search prefers a connected
# plain (graded like the other A1 plan rules).
SM_PLAIN_MAIN = .90
SM_ROAD = 3
# S (sm5 plans): the plan plain is measured with a 1-tile road.  The terrain stage does not keep a plan neck as narrow
# as it is drawn (generator_v3.target smooths to the 10-tile scale): candidate 0 of S-0001 has a 3-4 tile neck between
# its two plains (plan share .995 with a 1-tile road, .752 / .717 with 2 / 3 tiles) and builds a ~15 tile band there
# (built share .903 at 3 tiles, full gate on the first build).  With the 3-tile road the search skipped it for
# candidate 15 (plan .951, built .911 - no gain), whose river mouth lies between the two harbour bays: three full
# builds and five more terrains red.  M keeps the 3-tile road: its three islands pass with it and every M plan choice
# depends on it.  A plan whose plains have no connection at all still violates the rule on S.
SM_ROAD_OF = {'SF': 1}
DIR_OF = {'SF': 'S'}


def r3_size(size):
    """Class name ('S') -> size name inside the generator ('SF'); every other class keeps its name."""
    return 'SF' if size == 'S' else size


def sm_hook(size):
    """SF is registered in groessen_r3 by karte_r5.sf_hook (class table, template small_07, plan gates, export)."""
    if size == 'SF':
        import karte_r5
        karte_r5.sf_hook()
TYPE_P = {
    'stadtkern':      dict(),                                                      # r3b core + its relaxed gates
    'zerklueftet':    dict(n_massifs=(4, 5), massif_frac=(.10, .15), peak=(40., 54.)),
    'kuestengebirge': dict(n_massifs=(4, 5), massif_frac=(.10, .15), peak=(34., 46.), river_len=(520., 640.)),
    'gebirgsinsel':   dict(n_massifs=(3, 3), massif_frac=(.12, .16), peak=(48., 57.)),
    'huegelland':     dict(n_massifs=(3, 4), massif_frac=(.11, .15), peak=(32., 40.), plain_top=(11., 14.)),
    'flusstal':       dict(n_massifs=(3, 4), massif_frac=(.10, .16), n_mouths=(4, 4), river_len=(640., 720.)),
}
N_MASSIFS = {'XL': (3, 5), 'L': (3, 4),          # task: 3-5 mountain groups (L 3-4: OG L has 1-3, at most 4 fit)
             'M': (1, 2), 'SF': (1, 1)}           # SM: OG M 1-2, OG S 0-1 (groessen_r3 draws from the OG islands)
ZONE_FRAC = {'XL': (.44, .47), 'L': (.40, .45)}  # plain budget for the building land (see plain_need); SM: OG draw
L_LAND = {'L': (.5, .9)}                         # L: zoom target land from this part of the OG L range (r3: .1 .. .95)
AREA = {'XL': (90000., 98000.)}                 # XL virtual land before scale_plan (old 80-98k: small plains)
PLAIN_NEED = {'XL': 47000, 'L': None}           # plan plain (scaled) the preview demands; L: groessen_r3 rule x A1_L
A1_L = 1.38                                      # L: plan plain >= build_min x 1.38 (r3: x 1.2; A1 L-0002: plan 36.2k -> 25.8k built = .71)
A1_PLAIN = {'M': 1.45, 'SF': 1.6}                # SM: groessen_r3.PLAN_RATIO of the class (plan plain / build_min)
CANDIDATES = 24                                  # plan candidates per seed at most (each ~2-8 s with its outline drafts)
SALT = {'XL': 81000000, 'L': 83000000, 'M': 85000000, 'SF': 87000000}


# A2 / the tester #362 (Stadtkern nur optional, Vielfalt vor Bauflaeche): the hash share alone gave XL 11/20 and L 5/20
# Stadtkern in the series seeds 1-20.  Exact quota per block of 10 seeds (seeds 1-10, 11-20, ...): the SK_QUOTA seeds
# with the lowest hash u are Stadtkern (XL 3/10 = 30 %, L 2/10 = 20 %); a hash-Stadtkern seed over the quota gets a
# relief type from a second hash; every other seed keeps its TYPE_SHARE type unchanged.
SK_QUOTA = {'XL': 3, 'L': 2, 'M': 1}             # SM: M 1 of 10 (r3b SHARE .1), S never (no city core fits)
SK_BLOCK = 10


def _type_u(size, seed, tag='a1-island-type'):
    h = hashlib.sha256(f'{tag}:{size}:{int(seed)}'.encode()).digest()
    return int.from_bytes(h[:8], 'little')/2.**64


def island_type(size, seed):
    seed = int(seed)
    u = _type_u(size, seed)
    if size in SK_QUOTA:
        b0 = ((seed-1)//SK_BLOCK)*SK_BLOCK+1
        ranked = sorted(range(b0, b0+SK_BLOCK), key=lambda s: _type_u(size, s))
        if seed in ranked[:SK_QUOTA[size]]:
            return 'stadtkern'
        if size in SM:
            return TYPES[1]
        if u < TYPE_SHARE[size][0]:
            rest = TYPES[1:]
            return rest[min(len(rest)-1, int(_type_u(size, seed, 'a2-relief-type')*len(rest)))]
    acc = 0.
    for t, s in zip(TYPES, TYPE_SHARE[size]):
        acc += s
        if u < acc:
            return t
    return TYPES[-1]


def plan_seed(size, seed):
    return SALT[size]+int(seed)


def plan_version(size):
    return PLAN_VERSION+'-'+SM_PLAN[size] if size in SM else PLAN_VERSION


def plain_main(plain, road=SM_ROAD):
    """Share of a plain mask inside its largest piece after opening with a disc of `road` tiles."""
    from scipy.ndimage import binary_dilation, binary_erosion, label
    o = np.arange(-road, road+1)
    disc = np.hypot(*np.meshgrid(o, o, indexing='ij')) <= road
    core = binary_erosion(plain, disc)
    lab, n = label(core, structure=np.ones((3, 3)))
    if not n:
        return 0.
    pop = np.bincount(lab.ravel())
    pop[0] = 0
    big = binary_dilation(lab == int(np.argmax(pop)), disc) & plain
    return round(float(big.sum()/max(int(plain.sum()), 1)), 3)


_CTX = {'on': False, 'size': None, 'kind': None, 'need_bays': None}


def _a1_params(inner, size, kind):
    def params(rng):
        P = inner(rng)
        sub = np.random.default_rng(rng.integers(1 << 30))
        for k, v in ({} if size in SM else TYPE_P[kind]).items():
            P[k] = int(sub.integers(v[0], v[1]+1)) if isinstance(v[0], int) else float(sub.uniform(*v))
        lo, hi = N_MASSIFS[size]
        P['n_massifs'] = int(min(max(P.get('n_massifs', lo), lo), hi))
        if size in AREA:
            P['area'] = float(sub.uniform(*AREA[size]))
        if ZONE_FRAC.get(size) and kind != 'stadtkern':
            P['zone_frac'] = float(sub.uniform(*ZONE_FRAC[size]))
        if size in L_LAND and kind != 'stadtkern':
            import groessen_r3 as r3
            tl = r3.size_targets(size)['land']
            a, b = L_LAND[size]
            P['target_land'] = float(sub.uniform(tl[0]+a*(tl[1]-tl[0]), tl[0]+b*(tl[1]-tl[0])))
        if size in SM_RIVER_LEN:                         # SM: tiles after the zoom -> virtual plan scale
            P['river_len'] = float(sub.uniform(*SM_RIVER_LEN[size]))/math.sqrt(P['target_land']/P['area'])
        if size in SM_RELIEF:                            # SM: metres after the zoom -> virtual plan scale
            rl = SM_RELIEF[size]
            P['peak'] = float(sub.uniform(*rl['peak']))/math.sqrt(P['target_land']/P['area'])/rl['peak_zoom']
            P['massif_frac'] = float(sub.uniform(*rl['massif_frac']))
        _CTX['P'] = P
        return P
    return params


OUTLINES = 10                                    # outline drafts per candidate (~0.8 s each), first OG-like one wins


def _a1_outline(inner):
    """Outline drafts are cheap (~0.8 s) and decide 70 % of the old rejections (straight / convexity / concave /
    land, report a1-konstruktiv): the candidate draws drafts from its own stream until one has the OG coast
    metrics (same gates and functions as makro_v2.attempt), so the expensive relief / rivers / zones are only
    planned on an OG-like outline.  Bays are cut with the planned count (_a1_bays)."""
    def outline(rng, area):
        import s1_fast                           # S1: the outline does not depend on the F2 route - computed once per
        return s1_fast.outline_cached(drafts, rng, area, _CTX)   # candidate, the other routes reuse it (same rng state)

    def drafts(rng, area):
        import makro_v2 as mk
        G = mk.gates()
        best = None
        for i in range(OUTLINES):
            land, bays = inner(rng, area)
            cm, _ = mk.coast_metrics(land)
            bad = mk.check(cm, {g: G[g] for g in mk.COAST_KEYS if g in G})
            oc = mk.OUTLINE_CHECK[0]
            if not bad and oc is not None and _CTX.get('P') is not None:
                why = oc(land, bays, _CTX['P'])
                bad = ['r2b'] if why else []
            if not bad:
                _CTX['outline_drafts'] = i+1
                return land, bays
            if best is None or len(bad) < best[0]:
                best = (len(bad), land, bays)
        _CTX['outline_drafts'] = OUTLINES
        return best[1], best[2]
    return outline


def _a1_bays(inner, want):
    def hb(land, rng, want_=None):
        return inner(land, rng, want=want)          # the bay count is planned, never drawn (old XL: 3-4)
    return hb


def anchor(pts, free, deep, anchors, i, n, bays, land, rng):
    """Planned massif anchor: n mountain groups at evenly spaced angles around the land centroid, rotated so that
    they sit between the harbour bays (largest angular distance to every bay); per group the free coast point
    nearest to its angle (the main massif prefers a coast facing a deep interior)."""
    zz, xx = np.nonzero(land)
    c = np.array([xx.mean()+.5, zz.mean()+.5])
    ang = np.arctan2(pts[:, 1]-c[1], pts[:, 0]-c[0])
    ba = [math.atan2(b['c'][1]-c[1], b['c'][0]-c[0]) for b in bays]
    dang = lambda a, b: np.abs((a-b+math.pi) % (2*math.pi)-math.pi)
    offs = np.linspace(0, 2*math.pi/n, 36, endpoint=False)
    score = [min([float(dang(o+2*math.pi*k/n, b)) for k in range(n) for b in ba] or [0.]) for o in offs]
    # the main massif (i = 0) reaches deep inland (OG massif_depth .52-.86): the ring is turned so that group 0
    # faces the deepest interior among the bay-free rotations
    dq = np.array([float(deep[np.argsort(dang(ang, o))[:12]].mean()) for o in offs])
    score = np.array(score)+.35*dq
    th = offs[int(np.argmax(score))]+2*math.pi*i/n+rng.uniform(-.12, .12)*2*math.pi/n
    order = np.argsort(dang(ang, th))
    ok = [j for j in order[:max(len(order)//3, 1)]
          if free[j] and all(np.hypot(*(pts[j]-a)) >= 110 for a in anchors)]
    if not ok:
        return None
    if i == 0:
        d = [j for j in ok if deep[j]]
        if d and dang(ang[d[0]], th) < 1.5*math.pi/n:
            return int(d[0])
    return int(ok[0])


ZONES_EDIT = ("""        for t in range(80):
            j = int(rng.integers(len(pts)))
            if free[j] and all(np.hypot(*(pts[j]-a)) >= 110 for a in anchors) and (i > 0 or deep[j] or t > 60):
                break
        else:
            continue
""", """        j = A1_ANCHOR(pts, free, deep, anchors, i, n, bays, land, rng) if A1_CTX['on'] else None
        if j is None and not A1_CTX['on']:
            for t in range(80):
                j = int(rng.integers(len(pts)))
                if free[j] and all(np.hypot(*(pts[j]-a)) >= 110 for a in anchors) and (i > 0 or deep[j] or t > 60):
                    break
            else:
                continue
        if j is None:
            continue
""")


def _install_zones():
    import makro_v2 as mk
    if getattr(mk, '_a1_zones', False):
        return
    import stadtkern_r3b as r3b
    r3b._patch(mk, 'zones', [ZONES_EDIT], extra={'A1_ANCHOR': anchor, 'A1_CTX': _CTX})
    mk._a1_zones = True


class a1_context:
    """makro_v2 with the A1 layout plan: type parameters, planned bay count, planned massif anchors.  Enter AFTER
    the size / Stadtkern contexts (wraps whatever params / harbour_bays_of they installed)."""
    def __init__(self, size, kind, need_bays):
        self.size, self.kind, self.need = size, kind, need_bays

    def __enter__(self):
        import makro_v2 as mk
        _install_zones()
        self.saved = dict(params=mk.params, harbour_bays_of=mk.harbour_bays_of, outline=mk.outline)
        mk.params = _a1_params(mk.params, self.size, self.kind)
        mk.outline = _a1_outline(mk.outline)
        mk.harbour_bays_of = _a1_bays(mk.harbour_bays_of, self.need)
        import s1_fast                           # S1: zones are route-independent ('inland' aside) - computed once
        if s1_fast.zones_on() and not getattr(mk.zones, '_s1_zones', False):     # per candidate, shared by routes
            self.saved['zones'] = mk.zones
            mk.zones = s1_fast.zones_cached(mk.zones, _CTX)
        _CTX.update(on=True, size=self.size, kind=self.kind, need_bays=self.need)
        return self

    def __exit__(self, *a):
        import makro_v2 as mk
        for k, v in self.saved.items():
            setattr(mk, k, v)
        _CTX.update(on=False)


def need_bays(size):
    if size == 'XL':
        import generator_v3 as g3
        return g3.HARBOUR_BAYS
    import groessen_r3 as r3
    return r3.SIZES[size]['harbours']


def plain_need(size):
    if PLAIN_NEED.get(size):
        return PLAIN_NEED[size]
    import groessen_r3 as r3
    return int(r3.size_targets(size)['build_min']*A1_PLAIN.get(size, A1_L))


def _accept(size, kind):
    """Plan preview (seconds): the size's plan gate (XL generator_v3.plan_check, L groessen_r3.plan_accept: bays,
    margin / ActiveMapRect, OG plan metrics), the Stadtkern city rectangle, then the A1 rules: plain for the
    building land with margin, mountain groups 3-5, mine candidates on >= 2 groups."""
    if size == 'XL':
        import generator_v3 as g3
        base = g3.plan_check
    else:
        import groessen_r3 as r3
        inner = r3.plan_accept(size)

        def base(plan, inner=inner):
            # the OG plan metrics of the size are plan quality like the makro metrics: soft (scored), not a filter
            why = inner(plan)
            if why and why.startswith('size gate'):
                plan['a1_size_gate'] = why.split(':', 1)[1].strip().split(',')
                return None
            return why
        base.outline_check = getattr(inner, 'outline_check', None)
    if kind == 'stadtkern':
        import stadtkern_r3b as r3b
        base = r3b.city_accept(size, base)

    def accept(plan):
        why = base(plan)
        if why:
            return why
        pv = preview_values(size, plan)
        plan['a1_preview'] = pv
        bad = [k for k, (op, lim) in preview_limits(size, kind).items() if not _ok(pv[k], (op, lim))]
        return ('a1: '+','.join(bad)) if bad else None
    accept.outline_check = getattr(base, 'outline_check', None)
    accept.size, accept.kind = size, kind
    return accept


def _scaled(size, plan):
    if size == 'XL':
        import generator_v3 as g3
        return g3.scale_plan(plan)
    import groessen_r3 as r3
    return r3.zoom(plan, size)


def preview_values(size, plan):
    """Coarse preview of a plan (scaled / zoomed like the terrain stage will see it)."""
    from scipy.ndimage import label
    sp = _scaled(size, plan)
    land, zone = sp['land'], sp['zone']
    gz, gx = np.gradient(np.asarray(sp['H'], float))
    plain = int((land & ~zone & (np.hypot(gx, gz) <= .24)).sum())
    ml, mn = label(sp['massif'])
    msz = np.bincount(ml.ravel())[1:]
    groups = int((msz >= 300).sum())
    mines = np.array([q[:2] for q in sp.get('mines', plan.get('mines', []))], float).reshape(-1, 2)
    if size == 'XL' and len(mines):                 # scale_plan does not move the candidates
        c = land.shape[0]/2
        mines = c+(mines-c)*float(sp.get('scale', 1.))
    mg = group_metrics(mines, (ml, mn)) if len(mines) else dict(mine_groups=0, mine_group_top=1.)
    mm = mine_metrics(mines, land) if len(mines) else dict(mine_resultant=1.)
    # flank balance of the mountain feet: resultant of the massif tiles' directions from the land centroid
    zz0, xx0 = np.nonzero(land)
    c = np.array([xx0.mean()+.5, zz0.mean()+.5])
    mz, mx = np.nonzero(sp['massif'])
    ma = np.arctan2(mz+.5-c[1], mx+.5-c[0])
    mres = float(np.hypot(np.cos(ma).mean(), np.sin(ma).mean())) if len(ma) else 1.
    zz, xx = np.nonzero(land)
    side = max(zz.max()+1-zz.min(), xx.max()+1-xx.min())
    pv = dict(bays=len(sp['bays']), plan_plain=plain, land=int(land.sum()), land_side=int(side),
              massif_groups=groups, plan_mine_groups=int(mg['mine_groups']), plan_mines=int(len(mines)),
              massif_resultant=round(mres, 3), plan_mine_resultant=mm['mine_resultant'])
    if size in SM:
        from scipy.ndimage import binary_dilation
        riv = np.asarray(sp['river'], bool) if sp.get('river') is not None else np.zeros_like(land)
        riv = binary_dilation(riv, iterations=1) & land
        pv['plan_plain_main'] = plain_main((land & ~zone & (np.hypot(gx, gz) <= .24)) | riv, SM_ROAD_OF.get(size, SM_ROAD))
    return pv


def preview_limits(size, kind):
    import raender_b2
    lim = {'bays': ('==', need_bays(size)), 'plan_plain': ('>=', plain_need(size)),
           'massif_groups': ('>=', 2 if kind == 'stadtkern' else 3), 'plan_mine_groups': ('>=', 2),
           'massif_resultant': ('<=', MASSIF_RES), 'plan_mine_resultant': ('<=', PLAN_MINE_RES)}
    if size in SM:
        # SM: OG M / S carry 1-2 (0-1) mountain groups on one flank (massif resultant ~1) - the "3-5 groups around
        # the island" rules of XL / L do not exist there.  The mine balance comes from the OG islands of the class
        # (mine_limits: OG M resultant <= .536 / >= 2 groups, OG S up to .988 / 1 group).
        ml = mine_limits(size)
        lim.update(massif_groups=('>=', 1), plan_mine_groups=ml['mine_groups'], plan_mine_resultant=ml['mine_resultant'],
                   plan_plain_main=('>=', SM_PLAIN_MAIN))
        del lim['massif_resultant']
    if size == 'XL':
        lim['land_side'] = ('<=', raender_b2.LAND_SIDE_MAX)
    return lim


def par_context(size, kind):
    """Worker side of the parallel candidate search: the same nested contexts as run_plan, entered for good."""
    contexts(size, kind)
    return _accept(size, kind)


def contexts(size, kind):
    sm_hook(size)                                # SM: pool workers know the class SF too
    cs = []
    if kind == 'stadtkern':
        import stadtkern_r3b as r3b
        cs.append(r3b.stadtkern_plan(size))
    if size != 'XL':
        import groessen_r3 as r3
        cs.append(r3.makro_size(size))
    cs.append(a1_context(size, kind, need_bays(size)))
    for c in cs:
        c.__enter__()
    return cs


MASSIF_RES = .35           # plan: mountain groups around the island (resultant of the massif directions; one flank = 1)
PLAN_MINE_RES = .40        # plan: the makro mine-foot candidates on several flanks (build gate: OG max .415)
HARD_STOP = 0.              # a candidate with this soft score (all OG plan metrics inside) ends the search at once


def soft_score(m, G):
    """OG-likeness of a plan: summed relative distance of the makro OG metrics outside their OG range (0 = inside
    every range).  These metrics are plan quality, not playability: the plan with the smallest score wins."""
    sc, keys = 0., []
    for k, (lo, hi) in G.items():
        if k not in m:
            continue
        v = float(m[k])
        d = max(lo-v, v-hi, 0.)/max(hi-lo, 1e-6)
        if d > 1e-9:
            sc += d
            keys.append(k)
    return round(sc, 4), keys


A1_FALLBACK = True         # a1.6: A1 plan rules graded (fallback = least violation) instead of "no candidate"
VIOL_W = {'plan_plain': 4., 'plan_mine_groups': 1., 'massif_groups': 1., 'massif_resultant': 1.,
          'plan_mine_resultant': 1., 'bays': 50., 'land_side': 50., 'plan_plain_main': 4.}


def size_of_ctx():
    return _CTX.get('size')


def kind_of_ctx():
    return _CTX.get('kind')


def a1_violation(size, kind, pv):
    """Relative distance of a plan preview outside the A1 plan rules (0 = all kept), weighted (plain counts most:
    it is the building land)."""
    v = 0.
    for k, (op, lim) in preview_limits(size, kind).items():
        if k not in pv or _ok(pv[k], (op, lim)):
            continue
        x = float(pv[k])
        d = abs(x-lim)/max(abs(lim), 1e-6) if op != '==' else 1.
        v += VIOL_W.get(k, 1.)*max(d, .01)
    return round(v, 4)


def _better(out, best):
    if best is None:
        return True
    return (out.get('a1_viol', 0.), out['a1_soft']) < (best.get('a1_viol', 0.), best['a1_soft'])


def _cand(seed, k, need, route='wall'):
    """Worker: one plan candidate.  Hard rules (accept: bays, plain for the building land, ActiveMapRect /
    margin, city core, mountain groups, mine groups) must hold; the OG plan metrics only give the soft score."""
    import makro_v2 as mk
    out, why = mk.attempt(seed, k, False, need, f2_route=route)
    if out is None:
        return None, why
    acc = mk._WCTX['accept']
    soft, keys = soft_score(out['metrics'], mk.gates())
    out['gate_fail'] = []
    hard = acc(out) if acc is not None else None
    sg = out.get('a1_size_gate') or []
    soft, keys = round(soft+.5*len(sg), 4), keys+['size:'+k for k in sg]
    out['a1_soft'], out['a1_soft_keys'] = soft, keys
    viol = 0.
    if hard and hard.startswith('a1:') and A1_FALLBACK:
        # a1.6: the A1 balance / plain rules are graded, not a filter: a candidate that keeps the base rules of the
        # size (bays, margin / ActiveMapRect, city) but misses an A1 rule stays a fallback ranked by how far it misses
        viol = a1_violation(acc.size, acc.kind, out.get('a1_preview') or {})
        hard = None
    if hard:
        return None, 'hard: '+hard
    if route == 'inland' and not out['P'].get('f2_inland_placed'):
        return None, 'f2: no room for inland massif'
    import slots_a3                    # A3: the kept rivers must carry the OG river sites of the class (plan stage)
    a3v, cap = slots_a3.plan_violation(out, getattr(acc, 'size', None) or size_of_ctx())
    if cap is not None:
        out['a3_cap'] = cap
    viol = round(viol+a3v, 4)
    f2v = _f2_violation(out, route)                 # F2: main rivers parallel to a coastal massif wall rank the candidate down
    if f2v is not None:
        out['f2_par'] = f2v[1]
        viol = round(viol+f2v[0], 4)
    out['a1_viol'] = viol
    keep = mk.KEEP+('r2_plain', 'r3_plain', 'r3_metrics', 'r3b_plan_city', 'r3b_core', 'a1_preview', 'a1_soft',
                    'a1_soft_keys', 'a1_viol', 'a3_cap', 'f2_par', 'metrics', 'gate_fail', 'P', 'attempt', 'seed')
    return {q: out[q] for q in keep if q in out}, ('viol %.3f ' % viol if viol else '')+'soft %.3f %s' % (soft, ','.join(keys))


F2_VIOL = 1.                 # F2: plan violation per main river that does not cross the inland (fluss_f2.quer)


def _f2_violation(out, route='wall'):
    """F2: (violation, [par per main river]) of a plan candidate, None when F2 is off / no relief yet."""
    import makro_v2 as mk
    if not getattr(mk, 'F2', {}).get('on') or route == 'f1' or out.get('H') is None or out.get('lines') is None:
        return None
    import fluss_f2
    m = fluss_f2.measure_plan(out)
    pars = [round(fluss_f2.score(r), 3) for r in m['rivers']]
    if route == 'coast':
        v = sum(F2_VIOL*(1.+r['par']) for r in m['rivers'] if r['par'] > fluss_f2.PAR_MAX)
    else:
        v = sum(F2_VIOL*fluss_f2.score(r) for r in m['rivers'] if not r['quer'])
    return round(v, 4), pars


def search(size, kind, seed, route='wall', s1_stop=None):
    """Plan candidates k = 0 .. CANDIDATES-1 of the layout (parallel, consumed in order): the first one inside every
    OG plan range ends the search, otherwise the best soft score among those that keep the hard rules."""
    import makro_v2 as mk
    need = need_bays(size)
    ctx = ('konstrukt_a1', 'par_context', (size, kind))
    workers = mk.par_workers()
    log, best = [], None
    if workers > 1:
        import s1_fast
        s1_fast.outline_dir()                    # S1: shared outline cache of this build (before the pool spawns)
        ex = s1_fast.pool(mk, ctx, workers)      # S1: one pool for route searches running at the same time (locked)
        futs = {k: ex.submit(_cand, seed, k, need, route) for k in range(min(CANDIDATES, 2*workers))}
        nxt = len(futs)
        for k in range(CANDIDATES):
            if s1_stop is not None and s1_stop.is_set():     # S1: speculative route search no longer needed
                for f in futs.values():
                    f.cancel()
                return None, log
            out, why = futs.pop(k).result()
            if nxt < CANDIDATES:
                futs[nxt] = ex.submit(_cand, seed, nxt, need, route)
                nxt += 1
            log.append(why)
            if out is not None and _better(out, best):
                best = out
            if best is not None and not best.get('a1_viol') and best['a1_soft'] <= HARD_STOP:
                break
        for f in futs.values():
            f.cancel()
    else:
        cs = contexts(size, kind)
        try:
            mk._WCTX['accept'] = _accept(size, kind)
            mk.OUTLINE_CHECK[0] = getattr(mk._WCTX['accept'], 'outline_check', None)
            for k in range(CANDIDATES):
                out, why = _cand(seed, k, need, route)
                log.append(why)
                if out is not None and _better(out, best):
                    best = out
                if best is not None and not best.get('a1_viol') and best['a1_soft'] <= HARD_STOP:
                    break
        finally:
            mk.OUTLINE_CHECK[0] = None
            for c in reversed(cs):
                c.__exit__(None, None, None)
    if best is None:
        return dict(gate_fail=['a1: no candidate keeps the hard rules'], attempt=None), log
    best['gate_fail'] = []
    return best, log


def plan_path(size, seed, route=None):
    if _v2_rivers():                     # V2 rivers-first plans: own cache (the A1 / A3 plan caches stay as they are)
        if _f2_on():                     # F2 plans: own cache (the F1 / V2.9 plans stay for the before builds)
            return F2_PLANS/(route or 'wall')/size/f'seed-{int(seed)}.pkl'
        return V2_PLANS/size/f'seed-{int(seed)}.pkl'
    return WORK/'plans'/size/f'seed-{int(seed)}.pkl'


V2_PLANS = BASE/'work/v2/plans'
V2_PLAN = 'v2.9'
F2_PLANS = BASE/'work/f2/plans'
F2_PLAN = 'v2.9-f2.4'
F2_PLAN_MARGIN = .85
F2_ROUTES = ('wall', 'coast', 'f1', 'inland')


def _f2_routes(size, seed):
    # Select a deterministic subset for inland massifs; the coastal and interior
    # alternatives can both be rejected by the original plain and export gates.
    if np.random.default_rng([int(seed), 2 if size == 'XL' else 1, 117]).random() < .40:
        return ('inland', 'wall', 'coast', 'f1')
    return F2_ROUTES


def _f2_plan_score(o):
    import fluss_f2
    from generator_v3 import choose_rivers
    if o.get('gate_fail') or not o.get('lines'):
        return float('inf')
    kept, _, _ = choose_rivers(o)
    m = fluss_f2.measure_plan(dict(o, lines=[o['lines'][i] for i in kept]))
    return max((fluss_f2.score(r) for r in m['rivers']), default=float('inf'))


def _f2_on():
    import makro_v2 as mk
    return bool(getattr(mk, 'F2', {}).get('on'))


def _v2_rivers():
    import makro_v2 as mk
    return mk.V2['rivers']


def run_plan(size, seed, rank=0):
    if not (_v2_rivers() and _f2_on()):
        return _route_plan(size, seed)
    routes = _f2_routes(size, seed)
    preferred = routes[0]
    import s1_fast as S1                         # S1: the route searches run at the same time (S1_ROUTES=0: one by one)
    s1 = S1.Routes(size, seed, _route_plan, _s1_write) if S1.routes_on() else None
    if s1 is not None:
        fresh = not plan_path(size, seed, preferred).exists()    # this call searches (build parent, not a child
        s1.start((preferred, 'f1'))                               # that only reads the plan cache)
        first = s1.get(preferred)
        if fresh and preferred == 'wall' and _f2_plan_score(first) > F2_PLAN_MARGIN:
            s1.start(('coast',), speculative=True)   # needed unless the legacy plan wins (decided below)
        legacy = s1.get('f1')
    else:
        first = _route_plan(size, seed, preferred)
        legacy = _route_plan(size, seed, 'f1')
    legacy_score = _f2_plan_score(legacy)
    first_plain = (first.get('a1_preview') or {}).get('plan_plain', 0)
    legacy_plain = (legacy.get('a1_preview') or {}).get('plan_plain', 0)
    # A legacy course near the limit earns the first export check if retaining
    # its layout preserves appreciably more planned building land.
    wider_plain = first_plain > 0 and legacy_plain >= 1.08*first_plain and legacy_score <= 1.2
    if preferred == 'inland' and _f2_plan_score(first) <= F2_PLAN_MARGIN:
        if legacy_score <= F2_PLAN_MARGIN:
            routes = ('inland', 'f1', 'wall', 'coast')
    elif legacy_score <= F2_PLAN_MARGIN or wider_plain:
        routes = ('f1', 'wall', 'coast', 'inland')
    elif preferred == 'wall' and _f2_plan_score(first) > F2_PLAN_MARGIN:
        alternate = s1.get('coast') if s1 is not None else _route_plan(size, seed, 'coast')
        if _f2_plan_score(alternate) <= 1.:
            routes = ('coast', 'wall', 'f1', 'inland')
    elif preferred == 'wall' and legacy_score <= 1.2:
        routes = ('wall', 'f1', 'coast', 'inland')
    if s1 is not None:
        s1.close()                               # S1: an unused speculative search is stopped, nothing is written
    # Rank is passed to both terrain children. A profile with no valid layout
    # cannot exhaust the original generator's subsequent plan fallbacks.
    available = []
    for route in routes:
        o = first if route == preferred else _route_plan(size, seed, route)
        if not o.get('gate_fail') and (route != 'inland' or (o.get('P') or {}).get('f2_inland_placed')):
            available.append(o)
            if len(available) > rank:
                return dict(o, rank=rank)
    return dict(gate_fail=['f2: no further plan'], rank=rank)


def _route_plan(size, seed, route=None, s1_stop=None, s1_hold=None):
    """Layout plan of (size, seed): cached work/a1/plans/<G>/seed-<n>.pkl.  XL: makro_v2 format (generator_v3
    scales it), L: zoomed (groessen_r3 format).  The plan candidates are only planned and previewed (seconds).
    S1: s1_stop (threading.Event) stops a speculative search (returns None); s1_hold (list) receives the file
    write instead of doing it (the caller writes it only when the plan is really used)."""
    import makro_v2 as mk
    f = plan_path(size, seed, route)
    if route == 'f1':
        legacy = V2_PLANS/size/f'seed-{int(seed)}.pkl'
        if legacy.is_file():
            o = pickle.loads(legacy.read_bytes())
            if o.get('v2') == V2_PLAN and o.get('a1') == plan_version(size) and not o.get('gate_fail'):
                return dict(o, P=dict(o.get('P', {}), f2_route='f1'))
    if f.exists():
        o = pickle.loads(f.read_bytes())
        stale = A1_FALLBACK and any('no candidate' in str(w) for w in (o.get('gate_fail') or []))
        v2_stale = _v2_rivers() and o.get('v2') != (F2_PLAN if _f2_on() else V2_PLAN)
        if o.get('a1') == plan_version(size) and not stale and not v2_stale:   # a1.6: only 'no candidate' plans re-plan
            if _v2_rivers():
                return o
            import slots_a3
            if o.get('gate_fail') or not slots_a3.cached_short(o, size):
                return o
            # A3: the cached A1 plan's kept rivers cannot carry the class river sites -> own A3 plan cache
            # (work/a3/plans; the A1 / A2 plan cache stays as it is)
            f = slots_a3.PLANS/size/f'seed-{int(seed)}.pkl'
            if f.exists():
                o = pickle.loads(f.read_bytes())
                if o.get('a3') == slots_a3.VERSION:
                    return o
    f.parent.mkdir(parents=True, exist_ok=True)
    kind = island_type(size, seed)
    t0 = time.time()
    o, log = search(size, kind, plan_seed(size, seed), route or 'wall', s1_stop)
    if o is None:                                # S1: speculative search stopped
        return None
    keep = mk.KEEP+('r2_plain', 'r3_plain', 'r3_metrics', 'r3b_plan_city', 'r3b_core', 'a1_preview', 'a1_soft',
                    'a1_soft_keys', 'a1_viol', 'a3_cap', 'f2_par')
    o = {k: o[k] for k in keep+('gate_fail', 'attempt') if k in o}
    if size != 'XL' and not o.get('gate_fail'):
        import groessen_r3 as r3
        z = r3.zoom(o, size)
        z['metrics'] = r3.plan_metrics(z, size) if not o.get('gate_fail') else o.get('r3_metrics')
        z.update(virtual_attempt=o['attempt'], seed_size=seed)
        o = z
    if route is not None and not o.get('gate_fail'):
        o['P'] = dict(o.get('P', {}), f2_route=route)
    o.update(a1=plan_version(size), rank=0, seconds=round(time.time()-t0, 1), makro_seed=plan_seed(size, seed),
             island_type=kind, a1_candidates=len(log), a1_log=log)
    if kind == 'stadtkern':
        o['r3b'] = __import__('stadtkern_r3b').VERSION
    o['a3'] = __import__('slots_a3').VERSION
    if _v2_rivers():
        o['v2'] = F2_PLAN if _f2_on() else V2_PLAN
    if s1_hold is not None:                      # S1: speculative plan - written by the caller when used
        s1_hold.append(f)
        return o
    _s1_write(f, o)
    return o


def _s1_write(f, o):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
    tmp.write_bytes(pickle.dumps(o))
    tmp.replace(f)


# ================================================================== 3. one full build per island (existing pipelines + hooks)
def seed_dir(size, seed):
    root = Path(os.environ['A1_SEED_ROOT']) if os.environ.get('A1_SEED_ROOT') else WORK    # A2 series: own folders
    return root/DIR_OF.get(size, size)/f's{int(seed):03d}'


def a7m_of(size, seed):
    if size == 'XL':
        import generator_v3 as g3
        return g3.build_paths(seed)[2]
    import groessen_r3 as r3
    return r3.build_paths(size, seed)[2]


def _child_cmd(cmd):
    """The r3b child entries, but through this module (A1 plan + A1 mine groups in the children)."""
    cmd = [str(c) for c in cmd]
    me = str(BASE/'konstrukt_a1.py')
    if cmd[1].endswith('run_v16.py'):
        return [cmd[0], me, '_xl_terrain']+cmd[2:]
    if cmd[1].endswith('build_sinus_viridis_16.py'):
        return [cmd[0], me, '_xl_build']+cmd[2:]
    if cmd[1].endswith('groessen_r3.py'):
        return [cmd[0], me, '_r3']+cmd[2:]
    return cmd


def _export_mine_gate(result, a7m, size=None):
    values = mine_values(a7m)
    result.setdefault('values', {})['a1_mines'] = values
    for k, rule in mine_limits(size).items():
        ok = _ok(values[k], rule)
        result['gates'][k] = dict(value=values[k], rule=list(rule), ok=ok)
        if not ok:
            result['failed'].append(k)
    result['passed'] = result['passed'] and not result['failed']
    return result


def _f2_export_gate(result, a7m, size, seed):
    result = _export_mine_gate(result, a7m, size)
    if _v2_rivers() and _f2_on():
        import fluss_f2
        m = fluss_f2.measure_build(seed_dir(size, seed), a7m)
        scores = [round(fluss_f2.score(r), 4) for r in m['rivers']]
        ok = bool(scores) and m['n_par'] == 0
        result['values']['f2'] = m
        result['gates']['f2_river_course'] = dict(value=scores, rule=['<=', 1.], ok=ok)
        if not ok:
            result['failed'].append('f2_river_course')
            result['passed'] = False
    return result


def hook(size, seed, kind):
    """Parent process: r3b hooks (hard slot rule, Stadtkern city gate) for the r3b kind of the A1 type, then the A1
    plan, the A1 seed folders and the A1 children."""
    import generator_v3 as g3
    import groessen_r3 as r3
    import makro_v2 as mk
    import stadtkern_r3b as r3b
    orig_run = g3._run
    r3b.hook(size, seed, 'stadtkern' if kind == 'stadtkern' else 'zerklueftet', target=seed_dir(size, seed))
    os.environ['A1_SIZE'] = size
    install_parent()
    if size == 'XL':
        mk.run_seed = lambda s, rank=0: run_plan('XL', s, rank)
        g3.seed_dir = lambda s: seed_dir('XL', s)
        validate = g3.gate
        g3.gate = lambda s, package_check=None: _f2_export_gate(validate(s, package_check), g3.build_paths(s)[2], size, s)
    else:
        r3.run_plan = lambda sz, s, rank=0: run_plan(sz, s, rank)
        r3.seed_dir = lambda sz, s: seed_dir(sz, s)
        validate = r3.gate
        r3.gate = lambda sz, s, package_check=None: _f2_export_gate(validate(sz, s, package_check), r3.build_paths(sz, s)[2], sz, s)
    g3._run = lambda cmd, log: orig_run(_child_cmd(cmd), log)


def _k1_off(out, isl, seed):
    return {'a1': 'K1 coast profile off (A1_NO_K1=1, measurement of the A1 part only)'}


def _coast():
    global COAST_PROFILE
    if os.environ.get('A1_NO_K1') == '1':
        COAST_PROFILE = _k1_off
    if COAST_PROFILE is not None:
        import kueste_k1
        kueste_k1.apply = COAST_PROFILE


def _child(argv):
    import slots_r3b as S3
    import stadtkern_r3b as r3b
    import makro_v2 as mk
    kind = os.environ.get('R3B_KIND', 'stadtkern')
    cmd = argv[1]
    if cmd == '_xl_terrain':
        r3b.hook('XL', kind=kind)
        S3.install_terrain('XL')
        install_terrain()
        install_b3()
        mk.run_seed = lambda s, rank=0: run_plan('XL', s, rank)
        _coast()
        sys.argv = ['run_v16.py']+argv[2:]
        import run_v16
        run_v16.main()
    elif cmd == '_xl_build':
        S3.install_build('XL')
        sys.argv = ['build_sinus_viridis_16.py']+argv[2:]
        import build_sinus_viridis_16 as B
        B.main()
    elif cmd == '_r3':
        size = argv[3]
        sm_hook(size)                            # SM: class SF (S with one river) registered before the r3b hook
        r3b.hook(size, kind=kind)
        import groessen_r3 as r3
        r3.run_plan = lambda sz, s, rank=0: run_plan(sz, s, rank)
        if argv[2] == '_terrain':
            orig_tc = r3.terrain_context

            def terrain_context(sz):
                orig_tc(sz)
                if sz == 'SF':                   # SM: the template small_07 carries ONE river curve (karte_r5.sf_child)
                    import generator_v3 as g3
                    import vulkan_r4 as V
                    V.one_river(g3)
                S3.install_terrain(sz)
                install_terrain()
                install_b3()
            r3.terrain_context = terrain_context
            _coast()
        elif argv[2] == '_build':
            S3.install_build(size)
        sys.argv = ['groessen_r3.py']+argv[2:]
        r3.main(argv[2:])


A2_VARIANTS = tuple(int(v) for v in os.environ.get('A2_VARIANTS', '0,1').split(','))   # terrain variants before the build


def generate(size, seed):
    """Seed -> layout plan, deterministic detail attempts, and native export gate."""
    import generator_v3 as g3
    import groessen_r3 as r3
    seed = int(seed)
    cls, size = size, r3_size(size)              # SM: class 'S' = generator size 'SF' (S with one river)
    if size == 'SF':
        import karte_r5
        karte_r5.sf_template_once()              # work copy of small_07: both river slots in the authored list
    sm_hook(size)
    kind = island_type(size, seed)
    sd = seed_dir(size, seed)
    sd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    plan = run_plan(size, seed)
    t_plan = round(time.time()-t0, 1)
    pre = dict(plan_s=plan.get('seconds', t_plan), plan_candidates=plan.get('a1_candidates'),
               preview=plan.get('a1_preview'), plan_fail=plan.get('gate_fail'))
    if plan.get('gate_fail'):
        res = dict(seed=seed, size=size, passed=False, failed=['plan: '+','.join(map(str, plan['gate_fail']))],
                   attempts=[], times=dict(plan_s=pre['plan_s']))
    else:
        import p8_fast                           # P8: the P7 plan predictor (a pure function of the rank-0 plan, which
        rej = p8_fast.early_predict(cls, size, seed, plan)   # is computed already) BEFORE the P5B fit, which may
        if rej is None:                          # search plan ranks 1..3 (~200-300 s each on the second PC); P8_OFF=1: after it
            rej = p8_fast.fit_predict(cls, size, seed, plan)  # P8: XL rank-0 plan cannot fit the OG place
        if rej is not None:
            import p6_fast as P6
            rej.update(plan_s=pre['plan_s'], a1_seconds=round(time.time()-t0, 1))
            P6.write_marker(sd, rej)
            print(rej['reason'], flush=True)
            return dict(seed=seed, size=cls, passed=False, failed=[rej['reason']], attempts=[], p6=rej, a1_plan=pre,
                        a1_seconds=rej['a1_seconds'])
        import p5b_fit                           # P5B: map build only - OG-place fit of every plan rank before terrain
        if p5b_fit.map_mode():
            import karte_r5
            rej = p5b_fit.fit_check(cls, size, seed, run_plan, len(F2_ROUTES) if _v2_rivers() and _f2_on() else 1,
                                    karte_r5.MAX_OVERHANG)
            if rej is not None:                  # no gate.json: the island is not built, the cache keeps its meaning
                rej.update(plan_s=pre['plan_s'], a1_seconds=round(time.time()-t0, 1))
                p5b_fit.write_marker(sd, rej)
                print(rej['reason'], flush=True)
                return dict(seed=seed, size=cls, passed=False, failed=[rej['reason']], attempts=[], p5b=rej,
                            a1_plan=pre, a1_seconds=rej['a1_seconds'])
        import p7_fast                           # P7: map build - a plan that cannot carry the class river slots
        rej = p7_fast.predict(cls, size, seed, plan)  # is not built (P6-style reject; P7_OFF=1: off)
        if rej is not None:
            import p6_fast as P6
            rej.update(plan_s=pre['plan_s'], a1_seconds=round(time.time()-t0, 1))
            P6.write_marker(sd, rej)
            print(rej['reason'], flush=True)
            return dict(seed=seed, size=cls, passed=False, failed=[rej['reason']], attempts=[], p6=rej, a1_plan=pre,
                        a1_seconds=rej['a1_seconds'])
        hook(size, seed, kind)
        # F1 uses the remaining deterministic detail variants after an export gate failure.
        g3.ONE_BUILD[0] = r3.ONE_BUILD[0] = False
        f2 = _v2_rivers() and _f2_on()
        ranks = len(F2_ROUTES) if f2 else 1
        variants = (0, 1, 2, 3) if f2 and 'A2_VARIANTS' not in os.environ else A2_VARIANTS
        res = (g3.generate(seed, variants=variants, ranks=ranks) if size == 'XL'
               else r3.generate(size, seed, variants=variants, ranks=ranks))
        import p6_fast as P6
        if P6.capped(res):                       # P6: map attempt budget used up - no gate.json (like a P5B reject)
            rej = dict(reason=res['failed'][0], cap=res.get('p6_cap'), cls=cls, seed=seed, plan_s=pre['plan_s'],
                       attempts=res.get('attempts'), times=res.get('times'), a1_seconds=round(time.time()-t0, 1),
                       **P6.error_fields(res))           # hotfix 0.12.4 (#1): a crash error, not a budget drop
            if str(rej['reason']).startswith('p7:'):     # P7 early drop (first terrain failed the slot pre-gate)
                rej['p7'] = __import__('p7_fast').PRED_VERSION
            P6.write_marker(sd, rej)
            print(rej['reason'], flush=True)
            return dict(seed=seed, size=cls, passed=False, failed=[rej['reason']], attempts=res.get('attempts', []),
                        p6=rej, a1_plan=pre, a1_seconds=rej['a1_seconds'])
    a7m = a7m_of(size, seed)
    first_build = next((a for a in res.get('attempts', []) if 'failed' in a), None)
    built = first_build is not None
    if built and a7m.exists() and kind != 'stadtkern':
        import stadtkern_r3b as r3b
        r, _ = r3b.measure_a7m(a7m)
        res['values']['city_compact_tiles'] = r['compact']['area']
    import stadtkern_r3b as r3b_
    res.update(r3b=r3b_.VERSION)                 # same r3b pipeline (hooks) -> karte_r5.cached accepts the folder
    if size in SM:
        res.update(sm=SM_VERSION, r3_size=size)
    res.update(size=cls, seed=seed, island_type=kind, a1=VERSION, a1_plan=pre, built=built,
               first_build_pass=bool(built and not first_build['failed'] and res.get('passed')), a1_seconds=round(time.time()-t0, 1))
    res['a1_passed_excl_k1'] = passed_excl_k1(res)
    (sd/'gate.json').write_text(json.dumps(res, indent=2, default=str))
    return res


def row(res):
    t = res.get('times', {})
    at = res.get('attempts', [])
    return dict(size=res.get('size'), seed=res.get('seed'), type=res.get('island_type'), passed=res.get('passed'),
                built=res.get('built'), first_build_pass=res.get('first_build_pass'), failed=res.get('failed'),
                plan_s=(res.get('a1_plan') or {}).get('plan_s'), candidates=(res.get('a1_plan') or {}).get('plan_candidates'),
                terrain_s=t.get('terrain_s'), build_s=t.get('build_s'), package_s=t.get('package_s'), gate_s=t.get('gate_s'),
                island_s=t.get('island_s'), total_s=res.get('a1_seconds'),
                pre_error=at[0].get('error') if at else None,
                mines=(res.get('values') or {}).get('a1_mines'), passed_excl_k1=res.get('a1_passed_excl_k1'))


def batch(jobs_list, jobs, ledger):
    """Seed processes in parallel (each: plan, one build); results appended to an fsynced JSONL ledger; seeds that
    already have a row in the ledger are skipped (resume)."""
    import subprocess
    done = set()
    led = Path(ledger)
    if led.exists():
        for line in led.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r['size'], int(r['seed'])))
            except Exception:
                pass
    todo = [(sz, s) for sz, s in jobs_list if (sz, s) not in done]
    env = dict(os.environ, MAKRO_WORKERS=os.environ.get('MAKRO_WORKERS') or str(max(1, ((os.cpu_count() or 4)-1)//max(jobs, 1))),
               GENERATOR_NO_CLEANUP='1')
    running = []
    while todo or running:
        while todo and len(running) < jobs:
            sz, s = todo.pop(0)
            log = seed_dir(sz, s).parent/f'batch-s{s:03d}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen([sys.executable, str(BASE/'konstrukt_a1.py'), 'generate', sz, str(s)],
                                 stdout=open(log, 'w'), stderr=subprocess.STDOUT, cwd=str(BASE), env=env)
            running.append((p, sz, s, time.time()))
        time.sleep(5)
        for item in list(running):
            p, sz, s, t = item
            if p.poll() is None:
                continue
            running.remove(item)
            g = seed_dir(sz, s)/'gate.json'
            if g.exists() and g.stat().st_mtime >= t-1:
                r = row(json.loads(g.read_text()))
            else:
                r = dict(size=sz, seed=s, passed=False, built=False, first_build_pass=False,
                         failed=['process exit %s' % p.returncode], total_s=round(time.time()-t, 1))
            with open(led, 'a') as f:
                f.write(json.dumps(r, default=str)+'\n')
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps(r, default=str)[:300], flush=True)


def install_karte():
    """karte_r5 (and through it debug_testmodus / map building) takes XL and L islands from work/a1."""
    import karte_r5 as KR
    if getattr(KR, '_a1', False):
        return
    inner = KR.work_dir
    KR.work_dir = lambda cls, seed: seed_dir(cls, seed) if cls in KR.A1_CLASSES else inner(cls, seed)
    inner_cached = KR.cached

    def cached(cls, seed):
        # debug test world only: an A1 island whose only red gate rows are the K1 coast keys (K1 is a parallel,
        # unmerged task; A1 builds with A1_NO_K1=1) counts as passed - marked in the returned gate dict
        g = inner_cached(cls, seed)
        if g is not None and cls in KR.A1_CLASSES and not g.get('passed') and passed_excl_k1(g):
            g = dict(g, passed=True, a1_passed_excl_k1=True)
        return g
    KR.cached = cached
    KR._a1 = True


def passed_excl_k1(g):
    f = [k for k in (g.get('failed') or []) if not str(k).startswith('k1_')]
    built = g.get('built', any('failed' in a for a in g.get('attempts', [])))
    return bool(built) and not f and 'package_valid' in (g.get('values') or {})


def clean(apply=False, keep=()):
    """Rule 8 (C1) for work/a1: build/ and package/ of every A1 seed folder are regenerable and removed, except
    passing seeds and `keep` ('XL:4', ...) - with cleanup_work.clean_dir (keeps gate.json, *.png, terrain.pkl, logs)."""
    import cleanup_work as CW
    freed, rows = 0, []
    for g in ('XL', 'L', 'M', 'S'):
        for d in sorted(seed_dir(g, 0).parent.glob('s[0-9][0-9][0-9]')):     # A2: A1_SEED_ROOT series folders too
            seed = int(d.name[1:])
            gj = d/'gate.json'
            passed = False
            if gj.exists():
                try:
                    passed = bool(json.loads(gj.read_text()).get('passed'))
                except ValueError:
                    pass
            if passed or f'{g}:{seed}' in keep:
                continue
            for sub in ('build', 'package'):
                p = d/sub
                if p.exists():
                    size = CW.removable_size(p)
                    if apply:
                        CW.clean_dir(p)
                    freed += size
                    rows.append(f'{g}-{seed:04d}/{sub} {size/2**20:.0f} MB')
    print(('removed' if apply else 'would remove'), f'{freed/2**30:.2f} GB', len(rows), 'folders')
    return freed, rows


def _range(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b)+1))
        else:
            out.append(int(part))
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else 'help'
    if cmd.startswith('_'):
        return __import__('p6_fast').profiled(_child, argv)     # P6_PROFILE=<dir>: research profile, else _child
    WORK.mkdir(parents=True, exist_ok=True)
    if cmd == 'og-mines':
        print(json.dumps(og_mines(force=True), indent=1))
        print(mine_limits())
    elif cmd == 'mines':
        for spec in argv[2:]:
            v, bad = mine_gate(spec)
            print(spec, json.dumps(v), bad)
    elif cmd == 'plan':
        for sz in argv[2].split(','):
            sz = r3_size(sz)
            sm_hook(sz)
            for s in _range(argv[3]):
                t = time.time()
                o = run_plan(sz, s)
                print(sz, s, o['island_type'], 'candidates', o.get('a1_candidates'), 'fail', o.get('gate_fail'),
                      o.get('a1_preview'), round(time.time()-t, 1), 's', flush=True)
    elif cmd == 'generate':
        r = generate(argv[2], int(argv[3]))
        print(json.dumps(row(r), default=str))
    elif cmd == 'build':
        jl = [(sz, s) for sz in argv[2].split(',') for s in _range(argv[3])]
        jobs = int(argv[argv.index('--jobs')+1]) if '--jobs' in argv else 2
        led = argv[argv.index('--ledger')+1] if '--ledger' in argv else str(WORK/'batch.jsonl')
        batch(jl, jobs, led)
    elif cmd == 'testworld':
        # debug_testmodus testworld with the A1 islands: karte_r5 looks for XL / L in work/a1 (same build layout)
        install_karte()
        import debug_testmodus as D
        return D.main(['testworld']+argv[2:])
    elif cmd == 'clean':
        keep = argv[argv.index('--keep')+1].split(',') if '--keep' in argv else ()
        clean('--apply' in argv, keep)
    elif cmd == 'sheet':
        import a1_sheet
        a1_sheet.main(argv[2:])
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv)
