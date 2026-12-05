"""F1 checks shared by the XL/L terrain and native export stages."""
import os
from pathlib import Path

import ogdata
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, label, map_coordinates
from scipy.sparse.csgraph import connected_components

import minen_f3
import slots_v2

VERSION = 'f1-export.3-f3.4'
# N4 (report n4-dlc-qualitaet): the F1/F2/F3 export fixes and gate rows also run for the volcanic DLC01 classes
# VM / VS (vulkan_r4) and the continent K (kontinent_r4, terrain = XL pipeline with N4_CLASS=K); limits from the
# six OG DLC01 islands (work/n4/og-dlc.json, same functions).  N4_DLC_OFF=1 = N2 state (XL / L only).
N4_ON = os.environ.get('N4_DLC_OFF', '') != '1'
DLC = ('VM', 'VS', 'K')
N4_VERSION = 'n4.1'
# SM (tester 23.11.): the Latium M and S islands (S = river class SF of karte_r5) run the same F1/F2/F3 export fixes
# and gate rows as XL / L, with the OG values of their class (SM_LIMITS, minen_f3.LIMITS_SM).  SM_A1_OFF=1 = old state.
SM_ON = os.environ.get('SM_A1_OFF', '') != '1'
SM = ('M', 'SF')
SIZES = ('XL', 'L')+(SM if SM_ON else ())+(DLC if N4_ON else ())
MINE_RADIUS = 40
RELIEF_MIN = 8.2
PEAK_MIN = 8.9
FLANK_MAX = 2
# Twelve Latin XL/L reference islands, measured from native splines and RiverGrid.
COAST_MAX = .563113
COAST_LENGTH_MAX = .688538
GREEN_MAX = .33
# N4: OG DLC01 values per class (smallest / largest OG case; og-dlc.json).  VM: medium_01..03, VS: small_01/02,
# K: continental_01.  Mine relief / peak of the 40-tile disc (VS small_02: 7.59 / 8.65 below the Latin 8.2 / 8.9),
# entrance rise (VS: 5 OG mines only -> pooled with the volcanic M islands, 5.10 = medium_02; small_01/02 alone 6.60),
# mine-to-mine gap, flank group (VM 4 = medium_01, K 4, VS 2), coastal river share (VM 0.74 / 0.65
# medium_03; VS: the one OG river is 1.0 coastal = no limit; K like Latin, OG K 0.12 / 0.09).
DLC_LIMITS = {
    'VM': dict(relief=8.97, peak=10.10, rise=5.10, gap=14.31, flank=4, mine_floor=6, coast_len=.736, coast=.649),
    'VS': dict(relief=7.59, peak=8.64, rise=5.10, gap=19.79, flank=2, mine_floor=3, coast_len=1., coast=1.),
    'K': dict(relief=8.2, peak=8.9, rise=4.94, gap=9.92, flank=4, mine_floor=31, coast_len=COAST_LENGTH_MAX,
              coast=COAST_MAX),
}


# SM: OG Latium M (medium_01..08) / S (small_01..07) values, same functions on the native files
# (source/generator-sm/tools/og_sm.py -> results/og-sm.json), smallest / largest OG case per class:
#   M  relief 6.84 / peak 7.34 (medium_01), rise 4.10 (medium_02), gap 8.67 (medium_08), mines 5-9
#   S  relief 8.59 / peak 8.88 / rise 5.18 (small_06), gap 9.06 (small_02), mines 3-5
# Flank group: OG M / S reach 5 on one flank (medium_04 / _05, small_02 = the "Minenwand" the tester rejected on XL / L);
# the generator keeps the tester's group rule of at most 3 adjacent accesses (OG median of both classes = 3).
# Coastal river share: OG M medium_03 / _06 and OG S small_04 run 1.0 along the coast = no limit.
# Mine floor = mine slot objects of the class template (medium_01: 7, small_07: 4; slots_v2.OG_SPAN).
SM_LIMITS = {
    'M': dict(relief=6.83, peak=7.33, rise=4.09, gap=8.66, flank=3, mine_floor=7, coast_len=1., coast=1.),
    'SF': dict(relief=8.59, peak=8.88, rise=5.17, gap=9.05, flank=3, mine_floor=4, coast_len=1., coast=1.),
}
DLC_LIMITS.update(SM_LIMITS if SM_ON else {})


def klass(size):
    return minen_f3.klass(size) if N4_ON else size


def dlc(size, key, default):
    return DLC_LIMITS.get(klass(size), {}).get(key, default)


def waterfalls(size):
    """N4: OG DLC01 springs - K (10 waterfall audio / 58 spray CFGs in E) and VM (medium_01 / _03 spray at or near
    the spring) have waterfalls, the OG VS river (small_01) starts without any: VS springs stay plain."""
    return klass(size) != 'VS'


# N4: fluss_f1 massif test at the OG DLC01 springs (native river splines, higher end; og_springs.py): VM medium_01 /
# medium_03 2 of 2 pass, K continental_01 12 of 18 (the failing 6 are lowland tributaries / lake outlets), VS small_01
# 0 of 1 (its only river starts at the foot of the mountain, bank 4.6 m).  K and VS keep every river (K needs 34 river
# slots on 7 River objects, VS has one river); failing springs are gated by the OG share instead of dropped.
MASSIF_FAIL_SHARE = {'K': 6/18., 'VS': 1.}


def waterfall_misses(size, sources):
    """F1: every spring an OG spring section with waterfall; N4: VS none (OG small_01 has none), K at least one
    (OG K: waterfall / spray at a few of its 18 springs - rivers without a fitting OG section are kept)."""
    if not waterfalls(size):
        return 0
    if klass(size) == 'K':
        return 0 if any(s['waterfall'] for s in sources) else 1
    return sum(not s['waterfall'] for s in sources)


def keep_rivers(size):
    return klass(size) in MASSIF_FAIL_SHARE


def rise_min(size):
    return dlc(size, 'rise', slots_v2.RISE_OG_MIN.get(size))


def gap_min(size):
    return dlc(size, 'gap', slots_v2.GAP_OG_MIN.get(size))


def mine_floor(size):
    return dlc(size, 'mine_floor', slots_v2.OG_SPAN[size]['mine'][0] if size in slots_v2.OG_SPAN else 0)


def mine_geometry(hc, area, mines, size=None):
    """Relief at each entrance and the adjacency of entrances on one massif side."""
    from konstrukt_a1 import _f1_links

    positions = np.asarray(mines, float).reshape(-1, 3)
    if not len(positions):
        return [], np.zeros((0, 0)), np.zeros((0, 0), bool)
    m = positions[:, [0, 2]]
    dist = np.linalg.norm(m[:, None] - m[None, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    mountain, _ = label((area == 1) & (hc > 0))
    dm, (mz, mx) = edt(mountain == 0, return_indices=True)
    gz, gx = np.gradient(gaussian_filter(hc, 6.))
    off = np.arange(-MINE_RADIUS, MINE_RADIUS+1)
    dz, dx = np.meshgrid(off, off, indexing='ij')
    disc = np.hypot(dz, dx) <= MINE_RADIUS
    dz, dx = dz[disc], dx[disc]
    values, faces, groups = [], [], []
    # F3: the mine's OWN mountain (merge-tree body uphill of the slot), not the biggest relief in the disc
    tree = minen_f3.MergeTree(hc) if minen_f3.ON else None
    for i, (x, y, z) in enumerate(positions):
        zi, xi = np.clip([int(z), int(x)], 0, hc.shape[0]-1)
        zz, xx = zi+dz, xi+dx
        valid = (zz >= 0) & (xx >= 0) & (zz < hc.shape[0]) & (xx < hc.shape[1])
        win = hc[zz[valid], xx[valid]]
        dry = win[win > 0]
        peak = float(win.max())
        relief = peak-float(np.percentile(dry, 10)) if len(dry) else 0.
        group = int(mountain[mz[zi, xi], mx[zi, xi]])
        values.append(dict(peak=peak, relief=relief, rise=peak-float(y), mountain=bool(group > 0 and dm[zi, xi] <= 14)))
        if tree is not None:
            b = tree.body(x, y, z)
            values[-1].update(body_prom=b['prom'], body_height=b['height'], body_area=b['area'],
                              own=minen_f3.body_ok(b, minen_f3.limits(size)))
        faces.append(np.arctan2(-gz[zi, xi], -gx[zi, xi]))
        groups.append(group or -i-1)
    return values, dist, _f1_links(m, faces, groups)


def mine_ok(v, rise_min, size=None):
    return (v['mountain'] and v['relief'] >= dlc(size, 'relief', RELIEF_MIN) and v['peak'] >= dlc(size, 'peak', PEAK_MIN)
            and v['rise'] >= rise_min
            and v.get('own', True) and v.get('width', minen_f3.LIMITS['width']) >= minen_f3.LIMITS['width'])


def slot_access(gh, area, river, slots):
    """F3: access width per slot (minen_f3.access); [] when F3 is off."""
    if not minen_f3.ON or not len(slots):
        return [minen_f3.LIMITS['width']]*len(slots)
    n = area.shape[0]
    hc = gh[1::2, 1::2][:n, :n]
    return minen_f3.access(hc, minen_f3.grade_of(gh), np.asarray(area), np.asarray(river)[:n, :n], slots)


def mine_rows(hc, area, mines, size, widths=None):
    values, dist, links = mine_geometry(hc, area, mines, size)
    for v, w in zip(values, widths or []):
        v['width'] = w
    _, flank = connected_components(links, directed=False)
    return dict(mines=len(values), mine_gap=float(dist.min()) if len(values) > 1 else None,
                flank_max=int(np.bincount(flank).max()) if len(values) else 0,
                low_relief=sum(not mine_ok(v, rise_min(size), size) for v in values),
                min_mine_rise=min((v['rise'] for v in values), default=None),
                min_mine_relief=min((v['relief'] for v in values), default=None),
                f3_own_low=sum(not v.get('own', True) for v in values),
                f3_mine_access_low=sum(v.get('width', 9) < 0 for v in values),
                f3_mine_narrow=sum(v.get('width', 9) < minen_f3.LIMITS['width'] for v in values),
                f3_min_body_area=min((v.get('body_area', 0) for v in values), default=None),
                f3_min_body_prom=min((v.get('body_prom', 0) for v in values), default=None))


def prune_mines(out, size):
    """Audit the constructed G1 arrangement. Retain the legacy pruning path for diagnostic builds."""
    import grund_g1
    if grund_g1.POSTFIX or not slots_v2.F1_ON or size not in SIZES or (klass(size) in DLC and not grund_g1.dlc_ground(size)):
        return _prune_mines(out, size)
    sites = out.get('og_slot_sites', [])
    probe = dict(out)
    probe['og_slot_sites'] = list(sites)
    probe['gen3'] = dict(out['gen3'])
    _prune_mines(probe, size)
    placed = sum(s['kind'] == 'mine' for s in sites)
    would = placed-sum(s['kind'] == 'mine' for s in probe['og_slot_sites'])
    out['gen3']['f3'] = probe['gen3'].get('f3')
    out['gen3']['f1_mines'] = dict(placed=placed, retained=placed, removed=0, g1_audit_would_remove=would)
    # G1b: no set_mine_cap(placed, placed) here - that DELETED the cap file the G1 slot pick had just written
    # (drawn 15, placed 14 within the OG span): the parent's slot pre-gate then wanted the full draw again and
    # skipped the build (r1 XL-0001 v0/v1, XL-0008 v0: 'slots: 13 OG river / 14 OG mine sites').  Audit mode
    # removes nothing, so the pick's cap stays exact.


def _prune_mines(out, size):
    """Retain a largest compliant subset of the complete OG windows after shaping."""
    from functools import lru_cache
    import plateau_b3 as B3

    if not slots_v2.F1_ON or size not in SIZES:
        return
    sites = out.get('og_slot_sites', [])
    mines = [s for s in sites if s['kind'] == 'mine']
    # Native gameplay heights are rounded to 1/128 m. Use the same areas the build will encode.
    h = np.rint(out['h']*128)/128
    area = B3.site_patch(out, B3.build_area(h, out['area'], out['river_dist']))
    values, dist, links = mine_geometry(h[1::2, 1::2], area, [s['pos'] for s in mines], size)
    rd = out.get('river_dist')
    n = area.shape[0]
    river = minen_f3.export_river(out, h[1::2, 1::2][:n, :n])     # F3: RiverGrid as the build encodes it
    widths = slot_access(h, area, river, [s['pos'] for s in mines])
    for v, w in zip(values, widths):
        v['width'] = w
    rivers = [s for s in sites if s['kind'] == 'river']
    rw = slot_access(h, area, river, [s['pos'] for s in rivers])
    eligible = tuple(i for i, v in enumerate(values) if mine_ok(v, rise_min(size), size))
    flank_lim = dlc(size, 'flank', FLANK_MAX)

    @lru_cache(None)
    def keep(ids):
        if len(ids) < 2:
            return ids
        subset = np.ix_(ids, ids)
        too_close = np.argwhere(dist[subset] < gap_min(size))
        if len(too_close):
            conflict = too_close[0]
        else:
            # Any connected graph with >2 vertices has a vertex with >=2 neighbors.
            a = links[subset].copy()
            np.fill_diagonal(a, False)
            if flank_lim == FLANK_MAX:
                vertex = np.flatnonzero(a.sum(1) >= FLANK_MAX)
                if not len(vertex):
                    return ids
                v = vertex[0]
                conflict = [v, *np.flatnonzero(a[v])[:FLANK_MAX]]
            else:                                   # N4: DLC flank group limit (connected group size)
                _, grp = connected_components(a, directed=False)
                big = np.flatnonzero(np.bincount(grp) > flank_lim)
                if not len(big):
                    return ids
                conflict = list(np.flatnonzero(grp == big[0]))
        return max((keep(ids[:j]+ids[j+1:]) for j in conflict), key=lambda x: (len(x), tuple(-i for i in x)))

    def greedy(ids):
        """N4 (DLC: up to 45 windows on K): drop the most connected entrance until no pair is closer than the OG
        minimum gap and no flank group exceeds the OG maximum (the exact search above is exponential there)."""
        ids = list(ids)
        while len(ids) > 1:
            sub = np.ix_(ids, ids)
            close = dist[sub] < gap_min(size)
            a = links[sub].copy()
            np.fill_diagonal(a, False)
            _, grp = connected_components(a, directed=False)
            big = np.bincount(grp)[grp] > flank_lim
            score = close.sum(1)*100+np.where(big, a.sum(1)+1, 0)
            if not score.any():
                break
            ids.pop(int(np.argmax(score)))
        return tuple(ids)

    selected = greedy(eligible) if klass(size) in DLC else keep(eligible)
    # F3 access: zugang_f3 cut a ramp/gap to every slot below the OG access width; a mine still below it is never
    # kept (mine_ok), so the loop below no longer finds one (kept for F3_OFF-compatible reporting)
    floor = mine_floor(size)
    narrow = sorted((i for i in selected if values[i]['width'] < minen_f3.limits(size)['width']), key=lambda i: values[i]['width'])
    for i in narrow:
        if len(selected) <= floor:
            break
        selected = tuple(j for j in selected if j != i)
    if out.get('a1_mines') and os.environ.get('A1_SIZE') == size:
        from konstrukt_a1 import mine_limits

        # A mandatory relief/flank removal can make a previously well-spread set
        # one-sided. Reduce toward the OG count floor only when that remains true.
        z, x = np.nonzero(h[1::2, 1::2] > 0)
        m = np.asarray([s['pos'] for s in mines]).reshape(-1, 3)[:, [0, 2]]
        d = m-np.array([x.mean()+.5, z.mean()+.5])
        angles = np.arctan2(d[:, 1], d[:, 0])
        unit = np.column_stack([np.cos(angles), np.sin(angles)])
        limit = mine_limits(size)['mine_resultant'][1]
        floor = slots_v2.OG_SPAN[size]['mine'][0]

        def resultant(ids):
            return round(float(np.linalg.norm(unit[list(ids)].mean(axis=0))), 3)

        while len(selected) > floor and resultant(selected) > limit:
            better = min((selected[:i]+selected[i+1:] for i in range(len(selected))), key=resultant)
            if resultant(better) >= resultant(selected):
                break
            selected = better
    # N4: DLC = fixed template slot count (VM 6 / VS 3 / K 31): the F3 reserve windows are trimmed back to it below
    wanted = dict(mine=mine_floor(size)) if klass(size) in DLC else slots_v2.draw(size, out['gen3']['seed'])
    if klass(size) == 'K':
        wanted = None                 # N4: K keeps every compliant window, kontinent_r4.n4_order_mines picks the 31
    if minen_f3.ON and wanted:
        # F3 reserve windows (konstrukt_a1.F3_MINE_RESERVE): back to the drawn count, the most even spread kept
        z, x = np.nonzero(h[1::2, 1::2] > 0)
        m = np.asarray([s['pos'] for s in mines]).reshape(-1, 3)[:, [0, 2]]
        d = m-np.array([x.mean()+.5, z.mean()+.5])
        unit = np.column_stack([np.cos(np.arctan2(d[:, 1], d[:, 0])), np.sin(np.arctan2(d[:, 1], d[:, 0]))])
        while len(selected) > wanted['mine']:
            selected = min((selected[:i]+selected[i+1:] for i in range(len(selected))),
                           key=lambda ids: float(np.linalg.norm(unit[list(ids)].mean(axis=0))))
    retained = {id(mines[i]) for i in selected}
    out['og_slot_sites'] = [s for s in sites if s['kind'] != 'mine' or id(s) in retained]
    slots_v2.set_mine_cap(wanted['mine'] if wanted else len(mines), len(retained))
    out['gen3']['f1_mines'] = dict(placed=len(mines), retained=len(retained), removed=len(mines)-len(retained))
    out['gen3']['f3'] = dict(version=minen_f3.VERSION, on=minen_f3.ON,
                             own_low=sum(not v.get('own', True) for v in values),
                             mine_access_low=sum(v['width'] < 0 for v in values),
                             mine_narrow=sum(v['width'] < minen_f3.LIMITS['width'] for v in values),
                             mine_narrow_kept=sum(values[i]['width'] < minen_f3.LIMITS['width'] for i in selected),
                             river_access_low=sum(w < minen_f3.LIMITS['width'] for w in rw),
                             river_widths=list(rw))


def coast_fields(hc, river):
    water, _ = label((hc <= 0) & ~river)
    edges = np.unique(np.r_[water[0], water[-1], water[:, 0], water[:, -1]])
    sea = np.isin(water, edges[edges > 0])
    dsea = edt(~sea)
    mouth = river & (dsea <= 3)
    dm = edt(~mouth) if mouth.any() else np.full(river.shape, np.inf)
    return dsea, dm


def coastal_share(hc, river, lines):
    """40-tile coastal band, excluding the last 35 tiles near a sea mouth."""
    dsea, dm = coast_fields(hc, river)
    total = coast = 0.
    for path in lines:
        length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        points = (path[1:, :2]+path[:-1, :2])*.5
        coords = (points[:, ::-1]-.5).T
        inland = map_coordinates(dm, coords, order=0, mode='nearest') > 35
        near = map_coordinates(dsea, coords, order=1, mode='nearest') <= 40
        total += length[inland].sum()
        coast += length[inland & near].sum()
    keep = river & (dm > 35)
    cells = float((keep & (dsea <= 40)).sum()/max(keep.sum(), 1))
    return float(coast/total) if total else 0., cells


def compatible(result, size):
    import muendung_g2
    if klass(size) in muendung_g2.SIZES:
        settings = muendung_g2.settings()
        active = settings['springs'] or settings['mouths']
        if (active or 'g2' in result) and result.get('g2') != settings:
            return False
    if size not in SIZES:
        return True
    if size == 'K':                      # N4: continent series.json carries the kontinent_r4 version (k5.2 = N4 rows)
        return not N4_ON or result.get('version') == 'k5.2' or result.get('n4') == N4_VERSION
    import fluss_f1
    import quelle_f1
    import waende_f1

    current = result.get('f1') or {}
    settings = dict(mines=slots_v2.F1_ON, rivers=fluss_f1.ON and quelle_f1.ON, walls=waende_f1.ON)
    terrain = result.get('terrain') or {}
    return (current.get('version') == VERSION and current.get('settings') == settings
            and (not settings['rivers'] or (
                (terrain.get('f1_sources') or {}).get('version') == fluss_f1.VERSION
                and (terrain.get('f1_waterfall') or {}).get('version') == quelle_f1.VERSION))
            and (not settings['walls'] or (terrain.get('f1_walls') or {}).get('version') == waende_f1.VERSION))


def apply_gate(result, size, a7m, terrain, game, gh, area, river):
    """Read sources, river raster, mine entrances and material coverage from the shipped assets."""
    import muendung_g2
    muendung_g2.export_gate(result, klass(size), game, terrain)
    if size not in SIZES:
        return result
    import fluss_f1
    import quelle_f1
    import waende_f1
    from native_io import db
    from plateau_b3 import MINE_GUIDS, _slots
    from slots_v112 import _river_lines

    hc = gh[1::2, 1::2]
    vals = dict(version=VERSION, settings=dict(mines=slots_v2.F1_ON, rivers=fluss_f1.ON and quelle_f1.ON,
                                               walls=waende_f1.ON))
    checks = {}
    if slots_v2.F1_ON:
        meta = db.parse(Path(a7m).with_suffix('.a7minfo').read_bytes())
        mines = [pos for guid, pos in _slots(meta) if guid in MINE_GUIDS]
        widths = slot_access(gh, area, river, mines)
        measured = mine_rows(hc, area, mines, size, widths)
        from slots_v112 import RIVER_G
        rw = slot_access(gh, area, river, [pos for guid, pos in _slots(meta) if guid in RIVER_G])
        measured.update(f3_version=minen_f3.VERSION, f3_river_widths=list(rw),
                        f3_river_access_low=sum(w < minen_f3.LIMITS['width'] for w in rw))
        vals.update(measured)
        checks.update(f1_mine_count=(measured['mines'], '>=', mine_floor(size)),
                      f1_mine_gap=(measured['mine_gap'], '>=', gap_min(size)),
                      f1_mine_flanks=(measured['flank_max'], '<=', dlc(size, 'flank', FLANK_MAX)),
                      f1_mine_relief=(measured['low_relief'], '<=', 0))
        if minen_f3.ON:
            checks.update(f3_mine_own_body=(measured['f3_own_low'], '<=', 0),
                          f3_mine_access=(measured['f3_mine_narrow'], '<=', 0),
                          f3_river_access=(measured['f3_river_access_low'], '<=', 0))
    if fluss_f1.ON and quelle_f1.ON:
        lines = _river_lines(game)
        sources = quelle_f1.export_sources(game, hc, lines, terrain)
        system_max, orphan_systems = quelle_f1.river_systems(lines, river)
        length, cells = coastal_share(hc, river, lines)
        vals.update(sources=sources, max_sources_per_system=system_max, orphan_systems=orphan_systems,
                    coastal_length_share=length, coastal_cell_share=cells)
        massif_fail = sum(not s['massif'] for s in sources)
        massif_lim = int(MASSIF_FAIL_SHARE.get(klass(size), 0.)*len(sources)+1e-9)
        checks.update(f1_massif_sources=(massif_fail, '<=', massif_lim),
                      f1_og_waterfalls=(waterfall_misses(size, sources), '<=', 0),
                      f1_one_source_per_system=(system_max, '<=', 1),
                      f1_raster_system_sources=(orphan_systems, '<=', 0),
                      f1_coastal_length=(length, '<=', dlc(size, 'coast_len', COAST_LENGTH_MAX)),
                      f1_coastal_cells=(cells, '<=', dlc(size, 'coast', COAST_MAX)))
    if waende_f1.ON:
        walls = waende_f1.measure_export(a7m, gh)
        vals['walls'] = walls
        checks.update(f1_steep_green=(walls['green_steep15_per1000'], '<=', GREEN_MAX),
                      f1_steep_nonrock=(walls['steep_nonrock_tiles'], '<=', 0))
    result['f1'] = vals
    for name, (value, op, limit) in checks.items():
        ok = value is not None and (value <= limit if op == '<=' else value >= limit)
        result['gates'][name] = dict(value=value, rule=[op, limit], ok=bool(ok))
        if not ok:
            result['failed'].append(name)
    result['passed'] = result['passed'] and not result['failed']
    return result

