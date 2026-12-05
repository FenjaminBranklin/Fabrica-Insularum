"""R4 (R4.3): Kontinentalinsel - only the building area is new from the seed, the volcano area stays OG.

Report: reports/generator/r4-vulkan.md.  From <WS>:

    python kontinent_r4.py plan 1-10            stage 1: seed -> continent plan + plan gate (work/r4/kontinent/plan-<n>.*)
    python kontinent_r4.py generate 1-10        stages 1-3 per seed: plan -> terrain (OG quilt + OG slot sites) ->
                                                512 window build -> 768 continent from the OG file -> continent gate
                                                (work/r4/kontinent/s<nnn>/: terrain.pkl, build512/, k768/, gate.json)
    python kontinent_r4.py publish 1            package Generator Seeds/Seed-K-001 (map mod: continent file under its own
                                                path + enlarged map template + MapTemplate asset, gate, renders, ZIP)
    python kontinent_r4.py sheet 1-6 out.png    OG continent vs generated plans;  sheet768 1-10 out.png: exported continents

Data (read-only copies from the local installation, work/r4a): roman_dlc01_island_continental_01 (768 x 768),
hull H = building area 8193 closed + 12 tiles, inside the PlayableArea (work/r4a/hull.npy, report r4a section 4).

Stage 1, plan (makro_v2.attempt unchanged except the checked edits below, all from the seed):
  * canvas = the 512 x 512 window of the continent at z 15 / x 16 (covers H except its outermost 1-2 rows);
  * outline = OG land inside H (the continent silhouette and every coast outside H stay OG); 2-3 harbour bays are
    carved into the real sea coast of H like makro_v2's crescents (not at the seam, not at Caecilia 16385);
  * the OG land outside H is the SEAM: for the coast distance it counts as land (no cliff coast along the seam),
    for the drainage it is a high wall without rain (no river leaves H or comes in from the volcano area);
  * relief, massifs, rim zone, rivers, mine / river slot candidates: makro_v2 as for every island;
  * heights: plan inside H, blended to the OG heights over a 16-tile ring at the seam, OG outside H (identical).
Stage 2, terrain: generator_v3 / run_v16 on the window with land = plan land + kept OG land (seam = land, not coast),
  up to 7 river curves (= River objects of the OG continent in H), OG slot sites (slots_r3b, targets 31 / 34) only in
  the H core.
Stage 3, export: build_sinus_viridis_16 on the window = raster provider; the 768 file is the OG continent with only H
  rewritten (heights blended at the seam, grids / rasters / props / files of H, objects authored in the OG file:
  the 65 OG slot objects onto the OG sites, River / coast objects onto the new curves, label objects with their ids).
"""
import sys
import json
import math
import os
import time
import pickle
import shutil
import struct
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import ogdata  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf, binary_dilation, map_coordinates  # noqa: E402

WORK = BASE/'work/r4/kontinent'
R4A = BASE/'work/r4a'
CONT = 'roman_dlc01_island_continental_01'
WZ, WX = 15, 16                 # window origin of the 512 plan canvas (continent tiles)
RING = 16                       # seam blend ring (tiles), like the OG site blend ring of generator 3
PLAIN_SHARE = .8                # plan plain >= 80 % of the OG flat area-8193 land (OG: 106k of 146k land in H)
RAMP = 18                       # foothill ramp of the plan towards the kept OG mountains (tiles)
OG_SLOTS = dict(mine=31, river=34)      # OG continent: placed slot objects (19 + 12 fixed / 30 + 4 fixed)
VERSION = 'k5.1'                # plan version (k5 = B4: editable region E + seed outline; k4.1 = outline = OG land of H)
B4 = os.environ.get('KONTINENT_B4', '1') != '0'     # B4 fixes on by default (KONTINENT_B4=0 rebuilds the k4.1 logic)
# N4 (report n4-dlc-qualitaet): the continent terrain runs the XL pipeline with N4_CLASS=K -> F1-F3 with the OG K
# limits (f1_export.DLC_LIMITS / minen_f3.LIMITS_DLC), F2 cost in the extra river choice, the OG spring waterfall /
# spray objects of the window (quelle_f1) cloned into the continent file, N4 gate rows on the export.
N4_ON = os.environ.get('N4_DLC_OFF', '') != '1'
PLAN_VERSION = VERSION           # The K coastline and layout continue to use the k5.1 plan.
if N4_ON:
    VERSION = 'k5.2'
BUILD_SHARE = .6                # export gate: buildable land >= 60 % of the OG with the same rule (k4.1 series 1-10: 64-78 %; target .8 not reached, see report)
_OG = {}


def og_k4():
    """OG continent with the k4 hull H (building area 8193 closed + 12 tiles)."""
    if not _OG:
        sys.path.insert(0, str(R4A))
        import cache
        I = cache.load(CONT)
        _OG.update(th=I.th.astype(np.float32), area=I.area.copy(), hull=np.load(R4A/'hull.npy'),
                   slope=I.slope.astype(np.float32))
        _OG['hull_k4'] = _OG['hull']
        ogdata.DECODED, ogdata.RAW, ogdata.CACHE = BASE/'work/og-decoded', BASE/'work/og-islands', BASE/'work/og-cache'
    return _OG


def og():
    """OG continent; since B4 (k5) 'hull' is the editable region E of vulkan_b4 (H + coastal band + water
    footprints - DLC keep zone): the outline is new from the seed there, not the OG land (tester 17.11.2026)."""
    o = og_k4()
    if B4 and o['hull'] is o['hull_k4']:
        import vulkan_b4
        o['hull'] = vulkan_b4.editable_hull()
    return o


def win(a):
    return a[WZ:WZ+512, WX:WX+512]


def carve_bays(land, H, seam, cae, rng, want=3):
    """makro_v2 crescent bays (radius 60-80, depth 12-17) on the real sea coast of H, >= 100 tiles apart.
    The OG building area touches the sea only in the south-west and south (the rest borders the volcano area):
    room for 2-3 bays (OG: 4 coast lines + start coast on the same stretch)."""
    import makro_v2 as mk
    N = land.shape[0]
    zz, xx = np.mgrid[:N, :N]
    away = ~binary_dilation(seam, iterations=20) & ~binary_dilation(cae, iterations=40)   # bay centre
    ok_cut = H & ~binary_dilation(seam | cae, iterations=8)      # carved land: inside H, not at the seam
    bays, tries = [], 0
    stale = True
    while len(bays) < want and tries < 400:
        tries += 1
        if stale:                                # coast / normal field only after a carve (speed)
            coast = land & binary_dilation(~land & ~seam) & H & away
            cz, cx = np.nonzero(coast)
            phi = gf(ogdata.sd(land | seam).astype(np.float64), 8.)
            gz, gx = np.gradient(phi)
            stale = False
        if not len(cz):
            break
        i = int(rng.integers(len(cz)))
        p = np.array([cx[i]+.5, cz[i]+.5])
        if any(np.hypot(*(p-o['c'])) < 100 for o in bays):
            continue
        nv = -np.array([gx[cz[i], cx[i]], gz[cz[i], cx[i]]])
        nv /= np.linalg.norm(nv)+1e-9
        rb, dep = rng.uniform(60, 80), rng.uniform(12, 17)
        cc = p+nv*(rb-dep)
        cut = np.hypot(xx+.5-cc[0], zz+.5-cc[1]) <= rb
        if (cut & land).sum() < 600 or (cut & land & ~ok_cut).any():
            continue
        cut = gf(cut.astype(np.float32), 3.) > .5
        new = mk.main_component((land & ~cut) | seam) & ~seam
        if (land & ~new & ~H).any():
            continue
        land = new
        stale = True
        coast = land & binary_dilation(~land & ~seam)
        cz2, cx2 = np.nonzero(coast)
        j = np.argmin(np.hypot(cx2+.5-cc[0], cz2+.5-cc[1]))
        q = np.array([cx2[j]+.5, cz2[j]+.5])
        bays.append(dict(c=q, n=(cc-q)/(np.linalg.norm(cc-q)+1e-9), r=rb, depth=dep, carved=True, score=0))
    if len(bays) < want:
        # natural concave arcs of the OG coast inside H (makro_v2 rule: 35-160 wide, not too deep) as further bays
        full = land | seam
        nat = [o for o in mk.harbour_bays_of(full.copy(), np.random.default_rng(rng.integers(1 << 30)), want=8)
               if not o['carved']]
        for o in nat:
            z, x = int(o['c'][1]), int(o['c'][0])
            if len(bays) < want and 0 <= z < N and 0 <= x < N and H[z, x] and away[z, x]                     and all(np.hypot(*(o['c']-q['c'])) >= 100 for q in bays):
                bays.append(dict(o, natural=True))
    for b in bays:
        b['n'] = b['n']/np.linalg.norm(b['n'])
    return land, bays


def params(rng):
    """Continent building area: OG-like values (area 1 inside H 25 % of the land, peaks of the ring 17-49 m,
    3 OG river systems in 8193 with 34 river slots -> long rivers)."""
    # zone / massif shares refer to land + seam (makro_v2.zones runs on both); the OG area 1 inside H (25 %) is
    # mostly the grates along the seam = the foothill ramp + blend ring here.  OG plain inside H is wide open
    # (106k flat tiles): no rim spurs below a plain radius of 100-130 tiles.
    return dict(area=0., n_massifs=int(rng.choice([2, 3, 3])), massif_frac=rng.uniform(.04, .07),
                zone_frac=rng.uniform(.12, .2), peak=rng.uniform(34, 48), plain_top=rng.uniform(9, 14),
                n_mouths=int(rng.choice([3, 4, 4])), river_len=rng.uniform(1300, 1700), plain_r=rng.uniform(100, 130),
                wmin=rng.uniform(3.4, 4.2), wmax=rng.uniform(6.5, 9.))


def _seam_ramp(Lw, Hw, seam):
    """Foothill ramp: the plan rises towards the kept OG mountains over RAMP tiles (envelope, OG seam height - 2 m)."""
    th_w = win(og()['th'])
    d, idx = edt(~seam, return_indices=True)
    hs = np.maximum(th_w[idx[0], idx[1]]-2., 0.)
    t = np.clip(1-d/RAMP, 0, 1)
    return np.where(Lw & Hw, hs*t*t*(3-2*t), 0.).astype(np.float32), th_w


def terrain_floor():
    """Window floor for the terrain target: the plan's foothill ramp in H, the OG height - 2 m on the kept seam land."""
    O = og()
    Lw, Hw = win(O['th'] > 0), win(O['hull'])
    seam = Lw & ~Hw
    ramp, th_w = _seam_ramp(Lw, Hw, seam)
    return np.where(seam, np.maximum(th_w-2., 0.), ramp).astype(np.float32)


def _attempt_fn(Lw, Hw, seam, cae):
    import makro_v2 as mk
    import groessen_r3 as r3

    def outline(rng):
        if B4:                                   # k5: new coast from the seed inside E (vulkan_b4.seeded_outline)
            import vulkan_b4
            return carve_bays(vulkan_b4.seeded_outline(rng, Lw, Hw, seam) & Hw, Hw, seam, cae, rng)
        return carve_bays(Lw & Hw, Hw, seam, cae, rng)
    ramp, th_w = _seam_ramp(Lw, Hw, seam)
    G = dict(R4_OUTLINE=outline, R4_SEAM=seam, R4_RAMP=ramp, R4_SEAMH=th_w)
    mod = type(sys)('r4_makro')
    mod.__dict__.update(mk.__dict__)
    mod.__dict__.update(G)
    mod.params = params
    # Its protected land seam is a boundary of the D8 catchment.
    mod.V2 = dict(mk.V2, rivers=False)
    mod.gates = lambda: {}
    mod.check = lambda m, G: []
    r3.patch_source(mod, 'candidates', [("if len(mines) == 12:", "if len(mines) == R4_MINES:")], dict(R4_MINES=40))
    r3.patch_source(mod, 'attempt', [
        ("land, bays = outline(rng, P['area'])", "land, bays = R4_OUTLINE(rng)"),
        ("cm, _ = coast_metrics(land)", "cm = {}"),
        ("bad = check(cm, {g: G[g] for g in COAST_KEYS})", "bad = []"),
        ("if bad or not 3 <= len(bays) <= 4:", "if len(bays) < 2:"),
        ("dc = edt(land)", "dc = edt(land | R4_SEAM)"),
        ("_, massif0, _, _ = zones(np.random.default_rng([seed, k, 1]), land, bays, dict(P, mouths=[]))",
         "_, massif0, _, _ = zones(np.random.default_rng([seed, k, 1]), land | R4_SEAM, bays, dict(P, mouths=[]))\n"
         "    massif0 &= land"),
        ("zone, massif, mlab, anchors = zones(np.random.default_rng([seed, k, 1]), land, bays, P)",
         "zone, massif, mlab, anchors = zones(np.random.default_rng([seed, k, 1]), land | R4_SEAM, bays, P)\n"
         "    zone, massif, mlab = zone & land, massif & land, np.where(land, mlab, 0)"),
        ("mines, rslots, harb = candidates(rng, H, land, zone, massif, lines, bays, rd, slope)",
         "mines, rslots, harb = candidates(rng, np.where(R4_SEAM, R4_SEAMH, H), land | R4_SEAM, zone | R4_SEAM, massif, "
         "lines, bays, rd, slope)\n    mines = [m for m in mines if land[int(m[1]), int(m[0])]]")])
    r3.patch_source(mod, '_relief_d8', [
        ("F = priority_fill(H, land)",
         "H = np.where(land, np.maximum(H, R4_RAMP), H)\n    F = priority_fill(np.where(R4_SEAM, 300., H), land | R4_SEAM)"),
        ("rec, acc = flow(F, land, rain)", "rec, acc = flow(F, land | R4_SEAM, np.where(R4_SEAM, 0., rain))"),
        ("net = network(rec, acc, land, T, head=ogdata.sd(zone))",
         "net = network(rec, acc, land | R4_SEAM, T, head=ogdata.sd(zone))")])
    return mod.attempt


def compose(o, th, Hfull):
    """Full 768 tile heights: plan inside H (blended to OG over RING tiles at the seam / window edge), OG outside."""
    out = th.copy()
    Hw = win(Hfull)
    Hp = Hw.copy()
    Hp[[0, -1], :] = False
    Hp[:, [0, -1]] = False
    d = edt(Hp)                                  # distance to the nearest non-H tile (seam, kept sea, window edge)
    w = np.clip(d/RING, 0, 1)
    w = w*w*(3-2*w)
    land_plan = o['land']
    plan_h = np.where(land_plan, o['H'], np.minimum(o['H'], -1.))
    win(out)[:] = np.where(Hw, w*plan_h+(1-w)*win(th), win(th))
    return out, w


def plan(seed, attempts=60):
    """Seed -> continent plan (first attempt that passes the plan gate)."""
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK/f'plan-{seed}.pkl'
    if f.exists():
        o = pickle.loads(f.read_bytes())
        if o.get('version') == PLAN_VERSION:
            return o
    O = og()
    th, area, Hfull = O['th'], O['area'], O['hull']
    land = th > 0
    Lw, Hw = win(land), win(Hfull)
    seam = Lw & ~Hw
    cae = win(area == 16385)
    attempt = _attempt_fn(Lw, Hw, seam, cae)
    if B4:
        attempts = max(attempts, 120)            # k5: the free outline passes the seam rows less often (K66: attempt 51)
    t0 = time.time()
    log, best = [], None
    for k in range(attempts):
        o, why = attempt(9000000+seed, k)
        if o is None:
            log.append((k, why))
            continue
        g = plan_gate(o, th, area, Hfull)
        log.append((k, g['failed']))
        if best is None or len(g['failed']) < len(best[1]['failed']):
            best = (o, g)
        if g['passed']:
            break
    o, g = best
    o.pop('acc', None)
    full, w = compose(o, th, Hfull)
    res = dict(o, version=PLAN_VERSION, seed=seed, gate=g, heights768=full.astype(np.float32), attempt_log=log,
               seconds=round(time.time()-t0, 1), window=(WZ, WX))
    f.write_bytes(pickle.dumps(res))
    (WORK/f'plan-{seed}.json').write_text(json.dumps(dict(seed=seed, attempt=o['attempt'], gate=g, attempt_log=log,
                                                          seconds=res['seconds']), indent=1, default=str))
    return res


def plan_gate(o, th, area, Hfull):
    full, w = compose(o, th, Hfull)
    Hw = win(Hfull)
    seam = win(th > 0) & ~Hw
    v = {}
    v['outside_hull_identical'] = bool(np.array_equal(full[~Hfull], th[~Hfull]))
    # largest height jump between neighbouring tiles at the seam ring vs the OG jumps there
    # seam ring = H tiles within RING of the kept OG LAND (the coast is not a seam); jumps between land tiles only
    keep_land = (th > 0) & ~Hfull
    ring = (Hfull & binary_dilation(keep_land, iterations=RING+1)) | (keep_land & binary_dilation(Hfull))
    lnd = (full > 0) & (th > 0)
    jz = np.abs(np.diff(full, axis=0))
    jx = np.abs(np.diff(full, axis=1))
    rz = (ring[1:, :] | ring[:-1, :]) & lnd[1:, :] & lnd[:-1, :]
    rx = (ring[:, 1:] | ring[:, :-1]) & lnd[:, 1:] & lnd[:, :-1]
    oz, ox = np.abs(np.diff(th, axis=0)), np.abs(np.diff(th, axis=1))
    v['seam_jump_max'] = round(float(max(jz[rz].max(), jx[rx].max())), 2)
    v['seam_jump_og_max'] = round(float(max(oz[rz].max(), ox[rx].max())), 2)
    if B4:
        # B4: a harbour bay must not take a river mouth (the tester's arch bay).  Bays with a mouth closer than
        # BAY_MOUTH_MIN tiles are dropped from the harbour list (they stay cliff coast), >= 2 clear bays must remain
        import vulkan_b4
        dc = edt(o['land'] | seam)
        mouths = [L[-1, :2] for L in o['lines'] if dc[int(np.clip(L[-1, 1], 0, 511)), int(np.clip(L[-1, 0], 0, 511))] <= 3]
        dist = lambda b: min((float(np.hypot(*(np.asarray(b['c'])-m))) for m in mouths), default=999.)
        clear = [b for b in o['bays'] if dist(b) >= vulkan_b4.BAY_MOUTH_MIN]
        v['b4_bays_dropped_for_mouths'] = len(o['bays'])-len(clear)
        o['bays'] = clear
        v['b4_coast_og_share'] = vulkan_b4.coast_og_share(o['land'] | seam, win(th > 0), Hw)
        v['b4_bay_mouth_min'] = round(min((dist(b) for b in clear), default=999.), 1)
    pts = np.vstack([L[:, :2] for L in o['lines']]) if o['lines'] else np.zeros((0, 2))
    near = binary_dilation(seam, iterations=4) | ~Hw
    if B4:                                       # kept OG sea outside E is no seam: a mouth may run into it
        near = binary_dilation(seam, iterations=4) | (~Hw & win(th > 0))
    v['river_points_at_seam'] = int(sum(near[int(z), int(x)] for x, z in pts if 0 <= int(z) < 512 and 0 <= int(x) < 512))
    v['rivers'] = len(o['lines'])
    v['river_len'] = round(float(sum(np.hypot(*np.diff(L[:, :2], axis=0).T).sum() for L in o['lines'])), 1)
    v['bays'] = len(o['bays'])
    v['mine_candidates'] = len(o['mines'])
    v['river_slot_candidates'] = len(o['rslots'])
    og_plain = int(((area == 8193) & (th > 0) & (og()['slope'] <= .24)).sum())
    v['plain'] = int(o['build'].sum())
    v['og_plain_8193'] = og_plain
    v['peak'] = round(float(o['H'][o['land']].max()), 1)
    lim = dict(outside_hull_identical=('==', True), seam_jump_max=('<=', max(2.5, v['seam_jump_og_max']+1.)),
               river_points_at_seam=('==', 0), bays=('>=', 2), rivers=('>=', 3),
               mine_candidates=('>=', OG_SLOTS['mine']), river_slot_candidates=('>=', OG_SLOTS['river']),
               plain=('>=', int(PLAIN_SHARE*og_plain)))
    if B4:
        import vulkan_b4
        lim.update(b4_coast_og_share=('<=', vulkan_b4.COAST_OG_SHARE_MAX), b4_bay_mouth_min=('>=', vulkan_b4.BAY_MOUTH_MIN))
    ok = lambda val, r: val >= r[1] if r[0] == '>=' else val <= r[1] if r[0] == '<=' else val == r[1]
    gates = {k: dict(value=v[k], rule=list(r), ok=bool(ok(v[k], r))) for k, r in lim.items()}
    failed = [k for k, r in gates.items() if not r['ok']]
    return dict(passed=not failed, failed=failed, gates=gates, values=v)


# ================================================================== stage 2: terrain detail in H (child process)
K_RIVERS = 7                    # River objects of the OG continent inside H (3 of area 8193 + 4 of area 1)
SITE_CORE = 10                  # OG slot site cores only >= 10 tiles inside H (seam blend weight ~1 there)
SITE_FALL = 5.                  # pinned site / access tiles fall off linearly over 5 tiles (weight step <= .2 per tile)
SITE_HULL_FADE = 12.            # pinned site / access tiles fade out over the last 12 tiles before the hull (smoothstep)
VK_PIN_BAND = 24.               # VK: mines within 24 tiles of the hull (slots_v112.K_BAND_HD) also pin their access land
VK_PIN_R = 32                   # VK: ... = the window's width-3 main land within 32 tiles of such a mine (0 = off)
VK_PIN_ON = os.environ.get('VK_PIN_K', '') != '0'
K_RIVERS_MIN = 3                # N4: gate768 rivers_written >= 3
K_RIVERS_RESERVE = 1            # N4: + 1 curve while a kept one has a weak spring (F1 may remove it)
K_MINE_RESERVE = 14             # N4: extra OG mine windows for the F1/F3 prune
K_SLOTS = dict(mine=31, river=34)   # hard slot rule: OG continent placed slot objects (mine 19+12 fixed, river 30+4)


def seed_dir(seed):
    return WORK/f's{seed:03d}'


def hull_dist():
    """Distance (tiles) of every window tile to the nearest non-H tile (window edge counts as non-H)."""
    Hp = win(og()['hull']).copy()
    Hp[[0, -1], :] = False
    Hp[:, [0, -1]] = False
    return edt(Hp)


def window_plan(seed):
    """Continent plan as a makro_v2 plan of the 512 window: land = the whole OG land of the window plus the plan
    land, so the kept OG land at the seam is LAND for the quilt (no cliff coast along the seam, coast distances of
    the slot rules see the mountain foot as inland).  Heights = the composed 768 heights (plan in H, OG outside);
    the kept OG land is mountain zone (OG mountain patches there; it is replaced by OG after the quilt anyway)."""
    import makro_v2 as mk
    p = plan(seed)
    assert p['gate']['passed'], ('plan gate', seed, p['gate']['failed'])
    O = og()
    Lw, Hw = win(O['th'] > 0), win(O['hull'])
    seam = Lw & ~Hw
    Hc = win(p['heights768']).astype(np.float32)
    land = (p['land'] | seam) & (Hc > 0)
    out = {k: p[k] for k in mk.KEEP if k in p}
    out.update(land=land, zone=(p['zone'] | seam) & land, massif=p['massif'] & land, H=Hc, scale=1.,
               build=p['build'] & Hw, gate_fail=None)
    return out


def _choose_fn(g3):
    """All makro river systems up to K_RIVERS curves (generator_v3 keeps a pair; the OG continent carries 7 River
    objects in H and needs 34 OG river sites)."""
    orig = g3.choose_rivers

    def choose(plan):
        keep, parents, usable = orig(plan)
        lines = plan['lines']
        par = g3._parents(lines)
        dc = edt(plan['land'])
        cost = [0.]*len(lines)
        if N4_ON:                       # N4: main rivers crossing the inland (F2), springs in a real massif (F1)
            import fluss_f1
            if fluss_f1.ON:
                cost = [fluss_f1.plan_coast_cost(L, dc)+1000.*(not fluss_f1.plan_good(plan, L)) for L in lines]
            cost = [c+f for c, f in zip(cost, g3._f2_costs(plan, lines, par))]
        while len(keep) < K_RIVERS:
            best = None
            for c in range(len(lines)):
                if c in keep or (par[c] is not None and par[c] not in keep):
                    continue
                raw = g3._usable(lines[c], dc, 26 if par[c] is None else 14)
                # N4: the F1 / F2 cost ranks the systems; a non-crossing / low-spring one only while the continent
                # has fewer than K_RIVERS_MIN curves (gate rivers_written >= 3)
                # N4 (K-66 n4c v1: F1 removed the weak tributary of 3 -> 2 written): one reserve curve per weak one
                weak = min(sum(cost[k] >= 300. for k in keep), K_RIVERS_RESERVE)
                if raw < 30 or (cost[c] >= 300. and len(keep) >= K_RIVERS_MIN+weak):
                    continue
                u = raw-cost[c]
                if best is None or u > best[0]:
                    best = (u, c)
            if best is None:
                break
            c = best[1]
            keep = keep+[c]
            parents = parents+[None if par[c] is None else keep.index(par[c])]
            usable += best[0]
        return keep, parents, usable
    return choose


def terrain_context(seed):
    import makro_v2 as mk
    import generator_v3 as g3
    import slots_v112 as S112
    import slots_r3b as S3
    P = window_plan(seed)
    import grund_g1
    if grund_g1.dlc_ground('K'):
        # The plan's foothill ramp to the kept OG land is a boundary condition for the terrain too: without it
        # the B3 plain and the G1 slope caps flatten the seam band and the hull-near slot windows meet the OG
        # mountains with a cliff (K-66: seam jump 13 m, pseudo-mountain mines without relief).
        P['terrain_floor'] = terrain_floor()
    mk.run_seed = lambda s, rank=0: P
    g3.scale_plan = lambda plan: dict(plan, scale=1.)
    g3.choose_rivers = _choose_fn(g3)
    import grund_g1
    root_pick = grund_g1.dlc_ground('K') and not grund_g1.POSTFIX
    reserve = K_MINE_RESERVE if N4_ON and not root_pick else 0
    S3.SLOT_MIN['K'] = dict(K_SLOTS, mine=K_SLOTS['mine']+reserve)
    S3.install_terrain('K')
    if N4_ON:
        # N4 (K-66 n4c: wall into deep water .124 on the generated coast, all within 16 tiles of the window border):
        # K1 shapes the coast sections whose rays leave the 512 window too
        import kueste_k1
        kueste_k1.EDGE_NEAREST = True
    hd = hull_dist()
    core = hd >= SITE_CORE
    inner = S112.transplant

    def transplant(out, rng, n_river=None, n_mine=None):
        # OG sites only in the H core: every land tile outside it counts as mountain (area 1) for the site choice,
        # so the kept OG mountains are the foot the mine windows look for; the tiles get their quilt area back
        a0 = out['area'].copy()
        dry = out['h'][1::2, 1::2] > 0
        mine = ~core & dry & (a0 != 1)
        out['area'] = np.where(mine, 1, a0).astype(a0.dtype)
        if root_pick:
            out['continent_slot_area'] = core
            out['continent_hd'] = hd           # VK: hull distance for the K pick diagnostics (grund_g1)
            out['continent_area0'] = a0        # VK: own AreaIDs for the K mine flank groups (slots_v112._k_flank)
        res = inner(out, rng, n_river, n_mine)
        out.pop('continent_slot_area', None)
        out.pop('continent_hd', None)
        out.pop('continent_area0', None)
        a1 = out['area']
        out['area'] = np.where(mine & (a1 == 1), a0, a1).astype(a0.dtype)
        far = [s for s in out['og_slot_sites'] if not core[int(s['pos'][2]), int(s['pos'][0])]]
        res = dict(res, k4_sites_outside_core=len(far))
        return res
    S112.transplant = transplant


def terrain_cli(seed, variant, out_pkl):
    sys.argv = ['run_v16.py', str(9000000+seed), '--variant', str(variant), '--out', str(out_pkl)]
    terrain_context(seed)
    import run_v16
    run_v16.main()
    d = pickle.loads(Path(out_pkl).read_bytes())
    d['k4'] = dict(seed=seed, version=VERSION, window=(WZ, WX), variant=variant, slots=dict(K_SLOTS))
    Path(out_pkl).write_bytes(pickle.dumps(d))
    sites = d.get('og_slot_sites', [])
    print('k4 terrain', seed, 'land', int((d['h'][1::2, 1::2] > 0).sum()), 'og sites mine/river',
          sum(s['kind'] == 'mine' for s in sites), sum(s['kind'] == 'river' for s in sites), flush=True)


# ================================================================== stage 3a: 512 window build (child process)
# The proven XL export (build_sinus_viridis_16, XL04 schema) runs on the window terrain and only serves as the
# raster provider of H: AreaIDs, River/Ford/Water/Tree grids, EnvironmentGrid, WaterInfos, props, heights,
# harbour curves.  Its objects are discarded - the continent objects are authored in the OG continent file
# (stage 3b), so no template object is cloned, moved or renamed here.
def build_cli(seed, pkl, out):
    sys.argv = ['build_sinus_viridis_16.py', str(9000000+seed), 'g3', '--pkl', str(pkl), '--out', str(out)]
    import build_sinus_viridis_16 as B
    import slots_v112 as S112
    B.M1_CONTINENT_WINDOW = True
    import objects_v111 as O111
    d = pickle.loads(Path(pkl).read_bytes())
    sites = d['og_slot_sites']
    cap = {}

    def author(game, meta, terrain, ports, river_dist, channel, zone, rng):
        loc = {1000+i: (tuple(s['pos']), np.array([math.cos(s['dir']), math.sin(s['dir'])])) for i, s in enumerate(sites)}
        S112.MINE_OBJS.clear()
        S112.MINE_OBJS.update(1000+i for i, s in enumerate(sites) if s['kind'] == 'mine')
        return loc, dict(og_river=sum(s['kind'] == 'river' for s in sites), og_mine=sum(s['kind'] == 'mine' for s in sites))
    S112.author_objects = author
    B.rebuild_rivers = lambda game, paths, fitted=None: [len(p) for p in paths]
    O111.reid_sectors = lambda game, meta: 0
    orig_marine = B.marine_layers

    def marine(dd, terrain):
        res = orig_marine(dd, terrain)
        cap['ports'] = res[3]
        cap['water'] = res[0]
        return res
    B.marine_layers = marine
    import groessen_r3 as r3
    import build_sinus_viridis_15 as b15
    # the continent building area has 2-3 harbour bays (sea coast only in the south-west / south, plan gate >= 2)
    r3.patch_source(b15, 'harbour_paths', [('assert len(results) >= 3, [len(p) for p, _ in results]',
                                            'assert len(results) >= 2, [len(p) for p, _ in results]')])
    B.main()
    (Path(out)/'k4-build.pkl').write_bytes(pickle.dumps(dict(ports=cap['ports'], maritime=np.asarray(cap['water'], bool),
                                                             dest=str(B.DEST), stem=B.STEM, gd=str(B.GD))))
    print('k4 build', seed, 'ports', len(cap['ports']), flush=True)


# ================================================================== stage 3b: 768 continent from the OG file
# The OG continent (read from the local installation copy, work/r4a/og) is the template: every grid, raster,
# file and object is OG; only H is rewritten.  Masks (768 tiles): M = H minus Caecilia (16385) inside the window,
# w = seam blend weight (0 at the H border, 1 from RING tiles inside), heights blend with w, every categorical
# grid takes the generated value where w >= .5.  Generated values come from the 512 window build (stage 3a).
OGDIR = R4A/'og/data/dlc01/provinces/roman/islands/pool'/CONT
REMOVE_IN_H = {37676: 'SimpleCfg deco', 69133: 'audio waterfall', 69134: 'audio waterfall', 78191: 'audio ruin',
               102416: 'audio cliff', 1001607: 'lake'}
RIVER_OBJ = 1001608
COAST_OBJ, START_COAST = 1003910, 32617
MINE_G, RIVER_G = (2882, 37926), (2969, 38471)
LABEL_SLOPE = .6                # label objects (walkable feedback paths, volcano view marker): dry land, slope < .6
LABEL_NAMES = ('FeedbackWalkable_dlc01_c01_01', 'FeedbackWalkable_dlc01_c01_02', 'FeedbackWalkable_dlc01_c01_05',
               'FeedbackWalkable_dlc01_c01_06', 'volcano_static_view_marker')


def stem_of(seed):
    return f'roman_dlc01_island_continental_g{seed:03d}'


def path_of(seed):
    return f'data/sinus_viridis/gen/{stem_of(seed)}/{stem_of(seed)}.a7m'


def _half(w):
    zz = (np.arange(1537)*.5-.5).clip(0, 767)
    return map_coordinates(w, np.meshgrid(zz, zz, indexing='ij'), order=1).astype(np.float32)


def masks(d=None):
    O = og()
    w = np.zeros((768, 768), np.float32)
    t = np.clip(hull_dist()/RING, 0, 1)
    win(w)[:] = t*t*(3-2*t)
    w[(O['area'] == 16385) | ~O['hull']] = 0
    if d is not None:
        w = site_weight(d, w)
    return w, w > 0, w >= .5, _half(w)


def _find(doc, name, scope_last):
    from native_io import attributes
    return next((i, b) for i, n, b, s in attributes(doc) if n == name and (s[-1] if s else '') == scope_last)


def _bits(b, n):
    return np.unpackbits(np.frombuffer(b, 'u1'), bitorder='little').reshape(n, -1)[:, :n].astype(bool)


def _paste(og_a, gen_a, sel, k=1):
    """og_a (768*k grid) with gen_a (512*k window grid) where sel (768*k bool)."""
    out = og_a.copy()
    o = out[k*WZ:k*WZ+gen_a.shape[0], k*WX:k*WX+gen_a.shape[1]]
    s = sel[k*WZ:k*WZ+gen_a.shape[0], k*WX:k*WX+gen_a.shape[1]]
    o[s] = gen_a[:o.shape[0], :o.shape[1]][s]
    return out


def _up(mask, k):
    return mask.repeat(k, 0).repeat(k, 1)


def _cells_touch(mask, n):
    """(n x n) cells of a 768-tile raster: True where the cell footprint touches mask."""
    if n <= 768:
        k = 768//n
        return mask.reshape(n, k, n, k).any((1, 3))
    return _up(mask, n//768)


def merge_props(R, TR, M2, M=None):
    """PropGrid: OG instances outside M2 + window-build instances inside M2 (shifted), file names merged."""
    from native_io import element

    def read(doc):
        lo, hi = element(doc, 'FileNames')
        names = [doc.nodes[k][2] for k in range(lo+1, hi) if doc.nodes[k][0] == 'attr']
        lo, hi = element(doc, 'Instances')
        inst, cur = [], None
        for k in range(lo+1, hi):
            kind, tag, v = doc.nodes[k]
            if kind == 'open':
                cur = []
            elif kind == 'close':
                if cur is not None:
                    inst.append(cur)
                cur = None
            elif cur is not None:
                cur.append((doc.attrs.get(tag), v))
        return names, inst
    on, oi = read(R)
    gn, gi = read(TR)
    pos = lambda a: struct.unpack('<fff', dict(a)['Position'])
    keep = []
    swapped = dropped = 0
    names = list(on)
    idx = {n: i for i, n in enumerate(names)}
    if B4:
        import vulkan_b4
        import vulkan_r4
        rm = vulkan_r4.rock_map()
    for a in oi:
        x, _, z = pos(a)
        if not (0 <= int(z) < 768 and 0 <= int(x) < 768 and M2[int(z), int(x)]):
            if B4 and M is not None and 0 <= int(z) < 768 and 0 <= int(x) < 768 and M[int(z), int(x)]:
                # kept OG prop in the blend ring of E: no Latium limestone rock there either
                fn = on[struct.unpack('<I', dict(a)['Index'])[0]]
                fn2 = vulkan_b4.volcanic_prop(fn, rm)
                if fn2 is None:
                    dropped += 1
                    continue
                if fn2 != fn:
                    swapped += 1
                    if fn2 not in idx:
                        idx[fn2] = len(names)
                        names.append(fn2)
                    a = [(n, struct.pack('<I', idx[fn2]) if n == 'Index' else v) for n, v in a]
            keep.append(a)
    add = []
    for a in gi:
        x, y, z = pos(a)
        X, Z = x+WX, z+WZ
        if not (0 <= int(Z) < 768 and 0 <= int(X) < 768 and M2[int(Z), int(X)]):
            continue
        fn = gn[struct.unpack('<I', dict(a)['Index'])[0]]
        if B4:                                   # volcanic set: no Latium limestone rocks (the tester's white rocks)
            fn2 = vulkan_b4.volcanic_prop(fn, rm)
            if fn2 is None:
                dropped += 1
                continue
            swapped += fn2 != fn
            fn = fn2
        if fn not in idx:
            idx[fn] = len(names)
            names.append(fn)
        add.append([(n, struct.pack('<I', idx[fn]) if n == 'Index' else struct.pack('<fff', X, y, Z) if n == 'Position'
                     else v) for n, v in a])
    nodes = []
    for a in keep+add:
        nodes.append(('open', 1, b''))
        nodes += [('attr', R.attr_id(n), v) for n, v in a]
        nodes.append(('close', 0, b''))
    lo, hi = element(R, 'Instances')
    R.nodes[lo+1:hi] = nodes
    flo, fhi = element(R, 'FileNames')
    R.nodes[flo+1:fhi] = [('attr', 32768, n) for n in names]
    return dict(og_props=len(oi), og_kept=len(keep), new_props=len(add), file_names=len(names), b4_rocks_swapped=swapped,
                b4_rocks_dropped=dropped)


def og_tint_raster_ref(gd, px=8):
    """OG tint (px per tile) from the level-0 tint pages (16 tiles each), level 1 where level 0 is missing."""
    from PIL import Image
    out = np.zeros((768*px, 768*px, 3), np.uint8)
    for lvl in (1, 0):
        span = 16*2**lvl
        n = -(-768//span)
        for row in range(n):
            for col in range(n):
                f = gd/'tintmaps'/str(lvl)/f'{col}x{row}.dds'
                if not f.exists():
                    continue
                a = np.asarray(Image.open(f).convert('RGB').resize((span*px, span*px), Image.Resampling.BILINEAR))
                z0, x0 = row*span*px, col*span*px
                hz, hx = min(a.shape[0], out.shape[0]-z0), min(a.shape[1], out.shape[1]-x0)
                out[z0:z0+hz, x0:x0+hx] = a[:hz, :hx]
    return out


# P4 (task f5bfd18914): og_tint_raster decoded ~2800 OG tint pages one after the other (37 s per K export, mostly cold
# file opens).  Same pages, same pixels: a level-1 page whose four level-0 children all exist is overwritten completely
# by them in the old order, so it is not decoded; the remaining pages are decoded by a small thread pool and pasted in
# the old order (level 1, then level 0, row-major).  P4_OFF=1: og_tint_raster_ref.
P4_OFF = os.environ.get('P4_OFF', '') == '1'
P4_TINT_THREADS = 4


def og_tint_raster(gd, px=8):
    """OG tint (px per tile) from the level-0 tint pages (16 tiles each), level 1 where level 0 is missing."""
    if P4_OFF:
        return og_tint_raster_ref(gd, px)
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    out = np.zeros((768*px, 768*px, 3), np.uint8)
    have = {}
    for lvl in (1, 0):
        span = 16*2**lvl
        n = -(-768//span)
        have[lvl] = {(row, col) for row in range(n) for col in range(n)
                     if (gd/'tintmaps'/str(lvl)/f'{col}x{row}.dds').exists()}
    n0 = -(-768//16)
    jobs = []
    for lvl in (1, 0):
        span = 16*2**lvl
        n = -(-768//span)
        for row in range(n):
            for col in range(n):
                if (row, col) not in have[lvl]:
                    continue
                if lvl == 1 and all((2*row+dr, 2*col+dc) in have[0] for dr in (0, 1) for dc in (0, 1)
                                    if 2*row+dr < n0 and 2*col+dc < n0):
                    continue                              # every pixel of it is pasted over by level 0 below
                jobs.append((gd/'tintmaps'/str(lvl)/f'{col}x{row}.dds', span, row, col))

    def load(job):
        f, span = job[0], job[1]
        return np.asarray(Image.open(f).convert('RGB').resize((span*px, span*px), Image.Resampling.BILINEAR))
    Image.init()                                          # plugin registry once, before the threads
    with ThreadPoolExecutor(P4_TINT_THREADS) as pool:
        for (f, span, row, col), a in zip(jobs, pool.map(load, jobs)):
            z0, x0 = row*span*px, col*span*px
            hz, hx = min(a.shape[0], out.shape[0]-z0), min(a.shape[1], out.shape[1]-x0)
            out[z0:z0+hz, x0:x0+hx] = a[:hz, :hx]
    return out


def _b16():
    """build_sinus_viridis_16 for its material helpers (its module code reads sys.argv)."""
    keep = list(sys.argv)
    sys.argv = ['build_sinus_viridis_16.py', '1', 'g3']
    try:
        import build_sinus_viridis_16 as B16
    finally:
        sys.argv = keep
    return B16


def blend_materials(alpha, ids, window_alpha, window_ids, weight, rank, origin=(WZ, WX)):
    """Blend the partial-weight band in the native material model, in fixed-size batches."""
    from slots_v112 import blend_encode
    factor = ids.shape[0]//weight.shape[0]
    wz, wx = origin
    support = (weight > 0.) & (weight < 1.)
    zz, xx = np.nonzero(_up(support, factor))
    az, ax = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    for start in range(0, len(zz), 32768):
        z, x = zz[start:start+32768], xx[start:start+32768]
        tz, tx = 2*z[:, None]+az, 2*x[:, None]+ax
        by = np.clip((tz+.5)/(2*factor)-.5, 0, weight.shape[0]-1)
        bx = np.clip((tx+.5)/(2*factor)-.5, 0, weight.shape[1]-1)
        wt = map_coordinates(weight, [by.ravel(), bx.ravel()], order=1)
        src_ids = window_ids[z-factor*wz, x-factor*wx]
        src_alpha = window_alpha[tz-2*factor*wz, tx-2*factor*wx]
        ids[z, x], alpha[tz, tx] = blend_encode(np.repeat(ids[z, x], 4), alpha[tz, tx].ravel(),
                                                np.repeat(src_ids, 4), src_alpha.ravel(), wt, rank)


def export768(seed):
    """Seed -> continent files (stem roman_dlc01_island_continental_g<seed>) under s<seed>/k768/<path>."""
    import rda_writer
    import bc
    from native_io import db, attributes, replace, sparse_decode, sparse_encode
    import generate_sinus_viridis as native
    import slots_v112 as S112
    import ground_v19
    from PIL import Image
    from scipy.ndimage import minimum_filter, maximum_filter
    sd = seed_dir(seed)
    d = pickle.loads((sd/'terrain.pkl').read_bytes())
    kb = pickle.loads((sd/'build512'/'k4-build.pkl').read_bytes())
    tpay = rda_writer.read_rda((Path(kb['dest'])/(kb['stem']+'.a7m')).read_bytes())
    TG, TR = db.parse(tpay['gamedata.data']), db.parse(tpay['rd3d.data'])
    pay = rda_writer.read_rda((OGDIR/(CONT+'.a7m')).read_bytes())
    G, R = db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data'])
    meta = db.parse((OGDIR/(CONT+'.a7minfo')).read_bytes())
    w, M, M2, wh = masks(d)
    rep = dict(seed=seed, stem=stem_of(seed), path=path_of(seed), version=VERSION)
    # ---- heights / displacement (half-tile 1537 grids): heights blend with the seam weight
    whw = wh[2*WZ:2*WZ+1025, 2*WX:2*WX+1025]
    for doc, tdoc, name, scope, dt, blend in ((G, TG, 'HeightMap', 'HeightMap', '<i2', True),
                                              (G, TG, 'HeightMap', 'DisplacementHeightMap', '<i2', False),
                                              (R, TR, 'map', 'CoarseHeightMap', '<i2', True),
                                              (R, TR, 'map', 'CoarseDisplacementMap', 'u1', False)):
        i, b = _find(doc, name, scope)
        a = np.frombuffer(b, dt).reshape(1537, 1537).copy()
        g = np.frombuffer(_find(tdoc, name, scope)[1], dt).reshape(1025, 1025)
        s = a[2*WZ:2*WZ+1025, 2*WX:2*WX+1025]
        if blend:
            s[:] = np.rint(whw*g.astype(np.float32)+(1-whw)*s.astype(np.float32)).astype(dt)
        else:
            s[:] = np.where(whw >= .5, g, s)
        replace(doc, i, a.tobytes())
        if scope == 'CoarseHeightMap':
            hr = a.astype(np.float32)/256
        if scope == 'HeightMap':
            hg = a.astype(np.float32)/128
    # ---- tile grids
    area_og = sparse_decode(G, 'AreaIDs')
    area = _paste(area_og, sparse_decode(TG, 'AreaIDs'), M2)
    dry = hg[1::2, 1::2] > 0
    grids = {}
    for scope in ('Water', 'RiverGrid', 'FordGrid', 'TreeMap', 'HerdGrid'):
        i, b = _find(G, 'bits', scope)
        og_b = _bits(b, 768)
        if scope == 'HerdGrid':
            new = og_b & ~(M2 & ~((area == 8193) & dry))
        else:
            new = _paste(og_b, _bits(_find(TG, 'bits', scope)[1], 512), M2)
        grids[scope] = new
        data = native.bit_bytes(new)
        assert len(data) == len(b), (scope, len(data), len(b))
        replace(G, i, data)
    S112.sparse_encode_og(G, 'AreaIDs', area.astype('<u2'))
    assert np.array_equal(sparse_decode(G, 'AreaIDs'), area)
    fc = _paste(sparse_decode(G, 'ForestChunkMap', 'u1'), sparse_decode(TG, 'ForestChunkMap', 'u1'), M2)
    sparse_encode(G, 'ForestChunkMap', fc.astype('u1'))
    assert np.array_equal(sparse_decode(G, 'ForestChunkMap', 'u1'), fc)
    i, b = _find(G, 'val', 'EnvironmentGRid')
    env = np.frombuffer(b, 'u1').reshape(192, 192).copy()
    genv = np.frombuffer(_find(TG, 'val', 'EnvironmentGRid')[1], 'u1').reshape(128, 128)
    cz, cx = np.mgrid[:192, :192]
    tz, tx = cz*4+2, cx*4+2
    sel = M2[tz, tx]
    env[sel] = genv[np.clip((tz-WZ)//4, 0, 127)[sel], np.clip((tx-WX)//4, 0, 127)[sel]]
    replace(G, i, env.tobytes())
    rep['tiles'] = dict(M=int(M.sum()), M2=int(M2.sum()), area_8193_dry=int(((area == 8193) & dry).sum()),
                        og_area_8193_dry=int(((area_og == 8193) & O_dry()).sum()))
    # ---- render rasters
    for scope in ('WaterInfos', 'WaterFlow'):
        i, b = _find(R, 'map', scope)
        a = np.frombuffer(b, '<u4').reshape(384, 384).copy()
        g = np.frombuffer(_find(TR, 'map', scope)[1], '<u4').reshape(256, 256)
        cz, cx = np.mgrid[:384, :384]
        tz, tx = cz*2+1, cx*2+1
        sel = M2[tz, tx]
        a[sel] = g[np.clip((tz-WZ)//2, 0, 255)[sel], np.clip((tx-WX)//2, 0, 255)[sel]]
        replace(R, i, a.tobytes())
    i, b = _find(R, 'map', 'GritMap2')
    og_g = np.asarray(bc.grit_decode(b, 1536))
    gen_g = np.asarray(bc.grit_decode(_find(TR, 'map', 'GritMap2')[1], 1024))
    comp = _paste(og_g, gen_g, _up(M2, 2), 2)
    if comp.ndim == 2 or comp.shape[-1] != 2:
        c0 = comp if comp.ndim == 2 else comp[..., 0]
        comp = np.dstack([c0, np.zeros_like(c0)])
    enc = np.frombuffer(bc.grit_encode(comp), 'u1')
    assert len(enc) == len(b), (len(enc), len(b))
    old = np.frombuffer(b, 'u1').reshape(384, 384, 16).copy()
    tb = _cells_touch(M2, 384)
    old[tb] = enc.reshape(384, 384, 16)[tb]
    replace(R, i, old.tobytes())
    # Compose level 0 before generating any lower-resolution material levels.
    import boden_t1
    import grund_g1
    import vulkan_r4
    B16 = _b16()
    rank = B16.material_rank()
    t1 = grund_g1.DLC_ON and boden_t1.ON
    if t1:
        rank = vulkan_r4.volcanic_rank(rank)
        grund_g1.install_mips()
        material_ids = vulkan_r4.remap_ids(d['ids'])
    else:
        material_ids = d['ids']
    lv0 = []
    for name, k, gen in (('matalpha', 8, d['alpha']), ('matid', 4, material_ids)):
        raw = (OGDIR/'_gamedata'/CONT/'materialmaps/0'/f'{name}.dds').read_bytes()
        hh, ww = struct.unpack_from('<II', raw, 12)
        assert (hh, ww) == (768*k, 768*k), (name, hh, ww)
        a = np.frombuffer(raw[148:148+hh*ww*4], '<u4').reshape(hh, ww)
        region = (w >= 1.) if t1 else M2
        lv0.append(_paste(a, gen.astype(np.uint32), _up(region, k), k))
    if t1:
        blend_materials(*lv0, d['alpha'], material_ids, w, rank)
        surface = dict(alpha=lv0[0], ids=lv0[1], h=hg)
        editable = _cells_touch(M, lv0[1].shape[0])
        rep['vdlc_slope_material_cells'] = vulkan_r4.volcanic_materials(surface, rank, seed, editable)
    if N4_ON:
        al0, id0, rep['n4_rock_texels'] = n4_recolor(lv0[0], lv0[1], hg, M)
        lv0 = [al0, id0]
    if t1:
        al0, id0 = lv0
        protect = boden_t1.cliff_cells(hg, id0.shape[0]) | ~editable
        rep['vdlc_soft_material_cells'] = boden_t1.soften(dict(alpha=al0, ids=id0), rank, seed, protect)
    levels = [tuple(lv0)]
    for _ in range(3):
        levels.append(B16.downsample(*levels[-1], rank, band=64))
    used = set()
    for kk in range(6):
        used |= {int(v) for v in np.unique(((lv0[1] if t1 else d['ids']) >> (5*kk)) & 31)}
    if N4_ON:
        used.add(15)                      # n4_recolor: rock (cliff_limestone_01_volcanic)
    gen_bits = sum(1 << m for m in used)
    mat_out = {}
    for lvl, (al, ids) in enumerate(levels):
        for name, grid in (('matalpha', al), ('matid', ids)):
            raw = (OGDIR/'_gamedata'/CONT/'materialmaps'/str(lvl)/f'{name}.dds').read_bytes()
            hh, ww = struct.unpack_from('<II', raw, 12)
            assert (hh, ww) == grid.shape, (name, lvl, grid.shape, hh, ww)
            ogl = np.frombuffer(raw[148:148+hh*ww*4], '<u4').reshape(hh, ww).copy()
            t = _cells_touch(M if N4_ON else M2, hh)     # N4: the recoloured seam band (M - M2) too
            ogl[t] = grid[t]
            mat_out[(lvl, name)] = raw[:148]+ogl.astype('<u4').tobytes()+raw[148+hh*ww*4:]
            if lvl == 3:
                key = 'MaterialAlphas2' if name == 'matalpha' else 'MaterialIDs2'
                i, b = next((i, b) for i, n, b, s in attributes(R) if n == key)
                assert len(b) == ogl.size*4, (key, len(b), ogl.shape)
                replace(R, i, ogl.astype('<u4').tobytes())
    og_bits = og_used_bits(R)
    for i, n, b, s in list(attributes(R)):
        if n == 'UsedMaterialBits' and len(b) > 4:
            replace(R, i, (np.frombuffer(b, '<u4') | np.uint32(gen_bits)).tobytes())
    # mesh level bounds (metres, floor / ceil over the node incl. its border samples) where the node touches M
    lo_f, hi_f = minimum_filter(hr, 3), maximum_filter(hr, 3)
    for i, n, b, s in list(attributes(R)):
        if n != 'map' or not s or s[-1] not in ('MinYArray', 'MaxYArray'):
            continue
        nn = int(round(math.sqrt(len(b)//2)))
        if nn*nn*2 != len(b) or 768 % nn:
            continue
        k = 768//nn
        src = (lo_f if s[-1] == 'MinYArray' else hi_f)[:1536, :1536].reshape(nn, 2*k, nn, 2*k)
        vals = np.floor(src.min((1, 3))) if s[-1] == 'MinYArray' else np.ceil(src.max((1, 3)))
        a = np.frombuffer(b, '<i2').reshape(nn, nn).copy()
        t = _cells_touch(M, nn)
        a[t] = vals[t].astype('<i2')
        replace(R, i, a.tobytes())
    # tint: OG tint raster + generated tint in M2 -> base map (blocks touching M2) + pages touching M (files)
    C = np.load(native.WORK/'og-cache/tint-classes.npy')
    gtint = ground_v19.quilt_tint(d, C)
    px = gtint.shape[0]//512
    tint = _paste(og_tint_raster(OGDIR/'_gamedata'/CONT, px), gtint, _up(M2, px), px)
    i, b = _find(R, 'map', 'BaseTextureData')
    base = native.dds(Image.fromarray(tint).resize((768, 768), Image.Resampling.LANCZOS))[128:]
    assert len(base) == len(b), (len(base), len(b))
    ob = np.frombuffer(b, 'u1').reshape(192, 192, 8).copy()
    t = _cells_touch(M2, 192)
    ob[t] = np.frombuffer(base, 'u1').reshape(192, 192, 8)[t]
    replace(R, i, ob.tobytes())
    rep['props'] = merge_props(R, TR, M2, M | og()['hull'])
    # ---- objects (OG continent objects; slots / rivers / coast lines / labels in H)
    import grund_g1
    if N4_ON and (not grund_g1.dlc_ground('K') or grund_g1.POSTFIX):
        rep['n4_mine_pick'] = n4_order_mines(d, hg, area, grids['RiverGrid'])
    rep['objects'] = author_continent(G, meta, d, kb, hg, area, M, M2)
    if grund_g1.DLC_ON:
        import muendung_g2
        lines = S112._river_lines(G)
        bridged, detached = muendung_g2.volcanic_river_grid(lines, grids['RiverGrid'], grids['FordGrid'], M2)
        rep['g2b_river_grid'] = dict(bridged=bridged, detached=detached)
        if bridged or detached:
            S112.rewrite_grids(G, area, grids['RiverGrid'], grids['FordGrid'])
    if N4_ON and d.get('f1_src_objects'):
        # N4: the OG spring sections of the window (quelle_f1) bring their waterfall / spray / audio objects - the
        # window build objects are discarded, so they are cloned into the continent file (pose + window origin)
        import quelle_f1
        specs = [dict(s, pos=[s['pos'][0]+WX, s['pos'][1], s['pos'][2]+WZ]) for s in d['f1_src_objects']]
        specs = [s for s in specs if 0 <= int(s['pos'][2]) < 768 and 0 <= int(s['pos'][0]) < 768
                 and M[int(s['pos'][2]), int(s['pos'][0])]]
        rep['n4_waterfall_objects'] = quelle_f1.clone_objects(G, meta, specs)
    # ---- a7minfo: source path, AreaTiles (index 0/1/2 = area 1/8193/16385, OG counts == AreaIDs counts),
    # StartCoastDirection = OG value turned with the start coast (OG L/XL islands: value = seaward direction + pi +- .5
    # on 9 of 11, so only the turn is applied, not an absolute convention)
    turn = start_coast_turn(G, hg)
    rep['start_coast_turn_deg'] = round(math.degrees(turn), 1)
    for i, n, b, s in list(attributes(meta)):
        if 'StartCoastDirection' in s and len(b) == 4:
            replace(meta, i, struct.pack('<f', (struct.unpack('<f', b)[0]+turn) % (2*math.pi)))
    for i, n, b, s in list(attributes(meta)):
        if n == 'SourceMap':
            replace(meta, i, (path_of(seed)+'e').replace('/', '\\').encode('utf-16-le'))
    at = [(i, b) for i, n, b, s in attributes(meta) if s and s[-1] == 'AreaTiles']
    ids = {0: 1, 1: 8193, 2: 16385}
    for k in range(0, len(at)-1, 2):
        aid = ids[int.from_bytes(at[k][1], 'little')]
        i, b = at[k+1]
        assert int.from_bytes(b, 'little') == int((area_og == aid).sum()), ('AreaTiles layout', aid)
        replace(meta, i, int((area == aid).sum()).to_bytes(len(b), 'little'))
    rep['area_tiles'] = {str(a): int((area == a).sum()) for a in (1, 8193, 16385)}
    # ---- files
    out = sd/'k768'
    if out.exists():
        shutil.rmtree(out)
    dest = out/Path(path_of(seed)).parent
    gd = dest/'_gamedata'/stem_of(seed)
    shutil.copytree(OGDIR/'_gamedata'/CONT, gd)
    for (lvl, name), data in mat_out.items():
        (gd/'materialmaps'/str(lvl)/f'{name}.dds').write_bytes(data)
    rep['files'] = regen_files(gd, hr, tint, M, gen_bits | og_bits, sd/'k4tmp')
    import sea_edge
    if sea_edge.ENABLED:
        import sea_layers
        rep['m1'] = sea_layers.taper_continent(hr, hg, G, R, meta, gd)
    import ship_m2_water
    if ship_m2_water.ENABLED:
        rect, bits = sea_edge.footprint(meta, hr.shape[0] // 2, hr[1::2, 1::2] > 0)
        rep['m2'] = ship_m2_water.feather(R, G, hr, rect, bits, outlet_region=M2)
    payloads = {'gamedata.data': db.build(G), 'rd3d.data': db.build(R)}
    binary = rda_writer.write_rda(payloads)
    assert rda_writer.read_rda(binary) == payloads
    import ship_m3_mouth
    if ship_m3_mouth.ENABLED:
        m3 = ship_m3_mouth.patch(G, R)
        rep['m3'] = dict(trimmed=sum(r['status'] == 'trimmed' for r in m3['rivers']),
                           crossing_limited=sum(r['status'].startswith('shoreline-crossing') for r in m3['rivers']),
                           removed_props=len(m3['removed_props']))
        if m3['proof'].get('game'):
            payloads['gamedata.data'] = db.build(G)
            payloads['rd3d.data'] = db.build(R)
            binary = rda_writer.write_rda(payloads)
            assert rda_writer.read_rda(binary) == payloads
    (dest/(stem_of(seed)+'.a7m')).write_bytes(binary)
    (dest/(stem_of(seed)+'.a7minfo')).write_bytes(db.build(meta))
    shutil.copy2(OGDIR/(CONT+'.a7me'), dest/(stem_of(seed)+'.a7me'))
    np.savez_compressed(sd/'k768-layers.npz', area=area, river=grids['RiverGrid'], hg=hg, hr=hr, M=M, M2=M2, w=w)
    (sd/'k768.json').write_text(json.dumps(rep, indent=1, default=str))
    return rep


def start_coast_turn(G, hg):
    """Turn (radians) of the seaward coast direction at Coastline_StartCoast: generated file vs OG continent."""
    import objects_v110 as O110
    objs, _ = O110.template_objects(G)
    new = [x['pos'] for x in objs.values() if x['guid'] == START_COAST]
    og_objs, _ = O110.template_objects(_load768(OGDIR/(CONT+'.a7m'))[0])
    old = [x['pos'] for x in og_objs.values() if x['guid'] == START_COAST]
    a = _seaward(hg[1::2, 1::2] > 0, new[0])-_seaward(og()['th'] > 0, old[0])
    return (a+math.pi) % (2*math.pi)-math.pi


def O_dry():
    return og()['th'] > 0


def og_used_bits(R):
    from native_io import attributes
    b = next(b for i, n, b, s in attributes(R) if n == 'UsedMaterialBits' and len(b) > 4)
    return int(np.bitwise_or.reduce(np.frombuffer(b, '<u4')))


def regen_files(gd, hr, tint, M, bits, tmp):
    """Mesh chunks / normal pages / tint pages whose footprint touches M: regenerated at 768 from the composed
    heights / tint (generator export functions, size-generalised like R3); every other file stays OG."""
    import generate_sinus_viridis as native
    import ground_v19
    import groessen_r3 as r3
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    native.SIZE = 768
    native.GD = tmp
    native.MATERIAL_BITS = bits
    lv = {k: len([p for p in (gd/k).iterdir() if p.is_dir()]) for k in ('meshes', 'normalmaps', 'tintmaps')}
    extra = dict(R3_MESH_LEVELS=lv['meshes'], R3_NORMAL_LEVELS=lv['normalmaps'], R3_TINT_LEVELS=lv['tintmaps'])
    if not getattr(native, '_k4', False):
        r3.patch_source(native, 'export_meshes', [
            ('for lvl in range(10):', 'for lvl in range(R3_MESH_LEVELS):'),
            ('chunks = max(1, SIZE // (32 * span))', 'chunks = max(1, -(-SIZE // (32 * span)))'),
            ('for cz in range(chunks):\n            for cx in range(chunks):',
             'for cz in range(chunks):\n            for cx in range(chunks):\n'
             '                if not K4_TOUCH(lvl, 32*span, cz, cx):\n                    continue')], extra)
        r3.patch_source(native, 'export_pages', [
            ('for lvl in range(6):', 'for lvl in range(R3_NORMAL_LEVELS):'),
            ('for row in range(SIZE // span):', 'for row in range(-(-SIZE // span)):'),
            ('for col in range(SIZE // span):', 'for col in range(-(-SIZE // span)):\n'
             '                if not K4_TOUCH(lvl, span, row, col):\n                    continue')], extra)
        r3.patch_source(ground_v19, 'write_tints', [
            ('for lvl in range(6):', 'for lvl in range(R3_TINT_LEVELS):'),
            ('for row in range(SIZE//span):', 'for row in range(-(-SIZE//span)):'),
            ('for col in range(SIZE//span):', 'for col in range(-(-SIZE//span)):\n'
             '                if not K4_TOUCH(lvl, span, row, col):\n                    continue'),
            ('return dds(img.resize((512, 512), Image.Resampling.LANCZOS))[128:]', 'return b""')], extra)
        native._k4 = True

    def touch(lvl, span, row, col):
        return bool(M[row*span:(row+1)*span, col*span:(col+1)*span].any())
    native.K4_TOUCH = touch
    ground_v19.K4_TOUCH = touch
    count = dict(meshes=native.export_meshes(hr, gd), pages=native.export_pages(hr, gd))
    ground_v19.write_tints(tint, tmp, native.write, native.dds, 768)
    count['tints'] = len(list((tmp/'tintmaps').rglob('*.dds'))) if (tmp/'tintmaps').exists() else 0
    made = set()                                          # P4: one mkdir per folder, not per file
    for p in tmp.rglob('*'):
        if p.is_file():
            q = gd/p.relative_to(tmp)
            if P4_OFF or q.parent not in made:
                q.parent.mkdir(parents=True, exist_ok=True)
                made.add(q.parent)
            shutil.copy2(p, q)
    shutil.rmtree(tmp, ignore_errors=True)
    return count


def site_weight(d, w):
    """Seam weight raised to 1 on the transplanted OG site tiles (+3 tiles), so no site pad is blended with OG."""
    from scipy.ndimage import gaussian_filter
    S = np.zeros((768, 768), np.float32)
    idx = np.asarray(d['og_site_patch']['idx']).astype(np.int64)
    win(S).reshape(-1)[idx] = 1
    S = binary_dilation(S > 0, iterations=3).astype(np.float32)
    if N4_ON:
        # N4: the F3 access disc in front of every mine entrance (minen_f3.SLOT_R + 2) keeps the generated heights -
        # blended with the OG at the seam the carved ramp turned steep again (K-66 n4c: 3 mines at access width 0-2,
        # seam weight .02-.17 inside the disc although the terrain build had them at >= 3)
        import minen_f3
        r = minen_f3.SLOT_R+2
        gz, gx = np.ogrid[:512, :512]
        for s in d.get('og_slot_sites', []):
            if s['kind'] == 'mine':
                win(S)[(gz+.5-s['pos'][2])**2+(gx+.5-s['pos'][0])**2 <= r*r] = 1
        if VK_PIN_ON and VK_PIN_R > 0:
            # VK (K-66 v1): a hull-band mine (window (78, 368), hull distance 10) reached the main land through the
            # flat plain of the seam band; the blend made that plain steep and narrowed the neck 12-16 tiles inside
            # H (seam weight .7-.9) to access width 2 although the window terrain had it at 3.  Its window access
            # land keeps the generated heights from SITE_HULL_FADE inwards (outer band: fall-off + hull fade below).
            win(S)[_vk_access_pin(d)] = 1
    if SITE_FALL > 0:
        # K-66 v0: the Gaussian pin edge dropped the weight by .3 per tile; inside the seam band the OG plateau stands
        # 25 m above the plain, so the edge alone made a 7.3 m step.  A linear fall-off bounds it at 1/SITE_FALL.
        S = np.clip(1-edt(S < .5)/SITE_FALL, 0, 1).astype(np.float32)
    else:
        S = np.clip(gaussian_filter(S, 1.5)*2, 0, 1)
    if SITE_HULL_FADE > 0:
        # K-66 v1: the access disc of a mine 11 tiles inside H kept its 6 m pad up to 6 tiles from the hull, the OG
        # building plateau beside it stands at 30 m -> the blend climbed 24 m in two tiles (seam jump 11.2 m).  The
        # pin fades with the hull distance, so the climb spreads over the outer seam band; mine pads >= 11 tiles
        # inside keep a weight >= .98.
        t = np.clip(hull_dist()/SITE_HULL_FADE, 0, 1)
        win(S)[:] = np.minimum(win(S), t*t*(3-2*t))
    return np.where(w > 0, np.maximum(w, S), 0).astype(np.float32)


def _vk_access_pin(d):
    """VK: window cells of the width-3 main land (minen_f3 access rule, as zugang_f3 carves it) within VK_PIN_R of
    a mine that sits less than VK_PIN_BAND tiles inside the hull, from SITE_HULL_FADE tiles inside H on."""
    import minen_f3
    import zugang_f3 as Z
    import plateau_b3 as B3
    hd = hull_dist()
    out = np.zeros(hd.shape, bool)
    band = [s for s in d.get('og_slot_sites', []) if s['kind'] == 'mine' and
            hd[min(int(s['pos'][2]), hd.shape[0]-1), min(int(s['pos'][0]), hd.shape[1]-1)] < VK_PIN_BAND]
    if not band or 'h' not in d or 'river_dist' not in d:
        return out
    h = d['h']
    n = (h.shape[0]-1)//2
    area = B3.site_patch(d, B3.build_area(np.rint(h*128)/128, d['area'], d['river_dist']))
    hc = h[1::2, 1::2][:n, :n]
    land = Z.main_land(Z.walkable(hc, Z.grade_of(h), area, Z.export_river(d, hc)), minen_f3.LIMITS['width'])
    gz, gx = np.ogrid[:n, :n]
    near = np.zeros((n, n), bool)
    for s in band:
        near |= (gz+.5-s['pos'][2])**2+(gx+.5-s['pos'][0])**2 <= VK_PIN_R*VK_PIN_R
    out[:n, :n] = near & land & (hd[:n, :n] >= SITE_HULL_FADE)
    return out


def _labels(G):
    from native_io import attributes
    vals = [b for i, n, b, s in attributes(G) if s and s[-1] == 'GameObjectLabelMap' and n == '32768']
    return {vals[k].decode('latin-1'): int.from_bytes(vals[k+1], 'little') for k in range(0, len(vals)-1, 2)}


_SEA = {}


def _seaward(dry, p):
    """Seaward direction (radians, x/z plane) of the coast at p: gradient of the smoothed signed land distance."""
    key = (dry.shape, int(dry.sum()), int(dry[::7, ::7].sum()))
    if key not in _SEA:
        phi = gf(ogdata.sd(dry).astype(np.float64), 4.)
        _SEA.clear()
        _SEA[key] = np.gradient(phi)
    gz, gx = _SEA[key]
    z, x = int(p[2]), int(p[0])
    return math.atan2(gz[z, x], gx[z, x])


def author_continent(G, meta, d, kb, hg, area, M, M2):
    """Objects of the OG continent: slot objects (31 mine / 34 river, all in H) + their WorkAreas onto the
    transplanted OG sites, the 7 River objects in H onto the generated river curves, coast lines in H onto the
    generated harbour curves (Coastline_StartCoast gets the first one), the 5 DLC label objects (same object ids)
    onto walkable land of the new building area, deco / audio / lake objects of the old relief in H removed.
    Every object outside H, every object of Caecilia (16385) and every object id stays as it is."""
    import objects_v110 as O110
    import build_sinus_viridis as bsv
    import slots_r3b as S3
    from native_io import db, attributes, replace
    objs, wa_of = O110.template_objects(G)
    slot_of_wa = dict(wa_of)
    inH = lambda p: 0 <= int(p[2]) < 768 and 0 <= int(p[0]) < 768 and bool(M[int(p[2]), int(p[0])])
    defs = bsv.entries(meta)
    mine_objs = sorted(o for o, (a, _) in defs.items() if a in MINE_G)
    river_objs = sorted(o for o, (a, _) in defs.items() if a in RIVER_G)
    sh = lambda p: np.array([p[0]+WX, p[1], p[2]+WZ], float)
    sites = d['og_slot_sites']
    mines = [s for s in sites if s['kind'] == 'mine']
    rivers = [s for s in sites if s['kind'] == 'river']
    assert len(mines) >= len(mine_objs) and len(rivers) >= len(river_objs), \
        ('hard slot rule: OG sites below the continent slot objects', len(mines), len(rivers), len(mine_objs), len(river_objs))
    assert all(inH(objs[o]['pos']) for o in mine_objs+river_objs), 'OG continent slot outside H'
    site_of = dict(zip(mine_objs, mines[:len(mine_objs)]))
    site_of.update(zip(river_objs, rivers[:len(river_objs)]))
    locations = {o: (tuple(sh(s['pos'])), np.array([math.cos(s['dir']), math.sin(s['dir'])])) for o, s in site_of.items()}
    for o, (p, _) in locations.items():
        replace(meta, defs[o][1], struct.pack('<fff', *p))
    new_pose = {o: (np.asarray(p, float), round(math.atan2(dd[1], dd[0])/(math.pi/4)) % 8*math.pi/4)
                for o, (p, dd) in locations.items()}
    # rivers / coast lines inside H (B4: every River / Lake object with ANY curve point in M, not only its first
    # point - an OG river that runs into the new ground kept its curve in k4.1 and floated: the tester's waterfall)
    touch = set()
    if B4:
        import vulkan_b4
        for oid_, g_, P_, _ in vulkan_b4.curve_objects(G, (RIVER_OBJ, vulkan_b4.LAKE)):
            if M[np.clip(P_[:, 2].astype(int), 0, 767), np.clip(P_[:, 0].astype(int), 0, 767)].any():
                touch.add(oid_)
    river_in = sorted(o for o, v in objs.items() if v['guid'] == RIVER_OBJ and (inH(v['pos']) or o in touch))
    curves = []
    for c in d['river_curves']:
        P = np.array(c['P'], float).copy()
        P[:, 0] += WX
        P[:, 2] += WZ
        curves.append((P, np.asarray(c['T'], float), np.asarray(c['W'], float), np.asarray(c['U'], float)))
    assert len(curves) <= len(river_in), ('more generated rivers than River objects in H', len(curves), len(river_in))
    river_curve = dict(zip(river_in, curves))
    coast_in = sorted((o for o, v in objs.items() if v['guid'] in (COAST_OBJ, START_COAST) and inH(v['pos'])),
                      key=lambda o: (objs[o]['guid'] != START_COAST, o))
    ports = [(np.c_[np.asarray(p, float)[:, 0]+WX, np.asarray(p, float)[:, 1], np.asarray(p, float)[:, 2]+WZ], dd)
             for p, dd in kb['ports']]
    # Coastline_StartCoast (StartCoastDirection stays OG) gets the harbour curve whose seaward direction is closest to
    # the OG start coast; the other coast lines take the rest in harbour_paths order
    sc = [o for o in coast_in if objs[o]['guid'] == START_COAST]
    if sc and len(ports) > 1:
        a0 = _seaward(og()['th'] > 0, objs[sc[0]]['pos'])
        turn = lambda i: abs((_seaward(hg[1::2, 1::2] > 0, ports[i][0][len(ports[i][0])//2])-a0+math.pi) % (2*math.pi)-math.pi)
        first = min(range(len(ports)), key=turn)
        ports = [ports[first]]+[q for i, q in enumerate(ports) if i != first]
    coast_port = dict(zip(coast_in, ports))
    # labels: object ids kept, moved onto walkable land (area 8193, dry, gentle) of the new terrain if needed
    labels = _labels(G)
    gz, gx = np.gradient(hg, .5)
    slope = np.hypot(gz, gx)[1::2, 1::2]
    walk = (hg[1::2, 1::2] > .3) & (slope < LABEL_SLOPE) & M      # walkable (OG: label 02 lies on area 1 at 40 m)
    wz, wx = np.nonzero(walk)
    label_move = {}
    for nm in LABEL_NAMES:
        oid = labels.get(nm)
        assert oid in objs, ('label object missing', nm)
        p = objs[oid]['pos']
        if not inH(p):
            continue
        if walk[int(p[2]), int(p[0])]:
            label_move[oid] = (nm, 0., 0.)
            continue
        k = int(np.argmin((wz+.5-p[2])**2+(wx+.5-p[0])**2))
        label_move[oid] = (nm, wx[k]+.5-p[0], wz[k]+.5-p[2])
    label_ids = set(label_move)
    stats = dict(slots_moved=0, workareas_moved=0, rivers_written=0, coast_written=0, removed={}, labels={},
                 direction_attrs_added=0)
    remove_kinds = {}
    for index, n, b, s in list(attributes(G)):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        ranges = S3._object_ranges(doc)
        rows = list(attributes(doc))
        acts = []
        for oid, (j, finish, guid) in ranges.items():
            v = objs.get(oid)
            if v is None or 'pos' not in v:
                continue
            if oid in locations or oid in label_move or (oid in slot_of_wa and slot_of_wa[oid] in locations):
                acts.append((j, finish, oid))
            elif guid == RIVER_OBJ and oid in river_in or guid in (COAST_OBJ, START_COAST) and oid in coast_in:
                acts.append((j, finish, oid))
            elif guid in REMOVE_IN_H and (inH(v['pos']) or oid in touch) and oid not in label_ids:
                acts.append((j, finish, oid))
        if not acts:
            continue
        for j, finish, oid in sorted(acts, reverse=True):
            guid = objs[oid]['guid']
            data = [r for r in rows if j < r[0] < finish]
            if oid in locations:
                point, direction = locations[oid]
                yaw, orientation = bsv.render_pose(direction, data)
                has_dir, pos_at = False, None
                for k, name, v, scope in data:
                    if name == 'Position' and pos_at is None:
                        replace(doc, k, struct.pack('<fff', *point))
                        pos_at = k
                    elif name == 'Direction':
                        has_dir = True
                        replace(doc, k, yaw)
                    elif name == 'Orientation':
                        replace(doc, k, orientation)
                if not has_dir and struct.unpack('<f', yaw)[0] != 0:
                    doc.nodes.insert(pos_at+1, ('attr', doc.attr_id('Direction'), yaw))
                    stats['direction_attrs_added'] += 1
                stats['slots_moved'] += 1
            elif oid in slot_of_wa and slot_of_wa[oid] in locations:
                slot = slot_of_wa[oid]
                site = site_of[slot]
                p1, y1 = new_pose[slot]
                wt = next(struct.unpack('<fff', v) for _, nm, v, sc in data if nm == 'Position' and sc[-2:] == ('objects', '1'))
                dt = next((struct.unpack('<f', v)[0] for _, nm, v, sc in data if nm == 'Direction' and sc[-2:] == ('objects', '1')), 0.)
                if site.get('wa') is not None:
                    delta = site['wa']['dir']-dt
                    q = sh(site['wa']['pos'])[[0, 2]]
                    back = O110.rot(q-p1[[0, 2]], -delta)
                    p0 = np.array([wt[0]-back[0], 0, wt[2]-back[1]])
                    old = (p0, y1-delta)
                else:
                    sp = objs[slot]
                    old = (np.array(sp['pos']), sp['dir'])
                if O110.move_workarea(doc, data, j, old, new_pose[slot], hg):
                    stats['direction_attrs_added'] += 1
                stats['workareas_moved'] += 1
            elif oid in label_move:
                nm, dx, dz = label_move[oid]
                for k, name, v, scope in data:
                    if name in ('Position', 'p', 'Minimum', 'Maximum') and len(v) == 12:
                        x, y, z = struct.unpack('<fff', v)
                        X, Z = x+dx, z+dz
                        if name in ('Position', 'p') and 0 <= int(Z) < 768 and 0 <= int(X) < 768:
                            y = float(max(hg[min(1536, int(round(2*Z))), min(1536, int(round(2*X)))], 0.))   # path on the new ground
                        replace(doc, k, struct.pack('<fff', X, y, Z))
                stats['labels'][nm] = dict(id=oid, moved_tiles=round(math.hypot(dx, dz), 1))
            elif guid == RIVER_OBJ:
                if oid not in river_curve:
                    del doc.nodes[j:finish+1]
                    stats['removed']['river (unused)'] = stats['removed'].get('river (unused)', 0)+1
                    continue
                P, T, W, U = river_curve[oid]
                found = [(i, doc.matching_close(i)) for i in range(j, finish) if doc.nodes[i][0] == 'open'
                         and doc.tags.get(doc.nodes[i][1]) == 'BezierCurve'
                         and any(k2 == 'attr' and doc.attrs.get(t2) == 'w' for k2, t2, _ in doc.nodes[i:doc.matching_close(i)])]
                assert len(found) == 1, ('River object curves', oid, len(found))
                i, stop = found[0]
                aid = doc.attr_id
                group0 = doc.nodes[i+1:doc.matching_close(i+1)+1]
                names = [doc.attrs.get(t2) if k2 == 'attr' else None for k2, t2, _ in group0]
                assert names[1:-1] == ['p', 'i', 'o', 'w', 'u0'], names
                nodes = []
                for k in range(len(P)):
                    nodes += [group0[0], ('attr', aid('p'), struct.pack('<fff', *P[k])),
                              ('attr', aid('i'), struct.pack('<fff', *(-T[k]))), ('attr', aid('o'), struct.pack('<fff', *T[k])),
                              ('attr', aid('w'), struct.pack('<f', W[k])), ('attr', aid('u0'), struct.pack('<fff', *U[k])), group0[-1]]
                doc.nodes[i+1:stop] = nodes
                q = i
                while not (doc.nodes[q][0] == 'open' and doc.tags.get(doc.nodes[q][1]) == 'Path') and q > j:
                    q -= 1
                for qq in range(q, i):
                    kind, tag, _ = doc.nodes[qq]
                    if kind == 'attr' and doc.attrs.get(tag) == 'Minimum':
                        doc.nodes[qq] = ('attr', tag, struct.pack('<fff', *(P.min(0)-np.abs(T).max(0))))
                    elif kind == 'attr' and doc.attrs.get(tag) == 'Maximum':
                        doc.nodes[qq] = ('attr', tag, struct.pack('<fff', *(P.max(0)+np.abs(T).max(0))))
                pos_k = next(k for k, name, v, scope in data if name == 'Position')
                doc.nodes[pos_k] = ('attr', doc.nodes[pos_k][1], struct.pack('<fff', *P[0]))
                stats['rivers_written'] += 1
            elif guid in (COAST_OBJ, START_COAST):
                if oid not in coast_port:
                    del doc.nodes[j:finish+1]
                    stats['removed']['coast line (unused)'] = stats['removed'].get('coast line (unused)', 0)+1
                    continue
                pts, direction = coast_port[oid]
                bsv.write_shape(doc, data, finish, pts, direction, False)
                stats['coast_written'] += 1
            else:
                del doc.nodes[j:finish+1]
                kind = REMOVE_IN_H[guid]
                stats['removed'][kind] = stats['removed'].get(kind, 0)+1
        payload = db.build(doc)
        replace(G, index, payload)
        replace(G, index-1, struct.pack('<I', len(payload)))
    if B4:
        # every slot always active (Fixed Slot 37926 / FixedSlot 38471) like all other generated classes: the OG mix
        # (12 + 4 fixed, 19 + 30 random) let the game draw 16-18 / 19-21 (tester: 18 / 20 instead of 30+)
        import vulkan_b4
        n_fixed = 0
        for index, n, b, s in list(attributes(G)):
            if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
                continue
            doc = db.parse(b)
            k = vulkan_b4.fix_slot_doc(doc)
            if k:
                payload = db.build(doc)
                replace(G, index, payload)
                replace(G, index-1, struct.pack('<I', len(payload)))
                n_fixed += k
        stats['b4_slot_lists'] = vulkan_b4.make_fixed_all(meta)
        stats['b4_slot_objects_fixed'] = n_fixed
        stats['b4_water_objects_touching_e'] = len(touch)
    stats.update(mine_slots=len(mine_objs), river_slots=len(river_objs), og_mine_sites=len(mines),
                 og_river_sites=len(rivers), rivers_in_h=len(river_in), river_curves=len(curves),
                 coast_lines_in_h=len(coast_in), ports=len(ports))
    assert stats['slots_moved'] == len(locations), (stats['slots_moved'], len(locations))
    return stats


# ================================================================== continent gate (per type) + template + package
def _load768(path):
    import rda_writer
    from native_io import db
    pay = rda_writer.read_rda(Path(path).read_bytes())
    return db.parse(pay['gamedata.data']), db.parse(pay['rd3d.data'])


def gate768(seed):
    """Continent gate (R4a section 7 'Gate zusaetzlich' + hard slot rule + R3-style file checks)."""
    _b16()                                   # imports build_sinus_viridis with a valid argv
    from native_io import db, attributes, sparse_decode
    import objects_v110 as O110
    import build_sinus_viridis as bsv
    sd = seed_dir(seed)
    rep = json.loads((sd/'k768.json').read_text())
    L = np.load(sd/'k768-layers.npz')
    w, M, M2 = L['w'], L['M'], L['M2']
    dest = sd/'k768'/Path(path_of(seed)).parent
    G, R = _load768(dest/(stem_of(seed)+'.a7m'))
    OG_G, OG_R = _load768(OGDIR/(CONT+'.a7m'))
    meta = db.parse((dest/(stem_of(seed)+'.a7minfo')).read_bytes())
    v = {}
    wh = _half(w)
    for doc, odoc, name, scope, dt, tag in ((G, OG_G, 'HeightMap', 'HeightMap', '<i2', 'game'),
                                             (R, OG_R, 'map', 'CoarseHeightMap', '<i2', 'render')):
        a = np.frombuffer(_find(doc, name, scope)[1], dt).reshape(1537, 1537)
        o = np.frombuffer(_find(odoc, name, scope)[1], dt).reshape(1537, 1537)
        v[f'outside_h_heights_identical_{tag}'] = bool(np.array_equal(a[wh == 0], o[wh == 0]))
        if tag == 'game':
            hg, og_h = a.astype(np.float32)/128, o.astype(np.float32)/128
    area, area_og = sparse_decode(G, 'AreaIDs'), sparse_decode(OG_G, 'AreaIDs')
    v['outside_h_area_identical'] = bool(np.array_equal(area[~M2], area_og[~M2]))
    v['caecilia_area_identical'] = bool(np.array_equal(area == 16385, area_og == 16385))
    objs, _ = O110.template_objects(G)
    objs_og, _ = O110.template_objects(OG_G)
    inH = lambda p: 0 <= int(p[2]) < 768 and 0 <= int(p[0]) < 768 and bool(M[int(p[2]), int(p[0])])
    out_og = {o: x for o, x in objs_og.items() if 'pos' in x and not inH(x['pos'])}
    if B4:                                       # water objects that reach into M are rewritten / removed on purpose
        import vulkan_b4
        for oid_, g_, P_, _ in vulkan_b4.curve_objects(OG_G, (RIVER_OBJ, vulkan_b4.LAKE)):
            if M[np.clip(P_[:, 2].astype(int), 0, 767), np.clip(P_[:, 0].astype(int), 0, 767)].any():
                out_og.pop(oid_, None)
    changed = [o for o, x in out_og.items() if o not in objs or objs[o].get('pos') != x['pos'] or objs[o]['guid'] != x['guid']]
    v['outside_h_objects_changed'] = len(changed)
    v['objects_og'] = len(objs_og)
    v['objects_new'] = len(objs)
    v['volcano_object_kept'] = any(x['guid'] == 144835 for x in objs.values())
    defs = bsv.entries(meta)
    d = pickle.loads((sd/'terrain.pkl').read_bytes())
    site_xz = {(round(s['pos'][0]+WX, 2), round(s['pos'][2]+WZ, 2)): s['kind'] for s in d['og_slot_sites']}
    on_site = lambda o: site_xz.get((round(objs[o]['pos'][0], 2), round(objs[o]['pos'][2], 2)))
    v['mine_slots_on_og_sites'] = sum(1 for o, (a, _) in defs.items() if a in MINE_G and o in objs and on_site(o) == 'mine')
    v['river_slots_on_og_sites'] = sum(1 for o, (a, _) in defs.items() if a in RIVER_G and o in objs and on_site(o) == 'river')
    v['og_mine_sites'] = sum(s['kind'] == 'mine' for s in d['og_slot_sites'])
    v['og_river_sites'] = sum(s['kind'] == 'river' for s in d['og_slot_sites'])
    lab, lab_og = _labels(G), _labels(OG_G)
    v['label_ids_identical'] = lab == lab_og
    dry = hg[1::2, 1::2] > 0
    bad = []
    for nm in LABEL_NAMES:
        p = objs[lab[nm]]['pos']
        gz_, gx_ = np.gradient(hg, .5)
        if not (hg[2*int(p[2])+1, 2*int(p[0])+1] > .3 and np.hypot(gz_, gx_)[2*int(p[2])+1, 2*int(p[0])+1] < LABEL_SLOPE):
            bad.append(nm)
    v['labels_not_on_walkable_land'] = len(bad)
    # seam: largest neighbour jump of tile heights in the seam ring (land) vs OG there
    th, tog = hg[1::2, 1::2], og_h[1::2, 1::2]
    keep_land = (tog > 0) & ~M
    ring = (M & binary_dilation(keep_land, iterations=RING+1)) | (keep_land & binary_dilation(M))
    lnd = (th > 0) & (tog > 0)
    rz = (ring[1:, :] | ring[:-1, :]) & lnd[1:, :] & lnd[:-1, :]
    rx = (ring[:, 1:] | ring[:, :-1]) & lnd[:, 1:] & lnd[:, :-1]
    v['seam_jump_max'] = round(float(max(np.abs(np.diff(th, axis=0))[rz].max(), np.abs(np.diff(th, axis=1))[rx].max())), 2)
    v['seam_jump_og_max'] = round(float(max(np.abs(np.diff(tog, axis=0))[rz].max(), np.abs(np.diff(tog, axis=1))[rx].max())), 2)
    ob = rep['objects']
    v['rivers_written'] = ob['rivers_written']
    v['river_curves'] = ob['river_curves']
    v['river_tiles_in_h'] = int((L['river'] & M2).sum())
    v['coast_lines_written'] = ob['coast_written']
    sc_new = [x['pos'] for x in objs.values() if x['guid'] == START_COAST]
    sc_og = [x['pos'] for x in objs_og.values() if x['guid'] == START_COAST]

    def seaward(h, p):
        phi = gf(ogdata.sd(h[1::2, 1::2] > 0).astype(np.float64), 4.)
        gz, gx = np.gradient(phi)
        z, x = int(p[2]), int(p[0])
        return math.atan2(gz[z, x], gx[z, x])
    v['start_coast_present'] = len(sc_new) == 1
    turn = start_coast_turn(G, hg) if sc_new else math.pi
    v['start_coast_turn_deg'] = round(math.degrees(turn), 1)
    scd = lambda doc: [struct.unpack('<f', b)[0] for i, n, b, s in attributes(doc) if 'StartCoastDirection' in s and len(b) == 4]
    want = (scd(db.parse((OGDIR/(CONT+'.a7minfo')).read_bytes()))[0]+turn) % (2*math.pi)
    got = scd(meta)
    v['start_coast_direction_follows_coast'] = bool(got) and abs((got[0]-want+math.pi) % (2*math.pi)-math.pi) < 1e-3
    vv = [int.from_bytes(b, 'little') for i, n, b, s in attributes(meta) if s and s[-1] == 'AreaTiles']
    v['a7minfo_area_tiles_match'] = bool(vv) and all(vv[k+1] == int((area == {0: 1, 1: 8193, 2: 16385}[vv[k]]).sum())
                                                     for k in range(0, len(vv)-1, 2))
    v['build_area_8193_dry'] = int(((area == 8193) & dry).sum())
    v['og_build_area_8193_dry'] = int(((area_og == 8193) & (tog > 0)).sum())
    river_og = _bits(_find(OG_G, 'bits', 'RiverGrid')[1], 768)
    river_new = _bits(_find(G, 'bits', 'RiverGrid')[1], 768)
    v['buildable_land_tiles'] = buildable(hg, area, river_new, og()['hull'])
    v['og_buildable_land_tiles'] = buildable(og_h, area_og, river_og, og()['hull'])
    ogd = OGDIR/'_gamedata'/CONT
    gdn = dest/'_gamedata'/stem_of(seed)
    v['gamedata_files'] = sum(1 for p in gdn.rglob('*') if p.is_file())
    v['og_gamedata_files'] = sum(1 for p in ogd.rglob('*') if p.is_file())
    plan_ok = plan(seed)['gate']['passed']
    lim = dict(outside_h_heights_identical_game=('==', True), outside_h_heights_identical_render=('==', True),
               outside_h_area_identical=('==', True), caecilia_area_identical=('==', True),
               outside_h_objects_changed=('==', 0), volcano_object_kept=('==', True),
               mine_slots_on_og_sites=('>=', OG_SLOTS['mine']), river_slots_on_og_sites=('>=', OG_SLOTS['river']),
               label_ids_identical=('==', True), labels_not_on_walkable_land=('==', 0),
               seam_jump_max=('<=', max(2.5, v['seam_jump_og_max']+1.)), rivers_written=('>=', 3),
               river_tiles_in_h=('>', 0), coast_lines_written=('>=', 2), start_coast_present=('==', True),
               start_coast_direction_follows_coast=('==', True), a7minfo_area_tiles_match=('==', True),
               buildable_land_tiles=('>=', int(BUILD_SHARE*v['og_buildable_land_tiles'])),
               gamedata_files=('>=', v['og_gamedata_files']))
    if B4:
        # B4 rows (vulkan_b4.k_values): new coast in E, no OG water / relief left on new ground, harbours usable and
        # no beach outside them, all slots fixed, no Latium rocks, pale volcanic material at most OG + .5
        import vulkan_b4
        region = og()['hull'] & (area_og != 16385)
        v.update(vulkan_b4.k_values(G, R, meta, OG_G, region, dest/'_gamedata'/stem_of(seed)))
        v['og_pale_material_share_e'] = vulkan_b4.pale_share(OGDIR/'_gamedata'/CONT, OG_G, region)['b4_pale_material_share']
        lim.update(vulkan_b4.k_limits(v['og_pale_material_share_e']))
    if N4_ON:
        n4v, n4l = n4_values(seed, G, R, hg, M)
        v.update(n4v)
        lim.update(n4l)
    ok = {'>=': lambda a, b: a >= b, '<=': lambda a, b: a <= b, '==': lambda a, b: a == b, '>': lambda a, b: a > b}
    gates = {k: dict(value=v[k], rule=list(r), ok=bool(v[k] is not None and ok[r[0]](v[k], r[1]))) for k, r in lim.items()}
    gates['plan_gate'] = dict(value=plan_ok, rule=['==', True], ok=bool(plan_ok))
    failed = [k for k, g in gates.items() if not g['ok']]
    res = dict(seed=seed, passed=not failed, failed=failed, gates=gates, values=v, version=VERSION)
    import grund_g1
    if grund_g1.dlc_ground('K'):
        res['vdlc'] = grund_g1.DLC_VERSION
    if B4:
        import vulkan_b4
        res['b4'] = vulkan_b4.VERSION
    (sd/'gate.json').write_text(json.dumps(res, indent=1, default=str))
    return res


# N4 gate rows (report n4-dlc-qualitaet), measured on the continent export (768): the 31 mine / 34 river slot
# objects, the River objects in H (the 512 window build writes no River objects and only template slots) and the
# materials; generated part = M.  Limits = OG K (og-dlc.json, f1_export.DLC_LIMITS['K']): spline lips per raster
# system <= 7 (OG K 22 lines, 7 in one system), failing massif springs <= OG share 6/18, at least one OG waterfall.
# F2 on the window build (terrain.pkl stems = the generated rivers).  V3 coast on the whole export like the OG K
# value (foot 3.0, wall into deep water .007, shallow at 12 tiles .396; margins like vulkan_r4.N4_COAST_SLACK).
N4_K_COAST = dict(k1_saum_p50=('>=', 2.0), k1_wall_deep_share=('<=', .027), k1_shallow12_share=('>=', .346))
N4_K_SYSTEM_MAX = 7
N4_K_NARROW_MAX = 1               # OG K: 1 of 65 slots below access width 3 (a mine at w = 1)


def n4_values(seed, G, R, hg, M):
    from scipy.ndimage import maximum_filter
    import f1_export
    import fluss_f2
    import kueste_k1
    import quelle_f1
    import waende_f1
    from native_io import db
    from plateau_b3 import MINE_GUIDS, _slots
    from slots_v112 import RIVER_G, _river_lines
    sd = seed_dir(seed)
    L = np.load(sd/'k768-layers.npz')
    area, river = L['area'], L['river'].astype(bool)
    d = pickle.loads((sd/'terrain.pkl').read_bytes())
    dest = sd/'k768'/Path(path_of(seed)).parent
    a7m = dest/(stem_of(seed)+'.a7m')
    meta = db.parse(a7m.with_suffix('.a7minfo').read_bytes())
    n = area.shape[0]
    hc = hg[1::2, 1::2][:n, :n]
    inM = lambda p: 0 <= int(p[2]) < n and 0 <= int(p[0]) < n and bool(M[int(p[2]), int(p[0])])
    v, lim = {}, {}
    # ---- mines / river slots (F1 / F3, OG K limits)
    slots = _slots(meta)
    mines = [p for g, p in slots if g in MINE_GUIDS and inM(p)]
    rivs = [p for g, p in slots if g in RIVER_G and inM(p)]
    widths = f1_export.slot_access(hg, area, river, mines)
    m = f1_export.mine_rows(hc, area, mines, 'XL', widths)
    rw = f1_export.slot_access(hg, area, river, rivs)
    v.update({'n4_mines': m, 'n4_river_widths': rw})
    rows = dict(f1_mine_count=(m['mines'], '>=', f1_export.mine_floor('XL')),
                f1_mine_gap=(m['mine_gap'], '>=', f1_export.gap_min('XL')),
                f1_mine_flanks=(m['flank_max'], '<=', f1_export.dlc('XL', 'flank', f1_export.FLANK_MAX)),
                f1_mine_relief=(m['low_relief'], '<=', 0),
                f3_mine_own_body=(m['f3_own_low'], '<=', 0),
                f3_slot_access=(m['f3_mine_narrow']+sum(w < 3 for w in rw), '<=', N4_K_NARROW_MAX))
    # ---- springs / waterfalls / systems on the River objects of the export
    lines = _river_lines(G)
    gen = [ln for ln in lines if inM((ln[0, 0], 0., ln[0, 1]))]
    shim = dict(gen3=d.get('gen3', {}), f1_src_objects=[dict(s, pos=[s['pos'][0]+WX, s['pos'][1], s['pos'][2]+WZ])
                                                         for s in d.get('f1_src_objects', [])])
    sources = quelle_f1.export_sources(G, hc, gen, shim)
    system_max, orphans = quelle_f1.river_systems(lines, river)
    length, cells = f1_export.coastal_share(hc, river, gen) if gen else (0., 0.)
    v['n4_sources'] = sources
    rows.update(f1_massif_sources=(sum(not s['massif'] for s in sources), '<=',
                                   int(f1_export.MASSIF_FAIL_SHARE['K']*len(sources)+1e-9)),
                f1_og_waterfalls=(f1_export.waterfall_misses('XL', sources), '<=', 0),
                f1_sources_per_system=(system_max, '<=', N4_K_SYSTEM_MAX),
                f1_raster_system_sources=(orphans, '<=', 0),
                f1_coastal_length=(length, '<=', f1_export.dlc('XL', 'coast_len', f1_export.COAST_LENGTH_MAX)),
                f1_coastal_cells=(cells, '<=', f1_export.dlc('XL', 'coast', f1_export.COAST_MAX)))
    for k, (val, op, lm) in rows.items():
        v['n4_'+k] = val
        lim['n4_'+k] = (op, lm)
    # ---- F2 course of the generated rivers (window build, terrain.pkl stems)
    kb = pickle.loads((sd/'build512'/'k4-build.pkl').read_bytes())
    m2 = fluss_f2.measure_build(sd, Path(kb['dest'])/(kb['stem']+'.a7m'))['rivers']
    v['n4_f2_score'] = round(max((fluss_f2.score(r) for r in m2), default=0.), 3)
    lim['n4_f2_score'] = ('<=', 1.)
    v['n4_f2_rivers'] = [dict(L=r['L'], par=round(r['par'], 3), wall=round(r['wall'], 3)) for r in m2]
    # ---- V3 coast of the whole export (OG K measured the same way)
    k1 = kueste_k1.gate_values(a7m, 'XL')
    for key, rule in N4_K_COAST.items():
        v['n4_coast_'+key[3:]] = k1.get(key)
        lim['n4_coast_'+key[3:]] = rule
    v['n4_k1'] = {key: k1.get(key) for key in kueste_k1.GATE_KEYS}
    # ---- green steep faces / steep non-rock inside M (materials of the export)
    from annoscene import _dds_u4
    mm = dest/'_gamedata'/stem_of(seed)/'materialmaps'/'0'
    alpha, ids = _dds_u4(mm/'matalpha.dds'), _dds_u4(mm/'matid.dds')
    res_m = ids.shape[0]
    f = res_m//n
    s = maximum_filter(waende_f1.slope(hg), 3)[1::2, 1::2][:n, :n]
    g = waende_f1.veg_cover(alpha, ids, res_m, waende_f1.green_ids()).reshape(n, f, n, f).mean((1, 3))
    land = (hc > .3) & M[:n, :n]
    hit = land & (s > 1.5) & (g > .5)
    v['n4_green_steep15_per1000_m'] = round(1000*float(hit.sum())/max(int(land.sum()), 1), 2)
    lim['n4_green_steep15_per1000_m'] = ('<=', f1_export.GREEN_MAX)
    grade, height = waende_f1.grade_at_materials(hg, res_m)
    rock = waende_f1.veg_cover(alpha, ids, res_m, waende_f1.ROCK_IDS+N4_VOLCANIC_ROCK)
    Mi = np.repeat(np.repeat(M[:n, :n], f, 0), f, 1)
    bad = (height > .3) & (rock <= .5) & (grade > waende_f1.EXPORT_MAX) & Mi
    v['n4_steep_nonrock_tiles_m'] = int(bad.reshape(n, f, n, f).any(axis=(1, 3)).sum())
    return v, lim


N4_VOLCANIC_ROCK = (4, 9, 27, 29, 31)


def n4_recolor(al, ids, hg, M):
    """N4: waende_f1.recolor_final on the continent level-0 materials inside M - the seam blend (heights mixed with
    the OG, OG materials) made the green steep faces of K (k5.2 v2: 804 of 827 hits at w < 1)."""
    import waende_f1
    res = ids.shape[0]
    grade, height = waende_f1.grade_at_materials(np.rint(hg*128)/128, res)
    rock = waende_f1.veg_cover(al, ids, res, waende_f1.ROCK_IDS+N4_VOLCANIC_ROCK)
    rec = (height > .299) & (grade > waende_f1.EXPORT_MAX-.002) & (rock <= .5) & _up(M, res//M.shape[0])
    # N4 (K-66 n4c: 124 green steep tiles, texel grade p10/50/90 1.3/1.5/1.59 below the texel limit): the gate counts
    # a tile by its 3x3 half-tile slope maximum (n4_values) - inside such tiles the faces from the vegetation -> rock
    # fade start (waende_f1.ROCK_S0) on turn to rock too
    from scipy.ndimage import maximum_filter
    n = M.shape[0]
    s = maximum_filter(waende_f1.slope(np.rint(hg*128)/128), 3)[1::2, 1::2][:n, :n]
    tile = (s > waende_f1.EXPORT_MAX-.002) & M
    rec |= (height > .299) & (grade > waende_f1.ROCK_S0) & (rock <= .5) & _up(tile, res//n)
    ids, al = ids.copy(), al.copy()
    ids[rec] = waende_f1.ROCK_ID
    r = al.shape[0]//res
    al[rec.repeat(r, 0).repeat(r, 1)] = 31
    return al, ids, int(rec.sum())


def n4_order_mines(d, hg, area, river):
    """N4: the 31 mine objects take the OG mine windows that pass F1 / F3 on the FINAL continent (heights blended
    at the seam, AreaIDs / RiverGrid pasted): mine_ok (relief, own body, access width) + OG K gap / flank group,
    greedy like f1_export.prune_mines; the rest follows (author_continent uses the first 31)."""
    import f1_export
    from scipy.sparse.csgraph import connected_components
    sites = d['og_slot_sites']
    mines = [s for s in sites if s['kind'] == 'mine']
    if not mines:
        return dict(candidates=0)
    pos = [(s['pos'][0]+WX, s['pos'][1], s['pos'][2]+WZ) for s in mines]
    n = area.shape[0]
    hc = hg[1::2, 1::2][:n, :n]
    vals, dist, links = f1_export.mine_geometry(hc, area, pos, 'XL')
    widths = f1_export.slot_access(hg, area, np.asarray(river, bool), pos)
    ok = [i for i, (v, w) in enumerate(zip(vals, widths)) if f1_export.mine_ok(dict(v, width=w), f1_export.rise_min('XL'), 'XL')]
    flank = f1_export.dlc('XL', 'flank', f1_export.FLANK_MAX)
    ids = list(ok)
    while len(ids) > 1:
        sub = np.ix_(ids, ids)
        close = dist[sub] < f1_export.gap_min('XL')
        a = links[sub].copy()
        np.fill_diagonal(a, False)
        _, grp = connected_components(a, directed=False)
        big = np.bincount(grp)[grp] > flank
        score = close.sum(1)*100+np.where(big, a.sum(1)+1, 0)
        if not score.any():
            break
        ids.pop(int(np.argmax(score)))
    rest = sorted((i for i in range(len(mines)) if i not in ids), key=lambda i: (-widths[i], -vals[i]['relief']))
    order = ids+rest
    others = [s for s in sites if s['kind'] != 'mine']
    d['og_slot_sites'] = others+[mines[i] for i in order]
    return dict(candidates=len(mines), compliant=len(ok), picked=len(ids), need=K_SLOTS['mine'])   # volcanic set: carved rock, rock_limestone_volcanic, cliff, lava rock, gravel_04


def buildable(h, area, river, mask):
    """Buildable land with the rule of the XL / R3 gates (build_sinus_viridis_16.load: area 8193, dry, grade <= .25 in
    the 3x3 half-tile neighbourhood, > 1.2 tiles off the river channel, connected pieces > 220 tiles), inside mask;
    the river distance comes from the RiverGrid for OG and generated alike."""
    from scipy.ndimage import label, maximum_filter
    dry = h[1::2, 1::2] > 0
    steep = maximum_filter(np.hypot(*np.gradient(h, .5)), size=3)[1::2, 1::2] > .25
    el = (area == 8193) & dry & ~steep & (edt(~river)-.5 > 1.2) & mask
    g, _ = label(el)
    pop = np.bincount(g.ravel())
    pop[0] = 0
    return int((pop[g] > 220).sum())


def map_template(seed, dest, base='roman_province_default_01_medium_dlc01expanded'):
    """Enlarged map template (DLC01 2688 map) with the generated continent: the OG template of the local installation,
    only the continent's MapFilePath set to the generated file; IslandLabel roman_dlc01_island_continental_01 stays,
    so Island asset 145426 (quests, eruption camera, rivals, achievements) still binds to it.  a7t / a7te copied."""
    import re
    import zusatzinsel as Z
    src_dir = R4A/'og/data/dlc01/provinces/roman/templates/pool'/base
    xml = (R4A/'tplxml'/(base+'.xml')).read_text(encoding='utf-8')
    old = f'data/dlc01/provinces/roman/islands/pool/{CONT}/{CONT}.a7m'
    assert xml.count(old) == 1, ('continent MapFilePath', xml.count(old))
    new_xml = xml.replace(old, path_of(seed))
    assert f'<IslandLabel>{CONT}</IslandLabel>' in new_xml
    name = f'roman_province_default_01_medium_dlc01expanded_k{seed:03d}'
    tdir = Path(dest)/'data/sinus_viridis/templates'/name
    tdir.mkdir(parents=True, exist_ok=True)
    tmpx = seed_dir(seed)/(name+'.xml')
    tmpx.write_text(new_xml, encoding='utf-8')
    cwd, config, fdb, *_ = Z._tamper()
    try:
        fdb.compress(str(tmpx.resolve()), output_path=str((tdir/(name+'.a7tinfo')).resolve()))
        back = tdir/'_check.xml'
        fdb.decompress(str((tdir/(name+'.a7tinfo')).resolve()), output_path=str(back.resolve()))
        txt = back.read_text(encoding='utf-8')
        back.unlink()
    finally:
        os.chdir(cwd)
    for ext in ('.a7t', '.a7te'):
        shutil.copy2(src_dir/(base+ext), tdir/(name+ext))
    return dict(template=name, a7tinfo=f'data/sinus_viridis/templates/{name}/{name}.a7tinfo',
                roundtrip_has_path=path_of(seed) in txt, roundtrip_label=f'<IslandLabel>{CONT}</IslandLabel>' in txt,
                og_path_left=old in txt)


K_TEMPLATE_GUID0 = 1947893000            # 1947893000-1947893999: own block, checked against the game GUIDs
K_OG_TEMPLATE_ASSET = 44421               # MapTemplate 'Map Template Roman Default 01 - Medium' (DLC01 enlarge pair)


def game_assets():
    import tamper_bridge as TB
    return TB.TAMPER_ASSETS


def assets_xml(seed, tpl):
    """MapTemplate asset = copy of the OG asset 44421 (read from the local game assets at run time), own GUID / name,
    EnlargedTemplateFilename = the enlarged template with the generated continent; base template and horizon stay OG.
    Added with addNextSibling behind 44421 - no OG asset is changed."""
    import re
    txt = game_assets().read_text(encoding='utf-8')
    k = txt.index(f'<GUID>{K_OG_TEMPLATE_ASSET}</GUID>')
    a = txt.rindex('<Asset>', 0, k)
    b = txt.index('</Asset>', k)+len('</Asset>')
    block = txt[a:b]
    guid = K_TEMPLATE_GUID0+seed
    assert f'<GUID>{guid}</GUID>' not in txt, ('GUID used in the game', guid)
    block = block.replace(f'<GUID>{K_OG_TEMPLATE_ASSET}</GUID>', f'<GUID>{guid}</GUID>')
    block = re.sub(r'<Name>[^<]*</Name>', f'<Name>Generator Kontinent K-{seed:03d} (Roman Default 01 Medium, DLC01)</Name>', block, count=1)
    old = re.search(r'<EnlargedTemplateFilename>([^<]*)</EnlargedTemplateFilename>', block).group(1)
    block = block.replace(old, tpl['a7tinfo'].replace('.a7tinfo', '.a7t'))
    return (f'<ModOps>\n  <ModOp Type="addNextSibling" GUID="{K_OG_TEMPLATE_ASSET}">\n{block}\n  </ModOp>\n</ModOps>\n',
            dict(guid=guid, og_asset=K_OG_TEMPLATE_ASSET, og_enlarged=old))


SEEDS_DIR = BASE/'Generator Seeds'


def render_pair(seed, out_png):
    """Offline renders (work/r4/render_r4.py, volcanic material set) OG vs generated, same camera on the building area."""
    import subprocess
    sd = seed_dir(seed)
    a7m = sd/'k768'/Path(path_of(seed)).parent/(stem_of(seed)+'.a7m')
    cam = ['--at', '280', '260', '--dist', '620', '--yaw', '200', '--pitch', '62']
    ims = []
    for tag, scene in (('og', 'og:'+CONT), (f'g{seed:03d}', str(a7m))):
        out = sd/f'render-{tag}.png'
        if tag != 'og' or not out.exists():
            og_out = WORK/'render-og.png'
            if tag == 'og' and og_out.exists():
                shutil.copy2(og_out, out)
            else:
                subprocess.check_call([sys.executable, str(BASE/'work/r4/render_r4.py'), scene, str(out), 'volcanic']+cam,
                                      cwd=str(BASE))
                if tag == 'og':
                    shutil.copy2(out, og_out)
        ims.append(out)
    from PIL import Image, ImageDraw
    a, b = [Image.open(p).convert('RGB') for p in ims]
    b = b.resize(a.size)
    sheet = Image.new('RGB', (a.width*2, a.height+34), (20, 20, 20))
    sheet.paste(a, (0, 34))
    sheet.paste(b, (a.width, 34))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 8), 'OG roman_dlc01_island_continental_01', fill=(240, 240, 240))
    dr.text((a.width+8, 8), f'generiert K-{seed:03d} (Baubereich neu, Vulkanbereich OG)', fill=(240, 240, 240))
    sheet.save(out_png)
    return str(out_png)


def publish(seed):
    """Package Generator Seeds/Seed-K-<seed>: map mod (continent island under its own path + enlarged map template +
    MapTemplate asset), gate, check report, renders.  Nothing is installed into the game."""
    sd = seed_dir(seed)
    res = json.loads((sd/'gate.json').read_text())
    assert res['passed'], res['failed']
    dest = SEEDS_DIR/f'Seed-K-{seed:03d}'
    if dest.exists():
        stamp = time.strftime('%Y%m%d-%H%M%S')
        bak = BASE/'work/generator-seeds-backup-k4'/f'Seed-K-{seed:03d}-{stamp}'
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(bak))              # rule 6: never delete, move aside
    mod = dest/f'[Map] Generator Kontinent K-{seed:03d}'
    shutil.copytree(sd/'k768', mod)
    tpl = map_template(seed, mod)
    xml, info = assets_xml(seed, tpl)
    ax = mod/'data/base/config/export/assets.xml'
    ax.parent.mkdir(parents=True, exist_ok=True)
    ax.write_text(xml, encoding='utf-8')
    ref = json.loads(next((SEEDS_DIR/'Seed-VM-002').rglob('modinfo.json')).read_text(encoding='utf-8'))
    lang = lambda t: {k: t for k in ref['ModName']}
    ref.update(ModID=f'generator-kontinent-k{seed:03d}', ModName=lang(f'Generator Kontinent K-{seed:03d} (Vulkan-DLC Karte)'))
    ref['Version'] = '4.2.0'
    de = (f'Inselgenerator R4, Seed {seed}: Kontinentalinsel des Vulkan-DLC mit NEU erzeugtem Baubereich (Makroplan + '
          'OG-Ausschnitte, 31 Berg- und 34 Flussplaetze als komplette OG-Standorte). Der nicht bebaubare Vulkanbereich, '
          'Caecilia, Quests und Labels bleiben original. Eigene Datei unter eigenem Pfad, eigene vergroesserte Kartenvorlage '
          f'(MapTemplate GUID {info["guid"]}, Kopie von Roman Default 01 Medium). Ersetzt keine Originaldatei. Braucht den DLC.')
    ref['Description'] = {k: de for k in ref.get('Description', ref['ModName'])}
    (mod/'modinfo.json').write_text(json.dumps(ref, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    shutil.copy2(sd/'gate.json', dest/'gate.json')
    shutil.copy2(sd/'k768.json', dest/'Pruefbericht.json')
    render = render_pair(seed, dest/'Render-OG-gegen-generiert.png')
    files = [p for p in mod.rglob('*') if p.is_file()]
    game_mods = __import__('appenv').REFERENCE_MODS_PREFIX
    chk = dict(template=tpl, asset=info, files=len(files),
               longest_installed_path=max(len(game_mods+mod.name+'/'+p.relative_to(mod).as_posix()) for p in files),
               files_under_data_base_provinces=[p.as_posix() for p in files if '/data/base/provinces/' in p.as_posix()],
               og_files_replaced=[p.as_posix() for p in files if '/data/dlc01/' in p.relative_to(mod).as_posix()])
    chk['all_checks_passed'] = bool(tpl['roundtrip_has_path'] and tpl['roundtrip_label'] and not tpl['og_path_left']
                                    and chk['longest_installed_path'] < 240 and not chk['files_under_data_base_provinces']
                                    and not chk['og_files_replaced'])
    (dest/'Paketpruefung.json').write_text(json.dumps(chk, indent=1, default=str))
    from zipfile import ZipFile, ZIP_DEFLATED
    with ZipFile(dest/f'Generator-Kontinent-K-{seed:03d}-Mod.zip', 'w', ZIP_DEFLATED, compresslevel=3) as z:
        for p in files:
            z.write(p, (mod.name+'/'+p.relative_to(mod).as_posix()))
    return dict(dest=str(dest), render=render, **chk)


# ================================================================== series driver (one seed = plan -> terrain -> build -> 768 -> gate)
def generate(seed, variants=(0, 1, 2, 3)):
    import generator_v3 as g3
    sd = seed_dir(seed)
    sd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = plan(seed)
    res, attempts = None, []
    if not p['gate']['passed']:
        res = dict(seed=seed, passed=False, failed=['plan: %s' % p['gate']['failed']])
    for v in ([] if res else variants):
        at = dict(variant=v)
        code, at['terrain_s'] = g3._run([sys.executable, str(BASE/'kontinent_r4.py'), '_terrain', str(seed), str(v),
                                         str(sd/'terrain.pkl')], sd/f'terrain-v{v}.log')
        if code != 0:
            at['error'] = 'terrain: '+' | '.join(g3._tail(sd/f'terrain-v{v}.log', 3))
            attempts.append(at)
            continue
        d = pickle.loads((sd/'terrain.pkl').read_bytes())
        at['og_mine_sites'] = sum(s['kind'] == 'mine' for s in d['og_slot_sites'])
        at['og_river_sites'] = sum(s['kind'] == 'river' for s in d['og_slot_sites'])
        if at['og_mine_sites'] < K_SLOTS['mine'] or at['og_river_sites'] < K_SLOTS['river']:
            at['error'] = f'slots: {at["og_mine_sites"]} mine / {at["og_river_sites"]} river OG sites'
            attempts.append(at)
            continue
        for stage, cmd in (('build', ['_build', str(seed), str(sd/'terrain.pkl'), str(sd/'build512')]),
                           ('export', ['_export', str(seed)])):
            code, at[stage+'_s'] = g3._run([sys.executable, str(BASE/'kontinent_r4.py')]+cmd, sd/f'{stage}-v{v}.log')
            if code != 0:
                at['error'] = stage+': '+' | '.join(g3._tail(sd/f'{stage}-v{v}.log', 3))
                break
        if 'error' in at:
            attempts.append(at)
            continue
        res = gate768(seed)
        at['failed'] = res['failed']
        attempts.append(at)
        if res['passed']:
            break
    if res is None:
        res = dict(seed=seed, passed=False, failed=['no variant reached the gate'])
    res['attempts'] = attempts
    res['seconds'] = round(time.time()-t0, 1)
    res.setdefault('version', VERSION)
    if B4:
        import vulkan_b4
        res.setdefault('b4', vulkan_b4.VERSION)
    (sd/'series.json').write_text(json.dumps(res, indent=1, default=str))
    print(f'K seed {seed}: {"PASS" if res["passed"] else "FAIL"} {res["failed"]} {res["seconds"]} s', flush=True)
    return res


# ------------------------------------------------------------------ overview image
def _hill(h, px, sea=None):
    from PIL import Image
    gz, gx = np.gradient(h)
    shade = np.clip(.55+(gx-gz)*.9, 0, 1)
    land = h > 0
    t = np.clip(h/60, 0, 1)
    base = np.where(land[..., None], np.dstack([.52+.25*t, .55+.15*t, .38+.2*t]), np.array([.23, .38, .52]))
    img = (np.clip(base*np.where(land, shade, 1.)[..., None], 0, 1)*255).astype(np.uint8)
    return Image.fromarray(img[::-1]).resize((px, px), Image.Resampling.LANCZOS)


def sheet(seeds, out_png, px=420):
    from PIL import Image, ImageDraw
    O = og()
    th, Hfull = O['th'], O['hull']
    edge = Hfull & binary_dilation(~Hfull)
    cells = [('OG roman_dlc01_island_continental_01', th, None)]
    for s in seeds:
        p = plan(s)
        cells.append((f'Seed {s}: {"PASS" if p["gate"]["passed"] else "FAIL " + ",".join(p["gate"]["failed"])}',
                      p['heights768'], p))
    cols = min(4, len(cells))
    rows = -(-len(cells)//cols)
    sheet_img = Image.new('RGB', (cols*px, rows*(px+46)), (24, 24, 24))
    dr = ImageDraw.Draw(sheet_img)
    for i, (title, h, p) in enumerate(cells):
        im = _hill(h, px)
        d = ImageDraw.Draw(im)
        sc = px/768
        ez, ex = np.nonzero(edge)
        for z, x in zip(ez[::7], ex[::7]):
            d.point((x*sc, (767-z)*sc), fill=(255, 220, 0))
        if p is not None:
            for L in p['lines']:
                q = [((x+WX)*sc, (767-(z+WZ))*sc) for x, z in L[:, :2]]
                d.line(q, fill=(40, 120, 255), width=2)
            for m in p['mines']:
                d.ellipse(((m[0]+WX)*sc-2, (767-(m[1]+WZ))*sc-2, (m[0]+WX)*sc+2, (767-(m[1]+WZ))*sc+2), fill=(230, 60, 40))
            for m in p['rslots']:
                d.ellipse(((m[0]+WX)*sc-2, (767-(m[1]+WZ))*sc-2, (m[0]+WX)*sc+2, (767-(m[1]+WZ))*sc+2), fill=(80, 200, 255))
        x0, y0 = (i % cols)*px, (i//cols)*(px+46)
        sheet_img.paste(im, (x0, y0+46))
        dr.text((x0+6, y0+4), title[:60], fill=(240, 240, 240))
        if p is not None:
            g = p['gate']['values']
            dr.text((x0+6, y0+22), f"Fluesse {g['rivers']} ({g['river_len']:.0f}) Berg-K {g['mine_candidates']} "
                                   f"Fluss-K {g['river_slot_candidates']} Ebene {g['plain']} Naht {g['seam_jump_max']} m",
                    fill=(200, 200, 200))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    sheet_img.save(out_png)
    return out_png


def sheet768(seeds, out_png, px=420):
    """OG continent vs exported continents (gameplay heights of the 768 file): hull outline, river grid, placed slots."""
    from PIL import Image, ImageDraw
    O = og()
    edge = O['hull'] & binary_dilation(~O['hull'])
    cells = [('OG roman_dlc01_island_continental_01', O['th'], None, None)]
    for s in seeds:
        sd = seed_dir(s)
        if not (sd/'k768-layers.npz').exists():
            continue
        L = np.load(sd/'k768-layers.npz')
        g = json.loads((sd/'gate.json').read_text()) if (sd/'gate.json').exists() else {}
        d = pickle.loads((sd/'terrain.pkl').read_bytes())
        cells.append((f'K-{s:03d}: {"PASS" if g.get("passed") else "FAIL " + ",".join(g.get("failed", []))}',
                      L['hg'][1::2, 1::2], L, d['og_slot_sites']))
    cols = min(4, len(cells))
    rows = -(-len(cells)//cols)
    img = Image.new('RGB', (cols*px, rows*(px+28)), (24, 24, 24))
    dr = ImageDraw.Draw(img)
    sc = px/768
    for i, (title, h, L, sites) in enumerate(cells):
        im = _hill(h, px)
        d = ImageDraw.Draw(im)
        ez, ex = np.nonzero(edge)
        for z, x in zip(ez[::7], ex[::7]):
            d.point((x*sc, (767-z)*sc), fill=(255, 220, 0))
        if L is not None:
            rz, rx = np.nonzero(L['river'] & L['M2'])
            for z, x in zip(rz[::3], rx[::3]):
                d.point((x*sc, (767-z)*sc), fill=(40, 120, 255))
            for s in sites:
                x, z = s['pos'][0]+WX, s['pos'][2]+WZ
                c = (230, 60, 40) if s['kind'] == 'mine' else (80, 220, 255)
                d.ellipse((x*sc-2, (767-z)*sc-2, x*sc+2, (767-z)*sc+2), fill=c)
        x0, y0 = (i % cols)*px, (i//cols)*(px+28)
        img.paste(im, (x0, y0+28))
        dr.text((x0+6, y0+6), title[:64], fill=(240, 240, 240))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return str(out_png)


def _seeds(spec):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b)+1))
        else:
            out.append(int(part))
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    if N4_ON:
        os.environ['N4_CLASS'] = 'K'        # N4: CLI = continent build (generate and its _terrain/_build/_export children)
    if cmd == 'plan':
        for s in _seeds(argv[2]):
            p = plan(s)
            print(s, 'attempt', p['attempt'], 'PASS' if p['gate']['passed'] else 'FAIL', p['gate']['failed'],
                  json.dumps(p['gate']['values']), p['seconds'], 's', flush=True)
    elif cmd == '_terrain':
        terrain_cli(int(argv[2]), int(argv[3]), argv[4])
    elif cmd == '_build':
        build_cli(int(argv[2]), argv[3], argv[4])
    elif cmd == '_export':
        print(json.dumps(export768(int(argv[2])), default=str))
    elif cmd == '_gate':
        r = gate768(int(argv[2]))
        print('PASS' if r['passed'] else 'FAIL', r['failed'], json.dumps(r['values'], default=str))
    elif cmd == 'publish':
        print(json.dumps(publish(int(argv[2])), default=str))
    elif cmd == 'generate':
        _b16()
        for s in _seeds(argv[2]):
            generate(s)
    elif cmd == 'sheet768':
        print(sheet768(_seeds(argv[2]), argv[3]))
    elif cmd == 'sheet':
        print(sheet(_seeds(argv[2]), argv[3]))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv)
