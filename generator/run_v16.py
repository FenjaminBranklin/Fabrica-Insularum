"""Terrain stage of the Sinus Viridis pipeline (quilt, rivers, OG coasts, OG slot sites) -> terrain pickle.

    python run_v16.py <seed> [--variant k] [--out <pkl>]   Generator 3: the seed alone decides the island
                                                          (makro_v2 plan -> generator_v3.terrain -> detail below);
                                                          default output work/gen3/s<seed>/terrain.pkl
    python run_v16.py 7 --legacy                          Sinus Viridis 1.12 as accepted (coastline of candidate #2,
                                                          routed rivers) -> work/v16-7.pkl, unchanged behaviour
"""
import os, sys, time, pickle
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))   # N2: own folder (WS or copy)
import numpy as np, island_v16 as iv, rivers_v16 as rv, ogdata
from scipy.ndimage import gaussian_filter as gf2


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i+1]
        del sys.argv[i:i+2]
        return v
    return default


def legacy_rivers(out, seed, rng):
    """1.12: rivers routed by rivers_v16 on the candidate-#2 layout (main river + one tributary)."""
    main, trib = rv.route_rivers(out, out['lay'], rng)
    from scipy.ndimage import distance_transform_edt as edt
    dry = out['h'][1::2, 1::2] > 0; dc = edt(dry); zsd = ogdata.sd(out['lay']['zone'])
    ok = lambda x, z: 0 <= int(z) < 512 and 0 <= int(x) < 512 and zsd[int(z), int(x)] < 1 and dry[int(z), int(x)]
    m = rv.meander(main, rng, ok, 9, 85)
    # leave the plain head-on: cut where the river first nears the sea, then run straight down the slope to the coast
    first = np.flatnonzero([dc[int(z), int(x)] < 8 for x, z in m])
    if len(first):
        cut = first[0]
        gy, gx = np.gradient(gf2(dc, 4))
        tail = [m[cut]]
        for _ in range(80):
            x, z = tail[-1]
            if dc[int(z), int(x)] < .5:
                break
            v = -np.array([gx[int(z), int(x)], gy[int(z), int(x)]]); v /= np.linalg.norm(v)+1e-9
            tail.append(tail[-1]+v*.5)
        hh = out['h']
        for _ in range(60):
            x, z = tail[-1]
            if hh[int(2*z), int(2*x)] < -.5:          # end at the shoreline (OG mouths: last point at ~0 m)
                break
            tail.append(tail[-1]+v*.5)
        m = rv.resample(np.vstack([m[:cut], np.array(tail)]), .5, 2.)
    tr = rv.meander(trib, rng, ok, 7, 70)
    from scipy.spatial import cKDTree
    # join where the tributary first reaches the (meandered) main river - no overshoot past it
    dm, _ = cKDTree(m).query(tr)
    hit = np.flatnonzero(dm < 3.)
    if len(hit):
        tr = tr[:hit[0]+1]
    _, j = cKDTree(m).query(tr[-1]); tr = np.vstack([tr, m[j]])
    paths = [m, rv.resample(tr, .5, 1.)]
    widths = [rv.width_profile(paths[0], rng, mouth=True), rv.width_profile(paths[1], rng)]
    # the tributary narrows into the junction like the OG side arms
    widths[1] = np.clip(widths[1]*.82, 3., 5.6)
    rv.carve(out, paths, widths=widths)
    return paths, widths


def detail(out, isl, seed, rng, size=None):
    """Everything after the river carve - identical for 1.12 and Generator 3 (all streams from the seed)."""
    import coast_v17
    print('shoreline tidied (half-tile cells)', coast_v17.tidy_shoreline(out))
    print('bay shore smoothed tiles', coast_v17.smooth_bays(out))
    # no inland ponds: land below 0.12 m that is neither connected to the open sea nor part of a river
    from scipy.ndimage import label as lab, binary_dilation
    hh = out['h']; low = hh < .12
    cc, _ = lab(low); seaid = np.unique(cc[hh < -2]); seaid = seaid[seaid > 0]
    pond = low & ~np.isin(cc, seaid) & (out['river_dist'] > 4.5)
    if pond.any():
        lift = gf2(binary_dilation(pond, iterations=4).astype(float), 2)
        out['h'] = np.where(lift > 0, np.maximum(hh, .12+.25*lift), hh)
    print('pond cells lifted', int(pond.sum()))
    # v1.9: flat beach (bays) or cliff (everywhere else) - no dune ramps
    import coast_v19
    import coast_og        # v1.9b: OG cliff strips instead of the synthetic cliff profile
    # v1.11: whole OG massif sections (no stretching) on the cliff coast, whole OG bay sections in the harbour bays
    import coast_v111
    from grund_g1 import trace
    trace(out, 'd-coast')
    print('og massifs', coast_v111.massifs(out, isl, np.random.default_rng(seed+13), coast_v19.cliff_weight(out)))
    print('og needles', coast_v111.needles(out, isl, np.random.default_rng(seed+19), coast_v19.cliff_weight(out)))
    print('bay beaches', coast_v19.bay_beaches(out))
    print('og bays', coast_v111.bays(out, isl, np.random.default_rng(seed+17),
                                     lambda hh: coast_v19._bay(out['lay'], hh.shape, 2)))
    out['og_keep_mats'] = True
    trace(out, 'd-ogmassif-bays')
    rv.paint_rivers(out, isl, rng)
    print('shore', coast_v19.shore(out, np.random.default_rng(seed+9)))
    if 'optik_r1' in out:               # K1 (report k1-kueste): OG coast profile - foot, beach, shallow shelf, rocks
        import kueste_k1                # ONE exchangeable call (A1 may rebuild everything around it)
        print('k1 coast', kueste_k1.apply(out, isl, seed), flush=True)
    # v1.12: whole OG slot sites instead of own slot positions (1.7-1.11 lost most slots at map creation):
    # OG mine windows at our mountain foot, OG river sections spliced into our river with the OG centre line
    trace(out, 'd-shore-k1')
    import quelle_f1                  # F1 Zusatz: every spring = OG spring section with waterfall objects (pos-og-quelle)
    import module_m1
    import muendung_g2
    import f1_export                  # N4: F1-F3 also for the DLC classes VM / VS / K (f1_export.SIZES)
    g2_size = f1_export.klass(size) in muendung_g2.SIZES
    g2_springs = muendung_g2.basin_springs(size)
    if size in f1_export.SIZES and not f1_export.waterfalls(size):
        # N4: OG VS (small_01) river starts without waterfall objects -> plain spring in the massif, no OG graft
        out['gen3']['f1_waterfall'] = dict(on=quelle_f1.ON, version=quelle_f1.VERSION, sources=0, skipped=[], done=[],
                                           objects=0, n4='VS: no OG DLC waterfall')
        out['f1_src_objects'] = []
    elif g2_springs or size in f1_export.SIZES:
        # G2: every river head = an M1 library spring (OG basin + waterfall + spray + rock, rotated, blended)
        m1_springs = g2_springs or module_m1.ON
        out['gen3']['f1_waterfall'] = (module_m1.apply_springs(out, require_basin=g2_springs) if m1_springs
                                       else quelle_f1.apply(out))
        if f1_export.klass(size) == 'VM' and g2_springs and not out['gen3']['f1_waterfall']['done']:
            # VM carries one river. Keep the existing volcanic donor as a fit
            # fallback if neither strong basin fits the plan's source.
            out['gen3']['f1_waterfall'] = quelle_f1.apply(out)
        print('f1 waterfall springs', {k: v for k, v in out['gen3']['f1_waterfall'].items() if k != 'done'}, flush=True)
        if m1_springs and (f1_export.klass(size) != 'VM' or out['gen3']['f1_waterfall'].get('g2')):
            print('m1 springs', out['gen3']['f1_waterfall']['done'], flush=True)
        if module_m1.ON:
            out['gen3']['m1_massif'] = module_m1.apply_massif(out)
            print('m1 massif', out['gen3']['m1_massif'], flush=True)
    if out.get('river_paths') and g2_size and muendung_g2.ON:
        if os.environ.get('G2_DUMP'):     # research: terrain dict before the mouth stage (offline fit iterations)
            with open(os.path.join(os.environ['G2_DUMP'], 'g2-before-mouths-%d.pkl' % seed), 'wb') as fh:
                pickle.dump(dict({k: v for k, v in out.items() if k != 'tg'}, _size=size), fh)
        out['gen3']['g2_mouths'] = muendung_g2.apply(out, seed, size)
        if out['gen3']['g2_mouths']['done']:
            quelle_f1._river_dist(out)
        print('g2 mouths', out['gen3']['g2_mouths'], flush=True)
        mouths = out['gen3']['g2_mouths']
        if len(mouths['done']) < mouths['target']:
            raise RuntimeError('G2: the selected waterfall-mouth count has no fitting cliff-bay layout')
    trace(out, 'd-springs')
    import slots_v112
    import grund_g1
    if out.get('g1_plain_dist') is not None:
        out['g1_plain_dist'] = grund_g1.river_plain_ok(out)
    grund_g1.install_river_pick()     # G1: validate native windows on a probe transplant
    out['g1_detail_seed'] = seed
    print('og slot sites', slots_v112.transplant(out, np.random.default_rng(seed+29)), flush=True)
    out.pop('g1_detail_seed', None)


def _shape(out, isl, paths, widths, parents, seed, rng, size, optics):
    import generator_v3 as g3
    from grund_g1 import trace
    trace(out, 'start')

    if paths:
        import muendung_g2
        from f1_export import klass
        if klass(size) in muendung_g2.SIZES and muendung_g2.ON:
            # Detail retries alter the terrain, while the island seed keeps the waterfall draw.
            print('g2 plan', muendung_g2.plan(out, paths, parents, out['gen3'].get('seed', seed), widths), flush=True)
        g3.carve_lines(out, paths, widths, parents)
    else:
        out['river_paths'] = []
        out['river_dist'] = np.full(out['h'].shape, 99.)
    import slots_a3                   # A3: OG river-site stretches reserved, OG bank around them (before slots)
    out['gen3']['a3_rivers'] = slots_a3.reserve_rivers(out, size)
    print('a3 rivers', out['gen3']['a3_rivers'], flush=True)
    import grund_g1                   # G1: spurs the valley cut off stay no knolls below the OG massif minimum
    out['gen3']['g1_valley_knolls'] = grund_g1.valley_knolls(out)
    print('g1 valley knolls', out['gen3']['g1_valley_knolls'], flush=True)
    trace(out, 'carve')
    out['river_point_ok'] = g3.river_point_ok(out)
    import grund_g1                   # G1: river slot stretches only next to the walkable plain (every slot level)
    out['g1_plain_dist'] = grund_g1.river_plain_ok(out)
    if out['g1_plain_dist'] is not None:
        print('g1 river points next to the plain', [int(grund_g1.plain_mask(out, P).sum()) for P in out['river_paths']],
              flush=True)
    print('river points fit for OG sections', [int(o.sum()) for o in out['river_point_ok']], flush=True)
    # R1 optics (report r1-optik): coast cut-outs without straight sea-side edges, river curves/bed/mouth
    # like OG.  Generator only - the --legacy path (Sinus Viridis 1.12) stays bit-identical.
    out['optik_r1'] = optics
    # all detail streams depend on (seed, variant) only; variant 0 keeps the plain seed offsets
    detail(out, isl, seed, rng, size)
    trace(out, 'detail')
    if out['optik_r1']:
        import optik_r1
        if 'optik_r1' not in out['gen3']:
            out['gen3']['optik_r1_seabed'] = optik_r1.soften_seabed(out)
            out['gen3']['optik_r1'] = optik_r1.finish_rivers(out, seed) if paths else dict(rivers=0)
        print('optik r1 rivers', out['gen3']['optik_r1'], flush=True)
    trace(out, 'optik')
    out['gen3']['ring_area_fixed'] = g3.ring_area_fix(out)
    print('steep OG ring cells set to area 1', out['gen3']['ring_area_fixed'], flush=True)
    import plateau_b3                 # B3 fix 2: mesas above every aqueduct source lowered (report b3-plateaus)
    if plateau_b3.B3['on'] and plateau_b3.B3_SHAVE['on'] and (out['gen3'].get('b3') or
                                                               out['gen3'].get('b3_size') in plateau_b3.REACH_SIZES):
        out['gen3']['b3_shave'] = plateau_b3.shave(out)
        print('b3 shave', out['gen3']['b3_shave'], flush=True)
    trace(out, 'shave')
    import zugang_f3                  # F3: ramp/gap from every river/mine slot below the OG access width to the land
    import f1_export
    if size in f1_export.SIZES:
        # When a waterfall changes the packing of river windows, use the existing
        # F3 corridor solver on tight river approaches. Check source bodies and all mine access.
        river_only = bool(out.get('g2_mouths')) and not zugang_f3.CARVE_ON
        out['gen3']['f3_access'] = zugang_f3.carve_access(out, size, river_only=river_only)
        print('f3 access', {k: v for k, v in (out['gen3']['f3_access'] or {}).items() if k != 'passes'},
              [(p['bad'], p.get('carved')) for p in (out['gen3']['f3_access'] or {}).get('passes', [])], flush=True)
    trace(out, 'f3carve')
    import waende_f1                  # F1: no vertical grass walls (talus outside rock, steep vegetation -> rock)
    out['gen3']['f1_walls'] = waende_f1.fix(out, strict=size in f1_export.SIZES)
    print('f1 walls', out['gen3']['f1_walls'], flush=True)
    trace(out, 'walls')
    import fluss_f1                   # F1: springs on the finished terrain (report)
    out['gen3']['f1_sources_after'] = fluss_f1.report_after(out) if size in f1_export.SIZES else dict(on=False)
    print('f1 sources after', out['gen3']['f1_sources_after'], flush=True)


def finish_terrain(base, isl, paths, widths, parents, seed, rng, size, optics):
    """Retry shaping from the quilt after dropping any unusable spring and its tributaries."""
    from copy import deepcopy
    import f1_export
    import fluss_f1
    import muendung_g2
    import quelle_f1

    f1_audit = size in f1_export.SIZES and fluss_f1.ON and quelle_f1.ON
    g2_audit = muendung_g2.basin_springs(size)
    enabled = f1_audit or g2_audit
    active = list(range(len(paths)))
    lifted = set()
    removed = []
    while True:
        if enabled:
            out = deepcopy({k: v for k, v in base.items() if k != 'tg'})
            out['tg'] = base['tg']
        else:
            out = base
        remap = {old: new for new, old in enumerate(active)}
        downstream = [remap.get(parents[i]) for i in active]
        out['gen3']['kept_parents'] = downstream
        if lifted:
            out['g2_spring_lift'] = {remap[i]: 1.25 for i in lifted if i in remap}
        _shape(out, isl, [paths[i] for i in active], [widths[i] for i in active], downstream,
               seed, deepcopy(rng) if enabled else rng, size, optics)
        if not enabled:
            break
        if f1_export.keep_rivers(size):
            break                     # N4: K / VS keep every river (OG DLC springs, f1_export.MASSIF_FAIL_SHARE)
        grafts = out['gen3']['f1_waterfall']
        bad = dict(grafts['skipped'])
        if f1_audit:
            audit = out['gen3']['f1_sources_after']
            if g2_audit and (f1_export.klass(size) != 'VM' or grafts.get('g2')):
                grafted = {d['path'] for d in grafts.get('done', [])}
                retry = {active[r['path']] for r in audit['sources'] if not r['ok'] and r['path'] in grafted} - lifted
                if retry:
                    # Refit an embedded spring once before dropping its whole river system.
                    lifted.update(retry)
                    print('g2 refit springs on the massif', sorted(retry), flush=True)
                    continue
            bad.update({r['path']: 'finished terrain fails massif test' for r in audit['sources'] if not r['ok']})
        curves = out.get('river_curves')
        if curves:
            from optik_r1 import _bezier
            for j, curve in enumerate(curves):
                xyz, _, _ = _bezier(curve['P'], curve['T'])
                if f1_export.waterfalls(size) and quelle_f1.fall_m(xyz[:, [0, 2, 1]]) < quelle_f1.DROP_MIN:
                    bad.setdefault(j, 'finished waterfall does not retain the native drop')
        if not bad:
            break
        dropped = {active[j] for j in bad}
        for i in active:
            if parents[i] in dropped:
                dropped.add(i)
        removed.extend(dict(path=i, reason=bad.get(remap[i], 'downstream path removed')) for i in active if i in dropped)
        active = [i for i in active if i not in dropped]
        print('f1 removed unsuitable rivers', removed, flush=True)
    if enabled:
        out['gen3']['f1_waterfall']['removed'] = removed
    # K selects its final sites after the 768 island has been blended.
    if f1_export.klass(size) != 'K':
        f1_export.prune_mines(out, size)
    return out


def main(size='XL'):
    legacy = '--legacy' in sys.argv
    if legacy:
        sys.argv.remove('--legacy')
    no_optik = '--no-optik' in sys.argv
    if no_optik:
        sys.argv.remove('--no-optik')
    variant = int(_opt('--variant', 0))
    rank = int(_opt('--plan', 0))                 # R2 plan fallback rank (generator_v3.generate)
    target = _opt('--out')
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    t = time.time()
    if legacy:
        out = iv.run(seed, verbose=False)
        isl = ogdata.islands(); rng = np.random.default_rng(seed+5)
        paths, widths = legacy_rivers(out, seed, rng)
        detail(out, isl, seed, rng)
        pkl = iv.Path(target) if target else iv.WORK/f'v16-{seed}.pkl'
        png = iv.WORK/f'v16-{seed}-preview.png' if not target else pkl.with_name(pkl.stem+'-preview.png')
    else:
        import generator_v3 as g3
        out, isl, paths, widths, parents, rng = g3.terrain(seed, variant, rank=rank)
        detail_rank = out['gen3'].get('detail_rank', rank)
        out = finish_terrain(out, isl, paths, widths, parents, seed+1000*variant+100000*detail_rank, rng,
                             size, not no_optik)
        out['gen3']['est_build_tiles'] = g3.est_build(out)
        print('estimated buildable tiles', out['gen3']['est_build_tiles'], flush=True)
        pkl = iv.Path(target) if target else g3.seed_dir(seed)/'terrain.pkl'
        png = pkl.with_name(pkl.stem+'-preview.png')
    pkl.parent.mkdir(parents=True, exist_ok=True)
    print('rivers', [len(p) for p in out['river_paths']], [(round(p[0, 2], 2), round(p[-1, 2], 2)) for p in out['river_paths']],
          'width p10/50/90', [np.percentile(w, [10, 50, 90]).round(1).tolist() for w in widths], round(time.time()-t))
    iv.preview(out, png)
    out['seconds'] = round(time.time()-t, 1)
    pickle.dump({k: v for k, v in out.items() if k != 'tg'}, open(pkl, 'wb'))


if __name__ == '__main__':
    main()
