"""P5B: early candidate rejection in the map build - the OG-place fit (karte_r5.land_fit / og_envelope, MAX_OVERHANG)
is checked on the layout plans right after the plan phase, before any terrain.

Conservative by construction: a candidate is dropped only when EVERY plan rank the build could use (run_plan rank
0..ranks-1; plans with a plan gate failure are skipped, they are never built) has a land box that - shrunk by SHRINK
tiles on every side - still reaches more than MAX_OVERHANG tiles beyond the OG envelope of the class.  Measured on
the WS + the second PC island cache (source/generator-p5b/results): the final land box (build/layers.npz hc > 0) lies at most
5 tiles inside the land box of the plan rank it was built from, on any side (growth -5 .. +12 tiles); SHRINK = 5 + 4
tiles safety.  Such a candidate can only end as 'passed but does not fit' or 'failed'; both lose the place in
karte_r5.select, so the chosen islands (first passing AND fitting candidates in candidate order) stay the same.
Gates are unchanged; nothing of the island is built, no gate.json is written (the cache keeps its meaning).

Only active in the map build (env P5B_MAP_FIT=1, set by karte_r5.build_island); GUI, series and single builds are
unchanged.  Switch: P5B_OFF=1."""
import json
import os
import time

VERSION = 'p5b.1'
SHRINK = 9                    # tiles: max measured inward shrink plan -> final land box (5) + 4 safety
MARKER = 'p5b.json'


def on():
    return os.environ.get('P5B_OFF') != '1'


def map_mode():
    return on() and os.environ.get('P5B_MAP_FIT') == '1'


def bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def plan_land(size, plan):
    """Land mask of a plan on the island grid (the hc grid of build/layers.npz): XL plans are makro_v2 format and
    scaled by generator_v3.scale_plan, L/M/S(F) plans are already zoomed into the size window (_route_plan)."""
    if size == 'XL':
        import generator_v3 as g3
        return g3.scale_plan(plan)['land']
    return plan['land']


def overhang(env, b, shrink=0):
    """karte_r5.land_fit formula on box b (x0, y0, x1, y1) shrunk by `shrink` tiles on every side."""
    return int(max(env[0]-(b[0]+shrink), env[1]-(b[1]+shrink), (b[2]-shrink)-env[2], (b[3]-shrink)-env[3], 0))


def fit_check(cls, size, seed, run_plan, ranks, max_overhang, env=None):
    """None = some plan rank may give a fitting island (build on); dict = reject before terrain (reason, plans)."""
    if cls == 'K':
        return None
    if env is None:
        import karte_r5
        env = karte_r5.og_envelope(cls)
    if env is None:
        return None
    t0 = time.time()
    rows = []
    for rank in range(ranks):
        p = run_plan(size, seed, rank)
        if p.get('gate_fail'):
            rows.append(dict(rank=rank, gate_fail=[str(x) for x in p['gate_fail']]))
            continue                                   # conservative: look at every further rank as well
        b = bbox(plan_land(size, p))
        if b is None:
            return None
        lb = overhang(env, b, SHRINK)
        rows.append(dict(rank=rank, route=(p.get('P') or {}).get('f2_route'), bbox=b,
                         overhang_plan=overhang(env, b), overhang_min=lb))
        if lb <= max_overhang:
            return None                                # this plan can still give a fitting island
    if not any('bbox' in r for r in rows):
        return None                                    # no buildable plan: the build fails on its own plan gate
    worst = min(r['overhang_min'] for r in rows if 'bbox' in r)
    return dict(version=VERSION, cls=cls, seed=int(seed), envelope=list(env), max_overhang=max_overhang,
                shrink=SHRINK, plans=rows, check_s=round(time.time()-t0, 1),
                reason=f'p5b: no plan fits the OG place (land box > {max_overhang} + {SHRINK} tiles beyond the '
                       f'OG envelope on every plan, min {worst + SHRINK})')


def write_marker(sd, res):
    sd.mkdir(parents=True, exist_ok=True)
    f = sd/MARKER
    tmp = f.with_name(f'{f.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(res, t=time.time()), indent=2, default=str))
    tmp.replace(f)


def read_marker(sd, since):
    """The P5B reject of the child that ran after `since` (epoch seconds), else None (no stale markers)."""
    f = sd/MARKER
    if not f.is_file():
        return None
    try:
        r = json.loads(f.read_text())
    except ValueError:
        return None
    if r.get('version') != VERSION or float(r.get('t', 0)) < since:
        return None
    return r
