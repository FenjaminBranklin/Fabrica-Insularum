"""R3b: hard slot rule (tester, 17.11.2026) - every generated island gets AT LEAST as many placed mine and river
slots as the best OG island of its class (maximum over the OG Latium pool islands of that size), and every one of
them is a complete OG site (slots_v112 transplant: OG window / OG river section 1:1, no 1.11 rest positions).

OG maxima (work/r3/og-sizes.json, slot objects in the island): XL 18 mine (XL01) / 13 river, L 12 (L09) / 12,
M 9 / 7 (M04), S 5 / 2.  The templates carry fewer slot objects (XL04 10 / 13, L01 9 / 12), so:

  terrain  slots_v112.transplant runs with the class targets.  River sections: the old score-greedy choice first
           (unchanged result whenever it already reaches the target); if it falls short, the same OG-section
           matcher with stepwise looser fit tolerances and a packing order (earliest section end along each river
           first, which maximises the number of non-overlapping sections); the strictest level that reaches the
           target wins.  Mine windows: the old choice, then a closer spacing (cores still apart) if short.
  build    the template gets additional slot objects before objects are authored: an existing mine slot of the
           template is cloned together with its WorkArea, its ObjectGroup entry (in every AreaManagerData blob
           that lists it) and its a7minfo RandomSlotObjects entry; new object ids are unique and are moved to
           their sector id by objects_v111.reid_sectors like every moved object.  slots_v112.author_objects then
           places every slot object on an OG site.  No 1.11 rest position: a river shortfall is an error.
  gate     og_mine_sites >= target, og_river_sites >= target, own_river_fill == 0, slot objects >= target;
           the cheap pre-gate before the build rejects a terrain variant that does not reach the targets.

Runtime hooks only; slots_v112 / objects_v110 / generator_v3 / groessen_r3 stay byte-identical."""
import inspect
import math
import os
import struct
import textwrap

import ogdata          # noqa: F401  (puts work/python-packages on sys.path)
import numpy as np

SLOT_MIN = {'XL': dict(mine=18, river=13), 'L': dict(mine=12, river=12), 'M': dict(mine=9, river=7),
            'S': dict(mine=5, river=2)}


def slot_targets(size):
    """V2 (decision #879, slots_v2): per-seed draw inside the OG span of the class; #290 class maximum without
    V2_SEED or with V2_SLOTS_OFF=1."""
    import slots_v2
    return slots_v2.targets(size, SLOT_MIN[size])


MINE_GUIDS = (2882, 37926)
RIVER_GUIDS = (2969, 38471)
WA_GUIDS = (26668, 27877)
STATS = {}

# fit tolerances of the OG river section matcher, strict (= slots_v112) -> loose
BASE = dict(P_END=2., P_MAX=3.5, P_COAST=16, P_OTHER=13, P_GAP=6, P_TAKE=19., P_ALLOWED=True, P_ANG=35,
            P_MOUTH=26, P_STEP=2, P_PACK=False)
LEVELS = [dict(),
          dict(P_STEP=1, P_END=3., P_MAX=4.5),
          dict(P_STEP=1, P_END=3., P_MAX=4.5, P_GAP=2, P_MOUTH=16, P_TAKE=16.),
          dict(P_ALLOWED=False, P_STEP=1, P_END=3., P_MAX=4.5, P_GAP=2, P_MOUTH=16, P_TAKE=16., P_COAST=12,
               P_OTHER=10, P_ANG=45),
          dict(P_ALLOWED=False, P_STEP=1, P_END=3.5, P_MAX=5., P_GAP=0, P_MOUTH=16, P_TAKE=14., P_COAST=9,
               P_OTHER=8, P_ANG=45)]
MINE_LEVELS = [dict(), dict(M_TAKE=20.), dict(M_TAKE=19., M_COAST=16, M_RIVER=12)]


def _function_source(module, name):
    """Source text of a top-level function from the module FILE (other hooks may have re-defined it).
    P3 (P3_OFF=1): the text of <name>_ref - the code before P3 - under the original name, so every derived finder
    (here and konstrukt_a1.install_terrain) is the old one."""
    src = inspect.getsource(module)
    if getattr(module, 'P3_ON', True) is False and f'\ndef {name}_ref(' in src:
        a = src.index(f'\ndef {name}_ref(')+1
        b = src.find('\ndef ', a+1)
        return textwrap.dedent(src[a:b if b > 0 else None]).replace(f'def {name}_ref(', f'def {name}(', 1)
    a = src.index(f'\ndef {name}(')+1
    b = src.find('\ndef ', a+1)
    return textwrap.dedent(src[a:b if b > 0 else None])


def _derive(module, name, new_name, edits):
    import slots_v112 as S112
    src = _function_source(module, name)
    for old, new in edits:
        assert src.count(old) == 1, (name, old, src.count(old))
        src = src.replace(old, new)
    g = dict(S112.__dict__)
    exec(compile(src, f'<slots_r3b {new_name}>', 'exec'), g)
    return g[new_name]


_RIVER = []
_MINE = []


def _river_fn():
    """Native river candidates with parameterised fit tolerances and packing order."""
    if not _RIVER:
        import slots_v112 as S112
        gather = _derive(S112, '_river_candidates', '_river_candidates_p', [
            ('def _river_candidates(out, lib, fords, secs, check_blocked):',
             'def _river_candidates_p(out, lib, fords, secs, check_blocked, '
             'P_END, P_MAX, P_COAST, P_OTHER, P_ALLOWED, P_ANG, P_MOUTH, P_STEP):'),
            ("allowed = out.get('river_point_ok')", "allowed = out.get('river_point_ok') if P_ALLOWED else None"),
            ('range(8, len(P)-8, 2)', 'range(8, len(P)-8, P_STEP)'),
            ('(26 if pi == 0 else 14)', '(P_MOUTH if pi == 0 else 14)'),
            ('coast[int(z), int(x)] < 16 or (other is not None and other.query([x, z])[0] < 13)',
             'coast[int(z), int(x)] < P_COAST or (other is not None and other.query([x, z])[0] < P_OTHER)'),
            ('math.radians(35)', 'math.radians(P_ANG)'),
            ('ends.max() > 2. or dd.max() > 3.5', 'ends.max() > P_END or dd.max() > P_MAX'),
            ('coast[int(q[1]), int(q[0])] < 16 for q in mem', 'coast[int(q[1]), int(q[0])] < P_COAST for q in mem'),
        ])
        pick = _derive(S112, 'river_sites', 'river_sites_p', [
            ('def river_sites(out, lib, want, taken, fords, fit_cache=None):',
             'def river_sites_p(out, lib, want, taken, fords, P_END, P_MAX, P_COAST, P_OTHER, P_GAP, P_TAKE, '
             'P_ALLOWED, P_ANG, P_MOUTH, P_STEP, P_PACK, fit_cache=None):'),
            ('cand = _river_candidates(out, lib, fords, secs, fit_cache is None)',
             'cand = _river_candidates_p(out, lib, fords, secs, fit_cache is None, '
             'P_END, P_MAX, P_COAST, P_OTHER, P_ALLOWED, P_ANG, P_MOUTH, P_STEP)'),
            ('    cand = sorted(cand)\n', '    cand = sorted(cand, key=(lambda c: (c[7], c[0])) if P_PACK else None)\n'),
            ('< RIVER_FADE+RIVER_CORE for p in mem', '< P_TAKE for p in mem'),
            ('not (j1+6 < b0 or j0 > b1+6)', 'not (j1+P_GAP < b0 or j0 > b1+P_GAP)')])
        if getattr(S112, 'P7_ON', False):            # P7: batch finder, same candidates (the derived text = reference)
            gather = _p7_gather(gather)
        pick.__globals__['_river_candidates_p'] = gather
        _RIVER.append(pick)
    return _RIVER[0]


def _p7_gather(ref):
    """P7: _river_candidates_p as slots_v112._river_candidates_v with the level's tolerances (same tuples, same
    order); `ref` (the text-derived finder of 92437bd) is the P7_CHECK reference."""
    import slots_v112 as S112
    import p7_fast

    def _river_candidates_p(out, lib, fords, secs, check_blocked, P_END, P_MAX, P_COAST, P_OTHER, P_ALLOWED, P_ANG,
                            P_MOUTH, P_STEP):
        kw = dict(P_END=P_END, P_MAX=P_MAX, P_COAST=P_COAST, P_OTHER=P_OTHER, P_ALLOWED=P_ALLOWED, P_ANG=P_ANG,
                  P_MOUTH=P_MOUTH, P_STEP=P_STEP)
        memo = _P7_MEMO[-1] if _P7_MEMO else None
        key = (id(out), id(lib), tuple(id(s) for s in secs), repr(fords), bool(check_blocked),
               tuple(sorted((k, repr(v)) for k, v in kw.items())))

        def new(*a, **k):
            if memo is not None and key in memo:
                p7_fast.STATS['memo_hits'] = p7_fast.STATS.get('memo_hits', 0)+1
                return memo[key]
            r = S112._river_candidates_v(*a, **k)
            if memo is not None:
                memo[key] = r
            return r
        return p7_fast.checked('_river_candidates_p', ref, new, (out, lib, fords, secs, check_blocked), kw)
    return _river_candidates_p


def _mine_fn():
    if not _MINE:
        import slots_v112 as S112
        _MINE.append(_derive(S112, 'mine_sites', 'mine_sites_p', [
            ('def mine_sites(out, lib, want, taken, rng):',
             'def mine_sites_p(out, lib, want, taken, rng, M_TAKE=2*MINE_FADE-4, M_COAST=22, M_RIVER=16):'),
            ('(coast > 22) & (rd > 16)', '(coast > M_COAST) & (rd > M_RIVER)'),
            ('< 2*MINE_FADE-4 for q in taken', '< M_TAKE for q in taken')]))
    return _MINE[0]


def river_sites(out, lib, want, taken, fords):
    """Same contract as slots_v112.river_sites (returns `chosen`, extends `taken`), but reaches `want` where the
    river can carry it: strictest level first, score order then packing order.
    P7: inside one call the candidate finder gets the same input for the score-order and the packing-order pick of
    a level (same out / lib / fords, the grund_g1 block lists only change between transplant rounds) -> its list is
    computed once per (level tolerances, check_blocked) and given to both picks (river_sites_p only reads it:
    sorted() / list + list make new lists).  P7_OFF=1: computed for every pick as before."""
    _P7_MEMO.append({})
    try:
        return _river_sites(out, lib, want, taken, fords)
    finally:
        _P7_MEMO.pop()


_P7_MEMO = []


def _river_sites(out, lib, want, taken, fords):
    fn = _river_fn()
    best = None
    tried = []
    cache = out.get('g1_river_fits')
    order_by_rims = out.get('g1_rank_rims', True)
    for li, lv in enumerate(LEVELS):
        fit_cache = cache.setdefault((li, order_by_rims), {}) if cache is not None else None
        for pack in ((False,) if li == 0 else (False, True)):
            tk = list(taken)
            chosen = fn(out, lib, want, tk, fords, fit_cache=fit_cache, **dict(BASE, **lv, P_PACK=pack))
            n = sum(len(c[0]['members']) for c in chosen)
            tried.append((li, pack, n))
            if best is None or n > best[0]:
                best = (n, chosen, tk, li, pack)
            if n >= want:
                break
        if best[0] >= want:
            break
    n, chosen, tk, li, pack = best
    taken[:] = tk
    STATS.update(river_level=li, river_pack=pack, river_tries=tried)
    for c in chosen:
        c[7]['r3b_level'] = li
    return chosen


def mine_sites(out, lib, want, taken, rng):
    """B3: the height preference of slots_v112.mine_sites (B3_MINE_HIGH) is halved / dropped before the class
    target would be missed - the slot count rule comes first."""
    import slots_v112 as S112
    fn = _mine_fn()
    best = None
    hi = getattr(S112, 'B3_MINE_HIGH', {'w': 0.})
    w0 = hi['w']
    try:
        for w in ((w0, .75*w0, .5*w0, .25*w0, 0.) if w0 else (0.,)):
            hi['w'] = w
            for li, lv in enumerate(MINE_LEVELS):
                tk = list(taken)
                chosen = fn(out, lib, want, tk, rng, **lv)
                if best is None or len(chosen) > len(best[0]):
                    best = (chosen, tk, li, w)
                if len(chosen) >= want:
                    break
            if len(best[0]) >= want:
                break
    finally:
        hi['w'] = w0
    chosen, tk, li, w = best
    taken[:] = tk
    STATS.update(mine_level=li, b3_mine_weight=w)
    import slots_v2                               # F1: fewer mines when the hard F1 rules do not fit the draw
    slots_v2.set_mine_cap(want, len(chosen))
    STATS.update(f1_mines=dict(want=int(want), got=len(chosen)))
    return chosen


def install_terrain(size):
    """Child process, terrain stage: OG site choice with the class targets (call after other hooks)."""
    import slots_v112 as S112
    import slots_v2
    draw = slots_v2.draw(size, int(os.environ['V2_SEED'])) if os.environ.get('V2_SEED') else None
    want = draw or slot_targets(size)
    S112.river_sites = river_sites
    S112.mine_sites = mine_sites
    import raender_b2                             # B2: mine sites only at the connected building land
    raender_b2.install_terrain_stage()
    if getattr(S112.transplant, '_r3b', False):
        return
    inner = S112.transplant

    def transplant(out, rng, n_river=None, n_mine=None):
        STATS.clear()
        res = inner(out, rng, want['river'], want['mine'])
        res = dict(res, r3b_slots=dict(STATS, target=want))
        out['r3b_slots'] = res['r3b_slots']
        return res
    transplant._r3b = True
    S112.transplant = transplant


# ------------------------------------------------------------------ build: additional slot objects
def _blobs(game):
    from native_io import attributes
    return [(i, b) for i, n, b, s in attributes(game) if n == 'Data' and s == ('GameSessionManager', 'AreaManagerData', '1')]


def _object_ranges(doc):
    """{object id: (open index, close index)} of the GameObjects in one AreaManagerData doc, plus guid."""
    from native_io import end
    out = {}
    for i, (kind, tag, _) in enumerate(doc.nodes):
        if kind != 'open' or doc.tags.get(tag) != 'objects':
            continue
        stop = end(doc, i)
        j = i+1
        while j < stop:
            kind, tag, _ = doc.nodes[j]
            if kind != 'open':
                j += 1
                continue
            finish = end(doc, j)
            oid = guid = None
            for k in range(j+1, finish):
                kk, t, v = doc.nodes[k]
                if kk != 'attr':
                    continue
                nm = doc.attrs.get(t)
                if nm == 'guid' and len(v) == 4 and guid is None:
                    guid = int.from_bytes(v, 'little')
                elif nm == 'ID' and len(v) == 8 and oid is None:
                    oid = int.from_bytes(v, 'little')
                if oid is not None and guid is not None:
                    break
            if oid is not None:
                out[oid] = (j, finish, guid)
            j = finish+1
    return out


def _group_ranges(doc, ids):
    """ObjectGroups entries (name attr index, value open index, value close index, GameObjects open / close)
    whose GameObjects list contains one of `ids` (8-byte little-endian)."""
    out = []
    for i, (kind, tag, _) in enumerate(doc.nodes):
        if kind == 'open' and doc.tags.get(tag) == 'GameObjects':
            stop = doc.matching_close(i)
            vals = [doc.nodes[k][2] for k in range(i+1, stop) if doc.nodes[k][0] == 'attr']
            if not any(v in ids for v in vals):
                continue
            lo = i-1                                      # value node of the group entry
            assert doc.nodes[lo][0] == 'open' and doc.nodes[lo-1][0] == 'attr', ('group layout', i)
            out.append((lo-1, lo, doc.matching_close(lo), i, stop))
    return out


def _new_ids(used, n):
    """Unique OG-style object ids (0x8000 | 4*sector) << 48 | 1 << 32 | counter; reid_sectors moves them to the
    sector of their final position."""
    out = []
    c = 0xE00
    while len(out) < n:
        oid = 0x8000 << 48 | 1 << 32 | c
        c += 1
        if oid not in used:
            used.add(oid)
            out.append(oid)
    return out


def clone_slots(game, meta, want_mine, want_river):
    """Add slot objects to the template until it has want_mine mine and want_river river slot objects.
    Each clone copies an existing slot of the same kind (round robin): slot object, WorkArea object, ObjectGroup
    entry and a7minfo RandomSlotObjects entry, with new ids.  Returns {'mine': added, 'river': added}."""
    from native_io import db, replace, attributes
    import objects_v110 as O110
    import build_sinus_viridis as bsv
    defs = bsv.entries(meta)
    have = dict(mine=[o for o, (a, _) in defs.items() if a in MINE_GUIDS],
                river=[o for o, (a, _) in defs.items() if a in RIVER_GUIDS])
    need = dict(mine=max(0, want_mine-len(have['mine'])), river=max(0, want_river-len(have['river'])))
    added = dict(mine=0, river=0)
    if not need['mine'] and not need['river']:
        return added
    for kind in ('mine', 'river'):
        assert not need[kind] or have[kind], ('template has no %s slot to clone' % kind)
    _, wa_of = O110.template_objects(game)
    slot_wa = {s: w for w, s in wa_of.items()}
    blobs = _blobs(game)
    used = set()
    for _, b in blobs:
        used.update(_object_ranges(db.parse(b)))
    for _, _, b, _ in attributes(meta):
        if len(b) == 8:
            used.add(int.from_bytes(b, 'little'))
    plan = []                                            # (source slot id, new slot id, source wa id, new wa id)
    for kind in ('mine', 'river'):
        src = sorted(have[kind])
        for n in range(need[kind]):
            s = src[n % len(src)]
            w = slot_wa.get(s)
            ns, nw = _new_ids(used, 2)
            plan.append((s, ns, w, nw if w is not None else None))
            added[kind] += 1
    remap_all = {}
    for s, ns, w, nw in plan:
        remap_all.setdefault(s, []).append((ns, nw))
    # gamedata: objects + groups, blob by blob
    for index, b in blobs:
        doc = db.parse(b)
        ranges = _object_ranges(doc)
        inserts = []                                     # (insert after index, nodes)
        for s, ns, w, nw in plan:
            pairs = [(s, ns)]+([(w, nw)] if w is not None else [])
            ren = {o.to_bytes(8, 'little'): n.to_bytes(8, 'little') for o, n in pairs}
            for o, n in pairs:
                if o in ranges:
                    j, finish, _ = ranges[o]
                    nodes = list(doc.nodes[j:finish+1])
                    nodes = [(k, t, ren.get(v, v) if k == 'attr' and len(v) == 8 else v) for k, t, v in nodes]
                    inserts.append((finish, nodes))
            for a, lo, hi, gi, gs in _group_ranges(doc, set(ren)):
                # new group with only the cloned members (slot + its WorkArea), same name and layout
                nodes = [(k, t, ren[v]) if k == 'attr' and v in ren else (k, t, v)
                         for x, (k, t, v) in enumerate(doc.nodes[a:hi+1], a)
                         if not (gi < x < gs and k == 'attr' and v not in ren)]
                inserts.append((hi, nodes))
        if not inserts:
            continue
        for after, nodes in sorted(inserts, key=lambda x: -x[0]):
            doc.nodes[after+1:after+1] = nodes
        replace(game, index, db.build(doc))
    # a7minfo: RandomSlotObjects entry next to its source entry
    for s, ns, w, nw in plan:
        target = s.to_bytes(8, 'little')
        nodes = meta.nodes
        k = next(k for k, (kk, t, v) in enumerate(nodes) if kk == 'attr' and v == target
                 and meta.attrs.get(t) == 'ObjectId')
        lo = k-1
        assert nodes[lo][0] == 'open', ('a7minfo slot entry layout', k)
        hi = meta.matching_close(lo)
        entry = [(kk, t, ns.to_bytes(8, 'little') if v == target else v) for kk, t, v in nodes[lo:hi+1]]
        nodes[hi+1:hi+1] = entry
    defs = bsv.entries(meta)
    got = dict(mine=sum(a in MINE_GUIDS for a, _ in defs.values()), river=sum(a in RIVER_GUIDS for a, _ in defs.values()))
    assert got['mine'] >= want_mine and got['river'] >= want_river, (got, want_mine, want_river)
    objs, wa2 = O110.template_objects(game)
    assert all(ns in objs for _, ns, _, _ in plan), 'clone missing in gamedata'
    assert all(wa2.get(nw) == ns for _, ns, _, nw in plan if nw is not None), 'clone WorkArea group missing'
    return added


def install_build(size):
    """Child process, build stage: clone slot objects up to the class targets right before the objects are
    authored; no 1.11 rest positions for river slots."""
    import raender_b2                             # B2: ActiveMapRect, edge, props, road connections
    raender_b2.install_build_stage()
    import slots_v112 as S112
    want = slot_targets(size)
    if getattr(S112.author_objects, '_r3b', False):
        return
    inner = S112.author_objects

    def author_objects(game, meta, terrain, ports, river_dist, channel, zone, rng):
        added = clone_slots(game, meta, want['mine'], want['river'])
        rivers = sum(s['kind'] == 'river' for s in S112.SITES)
        mines = sum(s['kind'] == 'mine' for s in S112.SITES)
        assert rivers >= want['river'] and mines >= want['mine'], \
            ('hard slot rule: OG sites below the class target', mines, rivers, want)
        locations, stats = inner(game, meta, terrain, ports, river_dist, channel, zone, rng)
        stats.update(r3b_cloned=added, r3b_target=want)
        return locations, stats
    author_objects._r3b = True
    S112.author_objects = author_objects


def slot_gate(size, values):
    """Gate rows of the hard slot rule from the gate values (og sites, rest fill, slot objects)."""
    want = slot_targets(size)
    objs = values.get('slot_objects') or {}
    n_obj_m = sum(int(v) for k, v in objs.items() if int(k) in MINE_GUIDS)
    n_obj_r = sum(int(v) for k, v in objs.items() if int(k) in RIVER_GUIDS)
    rows = dict(
        og_mine_sites_min=dict(value=values.get('og_mine_sites'), rule=['>=', want['mine']]),
        og_river_sites_min=dict(value=values.get('og_river_sites'), rule=['>=', want['river']]),
        own_river_fill_zero=dict(value=values.get('own_river_fill', 0), rule=['==', 0]),
        slot_objects_mine=dict(value=n_obj_m, rule=['>=', want['mine']]),
        slot_objects_river=dict(value=n_obj_r, rule=['>=', want['river']]))
    for r in rows.values():
        v, (op, lim) = r['value'], r['rule']
        r['ok'] = bool(v is not None and (v >= lim if op == '>=' else v == lim))
    return rows
