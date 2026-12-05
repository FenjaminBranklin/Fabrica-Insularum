"""F1 Zusatz (tester 20.11., pos-og-quelle-1/2): every spring is an OG spring section with its waterfall.

The OG XL islands (XL01-04) start their main rivers high up in a rock massif: a small mountain lake / spray
(SimpleCfg deco 37676 'library/effects/water' objects, waterfall audio 69133/69134) and a steep fall, the river
begins at the foot.  Our springs (fluss_f1: real massif) came out of the slope as a plain river end.

apply(out) runs in run_v16.detail BEFORE slots_v112.transplant (the river-slot search then sees the spliced
river and keeps its sites out of the source windows):
  * library(): OG spring sections (first SEC tiles of every OG river whose spring is >= SRC_WL_MIN m high, at
    least LEN_MIN long and with waterfall objects within OBJ_R tiles of the spring).
  * per river of ours: OG section + rotation k*90 deg (grid-exact like slots_v112) whose flow direction and
    window relief fit best; translation = integer tiles so the OG spring sits on our spring; heights + one
    offset.  The OG window (heights, displacement, materials, grit, trees, AreaIDs, RiverGrid ...) is pasted
    with slots_v112.paste (core CORE, fade FADE); our river's upper course is replaced by the OG centre line
    (OG water levels incl. the fall + offset), the end tilts onto our water level.
  * the waterfall objects of the window are stored in out['f1_src_objects'] (OG island, object id, new pose);
    the build (build_sinus_viridis_16) clones them 1:1 from the OG gamedata (clone_objects).
Off with F1_WATERFALL_OFF=1.
"""
import math
import os
import struct

import ogdata          # first: puts work/python-packages (scipy) on sys.path
import numpy as np

ON = os.environ.get('F1_WATERFALL_OFF', '') != '1'
VERSION = 'f1w.3'
SRC_WL_MIN = 11.        # m: OG spring water level (high springs only, no lowland lakes)
LEN_MIN = 60.           # tiles of OG river after the spring
OBJ_R = 15.             # tiles: waterfall objects this close to the OG spring belong to the section
SEC = 26.               # tiles of OG centre line taken from the spring
CENTRE_S = 9.           # window centre: this far down the OG line
CORE = 13.              # tiles: hard copy radius around the window centre
FADE = 20.              # tiles: blend out to this radius
DROP_MIN = 2.           # m: water-level fall over the section
DRY_MIN = .5            # m: our terrain in the core must be land (no window over the sea)
STATS = {}
_LIB = []


def _water_obj(guid, cfg):
    if guid in (69133, 69134):
        return True
    return guid == 37676 and bool(cfg) and 'effects/water' in cfg.replace(chr(92), '/').lower()


def _og_objects(game):
    """[(oid, guid, (x, y, z), cfg)] of an OG island gamedata."""
    import slots_r3b as S3
    from native_io import db, attributes
    out = []
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        rows = list(attributes(doc))
        for oid, (j, fin, guid) in S3._object_ranges(doc).items():
            data = [r for r in rows if j < r[0] < fin]
            pos = next((struct.unpack('<fff', r[2]) for r in data if r[1] == 'Position' and len(r[2]) == 12), None)
            cfg = next((r[2] for r in data if r[1] == 'ConfigFilename'), None)
            if cfg is not None:
                cfg = cfg.decode('utf-16-le', 'replace') if len(cfg) > 1 and cfg[1] == 0 else cfg.decode('latin1')
            if pos is not None:
                out.append((oid, guid, pos, cfg))
    return out


def library():
    """OG spring sections with their waterfall objects (cached per process)."""
    if _LIB:
        return _LIB
    import slotcheck
    import slots_v112 as S
    isl = {I.name: I for I in ogdata.islands(S.SRC) if I.name in S.SRC}   # P6: only the SRC islands are loaded
    for name in S.SRC:
        game, _ = slotcheck.load('og:'+name)
        env = np.frombuffer(ogdata.field(game, 'val', 'EnvironmentGRid'), 'u1')
        m = int(round(np.sqrt(len(env))))
        env = env[:m*m].reshape(m, m)
        objs = [o for o in _og_objects(game) if _water_obj(o[1], o[3])]
        for L in S._river_lines(game):
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(L[:, :2], axis=0).T))]
            if L[0, 2] < SRC_WL_MIN or s[-1] < LEN_MIN:
                continue
            sp = L[0, :2]
            near = [o for o in objs if math.hypot(o[2][0]-sp[0], o[2][2]-sp[1]) <= OBJ_R]
            if not near:
                continue
            sel = s <= SEC
            jc = int(np.searchsorted(s, CENTRE_S))
            centre = L[jc, :2]
            # objects of the copied core only (spray / lake / audio of this spring)
            keep = [o for o in near if math.hypot(o[2][0]-centre[0], o[2][2]-centre[1]) <= CORE]
            if not any(o[1] == 37676 for o in keep) or L[0, 2]-L[sel][-1, 2] < DROP_MIN:
                continue                          # visible spray + a real fall only (no audio-only / lake outlet)
            I = isl[name]
            _LIB.append(dict(src=name, I=I, env=env, section=L[sel].copy(), spring=L[0].copy(), centre=centre.copy(),
                             objects=keep, drop=float(L[0, 2]-L[sel][-1, 2])))
    return _LIB


def _og_h(I, q, k, t, c):
    import slots_v112 as S
    src = S._src_coords(q, k, t)
    si = np.clip(np.rint(src[..., 1]*2).astype(int), 0, 2*I.n)
    sj = np.clip(np.rint(src[..., 0]*2).astype(int), 0, 2*I.n)
    return I.gh[si, sj]+c


def _join_index(path, end):
    return max(int(np.argmin(np.linalg.norm(path[:, :2]-end, axis=1))), 2)


def _fit(out, P, rs, k):
    """Score of OG section rs rotated by k on our river P (lower = better), translation, offset."""
    import slots_v112 as S
    N = S.N
    sp = S.rot(rs['spring'][:2], k)
    t = np.rint(P[0, :2]-sp)
    centre = S.rot(rs['centre'], k)+t
    R = CORE
    if not (R+2 < centre[0] < N-R-2 and R+2 < centre[1] < N-R-2):
        return None
    ii, jj = np.mgrid[int(2*(centre[1]-R)):int(2*(centre[1]+R))+1:2, int(2*(centre[0]-R)):int(2*(centre[0]+R))+1:2]
    q = np.stack([jj/2., ii/2.], -1)
    inside = np.hypot(q[..., 0]-centre[0], q[..., 1]-centre[1]) <= R
    ours = out['h'][ii, jj][inside]
    if (ours < DRY_MIN).any():
        return None
    og = _og_h(rs['I'], q, k, t, 0.)[inside]
    c = float(np.median(ours-og))
    # The waterfall lip must remain above the surrounding plain after the graft, even when
    # a carved valley makes a lower vertical offset score well across the whole window.
    from fluss_f1 import SRC_ABOVE_MIN, SRC_BANK_MIN
    x, z = np.floor(P[0, :2]).astype(int)
    hc = out['h'][1::2, 1::2]
    zz, xx = np.ogrid[max(z-40, 0):min(z+41, len(hc)), max(x-40, 0):min(x+41, len(hc))]
    land = hc[max(z-40, 0):min(z+41, len(hc)), max(x-40, 0):min(x+41, len(hc))]
    lower = land[(land > 0) & (np.hypot(xx-x, zz-z) <= 40)]
    bank = og[np.hypot(*(q[inside]-sp-t).T) <= 4.5]
    if not len(lower) or not len(bank):
        return None
    required = max(SRC_BANK_MIN, np.percentile(lower, 10)+SRC_ABOVE_MIN+1.)-float(bank.max())
    # Keep a visible fall when the receiving water runs higher than the borrowed
    # waterfall foot. A positive join correction must not level the native fall.
    section = S.rot(rs['section'][:, :2], k)+t
    target_level = P[_join_index(P, section[-1]), 2]
    c = max(c, required, SRC_BANK_MIN-rs['spring'][2], target_level+DROP_MIN+.5-rs['spring'][2])
    resid = float(np.sqrt(np.mean((ours-og-c)**2)))
    # Flow direction: compare the native section with the receiving path ~SEC tiles down.
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
    j = min(len(P)-1, int(np.searchsorted(s, SEC)))
    a, b = section[-1]-section[0], P[j, :2]-P[0, :2]
    cos = float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-6))
    return resid+6.*(1-cos), t, c, cos, resid


def _splice(out, pi, rs, k, t, c):
    """Replace the upper course of river pi by the transformed OG section (water levels + offset)."""
    import slots_v112 as S
    P = out['river_paths'][pi]
    sec = rs['section']
    Sx = S.rot(sec[:, :2], k)+t
    j1 = _join_index(P, Sx[-1])
    wl = sec[:, 2]+c
    ss = np.r_[0, np.cumsum(np.hypot(*np.diff(sec[:, :2], axis=0).T))]
    # last third bends over onto our line and tilts onto our water level (no kink, no step at the join)
    b = np.clip((ss-ss[-1]*.6)/max(ss[-1]*.4, 1e-6), 0, 1)
    bb = b*b*(3-2*b)
    tgt = P[min(j1, len(P)-1)]
    Sx = Sx*(1-bb[:, None])+tgt[:2]*bb[:, None]
    wl = wl+bb*(float(tgt[2])-wl[-1])
    w = sec[:, 3]*(1-bb)+float(tgt[3])*bb
    new = np.column_stack([Sx, wl, w])
    sn = np.r_[0, np.cumsum(np.hypot(*np.diff(new[:, :2], axis=0).T))]
    st = np.arange(0, sn[-1], .5)
    new = np.column_stack([np.interp(st, sn, new[:, q]) for q in range(4)])
    P = np.vstack([new, P[j1+1:]])
    ok = out.get('river_point_ok')
    if ok is not None and len(ok) > pi and len(ok[pi]) == len(out['river_paths'][pi]):
        ok = list(ok)
        ok[pi] = np.r_[np.zeros(len(new), bool), np.asarray(ok[pi], bool)[j1+1:]]   # no slot inside the spring window
        out['river_point_ok'] = ok
    P[:, 2] = np.minimum.accumulate(P[:, 2])
    out['river_paths'][pi] = P
    return dict(replaced_points=int(j1+1), new_points=len(new))


def _river_dist(out):
    import slots_v112 as S
    from scipy.spatial import cKDTree
    N = S.N
    paths = out['river_paths']
    zz, xx = np.mgrid[:2*N+1, :2*N+1]*.5
    allp = np.concatenate([p[:, :2] for p in paths])
    allk = np.concatenate([p[:, 3] for p in paths])/5.
    r, jx = cKDTree(allp).query(np.column_stack([xx.ravel(), zz.ravel()]), distance_upper_bound=40)
    r, jx = r.reshape(xx.shape), jx.reshape(xx.shape)
    out['river_dist'] = np.where(np.isfinite(r), r/allk[np.minimum(jx, len(allk)-1)], 99.)


def apply(out):
    """Paste one OG spring section (with waterfall objects) at the spring of every river of ours."""
    STATS.clear()
    out['f1_src_objects'] = []
    out['f1_src_taken'] = []
    out['f1_src_patch'] = {k: [] for k in ('idx', 'area', 'river', 'ford', 'tree', 'env')}
    if not ON or not out.get('river_paths'):
        STATS.update(on=ON, version=VERSION, sources=0, skipped=[], done=[], objects=0)
        return dict(STATS)
    from scipy.spatial import cKDTree
    import slots_v112 as S
    lib = library()
    used, done, skipped = {}, [], []
    for pi, P in enumerate(out['river_paths']):
        if len(P) < 4*SEC:
            skipped.append((pi, 'short'))
            continue
        if any(math.hypot(*(P[0, :2]-q)) < 2*FADE for q in out['f1_src_taken']):
            skipped.append((pi, 'near other source'))
            continue
        best = None
        others = [q[:, :2] for j, q in enumerate(out['river_paths']) if j != pi]
        other_tree = cKDTree(np.concatenate(others)) if others else None
        for li, rs in enumerate(lib):
            for k in range(4):
                f = _fit(out, P, rs, k)
                if f is None or f[3] < .5:
                    continue
                _, t, c, _, _ = f
                centre = S.rot(rs['centre'], k)+t
                if any(np.linalg.norm(centre-q) < 2*FADE for q in out['f1_src_taken']):
                    continue
                if other_tree is not None and other_tree.query(centre)[0] < FADE+5:
                    continue
                score = f[0]+3.*used.get(li, 0)
                if best is None or score < best[0]:
                    best = (score, li, k, f)
        if best is None:
            skipped.append((pi, 'no fitting OG section'))
            continue
        _, li, k, (_, t, c, cos, resid) = best
        rs = lib[li]
        used[li] = used.get(li, 0)+1
        info = _splice(out, pi, rs, k, t, c)
        site = dict(I=rs['I'], env=rs['env'], pos=np.array([rs['centre'][0], 0., rs['centre'][1]]))
        centre = S.paste(out, site, k, t, c, CORE, FADE, out['f1_src_patch'])
        out['f1_src_taken'].append(np.asarray(centre, float))
        dk = k*math.pi/2
        for oid, guid, pos, cfg in rs['objects']:
            q = S.rot(np.array([pos[0], pos[2]]), k)+t
            out['f1_src_objects'].append(dict(src=rs['src'], oid=int(oid), guid=int(guid), dk=dk,
                                              pos=[float(q[0]), float(pos[1]+c), float(q[1])]))
        done.append(dict(path=pi, src=rs['src'], og_spring=[round(float(v), 1) for v in rs['spring'][:3]], rot=k*90,
                         t=[int(t[0]), int(t[1])], offset_m=round(c, 2), resid_m=round(resid, 2), dir_cos=round(cos, 2),
                         fall_m=round(rs['drop'], 1), objects=len(rs['objects']), **info))
    _river_dist(out)
    STATS.update(on=True, version=VERSION, library=len(lib), sources=len(done), skipped=skipped, done=done,
                 objects=len(out['f1_src_objects']))
    return dict(STATS)


# ------------------------------------------------------------------ build stage: clone the OG objects
_GAMES = {}


def _og_game(name):
    if name not in _GAMES:
        path = ogdata.DECODED/name/'gamedata.data'
        if not path.exists():                     # M1: medium / small OG islands (decoded in work/r3/decoded)
            path = ogdata.BASE/'work/r3/decoded'/name/'gamedata.data'
        from native_io import db
        _GAMES[name] = db.parse(path.read_bytes())
    return _GAMES[name]


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz)


def _attr_id(doc, name):
    for i, n in doc.attrs.items():
        if n == name:
            return i
    i = max(list(doc.attrs)+[32767])+1
    doc.attrs[i] = name
    return i


def _tag_id(doc, name):
    for i, n in doc.tags.items():
        if n == name:
            return i
    i = max([t for t in doc.tags if t < 32768]+[1])+1
    doc.tags[i] = name
    return i


def clone_objects(game, meta, specs):
    """Insert the OG waterfall objects (specs from apply) into our gamedata: OG node list, names remapped to our
    FileDB ids, new id, Position / Direction / Orientation of the transformed pose, no ObjectFolderID."""
    import slots_r3b as S3
    from native_io import db, replace, attributes
    if not specs:
        return 0
    blobs = S3._blobs(game)
    used = set()
    docs = []
    for i, b in blobs:
        d = db.parse(b)
        r = S3._object_ranges(d)
        used.update(r)
        docs.append((i, d, r))
    for _, _, b, _ in attributes(meta):
        if len(b) == 8:
            used.add(int.from_bytes(b, 'little'))
    # target: the blob with the most objects; insert after its last object
    ti, tdoc, tr = max(docs, key=lambda x: len(x[2]))
    after = max(fin for _, fin, _ in tr.values())
    src_docs = {}
    nodes_all = []
    for sp in specs:
        key = sp['src']
        if key not in src_docs:
            src_docs[key] = [(d, S3._object_ranges(d)) for d in (db.parse(b) for _, b in S3._blobs(_og_game(key)))]
        hit = next(((d, r[sp['oid']]) for d, r in src_docs[key] if sp['oid'] in r), None)
        if hit is None:
            continue
        sdoc, (j, fin, _) = hit
        nid = S3._new_ids(used, 1)[0]
        dk = sp['dk']
        qr = (0., math.sin(-dk/2), 0., math.cos(-dk/2))
        nodes = []
        first_id = True
        for kind, tag, v in sdoc.nodes[j:fin+1]:
            if kind == 'close':
                nodes.append((kind, tag, v))
                continue
            if kind == 'attr' or tag >= 32768:
                name = sdoc.attrs.get(tag, str(tag))
                if name == 'ObjectFolderID':
                    continue
                if name == 'ID' and len(v) == 8 and first_id:
                    v, first_id = nid.to_bytes(8, 'little'), False
                elif name == 'Position' and len(v) == 12:
                    v = struct.pack('<fff', *sp['pos'])
                elif name == 'Direction' and len(v) == 4:
                    a = struct.unpack('<f', v)[0]
                    if sp.get('mirror'):                  # M1: x-mirrored module (upright objects only)
                        a = math.pi-a
                    v = struct.pack('<f', (a+dk) % (2*math.pi))
                elif name == 'Orientation' and len(v) == 16:
                    q0 = struct.unpack('<ffff', v)
                    if sp.get('mirror'):                  # yaw phi -> pi - phi (module_m1 allows mirrors for yaw-only)
                        phi = 2*math.atan2(q0[1], q0[3])
                        phi = math.pi-phi
                        q0 = (0., math.sin(phi/2), 0., math.cos(phi/2))
                    v = struct.pack('<ffff', *_qmul(qr, q0))
                nodes.append((kind, _attr_id(tdoc, name), v))
            else:
                nodes.append((kind, _tag_id(tdoc, sdoc.tags.get(tag, str(tag))), v))
        nodes_all.extend(nodes)
    tdoc.nodes[after+1:after+1] = nodes_all
    replace(game, ti, db.build(tdoc))
    return len(S3._object_ranges(db.parse(db.build(tdoc))))-len(tr)


def fall_m(path):
    offsets = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    return float(path[0, 2]-np.interp(SEC, offsets, path[:, 2]))


def export_sources(game, hc, lines, terrain):
    """Validate the native spline lip and the corresponding cloned OG spray."""
    from fluss_f1 import Massif
    from scipy.spatial import cKDTree

    if not lines:
        return []
    massif = Massif(hc)
    spray = [pos for _, guid, pos, cfg in _og_objects(game) if guid == 37676 and _water_obj(guid, cfg)]
    physics = cKDTree(spray) if spray else None
    grafts = (terrain.get('gen3', {}).get('f1_waterfall') or {}).get('done', [])
    specs = terrain.get('f1_src_objects', [])
    rows = []
    for path in lines:
        x, z, height = path[0, :3]
        allowed = [obj for obj in specs if obj['guid'] == 37676 and np.hypot(obj['pos'][0]-x, obj['pos'][2]-z) <= OBJ_R]
        matched = sum(physics.query(obj['pos'])[0] < .1 for obj in allowed) if physics else 0
        fall = fall_m(path)
        rows.append(dict(x=float(x), z=float(z), water_level=float(height), fall_m=fall, spray=matched,
                         massif=massif.ok(x, z), waterfall=bool(grafts and matched and fall >= DROP_MIN),
                         **massif.values(x, z)))
    return rows


def river_systems(lines, river):
    """Count native spline lips in the connected components of the saved river raster."""
    from scipy.ndimage import label
    from scipy.sparse.csgraph import connected_components

    labels, _ = label(river, np.ones((3, 3)))
    components = []
    for path in lines:
        x, z = np.clip(np.floor(path[:, :2]).astype(int), 0, river.shape[0]-1).T
        components.append(set(np.unique(labels[z, x]))-{0})
    covered = set().union(*components)
    unmarked = sum(i not in covered for i in np.flatnonzero(np.bincount(labels.ravel())[1:] >= 30)+1)
    if not lines:
        return 0, int(unmarked)
    adjacency = [[i == j or bool(a & b) for j, b in enumerate(components)] for i, a in enumerate(components)]
    _, system = connected_components(np.asarray(adjacency), directed=False)
    return int(np.bincount(system).max()), int(unmarked)
