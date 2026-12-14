"""Export island_v16 (OG-exemplar synthesis) as Sinus Viridis 1.5 / 1.6.

1.6: grit transferred per texel and re-encoded as BC5 (1.5 shuffled the compressed blocks, which the
game drew as grey stone slabs all over the plains); props filtered to their context; rivers written
with OG control-point spacing, widths and flow values; river slots on the bank like the originals.

Everything the shipped islands carry per tile - full-resolution material maps,
grit (grass on rock), displacement, trees/bushes/boulders, buildable areas - is
taken from the quilted original patches; gameplay objects (harbours, river,
river and mine slots) are re-derived for the new layout.
"""
import json
import math
import os
import pickle
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import build_sinus_viridis as bsv
import generate_sinus_viridis as native
import build_sinus_viridis_15 as b15
import ogdata
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, label, maximum_filter
from native_io import db, attributes, replace, element
import rda_writer
from terrain_v14 import smooth, signed_distance
import island_v16 as iv
import bc
import objects_v17 as O17
import objects_v19 as O19
import objects_v110 as O110
import objects_v111 as O111
import slots_v112 as O112
import water_v111
import ground_v19
from render_island import prop_bounds



def _opt(name):
    # Generator 3: --pkl <terrain pickle> --out <build folder> (default: work/v16-<seed>.pkl, <WS>/Sinus Viridis <version>)
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i+1]
        del sys.argv[i:i+2]
        return Path(v)
    return None


PKL, OUT_DIR = _opt('--pkl'), _opt('--out')
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
VERSION = sys.argv[2] if len(sys.argv) > 2 else '1.6'
SIZE, STEM = native.SIZE, native.STEM
OUT = OUT_DIR or native.BASE/f'Sinus Viridis {VERSION}'
PKL = PKL or native.WORK/f'v16-{SEED}.pkl'
MOD = OUT/'[Map] Sinus Viridis (TAMPER)'
PATH = f'data/sinus_viridis/v{VERSION.replace(".", "")}/{STEM}/{STEM}.a7m'
DEST = MOD/Path(PATH).parent
GD = DEST/'_gamedata'/STEM
M1_CONTINENT_WINDOW = False
CHANNEL = 2.6          # river grid half width (tiles), OG median 1.9 / p90 2.9
N_RIVER_MAIN, N_RIVER_TRIB, N_MINES = 13, 7, 16
# IC (perf task): the id -> Instance tables of the 12 OG islands are a pure function of read-only files in
# work/og-decoded, and every build child used to re-parse all of them (2.71 s of an 18.7 s build, measured
# on S-0196).  They are cached next to the other OG caches now.  INSTANCES_CACHE_OFF=1 = parse every time.
INSTANCES_CACHE_OFF = os.environ.get('INSTANCES_CACHE_OFF', '') == '1'
# plan.md 1a/1b (collapse the repeated archive writes) measured and REJECTED 2026-12-07: the archive is written once
# at the end of the build and again only by a late ship that actually changes something - coastsplit, V18 and V24
# each report 0 changes on S-0196 (and on every other seed tried), so the "up to five writes" of the plan never
# happen.  A build with one ship forced to fire makes exactly two write_rda calls with and without the collapse,
# identical in every byte, so there is nothing to win.  Only M3's rebuild stays conditional: when its proof fails
# the archive must keep the pre-M3 payloads, which a deferred single write cannot express without a deep copy.

for module in (bsv, native, b15):
    module.OUT, module.GD, module.DEST = OUT, GD, DEST
bsv.MOD, bsv.PATH = MOD, PATH
b15.MOD, b15.PATH = MOD, PATH


# ------------------------------------------------------------------ terrain
def load():
    d = pickle.loads(PKL.read_bytes())
    h = d['h']
    z, x = np.mgrid[:1025, :1025]*.5
    lay = d['lay']
    beaches = lay['beaches']
    hc = h[1::2, 1::2]
    dry = hc > 0
    dj = d['river_dist']-CHANNEL
    grade = np.hypot(*np.gradient(h, .5))
    steep = maximum_filter(grade, size=3)[1::2, 1::2] > .25
    eligible = (d['area'] == 8193) & dry & ~steep & (dj[1::2, 1::2] > 1.2)
    groups, _ = label(eligible)
    pop = np.bincount(groups.ravel()); pop[0] = 0
    order = np.argsort(pop)[::-1][:14]
    build = np.isin(groups, order[pop[order] > 220])
    r = np.min([np.hypot(x-c[0], z-c[1]) for c, _ in beaches], 0)
    beach = np.exp(-(r/42)**2)
    paths = d['river_paths']
    zero = np.zeros_like(h)
    main, branch = (list(paths)+[None, None])[:2]
    terrain = (h, build, signed_distance(h > 0), x, z, beach, zero+.5, zero, zero, dj, dj < 0, main, branch)
    return d, terrain


# ------------------------------------------------------------------ materials
# MR (perf task, plan.md 2c): material_rank() is a pure function of work/og-cache/roman_island_extralarge_04.npz,
# yet every build child rebuilt the whole ogdata.Island for it (npz load, _extra, four 1025^2 filters, mats) -
# twice per build (export_materials and grund_g1.slope_materials) - to obtain 32 numbers.  Cached beside that npz
# and keyed on its size and mtime, so a regenerated cache invalidates it by itself.
# MATERIAL_RANK_CACHE_OFF=1 = recompute every time.
MATERIAL_RANK_CACHE_OFF = os.environ.get('MATERIAL_RANK_CACHE_OFF', '') == '1'
RANK_SRC = ogdata.CACHE/'roman_island_extralarge_04.npz'
RANK_CACHE = ogdata.CACHE/'material-rank.pkl'


def _material_rank_compute():
    I = ogdata.Island('roman_island_extralarge_04')
    _, D = I.mats()
    ids = np.asarray(D[::4, ::4])
    pos = np.zeros(32); cnt = np.zeros(32)
    for k in range(6):
        m = (ids >> (5*k)) & 31
        np.add.at(pos, m.ravel(), k); np.add.at(cnt, m.ravel(), 1)
    return np.where(cnt > 0, pos/np.maximum(cnt, 1), 3)


def material_rank():
    """Typical stacking position of each material in the shipped islands (bottom = small)."""
    if MATERIAL_RANK_CACHE_OFF:
        return _material_rank_compute()
    try:
        st = RANK_SRC.stat()
        key = (st.st_size, st.st_mtime_ns)
        if RANK_CACHE.is_file():
            k2, v = pickle.loads(RANK_CACHE.read_bytes())
            if k2 == key:
                return v
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):
        return _material_rank_compute()
    v = _material_rank_compute()
    try:
        tmp = RANK_CACHE.with_name(RANK_CACHE.name + '.%d.tmp' % os.getpid())
        tmp.write_bytes(pickle.dumps((key, v), protocol=4))
        tmp.replace(RANK_CACHE)
    except OSError:
        pass
    return v


def downsample(alpha, ids, rank, band=128):
    """Half-resolution material level: per-pixel material weights averaged, top six per 2x2 block."""
    S = alpha.shape[0]//2
    out_a = np.zeros((S, S), np.uint32); out_i = np.zeros((S//2, S//2), np.uint32)
    used = sorted({int(v) for k in range(6) for v in np.unique((ids >> (5*k)) & 31)})
    for r0 in range(0, S, band):
        r1 = min(S, r0+band)
        a = alpha[2*r0:2*r1]
        i = ids[r0:r1].repeat(2, 0).repeat(2, 1)
        W = np.zeros((r1-r0, S, len(used)), np.float32)
        for k in range(6):
            al = ((a >> (5*k)) & 31).astype(np.float32)
            m = (i >> (5*k)) & 31
            for j, mat in enumerate(used):
                hit = (m == mat)
                if hit.any():
                    v = al*hit
                    W[..., j] += (v[0::2, 0::2]+v[1::2, 0::2]+v[0::2, 1::2]+v[1::2, 1::2])/4
        B = W.reshape((r1-r0)//2, 2, S//2, 2, len(used)).sum((1, 3))
        top = np.argsort(-B, axis=-1)[..., :6]
        rk = rank[np.array(used)][top]
        top = np.take_along_axis(top, np.argsort(rk, axis=-1), -1)
        present = np.take_along_axis(B, top, -1) > 0
        mats = np.where(present, np.array(used)[top], 0).astype(np.uint32)
        word = np.zeros(mats.shape[:2], np.uint32)
        for k in range(6):
            word |= mats[..., k] << (5*k)
        out_i[r0//2:r1//2] = word
        topp = top.repeat(2, 0).repeat(2, 1)
        presp = present.repeat(2, 0).repeat(2, 1)
        aw = np.zeros((r1-r0, S), np.uint32)
        for k in range(6):
            v = np.take_along_axis(W, topp[..., k:k+1], -1)[..., 0]
            aw |= (np.clip(np.rint(v), 0, 31).astype(np.uint32)*presp[..., k]) << (5*k)
        out_a[r0:r1] = aw
    return out_a, out_i


def export_materials(d):
    rank = material_rank()
    import boden_t1                        # T1: last level-0 step - hard id-cell borders blended (weight model)
    if boden_t1.ON:
        cells = boden_t1.soften(d, rank, SEED, boden_t1.cliff_cells(d['h'], d['ids'].shape[0]))
        print('t1 soft border cells', cells, boden_t1.STATS, flush=True)
    alpha, ids = d['alpha'], d['ids']
    levels = [(alpha, ids)]
    for _ in range(3):
        levels.append(downsample(*levels[-1], rank))
    used = set()
    for k in range(6):
        used |= {int(v) for v in np.unique((ids >> (5*k)) & 31)}
    for lvl, (a, i) in enumerate(levels):
        for name, grid in (('matalpha', a), ('matid', i)):
            src = bsv.ASSETS/'materialmaps'/str(lvl)/f'{name}.dds'
            raw = src.read_bytes()
            hgt, wid = struct.unpack_from('<II', raw, 12)
            assert (hgt, wid) == grid.shape, (name, lvl, grid.shape, (hgt, wid))
            native.write(GD/'materialmaps'/str(lvl)/f'{name}.dds', raw[:148]+grid.astype('<u4').tobytes())
    a3, i3 = levels[3]
    return {'MaterialAlphas2': a3.astype('<u4').tobytes(), 'MaterialIDs2': i3.astype('<u4').tobytes()}, \
        sum(1 << m for m in used)


# ------------------------------------------------------------------ props (trees, bushes, boulders)
def instances_of(name):
    """(file name, position, rotation, scale bytes, color bytes) of every Instance of an OG island.

    IC (perf task): a pure function of work/og-decoded/<name>/rd3d.data, which is read-only after
    prepare_data.  Every build child re-parsed all 12 islands (2.71 s of an 18.7 s build on S-0196,
    cProfile 2026-12-07); the table is now cached in work/og-cache next to the other OG caches and
    keyed on the source file's size and mtime, so a game update that replaces rd3d.data invalidates
    it by itself.  The cached value is the same list of the same immutable items (names and floats
    are copied out of the file, the scale / color entries are bytes), which is why callers cannot
    tell the difference.  INSTANCES_CACHE_OFF=1 = parse every time.
    """
    src = ogdata.DECODED/name/'rd3d.data'
    if INSTANCES_CACHE_OFF:
        return _instances_parse(src)
    try:
        st = src.stat()
        key = (name, st.st_size, st.st_mtime_ns)
        f = ogdata.CACHE/f'{name}-instances.pkl'
        if f.is_file():
            with open(f, 'rb') as fh:
                k2, rec = pickle.load(fh)
            if k2 == key:
                return rec
        rec = _instances_parse(src)
        ogdata.CACHE.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name+'.%d.tmp' % os.getpid())
        with open(tmp, 'wb') as fh:
            pickle.dump((key, rec), fh, protocol=4)
        tmp.replace(f)
        return rec
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):
        return _instances_parse(src)          # unreadable cache: the file is authoritative


def _instances_parse(src):
    r = db.parse(Path(src).read_bytes())
    names = [b.decode('utf-16le') for _, n, b, s in attributes(r) if n == '32768' and s[-1:] == ('FileNames',)]
    rec, cur = [], {}
    lo, hi = element(r, 'Instances')
    for kind, tag, b in r.nodes[lo+1:hi]:
        if kind == 'attr':
            cur[r.attrs.get(tag)] = b
        elif kind == 'close' and cur:
            rec.append((names[struct.unpack('<I', cur['Index'])[0]], struct.unpack('<fff', cur['Position']),
                        struct.unpack('<ffff', cur['Rotation']), cur['Scale'], cur['Color']))
            cur = {}
    return rec


def forward(o, sz, sx, n=iv.P):
    z, x = sz, sx
    for _ in range(o % 4):
        z, x = n-x, z
    if o >= 4:
        x = n-x
    return z, x


KEPT = {}
DROP_PROPS = ('/effects/', 'sandbank', 'river_weeds', 'waterplant')     # tied to the source river/coast


# B1 (report b1-fluesse): props of a copied patch / river window stopped exactly at the patch border - a rock field
# of the source ended in a straight row of boulders along the (partly straight) patch edge, e.g. the tester's sand
# rectangle framed by stones.  Near a seam the props thin out at random (keep probability rising from 0 at
# B1_SEAM_IN to 1 at B1_SEAM_OUT tiles from the border), so no field ends in a line.
B1_PROPS = {'on': True}
B1_SEAM_IN, B1_SEAM_OUT = .5, 3.5


def _b1_seam_dist(owner, per_tile=1):
    from scipy.ndimage import distance_transform_edt as _edt
    o = np.asarray(owner)
    edge = np.zeros(o.shape, bool)
    edge[1:] |= o[1:] != o[:-1]; edge[:-1] |= o[1:] != o[:-1]
    edge[:, 1:] |= o[:, 1:] != o[:, :-1]; edge[:, :-1] |= o[:, 1:] != o[:, :-1]
    return (_edt(~edge)/per_tile).astype(np.float32)


def _b1_keep(dist, rng):
    t = np.clip((dist-B1_SEAM_IN)/(B1_SEAM_OUT-B1_SEAM_IN), 0, 1)
    return rng.random() < t*t*(3-2*t)


def transfer_props(d, render, h, build):
    """Copy trees, bushes and boulders from the quilted patches - only where they still fit.

    A prop is dropped when its footprint leaves its patch, when the new ground under it is not the
    source ground plus a constant offset (it would float or sink), when it is a rock or cliff body
    outside rocky ground or on buildable land, or when it belongs to the source river/coast."""
    isl = ogdata.NAMES
    labels = d['labels']
    rd = d['river_dist'][1::2, 1::2]
    rockw, zone = d['rockw'], d['lay']['zone']
    cache, out, dropped = {}, [], {}
    seam_d = _b1_seam_dist(labels) if B1_PROPS['on'] else None
    rngp = np.random.default_rng([SEED, 43])
    for p, (k, z0, x0, o, gz, gx) in enumerate(d['placed']):
        name = isl[k]
        if name not in cache:
            cache[name] = instances_of(name)
            cache[name+'h'] = ogdata.Island(name).h
        sh = cache[name+'h']
        smax = sh.shape[0]/2-1
        for fn, (px, py, pz), rot, scale, color in cache[name]:
            if not (x0 <= px < x0+iv.P and z0 <= pz < z0+iv.P):
                continue
            uz, ux = forward(o, pz-z0, px-x0)
            X, Z = gx+ux, gz+uz
            if not (0 <= X < SIZE and 0 <= Z < SIZE) or labels[int(Z), int(X)] != p:
                continue
            why = None
            low = fn.lower()
            rocky = '/rocks/' in low
            b = prop_bounds(fn)
            sc = np.frombuffer(scale, '<f4') if len(scale) in (4, 12) else np.ones(1)
            rad = float(np.hypot(*b[1][[0, 2]])*sc.max()) if b is not None else 1.
            if any(s in low for s in DROP_PROPS):
                why = 'source-specific'
            elif seam_d is not None and not _b1_keep(float(seam_d[int(Z), int(X)]), rngp):
                why = 'b1-seam'
            elif rd[int(Z), int(X)] < 6:
                why = 'river'
            else:
                ang = np.linspace(0, 2*np.pi, 8, endpoint=False)
                fx = np.clip(px+np.r_[0, rad*np.cos(ang)]*.8, 0, smax)
                fz = np.clip(pz+np.r_[0, rad*np.sin(ang)]*.8, 0, smax)
                q = [forward(o, c-z0, a-x0) for a, c in zip(fx, fz)]
                uz2 = np.clip([gz+v[0] for v in q], 0, SIZE-1)
                ux2 = np.clip([gx+v[1] for v in q], 0, SIZE-1)
                gsrc = native.sample(sh, fx, fz)
                gnew = native.sample(h, ux2, uz2)
                diff = gnew-gsrc
                if gnew[0] < .15:
                    why = 'sea'
                elif not rocky and rad > 2 and np.any(labels[uz2.astype(int), ux2.astype(int)] != p):
                    why = 'seam'          # boulders may straddle a seam: they are lowered so no side floats
                elif np.ptp(diff) > (2. if rocky else 1.2 if rad > 4 else .8):
                    why = 'ground'
                elif rocky and (build[int(Z), int(X)] or not (zone[int(Z), int(X)] or rockw[int(Z), int(X)] > .35)):
                    why = 'plain'
                elif 'roman_cliff' in low and not zone[int(Z), int(X)]:
                    why = 'plain'
            kind = 'rock' if rocky else 'cliff' if 'roman_cliff' in low else 'other'
            KEPT[kind, why] = KEPT.get((kind, why), 0)+1
            if why:
                dropped[why] = dropped.get(why, 0)+1
                continue
            ground_src = native.sample(sh, np.array([px]), np.array([pz]))[0]
            ground = native.sample(h, np.array([X]), np.array([Z]))[0]
            if rocky:
                ground_src += diff[0]-diff.min()          # sink by the footprint mismatch instead of floating
            yaw = (o % 4)*math.pi/2*(-1 if o >= 4 else 1)
            qy = (0., math.sin(yaw/2), 0., math.cos(yaw/2))
            a = qy; b = rot
            q = (a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1], a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],
                 a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3], a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2])
            out.append((fn, (X, ground+(py-ground_src), Z), q, scale, color))
    out += river_window_props(d, h)
    import kueste_k1                    # K1 (report k1-kueste): OG rocks standing in the shallow coast water
    out += kueste_k1.build_props(d, h)
    print('props kept', len(out), 'dropped', dropped, flush=True)
    names = sorted({r[0] for r in out})
    index = {n: i for i, n in enumerate(names)}
    lo, hi = element(render, 'FileNames')
    render.nodes[lo+1:hi] = [('attr', 32768, n.encode('utf-16le')) for n in names]
    node = lambda n, data: ('attr', render.attr_id(n), data)
    inst = []
    for fn, pos, q, scale, color in out:
        inst.extend([('open', 1, b''), node('Index', struct.pack('<I', index[fn])), node('Position', struct.pack('<fff', *pos)),
                     node('Rotation', struct.pack('<ffff', *q)), node('Scale', scale), node('Color', color), ('close', 0, b'')])
    lo, hi = element(render, 'Instances')
    render.nodes[lo+1:hi] = inst
    return len(out), names


def river_window_props(d, h):
    """v1.7: bank boulders, bushes and reeds of the OG river stretches whose materials paint our banks."""
    rw = d.get('river_windows')
    if not rw:
        return []
    R, owner, W = rw['R'], rw['owner'], 2*rw['R']+1
    isl = ogdata.NAMES
    cache, out, why = {}, [], {}
    seam_d = _b1_seam_dist(owner, 4) if B1_PROPS['on'] else None
    rngp = np.random.default_rng([SEED, 47])
    for w, (k, sz, sx, o, cz, cx) in enumerate(rw['windows']):
        name = isl[k]
        if name not in cache:
            cache[name] = instances_of(name)
            cache[name+'h'] = ogdata.Island(name).h
        sh = cache[name+'h']
        smax = sh.shape[0]/2-1
        z0, x0 = sz-R, sx-R
        for fn, (px, py, pz), rot, scale, color in cache[name]:
            if not (x0 <= px < x0+W and z0 <= pz < z0+W):
                continue
            low = fn.lower()
            if '/effects/' in low or 'sandbank' in low or 'roman_cliff' in low:
                continue
            uz, ux = forward(o, pz-z0, px-x0, W)
            X, Z = cx-R+ux, cz-R+uz
            if not (0 <= X < SIZE and 0 <= Z < SIZE) or owner[int(Z*4), int(X*4)] != w:
                continue
            if seam_d is not None and not _b1_keep(float(seam_d[int(Z*4), int(X*4)]), rngp):
                why['b1-seam'] = why.get('b1-seam', 0)+1
                continue
            rocky = '/rocks/' in low
            b = prop_bounds(fn)
            sc = np.frombuffer(scale, '<f4') if len(scale) in (4, 12) else np.ones(1)
            rad = float(np.hypot(*b[1][[0, 2]])*sc.max()) if b is not None else 1.
            ang = np.linspace(0, 2*np.pi, 8, endpoint=False)
            fx = np.clip(px+np.r_[0, rad*np.cos(ang)]*.8, 0, smax)
            fz = np.clip(pz+np.r_[0, rad*np.sin(ang)]*.8, 0, smax)
            q = [forward(o, c-z0, a-x0, W) for a, c in zip(fx, fz)]
            ux2 = np.clip([cx-R+v[1] for v in q], 0, SIZE-1)
            uz2 = np.clip([cz-R+v[0] for v in q], 0, SIZE-1)
            diff = native.sample(h, ux2, uz2)-native.sample(sh, fx, fz)
            if np.ptp(diff) > (1.6 if rocky else .7):
                why['ground'] = why.get('ground', 0)+1
                continue
            ground_src = native.sample(sh, np.array([px]), np.array([pz]))[0]
            ground = native.sample(h, np.array([X]), np.array([Z]))[0]
            if rocky:
                ground_src += diff[0]-diff.min()
            yaw = (o % 4)*math.pi/2*(-1 if o >= 4 else 1)
            a = (0., math.sin(yaw/2), 0., math.cos(yaw/2)); b2 = rot
            qq = (a[3]*b2[0]+a[0]*b2[3]+a[1]*b2[2]-a[2]*b2[1], a[3]*b2[1]-a[0]*b2[2]+a[1]*b2[3]+a[2]*b2[0],
                  a[3]*b2[2]+a[0]*b2[1]-a[1]*b2[0]+a[2]*b2[3], a[3]*b2[3]-a[0]*b2[0]-a[1]*b2[1]-a[2]*b2[2])
            out.append((fn, (X, ground+(py-ground_src), Z), qq, scale, color))
            kind = 'rock' if rocky else 'weed' if ('weed' in low or 'waterplant' in low or 'reed' in low) else 'other'
            why['kept-'+kind] = why.get('kept-'+kind, 0)+1
    print('river window props', why, flush=True)
    return out


# ------------------------------------------------------------------ rivers
def river_control(path, rng, mouth):
    """OG-like Bezier control points: ~5 tile spacing, Catmull-Rom handles, widths 3.5-6.5 (wider at
    the mouth), flow value u0.y rising with the gradient as in the shipped rivers."""
    xz, wl = path[:, :2], path[:, 2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    stations = [0.]
    while stations[-1] < s[-1]-2:
        stations.append(stations[-1]+float(np.clip(rng.normal(4.8, 1.1), 3., 7.)))
    stations[-1] = s[-1]
    st = np.array(stations)
    P = np.column_stack([np.interp(st, s, xz[:, 0]), np.interp(st, s, wl), np.interp(st, s, xz[:, 1])])
    prev = np.r_[0, np.arange(len(P)-1)]; post = np.r_[np.arange(1, len(P)), len(P)-1]
    T = (P[post]-P[prev])/6
    if path.shape[1] > 3:                 # v1.7: the carved width profile (OG p10 3.4 / median 5 / p90 9)
        W = np.interp(st, s, path[:, 3])
    else:
        wf = gaussian_filter(rng.standard_normal(len(P)), 2, mode='nearest'); wf /= wf.std()+1e-9
        W = np.clip(4.7+.7*wf, 3.5, 6.5)
        if mouth:
            W += np.interp(st, [s[-1]-18, s[-1]], [0, 4.5])
    seg = np.maximum(np.hypot(*np.diff(P[:, [0, 2]], axis=0).T), .1)
    slope = np.r_[np.abs(np.diff(P[:, 1]))/seg, 0]
    U = np.column_stack([np.ones(len(P)), np.clip(3.2+4*slope, 3., 6.), np.ones(len(P))])
    return P, T, W, U


def rebuild_rivers(game, paths, fitted=None):
    """Replace the template river curves (12 / 51 points of XL04) by dense OG-like curves.
    fitted: R1 (generator) - curves already fitted in the terrain stage (optik_r1.finish_rivers), whose bed was
    conformed to exactly these Beziers."""
    rng = np.random.default_rng(SEED+11)
    if fitted:
        curves = [(c['P'], c['T'], c['W'], c['U']) for c in fitted]
    else:
        curves = [river_control(p, rng, i == 0) for i, p in enumerate(paths)]
    for index, n, b, s in list(attributes(game)):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        found = []
        for i, (kind, tag, _) in enumerate(doc.nodes):
            if kind == 'open' and doc.tags.get(tag) == 'BezierCurve':
                stop = doc.matching_close(i)
                if any(k2 == 'attr' and doc.attrs.get(t2) == 'w' for k2, t2, _ in doc.nodes[i:stop]):
                    found.append((i, stop))
        assert len(found) == len(curves), (len(found), len(curves))
        aid = doc.attr_id
        for (i, stop), (P, T, W, U) in reversed(list(zip(found, curves))):
            group0 = doc.nodes[i+1:doc.matching_close(i+1)+1]
            names = [doc.attrs.get(t2) if k2 == 'attr' else None for k2, t2, _ in group0]
            assert names[1:-1] == ['p', 'i', 'o', 'w', 'u0'], names
            nodes = []
            for k in range(len(P)):
                nodes += [group0[0], ('attr', aid('p'), struct.pack('<fff', *P[k])),
                          ('attr', aid('i'), struct.pack('<fff', *(-T[k]))), ('attr', aid('o'), struct.pack('<fff', *T[k])),
                          ('attr', aid('w'), struct.pack('<f', W[k])), ('attr', aid('u0'), struct.pack('<fff', *U[k])), group0[-1]]
            doc.nodes[i+1:stop] = nodes
            # bounds of the enclosing Path and the object position
            j = i
            while not (doc.nodes[j][0] == 'open' and doc.tags.get(doc.nodes[j][1]) == 'Path'):
                j -= 1
            for q in range(j, i):
                kind, tag, _ = doc.nodes[q]
                if kind == 'attr' and doc.attrs.get(tag) == 'Minimum':
                    doc.nodes[q] = ('attr', tag, struct.pack('<fff', *(P.min(0)-np.abs(T).max(0))))
                elif kind == 'attr' and doc.attrs.get(tag) == 'Maximum':
                    doc.nodes[q] = ('attr', tag, struct.pack('<fff', *(P.max(0)+np.abs(T).max(0))))
            while not (doc.nodes[j][0] == 'attr' and doc.attrs.get(doc.nodes[j][1]) == 'Position'):
                j -= 1
            doc.nodes[j] = ('attr', doc.nodes[j][1], struct.pack('<fff', *P[0]))
        payload = db.build(doc)
        replace(game, index, payload)
        replace(game, index-1, struct.pack('<I', len(payload)))
        return [len(c[0]) for c in curves]


def river_sites(path, stations, h, build, dist):
    """Slots on the bank: 2.6-4 tiles from the centre line like the OG slots (2.4-3.7), on dry ground."""
    result = []
    for fraction, bank in stations:
        options = []
        for minor in (0, -.012, .012, -.026, .026):
            i = int((fraction+minor)*(len(path)-1))
            x, z = path[i][:2]
            dx, dz = path[i+1, :2]-path[i-1, :2]
            length = math.hypot(dx, dz)
            for side in (bank, -bank):
                nx, nz = -dz/length*side, dx/length*side
                for step in np.arange(2.2, 9.6, .2):
                    xx, zz = x+nx*step, z+nz*step
                    y = float(native.sample(h, xx, zz))
                    bankd = float(native.sample(dist, xx, zz))
                    if y > 0 and 0. < bankd < 1.4:
                        hood = build[int(zz)-9:int(zz)+10, int(xx)-9:int(xx)+10].sum()
                        score = hood-abs(bankd-.6)*40-abs(minor)*500+8*(side == bank)
                        if all(math.hypot(xx-p[0], zz-p[2]) > 8 for p, _ in result):
                            options.append((score, xx, y, zz, nx, nz))
        assert options, (fraction, bank)
        _, xx, yy, zz, nx, nz = max(options, key=lambda p: p[0])
        result.append((np.array([xx, yy, zz]), np.array([-nx, -nz])))
    return result


# PV (perf task, plan.md 2b): preview_image() used to write the preview to PNG, open that PNG again and decode it,
# only to blend the river overlay on top and save the result over the same path.  A PNG round-trip is lossless, so
# the pixels that came back were exactly the array that went in - blending on that array and saving once produces
# the same file.  PREVIEW_ROUNDTRIP_OFF=1 restores the write/open path.
PREVIEW_ROUNDTRIP_OFF = os.environ.get('PREVIEW_ROUNDTRIP_OFF', '') == '1'


def preview_image(d, h, trees):
    out = dict(h=h, alpha=d['alpha'], ids=d['ids'], trees=trees)
    tmp = native.WORK/f'v16-{SEED}-final.png' if OUT_DIR is None else OUT/'final-preview.png'
    if PREVIEW_ROUNDTRIP_OFF:
        iv.preview(out, tmp)
        img = Image.open(tmp)
    else:
        img = Image.fromarray(iv.preview_rgb(out))
    rd = d['river_dist']
    from scipy.ndimage import map_coordinates
    q = np.arange(img.size[0])+.5
    rr = map_coordinates(rd, np.meshgrid(q, q, indexing='ij'), order=1)
    arr = np.asarray(img).astype(float)
    arr = np.where((rr < 3.6)[..., None], arr*.35+np.array([70, 120, 130])*.65, arr)
    img = Image.fromarray(np.clip(arr, 0, 255).astype('u1'))
    img.save(tmp)
    return img


def marine_layers(d, terrain):
    """Maritime build tiles (water), blocked sea, ocean labels and harbour curves - the export rule.
    Generator 4 (GUI layer view) reuses it for builds made before layers.npz existed."""
    h, build, dsea, x, z, beach, *_ = terrain
    hc = h[1::2, 1::2]
    water_tiles = (hc <= 0) & (hc >= -4.5)
    marine = list(terrain); marine[5] = beach
    water, blocked, ocean = bsv.marine_zones(tuple(marine))
    src_marine = (d['area'] == 8193) & water_tiles
    water |= src_marine & (edt(hc <= 0) < 10) & (beach[1::2, 1::2] > .08)
    groups, _ = label(water)
    pop = np.bincount(groups.ravel()); pop[0] = 0
    water = np.isin(groups, np.flatnonzero(pop > 390))
    ports = b15.harbour_paths(h, water, ocean, d['lay']['beaches'])
    return water, blocked, ocean, ports


def _pts(rows, k):
    return np.array(rows, 'f4') if len(rows) else np.zeros((0, k), 'f4')


def write_layers(path, d, build, water, ports, area, river, hc, fill_pos):
    """Generator 4: map layers for the GUI (tile grids [z, x] of the export, harbour curves, slot positions x/z)."""
    sites = d.get('og_slot_sites', [])
    np.savez_compressed(path, build=np.asarray(build, bool), maritime=np.asarray(water, bool),
                        area=np.asarray(area).astype('u2'), river=np.asarray(river, bool), hc=np.asarray(hc, 'f4'),
                        zone=np.asarray(d['lay']['zone'], bool),
                        ports=_pts([[float(p[0]), float(p[2]), i] for i, (arc, _) in enumerate(ports) for p in arc], 3),
                        og_river=_pts([[s['pos'][0], s['pos'][2]] for s in sites if s['kind'] == 'river'], 2),
                        og_mine=_pts([[s['pos'][0], s['pos'][2]] for s in sites if s['kind'] == 'mine'], 2),
                        fill_river=_pts(list(fill_pos or []), 2))


def main():
    bsv.configure_export()
    if OUT.exists():
        shutil.rmtree(OUT)
    GD.mkdir(parents=True, exist_ok=True)
    d, terrain = load()
    h, build, dsea, x, z, beach, *_ = terrain
    hc = h[1::2, 1::2]
    water, blocked, ocean, ports = marine_layers(d, terrain)
    print('Terrain:', int(build.sum()), 'build tiles,', int(water.sum()), 'maritime tiles,', len(ports), 'harbours', flush=True)
    game, render = native.parse_payloads()
    meta = db.parse(bsv.META_SCHEMA.read_bytes())
    # v1.9: no slot cloning (the game activates a size-dependent random count anyway); slots placed
    # like on the OG islands (objects_v19) - mine pads may level the ground, so this runs before export
    # v1.10: WorkAreas kept with their slots, all slots fixed (ActivateAll), mines at the mountain flank
    # v1.11: OG slot pattern (mines at the building-area edge, river slots on the OG raster, see objects_v111)
    # v1.12: every slot is a transplanted OG site (slots_v112, chosen in run_v16): slot + WorkArea in the OG pose
    author = O19.author_objects if VERSION == '1.9' else O110.author_objects if VERSION == '1.10' else         O111.author_objects if VERSION == '1.11' else O112.author_objects
    og12 = VERSION not in ('1.9', '1.10', '1.11')
    if og12:
        O112.SITES[:] = d['og_slot_sites']
    sites, slot_stats = author(game, meta, terrain, ports, d['river_dist'], CHANNEL, d['lay']['zone'],
                                           np.random.default_rng(SEED+21))
    print('slots', slot_stats, flush=True)
    river_points = rebuild_rivers(game, d['river_paths'], d.get('river_curves'))
    forest = (d['trees'] & (hc > .3) & (d['river_dist'][1::2, 1::2] > 5)).astype('u1')
    # v1.11: no 'make buildable' disc around the mines - it put them into an 8193 pocket inside the mountain
    mine_objs = O112.MINE_OBJS if og12 else O111.MINE_OBJS
    disc_sites = {k: v for k, v in sites.items() if k not in mine_objs}
    if og12:
        patch = d['og_site_patch']
        forest.reshape(-1)[patch['idx'].astype(int)] = patch['tree'].astype(forest.dtype)
    area, river, ford = b15.encode_game(game, terrain, water, blocked, forest, disc_sites)
    if og12:
        # the OG sites keep their own AreaIDs / RiverGrid / FordGrid; AreaIDs block layout like OG
        slot_stats['og_tiles_patched'] = O112.apply_patch(patch, area, river, ford, forest)
        print('og site tiles patched', slot_stats['og_tiles_patched'], flush=True)
        import muendung_g2
        stray = muendung_g2.detached_river_cells(d, river)
        if stray is not None:
            river[stray] = ford[stray] = False
            print('g2 detached river cells removed', int(stray.sum()), flush=True)
        from grund_g1 import DLC_ON
        from minen_f3 import klass
        if DLC_ON and klass(None) in ('VM', 'VS'):
            bridged, removed = muendung_g2.volcanic_river_grid(O112._river_lines(game), river, ford)
            print('g2b volcanic river grid', dict(bridged=bridged, detached=removed), flush=True)
        else:
            bridged = muendung_g2.bridge_orphan_river_cells(d, river)
            if bridged:
                print('g2b orphan river pieces joined to the spline, cells', bridged, flush=True)
        cliff_cells = muendung_g2.cliff_area_ids(d, h, area)
        if cliff_cells:
            print('g2 steep plain tiles relabelled', cliff_cells, flush=True)
        O112.rewrite_grids(game, area, river, ford)
    if VERSION not in ('1.9', '1.10'):
        print('environment grid', O111.environment_grid(game, h, area, forest), flush=True)
    if og12:
        slot_stats['og_env_cells'] = O112.apply_env(game, d['og_site_patch'])
        print('og environment cells', slot_stats['og_env_cells'], flush=True)
    # gameplay displacement from the original patches
    for i, n, b, s in list(attributes(game)):
        if n == 'HeightMap' and s and s[-1] == 'DisplacementHeightMap':
            replace(game, i, d['gdisp'].astype('<i2').tobytes())
    preview = preview_image(d, h, forest > 0)
    flipped = preview.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    flipped.resize((850, 850), Image.Resampling.LANCZOS).save(OUT/'Inselvorschau.png')
    bsv.write_art.__globals__['GD'] = GD
    bsv.write_art(flipped)
    gen3 = d.get('gen3', {})
    import minen_f3                        # N4: DLC classes (N4_CLASS) recolour their steep faces too
    import grund_g1                        # G1: green ground only where the final slope is buildable (OG material step)
    latium = grund_g1.latium_sizes()       # SM: M / S (SF) get the same G1 material step and F1 rock faces as XL / L
    if gen3.get('b3_size', 'XL') in latium and minen_f3.klass(None) not in minen_f3.DLC_CLASSES:
        print('g1 slope material cells', grund_g1.slope_materials(d, material_rank(), gen3.get('seed', 0)), flush=True)
    import boden_t1
    volcanic_surface = grund_g1.DLC_ON and boden_t1.ON and minen_f3.klass(None) in ('VM', 'VS')
    if (not volcanic_surface and (gen3.get('b3_size', 'XL') in latium or minen_f3.klass(None) in minen_f3.DLC_CLASSES)
            and (gen3.get('f1_walls') or {}).get('version')):
        import waende_f1
        print('f1 export rock texels', waende_f1.recolor_final(d), flush=True)
    print('g1 material mips', grund_g1.install_mips(), flush=True)
    materials, bits = export_materials(d)
    native.MATERIAL_BITS = bits
    import sea_edge
    if sea_edge.ENABLED and not M1_CONTINENT_WINDOW:
        import raender_b2
        import sea_layers
        # B2 is the export footprint. Legacy builds use the full island grid.
        n = h.shape[0] // 2
        rect = raender_b2.STATE.get('rect', (0, 0, n, n))
        bits = raender_b2.STATE.get('bits', np.ones((n // 8, n // 8), bool))
        print('m1 offshore vertices', sea_layers.taper_build(h, game, rect, bits), flush=True)
    mesh_count = native.export_meshes(h, bsv.ASSETS)
    page_count = native.export_pages(h, bsv.ASSETS)
    # v1.9: tint quilted from the OG patches (1.8: random noise blotches = 'fleckige Bodentexturen')
    tint_map = ground_v19.quilt_tint(d, np.load(native.WORK/'og-cache/tint-classes.npy'))
    tint = ground_v19.write_tints(tint_map, GD, native.write, native.dds, SIZE)
    far = np.full(h.shape, 1000.)
    native.export_render(render, h, materials, tint, far, far, far)
    for i, n, b, s in list(attributes(render)):
        scope = s[-1] if s else ''
        if scope == 'CoarseDisplacementMap' and n == 'map':
            replace(render, i, d['rdisp'].astype('u1').tobytes())
        elif scope == 'GritMap2' and n == 'map':
            g = d['grit']
            assert g.shape == (2*SIZE, 2*SIZE) and g.dtype == np.uint8
            data = bc.grit_encode(np.dstack([g, np.zeros_like(g)]))
            err = np.abs(bc.grit_decode(data, 2*SIZE)[..., 0].astype(int)-g)
            assert len(data) == len(b) and err.max() <= 20 and err.mean() < .5, (err.max(), err.mean())
            replace(render, i, data)
    props, prop_names = transfer_props(d, render, h, build)
    bsv.bathymetry(render, terrain)
    if VERSION not in ('1.9', '1.10'):
        # v1.11: OG depth coding in WaterInfos (1.10 wrote 'deep' into every water cell -> no turquoise shelf)
        print('water infos', water_v111.water_infos(render, h, terrain[9], SIZE), flush=True)
        # T3: OG WaterFlow (land 0x7F7F) - the constant 'open deep sea' code made every river/spring lake opaque
        print('water flow', water_v111.water_flow(render, h, SIZE), flush=True)
    for i, n, b, s in list(attributes(meta)):
        if n == 'SourceMap':
            replace(meta, i, (PATH+'e').replace('/', '\\').encode('utf-16-le'))
        elif n == 'ActiveMapRect':
            replace(meta, i, struct.pack('<iiii', 0, 0, SIZE, SIZE))
        elif n == 'bits':
            replace(meta, i, bytes([255])*len(b))
    if d.get('f1_src_objects'):          # F1 Zusatz: OG waterfall / spray / audio objects of the spring windows
        import quelle_f1
        slot_stats['f1_waterfall_objects'] = quelle_f1.clone_objects(game, meta, d['f1_src_objects'])
        print('f1 waterfall objects', slot_stats['f1_waterfall_objects'], flush=True)
    if VERSION not in ('1.9', '1.10'):
        # v1.11: object ids encode their 64x64-tile sector (OG: 23/23 slots match); moved objects get ids of their sector
        slot_stats['sector_ids'] = O111.reid_sectors(game, meta)
        print('sector ids', slot_stats['sector_ids'], flush=True)
    if minen_f3.klass(None) != 'K':
        # K2 (tester 23.11.: Kontor stood in the water): harbour curves onto the FINAL heights, OG distance inland of
        # the waterline (the continent writes its own coast curves in kontinent_r4)
        import kontor_k2
        slot_stats['k2_harbour_curves'] = kontor_k2.refit_game(game)
        print('k2 harbour curves', slot_stats['k2_harbour_curves'], flush=True)
        # V6 (tester 04.12.: Kontor only on the right part of the beach): plain Coastline curves along every flat
        # open-sea beach (OG coverage ~.97, generated VS/VM .53-.88); CF_OFF=1 = old export
        import coastfill
        slot_stats['cf_coastfill'] = coastfill.export_hook(game, minen_f3.klass(gen3.get('b3_size', 'XL')))
        print('cf coastfill', {k: slot_stats['cf_coastfill'].get(k) for k in ('added', 'before', 'after', 'gate_ok')},
              flush=True)
        # SC (tester 02.12.: generated XL must be real start islands): one harbour curve -> Coastline_StartCoast
        # (start Kontor + start ship) for XL / L / VS, a7minfo StartCoastDirection; SC_OFF=1 = old export
        import startcoast
        slot_stats['sc_start_coast'] = startcoast.export_hook(game, meta, minen_f3.klass(gen3.get('b3_size', 'XL')))
        print('sc start coast', slot_stats['sc_start_coast'], flush=True)
        # V11 (tester 04.12.: no Kontor on VS): small volcanic islands in the VM gamedata layout (FileVersion 10,
        # per-area managers in every AreaManagerData, empty top-level AreaManager, VM ambient / weather / cooldown
        # state); V11_OFF=1 = old export, V11_CLASSES = classes (default VS)
        import vs_layout
        slot_stats['v11_layout'] = vs_layout.export_hook(game, minen_f3.klass(gen3.get('b3_size', 'XL')))
        print('v11 layout', slot_stats['v11_layout'], flush=True)
    import ship_m2_water
    if (ship_m2_water.ENABLED and not M1_CONTINENT_WINDOW
            and gen3.get('b3_size', 'XL') in latium and minen_f3.klass(None) not in minen_f3.DLC_CLASSES):
        import raender_b2
        n = h.shape[0] // 2
        rect = raender_b2.STATE.get('rect', (0, 0, n, n))
        bits = raender_b2.STATE.get('bits', np.ones((n // 8, n // 8), bool))
        print('m2 marine depth', ship_m2_water.feather(render, game, h, rect, bits), flush=True)
    payloads = {'gamedata.data': db.build(game), 'rd3d.data': db.build(render)}
    binary = rda_writer.write_rda(payloads)
    assert rda_writer.read_rda(binary) == payloads
    import ship_m3_mouth
    if ship_m3_mouth.ENABLED and not M1_CONTINENT_WINDOW:
        m3 = ship_m3_mouth.patch(game, render)
        slot_stats['m3'] = dict(trimmed=sum(r['status'] == 'trimmed' for r in m3['rivers']),
                           crossing_limited=sum(r['status'].startswith('shoreline-crossing') for r in m3['rivers']),
                           removed_props=len(m3['removed_props']))
        if m3['proof'].get('game'):
            payloads['gamedata.data'] = db.build(game)
            payloads['rd3d.data'] = db.build(render)
            binary = rda_writer.write_rda(payloads)
            assert rda_writer.read_rda(binary) == payloads
    native.write(DEST/(STEM+'.a7m'), binary)
    # V7 (tester 04.12.: Kontor preview far out in the sea): no harbour curve may cross water - refit stations that
    # miss the 2.2-tile contour cut the curve instead of being bridged by a chord over the bay; CS_OFF=1 = old export
    import coastsplit
    slot_stats['cs_coastsplit'] = coastsplit.export_hook(game)
    print('cs coastsplit', len(slot_stats['cs_coastsplit'].get('cut') or []), 'curves cut/repositioned', flush=True)
    if slot_stats['cs_coastsplit'].get('cut'):
        payloads['gamedata.data'] = db.build(game)
        binary = rda_writer.write_rda(payloads)
        assert rda_writer.read_rda(binary) == payloads
        native.write(DEST/(STEM+'.a7m'), binary)
    if VERSION not in ('1.9', '1.10'):
        # V18 (tester 04.12.: no Kontor on VS): K2 / coastfill / start-coast pair / coastsplit place or move harbour
        # curves after the sector pass above; every object id gets the OG sector of its final position (sectors per
        # row = island side / 64, sector_ids).  Idempotent; V18_OFF=1 = old ids.
        import sector_ids
        if sector_ids.ON:
            slot_stats['v18_sector_ids'] = O111.reid_sectors(game, meta)
            print('v18 sector ids', slot_stats['v18_sector_ids'], flush=True)
            if isinstance(slot_stats['v18_sector_ids'], dict) and slot_stats['v18_sector_ids'].get('reassigned'):
                payloads['gamedata.data'] = db.build(game)
                binary = rda_writer.write_rda(payloads)
                assert rda_writer.read_rda(binary) == payloads
                native.write(DEST/(STEM+'.a7m'), binary)
    if VERSION not in ('1.9', '1.10'):
        # V24 (tester 05.12. 16:15: the Kontor works per harbour curve, not per island): EVERY Coastline /
        # StartCoast id names the sector of its own first point, also ids the V18 pass skips (no OG flag); the
        # hook asserts it for S / M / VS / VM.  V24_OFF=1 = old.
        import kontor_v24
        import sector_ids
        if kontor_v24.ON:
            slot_stats['v24_curve_ids'] = kontor_v24.export_hook(game, meta, sector_ids.world_side(game, SIZE))
            print('v24 curve ids', slot_stats['v24_curve_ids'], flush=True)
            if isinstance(slot_stats['v24_curve_ids'], dict) and slot_stats['v24_curve_ids'].get('reassigned'):
                payloads['gamedata.data'] = db.build(game)
                binary = rda_writer.write_rda(payloads)
                assert rda_writer.read_rda(binary) == payloads
                native.write(DEST/(STEM+'.a7m'), binary)
    if VERSION not in ('1.9', '1.10'):
        # V19 (tester 05.12.: after R5 only VS-0427 has a Kontor): a7minfo StartCoastDirection inside the window of
        # every Kontor-YES island (1.543-3.165); S / M / VS / VM outside it get the OG value of their size.
        # Runs after startcoast / V18; V19_OFF=1 = old value.
        import sector_ids
        import kontor_v19
        slot_stats['v19_scd'] = kontor_v19.fix_meta(meta, sector_ids.world_side(game, SIZE))
        print('v19 start coast direction', slot_stats['v19_scd'], flush=True)
    native.write(DEST/(STEM+'.a7minfo'), db.build(meta))
    shutil.copy2(bsv.REFERENCE/(STEM+'.a7me'), DEST/(STEM+'.a7me'))
    first, direction = ports[0]
    sx, _, sz = first[len(first)//2]
    dx, dz = direction
    for reach in (28, 42, 56, 70):
        spawn = [int(round((sx+reach*dx)/8)*8), int(round((sz+reach*dz)/8)*8)]
        if 0 <= spawn[0] < SIZE and 0 <= spawn[1] < SIZE and ocean[spawn[1], spawn[0]] == ocean[0, 0] != 0:
            break
    assert ocean[spawn[1], spawn[0]] == ocean[0, 0] != 0
    stats = {'island': f'island_v16 seed {SEED}' if 'gen3' not in d else f'generator_v3 seed {SEED} variant {d["gen3"]["variant"]}',
             'method': 'quilted from 12 original roman islands' if 'gen3' not in d else
             'makro_v2 plan (seed only) + quilted from 12 original roman islands', 'terrain_pickle': str(PKL),
             'patches': len(d['placed']), 'source_islands': sorted({ogdata.NAMES[p[0]] for p in d['placed']}),
             'buildable_land_tiles': int(build.sum()), 'xl04_buildable_land_tiles_same_rule': 41992,
             'area_8193_dry_tiles': int(((area == 8193) & (hc > 0)).sum()), 'xl04_area_8193_dry_tiles': 44951,
             'maritime_build_tiles': int(water.sum()), 'xl04_maritime_build_tiles': 7921,
             'dry_tiles': int((hc > 0).sum()), 'xl04_dry_tiles': 104067,
             'harbour_curves': len(ports), 'river_control_points': river_points, 'river_tiles': int(river.sum()), 'ford_tiles': int(ford.sum()),
             'terrain_peak_m': float(h.max()), 'meshes': mesh_count, 'height_pages': page_count,
             'forest_tiles': int(forest.sum()), 'props': props, 'slots': slot_stats, 'flagship_spawn_local': spawn, 'live_game_tested': False}
    (OUT/'Pruefbericht.json').write_text(json.dumps(stats, indent=2)+'\n', encoding='utf-8')
    if OUT_DIR is not None:
        # Generator 4: layer file for the GUI map view (generator mode only, the 1.x builds stay unchanged)
        write_layers(OUT/'layers.npz', d, build, water, ports, area, river, hc, slot_stats.get('own_river_fill_pos'))
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
