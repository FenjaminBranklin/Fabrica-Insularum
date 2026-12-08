"""T1: ground texture like OG - one blend model for every material level (no far-distance sand chunks, no tile stairs).

Measured on the OG island roman_island_extralarge_04 (report source/generator-t1/results):
  * The engine reads the six packed 5-bit layer alphas as WEIGHTS: material share = alpha_m / sum(alpha).  Across
    id-cell borders with different id words the OG level 0 is continuous only in this model (mean jump .053 vs .024
    inside a cell); read as a lerp-over stack the same OG data would jump .199 at every such border.
  * The OG coarse levels (materialmaps/1..3, rd3d MaterialAlphas2/IDs2) are the per-material MEAN of the raw alphas of
    the finer level, ids in the children's layer order (ids word = ordered union of the 2 x 2 child cells).  This
    reproduces OG level k from OG level k-1 to 3.5 of 83 alpha units; the G1 lerp-over solve misses by 42.
G1 (grund_g1.downsample / slope_materials._encode) solved the alphas for a lerp-over stack: bottom layer forced to 31,
upper layers alpha = share / remaining.  Read as weights by the game, every coarse level shifted to the bottom
material (XL-0008: sand 7 .55 -> .63, grass 1 .069 -> .030) - the far chunks turn sandy and switch back to the level-0
look when the camera comes close.  Level-0 cells re-encoded that way stood out as tile patches with staircase edges.
T1 keeps everything in the weight model:
  1 mip(): OG coarse levels (raw per-material mean, children order);
  2 encode_cells(): re-encoding of edited cells keeps the cell's slot order and the texel's raw alpha sum;
  3 soften(): the last level-0 step - id-cell borders whose visible material jumps more than the OG border p95 are
    blended over a noisy band of continuous per-material weights (the cut of a hard per-cell mask becomes a soft
    organic transition like the OG brush)."""
import os

import ogdata  # noqa: F401  (python-packages: scipy)
import numpy as np
from scipy.ndimage import gaussian_filter as gf, binary_dilation, distance_transform_edt as edt

VERSION = 't1.1'
ON = os.environ.get('T1_GROUND_OFF', '') != '1'
SH = (5*np.arange(6)).astype(np.int64)
JUMP_T = .18          # OG level 0: p95 of the weight jump across differing id-cell borders .173
SOFT_SIGMA = 4.5      # alpha texels (8 per tile): blend width of a softened border (~1.2 tiles)
SOFT_REACH = 5.       # id cells (4 per tile) around a hard border that join the blend (noisy edge)
SOFT_NOISE = 1.5      # id cells of noise on the band edge
STATS = {}
# TF (perf task, plan.md 1c): soften() blurs every material channel in one 3-D gaussian instead of one
# 2-D gaussian per present material (up to 32 calls, each two correlate1d passes).  T1_SOFT_FAST_OFF=1
# restores the per-material loop.  See soft_blur().
SOFT_FAST_OFF = os.environ.get('T1_SOFT_FAST_OFF', '') == '1'


def unpack(a, i):
    """packed alpha (...), ids at the same resolution (...) -> layer alphas (..., 6) float32, layer mats (..., 6)."""
    a = np.asarray(a).astype(np.int64)
    i = np.asarray(i).astype(np.int64)
    al = ((a[..., None] >> SH) & 31).astype(np.float32)
    m = (i[..., None] >> SH) & 31
    return al, m


def raw32_ref(a, i):
    """per-material raw alpha (..., 32): what the engine weighs (sum over layers carrying the same material)."""
    al, m = unpack(a, i)
    W = np.zeros(al.shape[:-1]+(32,), np.float32)
    for k in range(6):
        np.put_along_axis(W, m[..., k:k+1], np.take_along_axis(W, m[..., k:k+1], -1)+al[..., k:k+1], -1)
    return W


# P4 (task f5bfd18914): raw32 / the layer positions of mip without the six (..., 6) int64 layer arrays and
# take / put_along_axis: one flat index per layer (texel*32 + material), the same float32 additions in the same layer
# order k = 0..5 (W[idx] + al is exactly take_along_axis(W, m_k) + al_k; a texel has one material per layer, so the
# indices of one layer are unique).  Shifts in the input's own integer dtype give the same 5-bit fields as the old
# int64 copy (bits <= 29).  P4_OFF=1: the *_ref functions.
P4_OFF = os.environ.get('P4_OFF', '') == '1'


def _p4_words(a):
    a = np.asarray(a)
    return a if a.dtype.kind in 'ui' else a.astype(np.int64)


def _p4_index(i, n):
    """flat (texel*32 + material) index of every layer of the id words i (n texels, flattened)."""
    base = np.arange(0, 32*n, 32, dtype=np.intp)
    return [base+((i >> int(SH[k])) & 31).astype(np.intp) for k in range(6)]


def raw32(a, i):
    """per-material raw alpha (..., 32): what the engine weighs (sum over layers carrying the same material)."""
    a, i = _p4_words(a), _p4_words(i)
    if P4_OFF or a.shape != i.shape:
        return raw32_ref(a, i)
    n = a.size
    af, idx = a.reshape(-1), _p4_index(i.reshape(-1), n)
    W = np.zeros(32*n, np.float32)
    for k in range(6):
        W[idx[k]] += ((af >> int(SH[k])) & 31).astype(np.float32)
    return W.reshape(a.shape+(32,))


def weights(a, i):
    """engine material shares (..., 32), sum 1 (0 where all alphas are 0)."""
    W = raw32(a, i)
    return W/np.maximum(W.sum(-1, keepdims=True), 1e-6)


# ------------------------------------------------------------------ 1 OG coarse levels
def mip_ref(alpha, ids, rank, band=128):
    """Half-resolution material level like the OG files: alpha S x S, ids S/2 x S/2 -> alpha S/2 x S/2, ids S/4 x S/4.
    Raw alpha per material averaged over 2 x 2 texels; per output id cell the 6 materials with the largest raw
    sum, in the mean layer position they have in the 2 x 2 child cells (OG keeps the children's order)."""
    S = alpha.shape[0]//2
    out_a = np.zeros((S, S), np.uint32)
    out_i = np.zeros((S//2, S//2), np.uint32)
    rank = np.asarray(rank, np.float64)
    for r0 in range(0, S, band):
        r1 = min(S, r0+band)
        a = np.asarray(alpha[2*r0:2*r1])
        ic = np.asarray(ids[r0:r1])                                       # child id cells (r1-r0, S)
        R = raw32(a, ic.repeat(2, 0).repeat(2, 1))
        Ra = R.reshape(r1-r0, 2, S, 2, 32).mean((1, 3))                   # output alpha texels
        Ri = Ra.reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))          # output id cells
        _, m = unpack(np.zeros(ic.shape, np.int64), ic)
        pos = np.zeros(ic.shape+(32,), np.float32)
        cnt = np.zeros(ic.shape+(32,), np.float32)
        for k in range(6):
            np.put_along_axis(pos, m[..., k:k+1], np.float32(k), -1)
            np.put_along_axis(cnt, m[..., k:k+1], np.float32(1), -1)
        pos = (pos*cnt).reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))
        cnt = cnt.reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))
        pos = np.where(cnt > 0, pos/np.maximum(cnt, 1), 6+rank[None, None, :])
        top = np.argsort(-Ri, axis=-1, kind='stable')[..., :6]
        present = np.take_along_axis(Ri, top, -1) > 0
        key = np.where(present, np.take_along_axis(pos, top, -1)+1e-3*rank[top], 99.)
        order = np.argsort(key, axis=-1, kind='stable')
        top = np.take_along_axis(top, order, -1)
        present = np.take_along_axis(present, order, -1)
        mats = np.where(present, top, 0).astype(np.int64)
        out_i[r0//2:r1//2] = (mats << SH).sum(-1).astype(np.uint32)
        tp = top.repeat(2, 0).repeat(2, 1)
        pp = present.repeat(2, 0).repeat(2, 1)
        q = np.clip(np.rint(np.take_along_axis(Ra, tp, -1)), 0, 31).astype(np.int64)*pp
        out_a[r0:r1] = (q << SH).sum(-1).astype(np.uint32)
    return out_a, out_i


def mip(alpha, ids, rank, band=128):
    """Half-resolution material level like the OG files: alpha S x S, ids S/2 x S/2 -> alpha S/2 x S/2, ids S/4 x S/4.
    Raw alpha per material averaged over 2 x 2 texels; per output id cell the 6 materials with the largest raw
    sum, in the mean layer position they have in the 2 x 2 child cells (OG keeps the children's order)."""
    if P4_OFF:
        return mip_ref(alpha, ids, rank, band)
    S = alpha.shape[0]//2
    out_a = np.zeros((S, S), np.uint32)
    out_i = np.zeros((S//2, S//2), np.uint32)
    rank = np.asarray(rank, np.float64)
    for r0 in range(0, S, band):
        r1 = min(S, r0+band)
        a = np.asarray(alpha[2*r0:2*r1])
        ic = np.asarray(ids[r0:r1])                                       # child id cells (r1-r0, S)
        R = raw32(a, ic.repeat(2, 0).repeat(2, 1))
        Ra = R.reshape(r1-r0, 2, S, 2, 32).mean((1, 3))                   # output alpha texels
        Ri = Ra.reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))          # output id cells
        ic = _p4_words(ic)
        idx = _p4_index(ic.reshape(-1), ic.size)
        pos = np.zeros(ic.size*32, np.float32)
        cnt = np.zeros(ic.size*32, np.float32)
        for k in range(6):
            pos[idx[k]] = np.float32(k)
            cnt[idx[k]] = np.float32(1)
        pos = pos.reshape(ic.shape+(32,))
        cnt = cnt.reshape(ic.shape+(32,))
        pos = (pos*cnt).reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))
        cnt = cnt.reshape((r1-r0)//2, 2, S//2, 2, 32).sum((1, 3))
        pos = np.where(cnt > 0, pos/np.maximum(cnt, 1), 6+rank[None, None, :])
        top = np.argsort(-Ri, axis=-1, kind='stable')[..., :6]
        present = np.take_along_axis(Ri, top, -1) > 0
        key = np.where(present, np.take_along_axis(pos, top, -1)+1e-3*rank[top], 99.)
        order = np.argsort(key, axis=-1, kind='stable')
        top = np.take_along_axis(top, order, -1)
        present = np.take_along_axis(present, order, -1)
        mats = np.where(present, top, 0).astype(np.int64)
        out_i[r0//2:r1//2] = (mats << SH).sum(-1).astype(np.uint32)
        tp = top.repeat(2, 0).repeat(2, 1)
        pp = present.repeat(2, 0).repeat(2, 1)
        q = np.clip(np.rint(np.take_along_axis(Ra, tp, -1)), 0, 31).astype(np.int64)*pp
        out_a[r0:r1] = (q << SH).sum(-1).astype(np.uint32)
    return out_a, out_i


# ------------------------------------------------------------------ 2 cell re-encoding in the weight model
def encode_cells(idw, W, scale, rank):
    """Re-encode edited id cells.  idw (c,) old id words, W (c, 4, 32) new material shares of the 4 texels,
    scale (c, 4) raw alpha sum to give each texel (its old sum: neighbours interpolate against the same magnitude).
    Six strongest materials per cell; materials the cell already had keep their slot, new ones take the freed slots.
    Returns id words (c,), alpha words (c, 4)."""
    rank = np.asarray(rank, np.float64)
    c = len(idw)
    Sm = W.sum(1)                                                        # (c, 32)
    top = np.argsort(-Sm, axis=1, kind='stable')[:, :6]
    keep = np.take_along_axis(Sm, top, 1) > 1e-4
    _, old = unpack(np.zeros(c, np.int64), np.asarray(idw))             # (c, 6) old slot materials
    slots = np.full((c, 6), -1, np.int64)
    used = np.zeros((c, 6), bool)
    for j in range(6):                                                   # retained materials: old slot
        mj = top[:, j]
        hit = (old == mj[:, None]) & ~used & keep[:, j:j+1]
        ok = hit.any(1)
        s = np.argmax(hit, 1)
        slots[ok, s[ok]] = mj[ok]
        used[ok, s[ok]] = True
        top[ok, j] = -1
    for r in np.argsort(rank[np.clip(top, 0, 31)]+99*(top < 0), axis=1, kind='stable').T:   # new ones, OG rank order
        mj = top[np.arange(c), r]
        kj = keep[np.arange(c), r] & (mj >= 0)
        free = ~used
        s = np.argmax(free, 1)
        ok = kj & free.any(1)
        slots[ok, s[ok]] = mj[ok]
        used[ok, s[ok]] = True
    mats = np.where(used, slots, 0)
    ids = (mats << SH).sum(1)
    ws = np.take_along_axis(W, mats[:, None, :].repeat(4, 1), 2)*used[:, None, :]
    # a material named twice in a word (absent slot 0 next to a real material 0) carries its share once
    tot = ws.sum(2, keepdims=True)
    ws = ws/np.maximum(tot, 1e-6)
    a = ws*scale[..., None]
    mx = a.max(2, keepdims=True)
    a = np.where(mx > 31, a*31/np.maximum(mx, 1e-6), a)
    q = np.clip(np.rint(a), 0, 31).astype(np.int64)
    empty = q.sum(2) == 0                                                # never an all-zero texel
    if empty.any():
        first = np.argmax(used, 1)
        e = np.nonzero(empty)
        q[e[0], e[1], first[e[0]]] = 31
    return ids, (q << SH).sum(2)


# ------------------------------------------------------------------ 3 soft borders (last level-0 step)
def _jumps(alpha, ids, band=256):
    """id-cell grid (n, n): largest weight jump to the right / lower neighbour cell across the shared border."""
    n = ids.shape[0]
    J = np.zeros((n, n), np.float32)
    for r0 in range(0, n, band//2):
        r1 = min(n, r0+band//2+1)
        a = np.asarray(alpha[2*r0:2*r1])
        ic = np.asarray(ids[r0:r1])
        W = weights(a, ic.repeat(2, 0).repeat(2, 1))
        jx = np.abs(W[:, 2::2]-W[:, 1:-1:2]).sum(-1)/2                  # texel 2c+1 | 2c+2
        jx = jx.reshape(-1, 2, jx.shape[1]).max(1)
        jy = np.abs(W[2::2]-W[1:-1:2]).sum(-1)/2
        jy = jy.reshape(jy.shape[0], -1, 2).max(2)
        rows = min(r1, n)-r0
        J[r0:r0+rows, :-1] = np.maximum(J[r0:r0+rows, :-1], jx[:rows])
        J[r0:r0+min(rows, jy.shape[0]), :] = np.maximum(J[r0:r0+min(rows, jy.shape[0]), :], jy[:rows])
    return J


def soft_blur(Wt):
    """Blur every material channel of a weight cube (..., 32) with SOFT_SIGMA, mode 'nearest'.

    TF (perf task, plan.md 1c).  One 3-D gaussian with sigma (SOFT_SIGMA, SOFT_SIGMA, 0) instead of one 2-D
    gaussian per material that the cube carries (up to 32 calls, each two correlate1d passes over a 96-id-cell
    window).  Exact, not approximate: scipy drops the axes whose sigma is 0, so the weights, the mode and the
    boundary handling of axes 0 and 1 are exactly those of the per-channel calls, and the channel axis stays
    independent because no mass crosses it.  Channels with no material in the window are all zero and a gaussian
    of zeros is zeros, so the present-material list of the reference loop does not have to be reproduced.
    Dtype is unchanged (float32 in -> float32 out).  T1_SOFT_FAST_OFF=1 restores the per-material loop.

    Measured (Windows 10, 2026-12-07, S-0196 build child): see STATS / the module docstring.
    """
    if SOFT_FAST_OFF:
        used = np.nonzero(Wt.reshape(-1, 32).max(0) > 0)[0]
        Wb = np.zeros_like(Wt)
        for mat in used:
            Wb[..., mat] = gf(Wt[..., mat], SOFT_SIGMA, mode='nearest')
        return Wb
    return gf(Wt, sigma=(SOFT_SIGMA, SOFT_SIGMA, 0), mode='nearest')


def soften(d, rank, seed=0, protect=None, tile=96):
    """Blend every hard id-cell border of the final level 0 (d['alpha'], d['ids'] in place).  protect: id cells that
    keep their material (cliff faces: F1 rock walls stay rock).  Returns cells changed."""
    if not ON:
        return 0
    alpha, ids = d['alpha'], d['ids']
    n = ids.shape[0]
    J = _jumps(alpha, ids)
    hard = J > JUMP_T
    STATS['hard_borders'] = int(hard.sum())
    if not hard.any():
        return 0
    rng = np.random.default_rng([int(seed), 1171])
    nz = gf(rng.standard_normal((n, n)).astype(np.float32), 2.)
    nz /= nz.std()+1e-9
    near = binary_dilation(hard, iterations=int(SOFT_REACH+2*SOFT_NOISE))
    dist = np.where(near, edt(~hard), 99.).astype(np.float32)
    m = np.clip(1-(dist-SOFT_NOISE*nz)/SOFT_REACH, 0, 1)                # blend weight per id cell, noisy band edge
    m = m*m*(3-2*m)
    cells = m > .02
    if protect is not None:
        cells &= ~protect
    changed = 0
    g = int(np.ceil(3*SOFT_SIGMA))+2
    for r0 in range(0, n, tile):
        for c0 in range(0, n, tile):
            sel = cells[r0:r0+tile, c0:c0+tile]
            if not sel.any():
                continue
            z0, z1 = max(0, 2*r0-g), min(2*n, 2*(r0+tile)+g)
            x0, x1 = max(0, 2*c0-g), min(2*n, 2*(c0+tile)+g)
            a = np.asarray(alpha[z0:z1, x0:x1])
            ic = np.asarray(ids[z0//2:(z1+1)//2, x0//2:(x1+1)//2]).repeat(2, 0).repeat(2, 1)[:z1-z0, :x1-x0]
            R = raw32(a, ic)
            Ssum = R.sum(-1)
            Wt = R/np.maximum(Ssum[..., None], 1e-6)
            Wb = soft_blur(Wt)
            Sb = gf(Ssum, SOFT_SIGMA, mode='nearest')
            ci, cj = np.nonzero(sel)
            ci, cj = ci+r0, cj+c0
            ti = 2*ci[:, None]+np.array([0, 0, 1, 1])-z0
            tj = 2*cj[:, None]+np.array([0, 1, 0, 1])-x0
            w = m[ci, cj][:, None, None]
            Wn = (1-w)*Wt[ti, tj]+w*Wb[ti, tj]
            sc = (1-w[..., 0])*Ssum[ti, tj]+w[..., 0]*Sb[ti, tj]
            nid, nal = encode_cells(ids[ci, cj], Wn, sc, rank)
            ids[ci, cj] = nid.astype(ids.dtype)
            alpha[ti+z0, tj+x0] = nal.astype(alpha.dtype)
            changed += len(ci)
    STATS['soft_cells'] = changed
    return changed


def cliff_cells(h, n_ids, limit=1.2):
    """id cells of tiles whose steepest neighbourhood slope exceeds limit m / tile (waende_f1.measure: cliffs > 1.5)."""
    from scipy.ndimage import maximum_filter
    gh = np.asarray(h)
    n = (gh.shape[0]-1)//2
    gy, gx = np.gradient(gh, .5)
    st = maximum_filter(np.hypot(gx, gy), 3)[1::2, 1::2][:n, :n] > limit
    f = n_ids//n
    return st.repeat(f, 0).repeat(f, 1)
