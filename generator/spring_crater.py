"""Crater detection of Ship Q1 (q1fill.py, unchanged): the dry crater behind the waterfall lip of a spring.

Cause (OG roman_island_large_01, donor of the spring module L01-q2): in OG a second river flows into the pool from
behind and covers its back half.  The generator pastes the pool terrain but keeps only the outflowing river, whose
spline starts in the middle of the pool with a flat cap.  The bed behind the cap is already below the spring water
level, so no height has to change: the river spline gets a few control points upstream of its head, at the water
level of the head, on the straight line through the tangent of the head.

  crater mask   cells (quarter tile) behind the cap line of the head whose terrain is below the head water level
                and which are connected to the cap; it must be closed (not reach the survey window border).
  fill          new control points every ROW tiles from the back of the mask to the head; the width of each is the
                cross extent of the mask there plus MARGIN.  All existing control points keep every value.
  proof         visible new water (water above terrain that was not there before) must lie inside the mask.
"""
from dataclasses import dataclass
import struct

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

import river_surface as RS

STEP = .25
EPS = .005            # water counts as visible when it is this much above the terrain (as river_surface)
WIN = 34.             # survey window behind / beside the head (tiles); a crater that reaches it is open
ROW = 1.              # spacing of the new control points (tiles); OG heads have points .7-5 tiles apart
MARGIN = .5           # the strip edge lies this far inside the bank
MIN_TILES = 20.       # smaller dry patches behind a head are not the pool of a spring module
MIN_DEPTH = .5        # m: the bed of a pool lies this far below the water somewhere
NECKS = (2., 3.)      # tiles: opening radii tried on a breached rim (the OG inflow channel is 3-6 tiles wide)
FRINGE = 1.           # tiles of bed grown back after the opening
EDGE_MAX = 9.         # tiles: a wider breach is not filled (the water edge would hang over open ground)
MIN_HEAD = 6.         # m: a narrower river head is not the pool of a spring module (as river_surface)
EIGHT = np.ones((3, 3), bool)
# Crater of the standard spring module (pool of OG L01-q2, head width 20.31) in the head frame: (s, t_from, t_to)
# runs at quarter-tile spacing, s < 0 behind the head, t across.  Majority of the 12 closed-rim craters of the
# installed islands (mirrored to this orientation; 99 % of the cells agree in >= 11 of 12).  It marks the crater
# where the rim of the module was blended away and the bed runs on into lower ground.
TEMPLATE_RUNS = (
    (-11.75, 3.5, 3.5), (-11.5, 3.25, 3.75), (-11.25, 3.25, 4), (-11, 3.25, 4.25), (-10.75, 3.25, 4.5),
    (-10.5, 3.25, 4.75), (-10.25, 3, 5.25), (-10, 2.5, 5.5), (-9.75, 1.75, 5.75), (-9.5, 1.5, 6.5),
    (-9.25, -1.75, 7.25), (-9, -2.75, 7.5), (-8.75, -3.25, 7.75), (-8.5, -3.75, 8), (-8.25, -4, 8.25), (-8, -4, 8),
    (-7.75, -4.25, 8.25), (-7.5, -4, 8.25), (-7.25, -5.25, -5.25), (-7.25, -3.75, 8), (-7, -5.75, -5.5),
    (-7, -3.5, 8), (-6.75, -6.25, -5.5), (-6.75, -3.25, 8), (-6.5, -6.75, -5.75), (-6.5, -3.25, 8),
    (-6.25, -8, -5.5), (-6.25, -3, 7.75), (-6, -9, -5.5), (-6, -3, 7.75), (-5.75, -9.25, -5.25), (-5.75, -3, 7.75),
    (-5.5, -9.25, -5.25), (-5.5, -3, 7.75), (-5.25, -9.25, -5), (-5.25, -3, 8), (-5, -9.25, -5), (-5, -3, 8),
    (-4.75, -9.25, -4.75), (-4.75, -3, 8), (-4.5, -9.25, -4.5), (-4.5, -3, 8), (-4.25, -9, 8.25),
    (-4, -8.75, 8.25), (-3.75, -9, 8.25), (-3.5, -9.25, 8.25), (-3.25, -9.5, 8.25), (-3, -9.5, 8.25),
    (-2.75, -9.5, 8), (-2.5, -9.5, 7.75), (-2.25, -9.5, 7.5), (-2, -9.5, 7.25), (-1.75, -9.25, 7),
    (-1.5, -9.25, 6.75), (-1.25, -9.25, 6.5), (-1, -9.25, 6.25), (-0.75, -9.25, 6.25), (-0.5, -9.25, 6),
    (-0.25, -9.25, 6), (0, -9, -0.25),
)
TEMPLATE_HEAD = 20.    # m: heads at least this wide are the standard module
TEMPLATE_COVER = .95   # share of the template that must be below the water level
TEMPLATE_EDGE = 12.    # tiles: longest breach in a template crater that is filled


@dataclass
class Crater:
    origin: np.ndarray
    direction: np.ndarray
    cross: np.ndarray
    level: float
    s: np.ndarray
    t: np.ndarray
    xz: np.ndarray
    floor: np.ndarray
    old: np.ndarray       # visible water of the unchanged river
    wet: np.ndarray       # terrain below the head level, behind the cap line
    mask: np.ndarray      # the crater
    closed: bool
    near: float = 1.   # the last new point keeps this distance to the head (1.5 x its in-handle)
    neck: float = 0.    # opening radius (tiles) that separated a breached rim from the channel (0 = closed rim)
    open_edge: float = 0.  # tiles of crater edge without a bank (the mouth of the breach channel)

    @property
    def tiles(self):
        return float(self.mask.sum()*STEP**2)


def frame(curve):
    origin = curve.p[0, [0, 2]].astype(float)
    tangent = curve.o[0, [0, 2]].astype(float)
    if np.linalg.norm(tangent) < 1e-4:
        tangent = curve.p[1, [0, 2]] - origin
    direction = RS.unit(tangent)
    return origin, direction, direction[::-1] * [-1, 1]


def head_water(curve, xz, tiles=2*WIN+8):
    p, w, _ = curve.dense()
    end = min(len(p), int(np.searchsorted(RS.arc(p[:, [0, 2]]), tiles))+1)
    flat = xz.reshape(-1, 2)
    return RS.surface_at(flat, p[:end], w[:end]).reshape(xz.shape[:2])


def survey(h, curve):
    """Crater behind the head of one river, or None when the head has no dry bed behind its cap."""
    origin, direction, cross = frame(curve)
    level = float(curve.p[0, 1])
    if level <= .5 or curve.w[0] < MIN_HEAD:
        return None
    s = np.arange(-WIN, 2.+STEP/2, STEP)
    t = np.arange(-WIN, WIN+STEP/2, STEP)
    xz = origin + s[:, None, None]*direction + t[None, :, None]*cross
    floor = RS.sample(h, xz)
    old = head_water(curve, xz) >= floor + EPS
    near = 1.5*float(np.linalg.norm(curve.i[0, [0, 2]]))
    behind = np.broadcast_to(s[:, None] <= 1e-6, floor.shape)
    depth = level - floor
    wet = (depth >= EPS) & behind
    seed_area = behind & (s[:, None] >= -1.) & (abs(t[None, :]) <= curve.w[0]/2)

    def component(threshold):
        labels, _ = label((depth >= threshold) & behind, EIGHT)
        seeds = labels[seed_area]
        seeds = seeds[seeds != 0]
        if not len(seeds):
            return None
        part = labels == np.bincount(seeds).argmax()
        if part[0].any() or part[:, 0].any() or part[:, -1].any():
            return None
        return part

    neck = 0.
    core = component(EPS)
    if core is None:
        if not wet[seed_area].any():
            return None
        # The rim has a breach: in OG a second river enters the pool there, and its channel now leads out to lower
        # ground.  The crater ends at the mouth of that channel: remove everything narrower than 2 r tiles
        # (morphological opening), keep the part at the cap, and grow it back inside the bed.
        padded = wet | np.broadcast_to(s[:, None] > 1e-6, floor.shape)
        for r in NECKS:
            n = int(round(r/STEP))
            disc = np.hypot(*np.mgrid[-n:n+1, -n:n+1]) <= n
            labels, _ = label(binary_erosion(padded, disc, border_value=0) & behind, EIGHT)
            seeds = labels[behind & (s[:, None] >= -(r+2.)) & (abs(t[None, :]) <= curve.w[0]/2)]
            seeds = seeds[seeds != 0]
            if not len(seeds):
                continue
            part = binary_dilation(labels == np.bincount(seeds).argmax(), disc) & wet
            for _ in range(int(round(FRINGE/STEP))):      # corners and shore the opening rounded off
                part = binary_dilation(part, EIGHT) & wet
            if part[0].any() or part[:, 0].any() or part[:, -1].any():
                continue
            core, neck = part, r
            break
        else:
            core = template_core(s, t, wet, curve.w[0])
            if core is None:
                mask = np.isin(label(wet)[0], np.unique(label(wet)[0][seed_area & wet])) & ~old
                return Crater(origin, direction, cross, level, s, t, xz, floor, old, wet, mask, False, near,
                              np.inf, 0.)
            neck = -1.     # template crater
    low = wet | ((depth >= EPS) & ~behind)

    def edge(part):
        # ground below the water level beside the old strip, downstream of the cap line, is foreign too: a bed
        # that continues there is not a crater behind the cap
        return float((part & ~old & binary_dilation(low & ~part & ~old, EIGHT)).sum()*STEP)

    open_edge = edge(core)
    if neck > 0 and open_edge > EDGE_MAX:
        alt = template_core(s, t, wet, curve.w[0])
        if alt is not None and edge(alt) < open_edge:
            core, neck, open_edge = alt, -1., edge(alt)
    # the cap line itself (s = 0, inside the head width) belongs to the pool when its bed is below the water
    cap = np.broadcast_to((abs(s[:, None]) < STEP/2) & (abs(t[None, :]) <= curve.w[0]/2), floor.shape) & wet
    return Crater(origin, direction, cross, level, s, t, xz, floor, old, wet, (core | cap) & ~old, True, near, neck,
                  open_edge)


def template(s, t):
    out = np.zeros((len(s), len(t)), bool)
    for q, a, b in TEMPLATE_RUNS:
        i = int(round((q - s[0])/STEP))
        if 0 <= i < len(s):
            out[i] |= (t >= a - 1e-6) & (t <= b + 1e-6)
    return out


def template_core(s, t, wet, head):
    """Crater of the standard module when its rim is breached too wide for the opening: the template in the
    mirror that lies below the water level best, or None."""
    if head < TEMPLATE_HEAD:
        return None
    base = template(s, t)
    best = None
    for m in (base, base[:, ::-1]):
        cover = float((m & wet).sum())/max(m.sum(), 1)
        if best is None or cover > best[0]:
            best = (cover, m)
    if best[0] < TEMPLATE_COVER:
        return None
    return best[1] & wet
