"""A2: road link of cut-off mine / river slots (strasse_slots_cut == 0 made in the terrain stage).

A1 builds had strasse_slots_cut red on 6 of 18 XL builds: the copied OG mine window keeps its own road pocket, but
where the window met our relief its fade ring became a 3-6 tile wall (grade > .35) between the pocket and the main
road network.  plateau_b3._road_fix (b3.7) tried ramps but never through the copied window and without smoothing the
quilted micro relief, so the ramps stayed above the build grade.  road_link: the same ramp builder
(plateau_b3._lobe_corridors) from the pocket to the main network, allowed through the window's fade ring (only KEEP
tiles around every slot position stay exact), the ramp core smoothed, and the window's own AreaIDs (og_site_patch,
re-applied by the build) follow the ramp.  Kept only if fewer slots are cut (plateau_b3._road_cut emulation of
raender_b2.strasse_values).  Called by terrassen_a2.install after the terrace step.
"""
import ogdata  # noqa: F401  (python-packages on sys.path)
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter as gf, label

VERSION = 'a2.1'

LINK = dict(keep=7., iters=4, reach=6., max_grade=.17, half_w=4., taper=4., max_gap=40., max_dz=8., tries=24,
            min_len=10., smooth=2)


def road_link(out, info=None):
    import plateau_b3 as pb
    info = {} if info is None else info
    gh = out['h']
    n = (gh.shape[0]-1)//2
    rd = out.get('river_dist')
    sites = out.get('og_slot_sites', [])
    zz, xx = np.mgrid[:n, :n]+.5
    rim = np.zeros((n, n), bool)
    for q in sites:
        rim |= np.hypot(xx-q['pos'][0], zz-q['pos'][2]) < LINK['keep']
    wrim = (~rim).astype(np.float32)
    pt = out.get('og_site_patch')
    ppos = np.full(n*n, -1, np.int64)
    if pt is not None and len(pt.get('idx', [])):
        pidx = np.asarray(pt['idx']).astype(int)
        okp = pidx < n*n
        ppos[pidx[okp]] = np.flatnonzero(okp)
    net, road, cut = pb._road_cut(gh, out, rd, sites)
    info['link_before'] = len(cut)
    cfg = dict(pb.B3_LOBE, max_grade=LINK['max_grade'], half_w=LINK['half_w'], taper=LINK['taper'],
               max_gap=LINK['max_gap'], max_dz=LINK['max_dz'], tries=LINK['tries'], min_len=LINK['min_len'],
               site_soft=True)
    for _ in range(LINK['iters']):
        if not cut or net is None:
            break
        lab, _ = label(road)
        blobs = []
        for x in cut:
            near = np.hypot(xx-x['pos'][0], zz-x['pos'][2]) <= LINK['reach']
            ids = np.unique(lab[near & road])
            blob = np.isin(lab, ids[ids > 0]) & ~net
            if blob.sum() < 4:
                blob = near & (gh[1::2, 1::2][:n, :n] > .3)
            blobs.append(blob)
        gh0, area0 = gh.copy(), np.array(out['area'], copy=True)
        parea0 = np.array(pt['area'], copy=True) if pt is not None and 'area' in pt else None
        hc = gh[1::2, 1::2][:n, :n]
        made = pb._lobe_corridors(gh, hc, out['area'], None, None, None, None, wrim, rd, cfg, info,
                                  tgt=net & (wrim >= .99), blobs=blobs)
        if not made:
            break
        # the ramp is an offset of the smoothed surface: the quilted micro relief of the wall it crosses stays and
        # keeps the ramp above the build grade (.25) -> the ramp core is smoothed (not within KEEP of a slot)
        chg = np.abs(gh-gh0) > .05
        for _s in range(LINK['smooth']):
            W = np.clip(gf(binary_dilation(chg, iterations=2).astype(float), 1.5)*1.5, 0, 1)
            W *= np.repeat(np.repeat(np.pad(wrim, ((0, 1), (0, 1)), mode='edge'), 2, 0), 2, 1)[:gh.shape[0], :gh.shape[1]]
            gh[...] = gh*(1-W)+gf(gh, 3.)*W
        if parea0 is not None:            # the copied OG window AreaIDs follow the ramp (else the build resets them)
            ch = np.flatnonzero((out['area'][:n, :n] != area0[:n, :n]).ravel())
            pp = ppos[ch]
            pt['area'][pp[pp >= 0]] = 8193
            # ramp tiles inside the window that were OG mountain ground but already 8193 in the plan
            core = np.flatnonzero(((np.abs(gh-gh0)[1::2, 1::2][:n, :n] > .05) & ~rim).ravel())
            pp = ppos[core]
            pp = pp[pp >= 0]
            pt['area'][pp[np.asarray(pt['area'])[pp] == 1]] = 8193
        net2, road2, cut2 = pb._road_cut(gh, out, rd, sites)
        if len(cut2) >= len(cut):
            gh[...] = gh0
            out['area'][...] = area0
            if parea0 is not None:
                pt['area'][...] = parea0
            info['link_rejected'] = info.get('link_rejected', 0)+made
            break
        info['links'] = info.get('links', 0)+made
        net, road, cut = net2, road2, cut2
    info['link_after'] = len(cut)
    return info
