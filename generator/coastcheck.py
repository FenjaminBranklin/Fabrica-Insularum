"""Shoreline composition: what touches the sea (sand / rock / grass), OG vs exported islands."""
import sys
import numpy as np
import ogdata  # noqa: F401  (puts work/python-packages on sys.path)
import render_island as R
from scipy.ndimage import distance_transform_edt as edt, label, binary_dilation

def categories():
    t = R.material_table()[0]
    cat = np.zeros(32, int)            # 0 other, 1 sand, 2 rock, 3 grass
    for k, v in t.items():
        nm = str(v[0] if isinstance(v, tuple) else v).lower()
        cat[k] = 1 if ('beach' in nm or 'sand' in nm) else 2 if ('cliff' in nm or 'rock' in nm) else 3 if 'grass' in nm else 0
    return cat

CAT = categories()

def coverage(s):
    """Per-tile visible coverage of each category (lerp-over), sampled at 4 points per tile."""
    n = s.n
    a = s.alpha; ids = s.ids
    out = np.zeros((n, n, 4), np.float32)
    for oz in (2, 6):
        for ox in (2, 6):
            al = a[oz::8, ox::8]; ii = ids[oz//2::4, ox//2::4]
            cov = np.zeros((n, n, 4), np.float32)
            for k in range(6):
                A = ((al >> (5*k)) & 31).astype(np.float32)/31
                c = CAT[(ii >> (5*k)) & 31]
                cov *= (1-A)[..., None]
                np.put_along_axis(cov, c[..., None], np.take_along_axis(cov, c[..., None], 2)+A[..., None], 2)
            out += cov/4
    return out

def shore(spec):
    s = R.load(spec)
    hc = s.h[1::2, 1::2]
    sea = hc < 0
        # sea connected to the map border only
    lab, _ = label(sea); border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); sea = np.isin(lab, border[border > 0])
    d = edt(~sea)
    band = (d > 0) & (d <= 2.5) & ~s.river_grid
    cov = coverage(s)[band]
    gz, gx = np.gradient(s.h, .5); g = np.hypot(gz, gx)[1::2, 1::2][band]
    dom = cov.argmax(1)
    steep = g > .8
    kind = np.where(dom == 1, 'sand', np.where((dom == 2) | steep, 'rock/cliff', np.where(dom == 3, 'grass', 'other')))
    u, c = np.unique(kind, return_counts=True)
    return {k: round(v/len(kind), 3) for k, v in zip(u, c)}, s

if __name__ == '__main__':
    for spec in sys.argv[1:]:
        print(spec, shore(spec)[0])


def beaches(spec, s=None):
    """Flat sandy shore regions: sand-dominant, below 3 m, within 14 tiles of the open sea."""
    s = s or R.load(spec)
    hc = s.h[1::2, 1::2]
    sea = hc < 0
    lab, _ = label(sea); border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); sea = np.isin(lab, border[border > 0])
    d = edt(~sea)
    cov = coverage(s)
    gz, gx = np.gradient(s.h, .5); g = np.hypot(gz, gx)[1::2, 1::2]
    flat_sand = (cov[..., 1] > .5) & (hc > 0) & (hc < 3) & (g < .35) & (d < 14)
    lab, n = label(flat_sand)
    sizes = np.bincount(lab.ravel())[1:]
    big = np.flatnonzero(sizes >= 40)+1
    shore = (d > 0) & (d <= 1.5)
    coast_len = shore.sum()
    beach_shore = (shore & np.isin(lab, big)).sum()
    return dict(n_beaches=len(big), beach_tiles=int(sizes[sizes >= 40].sum()), sizes=sorted(sizes[sizes >= 40].tolist())[::-1][:12],
                beach_share_of_coast=round(beach_shore/coast_len, 3), coast=int(coast_len))
