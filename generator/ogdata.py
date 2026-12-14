"""Original Anno 117 roman islands as exemplars: heights, materials, grids, guidance features."""
import os
import sys
from pathlib import Path
import numpy as np
os.environ.setdefault('W1_OFF', '1')
BASE = Path(__file__).resolve().parent
import appenv; appenv.setup()            # release: bundled helpers (vendor/), no developer paths
ORIGINAL = appenv.VENDOR
from native_io import db, attributes, sparse_decode
from scipy.ndimage import (distance_transform_edt as edt, gaussian_filter as gf, binary_closing,
                           binary_opening)

DECODED = BASE / 'work/og-decoded'
RAW = BASE / 'work/og-islands'
CACHE = BASE / 'work/og-cache'


def island_names(root=None):
    """Hotfix 0.12.4 (GitHub #2): the OG island folders under work/og-decoded - only directories holding a
    gamedata.data.  Anything else (.DS_Store, desktop.ini, Thumbs.db, stray files or folders) is skipped with
    one warning on stderr instead of being loaded as an island (NotADirectoryError in every terrain attempt)."""
    root = Path(DECODED if root is None else root)
    names, stray = [], []
    for p in sorted(root.iterdir(), key=lambda q: q.name):
        (names if p.is_dir() and (p/'gamedata.data').is_file() else stray).append(p.name)
    if stray:
        print('WARNING ogdata: ignoring %d entr%s in %s that %s no OG island folder: %s' % (
            len(stray), 'y' if len(stray) == 1 else 'ies', root, 'is' if len(stray) == 1 else 'are',
            ', '.join(stray[:8]) + (' ...' if len(stray) > 8 else '')), file=sys.stderr, flush=True)
    return names


NAMES = island_names()
ROCK = (2, 14, 15, 17, 9)
SAND = (7, 11, 6, 3, 19)
COARSE_SIGMA = 10          # tiles


def field(doc, name, scope=None):
    return next(b for _, n, b, s in attributes(doc) if n == name and (scope is None or (s and s[-1] == scope)))


def bits(doc, scope, side):
    b = np.frombuffer(field(doc, 'bits', scope), 'u1')
    return np.unpackbits(b, bitorder='little').reshape(side, -1)[:, :side].astype(bool)


def sd(mask):
    return edt(mask) - edt(~mask)


# DC (perf task, plan.md 3c): `coast = clip(sd(th > 0), -40, 60)` is a signed-distance transform over 1025^2
# tiles and measured **85.8 ms of the 140 ms** an Island() costs; a build child constructs 14 islands, so it was
# ~1.2 s of every build.  The value is a pure function of the island's npz, so it is persisted next to that npz
# and keyed on (size, mtime_ns) plus the numpy version - a regenerated npz or a numpy upgrade recomputes it.
# An npz round-trip of float64 is exact, so the cached array IS the array sd() would have produced.
# OG_DERIVED_CACHE_OFF=1 recomputes every time.
def _coast_cached(name, th):
    if os.environ.get('OG_DERIVED_CACHE_OFF', '') == '1':
        return np.clip(sd(th > 0), -40, 60)
    src, f = CACHE/f'{name}.npz', CACHE/f'{name}-coast.npz'
    try:
        st = src.stat()
        key = (st.st_size, st.st_mtime_ns)
        if f.is_file():
            with np.load(f) as z:
                if tuple(int(v) for v in z['key']) == key and str(z['nv']) == np.__version__:
                    return z['coast']
    except (OSError, ValueError, KeyError):
        pass                      # unreadable cache: the npz is authoritative
    arr = np.clip(sd(th > 0), -40, 60)
    try:
        tmp = f.with_name(f.name + '.%d.tmp.npz' % os.getpid())
        np.savez(tmp, coast=arr, key=np.array(key, np.int64), nv=np.array(np.__version__))
        tmp.replace(f)
    except OSError:
        pass
    return arr


def mat_paths(name):
    d = next(RAW.rglob(name + '.a7m')).parent / '_gamedata' / name / 'materialmaps' / '0'
    return d / 'matalpha.dds', d / 'matid.dds'


def dds_u4(path):
    raw = np.memmap(path, 'u1', 'r')
    hgt, wid = np.frombuffer(raw[12:20].tobytes(), '<u4')
    return np.memmap(path, '<u4', 'r', offset=148, shape=(hgt, wid))


def unpack(word):
    return np.stack([(word >> (5*k)) & 31 for k in range(6)], -1).astype(np.uint8)


def build_cache(name):
    game = db.parse((DECODED/name/'gamedata.data').read_bytes())
    render = db.parse((DECODED/name/'rd3d.data').read_bytes())
    hw = int(np.frombuffer(field(render, 'width', 'CoarseHeightMap'), '<u4')[0])
    n = (hw-1)//2
    h = np.frombuffer(field(render, 'map', 'CoarseHeightMap'), '<i2').reshape(hw, hw)/256
    gh = np.frombuffer(field(game, 'HeightMap', 'HeightMap'), '<i2').reshape(hw, hw)/128
    gdisp = np.frombuffer(field(game, 'HeightMap', 'DisplacementHeightMap'), '<i2').reshape(hw, hw)
    rdisp = np.frombuffer(field(render, 'map', 'CoarseDisplacementMap'), 'u1').reshape(hw, hw)
    grit = np.frombuffer(field(render, 'map', 'GritMap2'), '<u4').reshape(n, n)
    ids2 = np.frombuffer(field(render, 'MaterialIDs2'), '<u4').reshape(n//2, n//2)
    al2 = np.frombuffer(field(render, 'MaterialAlphas2'), '<u4').reshape(n, n)
    area = sparse_decode(game, 'AreaIDs')
    river, ford, trees, water = (bits(game, s, n) for s in ('RiverGrid', 'FordGrid', 'TreeMap', 'Water'))
    th = h[:-1:2, :-1:2]
    dry = th > 0
    # rock weight per tile from the coarse material record
    I = unpack(ids2).repeat(2, 0).repeat(2, 1); A = unpack(al2).astype(np.float32)
    rockw = sum(A[..., k]*np.isin(I[..., k], ROCK) for k in range(6)) / np.maximum(A.sum(-1), 1)
    gz, gx = np.gradient(h, .5)
    slope = np.hypot(gx, gz)[:-1:2, :-1:2]
    rough = gf(((slope > .3) | (rockw > .4)).astype(float), 3)
    zone = binary_opening(binary_closing(rough > .45, iterations=3) & dry, iterations=3)
    np.savez_compressed(CACHE/f'{name}.npz', h=h.astype(np.float32), gh=gh.astype(np.float32), gdisp=gdisp,
                        rdisp=rdisp, grit=grit, area=area, river=river, ford=ford, trees=trees, water=water,
                        rockw=rockw.astype(np.float32), zone=zone, slope=slope.astype(np.float32))


class Island:
    def __init__(self, name):
        CACHE.mkdir(exist_ok=True, parents=True)
        if not (CACHE/f'{name}.npz').exists():
            build_cache(name)
        self.name = name
        with np.load(CACHE/f'{name}.npz') as z:
            self.__dict__.update({k: z[k] for k in z.files})
        self.n = self.h.shape[0]//2
        self.th = self.h[:-1:2, :-1:2]
        self.coarse = gf(self.h, 2*COARSE_SIGMA, mode='nearest')
        self.coast = _coast_cached(name, self.th)
        self.zsd = np.clip(sd(self.zone), -40, 40)
        self.rdist = np.minimum(edt(~self.river), 40) if self.river.any() else np.full(self.th.shape, 40.)
        self.alpha_path, self.id_path = mat_paths(name)
        self._extra()

    def _extra(self):
        """Decoded grit (1024^2, BC5 red channel) and a beach-sand guidance field (cached)."""
        import bc
        f = CACHE/f'{self.name}-extra.npz'
        if not f.exists():
            render = db.parse((DECODED/self.name/'rd3d.data').read_bytes())
            n = self.n
            ids2 = np.frombuffer(field(render, 'MaterialIDs2'), '<u4').reshape(n//2, n//2)
            al2 = np.frombuffer(field(render, 'MaterialAlphas2'), '<u4').reshape(n, n)
            I = unpack(ids2).repeat(2, 0).repeat(2, 1); A = unpack(al2).astype(np.float32)/31
            cov = np.zeros((n, n), np.float32)          # lerp-over coverage of sand on top
            for k in range(6):
                cov = cov*(1-A[..., k])+np.isin(I[..., k], SAND)*A[..., k]
            shore = (self.th > .12) & (self.th < 3.5) & (np.abs(self.coast) < 10)
            beach = gf(cov*shore, 2.5)
            np.savez_compressed(f, grit2=bc.grit_decode(self.grit.tobytes(), 2*n)[..., 0], beach=beach.astype(np.float32))
        with np.load(f) as z:
            self.grit2, self.beach = z['grit2'], z['beach']

    def mats(self):
        return dds_u4(self.alpha_path), dds_u4(self.id_path)


def islands(only=None):
    """Every OG island (NAMES order).  only: the names a caller keeps - P6 loads just those (same objects, same order;
    slots_v112.library / quelle_f1 keep 4 of the 12 and ran this per slot round); P6_OFF=1 loads all.
    S1: built once per process, every call gets its own deep copy (S1_OGCACHE=0 / S1_OFF=1: built per call)."""
    import s1_fast
    if s1_fast.og_cache_on():
        key = ('islands', None if only is None else tuple(only), os.environ.get('P6_OFF') == '1')
        return s1_fast.og_copy(key, lambda: _islands(only))
    return _islands(only)


def _islands(only=None):
    if only is not None and os.environ.get('P6_OFF') != '1':
        return [Island(n) for n in NAMES if n in only]
    return [Island(n) for n in NAMES]


import s1_fast as _s1_fast  # noqa: E402,F401  S1: threaded gaussian slabs (S1_THREADS=0 / S1_OFF=1: off)
