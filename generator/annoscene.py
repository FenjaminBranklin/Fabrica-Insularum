"""Load one Anno 117 island (original from the game data, or an exported .a7m) into a render scene.

Scene fields (world units = tiles, row index = z, column index = x):
    h       (2n+1)^2 render height, 0.5 tile spacing          (CoarseHeightMap / 256)
    alpha   material alphas at the chosen mip level (6 x 5 bit per texel, layer 0 at the bottom)
    ids     material ids, one word per 2x2 alpha texels
    grit    (2n, 2n, 2) uint8, BC5-decoded GritMap2 (R = grass growing on rock)
    rdisp   render displacement map
    rivers  list of dicts p (k,3), i, o (handles), w (k,), u0 (k,3)
    props   list of (file name, position xyz, quaternion xyzw, scale xyz)
    river_grid, water bits (n, n)
"""
import struct
from pathlib import Path

import numpy as np

import ogdata
import bc
from ogdata import db, attributes, field
from native_io import element

ROOT = Path(__file__).resolve().parent


def _dds_u4(path):
    raw = np.memmap(path, 'u1', 'r')
    hgt, wid = np.frombuffer(raw[12:20].tobytes(), '<u4')
    off = 148 if bytes(raw[84:88]) == b'DX10' else 128
    return np.asarray(np.memmap(path, '<u4', 'r', offset=off, shape=(hgt, wid)))


def _bits(doc, scope, side):
    b = np.frombuffer(field(doc, 'bits', scope), 'u1')
    return np.unpackbits(b, bitorder='little').reshape(side, -1)[:, :side].astype(bool)


def rivers_of(game):
    """River Bezier curves from the AreaManagerData objects (curves that carry widths)."""
    out = []
    for _, n, b, s in attributes(game):
        if n != 'Data' or s != ('GameSessionManager', 'AreaManagerData', '1'):
            continue
        doc = db.parse(b)
        cur = None
        for i, (kind, tag, data) in enumerate(doc.nodes):
            if kind == 'open' and doc.tags.get(tag) == 'BezierCurve':
                cur = {'p': [], 'i': [], 'o': [], 'w': [], 'u0': [], 'stop': doc.matching_close(i)}
            elif cur is not None:
                if i == cur['stop']:
                    if cur['w']:
                        out.append({k: np.array(v, np.float64) for k, v in cur.items() if k != 'stop'})
                    cur = None
                elif kind == 'attr':
                    name = doc.attrs.get(tag)
                    if name in ('p', 'i', 'o', 'u0') and len(data) == 12:
                        cur[name].append(struct.unpack('<fff', data))
                    elif name == 'w':
                        cur['w'].append(struct.unpack('<f', data)[0])
    return out


def props_of(render):
    names = [b.decode('utf-16le') for _, n, b, s in attributes(render) if n == '32768' and s[-1:] == ('FileNames',)]
    rec, cur = [], {}
    lo, hi = element(render, 'Instances')
    for kind, tag, b in render.nodes[lo+1:hi]:
        if kind == 'attr':
            cur[render.attrs.get(tag)] = b
        elif kind == 'close' and cur:
            sc = cur.get('Scale', b'')
            scale = struct.unpack('<fff', sc) if len(sc) == 12 else (struct.unpack('<f', sc)[0],)*3 if len(sc) == 4 else (1., 1., 1.)
            rec.append((names[struct.unpack('<I', cur['Index'])[0]], struct.unpack('<fff', cur['Position']),
                        struct.unpack('<ffff', cur['Rotation']), scale))
            cur = {}
    return rec


def material_set(render):
    """Terrain/MaterialSetFileName of an island ('' when absent) - the volcanic DLC islands use
    roman_materialset_02_volcanic, Latium islands roman_materialset_02."""
    for _, n, b, s in attributes(render):
        if n == 'MaterialSetFileName':
            return b.decode('utf-16le', 'replace') if len(b) % 2 == 0 and b[1:2] == b'\0' else b.decode('latin1')
    return ''


class Scene:
    def __init__(self, game, render, matdir, level=0, name=''):
        self.name = name
        hw = int(np.frombuffer(field(render, 'width', 'CoarseHeightMap'), '<u4')[0])
        self.n = n = (hw-1)//2
        self.h = (np.frombuffer(field(render, 'map', 'CoarseHeightMap'), '<i2').reshape(hw, hw)/256).astype(np.float32)
        self.rdisp = np.frombuffer(field(render, 'map', 'CoarseDisplacementMap'), 'u1').reshape(hw, hw)
        self.grit = bc.grit_decode(field(render, 'map', 'GritMap2'), 2*n)
        self.level = level
        if level == 'embedded':
            self.ids = np.frombuffer(field(render, 'MaterialIDs2'), '<u4').reshape(n//2, n//2)
            self.alpha = np.frombuffer(field(render, 'MaterialAlphas2'), '<u4').reshape(n, n)
        else:
            d = Path(matdir)/str(level)
            self.alpha = _dds_u4(d/'matalpha.dds')
            self.ids = _dds_u4(d/'matid.dds')
        self.river_grid = _bits(game, 'RiverGrid', n)
        self.water = _bits(game, 'Water', n)
        self.rivers = rivers_of(game)
        self.props = props_of(render)
        self.material_set = material_set(render)        # e.g. ...roman_materialset_02_volcanic.xml (render_island atlas)


def og(name, level=0):
    """Original island; material mip levels > 0 are extracted from the game archive on demand."""
    game = db.parse((ogdata.DECODED/name/'gamedata.data').read_bytes())
    render = db.parse((ogdata.DECODED/name/'rd3d.data').read_bytes())
    matdir = next(ogdata.RAW.rglob(name+'.a7m')).parent/'_gamedata'/name/'materialmaps'
    if level not in (0, 'embedded') and not (matdir/str(level)/'matalpha.dds').exists():
        import rda_read
        rda_read.extract(rda_read.GAME/'provinces_roman.rda', rf'pool/{name}/_gamedata/{name}/materialmaps/',
                         ogdata.RAW)
    return Scene(game, render, matdir, level, name)


def exported(a7m, level=0):
    import rda_writer
    a7m = Path(a7m)
    payloads = rda_writer.read_rda(a7m.read_bytes())
    game = db.parse(payloads['gamedata.data'])
    render = db.parse(payloads['rd3d.data'])
    matdir = a7m.parent/'_gamedata'/a7m.stem/'materialmaps'
    return Scene(game, render, matdir, level, a7m.parent.name)


def sinus(version, level=0):
    v = version.replace('.', '')
    stem = 'roman_island_extralarge_04'
    return exported(ROOT/f'Sinus Viridis {version}/[Map] Sinus Viridis (TAMPER)/data/sinus_viridis/v{v}/{stem}/{stem}.a7m', level)
