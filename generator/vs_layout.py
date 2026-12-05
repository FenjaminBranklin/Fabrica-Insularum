"""Ship V11: export small volcanic islands (VS) in the same gamedata layout as the medium ones (VM).

VS is built on the OG template roman_dlc_01_island_small_01, which is the only OG volcanic island in the older
gamedata layout (FileVersion 9).  The VM template roman_dlc01_island_medium_01 and roman_dlc01_island_small_02 use
FileVersion 10.  The working VM-0943 uses the same layout.  The V11 structural diff (shipv11 README) lists the
non-geometric deviations of VS from VM.  align_game() takes the VM value for each of them:

  * @FileVersion 9 -> 10;
  * SessionSettings@GlobalAmbientName amb_default_01 -> amb_roman_01;
  * WeatherManager, SessionCooldownManager: the VM element (no WindBlending@TargetDirection, no MonumentEventArea);
  * top-level GameSessionManager/AreaManager: empty like VM (VS had Street/Object/Aqueduct/Hedge/Wall/Polygon
    managers there);
  * every AreaManagerData Data document: the per-area managers of VM in VM order (AreaStreetManager,
    AreaObjectManager, AreaAqueductManager, AreaCanalManager, AreaHedgeManager, AreaWallManager,
    AreaPolygonObjectManager).  The VS AreaObjectManager (all objects) stays and the other managers come from VM.
    ByteCount follows the new Data length.

Geometry, terrain, rivers, sea, objects, rd3d and .a7minfo stay unchanged.  V11_OFF=1 = old export.
V11_CLASSES (default 'VS') = classes that get the layout.  Reference gamedata: V11_REF or the OG VM template.
"""
import os
from pathlib import Path

VERSION = 'v11.1'
ON = os.environ.get('V11_OFF', '') != '1'
CLASSES = tuple(x for x in os.environ.get('V11_CLASSES', 'VS').replace(';', ',').split(',') if x)
BASE = Path(__file__).resolve().parent
REF_STEM = 'roman_dlc01_island_medium_01'
TOP_ELEMENTS = ('WeatherManager', 'SessionCooldownManager', 'AreaManager')
AMD_ORDER = ('AreaStreetManager', 'AreaObjectManager', 'AreaAqueductManager', 'AreaCanalManager', 'AreaHedgeManager',
             'AreaWallManager', 'AreaPolygonObjectManager')
KEEP_FROM_TARGET = ('AreaObjectManager',)


def _db():
    from native_io import db
    return db


def end(doc, start):
    depth = 0
    for i in range(start, len(doc.nodes)):
        kind, tag, _ = doc.nodes[i]
        if kind == 'open' and tag < 32768:
            depth += 1
        elif kind == 'close':
            depth -= 1
            if depth == 0:
                return i
    raise ValueError('unclosed element')


def _name(doc, kind, tag):
    if kind == 'close':
        return None
    if kind == 'open' and tag < 32768:
        return doc.tags.get(tag)
    return doc.attrs.get(tag)


def _id(doc, kind, name, tag):
    """Id of *name* in doc (element or attribute table), added when missing.  Unnamed ids (1 / 32768) stay."""
    if name is None:
        return tag
    table, floor = (doc.tags, 1) if kind == 'open' and tag < 32768 else (doc.attrs, 32768)
    for k, v in table.items():
        if v == name:
            return k
    new = max(list(table) + [floor]) + 1
    table[new] = name
    return new


def copy_nodes(dst, src, lo, hi):
    """Nodes src[lo:hi] re-keyed to dst's name tables."""
    out = []
    for kind, tag, v in src.nodes[lo:hi]:
        out.append((kind, 0 if kind == 'close' else _id(dst, kind, _name(src, kind, tag), tag), v))
    return out


def children(doc, lo, hi):
    """[(name, start, end)] of the direct child elements and attributes of the range lo..hi (exclusive)."""
    out, i = [], lo
    while i < hi:
        kind, tag, _ = doc.nodes[i]
        if kind == 'open' and tag < 32768:
            e = end(doc, i)
            out.append((doc.tags.get(tag), i, e + 1))
            i = e + 1
        elif kind == 'close':
            i += 1
        else:
            out.append(('@' + str(doc.attrs.get(tag)), i, i + 1))
            i += 1
    return out


def _gsm(doc):
    i = next(i for i, (k, t, _) in enumerate(doc.nodes) if k == 'open' and doc.tags.get(t) == 'GameSessionManager')
    return i, end(doc, i)


def _child(doc, lo, hi, name):
    hits = [c for c in children(doc, lo, hi) if c[0] == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def amd_rows(doc):
    """[(data_index, bytecount_index)] of every AreaManagerData entry of the top-level gamedata doc."""
    g0, g1 = _gsm(doc)
    _, a0, a1 = _child(doc, g0 + 1, g1, 'AreaManagerData')
    rows = []
    for nm, lo, hi in children(doc, a0 + 1, a1 - 1):
        if nm is not None and nm.startswith('@'):
            continue
        sub = {n: i for n, i, _ in children(doc, lo + 1, hi - 1)}
        rows.append((sub['@Data'], sub.get('@ByteCount')))
    return rows


def align_amd(data, ref_data):
    """One AreaManagerData Data payload in the reference manager order; returns (new payload, report)."""
    db = _db()
    D, R = db.parse(data), db.parse(ref_data)
    dc, rc = children(D, 0, len(D.nodes)), children(R, 0, len(R.nodes))
    dn = {n: (lo, hi) for n, lo, hi in dc}
    extra = [n for n in dn if n not in AMD_ORDER]
    assert not extra, 'unknown AMD element in target: %r' % extra
    assert [n for n, _, _ in rc] == list(AMD_ORDER), [n for n, _, _ in rc]
    tail = D.nodes[dc[-1][2]:] if dc else D.nodes
    body, taken = [], []
    for n, lo, hi in rc:
        if n in KEEP_FROM_TARGET and n in dn:
            body += D.nodes[dn[n][0]:dn[n][1]]
        else:
            body += copy_nodes(D, R, lo, hi)
            taken.append(n)
    D.nodes = body + list(tail)
    return db.build(D), dict(managers_from_ref=taken, target_had=[n for n, _, _ in dc])


def align_game(G, ref):
    """G (VS gamedata doc) in place to the reference layout (VM gamedata doc).  Report dict."""
    db = _db()
    rep = {}
    # FileVersion (top-level attribute before GameSessionManager)
    fv = [i for i, (k, t, _) in enumerate(G.nodes[:4]) if k == 'attr' and G.attrs.get(t) == 'FileVersion']
    rf = [i for i, (k, t, _) in enumerate(ref.nodes[:4]) if k == 'attr' and ref.attrs.get(t) == 'FileVersion']
    assert len(fv) == 1 and len(rf) == 1
    rep['FileVersion'] = [int.from_bytes(G.nodes[fv[0]][2], 'little'), int.from_bytes(ref.nodes[rf[0]][2], 'little')]
    k, t, _ = G.nodes[fv[0]]
    G.nodes[fv[0]] = (k, t, ref.nodes[rf[0]][2])
    # GlobalAmbientName
    g0, g1 = _gsm(G)
    r0, r1 = _gsm(ref)
    _, s0, s1 = _child(G, g0 + 1, g1, 'SessionSettings')
    _, q0, q1 = _child(ref, r0 + 1, r1, 'SessionSettings')
    _, a, _ = _child(G, s0 + 1, s1 - 1, '@GlobalAmbientName')
    _, b, _ = _child(ref, q0 + 1, q1 - 1, '@GlobalAmbientName')
    rep['GlobalAmbientName'] = [G.nodes[a][2].decode('utf-16-le', 'replace'), ref.nodes[b][2].decode('utf-16-le', 'replace')]
    k, t, _ = G.nodes[a]
    G.nodes[a] = (k, t, ref.nodes[b][2])
    # whole top-level elements from the reference (positions shift, so one element at a time)
    rep['elements'] = {}
    for name in TOP_ELEMENTS:
        g0, g1 = _gsm(G)
        r0, r1 = _gsm(ref)
        _, lo, hi = _child(G, g0 + 1, g1, name)
        _, rlo, rhi = _child(ref, r0 + 1, r1, name)
        new = copy_nodes(G, ref, rlo, rhi)
        rep['elements'][name] = [hi - lo, len(new)]
        G.nodes[lo:hi] = new
    # per-area managers
    rows, rrows = amd_rows(G), amd_rows(ref)
    assert len(rows) == len(rrows), (len(rows), len(rrows))
    rep['amd'] = []
    for (di, bi), (rdi, _) in zip(rows, rrows):
        new, r = align_amd(G.nodes[di][2], ref.nodes[rdi][2])
        k, t, _ = G.nodes[di]
        G.nodes[di] = (k, t, new)
        if bi is not None:
            k, t, _ = G.nodes[bi]
            G.nodes[bi] = (k, t, len(new).to_bytes(4, 'little'))
        r['bytes'] = len(new)
        rep['amd'].append(r)
    db.build(G)          # serialisable
    return rep


def ref_game(path=None):
    """Reference gamedata doc: V11_REF (an .a7m) or the OG VM template copy of the workspace."""
    import rda_writer
    p = Path(path or os.environ.get('V11_REF') or
             (Path(os.environ.get('ANNO_WS') or BASE) / 'work/r4a/og/data/dlc01/provinces/roman/islands/pool' /
              REF_STEM / (REF_STEM + '.a7m')))
    return _db().parse(rda_writer.read_rda(p.read_bytes())['gamedata.data'])


def empty_activemap_png(size):
    """VM ships an empty activemapimage.png (like its OG template); V11 writes the same for CLASSES."""
    return ON and size in CLASSES


def export_hook(game, size):
    """Export hook (island exporters, after startcoast.export_hook): VM layout for CLASSES.  Gate values."""
    if not ON or size not in CLASSES:
        return dict(v11_version=VERSION if ON else None, v11_class=size, v11_action='off' if not ON else 'class skipped')
    rep = align_game(game, ref_game())
    return dict(v11_version=VERSION, v11_class=size, v11_action='aligned', v11_file_version=rep['FileVersion'][1],
                v11_amd=[r['managers_from_ref'] for r in rep['amd']])
