"""Ship G2: the 8 grid rule for the positions in map templates (.a7tinfo).

Proven in the game (tester 04.12., source/generator-autotest/README.md in the project repo): an island whose template
position is not a multiple of 8 in x and y shows no ground (only trees in the water).  All original templates sit on
the 8 grid and TAMPER states the same rule (config.GRID_SNAP = 8).  This module is the one place for that rule:

  snap / nearest_free     raster a computed position onto the nearest (free) multiple of 8
  template_rows / xml_rows / binary_rows   every element position of a TAMPER template / decoded XML / .a7tinfo bytes
  require_templates / require_xml / require_folder   hard gate: raise GridError and name every off-grid element
  install                 hooks the gate into TAMPER's exporter and FileDB writer (called by zusatzinsel._tamper, the
                          single TAMPER entry of karte_r5, dlc_n1, tamper_bridge, debug_testmodus, generator_v3,
                          startkontor and the 3072 map builder), so no packer can write an off-grid template

  python raster8.py <map mod folder or .a7tinfo> ...     exit 1 and a list when a position is off the grid

Ship spawns (ElementType 2) are checked too: all 86 spawns of the 50 original templates sit on the grid as well.
RASTER8_OFF=1 switches the gate off (measurements only).
"""
import math
import os
import re
import struct
import sys
from pathlib import Path

GRID = 8
SHIP_SPAWN = 2                     # TemplateElement/ElementType of a ship spawn
SPAWN = 'ship spawn'
_NAME = re.compile(r'_r5([a-z]+)(\d+)\.a7m$', re.I)


class GridError(ValueError):
    """An island position of a map template is not a multiple of GRID."""


def off():
    return os.environ.get('RASTER8_OFF') == '1'


def on_grid(pos):
    return not (int(pos[0]) % GRID or int(pos[1]) % GRID) and int(pos[0]) == pos[0] and int(pos[1]) == pos[1]


def snap(pos):
    """Nearest multiple of GRID per axis (a tie goes to the larger value, never below 0)."""
    return tuple(max(0, GRID * int(math.floor(v / float(GRID) + 0.5))) for v in pos[:2])


def nearest_free(pos, free=None, reach=64, low=(0, 0), high=None):
    """Grid position closest to pos for which free(candidate) holds; candidates in order of distance to pos (ties:
    smaller y, then smaller x), at most `reach` grid steps per axis away from snap(pos), inside low..high.  Without
    `free` this is snap(pos).  Returns None when no candidate is free."""
    sx, sy = snap(pos)
    if free is None:
        return (sx, sy)
    cand = []
    for j in range(-reach, reach + 1):
        for i in range(-reach, reach + 1):
            x, y = sx + i * GRID, sy + j * GRID
            if x < low[0] or y < low[1] or (high is not None and (x > high[0] or y > high[1])):
                continue
            cand.append(((x - pos[0]) ** 2 + (y - pos[1]) ** 2, y, x))
    for _, y, x in sorted(cand):
        if free((x, y)):
            return (x, y)
    return None


def label(path):
    """Short island name of a MapFilePath (generated: XL-0139), '' for a random place."""
    if not path:
        return ''
    m = _NAME.search(path)
    return '%s-%s' % (m.group(1).upper(), m.group(2)) if m else path.replace('\\', '/').rsplit('/', 1)[-1]


# ---------------------------------------------------------------------------------------------- readers
# a row = (position, name): name = generated island / file name of a fixed island, 'random <size>' place, 'ship spawn'

def template_rows(tmpl):
    """Elements of a TAMPER MapTemplate (models.py)."""
    return [(tuple(e.position), SPAWN if e.is_ship_spawn else
             label(e.map_file_path) or 'random %s %s' % (e.island_type, e.size)) for e in tmpl.elements]


_ELEMENT = re.compile(r'<TemplateElement>(.*?)</TemplateElement>', re.S)


def _tag(block, name):
    m = re.search(r'<%s>([^<]*)</%s>' % (name, name), block)
    return m.group(1).strip() if m else ''


def xml_rows(text):
    """Elements of a decoded template XML (FileDBReader with TAMPER's interpreter: Position = 'x y')."""
    rows = []
    for block in _ELEMENT.findall(text):
        pos = _tag(block, 'Position').split()
        if len(pos) != 2:
            raise GridError('template element without a readable Position: %r' % _tag(block, 'Position'))
        try:
            pos = tuple(int(v) for v in pos)
        except ValueError:
            raise GridError('template element with a non-integer Position: %r' % (pos,))
        size = re.search(r'<IslandSize>\s*<value>\s*<id>([^<]*)</id>', block)
        if _tag(block, 'ElementType') == str(SHIP_SPAWN):
            rows.append((pos, SPAWN))
            continue
        rows.append((pos, label(_tag(block, 'MapFilePath')) or 'random %s' % (size.group(1) if size else '?')))
    return rows


def binary_rows(raw):
    """Elements of .a7tinfo bytes (workspace FileDB codec native_io, no FileDBReader needed)."""
    import ogdata  # noqa: F401  (puts the codec folder on sys.path)
    import native_io as codec
    doc = codec.db.parse(raw)
    fields = list(codec.attributes(doc))
    rows = []
    for i, (kind, tag, _) in enumerate(doc.nodes):
        if kind != 'open' or doc.tags.get(tag) != 'TemplateElement':
            continue
        stop = codec.end(doc, i)
        position = kind_id = None
        path = ''
        for node, name, value, scope in fields:
            if node <= i:
                continue
            if node >= stop:
                break
            if name == 'Position' and scope[-1] == 'Element' and len(value) == 8:
                position = struct.unpack('<ii', value)
            elif name == 'ElementType' and scope[-1] == 'TemplateElement':
                kind_id = int.from_bytes(value, 'little')
            elif name == 'MapFilePath':
                path = value.decode('utf-16-le').rstrip('\0')
        if position is None:
            raise GridError('template element %d without a Position' % len(rows))
        rows.append((position, SPAWN if kind_id == SHIP_SPAWN else label(path) or 'random place'))
    return rows


# ---------------------------------------------------------------------------------------------- gate

def findings(rows):
    return [(name, tuple(pos), snap(pos)) for pos, name in rows if not on_grid(pos)]


def _raise(found, what):
    """found = [(template name, [(island, position, nearest grid position)])] with at least one finding."""
    n = sum(len(f) for _, f in found)
    lines = ['8 grid rule (8er-Raster): %d position(s) not divisible by %d - %s is NOT packed '
             '(an island off the grid has no ground in the game).' % (n, GRID, what)]
    for name, rows in found:
        for island, pos, near in rows:
            lines.append('  %s: %s at (%d, %d) -> nearest grid position (%d, %d)' % ((name, island) + tuple(pos) + near))
    lines.append('Move every listed element onto a multiple of %d (raster8.nearest_free) and pack again.' % GRID)
    raise GridError('\n'.join(lines))


def require_templates(templates, what='the map'):
    """Gate before packing: TAMPER templates (all regions)."""
    if off():
        return
    found = [('%s template' % t.region, findings(template_rows(t))) for t in templates]
    found = [f for f in found if f[1]]
    if found:
        _raise(found, what)


def require_xml(xml_path, what=None):
    """Gate before FileDBReader writes a .a7tinfo from this decoded XML."""
    if off():
        return
    xml_path = Path(xml_path)
    found = findings(xml_rows(xml_path.read_text(encoding='utf-8')))
    if found:
        _raise([(xml_path.name, found)], what or xml_path.name)


def _read(path):
    """File bytes; on Windows also below the 260 character path limit (installed map mods nest deeply)."""
    try:
        return Path(path).read_bytes()
    except (FileNotFoundError, OSError):
        if os.name != 'nt':
            raise
        with open('\\\\?\\' + os.path.abspath(str(path)), 'rb') as f:
            return f.read()


def scan(path):
    """{template file: findings} of one .a7tinfo or of every .a7tinfo below a folder, plus the element count."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.rglob('*.a7tinfo'))
    out, count = {}, 0
    for f in files:
        rows = binary_rows(_read(f))
        count += len(rows)
        out[f] = findings(rows)
    return out, count


def require_folder(path, what=None):
    """Gate on a packed map (or island / pool) folder: every .a7tinfo below it.  Returns a report dict."""
    res, count = scan(path)
    found = [(f.name, rows) for f, rows in res.items() if rows]
    if found and not off():
        _raise(found, what or Path(path).name)
    return dict(grid=GRID, templates=len(res), positions=count, off_grid=sum(len(r) for _, r in found), ok=not found)


def install(mod_exporter, filedb_handler):
    """Wrap TAMPER's build_mod_zip (check the templates before anything is written) and filedb_handler.compress
    (check the XML of every .a7tinfo right before it is written) once."""
    if not getattr(mod_exporter.build_mod_zip, '_raster8', False):
        build = mod_exporter.build_mod_zip

        def build_mod_zip(templates, *a, **k):
            require_templates(templates)
            return build(templates, *a, **k)
        build_mod_zip._raster8 = True
        build_mod_zip._raster8_orig = build
        mod_exporter.build_mod_zip = build_mod_zip
    if not getattr(filedb_handler.compress, '_raster8', False):
        compress = filedb_handler.compress

        def checked(xml_path, output_path, *a, **k):
            if str(output_path).lower().endswith('.a7tinfo'):
                require_xml(xml_path, os.path.basename(str(output_path)))
            return compress(xml_path, output_path, *a, **k)
        checked._raster8 = True
        checked._raster8_orig = compress
        filedb_handler.compress = checked


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    bad = 0
    for arg in argv:
        res, count = scan(arg)
        if not res:
            print('%s: no .a7tinfo (nothing to check)' % arg)
        for f, rows in res.items():
            print('%s: %d not on the %d grid' % (f.name, len(rows), GRID))
            for island, pos, near in rows:
                print('  %-12s (%d, %d) -> nearest (%d, %d)' % ((island,) + tuple(pos) + near))
            bad += len(rows)
    print('%d position(s) off the %d grid' % (bad, GRID))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main(sys.argv[1:]))
