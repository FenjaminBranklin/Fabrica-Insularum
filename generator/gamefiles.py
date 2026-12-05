"""Read-only access to the RDA 2.2 archives of the local Anno 117 installation.

Same format logic as rda_read.py (streaming directory blocks, zlib, memory-resident blocks), but indexed per
file so single files can be extracted from the archive that holds the wanted version.  Nothing is written into
the game folder; the archives are only opened for reading.
"""
import struct
import zlib
from pathlib import Path


class Entry(object):
    __slots__ = ('archive', 'name', 'block', 'flags', 'sc', 'fo', 'fc', 'fu')

    def __init__(self, archive, name, block, flags, sc, fo, fc, fu):
        self.archive, self.name, self.block, self.flags, self.sc = archive, name, block, flags, sc
        self.fo, self.fc, self.fu = fo, fc, fu


def entries(archive):
    """All file entries of one archive (directory blocks only, file data is not read)."""
    archive = Path(archive)
    out = []
    with open(archive, 'rb') as f:
        if f.read(18) != b'Resource File V2.2':
            raise ValueError('kein RDA-2.2-Archiv: %s' % archive)
        f.seek(784)
        off = struct.unpack('<Q', f.read(8))[0]
        size = f.seek(0, 2)
        while 0 < off < size:
            f.seek(off)
            flags, count, sc, su, nxt = struct.unpack('<IIQQQ', f.read(32))
            f.seek(off - sc)
            raw = f.read(sc)
            directory = zlib.decompress(raw) if flags & 1 else raw
            for i in range(count):
                b = i * 560
                name = directory[b:b + 520].decode('utf-16-le').rstrip('\0')
                fo, fc, fu, _, _ = struct.unpack_from('<QQQQQ', directory, b + 520)
                out.append(Entry(archive, name, off, flags, sc, fo, fc, fu))
            if nxt >= size:
                break
            off = nxt
    return out


class Reader(object):
    """Extracts entries of one archive; memory-resident blocks are decompressed once and kept."""

    def __init__(self, archive):
        self.archive = Path(archive)
        self.f = open(self.archive, 'rb')
        self._blob = (None, None)

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def read(self, e):
        f = self.f
        if e.flags & 2:
            raise ValueError('verschluesselter Block in %s: %s' % (self.archive.name, e.name))
        if e.flags & 4:                                  # memory resident: one compressed blob before the directory
            if self._blob[0] != e.block:
                f.seek(e.block - e.sc - 16)
                bc, bu = struct.unpack('<QQ', f.read(16))
                f.seek(e.block - e.sc - 16 - bc)
                blob = f.read(bc)
                self._blob = (e.block, zlib.decompress(blob) if e.flags & 1 else blob)
            return self._blob[1][e.fo:e.fo + e.fu]
        f.seek(e.fo)
        data = f.read(e.fc)
        return zlib.decompress(data) if e.flags & 1 else data


def load_order(maindata):
    """Archives in the game's load order: base archives (alphabetical), then zz_patchfiles_* ascending.
    A later archive overrides a file of an earlier one."""
    allr = sorted(Path(maindata).glob('*.rda'), key=lambda p: p.name.lower())
    return [p for p in allr if not p.name.lower().startswith('zz_')] + [p for p in allr if p.name.lower().startswith('zz_')]


def extract_all(archive, out_dir, pattern='.'):
    """Every file of an archive (e.g. an island .a7m, which is an RDA archive itself) below out_dir."""
    import re
    rx = re.compile(pattern)
    n = 0
    with Reader(archive) as r:
        for e in entries(archive):
            if rx.search(e.name):
                p = Path(out_dir) / e.name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(r.read(e))
                n += 1
    return n
