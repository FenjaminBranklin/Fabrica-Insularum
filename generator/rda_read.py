"""Streaming reader for game RDA 2.2 archives (list + extract by filter)."""
import re, struct, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import appenv
GAME = appenv.maindata()


def blocks(f):
    f.seek(0); assert f.read(18) == b'Resource File V2.2'
    f.seek(784); off = struct.unpack('<Q', f.read(8))[0]
    size = f.seek(0, 2)
    while 0 < off < size:
        f.seek(off); flags, count, sc, su, nxt = struct.unpack('<IIQQQ', f.read(32))
        f.seek(off-sc); raw = f.read(sc)
        directory = zlib.decompress(raw) if flags & 1 else raw
        entries = []
        for i in range(count):
            b = i*560
            name = directory[b:b+520].decode('utf-16-le').rstrip('\0')
            fo, fc, fu, _, _ = struct.unpack_from('<QQQQQ', directory, b+520)
            entries.append((name, fo, fc, fu))
        yield off, flags, entries, sc
        if nxt >= size: break
        off = nxt


def extract(archive, pattern, out):
    rx = re.compile(pattern); n = 0
    with open(archive, 'rb') as f:
        for off, flags, entries, sc in blocks(f):
            hits = [e for e in entries if rx.search(e[0])]
            if not hits: continue
            if flags & 4:      # memory resident: one compressed blob before the directory
                f.seek(off-sc-16); bc, bu = struct.unpack('<QQ', f.read(16))
                f.seek(off-sc-16-bc); blob = f.read(bc)
                blob = zlib.decompress(blob) if flags & 1 else blob
                for name, fo, fc, fu in hits:
                    data = blob[fo:fo+fu]; p = Path(out)/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data); n += 1
                continue
            assert not flags & 2, 'encrypted block'
            for name, fo, fc, fu in hits:
                f.seek(fo); data = f.read(fc)
                if flags & 1: data = zlib.decompress(data)
                p = Path(out)/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data); n += 1
    return n


if __name__ == '__main__':
    arch, pat = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3:
        print(extract(GAME/arch, pat, sys.argv[3]))
    else:
        with open(GAME/arch, 'rb') as f:
            seen = set()
            for off, flags, entries, sc in blocks(f):
                for e in entries:
                    m = re.search(pat, e[0])
                    if m: seen.add((m.group(0), flags))
            for s in sorted(seen): print(s)
