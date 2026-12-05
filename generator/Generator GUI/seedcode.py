"""R8 QOL: short seed codes to share islands, maps and pool mods (region, kind, seed, options, generator version).

    LAT-XL-13-R3B2-T5          extra large island, seed 13, generator r3b.2, 2 check characters
    LAT-KARTEDLC-1-R51-CG      complete new Latium map with the volcano DLC, map seed 1, karte_r5 r5.1
    LAT-POOL-1-N2SMLXL-R51-0R  pool mod: 2 islands each of S, M, L, XL, pool seed 1

Same code + same generator version = same result (hard rule 1).  A code from another generator version still
parses; the GUI then warns that the current version may build a different island.

    python seedcode.py LAT-XL-13-R3B2-T5       decode
    python seedcode.py make XL 13              encode
"""
import re
import sys
import zlib

# generator version per kind = the version tag the build/gate records (stadtkern_r3b, groessen_r3 m2, karte_r5, ...)
# b3.7: aqueduct reach gate + shave (despeck, lobe ramps) for every class but K -> new build for XL L M S VM VS
# k1: OG coast profile (kueste_k1, report k1-kueste) in run_v16.detail -> new coast for XL L M S VM VS
# N2: XL / L from the A1 -> F3 pipeline (konstrukt_a1 a1.6, f1-export f3.4); maps / pools carry those islands
# SM: M / S from the same pipeline (konstrukt_a1 sm.1: other island per seed than r3b M / R5 SF); maps / pools carry them
VERSIONS = {'XL': 'a1.6-f3.4-k1', 'L': 'a1.6-f3.4-k1', 'M': 'a1.6-f3.4-k1-sm1', 'S': 'a1.6-f3.4-k1-sm1', 'VM': 'r4.1-b1-b37-k1',
            'VS': 'r4.1-b1-b37-k1',
            'K': 'k4.1',
            'KARTE': 'r5.1-f3-sm1', 'KARTEDLC': 'r5.1-f3-sm1', 'POOL': 'r5.1-f3-sm1'}
REGIONS = {'LAT': 'Latium', 'ALB': 'Albion'}
ISLAND_KINDS = ('XL', 'L', 'M', 'S', 'VM', 'VS', 'K')
SIZE_TOKENS = ('XL', 'VM', 'VS', 'S', 'M', 'L')          # two-letter tokens first (greedy parse of 'SMLXL')
_B36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def _ver_token(v):
    return re.sub(r'[^A-Z0-9]', '', v.upper())


def _check(body):
    c = zlib.crc32(body.encode('ascii')) % (36*36)
    return _B36[c//36] + _B36[c % 36]


def make(kind, seed, region='LAT', n=None, sizes=None, version=None):
    """Seed code for an island (kind XL/L/M/S/VM/VS/K), a map (KARTE / KARTEDLC) or a pool mod (POOL, n, sizes)."""
    kind = kind.upper()
    if kind not in VERSIONS:
        raise ValueError('unknown kind %r' % kind)
    parts = [region.upper(), kind, str(int(seed))]
    if kind == 'POOL':
        order = ('S', 'M', 'L', 'XL', 'VM', 'VS')              # karte_r5 pool order: one code per pool
        parts.append('N%d%s' % (int(n), ''.join(s for s in order if s in {x.upper() for x in sizes})))
    parts.append(_ver_token(version or VERSIONS[kind]))
    body = '-'.join(parts)
    return body + '-' + _check(body)


def _sizes(tok):
    out, i = [], 0
    while i < len(tok):
        for t in SIZE_TOKENS:
            if tok.startswith(t, i):
                out.append(t)
                i += len(t)
                break
        else:
            raise ValueError('unknown size in %r' % tok)
    return out


def parse(code):
    """dict(region, kind, seed, n, sizes, version_token, current, version_ok) or ValueError with a reason."""
    c = re.sub(r'\s+', '', str(code)).upper()
    parts = c.split('-')
    if len(parts) < 5:
        raise ValueError('too short')
    body, chk = '-'.join(parts[:-1]), parts[-1]
    if _check(body) != chk:
        raise ValueError('check characters do not match (typo?)')
    region, kind, seed = parts[0], parts[1], parts[2]
    if region not in REGIONS:
        raise ValueError('unknown region %s' % region)
    if kind not in VERSIONS:
        raise ValueError('unknown kind %s' % kind)
    if not seed.isdigit():
        raise ValueError('seed is not a number')
    res = dict(region=region, region_name=REGIONS[region], kind=kind, seed=int(seed), n=None, sizes=None,
               version_token=parts[-2], current=_ver_token(VERSIONS[kind]))
    if kind == 'POOL':
        m = re.match(r'N(\d+)([A-Z]+)$', parts[3])
        if len(parts) != 6 or not m:
            raise ValueError('pool code needs N<n><sizes>')
        res['n'], res['sizes'] = int(m.group(1)), _sizes(m.group(2))
    elif len(parts) != 5:
        raise ValueError('unexpected parts')
    res['version_ok'] = res['version_token'] == res['current']
    return res


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == 'make':
        print(make(a[1], int(a[2])))
    else:
        for c in a:
            print(c, parse(c))
