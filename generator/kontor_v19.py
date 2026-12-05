"""Ship V19 (tester 05.12.: after R5 only VS-0427 has a Kontor): a7minfo StartCoastDirection inside the tested window.

the tester's 26 labelled findings are all explained by: slot refs resolve, >= 1 harbour curve id in the sector of its
Position (V18), and StartCoastDirection (a7minfo ObjectMetaInfo) between SCD_LO and SCD_HI.  Every YES island has
1.543 (OG small_01) .. 3.165 (OG medium_01); VS-0001 (5.71, curves V18-correct) and the live S (4.04) / M (5.02) /
VS-0414 (4.52) islands fall outside.  The template / startcoast retrofit wrote these values (startcoast:
seaward + .42 for VS; S / M keep their OG template value).
fix_meta sets a value outside the window to the OG value of the same island size (256: OG small_01, 320: OG
medium_01, both tested YES).  Only S / M / VS / VM sides (<= 320); L / XL / K unchanged.  V19_OFF=1 = old export.
"""
import math
import os
import struct

ON = os.environ.get('V19_OFF') != '1'
VERSION = 'v19.1'
SCD_LO, SCD_HI = 1.45, 3.25
OG_SCD = {256: bytes.fromhex('de81c53f'), 320: bytes.fromhex('6f884a40')}   # 1.5430257 / 3.1645772
SIDE_OF_CLASS = {'S': 256, 'VS': 256, 'M': 320, 'VM': 320}


def in_window(value):
    return SCD_LO <= value % (2 * math.pi) <= SCD_HI


def fix_meta(meta, side):
    """a7minfo doc in place.  dict(old, new, changed)."""
    from native_io import attributes, replace
    side = int(side)
    out = dict(old=None, new=None, changed=False, side=side, version=VERSION)
    if not ON or side not in OG_SCD:
        return out
    for i, n, b, s in list(attributes(meta)):
        if s and s[-1] == 'StartCoastDirection' and n == 'value' and len(b) == 4:
            old = struct.unpack('<f', bytes(b))[0]
            out['old'] = out['new'] = round(old, 4)
            if not in_window(old):
                replace(meta, i, OG_SCD[side])
                out['new'] = round(struct.unpack('<f', OG_SCD[side])[0], 4)
                out['changed'] = True
    return out


def fix_file(a7minfo, side):
    """Rewrite an .a7minfo file in place when its StartCoastDirection is outside the window."""
    from native_io import db
    from pathlib import Path
    p = Path(a7minfo)
    meta = db.parse(p.read_bytes())
    res = fix_meta(meta, side)
    if res['changed']:
        p.write_bytes(db.build(meta))
    return res
