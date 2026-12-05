"""Ship V18 (tester 04.12.: no Kontor on generated VS): object ids carry the sector of the OG island grid.

OG object id = counter | 1 << 32 | (0x8000 | 4*sector) << 48 with sector = (z // 64) * (side // 64) + x // 64,
side = island WorldSize (S / VS 256 -> 4 sectors per row, M / VM 320 -> 5, XL 512 -> 8).  All 6 harbour curves
of OG small_01 / small_02 / medium_01 follow it.  objects_v111.sector_of used 8 per row for every size (measured
on OG XL04 only), so on 256 / 320 islands every object below the first 64-tile row got an id that names another
(or no) sector.  the tester's V17 test: R / F (curve in row 0, id right by chance) Kontor yes; F2 and the live VS-0427
(curves in rows 2-3) no.  V18_OFF=1 = old 8-per-row ids.
"""
import os
import struct

ON = os.environ.get('V18_OFF') != '1'
VERSION = 'v18.1'


def cols(side):
    """Sectors per row of an island of `side` tiles."""
    return 8 if not ON else max(1, (int(side) + 63) // 64)


def sector(x, z, side):
    return int(z // 64) * cols(side) + int(x // 64)


def new_id(counter, x, z, side):
    return (counter & 0xFFFFFFFF) | (1 << 32) | ((0x8000 | 4 * sector(x, z, side)) << 48)


def world_side(game, default=512):
    """Island side in tiles from gamedata TerrainManager@WorldSize (default when absent)."""
    from native_io import attributes
    for _, n, b, s in attributes(game):
        if n == 'WorldSize' and len(b) == 8:
            return max(struct.unpack('<ii', bytes(b)))
    return default


def build_side(default=512):
    """Side of the island being built in this process (groessen_r3 sets objects_v111.SIZE), else default."""
    import sys
    return int(getattr(sys.modules.get('objects_v111'), 'SIZE', default) or default)
