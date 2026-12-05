"""V24: every harbour curve id in its own sector + ActiveMapGrid with OG row stride (kontor_v24).
python -B -m unittest test_v24      (real-file cases use V24_SAMPLE_A7M or the live M-0841, else they skip)"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ogdata  # noqa: F401  (path setup)
import kontor_v24 as K
import raender_b2 as R

OLD = 0x802c000100002019          # generator id of M-0617's east curve: 8-per-row sector 11 at (215.3, 64.6)
SAMPLE = Path(os.environ.get('V24_SAMPLE_A7M') or Path.home() / 'Documents/Anno 117 - Pax Romana/mods/'
              '[Island] Inselgenerator M-0841/data/inselgenerator/roman_island_medium_r5m0841/'
              'roman_island_medium_r5m0841.a7m')


class Sectors(unittest.TestCase):
    def test_sectors_per_row_like_og(self):
        self.assertEqual([K.cols(s) for s in (256, 320, 512)], [4, 5, 8])
        self.assertEqual(K.sector(70, 130, 320), 11)
        self.assertEqual(K.sector(215.3, 64.6, 320), 8)
        self.assertEqual(K.sector(330, -2, 320), 4)                     # clamped into the grid

    def test_plan_gives_every_curve_its_own_sector(self):
        objs = [(OLD, K.COAST, 215.3, 64.6),                            # 8-per-row id -> sector 8, counter kept
                (0x0000000500000007, K.START_COAST, 30., 200.),         # no OG flag (V18 pass skips it)
                (K.own_id(0x2001, 3), K.COAST, 207.9, 38.5),            # already right
                (K.own_id(0x77, 11), 12345, 215.3, 64.6)]               # not a curve: untouched
        remap = K.plan(objs, 320)
        self.assertEqual(set(remap), {OLD, 0x0000000500000007})
        self.assertEqual(remap[OLD], K.own_id(0x2019, 8))
        self.assertEqual(K.id_sector(remap[0x0000000500000007]), 15)
        self.assertTrue(all(K.og_style(v) for v in remap.values()))

    def test_plan_avoids_id_collisions(self):
        taken = K.own_id(0x2019, 8)
        remap = K.plan([(OLD, K.COAST, 215.3, 64.6), (taken, 12345, 5., 5.)], 320)
        self.assertNotEqual(remap[OLD], taken)
        self.assertEqual(K.id_sector(remap[OLD]), 8)
        self.assertEqual(remap[OLD] & 0xFFFFFFFF, 0x300)


class Grid(unittest.TestCase):
    def test_og_stride_round_trip_and_tight_differs(self):
        rng = np.random.default_rng(3)
        mask = rng.random((40, 40)) > .4
        packed = R.pack_active_grid(mask.astype(np.uint8), 320)
        self.assertTrue(np.array_equal(K._read(packed, 40, 40, 64), mask))
        tight = np.packbits(mask.ravel(), bitorder='little').tobytes() + bytes(120)
        self.assertFalse(np.array_equal(K._read(tight, 40, 40, 64), mask))
        self.assertTrue(np.array_equal(K._read(tight, 40, 40, 40), mask))


@unittest.skipUnless(SAMPLE.exists(), 'no sample island')
class RealIsland(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='v24-'))
        for ext in ('.a7m', '.a7minfo'):
            shutil.copy2(SAMPLE.with_suffix(ext), self.tmp / SAMPLE.with_suffix(ext).name)
        self.a7m = self.tmp / SAMPLE.name

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_repair_changes_only_ids_and_grid_and_is_idempotent(self):
        import rda_writer
        from native_io import attributes, db
        out = self.tmp / 'out'
        r = K.repair_file(self.a7m, out)
        fixed = out / self.a7m.name
        if not fixed.exists():
            shutil.copy2(self.a7m, fixed)
        if not fixed.with_suffix('.a7minfo').exists():
            shutil.copy2(self.a7m.with_suffix('.a7minfo'), fixed.with_suffix('.a7minfo'))
        c = K.check_file(fixed)
        self.assertEqual(c['curve_errors'], [])
        self.assertEqual(c['grid_land_out'], 0)
        a, b = rda_writer.read_rda(self.a7m.read_bytes()), rda_writer.read_rda(fixed.read_bytes())
        self.assertEqual({k for k in a if a[k] != b[k]} - {'gamedata.data'}, set())
        ma = [(n, bytes(v), s) for _, n, v, s in attributes(db.parse(self.a7m.with_suffix('.a7minfo').read_bytes()))]
        mb = [(n, bytes(v), s) for _, n, v, s in attributes(db.parse(fixed.with_suffix('.a7minfo').read_bytes()))]
        self.assertEqual(len(ma), len(mb))
        diff = {(x[0], x[2][-1:]) for x, y in zip(ma, mb) if x != y}
        self.assertTrue(diff <= {('bits', ('ActiveMapGrid',))} | {('ID', x[2][-1:]) for x in ma})
        again = K.repair_file(fixed, self.tmp / 'again')
        self.assertEqual(again['reassigned'], 0)
        self.assertFalse(again['grid']['fixed'])
        self.assertGreaterEqual(r['reassigned'], 0)

    def test_export_hook_gate(self):
        _, game, meta = K._load(self.a7m)
        r = K.export_hook(game, meta)
        self.assertEqual(K.curve_errors(game), [])
        self.assertEqual(K.export_hook(game, meta)['reassigned'], 0)
        K.ON = False
        try:
            self.assertEqual(K.export_hook(game, meta), 'off')
        finally:
            K.ON = True
        self.assertIn('reassigned', r)


if __name__ == '__main__':
    unittest.main()
