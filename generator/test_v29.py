"""Ship V29 self-test (read only): python -B test_v29.py [LIVE_A7M ...]

1. eligible(): 8193 / 16385 yes; 0, 1, 8192, 0x2040 no.
2. OG dlc01 + Latium pool references (work/r4a/og, work/og-islands): every file PASSes the gate (og mode).
3. Each given live a7m (default: three V28 islands): stamp -> gate PASS, only AreaIDs changes, only 1 -> 8193,
   restamp is a no-op (idempotent).
4. V29_OFF=1: kontor_v29.ON is False (island_terrain skips stamp and gate).
5. Rocky curves, V29b (tester 21:40: V29's removal on XL-0074 cost every Kontor there): XL-0074 curve 7 (rocky
   headland) is still classified rocky but only REPORTED - nothing removed, no StartCoast moved, the curve list
   (kinds + count) is unchanged, every curve incl. the rocky one is stamped and passes the gate; same for S-0580
   (rocky StartCoast 1 stays the StartCoast).  Source islands: V29_TEST_MODS (default live mods; use the vor-v29
   state %TEMP%/v29b/vor before ship-v29b is installed, live ship-v29 has curve 7 removed).
6. V29_SITES_EDIT=1 (research opt-in) still turns the old removal on: kontor_v29.SITES is True only then.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import kontor_v29 as K

N = K._nio()
import rda_writer  # noqa: E402

WORK = Path(os.environ.get('V29_TEST_WORK') or Path(__file__).resolve().parent / 'work')
MODS = Path.home() / 'Documents/Anno 117 - Pax Romana/mods'
SRC = Path(os.environ.get('V29_TEST_MODS') or MODS)
DEFAULT = ('VM-0943', 'S-0395', 'M-0217')


def live(slot, root=MODS):
    d = root / f'[Island] Inselgenerator {slot}'
    return sorted(p for p in d.rglob('*.a7m') if '_gamedata' not in p.parts and slot[-4:] in p.stem)[0]


def main(argv):
    ok = True
    t1 = all(K.eligible(a) for a in (8193, 16385)) and not any(K.eligible(a) for a in (0, 1, 8192, 0x2040))
    print('1 eligible', 'PASS' if t1 else 'FAIL')
    ok &= t1
    refs = sorted((WORK / 'r4a/og/data/dlc01/provinces/roman/islands/pool').rglob('*.a7m')) + \
        sorted((WORK / 'og-islands/data/base/provinces/roman/islands/pool').rglob('*.a7m'))
    refs = [p for p in refs if '_gamedata' not in p.parts]
    bad = [p.stem for p in refs if K.file_errors(p, og=True)]
    print(f'2 OG refs {len(refs) - len(bad)}/{len(refs)} PASS', 'PASS' if refs and not bad else f'FAIL {bad}')
    ok &= bool(refs) and not bad
    for p in [Path(a) for a in argv] or [live(s) for s in DEFAULT]:
        raw = p.read_bytes()
        parts = rda_writer.read_rda(raw)
        g0 = N.db.parse(parts['gamedata.data'])
        a0 = N.sparse_decode(g0, 'AreaIDs')
        out, rep = K.stamp_bytes(raw)
        new = rda_writer.read_rda(out) if out is not None else parts
        g1 = N.db.parse(new['gamedata.data'])
        a1 = N.sparse_decode(g1, 'AreaIDs')
        lo, hi = N.element(g0, 'AreaIDs')
        lo1, hi1 = N.element(g1, 'AreaIDs')
        same_rest = g0.nodes[:lo] == g1.nodes[:lo1] and g0.nodes[hi + 1:] == g1.nodes[hi1 + 1:] and \
            all(parts[k] == new[k] for k in parts if k != 'gamedata.data')
        d = a0 != a1
        only = bool((a0[d] == 1).all() and (a1[d] == 8193).all())
        again, rep2 = K.stamp_bytes(out if out is not None else raw)
        t = not rep['gate'] and same_rest and only and again is None and not K.gate_errors(g1)
        print(f'3 {p.stem}: tiles {int(d.sum())}, gate {rep["gate"] or "PASS"}, rest identical {same_rest}, '
              f'only 1->8193 {only}, idempotent {again is None}', 'PASS' if t else 'FAIL')
        ok &= t
    r = subprocess.run([sys.executable, '-B', '-c', 'import kontor_v29; print(kontor_v29.ON)'],
                       env=dict(os.environ, V29_OFF='1'), capture_output=True, text=True, cwd=str(Path(__file__).parent))
    t4 = r.stdout.strip() == 'False'
    print('4 V29_OFF', 'PASS' if t4 else 'FAIL')
    ok &= t4
    import rda_writer as RW
    t5, info = True, []
    for slot, want in (('XL-0074', [7]), ('S-0580', None)):
        if not (SRC / f'[Island] Inselgenerator {slot}').is_dir():
            continue
        g = N.db.parse(RW.read_rda(live(slot, SRC).read_bytes())['gamedata.data'])
        k0 = [c['kind'] for c in K.curves(g)]
        rows = K.classify(g)
        rep = K.stamp_game(g)
        k1 = [c['kind'] for c in K.curves(g)]
        rocky = [r['n'] for r in rows if not r['ok']]
        ok5 = (not rep['removed'] and not rep['moved'] and not rep['objects_changed'] and k0 == k1
               and rep['rocky'] == rocky and not K.gate_errors(g) and (want is None or rocky == want)
               and all(K.evaluate(N.sparse_decode(g, 'AreaIDs'), c)['eligible'] for c in K.curves(g)))
        info.append(f'{slot} rocky {rocky} kept, curves {len(k1)}')
        t5 &= ok5
    print('5 rocky curves report only:', '; '.join(info), 'PASS' if t5 and info else 'FAIL')
    ok &= bool(t5 and info)
    r = subprocess.run([sys.executable, '-B', '-c', 'import kontor_v29; print(kontor_v29.SITES)'],
                       env=dict(os.environ, V29_SITES_EDIT='1'), capture_output=True, text=True,
                       cwd=str(Path(__file__).parent))
    t6 = r.stdout.strip() == 'True' and not K.SITES
    print('6 V29_SITES_EDIT opt-in only', 'PASS' if t6 else 'FAIL')
    ok &= t6
    print('RESULT', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
