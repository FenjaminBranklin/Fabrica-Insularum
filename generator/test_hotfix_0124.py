"""Hotfix 0.12.4: regression tests for GitHub issues #1-#3 (SpiGAndromeda).

  python -B test_hotfix_0124.py            (exit 0 = PASS)

#1 a terrain child that crashes is an ERROR (text + traceback tail), refunds its attempt budget slot, never writes a
   gate.json, and the same error in attempts 1 and 2 stops the seed (generator_v3.generate with a crashing child).
#2 ogdata.island_names ignores .DS_Store / desktop.ini / Thumbs.db / stray folders; prepare_data.py --check lists them
   as a warning and stays ready (HOTFIX_PREPARE_DATA=<path of the release prepare_data.py>, else skipped).
#3 spring_s2 skips a crater that already holds a lake object (no 'closed breach without lake' ValueError), and an
   exception in spring_s1 / spring_s2 never aborts island_terrain.patch_island (basins left out, export goes on).
   HOTFIX_XL7_A7M=<built XL-0007 .a7m before the spring patch>: the real XL-0007 case end to end (else skipped).
"""
import ast
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('S1_OFF', '1')          # no terrain prefetch children in the generator_v3 loop test

RESULTS = []


def case(name):
    def wrap(fn):
        def run():
            try:
                out = fn()
                RESULTS.append((name, 'SKIP' if out == 'skip' else 'PASS', ''))
            except Exception as e:      # noqa: BLE001 - every failure is reported, the next case runs
                import traceback
                RESULTS.append((name, 'FAIL', '%s: %s\n%s' % (type(e).__name__, e, traceback.format_exc())))
        run.__name__ = fn.__name__
        return run
    return wrap


TRACE = ('step 1\n'
         'Traceback (most recent call last):\n'
         '  File ".../generator/ogdata.py", line 133, in _islands\n'
         '    return [Island(n) for n in NAMES]\n'
         '  File ".../generator/ogdata.py", line 52, in build_cache\n'
         "NotADirectoryError: [Errno 20] Not a directory: '.../work/og-decoded/.DS_Store/gamedata.data'\n")


# ------------------------------------------------------------------ #1
@case('#1 crash_of: crash = error, G2 = rejection')
def t1_crash_of():
    import p6_fast as P6
    d = Path(tempfile.mkdtemp())
    (d/'a.log').write_text(TRACE)
    c = P6.crash_of(d/'a.log', 1)
    assert c and 'NotADirectoryError' in c['error'] and 'Traceback' in c['tail'], c
    (d/'b.log').write_text('Traceback (most recent call last):\nRuntimeError: G2: the selected waterfall-mouth count '
                           'has no fitting cliff-bay layout\n')
    assert P6.crash_of(d/'b.log', 1) is None
    shutil.rmtree(d)


@case('#1 generator_v3.generate: same crash twice -> error, budget kept, no gate.json')
def t1_generate():
    os.environ['P6_MAP'] = '1'
    os.environ['A1_SIZE'] = 'XL'
    import generator_v3 as g3
    import p6_fast as P6
    d = Path(tempfile.mkdtemp())
    calls = []
    fake = types.ModuleType('makro_v2')
    fake.run_seed = lambda seed, rank: dict(bays=[1, 2, 3, 4], seconds=0., rank=rank, layout=[rank])
    old = (sys.modules.get('makro_v2'), g3._run, g3.seed_dir)
    sys.modules['makro_v2'] = fake

    def run(cmd, log):
        calls.append(cmd)
        Path(log).write_text(TRACE)
        return 1, 0.1
    g3._run, g3.seed_dir = run, (lambda seed: d)
    try:
        res = g3.generate(9999, variants=(0, 1, 2, 3), verbose=False, ranks=1)
    finally:
        if old[0] is not None:
            sys.modules['makro_v2'] = old[0]
        else:
            sys.modules.pop('makro_v2', None)
        g3._run, g3.seed_dir = old[1], old[2]
    assert res.get('error') and 'NotADirectoryError' in res['error'], res
    assert 'Traceback' in res.get('error_tail', ''), res
    assert res.get('error_repeated') is True and len(calls) == 2, (len(calls), res)   # stops after attempt 2
    assert not any('p6: no pass' in f for f in res['failed']), res['failed']
    assert P6.capped(res) and not (d/'gate.json').exists()
    assert all(a.get('crash') for a in res['attempts'])
    shutil.rmtree(d)


@case('#1 Budget.refund + Crashes: different crashes do not stop, every-attempt-crashed = error')
def t1_crashes():
    import p6_fast as P6
    os.environ['P6_MAP'] = '1'
    b = P6.Budget('XL')
    cr = P6.Crashes()
    atts = []
    for k in range(3):
        assert b.take(atts)
        at = dict(variant=k, terrain_s=1., error='terrain: x')
        atts.append(at)
        assert not cr.add(at, dict(error='e%d' % k, tail='t', sig='E%d' % k), atts, b)
    assert b.used == 0, b.used
    r = cr.result(dict(seed=1), atts, b.cap)
    assert r and r['error'] == 'e2' and not r['error_repeated'] and r['crashed_attempts'] == 3
    atts.append(dict(variant=9, failed=['k1_x']))                # one real gate rejection: no error result
    assert P6.Crashes().result(dict(seed=1), atts, 3) is None


@case('#1 karte_r5: crashed island process -> error fields')
def t1_karte():
    import karte_r5 as K
    d = Path(tempfile.mkdtemp())
    (d/'x.log').write_text(TRACE.replace('NotADirectoryError: [Errno 20] Not a directory',
                                         'ValueError: closed breach without lake after quantisation'))
    e = K._child_error(d/'x.log', 1)
    assert 'island process failed (exit code 1)' in e['error'] and 'ValueError' in e['error'], e
    shutil.rmtree(d)


# ------------------------------------------------------------------ #2
@case('#2 ogdata.island_names ignores stray entries')
def t2_ogdata():
    import ogdata
    d = Path(tempfile.mkdtemp())
    for n in ('roman_island_large_01', 'roman_island_extralarge_02'):
        (d/n).mkdir()
        (d/n/'gamedata.data').write_bytes(b'x')
    for f in ('.DS_Store', 'desktop.ini', 'Thumbs.db', 'notes.txt'):
        (d/f).write_bytes(b'junk')
    (d/'empty_folder').mkdir()
    assert ogdata.island_names(d) == ['roman_island_extralarge_02', 'roman_island_large_01']
    assert all((ogdata.DECODED/n/'gamedata.data').is_file() for n in ogdata.NAMES)
    shutil.rmtree(d)


@case('#2 prepare_data --check: stray entries = warning, ready unchanged')
def t2_prepare():
    src = os.environ.get('HOTFIX_PREPARE_DATA')
    if not src or not Path(src).is_file():
        return 'skip'
    tree = ast.parse(Path(src).read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stray_decoded')
    d = Path(tempfile.mkdtemp())
    (d/'og-decoded'/'roman_island_large_01').mkdir(parents=True)
    (d/'og-decoded'/'roman_island_large_01'/'gamedata.data').write_bytes(b'x')
    (d/'og-decoded'/'.DS_Store').write_bytes(b'junk')
    ns = dict(appenv=types.SimpleNamespace(WORK=d))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), src, 'exec'), ns)
    assert ns['stray_decoded']() == ['.DS_Store']
    text = Path(src).read_text(encoding='utf-8')
    assert 'stray_decoded=stray' in text and "ready=not bad and not dec" in text
    shutil.rmtree(d)


# ------------------------------------------------------------------ #3
@case('#3 island_terrain.springs: an S1/S2 exception never aborts the export')
def t3_springs():
    import island_terrain as IT
    import spring_s1
    import spring_s2
    d = Path(tempfile.mkdtemp())
    (d/'x.a7m').write_bytes(b'not an island')

    def boom(*a):
        raise ValueError('closed breach without lake after quantisation')
    old = spring_s2.after_s1, spring_s1.patch_bytes
    spring_s1.patch_bytes = lambda data: (None, [])
    spring_s2.after_s1 = boom
    try:
        binary, rep = IT.springs(d/'x.a7m')
    finally:
        spring_s2.after_s1, spring_s1.patch_bytes = old
    assert binary is None and 'ValueError' in rep[0]['spring_error'], rep
    shutil.rmtree(d)


@case('#3 spring_s2.after_s1 rolls the mesh / page writes back on failure')
def t3_rollback():
    import spring_s2
    d = Path(tempfile.mkdtemp())
    gd = d/'_gamedata'/'x'
    gd.mkdir(parents=True)
    (gd/'a.bin').write_bytes(b'old')
    old = spring_s2.patch_island, spring_s2.enabled

    spring_s2.enabled = lambda: True
    spring_s2.patch_island = lambda path, binary: (b'new', {'a.bin': b'new', 'missing/b.bin': b'n'}, [])
    try:
        spring_s2.after_s1(d/'x.a7m', b'', [])
        raise AssertionError('expected the write into a missing folder to fail')
    except OSError:
        pass
    finally:
        spring_s2.patch_island, spring_s2.enabled = old
    assert (gd/'a.bin').read_bytes() == b'old'
    shutil.rmtree(d)


@case('#3 spring_s2.after_s1(write=False) leaves the source build untouched (zusatzinsel.check_island)')
def t3_readonly():
    import spring_s2
    d = Path(tempfile.mkdtemp())
    gd = d/'_gamedata'/'x'
    gd.mkdir(parents=True)
    (gd/'a.bin').write_bytes(b'old')
    old = spring_s2.patch_island, spring_s2.enabled
    spring_s2.enabled = lambda: True
    spring_s2.patch_island = lambda path, binary: (b'new', {'a.bin': b'new'}, [])
    try:
        new, reps = spring_s2.after_s1(d/'x.a7m', b'', [], False)
        assert {'a.bin': b'new'} in [r.get('s2_assets') for r in reps], reps
    finally:
        spring_s2.patch_island, spring_s2.enabled = old
    assert new == b'new' and (gd/'a.bin').read_bytes() == b'old'
    import inspect
    import zusatzinsel
    assert 'write_assets=False' in inspect.getsource(zusatzinsel.check_island)
    shutil.rmtree(d)


@case('#3 XL-0007: S1 + S2 on the real island (no ValueError, S1 crater skipped by S2)')
def t3_xl7():
    a7m = os.environ.get('HOTFIX_XL7_A7M')
    if not a7m or not Path(a7m).is_file():
        return 'skip'
    import spring_s1
    import spring_s2
    d = Path(tempfile.mkdtemp())
    src = Path(a7m)
    dst = d/src.name
    shutil.copy2(src, dst)
    gsrc = src.parent/'_gamedata'/src.stem
    if gsrc.is_dir():
        shutil.copytree(gsrc, d/'_gamedata'/src.stem)
    b1, r1 = spring_s1.patch_bytes(dst.read_bytes())
    new, assets, plans = spring_s2.patch_island(dst, b1)
    s1_filled = {r['river'] for r in r1 if r.get('changed')}
    by = {p['river']: p for p in plans}
    for k in s1_filled:
        assert by[k]['status'] == 'no-breach' and 'S1 lake' in by[k]['reason'], by[k]
    assert not any(p['status'] == 'closed' and not p.get('lake_added') for p in plans if new is not None)
    print('xl7 plans', json.dumps([{k: p.get(k) for k in ('river', 'status', 'reason', 'lake_added')} for p in plans]))
    shutil.rmtree(d)


def main():
    for fn in (t1_crash_of, t1_generate, t1_crashes, t1_karte, t2_ogdata, t2_prepare, t3_springs, t3_rollback,
               t3_readonly, t3_xl7):
        fn()
    bad = [r for r in RESULTS if r[1] == 'FAIL']
    for name, st, msg in RESULTS:
        print('%-4s %s' % (st, name))
        if msg:
            print(msg)
    print('hotfix 0.12.4 tests: %s (%d pass, %d skip, %d fail)' % (
        'FAIL' if bad else 'PASS', sum(r[1] == 'PASS' for r in RESULTS), sum(r[1] == 'SKIP' for r in RESULTS), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
