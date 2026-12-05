"""Installation self test (no change to the game, its mods folder or save games).

    python selftest.py [--json out.json]        or   Inselgenerator.exe --selftest

Checks: interpreter and packages, bundled helpers, folder writable, game folder and mods folder detection,
prepared original data, and the mod-profile activation on a TEMPORARY COPY of the real profile files.
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import appenv  # noqa: E402


def run():
    res = {}
    t = time.time()
    appenv.setup()
    mods = {}
    import prepare_data
    ready = prepare_data.check()['ready']
    for name in ('numpy', 'scipy', 'scipy.ndimage', 'scipy.spatial', 'PIL', 'moderngl', 'tkinter', 'native_io',
                 'filedb_io', 'rda_writer', 'ogdata'):
        if name == 'ogdata' and not ready:
            mods[name] = 'uebersprungen (Originaldaten noch nicht vorbereitet)'
            continue
        try:
            m = __import__(name)
            mods[name] = getattr(m, '__version__', 'ok')
        except Exception as e:                       # reported, not raised
            mods[name] = 'FEHLER %s: %s' % (type(e).__name__, e)
    res['imports'] = mods
    res['imports_ok'] = not any(str(v).startswith('FEHLER') for v in mods.values())
    res['status'] = appenv.status()
    try:
        appenv.WORK.mkdir(parents=True, exist_ok=True)
        probe = appenv.WORK / '.write-test'
        probe.write_text('x')
        probe.unlink()
        res['writable'] = True
    except OSError as e:
        res['writable'] = 'FEHLER: %s' % e
    res['data'] = prepare_data.check()
    # profile activation on a copy of the real profile files
    md = appenv.find_mods_dir()
    prof = dict(skipped='kein Mod-Ordner')
    if md is not None and md.is_dir():
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / 'mods'
            tmp.mkdir()
            if (md / 'profile.txt').is_file():
                shutil.copy2(str(md / 'profile.txt'), str(tmp / 'profile.txt'))
            if (md / 'profiles').is_dir():
                shutil.copytree(str(md / 'profiles'), str(tmp / 'profiles'))
            before = {p.name: p.read_bytes() for p in (tmp / 'profiles').glob('*.txt')} if (tmp / 'profiles').is_dir() else {}
            r1 = appenv.activate_mod(tmp, 'inselgenerator-selftest', Path(td) / 'backup')
            r2 = appenv.activate_mod(tmp, 'inselgenerator-selftest', Path(td) / 'backup')
            prof = dict(first=r1, second=r2, real_profile_untouched=all(
                (md / 'profiles' / n).read_bytes() == b for n, b in before.items()))
            if r1.get('status') in ('enabled', 'created'):
                text = (tmp / 'profiles' / (r1['profile'] + '.txt')).read_text(encoding='utf-8')
                prof['line_present'] = 'inselgenerator-selftest' in [l.strip() for l in text.splitlines()]
                prof['ok'] = prof['line_present'] and r2.get('status') == 'already-enabled'
            else:
                prof['ok'] = r1.get('status') == 'no-active-profile'
    res['profile_activation_on_copy'] = prof
    res['seconds'] = round(time.time() - t, 1)
    res['ok'] = bool(res['imports_ok'] and res['writable'] is True and res['status']['game_dir'])
    return res


def main(argv):
    r = run()
    text = json.dumps(r, indent=1, ensure_ascii=False, default=str)
    if '--json' in argv:
        Path(argv[argv.index('--json') + 1]).write_text(text, encoding='utf-8')
    print(text)
    return 0 if r['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
