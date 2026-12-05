"""Entry point of Fabrica-Insularum.exe (PyInstaller, one folder).

The generator pipeline starts its steps as separate processes (``sys.executable <script>.py ...``) and the GUI
starts a worker the same way.  In the EXE ``sys.executable`` is the EXE itself, so it behaves like a small
Python interpreter:

    Fabrica-Insularum.exe                         GUI (generator/Generator GUI/generator_gui.py)
    Fabrica-Insularum.exe [-u] [-I] <script.py> args   run a script of the generator folder (runpy)
    Fabrica-Insularum.exe -c "<code>"             run code (used by the GUI's interpreter check)
    Fabrica-Insularum.exe --prepare [--game-dir X]   prepare the original data (prepare_data.py)
    Fabrica-Insularum.exe --status                game / mods folder / profile as JSON
    Fabrica-Insularum.exe --generate-seed N [--export]   one seed without GUI (generator_v3)

The code of the generator lives as plain .py files in ``generator/`` next to the EXE (not frozen), so the
modules find their own folder via ``__file__`` exactly as in the working folder.
"""
import multiprocessing
import os
import runpy
import sys
from pathlib import Path


def app_root():
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


ROOT = app_root()
CODE = ROOT / 'generator'


def _std_handle(n):
    """Text stream on an inherited Windows standard handle (pipe/file of the parent), or None."""
    try:
        import ctypes
        import msvcrt
        k32 = ctypes.windll.kernel32
        k32.GetStdHandle.restype = ctypes.c_void_p
        h = k32.GetStdHandle(n)
        if not h or h == ctypes.c_void_p(-1).value:
            return None
        fd = msvcrt.open_osfhandle(h, os.O_WRONLY)
        return open(fd, 'w', encoding='utf-8', errors='replace', buffering=1)
    except (OSError, ValueError, AttributeError, ImportError):
        return None


def _console():
    """The EXE is windowed: Python sets stdout/stderr to None.  The pipeline steps report through stdout to
    their parent (pipe or log file), so the inherited handles are opened directly; without any handle the
    output goes to a log file next to the EXE."""
    if sys.stdout is None:
        sys.stdout = _std_handle(-11)
    if sys.stderr is None:
        sys.stderr = _std_handle(-12) or sys.stdout
    if sys.stdout is None or sys.stderr is None:
        log = open(str(ROOT / 'fabrica-insularum-console.log'), 'a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    if os.environ.get('PYTHONUNBUFFERED') and hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except (ValueError, OSError):
            pass


def _trace():
    """INSELGEN_TRACE=<file prefix>: log every opened file (path + mode) of this process and of all pipeline
    processes (they inherit the variable) - used by tools/fresh_test.py to prove that nothing outside the
    release folder, the game (read-only) and the user's mods folder is touched."""
    prefix = os.environ.get('INSELGEN_TRACE')
    if not prefix:
        return
    seen = set()
    out = '%s.%d' % (prefix, os.getpid())

    def hook(ev, args):
        if ev != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            p = os.fsdecode(args[0])
            m = str(args[1]) if len(args) > 1 else 'r'
            if (p, m) in seen:
                return
            seen.add((p, m))
            with open(out, 'a', encoding='utf-8') as f:
                f.write('%s\t%s\n' % (m, p))
        except Exception:
            pass
    sys.addaudithook(hook)


LONG_PREFIX = '\\\\?\\'


def long_path(p):
    """R2: extended-length form of an absolute Windows path.  Finished islands have paths of ~180 characters below
    generator/ (work/a1/XL/s1803/package/[Island] .../_gamedata/.../materialmaps/0/...); below a package folder in
    Documents / Downloads that passes MAX_PATH and Windows without LongPathsEnabled (the default, needs admin)
    refuses the copy (WinError 206).  A script started from the prefixed folder imports its modules from there, so
    every BASE = Path(__file__).resolve().parent keeps the prefix (resolve keeps it) and all work paths are long-path
    safe.  INSELGENERATOR_SHORT_PATHS=1 switches it off."""
    s = str(p)
    if os.name != 'nt' or s.startswith(LONG_PREFIX) or s.startswith('\\\\') or os.environ.get('INSELGENERATOR_SHORT_PATHS'):
        return s
    return LONG_PREFIX + s


def run_script(path, args, long_paths=True):
    path = str(Path(path).resolve())
    if long_paths:
        path = long_path(path)
    sys.argv = [path] + list(args)
    sys.path.insert(0, os.path.dirname(path))
    name = Path(path).stem
    if name.isidentifier():
        # R1b: run as a named module (like 'python -m'), so __main__.__spec__.name is set.  Frozen on Windows,
        # multiprocessing 'spawn' children cannot re-run __main__ from a path; with the name they import the
        # script as __mp_main__ and functions defined in it (konstrukt_a1._cand in the plan-search pool) unpickle.
        # Without this the S/M/L/XL plan search hung with idle workers.
        runpy.run_module(name, run_name='__main__', alter_sys=True)
    else:
        runpy.run_path(path, run_name='__main__')


def main():
    _console()
    _trace()
    argv = sys.argv[1:]
    while argv and argv[0] in ('-u', '-I', '-B', '-E', '-s', '-X'):
        if argv[0] == '-u':
            os.environ['PYTHONUNBUFFERED'] = '1'
        argv = argv[2:] if argv[0] == '-X' else argv[1:]
    if argv[:1] == ['-c']:
        _console()
        sys.argv = ['-c'] + argv[2:]
        sys.path.insert(0, '')
        sys.path.insert(1, str(CODE))
        exec(compile(argv[1], '<string>', 'exec'), {'__name__': '__main__'})
        return
    if argv and argv[0].lower().endswith('.py'):
        _console()
        run_script(argv[0], argv[1:])
        return
    sys.path.insert(0, str(CODE))
    if argv[:1] == ['--prepare']:
        _console()
        run_script(CODE / 'prepare_data.py', argv[1:])
        return
    if argv[:1] == ['--status']:
        _console()
        run_script(CODE / 'appenv.py', argv[1:])
        return
    if argv[:1] == ['--generate-seed']:
        _console()
        run_script(CODE / 'generator_v3.py', ['generate', argv[1]] + (['export'] if '--export' in argv else []))
        return
    if argv[:1] == ['--selftest']:
        _console()
        run_script(CODE / 'selftest.py', argv[1:])
        return
    gui = CODE / 'Generator GUI' / 'generator_gui.py'
    run_script(gui, argv, long_paths=False)      # Tk: plain paths in the GUI process; its workers get long paths


if __name__ == '__main__':
    multiprocessing.freeze_support()           # makro_v2 uses a process pool in batch mode
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        _console()
        traceback.print_exc()
        with open(str(ROOT / 'fabrica-insularum-error.log'), 'a', encoding='utf-8') as f:
            traceback.print_exc(file=f)
        sys.exit(1)
