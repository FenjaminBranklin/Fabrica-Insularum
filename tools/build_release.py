"""Build Fabrica-Insularum.exe and the release ZIP.

    python tools/build_release.py [--build-python PATH] [--no-zip]

1. build venv .build/venv with the pinned packages (requirements-build.txt) - the EXE carries exactly these
   versions, so every user computes the same island for the same seed;
2. PyInstaller (one folder, windowed) from launcher/inselgenerator.py.  The generator code is NOT frozen: it
   is copied as plain .py files to dist/Fabrica-Insularum/generator/, the EXE runs it (see launcher).  Because
   PyInstaller cannot see these imports, all imports of the generator code are collected here (AST) and
   passed as hidden imports;
3. copies generator/ (without work/, caches) and the documents into the dist folder;
4. checks that no game file is in the package (extensions + SHA-256 against refdata/game_files.json);
5. writes INVENTAR.txt (every file with size and SHA-256) and the ZIP.
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GEN = REPO / 'generator'
BUILD = REPO / '.build'
VENV = BUILD / 'venv'
DIST = BUILD / 'dist'
APP = DIST / 'Fabrica-Insularum'
VERSION = (REPO / 'VERSION').read_text(encoding='utf-8').strip()
DOCS = ['README.md', 'RELEASE-NOTES.md', 'BUILD.md', 'LICENSE', 'RECHTSHINWEIS.md', 'THIRD_PARTY_NOTICES.md', 'VERSION']
GAME_EXT = {'.a7m', '.a7t', '.a7te', '.a7minfo', '.a7tinfo', '.a7me', '.rda', '.dds', '.tmc', '.ctt', '.cfg', '.ifo',
            '.fc', '.rdm', '.rdp', '.cdf'}
SKIP_DIRS = {'__pycache__', 'Generator Seeds'}       # anywhere
SKIP_TOP = {'work'}                                    # only generator/work (runtime data); refdata/work is shipped
SKIP_FILES = {'settings.json', 'install-log.jsonl', 'gui-error.log'}
COLLECT_ALL = ['scipy', 'moderngl', 'glcontext']
BUILD_PYTHON = None


def run(cmd, **kw):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.check_call([str(c) for c in cmd], **kw)


def venv_python():
    return BUILD_PYTHON or (VENV / 'Scripts' / 'python.exe')


def make_venv():
    if not venv_python().is_file():
        run([sys.executable, '-m', 'venv', VENV])
    run([venv_python(), '-m', 'pip', 'install', '--disable-pip-version-check', '-r', REPO / 'requirements-build.txt'])


def verify_build_dependencies():
    pins = (REPO / 'requirements-build.txt').read_text(encoding='utf-8').splitlines()
    for pin in pins:
        if not pin or pin.startswith('#'):
            continue
        name, version = pin.split('==')
        installed = subprocess.check_output(
            [str(venv_python()), '-c', 'from importlib.metadata import version; import sys; print(version(sys.argv[1]))', name],
            text=True).strip()
        if installed != version:
            raise SystemExit(f'{name} {installed} does not match the pinned build version {version}')


def local_modules():
    names = set()
    for p in GEN.rglob('*.py'):
        if p.relative_to(GEN).parts[0] not in SKIP_TOP:
            names.add(p.stem)
    return names


def hidden_imports():
    """Every module the generator code imports (dotted names), except its own modules."""
    local = local_modules()
    out = set()
    for p in GEN.rglob('*.py'):
        if p.relative_to(GEN).parts[0] in SKIP_TOP:
            continue
        try:
            tree = ast.parse(p.read_text(encoding='utf-8', errors='replace'))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                out.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                out.add(node.module)
                out.update(node.module + '.' + a.name for a in node.names if a.name != '*')
    keep = set()
    for name in out:
        top = name.split('.')[0]
        if top in local or top in COLLECT_ALL or top == '__future__':
            continue
        keep.add(name)
    # check which names are real modules in the build venv (attributes like 'scipy.ndimage.label' are dropped)
    code = ('import importlib.util,sys,json\nok=[]\nfor n in json.loads(sys.argv[1]):\n    try:\n'
            '        if importlib.util.find_spec(n): ok.append(n)\n    except Exception: pass\nprint(json.dumps(ok))')
    r = subprocess.run([str(venv_python()), '-c', code, json.dumps(sorted(keep))], capture_output=True, text=True, check=True)
    return sorted(set(json.loads(r.stdout)) | {'tkinter', 'tkinter.ttk', 'tkinter.filedialog', 'tkinter.messagebox',
                                                  'PIL.ImageTk', 'PIL.ImageGrab', 'winreg', 'ctypes.wintypes', 'runpy',
                                                  'multiprocessing', 'concurrent.futures'})


def write_exe_version():
    numbers = tuple(map(int, VERSION.split('.'))) + (0,)
    strings = {'FileDescription': 'Fabrica Insularum - Every map a new world',
               'FileVersion': VERSION, 'OriginalFilename': 'Fabrica-Insularum.exe',
               'ProductName': 'Fabrica Insularum', 'ProductVersion': VERSION}
    path = BUILD / 'version-info.txt'
    entries = ', '.join(f'StringStruct({key!r}, {value!r})' for key, value in strings.items())
    path.write_text(
        f'VSVersionInfo(ffi=FixedFileInfo(filevers={numbers!r}, prodvers={numbers!r}, mask=63, '
        f'flags=0, OS=4, fileType=1, subtype=0, date=(0, 0)), kids=['
        f"StringFileInfo([StringTable('040904b0', [{entries}])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n",
        encoding='ascii')
    return path


def pyinstaller():
    hid = hidden_imports()
    (BUILD / 'hidden-imports.json').write_text(json.dumps(hid, indent=1), encoding='utf-8')
    cmd = [venv_python(), '-m', 'PyInstaller', '--windowed', '--onedir',
           '--name', 'Fabrica-Insularum', '--distpath', DIST, '--workpath', BUILD / 'pyi', '--specpath', BUILD,
           '--contents-directory', '_internal', '--version-file', write_exe_version()]
    for h in hid:
        cmd += ['--hidden-import', h]
    for c in COLLECT_ALL:
        cmd += ['--collect-all', c]
    cmd.append(REPO / 'launcher' / 'fabrica_insularum.py')
    with open(BUILD / 'pyinstaller.log', 'w', encoding='utf-8') as log:
        print('> PyInstaller (Log: .build/pyinstaller.log)', flush=True)
        subprocess.check_call([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, cwd=str(BUILD))


def copy_generator():
    dst = APP / 'generator'
    for p in sorted(GEN.rglob('*')):
        rel = p.relative_to(GEN)
        if rel.parts[0] in SKIP_TOP or any(part in SKIP_DIRS for part in rel.parts) or p.name in SKIP_FILES \
                or p.suffix == '.pyc':
            continue
        if p.is_file():
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(q))
    for d in DOCS:
        shutil.copy2(str(REPO / d), str(APP / d))


def copy_licenses():
    """License files of the bundled packages (dist-info) and of Python itself -> licenses/."""
    out = APP / 'licenses'
    site = Path(subprocess.check_output([str(venv_python()), '-c',
                                        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
    for di in sorted(site.glob('*.dist-info')):
        pkg = di.name.split('-')[0].lower()
        if pkg not in ('numpy', 'scipy', 'pillow', 'moderngl', 'glcontext', 'pyinstaller'):
            continue
        files = [p for p in di.rglob('*') if p.is_file() and ('licen' in p.name.lower() or 'copying' in p.name.lower()
                                                               or 'licenses' in p.parts)]
        for f in files:
            q = out / pkg / f.relative_to(di)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(f), str(q))
    base = Path(subprocess.run([str(venv_python()), '-c', 'import sys;print(sys.base_prefix)'], capture_output=True,
                               text=True, check=True).stdout.strip())
    if (base / 'LICENSE.txt').is_file():
        (out / 'python').mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(base / 'LICENSE.txt'), str(out / 'python' / 'LICENSE.txt'))
    tamper = GEN / 'vendor/tamper-source/Anno-117-Map-Editor-main/LICENSE'
    (out / 'tamper').mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(tamper), str(out / 'tamper' / 'LICENSE'))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory(root):
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_file():
            rows.append((p.relative_to(root).as_posix(), p.stat().st_size, sha(p)))
    return rows


def check_complete(rows):
    """Every source file and every shipped table (refdata/, incl. refdata/work) must be in the package."""
    have = {r[0] for r in rows}
    need = []
    for p in GEN.rglob('*'):
        rel = p.relative_to(GEN)
        if p.is_file() and (rel.parts[0] == 'refdata' or p.suffix == '.py') and rel.parts[0] not in SKIP_TOP \
                and not any(part in SKIP_DIRS for part in rel.parts):
            need.append('generator/' + rel.as_posix())
    return sorted(n for n in need if n not in have)


def check_no_game_files(rows):
    m = json.loads((GEN / 'refdata' / 'game_files.json').read_text(encoding='utf-8'))
    game = {f['sha256'] for f in m['files']} | {f['sha256'] for f in m.get('payloads', [])}
    bad = [r for r in rows if r[2] in game or Path(r[0]).suffix.lower() in GAME_EXT]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-python', type=Path, help='reuse an environment with the pinned build dependencies')
    ap.add_argument('--no-zip', action='store_true')
    a = ap.parse_args()
    global BUILD_PYTHON
    if BUILD.exists():
        ap.error('Use a fresh staging directory for each build')
    BUILD.mkdir()
    temp = BUILD / 'temp'
    temp.mkdir()
    os.environ.update(TEMP=str(temp), TMP=str(temp), PYINSTALLER_CONFIG_DIR=str(BUILD / 'pyinstaller-cache'),
                      PYTHONPYCACHEPREFIX=str(BUILD / 'pycache'), PIP_NO_CACHE_DIR='1')
    if a.build_python is None:
        make_venv()
    else:
        BUILD_PYTHON = a.build_python.resolve(strict=True)
    verify_build_dependencies()
    pyinstaller()
    copy_generator()
    copy_licenses()
    rows = inventory(APP)
    missing = check_complete(rows)
    if missing:
        for r in missing[:20]:
            print('MISSING:', r)
        raise SystemExit(f'{len(missing)} generator files are missing from the package')
    bad = check_no_game_files(rows)
    if bad:
        for r in bad[:20]:
            print('GAME FILE:', r[0])
        raise SystemExit(f'{len(bad)} files match the original game data rules')
    lines = ['# Fabrica Insularum %s - File inventory (path, bytes, SHA-256)' % VERSION,
             '# %d files, %.1f MB, scanned against %s' % (
                 len(rows), sum(r[1] for r in rows) / 1e6, 'generator/refdata/game_files.json')]
    lines += ['%s\t%d\t%s' % r for r in rows]
    (APP / 'INVENTAR.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Inventory: %d files, %.1f MB' % (len(rows), sum(r[1] for r in rows) / 1e6))
    if not a.no_zip:
        z = BUILD / ('Fabrica-Insularum-%s.zip' % VERSION)
        with zipfile.ZipFile(str(z), 'w', zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(APP.rglob('*')):
                if p.is_file():
                    zf.write(str(p), str(Path('Fabrica-Insularum') / p.relative_to(APP)))
        print('ZIP:', z, '%.1f MB' % (z.stat().st_size / 1e6))
        # R1 check list: the finished ZIP must not contain any game file or game-derived data (tools/scan_package.py)
        sys.path.insert(0, str(REPO / 'tools'))
        import scan_package
        rep = scan_package.scan(z)
        (BUILD / ('scan-%s.json' % VERSION)).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
        print('Package scan:', 'PASS' if rep['ok'] else 'FAIL', '%d files, %d findings, %d warnings' % (
            rep['files'], len(rep['fail']), len(rep['warn'])))
        if not rep['ok']:
            for f in rep['fail'][:20]:
                print('FINDING:', f)
            raise SystemExit('Package scan found forbidden content (%s)' % (BUILD / ('scan-%s.json' % VERSION)))


if __name__ == '__main__':
    main()
