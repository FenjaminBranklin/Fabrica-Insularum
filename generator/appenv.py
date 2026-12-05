"""Release environment of the Anno 117 island generator.

Everything that used to be a fixed path on the developer PC lives here:

* import paths of the bundled helpers (``vendor/new-island-generator`` = native_io, ``vendor/island-feasibility``
  = filedb_io, ``vendor/tamper-source/...`` = the MIT-licensed Python parts of TAMPER by Taludas), same layout as
  the developer's Codex folder, so ``ORIGINAL = appenv.VENDOR`` keeps every derived path - replaces the old
  ``developer-folder`` sys.path entries;
* the game installation (Ubisoft Connect or Steam) - registry, launcher settings, library folders, usual
  paths on every drive, an explicit choice (``ANNO117_GAME_DIR`` or ``work/appenv.json``);
* the user's ``Documents/Anno 117 - Pax Romana/mods`` folder and the active mod profile
  (``mods/profile.txt`` -> ``mods/profiles/<name>.txt``), including activating a freshly installed mod.

No game file is shipped with the generator: ``prepare_data.py`` reads the needed originals from the local
installation into ``work/`` on first start.  Nothing in here deletes a file: the profile is copied to a
backup folder before it is changed.
"""
import ctypes
import datetime
import json
import os
import re
import shutil
import string
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
VENDOR = CODE_DIR / 'vendor'
WORK = CODE_DIR / 'work'
SETTINGS = WORK / 'appenv.json'
GAME_NAME = 'Anno 117 - Pax Romana'
GAME_MARKER = 'maindata/config.rda'
# The package gate measures the longest installed path with this prefix.  It has exactly the length of the
# developer's mods folder, so the gate result does not depend on the user name of the PC (rule 1: the seed alone
# decides).  The real folder is checked separately when installing (see check_install_path).
REFERENCE_MODS_PREFIX = 'C:/Profiles/Example/Docs/Anno 117 - Pax Romana/mods/'
MAX_PATH = 259

_done = False


def long_path(p):
    """R2: output folders (maps, pools, island exports) with the Windows extended-length prefix.  A finished island
    mod has relative paths of ~145-170 characters (materialmaps below _gamedata); below a package folder in
    Downloads / Documents that passes MAX_PATH, and Windows without LongPathsEnabled (the default) then refuses to
    copy (WinError 206).  Every path built below a prefixed root keeps the prefix, so copy / zip / checks work."""
    p = Path(p)
    if os.name != 'nt' or str(p).startswith('\\\\?\\'):
        return p
    return Path('\\\\?\\' + str(p.resolve()))


def tamper_skeleton(name):
    """R2: TAMPER map-mod skeleton folder, completed by the first start (prepare_data.tamper_skeleton)."""
    return str(long_path(WORK / 'tamper' / 'skeleton') / name)


def setup():
    """Put the bundled helpers in front of sys.path (idempotent).  A developer checkout may still carry
    ``work/python-packages`` (scipy/moderngl for an interpreter without them); it is used when present."""
    global _done
    if _done:
        return
    paths = [VENDOR / 'new-island-generator', VENDOR / 'tamper-source/Anno-117-Map-Editor-main']
    extra = WORK / 'python-packages'
    if extra.is_dir():
        paths.insert(0, extra)
    for p in reversed(paths):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    _done = True


# ------------------------------------------------------------------ settings
def load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_settings(**kw):
    s = load_settings()
    s.update({k: (str(v) if isinstance(v, Path) else v) for k, v in kw.items()})
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass
    return s


# ------------------------------------------------------------------ registry helpers
def _reg_values(root_name, path, names, views=(0,)):
    """Values of a registry key (several views: 0 = default, 0x100 = 64 bit, 0x200 = 32 bit)."""
    out = []
    try:
        import winreg
    except ImportError:
        return out
    root = getattr(winreg, root_name)
    for view in views:
        try:
            with winreg.OpenKey(root, path, 0, winreg.KEY_READ | view) as k:
                for n in names:
                    try:
                        out.append(winreg.QueryValueEx(k, n)[0])
                    except OSError:
                        pass
        except OSError:
            pass
    return out


def _reg_subkeys(root_name, path, views=(0,)):
    out = []
    try:
        import winreg
    except ImportError:
        return out
    root = getattr(winreg, root_name)
    for view in views:
        try:
            with winreg.OpenKey(root, path, 0, winreg.KEY_READ | view) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    out.append(path + '\\' + winreg.EnumKey(k, i))
        except OSError:
            pass
    return out


def _drives():
    try:
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return ['%s:/' % c for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1]
    except (AttributeError, OSError):
        return ['C:/']


# ------------------------------------------------------------------ game folder
def is_game_dir(p):
    try:
        return bool(p) and (Path(p) / GAME_MARKER).is_file()
    except OSError:
        return False


def _ubisoft_candidates():
    c = []
    both = (0x100, 0x200)
    for key in _reg_subkeys('HKEY_LOCAL_MACHINE', r'SOFTWARE\Ubisoft\Launcher\Installs', both):
        c += [Path(v) for v in _reg_values('HKEY_LOCAL_MACHINE', key, ['InstallDir'], both)]
    for key in _reg_subkeys('HKEY_LOCAL_MACHINE', r'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall', both):
        if 'uplay install' in key.lower():
            names = _reg_values('HKEY_LOCAL_MACHINE', key, ['DisplayName'], both)
            if any('anno 117' in str(n).lower() for n in names):
                c += [Path(v) for v in _reg_values('HKEY_LOCAL_MACHINE', key, ['InstallLocation'], both)]
    games = []
    for v in _reg_values('HKEY_LOCAL_MACHINE', r'SOFTWARE\Ubisoft\Launcher', ['InstallDir'], both):
        games.append(Path(v) / 'games')
    # launcher setting "game_installation_path" (default library of Ubisoft Connect)
    yaml = Path(os.environ.get('LOCALAPPDATA', '')) / 'Ubisoft Game Launcher' / 'settings.yaml'
    try:
        for line in yaml.read_text(encoding='utf-8', errors='replace').splitlines():
            if 'game_installation_path' in line and ':' in line:
                games.append(Path(line.split(':', 1)[1].strip().strip('"\'')))
    except OSError:
        pass
    c += [g / GAME_NAME for g in games]
    return c


def steam_libraries():
    libs = []
    both = (0x100, 0x200)
    roots = [Path(v) for v in _reg_values('HKEY_CURRENT_USER', r'Software\Valve\Steam', ['SteamPath'])]
    roots += [Path(v) for v in _reg_values('HKEY_LOCAL_MACHINE', r'SOFTWARE\Valve\Steam', ['InstallPath'], both)]
    for steam in roots:
        libs.append(steam)
        try:
            vdf = (steam / 'steamapps/libraryfolders.vdf').read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for m in re.finditer(r'"path"\s+"([^"]+)"', vdf):
            libs.append(Path(m.group(1).replace('\\\\', '\\')))
    return libs


def _common_candidates():
    c = []
    for d in _drives():
        for rel in ('Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games', 'Program Files/Ubisoft/Ubisoft Game Launcher/games',
                    'Ubisoft/Ubisoft Game Launcher/games', 'Ubisoft Game Launcher/games', 'Ubisoft/games', 'Games/Ubisoft',
                    'Games', 'Program Files (x86)/Steam/steamapps/common', 'Program Files/Steam/steamapps/common',
                    'SteamLibrary/steamapps/common', 'Steam/steamapps/common', 'Games/Steam/steamapps/common',
                    'Games/SteamLibrary/steamapps/common'):
            c.append(Path(d) / rel / GAME_NAME)
    return c


def game_dir_candidates():
    if os.environ.get('ANNO117_GAME_DIR'):
        yield 'ANNO117_GAME_DIR', Path(os.environ['ANNO117_GAME_DIR'])
    if load_settings().get('game_dir'):
        yield 'work/appenv.json', Path(load_settings()['game_dir'])
    for p in _ubisoft_candidates():
        yield 'Ubisoft Connect', p
    for lib in steam_libraries():
        yield 'Steam', lib / 'steamapps/common' / GAME_NAME
    for p in _common_candidates():
        yield 'Standardpfad', p


def find_game_dir(remember=True):
    """Install folder of Anno 117 (recognised by maindata/config.rda) or None."""
    seen = set()
    for source, p in game_dir_candidates():
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        if is_game_dir(p):
            if remember and source != 'work/appenv.json':
                save_settings(game_dir=str(p), game_dir_source=source)
            return Path(p)
    return None


def set_game_dir(p):
    """Explicit choice (GUI dialog / --game-dir).  Accepts the game folder or its maindata folder."""
    p = Path(p)
    if p.name.lower() == 'maindata':
        p = p.parent
    if not is_game_dir(p):
        raise ValueError('Kein Anno-117-Spielordner (maindata/config.rda fehlt): %s' % p)
    save_settings(game_dir=str(p), game_dir_source='manual')
    return p


def maindata():
    """maindata folder of the game.  If the game is not found, a placeholder path is returned that does not
    exist - prepare_data.py and the GUI report this clearly before any archive is opened."""
    g = find_game_dir()
    return (g if g else Path('Anno 117 nicht gefunden - Spielordner waehlen')) / 'maindata'


# ------------------------------------------------------------------ documents / mods folder
def documents_dirs():
    out = []
    try:                                                         # real "Documents" (also OneDrive redirect)
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
            out.append(Path(buf.value))
    except (AttributeError, OSError):
        pass
    out += [Path(os.path.expandvars(v)) for v in _reg_values(
        'HKEY_CURRENT_USER', r'Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders', ['Personal'])]
    home = Path(os.environ.get('USERPROFILE', str(Path.home())))
    out += [home / 'Documents', home / 'Dokumente', home / 'OneDrive/Documents', home / 'OneDrive/Dokumente']
    return out


def find_mods_dir():
    """<Documents>/Anno 117 - Pax Romana/mods (the folder exists once the game has been started)."""
    if load_settings().get('mods_dir') and Path(load_settings()['mods_dir']).parent.is_dir():
        return Path(load_settings()['mods_dir'])
    for doc in documents_dirs():
        if (doc / GAME_NAME).is_dir():
            return doc / GAME_NAME / 'mods'
    return None


def check_install_path(mod_dir, mods_dir):
    """Longest path a mod folder gets below the real mods folder (Windows limit 259 characters)."""
    mod_dir, mods_dir = Path(mod_dir), Path(mods_dir)
    longest = max((len(str(mods_dir / mod_dir.name / p.relative_to(mod_dir))) for p in mod_dir.rglob('*')), default=0)
    return dict(longest=longest, ok=longest <= MAX_PATH)


# ------------------------------------------------------------------ mod profile
def mod_id(mod_dir):
    info = json.loads((Path(mod_dir) / 'modinfo.json').read_text(encoding='utf-8-sig'))
    return info.get('ModID') or info.get('ModId') or info.get('modid')


def active_profile(mods_dir):
    """Name of the profile the game loads (mods/profile.txt: 'ActiveProfile <name>'), '' if none."""
    try:
        text = (Path(mods_dir) / 'profile.txt').read_text(encoding='utf-8-sig', errors='replace')
    except OSError:
        return ''
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('ActiveProfile'):
            return s[len('ActiveProfile'):].strip()
    return ''


def _line_id(line):
    """('enabled'|'disabled'|None, id) of a profile line; '# id' = disabled, '## ...' = comment."""
    s = line.strip()
    if not s or s.startswith('##') or s.startswith('DisplayName'):
        return None, None
    state = 'enabled'
    if s.startswith('#'):
        state, s = 'disabled', s[1:].strip()
    tok = s.split('#', 1)[0].strip()
    return (state, tok) if tok and ' ' not in tok else (None, None)


def _backup(path, backup_root):
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    root = Path(backup_root)
    root.mkdir(parents=True, exist_ok=True)
    dst = root / ('%s %s' % (path.name, stamp))
    n = 1
    while dst.exists():
        dst = root / ('%s %s-%d' % (path.name, stamp, n))
        n += 1
    shutil.copy2(str(path), str(dst))
    return dst


def _write(path, text):
    tmp = path.with_name(path.name + '.tmp-inselgenerator')
    tmp.write_text(text, encoding='utf-8')
    os.replace(str(tmp), str(path))


def activate_mod(mods_dir, mid, backup_root, set_profile_if_none=False):
    """Enable ModID ``mid`` in the active mod profile of the game.

    the tester's stumbling block: a profile with '# EnableNewMods' loads new mods only after they are enabled by hand.
    Here the line '# <id>' becomes '<id>', a missing id is appended.  The profile file is copied to
    ``backup_root`` first.  Without an active profile the game starts without mods; then the profile 'default'
    is only selected if ``set_profile_if_none`` (the GUI asks).  Returns a report dict."""
    mods_dir = Path(mods_dir)
    rep = dict(mod_id=mid, profile=active_profile(mods_dir), changed=False, backup=None)
    if not rep['profile']:
        if not set_profile_if_none:
            rep['status'] = 'no-active-profile'
            return rep
        pf = mods_dir / 'profile.txt'
        old = pf.read_text(encoding='utf-8-sig', errors='replace') if pf.is_file() else ''
        if pf.is_file():
            rep['backup_profile_txt'] = str(_backup(pf, backup_root))
        lines = [l for l in old.splitlines() if not l.strip().startswith('ActiveProfile')]
        _write(pf, '\n'.join(lines + ['ActiveProfile default']) + '\n')
        rep['profile'] = 'default'
        rep['profile_selected'] = True
    prof = mods_dir / 'profiles' / (rep['profile'] + '.txt')
    rep['profile_file'] = str(prof)
    if not prof.is_file():
        prof.parent.mkdir(parents=True, exist_ok=True)
        _write(prof, '## created by Anno 117 Inselgenerator\nEnableNewMods\n%s\n' % mid)
        rep.update(changed=True, status='created')
        return rep
    text = prof.read_text(encoding='utf-8-sig', errors='replace')
    lines = text.splitlines()
    found = False
    for i, line in enumerate(lines):
        state, tok = _line_id(line)
        if tok == mid:
            found = True
            if state == 'disabled':
                lines[i] = mid
                rep['changed'] = True
    if not found:
        lines.append(mid)
        rep['changed'] = True
    rep['enable_new_mods'] = any(l.strip() == 'EnableNewMods' for l in lines)
    if rep['changed']:
        rep['backup'] = str(_backup(prof, backup_root))
        _write(prof, '\n'.join(lines) + '\n')
    rep['status'] = 'enabled' if rep['changed'] else 'already-enabled'
    return rep


def deactivate_mod(mods_dir, mid, backup_root):
    """Counterpart for uninstalling: '<id>' -> '# <id>' in the active profile (backup first)."""
    mods_dir = Path(mods_dir)
    name = active_profile(mods_dir)
    prof = mods_dir / 'profiles' / (name + '.txt')
    if not name or not prof.is_file():
        return dict(mod_id=mid, changed=False, status='no-active-profile')
    lines = prof.read_text(encoding='utf-8-sig', errors='replace').splitlines()
    changed = False
    for i, line in enumerate(lines):
        state, tok = _line_id(line)
        if tok == mid and state == 'enabled':
            lines[i] = '# ' + mid
            changed = True
    rep = dict(mod_id=mid, profile=name, changed=changed, status='disabled' if changed else 'not-enabled')
    if changed:
        rep['backup'] = str(_backup(prof, backup_root))
        _write(prof, '\n'.join(lines) + '\n')
    return rep


# ------------------------------------------------------------------ status
def status():
    g = find_game_dir()
    m = find_mods_dir()
    return dict(code_dir=str(CODE_DIR), game_dir=str(g) if g else None, mods_dir=str(m) if m else None,
                active_profile=active_profile(m) if m else None, frozen=bool(getattr(sys, 'frozen', False)),
                python=sys.version.split()[0])


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--game-dir':
        print(set_game_dir(sys.argv[2]))
    print(json.dumps(status(), indent=2, ensure_ascii=False))
