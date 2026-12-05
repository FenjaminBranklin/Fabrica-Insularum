"""R8 QOL: installed generator mods - list, enable in the active mod profile, one-click uninstall.

Rules: nothing is deleted.  Uninstall MOVES the mod folder to <backup_root>/uninstalled/<name> <time>; every change of a
profile file copies it to <backup_root>/profiles first.  Profile format of the game (also used by appenv in the release):
mods/profile.txt 'ActiveProfile <name>' -> mods/profiles/<name>.txt, one ModID per line, '# <id>' = disabled.
"""
import datetime
import json
import os
import shutil
from pathlib import Path

GEN_MARKERS = ('generator', 'igkarte', 'gen-debug')       # ModIDs / folders written by the generator tools


def _stamp():
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def mod_info(mod_dir):
    try:
        return json.loads((Path(mod_dir)/'modinfo.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def mod_id(mod_dir):
    info = mod_info(mod_dir) or {}
    return info.get('ModID') or info.get('ModId') or info.get('modid')


def active_profile(mods_dir):
    try:
        text = (Path(mods_dir)/'profile.txt').read_text(encoding='utf-8-sig', errors='replace')
    except OSError:
        return ''
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('ActiveProfile'):
            return s[len('ActiveProfile'):].strip()
    return ''


def _line_id(line):
    s = line.strip()
    if not s or s.startswith('##') or s.startswith('DisplayName'):
        return None, None
    state = 'enabled'
    if s.startswith('#'):
        state, s = 'disabled', s[1:].strip()
    tok = s.split('#', 1)[0].strip()
    return (state, tok) if tok and ' ' not in tok else (None, None)


def _backup(path, backup_root):
    root = Path(backup_root)
    root.mkdir(parents=True, exist_ok=True)
    dst = root/f'{path.name} {_stamp()}'
    n = 1
    while dst.exists():
        dst = root/f'{path.name} {_stamp()}-{n}'
        n += 1
    shutil.copy2(str(path), str(dst))
    return dst


def _write(path, text):
    tmp = path.with_name(path.name+'.tmp-inselgenerator')
    tmp.write_text(text, encoding='utf-8')
    os.replace(str(tmp), str(path))


def profile_states(mods_dir):
    """(profile name, {ModID: 'enabled'|'disabled'}, EnableNewMods active)."""
    name = active_profile(mods_dir)
    states, new = {}, False
    if name:
        try:
            for line in (Path(mods_dir)/'profiles'/(name+'.txt')).read_text(encoding='utf-8-sig', errors='replace').splitlines():
                if line.strip() == 'EnableNewMods':
                    new = True
                st, tok = _line_id(line)
                if tok and tok != 'EnableNewMods':
                    states[tok] = st
        except OSError:
            pass
    return name, states, new


def is_generator_mod(folder, mid):
    s = (folder+' '+(mid or '')).lower()
    return any(m in s for m in GEN_MARKERS) and 'sinus viridis' not in s


def list_mods(mods_dir):
    """Generator mods in the mods folder: dicts (folder, path, mod_id, kind, version, state, files)."""
    mods_dir = Path(mods_dir)
    prof, states, new = profile_states(mods_dir)
    out = []
    if not mods_dir.is_dir():
        return prof, out
    for d in sorted(mods_dir.iterdir()):
        if not d.is_dir() or d.name.startswith('.'):
            continue
        info = mod_info(d)
        if info is None:
            continue
        mid = info.get('ModID') or ''
        if not is_generator_mod(d.name, mid):
            continue
        kind = 'map' if d.name.startswith('[Map]') else 'island' if d.name.startswith('[Island]') else 'other'
        if 'debug' in mid:
            kind = 'debug'
        st = states.get(mid) or ('new' if new else 'absent')
        if not prof:
            st = 'no-profile'
        req = (info.get('Dependencies') or {}).get('Require') or []
        out.append(dict(folder=d.name, path=str(d), mod_id=mid, kind=kind, version=info.get('Version', ''), state=st,
                        require=req))
    return prof, out


def activate_mod(mods_dir, mid, backup_root):
    """Enable ModID in the active profile ('# id' -> 'id', missing id appended); profile copied first."""
    mods_dir = Path(mods_dir)
    rep = dict(mod_id=mid, profile=active_profile(mods_dir), changed=False, backup=None)
    if not rep['profile']:
        rep['status'] = 'no-active-profile'
        return rep
    prof = mods_dir/'profiles'/(rep['profile']+'.txt')
    if not prof.is_file():
        prof.parent.mkdir(parents=True, exist_ok=True)
        _write(prof, '## created by Anno 117 Inselgenerator\nEnableNewMods\n%s\n' % mid)
        rep.update(changed=True, status='created')
        return rep
    lines = prof.read_text(encoding='utf-8-sig', errors='replace').splitlines()
    found = False
    for i, line in enumerate(lines):
        st, tok = _line_id(line)
        if tok == mid:
            found = True
            if st == 'disabled':
                lines[i] = mid
                rep['changed'] = True
    if not found:
        lines.append(mid)
        rep['changed'] = True
    if rep['changed']:
        rep['backup'] = str(_backup(prof, Path(backup_root)/'profiles'))
        _write(prof, '\n'.join(lines)+'\n')
    rep['status'] = 'enabled' if rep['changed'] else 'already-enabled'
    return rep


OWN_PROFILE = 'inselgenerator'          # R1 release: own mod profile mods/profiles/inselgenerator.txt
PROFILE_TXT_HEAD = ('## Change the value after "ActiveProfile " to configure which mod profile will be loaded by the game on startup.\n'
                    '## Example: "ActiveProfile default" will cause the game to read the profile located at "/profiles/default.txt"\n'
                    '## Not specifying the active profile or leaving the value empty will start the game without any mods.\n')
_PREV = '## previous ActiveProfile:'


def _set_active_profile(mods_dir, name, backup_root):
    """mods/profile.txt -> 'ActiveProfile <name>' (copied first; other lines kept).  Returns the backup path or None."""
    pf = Path(mods_dir)/'profile.txt'
    old = pf.read_text(encoding='utf-8-sig', errors='replace') if pf.is_file() else PROFILE_TXT_HEAD
    backup = str(_backup(pf, Path(backup_root)/'profiles')) if pf.is_file() else None
    lines = [l for l in old.splitlines() if not l.strip().startswith('ActiveProfile')]
    _write(pf, '\n'.join(lines+['ActiveProfile '+name])+'\n')
    return backup


def use_own_profile(mods_dir, mid, backup_root):
    """R1 one-click install: enable ModID in the generator's OWN profile 'inselgenerator' and make it the active one.

    The profile is created on first use ('# EnableNewMods': only the listed mods load, so other installed mods cannot
    interfere with the generated island); the profile active before is remembered in its header and can be restored
    with restore_previous_profile() or in the game's mod menu.  Every changed file is copied to backup_root/profiles
    first; nothing is deleted."""
    mods_dir = Path(mods_dir)
    prev = active_profile(mods_dir)
    prof = mods_dir/'profiles'/(OWN_PROFILE+'.txt')
    rep = dict(mod_id=mid, profile=OWN_PROFILE, profile_file=str(prof), changed=False, backup=None, own=True,
               previous=prev if prev != OWN_PROFILE else None)
    if not prof.is_file():
        prof.parent.mkdir(parents=True, exist_ok=True)
        _write(prof, '## created by Anno 117 Inselgenerator (own mod profile for generated islands)\n'
                     '%s %s\n# EnableNewMods\nDisplayName Inselgenerator\n\n%s\n' % (_PREV, prev or '-', mid))
        rep.update(changed=True, status='created')
    else:
        lines = prof.read_text(encoding='utf-8-sig', errors='replace').splitlines()
        found = False
        for i, line in enumerate(lines):
            st, tok = _line_id(line)
            if tok == mid:
                found = True
                if st == 'disabled':
                    lines[i] = mid
                    rep['changed'] = True
        if not found:
            lines.append(mid)
            rep['changed'] = True
        if prev and prev != OWN_PROFILE:          # remember the profile the player came from (latest one)
            lines = [l for l in lines if not l.startswith(_PREV)]
            lines.insert(1 if lines and lines[0].startswith('##') else 0, '%s %s' % (_PREV, prev))
            rep['changed'] = True
        if rep['changed']:
            rep['backup'] = str(_backup(prof, Path(backup_root)/'profiles'))
            _write(prof, '\n'.join(lines)+'\n')
        rep['status'] = 'enabled' if rep['changed'] else 'already-enabled'
    rep['switched'] = prev != OWN_PROFILE
    if rep['switched']:
        rep['backup_profile_txt'] = _set_active_profile(mods_dir, OWN_PROFILE, backup_root)
    return rep


def previous_profile(mods_dir):
    """Profile that was active before the own profile was selected ('' if unknown)."""
    try:
        for line in (Path(mods_dir)/'profiles'/(OWN_PROFILE+'.txt')).read_text(encoding='utf-8-sig', errors='replace').splitlines():
            if line.startswith(_PREV):
                v = line[len(_PREV):].strip()
                return '' if v == '-' else v
    except OSError:
        pass
    return ''


def restore_previous_profile(mods_dir, backup_root):
    """Switch mods/profile.txt back to the profile active before the own profile (copy first)."""
    prev = previous_profile(mods_dir)
    if active_profile(mods_dir) != OWN_PROFILE:
        return dict(status='not-own-profile', profile=active_profile(mods_dir))
    if not prev:
        return dict(status='no-previous-profile', profile=OWN_PROFILE)
    return dict(status='restored', profile=prev, backup=_set_active_profile(mods_dir, prev, backup_root))


def deactivate_mod(mods_dir, mid, backup_root):
    """'id' -> '# id' in the active profile (profile copied first).  A missing id is added as '# id' when the profile
    has EnableNewMods (otherwise the game would enable it again)."""
    mods_dir = Path(mods_dir)
    rep = dict(mod_id=mid, profile=active_profile(mods_dir), changed=False, backup=None)
    prof = mods_dir/'profiles'/(rep['profile']+'.txt') if rep['profile'] else None
    if prof is None or not prof.is_file():
        rep['status'] = 'no-active-profile'
        return rep
    lines = prof.read_text(encoding='utf-8-sig', errors='replace').splitlines()
    found = False
    for i, line in enumerate(lines):
        st, tok = _line_id(line)
        if tok == mid:
            found = True
            if st == 'enabled':
                lines[i] = '# '+mid
                rep['changed'] = True
    if not found and any(l.strip() == 'EnableNewMods' for l in lines):
        lines.append('# '+mid)
        rep['changed'] = True
    if rep['changed']:
        rep['backup'] = str(_backup(prof, Path(backup_root)/'profiles'))
        _write(prof, '\n'.join(lines)+'\n')
    rep['status'] = 'disabled' if rep['changed'] else 'already-disabled'
    return rep


def uninstall(mod_dir, mods_dir, backup_root, log=None):
    """Move the mod folder out of the mods folder (never delete) and disable it in the active profile."""
    src = Path(mod_dir)
    if not (src/'modinfo.json').is_file():
        raise RuntimeError('no mod folder (modinfo.json missing): %s' % src)
    if Path(mods_dir).resolve() not in src.resolve().parents:
        raise RuntimeError('not inside the mods folder: %s' % src)
    mid = mod_id(src)
    root = Path(backup_root)/'uninstalled'
    root.mkdir(parents=True, exist_ok=True)
    dst = root/f'{src.name} {_stamp()}'
    n = 1
    while dst.exists():
        dst = root/f'{src.name} {_stamp()}-{n}'
        n += 1
    shutil.move(str(src), str(dst))
    prof = deactivate_mod(mods_dir, mid, backup_root) if mid else dict(status='no-mod-id')
    entry = dict(time=_stamp(), action='uninstall', mod_id=mid, source=str(src), moved_to=str(dst), profile=prof)
    if log is not None:
        with open(log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False)+'\n')
    return entry
