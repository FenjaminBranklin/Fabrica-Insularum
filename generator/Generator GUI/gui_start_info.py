"""R2b (0.12.1, directive d10b844): plain facts for the start page - what a click really does and how long it takes,
what is in the game right now, whether Anno is running, and a Windows notification when a long job is done.

Time estimate: measured minutes per PASSED island on the development PC (release R2 table, incl. rejected
candidates, 2 builds in parallel) x the speed of THIS PC, measured by its own first start (prepare_data writes the
seconds into work/prepared.json; the development PC needed REF_FIRST_START s).  Shown as 'about', rounded.
"""
import ctypes
import json
import os
import re
import subprocess
from ctypes import wintypes
from pathlib import Path

from gui_i18n import T

# minutes per passed island incl. rejected candidates (R2 test table: S 205-267 s + 3 rejects up to 935 s, M 265 s,
# L 646 s, XL 886 s + reject 1038 s, VS 1784 s, VM 1082 s + reject 2471 s; whole 24-island map measured ~5 h)
CLASS_MIN = dict(S=7, M=9, L=18, XL=24, VS=38, VM=30)      # pool run R2: ~8 passed islands in ~65 min
REF_FIRST_START = 195.            # s, first start of the development PC (03.12., fresh folder, idle)
MAP_MIX = dict(S=5, M=6, L=3, XL=4)        # a typical new map (16-23 places); volcano DLC: + VS 2, VM 2
CLASS_NAMES = {'XL': ('XL', 'XL'), 'L': ('L', 'L'), 'M': ('M', 'M'), 'S': ('S', 'S'), 'VS': ('VS', 'VS'),
               'VM': ('VM', 'VM')}
NO_WINDOW = 0x08000000


def speed_factor():
    """>1 = this PC is slower than the development PC (from its own first start), clamped to 0.7..3."""
    try:
        import prepare_data
        rep = json.loads(Path(prepare_data.STAMP).read_text(encoding='utf-8'))
        sec = float(rep.get('seconds') or 0)
    except Exception:                                            # noqa: BLE001
        return 1.
    if sec < 60 or int(rep.get('extracted') or 0) < 1000:       # a repeated / partial first start says nothing
        return 1.
    return max(.7, min(3., sec / REF_FIRST_START))


def minutes(mix, jobs):
    par = max(1, min(int(jobs or 2), 3))
    return sum(CLASS_MIN.get(c, 30) * n for c, n in mix.items()) / float(par) * speed_factor()


def fmt_duration(m):
    if m < 90:
        m = max(5, int(round(m / 5.)) * 5)
        return T('ca. %d Minuten', 'about %d minutes') % m
    h = round(m / 30.) / 2.
    txt = ('%g' % h)
    return T('ca. %s Stunden', 'about %s hours') % (txt.replace('.', ',') if T('de', 'en') == 'de' else txt)


def mix_text(mix, order=('XL', 'L', 'M', 'S')):
    parts = ['%d %s' % (mix[c], c) for c in order if mix.get(c)]
    if len(parts) > 1:
        return ', '.join(parts[:-1]) + T(' und ', ' and ') + parts[-1]
    return parts[0] if parts else ''


def pool_sentence(mix, jobs):
    base = mix_text(mix)
    vol = ['+%d %s' % (mix[c], c) for c in ('VS', 'VM') if mix.get(c)]
    txt = T('Baut %s', 'Builds %s') % base
    if vol:
        txt += T(' (%s mit Vulkan-DLC)', ' (%s with the volcano DLC)') % ', '.join(vol)
    txt += T(' - %s auf diesem PC - und installiert sie als Mod. Jede neue Partie nutzt sie zusätzlich zu den '
             'Original-Inseln.', ' - %s on this PC - and installs them as a mod. Every new game uses them in addition '
                                 'to the original islands.') % fmt_duration(minutes(mix, jobs))
    return txt


def map_sentence(dlc, jobs):
    mix = dict(MAP_MIX)
    if dlc:
        mix.update(VS=2, VM=2)
    n = sum(mix.values())
    return T('Baut eine ganze neue Karte mit bis zu %d neuen Inseln%s - %s auf diesem PC, schon vorbereitete Inseln '
             'gehen schneller - und installiert sie als Mod. Neue Partie mit dieser Karte starten.',
             'Builds a whole new map with up to %d new islands%s - %s on this PC, islands prepared earlier are '
             'faster - and installs it as a mod. Start a new game with this map.') % (
        n, T(' (mit Vulkan-DLC; die große Hauptinsel bleibt original)', ' (with the volcano DLC; the large main '
                                                                         'island stays original)') if dlc else '',
        fmt_duration(minutes(mix, jobs)))


def reset_sentence():
    return T('Entfernen: schaltet die neuen Inseln im Spiel ab und stellt dein vorheriges Mod-Profil wieder her. Es wird '
             'nichts gelöscht.', 'Remove: switches the new islands off in the game and restores your previous mod '
                                 'profile. Nothing is deleted.')


# ------------------------------------------------------------------ what is in the game right now
POOL_RX = re.compile(r'Inselgenerator Pool \d+-(.+)$')
ONE_RX = re.compile(r'Inselgenerator (XL|L|M|S|VS|VM)-\d+')
TOKEN_RX = re.compile(r'(XL|VS|VM|L|M|S)(\d+)')


def in_game(mods_dir):
    """(islands by class, maps) of the generator mods that are switched on in the active mod profile."""
    import gui_mods
    counts, maps = {}, 0
    try:
        prof, mods = gui_mods.list_mods(mods_dir)
    except Exception:                                            # noqa: BLE001
        return counts, maps
    for m in mods:
        if m.get('state') not in ('enabled', 'new'):
            continue
        name = m.get('folder', '')
        if m.get('kind') == 'map':
            maps += 1
            continue
        pm = POOL_RX.search(name)
        if pm:
            for c, n in TOKEN_RX.findall(pm.group(1)):
                counts[c] = counts.get(c, 0) + int(n)
            continue
        om = ONE_RX.search(name)
        if om:
            counts[om.group(1)] = counts.get(om.group(1), 0) + 1
    return counts, maps


def in_game_text(mods_dir):
    counts, maps = in_game(mods_dir)
    n = sum(counts.values())
    if not n and not maps:
        return T('In deinem Spiel: noch keine generierten Inseln.', 'In your game: no generated islands yet.')
    txt = T('In deinem Spiel: %d generierte Inseln', 'In your game: %d generated islands') % n
    if n:
        txt += ' (' + ', '.join('%d %s' % (counts[c], c) for c in ('XL', 'L', 'M', 'S', 'VM', 'VS') if counts.get(c)) + ')'
    if maps:
        txt += T(' + %d neue Karte(n)', ' + %d new map(s)') % maps
    return txt


# ------------------------------------------------------------------ Anno running?
class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD),
                ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_wchar * 260)]


def anno_running():
    """True when Anno117.exe / Anno117_plus.exe runs (process list, no window, no admin rights)."""
    if os.name != 'nt':
        return False
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return False
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.szExeFile.lower().startswith('anno117'):
                return True
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return False


# ------------------------------------------------------------------ finished: notification
TOAST = r"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$x = $t.GetElementsByTagName('text')
$x.Item(0).AppendChild($t.CreateTextNode($env:IG_TITLE)) > $null
$x.Item(1).AppendChild($t.CreateTextNode($env:IG_TEXT)) > $null
$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($t))
"""


def notify(root, title, text):
    """Windows notification (toast through Windows PowerShell, no window) + flashing taskbar button."""
    try:
        class FLASHWINFO(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.UINT), ('hwnd', wintypes.HWND), ('dwFlags', wintypes.DWORD),
                        ('uCount', wintypes.UINT), ('dwTimeout', wintypes.DWORD)]
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        fi = FLASHWINFO(ctypes.sizeof(FLASHWINFO), hwnd, 0x3 | 0xC, 0, 0)      # FLASHW_ALL | FLASHW_TIMERNOFG
        ctypes.windll.user32.FlashWindowEx(ctypes.byref(fi))
    except Exception:                                            # noqa: BLE001
        pass
    try:
        env = dict(os.environ, IG_TITLE=title, IG_TEXT=text)
        subprocess.Popen(['powershell', '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-Command', TOAST],
                         env=env, creationflags=NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False
