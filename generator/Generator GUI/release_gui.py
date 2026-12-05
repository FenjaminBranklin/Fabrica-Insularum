"""Release additions to the generator GUI (generator_gui.py stays as in the working folder; the sync appends
a few module-level replacements that call into this file).

* finds the code folder of the release (generator/ next to the EXE) - no "choose working folder" dialog;
* the EXE is its own Python: pipeline scripts run through the same EXE (launcher dispatch), no Python install;
* first start: prepares the original data from the local game (prepare_data.py) with progress in the window;
  without a detected game the user picks the folder once;
* installing a mod also enables it in the active mod profile (backup of the profile first) and checks the
  Windows path limit of the real mods folder (the GUI itself shows the profile result since R8);
* all texts German/English through gui_i18n.T (R12).
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import appenv
from gui_i18n import T

FROZEN = bool(getattr(sys, 'frozen', False))
NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def make_find_ws(orig):
    def find_ws(settings):
        if (appenv.CODE_DIR / 'generator_v3.py').is_file():
            return appenv.CODE_DIR
        return orig(settings)
    return find_ws


def make_find_python(orig):
    def find_python(settings, ws):
        if FROZEN:
            return Path(sys.executable)          # Inselgenerator.exe runs '<script>.py' and '-c' itself
        return orig(settings, ws)
    return find_python


def make_install_mod(orig):
    def install_mod(src_mod, mods_dir, backup_root, log=None):
        lim = appenv.check_install_path(src_mod, mods_dir)
        if not lim['ok']:
            raise RuntimeError(T('Pfad im Mod-Ordner zu lang (%d > %d Zeichen): %s',
                                 'Path in the mods folder too long (%d > %d characters): %s') % (lim['longest'], appenv.MAX_PATH, mods_dir))
        entry = orig(src_mod, mods_dir, backup_root, log)
        # R1: the mod profile is set by the GUI (gui_tabs.install_many) - own profile 'inselgenerator' (default) or
        # the active profile (gui_mods.activate_mod); one place for both, so the release never enables it twice.
        entry['longest_path'] = lim['longest']
        return entry
    return install_mod


def profile_text(p):
    st = p.get('status')
    if st in ('enabled', 'created'):
        return T('Im aktiven Mod-Profil "%s" aktiviert (Sicherung: %s).', 'Enabled in the active mod profile "%s" (backup: %s).') % (
            p.get('profile'), p.get('backup') or '-')
    if st == 'already-enabled':
        return T('Im aktiven Mod-Profil "%s" bereits aktiv.', 'Already enabled in the active mod profile "%s".') % p.get('profile')
    if st == 'no-active-profile':
        return T('Kein aktives Mod-Profil (mods/profile.txt): das Spiel startet dann ohne Mods. '
                 'Im Spiel unter Mods ein Profil waehlen und die Mod aktivieren.',
                 'No active mod profile (mods/profile.txt): the game then starts without mods. '
                 'Choose a profile under Mods in the game and enable the mod.')
    return T('Mod-Profil nicht geaendert: %s', 'Mod profile not changed: %s') % p.get('error', st)


# R2 (0.12.0): the first start reads the map templates + asset list itself (prepare_data.tamper_data); the release
# tamper_bridge points at work/tamper.  The map export still needs FileDBReader (TAMPER's .a7tinfo <-> XML tool).
TAMPER_EXTRACTED = appenv.CODE_DIR / 'work' / 'tamper' / 'extracted'
CLASS_DATA = {  # class -> data the generator reads below generator/work (first start: prepare_data / derive_og)
    'L': ['r3/og-sizes.json', 'r3/decoded', 'r3/tpl.json'], 'M': ['r3/og-sizes.json', 'r3/decoded', 'r3/tpl.json'],
    'S': ['r3/og-sizes.json', 'r3/decoded', 'r3/tpl.json'],
    'VM': ['r4/og-vulkan.json', 'r4a/decoded', 'r4/rockmap.json'],
    'VS': ['r4/og-vulkan.json', 'r4a/decoded', 'r4/rockmap.json'],
}
os.environ.setdefault('KARTE_K_OG', '1')      # R2: a DLC map keeps the OG continent (no generated K in 0.12.0)


def filedb_reader():
    """FileDBReader.exe as TAMPER finds it (C:/tools, TAMPER settings fdb_path, PATH) or None."""
    import shutil
    cands = [Path(r'C:/tools/FileDBReader.exe'), appenv.CODE_DIR / 'tools' / 'FileDBReader.exe']
    try:
        s = json.loads((Path(os.environ.get('APPDATA', str(Path.home()))) / 'Anno117MapEditor' / 'settings.json')
                       .read_text(encoding='utf-8'))
        if s.get('fdb_path'):
            cands.insert(0, Path(s['fdb_path']))
    except (OSError, ValueError):
        pass
    for c in cands:
        if c.is_file():
            return c
    w = shutil.which('FileDBReader.exe')
    return Path(w) if w else None


# R1: since N2/SM every class (XL too) is built by the A1 pipeline (konstrukt_a1 -> F3).  It reads module libraries
# cut from the OG islands and OG reference tables (file trace of an S build, source/release-r1/README.md of the
# modding project).  These are game-derived and are NOT shipped.  prepare_data (R1) extracts and decodes all pool
# islands (work/r3/decoded); from them the pipeline builds g2/k1 libraries, the b1/b3/k1/optik references and the S
# template itself.  R1b: the M1 module library and the two OG size tables (og-sizes, og-b3-sm) are measured by the
# first-start step derive_og.py.  If that step failed, the release builds XL with the generator_v3 path
# (N2_PIPELINE_OFF=1) and refuses L/M/S with a list of the missing data.
A1_DATA = ['r3/decoded', 'm1/lib/index.json', 'r3/og-sizes.json', 'b3/og-b3-sm.json']


def a1_missing():
    return ['work/' + rel for rel in A1_DATA if not (appenv.CODE_DIR / 'work' / rel).exists()]


def a1_ready():
    return not a1_missing()


if not a1_ready():
    os.environ['N2_PIPELINE_OFF'] = '1'       # inherited by gui_worker / karte_r5 (a1_class) / konstrukt_a1


def release_missing(kind, args):
    """Missing data for an R8 job in the release (empty list = can run)."""
    classes, tamper = set(), False
    if kind in ('island', 'export_island', 'batch'):
        classes.add(str(args[0]))
    elif kind == 'favexport':
        classes |= {p.split('-')[0] for p in str(args[0]).split(',') if p}
    elif kind == 'pool':
        classes |= set(x.split('=')[0] for x in str(args[args.index('--sizes') + 1]).split(',')) if '--sizes' in args else {'S', 'M', 'L', 'XL'}
    elif kind == 'karte':
        classes |= {'XL', 'L', 'M', 'S'} | ({'VM', 'VS'} if '--dlc' in args else set())   # R2: K stays OG
        tamper = True
    elif kind in ('tamper', 'testworld'):
        tamper = True
    miss = []
    if a1_ready():
        classes -= {'XL', 'L', 'M', 'S'}          # A1 pipeline data present: all Latium classes can be built
    else:
        for c in sorted(classes & {'L', 'M', 'S'}):
            miss += ['%s: %s' % (c, p) for p in a1_missing()]
    for c in sorted(classes):
        for rel in CLASS_DATA.get(c, []):
            if not (appenv.CODE_DIR / 'work' / rel).exists():
                miss.append('%s: work/%s' % (c, rel))
    if tamper and not (TAMPER_EXTRACTED / 'data/base/config/export/assets.xml').is_file():
        miss.append(T('Kartenvorlagen aus dem Spiel (Erststart wiederholen): %s',
                      'map templates from the game (repeat the first start): %s') % TAMPER_EXTRACTED)
    if tamper:
        try:
            import prepare_data
            sk = prepare_data.skeleton_ready()
        except Exception:
            sk = False
        if not sk:
            miss.append(T('Kartenvorlagen (Gelände) aus dem Spiel fehlen. Nächster Schritt: Programm neu starten '
                          '(der erste Start liest sie nach).',
                          'Map templates (terrain) from the game are missing. Next step: restart the program (the first '
                          'start reads them).'))
    if tamper and filedb_reader() is None:
        miss.append(T('Für ganze Karten fehlt das Werkzeug FileDBReader.exe (aus TAMPER/anno-mods, braucht .NET 6). '
                      'Nächster Schritt: FileDBReader nach C:/tools kopieren und erneut starten.',
                      'Whole maps need the tool FileDBReader.exe (from TAMPER / anno-mods, needs .NET 6). '
                      'Next step: copy FileDBReader to C:/tools and start again.'))
    return sorted(set(miss))


# ------------------------------------------------------------------ first start: ONE state for start page + Advanced
# R2b (0.12.1, the tester's test 02.12.): the start page showed a fixed text during the first start and kept it after the
# end, while 'Advanced' said 'ready' - two truths.  Now prepare_data's progress lines feed this one object; the start
# page and the Advanced window only display it (FirstStart.view()).  It lives on the app object and survives the
# window rebuild of a language switch (the old code reset the running process handle there).
# (stage, step, weight): steps in the order of prepare_data.prepare(); weights = seconds of the measured first
# start 03.12. (fresh folder, 195 s incl. the module library)
PREP_STAGES = [('game', 1, .3), ('extract', 1, 23.), ('decode', 2, 1.), ('pool', 3, 1.), ('pool-decode', 3, 1.),
               ('pool-cache', 4, 15.), ('pool-mat', 5, 2.), ('dlc', 6, 16.), ('dlc-decode', 6, .5), ('templates', 7, 4.),
               ('size-templates', 7, 15.), ('payload', 7, .5), ('derive-sizes', 8, 17.), ('derive-b3', 8, 3.),
               ('derive-m1', 8, 80.), ('derive-vulkan', 8, 6.), ('derive-error', 8, 0.), ('warm', 9, 10.)]
PREP_KEYS = [s for s, _, _ in PREP_STAGES]
PREP_STEPS = 9


def prep_step_text(step):
    return {1: T('Lese Originaldateien aus dem Spiel', 'Reading original files from the game'),
            2: T('Entpacke die Original-Inseln', 'Unpacking the original islands'),
            3: T('Lese Inseln aus dem Spiel', 'Reading islands from the game'),
            4: T('Bereite die Inseln vor', 'Preparing the islands'),
            5: T('Lese Materialkarten', 'Reading material maps'),
            6: T('Lese Vulkaninseln (DLC)', 'Reading volcano islands (DLC)'),
            7: T('Lese Kartenvorlagen', 'Reading map templates'),
            8: T('Vermesse die Inseln', 'Measuring the islands'),
            9: T('Lege Zwischenspeicher an', 'Creating caches')}.get(step, '')


def fmt_clock(s):
    s = max(0, int(s or 0))
    return '%d:%02d' % (s // 60, s % 60)


def prep_error_text(err):
    """One plain sentence + next step for a failed first start (details stay in the log)."""
    low = str(err or '').lower()
    if 'nicht gefunden' in low or ('not found' in low and 'anno' in low):
        return T('Anno 117 wurde nicht gefunden. Nächster Schritt: auf der Startseite "Ordner wählen" klicken und '
                 'den Installationsordner von Anno 117 wählen.',
                 'Anno 117 was not found. Next step: click "Choose folder" on the start page and pick the '
                 'installation folder of Anno 117.')
    if 'no space' in low or 'errno 28' in low or 'winerror 112' in low:
        return T('Die Festplatte ist voll. Nächster Schritt: mindestens 10 GB Platz schaffen und auf der Startseite '
                 '"Erneut versuchen" klicken.', 'The disk is full. Next step: free at least 10 GB and click "Try again" '
                 'on the start page.')
    if 'permission' in low or 'winerror 5]' in low or 'zugriff verweigert' in low:
        return T('Windows hat den Zugriff verweigert. Nächster Schritt: den Ordner des Inselgenerators z. B. nach '
                 '"Dokumente" verschieben und neu starten.',
                 'Windows denied access. Next step: move the island generator folder e.g. to "Documents" and start '
                 'it again.')
    return T('Das Einlesen der Spieldaten hat nicht geklappt. Nächster Schritt: auf der Startseite "Erneut versuchen" '
             'klicken; hilft das nicht, unter "Erweitert" auf "Log kopieren" klicken und uns den Text schicken.',
             'Reading the game data did not work. Next step: click "Try again" on the start page; if that does not '
             'help, open "Advanced", click "Copy log" and send us the text.')


class FirstStart:
    """State of the first-start preparation (prepare_data.py --warm), shared by start page and Advanced.

    state: 'unknown' (not checked yet) / 'ready' / 'missing' (not prepared: not asked yet or the user said no) /
           'asking' (dialog open) / 'running' / 'failed' / 'cancelled'."""

    def __init__(self):
        self.state = 'unknown'
        self.proc = None
        self.t0 = self.t_stage = 0.
        self.stage = None
        self.step = 0
        self.done = self.total = None
        self.frac = None              # 0..1 once the first progress line arrived, None = unknown (animated bar)
        self.error = None
        self.seconds = None
        self.then = []                # callbacks after a successful end (e.g. the start-page job that needed the data)

    @property
    def running(self):
        return self.state == 'running'

    def begin(self, proc):
        self.state, self.proc = 'running', proc
        self.t0 = self.t_stage = time.time()
        self.stage, self.step, self.done, self.total, self.frac, self.error = None, 0, None, None, None, None
        self.seconds = None

    def event(self, ev):
        """One '@@' progress line of prepare_data / derive_og.  Returns True on a new stage (for the log)."""
        st = ev.get('stage')
        if st == 'error':
            self.error = ev.get('error')
            return False
        if st == 'done':
            self.seconds = ev.get('seconds')
            return False
        if st not in PREP_KEYS:
            return False
        idx = PREP_KEYS.index(st)
        new = st != self.stage
        if new:
            self.stage, self.t_stage = st, time.time()
        self.step = PREP_STAGES[idx][1]
        self.done = ev.get('done') if 'done' in ev else (0 if ev.get('total') else None)
        self.total = ev.get('total') if self.done is not None else None
        self.frac = max(self.frac or 0., self._frac(idx))
        return new

    def _frac(self, idx):
        total = sum(w for _, _, w in PREP_STAGES)
        before = sum(w for _, _, w in PREP_STAGES[:idx])
        w = PREP_STAGES[idx][2]
        if self.total:
            sub = min(1., float(self.done or 0) / float(self.total))
        else:                         # no counts (e.g. module library): creep towards 90 % of the stage weight
            sub = .9 * (1. - math.exp(-(time.time() - self.t_stage) / max(1., w)))
        return min(.99, (before + w * sub) / total)

    def tick(self):
        """Smooth movement inside stages without counts (called by the views every few hundred ms)."""
        if self.running and self.stage in PREP_KEYS and not self.total:
            self.frac = max(self.frac or 0., self._frac(PREP_KEYS.index(self.stage)))

    def finish(self, code, ready):
        self.proc = None
        if ready:
            self.state, self.frac = 'ready', 1.
        elif self.state != 'cancelled':
            self.state = 'failed'
            if not self.error:
                self.error = 'exit code %s' % code

    def elapsed(self):
        return time.time() - self.t0 if self.t0 else 0.

    def view(self):
        """(headline, detail, frac or None) in the current language - the only text source for both views."""
        if self.state == 'running':
            run = T('Läuft seit %s. Das dauert einmalig ein paar Minuten.',
                    'Running for %s. This takes a few minutes, once.') % fmt_clock(self.elapsed())
            if not self.step:
                return T('Erster Start: Lese Daten aus deinem Spiel ...',
                         'First start: reading data from your game ...'), run, None
            label = T('Baue die Bausteinbibliothek', 'Building the module library') if self.stage == 'derive-m1'                 else prep_step_text(self.step)
            txt = T('Erster Start - Schritt %d von %d: %s', 'First start - step %d of %d: %s') % (
                self.step, PREP_STEPS, label)
            if self.total:
                txt += T(' ... %d von %d', ' ... %d of %d') % (min(self.done or 0, self.total), self.total)
            else:
                txt += ' ...'
            return txt, run, self.frac
        if self.state == 'ready':
            return T('Bereit.', 'Ready.'), (T('Die Daten aus deinem Spiel sind eingelesen.',
                                              'The data from your game has been read.')
                                            + (T(' (Erster Start: %s Minuten)', ' (first start: %s minutes)')
                                               % fmt_clock(self.seconds) if self.seconds else '')), None
        if self.state == 'failed':
            return prep_error_text(self.error), T('Details stehen im Log (Erweitert).',
                                                  'Details are in the log (Advanced).'), None
        if self.state == 'cancelled':
            return (T('Einlesen abgebrochen. Nächster Schritt: auf der Startseite "Erneut versuchen" klicken, dann geht '
                      'es dort weiter.', 'Reading cancelled. Next step: click "Try again" on the start page to '
                                     'continue where it stopped.'), '', None)
        if self.state == 'asking':
            return (T('Erster Start: Bitte die Frage im Fenster beantworten.',
                      'First start: please answer the question in the dialog.'), '', None)
        if self.state == 'missing':
            return (T('Die Daten aus deinem Spiel fehlen noch. Nächster Schritt: auf der Startseite "Jetzt einlesen" '
                      'klicken (einmalig ein paar Minuten).',
                      'The data from your game is still missing. Next step: click "Read now" on the start page (a few '
                      'minutes, once).'), '', None)
        return T('Prüfe die Daten aus deinem Spiel ...', 'Checking the data from your game ...'), '', None


def kill_tree(proc):
    """Stop a child process and its children (prepare_data may run helpers); no console window, no dialog."""
    try:
        subprocess.call(['taskkill', '/T', '/F', '/PID', str(proc.pid)], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


GEN_TRIES = 5       # R2b: new seeds tried by 'Generate island' before giving up with a plain message


def patch_app(App):
    import tkinter as tk
    load_settings = App.__init__.__globals__['load_settings']     # generator_gui's settings reader
    from tkinter import filedialog, messagebox

    class ReleaseApp(App):
        def __init__(self, root, *a, **kw):
            opts = dict(kw.get('opts') or {})
            if not opts.get('lang') and 'lang' not in load_settings():
                opts['lang'] = 'en'               # R2b (directive debbb14): English is the default language
                kw['opts'] = opts
            App.__init__(self, root, *a, **kw)
            import gui_advanced                    # R2b: Advanced window for players (tool bar, progress, tooltips)
            try:
                gui_advanced.apply(self)
            except Exception as e:                 # noqa: BLE001  (cosmetics must never stop the program)
                self.log_line('advanced layout: %s: %s' % (type(e).__name__, e))
            if not opts.get('tab'):
                try:
                    self.main_tabs.select(self.tab_index['single'])   # Advanced opens on the single island
                except Exception:                  # noqa: BLE001
                    pass
            if self.game_dir is not None and appenv.is_game_dir(self.game_dir):
                appenv.set_game_dir(self.game_dir)
            if not isinstance(getattr(self, 'prep', None), FirstStart):
                self.prep = FirstStart()          # R2b: kept across rebuild() (language switch)
            self.root.after(400, self.first_check)
            import gui_start                       # R2 (0.12.0): simple start page first, the full window = 'Advanced'
            gui_start.install(self)

        # ------------------------------------------------ R2b: one island = always a finished island (directive debbb14)
        # 'Generate island and view' / 'Generate + add to game': an island that fails the quality check is not the end;
        # the next seed of the same class is built automatically (at most GEN_TRIES), the status line says so in
        # plain words.  Pool and map jobs replace rejected candidates themselves (karte_r5).
        def generate(self):
            if self.job is None:
                self.gen_try = dict(n=1, view=True)
            r = App.generate(self)
            if self.job is None and not self.prep.running:
                self.gen_try = None               # nothing started (seed loaded / refused)
            return r

        def random_seed(self):
            self.seed_var.set(str(self._fresh_seed()))   # rejected seeds are hidden in the list: check the folders

        def _fresh_seed(self):
            import random
            free = [s for s in range(21, 1000) if s != 90 and not self.seed_dir(s).exists()]
            return random.choice(free or list(range(21, 1000)))

        def _retry_generate(self, oneclick):
            gt = getattr(self, 'gen_try', None)
            if gt is None or self.job is not None:
                return
            gt['n'] += 1
            s = self._fresh_seed()
            self._plog(T('Versuch %d: neue Insel %s-%d (die vorige hat die Qualitätsprüfung nicht bestanden)',
                         'Attempt %d: new island %s-%d (the previous one did not pass the quality check)')
                       % (gt['n'], self.size(), s))
            self.oneclick = oneclick
            self._start_generate(s)

        def try_text(self):
            gt = getattr(self, 'gen_try', None)
            if not gt or gt['n'] < 2:
                return ''
            return T('Versuch %d von %d - die vorige Insel hat die Qualitätsprüfung nicht bestanden, wir probieren '
                     'die nächste.', 'Attempt %d of %d - the previous island did not pass the quality check, we are '
                                     'trying the next one.') % (gt['n'], GEN_TRIES)

        def poll(self):
            App.poll(self)
            txt = self.try_text()
            if txt and self.job is not None and self.job_kind in ('generate', 'island'):
                try:
                    self.stage_var.set(txt)
                    cur = self.prog_title.get()
                    pre = T('Versuch %d: ', 'Attempt %d: ') % self.gen_try['n']
                    if not cur.startswith(pre):
                        self.prog_title.set(pre + cur)
                except Exception:                  # noqa: BLE001  (display only)
                    pass

        def _gen_done(self, code):
            """Before the base job_done: returns 'retry' / 'gave-up' / 'passed' / None for generate/island jobs."""
            job, kind = self.job, self.job_kind
            gt = getattr(self, 'gen_try', None)
            if job is None or kind not in ('generate', 'island') or gt is None:
                return None
            res = getattr(job, 'result', None) or {}
            if job.cancelled or code != 0 or getattr(job, 'error', None):
                self.gen_try = None
                return None
            if res.get('passed') and gt['n'] == 1 and os.environ.get('INSELGEN_TEST_REJECT_FIRST'):
                self._plog('test hook: attempt 1 passed but is treated as rejected (INSELGEN_TEST_REJECT_FIRST)')
                return 'retry'                     # automated GUI test of the retry path only
            if res.get('passed'):
                return 'passed'
            return 'retry' if gt['n'] < GEN_TRIES else 'gave-up'

        def _gen_after(self, what, oneclick):
            gt = getattr(self, 'gen_try', None)
            if what == 'retry':
                self.root.after(400, lambda: self._retry_generate(oneclick))
                return
            self.gen_try = None
            if what == 'passed':
                if gt and gt.get('view'):
                    try:                           # 'and view': show the finished island in the single-island tab
                        self.main_tabs.select(self.tab_index['single'])
                    except Exception:              # noqa: BLE001
                        pass
                if gt and gt['n'] > 1:
                    self.stage_var.set(T('Fertig nach %d Versuchen - diese Insel hat die Qualitätsprüfung bestanden.',
                                         'Done after %d attempts - this island passed the quality check.') % gt['n'])
                if gt and self.settings.get('notify', True):
                    try:                           # R2b (d10b844): Windows notification when the island is done
                        import gui_start_info
                        gui_start_info.notify(self.root, T('Anno 117 Inselgenerator', 'Anno 117 Island Generator'),
                                              T('Deine Insel ist fertig und hat die Qualitätsprüfung bestanden.',
                                                'Your island is done and passed the quality check.'))
                    except Exception:              # noqa: BLE001
                        pass
            elif what == 'gave-up':
                msg = T('Nach %d Versuchen hat keine Insel die Qualitätsprüfung bestanden. Nächster Schritt: noch einmal '
                        'klicken (neue Zufallszahlen) oder eine andere Größe wählen.',
                        'After %d attempts no island passed the quality check. Next step: click again (new random '
                        'numbers) or choose another size.') % GEN_TRIES
                self.prog_title.set(T('Keine passende Insel gefunden', 'No suitable island found'))
                self.stage_var.set(msg)
                messagebox.showinfo(T('Insel erzeugen', 'Generate island'), msg)

        # ------------------------------------------------ gallery / seed list: rejected candidates hidden by default
        def _show_rejected(self):
            v = getattr(self, 'show_rejected', None)
            return bool(v.get()) if v is not None else bool(self.settings.get('show_rejected', False))

        def gallery_items(self):
            items = App.gallery_items(self)
            return items if self._show_rejected() else [it for it in items if it.get('passed')]

        def refresh_seeds(self):
            App.refresh_seeds(self)
            if not self._show_rejected():
                try:
                    for iid in self.seed_tree.tag_has('fail'):
                        if self.seed is None or iid != str(self.seed):
                            self.seed_tree.delete(iid)
                except Exception:                  # noqa: BLE001  (display only)
                    pass

        # ------------------------------------------------ R2 start page: result of its jobs, no technical dialogs
        def job_done(self, code):
            job = self.job
            what = self._gen_done(code)
            oneclick = getattr(self, 'oneclick', False)
            if what in ('retry', 'gave-up'):
                self.oneclick = False              # no 'did not pass, choose another seed' box: we go on / explain
            try:
                return self._job_done_start_page(code, job)
            finally:
                if what:
                    self._gen_after(what, oneclick)

        def _job_done_start_page(self, code, job):
            quiet = getattr(self, 'start_quiet', False)
            if job is not None and quiet:
                self.start_last = dict(ok=not job.cancelled and code == 0 and not getattr(job, 'error', None),
                                       cancelled=bool(job.cancelled), error=getattr(job, 'error', None),
                                       result=getattr(job, 'result', None) or {}, kind=self.job_kind)
            auto = getattr(self, 'mode_autoinstall', None)
            was = auto.get() if (auto is not None and quiet) else None
            if was:
                auto.set(False)                    # the start page installs itself (status line, no message box)
            try:
                return App.job_done(self, code)
            finally:
                if was:
                    auto.set(True)

        def error_dialog(self, title, err, trace='', args=None):
            if getattr(self, 'start_quiet', False):
                mode, self._screenshot_mode = getattr(self, '_screenshot_mode', False), True
                try:                               # report file only; the start page shows one plain sentence
                    return App.error_dialog(self, title, err, trace, args)
                finally:
                    self._screenshot_mode = mode
            return App.error_dialog(self, title, err, trace, args)

        # ------------------------------------------------ first start: original data from the local game
        # One FirstStart object (self.prep) is the truth for both views; it survives rebuild() (language switch).
        @property
        def _prep(self):                           # compatibility: base GUI / older callers test 'is not None'
            p = getattr(self, 'prep', None)
            return p.proc if (p is not None and p.running) else None

        def data_ready(self):
            import prepare_data
            try:
                return prepare_data.check()['ready']
            except Exception:
                return False

        def first_check(self):
            """Window just built: ready -> 'Bereit.'; otherwise ask once (the dialog of the first start)."""
            p = self.prep
            if p.state in ('running', 'asking'):
                return
            if self.data_ready():
                p.state = 'ready'
                return
            if p.state == 'unknown':
                p.state = 'missing'
                if self.opts.get('view') != 'start':
                    self.ensure_data()             # Advanced: the dialog; start page: its 3-step wizard asks

        def ensure_data(self, then=None):
            p = self.prep
            if p.running or p.state == 'asking':
                if then:
                    p.then.append(then)            # runs after the end instead of being lost
                return False
            if self.data_ready():
                p.state = 'ready'
                if then:
                    then()
                return True
            p.state = 'asking'
            try:
                game = appenv.find_game_dir()
                if game is None:
                    messagebox.showinfo('Anno 117', T('Anno 117 wurde nicht automatisch gefunden (Ubisoft Connect / Steam).\n'
                                                      'Bitte den Installationsordner waehlen (der Ordner mit "maindata").',
                                                      'Anno 117 was not found automatically (Ubisoft Connect / Steam).\n'
                                                      'Please choose the installation folder (the folder with "maindata").'))
                    d = filedialog.askdirectory(title=T('Installationsordner von Anno 117', 'Installation folder of Anno 117'))
                    if not d:
                        p.state, p.error = 'failed', 'Anno 117 nicht gefunden'
                        return False
                    try:
                        game = appenv.set_game_dir(d)
                    except ValueError as e:
                        messagebox.showerror('Anno 117', str(e))
                        p.state, p.error = 'failed', 'Anno 117 nicht gefunden'
                        return False
                self.game_dir = game
                self._show_dirs()
                if not messagebox.askyesno(T('Erster Start', 'First start'), T(
                        'Der Generator liest einmalig die benoetigten Originaldaten '
                        '(alle roemischen Inseln des Insel-Pools, Texturen, ca. 1,8 GB) aus Ihrer Installation:\n%s\n\n'
                        'Es wird nichts im Spielordner veraendert. Jetzt vorbereiten (einige Minuten)?',
                        'The generator reads the required original data once '
                        '(all Roman islands of the island pool, textures, about 1.8 GB) from your installation:\n%s\n\n'
                        'Nothing in the game folder is changed. Prepare now (a few minutes)?') % game):
                    p.state = 'missing'
                    return False
            finally:
                if p.state == 'asking':
                    p.state = 'missing'
            self.start_prepare(then)
            return False

        def start_first(self):
            """Start page wizard: 'Read now' (the click is the consent; the dialog is only used by Advanced)."""
            p = self.prep
            if p.running or p.state == 'asking':
                return
            if self.data_ready():
                p.state = 'ready'
                return
            game = appenv.find_game_dir()
            if game is None:
                d = filedialog.askdirectory(title=T('Installationsordner von Anno 117', 'Installation folder of Anno 117'))
                if not d:
                    return
                try:
                    game = appenv.set_game_dir(d)
                except ValueError as e:
                    messagebox.showerror('Anno 117', str(e))
                    return
            self.game_dir = game
            try:
                self._show_dirs()
            except Exception:                      # noqa: BLE001
                pass
            self.start_prepare()

        def start_prepare(self, then=None):
            p = self.prep
            py = self.python or Path(sys.executable)
            cmd = [str(py), '-u', str(appenv.CODE_DIR / 'prepare_data.py'), '--warm']
            env = {k: v for k, v in os.environ.items() if not k.startswith(('_PYI', '_MEI', 'TCL_', 'TK_'))}
            env.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
            try:
                proc = subprocess.Popen(cmd, cwd=str(appenv.CODE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        env=env, creationflags=NO_WINDOW, text=True, encoding='utf-8', errors='replace')
            except OSError as e:
                p.state, p.error = 'failed', str(e)
                self._plog('first start: %s' % e)
                self.show_prep()
                return
            p.begin(proc)
            p.then = [then] if then else []
            self._plog(T('Erster Start: Einlesen der Spieldaten gestartet.', 'First start: reading the game data started.'))
            lines = []

            def read():
                for line in proc.stdout:
                    lines.append(line.rstrip())
            th = threading.Thread(target=read, daemon=True)
            th.start()

            def poll():
                try:
                    step()
                except Exception as e:             # noqa: BLE001  never lose the process (e.g. window rebuilt)
                    self._plog('first start display: %s: %s' % (type(e).__name__, e))
                    self.root.after(300, poll)

            def step():
                if p.proc is not proc:             # finished (or a newer start): this loop is done
                    return
                while lines:
                    line = lines.pop(0)
                    if line.startswith('@@'):
                        try:
                            ev = json.loads(line[2:])
                        except ValueError:
                            continue
                        if p.event(ev):
                            self._plog(T('Erster Start: %s nach %.1f s', 'First start: %s after %.1f s')
                                          % (ev.get('stage'), p.elapsed()))
                    else:
                        self._plog(line)
                p.tick()
                if proc.poll() is None or th.is_alive():
                    self.root.after(300, poll)
                    self.show_prep()
                    return
                code = proc.returncode
                if a1_ready():
                    os.environ.pop('N2_PIPELINE_OFF', None)   # R1b: A1 data just derived - all sizes from now on
                p.finish(code, code == 0 and self.data_ready())
                self._plog(T('Erster Start beendet: %s nach %.1f s (Code %s)', 'First start finished: %s after %.1f s '
                                '(code %s)') % (p.state, p.elapsed(), code))
                self.show_prep()
                then_list, p.then = p.then, []
                if p.state == 'ready':
                    for cb in then_list:
                        try:
                            cb()
                        except Exception as e:     # noqa: BLE001  (the next job must not stop the GUI)
                            self._plog('first start, next step: %s: %s' % (type(e).__name__, e))
                elif p.state == 'failed' and getattr(self, 'opts', {}).get('view') == 'advanced':
                    messagebox.showerror(T('Erster Start', 'First start'), p.view()[0])
            poll()

        def _plog(self, text):
            try:
                self.log_line(text)
            except Exception:                      # noqa: BLE001  (log widget being rebuilt)
                pass

        def cancel_prep(self, ask=True):
            p = self.prep
            if not p.running:
                return
            if ask and not messagebox.askyesno(T('Abbrechen', 'Cancel'), T(
                    'Das Einlesen der Spieldaten abbrechen? Bereits Gelesenes bleibt erhalten, beim nächsten Mal geht '
                    'es dort weiter.', 'Cancel reading the game data? What was read is kept; next time it continues '
                    'from there.')):
                return
            if p.running and p.proc is not None:
                p.state = 'cancelled'
                threading.Thread(target=kill_tree, args=(p.proc,), daemon=True).start()

        def show_prep(self):
            """Advanced window: the same text and bar as the start page (no second truth)."""
            p = self.prep
            if p.state in ('unknown',):
                return
            head, detail, frac = p.view()
            try:
                if p.running or p.state in ('failed', 'cancelled', 'missing'):
                    self.prog_title.set(head)
                    self.stage_var.set(head + ('   ' + detail if detail else ''))   # headline may be clipped there
                    self.pbar['value'] = int((frac or 0.) * 1000)
                elif p.state == 'ready' and self.job is None and getattr(self, '_prep_shown', None) != 'ready':
                    self.prog_title.set(head)
                    self.stage_var.set(detail)
                    self.pbar['value'] = 0
                self._prep_shown = p.state
            except Exception:                      # noqa: BLE001  (display only; window may be rebuilding)
                pass

        def close(self):
            p = self.prep
            if p.running:
                if not messagebox.askyesno(T('Beenden', 'Quit'), T(
                        'Das Einlesen der Spieldaten läuft noch. Abbrechen und beenden? Beim nächsten Start geht es '
                        'weiter.', 'Reading the game data is still running. Cancel and quit? It continues at the '
                        'next start.')):
                    return
                p.state = 'cancelled'
                kill_tree(p.proc)
            sp = getattr(self, 'start_page', None)
            keep = None
            if sp is not None and self.opts.get('view') == 'start':
                keep = (self.settings.get('geometry'), self.settings.get('zoomed'))   # compact start size is not saved
            App.close(self)
            if keep is not None:
                try:
                    if self.root.winfo_exists():
                        return                     # user said no to 'job still running'
                except Exception:
                    pass
                for k, v in zip(('geometry', 'zoomed'), keep):
                    if v is None:
                        self.settings.pop(k, None)
                    else:
                        self.settings[k] = v
                self.save()

        # ------------------------------------------------ guards and messages
        def start_job(self, kind, seed, args=None):
            """R8 modes in the release: original data first; modes whose data the release does not prepare yet
            (L/M/S/volcanic/continent, TAMPER templates) are refused with a clear message instead of failing mid-run."""
            if kind != 'layers' and not self.data_ready():
                self.ensure_data(lambda: App.start_job(self, kind, seed, args))
                return False
            miss = release_missing(kind, list(args or [seed]))
            if miss and getattr(self, 'start_quiet', False):     # start page: one sentence there, list in the log
                self._plog('start: missing data %s' % ', '.join(miss))
                self.start_refused = miss
                return False
            if miss:
                messagebox.showinfo(T('Noch nicht im Release', 'Not in the release yet'), T(
                    'Diese Funktion braucht Daten, die das Release-Paket noch nicht vorbereitet:\n%s\n\n'
                    'Im Release verfuegbar: XL-Einzelinsel, XL-Nacht-Batch, XL-Favoriten, Testwelt/Debug-Testwelt und '
                    'TAMPER-Export (beide brauchen TAMPER mit "Import from Game").',
                    'This function needs data the release package does not prepare yet:\n%s\n\n'
                    'Available in the release: XL single island, XL night batch, XL favourites, test world/debug test world '
                    'and TAMPER export (both need TAMPER with "Import from Game").') % '\n'.join(miss))
                return False
            return App.start_job(self, kind, seed, args)

        def _start_generate(self, s):
            if not self.data_ready():
                self.ensure_data(lambda: App._start_generate(self, s))
                return
            App._start_generate(self, s)

        def ask_game(self):
            App.ask_game(self)
            if self.game_dir is not None:
                try:
                    appenv.set_game_dir(self.game_dir)
                except ValueError as e:
                    messagebox.showerror('Anno 117', str(e))

    return ReleaseApp
