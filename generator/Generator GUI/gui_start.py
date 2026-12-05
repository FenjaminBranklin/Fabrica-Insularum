"""R2 (0.12.0) start page: the whole program for normal users on one screen (tester 02.12., directive dc74404).

Three big buttons, one plain-language status line + bar, one check box.  Everything else (seed, class, single
island, gallery, export, logs) is the previous window, reachable through 'Erweitert / Advanced'.

  1. 'Neue Inseln fuer mein Spiel'  = island pool (karte_r5.pool): few / medium / many (6 / 12 / 24) islands, class
     mix like the original pool, volcano islands added when the DLC data was read at the first start.  Built in the
     background, installed into the mods folder, own mod profile enabled.
  2. 'Komplett neue Karte'          = karte_r5.karte (DLC map automatically, continent stays the original island),
     stock islands first (P5C), installed + enabled like 1.
  3. 'Alles entfernen'              = switch back to the mod profile that was active before (nothing deleted).

No technical words on this page; errors are one sentence plus the next step (the full report goes to the log
folder, as before).
"""
import json
import os
import random
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import appenv
import gui_i18n
import gui_mods
import gui_theme
from gui_i18n import T
from product import NAME, TAGLINE, VERSION
from release_gui import fmt_clock
import gui_start_info as info

NO_WINDOW = 0x08000000 if os.name == 'nt' else 0
AMOUNTS = (6, 12, 24)
# class mix like the original Latium pool / the P5C stock target (XL 6, L 4, M 10, S 8); volcano islands extra
MIX = {6: dict(S=2, M=2, L=1, XL=1), 12: dict(S=3, M=4, L=2, XL=3), 24: dict(S=7, M=9, L=3, XL=5)}
MIX_DLC = {6: dict(VS=1, VM=1), 12: dict(VS=1, VM=1), 24: dict(VS=2, VM=2)}
POOL_ORDER = ('S', 'M', 'L', 'XL', 'VM', 'VS')
FIRST_WAVE = ('S', 'M')          # R2b: built + installed first, so the first islands can be played after minutes


def has_dlc():
    """Volcano DLC usable: its islands were read at the first start (prepare_data.dlc_ready)."""
    try:
        import prepare_data
        return bool(prepare_data.dlc_ready())
    except Exception:
        return False


def pool_mix(n, dlc):
    mix = dict(MIX[n])
    if dlc:
        mix.update(MIX_DLC[n])
    return mix


def friendly_error(err):
    """One plain sentence + next step for a failed job (technical text stays in the log file)."""
    e = str(err or '')
    low = e.lower()
    if 'memoryerror' in low or 'out of memory' in low or 'speicher' in low:
        return T('Dem Computer ging der Arbeitsspeicher aus. Nächster Schritt: andere Programme schließen und '
                 '"wenige" wählen.', 'The computer ran out of memory. Next step: close other programs and choose "few".')
    if 'no space' in low or 'disk' in low or 'errno 28' in low:
        return T('Die Festplatte ist voll. Nächster Schritt: Platz schaffen (mindestens 10 GB) und erneut klicken.',
                 'The disk is full. Next step: free some space (at least 10 GB) and click again.')
    if 'filedbreader' in low:
        return T('Für ganze Karten fehlt das Werkzeug FileDBReader. Nächster Schritt: FileDBReader nach C:\\tools '
                 'kopieren (siehe LIESMICH) und erneut klicken.',
                 'Whole maps need the tool FileDBReader. Next step: copy FileDBReader to C:\\tools (see README) and '
                 'click again.')
    return T('Das hat leider nicht geklappt. Nächster Schritt: einfach noch einmal klicken; hilft das nicht, unter '
             '"Erweitert" auf "Log kopieren" klicken und den Text an uns schicken.',
             'That did not work, sorry. Next step: just click again; if that does not help, open "Advanced", click '
             '"Copy log" and send us the text.')


def install(app):
    """Called by release_gui.ReleaseApp.__init__ after the normal window is built (also after a language switch)."""
    StartPage(app)


class StartPage:
    def __init__(self, app):
        self.app = app
        app.start_page = self
        root = app.root
        self.saved = [(w, w.pack_info()) for w in root.pack_slaves()]   # the full window, restored by 'Advanced'
        self.busy = None              # 'pool' / 'karte' while a start-page job runs
        self.installing = False       # copying the finished mods into the game (after a job)
        self.message = None           # result of the last action, shown while nothing runs
        self.anim = False             # bar in 'running, steps unknown' mode
        self.prep_seen = None         # last first-start state seen by tick()
        self.waves, self.wave, self.wave_in_game, self.wave_mod = [{}], 0, 0, None   # play-early waves (pool)
        self.t_start = 0.
        s = ttk.Style(root)
        s.configure('Start.TButton', font='AnnoBig', padding=(18, 14))
        s.configure('StartAccent.TButton', font='AnnoBig', padding=(18, 14), background=gui_theme.ACCENT,
                    foreground='#1a1200')
        s.map('StartAccent.TButton', background=[('active', gui_theme.ACCENT_HOVER), ('disabled', gui_theme.PANEL)])
        s.configure('StartStatus.TLabel', font='AnnoStatus', foreground=gui_theme.GOLD)
        s.configure('StartHint.TLabel', font='AnnoBody', foreground=gui_theme.DIM)
        s.configure('StartInfo.TLabel', font='AnnoBody', foreground=gui_theme.FG)
        s.configure('WizNow.TLabel', font='AnnoStatus', foreground=gui_theme.GOLD, background=gui_theme.PANEL)
        s.configure('WizDone.TLabel', font='AnnoStatus', foreground=gui_theme.OK, background=gui_theme.PANEL)
        s.configure('WizTodo.TLabel', font='AnnoStatus', foreground=gui_theme.DIM, background=gui_theme.PANEL)
        s.configure('WizInfo.TLabel', font='AnnoBody', foreground=gui_theme.FG, background=gui_theme.PANEL)
        self.frame = f = ttk.Frame(root, padding=(28, 16, 28, 16))
        head = ttk.Frame(f)
        head.pack(side='top', fill='x')
        ttk.Label(head, text=NAME,
                  style='Title.TLabel').pack(side='left')
        ttk.Label(head, text=TAGLINE, style='Sub.TLabel').pack(side='left', padx=8)
        lang = ttk.Frame(head)
        lang.pack(side='right')
        ttk.Button(lang, text=T('Info', 'About'), command=self.about).pack(side='right', padx=8)
        ttk.Label(lang, text=T('Sprache:', 'Language:')).pack(side='left')
        lc = ttk.Combobox(lang, textvariable=app.lang_var, values=('Deutsch', 'English'), width=9, state='readonly')
        lc.pack(side='left', padx=4)
        lc.bind('<<ComboboxSelected>>', lambda e: app.switch_lang())

        self.dlc = has_dlc()
        self.wiz = ttk.Frame(f, style='Panel.TFrame', padding=(14, 10, 14, 10))
        steps = ttk.Frame(self.wiz, style='Panel.TFrame')
        steps.pack(side='top', fill='x')
        self.wiz_lbl = []
        for i in range(3):
            if i:
                ttk.Label(steps, text='  ›  ', style='WizTodo.TLabel').pack(side='left')
            lb = ttk.Label(steps, text='', style='WizTodo.TLabel')
            lb.pack(side='left')
            self.wiz_lbl.append(lb)
        wrow = ttk.Frame(self.wiz, style='Panel.TFrame')
        wrow.pack(side='top', fill='x', pady=(8, 0))
        self.wiz_btn = ttk.Button(wrow, text=T('Jetzt einlesen', 'Read now'), style='Accent.TButton',
                                  command=self.wiz_go)
        self.wiz_text = ttk.Label(wrow, text='', style='WizInfo.TLabel', wraplength=640, justify='left')
        self.wiz_text.pack(side='left', anchor='w')
        self.wiz_key = None
        self.wiz_seen_run = False
        try:
            self.game_found = appenv.find_game_dir() is not None
        except Exception:                          # noqa: BLE001
            self.game_found = False
        self.anchor = None                # first button row: the wizard is packed before it
        b1 = ttk.Frame(f)
        self.anchor = b1
        b1.pack(side='top', fill='x', pady=(22, 6))
        self.btn_pool = ttk.Button(b1, text=T('Neue Inseln für mein Spiel', 'New islands for my game'),
                                   style='StartAccent.TButton', command=self.new_islands, width=34)
        self.btn_pool.pack(side='left')
        amt = ttk.Frame(b1)
        amt.pack(side='left', padx=(18, 0))
        n0 = int(app.settings.get('start_amount', 12))
        self.amount = tk.IntVar(value=n0 if n0 in AMOUNTS else 12)
        self.radios = []
        for n, txt in zip(AMOUNTS, (T('wenige', 'few'), T('mittel', 'medium'), T('viele', 'many'))):
            rb = ttk.Radiobutton(amt, value=n, variable=self.amount)
            rb.pack(side='left', padx=6)
            self.radios.append((rb, n, txt))
        self.hint1 = ttk.Label(f, style='StartHint.TLabel', wraplength=860, justify='left')
        self.hint1.pack(side='top', anchor='w')
        self.amount.trace_add('write', lambda *a: self.dlc_texts())

        b2 = ttk.Frame(f)
        b2.pack(side='top', fill='x', pady=(18, 6))
        self.btn_map = ttk.Button(b2, text=T('Komplett neue Karte', 'Completely new map'), style='Start.TButton',
                                  command=self.new_map, width=34)
        self.btn_map.pack(side='left')
        self.hint2 = ttk.Label(f, style='StartHint.TLabel', wraplength=860, justify='left')
        self.hint2.pack(side='top', anchor='w')

        b3 = ttk.Frame(f)
        b3.pack(side='top', fill='x', pady=(18, 6))
        self.btn_reset = ttk.Button(b3, text=T('Alles entfernen / Originalzustand', 'Remove everything / original state'),
                                    style='Start.TButton', command=self.reset, width=34)
        self.btn_reset.pack(side='left')
        ttk.Label(f, text=info.reset_sentence(), style='StartHint.TLabel', wraplength=860,
                  justify='left').pack(side='top', anchor='w')
        self.dlc_texts()

        game = ttk.Frame(f)                       # what is in the game right now + Anno running
        game.pack(side='top', fill='x', pady=(16, 0))
        self.in_game = tk.StringVar(value='')
        ttk.Label(game, textvariable=self.in_game, style='StartInfo.TLabel').pack(side='left')
        self.btn_view = ttk.Button(game, text=T('Ansehen', 'View'), command=self.view_islands)
        self.btn_view.pack(side='left', padx=(12, 0))
        gui_theme.tip(self.btn_view, T('Zeigt die fertigen Inseln mit Vorschaubild (Galerie unter "Erweitert").',
                                       'Shows the finished islands with a preview image (gallery under "Advanced").'))
        self.anno = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.anno, style='StartStatus.TLabel').pack(side='top', anchor='w')
        self.n_tick = 0

        st = ttk.Frame(f)
        st.pack(side='top', fill='x', pady=(26, 0))
        self.status = tk.StringVar(value=T('Bereit.', 'Ready.'))
        ttk.Label(st, textvariable=self.status, style='StartStatus.TLabel', wraplength=820,
                  justify='left').pack(side='top', anchor='w')
        self.bar = ttk.Progressbar(st, maximum=1000, style='Horizontal.TProgressbar')
        self.bar.pack(side='top', fill='x', pady=(6, 2))
        self.detail = tk.StringVar(value='')
        ttk.Label(st, textvariable=self.detail, style='StartHint.TLabel').pack(side='top', anchor='w', pady=(0, 4))
        row = ttk.Frame(st)
        row.pack(side='top', fill='x')
        self.btn_cancel = ttk.Button(row, text=T('Abbrechen', 'Cancel'), command=self.cancel, state='disabled')
        self.btn_cancel.pack(side='right')
        self.stock = tk.BooleanVar(value=bool(app.settings.get('start_stock', False)))
        ttk.Checkbutton(row, text=T('Im Hintergrund weitere Inseln vorbereiten', 'Prepare more islands in the background'),
                        variable=self.stock, command=self.stock_changed).pack(side='left')

        foot = ttk.Frame(f)
        foot.pack(side='bottom', fill='x', pady=(18, 0))
        ttk.Button(foot, text=T('Erweitert ▸', 'Advanced ▸'), command=self.show_advanced).pack(side='left')
        head_old = self.saved[0][0] if self.saved else root            # header band of the full window
        self.back = ttk.Button(head_old, text=T('◂ Startseite', '◂ Start page'), command=self.show_start)
        first = [w for w in head_old.pack_slaves() if w is not self.back]
        if first:                                   # R2b: packed first = far right, never squeezed by the header
            self.back.pack(side='right', padx=(12, 0), before=first[0])
        else:
            self.back.pack(side='right', padx=(12, 0))

        if app.opts.get('view') == 'advanced' or app.opts.get('tab'):
            self.show_advanced()
        else:
            self.show_start()
        if self.stock.get():
            root.after(3000, lambda: self.stock_service(True, quiet=True))
        self.tick()
        self.run_script()

    def dlc_texts(self):
        """Amounts incl. volcano islands; known only after the first start read the DLC (updated then)."""
        for rb, n, txt in self.radios:
            rb.configure(text='%s (%d)' % (txt, n + (sum(MIX_DLC[n].values()) if self.dlc else 0)))
        jobs = int(self.app.settings.get('jobs', 2) or 2)
        try:
            n = int(self.amount.get())
        except (tk.TclError, ValueError):
            n = 12
        self.hint1.configure(text=info.pool_sentence(pool_mix(n if n in AMOUNTS else 12, self.dlc), jobs))
        if hasattr(self, 'hint2'):
            self.hint2.configure(text=info.map_sentence(self.dlc, jobs))

    # ------------------------------------------------------------------ first start as 3 steps (directive d10b844)
    def wiz_go(self):
        self.app.start_first()
        try:
            self.game_found = appenv.find_game_dir() is not None
        except Exception:                          # noqa: BLE001
            pass

    def wiz_update(self):
        p = self.app.prep
        if p.running:
            self.wiz_seen_run = True
        if p.state == 'ready' and not self.wiz_seen_run:
            key = 'hidden'
        else:
            key = (p.state, self.game_found, self.busy is not None or self.message is not None)
            if p.state == 'ready' and (self.busy or self.message):
                key = 'hidden'                         # the user has chosen something: wizard done
        if key == self.wiz_key:
            return
        self.wiz_key = key
        if key == 'hidden':
            if self.wiz.winfo_ismapped():
                self.wiz.pack_forget()
                self.compact()
            return
        st, found = key[0], key[1]
        done, now, todo = 'WizDone.TLabel', 'WizNow.TLabel', 'WizTodo.TLabel'
        s1 = (T('✓ Anno gefunden', '✓ Anno found'), done) if found else (T('1  Anno suchen', '1  Find Anno'), now)
        if st == 'ready':
            s2, s3 = (T('✓ Originaldaten gelesen', '✓ Original data read'), done), \
                (T('3  Fertig - wähle unten, was du willst', '3  Done - choose below what you want'), now)
        else:
            s2 = (T('2  Originaldaten lesen (ca. 2-5 Min.)', '2  Read original data (about 2-5 min)'),
                  now if found else todo)
            s3 = (T('3  Fertig - wähle, was du willst', '3  Done - choose what you want'), todo)
        for lb, (txt, sty) in zip(self.wiz_lbl, (s1, s2, s3)):
            lb.configure(text=txt, style=sty)
        if st == 'running':
            msg = T('Läuft - der Fortschritt steht unten. Im Spielordner wird nichts verändert.',
                    'Running - the progress is shown below. Nothing in the game folder is changed.')
            btn = None
        elif st == 'ready':
            msg = T('Alles bereit. Die Knöpfe unten sind jetzt aktiv.', 'All set. The buttons below are active now.')
            btn = None
        elif not found:
            msg = T('Anno 117 wurde nicht automatisch gefunden (Ubisoft Connect / Steam). Klicke auf "Ordner wählen" '
                    'und wähle den Installationsordner (der Ordner mit "maindata").',
                    'Anno 117 was not found automatically (Ubisoft Connect / Steam). Click "Choose folder" and pick the '
                    'installation folder (the folder with "maindata").')
            btn = T('Ordner wählen ...', 'Choose folder ...')
        else:
            msg = T('Einmalig: liest ca. 1,8 GB Originaldaten aus deinem Spiel. Im Spielordner wird nichts verändert.',
                    'Once: reads about 1.8 GB of original data from your game. Nothing in the game folder is changed.')
            btn = T('Jetzt einlesen', 'Read now') if st in ('missing', 'unknown') else T('Erneut versuchen', 'Try again')
        self.wiz_text.configure(text=msg)
        if btn:
            self.wiz_btn.configure(text=btn)
            if not self.wiz_btn.winfo_ismapped():
                self.wiz_btn.pack(side='left', padx=(0, 14), before=self.wiz_text)
        elif self.wiz_btn.winfo_ismapped():
            self.wiz_btn.pack_forget()
        if not self.wiz.winfo_ismapped():
            self.wiz.pack(side='top', fill='x', pady=(14, 0), before=self.anchor)
            self.compact()

    def facts(self):
        app = self.app
        try:
            self.in_game.set(info.in_game_text(app.mods_dir) if app.mods_dir else '')
            self.anno.set(T('Anno ist offen - neue Inseln erscheinen nach einem Neustart von Anno.',
                            'Anno is open - new islands appear after restarting Anno.') if info.anno_running() else '')
        except Exception as e:                        # noqa: BLE001  (information only)
            app.log_line('start page facts: %s' % e)

    def view_islands(self):
        self.show_advanced()
        try:
            self.app.main_tabs.select(self.app.tab_index['gallery'])
            self.app.refresh_gallery()
        except Exception:                             # noqa: BLE001
            pass

    # ------------------------------------------------------------------ views
    def show_start(self):
        for w in self.app.root.pack_slaves():      # incl. the developer log row packed later
            if w is not self.frame:
                w.pack_forget()
        self.frame.pack(side='top', fill='both', expand=True)
        self.app.opts['view'] = 'start'
        self.compact()

    def about(self):
        messagebox.showinfo(NAME, f'{NAME} {VERSION}\n{TAGLINE}', parent=self.app.root)

    def show_advanced(self):
        self.frame.pack_forget()
        for w, info in self.saved:
            info = {k: v for k, v in info.items() if k != 'in'}
            w.pack(**info)
        self.app.opts['view'] = 'advanced'
        try:
            import gui_advanced
            gui_advanced.apply_dev(self.app)       # developer level (log row) only in the Advanced window
        except Exception:                          # noqa: BLE001
            pass
        root, st = self.app.root, self.app.settings
        try:                                   # back to the size of the full window (as saved by the base GUI)
            root.minsize(1250, 820)
            root.geometry(st.get('geometry') or '1600x1000+20+5')
            if st.get('zoomed', root.winfo_screenheight() < 1100):
                root.state('zoomed')
        except tk.TclError:
            pass
        try:
            self.app.show_prep()               # same first-start text in the Advanced window
        except Exception:                      # noqa: BLE001  (display only)
            pass

    def compact(self):
        """R2b: the start page only needs its content (0.12.0 opened 1600x1000 / zoomed, lower half empty)."""
        root = self.app.root
        try:
            if root.state() == 'zoomed':
                root.state('normal')
            root.minsize(760, 480)
            root.update_idletasks()
            w = max(self.frame.winfo_reqwidth(), 900)
            h = self.frame.winfo_reqheight() + 8
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            x = min(max(0, root.winfo_x()), max(0, sw - w))
            y = min(max(0, root.winfo_y()), max(0, sh - h - 60))
            root.geometry('%dx%d+%d+%d' % (w, h, x, y))
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ actions
    def _can_start(self):
        app = self.app
        if app.job is not None or app.prep.running or self.installing:
            self.say(T('Bitte warten, es läuft noch etwas. Danach erneut klicken.',
                       'Please wait, something is still running. Then click again.'))
            return False
        return bool(app._ensure_mods_dir())

    def say(self, text):
        """Result / hint of the last action (shown while nothing runs)."""
        self.message = text
        self.status.set(text)

    def _start(self, kind, args):
        app = self.app
        app.settings['start_amount'] = int(self.amount.get())
        app.save()
        if app.prep.state != 'ready' and not app.data_ready():
            # first start not done yet: read the game data first, THEN this job (as a start-page job, not lost)
            self.message = None
            app.ensure_data(lambda: app.start_page._start(kind, args))   # current page (language switch)
            return
        self.busy = kind
        self.message = None
        self.t_start = time.time()
        app.start_quiet = True                    # no technical error dialog for start-page jobs
        app.start_last = None
        app.start_refused = None
        ok = app.start_job(kind, args[0], args)
        if ok is False and app.job is None:
            self.busy = None
            app.start_quiet = False
            if app.start_refused:
                self.say(T('Für diese Inseln fehlen noch Daten aus deinem Spiel. Nächster Schritt: Programm neu starten '
                           'und das Einlesen bestätigen.', 'Some data from your game is still missing for these '
                           'islands. Next step: restart the program and confirm reading the data.'))
            return
        self.status.set(T('Wird vorbereitet ...', 'Getting ready ...'))

    def new_islands(self):
        if not self._can_start():
            return
        n = int(self.amount.get())
        self.dlc = has_dlc()
        mix = pool_mix(n, self.dlc)
        # R2b (directive d10b844): play early - the small islands (S, M) are built and installed first, then the
        # whole mix with the same pool seed (the finished S/M are taken from the cache, the mod grows; same mod id)
        first = dict((c, mix[c]) for c in FIRST_WAVE if mix.get(c))
        self.waves = [first, mix] if first and len(first) < len([c for c in mix if mix[c]]) else [mix]
        self.wave = 0
        self.wave_in_game = 0                         # islands already installed by an earlier wave of this run
        self.wave_mod = None                          # installed mod folder of the previous wave
        self.pool_seed = getattr(self.app, 'test_pool_seed', None) or random.randint(1, 999)
        self.start_wave()

    def start_wave(self):
        mix = self.waves[self.wave]
        sizes = ','.join('%s=%d' % (c, mix[c]) for c in POOL_ORDER if mix.get(c))
        jobs = int(self.app.settings.get('jobs', 2) or 2)
        self.app.log_line(T('Startseite: Welle %d von %d: %s', 'Start page: wave %d of %d: %s')
                          % (self.wave + 1, len(self.waves), sizes))
        self._start('pool', [self.pool_seed, '--n', 1, '--sizes', sizes, '--jobs', jobs])

    def new_map(self):
        if not self._can_start():
            return
        self.dlc = has_dlc()
        seed = random.randint(1, 999)
        jobs = int(self.app.settings.get('jobs', 2) or 2)
        self._start('karte', [seed, '--jobs', jobs] + (['--dlc', '--k-og'] if self.dlc else []))

    def cancel(self):
        app = self.app
        if app.prep.running:
            app.cancel_prep(ask=True)
        elif app.job is not None:
            app.cancel(ask=True)

    def reset(self):
        app = self.app
        if app.job is not None or app.prep.running or self.installing:
            self.say(T('Bitte erst den laufenden Vorgang abbrechen oder abwarten.',
                              'Please cancel or wait for the running job first.'))
            return
        if not app._ensure_mods_dir():
            return
        if not messagebox.askyesno(T('Originalzustand', 'Original state'), T(
                'Die neuen Inseln und Karten werden im Spiel ausgeschaltet; deine vorherige Mod-Auswahl gilt wieder. '
                'Es wird nichts gelöscht.\n\nJetzt zurückstellen?',
                'The new islands and maps are switched off in the game; your previous mod selection applies again. '
                'Nothing is deleted.\n\nSwitch back now?')):
            return
        try:
            r = gui_mods.restore_previous_profile(app.mods_dir, app.backup_root())
            app.log_line('restore ' + json.dumps(r, ensure_ascii=False, default=str))
        except Exception as e:                     # noqa: BLE001  (shown as a sentence)
            app.log_line('restore failed: %s: %s' % (type(e).__name__, e))
            self.say(T('Zurückstellen hat nicht geklappt. Nächster Schritt: Anno schließen und erneut klicken.',
                              'Switching back did not work. Next step: close Anno and click again.'))
            return
        st = r.get('status')
        if st == 'no-previous-profile' and gui_mods.active_profile(app.mods_dir) == gui_mods.OWN_PROFILE:
            try:                                   # before: no active profile at all -> remove ours (file copied first)
                pf = Path(app.mods_dir) / 'profile.txt'
                gui_mods._backup(pf, Path(app.backup_root()) / 'profiles')
                lines = [l for l in pf.read_text(encoding='utf-8-sig', errors='replace').splitlines()
                         if not l.strip().startswith('ActiveProfile')]
                gui_mods._write(pf, '\n'.join(lines) + '\n')
                st = 'restored'
                app.log_line('restore: ActiveProfile line removed (no profile was active before)')
            except Exception as e:             # noqa: BLE001
                app.log_line('restore failed: %s: %s' % (type(e).__name__, e))
        if st == 'restored':
            self.say(T('Erledigt. Anno startet wieder mit deiner vorherigen Mod-Auswahl.',
                              'Done. Anno starts with your previous mod selection again.'))
        else:
            self.say(T('Nichts zu tun: Die neuen Inseln sind im Spiel gerade nicht eingeschaltet.',
                              'Nothing to do: the new islands are not switched on in the game right now.'))

    # ------------------------------------------------------------------ background stock (P5C service)
    def stock_changed(self):
        self.app.settings['start_stock'] = bool(self.stock.get())
        self.app.save()
        self.stock_service(bool(self.stock.get()))

    def stock_service(self, on, quiet=False):
        app = self.app
        if on and not app.data_ready():
            if not quiet:
                self.say(T('Das Vorbereiten im Hintergrund startet nach dem ersten Inselbau.',
                                  'Background preparation starts after the first island build.'))
            return
        py = app.python or Path(sys.executable)
        cmd = [str(py), '-u', str(appenv.CODE_DIR / 'karte_r5.py'), 'vorrat'] + (['--gaming'] if on else ['--stop'])
        env = {k: v for k, v in os.environ.items() if not k.startswith(('_PYI', '_MEI', 'TCL_', 'TK_'))}
        env.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
        try:
            log = (app.log_dir() / 'vorrat-gui.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(str(log), 'a', encoding='utf-8') as fh:
                subprocess.Popen(cmd, cwd=str(appenv.CODE_DIR), stdout=fh, stderr=subprocess.STDOUT, env=env,
                                 creationflags=NO_WINDOW)
        except OSError as e:
            app.log_line('stock service: %s' % e)
            return
        if not quiet:
            self.say(T('Im Hintergrund werden weitere Inseln vorbereitet (langsam, damit du weiter spielen '
                              'kannst).', 'More islands are prepared in the background (slowly, so you can keep '
                                          'playing).') if on else
                            T('Vorbereiten im Hintergrund wird beendet.', 'Background preparation is being stopped.'))

    # ------------------------------------------------------------------ status line + bar (one source per job)
    def set_bar(self, frac):
        """frac 0..1 = determinate; None = running without known steps (animated)."""
        if frac is None:
            if not self.anim:
                self.bar.configure(mode='indeterminate', maximum=100)
                self.bar.start(15)
                self.anim = True
            return
        if self.anim:
            self.bar.stop()
            self.bar.configure(mode='determinate', maximum=1000)
            self.anim = False
        self.bar['value'] = int(max(0., min(1., frac)) * 1000)

    def tick(self):
        try:
            if not self.frame.winfo_exists():
                return
        except tk.TclError:
            return
        try:
            self._tick()
        except Exception as e:                            # noqa: BLE001  the status line must keep running
            try:
                self.app.log_line('start page: %s: %s' % (type(e).__name__, e))
            except Exception:                             # noqa: BLE001
                pass
        try:
            self.frame.after(500, self.tick)
        except tk.TclError:
            pass

    def _tick(self):
        app = self.app
        p = app.prep
        p.tick()
        job = app.job
        blocked = job is not None or p.running or p.state == 'asking' or self.installing
        for b in (self.btn_pool, self.btn_map):
            b.configure(state='disabled' if (blocked or p.state != 'ready') else 'normal')
        self.btn_reset.configure(state='disabled' if blocked else 'normal')
        self.wiz_update()
        self.n_tick += 1
        if self.n_tick % 10 == 1:                        # every 5 s: game contents + Anno running
            self.facts()
        if self.n_tick % 2 == 0 and self.app.opts.get('view') == 'start':
            root = self.app.root                         # a longer status text needs more height: grow
            if root.state() == 'normal' and self.frame.winfo_reqheight() > root.winfo_height() + 2:
                self.compact()
        can_cancel = (p.running or (job is not None and not getattr(job, 'cancelling', False)))
        self.btn_cancel.configure(state='normal' if can_cancel else 'disabled')
        if p.running:                                     # first start (also when Advanced started it)
            head, detail, frac = p.view()
            self.message = None
            self.status.set(head)
            self.detail.set(detail)
            self.set_bar(frac)
            app.show_prep()
        elif self.busy and job is not None:
            el = time.time() - self.t_start
            x = app.progress.get('ext') or {}
            frac = app.pbar['value'] / 1000.
            if getattr(job, 'cancelling', False):
                txt = T('Breche ab ... fertige Inseln bleiben erhalten.', 'Cancelling ... finished islands are kept.')
                frac = None
            elif x.get('total'):
                done = int(x.get('done') or 0)
                cur = min(done + 1, int(x['total']))
                txt = T('Baue Insel %d von %d', 'Building island %d of %d') % (cur, x['total'])
                if done:
                    txt += T(' (%d fertig)', ' (%d done)') % done
                if self.busy == 'pool' and getattr(self, 'wave_in_game', 0):
                    txt = T('%d Inseln sind schon im Spiel - du kannst spielen. ',
                            '%d islands are in the game already - you can play. ') % self.wave_in_game + txt
                if frac > 0.02:
                    rest = max(1., el / frac - el)
                    txt += T(' - noch ca. %d Minuten', ' - about %d minutes left') % max(1, round(rest / 60.))
            else:
                txt = T('Wird vorbereitet ...', 'Getting ready ...')
            self.status.set(txt)
            self.detail.set(T('Läuft seit %s. Du kannst jederzeit abbrechen.', 'Running for %s. You can cancel at '
                              'any time.') % fmt_clock(el))
            self.set_bar(frac if (frac and frac > 0.001) else None)
        elif self.busy:
            self.finish()
        elif self.installing:
            self.status.set(T('Wird ins Spiel übernommen ...', 'Adding it to the game ...'))
            self.detail.set('')
            self.set_bar(None)
        else:                                             # idle: last result, else the shared first-start state
            head, detail, frac = p.view()
            if self.message:
                self.status.set(self.message)
                self.detail.set(detail if p.state == 'ready' else '')
            else:
                self.status.set(head)
                self.detail.set(detail)
            if self.anim:
                self.set_bar(0.)
            if p.state == 'ready' and self.prep_seen == 'running' and not self.message:
                self.set_bar(1.)
        if p.state != self.prep_seen:
            if self.prep_seen == 'running':
                app.show_prep()                           # final state into Advanced as well
                if p.state == 'ready':
                    self.dlc = has_dlc()
                    self.dlc_texts()
            self.prep_seen = p.state

    def finish(self):
        app = self.app
        kind, self.busy = self.busy, None
        app.start_quiet = False
        res = getattr(app, 'start_last', None) or {}
        if not res.get('ok'):
            self.set_bar(0.)
            if res.get('cancelled'):
                self.say(T('Abgebrochen. Fertige Inseln werden beim nächsten Mal wiederverwendet.',
                           'Cancelled. Finished islands are reused next time.')
                         + (T(' %d Inseln sind schon im Spiel.', ' %d islands are in the game already.')
                            % self.wave_in_game if kind == 'pool' and getattr(self, 'wave_in_game', 0) else ''))
            else:
                self.say(friendly_error(res.get('error')))
            return
        folder = (res.get('result') or {}).get('folder_abs')
        mods = sorted(p.parent for p in Path(folder).glob('*/modinfo.json')) if folder else []
        if not mods:
            self.say(friendly_error('no mods'))
            return
        self.installing = True
        out = []

        prev = getattr(self, 'wave_mod', None) if kind == 'pool' else None

        def work():
            if prev is not None and Path(prev).is_dir():
                try:                                  # the previous wave's mod (same mod id) is moved, never deleted
                    out.append(dict(replaced=gui_mods.uninstall(prev, app.mods_dir, app.backup_root(),
                                                                app.app_dir / 'install-log.jsonl')))
                except Exception as ex:               # noqa: BLE001
                    out.append(dict(target=str(prev), error='%s: %s' % (type(ex).__name__, ex)))
                    return
            for m in mods:
                try:
                    e = app.do_install(m, app.mods_dir, app.backup_root(), app.app_dir / 'install-log.jsonl')
                    e['profile'] = gui_mods.use_own_profile(app.mods_dir, gui_mods.mod_id(e['target']),
                                                            app.backup_root())
                    out.append(e)
                except Exception as ex:          # noqa: BLE001  (shown as a sentence)
                    out.append(dict(target=str(m), error='%s: %s' % (type(ex).__name__, ex)))
        th = threading.Thread(target=work, daemon=True)
        th.start()

        def wait():
            if th.is_alive():
                self.frame.after(300, wait)
                return
            self.installing = False
            for e in out:
                app.log_line(T('installiert ', 'installed ') + json.dumps(e, ensure_ascii=False, default=str))
            if any('error' in e for e in out):
                self.set_bar(0.)
                self.say(T('Die Inseln sind fertig, konnten aber nicht ins Spiel kopiert werden. Nächster Schritt: '
                           'Anno schließen und erneut klicken.',
                           'The islands are done but could not be copied into the game. Next step: close Anno '
                           'and click again.'))
                return
            if kind == 'pool':
                self.wave_mod = next((e.get('target') for e in out if e.get('target')), None)
                self.wave_in_game = sum((self.waves[self.wave] or {}).values())
                if self.wave + 1 < len(self.waves):        # play early: next wave right away
                    total = sum(self.waves[-1].values())
                    self.wave += 1
                    self.facts()
                    msg = T('%d von %d Inseln fertig - du kannst schon spielen: Anno (neu) starten, neue Partie. '
                            'Weitere Inseln kommen für die nächste Partie dazu.',
                            '%d of %d islands ready - you can play already: (re)start Anno, new game. More islands '
                            'are added for the next game.') % (self.wave_in_game, total)
                    if app.settings.get('notify', True):
                        info.notify(app.root, NAME, msg)
                    self.start_wave()
                    app.log_line(msg)
                    return
            self.set_bar(1.)
            self.say(T('Fertig! Starte jetzt Anno und beginne ein neues Spiel.',
                       'Done! Now start Anno and begin a new game.')
                     + (T(' Anno ist offen - die neuen Inseln erscheinen nach einem Neustart von Anno.',
                          ' Anno is open - the new islands appear after restarting Anno.') if info.anno_running() else ''))
            self.facts()
            if app.settings.get('notify', True):
                info.notify(app.root, NAME,
                            T('Fertig! Die neuen Inseln sind im Spiel. Anno starten und ein neues Spiel beginnen.',
                              'Done! The new islands are in the game. Start Anno and begin a new game.'))
        wait()

    # ------------------------------------------------------------------ test hook (automated GUI tests only)
    def run_script(self):
        """INSELGEN_GUI_SCRIPT=<file>: an automated test appends action lines (advanced, start, new_islands, new_map,
        reset, cancel, lang_en, lang_de); they press the same buttons a user presses.  Each second the visible state
        (status, detail, bar, buttons, view) is written to <file>.state.json.  Not set = nothing happens."""
        path = os.environ.get('INSELGEN_GUI_SCRIPT')
        app = self.app
        if not path or getattr(app, '_script_started', False):
            return
        app._script_started = True
        app._script_done = 0
        spath, state = Path(path), Path(path + '.state.json')

        def act(name):
            sp = app.start_page                    # the current page (a language switch builds a new one)
            app.log_line('test hook: %s' % name)
            if name in ('lang_en', 'lang_de'):
                app.lang_var.set('English' if name == 'lang_en' else 'Deutsch')
                app.switch_lang()
                return
            if name.startswith('size:'):
                app.size_var.set(name[5:])
                app._size_changed()
                return
            if name.startswith('fake_wave_done:'):     # test only: wave 1 'finished' with a prepared mod folder
                n = int(sp.amount.get())
                mix = pool_mix(n, has_dlc())
                first = dict((c, mix[c]) for c in FIRST_WAVE if mix.get(c))
                if not (len(sp.waves) == 2 and sp.wave == 1):     # 2nd call = the last wave
                    sp.waves, sp.wave, sp.wave_in_game, sp.wave_mod = [first, mix], 0, 0, None
                sp.pool_seed = getattr(app, 'test_pool_seed', None) or 149
                sp.busy, sp.message = 'pool', None
                app.start_last = dict(ok=True, result=dict(folder_abs=name[15:]))
                sp.finish()
                return
            if name.startswith('poolseed:'):
                app.test_pool_seed = int(name[9:])     # test only: reuse the islands of an earlier run
                return
            if name.startswith('amount:'):
                sp.amount.set(int(name[7:]))
                return
            if name.startswith('seed:'):
                app.seed_var.set(name[5:])
                return
            if name.startswith('tab:'):
                app.main_tabs.select(app.tab_index[name[4:]])
                return
            fn = {'prep_go': sp.wiz_btn.invoke, 'generate': app.btn_gen.invoke, 'advanced': sp.show_advanced, 'start': sp.show_start, 'new_islands': sp.btn_pool.invoke,
                  'new_map': sp.btn_map.invoke, 'reset': sp.btn_reset.invoke, 'cancel': sp.btn_cancel.invoke}.get(name)
            if fn is not None:
                fn()

        def poll():
            try:
                lines = [l.strip() for l in spath.read_text(encoding='utf-8').splitlines() if l.strip()]
            except OSError:
                lines = []
            todo, app._script_done = lines[app._script_done:], len(lines)
            for name in todo:
                try:
                    act(name)
                except Exception as e:             # noqa: BLE001  (test hook: report, keep running)
                    app.log_line('test hook %s: %s: %s' % (name, type(e).__name__, e))
            sp = app.start_page
            try:
                st = dict(t=round(time.time(), 1), view=app.opts.get('view'), prep=app.prep.state,
                          status=sp.status.get(), detail=sp.detail.get(), bar=round(float(sp.bar['value']), 1),
                          bar_mode=str(sp.bar['mode']), adv_title=app.prog_title.get(), adv_stage=app.stage_var.get(),
                          adv_bar=round(float(app.pbar['value']), 1), job=app.job_kind, seed=app.seed,
                          job_seed=app.job_seed, gen_try=getattr(app, 'gen_try', None), size=app.size_var.get(),
                          tab=app.main_tabs.index('current'),
                          wave=getattr(sp, 'wave', 0), waves=len(getattr(sp, 'waves', []) or []),
                          wave_in_game=getattr(sp, 'wave_in_game', 0), in_game=sp.in_game.get(), anno=sp.anno.get(),
                          buttons={k: str(b['state']) for k, b in (('pool', sp.btn_pool), ('map', sp.btn_map),
                                                                    ('reset', sp.btn_reset), ('cancel', sp.btn_cancel))},
                          geometry=app.root.geometry())
                tmp = Path(str(state) + '.tmp')
                tmp.write_text(json.dumps(st, ensure_ascii=False), encoding='utf-8')
                os.replace(str(tmp), str(state))
            except Exception as e:                 # noqa: BLE001
                app.log_line('test hook state: %s' % e)
            app.root.after(1000, poll)
        app.root.after(1000, poll)
