"""R8: the additional views of the generator GUI (mixed into generator_gui.App).

  * Karte / Pool / TAMPER - "Komplett neue Karte" (R5, optional volcano DLC), "n Inseln in den Pool" (R6, n per size),
    "Einzelexport fuer TAMPER" (R7); batch progress with remaining time and cancel (shared progress bar).
  * Batch & Galerie - night batch of one class, gallery of all built islands with key figures, favourites,
    export of the favourites, favourites into a test world.
  * Testwelt - chosen islands fixed on starter places; optional R13 debug test mode (tick).
  * Installierte Mods - generator mods in the game's mods folder, state in the active profile, enable/disable,
    one-click uninstall (folder MOVED to a backup, never deleted).
All long work runs in gui_worker.py (own process); nothing here touches save games.
"""
import hashlib
import json
import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

import gui_mods
import gui_p5e as P5E
import gui_preview
import gui_theme
import seedcode
from gui_i18n import T, num

CLASSES = ('XL', 'L', 'M', 'S', 'VM', 'VS')             # R2 (0.12.0): no generated continent K in the GUI (maps keep the OG one)
DLC_CLASSES = ('VM', 'VS')
POOL_ORDER = ('S', 'M', 'L', 'XL', 'VM', 'VS')         # K is never a pool island (karte_r5.export_continent_mod)


def class_text(c):
    return {'XL': T('XL (sehr groß)', 'XL (extra large)'), 'L': T('L (groß)', 'L (large)'),
            'M': T('M (mittel)', 'M (medium)'), 'S': T('S (klein)', 'S (small)'),
            'VM': T('VM (Vulkan mittel, DLC)', 'VM (volcanic medium, DLC)'),
            'VS': T('VS (Vulkan klein, DLC)', 'VS (volcanic small, DLC)'),
            'K': T('Kontinent (DLC)', 'continent (DLC)')}.get(c, c)


def class_work_dir(ws, cls, seed):
    """Same folders as karte_r5.work_dir (N2: XL/L = konstrukt_a1 seed folders of the A1 -> F3 pipeline; SM: M and S
    too - work/a1/M, work/a1/S; VM/VS vulkan_r4).  SM_A1_OFF=1: M stadtkern_r3b, S = SF class of R5."""
    a1 = ('XL', 'L')+(('M', 'S') if os.environ.get('SM_A1_OFF', '') != '1' else ())
    if cls in a1 and os.environ.get('N2_PIPELINE_OFF') != '1':
        root = Path(os.environ['A1_SEED_ROOT']) if os.environ.get('A1_SEED_ROOT') else ws/'work/a1'
        return root/cls/f's{int(seed):03d}'
    if cls in ('XL', 'L', 'M'):
        return ws/'work/r3b'/cls/f's{seed:03d}'
    if cls in ('VM', 'VS'):
        return ws/'work/r4'/cls/f's{seed:03d}'
    if cls == 'S':
        return ws/'work/r5/inseln/SF'/f's{seed:03d}'
    return ws/'work/r4/kontinent'/f's{seed:03d}'


def testworld_flags(debug, allow_gate_fail):
    """N2: gui_worker testworld flags of the GUI tab (the gate-FAIL option only exists in the debug test mode)."""
    return (['--debug'] + (['--allow-gate-fail'] if allow_gate_fail else [])) if debug else []


def testworld_ids(text, debug):
    """N2: test world entry -> ['XL-0001', 'L-0001', ...] (a bare number = XL); other classes only with the debug test
    mode (debug_testmodus); None = invalid (1-5 different islands, seeds 1-9999, XL seed 90 excluded)."""
    ids = []
    for tok in text.replace(' ', '').upper().split(','):
        if not tok:
            continue
        cls, _, num = tok.rpartition('-')
        cls = cls or 'XL'
        if not num.isdigit() or cls not in CLASSES or (cls != 'XL' and not debug):
            return None
        seed = int(num)
        if not 1 <= seed <= 9999 or (cls == 'XL' and seed == 90):
            return None
        ids.append(f'{cls}-{seed:04d}')
    return ids if 1 <= len(ids) <= 5 and len(set(ids)) == len(ids) else None


def class_root(ws, cls):
    return class_work_dir(ws, cls, 0).parent


def fmt_min(s):
    s = max(0, int(s))
    if s >= 3600:
        return f'{s//3600} h {s % 3600//60:02d} min'
    return num(s/60., 1)+' min'


class TabsMixin:
    # ================================================================ helpers shared by the tabs
    def _fav_key(self, cls, seed):
        return f'{cls}-{int(seed)}'

    def favorites(self):
        return list(self.settings.get('favorites', []))

    def set_favorite(self, cls, seed, on):
        fav = [f for f in self.favorites() if f != self._fav_key(cls, seed)]
        if on:
            fav.append(self._fav_key(cls, seed))
        self.settings['favorites'] = sorted(fav, key=lambda k: (CLASSES.index(k.split('-')[0]) if k.split('-')[0] in CLASSES else 9,
                                                                int(k.split('-')[1])))
        self.save()

    def save(self):                     # replaced by generator_gui.App.save (module-level save_settings)
        raise NotImplementedError

    def _int(self, var, lo, hi, what):
        try:
            v = int(str(var.get()).strip())
        except ValueError:
            v = None
        if v is None or not lo <= v <= hi:
            messagebox.showerror(what, T(f'{what}: ganze Zahl {lo}-{hi}.', f'{what}: whole number {lo}-{hi}.'))
            return None
        return v

    def _result_box(self, parent):
        var = tk.StringVar(value='')
        ttk.Label(parent, textvariable=var, wraplength=1100, justify='left').pack(side='top', anchor='w', pady=(6, 0))
        return var

    # ================================================================ tab: Karte / Pool / TAMPER
    def build_modes_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text=T('Insel-Pool / Karte', 'Island pool / map'))
        self.mode_var = tk.StringVar(value=self.settings.get('mode', 'pool'))
        mf = ttk.LabelFrame(f, text=T('Modus', 'Mode'), padding=8)
        mf.pack(side='top', fill='x')
        modes = (('pool', T('Inseln in den Spiel-Pool aufnehmen (empfohlen): jede neue Zufallskarte im Spiel nutzt sie '
                            'zusätzlich zu den Original-Inseln',
                            'Add islands to the game pool (recommended): every new random map in the game uses them in '
                            'addition to the original islands')),
                 ('karte', T('Komplett neue Karte (alle Inselplätze Latium generiert, Kontinent bleibt original)',
                             'Complete new map (all Latium island places generated, the continent stays original)')),
                 ('tamper', T('Einzelexport für TAMPER (Insel-Mod + Eintrag für den Karteneditor)',
                              'Single export for TAMPER (island mod + entry for the map editor)')))
        for key, text in modes:
            ttk.Radiobutton(mf, text=text, value=key, variable=self.mode_var, command=self._mode_changed).pack(anchor='w')

        sf = ttk.LabelFrame(f, text=T('Einstellungen', 'Settings'), padding=8)
        sf.pack(side='top', fill='x', pady=(8, 0))
        row = ttk.Frame(sf)
        row.pack(side='top', fill='x')
        self.mode_seed_lbl = ttk.Label(row, text=T('Karten-Seed:', 'Map seed:'), style='Big.TLabel')
        self.mode_seed_lbl.pack(side='left')
        self.mode_seed = tk.StringVar(value=str(self.settings.get('mode_seed', 1)))
        ttk.Entry(row, textvariable=self.mode_seed, width=8, font='AnnoField').pack(side='left', padx=6)
        ttk.Button(row, text=T('Zufall', 'Random'), command=lambda: self.mode_seed.set(str(__import__('random').randint(1, 999)))
                   ).pack(side='left')
        ttk.Label(row, text=T('   Parallele Prozesse:', '   Parallel processes:')).pack(side='left')
        self.jobs_var = tk.StringVar(value=str(self.settings.get('jobs', 3)))
        gui_theme.tip(ttk.Spinbox(row, from_=1, to=8, textvariable=self.jobs_var, width=4), T(
            'Wie viele Inseln gleichzeitig gebaut werden. Mehr = schneller, aber je Prozess ca. 4-6 GB RAM.',
            'How many islands are built at the same time. More = faster, but about 4-6 GB RAM per process.')).pack(side='left', padx=4)
        ttk.Label(row, text=T('(je Prozess ca. 4-6 GB RAM)', '(about 4-6 GB RAM per process)')).pack(side='left')
        self.k_og_var = tk.BooleanVar(value=True)      # R2 (0.12.0): the DLC continent always stays the OG island
        self.mode_autoinstall = tk.BooleanVar(value=bool(self.settings.get('mode_autoinstall', True)))
        gui_theme.tip(ttk.Checkbutton(row, text=T('Danach installieren + aktivieren', 'Then install + enable'),
                                      variable=self.mode_autoinstall), T(
            'Nach erfolgreichem Bau: Mod(s) in den Mod-Ordner kopieren und im eigenen Profil "inselgenerator" aktivieren '
            '(das vorherige Profil wird gesichert).',
            'After a successful build: copy the mod(s) to the mods folder and enable them in the own profile '
            '"inselgenerator" (the previous profile is backed up).')).pack(side='left', padx=(14, 0))

        self.pool_frame = ttk.Frame(sf)
        self.pool_frame.pack(side='top', fill='x', pady=(8, 0))
        ttk.Label(self.pool_frame, text=T('Inseln je Größe n:', 'Islands per size n:')).pack(side='left')
        self.pool_n = tk.StringVar(value=str(self.settings.get('pool_n', 2)))
        gui_theme.tip(ttk.Spinbox(self.pool_frame, from_=1, to=10, textvariable=self.pool_n, width=4), T(
            'So viele bestandene Inseln je gewählter Größe kommen in den Pool (verworfene Kandidaten werden ersetzt).',
            'This many passed islands per chosen size go into the pool (rejected candidates are replaced).')).pack(side='left', padx=(4, 14))
        self.pool_sizes = {}
        self.pool_size_cb = {}
        want = self.settings.get('pool_sizes', ['S', 'M', 'L', 'XL'])
        for c in [c for c in CLASSES if c in POOL_ORDER]:
            v = tk.BooleanVar(value=c in want)
            self.pool_sizes[c] = v
            cb = ttk.Checkbutton(self.pool_frame, text=class_text(c), variable=v, command=self._mode_changed)
            cb.pack(side='left', padx=4)
            self.pool_size_cb[c] = cb

        self.mode_hint = tk.StringVar(value='')
        ttk.Label(sf, textvariable=self.mode_hint, wraplength=1100, justify='left', style='Hint.TLabel').pack(
            side='top', anchor='w', pady=(8, 0))
        code_row = ttk.Frame(sf)
        code_row.pack(side='top', fill='x', pady=(6, 0))
        ttk.Label(code_row, text=T('Seed-Code dieser Einstellung:', 'Seed code of this setting:')).pack(side='left')
        self.mode_code = tk.StringVar(value='')
        ttk.Entry(code_row, textvariable=self.mode_code, width=36, state='readonly', font='AnnoCode').pack(side='left', padx=6)
        ttk.Button(code_row, text=T('Kopieren', 'Copy'), command=lambda: self.copy_text(self.mode_code.get())).pack(side='left')

        bf = ttk.Frame(f)
        bf.pack(side='top', fill='x', pady=(10, 0))
        self.btn_mode = ttk.Button(bf, text=T('Starten', 'Start'), command=self.start_mode, style='Accent.TButton')
        self.btn_mode.pack(side='left', ipadx=14)
        ttk.Button(bf, text=T('Abbrechen', 'Cancel'), command=self.cancel, style='Danger.TButton').pack(side='left', padx=6)
        self.btn_mode_open = ttk.Button(bf, text=T('Ausgabeordner öffnen', 'Open output folder'), state='disabled',
                                        command=lambda: self.open_folder(self.mode_result.get('folder_abs')))
        self.btn_mode_open.pack(side='left', padx=6)
        self.btn_mode_install = ttk.Button(bf, text=T('Ins Spiel installieren ...', 'Install into the game ...'),
                                           state='disabled', command=lambda: self.install_folder(self.mode_result.get('folder_abs')))
        self.btn_mode_install.pack(side='left', padx=6)
        self.mode_result = {}
        self.mode_res_var = self._result_box(f)
        self.build_p5e_panel(f)                   # P5E: overall bar, one row per running build, rejects, compose now
        for v in (self.mode_seed, self.pool_n):
            v.trace_add('write', lambda *a: self._mode_changed())
        self._mode_changed()

    def _mode_changed(self):
        if not hasattr(self, 'mode_var'):
            return
        mode, dlc = self.mode_var.get(), self.dlc_var.get()
        for c in DLC_CLASSES:
            if c in self.pool_size_cb:
                self.pool_size_cb[c].configure(state='normal' if dlc else 'disabled')
        for w in self.pool_frame.winfo_children():
            if w not in self.pool_size_cb.values():
                w.configure(state='normal' if mode == 'pool' else 'disabled')
        for c, cb in self.pool_size_cb.items():
            if mode != 'pool':
                cb.configure(state='disabled')
        self.mode_seed_lbl.configure(text={'karte': T('Karten-Seed:', 'Map seed:'), 'pool': T('Pool-Seed:', 'Pool seed:'),
                                           'tamper': T('XL-Insel-Seed:', 'XL island seed:')}[mode])
        hint = {'karte': T('Layout (eine der 5 Latium-Vorlagen) und alle Inseln kommen nur aus dem Seed. Starter-/Normalplätze '
                           'XL/L/M/S werden mit generierten Inseln belegt, Piraten-/Händlerplätze bleiben original. '
                           + ('Mit Vulkan-DLC: vergrößerte Vorlage, Kontinent mit neuem Baubereich, 2 VM + 2 VS. ' if dlc else
                              'Ohne Vulkan-DLC: keine DLC-Inhalte in der Karte. ')
                           + 'Dauer: kalt 1-2 h (16-23 Inseln), aus dem Cache ca. 10 min (ZIP).',
                           'Layout (one of the 5 Latium templates) and all islands come from the seed only. Starter/normal '
                           'places XL/L/M/S get generated islands, pirate/trader places stay original. '
                           + ('With volcano DLC: enlarged template, continent with a new building area, 2 VM + 2 VS. ' if dlc else
                              'Without volcano DLC: no DLC content in the map. ')
                           + 'Time: cold 1-2 h (16-23 islands), from the cache about 10 min (ZIP).'),
                'pool': T('EIN Mod mit n Inseln je gewählter Größe, jede mit eigenem RandomIsland-Asset in der Original-Poolgruppe '
                          '(nichts wird ersetzt). Insel-Seeds 1000-1999 aus dem Pool-Seed. VM/VS nur mit Vulkan-DLC. '
                          'Dauer: ca. 6-10 min je neue Insel / Prozesse.',
                          'ONE mod with n islands per chosen size, each with its own RandomIsland asset in the original pool '
                          'group (nothing replaced). Island seeds 1000-1999 from the pool seed. VM/VS only with the volcano DLC. '
                          'Time: about 6-10 min per new island / processes.'),
                'tamper': T('Exportiert die XL-Insel des Seeds als Insel-Mod + Vorschaubild + TAMPER-Vorlage nach '
                            '"Generator TAMPER". Danach im Ausgabeordner "In TAMPER registrieren.cmd" ausführen, TAMPER neu '
                            'starten, "Place Custom Island". Nur XL (Spielvorlagen mit XL-Plätzen).',
                            'Exports the XL island of the seed as island mod + preview + TAMPER template to "Generator TAMPER". '
                            'Then run "In TAMPER registrieren.cmd" in the output folder, restart TAMPER, "Place Custom Island". '
                            'XL only (game templates with XL places).')}[mode]
        self.mode_hint.set(hint)
        self.mode_code.set(self._mode_code() or '')

    def _mode_sizes(self):
        dlc = self.dlc_var.get()
        # karte_r5 order (S, M, L, XL, VM, VS): the pool folder name and seed code do not depend on the click order
        return [c for c in POOL_ORDER if self.pool_sizes[c].get() and (dlc or c not in DLC_CLASSES)]

    def _mode_code(self):
        try:
            seed = int(self.mode_seed.get())
        except ValueError:
            return None
        mode = self.mode_var.get()
        try:
            if mode == 'karte':
                return seedcode.make('KARTEDLC' if self.dlc_var.get() else 'KARTE', seed)
            if mode == 'pool':
                sizes = self._mode_sizes()
                return seedcode.make('POOL', seed, n=int(self.pool_n.get()), sizes=sizes) if sizes else None
            return seedcode.make('XL', seed)
        except ValueError:
            return None

    def start_mode(self):
        if self.job is not None:
            messagebox.showinfo(T('Läuft', 'Running'), T('Es läuft bereits ein Vorgang.', 'A job is already running.'))
            return
        mode = self.mode_var.get()
        seed = self._int(self.mode_seed, 1, 999, T('Seed', 'Seed'))
        jobs = self._int(self.jobs_var, 1, 8, T('Prozesse', 'Processes'))
        if seed is None or jobs is None:
            return
        self.settings.update(mode=mode, mode_seed=seed, jobs=jobs)
        if mode == 'karte':
            args = [seed, '--jobs', jobs] + (['--dlc'] if self.dlc_var.get() else [])
            if self.dlc_var.get():
                args.append('--k-og')            # R2: continent always stays OG (no generated K)
        elif mode == 'pool':
            n = self._int(self.pool_n, 1, 10, 'n')
            sizes = self._mode_sizes()
            if n is None:
                return
            if not sizes:
                messagebox.showerror('Pool', T('Mindestens eine Größe wählen.', 'Choose at least one size.'))
                return
            self.settings.update(pool_n=n, pool_sizes=sizes)
            args = [seed, '--n', n, '--sizes', ','.join(sizes), '--jobs', jobs]
        else:
            if seed == 90:
                messagebox.showerror('Seed', T('Seed 90 ist reserviert.', 'Seed 90 is reserved.'))
                return
            args = [seed]
        self.settings['mode_autoinstall'] = bool(self.mode_autoinstall.get())
        self.save()
        self.mode_result = {}
        self.mode_res_var.set('')
        self.btn_mode_open.configure(state='disabled')
        self.btn_mode_install.configure(state='disabled')
        self.start_job(mode, seed, args)

    # ================================================================ tab: Batch & Galerie
    def build_gallery_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text=T('Batch & Galerie', 'Batch & gallery'))
        bf = ttk.LabelFrame(f, text=T('Nacht-Batch (im Hintergrund, bereits gebaute Seeds werden übernommen)',
                                      'Night batch (in the background, seeds already built are reused)'), padding=8)
        bf.pack(side='top', fill='x')
        ttk.Label(bf, text=T('Größe:', 'Size:')).pack(side='left')
        self.batch_cls = tk.StringVar(value=self.settings.get('batch_cls', 'XL'))
        self.batch_cls_cb = ttk.Combobox(bf, textvariable=self.batch_cls, values=CLASSES, width=5, state='readonly')
        self.batch_cls_cb.pack(side='left', padx=(4, 12))
        ttk.Label(bf, text=T('ab Seed:', 'from seed:')).pack(side='left')
        self.batch_from = tk.StringVar(value=str(self.settings.get('batch_from', 100)))
        ttk.Entry(bf, textvariable=self.batch_from, width=6).pack(side='left', padx=(4, 12))
        ttk.Label(bf, text=T('Anzahl:', 'Count:')).pack(side='left')
        self.batch_n = tk.StringVar(value=str(self.settings.get('batch_n', 50)))
        gui_theme.tip(ttk.Spinbox(bf, from_=1, to=500, textvariable=self.batch_n, width=5), T(
            'Seeds ab "ab Seed" nacheinander; schon gebaute werden übernommen. Fortschritt oben: "Insel k von N fertig".',
            'Seeds from "from seed" on; already built ones are reused. Progress at the top: "island k of N done".')).pack(side='left', padx=(4, 12))
        ttk.Label(bf, text=T('Prozesse:', 'Processes:')).pack(side='left')
        self.batch_jobs = tk.StringVar(value=str(self.settings.get('jobs', 3)))
        ttk.Spinbox(bf, from_=1, to=8, textvariable=self.batch_jobs, width=4).pack(side='left', padx=(4, 12))
        ttk.Button(bf, text=T('Batch starten', 'Start batch'), command=self.start_batch, style='Accent.TButton').pack(side='left', ipadx=8)
        ttk.Button(bf, text=T('Abbrechen', 'Cancel'), command=self.cancel, style='Danger.TButton').pack(side='left', padx=6)
        self.batch_est = tk.StringVar(value='')
        ttk.Label(bf, textvariable=self.batch_est, style='Hint.TLabel').pack(side='left', padx=8)
        for v in (self.batch_cls, self.batch_n, self.batch_jobs):
            v.trace_add('write', lambda *a: self._batch_estimate())
        self._batch_estimate()

        gf = ttk.LabelFrame(f, text=T('Galerie (alle gebauten Inseln der aktuellen Generator-Version)',
                                      'Gallery (all built islands of the current generator version)'), padding=8)
        gf.pack(side='top', fill='both', expand=True, pady=(8, 0))
        flt = ttk.Frame(gf)
        flt.pack(side='top', fill='x')
        ttk.Label(flt, text=T('Größe:', 'Size:')).pack(side='left')
        g = self.settings.get('gal_cls')
        self.gal_cls = tk.StringVar(value=g if g in CLASSES else T('alle', 'all'))
        cb = ttk.Combobox(flt, textvariable=self.gal_cls, values=(T('alle', 'all'),)+CLASSES, width=6, state='readonly')
        cb.pack(side='left', padx=(4, 12))
        cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_gallery())
        ttk.Label(flt, text=T('Herkunft:', 'Source:')).pack(side='left')           # P5E: current map / stock
        self.gal_src = tk.StringVar(value=P5E.source_label('all'))
        cb = ttk.Combobox(flt, textvariable=self.gal_src, values=[P5E.source_label(k) for k in P5E.SOURCES], width=14,
                          state='readonly')
        cb.pack(side='left', padx=(4, 12))
        cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_gallery())
        self.gal_fav = tk.BooleanVar(value=False)
        ttk.Checkbutton(flt, text=T('nur Favoriten', 'favourites only'), variable=self.gal_fav,
                        command=self.refresh_gallery).pack(side='left', padx=4)
        self.gal_pass = tk.BooleanVar(value=True)
        ttk.Checkbutton(flt, text=T('nur bestandene', 'passed only'), variable=self.gal_pass,
                        command=self.refresh_gallery).pack(side='left', padx=4)
        ttk.Label(flt, text=T('  min. Bauland:', '  min. building land:')).pack(side='left')
        self.gal_min_build = tk.StringVar(value='0')
        e = ttk.Entry(flt, textvariable=self.gal_min_build, width=7)
        e.pack(side='left', padx=4)
        e.bind('<Return>', lambda ev: self.refresh_gallery())
        ttk.Button(flt, text=T('Aktualisieren', 'Refresh'), command=self.refresh_gallery).pack(side='left', padx=8)
        self.gal_count = tk.StringVar(value='')
        ttk.Label(flt, textvariable=self.gal_count).pack(side='left', padx=8)
        fb = ttk.Frame(gf)
        fb.pack(side='bottom', fill='x', pady=(6, 0))
        self.fav_var = tk.StringVar(value='')
        ttk.Button(fb, text=T('Favoriten exportieren (Insel-Mods + ZIP)', 'Export favourites (island mods + ZIP)'),
                   command=self.export_favorites).pack(side='left')
        ttk.Button(fb, text=T('XL-Favoriten in Testwelt', 'XL favourites into test world'),
                   command=self.favorites_to_testworld).pack(side='left', padx=6)
        self.btn_fav_open = ttk.Button(fb, text=T('Ausgabeordner öffnen', 'Open output folder'), state='disabled',
                                       command=lambda: self.open_folder(self.fav_result.get('folder_abs')))
        self.btn_fav_open.pack(side='left', padx=6)
        self.btn_fav_install = ttk.Button(fb, text=T('Ins Spiel installieren ...', 'Install into the game ...'), state='disabled',
                                          command=lambda: self.install_folder(self.fav_result.get('folder_abs')))
        self.btn_fav_install.pack(side='left', padx=6)
        ttk.Label(fb, textvariable=self.fav_var, wraplength=700).pack(side='left', padx=8)
        self.fav_result = {}
        wrap = ttk.Frame(gf)
        wrap.pack(side='top', fill='both', expand=True, pady=(6, 0))
        self.build_gallery_detail(wrap)          # P5E: large preview + key figures of the clicked island
        self.gal_canvas = tk.Canvas(wrap, bg=gui_theme.CANVAS, highlightthickness=0)
        sb = ttk.Scrollbar(wrap, orient='vertical', command=self.gal_canvas.yview)
        self.gal_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.gal_canvas.pack(side='left', fill='both', expand=True)
        self.gal_canvas.bind('<Configure>', self._gal_resize)
        self.gal_inner = tk.Frame(self.gal_canvas, bg=gui_theme.CANVAS)
        self.gal_canvas.create_window(0, 0, anchor='nw', window=self.gal_inner)
        self.gal_inner.bind('<Configure>', lambda e: self.gal_canvas.configure(scrollregion=self.gal_canvas.bbox('all')))
        self.gal_canvas.bind_all('<MouseWheel>', self._gal_wheel)
        self.gal_photos = []
        self._update_fav_label()

    def _gal_wheel(self, ev):
        try:
            if self.main_tabs.index('current') == self.tab_index.get('gallery'):
                self.gal_canvas.yview_scroll(int(-ev.delta/120), 'units')
        except tk.TclError:
            pass

    def _batch_estimate(self):
        try:
            import gui_worker
            n, jobs = int(self.batch_n.get()), max(1, int(self.batch_jobs.get()))
            s = gui_worker.CLASS_SECONDS.get(self.batch_cls.get(), 500.)*n/jobs
            self.batch_est.set(T(f'Schätzung kalt: ca. {fmt_min(s)}', f'Estimate cold: about {fmt_min(s)}'))
        except (ValueError, ImportError):
            self.batch_est.set('')

    def start_batch(self):
        if self.job is not None:
            messagebox.showinfo(T('Läuft', 'Running'), T('Es läuft bereits ein Vorgang.', 'A job is already running.'))
            return
        cls = self.batch_cls.get()
        if cls in DLC_CLASSES and not self.dlc_var.get():
            messagebox.showerror(T('Vulkan-DLC', 'Volcano DLC'), T('VM/VS/K nur mit Haken "Vulkan-DLC".',
                                                                  'VM/VS/K only with the "volcano DLC" tick.'))
            return
        a = self._int(self.batch_from, 1, 1999, T('ab Seed', 'from seed'))
        n = self._int(self.batch_n, 1, 500, T('Anzahl', 'Count'))
        jobs = self._int(self.batch_jobs, 1, 8, T('Prozesse', 'Processes'))
        if None in (a, n, jobs):
            return
        b = min(1999, a+n-1)
        self.settings.update(batch_cls=cls, batch_from=a, batch_n=n, jobs=jobs)
        self.save()
        self.start_job('batch', a, [cls, f'{a}-{b}', '--jobs', jobs])

    def gallery_items(self):
        if self.ws is None:
            return []
        want = self.gal_cls.get() if hasattr(self, 'gal_cls') else 'XL'
        classes = CLASSES if want not in CLASSES else (want,)
        fav = set(self.favorites())
        try:
            min_b = int(self.gal_min_build.get() or 0)
        except ValueError:
            min_b = 0
        out = []
        for cls in classes:
            for d in sorted(class_root(self.ws, cls).glob('s[0-9][0-9][0-9]*')):
                try:
                    seed = int(d.name[1:])
                    g = json.loads(gui_preview.gate_file(d, cls).read_text())     # K: series.json
                except (ValueError, OSError):
                    continue
                key = self._fav_key(cls, seed)
                if self.gal_fav.get() and key not in fav:
                    continue
                if self.gal_pass.get() and not g.get('passed'):
                    continue
                v = g.get('values', {})
                b = v.get('buildable_land_tiles') or 0
                if b < min_b:
                    continue
                cc = ((v.get('city') or {}).get('compact') or {}).get('area')
                out.append(dict(cls=cls, seed=seed, dir=d, passed=bool(g.get('passed')), build=b,
                                mine=v.get('og_mine_sites'), river=v.get('og_river_sites'), city=cc,
                                kind=g.get('island_type'), fav=key in fav))
        # P5E: badges "on the current map" / stock free|used (P5C index), source filter; map islands first
        return P5E.decorate(out, self.p5e_on_map() if hasattr(self, 'p5e_on_map') else set(), P5E.stock_index(self.ws),
                            self.gal_src_key() if hasattr(self, 'gal_src_key') else 'all')

    def _thumb(self, d, size=150):
        src = None
        for f in gui_preview.preview_sources(d):        # VS/VM/K: volcanic material set when rendered
            if f.is_file():
                src = f
                break
        if src is None:
            return None
        try:
            source_id = hashlib.blake2s(os.fsencode(src), digest_size=8).hexdigest()
            cache = Path(self.thumb_dir)/f'{source_id}-{src.stat().st_mtime_ns}-{size}.png'
            if cache.is_file():
                return Image.open(cache)
            img = Image.open(src).convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            img.thumbnail((size, size))
            cache.parent.mkdir(parents=True, exist_ok=True)
            img.save(cache)
            return img
        except OSError:
            return None

    def _gal_cols(self):
        w = self.gal_canvas.winfo_width()
        if w < 200:
            w = self.root.winfo_width()-80 if self.root.winfo_width() > 400 else 1400
        return max(1, w//176)

    def _gal_resize(self, ev=None):
        cols = self._gal_cols()
        if cols != getattr(self, '_gal_ncols', None):
            self._gal_ncols = cols
            for i, cell in enumerate(getattr(self, 'gal_cells', [])):
                cell.grid_configure(row=i//cols, column=i % cols)

    def refresh_gallery(self):
        for w in self.gal_inner.winfo_children():
            w.destroy()
        self.gal_photos = []
        self.gal_cells = []
        items = self.gallery_items()
        self.settings['gal_cls'] = self.gal_cls.get()
        cols = self._gal_ncols = self._gal_cols()
        self.gal_count.set(T(f'{len(items)} Inseln', f'{len(items)} islands'))
        for i, it in enumerate(items):
            cell = tk.Frame(self.gal_inner, bg=gui_theme.PANEL, padx=4, pady=4, highlightthickness=1,
                            highlightbackground=gui_theme.BORDER)
            cell.grid(row=i//cols, column=i % cols, padx=4, pady=4, sticky='n')
            self.gal_cells.append(cell)
            img = self._thumb(it['dir'])
            if img is not None:
                ph = ImageTk.PhotoImage(img)
                self.gal_photos.append(ph)
                lb = tk.Label(cell, image=ph, bg=gui_theme.PANEL)
            else:
                lb = tk.Label(cell, text=T('(kein Bild)', '(no image)'), width=20, height=9, bg=gui_theme.PANEL, fg=gui_theme.DIM)
            lb.pack()
            top = tk.Frame(cell, bg=gui_theme.PANEL)
            top.pack(fill='x')
            star = tk.Label(top, text='★' if it['fav'] else '☆', fg=gui_theme.GOLD, bg=gui_theme.PANEL,
                            font=('Segoe UI Symbol', 14), cursor='hand2')
            star.pack(side='left')
            star.bind('<Button-1>', lambda e, it=it, s=star: self._toggle_fav(it, s))
            tk.Label(top, text=f"{it['cls']}-{it['seed']}", fg=gui_theme.FG, bg=gui_theme.PANEL,
                     font='AnnoBold').pack(side='left', padx=4)
            tk.Label(top, text=T('OK', 'OK') if it['passed'] else T('verworfen', 'rejected'),
                     fg=gui_theme.OK if it['passed'] else gui_theme.BAD, bg=gui_theme.PANEL).pack(side='right')
            info = T(f"Bauland {num(it['build'])}\nBerg/Fluss {it['mine']}/{it['river']}",
                     f"Building land {num(it['build'])}\nMine/river {it['mine']}/{it['river']}")
            if it['city']:
                info += T(f"\nStadtkern {num(it['city'])}", f"\nCity core {num(it['city'])}")
            tk.Label(cell, text=info, fg=gui_theme.LOG_FG, bg=gui_theme.PANEL, justify='left', font='AnnoSmall').pack(anchor='w')
            if hasattr(self, 'gallery_flags'):                     # P5E: map / stock badges
                self.gallery_flags(cell, it)
            children = cell.winfo_children()
            for widget in (cell, *children, *(w for child in children for w in child.winfo_children())):
                if widget is star:
                    continue
                widget.configure(cursor='hand2')
                widget.bind('<Button-1>', lambda e, it=it: self.open_in_single(it['cls'], it['seed'], it['dir']))
                widget.bind('<Button-3>', lambda e, it=it: self.show_island_detail(it))

    def _toggle_fav(self, it, star):
        it['fav'] = not it['fav']
        self.set_favorite(it['cls'], it['seed'], it['fav'])
        star.configure(text='★' if it['fav'] else '☆')
        self._update_fav_label()

    def _update_fav_label(self):
        fav = self.favorites()
        self.fav_var.set(T(f'Favoriten ({len(fav)}): ', f'Favourites ({len(fav)}): ') + ', '.join(fav[:30])
                         + (' ...' if len(fav) > 30 else ''))

    def open_in_single(self, cls, seed, directory):
        # ReleaseApp retries with the current size. An explicit selection supersedes its auto-retry.
        if getattr(self, 'gen_try', None) is not None:
            self.gen_try = None
        if cls in DLC_CLASSES and not self.dlc_var.get():
            self.dlc_var.set(True)
            self._dlc_changed(ask=False)
        if self.size() != cls:
            self.size_var.set(cls)
            self._size_changed()
        self.seed_var.set(str(seed))
        self.main_tabs.select(self.tab_index['single'])
        self.load_seed(seed, directory)

    def export_favorites(self):
        fav = self.favorites()
        if not fav:
            messagebox.showinfo(T('Favoriten', 'Favourites'), T('Noch keine Favoriten (Stern in der Galerie).',
                                                               'No favourites yet (star in the gallery).'))
            return
        if self.job is not None:
            return
        self.fav_result = {}
        self.start_job('favexport', 0, [','.join(fav)])

    def favorites_to_testworld(self):
        xl = [int(k.split('-')[1]) for k in self.favorites() if k.startswith('XL-')]
        if not xl:
            messagebox.showinfo(T('Testwelt', 'Test world'), T('Keine XL-Favoriten.', 'No XL favourites.'))
            return
        self.tw_seeds.set(','.join(str(s) for s in xl[:4]))
        self.main_tabs.select(self.tab_index['testworld'])

    # ================================================================ tab: Testwelt
    def build_testworld_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text=T('Testwelt', 'Test world'))
        ttk.Label(f, text=T('Testwelt auf Knopfdruck: die gewählten XL-Inseln werden FEST auf die XL-Startplätze einer '
                            'Latium-Vorlage gesetzt, damit man sie im ersten Spiel sofort findet (TAMPER-Kartenmod + '
                            'Insel-Mods). Nicht exportierte Seeds werden vorher exportiert.',
                            'Test world at the push of a button: the chosen XL islands are placed FIXED on the XL starter '
                            'places of a Latium template so they are found at once in the first game (TAMPER map mod + '
                            'island mods). Seeds not exported yet are exported first.'),
                  wraplength=1100, justify='left').pack(anchor='w')
        row = ttk.Frame(f)
        row.pack(side='top', fill='x', pady=(10, 0))
        ttk.Label(row, text=T('XL-Seeds / Insel-IDs (1-5, Komma):', 'XL seeds / island IDs (1-5, comma):'),
                  style='Big.TLabel').pack(side='left')
        self.tw_seeds = tk.StringVar(value=self.settings.get('tw_seeds', '13'))
        ttk.Entry(row, textvariable=self.tw_seeds, width=24, font='AnnoField').pack(side='left', padx=6)
        self.tw_avail = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.tw_avail, wraplength=1100, style='Hint.TLabel').pack(anchor='w', pady=(4, 0))
        self.debug_var = tk.BooleanVar(value=bool(self.settings.get('debug', False)))
        dbg = ttk.LabelFrame(f, text=T('R13 Debug-Testmodus', 'R13 debug test mode'), padding=8)
        dbg.pack(side='top', fill='x', pady=(10, 0))
        ttk.Checkbutton(dbg, text=T('Debug-Testmodus (nur für Tests)', 'Debug test mode (tests only)'),
                        variable=self.debug_var).pack(anchor='w')
        self.gatefail_var = tk.BooleanVar(value=bool(self.settings.get('allow_gate_fail', False)))   # N2
        ttk.Checkbutton(dbg, text=T('Auch Inseln ohne Gate-PASS (letzter Bauversuch, im Prüfbericht markiert)',
                                    'Also islands without gate PASS (last build attempt, marked in the report)'),
                        variable=self.gatefail_var).pack(anchor='w')
        ttk.Label(dbg, text=T('An: eigene Debug-Karte (Start an der GROESSTEN Insel, sie ist der einzige Startplatz; der '
                              'Kontinent K startet nie; Testplan.md zeigt Lage und Kontor jeder Insel), '
                              'eigener Debug-Mod: Kontor per Skript auf jeder Insel, Geld 1 Mrd. und Baumaterial am Lagerlimit, '
                              'alle römischen Gebäude freigeschaltet (Aquädukt sofort testbar). Getrennt von der normalen Mod - '
                              'nach dem Test im Reiter "Installierte Mods" deaktivieren oder deinstallieren. '
                              'Aus: normale Testwelt (generator_v3).',
                              'On: own debug map (start at the LARGEST island, it is the only starter place; the continent K '
                              'never starts; Testplan.md lists side and Kontor of every island), own debug '
                              'mod: Kontor placed by script on every island, money 1 billion and building material at the '
                              'storage limit, all Roman buildings unlocked (aqueduct testable at once). Separate from the normal '
                              'mod - disable or uninstall it in the "Installed mods" tab after the test. '
                              'Off: normal test world (generator_v3).'),
                  wraplength=1080, justify='left', style='Hint.TLabel').pack(anchor='w', pady=(4, 0))
        bf = ttk.Frame(f)
        bf.pack(side='top', fill='x', pady=(10, 0))
        ttk.Button(bf, text=T('Testwelt bauen', 'Build test world'), command=self.start_testworld, style='Accent.TButton').pack(side='left', ipadx=12)
        ttk.Button(bf, text=T('Abbrechen', 'Cancel'), command=self.cancel, style='Danger.TButton').pack(side='left', padx=6)
        self.btn_tw_open = ttk.Button(bf, text=T('Ausgabeordner öffnen', 'Open output folder'), state='disabled',
                                      command=lambda: self.open_folder(self.tw_result.get('folder_abs')))
        self.btn_tw_open.pack(side='left', padx=6)
        self.btn_tw_install = ttk.Button(bf, text=T('Ins Spiel installieren ...', 'Install into the game ...'), state='disabled',
                                         command=lambda: self.install_folder(self.tw_result.get('folder_abs')))
        self.btn_tw_install.pack(side='left', padx=6)
        self.tw_result = {}
        self.tw_res_var = self._result_box(f)
        self.refresh_testworld()

    def refresh_testworld(self):
        if self.ws is None:
            return
        pub = sorted(int(p.name[5:]) for p in (self.ws/'Generator Seeds').glob('Seed-[0-9][0-9][0-9]') if p.is_dir())
        self.tw_avail.set(T('Bereits exportierte XL-Seeds: ', 'XL seeds already exported: ') + (', '.join(map(str, pub)) or '-'))

    def start_testworld(self):
        if self.job is not None:
            return
        ids = testworld_ids(self.tw_seeds.get(), bool(self.debug_var.get()))
        if ids is None:
            messagebox.showerror(T('Testwelt', 'Test world'),
                                 T('1-5 XL-Seeds 1-999 (ohne 90), mit Komma getrennt; mit Debug-Testmodus auch Insel-IDs '
                                   'wie XL-0001, L-0001, M-0002, S-0003, VM-0001, VS-0001, K-0001.',
                                   '1-5 XL seeds 1-999 (not 90), comma separated; with the debug test mode also island IDs '
                                   'like XL-0001, L-0001, M-0002, S-0003, VM-0001, VS-0001, K-0001.'))
            return
        seeds = [int(i.split('-')[1]) for i in ids]
        self.settings.update(tw_seeds=self.tw_seeds.get(), debug=bool(self.debug_var.get()),
                             allow_gate_fail=bool(self.gatefail_var.get()))
        self.save()
        self.tw_result = {}
        self.btn_tw_open.configure(state='disabled')
        self.btn_tw_install.configure(state='disabled')
        arg = ','.join(ids) if self.debug_var.get() else ','.join(map(str, seeds))
        self.start_job('testworld', seeds[0], [arg] + testworld_flags(bool(self.debug_var.get()),
                                                                       bool(self.gatefail_var.get())))

    # ================================================================ tab: installed mods
    def build_mods_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text=T('Installierte Mods', 'Installed mods'))
        self.mods_prof_var = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.mods_prof_var, style='Big.TLabel').pack(anchor='w')
        ttk.Label(f, text=T('Alle vom Inselgenerator erzeugten Mods im Mod-Ordner. Deinstallieren VERSCHIEBT den Ordner in den '
                            'Sicherungsordner (nichts wird gelöscht) und deaktiviert ihn im aktiven Profil; jede Profiländerung '
                            'legt vorher eine Kopie des Profils an. Anno vorher beenden.',
                            'All mods created by the island generator in the mods folder. Uninstall MOVES the folder to the '
                            'backup folder (nothing is deleted) and disables it in the active profile; every profile change '
                            'copies the profile first. Close Anno first.'),
                  wraplength=1100, justify='left', style='Hint.TLabel').pack(anchor='w', pady=(2, 6))
        self.mods_tree = ttk.Treeview(f, columns=('folder', 'id', 'kind', 'state', 'ver'), show='headings', height=18,
                                      selectmode='extended')
        for c, t, w in (('folder', T('Ordner', 'Folder'), 380), ('id', 'ModID', 280), ('kind', T('Art', 'Kind'), 90),
                        ('state', T('Im aktiven Profil', 'In active profile'), 170), ('ver', 'Version', 70)):
            self.mods_tree.heading(c, text=t)
            self.mods_tree.column(c, width=w, anchor='w')
        self.mods_tree.tag_configure('on', foreground=gui_theme.OK)
        self.mods_tree.tag_configure('off', foreground=gui_theme.WARN)
        self.mods_tree.pack(side='top', fill='both', expand=True)
        bf = ttk.Frame(f)
        bf.pack(side='top', fill='x', pady=(8, 0))
        ttk.Button(bf, text=T('Aktualisieren', 'Refresh'), command=self.refresh_mods).pack(side='left')
        ttk.Button(bf, text=T('Aktivieren', 'Enable'), command=lambda: self._mods_action('enable')).pack(side='left', padx=6)
        ttk.Button(bf, text=T('Deaktivieren', 'Disable'), command=lambda: self._mods_action('disable')).pack(side='left')
        ttk.Button(bf, text=T('Deinstallieren (verschieben)', 'Uninstall (move away)'),
                   command=lambda: self._mods_action('uninstall')).pack(side='left', padx=6)
        ttk.Button(bf, text=T('Mod-Ordner öffnen', 'Open mods folder'),
                   command=lambda: self.open_folder(self.mods_dir)).pack(side='left')
        ttk.Button(bf, text=T('Sicherungsordner öffnen', 'Open backup folder'),
                   command=lambda: self.open_folder(self.backup_root())).pack(side='left', padx=6)
        self.mods_msg = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.mods_msg, wraplength=1100, justify='left').pack(anchor='w', pady=(6, 0))

    def state_text(self, st):
        return {'enabled': T('aktiv', 'enabled'), 'disabled': T('deaktiviert', 'disabled'),
                'new': T('aktiv (EnableNewMods)', 'enabled (EnableNewMods)'),
                'absent': T('nicht im Profil (aus)', 'not in profile (off)'),
                'no-profile': T('kein aktives Profil', 'no active profile')}.get(st, st)

    def refresh_mods(self):
        t = self.mods_tree
        t.delete(*t.get_children())
        if self.mods_dir is None:
            self.mods_prof_var.set(T('Mod-Ordner nicht gefunden.', 'Mods folder not found.'))
            return
        prof, mods = gui_mods.list_mods(self.mods_dir)
        self.mods_prof_var.set(T(f'Aktives Mod-Profil: {prof or "(keins - Spiel startet ohne Mods)"}   |   {len(mods)} Generator-Mods',
                                 f'Active mod profile: {prof or "(none - the game starts without mods)"}   |   {len(mods)} generator mods'))
        kinds = {'map': T('Karte', 'map'), 'island': T('Insel', 'island'), 'debug': 'Debug', 'other': T('sonstige', 'other')}
        for m in mods:
            on = m['state'] in ('enabled', 'new')
            t.insert('', 'end', iid=m['path'], values=(m['folder'], m['mod_id'], kinds.get(m['kind'], m['kind']),
                                                       self.state_text(m['state']), m['version']),
                     tags=('on' if on else 'off',))

    def _mods_action(self, action):
        sel = list(self.mods_tree.selection())
        if not sel:
            messagebox.showinfo(T('Mods', 'Mods'), T('Bitte Mods in der Liste wählen.', 'Please select mods in the list.'))
            return
        names = '\n'.join(Path(p).name for p in sel)
        if action == 'uninstall':
            if not messagebox.askyesno(T('Deinstallieren', 'Uninstall'),
                                       T(f'{len(sel)} Mod(s) aus dem Mod-Ordner nach\n{self.backup_root()}\\uninstalled\n'
                                         f'VERSCHIEBEN (nicht löschen) und im Profil deaktivieren?\n\n{names}\n\nAnno vorher beenden.',
                                         f'MOVE {len(sel)} mod(s) out of the mods folder to\n{self.backup_root()}\\uninstalled\n'
                                         f'(not deleted) and disable them in the profile?\n\n{names}\n\nClose Anno first.')):
                return
        msgs = []
        for p in sel:
            try:
                mid = gui_mods.mod_id(p)
                if action == 'enable':
                    r = gui_mods.activate_mod(self.mods_dir, mid, self.backup_root())
                    msgs.append(f'{mid}: ' + self.profile_text(r))
                elif action == 'disable':
                    r = gui_mods.deactivate_mod(self.mods_dir, mid, self.backup_root())
                    msgs.append(f'{mid}: ' + self.profile_text(r))
                else:
                    r = gui_mods.uninstall(p, self.mods_dir, self.backup_root(), self.app_dir/'install-log.jsonl')
                    msgs.append(T(f'{Path(p).name}: verschoben nach {r["moved_to"]}; ', f'{Path(p).name}: moved to {r["moved_to"]}; ')
                                + self.profile_text(r['profile']))
            except Exception as e:                       # shown in the GUI
                msgs.append(f'{Path(p).name}: {T("FEHLER", "ERROR")} {type(e).__name__}: {e}')
        self.mods_msg.set('\n'.join(msgs))
        self.log_line('mods '+action+': '+' | '.join(msgs))
        self.refresh_mods()

    def profile_text(self, p):
        st = p.get('status')
        if p.get('own') and st in ('enabled', 'created', 'already-enabled'):
            prev, bak = p.get('previous'), p.get('backup') or p.get('backup_profile_txt')
            return (T(f'im eigenen Mod-Profil "{p.get("profile")}" aktiviert', f'enabled in the own mod profile "{p.get("profile")}"')
                    + (T(f'; Profil ist jetzt aktiv (vorher "{prev}", im Spiel unter Mods zurückwechselbar)',
                         f'; profile is active now (before: "{prev}", switch back under Mods in the game)')
                       if p.get('switched') and prev else
                       T('; Profil ist jetzt aktiv', '; profile is active now') if p.get('switched') else '')
                    + (T(f' (Sicherung: {bak})', f' (backup: {bak})') if bak else ''))
        if st in ('enabled', 'created'):
            return T(f'im aktiven Profil "{p.get("profile")}" aktiviert (Profil-Sicherung: {p.get("backup") or "-"})',
                     f'enabled in the active profile "{p.get("profile")}" (profile backup: {p.get("backup") or "-"})')
        if st == 'already-enabled':
            return T(f'im aktiven Profil "{p.get("profile")}" bereits aktiv', f'already enabled in the active profile "{p.get("profile")}"')
        if st == 'disabled':
            return T(f'im Profil "{p.get("profile")}" deaktiviert', f'disabled in profile "{p.get("profile")}"')
        if st == 'already-disabled':
            return T('im Profil nicht aktiv', 'not enabled in the profile')
        if st == 'no-active-profile':
            return T('kein aktives Mod-Profil (mods/profile.txt) - im Spiel unter Mods ein Profil wählen',
                     'no active mod profile (mods/profile.txt) - choose a profile under Mods in the game')
        return T('Profil nicht geändert: ', 'profile not changed: ') + str(p.get('error', st))

    # ================================================================ install all mods of an output folder
    def install_folder(self, folder):
        if not folder:
            return
        folder = Path(folder)
        mods = sorted(p.parent for p in folder.glob('*/modinfo.json'))
        if not mods:
            messagebox.showinfo(T('Installieren', 'Install'), T('Keine Mod-Ordner gefunden.', 'No mod folders found.'))
            return
        if not self._ensure_mods_dir():
            return
        names = '\n'.join(m.name for m in mods)
        exist = [m.name for m in mods if (self.mods_dir/m.name).exists()]
        note = T(f'\n\nVorhanden (werden nach {self.backup_root()} verschoben, nicht gelöscht):\n' + '\n'.join(exist),
                 f'\n\nExisting (moved to {self.backup_root()}, not deleted):\n' + '\n'.join(exist)) if exist else ''
        if not messagebox.askyesno(T('Installieren', 'Install'),
                                   T(f'{len(mods)} Mod(s) nach {self.mods_dir} kopieren und im aktiven Profil aktivieren?\n\n{names}{note}\n\nAnno vorher beenden.',
                                     f'Copy {len(mods)} mod(s) to {self.mods_dir} and enable them in the active profile?\n\n{names}{note}\n\nClose Anno first.')):
            return
        self.install_many(mods)

    def install_many(self, mods, done_cb=None):
        self.stage_var.set(T('Installiere ...', 'Installing ...'))
        out = []

        def work():
            for m in mods:
                try:
                    e = self.do_install(m, self.mods_dir, self.backup_root(), self.app_dir/'install-log.jsonl')
                    mid = gui_mods.mod_id(e['target'])
                    if self.settings.get('own_profile', True):     # R1: own profile 'inselgenerator', made active
                        e['profile'] = gui_mods.use_own_profile(self.mods_dir, mid, self.backup_root())
                    elif 'profile' not in e:          # the release install_mod enables the mod itself (appenv)
                        e['profile'] = gui_mods.activate_mod(self.mods_dir, mid, self.backup_root())
                    out.append(e)
                except Exception as ex:                  # shown in the GUI
                    out.append(dict(target=str(m), error=f'{type(ex).__name__}: {ex}'))
        th = threading.Thread(target=work, daemon=True)
        th.start()

        def wait():
            if th.is_alive():
                self.root.after(300, wait)
                return
            lines = []
            for e in out:
                if 'error' in e:
                    lines.append(f'{Path(e["target"]).name}: {T("FEHLER", "ERROR")} {e["error"]}')
                else:
                    lines.append(T(f'Installiert: {e["target"]} ({e["files"]} Dateien); ', f'Installed: {e["target"]} ({e["files"]} files); ')
                                 + self.profile_text(e['profile'])
                                 + (T(f'; alter Ordner gesichert: {e["backup"]}', f'; old folder saved: {e["backup"]}') if e.get('backup') else ''))
                self.log_line(T('installiert ', 'installed ')+json.dumps(e, ensure_ascii=False))
            err = any('error' in e for e in out)
            self.stage_var.set(T('Installation fehlgeschlagen.', 'Installation failed.') if err else
                               T(f'{len(out)} Mod(s) installiert.', f'{len(out)} mod(s) installed.'))
            msg = '\n'.join(lines)
            (messagebox.showerror if err else messagebox.showinfo)(T('Installieren', 'Install'),
                                                                   msg+T('\n\nAnno neu starten.', '\n\nRestart Anno.'))
            if done_cb:
                done_cb(msg)
            if hasattr(self, 'mods_tree'):
                self.refresh_mods()
        wait()

    def open_folder(self, p):
        if p and Path(p).is_dir():
            os.startfile(str(p))

    def copy_text(self, text):
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            short = text if len(text) < 80 and '\n' not in text else text.strip().splitlines()[0][:60]+' ...'
            self.stage_var.set(T(f'Kopiert: {short}', f'Copied: {short}'))

    # ================================================================ job results of the extra kinds
    def ext_job_done(self, kind, res, ok):
        if kind in ('karte', 'pool', 'tamper'):
            self.mode_result = res or {}
            if ok:
                txt = T(f'Fertig: {res.get("folder_abs")}', f'Done: {res.get("folder_abs")}')
                if res.get('all_checks_passed') is not None:
                    txt += T('   |   Offline-Prüfungen: ', '   |   Offline checks: ') + (
                        T('alle bestanden', 'all passed') if res.get('all_checks_passed') else T('NICHT alle bestanden', 'NOT all passed'))
                if res.get('seed_code'):
                    txt += T(f'\nSeed-Code: {res["seed_code"]}', f'\nSeed code: {res["seed_code"]}')
                if res.get('mods'):
                    txt += T(f'\n{len(res["mods"])} Mod-Ordner', f'\n{len(res["mods"])} mod folders')
                if kind == 'tamper':
                    txt += T('\nTAMPER: im Ordner "In TAMPER registrieren.cmd" ausführen, TAMPER neu starten.',
                             '\nTAMPER: run "In TAMPER registrieren.cmd" in the folder, restart TAMPER.')
                self.mode_res_var.set(txt)
                self.btn_mode_open.configure(state='normal')
                self.btn_mode_install.configure(state='normal')
                if kind in ('karte', 'pool') and getattr(self, 'mode_autoinstall', None) is not None                         and self.mode_autoinstall.get() and res.get('folder_abs') and self._ensure_mods_dir():
                    mods = sorted(p.parent for p in Path(res['folder_abs']).glob('*/modinfo.json'))
                    if mods:                         # R2: pool / map straight into the game (own profile)
                        self.install_many(mods)
            return (T('Fertig: ', 'Done: ') + str(res.get('folder_abs'))) if ok else None
        if kind == 'batch':
            if ok:
                self.refresh_gallery()
                return T(f'Batch fertig: {res["passed"]} von {len(res["seeds"])} bestanden ({res["fits"]} passen auf den Kartenplatz).',
                         f'Batch done: {res["passed"]} of {len(res["seeds"])} passed ({res["fits"]} fit the map place).')
            self.refresh_gallery()
            return None
        if kind == 'favexport':
            self.fav_result = res or {}
            if ok:
                self.fav_var.set(T(f'Exportiert: {res["folder_abs"]} (ZIP {res["zip_bytes"]/1e6:.0f} MB)',
                                   f'Exported: {res["folder_abs"]} (ZIP {res["zip_bytes"]/1e6:.0f} MB)'))
                self.btn_fav_open.configure(state='normal')
                self.btn_fav_install.configure(state='normal')
            return None
        if kind == 'testworld':
            self.tw_result = res or {}
            if ok:
                chk = res.get('all_checks_passed', (res.get('check') or {}).get('all_checks_passed'))
                txt = T(f'Fertig: {res.get("folder_abs")}', f'Done: {res.get("folder_abs")}')
                if chk is not None:
                    txt += T('   |   Offline-Prüfungen: ', '   |   Offline checks: ') + (T('bestanden', 'passed') if chk else T('NICHT bestanden', 'NOT passed'))
                if res.get('debug'):
                    txt += T('\nDebug-Testmodus: nach dem Test den Debug-Mod im Reiter "Installierte Mods" deaktivieren.',
                             '\nDebug test mode: disable the debug mod in the "Installed mods" tab after the test.')
                self.tw_res_var.set(txt)
                self.btn_tw_open.configure(state='normal')
                self.btn_tw_install.configure(state='normal')
                self.refresh_testworld()
            return None
        return None
