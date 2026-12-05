"""P5E (tester 28.11.): tkinter part of the map-build progress and the live gallery (mixed into generator_gui.App).
Model and texts: gui_p5e.  Everything here is fed by worker events from App.poll - no file polling in the main loop
(the gallery reads the seed folders only when it is rebuilt: filter change, refresh, a new finished island)."""
import json
import time
import tkinter as tk
from tkinter import ttk, messagebox

from PIL import Image, ImageTk

import gui_p5e as P5E
import gui_preview
import gui_theme
from gui_i18n import T, num


class P5EMixin:
    # ------------------------------------------------------------ map build panel (tab "Karte / Pool / TAMPER")
    def build_p5e_panel(self, parent):
        self.p5e = P5E.MapProgress()
        self.p5e_last = P5E.MapProgress()          # islands of the last map job stay marked "on the current map"
        box = ttk.LabelFrame(parent, text=T('Kartenbau - Fortschritt', 'Map build - progress'), padding=8)
        box.pack(side='top', fill='both', expand=True, pady=(8, 0))
        top = ttk.Frame(box)
        top.pack(side='top', fill='x')
        self.p5e_head = tk.StringVar(value=T('Kein Kartenbau aktiv.', 'No map build running.'))
        ttk.Label(top, textvariable=self.p5e_head, style='Big.TLabel').pack(side='left')
        self.btn_compose = ttk.Button(top, text=T('Mit fertigen Inseln jetzt zusammensetzen', 'Compose now with the finished islands'),
                                      command=self.compose_now, state='disabled', style='Accent.TButton')
        self.btn_compose.pack(side='right')
        gui_theme.tip(self.btn_compose, T(
            'Startet keinen neuen Bau mehr, beendet die laufenden Bauten und packt die Karte sofort mit den fertigen Inseln. '
            'Nicht gefüllte Spielerplätze werden entfernt (KARTE_DROP_UNFILLED); mit "Kontinent OG" bleibt der Kontinent original. '
            'Abgebrochene Inseln werden beim nächsten Lauf neu gebaut.',
            'Starts no new build, stops the running builds and packs the map at once with the finished islands. Unfilled '
            'player places are removed (KARTE_DROP_UNFILLED); with "OG continent" the continent stays original. Stopped '
            'islands are rebuilt next time.'))
        self.p5e_bar = ttk.Progressbar(box, maximum=1000, style='Horizontal.TProgressbar')
        self.p5e_bar.pack(side='top', fill='x', pady=(6, 4))
        self.p5e_eta = tk.StringVar(value='')
        ttk.Label(box, textvariable=self.p5e_eta, style='Hint.TLabel').pack(side='top', anchor='w')
        mid = ttk.Frame(box)
        mid.pack(side='top', fill='both', expand=True, pady=(6, 0))
        lf = ttk.Frame(mid)
        lf.pack(side='left', fill='both', expand=True)
        ttk.Label(lf, text=T('Laufende Bauten', 'Running builds')).pack(side='top', anchor='w')
        cols = ('island', 'stage', 'runtime', 'since')
        self.p5e_tree = ttk.Treeview(lf, columns=cols, show='headings', height=5)
        for c, de, en, w in (('island', 'Insel (Klasse-Seed)', 'Island (class-seed)', 170), ('stage', 'Stufe', 'Stage', 260),
                             ('runtime', 'Laufzeit', 'Runtime', 110), ('since', 'in Stufe seit', 'In stage for', 110)):
            self.p5e_tree.heading(c, text=T(de, en))
            self.p5e_tree.column(c, width=w, anchor='w')
        self.p5e_tree.pack(side='top', fill='both', expand=True)
        rf = ttk.Frame(mid)
        rf.pack(side='left', fill='both', expand=True, padx=(12, 0))
        ttk.Label(rf, text=T('Verworfene Kandidaten', 'Rejected candidates')).pack(side='top', anchor='w')
        self.p5e_rej = tk.Listbox(rf, height=6, bg=gui_theme.PANEL, fg=gui_theme.LOG_FG, highlightthickness=0,
                                  borderwidth=0, font='AnnoSmall')
        self.p5e_rej.pack(side='top', fill='both', expand=True)

    def p5e_reset(self, kind):
        if kind in ('karte', 'pool'):
            self.p5e = P5E.MapProgress()
            self.p5e_kind = kind
            self.p5e_tree.delete(*self.p5e_tree.get_children())
            self.p5e_rej.delete(0, 'end')
            self.p5e_head.set(T('Kartenbau startet ...', 'Map build starting ...') if kind == 'karte'
                              else T('Pool-Bau startet ...', 'Pool build starting ...'))
            self.btn_compose.configure(state='normal' if kind == 'karte' else 'disabled')

    def p5e_active(self):
        return self.job is not None and self.job_kind in ('karte', 'pool')

    def p5e_feed(self, ev):
        """Every worker event of a map / pool job (from App.poll)."""
        if not self.p5e_active():
            return
        ch = self.p5e.feed(ev)
        if 'rejects' in ch:
            self.p5e_rej.insert(0, P5E.reject_line(ev['reject']))
            self.log_line('  '+P5E.reject_line(ev['reject']))
        if 'gallery' in ch:
            i = ev['island']
            self.log_line('  ' + T(f'{i["id"]} fertig', f'{i["id"]} done') + {
                'vorrat': T(' (aus dem Vorrat)', ' (from the stock)'), 'cache': T(' (aus dem Cache)', ' (from the cache)')
            }.get(i.get('source'), ' - ' + P5E.fmt_s(i.get('seconds'))))
            self.gallery_soon()
        if 'compose' in ev:
            self.btn_compose.configure(state='disabled')
            self.log_line(T(f'> Jetzt zusammensetzen: {ev["compose"].get("stopped", 0)} laufende Bauten beendet, '
                            'nicht gefüllte Plätze werden entfernt.',
                            f'> Compose now: {ev["compose"].get("stopped", 0)} running builds stopped, unfilled places '
                            'are removed.'))
        if ch:
            self.p5e_tick(ch)

    def p5e_tick(self, ch=None):
        """Runtime column, bar and ETA (every GUI tick while a map / pool job runs; no file access)."""
        if not hasattr(self, 'p5e') or not self.p5e_active():
            return
        m, now = self.p5e, time.time()
        rows = m.rows(now)
        have = set(self.p5e_tree.get_children())
        want = {r['id'] for r in rows}
        for iid in have-want:
            self.p5e_tree.delete(iid)
        for r in rows:
            st = ' > '.join(('[' + P5E.stage_label(s) + ']') if s == r['stage'] else P5E.stage_label(s) for s in P5E.STAGES)
            vals = (r['id'], st, P5E.fmt_s(r['runtime_s']), P5E.fmt_s(r['stage_s']))
            if r['id'] in have:
                self.p5e_tree.item(r['id'], values=vals)
            else:
                self.p5e_tree.insert('', 'end', iid=r['id'], values=vals)
        self.p5e_bar['value'] = int(m.fraction()*1000)
        what = T('Karte', 'Map') if getattr(self, 'p5e_kind', 'karte') == 'karte' else T('Pool', 'Pool')
        if m.compose == 'requested':
            self.p5e_head.set(T(f'{what}: wird mit {m.done} von {m.total} Inseln zusammengesetzt ...',
                                f'{what}: composing with {m.done} of {m.total} islands ...'))
        elif m.total:
            self.p5e_head.set(T(f'{what}: {m.done} von {m.total} Inseln fertig  ·  {len(rows)} Bauten laufen  ·  '
                                f'{len(m.rejects)} verworfen',
                                f'{what}: {m.done} of {m.total} islands done  ·  {len(rows)} builds running  ·  '
                                f'{len(m.rejects)} rejected'))
        eta = m.eta(now)
        src = {}
        for i in m.islands.values():
            src[i.get('source')] = src.get(i.get('source'), 0)+1
        hits = T(f'Vorrat {src.get("vorrat", 0)}, Cache {src.get("cache", 0)}, neu gebaut {src.get("build", 0)}',
                 f'stock {src.get("vorrat", 0)}, cache {src.get("cache", 0)}, newly built {src.get("build", 0)}')
        if eta is not None:
            self.p5e_eta.set(T(f'{P5E.fmt_s(now-m.t0)} vergangen  ·  Restzeit ca. {P5E.fmt_s(eta)} (Zeitmodell P5D, mit den '
                               f'echten Bauzeiten nachgeführt)  ·  {hits}',
                               f'{P5E.fmt_s(now-m.t0)} elapsed  ·  about {P5E.fmt_s(eta)} left (P5D time model, updated '
                               f'with the real build times)  ·  {hits}'))

    def p5e_job_done(self):
        if hasattr(self, 'p5e') and self.p5e.islands:
            self.p5e_last = self.p5e
        if hasattr(self, 'btn_compose'):
            self.btn_compose.configure(state='disabled')
            self.p5e_tree.delete(*self.p5e_tree.get_children())
        self.gallery_soon()

    def compose_now(self):
        if self.job is None or self.job_kind != 'karte':
            return
        if not getattr(self, '_screenshot_mode', False) and not messagebox.askyesno(
                T('Jetzt zusammensetzen', 'Compose now'),
                T(f'Die Karte jetzt mit den {self.p5e.done} fertigen Inseln zusammensetzen?\n\nLaufende Bauten werden beendet, '
                  'nicht gefüllte Spielerplätze entfernt.',
                  f'Compose the map now with the {self.p5e.done} finished islands?\n\nRunning builds are stopped, unfilled '
                  'player places removed.')):
            return
        try:
            self.job.proc.stdin.write('compose\n')
            self.job.proc.stdin.flush()
        except (OSError, ValueError, AttributeError) as e:
            self.log_line(T('Zusammensetzen nicht möglich: ', 'Compose not possible: ')+repr(e))
            return
        self.btn_compose.configure(state='disabled')
        self.p5e.compose = 'requested'
        self.p5e_tick()

    # ------------------------------------------------------------ live gallery
    def p5e_on_map(self):
        m = self.p5e if self.p5e_active() and getattr(self, 'p5e', None) is not None and self.p5e.islands else \
            getattr(self, 'p5e_last', None)
        return m.on_map() if m is not None else set()

    def gallery_soon(self):
        """A finished island: rebuild the gallery once (debounced) - only then the seed folders are read."""
        if not hasattr(self, 'gal_inner') or getattr(self, '_gal_after', None):
            return

        def run():
            self._gal_after = None
            self.refresh_gallery()
        self._gal_after = self.root.after(700, run)

    def gal_src_key(self):
        v = self.gal_src.get() if hasattr(self, 'gal_src') else ''
        return next((k for k in P5E.SOURCES if P5E.source_label(k) == v), 'all')

    def gallery_flags(self, parent, it):
        """Badges of a tile: on the current map / stock free / stock used."""
        row = tk.Frame(parent, bg=gui_theme.PANEL)
        row.pack(fill='x')
        if it.get('on_map'):
            tk.Label(row, text=T('● auf aktueller Karte', '● on the current map'), fg=gui_theme.GOLD, bg=gui_theme.PANEL,
                     font='AnnoSmall').pack(side='left')
        if it.get('stock'):
            tk.Label(row, text=T('Vorrat frei', 'stock free') if it['stock'] == 'free' else T('Vorrat benutzt', 'stock used'),
                     fg=gui_theme.OK if it['stock'] == 'free' else gui_theme.DIM, bg=gui_theme.PANEL,
                     font='AnnoSmall').pack(side='right')

    def build_gallery_detail(self, parent):
        d = tk.Frame(parent, bg=gui_theme.PANEL, width=560, highlightthickness=1, highlightbackground=gui_theme.BORDER)
        d.pack(side='right', fill='y', padx=(8, 0))
        d.pack_propagate(False)
        tk.Label(d, text=T('Klick: Einzelansicht. Rechtsklick: Galeriedetails.',
                          'Click: single view. Right-click: gallery details.'),
                 bg=gui_theme.PANEL, fg=gui_theme.DIM).pack(side='top', pady=(6, 0))
        self.gal_det_title = tk.Label(d, text='', bg=gui_theme.PANEL, fg=gui_theme.GOLD, font='AnnoBold')
        self.gal_det_title.pack(side='top', pady=(6, 0))
        self.gal_det_txt = tk.Label(d, text='', bg=gui_theme.PANEL, fg=gui_theme.FG, justify='left', anchor='w',
                                    font='AnnoSmall')
        self.gal_det_txt.pack(side='bottom', fill='x', padx=12)
        self.gal_det_img = tk.Label(d, bg=gui_theme.PANEL, fg=gui_theme.DIM, wraplength=500)
        self.gal_det_img.pack(side='top', pady=(4, 4))

    def show_island_detail(self, it):
        """Large preview + key figures of a gallery island (gate.json / series.json of its seed folder)."""
        img = None
        for f in gui_preview.preview_sources(it['dir'], it['cls']):
            if f.is_file():
                try:
                    img = Image.open(f).convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    img.thumbnail((400, 400))
                    break
                except OSError:
                    img = None
        if img is not None:
            self._gal_det_photo = ImageTk.PhotoImage(img)
            self.gal_det_img.configure(image=self._gal_det_photo, text='')
        else:
            self._gal_det_photo = None
            self.gal_det_img.configure(image='', text=T('(kein Vorschaubild)', '(no preview)'))
        try:
            g = json.loads(gui_preview.gate_file(it['dir'], it['cls']).read_text())
        except (OSError, ValueError):
            g = {}
        v = g.get('values', {})
        ev = next((i for m in (getattr(self, 'p5e', None), getattr(self, 'p5e_last', None)) if m is not None
                   for i in m.islands.values() if (i['cls'], i['seed']) == (it['cls'], it['seed'])), {})
        sl = ev.get('slots') or {}
        fit = (ev.get('fit') or {}).get('overhang')
        lines = [
            (T('Insel', 'Island'), f"{it['cls']}-{it['seed']:04d}"),
            (T('Klasse / Seed', 'Class / seed'), f"{it['cls']} / {it['seed']}"),
            (T('Inseltyp', 'Island type'), str(it.get('kind') or g.get('island_type') or '-')),
            (T('Bauplatz (Kacheln)', 'Building land (tiles)'), num(it.get('build') or 0)),
            (T('Stadtkern', 'City core'), num(it['city']) if it.get('city') else '-'),
            (T('Minen-Slots (OG-Plätze)', 'Mine slots (OG sites)'), str(sl.get('mine', it.get('mine')))),
            (T('Fluss-Slots (OG-Plätze)', 'River slots (OG sites)'), str(sl.get('river', it.get('river')))),
            (T('Prüfung', 'Gate'), T('bestanden', 'passed') if it.get('passed') else T('nicht bestanden', 'failed')),
            (T('Platz-Passung', 'Place fit'), T(f'Überhang {fit}', f'overhang {fit}') if fit is not None else '-'),
            (T('Auf aktueller Karte', 'On the current map'), T('ja', 'yes') if it.get('on_map') else T('nein', 'no')),
            (T('Vorrat', 'Stock'), {'free': T('frei', 'free'), 'used': T('benutzt', 'used')}.get(it.get('stock'), '-')),
        ]
        if ev.get('source'):
            lines.append((T('Herkunft', 'Source'), {'vorrat': T('Vorrat', 'stock'), 'cache': T('Cache', 'cache'),
                                                     'build': T('neu gebaut', 'newly built')}[ev['source']]
                          + (f" ({P5E.fmt_s(ev.get('seconds'))})" if ev['source'] == 'build' else '')))
        self.gal_det_title.configure(text=f"{it['cls']}-{it['seed']:04d}" + (T('  ·  auf aktueller Karte', '  ·  on the current map')
                                                                           if it.get('on_map') else ''))
        self.gal_det_txt.configure(text='\n'.join(f'{k}:  {v_}' for k, v_ in lines))
