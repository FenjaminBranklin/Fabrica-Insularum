"""R2b (0.12.1): the 'Advanced' window for players, after the tester's second test (directive debbb14, 03.12.).

The full window stays as in the working folder (generator_gui.py / gui_tabs.py); this module only rearranges it
after it was built (also after a language switch):

* upper tool bar (size / seed / generate) larger and clearer: 'Generate island and view' (the island is shown when
  it passed), 'Generate + add to game', 'View' (load a built seed); developer switches (random-seed button)
  hidden - an empty seed field means a random seed;
* progress area (headline, step chips, bar) larger;
* the settings block of the pool / map tab compact: no long hint text (now a tooltip), no setting seed code row;
* every setting field gets a short explanation in everyday words (tooltip);
* rejected candidates are hidden in the gallery and the seed list unless 'Show rejected' is ticked.
"""
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

import gui_theme
from gui_i18n import T

FONTS = {}          # kept for the lifetime of the process (a dropped tkfont.Font deletes its Tk font)


def font(root, name, family_of, size, weight='bold'):
    fam = tkfont.nametofont(family_of).actual('family')
    if name in FONTS:
        FONTS[name].configure(family=fam, size=size, weight=weight)
    else:
        try:
            FONTS[name] = tkfont.Font(root=root, name=name, family=fam, size=size, weight=weight)
        except tk.TclError:
            FONTS[name] = tkfont.Font(root=root, name=name, exists=True, family=fam, size=size, weight=weight)
    return name


def walk(w):
    yield w
    for c in w.winfo_children():
        for x in walk(c):
            yield x


def find(root, pred):
    for w in walk(root):
        try:
            if pred(w):
                return w
        except tk.TclError:
            continue
    return None


def has_var(w, var):
    for opt in ('textvariable', 'variable'):
        try:
            if str(w.cget(opt)) == str(var):
                return True
        except tk.TclError:
            pass
    return False


def text_is(w, *texts):
    try:
        return w.cget('text') in texts
    except tk.TclError:
        return False


def retip(w, text):
    """Replace the tooltip(s) of a widget (they are widget-level <Enter>/<Leave> bindings)."""
    if w is None:
        return
    for ev in ('<Enter>', '<Leave>', '<ButtonPress>'):
        w.unbind(ev)
    gui_theme.tip(w, text)


def apply(app):
    root = app.root
    s = ttk.Style(root)
    font(root, 'AnnoTool', 'AnnoBig', 13)
    font(root, 'AnnoProgBig', 'AnnoStatus', 16)
    font(root, 'AnnoProgSub', 'AnnoBody', 11, 'normal')
    s.configure('Tool.TButton', font='AnnoTool', padding=(14, 9))
    s.configure('Tool.Accent.TButton', font='AnnoTool', padding=(16, 9))
    s.configure('ProgBig.TLabel', font='AnnoProgBig')
    s.configure('ProgDim.TLabel', font='AnnoProgSub')
    s.configure('Big.Horizontal.TProgressbar', thickness=22)

    # ---------------------------------------------------------------- tool bar
    for b in (app.btn_gen, app.btn_oneclick):
        b.configure(style='Tool.Accent.TButton')
    app.btn_load.configure(style='Tool.TButton', text=T('Ansehen', 'View'))
    app.btn_gen.configure(text=T('Insel erzeugen und ansehen', 'Generate island and view'))
    app.btn_oneclick.configure(text=T('Erzeugen + ins Spiel', 'Generate + add to game'))
    ctl = app.btn_gen.master
    rnd = find(ctl, lambda w: isinstance(w, ttk.Button) and text_is(w, 'Zufallsseed', 'Random seed'))
    if rnd is not None:
        rnd.pack_forget()                  # empty seed field = random seed (tooltip says so)
    retip(app.seed_cb, T('Seed = die Startzahl der Insel. Gleiche Zahl ergibt immer genau dieselbe Insel. Leer lassen = '
                         'eine neue Zufallsinsel. In der Liste stehen die zuletzt benutzten Zahlen.',
                         'Seed = the start number of the island. The same number always gives exactly the same island. '
                         'Leave it empty = a new random island. The list holds the numbers used last.'))
    retip(app.size_cb, T('Größe der Insel: XL sehr groß, L groß, M mittel, S klein. VM/VS sind Vulkaninseln (nur mit dem '
                         'Vulkan-DLC).', 'Island size: XL very large, L large, M medium, S small. VM/VS are volcano '
                                         'islands (volcano DLC only).'))
    retip(app.btn_gen, T('Baut eine neue Insel (einige Minuten) und zeigt sie danach an. Besteht eine Insel die '
                         'Qualitätsprüfung nicht, wird automatisch die nächste versucht. Ins Spiel kommt sie damit noch '
                         'nicht.', 'Builds a new island (a few minutes) and shows it afterwards. If an island does not '
                                   'pass the quality check, the next one is tried automatically. This does not add it '
                                   'to the game yet.'))
    retip(app.btn_oneclick, T('Wie "Insel erzeugen und ansehen", danach kommt die Insel gleich ins Spiel (eigenes '
                              'Mod-Profil). Anno danach starten und ein neues Spiel beginnen.',
                              'Like "Generate island and view", then the island is added to the game right away (own mod '
                              'profile). Then start Anno and begin a new game.'))
    retip(app.btn_load, T('Zeigt eine schon gebaute Insel mit der Zahl im Seed-Feld an (oder links in der Liste '
                          'anklicken).', 'Shows an island already built with the number in the seed field (or click '
                                         'it in the list on the left).'))
    code = find(root, lambda w: isinstance(w, ttk.Entry) and has_var(w, app.code_var))
    retip(code, T('Seed-Code = kurzer Text, der genau eine Insel beschreibt (Region, Größe, Seed). Zum Weitergeben: '
                  'Kopieren. Einen Code von jemand anderem einfügen und "Übernehmen" = dieselbe Insel.',
                  'Seed code = a short text that describes exactly one island (region, size, seed). To share it: Copy. '
                  'Paste somebody else\'s code and "Apply" = the same island.'))

    # ---------------------------------------------------------------- progress area: own full-width row
    try:
        app.pbar.configure(style='Big.Horizontal.TProgressbar')
        ctl.pack_configure(side='top', anchor='w')
        app.pbar.master.pack_configure(side='top', fill='x', expand=True, padx=(0, 0), pady=(8, 2))
    except tk.TclError:
        pass

    try:
        app.seed_tree.configure(height=18)        # the progress row took ~90 px: keep 'Refresh list' visible
    except (AttributeError, tk.TclError):
        pass

    # ---------------------------------------------------------------- settings of the pool / map tab: compact
    sf = app.pool_frame.master
    try:
        sf.configure(padding=(8, 4, 8, 4))
    except tk.TclError:
        pass
    hint = find(sf, lambda w: isinstance(w, ttk.Label) and has_var(w, app.mode_hint))
    if hint is not None:
        hint.pack_forget()
        mf = find(app.root, lambda w: isinstance(w, ttk.Radiobutton) and has_var(w, app.mode_var))
        if mf is not None:
            retip(mf.master, lambda: app.mode_hint.get())
        gui_theme.tip(sf, lambda: app.mode_hint.get())
    code_row = find(sf, lambda w: isinstance(w, ttk.Entry) and has_var(w, app.mode_code))
    if code_row is not None:
        code_row.master.pack_forget()
    ram = find(sf, lambda w: isinstance(w, ttk.Label) and text_is(w, '(je Prozess ca. 4-6 GB RAM)',
                                                                   '(about 4-6 GB RAM per process)'))
    if ram is not None:
        ram.pack_forget()
    seed_entry = find(sf, lambda w: isinstance(w, ttk.Entry) and has_var(w, app.mode_seed))
    retip(seed_entry, T('Startzahl für den Zufall. Gleiche Zahl = gleiche Inseln. Egal welche Zahl - einfach lassen '
                        'oder "Zufall" drücken.', 'Start number for chance. Same number = same islands. Any number is '
                                                  'fine - just leave it or press "Random".'))
    jobs = find(sf, lambda w: isinstance(w, ttk.Spinbox) and has_var(w, app.jobs_var))
    retip(jobs, T('Wie viele Inseln gleichzeitig gebaut werden. Mehr ist schneller, braucht aber mehr Arbeitsspeicher '
                  '(je Insel ca. 4-6 GB). Bei 16 GB: 2, bei 32 GB: 3-4.',
                  'How many islands are built at the same time. More is faster but needs more memory (about 4-6 GB '
                  'per island). With 16 GB: 2, with 32 GB: 3-4.'))
    pool_n = find(sf, lambda w: isinstance(w, ttk.Spinbox) and has_var(w, app.pool_n))
    retip(pool_n, T('So viele fertige Inseln je angehakter Größe werden gebaut. Inseln, die die Qualitätsprüfung nicht '
                    'bestehen, werden automatisch ersetzt.', 'This many finished islands per ticked size are built. '
                                                             'Islands that fail the quality check are replaced '
                                                             'automatically.'))
    gui_theme.tip(app.btn_mode, T('Startet den oben gewählten Bau (Pool, Karte oder Einzelexport).',
                                  'Starts the build chosen above (pool, map or single export).'))

    # ---------------------------------------------------------------- gallery: rejected candidates hidden
    app.show_rejected = tk.BooleanVar(value=bool(app.settings.get('show_rejected', False)))
    cnt = find(root, lambda w: isinstance(w, ttk.Label) and has_var(w, app.gal_count))
    if cnt is not None:
        def changed():
            app.settings['show_rejected'] = bool(app.show_rejected.get())
            app.save()
            app.refresh_gallery()
            app.refresh_seeds()
        cb = ttk.Checkbutton(cnt.master, text=T('Verworfene anzeigen', 'Show rejected'), variable=app.show_rejected,
                             command=changed)
        cb.pack(side='left', padx=8)
        gui_theme.tip(cb, T('Inseln, die die Qualitätsprüfung nicht bestanden haben, sind sonst ausgeblendet.',
                            'Islands that did not pass the quality check are hidden otherwise.'))

    dev_toggle(app)
    apply_dev(app)


# ------------------------------------------------------------------ third level 'Developer' (directive d10b844)
def _dev_widgets(app):
    """Developer things hidden for players: parallel processes, seed code, log box, night batch."""
    out = []
    root = app.root
    code = find(root, lambda w: isinstance(w, ttk.Entry) and has_var(w, app.code_var))
    jobs = find(root, lambda w: isinstance(w, ttk.Spinbox) and has_var(w, app.jobs_var))
    jobs_lbl = find(app.pool_frame.master, lambda w: isinstance(w, ttk.Label)
                    and text_is(w, '   Parallele Prozesse:', '   Parallel processes:'))
    for w in (code.master if code is not None else None, jobs_lbl, jobs, app.log.master,
              getattr(app, 'batch_cls_cb', None) and app.batch_cls_cb.master):
        if w is not None:
            out.append(w)
    return out


def apply_dev(app, on=None):
    """Show / hide the developer level (setting 'developer', default off).  Safe to call repeatedly."""
    if on is None:
        on = bool(app.settings.get('developer', False))
    reg = app.__dict__.setdefault('_dev_info', {})      # str(widget) -> (widget, pack options, next sibling)
    for w in _dev_widgets(app):
        key = str(w)
        packed = w.winfo_manager() == 'pack'
        if key not in reg and packed:
            sl = w.master.pack_slaves()
            nxt = sl[sl.index(w) + 1] if w in sl and sl.index(w) + 1 < len(sl) else None
            reg[key] = (w, {k: v for k, v in w.pack_info().items() if k != 'in'}, nxt)
        if not on:
            if packed:
                w.pack_forget()
            continue
        if packed or key not in reg:
            continue
        if w is app.log.master and app.opts.get('view') == 'start':
            continue                               # root level: only while the Advanced window is shown
        w, info, nxt = reg[key]
        try:
            if nxt is not None and nxt.winfo_manager() == 'pack' and nxt.master is w.master:
                w.pack(before=nxt, **info)
            else:
                w.pack(**info)
        except tk.TclError:
            w.pack(**info)
    try:
        tabs = app.main_tabs.tabs()
        tw = tabs[app.tab_index['testworld']]
        if on:
            app.main_tabs.add(tw)
        else:
            app.main_tabs.hide(tw)
        app.main_tabs.tab(tabs[app.tab_index['gallery']], text=T('Batch & Galerie', 'Batch & gallery') if on
                          else T('Galerie', 'Gallery'))
    except (tk.TclError, KeyError, IndexError):
        pass
    if hasattr(app, 'pc2_var') and not on:
        app.pc2_var.set(False)


def dev_toggle(app):
    """Check box 'Developer' in the header of the Advanced window."""
    lc = find(app.root, lambda w: isinstance(w, ttk.Combobox) and has_var(w, app.lang_var))
    if lc is None:
        return
    head = lc.master.master
    app.dev_var = tk.BooleanVar(value=bool(app.settings.get('developer', False)))

    def changed():
        app.settings['developer'] = bool(app.dev_var.get())
        app.save()
        apply_dev(app, app.settings['developer'])
    cb = ttk.Checkbutton(head, text=T('Entwickler', 'Developer'), variable=app.dev_var, command=changed,
                         style='Panel.TCheckbutton')
    cb.pack(side='right', padx=(10, 0), before=lc.master)
    gui_theme.tip(cb, T('Zeigt Werkzeuge für Entwickler: Seed-Code, parallele Prozesse, zweiter Bau-PC, Log, Nacht-Batch '
                        'und Testwelt. Für das Spielen nicht nötig.',
                        'Shows tools for developers: seed code, parallel processes, second build PC, log, night batch and '
                        'test world. Not needed for playing.'))
