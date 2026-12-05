"""N5: one theme for the whole generator GUI - Anno 117 blue like the TAMPER map editor, gold accents, one font set,
app icon.

Colour sources (documented in reports/generator/n5-gui-qol.md):
  * TAMPER - Anno 117 Map Editor (Taludas, MIT), config.py "Colours":  BG_MAIN #0b192c, BG_SECTION #162a45,
    BG_HOVER #253b59, tab active #2e4d6e, FG_MAIN #ffffff, FG_DIM #aaaaaa, FG_GOLD #f1c40f, CANVAS_BG #080f1a,
    MAP_PLAY_OUTLINE #2a4870, GRID #1a2e4a, export button #c8860a / hover #e09a10, delete red #e74c3c.
  * Anno 117 game UI (median of a 1671x994 in-game screenshot, ship panel / top bar): panel #212833, raised title strip
    #343a48, bronze-gold trims #b9945a.
Fonts: TAMPER's own fonts (Marcellus, Playfair Display SC - SIL OFL) are loaded privately when found (GUI folder
'fonts', or TAMPER's data/fonts); otherwise Georgia / Segoe UI.  Body text and tables stay Segoe UI for legibility.
"""
import os
import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk

# ------------------------------------------------------------------ palette
BG = '#0b192c'          # TAMPER BG_MAIN - window background
PANEL = '#162a45'       # TAMPER BG_SECTION - panels, cards, tabs
RAISED = '#253b59'      # TAMPER BG_HOVER - buttons, selected tab, fields in focus
ACTIVE = '#2e4d6e'      # TAMPER tab/button hover
FIELD = '#0f2238'       # entry/list background (between BG and PANEL)
BORDER = '#2a4870'      # TAMPER MAP_PLAY_OUTLINE - frame borders
GRID = '#1a2e4a'        # TAMPER GRID_COLOR - table grid / separators
CANVAS = '#080f1a'      # TAMPER CANVAS_BG - map / gallery background
FG = '#ffffff'          # TAMPER FG_MAIN
DIM = '#aaaaaa'         # TAMPER FG_DIM - hints
GOLD = '#f1c40f'        # TAMPER FG_GOLD - titles, selected tab, current step
BRONZE = '#b9945a'      # Anno 117 UI trims - frame titles, progress bar edge
ACCENT = '#c8860a'      # TAMPER "Export as Mod" - primary action buttons
ACCENT_HOVER = '#e09a10'
OK = '#6fdc8c'          # gate passed (readable on PANEL, contrast > 7:1)
BAD = '#ff7a6b'         # gate failed (TAMPER red #e74c3c lightened for contrast on PANEL)
BAD_BG = '#3a1c24'      # failed row background (TAMPER delete button family #2a0a0a/#3a1010, bluer)
WARN = '#f0a030'
LOG_BG = '#060d17'
LOG_FG = '#c9d6e6'

FONT_FILES = ('Marcellus-Regular.ttf', 'PlayfairDisplaySC-Regular.ttf')
FONTS = {}


def _font_dirs(app_dir):
    out = [Path(app_dir)/'fonts']
    la = os.environ.get('LOCALAPPDATA')
    if la:
        out.append(Path(la)/'Programs/TAMPER/data/fonts')
    return out


def load_fonts(app_dir):
    """Registers TAMPER's fonts for this process only (FR_PRIVATE); returns the families found."""
    found = set()
    if os.name != 'nt':
        return found
    try:
        import ctypes
        for d in _font_dirs(app_dir):
            for f in FONT_FILES:
                p = d/f
                if p.is_file() and ctypes.windll.gdi32.AddFontResourceExW(str(p), 0x10, 0) > 0:
                    found.add('Marcellus' if f.startswith('Marcellus') else 'Playfair Display SC')
            if len(found) == 2:
                break
    except Exception:
        pass
    return found


def _pick(root, wanted, fallback):
    fams = {f.lower() for f in tkfont.families(root)}
    for w in wanted:
        if w.lower() in fams:
            return w
    return fallback


def setup_fonts(root, app_dir):
    """Named fonts used everywhere: AnnoBody (Segoe UI 10), AnnoSmall, AnnoBold, AnnoStatus (Segoe UI 12 bold - every
    text with numbers), AnnoHead/AnnoTab (Marcellus 12/11 - headings without digits: Marcellus draws 1 like I),
    AnnoTitle (Playfair Display SC 17, the app title), AnnoMono (Consolas 9)."""
    load_fonts(app_dir)
    body = _pick(root, ('Segoe UI',), 'TkDefaultFont')
    head = _pick(root, ('Marcellus', 'Georgia'), body)
    title = _pick(root, ('Playfair Display SC', 'Georgia'), head)
    mono = _pick(root, ('Consolas', 'Courier New'), 'TkFixedFont')
    spec = {'AnnoBody': (body, 10, 'normal'), 'AnnoSmall': (body, 9, 'normal'), 'AnnoBold': (body, 10, 'bold'),
            'AnnoHead': (head, 12, 'bold'), 'AnnoTab': (head, 11, 'bold'), 'AnnoStatus': (body, 12, 'bold'), 'AnnoBig': (head, 13, 'bold'), 'AnnoTitle': (title, 17, 'bold'),
            'AnnoMono': (mono, 9, 'normal'), 'AnnoField': (body, 11, 'normal'), 'AnnoCode': (mono, 11, 'normal')}
    for name, (fam, size, weight) in spec.items():
        if name in FONTS:                        # release: rebuild (language switch) - keep the font object
            FONTS[name].configure(family=fam, size=size, weight=weight)
            continue
        try:
            FONTS[name] = tkfont.Font(root=root, name=name, family=fam, size=size, weight=weight)
        except tk.TclError:                      # rebuild after a language switch: font exists already
            FONTS[name] = tkfont.nametofont(name)
            FONTS[name].configure(family=fam, size=size, weight=weight)
    for name, ref in (('TkDefaultFont', 'AnnoBody'), ('TkTextFont', 'AnnoBody'), ('TkMenuFont', 'AnnoBody'),
                      ('TkHeadingFont', 'AnnoBold'), ('TkFixedFont', 'AnnoMono'), ('TkTooltipFont', 'AnnoSmall')):
        try:
            tkfont.nametofont(name).configure(**FONTS[ref].actual())
        except tk.TclError:
            pass
    return dict(body=body, head=head, title=title, mono=mono)


# ------------------------------------------------------------------ ttk styles
def apply(root, app_dir='.'):
    """Theme for all ttk widgets (clam engine, so every colour is honoured) plus defaults for classic tk widgets."""
    fams = setup_fonts(root, app_dir)
    root.configure(bg=BG)
    s = ttk.Style(root)
    s.theme_use('clam')
    s.configure('.', background=BG, foreground=FG, fieldbackground=FIELD, bordercolor=BORDER, darkcolor=PANEL,
                lightcolor=PANEL, troughcolor=FIELD, focuscolor=GOLD, selectbackground=ACTIVE, selectforeground=GOLD,
                insertcolor=FG, arrowcolor=FG, font='AnnoBody')
    s.map('.', foreground=[('disabled', '#6c7a8c')])
    for st in ('TFrame', 'TLabel'):
        s.configure(st, background=BG, foreground=FG)
    s.map('TLabel', background=[('disabled', BG)], foreground=[('disabled', '#6c7a8c')])
    s.configure('Panel.TFrame', background=PANEL)
    s.configure('Panel.TLabel', background=PANEL, foreground=FG)
    s.map('Panel.TLabel', background=[('disabled', PANEL)], foreground=[('disabled', '#6c7a8c')])
    s.configure('Head.TFrame', background=PANEL)
    s.configure('Title.TLabel', background=PANEL, foreground=GOLD, font='AnnoTitle')
    s.configure('Sub.TLabel', background=PANEL, foreground=DIM, font='AnnoSmall')
    s.configure('Big.TLabel', font='AnnoStatus', foreground=FG)     # numbers: Marcellus digits look like letters
    s.configure('Head.TLabel', font='AnnoHead', foreground=GOLD)
    s.configure('Pass.TLabel', font='AnnoStatus', foreground=OK)
    s.configure('Fail.TLabel', font='AnnoStatus', foreground=BAD)
    s.configure('Hint.TLabel', foreground=DIM)
    s.configure('Warn.TLabel', foreground=WARN)
    # progress panel
    s.configure('Prog.TFrame', background=PANEL)
    s.configure('Prog.TLabel', background=PANEL, foreground=FG)
    s.configure('ProgBig.TLabel', background=PANEL, foreground=GOLD, font='AnnoStatus')
    s.configure('ProgDim.TLabel', background=PANEL, foreground=DIM, font='AnnoSmall')
    s.configure('StepTodo.TLabel', background=FIELD, foreground='#6c7a8c', font='AnnoSmall', padding=(8, 2))
    s.configure('StepDone.TLabel', background=RAISED, foreground=OK, font='AnnoSmall', padding=(8, 2))
    s.configure('StepNow.TLabel', background=ACCENT, foreground='#1a1200', font=('AnnoBold'), padding=(8, 2))
    s.configure('StepBad.TLabel', background=BAD_BG, foreground=BAD, font='AnnoSmall', padding=(8, 2))
    # buttons
    s.configure('TButton', background=RAISED, foreground=FG, bordercolor=BORDER, lightcolor=RAISED, darkcolor=RAISED,
                padding=(10, 4), focusthickness=1, focuscolor=BRONZE)
    s.map('TButton', background=[('disabled', PANEL), ('pressed', BORDER), ('active', ACTIVE)],
          foreground=[('disabled', '#5d6b7d'), ('active', GOLD)],
          lightcolor=[('active', ACTIVE)], darkcolor=[('active', ACTIVE)])
    s.configure('Accent.TButton', background=ACCENT, foreground='#1a1200', lightcolor=ACCENT, darkcolor=ACCENT,
                bordercolor=BRONZE, font='AnnoBold')
    s.map('Accent.TButton', background=[('disabled', PANEL), ('pressed', '#a06c08'), ('active', ACCENT_HOVER)],
          foreground=[('disabled', '#5d6b7d'), ('active', '#000000')],
          lightcolor=[('active', ACCENT_HOVER)], darkcolor=[('active', ACCENT_HOVER)])
    s.configure('Danger.TButton', background='#3a1c24', foreground=BAD, lightcolor='#3a1c24', darkcolor='#3a1c24',
                bordercolor='#6a2a32')
    s.map('Danger.TButton', background=[('disabled', PANEL), ('active', '#55222c')],
          foreground=[('disabled', '#5d6b7d'), ('active', '#ffb0a6')])
    s.configure('Link.TButton', background=BG, foreground=GOLD, bordercolor=BG, lightcolor=BG, darkcolor=BG, padding=(4, 2))
    s.map('Link.TButton', background=[('active', BG)], foreground=[('active', FG)])
    s.configure('PLink.TButton', background=PANEL, foreground=GOLD, bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL,
                padding=(6, 0), font='AnnoSmall')
    s.map('PLink.TButton', background=[('active', PANEL)], foreground=[('active', FG)],
          lightcolor=[('active', PANEL)], darkcolor=[('active', PANEL)])
    # check / radio
    for st in ('TCheckbutton', 'TRadiobutton'):         # clam indicator: box/circle FIELD, rim DIM, mark GOLD
        s.configure(st, background=BG, foreground=FG, indicatorbackground=FIELD, indicatorforeground=GOLD,
                    upperbordercolor=DIM, lowerbordercolor=DIM, indicatormargin=(0, 1, 6, 1))
        s.map(st, background=[('active', BG)], foreground=[('disabled', '#5d6b7d'), ('active', GOLD)],
              indicatorbackground=[('pressed', ACTIVE), ('disabled', PANEL)],
              indicatorforeground=[('disabled', '#5d6b7d')],
              upperbordercolor=[('disabled', BORDER), ('active', GOLD)], lowerbordercolor=[('disabled', BORDER), ('active', GOLD)])
    for st in ('Panel.TCheckbutton', 'Panel.TRadiobutton'):
        s.configure(st, background=PANEL)
        s.map(st, background=[('active', PANEL)])
    # fields
    s.configure('TEntry', fieldbackground=FIELD, foreground=FG, bordercolor=BORDER, lightcolor=FIELD, darkcolor=FIELD,
                insertcolor=GOLD, padding=(4, 2))
    s.map('TEntry', bordercolor=[('focus', BRONZE)], fieldbackground=[('readonly', PANEL), ('disabled', PANEL)])
    s.configure('TSpinbox', fieldbackground=FIELD, foreground=FG, background=RAISED, bordercolor=BORDER,
                arrowcolor=FG, lightcolor=FIELD, darkcolor=FIELD, insertcolor=GOLD)
    s.map('TSpinbox', bordercolor=[('focus', BRONZE)])
    s.configure('TCombobox', fieldbackground=FIELD, foreground=FG, background=RAISED, bordercolor=BORDER, arrowcolor=FG,
                lightcolor=FIELD, darkcolor=FIELD, selectbackground=FIELD, selectforeground=GOLD, padding=(4, 2))
    s.map('TCombobox', fieldbackground=[('readonly', FIELD), ('disabled', PANEL)],
          foreground=[('readonly', FG), ('disabled', '#5d6b7d')], background=[('active', ACTIVE)],
          bordercolor=[('focus', BRONZE)], selectbackground=[('readonly', FIELD)], selectforeground=[('readonly', GOLD)])
    root.option_add('*TCombobox*Listbox.background', FIELD)
    root.option_add('*TCombobox*Listbox.foreground', FG)
    root.option_add('*TCombobox*Listbox.selectBackground', ACTIVE)
    root.option_add('*TCombobox*Listbox.selectForeground', GOLD)
    root.option_add('*TCombobox*Listbox.font', 'AnnoBody')
    # notebook (TAMPER: tabs PANEL, selected RAISED + gold text)
    s.configure('TNotebook', background=BG, borderwidth=0, tabmargins=(2, 4, 2, 0), bordercolor=BORDER,
                lightcolor=BG, darkcolor=BG)
    s.configure('TNotebook.Tab', background=PANEL, foreground=DIM, font='AnnoTab', padding=(14, 4),
                bordercolor=BORDER, lightcolor=PANEL)
    s.map('TNotebook.Tab', background=[('selected', RAISED), ('active', ACTIVE)],
          foreground=[('selected', GOLD), ('active', FG)], lightcolor=[('selected', BRONZE)],
          padding=[('selected', (14, 5))])
    s.configure('Sub.TNotebook', background=BG, tabmargins=(0, 2, 0, 0))
    s.configure('Sub.TNotebook.Tab', font='AnnoBody', padding=(10, 2))
    s.map('Sub.TNotebook.Tab', padding=[('selected', (10, 3))])
    # label frames: panel body, bronze title (Anno 117 trims)
    s.configure('TLabelframe', background=PANEL, bordercolor=BORDER, lightcolor=PANEL, darkcolor=PANEL, padding=8)
    s.configure('TLabelframe.Label', background=PANEL, foreground=BRONZE, font='AnnoHead')
    # inside label frames, plain frames/labels/checks take the panel colour (see panelize())
    # tables
    s.configure('Treeview', background=FIELD, fieldbackground=FIELD, foreground=FG, bordercolor=BORDER,
                lightcolor=FIELD, darkcolor=FIELD, rowheight=21)
    s.map('Treeview', background=[('selected', ACTIVE)], foreground=[('selected', GOLD)])
    s.configure('Treeview.Heading', background=PANEL, foreground=BRONZE, font='AnnoBold', bordercolor=BORDER,
                lightcolor=PANEL, darkcolor=PANEL, relief='flat', padding=(4, 3))
    s.map('Treeview.Heading', background=[('active', RAISED)], foreground=[('active', GOLD)])
    # scrollbars, progress bar
    for st in ('Vertical.TScrollbar', 'Horizontal.TScrollbar'):
        s.configure(st, background=RAISED, troughcolor=BG, bordercolor=BG, arrowcolor=DIM, lightcolor=RAISED,
                    darkcolor=RAISED, gripcount=0)
        s.map(st, background=[('active', ACTIVE)], arrowcolor=[('active', GOLD)])
    s.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=FIELD, bordercolor=BRONZE,
                lightcolor=ACCENT_HOVER, darkcolor=ACCENT, thickness=16)
    s.configure('Separator.TFrame', background=BRONZE)
    # classic tk widgets created later (Text, Canvas, Listbox, Label, Frame, Menu, Toplevel)
    for k, v in (('*Background', BG), ('*Foreground', FG), ('*selectBackground', ACTIVE), ('*selectForeground', GOLD),
                 ('*insertBackground', GOLD), ('*highlightThickness', 0), ('*activeBackground', ACTIVE),
                 ('*activeForeground', GOLD), ('*Menu.background', PANEL), ('*Menu.foreground', FG),
                 # not '*Font': ttk.Label has a -font resource that would override every style font
                 ('*Label.font', 'AnnoBody'), ('*Text.font', 'AnnoMono'), ('*Listbox.font', 'AnnoBody'),
                 ('*Menu.font', 'AnnoBody'), ('*Text.background', LOG_BG), ('*Text.foreground', LOG_FG),
                 ('*Listbox.background', FIELD)):
        root.option_add(k, v)
    return fams


def panelize(widget):
    """Children (frames, labels, check/radio buttons) of a LabelFrame / panel get the panel colour instead of BG."""
    for w in widget.winfo_children():
        cls = w.winfo_class()
        try:
            cur = str(w.cget('style'))
        except tk.TclError:
            cur = None
        if cls in ('TFrame', 'TLabel', 'TCheckbutton', 'TRadiobutton') and cur in ('', None):
            w.configure(style='Panel.'+cls)
        elif cls == 'TLabel' and cur in ('Hint.TLabel', 'Big.TLabel', 'Pass.TLabel', 'Fail.TLabel', 'Head.TLabel', 'Warn.TLabel'):
            w.configure(style='P'+cur)
        elif cls in ('Frame', 'Label', 'Canvas') and cur is None:
            try:
                if str(w.cget('bg')) in (BG, 'SystemButtonFace'):
                    w.configure(bg=PANEL)
            except tk.TclError:
                pass
        if cls in ('TFrame', 'Frame'):
            panelize(w)


def panel_label_styles(root):
    s = ttk.Style(root)
    for st in ('Hint.TLabel', 'Big.TLabel', 'Pass.TLabel', 'Fail.TLabel', 'Head.TLabel', 'Warn.TLabel'):
        s.configure('P'+st, background=PANEL)
        for opt in ('foreground', 'font'):
            v = s.lookup(st, opt)
            if v:
                s.configure('P'+st, **{opt: v})


def panelize_all(root):
    """Every ttk.LabelFrame / Panel frame in the window: children on the panel colour."""
    panel_label_styles(root)
    stack = [root]
    while stack:
        w = stack.pop()
        for c in w.winfo_children():
            cls = c.winfo_class()
            try:
                st = str(c.cget('style'))
            except tk.TclError:
                st = ''
            if cls == 'TLabelframe' or st in ('Panel.TFrame', 'Prog.TFrame'):
                panelize(c)
            stack.append(c)


# ------------------------------------------------------------------ tooltips
class Tooltip:
    """Small hover hint (delay 600 ms), themed."""

    def __init__(self, widget, text):
        self.w, self.text, self.tip, self.after = widget, text, None, None
        widget.bind('<Enter>', self._enter, add='+')
        widget.bind('<Leave>', self._leave, add='+')
        widget.bind('<ButtonPress>', self._leave, add='+')

    def _enter(self, ev):
        self.after = self.w.after(600, self._show)

    def _show(self):
        if self.tip is not None or not self.text:
            return
        x = self.w.winfo_rootx()+12
        y = self.w.winfo_rooty()+self.w.winfo_height()+4
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f'+{x}+{y}')
        tk.Label(self.tip, text=self.text() if callable(self.text) else self.text, justify='left', bg=PANEL, fg=FG,
                 font='AnnoSmall', padx=8, pady=5, wraplength=420, highlightthickness=1,
                 highlightbackground=BRONZE).pack()

    def _leave(self, ev=None):
        if self.after:
            self.w.after_cancel(self.after)
            self.after = None
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


def tip(widget, text):
    Tooltip(widget, text)
    return widget


# ------------------------------------------------------------------ app icon
def make_icon(size=256):
    """Generator icon: Anno-blue disc, bronze-gold ring, a gold island with a laurel-like coast line and a wave."""
    from PIL import Image, ImageDraw, ImageFilter
    S = size*4
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def rgb(h):
        return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
    d.ellipse((S*.03, S*.03, S*.97, S*.97), fill=rgb(BG)+(255,), outline=rgb(BRONZE)+(255,), width=int(S*.055))
    d.ellipse((S*.12, S*.12, S*.88, S*.88), fill=rgb(PANEL)+(255,))
    # island: lobed blob (deterministic polygon)
    import math
    pts = []
    for i in range(48):
        a = 2*math.pi*i/48
        r = .27+.045*math.sin(3*a+.6)+.03*math.sin(5*a+1.9)+.02*math.cos(7*a)
        pts.append((S*(.5+r*math.cos(a)*1.08), S*(.47+r*math.sin(a)*.86)))
    d.polygon(pts, fill=rgb(ACCENT)+(255,))
    inner = [(S*.5+(x-S*.5)*.72, S*.47+(y-S*.47)*.66) for x, y in pts]
    d.polygon(inner, fill=rgb(GOLD)+(255,))
    # mountain ridge
    d.polygon([(S*.40, S*.55), (S*.50, S*.36), (S*.56, S*.46), (S*.61, S*.40), (S*.68, S*.55)], fill=rgb(BRONZE)+(255,))
    # waves (two sine lines below the island)
    for yy, x0, x1 in ((.76, .24, .76), (.835, .30, .70)):
        wave = [(S*(x0+(x1-x0)*i/60), S*(yy+.018*math.sin(i/60*4*math.pi))) for i in range(61)]
        d.line(wave, fill=rgb('#4a8fc7')+(255,), width=int(S*.026), joint='curve')
    im = im.filter(ImageFilter.SMOOTH)
    return im.resize((size, size), Image.LANCZOS)


def set_icon(root, app_dir):
    """Window + taskbar icon. The .ico is written once next to the GUI (app_icon.ico, also usable by the EXE build)."""
    try:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Anno117.FabricaInsularum')
    except Exception:
        pass
    try:
        from PIL import ImageTk
        img = make_icon(256)
        ico = Path(app_dir)/'app_icon.ico'
        try:
            stale = ico.is_file() and ico.stat().st_mtime < Path(__file__).stat().st_mtime   # redrawn after a theme change
        except OSError:                          # frozen EXE: no source file
            stale = False
        if not ico.is_file() or stale:
            try:
                img.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
            except OSError:
                ico = None
        photos = [ImageTk.PhotoImage(img.resize((n, n))) for n in (64, 32, 16)]
        root.iconphoto(True, *photos)
        root._anno_icons = photos                 # keep references
        if ico is not None and os.name == 'nt' and ico.is_file():
            root.iconbitmap(default=str(ico))
    except Exception:
        pass


if __name__ == '__main__':                       # python gui_theme.py out.png -> icon preview
    make_icon(256).save(sys.argv[1] if len(sys.argv) > 1 else 'icon-preview.png')
