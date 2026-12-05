"""GUI (e59a360e13): class-aware file lookup for the single-island view and the gallery (no heavy imports here, the GUI
may run frozen).  Volcanic DLC classes (VS / VM / K) get their preview in the colours of their OWN material set
(roman_materialset_02_volcanic): build/final-preview.png of the build is painted with the Latium palette, so the
worker writes build/preview-volcanic.png with render_island.preview (`gui_worker.py preview <cls> <seed>`)."""
from pathlib import Path

VOLCANIC_CLASSES = ('VM', 'VS', 'K')
VOLCANIC_PREVIEW = 'build/preview-volcanic.png'
STEM = 'roman_island_extralarge_04'


def class_of_dir(d):
    """Class of a seed folder from its parent (work/a1/XL, work/r4/VS, work/r4/kontinent -> K, inseln/SF -> S)."""
    p = Path(d).parent.name
    return {'kontinent': 'K', 'SF': 'S'}.get(p, p)


def gate_file(d, cls=None):
    """Gate result of a seed folder: the continent K writes series.json, every other class gate.json."""
    return Path(d)/('series.json' if (cls or class_of_dir(d)) == 'K' else 'gate.json')


def island_a7m(d, cls=None):
    """Exported .a7m of a seed folder (karte_r5.build_src layout; K: the k768 mod folder), or None."""
    d = Path(d)
    if (cls or class_of_dir(d)) == 'K':
        return next(iter(sorted((d/'k768').rglob('*.a7m'))), None) if (d/'k768').is_dir() else None
    f = d/'build'/'[Map] Sinus Viridis (TAMPER)'/'data/sinus_viridis/vg3'/STEM/(STEM+'.a7m')
    return f if f.is_file() else None


def volcanic_preview_state(d, cls=None):
    """(png, needed): png = the volcanic preview when it is current; needed = a volcanic island whose preview is
    missing or older than its .a7m (the GUI then asks the worker to render it)."""
    cls = cls or class_of_dir(d)
    if cls not in VOLCANIC_CLASSES:
        return None, False
    a7m = island_a7m(d, cls)
    png = Path(d)/VOLCANIC_PREVIEW
    if a7m is None:
        return None, False
    if png.is_file() and png.stat().st_mtime >= a7m.stat().st_mtime:
        return png, False
    return None, True


def preview_sources(d, cls=None):
    """Preview images of a seed folder in order of preference (row 0 = z 0, like build/final-preview.png)."""
    d = Path(d)
    png, _ = volcanic_preview_state(d, cls)
    return ([png] if png else []) + [d/'build/final-preview.png', d/'terrain-preview.png']


def render_volcanic_preview(d, cls=None):
    """Worker side: write build/preview-volcanic.png (render_island.preview, own material set).  Returns the info dict
    or None when the class is not volcanic / not built."""
    cls = cls or class_of_dir(d)
    a7m = island_a7m(d, cls)
    if cls not in VOLCANIC_CLASSES or a7m is None:
        return None
    import render_island
    out = Path(d)/VOLCANIC_PREVIEW
    out.parent.mkdir(parents=True, exist_ok=True)
    return render_island.preview(a7m, out, size=0, north_up=False)
