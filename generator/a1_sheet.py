"""A1 overview sheets: layout plans (seconds, no build) or built islands, one cell per seed with its island type.

    python a1_sheet.py plans <png> <G> <seeds>          plan cells (relief, mountain groups, rivers, bays, mines)
    python a1_sheet.py builds <png> <G:seed> ...        terrain-preview.png of built seeds (work/a1/<G>/s<nnn>)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import konstrukt_a1 as A

TYPE_COL = {'stadtkern': (230, 200, 60), 'zerklueftet': (200, 90, 70), 'kuestengebirge': (120, 160, 220),
            'gebirgsinsel': (160, 110, 190), 'huegelland': (110, 190, 110), 'flusstal': (80, 200, 210)}


def plan_cell(size, seed, px=240):
    o = A.run_plan(size, seed)
    if 'land' not in o:
        im = Image.new('RGB', (px, px), (60, 20, 20))
        return im, o
    sp = A._scaled(size, o) if size == 'XL' else o
    land, zone, massif = sp['land'], sp['zone'], sp['massif']
    H = np.asarray(sp['H'], float)
    n = land.shape[0]
    img = np.zeros((n, n, 3), np.float32)
    img[:] = (40, 70, 120)
    t = np.clip(H/40., 0, 1)[..., None]
    plain = np.array([150, 175, 95], np.float32)
    rock = np.array([150, 130, 115], np.float32)
    col = np.where(zone[..., None], (1-t)*np.array([125, 140, 90], np.float32)+t*rock, (1-t*1.5).clip(.4, 1)*plain)
    col = np.where(massif[..., None], np.array([120, 95, 85], np.float32)*(.7+.5*t), col)
    gz, gx = np.gradient(H)
    shade = np.clip(1-.8*(gx+gz), .6, 1.3)[..., None]
    img = np.where(land[..., None], col*shade, img)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for L in sp['lines']:
        d.line([(float(x), float(z)) for x, z in L[:, :2]], fill=(70, 140, 255), width=3)
    for b in sp['bays']:
        x, z = b['c']
        d.ellipse([x-9, z-9, x+9, z+9], outline=(255, 255, 255), width=3)
    core = sp.get('r3b_core')
    if core is not None and len(core) == 4 and o.get('island_type') == 'stadtkern':
        z0, x0, z1, x1 = core
        d.rectangle([x0, z0, x1, z1], outline=(255, 230, 80), width=2)
    im = im.resize((px, px), Image.LANCZOS)
    return im, o


def label(im, text, col):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.size[0], 30], fill=(0, 0, 0))
    d.rectangle([0, 0, 8, 30], fill=col)
    for i, line in enumerate(text.split('\n')[:2]):
        d.text((12, 2+14*i), line, fill=(255, 255, 255))
    return im


def sheet(cells, out_png, per_row=5):
    px = cells[0].size[0]
    rows = (len(cells)+per_row-1)//per_row
    S = Image.new('RGB', (per_row*px, rows*px), (20, 20, 20))
    for i, c in enumerate(cells):
        S.paste(c, ((i % per_row)*px, (i//per_row)*px))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    S.save(out_png, quality=88)
    return out_png


def main(argv):
    if argv[0] == 'plans':
        out, size = argv[1], argv[2]
        cells = []
        for s in A._range(argv[3]):
            im, o = plan_cell(size, s)
            pv = o.get('a1_preview') or {}
            ok = 'ok' if not o.get('gate_fail') else 'PLAN FAIL'
            cells.append(label(im, f'{size}-{s:04d} {o["island_type"]} {ok}\nmassifs {pv.get("massif_groups")} '
                                   f'plain {pv.get("plan_plain")}', TYPE_COL[o['island_type']]))
        print(sheet(cells, out))
    elif argv[0] == 'builds':
        out = argv[1]
        cells = []
        for spec in argv[2:]:
            size, s = spec.split(':')
            p = A.seed_dir(size, int(s))/'terrain-preview.png'
            if not p.exists():
                continue
            im = Image.open(p).convert('RGB')
            im.thumbnail((260, 260))
            cells.append(label(im, f'{size}-{int(s):04d} {A.island_type(size, int(s))}', TYPE_COL[A.island_type(size, int(s))]))
        print(sheet(cells, out))


if __name__ == '__main__':
    main(sys.argv[1:])
