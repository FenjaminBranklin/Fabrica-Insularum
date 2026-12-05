"""Export the organic island (island_v15, seed 2) as Sinus Viridis 1.4.

Reuses Codex' verified serializers from build_sinus_viridis / generate_sinus_viridis
and replaces every hand-placed coordinate (harbours, mines, fords) with values
derived from the generated terrain.
"""
import json
import math
import pickle
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

import build_sinus_viridis as bsv
import generate_sinus_viridis as native
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter
from native_io import db, attributes, replace, sparse_encode, sparse_decode, element
import rda_writer
from terrain_v14 import smooth, signed_distance

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SIZE, STEM = native.SIZE, native.STEM
OUT = native.BASE/'Sinus Viridis 1.4'
MOD = OUT/'[Map] Sinus Viridis (TAMPER)'
PATH = f'data/sinus_viridis/v14/{STEM}/{STEM}.a7m'
DEST = MOD/Path(PATH).parent
GD = DEST/'_gamedata'/STEM
# Original material IDs (roman_materialset_02): grass, grass_dark_constr,
# grass_lavender, dirtpatches, rock_large over sand_base.
MATERIALS = (1, 13, 5, 24, 14, 7)

for module in (bsv, native):
    module.OUT, module.GD, module.DEST = OUT, GD, DEST
bsv.MOD, bsv.PATH = MOD, PATH


def load_island():
    data = pickle.loads((native.WORK/f'v15-{SEED}.pkl').read_bytes())
    z, x = np.mgrid[:1025, :1025]*.5
    h = data['h']
    d = signed_distance(h > 0)
    paths = [np.column_stack((p, w)) for p, w in zip(data['paths'], data['waters'])]
    assert len(paths) == 2, 'export expects a main river and a tributary'
    broad, medium, fine = data['broad'], data['medium'], data['fine']
    geology = np.clip(.51+.14*broad+.085*medium+.06*fine, .1, .93)
    dj = data['river_distance']
    terrain = (h, data['build'], d, x, z, data['beach'], geology, broad, medium, dj, dj < 0, paths[0], paths[1])
    return data, terrain


def harbour_paths(h, water, population, beaches):
    results = []
    for (px, pz), (dx, dz) in beaches:
        vx, vz = -dz, dx
        arc = []
        for along in np.linspace(-26, 26, 13):
            ray = np.linspace(55, -27, 165)
            x = px+along*vx+ray*dx
            z = pz+along*vz+ray*dz
            level = native.sample(h, x, z)
            edge = np.flatnonzero((level[:-1] <= .12) & (level[1:] > .12))
            if len(edge):
                i = edge[0]+1
                xx, zz = x[i], z[i]
                r9, c9 = int(zz+9*dz), int(xx+9*dx)
                r15, c15 = int(zz+15*dz), int(xx+15*dx)
                if 0 <= r15 < SIZE and 0 <= c15 < SIZE and water[r9, c9] and population[r15, c15] == population[0, 0]:
                    arc.append((xx, float(level[i]), zz))
        if len(arc) >= 3:
            results.append((np.asarray(arc), np.array([dx, dz])))
    assert len(results) >= 3, [len(p) for p, _ in results]
    return results


def mining_sites(terrain, count=10):
    h, build, d, *_ = terrain
    dj = terrain[9]
    tz, tx = np.mgrid[:SIZE, :SIZE]+.5
    gy, gx = np.gradient(h, .5)
    dx, dz = gx[1::2, 1::2], gy[1::2, 1::2]
    gh = np.hypot(dx, dz)
    dry = h[1::2, 1::2]
    walkway = distance_transform_edt(~build)
    good = (d[1::2, 1::2] > 14) & (dj[1::2, 1::2] > 11) & (gh > .31) & (gh < 1.02) & (dry > 11) & (walkway < 15)
    cand = np.argwhere(good)
    assert len(cand) > count*20, len(cand)
    quality = -np.abs(gh[good]-.55)*8-np.abs(walkway[good]-5)*.8
    picked = [int(np.argmax(quality))]
    gap = np.hypot(*(cand-cand[picked[0]]).T)
    for _ in range(count-1):
        score = np.minimum(gap, 90)+quality*2      # spread over the massifs
        k = int(np.argmax(score))
        picked.append(k)
        gap = np.minimum(gap, np.hypot(*(cand-cand[k]).T))
    result = []
    for k in picked:
        r, c = cand[k]
        result.append((np.array([tx[r, c], dry[r, c], tz[r, c]]), np.array([dx[r, c], dz[r, c]])/gh[r, c]))
    return result


def author_objects(game, meta, terrain, ports):
    """bsv.author_objects with generated mining sites (no fixed anchors)."""
    bsv.mining_sites = lambda t: mining_sites(t)
    return bsv.author_objects(game, meta, terrain, ports)


def encode_game(game, terrain, water, blocked, forest, sites):
    h, build, d, x, z, *_ = terrain
    dj, channel, main, branch = terrain[9], terrain[10], terrain[11], terrain[12]
    low = h[1::2, 1::2]
    river = channel[1::2, 1::2] & (low > 0)
    fords = [main[int(len(main)*f), :2] for f in (.35, .62)] if main is not None else []
    if branch is not None:
        fords.append(branch[int(len(branch)*.55), :2])
    crossing = np.zeros(x.shape, bool)
    for fx, fz in fords:
        crossing |= np.hypot(x-fx, z-fz) < 3.4
    ford = (crossing & channel)[1::2, 1::2] & river
    row, col = np.mgrid[:SIZE, :SIZE]+.5
    work = np.zeros((SIZE, SIZE), dtype=bool)
    for point, _ in sites.values():
        work |= (np.hypot(col-point[0], row-point[2]) < 4) & (low > 0) & ~build
    area = np.where(build | water | river | work, 8193, np.where((low > 0) | blocked, 1, 0)).astype('<u2')
    for i, n, b, s in list(attributes(game)):
        field = s[-1] if s else ''
        if n == 'HeightMap' and field == 'HeightMap':
            replace(game, i, np.rint(h*128).astype('<i2').tobytes())
        elif n == 'HeightMap' and field == 'DisplacementHeightMap':
            replace(game, i, bytes(len(b)))
        elif n == 'bits':
            grids = {'Water': blocked, 'RiverGrid': river, 'FordGrid': ford, 'TreeMap': forest > 0,
                     'HerdGrid': np.zeros_like(river)}
            if field in grids:
                replace(game, i, native.bit_bytes(grids[field]))
    sparse_encode(game, 'AreaIDs', area)
    sparse_encode(game, 'ForestChunkMap', forest)
    try:
        start, finish = element(game, 'HerdAreas')
        del game.nodes[start+1:finish]
    except StopIteration:
        pass
    assert np.array_equal(sparse_decode(game, 'AreaIDs'), area)
    return area, river, ford


def paint(terrain, zone):
    h, build, d, x, z, beach, geology, broad, medium, dj, *_ = terrain
    rng = np.random.default_rng(SEED*31+5)
    n = lambda s: (lambda f: f/f.std())(gaussian_filter(rng.standard_normal(h.shape), s))
    patch, patch2, speck = n(18), n(7), n(2.2)
    grade = gaussian_filter(np.hypot(*np.gradient(h, .5)), 1.0)
    land = smooth((h+.05)/.3)
    # sand only at harbour beaches, river mouths and low spits; elsewhere grass to the edge
    sandline = .22+1.0*smooth(beach/.6)+.25*speck*beach
    grass = smooth((h-sandline)/.55)*land
    rock = smooth((grade-.5)/.45)*smooth((h+.05)/1.4)
    rock = np.maximum(rock, (1-smooth(beach/.4))*smooth((1.4-d)/1.4)*smooth(grade/.35)*land)
    rock = np.maximum(rock, smooth((h-34)/14)*smooth((grade-.25)/.3))
    rock *= 1-.85*smooth((5-dj)/4)
    mountain = smooth(zone/.15)
    dark = grass*np.clip(.18+.3*smooth((patch+.3)/1.2)+.35*smooth((8-dj)/8)+.25*mountain*smooth((.6-grade)/.4), 0, .85)
    lavender = grass*(1-mountain)*smooth((patch2*.8+.45*patch-1.0)/.5)*.85*smooth((h-1.2)/1.5)
    dirt = grass*np.clip(.55*mountain*smooth((grade-.2)/.3)+.45*smooth((-patch2+.25*speck-.9)/.6)
                         + .5*smooth((rock-.15)/.4), 0, .9)
    dirt = np.maximum(dirt, smooth((3.5-dj)/2.5)*land*.7)          # muddy river banks
    return (grass, dark, lavender, dirt, rock), geology


def main():
    bsv.configure_export()
    native.MATERIAL_IDS = MATERIALS
    native.MATERIAL_BITS = sum(1 << i for i in MATERIALS)
    if OUT.exists():
        shutil.rmtree(OUT)
    GD.mkdir(parents=True, exist_ok=True)
    data, terrain = load_island()
    h, build, d, x, z, beach, *_ = terrain
    marine = list(terrain); marine[5] = np.maximum(beach, data['harb'])
    water, blocked, ocean = bsv.marine_zones(tuple(marine))
    ports = harbour_paths(h, water, ocean, data['beaches'])
    print('Terrain:', int(build.sum()), 'build tiles,', int(water.sum()), 'maritime tiles,', len(ports), 'harbours', flush=True)
    game, render = native.parse_payloads()
    meta = db.parse(bsv.META_SCHEMA.read_bytes())
    sites = author_objects(game, meta, terrain, ports)
    harbour_distance = np.min([np.hypot(x-p[0], z-p[1]) for p, _ in data['beaches']], axis=0)
    forest = native.vegetation(render, h, h[1::2, 1::2], build, harbour_distance, terrain[9])
    area, river, ford = encode_game(game, terrain, water, blocked, forest, sites)
    channels, field = paint(terrain, data['zone'])
    bsv.make_preview.__globals__['OUT'] = OUT
    preview = bsv.make_preview(terrain, channels, forest)
    bsv.write_art.__globals__['GD'] = GD
    bsv.write_art(preview)
    mesh_count = native.export_meshes(h, bsv.ASSETS)
    page_count = native.export_pages(h, bsv.ASSETS)
    materials = native.export_materials(render, bsv.ASSETS, channels)
    tint = native.export_tints(h, field)
    far = np.full(h.shape, 1000.)
    native.export_render(render, h, materials, tint, far, far, far)
    bsv.bathymetry(render, terrain)
    for i, n, b, s in list(attributes(meta)):
        if n == 'SourceMap':
            replace(meta, i, (PATH+'e').replace('/', '\\').encode('utf-16-le'))
        elif n == 'ActiveMapRect':
            replace(meta, i, struct.pack('<iiii', 0, 0, SIZE, SIZE))
        elif n == 'bits':
            replace(meta, i, bytes([255])*len(b))
    payloads = {'gamedata.data': db.build(game), 'rd3d.data': db.build(render)}
    binary = rda_writer.write_rda(payloads)
    assert rda_writer.read_rda(binary) == payloads
    native.write(DEST/(STEM+'.a7m'), binary)
    native.write(DEST/(STEM+'.a7minfo'), db.build(meta))
    shutil.copy2(bsv.REFERENCE/(STEM+'.a7me'), DEST/(STEM+'.a7me'))
    first, direction = ports[0]
    sx, _, sz = first[len(first)//2]
    dx, dz = direction
    for reach in (28, 42, 56):
        spawn = [int(round((sx+reach*dx)/8)*8), int(round((sz+reach*dz)/8)*8)]
        if 0 <= spawn[0] < SIZE and 0 <= spawn[1] < SIZE and ocean[spawn[1], spawn[0]] == ocean[0, 0] != 0:
            break
    assert ocean[spawn[1], spawn[0]] == ocean[0, 0] != 0
    stats = {'island': f'island_v15 seed {SEED}', 'original_terrain_samples_used': 0,
             'buildable_land_tiles': int(build.sum()), 'xl04_buildable_land_tiles_same_rule': 41992,
             'area_8193_dry_tiles': int(((area == 8193) & (h[1::2, 1::2] > 0)).sum()),
             'xl04_area_8193_dry_tiles': 44951,
             'maritime_build_tiles': int(water.sum()), 'xl04_maritime_build_tiles': 7921,
             'dry_tiles': int((h[1::2, 1::2] > 0).sum()), 'xl04_dry_tiles': 104067,
             'harbour_curves': len(ports), 'river_slot_candidates': 13, 'mountain_slot_candidates': 10,
             'river_paths': 2, 'river_tiles': int(river.sum()), 'ford_tiles': int(ford.sum()),
             'terrain_peak_m': float(h.max()), 'meshes': mesh_count, 'height_pages': page_count,
             'forest_trees': int(forest.sum()), 'flagship_spawn_local': spawn, 'live_game_tested': False}
    (OUT/'Pruefbericht.json').write_text(json.dumps(stats, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
