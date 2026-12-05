"""Generator 4: map layers of a built seed for the GUI (fallback for builds made before layers.npz existed).

    python gui_layers.py <seed>        -> <WS>/work/gen3/s<seed>/build/layers.npz

Same rules as the export (build_sinus_viridis_16.load / marine_layers); AreaIDs and RiverGrid are read from the
exported a7m, slot positions from the terrain pickle and the build report.  Runs in its own process (heavy imports).
"""
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))


def main(seed):
    import os
    os.chdir(WS)
    import ogdata                                   # path setup (python-packages, native_io, TAMPER) - first
    import generator_v3 as G
    sd = G.seed_dir(seed)
    out, src, a7m = G.build_paths(seed)
    sys.argv = ['build_sinus_viridis_16.py', str(seed), G.BUILD_VERSION, '--pkl', str(sd/'terrain.pkl'), '--out', str(out)]
    import build_sinus_viridis_16 as B
    d, terrain = B.load()
    water, blocked, ocean, ports = B.marine_layers(d, terrain)
    game, _ = G._load_a7m(a7m)
    gh, area, water_bits, river = G.island_fields(game)
    rep = json.loads((out/'Pruefbericht.json').read_text())
    fill = rep.get('slots', {}).get('own_river_fill_pos') or []
    B.write_layers(out/'layers.npz', d, terrain[1], water, ports, area, river, terrain[0][1::2, 1::2], fill)
    print(json.dumps(dict(layers=str(out/'layers.npz'), harbours=len(ports), build=int(terrain[1].sum()),
                          maritime=int(water.sum()))), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
