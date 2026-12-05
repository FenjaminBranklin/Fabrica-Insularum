"""R3: exported island vs OG size template: payload fields + byte lengths of every size-dependent grid, MapSize, LOD file layout."""
import sys, struct, json, collections
from pathlib import Path
WS = Path(__file__).resolve().parent; sys.path.insert(0, str(WS)); import appenv; appenv.setup(); del_args = sys.argv[1:]; del sys.argv[1:]
import ogdata, rda_writer
from native_io import db, attributes
def sig(doc, skip_objects=True):
    d = collections.OrderedDict()
    for i, n, b, s in attributes(doc):
        if 'AreaManagerData' in s or 'PropGrid' in s or 'AreaIDs' in s or 'ForestChunkMap' in s or 'HerdAreas' in s or 'ObjectGroupCollection' in s:
            continue
        d.setdefault('/'.join(s[-3:])+':'+n, []).append(len(b))
    return d
def check(a7m, minfo, tpl_a7m, tpl_minfo, gd, tpl_gd):
    A = rda_writer.read_rda(Path(a7m).read_bytes()); B = rda_writer.read_rda(Path(tpl_a7m).read_bytes())
    res = {}
    for k in ('gamedata.data', 'rd3d.data'):
        sa, sb = sig(db.parse(A[k])), sig(db.parse(B[k]))
        res[k] = dict(fields_equal=list(sa) == list(sb), len_mismatch=[f for f in sa if f in sb and sa[f] != sb[f]][:10])
    ms = lambda p: next(struct.unpack('<ii', v) for _, n, v, s in attributes(db.parse(Path(p).read_bytes())) if n == 'MapSize')
    res['map_size'] = [ms(minfo), ms(tpl_minfo)]
    lay = lambda g: {k: sorted(int(p.name) for p in (Path(g)/k).iterdir()) for k in ('meshes', 'normalmaps', 'tintmaps', 'materialmaps')}
    res['lod_levels_equal'] = lay(gd) == lay(tpl_gd)
    res['art'] = sorted(p.name for p in Path(gd).iterdir() if p.is_file()) == sorted(p.name for p in Path(tpl_gd).iterdir() if p.is_file())
    res['ok'] = all(v['fields_equal'] and not v['len_mismatch'] for k, v in res.items() if k.endswith('.data')) and res['map_size'][0] == res['map_size'][1] and res['lod_levels_equal'] and res['art']
    return res
if __name__ == '__main__':
    import groessen_r3 as G
    size, seed = del_args[0], int(del_args[1])
    b = G.WORK/size/f's{seed:03d}'/'build'/'[Map] Sinus Viridis (TAMPER)'/'data/sinus_viridis/vg3'/G.XL_STEM
    tp = G.template_paths(size)
    print(json.dumps(check(b/(G.XL_STEM+'.a7m'), b/(G.XL_STEM+'.a7minfo'), tp['a7m'], tp['a7minfo'], b/'_gamedata'/G.XL_STEM, tp['gd']), indent=1))
