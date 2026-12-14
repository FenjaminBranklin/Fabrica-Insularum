import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ogdata
R = Path(__file__).resolve().parent
ogdata.DECODED = R/'decoded'; ogdata.RAW = R/'og'; ogdata.CACHE = R/'cache'
def load(name):
    if (R/'decoded_og'/name).exists() and not (R/'decoded'/name).exists():
        ogdata.DECODED = R/'decoded_og'; ogdata.RAW = R.parent / 'og-islands'; ogdata.CACHE = R.parent / 'og-cache'
    else:
        ogdata.DECODED = R/'decoded'; ogdata.RAW = R/'og'; ogdata.CACHE = R/'cache'
    return ogdata.Island(name)
if __name__ == '__main__':
    for n in sys.argv[1:]:
        t = time.time(); I = load(n)
        print(n, I.n, I.h.shape, 'land', int((I.th > 0).sum()), 'area ids', sorted(set(I.area.ravel().tolist()))[:20], round(time.time()-t, 1), 's', flush=True)
