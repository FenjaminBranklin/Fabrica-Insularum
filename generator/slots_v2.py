"""V2 slot rule (tester decision #879, replaces #290; report reports/generator/v2-fluss-zuerst.md).

* Number of mine / river slots per island drawn from the seed inside the span of the OG islands of the class
  (work/v2/og-slots.json, measured with blick_v1.slot_sites on the 12 roman XL / L islands):
      XL mine 10-18, river 13;   L mine 9-12, river 11-12.
  The draw leans to the middle (Beta(2.5, 2.5)), e.g. XL mostly 12-16 instead of always 18.
* No mine wall: at most GROUP_TOP of the drawn mines on one mountain group (OG median of mine_group_top = .55,
  was .6) and a minimum distance between two mine accesses = OG class median of the smallest nearest-neighbour
  distance (XL 9.6, L 20.8 tiles) in every pick pass (XL: the window core distance 18.5 is already larger).
* Still only complete OG sites (slots_v112 / slots_r3b unchanged in that respect).

ON by default; V2_SLOTS_OFF=1 restores the #290 targets (class maximum).  The seed comes from V2_SEED (set by
konstrukt_a1.hook for the build children); without it the #290 targets stay.
"""
import json
import os
import zlib
from pathlib import Path

import numpy as np

VERSION = 'v2.1+f1'
ON = os.environ.get('V2_SLOTS_OFF', '') != '1'
OG_SPAN = {'XL': dict(mine=(10, 18), river=(13, 13)), 'L': dict(mine=(9, 12), river=(11, 12)),
           # SM: OG Latium M (medium_01..08: 5-9 mines, up to 7 river slots) and S (small_01..07: 3-5 mines; the
           # river class SF = small_07: 2 river slots).  Lower end = slot objects of the class template, which the build
           # never removes (same construction as XL 10 / 13 = extralarge_04 and L 9 = large_01): medium_01 carries
           # 7 mine + 4 river slots, small_07 4 mine + 2 river slots.  M river: 4-5 (OG median 4, medium_02 / _08 5;
           # the 7 of medium_04 need seven separate 20-tile stretches, more than a generated 150-220 tile river has).
           'M': dict(mine=(7, 9), river=(4, 5)), 'SF': dict(mine=(4, 5), river=(2, 2))}
GROUP_TOP = .55                     # median of OG mine_group_top over the 12 roman XL / L islands
GAP_OG = {'XL': 9.6, 'L': 20.8,     # median over the class of the smallest mine-to-mine distance (tiles)
          'M': 14.76, 'SF': 16.1}   # SM: og_sm.py (medium_01..08 / small_01..07)
CORE_GAP = 18.5                     # konstrukt_a1.FILL_TAKE (cores of two pasted OG mine windows never overlap)
# Slot objects the class template already carries.  slots_r3b.clone_slots only ADDS clones, it never removes
# a template slot, and slots_v112.author_objects places every template slot: a draw below this count was not
# built (L draw 11 -> 12 river slots) and the missing OG site was filled with an own position (L-0004
# own_river_fill = 1).  v2.1: the draw is floored at the template count (L river 12 = OG class maximum).
TEMPLATE_FLOOR = {'L': dict(river=12)}


def draw(size, seed):
    """-> dict(mine=n, river=n) for (size, seed), or None outside the OG classes / with the rule off."""
    if not ON or size not in OG_SPAN:
        return None
    rng = np.random.default_rng([int(seed), zlib.crc32(size.encode()), 879])
    out = {}
    for k in ('mine', 'river'):
        lo, hi = OG_SPAN[size][k]
        out[k] = int(round(lo+rng.beta(2.5, 2.5)*(hi-lo)))
    for k, v in TEMPLATE_FLOOR.get(size, {}).items():
        out[k] = max(out[k], v)
    return out


# F1 (tester 20.11.: mine wall of five, mine at a 5 m hill): konstrukt_a1.mine_pick places mines only under the hard
# F1 rules (real mountain, <= 2 per flank, OG minimum distance).  When the drawn number does not fit under these rules
# the island gets fewer mines, never below the lower end of the OG span; the terrain stage writes the achieved number
# into the seed folder (F1_CAP) and every later target query (build clone, pre-gate, gate) uses it.
F1_ON = os.environ.get('F1_MINES_OFF', '') != '1'
F1_CAP = 'f1-mine-cap.json'
# smallest mine-to-mine distance on any OG island of the class (work/f1/og-mines.txt, blick/plateau_b3 slot read):
# XL 5.1 (extralarge_02), L 9.8 (large_09) tiles.  The class median GAP_OG above is larger and stays the pick rule;
# F1 checks the OG minimum as a hard floor at the end of the pick.
GAP_OG_MIN = {'XL': 5.0625, 'L': 9.84578, 'M': 8.66758, 'SF': 9.05538}
RISE_OG_MIN = {'XL': 5.50960, 'L': 3.40175,  # peak within 40 tiles minus the exported entrance elevation
               'M': 4.09683, 'SF': 5.17976}


def _cap_path():
    if os.environ.get('F1_MINE_CAP_PATH'):
        return Path(os.environ['F1_MINE_CAP_PATH'])
    seed, size = os.environ.get('V2_SEED'), os.environ.get('A1_SIZE')
    if seed in (None, '') or not size:
        return None
    root = Path(os.environ['A1_SEED_ROOT']) if os.environ.get('A1_SEED_ROOT') else Path(__file__).resolve().parent/'work/a1'
    return root/size/f's{int(seed):03d}'/F1_CAP


def set_mine_cap(want, got):
    """Terrain stage: the F1 rules placed `got` of `want` mines -> cap file (removed when everything fit)."""
    p = _cap_path()
    if p is None or not F1_ON:
        return
    if got >= want:
        if p.exists():
            p.unlink()
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(want=int(want), got=int(got))))
    tmp.replace(p)


def clear_mine_cap():
    p = _cap_path()
    if p is not None and p.exists():
        p.unlink()


def targets(size, default):
    """Slot targets for this process: the seed draw (env V2_SEED) or `default` (= #290 class maximum); F1: capped
    by the number of mines the hard F1 rules could place (never below the OG class minimum)."""
    s = os.environ.get('V2_SEED')
    d = draw(size, int(s)) if s not in (None, '') else None
    if d and F1_ON:
        p = _cap_path()
        if p is not None and p.exists():
            try:
                got = int(json.loads(p.read_text())['got'])
                d['mine'] = max(OG_SPAN[size]['mine'][0], min(d['mine'], got))
            except (ValueError, KeyError, OSError):
                pass
    return d or default


def mine_gap(size):
    """Minimum distance of a new mine access to every taken slot (konstrukt_a1.mine_pick, all passes)."""
    return max(GAP_OG.get(size, 0.), GAP_OG_MIN.get(size, 0.) if F1_ON else 0.) if ON else 0.


if __name__ == '__main__':
    import sys
    size = sys.argv[1] if len(sys.argv) > 1 else 'XL'
    from collections import Counter
    c = Counter(draw(size, s)['mine'] for s in range(1, 1001))
    r = Counter(draw(size, s)['river'] for s in range(1, 1001))
    print(size, 'mine', sorted(c.items()), 'river', sorted(r.items()))
