# -*- coding: utf-8 -*-
#
# Viscous limit at the exact frequencies of Q1, O1 and OO1 (the diurnal rows of Table S1 outside the FCN window).
#
# This file is part of earth-tides 1.1.
#
# earth-tides is distributed under a source-available license.
# It may be used free of charge for academic, research, and other
# non-commercial purposes.
# Commercial use is not permitted under this license and requires a
# separate agreement with TeroMovigo - Earth Innovation Lda.
# The complete license terms are provided in the LICENSE file.
#
# 21/11/2026 Machiel Bos
#===============================================================================
"""The stored tables take Q1, O1 and OO1 from the slipping core (the frequency model of the viscous limit is not
stable next to the moving inertial features of the diurnal band). For single waves no frequency model is needed:
here the viscous limit is solved at each wave's exact catalogue frequency (love_PREM_allwaves.json), core K 72,
hydrostatic, with two delta triplets (1000/750/500 m, the tables' one, and 1250/1000/750 m) to show how well the
limit is defined there; the non-hydrostatic correction (one K = 12 in every layer, as in the long-period and
semidiurnal bands of the tables) at 1000/750/500 m. Compared with the slipping-core values of the stored tables.

    .venv/bin/python scripts/viscous_s1_diurnal.py  ->  results/viscous_s1_diurnal.txt (+ .json)"""
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from earthtides import love, viscous

WAVES = (('Q1', (1, -2, 0, 1, 0, 0)), ('O1', (1, -1, 0, 0, 0, 0)), ('OO1', (1, 3, 0, 0, 0, 0)))
KEYS = ('h0', 'h2', 'l0', 'l1', 'l2', 'lp', 'k')
TRIPLETS = ((1000.0, 750.0, 500.0), (1250.0, 1000.0, 750.0))
K_CORR = 12


def entry(name, dood):
    E = json.loads((Path(__import__('earthtides').__file__).resolve().parent / 'data' / f'{name}.json').read_text())['entries']
    return next(e for e in E if e['n'] == 2 and tuple(e.get('doodson', ())[:6]) == dood)


def cval(e, k):
    return complex(*e[k])


def main(run):
    oh, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    on, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_viscous.toml'))
    deltas = sorted({d for t in TRIPLETS for d in t}, reverse=True)
    vu = dict(on.viscous or {}, K=K_CORR, uniform=True)
    out, lines = {}, ['viscous limit at the exact wave frequencies, core K 72, hydrostatic; non-hydrostatic = + '
                      f'(nh - h) at one K = {K_CORR}; values and differences in 1e-6 (Re/Im)']
    for name, dood in WAVES:
        f = entry('love_PREM_allwaves_hydrostatic', dood)['f_cpd']
        per = {}
        for d in deltas:
            p, info = viscous.solve_viscous(oh, 1, f, d)
            per[d] = p
            print(f'{name} delta {d:g}: {info["sec"]:.0f} s, {info["gb"]:.1f} GB', flush=True)
        lim = {t: {k: complex(viscous.lagrange0([per[d][k] for d in t], t)) for k in KEYS} for t in TRIPLETS}
        corr = []
        for d in TRIPLETS[0]:
            pn = viscous.solve_viscous(replace(on, viscous=vu), 1, f, d)[0]
            ph = viscous.solve_viscous(replace(replace(on, nonhydrostatic=None), viscous=vu), 1, f, d)[0]
            corr.append({k: pn[k] - ph[k] for k in KEYS})
        cl = {k: complex(viscous.lagrange0([c[k] for c in corr], TRIPLETS[0])) for k in KEYS}
        nh = {k: lim[TRIPLETS[0]][k] + cl[k] for k in KEYS}
        sh, sn = entry('love_PREM_allwaves_hydrostatic', dood), entry('love_PREM_allwaves', dood)
        # Table S1 (as the FCN window of the tables): hydrostatic viscous limit + the slipping core's
        # non-hydrostatic correction (the one-K = 12 viscous correction is spurious at Q1: Im h0 -72e-6)
        s1 = {k: lim[TRIPLETS[0]][k] + cval(sn, k) - cval(sh, k) for k in KEYS}
        out[name] = dict(f_cpd=f, hydrostatic={k: [v.real, v.imag] for k, v in lim[TRIPLETS[0]].items()},
                         table_s1={k: [v.real, v.imag] for k, v in s1.items()},
                         hydrostatic_alt_triplet={k: [v.real, v.imag] for k, v in lim[TRIPLETS[1]].items()},
                         nonhydrostatic={k: [v.real, v.imag] for k, v in nh.items()},
                         per_delta={str(d): {k: [v.real, v.imag] for k, v in per[d].items() if k in KEYS}
                                    for d in deltas})
        lines += ['', f'== {name}  f = {f:.6f} cpd = {f / viscous.SIDEREAL:.6f} cpsd',
                  f'{"":28s}' + ''.join(f'{k:>18s}' for k in KEYS)]
        fmt = lambda z: f'{z.real * 1e6:+9.1f}/{z.imag * 1e6:<+8.1f}'
        for d in deltas:
            lines.append(f'  delta {d:6g} minus limit     ' + ''.join(fmt(per[d][k] - lim[TRIPLETS[0]][k]) for k in KEYS))
        lines += [f'  limit (1000/750/500)       ' + ''.join(f'{lim[TRIPLETS[0]][k].real:+18.6f}' for k in KEYS),
                  f'  alt triplet minus limit    ' + ''.join(fmt(lim[TRIPLETS[1]][k] - lim[TRIPLETS[0]][k]) for k in KEYS),
                  f'  slipping (h) minus limit   ' + ''.join(fmt(cval(sh, k) - lim[TRIPLETS[0]][k]) for k in KEYS),
                  f'  nh correction (K {K_CORR})       ' + ''.join(fmt(cl[k]) for k in KEYS),
                  f'  slipping (nh) minus nh     ' + ''.join(fmt(cval(sn, k) - nh[k]) for k in KEYS),
                  f'  slipping nh correction     ' + ''.join(fmt(cval(sn, k) - cval(sh, k)) for k in KEYS),
                  f'  Table S1 minus slipping nh ' + ''.join(fmt(s1[k] - cval(sn, k)) for k in KEYS)]
    run.write_text(str(ROOT / 'results' / 'viscous_s1_diurnal.txt'), '\n'.join(lines) + '\n')
    run.write_text(str(ROOT / 'results' / 'viscous_s1_diurnal.json'), json.dumps(out, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('Table S1: viscous limit at Q1, O1, OO1 (exact frequencies, two delta triplets) vs slipping core',
             params=dict(triplets=TRIPLETS, K_corr=K_CORR),
             inputs=['tools/stored_tables/love_PREM_viscous.toml',
                     'tools/stored_tables/love_PREM_hydrostatic_viscous.toml',
                     'src/earthtides/data/love_PREM_allwaves.json',
                     'src/earthtides/data/love_PREM_allwaves_hydrostatic.json']) as run:
        main(run)
