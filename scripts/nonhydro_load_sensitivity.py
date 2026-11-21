# -*- coding: utf-8 -*-
#
# How much do the effects of the deviatoric stress depend on where the mantle loads sit? (mock review 6, M6)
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
"""Mock review 6, M6. The non-hydrostatic state of the paper (Sect. 6) carries zonal density anomalies
rho0 a_k P2 in two shells, lower mantle (CMB-670 km) and upper mantle (670 km-Moho), fitted to the excess J2 of
Chambat et al. (2010) and an excess flattening of the core-mantle boundary, supported elastically. The effect
of the deviatoric stress is quoted at the same FCN period, 431.4 sidereal days: route B (stress and slip terms)
minus route D (slip terms, no stress), each with the excess CMB flattening that gives that period
(scripts/stress_same_period.py: B 441 m - D 410 m; h0 changes by 1.45e-3 at K1).
Here the same comparison for other pairs of load shells (on PREM layer boundaries), same targets:
   base       CMB-670 km      | 670 km-Moho          (the paper)
   Dpp+UM     D'' (CMB-3630)  | 670 km-Moho
   LM+TZ      CMB-670 km      | 670-400 km
   LM+shallow CMB-5600 km     | 400 km-Moho
   Dpp+LM     D''             | 3630 km-670 km
For each pair and route the FCN period at CMB 380, 420 and 460 m, a quadratic for the CMB excess that gives
431.4 sd, then the Love numbers there (elastic PREM, level figure, inviscid slipping core K 4, N 24; M2 K 5,
N 30, as nonhydro_stress_split.py) and B - D.

    .venv/bin/python scripts/nonhydro_load_sensitivity.py [NPROC]  ->  results/nonhydro_load_sensitivity.txt"""
import sys
import warnings
from multiprocessing import Pool
sys.path.insert(0, 'src')
sys.path.insert(0, 'scripts')
warnings.filterwarnings('ignore')
import numpy as np

from earthtides.model import EarthModel
from earthtides.geometry import OMEGA_EARTH, figure
from earthtides.nonhydro import FlatSupport, FlatState, FlatMap
from earthtides.iers import iers_fit
import nonhydro_diurnal as nd
import nonhydro_stress_split as ss

NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TARGET = 431.4
CMBS = (380.0, 420.0, 460.0)
PAIRS = {'base': [(3480e3, 5701e3), (5701e3, 6346.6e3)],
         'Dpp+UM': [(3480e3, 3630e3), (5701e3, 6346.6e3)],
         'LM+TZ': [(3480e3, 5701e3), (5701e3, 5971e3)],
         'LM+shallow': [(3480e3, 5600e3), (5971e3, 6346.6e3)],
         'Dpp+LM': [(3480e3, 3630e3), (3630e3, 5701e3)]}
WAVES = (('O1', 1, 0.92700), ('P1', 1, 0.99454), ('K1', 1, 1.0), ('psi1', 1, 1.002730421), ('M2', 2, 1.92700))
KEYS = ('h0', 'h2', 'l0', 'l1', 'l2', 'k')
_C = {}


def state(pair, cmb):
    key = (pair, round(cmb, 3))
    if key not in _C:
        md, mds = EarthModel('data/PREM.dat'), EarthModel('data/PREMs.dat')
        base = figure(md, 'level')
        S = FlatSupport(md, mds, PAIRS[pair], base, OMEGA_EARTH)
        a = S.fit({'J2': 1.14e-5, 'cmb': cmb})
        st = FlatState(S, a, base, OMEGA_EARTH)
        _C[key] = (md, FlatMap(base, st), st, a, S.response(a))
    return _C[key]


def job(arg):
    kind, pair, r, cmb, m, sig = arg
    md, geo, st, a, resp = state(pair, cmb)
    nh = ss.route(st, r)
    if kind == 'fcn':
        return arg, 1 / (nd.fcn(md, geo, nh) - 1)
    sigs = (1 - 1e-5, 1 + 1e-5) if (m == 1 and sig == 1.0) else (sig,)
    f = []
    for s in sigs:
        T = ss.solve(md, geo, nh, m, s)
        x = iers_fit(T, geo)
        x['k'] = T.results()['kk']
        f.append(x)
    return arg, {k: float(np.mean([x[k].real for x in f])) for k in KEYS}


def main():
    from provenance import Run
    with Run('mock review 6 M6: deviatoric-stress effect at the same FCN period for other load shells',
             params=dict(pairs={k: [list(s) for s in v] for k, v in PAIRS.items()}, cmbs=CMBS, target=TARGET),
             inputs=['data/PREM.dat', 'data/PREMs.dat']) as run:
        jobs = [('fcn', p, r, c, 1, 0.0) for p in PAIRS for r in 'BD' for c in CMBS]
        with Pool(NPROC) as pool:
            per = dict(pool.map(job, jobs, chunksize=1))
        cmb_at = {}
        for p in PAIRS:
            for r in 'BD':
                per_c = [per[('fcn', p, r, c, 1, 0.0)] for c in CMBS]
                q = np.polyfit(per_c, CMBS, 2)              # CMB excess as a function of the period
                cmb_at[(p, r)] = float(np.polyval(q, TARGET))
        jobs = [('fcn', p, r, cmb_at[(p, r)], 1, 0.0) for p in PAIRS for r in 'BD'] + \
               [('love', p, r, cmb_at[(p, r)], m, s) for p in PAIRS for r in 'BD' for _, m, s in WAVES]
        with Pool(NPROC) as pool:
            res = dict(pool.map(job, jobs, chunksize=1))
        lines = ['elastic PREM, excess J2 1.14e-5, level figure, inviscid slipping core; B = stress and slip terms, '
                 'D = slip terms only; each at the CMB excess that gives FCN 431.4 sd', '',
                 f'{"pair":11s} {"shells (km radius)":34s} {"CMB B":>7s} {"FCN B":>7s} {"CMB D":>7s} {"FCN D":>7s}'
                 '   loads a_k (B)']
        for p, sh in PAIRS.items():
            a = state(p, cmb_at[(p, 'B')])[3]
            lines.append(f'{p:11s} {" | ".join(f"{x / 1e3:.0f}-{y / 1e3:.0f}" for x, y in sh):34s} '
                         f'{cmb_at[(p, "B")]:7.1f} {res[("fcn", p, "B", cmb_at[(p, "B")], 1, 0.0)]:7.2f} '
                         f'{cmb_at[(p, "D")]:7.1f} {res[("fcn", p, "D", cmb_at[(p, "D")], 1, 0.0)]:7.2f}   '
                         + ' '.join(f'{x:+.2e}' for x in np.atleast_1d(a)))
        lines += ['', 'B - D at the same period, 1e-5', f'{"pair":11s} {"wave":6s} ' + ' '.join(f'{k:>9s}' for k in KEYS)]
        summ = {}
        for p in PAIRS:
            for w, m, s in WAVES:
                b = res[('love', p, 'B', cmb_at[(p, 'B')], m, s)]
                d = res[('love', p, 'D', cmb_at[(p, 'D')], m, s)]
                dv = [b[k] - d[k] for k in KEYS]
                summ[(p, w)] = dv
                lines.append(f'{p:11s} {w:6s} ' + ' '.join(f'{1e5 * v:+9.2f}' for v in dv))
        lines += ['', 'h0, B - D (1e-5), per pair: ' + '; '.join(
            f'{p}: ' + ', '.join(f'{w} {1e5 * summ[(p, w)][0]:+.1f}' for w in ('P1', 'K1', 'psi1')) for p in PAIRS)]
        run.write_text('results/nonhydro_load_sensitivity.txt', '\n'.join(lines) + '\n')
        print('\n'.join(lines))


if __name__ == '__main__':
    main()
