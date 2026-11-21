# -*- coding: utf-8 -*-
#
# Uncertainty of the stored viscous limit: the tables' delta triplet against one step thinner.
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
"""Mock review 5, M2. The stored tables take the quadratic limit through delta = 1000/750/500 m (core K 72,
hydrostatic, level figure). The same quadratic through 750/500/350 m (K 72 is converged at 350 m: feature map
2026-11-20) estimates its error: in the FCN window with the full model of the tables (pole fits per delta,
poles and coefficients extrapolated, damping of the poles from the slipping core), at P1, K1, psi1, phi1; away from
the resonance pointwise at Mf (grid point 0.07 cpd), O1, OO1 (exact frequencies) and M2 (grid point 1.9325 cpd).
New solves: delta 350 m on the window grid and at the four other points (cached in viscous.CACHE).

    .venv/bin/python scripts/viscous_delta_triplet.py  ->  results/viscous_delta_triplet.txt"""
import sys
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
warnings.filterwarnings('ignore')
import numpy as np

from earthtides import love, viscous

KEYS = ('h0', 'h2', 'l0', 'l1', 'l2', 'k')
THIN = (750.0, 500.0, 350.0)
WIN = (('P1', 0.997262), ('K1', 1.002738), ('psi1', 1.005476), ('phi1', 1.008214))
AWAY = (('Mf', 0, 0.07), ('O1', 1, 0.929536), ('OO1', 1, 1.075940), ('M2', 2, 1.9325))


def main(run):
    opts, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    adopted = viscous.settings(opts)['deltas']                      # 1000/750/500 (long-period, semidiurnal)
    # the window as stored before 2026-11-21 (deltas1 = deltas) against one step thinner (now the default deltas1)
    opts = replace(opts, viscous=dict(opts.viscous or {}, deltas1=adopted))
    thin = replace(opts, viscous=dict(opts.viscous or {}, deltas=THIN, deltas1=THIN))
    slip_o = replace(opts, core='slipping', viscous=None, core_median=love.CORE_MEDIAN)
    sp = love._run_jobs([(slip_o, 2, 1, f) for f in viscous.grid(1)], 1, False, 0.0)
    kk = [k for k, x in sp[0].items() if isinstance(x, complex)]
    slip = viscous.fit1(np.array(viscous.grid(1)) / viscous.SIDEREAL, np.array([[r[k] for k in kk] for r in sp]),
                        deg=viscous.WIN_DEG)[0]
    lines = [f'hydrostatic viscous limit, core K 72; adopted deltas {adopted}, thin {THIN}; thin minus adopted, 1e-6',
             '', 'FCN window (model of the tables)']
    B = {}
    for lab, o in (('adopted', opts), ('thin', thin)):
        bm = viscous.BandModels(o, orders=(1,), jobs=1, progress=True, slip_poles={'target': slip})
        B[lab] = bm
        d = bm.diag[1]
        lines.append(f'  {lab:8s} FCN {d["fcn_period_sd"]:.3f} sd; extrapolated FCN damping '
                     f'{d["poles_extrapolated"][0][1]:+.2e} (slipping {slip[0].imag:+.2e}); fit residual per delta '
                     + ', '.join(f'{x:.1e}' for x in d['fit_residual_per_delta']))
    lines.append(f'{"tide":6s}' + ''.join(f'{k:>18s}' for k in KEYS))
    worst = {}
    for name, f in WIN:
        a, t = B['adopted'](1, f), B['thin'](1, f)
        dv = [(t[k] - a[k]) * 1e6 for k in KEYS]
        worst[name] = max(abs(x) for x in dv)
        lines.append(f'{name:6s}' + ''.join(f'{x.real:+9.1f}/{x.imag:<+8.1f}' for x in dv))
    lines += ['', 'away from the resonance (pointwise quadratic limits)']
    for name, m, f in AWAY:
        runs = {d: viscous.solve_viscous(opts, m, f, d)[0] for d in sorted(set(adopted) | set(THIN), reverse=True)}
        lim = {lab: {k: complex(viscous.lagrange0([runs[d][k] for d in ds], ds)) for k in KEYS}
               for lab, ds in (('adopted', adopted), ('thin', THIN))}
        dv = [(lim['thin'][k] - lim['adopted'][k]) * 1e6 for k in KEYS]
        worst[name] = max(abs(x) for x in dv)
        lines.append(f'{name:6s}' + ''.join(f'{x.real:+9.2f}/{x.imag:<+8.2f}' for x in dv))
    lines += ['', 'largest |thin - adopted| (1e-6): ' + ', '.join(f'{n} {w:.1f}' for n, w in worst.items())]
    run.write_text(str(ROOT / 'results' / 'viscous_delta_triplet.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M2: stored viscous limit, delta triplet 1000/750/500 vs 750/500/350',
             params=dict(thin=THIN), inputs=['tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
