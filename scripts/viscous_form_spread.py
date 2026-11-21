# -*- coding: utf-8 -*-
#
# How much do the stored viscous-limit Love numbers depend on the form of the extrapolation delta -> 0?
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
"""Mock review 5, M2: the limit delta -> 0 is a quadratic in delta through three deltas; the internal shear layers
scale as E^(1/4) .. E^(1/3) of the core radius (E = (delta / r)^2), which suggests terms in delta^(1/2) and
delta^(2/3). The stored tables (earthtides.viscous: core K 72, deltas 1000/750/500 m, hydrostatic, level
figure) are extrapolated with three 3-parameter forms through the same three deltas:
   quad   a + b d + c d^2      (adopted, viscous.lagrange0)
   sqrt   a + b d + c d^(1/2)
   2/3    a + b d + c d^(2/3)
Away from the resonance the Love numbers on the grid points next to each tide; in the FCN window the poles and
coefficients of the per-delta resonance fits (viscous.fit1), with the damping of the poles from the slipping core
as in the tables, evaluated at the exact frequencies of P1, K1, psi1 and phi1. All solves come from the cache
(viscous.CACHE). Reported: each form minus the adopted quadratic, units 1e-6.

    .venv/bin/python scripts/viscous_form_spread.py  ->  results/viscous_form_spread.txt"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
warnings.filterwarnings('ignore')
import numpy as np

from earthtides import love, viscous

KEYS = ('h0', 'h2', 'l0', 'l1', 'l2', 'k')
FORMS = {'quad': 2.0, 'sqrt': 0.5, '2/3': 2.0 / 3.0}
AWAY = (('Mm', 0, 0.036292), ('Mf', 0, 0.073202), ('Q1', 1, 0.893244), ('O1', 1, 0.929536), ('OO1', 1, 1.075940),
        ('N2', 2, 1.895982), ('M2', 2, 1.932274), ('S2', 2, 2.0))
WINDOW_WAVES = (('P1', 0.997262), ('K1', 1.002738), ('psi1', 1.005476), ('phi1', 1.008214))


def extrap(vals, deltas, p):
    """Value at delta = 0 of a + b d + c d^p through the three (delta, value) pairs (arrays element-wise)."""
    d = np.asarray(deltas, float) / 1000.0
    A = np.stack([np.ones(3), d, d ** p], 1)
    W = np.linalg.inv(A)[0]                 # weights of the three values for the constant term
    return sum(w * np.asarray(v) for w, v in zip(W, vals))


def main(run):
    opts, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    deltas = viscous.settings(opts)['deltas']
    lines = [f'hydrostatic viscous limit (stored-table set-up), core K 72, deltas {deltas} m; form minus quadratic, '
             'units 1e-6', '', 'away from the resonance (grid point next to the tide, pointwise limits)',
             f'{"tide":6s}{"grid f":>10s}{"form":>6s}' + ''.join(f'{k:>9s}' for k in KEYS)]
    worst = {}
    for name, m, f in AWAY:
        if m == 1:          # the diurnal grid is the FCN window only: solve at the tide itself (cached for Q1/O1/OO1)
            fg = f
        else:
            g = np.array(viscous.grid(m))
            fg = float(g[np.argmin(np.abs(g - f))])
        runs = [viscous.solve_viscous(opts, m, fg, d)[0] for d in deltas]
        V = [np.array([r[k] for k in KEYS]) for r in runs]
        q = extrap(V, deltas, 2.0)
        for form, p in FORMS.items():
            if form == 'quad':
                continue
            dv = (extrap(V, deltas, p) - q).real * 1e6
            worst[name] = max(worst.get(name, 0.0), np.abs(dv).max())
            lines.append(f'{name:6s}{fg:10.5f}{form:>6s}' + ''.join(f'{x:+9.2f}' for x in dv))
    # FCN window: per-delta fits as in BandModels, extrapolated with each form
    bm = viscous.BandModels(opts, orders=(1,), jobs=1, progress=False)
    sp = love._run_jobs([(love.replace(opts, core='slipping', viscous=None, core_median=love.CORE_MEDIAN), 2, 1, fq)
                         for fq in viscous.grid(1)], 1, False, 0.0)
    kk = [k for k, x in sp[0].items() if isinstance(x, complex)]
    s = np.array(viscous.grid(1)) / viscous.SIDEREAL
    slip = viscous.fit1(s, np.array([[r[k] for k in kk] for r in sp]), deg=viscous.WIN_DEG)[0]
    keys = bm.models[1][1]
    deltas = bm.dl(1)                                   # the window's own deltas (viscous.DEFAULT['deltas1'])
    lines[0] += f'; FCN window deltas {deltas} m'
    P = [np.array([complex(*p) for p in q]) for q in bm.diag[1]['poles_per_delta']]
    C = []
    for d, pd in zip(deltas, P):
        L = np.array([[bm.raw[(1, fq, d)][k] for k in keys] for fq in viscous.grid(1)])
        C.append(np.linalg.lstsq(viscous._basis1(s, pd, viscous.WIN_DEG), L, rcond=None)[0])
    lines += ['', 'FCN window (pole fits per delta; poles and coefficients extrapolated with each form; damping of '
              'the poles from the slipping core)',
              f'{"tide":6s}{"form":>6s}{"FCN sd":>10s}' + ''.join(f'{k:>9s}' for k in KEYS)]
    ref = {}
    lines_im = ['', 'damping test: imaginary parts of the extrapolated poles (cpsd) against the anelastic damping of the '
                'slipping core, which the limit must reach as the Ekman damping goes to zero',
                f'  slipping core: FCN {slip[0].imag:+.2e}, FICN {slip[1].imag:+.2e}; per delta FCN '
                + ', '.join(f'{q[0].imag:+.2e}' for q in P)]
    for form, p in FORMS.items():
        poles = extrap(P, deltas, p)
        lines_im.append(f'  {form:5s}: FCN {poles[0].imag:+.2e}, FICN {poles[1].imag:+.2e}, FCN period '
                        f'{1 / (poles[0].real - 1):.2f} sd')
        poles = np.array([z.real + 1j * w.imag for z, w in zip(poles, slip)])
        c = extrap(C, deltas, p)
        for name, f in WINDOW_WAVES:
            y = viscous.eval1(poles, c, f / viscous.SIDEREAL, deg=viscous.WIN_DEG)
            v = np.array([y[keys.index(k)] for k in KEYS])
            if form == 'quad':
                ref[name] = v
                continue
            dv = (v - ref[name]).real * 1e6
            worst[name] = max(worst.get(name, 0.0), np.abs(dv).max())
            lines.append(f'{name:6s}{form:>6s}{1 / (poles[0].real - 1):10.2f}' + ''.join(f'{x:+9.2f}' for x in dv))
    lines += lines_im
    lines += ['', 'largest |form - quadratic| per tide (1e-6): ' + ', '.join(f'{n} {w:.1f}' for n, w in worst.items())]
    run.write_text(str(ROOT / 'results' / 'viscous_form_spread.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M2: dependence of the stored viscous limit on the form of the extrapolation',
             params=dict(forms=list(FORMS)), inputs=['tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
