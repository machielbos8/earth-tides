# -*- coding: utf-8 -*-
#
# Where does the delta-dependence of h0 at O1 come from: the free core nutation or the background?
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
# 26/11/2026 Machiel Bos
#===============================================================================
"""Fig. S7 (scripts/viscous_delta_dependence.py) shows that at O1, for Ekman layers of 500 to 3000 m, Im h0 of the
viscous core is a straight line in delta (Ekman dissipation on top of the slipping core), but Re h0 bends with a
curvature of about -0.4e-6 per km2. The Ekman layers move the free core nutation (FCN) pole linearly in delta
(damping 8.4e-4 cycles per sidereal day per km, results/viscous_delta_vs_limit_K12.txt); a pole term
R / (sigma - p0 - a delta) has a real second-order part -R a^2 delta^2 / (sigma - p0)^3, positive below the FCN.
So is the curvature at O1 the FCN term, or the background (the Ekman layers acting on the forced flow directly)?

At each delta the degree-2, order-1 h0 (and k) is solved at eight frequencies from O1 to just below the FCN
(0.927 ... 0.988 cycles per sidereal day: the FCN term changes by a factor ~6 there, the background little; the
free inner core nutation near 0.998 and the narrow features near Q1 stay outside) and fitted by
    h(s) = c0 + c1 (s - s_O1) + R / (s - p),     s in cycles per sidereal day, p and R complex and free.
At O1 the two parts, background c0 and FCN term R / (s_O1 - p), are then followed as functions of delta.
Same set-up as Fig. S7 (tools/stored_tables/love_PREM_hydrostatic_viscous.toml: hydrostatic, anelastic, level
figure, core K 72); every solve is cached.

    .venv/bin/python scripts/viscous_o1_decomposition.py   ->  results/viscous_o1_decomposition.txt"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
warnings.filterwarnings('ignore')
import numpy as np

from earthtides import viscous
from viscous_delta_dependence import setup

SIDEREAL = 1.0027379                         # cycles per day in one cycle per sidereal day
F_O1 = 0.929536                              # cpd, as in viscous_delta_dependence.py (cached there)
S_O1 = F_O1 / SIDEREAL
SWEEP = (S_O1, 0.935, 0.945, 0.955, 0.965, 0.975, 0.982, 0.988)     # cycles per sidereal day
DELTAS = (3000.0, 2000.0, 1400.0, 1000.0, 750.0, 500.0)
KEYS = ('h0', 'k')


def fit(s, y):
    """c0 + c1 (s - S_O1) + R / (s - p): linear in (c0, c1, R) for given p; p by a 2-D search + Newton polish."""
    s = np.asarray(s)
    y = np.asarray(y)

    def lin(p):
        A = np.column_stack([np.ones_like(s), s - S_O1, 1.0 / (s - p)]).astype(complex)
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return c, np.linalg.norm(A @ c - y)

    best = None
    for pr in np.linspace(1.001, 1.004, 31):                 # the FCN near 1.0022 cycles per sidereal day
        for pi in np.linspace(-1e-5, 5e-3, 41):
            r = lin(pr + 1j * pi)[1]
            if best is None or r < best[0]:
                best = (r, pr + 1j * pi)
    p = best[1]
    for _ in range(60):                                       # Gauss-Newton in (Re p, Im p) on the residual norm
        r0 = lin(p)[1]
        h = 1e-7
        gr = (lin(p + h)[1] - r0) / h
        gi = (lin(p + 1j * h)[1] - r0) / h
        step = -1e-5 * (gr + 1j * gi) / max(abs(gr + 1j * gi), 1e-30)
        if lin(p + step)[1] < r0:
            p = p + step
        else:
            break
    from scipy.optimize import minimize
    res = minimize(lambda v: lin(v[0] + 1j * v[1])[1], [p.real, p.imag], method='Nelder-Mead',
                   options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
    p = res.x[0] + 1j * res.x[1]
    c, r = lin(p)
    return p, c, r / np.sqrt(len(s))


def main(run):
    opts = setup()
    lines = ['h0 and k of the viscous core at O1 split into background and FCN term, per delta (stored-table set-up,',
             'core K 72); fit c0 + c1 (s - s_O1) + R / (s - p) over s = ' + ', '.join(f'{x:.4f}' for x in SWEEP)
             + ' cycles per sidereal day', '']
    parts = {k: {} for k in KEYS}
    for d in DELTAS:
        sols = []
        for s in SWEEP:
            sols.append(viscous.solve_viscous(opts, 1, s * SIDEREAL if s != S_O1 else F_O1, d)[0])
            print(f'delta {d:.0f} m, s {s:.4f} done', flush=True)
        for k in KEYS:
            y = [complex(x[k]) for x in sols]
            p, c, rms = fit(SWEEP, y)
            fcn = c[2] / (S_O1 - p)
            parts[k][d] = (c[0], fcn, p, c[2], rms, y[0])
            lines.append(f'{k:3s} delta {d:6.0f} m: pole {p.real:.6f}{p.imag:+.3e}i (FCN {1 / (p.real - 1):.1f} sd)  '
                         f'R {c[2].real:+.4e}{c[2].imag:+.3e}i  fit rms {rms * 1e6:.3f}e-6  '
                         f'O1: total {y[0].real:.7f}{y[0].imag:+.7f}i  background {c[0].real:.7f}{c[0].imag:+.7f}i  '
                         f'FCN {fcn.real:+.7f}{fcn.imag:+.7f}i')
    lines.append('')
    x = np.array(DELTAS) / 1000
    for k in KEYS:
        lines.append(f'{k}: the parts at O1 against delta (1e-6; relative to their values at the thinnest delta), '
                     'and a quadratic fit in delta [km]: slope per km, curvature per km2')
        for name, idx in (('total', 5), ('background', 0), ('FCN term', 1)):
            v = np.array([parts[k][d][idx] for d in DELTAS])
            v0 = v[-1]
            for part in ('real', 'imag'):
                y = getattr(v - v0, part) * 1e6
                c = np.polyfit(x, getattr(v, part) * 1e6, 2)
                lines.append(f'  {name:10s} {part:4s} ' + ' '.join(f'{int(d)}:{yy:+8.3f}' for d, yy in zip(DELTAS, y))
                             + f'   slope {c[1]:+7.3f}  curv {c[0]:+7.3f}')
        lines.append('')
    run.write_text(str(ROOT / 'results' / 'viscous_o1_decomposition.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('Re h0 at O1 against delta: FCN term or background? (Fig. S7 follow-up)',
             params=dict(sweep=SWEEP, deltas=DELTAS), inputs=['tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
