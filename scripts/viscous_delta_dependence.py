# -*- coding: utf-8 -*-
#
# The Love numbers of the viscous core as functions of the Ekman-layer thickness delta (mock review 6, M3).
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
"""Mock review 6, M3. Tidally forced inertial waves in a shell can dissipate at a rate independent of the viscosity
(Ogilvie 2009; Rieutord & Valdettaro 2010). Does the viscous core of the stored tables keep an imaginary part that
does not vanish as delta -> 0, and is the quadratic limit through 1000/750/500 m an extrapolation the data support?
Stored-table set-up (tools/stored_tables/love_PREM_hydrostatic_viscous.toml: hydrostatic, anelastic, level figure,
core K 72), at
   Q1    0.893244 cpd, the tide (next to the features near 0.89 cpsd)
   F     0.909483 cpd = 0.907 cpsd, the inertial attractor of Fig. 3b of the paper
   O1    0.929536 cpd, the tide
   M2    grid point 1.9325 cpd
and delta = 1000, 750, 500, 350, 250 m. Reference: the slipping inviscid core (anelastic mantle, same set-up,
core_median of the tables), whose only loss is the anelasticity of the mantle. Tests:
  (1) out of sample: the quadratic through 1000/750/500 m predicts 350 and 250 m;
  (2) the viscous part of the lag, Im(viscous) - Im(slipping), as delta shrinks.

    .venv/bin/python scripts/viscous_delta_dependence.py  ->  results/viscous_delta_dependence.txt,
                                                           paper_pepi/figures/fig_delta_dependence.pdf
    .venv/bin/python scripts/viscous_delta_dependence.py --prefill Q1   solves of one point only (into the cache)
    .venv/bin/python scripts/viscous_delta_dependence.py --K 96 [--prefill Q1]   the same with core K 96 at Q1, F
        and O1 (resolution check of the 250 m points), plus K96 - K72 at every delta
        ->  results/viscous_delta_dependence_K96.txt (no figure)"""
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

KEYS = ('h0', 'h2', 'l0', 'k')
POINTS = (('Q1', 1, 0.893244), ('F 0.907 cpsd', 1, 0.909483177106091), ('O1', 1, 0.929536), ('M2', 2, 1.9325))
DELTAS = (1000.0, 750.0, 500.0, 350.0, 250.0)
FIT = (1000.0, 750.0, 500.0)
KCORE = int(sys.argv[sys.argv.index('--K') + 1]) if '--K' in sys.argv else 72
if KCORE != 72:
    POINTS = POINTS[:3]                  # Q1, the attractor, O1 (control)
SUF = '' if KCORE == 72 else f'_K{KCORE}'


def setup(K=None):
    opts, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    K = KCORE if K is None else K
    return opts if K == 72 else replace(opts, viscous=dict(opts.viscous or {}, K=K))


def quad(ds, ys, d):
    """Quadratic through (ds, ys) evaluated at d (d = 0: viscous.lagrange0)."""
    c = np.polyfit(np.array(ds), np.array(ys), 2)
    return np.polyval(c, d)


def main(run):
    opts = setup()
    slip_o = replace(opts, core='slipping', viscous=None, core_median=love.CORE_MEDIAN)
    lines = [f'viscous core, stored-table set-up (hydrostatic, anelastic, level figure, core K {KCORE}); units 1e-6',
             f'quadratic through {FIT} m; "pred" = its value at 350 and 250 m minus the computed one', '']
    data = {}
    for name, m, f in POINTS:
        runs = {}
        for d in DELTAS:
            runs[d] = viscous.solve_viscous(opts, m, f, d)[0]
            print(f'{name} delta {d:.0f} m done', flush=True)
        slip = love._run_jobs([(slip_o, 2, m, f)], 1, False, 0.0)[0]
        data[name] = (runs, slip)
        lines.append(f'{name} (m {m}, {f} cpd)')
        lines.append(f'  {"key":4s}{"limit Re":>12s}{"limit Im":>12s}{"slip Im":>12s}'
                     + ''.join(f'{"Im-slip " + str(int(d)):>15s}' for d in DELTAS)
                     + f'{"Im-slip lim":>13s}{"pred350 Re/Im":>18s}{"pred250 Re/Im":>18s}')
        for k in KEYS:
            ys = [complex(runs[d][k]) for d in DELTAS]
            yfit = [complex(runs[d][k]) for d in FIT]
            lim = complex(viscous.lagrange0(yfit, FIT))
            s = complex(slip[k])
            vis = [(y - s).imag * 1e6 for y in ys]
            p = {d: (quad(FIT, [y.real for y in yfit], d) + 1j * quad(FIT, [y.imag for y in yfit], d)
                     - complex(runs[d][k])) * 1e6 for d in (350.0, 250.0)}
            lines.append(f'  {k:4s}{lim.real:12.6f}{lim.imag:12.6f}{s.imag:12.6f}'
                         + ''.join(f'{v:+15.2f}' for v in vis) + f'{(lim - s).imag * 1e6:+13.2f}'
                         + ''.join(f'{p[d].real:+9.2f}/{p[d].imag:<+8.2f}' for d in (350.0, 250.0)))
        if KCORE != 72:                   # resolution: this K minus K 72 at every delta (K 72 solves from the cache)
            o72 = setup(72)
            r72 = {d: viscous.solve_viscous(o72, m, f, d)[0] for d in DELTAS}
            lines.append(f'  K{KCORE} - K72 (1e-6), Re/Im, delta ' + ' '.join(f'{int(d)}' for d in DELTAS)
                         + ', and of the quadratic limit')
            for k in KEYS:
                dv = [(complex(runs[d][k]) - complex(r72[d][k])) * 1e6 for d in DELTAS]
                dl = (complex(viscous.lagrange0([runs[d][k] for d in FIT], FIT))
                      - complex(viscous.lagrange0([r72[d][k] for d in FIT], FIT))) * 1e6
                lines.append(f'  {k:4s}' + ''.join(f'{x.real:+9.2f}/{x.imag:<+8.2f}' for x in dv)
                             + f'  limit {dl.real:+9.2f}/{dl.imag:<+8.2f}')
        lines.append('')
    run.write_text(str(ROOT / 'results' / f'viscous_delta_dependence{SUF}.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if KCORE != 72:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange = '#2a78d6', '#eb6834'
    fig, axes = plt.subplots(2, len(POINTS), figsize=(10, 4.6), sharex=True)
    dd = np.linspace(0, 1000, 101)
    for j, (name, m, f) in enumerate(POINTS):
        runs, slip = data[name]
        for i, part in enumerate(('real', 'imag')):
            ax = axes[i, j]
            ys = np.array([getattr(complex(runs[d]['h0']), part) for d in DELTAS])
            yfit = [getattr(complex(runs[d]['h0']), part) for d in FIT]
            lim = quad(FIT, yfit, 0.0)
            ax.plot(dd, (quad(FIT, yfit, dd) - lim) * 1e6, color=blue, lw=1)
            ax.plot(DELTAS, (ys - lim) * 1e6, 'o', color=blue, ms=4, mfc='none')
            ax.plot([0], [(getattr(complex(slip['h0']), part) - lim) * 1e6], 's', color=orange, ms=5)
            ax.axhline(0, color='0.6', lw=0.5)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(('Re' if part == 'real' else 'Im') + r' $h^{(0)}$ $-$ limit ($10^{-6}$)', fontsize=8)
            if i == 1:
                ax.set_xlabel(r'$\delta$ (m)', fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / 'paper_pepi' / 'figures' / 'fig_delta_dependence.pdf'
    fig.savefig(run.output(str(out)))
    print('figure', out)


if __name__ == '__main__':
    if '--prefill' in sys.argv:
        opts = setup()
        for name, m, f in POINTS:
            if name.split()[0] == sys.argv[sys.argv.index('--prefill') + 1]:
                for d in DELTAS:
                    viscous.solve_viscous(opts, m, f, d)
                    print(f'{name} delta {d:.0f} m done', flush=True)
        sys.exit(0)
    from provenance import Run
    with Run(f'mock review 6 M3: Love numbers of the viscous core vs delta (1000-250 m), out-of-sample test, core K {KCORE}',
             params=dict(deltas=DELTAS, fit=FIT, K=KCORE), inputs=['tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
