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
and delta = 3000, 2000, 1400, 1200, 1000, 875, 750, 625, 500, 350, 250 m (3000-1200, 875, 625 added
2026-11-26; 875 and 625 lie between the fitted values and test the quadratic inside its range). Reference: the slipping inviscid core (anelastic mantle, same set-up,
core_median of the tables), whose only loss is the anelasticity of the mantle. Tests:
  (1) out of sample: the quadratic through 1000/750/500 m predicts the other values of delta;
  (1b) the limit through every consecutive triplet of delta (its spread);
  (2) the viscous part of the lag, Im(viscous) - Im(slipping), as delta shrinks.

    .venv/bin/python scripts/viscous_delta_dependence.py  ->  results/viscous_delta_dependence.txt,
                                                           paper_pepi/figures/fig_delta_dependence.pdf
    .venv/bin/python scripts/viscous_delta_dependence.py --prefill Q1   solves of one point only (into the cache)
    .venv/bin/python scripts/viscous_delta_dependence.py --K 96 [--prefill Q1]   the same with core K 96 at Q1, F
        and O1 (resolution check of the 250 m points), plus K96 - K72 at every delta
        ->  results/viscous_delta_dependence_K96.txt (no figure)
    .venv/bin/python scripts/viscous_delta_dependence.py --plot-only   the K 72 run from the cache only (refuses
        to solve; the slipping reference, seconds, is solved): table and figure again; the figure adds the
        K 96 points wherever they are in the cache (2026-11-26)"""
import re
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
GRID = (3000.0, 2000.0, 1400.0, 1200.0, 1000.0, 750.0, 500.0, 350.0, 250.0)   # 3000-1200 added 2026-11-26
INTERP = (875.0, 625.0)                  # between the fitted values: must lie on the quadratic (2026-11-26)
DELTAS = tuple(sorted(GRID + INTERP, reverse=True))
TRIPLETS = tuple(GRID[i:i + 3] for i in range(len(GRID) - 2))   # consecutive on GRID: spread of the limit
LSQ = tuple(d for d in GRID if d >= 750.0)   # least-squares quadratic through the thick layers only (2026-11-26)
EKMAN = tuple(d for d in DELTAS if d >= 500.0)   # thick layers: Im a straight line, Re a quadratic (2026-11-26)
EKMAN_DEG = {'real': 2, 'imag': 1}
OUTSIDE = tuple(d for d in DELTAS if d not in (1000.0, 750.0, 500.0))
FIT = (1000.0, 750.0, 500.0)
KCORE = int(sys.argv[sys.argv.index('--K') + 1]) if '--K' in sys.argv else 72
if KCORE != 72:
    POINTS = POINTS[:3]                  # Q1, the attractor, O1 (control)
SUF = '' if KCORE == 72 else f'_K{KCORE}'
PLOT_ONLY = '--plot-only' in sys.argv


def setup(K=None):
    opts, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    K = KCORE if K is None else K
    return opts if K == 72 else replace(opts, viscous=dict(opts.viscous or {}, K=K))


def k96_stored(data):
    """The K 96 points of the figure: K 72 h0 plus K96 - K72 from results/viscous_delta_dependence_K96.txt (run
    20261122T070501-viscous_delta_dependence-6241, --K 96, delta 1000-250 m; equal to the cached K 96 solves to the 0.01e-6 printed), so that
    the figure is reproduced without the solve cache (Zenodo archive, 2026-11-27). Returns {name: {delta: {'h0'}}}."""
    t = (ROOT / 'results' / 'viscous_delta_dependence_K96.txt').read_text()
    out = {}
    for block in t.split('\n\n'):
        rows = block.strip().splitlines()
        name = next((n for n, m, f in POINTS if rows and rows[0].startswith(n + ' (')), None)
        hd = next((r for r in rows if r.startswith('  K96 - K72')), None)
        h0 = next((r for r in rows[rows.index(hd) + 1:] if r.split()[0] == 'h0'), None) if hd else None
        if name is None or h0 is None or name not in data:
            continue
        ds = [float(x) for x in hd.split('delta')[1].split(',')[0].split()]
        diffs = [complex(float(a), float(b)) * 1e-6 for a, b in re.findall(r'([+-][\d.]+)/([+-][\d.]+)', h0)][:len(ds)]
        runs = data[name][0]
        out[name] = {d: {'h0': complex(runs[d]['h0']) + x} for d, x in zip(ds, diffs) if d in runs}
    return out


def in_cache(opts, m, f, d):
    """True if the viscous solve (opts, m, f, d) is in the cache (no solve)."""
    return (viscous.CACHE / (viscous._key(opts, m, f, d, viscous.settings(opts)) + '.json')).exists()


def ekman_model():
    """The FCN pole measured next to the FCN at each delta (results/viscous_o1_decomposition_v2.txt, run
    20261126T183200-...-3494): linear pole motion p0 + a delta [km] and the residue R of h0 at 500 m. The physical
    model of h0 against delta (2026-11-26): A + B delta + R / (s - p0 - a delta), only A, B fitted (m = 1; for
    m = 2 there is no FCN term)."""
    import re
    t = (ROOT / 'results' / 'viscous_o1_decomposition_v2.txt').read_text()
    P = {float(d): complex(float(a), float(b)) for d, a, b in
         re.findall(r'h0  delta\s+(\d+) m: near-FCN.*?pole ([\d.]+)([+-][\d.e-]+)i', t)}
    R0 = complex(*map(float, re.search(r'h0  delta\s+500 m: near-FCN.*?R ([+-][\d.e]+[+-]\d+)([+-][\d.e]+[+-]\d+)i',
                                       t).groups()))
    dk = np.array(sorted(P)) / 1000
    a1, p0 = np.polyfit(dk, np.array([P[d] for d in sorted(P)]), 1)
    return p0, a1, R0


def ekman_fit(runs, m, f_cpd, p0, a1, R0, key='h0'):
    """A, B of the physical model through every delta >= 500 m; returns the model as a function of delta [m]."""
    s = f_cpd / 1.0027379
    term = (lambda d: R0 / (s - p0 - a1 * np.asarray(d, float) / 1000)) if m == 1 else (lambda d: 0 * np.asarray(d, float))
    x = np.array(EKMAN) / 1000
    y = np.array([complex(runs[d][key]) for d in EKMAN]) - term(EKMAN)
    c = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]).astype(complex), y, rcond=None)[0]
    return lambda d: c[0] + c[1] * np.asarray(d, float) / 1000 + term(d)


def quad(ds, ys, d):
    """Quadratic through (ds, ys) evaluated at d (d = 0: viscous.lagrange0)."""
    c = np.polyfit(np.array(ds), np.array(ys), 2)
    return np.polyval(c, d)


def main(run):
    opts = setup()
    if PLOT_ONLY:
        miss = [(n, d) for n, m, f in POINTS for d in DELTAS if not in_cache(opts, m, f, d)]
        if miss:
            raise SystemExit(f'--plot-only: not in the cache {miss}; run without --plot-only')
    slip_o = replace(opts, core='slipping', viscous=None, core_median=love.CORE_MEDIAN)
    lines = [f'viscous core, stored-table set-up (hydrostatic, anelastic, level figure, core K {KCORE}); units 1e-6',
             f'quadratic through {FIT} m; "pred" = its value at {OUTSIDE} m minus the computed one', '']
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
                     + f'{"Im-slip lim":>13s}' + ''.join(f'{"pred" + str(int(d)) + " Re/Im":>18s}' for d in OUTSIDE))
        for k in KEYS:
            ys = [complex(runs[d][k]) for d in DELTAS]
            yfit = [complex(runs[d][k]) for d in FIT]
            lim = complex(viscous.lagrange0(yfit, FIT))
            s = complex(slip[k])
            vis = [(y - s).imag * 1e6 for y in ys]
            p = {d: (quad(FIT, [y.real for y in yfit], d) + 1j * quad(FIT, [y.imag for y in yfit], d)
                     - complex(runs[d][k])) * 1e6 for d in OUTSIDE}
            lines.append(f'  {k:4s}{lim.real:12.6f}{lim.imag:12.6f}{s.imag:12.6f}'
                         + ''.join(f'{v:+15.2f}' for v in vis) + f'{(lim - s).imag * 1e6:+13.2f}'
                         + ''.join(f'{p[d].real:+9.2f}/{p[d].imag:<+8.2f}' for d in OUTSIDE))
        lines.append('  limit through each consecutive triplet minus the quoted limit (1e-6), Re/Im')
        lines.append('  ' + ' ' * 4 + ''.join(f'{"/".join(str(int(d)) for d in tr):>20s}' for tr in TRIPLETS))
        for k in KEYS:
            lim = complex(viscous.lagrange0([runs[d][k] for d in FIT], FIT))
            dl = [(complex(viscous.lagrange0([runs[d][k] for d in tr], list(tr))) - lim) * 1e6 for tr in TRIPLETS]
            lines.append(f'  {k:4s}' + ''.join(f'{x.real:+10.2f}/{x.imag:<+9.2f}' for x in dl))
        s0 = complex(slip['h0']).imag     # lag per km of delta: Ekman layers alone make it constant (2026-11-26)
        lines.append('  h0 viscous lag per km of delta, (Im - slip Im) / (delta / 1 km) (1e-6); K96 from the stored K96 run')
        lines.append('    K72 ' + ' '.join(f'{int(d)}:{(complex(runs[d]["h0"]).imag - s0) * 1e6 / (d / 1000):6.2f}'
                                         for d in DELTAS))
        r96 = k96_stored({name: (runs, slip)}).get(name, {}) if KCORE == 72 else {}
        if r96:
            lines.append('    K96 ' + ' '.join(f'{int(d)}:{(r96[d]["h0"].imag - s0) * 1e6 / (d / 1000):6.2f}'
                                             for d in sorted(r96, reverse=True)))
        lines.append(f'  thick layers (delta >= {int(min(EKMAN))} m) of h0: Re quadratic, Im straight line (1e-6): rms, max, '
                     'value at delta = 0 minus the slipping core and minus the quoted limit, slope per km, curvature per km2')
        for part in ('real', 'imag'):
            x = np.array(EKMAN) / 1000
            y = np.array([getattr(complex(runs[d]['h0']), part) for d in EKMAN])
            c = np.polyfit(x, y, EKMAN_DEG[part])
            res = (np.polyval(c, x) - y) * 1e6
            lim0 = getattr(complex(viscous.lagrange0([runs[d]['h0'] for d in FIT], FIT)), part)
            lines.append(f'    {part:4s} deg {EKMAN_DEG[part]}  rms {np.sqrt(np.mean(res ** 2)):6.3f}  max {abs(res).max():6.3f}'
                         f'  at 0 - slip {(c[-1] - getattr(complex(slip["h0"]), part)) * 1e6:+7.2f}'
                         f'  at 0 - limit {(c[-1] - lim0) * 1e6:+7.2f}  slope {c[-2] * 1e6:7.2f}'
                         + (f'  curv {c[0] * 1e6:+6.2f}' if EKMAN_DEG[part] == 2 else ''))
        p0, a1, R0 = ekman_model()
        mod = ekman_fit(runs, m, f, p0, a1, R0)
        r = np.array([mod(d) - complex(runs[d]['h0']) for d in EKMAN]) * 1e6
        lim0 = complex(viscous.lagrange0([runs[d]['h0'] for d in FIT], FIT))
        lines.append(f'  physical model of h0, A + B delta + R / (s - p0 - a delta) (pole p0 {p0:.6f}, a {a1:.3e}/km, R {R0:.4e} '
                     f'from the near-FCN fits; m = 2 without the FCN term), A, B through delta >= {int(min(EKMAN))} m: rms '
                     f'{np.sqrt(np.mean(r.real ** 2)):.3f}/{np.sqrt(np.mean(r.imag ** 2)):.3f}e-6 (Re/Im), max {abs(r).max():.3f}e-6; '
                     'miss ' + ' '.join(f'{int(d)}:{abs(mod(d) - complex(runs[d]["h0"])) * 1e6:.2f}' for d in DELTAS if d < min(EKMAN))
                     + f'; at 0 minus the quoted limit {(mod(0) - lim0).real * 1e6:+.2f}/{(mod(0) - lim0).imag * 1e6:+.2f}e-6')
        thin = [d for d in GRID if d < min(LSQ)]
        lines.append(f'  least-squares quadratic through {"/".join(str(int(d)) for d in LSQ)} m (1e-6): limit minus '
                     f'the quoted one (Re/Im), rms over its points, |miss| at ' + '/'.join(str(int(d)) for d in thin)
                     + ' m; and |miss| of the quoted quadratic there')
        for k in KEYS:
            lim = complex(viscous.lagrange0([runs[d][k] for d in FIT], FIT))
            x = np.array(LSQ)
            cr = np.polyfit(x, [complex(runs[d][k]).real for d in LSQ], 2)
            ci = np.polyfit(x, [complex(runs[d][k]).imag for d in LSQ], 2)
            fit = lambda d: complex(np.polyval(cr, d), np.polyval(ci, d))
            rms = np.sqrt(np.mean([abs(fit(d) - complex(runs[d][k])) ** 2 for d in LSQ])) * 1e6
            q = lambda d: complex(quad(FIT, [complex(runs[e][k]).real for e in FIT], d),
                                  quad(FIT, [complex(runs[e][k]).imag for e in FIT], d))
            lines.append(f'  {k:4s}{(fit(0) - lim).real * 1e6:+9.2f}/{(fit(0) - lim).imag * 1e6:<+8.2f} rms {rms:6.2f}  miss '
                         + ' '.join(f'{abs(fit(d) - complex(runs[d][k])) * 1e6:6.2f}' for d in thin)
                         + '   quoted ' + ' '.join(f'{abs(q(d) - complex(runs[d][k])) * 1e6:6.2f}' for d in thin))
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
    blue, orange, green = '#2a78d6', '#eb6834', '#1baf7a'
    k96 = k96_stored(data)                # resolution check: K 96 points from the stored K 96 run (2026-11-27)
    fig, axes = plt.subplots(2, len(POINTS), figsize=(10, 4.8), sharex=True)
    dd = np.linspace(0, max(DELTAS), 141)
    for j, (name, m, f) in enumerate(POINTS):
        runs, slip = data[name]
        for i, part in enumerate(('real', 'imag')):
            ax = axes[i, j]
            ys = np.array([getattr(complex(runs[d]['h0']), part) for d in DELTAS])
            yfit = [getattr(complex(runs[d]['h0']), part) for d in FIT]
            lim = quad(FIT, yfit, 0.0)
            dq = dd[dd <= max(FIT)]                 # the quadratic only over its own range (2026-11-26)
            ax.plot(dq, (quad(FIT, yfit, dq) - lim) * 1e6, color=blue, lw=1)
            mod = ekman_fit(runs, m, f, *ekman_model())    # physical model, both parts (2026-11-26)
            ax.plot(dd, (getattr(mod(dd), part) - lim) * 1e6, '--', color=green, lw=1,
                    label='Ekman layers: moving FCN pole\n+ linear background ($\\delta\\geq500$ m)')
            ax.plot(DELTAS, (ys - lim) * 1e6, 'o', color=blue, ms=4, mfc='none', label='$K=72$')
            if k96.get(name):
                d96 = sorted(k96[name])
                y96 = np.array([getattr(complex(k96[name][d]['h0']), part) for d in d96])
                ax.plot(d96, (y96 - lim) * 1e6, 'x', color=blue, ms=4, mew=0.8, label='$K=96$')
            ax.plot([0], [(getattr(complex(slip['h0']), part) - lim) * 1e6], 's', color=orange, ms=5,
                    label='slipping core')
            pts = list((ys - lim) * 1e6) + [(getattr(complex(slip['h0']), part) - lim) * 1e6, 0.0]
            if k96.get(name):
                pts += list((y96 - lim) * 1e6)
            lo, hi = min(pts), max(pts)        # axis from the points: the quadratic leaves them beyond 1.4 km
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
            if i == 1 and name == 'O1':           # the empty upper-left corner of the O1 panel
                ax.legend(fontsize=6, frameon=False, loc='upper left')
            ax.axhline(0, color='0.6', lw=0.5)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(('Re' if part == 'real' else 'Im') + r' $h^{(0)}$ $-$ limit ($10^{-6}$)', fontsize=8)
            ax.tick_params(labelsize=7)
        # (the row of the lag per km, 2026-11-26, was dropped the same day; the numbers stay in the table)
        for ax in axes[1, j:j + 1]:
            ax.set_xlabel(r'$\delta$ (m)', fontsize=8)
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
    with Run(f'mock review 6 M3: Love numbers of the viscous core vs delta (3000-250 m), out-of-sample test, core K {KCORE}',
             params=dict(deltas=DELTAS, fit=FIT, K=KCORE, plot_only=PLOT_ONLY), inputs=['tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
