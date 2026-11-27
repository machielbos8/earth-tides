# -*- coding: utf-8 -*-
#
# Refined split of h0 at O1 into FCN term and background, with the pole measured next to the FCN.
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
"""Follow-up of scripts/viscous_o1_decomposition.py (run 20261126T174526-...-2396): there the pole, the residue
and a linear background were fitted together on 0.927-0.988 cycles per sidereal day, and the fit traded
curvature in delta between background and FCN term (Im: -3.0 / +3.0 per km2), so the bending of Re h0 at O1
(-0.38e-6 per km2) could not be attributed. Here, at each delta:
  1. the FCN pole p and residue R from 9 frequencies next to the pole (Re p + w x (-2, -1, -0.5, 0, 0.5, 1, 2, 3, 4),
     w = max(Im p, 4e-4), from the first run's pole; nothing below 1.0005, the free inner core nutation is at
     0.998), fitted as c0 + c1 (s - Re p) + R / (s - p): the pole dominates there;
  2. on the O1 side (the 8 frequencies of the first run plus 0.940, 0.950, 0.960, 0.970) the FCN term
     R / (s - p) with that p and R is subtracted and the rest, the background, fitted by a quadratic in s;
  3. the FCN term and the background at O1 are followed as functions of delta, and the second-order pole
     prediction compared with the FCN term itself.
Same set-up and cache as viscous_delta_dependence.py (K 72).

    .venv/bin/python scripts/viscous_o1_decomposition_v2.py   ->  results/viscous_o1_decomposition_v2.txt"""
import re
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
import viscous_o1_decomposition as v1

SIDEREAL, F_O1, S_O1 = v1.SIDEREAL, v1.F_O1, v1.S_O1
DELTAS = v1.DELTAS
O1_SIDE = tuple(sorted(set(v1.SWEEP) | {0.940, 0.950, 0.960, 0.970}))
OFFSETS = (-2, -1, -0.5, 0, 0.5, 1, 2, 3, 4)
KEYS = ('h0', 'k')


def first_poles():
    """The h0 pole of the first run at each delta (results/viscous_o1_decomposition.txt)."""
    t = (ROOT / 'results' / 'viscous_o1_decomposition.txt').read_text()
    return {float(d): complex(float(a), float(b))
            for d, a, b in re.findall(r'h0  delta\s+(\d+) m: pole ([\d.]+)([+-][\d.e-]+)i', t)}


def near_grid(p):
    w = max(p.imag, 4e-4)
    return tuple(s for s in (p.real + w * o for o in OFFSETS) if s >= 1.0005)


def solve(opts, s, d):
    return viscous.solve_viscous(opts, 1, F_O1 if s == S_O1 else s * SIDEREAL, d)[0]


def main(run):
    opts = setup()
    p1 = first_poles()
    lines = ['h0 and k at O1: FCN term from the pole and residue measured next to the FCN, background = the rest on the',
             'O1 side (' + ', '.join(f'{s:.4f}' for s in O1_SIDE) + ' cycles per sidereal day) fitted by a quadratic in s;',
             'stored-table set-up, core K 72', '']
    res = {k: {} for k in KEYS}
    for d in DELTAS:
        near = near_grid(p1[d])
        sn = [solve(opts, s, d) for s in near]
        print(f'delta {d:.0f} m: near-FCN sweep done', flush=True)
        so = [solve(opts, s, d) for s in O1_SIDE]
        print(f'delta {d:.0f} m: O1 side done', flush=True)
        for k in KEYS:
            p, c, rms_n = v1.fit(near, [complex(x[k]) for x in sn])
            R = c[2]
            s = np.array(O1_SIDE)
            y = np.array([complex(x[k]) for x in so])
            bg = y - R / (s - p)
            cr = np.polyfit(s - S_O1, bg.real, 2)
            ci = np.polyfit(s - S_O1, bg.imag, 2)
            fitbg = np.polyval(cr, s - S_O1) + 1j * np.polyval(ci, s - S_O1)
            rms_o = np.sqrt(np.mean(abs(fitbg - bg) ** 2))
            fcn = R / (S_O1 - p)
            i0 = O1_SIDE.index(S_O1)
            res[k][d] = dict(p=p, R=R, fcn=fcn, bg=bg[i0], bgfit=fitbg[i0], total=y[i0], rms_n=rms_n, rms_o=rms_o)
            lines.append(f'{k:3s} delta {d:6.0f} m: near-FCN {len(near)} freq {near[0]:.5f}-{near[-1]:.5f}, fit rms '
                         f'{rms_n * 1e6:.3f}e-6: pole {p.real:.6f}{p.imag:+.3e}i (FCN {1 / (p.real - 1):.1f} sd), R '
                         f'{R.real:+.5e}{R.imag:+.3e}i; O1 side: background quadratic rms {rms_o * 1e6:.3f}e-6')
    lines.append('')
    x = np.array(DELTAS) / 1000
    for k in KEYS:
        r = res[k]
        lines.append(f'{k}: at O1 against delta (1e-6, relative to 500 m) and quadratic fit in delta [km]: slope per km, '
                     'curvature per km2')
        for name, key in (('total', 'total'), ('FCN term', 'fcn'), ('background', 'bg')):
            val = np.array([r[d][key] for d in DELTAS])
            for part in ('real', 'imag'):
                yy = getattr(val, part) * 1e6
                c = np.polyfit(x, yy, 2)
                lines.append(f'  {name:10s} {part:4s} ' + ' '.join(f'{int(d)}:{q - yy[-1]:+8.3f}' for d, q in zip(DELTAS, yy))
                             + f'   slope {c[1]:+7.3f}  curv {c[0]:+7.3f}')
        p = np.array([r[d]['p'] for d in DELTAS])
        R = np.array([r[d]['R'] for d in DELTAS])
        cp = np.polyfit(x, p, 2)
        cR = np.polyfit(x, R, 2)
        lines.append(f'  pole: Re slope {cp[1].real:+.3e} curv {cp[0].real:+.3e}, Im slope {cp[1].imag:+.3e} curv '
                     f'{cp[0].imag:+.3e} (cycles per sidereal day per km, km2)')
        lines.append(f'  residue: slope {cR[1].real:+.3e}{cR[1].imag:+.3e}i  curv {cR[0].real:+.3e}{cR[0].imag:+.3e}i (per km, km2)')
        # the FCN term with the residue frozen at its 500 m value: what the pole shift alone does
        frozen = R[-1] / (S_O1 - p)
        cf = np.polyfit(x, frozen * 1e6, 2)
        lines.append(f'  FCN term with R frozen (pole shift only): Re slope {cf[1].real:+7.3f} curv {cf[0].real:+7.3f};'
                     f' Im slope {cf[1].imag:+7.3f} curv {cf[0].imag:+7.3f}')
        lines.append('')
    run.write_text(str(ROOT / 'results' / 'viscous_o1_decomposition_v2.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('Re h0 at O1 against delta, refined: pole from a near-FCN sweep, background quadratic',
             params=dict(o1_side=O1_SIDE, offsets=OFFSETS, deltas=DELTAS),
             inputs=['results/viscous_o1_decomposition.txt', 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml']) as run:
        main(run)
