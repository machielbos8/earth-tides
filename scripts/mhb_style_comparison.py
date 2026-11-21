# -*- coding: utf-8 -*-
#
# The full non-hydrostatic state against an MHB-style model: hydrostatic Love numbers with the FCN moved.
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
"""Mock review 5, M5. Geodesy (Mathews, Herring & Buffett 2002; the Conventions) reaches the observed FCN period by
fitting the dynamical ellipticity of the core with the compliances of a hydrostatic Earth. What does the full
non-hydrostatic state of the paper (excess J2 of Chambat et al. 2010, excess e_f to the observed period, elastic
support with its deviatoric stress) give beyond that?
  full       the non-hydrostatic stored table (src/earthtides/data/love_PREM_allwaves.json): viscous limit,
             FCN 431.39 sd
  MHB-style  the hydrostatic viscous limit of the stored tables (earthtides.viscous, anelastic, level figure) with
             the FCN pole moved to the period of the full state; residues, background, FICN and the damping of
             the poles unchanged (so only the period changes, as when e_f alone is adjusted); away from the FCN
             window the hydrostatic table itself
  MHB-style, residue scaled  as MHB-style, the FCN residue also scaled by the ratio of the full state's FCN offset
             from 1 to the hydrostatic one (residue ~ e_f - beta, the strength that a larger e_f gives)
Reported: full minus each, units 1e-5, real parts; tides at their exact catalogue frequencies.

    .venv/bin/python scripts/mhb_style_comparison.py  ->  results/mhb_style_comparison.txt"""
import json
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
TIDES = (('Mf', 0, 0.073202), ('O1', 1, 0.929536), ('P1', 1, 0.997262), ('K1', 1, 1.002738),
         ('psi1', 1, 1.005476), ('phi1', 1, 1.008214), ('OO1', 1, 1.075940), ('M2', 2, 1.932274))


def table(name):
    return json.loads((Path(__import__('earthtides').__file__).resolve().parent / 'data' / f'{name}.json').read_text())


def entry(t, m, f):
    e = min((e for e in t['entries'] if e['n'] == 2 and e['m'] == m), key=lambda e: abs(e['f_cpd'] - f))
    assert abs(e['f_cpd'] - f) < 1e-5
    return e


def main(run):
    full, hyd = table('love_PREM_allwaves'), table('love_PREM_allwaves_hydrostatic')
    p_full = full['metadata']['viscous']['bands']['1']['fcn_period_sd']
    opts, _ = love.read_setup(str(ROOT / 'tools/stored_tables/love_PREM_hydrostatic_viscous.toml'))
    slip_o = replace(opts, core='slipping', viscous=None, core_median=love.CORE_MEDIAN)
    sp = love._run_jobs([(slip_o, 2, 1, f) for f in viscous.grid(1)], 1, False, 0.0)
    kk = [k for k, x in sp[0].items() if isinstance(x, complex)]
    slip = viscous.fit1(np.array(viscous.grid(1)) / viscous.SIDEREAL, np.array([[r[k] for k in kk] for r in sp]),
                        deg=viscous.WIN_DEG)[0]
    bm = viscous.BandModels(opts, orders=(1,), jobs=1, progress=False, slip_poles={'target': slip})
    poles, c = bm.models[1][2]
    keys = bm.models[1][1]
    p_hyd = 1 / (poles[0].real - 1)
    moved = poles.copy()
    moved[0] = 1 + 1 / p_full + 1j * poles[0].imag
    c_scaled = c.copy()
    deg = viscous.WIN_DEG
    c_scaled[deg + 1] = c[deg + 1] * (moved[0].real - 1) / (poles[0].real - 1)     # FCN residue row of _basis1
    lines = [f'full state: non-hydrostatic stored table, FCN {p_full:.2f} sd; MHB-style: hydrostatic viscous limit '
             f'(FCN {p_hyd:.2f} sd) with the FCN pole moved to {p_full:.2f} sd; full minus MHB-style, 1e-5 (real parts)',
             f'{"tide":6s}{"model":>14s}' + ''.join(f'{k:>9s}' for k in KEYS)]
    worst = {}
    for name, m, f in TIDES:
        ef = entry(full, m, f)
        vf = np.array([complex(*ef[k]) for k in KEYS])
        variants = {}
        if m == 1 and viscous.BandModels.covers(1, f):
            s = f / viscous.SIDEREAL
            for lab, cc in (('MHB-style', c), ('MHB, residue', c_scaled)):
                y = viscous.eval1(moved, cc, s, deg=deg)
                variants[lab] = np.array([y[keys.index(k)] for k in KEYS])
        else:
            eh = entry(hyd, m, f)
            variants['MHB-style'] = np.array([complex(*eh[k]) for k in KEYS])
        for lab, v in variants.items():
            d = (vf - v).real * 1e5
            worst[(name, lab)] = np.abs(d).max()
            lines.append(f'{name:6s}{lab:>14s}' + ''.join(f'{x:+9.2f}' for x in d))
    lines += ['', 'full minus MHB-style, largest |difference| (1e-5): '
              + ', '.join(f'{n} {w:.1f}' for (n, lab), w in worst.items() if lab == 'MHB-style')]
    run.write_text(str(ROOT / 'results' / 'mhb_style_comparison.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M5: full non-hydrostatic state vs MHB-style (hydrostatic Love numbers, FCN moved)',
             params={}, inputs=['src/earthtides/data/love_PREM_allwaves.json',
                                'src/earthtides/data/love_PREM_allwaves_hydrostatic.json']) as run:
        main(run)
