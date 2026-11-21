# -*- coding: utf-8 -*-
#
# Candidate causes of the constant offsets between our Love numbers and those of Dehant et al. (1999).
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
"""Mock review 5, M3. Away from the resonance our h(0) and k exceed DDW's by about 7 and 4-5e-4 at Mf, O1, OO1 and
M2, while l(0) agrees to better than 1e-4 (supplement, Sect. offsets_elastic). Which choice of the reference state
or of the conventions gives this pattern? Elastic, hydrostatic PREM on the first-order figure (like Table S3),
slipping core K 4 (the variants change the Love numbers far more than the core treatment does), and per variant
the change of (h0, l0, k) at Mf, O1, M2 against the pattern ours - DDW of Table S3:
  centrifugal  reference gravity without the centrifugal force (love.Options(centrifugal=False))
  norm_mean    h, l and k referred to the mean instead of the equatorial radius (Options(norm='mean'); since
               1.1.3 k follows norm: (a / a_e)^5 = 1 - 1.7e-3 at the equatorial radius)
  ocean_crust  PREM's 3 km ocean replaced by upper crust (2.6 g/cc, Vp 5.8, Vs 3.2 km/s) instead of merged with
               the upper crust at the same mass (data/PREM.dat: 2.284 g/cc)
  ti_voigt     the transversely isotropic upper mantle of PREM (24.4-220 km; data/PREMtransS.dat rows) instead of
               the isotropic version's effective velocities (the solver takes the Voigt average)
A pattern ours - DDW ~ (+7, 0, +4.5)e-4 would be reproduced by a variant whose change (variant - ours) is about
(-7, 0, -4.5)e-4, if DDW made that choice. Also: k22 of the IERS Conventions Ch. 6 (elastic, Table 6.3, potential
coefficients normalized with the equatorial radius) against ours and DDW's.

    .venv/bin/python scripts/ddw_offset_candidates.py  ->  results/ddw_offset_candidates.txt"""
import re
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from earthtides import love

TIDES = (('Mf', 0, 0.073202), ('O1', 1, 0.929536), ('M2', 2, 1.932274))
KEYS = ('h0', 'l0', 'k')
IERS_K22_ELASTIC = 0.29801


def table_s3():
    """{tide: (ours, ddw)} of (h0, l0, k) from paper_pepi/table_ddw.tex."""
    txt = (ROOT / 'paper_pepi' / 'table_ddw.tex').read_text().replace('$-$', '-').replace('$', '')
    out, name = {}, None
    for line in txt.splitlines():
        cells = [c.strip() for c in line.rstrip('\\ ').split('&')]
        if len(cells) < 8:
            continue
        if cells[1] == 'this paper':
            name = {'Mf': 'Mf', 'O_1': 'O1', 'M_2': 'M2'}.get(cells[0])
            ours = cells
        elif cells[1] == 'DDW' and name:
            v = lambda c, i: float(c[i])
            out[name] = ((v(ours, 2), v(ours, 4), v(ours, 7)), (v(cells, 2), v(cells, 4), v(cells, 7)))
            name = None
    return out


def variant_model(tmp, kind):
    lines = (ROOT / 'data' / 'PREM.dat').read_text().splitlines()
    sec, out = None, []
    ti = {}
    if kind == 'ti_voigt':
        s2 = None
        for l in (ROOT / 'data' / 'PREMtransS.dat').read_text().splitlines():
            if re.match(r'^[A-Za-z_]+\s*$', l.strip()) and '|' not in l:
                s2 = l.strip()
            m = re.match(r'^\s*(220\.0|80\.0)\s', l)
            if m and s2 in ('Vp_h', 'Vp_v', 'Vs_h', 'Vs_v', 'eta'):
                ti[(s2, m.group(1))] = l
    crust = {'rho': 2.6, 'Vp_h': 5.8, 'Vp_v': 5.8, 'Vs_h': 3.2, 'Vs_v': 3.2}
    for l in lines:
        if re.match(r'^[A-Za-z_]+\s*$', l.strip()) and '|' not in l:
            sec = l.strip()
        m = re.match(r'^\s*(220\.0|80\.0|15\.0)\s', l)
        if m and kind == 'ti_voigt' and (sec, m.group(1)) in ti:
            l = ti[(sec, m.group(1))]
        elif m and kind == 'ocean_crust' and m.group(1) == '15.0' and sec in crust:
            l = f'  15.0    {crust[sec]:.5f}    0.00000    0.00000    0.00000'
        out.append(l)
    p = Path(tmp) / f'PREM_{kind}.dat'
    p.write_text('\n'.join(out) + '\n')
    return str(p)


def solve(opts):
    out = {}
    for name, m, f in TIDES:
        p = love._job((opts, 2, m, f))
        out[name] = {k: complex(p[k]).real for k in KEYS}
    return out


def main(run):
    base = love.Options(anelastic=False, figure='first-order')
    s3 = table_s3()
    with tempfile.TemporaryDirectory() as tmp:
        variants = {'centrifugal': replace(base, centrifugal=False), 'norm_mean': replace(base, norm='mean'),
                    'ocean_crust': replace(base, model=variant_model(tmp, 'ocean_crust')),
                    'ti_voigt': replace(base, model=variant_model(tmp, 'ti_voigt'))}
        B = solve(base)
        V = {n: solve(o) for n, o in variants.items()}
    from earthtides.geometry import figure, polar_equatorial_radius
    from earthtides.model import EarthModel
    md = EarthModel(str(ROOT / 'data' / 'PREM.dat'))
    g = figure(md, 'first-order')
    ap, ae = polar_equatorial_radius(g, md)
    fac = (md.a / ae) ** 5
    lines = ['elastic hydrostatic PREM, first-order figure, slipping core K 4; units 1e-4',
             f'equatorial radius of the first-order figure {ae / 1e3:.3f} km, mean {md.a / 1e3:.3f} km: '
             f'(R/a_e)^5 = {fac:.6f}', '',
             'pattern ours - DDW (Table S3, viscous limit):',
             f'{"":14s}' + ''.join(f'{t + " " + k:>10s}' for t in B for k in KEYS),
             f'{"ours - DDW":14s}' + ''.join(f'{(s3[t][0][i] - s3[t][1][i]) * 1e4:+10.1f}' for t in B
                                            for i in range(3)),
             '', 'variant minus ours (a choice of DDW reproduces the pattern if this is minus the pattern):']
    for n, v in V.items():
        lines.append(f'{n:14s}' + ''.join(f'{(v[t][k] - B[t][k]) * 1e4:+10.1f}' for t in B for k in KEYS))
    lines += ['', f'k at M2 (elastic, slipping core K 4): ours (equatorial radius) {B["M2"]["k"]:.5f}, at the mean radius '
              f'{V["norm_mean"]["M2"]["k"]:.5f}, DDW {s3["M2"][1][2]:.5f}, IERS Ch. 6 k22 (elastic) {IERS_K22_ELASTIC:.5f}',
              'IERS Ch. 6 eq. 6.6 normalizes the potential coefficients with the equatorial radius R_e, so its k22 '
              'compares the two potentials at R_e.']
    run.write_text(str(ROOT / 'results' / 'ddw_offset_candidates.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M3: candidate causes of the DDW offsets in h0 and k',
             params={}, inputs=['data/PREM.dat', 'data/PREMtransS.dat', 'paper_pepi/table_ddw.tex']) as run:
        main(run)
