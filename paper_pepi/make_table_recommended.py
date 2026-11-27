# -*- coding: utf-8 -*-
#
# Table of the recommended Love numbers (supplement S1): an excerpt of the stored all-waves table.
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
# 16/11/2026 Machiel Bos
#===============================================================================
"""The recommended degree-2 Love numbers of the paper for the main tides of each band, read from the stored
table of the package (src/earthtides/data/love_PREM_allwaves.json: anelastic PREM, level figure,
non-hydrostatic with the free core nutation at 431.4 sidereal days; tools/stored_tables/love_PREM.toml),
so the paper and the package give the same numbers. Exception (2026-11-21): Q1, O1 and OO1, which the stored
table takes from the slipping core, are the viscous limit solved at their exact frequencies
(results/viscous_s1_diurnal.json: hydrostatic limit + the slipping core's non-hydrostatic correction), so that
every row of the table is the viscous limit; the caption gives the largest difference from the stored table.

    .venv/bin/python paper_pepi/make_table_recommended.py   ->  paper_pepi/table_recommended.tex"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from provenance import Run
import earthtides

# the stored table of the package in use (the installed one under run_all.py --installed, which has no src/)
TABLE = Path(earthtides.__file__).resolve().parent / 'data' / 'love_PREM_allwaves.json'
OUT = ROOT / 'paper_pepi' / 'table_recommended.tex'
VISC = ROOT / 'results' / 'viscous_s1_diurnal.json'
VISC_ROWS = {'Q$_1$': 'Q1', 'O$_1$': 'O1', 'OO$_1$': 'OO1'}
# name, order m, frequency [cycles per day]
TIDES = (('Mm', 0, 0.0362916), ('Mf', 0, 0.0732022), ('Q$_1$', 1, 0.8932441), ('O$_1$', 1, 0.9295357),
         ('P$_1$', 1, 0.9972621), ('K$_1$', 1, 1.0027379), (r'$\psi_1$', 1, 1.0054758),
         (r'$\phi_1$', 1, 1.0082137), ('OO$_1$', 1, 1.0759401), ('N$_2$', 2, 1.8959820),
         ('M$_2$', 2, 1.9322736), ('S$_2$', 2, 2.0000000), ('K$_2$', 2, 2.0054758))
KEYS = (('h0', '$h^{(0)}$'), ('h2', '$h^{(2)}$'), ('l0', '$l^{(0)}$'), ('l1', '$l^{(1)}$'), ('l2', '$l^{(2)}$'),
        ('k', '$k$'), ('lp', "$l'$"), ('hp', "$h'$"))


def find(entries, m, f):
    hits = sorted((abs(e['f_cpd'] - f), i) for i, e in enumerate(entries) if e['n'] == 2 and e['m'] == m)
    if hits[0][0] > 2e-7:                    # the tide itself (nearest line; P1 has a sideband 2.6e-7 cpd away)
        raise ValueError(f'm={m} f={f}: nearest line {hits[0][0]:.1e} cpd away')
    return entries[hits[0][1]]


def fmt(x):
    if abs(x) < 5e-6:
        return '0.00000'
    s = f'{x:+.5f}'
    return '$-$' + s[1:] if s.startswith('-') else s[1:]


SIDEREAL = 1.0027379                      # cycles per day in one cycle per sidereal day
WINDOW = (0.98, 1.02)                      # next to the resonance [cycles per sidereal day]: rows set in italics


def italic(cells):
    return [r'\textit{' + c + '}' if c else c for c in cells]


def main(run):
    t = json.loads(TABLE.read_text())
    md = t['metadata']
    visc = json.loads(VISC.read_text())
    rows, dmax = [], 0.0
    for name, m, f in TIDES:
        e = find(t['entries'], m, f)
        if name in VISC_ROWS:
            v = visc[VISC_ROWS[name]]
            assert abs(v['f_cpd'] - e['f_cpd']) < 1e-12
            dmax = max([dmax] + [abs(complex(*v['table_s1'][k]) - complex(*e[k])) for k in v['table_s1'] if k in e])
            e = dict(e, **v['table_s1'])
        re_ = [fmt(e[k][0]) if k in e else '' for k, _ in KEYS]
        im_ = [fmt(e[k][1]) if k in e else '' for k, _ in KEYS]
        head_re, head_im = [name, f'{e["f_cpd"]:.6f}', 'Re'], ['', '', 'Im']
        if WINDOW[0] <= e['f_cpd'] / SIDEREAL <= WINDOW[1]:          # next to the resonance (2026-11-26)
            head_re, head_im, re_, im_ = italic(head_re), italic(head_im), italic(re_), italic(im_)
        rows.append(' & '.join(head_re + re_) + r' \\')
        rows.append(' & '.join(head_im + im_) + r' \\')
    VERSION = '1.1.3'          # the viscous-limit tables (2026-11-21); the package metadata still says 1.1.2 until the release
    cap = (r'Recommended degree-2 Love numbers (definition of \citet{mathews1995}, conventions of '
           r'Section~\ref{M-sec:love}; $h$, $l$ and $k$ at the equatorial radius): anelastic PREM '
           r'(Section~\ref{M-sec:anelastic}) on the level figure, non-hydrostatic with the excess $J_2$ of '
           r'\citet{chambat2010} and the excess dynamical ellipticity of the core that puts the free core nutation '
           r'at the observed 431.4 sidereal days ($\Delta e_f/e_f=4.86$ per cent). The liquid core is the viscous limit '
           r'(vanishing viscosity) in the long-period and semidiurnal bands, next to the resonance (between 0.98 and '
           r'1.02 cycles per sidereal day, there with the damping of the slipping core) and at Q$_1$, O$_1$ and OO$_1$; '
           r'elsewhere in the diurnal band it is the slipping core, which agrees with the viscous limit there. In the '
           r'diurnal band the non-hydrostatic part is taken from the slipping core. Frequencies in cycles per day. '
           r'An excerpt of the table of every wave of the Tamura (1987) catalogue stored with the software '
           r'(data/love\_PREM\_allwaves.json, version ' + VERSION + r'); that table takes Q$_1$, O$_1$ and OO$_1$ from '
           r'the slipping core, and they differ from the values here by at most ' + f'{dmax * 1e5:.0f}' + r'$\times10^{-5}$. '
           r'Next to the resonance the values depend steeply on the frequency: at $\psi_1$ '
           r'$h^{(0)}$ changes by $1\times10^{-4}$ per $10^{-7}$ cycles per day. Between 0.98 and 1.02 cycles per '
           r'sidereal day (italic) the values contain only the anelastic damping of the free core nutation, not its '
           r'observed damping, and are model values rather than recommendations: in this window, use for applications '
           r'the resonance formula of the Conventions, or add the observed damping with the poles and residues of '
           r'Table~\ref{tab:resonance}.')
    cols = 'lrl' + 'r' * len(KEYS)
    out = [r'\begin{table*}', r'\caption{' + cap + '}', r'\label{tab:recommended}', r'\small',
           r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}' + cols + '@{}}', r'\toprule',
           r'tide & frequency & & ' + ' & '.join(k for _, k in KEYS) + r' \\', r'\midrule']
    for i, r in enumerate(rows):
        out.append(r)
        if i % 2 and i < len(rows) - 1 and TIDES[i // 2][1] != TIDES[i // 2 + 1][1]:
            out.append(r'\midrule')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    run.write_text(str(OUT), '\n'.join(out) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    with Run('Supplement S1: table of the recommended Love numbers (excerpt of love_PREM_allwaves.json)',
             inputs=['results/viscous_s1_diurnal.json', str(TABLE.relative_to(ROOT)) if TABLE.is_relative_to(ROOT) else str(TABLE)]) as run_:
        main(run_)
