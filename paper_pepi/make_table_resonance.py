# -*- coding: utf-8 -*-
#
# Supplement table: the FCN and FICN poles and residues of the recommended Love numbers (mock review 5, M6).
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
"""Next to the resonance the recommended values (data/love_PREM_allwaves.json) follow
L(s) = background + R_FCN / (s - p_FCN) + R_FICN / (s - p_FICN) + R_T / (s - 1), s in cycles per sidereal day,
with the anelastic damping of the mantle only. The poles and residues are stored in the table metadata
(metadata['viscous']['bands']['1']['resonance']); this script prints them as a table of the supplement and, as an
example, what the observed damping of the free core nutation (Im p = 2.5e-5 cpsd, the resonance formula of the
Conventions) does to h(0) at P1, K1, psi1 and phi1 (earthtides.love.resonance_with_pole).

    .venv/bin/python paper_pepi/make_table_resonance.py  ->  paper_pepi/table_resonance.tex,
                                                              results/table_resonance.txt"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from earthtides import love
import earthtides as _et
TABLE = Path(_et.__file__).resolve().parent / 'data' / 'love_PREM_allwaves.json'   # installed or src/

KEYS = (('h0', '$h^{(0)}$'), ('h2', '$h^{(2)}$'), ('l0', '$l^{(0)}$'), ('l1', '$l^{(1)}$'), ('l2', '$l^{(2)}$'),
        ('k', '$k$'))
IERS_FCN = 1.0023181 + 0.000025j          # FCN eigenfrequency of the Conventions (resonance formula, observed damping)
IERS_FCN_DAMPING = IERS_FCN.imag
WAVES = (('P$_1$', 0.9972621), ('K$_1$', 1.0027379), (r'$\psi_1$', 1.0054758), (r'$\phi_1$', 1.0082137))   # as Table S1


def fmt(x, nd=2):
    s = f'{x * 1e5:+.{nd}f}'
    return '$-$' + s[1:] if s.startswith('-') else s[1:] if s.startswith('+') else s


def main(run):
    t = json.loads(TABLE.read_text())
    res = t['metadata']['viscous']['bands']['1']['resonance']
    pf, pi = (complex(*res['poles'][m]) for m in ('FCN', 'FICN'))
    lines = [f'poles (cpsd): FCN {pf.real:.7f}{pf.imag:+.2e}i ({1 / (pf.real - 1):.2f} sd), '
             f'FICN {pi.real:.7f}{pi.imag:+.2e}i; fit residual {res["fit_residual"]:.1e}',
             'residues (1e-5, cpsd): key  R_FCN  R_FICN']
    rows = []
    for k, lab in KEYS:
        rf, ri = (complex(*res['residues'][k][m]) for m in ('FCN', 'FICN'))
        lines.append(f'  {k:3s} {rf.real * 1e5:+9.3f}{rf.imag * 1e5:+9.3f}i {ri.real * 1e5:+9.3f}{ri.imag * 1e5:+9.3f}i')
        rows.append(f'{lab} & {fmt(rf.real, 3)} & {fmt(rf.imag, 3)} & {fmt(ri.real, 3)} & {fmt(ri.imag, 3)} \\\\')
    ex = []
    lines += ['', f'example: FCN damping {IERS_FCN_DAMPING:.1e} cpsd (Conventions) instead of {pf.imag:.1e}; h0 '
              'as stored -> with the observed damping']
    for name, f in WAVES:
        e = min((e for e in t['entries'] if e['n'] == 2 and e['m'] == 1), key=lambda e: abs(e['f_cpd'] - f))
        assert abs(e['f_cpd'] - f) < 2e-7, (name, e['f_cpd'])        # the tide itself, not a sideband
        v = complex(*e['h0'])
        w = love.resonance_with_pole(v, e['f_cpd'], t, 'h0', damping=IERS_FCN_DAMPING)
        lines.append(f'  {name:10s} {v.real:.5f}{v.imag:+.5f}i -> {w.real:.5f}{w.imag:+.5f}i')
        ex.append((name, v, w))
    def pole(z):
        return f'{z.real:.7f}' + r' & $' + f'{z.imag:.1e}'.replace('e-0', r'\times10^{-') + r'}$'
    cap = (r'The resonance next to the free core nutation (FCN) and the free inner core nutation (FICN) in the '
           r'recommended Love numbers (Table~\ref{tab:recommended}). There the stored values follow '
           r'$L(s)=\sum_k a_k(s-1)^k+R_{\rm FCN}/(s-p_{\rm FCN})+R_{\rm FICN}/(s-p_{\rm FICN})+R_T/(s-1)$, $s$ the '
           r'frequency in cycles per sidereal day (cpsd). Top: the poles used, with the anelastic damping of the '
           r'mantle only, and the FCN pole of the Conventions, which contains the observed damping; to use it, keep '
           r'the residue and replace $R/(s-p)$ by $R/(s-p_{\rm obs})$. Bottom: residues in $10^{-5}$~cpsd. '
           r'Stored with the table (metadata, \texttt{resonance}).')
    ex_rows = [f'{n} & ' + f'{v.real:.5f} & {v.imag:+.5f}'.replace('+', '').replace('-', '$-$') + ' & '
               + f'{w.real:.5f} & {w.imag:+.5f}'.replace('+', '').replace('-', '$-$') + r' \\' for n, v, w in ex]
    tex = [r'\begin{table}', r'\caption{' + cap + '}', r'\label{tab:resonance}', r'\small',
           r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
           r'pole & \multicolumn{2}{c}{Re (cpsd)} & \multicolumn{2}{c}{Im (cpsd)} \\', r'\midrule',
           r'FCN, used (anelastic damping) & \multicolumn{2}{r}{' + f'{pf.real:.7f}' + r'} & \multicolumn{2}{r}{$'
           + f'{pf.imag:.1e}'.replace('e-0', r'\times10^{-') + r'}$} \\',
           r'FCN, observed damping & \multicolumn{2}{r}{' + f'{IERS_FCN.real:.7f}' + r'} & \multicolumn{2}{r}{$'
           + f'{IERS_FCN.imag:.1e}'.replace('e-0', r'\times10^{-') + r'}$} \\',
           r'FICN, used (anelastic damping) & \multicolumn{2}{r}{' + f'{pi.real:.7f}' + r'} & \multicolumn{2}{r}{$'
           + f'{pi.imag:.1e}'.replace('e-0', r'\times10^{-') + r'}$} \\',
           r'\midrule',
           r' & \multicolumn{2}{c}{$R_{\rm FCN}$} & \multicolumn{2}{c}{$R_{\rm FICN}$} \\',
           r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r' & Re & Im & Re & Im \\', r'\midrule'] + rows + \
          [r'\midrule', r'$h^{(0)}$ & \multicolumn{2}{c}{used} & \multicolumn{2}{c}{observed FCN damping} \\',
           r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r' & Re & Im & Re & Im \\', r'\midrule'] + ex_rows + \
          [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    run.write_text(str(ROOT / 'paper_pepi' / 'table_resonance.tex'), '\n'.join(tex) + '\n')
    run.write_text(str(ROOT / 'results' / 'table_resonance.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M6: FCN/FICN poles and residues of the recommended Love numbers', params={},
             inputs=[str(TABLE.relative_to(ROOT)) if TABLE.is_relative_to(ROOT) else str(TABLE)]) as run:
        main(run)
