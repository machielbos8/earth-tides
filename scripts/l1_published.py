# -*- coding: utf-8 -*-
#
# The latitude terms h(2), l(1), l(2) in the published computations, against ours (mock review 5, M4).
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
"""Where does the l(1) of the IERS Conventions (0.0012 diurnal, 0.0024 semidiurnal) come from, and do other
published computations agree with it or with ours (and DDW's)? Elastic values at O1 and in the semidiurnal band:
  Wahr (1981b) Table 5, model 1066A, converted to the IERS (TN36) form by scripts/wahr1981_to_iers.py
      (results/wahr1981_to_iers.txt; surface frame)
  Mathews, Buffett & Shapiro (1995a, GRL 22, 579) Table 1, 'modified PREM', their own definitions (eq. 6), which
      the Conventions adopt (as printed; O1 row and the semidiurnal row)
  Mathews, Dehant & Gipson (1997, JGR 102, 20469) Table 2, elastic columns: the values of the Conventions
  Dehant, Defraigne & Wahr (1999) tables 11/12 elastic PREM (paper_pepi/make_table_ddw.py)
  ours: Table S3 (elastic, hydrostatic PREM, first-order figure, viscous limit; paper_pepi/table_ddw.tex)
Wang (1994, 1997) are not included: the papers were not at hand.

    .venv/bin/python scripts/l1_published.py  ->  results/l1_published.txt"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

# (h2, l1, l2) at O1 and in the semidiurnal band (M2)
PUBLISHED = {
    'Mathews et al. (1995a), Table 1': {'O1': (0.0007, 0.0010, 0.0011), 'M2': (0.0007, 0.0020, 0.0011)},
    'Mathews et al. (1997), Table 2 = IERS': {'O1': (-0.0006, 0.0012, 0.0002), 'M2': (-0.0006, 0.0024, 0.0002)},
    'Dehant et al. (1999), tables 11/12': {'O1': (-0.00048, 0.00070, 0.00008), 'M2': (-0.00047, 0.00100, 0.00008)},
}


def wahr():
    txt = (ROOT / 'results' / 'wahr1981_to_iers.txt').read_text()
    out = {}
    for tide in ('O1', 'M2'):
        m = re.search(tide + r': h0 \S+\s+h2 (\S+)\s+l0 \S+\s+l2 (\S+)\s+l1 (\S+)', txt)
        out[tide] = (float(m.group(1)), float(m.group(3)), float(m.group(2)))
    return out


def ours():
    txt = (ROOT / 'paper_pepi' / 'table_ddw.tex').read_text().replace('$-$', '-').replace('$', '')
    out = {}
    for line in txt.splitlines():
        c = [x.strip() for x in line.rstrip('\\ ').split('&')]
        if len(c) >= 8 and c[1] == 'this paper' and c[0] in ('O_1', 'M_2'):
            out[c[0].replace('_', '')] = (float(c[3]), float(c[5]), float(c[6]))
    return out


def main(run):
    rows = {'Wahr (1981b), Table 5, converted': wahr(), **PUBLISHED, 'this paper (Table S3)': ours()}
    o = rows['this paper (Table S3)']
    lines = ['elastic latitude terms h(2), l(1), l(2) at O1 and M2 (semidiurnal); ratio l(1) / ours in brackets',
             f'{"":42s}{"O1 h2":>9s}{"O1 l1":>9s}{"O1 l2":>9s}{"M2 h2":>9s}{"M2 l1":>9s}{"M2 l2":>9s}'
             f'{"l1/ours O1":>12s}{"M2":>6s}']
    for name, v in rows.items():
        lines.append(f'{name:42s}' + ''.join(f'{x:+9.5f}' for t in ('O1', 'M2') for x in v[t])
                     + f'{v["O1"][1] / o["O1"][1]:12.2f}{v["M2"][1] / o["M2"][1]:6.2f}')
    run.write_text(str(ROOT / 'results' / 'l1_published.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M4: published latitude terms (Wahr 1981, MBS 1995a, MBS 1997/IERS, DDW) vs ours',
             params={}, inputs=['results/wahr1981_to_iers.txt', 'paper_pepi/table_ddw.tex']) as run:
        main(run)
