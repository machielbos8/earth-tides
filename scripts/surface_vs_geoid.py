# -*- coding: utf-8 -*-
#
# Excess flattening of the surface of the non-hydrostatic state relative to its geoid (mock review 5, M5).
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
"""Sect. 6.2 compares the excess equatorial-minus-polar radius of the surface of the state of Fig. 5 (excess J2 of
Chambat et al. 2010, 450 m at the core-mantle boundary, elastic support) with the degree-2 zonal residual
topography of Holdt et al. (2022). Residual topography is measured from the geoid, and the excess J2 raises the
geoid at the equator as well: the degree-2 geoid height of an excess Delta J2 is N = -a Delta J2 P2(sin phi)
(potential -GM/r (a/r)^2 Delta J2 P2 divided by g = GM/a^2), so the geoid's equatorial minus polar radius grows by
1.5 a Delta J2. The surface relative to the geoid is the surface excess minus that.

    .venv/bin/python scripts/surface_vs_geoid.py  ->  results/surface_vs_geoid.txt"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

NPZ = ROOT / 'results' / 'figdata_nonhydro_level.npz'      # paper_pepi/make_figures.py (Fig. 5, level figure)
J2_EXCESS = 1.14e-5                                        # Chambat et al. (2010), the target of the state
A = 6371.0e3


def main(run):
    F = np.load(NPZ)
    surf = float(F['elastic_surface'])
    geoid = 1.5 * A * J2_EXCESS
    lines = ['state of Fig. 5 (excess J2 1.14e-5, CMB 450 m, elastic support), excess equatorial minus polar radius:',
             f'  surface (material)        {surf:7.1f} m',
             f'  geoid (1.5 a Delta J2)    {geoid:7.1f} m',
             f'  surface minus geoid       {surf - geoid:7.1f} m   (Holdt et al. 2022 residual topography: 100 +- 250 m)']
    run.write_text(str(ROOT / 'results' / 'surface_vs_geoid.txt'), '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    from provenance import Run
    with Run('mock review 5 M5: surface excess of the non-hydrostatic state relative to its geoid',
             params=dict(J2=J2_EXCESS), inputs=['results/figdata_nonhydro_level.npz']) as run:
        main(run)
