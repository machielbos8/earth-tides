# -*- coding: utf-8 -*-
#
# Tests of earthtides.viscous: extrapolation in delta, resonance model, options.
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
# 20/11/2026 Machiel Bos
#===============================================================================
"""Known answers for the parts of earthtides.viscous that need no solve (the solves themselves are
checked against the paper's viscous limit in docs/plan_viscous_tables_20261120.md)."""
import numpy as np
import pytest

from earthtides import love, viscous


def test_lagrange0_exact_for_quadratic():
    ds = (500.0, 350.0, 250.0)
    f = lambda d: (0.6 + 0.01j) - 3e-7 * d + 2e-10 * d**2
    assert abs(viscous.lagrange0([f(d) for d in ds], ds) - f(0.0)) < 1e-15
    # arrays (poles, coefficient matrices) are extrapolated element by element
    vals = [np.array([f(d), 2 * f(d)]) for d in ds]
    assert np.allclose(viscous.lagrange0(vals, ds), [f(0.0), 2 * f(0.0)], atol=1e-15)


def test_resonance_fit_recovers_poles():
    s = np.array(viscous.GRID1)
    poles = np.array([1.00225 + 3e-5j, 0.99790 - 2e-5j])
    rng = np.random.default_rng(1)
    c = (rng.normal(size=(viscous.DEG1 + 4, 3)) + 1j * rng.normal(size=(viscous.DEG1 + 4, 3))) * 1e-4
    c[0] += 0.6
    L = viscous._basis1(s, poles) @ c
    p, c2, mx = viscous.fit1(s, L)
    assert np.abs(np.sort_complex(p) - np.sort_complex(poles)).max() < 1e-9
    assert mx.max() < 1e-11
    # FICN held fixed (the non-hydrostatic window): the FCN pole is still recovered
    p3, _, mx3 = viscous.fit1(s, L, ficn=poles[1])
    assert abs(p3[0] - poles[0]) < 1e-9 and p3[1] == poles[1] and mx3.max() < 1e-11
    # K1 (s = 1, tilt-over mode): mean of 1 -+ 1e-5, finite
    assert np.all(np.isfinite(viscous.eval1(p, c2, 1.0)))


def test_grids_cover_the_catalogue():
    from earthtides.etide import Tamura
    cat = Tamura()
    f = np.abs(cat.f_cpd)
    for m in (0, 2):
        sel = (cat.n == 2) & (cat.dood[:, 0] == m) & (f > 1e-9)
        g = viscous.grid(m)
        assert g[0] <= f[sel].min() + 1e-9 and f[sel].max() <= g[-1] + 1e-9
    # diurnal: the viscous limit only in the FCN window (the slipping core elsewhere)
    g = np.array(viscous.grid(1)) / viscous.SIDEREAL
    assert abs(g[0] - viscous.WINDOW[0]) < 1e-9 and abs(g[-1] - viscous.WINDOW[1]) < 1e-9
    assert viscous.BandModels.covers(1, 1.0 * viscous.SIDEREAL) and not viscous.BandModels.covers(1, 0.927 * viscous.SIDEREAL)


def test_options():
    o = love.Options(core='viscous', viscous=dict(K=24))
    assert viscous.settings(o)['K'] == 24 and viscous.settings(o)['deltas'] == (1000.0, 750.0, 500.0)
    assert viscous.settings(o)['deltas1'] == (750.0, 500.0, 350.0)
    with pytest.raises(ValueError):
        love.Options(core='viscous', core_median=(16, 20))
    with pytest.raises(ValueError):
        love.Options(core='sticky')


def test_resonance_with_pole():
    # value + R (1/(s - p_new) - 1/(s - p)): unchanged for the same pole, exact for a pure resonance
    p, R, s = 1.0023 + 3e-6j, 2e-4 + 1e-6j, 1.0027
    table = {'metadata': {'viscous': {'bands': {'1': {'resonance': {
        'poles': {'FCN': [p.real, p.imag]}, 'residues': {'h0': {'FCN': [R.real, R.imag]}}}}}}}}
    f = s * 1.002737909
    v = 0.6 + R / (s - p)
    assert abs(love.resonance_with_pole(v, f, table, 'h0') - v) < 1e-15
    w = love.resonance_with_pole(v, f, table, 'h0', damping=2.5e-5)
    assert abs(w - (0.6 + R / (s - complex(p.real, 2.5e-5)))) < 1e-13
