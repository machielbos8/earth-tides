# -*- coding: utf-8 -*-
#
# etide at special latitudes: finite and continuous at the equator (the l(1) term once divided by
# F_21, which vanishes there).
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
# 9/10/2026 Machiel Bos
#===============================================================================
import numpy as np

import pytest

from earthtides.etide import LoveModel, Tamura, displacement, displacement_reference, geocentric


def test_equator_finite_and_continuous():
    mjd = 61041.0 + np.arange(0, 3, 1 / 24)
    u0 = np.array(displacement(mjd, 0.0, 10.0))
    u1 = np.array(displacement(mjd, 1e-7, 10.0))
    assert np.isfinite(u0).all()
    assert np.abs(u0 - u1).max() < 1e-9


def _one_term(cat, key, i):
    L = LoveModel(cat, 'iers')
    for k in ('h0', 'h2', 'l0', 'l2', 'l1', 'hp', 'lp'):
        getattr(L, k)[:] = 0
    getattr(L, key)[i] = 1e-3
    return L


def test_lprime_hprime_follow_online_resource():
    """l' (diurnal) is a rigid rotation: north = H l' at every latitude, east = H l' sin(phi);
    h' (zonal) is a uniform radial H h'. H: Cartwright-Tayler amplitude (OR 1, Sect. S8)."""
    cat = Tamura()
    mjd = np.arange(60676, 60706, 1 / 24)
    d1 = np.flatnonzero((cat.n == 2) & (cat.m == 1))
    k1 = d1[np.argmin(abs(cat.f_cpd[d1] - 1.0027379))]
    for lat in (0.0, 30.0, 60.0):
        phi, _ = geocentric(lat)
        ur, un, ue = displacement(mjd, lat, 0.0, love=_one_term(cat, 'lp', k1), degrees=(2,))
        assert abs(np.abs(un).max() - 0.36878e-3) < 2e-7
        assert abs(np.abs(ue).max() - 0.36878e-3 * abs(np.sin(phi))) < 2e-7
        assert np.abs(ur).max() == 0
    z = np.flatnonzero((cat.n == 2) & (cat.m == 0))
    mf = z[np.argmin(abs(cat.f_cpd[z] - 0.0732022))]
    for lat in (0.0, 45.0):
        ur, un, ue = displacement(mjd, lat, 0.0, love=_one_term(cat, 'hp', mf), degrees=(2,))
        assert abs(np.abs(ur).max() - 0.06663e-3) < 2e-7


@pytest.mark.parametrize("love", ["iers", "mhb", "ddw", "prem"])
def test_matrix_product_equals_reference(love):
    """displacement() (weights x cos/sin blocks, 2026-12-11) = the original per-(n, m) loop to 1e-12."""
    cat = Tamura()
    L = LoveModel(cat, love)
    mjd = 60300.0 + np.arange(0, 9000) / 24.0                  # > two blocks of 4096
    for lat, lon in ((0.0, 10.0), (52.3, 4.9), (-33.9, 151.2), (89.9, -60.0)):
        new = np.array(displacement(mjd, lat, lon, love=L, cat=cat))
        ref = np.array(displacement_reference(mjd, lat, lon, love=L, cat=cat))
        assert np.abs(new - ref).max() <= 1e-12 * np.abs(ref).max()


def test_matrix_product_degrees_scalar_and_primes():
    cat = Tamura()
    for kw in (dict(degrees=(2,)), dict(degrees=(3, 4)), dict(h=500.0)):
        new = np.array(displacement(60300.25, 40.0, 20.0, cat=cat, **kw))
        ref = np.array(displacement_reference(60300.25, 40.0, 20.0, cat=cat, **kw))
        assert new.shape == ref.shape and np.abs(new - ref).max() <= 1e-12 * np.abs(ref).max()
    L = LoveModel(cat, "iers")                                 # h', l' and the zonal l(1) alone
    for a in ("h0", "h2", "l0", "l2", "l1"):
        getattr(L, a)[:] = 0
    L.hp[:], L.lp[:], L.l1[(cat.n == 2) & (cat.m == 0)] = 1e-3, 2e-3 - 1e-3j, 1e-3
    mjd = 60300.0 + np.arange(48) / 24.0
    new = np.array(displacement(mjd, 30.0, 0.0, love=L, cat=cat))
    ref = np.array(displacement_reference(mjd, 30.0, 0.0, love=L, cat=cat))
    assert np.abs(ref).max() > 0 and np.abs(new - ref).max() <= 1e-12 * np.abs(ref).max()
