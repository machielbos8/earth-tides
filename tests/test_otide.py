# -*- coding: utf-8 -*-
#
# otide and etide.gravity against independent programs: HARDISP (IERS), pyfes (arguments and nodal
# corrections), a Moon and Sun ephemeris (gravity). The reference values are stored in golden/otide.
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
# 26/12/2026 Machiel Bos
#===============================================================================
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from earthtides import etide, otide

GOLD = os.path.join(os.path.dirname(__file__), 'golden', 'otide')
with open(os.path.join(GOLD, 'references.json')) as fp:
    REF = json.load(fp)


def _hardisp():
    r = REF['hardisp']
    u, s, w = np.array(r['usw']).T
    return r['start_mjd'] + r['step_days'] * np.arange(len(u)), r['blq'], np.array([u, -s, -w])


@pytest.mark.parametrize('catalog, limit', [('hardisp', 2e-6), ('tamura', 5e-5)])
def test_hardisp(catalog, limit):
    """342 waves: HARDISP itself to its output digits; Tamura: the size of the waves HARDISP leaves out."""
    mjd, blq, ref = _hardisp()
    assert np.abs(otide.loading(mjd, blq, catalog=catalog) - ref).max() < limit


@pytest.mark.parametrize('name', sorted(set(REF['pyfes']['tides']) - {'M3'}))
def test_arguments_and_modulation(name):
    """The non-linear tides carry the arguments and the modulation of their parents."""
    re, im = REF['pyfes']['tides'][name]
    mjd = np.array(REF['pyfes']['mjd'])
    for g, ref in ((0.0, re), (90.0, im)):
        load = otide.Loading(components=('up',), coef={name: np.array([np.exp(-1j * np.radians(g))])})
        assert np.abs(otide.loading(mjd, load)[0] - ref).max() < 0.008


def test_m3_has_180_degrees():
    """The M3 group of waves (pyfes gives this group; otide uses all waves of degree 3 and order 3)."""
    mjd = np.array(REF['pyfes']['mjd'])
    w = otide._Waves()
    g = (w.n == 3) & (w.dood[:, :4] == otide.M3[:4]).all(1) & (w.dood[:, 5] == 0)
    chi, Td = w.phase(mjd, g)
    for lag, ref in zip((0.0, 90.0), REF['pyfes']['tides']['M3']):
        Z = otide.admittance(otide.Loading(components=('up',), coef={'M3': np.array([np.exp(-1j * np.radians(lag))])}), w)[g]
        u = ((w.A[g][:, None] + Td * w.dA[g][:, None]) * (Z * np.exp(1j * np.radians(chi))).real).sum(0)
        assert np.abs(u - ref).max() < 0.001


def test_a_constituent_comes_back():
    """Harmonic analysis of the series returns the coefficients that went in."""
    load = otide.read_loading(_hardisp()[1])
    w = otide._Waves()
    Z = otide.admittance(load, w)
    for c in otide.BLQ_NAMES:
        c = c.upper()
        i = w.find(otide.LINEAR[c])
        z = Z[i] * abs(w.A[i]) * w.sign(2, otide.LINEAR[c][0])
        assert np.allclose(z, load.coef[c], rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize('quantity, unit, limit', [('displacement', 'm', 1e-4), ('gravity', 'nm/s^2', 0.6)])
def test_service_json_equals_blq(quantity, unit, limit):
    mjd = etide.mjd_series('2025-03-01', 5, 3600)
    path = os.path.join(GOLD, 'service_' + quantity)
    a, b = (otide.read_loading(path + e, 'BRST') for e in ('.json', '.blq'))
    assert a.quantity == b.quantity == quantity and a.unit == b.unit == unit and a.components == b.components
    assert a.lat == pytest.approx(b.lat, abs=1e-4) and a.lon == pytest.approx(b.lon, abs=1e-4)
    ua, ub = otide.loading(mjd, a), otide.loading(mjd, b)
    assert np.abs(ua - ub).max() < limit < 0.05 * ua[0].std()
    with pytest.raises(ValueError, match='choose one of BRST, WTZR'):
        otide.read_loading(path + '.json')


def test_simple_json_and_nonlinear_switch():
    h = {'M2': {'amplitude': 0.02, 'phase': 30.0}, 'S2': {'amplitude': 0.008, 'phase': 60.0},
         'M4': {'amplitude': 0.001, 'phase': 10.0}}
    mjd = etide.mjd_series('2025-03-01', 5, 3600)
    full, linear = otide.loading(mjd, h), otide.loading(mjd, h, nonlinear=False)
    m4 = otide.loading(mjd, {'M4': h['M4']})
    del h['M4']
    assert np.array_equal(linear, otide.loading(mjd, {'units': 'm', 'harmonics': h}))
    assert np.allclose(full - linear, m4, atol=1e-15) and 0.0009 < np.abs(m4).max() < 0.0011


def test_msf_counts_once():
    """A given MSf replaces the interpolated potential wave of the same frequency."""
    h = {'MF': {'amplitude': 1.0, 'phase': 0.0}, 'MM': {'amplitude': 1.0, 'phase': 0.0}}
    msf = {'MSF': {'amplitude': 1e-9, 'phase': 0.0}}
    mjd = etide.mjd_series('2025-01-01', 365, 21600)
    a = 2 * np.pi * 0.0677263918 * (mjd - mjd[0])
    u, v = otide.loading(mjd, h)[0], otide.loading(mjd, {**h, **msf})[0]
    d = u - v
    assert abs(np.mean(d * np.exp(1j * a))) > 0.45 * np.abs(d).max() > 0.01


def test_errors():
    with pytest.raises(ValueError, match='XX9'):
        otide.read_loading({'XX9': {'amplitude': 1, 'phase': 0}})
    with pytest.raises(ValueError, match='unknown unit'):
        otide.read_loading({'units': 'feet', 'harmonics': {'M2': {'amplitude': 1, 'phase': 0}}})
    with pytest.raises(ValueError, match='6 rows'):
        otide.read_loading('\n'.join(REF['hardisp']['blq'].splitlines()[:-1]) + '\n')


def test_gravity_rigid_earth_against_ephemeris():
    r = REF['ephemeris']
    mjd = r['start_mjd'] + r['step_days'] * np.arange(len(r['g']))
    g = etide.gravity(mjd, r['lat'], r['lon'], r['h'], factors='rigid')
    assert np.abs(g - r['g']).max() < 0.5                      # of 1600


@pytest.mark.parametrize('lat, lon, h, ref', REF['geoido']['stations'])
def test_gravity_against_geoido(lat, lon, h, ref):
    """The earlier implementation, whose table of leap seconds stops in 2012 (3 s: below 0.1 nm/s^2)."""
    assert np.abs(etide.gravity(REF['geoido']['mjd'], lat, lon, h) - ref).max() < 0.1


def test_gravity_equator_and_permanent_tide():
    mjd = etide.mjd_series('2025-01-01', 30, 3600)
    assert np.isfinite(etide.gravity(mjd, 0.0, 10.0)).all()
    # the permanent tide pulls up at the equator: about 300 nm/s^2 less gravity
    p = etide.gravity(mjd, 0.0, 10.0) - etide.gravity(mjd, 0.0, 10.0, permanent=False)
    assert np.ptp(p) < 0.01 and -400 < p.mean() < -300


def test_programs(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    f = tmp_path / 'fcrv.blq'
    f.write_text(REF['hardisp']['blq'])

    def run(module, *a):
        return subprocess.run([sys.executable, '-m', 'earthtides.' + module, *a], env=env, capture_output=True, text=True)

    o = run('otide', str(f), '--start', '2018-04-07', '--days', '1', '--step', '10800', '--hardisp-output', '--catalog',
            'hardisp')
    assert o.returncode == 0, o.stderr
    assert np.abs(np.array([x.split() for x in o.stdout.splitlines()], float) - REF['hardisp']['usw'][:8]).max() < 2e-6
    o = run('otide', os.path.join(GOLD, 'service_gravity.json'), '--station', 'WTZR')
    assert o.returncode == 0 and 'gravity [nm/s^2]' in o.stdout and len(o.stdout.splitlines()) == 25
    assert run('otide', str(tmp_path / 'none')).returncode == 2
    o = run('etide', '48.62', '7.68', '180', '--gravity', '--start', '2025-01-01')
    assert o.returncode == 0 and len(o.stdout.splitlines()) == 25
