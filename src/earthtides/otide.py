#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# otide: time series of ocean tide loading at a station from the coefficients of
# its main constituents (BLQ or JSON), with the Tamura (1987) tidal potential.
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
"""otide: ocean tide loading (displacement or gravity) as a time series, from amplitudes and phase lags.

The counterpart of etide for the ocean, and a successor of the IERS program HARDISP (D. C. Agnew). Input: a BLQ file or
JSON, for example from https://otl.teromovigo.com; see read_loading().

A constituent c with amplitude a and Greenwich phase lag g has the admittance Z_c = a exp(-i g) / |A_c|, with A_c the amplitude
of its wave in the catalogue of Tamura (1987). Within a band (long-period, diurnal, semidiurnal) Z is interpolated in
frequency, real and imaginary part separately, so that every wave of the band contributes:

    u(t) = sum_k Re[ Z(f_k) A_k(t) exp(i chi_k(t)) ].

This gives the modulation of 18.6 years and the small constituents, without extra input. The interpolation is that of
HARDISP: a cubic spline whose end slopes come from parabolas through the last three points, linear for three constituents or fewer,
constant beyond the outermost constituent. Main differences with HARDISP: the catalogue (degree 2: about 1000 waves with
slowly changing amplitudes, instead of 342), phases computed at every epoch, and the extra constituents:

  linear      other constituents of degree 2 (J1, 2N2, NU2, ...): 2N2, J1 and Mtm extend their band, the others set
              the admittance of their own waves;
  M3          a tide of degree 3: its admittance is used for all waves of degree 3 and order 3;
  non-linear  M4, MS4, MN4, M6, ... arise in shallow water and have no tidal potential. They are added directly; the argument
              and the 18.6-year modulation are those of their parents (M4 = M2 + M2).

Agnew, D. C. (2010). HARDISP. IERS Conventions software collection, chapter 7.
Tamura, Y. (1987). A harmonic development of the tide-generating potential. Bull. Inf. Marees
  Terrestres 99, 6813-6855.
"""
import argparse
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from .etide import RAD, Tamura, angles, mjd_series
from .synthesis import BLQ_NAMES, catalog, doodson_angles, doodson_freq

# Constituents of the tidal potential: degree and Doodson multipliers (tau, s, h, p, N', p_s)
LINEAR = {'M2': (2, 0, 0, 0, 0, 0), 'S2': (2, 2, -2, 0, 0, 0), 'N2': (2, -1, 0, 1, 0, 0), 'K2': (2, 2, 0, 0, 0, 0),
          '2N2': (2, -2, 0, 2, 0, 0), 'MU2': (2, -2, 2, 0, 0, 0), 'NU2': (2, -1, 2, -1, 0, 0),
          'L2': (2, 1, 0, -1, 0, 0), 'LA2': (2, 1, -2, 1, 0, 0), 'T2': (2, 2, -3, 0, 0, 1), 'R2': (2, 2, -1, 0, 0, -1),
          'EPS2': (2, -3, 2, 1, 0, 0),
          'K1': (1, 1, 0, 0, 0, 0), 'O1': (1, -1, 0, 0, 0, 0), 'P1': (1, 1, -2, 0, 0, 0), 'Q1': (1, -2, 0, 1, 0, 0),
          'J1': (1, 2, 0, -1, 0, 0), 'OO1': (1, 3, 0, 0, 0, 0), '2Q1': (1, -3, 0, 2, 0, 0),
          'SIG1': (1, -3, 2, 0, 0, 0), 'RHO1': (1, -2, 2, -1, 0, 0),
          'MF': (0, 2, 0, 0, 0, 0), 'MM': (0, 1, 0, -1, 0, 0), 'SSA': (0, 0, 2, 0, 0, 0), 'MTM': (0, 3, 0, -1, 0, 0),
          'MSQM': (0, 4, -2, 0, 0, 0)}
_NODES = {0: ('SSA', 'MM', 'MF', 'MTM'), 1: ('Q1', 'O1', 'P1', 'K1', 'J1'), 2: ('2N2', 'N2', 'M2', 'S2', 'K2')}
M3 = (3, 0, 0, 0, 0, 0)
# Non-linear constituents: their parents, with the number of times each occurs
NONLINEAR = {'M4': {'M2': 2}, 'MN4': {'M2': 1, 'N2': 1}, 'MS4': {'M2': 1, 'S2': 1}, 'MK4': {'M2': 1, 'K2': 1},
             'N4': {'N2': 2}, 'S4': {'S2': 2}, 'SN4': {'S2': 1, 'N2': 1}, 'SK4': {'S2': 1, 'K2': 1},
             'M6': {'M2': 3}, '2MN6': {'M2': 2, 'N2': 1}, '2MS6': {'M2': 2, 'S2': 1}, '2SM6': {'S2': 2, 'M2': 1},
             'MSN6': {'M2': 1, 'S2': 1, 'N2': 1}, 'S6': {'S2': 3}, 'M8': {'M2': 4}, '3MS8': {'M2': 3, 'S2': 1},
             'MK3': {'M2': 1, 'K1': 1}, 'MO3': {'M2': 1, 'O1': 1}, 'SK3': {'S2': 1, 'K1': 1}, 'SO3': {'S2': 1, 'O1': 1},
             '2MK3': {'M2': 2, 'K1': -1}, 'MSF': {'S2': 1, 'M2': -1}, 'MKS2': {'M2': 1, 'K2': 1, 'S2': -1}}
_ALIAS = {'LAMBDA2': 'LA2', 'LAM2': 'LA2', 'EPSILON2': 'EPS2', 'SIGMA1': 'SIG1', 'MTMM': 'MTM'}
_REFERENCE = {(2, 0): (LINEAR['MF'], 0.0), (2, 1): (LINEAR['K1'], 90.0), (2, 2): (LINEAR['M2'], 0.0), (3, 3): (M3, 180.0)}
#   Greenwich argument of one wave per band: Doodson argument plus this constant [deg] (Schureman 1958)


# ---------------------------------------------------------------------------- input
@dataclass
class Loading:
    """Coefficients of one station. coef: {constituent: complex array a exp(-i g)}, one value per component."""
    name: str = ''
    quantity: str = 'displacement'               # or 'gravity'
    components: tuple = ('up', 'north', 'east')  # gravity: ('gravity',), positive = gravity increases
    unit: str = 'm'                              # gravity: 'nm/s^2'
    coef: dict = field(default_factory=dict)
    lat: float = None
    lon: float = None


def _canonical(name):
    n = name.strip().upper()
    return _ALIAS.get(n, n)


def _numbers(line, n=11):
    """The n numbers of a BLQ row; also rows whose 7-character fields touch."""
    v = line.split()
    if len(v) != n:
        s = line.rstrip()
        v = [s[1 + 7 * i:8 + 7 * i] for i in range(n)]
    try:
        return [float(x) for x in v]
    except ValueError:
        return None


def parse_blq(text, quantity=None):
    """All stations of a BLQ text (rows radial, west, south; amplitudes, then phase lags) as Loading objects."""
    lines = text.splitlines()
    if quantity is None:
        head = ' '.join(ln for ln in lines if ln.lstrip().startswith('$$')).lower()
        quantity = 'gravity' if re.search(r'nm\s*/\s*s|loading gravity', head) else 'displacement'
    out, name, rows, where = [], None, [], (None, None)
    for ln in lines + ['']:
        if ln.lstrip().startswith('$$'):
            hit = re.search(r'lon/lat:\s*(-?[\d.]+)[\s,]+(-?[\d.]+)', ln)
            if hit:
                where = float(hit.group(2)), float(hit.group(1))
            continue
        if not ln.strip():
            continue
        row = _numbers(ln) if name is not None else None
        if row is None:
            if name is not None:
                raise ValueError(f'BLQ: station {name}: expected 6 rows of 11 numbers, found: {ln.strip()[:60]!r}')
            name, rows, where = ln.strip(), [], (None, None)
            continue
        rows.append(row)
        if len(rows) == 6:
            z = np.array(rows[:3]) * np.exp(-1j * RAD * np.array(rows[3:]))
            z = z[:1] if quantity == 'gravity' else np.array([z[0], -z[2], -z[1]])    # up, north, east
            q = Loading(name, coef={_canonical(c): z[:, i] for i, c in enumerate(BLQ_NAMES)}, lat=where[0], lon=where[1])
            out.append(_as_gravity(q) if quantity == 'gravity' else q)
            name = None
    if name is not None:
        raise ValueError(f'BLQ: station {name}: only {len(rows)} of 6 rows')
    return out


def _as_gravity(q):
    q.quantity, q.components, q.unit = 'gravity', ('gravity',), 'nm/s^2'
    return q


def _coefficient(name, d):
    a = d.get('amp', d.get('amplitude'))
    p = d.get('pha', d.get('phase'))
    if a is None or p is None:
        raise ValueError(f'JSON: constituent {name}: no amplitude or no phase')
    a, p = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(p, float))
    if a.shape != p.shape:
        raise ValueError(f'JSON: constituent {name}: amplitude and phase have different lengths')
    return a * np.exp(-1j * RAD * p)


_UNITS = {'m': ('displacement', 1.0), 'mm': ('displacement', 1e-3), 'nm/s^2': ('gravity', 1.0), 'nm/s2': ('gravity', 1.0),
          'nm/s²': ('gravity', 1.0), 'ugal': ('gravity', 10.0), 'µgal': ('gravity', 10.0)}


def parse_json(d):
    """Stations of a JSON object: the answer of otl.teromovigo.com ("stations": [{"name", "otl": {...}}], "info"), or one
    station, {"name": ..., "units": "m", "harmonics": {"M2": {"amplitude": a, "phase": g}, ...}}, or only the constituents.
    a and g are one number (up, or gravity) or three (up, south, west: the order of the service)."""
    info = d.get('info', {})
    if 'stations' in d:
        entries = [(s.get('name', ''), s['otl'], s) for s in d['stations']]
        unit = info.get('amp_units', 'mm')
    else:
        h = d.get('harmonics') or {k: v for k, v in d.items() if isinstance(v, dict)}
        entries, unit = [(d.get('name', ''), h, d)], d.get('units', 'm')
    unit = unit.split('(')[0].strip()                        # the service adds an explanation in brackets
    if unit.lower() not in _UNITS:
        raise ValueError(f'JSON: unknown unit {unit!r}')
    quantity, scale = _UNITS[unit.lower()]
    out = []
    for name, harm, s in entries:
        coef = {_canonical(k): scale * _coefficient(k, v) for k, v in harm.items()}
        n = {len(z) for z in coef.values()}
        if len(n) != 1 or n - {1, 3} or (quantity == 'gravity' and n != {1}):
            raise ValueError(f'JSON: station {name}: give one value or three (up, south, west) per constituent')
        q = Loading(name, lat=s.get('lat'), lon=s.get('lon'), coef=coef)
        if quantity == 'gravity':
            _as_gravity(q)
        elif n == {1}:
            q.components = ('up',)
        else:
            q.coef = {k: np.array([z[0], -z[1], -z[2]]) for k, z in coef.items()}
        out.append(q)
    return out


def read_loading(source, station=None, quantity=None):
    """Loading of one station from a BLQ or JSON file, from their text, or from a JSON object (dict).
    station: name (needed when there are more); quantity: 'gravity' or 'displacement', for a BLQ file whose
    header does not tell (gravity: nm/s^2 in the first row)."""
    if isinstance(source, dict):
        sta = parse_json(source)
    else:
        text = str(source)
        if '\n' not in text and not text.lstrip().startswith('{'):
            with open(source) as fp:
                text = fp.read()
        sta = parse_json(json.loads(text)) if text.lstrip().startswith('{') else parse_blq(text, quantity)
    names = [s.name for s in sta]
    if station is not None:
        sta = [s for s in sta if s.name.strip().upper() == str(station).strip().upper()]
    if len(sta) != 1:
        raise ValueError(f'{"no station" if not sta else "more than one station"} '
                         f'{station if station is not None else ""}: choose one of {", ".join(names)}')
    unknown = [c for c in sta[0].coef if c not in LINEAR and c not in NONLINEAR and c != 'M3']
    if unknown:
        raise ValueError(f'unknown constituents: {", ".join(unknown)}')
    return sta[0]


# ---------------------------------------------------------------------------- admittance
def _spline(x, y):
    """HARDISP's interpolation (SPLINE, EVAL): see the module text."""
    if len(x) == 1:
        return lambda f: np.full(np.shape(f), y[0])
    if len(x) <= 3:
        return lambda f: np.interp(f, x, y)

    def slope(i, j, k):                      # of the parabola through three points, at the first
        x1, x2 = x[j] - x[i], x[k] - x[i]
        return ((y[j] - y[i]) / x1**2 - (y[k] - y[i]) / x2**2) / (1 / x1 - 1 / x2)

    s = CubicSpline(x, y, bc_type=((1, slope(0, 1, 2)), (1, slope(-1, -2, -3))))
    return lambda f: s(np.clip(f, x[0], x[-1]))


class _Waves:
    """Catalogue in one form: n, m, dood (nw, 6 or 8), amplitude A + Td dA, f [cpd], and phase(mjd) -> (argument [deg], Td)."""

    def __init__(self, name='tamura'):
        if name == 'tamura':
            c = Tamura()
            self.n, self.dood, self.A, self.dA, self.f = c.n, c.dood, c.A, c.dA, c.f_cpd
            self._const = 90.0 * c.phase
            self._angles = lambda mjd: angles(mjd, 0.0)
        elif name == 'hardisp':
            idd, tamp = catalog()
            self.n, self.dood, self.A, self.dA = np.full(len(tamp), 2), idd, tamp, 0 * tamp
            self.f = doodson_freq(idd)
            self._const = np.choose(idd[:, 0], [180.0, 90.0, 0.0])
            self._angles = lambda mjd: (doodson_angles(np.atleast_1d(mjd) + 2400000.5), 0.0)
        else:
            raise ValueError(f"catalogue {name!r}: 'tamura' or 'hardisp'")
        self.m = self.dood[:, 0]

    def phase(self, mjd, keep=slice(None)):
        f, Td = self._angles(mjd)
        return self.dood[keep] @ f + self._const[keep][:, None], Td

    def find(self, dood, n=2):
        d = np.zeros(self.dood.shape[1], int)
        d[:6] = dood
        i = np.flatnonzero((self.n == n) & (self.dood == d).all(1))
        return int(i[0]) if len(i) else None

    def sign(self, n, m):
        """+1 or -1: A_c exp(i chi_c) = sign |A_c| exp(i V_c) for the waves of a band, V the Greenwich argument."""
        dood, const = _REFERENCE[(n, m)]
        i = self.find(dood, n)
        z = np.sign(self.A[i]) * np.exp(1j * RAD * (self._const[i] - const))
        assert abs(z.imag) < 1e-9
        return round(z.real)


def admittance(load, waves):
    """Admittance (nw, ncomp) of every wave of the catalogue, per unit of its amplitude A."""
    ncomp = len(load.components)
    Z = np.zeros((len(waves.n), ncomp), complex)
    for m, nodes in _NODES.items():
        s = waves.sign(2, m)
        band = (waves.n == 2) & (waves.m == m) & (np.abs(waves.f) > 1e-9)          # not the permanent tide
        given = {}
        for c in load.coef:
            if c in LINEAR and LINEAR[c][0] == m:
                i = waves.find(LINEAR[c])
                if i is None:
                    raise ValueError(f'{c} is not in this catalogue')
                given[c] = (i, s * load.coef[c] / abs(waves.A[i]))
        main = sorted((waves.f[i], c) for c, (i, _) in given.items() if c in nodes)
        if main:
            f = np.array([x for x, _ in main])
            z = np.array([given[c][1] for _, c in main])
            for k in range(ncomp):
                Z[band, k] = _spline(f, z[:, k].real)(waves.f[band]) + 1j * _spline(f, z[:, k].imag)(waves.f[band])
        for c, (_, zc) in given.items():
            if c not in nodes:                                                     # its own group of waves
                Z[band & (waves.dood[:, :4] == LINEAR[c][:4]).all(1)] = zc
    if 'M3' in load.coef and (waves.n == 3).any():
        i = waves.find(M3, 3)
        Z[(waves.n == 3) & (waves.m == 3)] = waves.sign(3, 3) * load.coef['M3'] / abs(waves.A[i])
    return Z


def nonlinear_phasor(name, waves, mjd, _cache=None):
    """exp(i V(t)) of a non-linear constituent, times the 18.6-year modulation of amplitude and phase of its parents."""
    out, cache = 1.0, {} if _cache is None else _cache
    for parent, times in NONLINEAR[name].items():
        if parent not in cache:
            d = np.array(LINEAR[parent])
            i = waves.find(d)
            g = (waves.n == 2) & (waves.dood[:, :4] == d[:4]).all(1) & (waves.dood[:, 5] == d[5])
            if waves.dood.shape[1] > 6:
                g &= (waves.dood[:, 6:] == 0).all(1)                               # no planetary waves
            chi, Td = waves.phase(mjd, g)
            cache[parent] = waves.sign(2, d[0]) / abs(waves.A[i]) * (
                (waves.A[g][:, None] + Td * waves.dA[g][:, None]) * np.exp(1j * RAD * chi)).sum(0)
        z = cache[parent]
        out = out * (z if times > 0 else np.conj(z))**abs(times)
    return out


# ---------------------------------------------------------------------------- synthesis
_BLOCK = 4096


def loading(mjd, load, nonlinear=True, catalog='tamura'):
    """Loading at UTC MJD (array): array (ncomp, nt) in load.unit, components load.components.

    load: Loading, or anything read_loading() accepts. nonlinear: False leaves out M4, MS4, ... . catalog: 'tamura', or 'hardisp'
    for the 342 waves of HARDISP (without M3)."""
    load = load if isinstance(load, Loading) else read_loading(load)
    w = _Waves(catalog)
    Z = admittance(load, w)
    extra = [c for c in load.coef if c in NONLINEAR and np.any(load.coef[c] != 0)] if nonlinear else []
    for c in extra:                                          # MSf, MKS2: the value given is the whole tide, so the
        d = sum(n * np.array(LINEAR[p]) for p, n in NONLINEAR[c].items())            # interpolated waves go out
        Z[(w.n == 2) & (w.dood[:, :4] == d[:4]).all(1)] = 0.0
    keep = np.any(Z != 0, axis=1)
    A, dA = w.A[keep], w.dA[keep]
    Wa, Wd = [np.hstack([Z[keep].real.T * a, -Z[keep].imag.T * a]) for a in (A, dA)]
    mjd = np.atleast_1d(np.asarray(mjd, float))
    out = np.zeros((len(load.components), len(mjd)))
    for b in range(0, len(mjd), _BLOCK):
        t = mjd[b:b + _BLOCK]
        chi, Td = w.phase(t, keep)
        cs = np.concatenate([np.cos(RAD * chi), np.sin(RAD * chi)])
        u = Wa @ cs + Td * (Wd @ cs)
        cache = {}
        for c in extra:
            u += np.real(load.coef[c][:, None] * nonlinear_phasor(c, w, t, cache))
        out[:, b:b + _BLOCK] = u
    return out


def main():
    p = argparse.ArgumentParser(description='Ocean tide loading of a station as a time series, from a BLQ or JSON file with '
                                'amplitudes and phase lags. Displacement: up, north, east [m]; gravity: [nm/s^2], '
                                'positive = gravity increases.')
    p.add_argument('file', help='BLQ or JSON file, e.g. from https://otl.teromovigo.com')
    p.add_argument('--station', help='name of the station (when the file has more than one)')
    p.add_argument('--start', default='2026-01-01', help='UTC start, YYYY-MM-DD[THH:MM[:SS]] (default 2026-01-01)')
    p.add_argument('--days', type=float, default=1.0, help='length [days] (default 1)')
    p.add_argument('--step', type=float, default=3600.0, help='sampling [s] (default 3600)')
    p.add_argument('--no-nonlinear', action='store_true', help='leave out the non-linear tides (M4, MS4, ...) of the file')
    p.add_argument('--catalog', default='tamura', choices=['tamura', 'hardisp'],
                   help='waves: Tamura (1987) (default) or the 342 of HARDISP')
    p.add_argument('--quantity', choices=['displacement', 'gravity'], help='for a BLQ file whose header does not tell')
    p.add_argument('--hardisp-output', action='store_true', help='columns of HARDISP: up, south, west [m], without the time')
    a = p.parse_args()
    if not os.path.isfile(a.file):
        p.error(f'no such file: {a.file}')
    try:
        load = read_loading(a.file, a.station, a.quantity)
    except (ValueError, KeyError) as e:
        p.error(str(e))
    if a.hardisp_output and len(load.components) != 3:
        p.error('--hardisp-output needs the three components of the displacement')
    mjd = mjd_series(a.start, a.days, a.step)
    u = loading(mjd, load, not a.no_nonlinear, a.catalog)
    if a.hardisp_output:
        for up, north, east in u.T:
            print(f'{up:14.6f}{-north:14.6f}{-east:14.6f}')
        return
    form = '12.3f' if load.quantity == 'gravity' else '12.6f'
    print('#     MJD(UTC) ' + ' '.join(f'{c + " [" + load.unit + "]":>12s}' for c in load.components))
    for t, v in zip(mjd, u.T):
        print(f'{t:14.6f} ' + ' '.join(format(x, form) for x in v))


if __name__ == '__main__':
    main()
