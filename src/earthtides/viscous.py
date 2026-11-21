# -*- coding: utf-8 -*-
#
# Love numbers of the viscous core in the limit of vanishing viscosity, the reference of
# paper 1 (Sect. 5.3), for the stored tables.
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
"""Love numbers of a viscous liquid core in the limit of vanishing viscosity.

An inviscid liquid core inside a flattened mantle with an inner core is ill-posed: its resolved response
depends on the resolution, and any truncation has pseudo-modes that fall on some tides (manual, Sect. 'The
viscous core'). A viscous core (EarthModel.viscous_core: no slip, Ekman sub-layers of thickness delta) is
well posed and has no pseudo-modes; its Love numbers, extrapolated to delta -> 0, are the reference of the
paper. This module computes them for the tables of earthtides.love:

* solve_viscous(opts, m, f_cpd, delta): one solve, the parameters of love.parameters (same conventions);
* limit_point(...): quadratic extrapolation in delta through three thicknesses (default 1000, 750, 500 m);
* BandModels: the limit as a function of frequency per order m (diurnal: only the FCN/FICN window).

Every solve is cached on disk (directory VISCOUS_CACHE, default ~/.cache/earthtides/viscous), so an
interrupted table resumes. Plan and validation: docs/plan_viscous_tables_20261120.md of the development tree.
"""
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

# K 72 in the core, Ekman layers 1000 / 750 / 500 m (K 72 converged there; at 250 m narrow inertial-mode
# features still deepen with K: K ladder 2026-11-20), banded coupling 12, layer solver
DEFAULT = dict(K=72, deltas=(1000.0, 750.0, 500.0), deltas1=(750.0, 500.0, 350.0), band=12, N_wall=44,
               solver='layers')
# deltas1: the FCN window (order 1), one step thinner (2026-11-21, mock review 5 M2: 1000/750/500 moves the FCN by
# 0.1 sd against 750/500/350, psi1 h0 by 3e-4; K 72 is converged at 350 m; results/viscous_delta_triplet.txt)
CACHE = Path(os.environ.get('VISCOUS_CACHE', Path.home() / '.cache' / 'earthtides' / 'viscous'))


def settings(opts):
    v = dict(DEFAULT)
    v.update(getattr(opts, 'viscous', None) or {})
    v['deltas'] = tuple(float(d) for d in v['deltas'])
    v['deltas1'] = tuple(float(d) for d in v.get('deltas1', v['deltas']))
    return v


# ---------------------------------------------------------------------------- sub-layers
def parent_map(md, mv):
    """Layer of the unsplit model md that contains each layer of the split (viscous) model mv."""
    mid = 0.5 * (np.asarray(mv.r0) + np.asarray(mv.r1))
    return [int(np.flatnonzero((np.asarray(md.r0) <= x) & (x <= np.asarray(md.r1)))[0]) for x in mid]


class ByParent:
    """A state or geometry built on the unsplit model: layer-indexed calls of the split model go to the
    parent layer; everything else passes through (from scripts/nonhydro_fcn_viscous.py, 2026-10-31)."""

    INDEXED = ('drho', 'tau', 'map_derivs', 'eps', 'slip')

    def __init__(self, obj, parent):
        self._obj, self._parent = obj, parent

    def __getattr__(self, name):
        f = getattr(self._obj, name)
        if name in self.INDEXED:
            return lambda i, *a, **k: f(self._parent[i], *a, **k)
        if name == 'base':                       # FlatMap.base, the background map (solver._normal_bg)
            return ByParent(f, self._parent)
        return f


class CoreStress(ByParent):
    """As ByParent, and in the welded viscous core the static stress -dp I relative to the hydrostatic
    pressure, dp from the static solve (FlatState.core_dp): a slipping boundary gets it through slip(), a
    welded boundary needs it as the fluid's own initial stress (only the traction P1(tau).n changes)."""

    def __getattr__(self, name):
        if name != 'tau':
            return ByParent.__getattr__(self, name)
        st, par = self._obj, self._parent

        def tau(i, s2, th, mp):
            if par[i] != st.ioc:
                return st.tau(par[i], s2, th, mp)
            from .jets import J
            from .nonhydro import _sderivs
            s = np.asarray(s2, float).ravel()
            t = np.asarray(th, float).ravel()
            r0, r1 = st.md.r0[st.ioc], st.md.r1[st.ioc]
            f0, fs, _ = _sderivs(lambda ss: st.core_dp(ss, t), s, r0, r1)
            k = 1e-5
            ft = (st.core_dp(s, t + k) - st.core_dp(s, t - k)) / (2 * k)
            sr, stt = mp['s_r'], mp['s_t']
            shape = np.broadcast(sr, f0).shape
            f0, fs, ft = (np.broadcast_to(x, shape) for x in (f0, fs, ft))
            v = J(-f0, -fs * sr, -(ft + fs * stt))       # physical d/dr, d/dtheta at fixed r
            z = J(0 * f0, 0 * f0, 0 * f0)
            return dict(rr=v, tt=v, pp=v, rt=z)
        return tau


# ---------------------------------------------------------------------------- one solve
def _key(opts, m, f_cpd, delta, v):
    o = {k: x for k, x in asdict(opts).items() if k not in ('conventions', 'viscous', 'core')}
    d = dict(o=o, m=int(m), f=round(float(f_cpd), 12), delta=float(delta),
             v={k: v[k] for k in ('K', 'band', 'N_wall', 'solver')})
    if v.get('uniform'):            # the same K in every layer (needed with a non-hydrostatic state)
        d['v']['uniform'] = True
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:20]


def solve_viscous(opts, m, f_cpd, delta, cache=True):
    """Parameters (love.parameters) of the degree-2 tide (m, f_cpd [cpd]) with a viscous core whose Ekman
    layers are delta [m] thick. Returns (dict of complex parameters + 'misfit', info dict)."""
    from . import love
    from .geometry import OMEGA_EARTH
    from .solver import TidalSolver, resolution_per_layer, viscous_core_resolution
    v = settings(opts)
    path = CACHE / (_key(opts, m, f_cpd, delta, v) + '.json')
    if cache and path.exists():
        d = json.loads(path.read_text())
        p = {k: (complex(*x) if isinstance(x, list) else x) for k, x in d['p'].items()}
        if d.get('k_ref') is None and 'k' in p:   # solved before 1.1.3: k at the mean radius
            p['k'] = p['k'] * love.k_reference_factor(opts)
        return p, d['info']
    t0 = time.time()
    md0, geo, nh = love._model(opts)
    w = max(f_cpd, opts.f_dyn) * 2 * np.pi / 86400.0
    w_an = max(f_cpd, F_AN0) * 2 * np.pi / 86400.0
    md = (md0.anelastic(w_an, alpha=opts.alpha, Tm=opts.tm, T0=opts.t0, dispersion=opts.dispersion)
          if opts.anelastic else md0)
    mv = md.viscous_core(w, delta=delta)
    par = parent_map(md0, mv)
    if nh is not None:
        g = ByParent(geo, par)
        state = CoreStress(nh.state, par)
    else:
        g = geo.restrict(mv) if hasattr(geo, 'restrict') else ByParent(geo, par)
        state = None
    rule = viscous_core_resolution(v['K'], delta, N_wall=v['N_wall'], **({'K': v['K']} if v.get('uniform') else {}))
    Kl, Nl = resolution_per_layer(mv, rule)
    cen = opts.flattening and opts.centrifugal
    S = TidalSolver(mv, g, m=m, layer_K=Kl, layer_N=Nl, omega_f=0.0, coriolis=OMEGA_EARTH, omega_t=w,
                    wahr_frame=(m != 2), omega_rot=OMEGA_EARTH if cen else 0.0, dyn_fluid=True,
                    consistent_reference=cen, frame=opts.frame, nonhydro=state,
                    band=v['band'], linear_solver=v['solver'])
    r = S.solve()
    p = love.parameters(S, r, opts)
    try:
        import resource
        gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if os.uname().sysname == 'Darwin' else 1e6)
    except Exception:
        gb = float('nan')
    info = dict(sec=round(time.time() - t0, 1), gb=round(gb, 2), solver=str(S._solver_used))
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(m=m, f=f_cpd, delta=delta, info=info, k_ref=opts.norm,
                                        p={k: ([x.real, x.imag] if isinstance(x, complex) else x)
                                           for k, x in p.items()})))
    return p, info


def lagrange0(values, deltas):
    """Value at delta = 0 of the polynomial through (deltas[i], values[i]) (quadratic for three)."""
    out = 0
    for i, a in enumerate(deltas):
        w = np.prod([-b / (a - b) for j, b in enumerate(deltas) if j != i])
        out = out + w * values[i]
    return out


def limit_point(opts, m, f_cpd, cache=True):
    """Parameters at f_cpd extrapolated to delta -> 0 (direct, valid away from the free core nutation).
    Returns (dict, per-delta list of dicts)."""
    v = settings(opts)
    runs = [solve_viscous(opts, m, f_cpd, d, cache=cache)[0] for d in v['deltas']]
    out = {}
    for k, x in runs[0].items():
        if isinstance(x, complex):
            out[k] = complex(lagrange0([r[k] for r in runs], v['deltas']))
        elif k == 'misfit':
            out[k] = max(r[k] for r in runs)
    return out, runs


# ---------------------------------------------------------------------------- frequency models
# The viscous core has no pseudo-modes: its Love numbers are smooth in frequency, except for the free core
# nutation (FCN) and free inner core nutation (FICN) resonances and the tilt-over mode (K1) in the diurnal
# band. Each band is solved on a grid and modelled:
#   m = 0  pointwise limits, cubic spline in log f (0.00014 to 0.25 cpd; below f_dyn only the
#          anelastic dispersion varies);
#   m = 1  (s in cycles per sidereal day) only inside WINDOW (FCN and FICN): per delta
#          L(s) = a + b x + c x^2 + d x^3 + A / (s - s_f) + C / (s - s_i) + B / x, x = s - 1
#          (fcn_resonance_extrapolation.py of the paper), poles and coefficients extrapolated to delta -> 0
#          (quadratic), because next to a pole the Love numbers are not polynomial in delta. K1 (s = 1, the
#          tilt-over mode) is the mean of s = 1 -+ 1e-5, as in love._job. Outside WINDOW the viscous limit
#          is not used (BandModels.covers): the finite-delta core has narrow inertial-mode features there
#          (feature map 2026-11-20: 3-50e-6, ~0.003 cpsd wide, sharper and MOVING in frequency as delta
#          drops), so neither pointwise limits nor a smooth background are defined to 1e-5 next to them (Q1,
#          OO1); the slipping core agrees with the viscous background within that, and love_table takes it
#          (docs/plan_viscous_tables_20261120.md, decision 2026-11-20). love_table records the jump at the
#          window edges;
#   m = 2  pointwise limits on GRID2 (0.01 cpd, 0.0025 between 2N2 and M2), robust local polynomial (LOCAL2):
#          narrow features at 1.880-1.885 and 1.9225 cpd (feature map 2026-11-21: fixed in frequency,
#          deepening as delta drops) are left out. Stable to <= 2.7e-6 at the main waves against the
#          settings (docs/lab/viscous_m2_model_diag_20261121.py); the slipping core has pseudo-modes here
#          (core spread up to 2e-3), so the band needs the viscous limit.
SIDEREAL = 7.292115e-5 * 86400 / (2 * np.pi)          # cycles per day in one cycle per sidereal day
# m 0 starts at F_AN0, the lowest frequency of the anelastic dispersion (18.6 yr; below it the moduli are
# held, solve_viscous): a grid point below it put a kink inside the first spline interval (3.4e-4 at 18.6 yr)
F_AN0 = 1 / 6798.38
GRID0 = (F_AN0, 0.0002, 0.0003, 0.0005, 0.0015, 0.0027, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
         0.12, 0.15, 0.2, 0.25)                                                                       # cpd
# diurnal [cpsd]: points of the FCN/FICN window fit
GRID1 = (0.98, 0.985, 0.99, 0.99454, 0.9965, 0.9972, 0.9978, 0.9984, 0.9990, 0.9995, 1.0010, 1.0015, 1.0020,
         1.00245, 1.00273, 1.0035, 1.00546, 1.01, 1.015, 1.02)
GRID2 = tuple(sorted({round(1.715 + 0.01 * i, 6) for i in range(49)} |
                     {round(1.85 + 0.0025 * i, 6) for i in range(41)}))                             # cpd
LOCAL2 = dict(hw=0.03, deg=2, thr=2e-6)
# non-hydrostatic correction (non-hydrostatic minus hydrostatic, one K in every layer): K per order and the
# grids of m 0 and m 2 (m 1: the window points). Converged (2026-11-21, delta 500): M2, Mf, P1 within 1e-6
# from K 12 on; next to the FCN (1.0015 cpsd) K 24 -> 36 changes it by 3e-5 (0.2 %), psi1 by 4e-6
CORR_K = {0: 12, 1: 36, 2: 12}
CORR_GRID0 = (F_AN0, 0.0005, 0.0015, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.25)
CORR_GRID2 = (1.715, 1.755, 1.795, 1.835, 1.875, 1.915, 1.955, 1.995, 2.035, 2.075, 2.115, 2.155, 2.195)
DEG1 = 6                       # background degree of fit1 (tests); the window fit uses WIN_DEG
WINDOW = (0.98, 1.02)          # cpsd
WIN_DEG = 3


def grid(m):
    """Frequencies [cpd] solved for order m."""
    return [float(f) for f in (GRID0 if m == 0 else GRID2 if m == 2 else np.array(GRID1) * SIDEREAL)]


def _basis1(s, poles, deg=DEG1):
    s = np.atleast_1d(np.asarray(s, float))
    x = s - 1.0
    return np.stack([x ** k for k in range(deg + 1)] + [1.0 / (s - p) for p in poles] + [1.0 / x],
                    axis=1).astype(complex)


def fit1(s, L, deg=DEG1, start=None, ficn=None):
    """Two-pole resonance model fitted to s (n,) [cpsd], L (n, p) complex; ficn: the second (FICN) pole held
    fixed at this complex value (only the FCN pole fitted).
    Returns (poles (2,), coefficients (deg + 4, p), largest absolute residual (p,))."""
    from scipy.optimize import least_squares

    def coefs(poles):
        B = _basis1(s, poles, deg)
        return B, np.linalg.lstsq(B, L, rcond=None)[0]

    def pol(p):
        return (p[0] + 1j * p[1], ficn if ficn is not None else p[2] + 1j * p[3])

    def res(p):
        B, c = coefs(pol(p))
        r = B @ c - L
        return np.concatenate([r.real.ravel(), r.imag.ravel()])
    starts = [start] if start is not None else [
        [1.00225, sf_im, si, si_im] for sf_im in (2e-4, 8e-4) for si in (0.9975, 0.9979, 0.9983)
        for si_im in (1e-4, -1e-4)]
    if ficn is not None:
        starts = [x[:2] for x in starts[:2]] if start is None else [start[:2]]
    best = None
    for x0 in starts:
        sol = least_squares(res, x0, x_scale=1e-4, xtol=1e-15, ftol=1e-15)
        if best is None or sol.cost < best.cost:
            best = sol
    poles = np.array(pol(best.x))
    B, c = coefs(poles)
    return poles, c, np.abs(B @ c - L).max(axis=0)


def eval1(poles, c, s, deg=DEG1):
    s = float(s)
    ss = (1.0 - 1e-5, 1.0 + 1e-5) if abs(s - 1.0) < 1e-6 else (s,)       # K1: tilt-over pole at s = 1
    return np.mean([(_basis1(x, poles, deg) @ c)[0] for x in ss], axis=0)


class BandModels:
    """Love numbers of the viscous limit as functions of frequency, one model per order m; built from the
    solves on grid(m) at every delta (solve_viscous, cached)."""

    def __init__(self, opts, orders=(0, 1, 2), jobs=1, progress=True, slip_poles=None):
        """slip_poles: {'target': poles} of the slipping core in the window (fit1 to its solves on grid(1)).
        Given, the window model takes the damping (imaginary parts) of its poles from the slipping core: the
        anelastic damping that the viscous limit must reach as the Ekman damping goes to zero (the
        extrapolation of the Ekman damping, ~4e-4 cpsd at 500 m, misses it by ~1e-6 cpsd, which moves Im h0
        at psi1 by up to 1e-3)."""
        from dataclasses import replace
        self.opts, self.v = opts, settings(opts)
        self.slip_poles = slip_poles
        nh = getattr(opts, 'nonhydrostatic', None) is not None
        # the solver has K per layer (core K 72, solids lower) only for the hydrostatic state: a
        # non-hydrostatic table is the hydrostatic one plus the correction (non-hydrostatic minus hydrostatic)
        # computed with one K in every layer (CORR_K), at the same deltas (docs/plan_viscous_tables_20261120.md)
        base = replace(opts, nonhydrostatic=None) if nh else opts
        tasks = [(base, m, f, d) for m in orders for f in grid(m) for d in self.dl(m)]
        ctask = []
        if nh:
            for m in orders:
                vu = dict(self.opts.viscous or {}, K=CORR_K[m], uniform=True)
                for o in (replace(opts, viscous=vu), replace(base, viscous=vu)):
                    ctask += [(o, m, f, d) for f in corr_grid(m) for d in self.dl(m)]
        out = _run(tasks + ctask, jobs, progress)
        self.raw = {t[1:]: r[0] for t, r in zip(tasks, out)}
        if nh:
            self._correct(orders, {(t[0].nonhydrostatic is not None,) + t[1:]: r[0]
                                   for t, r in zip(ctask, out[len(tasks):])})
        out = out[:len(tasks)]
        self.keys = [k for k, x in out[0][0].items() if isinstance(x, complex)]
        self.models, self.diag = {}, {}
        for m in orders:
            self._build(m)

    def _correct(self, orders, corr):
        """raw += non-hydrostatic minus hydrostatic at CORR_K: on the window points directly (m 1), else
        interpolated in frequency (cubic spline; in log f for m 0) from corr_grid(m), per delta."""
        from scipy.interpolate import CubicSpline
        self.correction = {}
        for m in orders:
            cg = corr_grid(m)
            for d in self.dl(m):
                keys = [k for k, x in corr[(True, m, cg[0], d)].items() if isinstance(x, complex)]
                C = np.array([[corr[(True, m, f, d)][k] - corr[(False, m, f, d)][k] for k in keys] for f in cg])
                if m == 1:
                    cf = dict(zip(cg, C))
                    get = lambda f: cf[f]
                else:
                    sp = CubicSpline(np.log(cg) if m == 0 else np.array(cg), C, axis=0)
                    get = lambda f, sp=sp: sp(np.log(max(f, cg[0])) if m == 0 else f)
                for f in grid(m):
                    c = get(f)
                    r = dict(self.raw[(m, f, d)])
                    for k, x in zip(keys, c):
                        if k in r:
                            r[k] = r[k] + complex(x)
                    self.raw[(m, f, d)] = r
                    self.correction[(m, f, d)] = dict(zip(keys, c))

    def _limit(self, m, f):
        runs = [self.raw[(m, f, d)] for d in self.dl(m)]
        return {k: complex(lagrange0([r[k] for r in runs], self.dl(m))) for k in self.keys if k in runs[0]}, \
            max(r.get('misfit', 0.0) for r in runs)

    def _build(self, m):
        from scipy.interpolate import CubicSpline
        fs = grid(m)
        keys = [k for k in self.keys if k in self.raw[(m, fs[0], self.dl(m)[0])]]
        if m == 2:
            lims = [self._limit(m, f) for f in fs]
            Y = np.array([[l[0][k] for k in keys] for l in lims])
            loc = dict(LOCAL2)
            feat = sorted({round(fs[i], 6) for i in range(len(fs))
                           if not _local(np.array(fs), Y, fs[i], loc)[1].get(round(fs[i], 6), True)})
            self.models[2] = ('local', keys, (np.array(fs), Y, loc))
            self.diag[2] = dict(local=loc, features_cpd=feat, misfit=max(l[1] for l in lims))
            return
        if m == 0:
            lims = [self._limit(m, f) for f in fs]
            x = np.log(fs)
            Y = np.array([[l[0][k] for k in keys] for l in lims])
            spl = CubicSpline(x, Y, axis=0)
            self.models[m] = ('spline', keys, spl)
            self.diag[m] = dict(misfit=max(l[1] for l in lims))
            return
        s = np.array(fs) / SIDEREAL
        deltas = self.dl(1)
        sp = self.slip_poles
        P, C, R, start = [], [], [], None
        for d in deltas:
            L = np.array([[self.raw[(1, f, d)][k] for k in keys] for f in fs])
            poles, c, mx = fit1(s, L, deg=WIN_DEG, start=start)
            start = [poles[0].real, poles[0].imag, poles[1].real, poles[1].imag]
            P.append(poles), C.append(c), R.append(float(mx.max()))
        poles0, c0 = lagrange0(P, deltas), lagrange0(C, deltas)
        extrap = poles0.copy()
        if sp is not None:
            poles0 = np.array([p.real + 1j * q.imag for p, q in zip(poles0, sp['target'])])
        self.models[1] = ('window', keys, (poles0, c0))
        self.diag[1] = dict(window=list(WINDOW), fit_residual_per_delta=R,
                            poles_per_delta=[[[p.real, p.imag] for p in q] for q in P],
                            poles=[[p.real, p.imag] for p in poles0],
                            poles_extrapolated=[[p.real, p.imag] for p in extrap],
                            anchor=None if sp is None else dict(
                                damping='slipping core', slip_poles={k: [[p.real, p.imag] for p in v] for k, v in sp.items()}),
                            fcn_period_sd=float(1 / (poles0[0].real - 1)),
                            misfit=max(self.raw[(1, f, d)].get('misfit', 0.0) for f in fs for d in deltas))

    def dl(self, m):
        """The deltas of order m: deltas1 in the FCN window, deltas elsewhere."""
        return self.v['deltas1'] if m == 1 else self.v['deltas']

    @staticmethod
    def covers(m, f_cpd):
        """True where the tables take the viscous limit: everywhere for m 0 and 2, only inside WINDOW for m 1."""
        return m != 1 or WINDOW[0] - 1e-9 <= f_cpd / SIDEREAL <= WINDOW[1] + 1e-9

    def __call__(self, m, f_cpd):
        kind, keys, mod = self.models[m]
        if kind == 'spline':
            y = mod(np.log(max(f_cpd, GRID0[0])))
        elif kind == 'local':
            y = _local(mod[0], mod[1], f_cpd, mod[2])[0]
        else:
            if not self.covers(m, f_cpd):
                raise ValueError(f'viscous diurnal model only inside {WINDOW} cpsd (s = {f_cpd / SIDEREAL:.5f})')
            y = eval1(mod[0], mod[1], f_cpd / SIDEREAL, deg=WIN_DEG)
        out = {k: complex(v) for k, v in zip(keys, y)}
        out['misfit'] = float(self.diag[m]['misfit'])
        return out


def _local(s, Y, x, loc):
    """Robust local polynomial (tricube weights, half width loc['hw'] widened until enough points) of the
    rows Y (n, p) at s, evaluated at x; points whose residual exceeds loc['thr'] in any column are dropped
    and the fit repeated. Returns (value (p,), {s_i: kept} for the points used)."""
    hw, deg, thr = loc['hw'], loc['deg'], loc['thr']
    while np.count_nonzero(np.abs(s - x) <= hw) < 3 * (deg + 1):
        hw *= 1.25
    sel = np.flatnonzero(np.abs(s - x) <= hw)
    u = (s[sel] - x) / hw
    w = (1 - np.abs(u) ** 3) ** 3 + 1e-3
    B = np.stack([u ** k for k in range(deg + 1)], 1)
    keep = np.ones(len(sel), bool)
    for _ in range(10):
        sw = np.sqrt(w * keep)[:, None]
        c = np.linalg.lstsq(B * sw, Y[sel] * sw, rcond=None)[0]
        r = np.abs(B @ c - Y[sel]).max(1)
        new = r <= thr
        new[np.argsort(r)[:deg + 2]] = True              # never fewer than deg + 2 points
        if np.array_equal(new, keep):
            break
        keep = new
    return c[0], {round(float(a), 6): bool(k) for a, k in zip(s[sel], keep)}


def corr_grid(m):
    """Frequencies [cpd] of the non-hydrostatic correction for order m."""
    return [float(f) for f in (CORR_GRID0 if m == 0 else CORR_GRID2 if m == 2 else np.array(GRID1) * SIDEREAL)]


def _run(tasks, jobs, progress):
    """solve_viscous over tasks (opts, m, f, delta), in a spawn process pool when jobs > 1."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    msg = lambda j, r: print(f'viscous {j + 1}/{len(tasks)} m {tasks[j][1]} f {tasks[j][2]:.5f} delta {tasks[j][3]:g}'
                             f'{" K " + str(tasks[j][0].viscous.get("K")) if (tasks[j][0].viscous or {}).get("uniform") else ""}'
                             f'{" nh" if tasks[j][0].nonhydrostatic is not None else ""}: {r[1]["sec"]} s, '
                             f'{r[1]["gb"]} GB ({time.time() - t0:.0f} s)', flush=True)
    out = []
    if jobs > 1:
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            os.environ.setdefault(var, '1')
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
            for j, r in enumerate(ex.map(_task, tasks, chunksize=1)):
                out.append(r)
                if progress:
                    msg(j, r)
    else:
        for j, t in enumerate(tasks):
            out.append(_task(t))
            if progress:
                msg(j, out[-1])
    return out


def _task(args):
    opts, m, f, d = args
    return solve_viscous(opts, m, f, d)
