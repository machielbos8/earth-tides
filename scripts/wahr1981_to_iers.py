# -*- coding: utf-8 -*-
#
# Paper-1 check: Wahr (1981b) surface-displacement scalars for 1066A converted
# to the IERS form.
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
# 7/10/2026 Machiel Bos
#===============================================================================
"""Paper-1 check: Wahr (1981b) surface-displacement scalars for 1066A converted to the IERS form.

Wahr (1981b, GJR astr. Soc. 64, 677), eq. (4.9f), for a degree-2 order-m tide (H = 1):
    s = h0 [1 + y P2(cos th)] Y2 e_r
      + l0 { [1 + z P2] d_th Y2 + l+ d_th Y4 + w+ (m / sin th) Y3 } e_th
      + i l0 { (m / sin th) ([1 + z P2] Y2 + l+ Y4) + w+ d_th Y3 } e_phi
with Y_l^m = (-1)^m sqrt((2l+1)(l-m)!/(4 pi (l+m)!)) P_l^m(cos th) e^{i m phi} (eq. 2.4; P without
the Condon-Shortley phase, so Y = N * scipy lpmv), body tide in the surface frame (no net rigid
rotation of the mean surface, his eq. 4.3). Table 5 (neutral 1066A):
    O1: h0 0.603, y 0.001, l0 0.0841, z 0.014, l+ -0.002, w+ 0.0
    M2: h0 0.609, y 0.001, l0 0.0852, z 0.014, l+ -0.001, w+ 0.001
z, l+, w+ are given to 3 decimals, so the derived latitude terms are uncertain by ~0.5e-3 x l0.
The field is mapped onto our solver's convention (fields Re[(A, B, -iC) e^{i(wt + m lam)}],
north = -u_th, east = u_lam = C = -(phi bracket)), scaled so that Wahr's Y2^m equals our ybar2^m,
and fitted with exactly the IERS (TN36) basis of earthtides.iers (geocentric latitude):
l0, l2, l1 (and l' for m = 1). A Monte Carlo over the rounding of z, l+, w+ gives the uncertainty.
Usage: python scripts/wahr1981_to_iers.py  ->  results/wahr1981_to_iers.txt
"""
import numpy as np
from math import factorial
from scipy.special import lpmv

from earthtides.solver import ybar

TABLE5 = {'O1': (1, dict(h0=0.603, y=0.001, l0=0.0841, z=0.014, lp=-0.002, wp=0.0)),
          'M2': (2, dict(h0=0.609, y=0.001, l0=0.0852, z=0.014, lp=-0.001, wp=0.001))}
OURS = {'O1': 'surface frame: l0 0.08305, l2 0.00009, l1 0.00048, lp +0.00005; mantle frame lp -0.00030',
        'M2': 'l0 0.08361, l2 0.00009, l1 0.00099'}
DDW = {'O1': 'l0 0.08298, l2 0.00008, l1 0.00070, lp +0.00020', 'M2': 'l0 0.08359, l2 0.00008, l1 0.00100'}
IERS = {'O1': 'l1 0.0012, lp -0.0002 (elastic part)', 'M2': 'l1 0.0024'}
th = np.linspace(0.03, np.pi - 0.03, 600)
x = np.cos(th)
P2 = 0.5 * (3 * x**2 - 1)
dth = 1e-6


def Y(l, m, t):
    N = np.sqrt((2 * l + 1) * factorial(l - m) / (4 * np.pi * factorial(l + m)))
    return N * lpmv(m, l, np.cos(t))


def dY(l, m, t):
    return (Y(l, m, t + dth) - Y(l, m, t - dth)) / (2 * dth)


def wahr_field(m, p):
    s = np.sin(th)
    ur = p['h0'] * (1 + p['y'] * P2) * Y(2, m, th)
    ut = p['l0'] * ((1 + p['z'] * P2) * dY(2, m, th) + p['lp'] * dY(4, m, th) + p['wp'] * m / s * Y(3, m, th))
    phib = p['l0'] * (m / s * ((1 + p['z'] * P2) * Y(2, m, th) + p['lp'] * Y(4, m, th)) + p['wp'] * dY(3, m, th))
    c = np.median(ybar(2, m, th, 0)[0] / Y(2, m, th))       # Wahr's Y2^m -> our ybar2^m
    return c * ur, c * ut, -c * phib


def iers_fit_fields(m, ur, ut, up):
    """The fit of earthtides.iers.iers_fit, applied to given surface fields."""
    north, east = -ut, up
    phi = np.pi / 2 - th
    sp, cp = np.sin(phi), np.cos(phi)
    P2l = 0.5 * (3 * sp**2 - 1)
    YI = {1: 3 * sp * cp, 2: 3 * cp**2}[m]
    C = np.median(ybar(2, m, th, 0)[0] / YI)
    pr, *_ = np.linalg.lstsq(np.column_stack([C * YI, C * P2l * YI]), ur, rcond=None)
    if m == 1:
        c1 = np.sqrt(24 * np.pi / 5)
        cn = [3 * C * np.cos(2 * phi), 3 * C * P2l * np.cos(2 * phi), -3 * C * sp**2, C * c1 + 0 * th]
        ce = [-3 * C * sp, -3 * C * P2l * sp, 3 * C * sp * np.cos(2 * phi), C * c1 * sp]
        names = ['l0', 'l2', 'l1', 'lp']
    else:
        cn = [-6 * C * sp * cp, -6 * C * P2l * sp * cp, -6 * C * sp * cp]
        ce = [-6 * C * cp, -6 * C * P2l * cp, -6 * C * sp**2 * cp]
        names = ['l0', 'l2', 'l1']
    A = np.vstack([np.column_stack(cn), np.column_stack(ce)])
    b = np.concatenate([north, east])
    pt, *_ = np.linalg.lstsq(A, b, rcond=None)
    out = dict(h0=pr[0], h2=pr[1], **dict(zip(names, pt)))
    out['misfit'] = np.abs(A @ pt - b).max() / np.abs(b).max()
    return out


lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


rng = np.random.default_rng(1981)
out('Wahr (1981b) Table 5 (neutral 1066A) displacement scalars in the IERS (TN36) form, surface frame')
for tide, (m, p) in TABLE5.items():
    f = iers_fit_fields(m, *wahr_field(m, p))
    keys = ['h0', 'h2', 'l0', 'l2', 'l1'] + (['lp'] if m == 1 else [])
    out(f'{tide}: ' + '  '.join(f'{k} {f[k]:+.5f}' for k in keys) + f'   (relative misfit {f["misfit"]:.1e})')
    mc = []
    for _ in range(2000):
        q = dict(p)
        for k in ('z', 'lp', 'wp'):
            q[k] = p[k] + rng.uniform(-0.0005, 0.0005)
        g = iers_fit_fields(m, *wahr_field(m, q))
        mc.append([g[k] for k in keys])
    sd = np.array(mc).std(0)
    out('     rounding sd: ' + '  '.join(f'{k} {v:.5f}' for k, v in zip(keys, sd)))
    out(f'     ours (PREM): {OURS[tide]}')
    out(f'     DDW (PREM):  {DDW[tide]}')
    out(f'     IERS:        {IERS[tide]}')


# --- our PREM solution on Wahr's footing: displacement on the mean sphere r0 = a ------------------
# R(s, th) = s (1 - 2/3 e(s) P2): the surface s = a lies at R = a + delta, delta = -2/3 e a P2.
# u(r0, th) = u(a, th) - delta / R_s * d_s u(a, th)   (first order in the flattening)
import sys
sys.path.insert(0, 'scripts')
from earthtides.model import EarthModel
from earthtides.geometry import ClairautGeometry
from earthtides.solver import TidalSolver, cheb_basis
from earthtides.iers import iers_fit

OMEGA_EARTH = 7.292115e-5
md = EarthModel('data/PREM.dat')
geo = ClairautGeometry(md)
FR = {'O1': 0.92700, 'M2': 2 * 0.9661368}


def fields_from(S, vals):
    m = S.m
    ur = sum(vals[('U', n)] * ybar(n, m, th, 0)[0] for n in S.deg)
    ut, up = 0 * th, 0 * th
    for n in S.degV:
        y1 = ybar(n, m, th, 1)[1]
        ys = m * ybar(n, m, th, 0, over_sin=True)[0] if m else 0 * th
        ut, up = ut + vals[('V', n)] * y1, up - vals[('V', n)] * ys
    for n in S.degW:
        y1 = ybar(n, m, th, 1)[1]
        ys = m * ybar(n, m, th, 0, over_sin=True)[0] if m else 0 * th
        ut, up = ut - vals[('W', n)] * ys, up + vals[('W', n)] * y1
    return ur, ut, up


out('')
out('Our PREM solution (surface frame) refitted on Wahr\'s footing (mean sphere r0 = a) and as computed:')
for tide, (m, _) in TABLE5.items():
    S = TidalSolver(md, geo, m=m, K=4, N=24, omega_f=0.0, coriolis=OMEGA_EARTH, omega_t=FR[tide] * OMEGA_EARTH,
                    omega_rot=OMEGA_EARTH, wahr_frame=(m != 2), dyn_fluid=True, consistent_reference=True,
                    frame='surface')
    S.solve()
    i, N, nb = md.n_layers - 1, S.N, S.nfld * S.N
    Tp, T1, _ = cheb_basis(np.array([1.0]), N)
    sc = 2.0 / (md.r1[i] - md.r0[i])
    vals, dvals = {}, {}
    for j, fld in enumerate(S.fields):
        c = S.coef[i * nb + j * N: i * nb + (j + 1) * N]
        vals[fld], dvals[fld] = float(c @ Tp[:, 0]), float(c @ T1[:, 0] * sc)
    a = md.a
    e, de, _ = geo.eps(i, np.array([a]))
    P2c = 0.5 * (3 * np.cos(th)**2 - 1)
    delta = -2.0 / 3.0 * e[0] * a * P2c
    Rs = 1 - 2.0 / 3.0 * (e[0] + a * de[0]) * P2c
    f0 = fields_from(S, vals)
    f1 = fields_from(S, dvals)
    shifted = [u - delta / Rs * du for u, du in zip(f0, f1)]
    norm = (a * (1 + e[0] / 3.0))**4 / a**3
    res = {}
    for label, (ur, ut, up) in (('mean sphere', shifted), ('surface', f0)):
        if m == 1:
            ut, up = S._remove_rigid_rotation(th, ut, up)
        res[label] = iers_fit_fields(m, ur / norm, ut / norm, up / norm)
    keys = ['h0', 'h2', 'l0', 'l2', 'l1'] + (['lp'] if m == 1 else [])
    for label, f in res.items():
        out(f'{tide} ours, {label:11s}: ' + '  '.join(f'{k} {f[k]:+.5f}' for k in keys))
    chk = iers_fit(S, geo)
    out(f'{tide} check (iers_fit, surface): ' + '  '.join(f'{k} {chk[k].real:+.5f}' for k in keys))

# (2026-11-21: a last block that fitted our fields with Wahr's own basis is removed: its fit was not normalized,
#  h0 came out as ~4e6, and nothing used it.)
from provenance import Run
with Run("Wahr (1981b) Table 5 converted to the IERS definitions; our PREM solution on Wahr's footing",
         inputs=['data/PREM.dat']) as run:
    run.write_text('results/wahr1981_to_iers.txt', '\n'.join(lines) + '\n')
