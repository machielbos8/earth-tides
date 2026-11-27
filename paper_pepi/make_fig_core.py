# -*- coding: utf-8 -*-
#
# Figures of paper 1 on the fluid core: inviscid spikes vs viscous core, and the Ekman sub-layers.
#
# This file is part of earth-tides 1.0.
#
# earth-tides is distributed under a source-available license.
# It may be used free of charge for academic, research, and other
# non-commercial purposes.
# Commercial use is not permitted under this license and requires a
# separate agreement with TeroMovigo - Earth Innovation Lda.
# The complete license terms are provided in the LICENSE file.
#
# 18/10/2026 Machiel Bos
#===============================================================================
"""Fluid-core figures of paper 1 (PEPI), from saved results. Run from the project root:

    .venv/bin/python paper_pepi/make_fig_core.py

fig_core_sweep  h(0) - 0.6 (a, b) and h(2) (c, d) of elastic hydrostatic PREM across the semidiurnal and diurnal bands, inviscid core
                (core K 8, 16, 24) and viscous core (delta = 1 km, core K 96, banded coupling 12; 2026-11-03,
                was delta 4 km K 24): mantle and inner core K 6 / N 24, core N 30, step 0.0005 cpsd
                (results/convergence_viscous_coreK*_N30_d0_s0.0005.txt, ..._coreK96_N30_d1_s0.0005_b12.txt;
                scripts/convergence_viscous_coreK.py)
fig_core_ekman  (a) Chebyshev nodes below the CMB: one outer-core layer, with the 40 km sub-layer, with
                the 40 km and 5 delta sub-layers (EarthModel.viscous_core); (b) the Ekman layer at psi1,
                solver against the local Ekman solution (results/ekman_profile.npz)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import figure_choice as fc          # EARTHTIDES_FIGURE=level: the sweeps of the level figure (suffix _level)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG = ROOT / 'paper_pepi' / 'figures'
RES = ROOT / 'results'
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED = '#0b0b0b', '#8a8984'
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'lines.linewidth': 1.4,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'legend.frameon': False, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif', 'savefig.dpi': 300})
W1COL, W2COL = 3.5, 7.2
STYLES = ['-', '--', ':']


DELTA_SWEEP = 1         # [km] delta of the viscous curves (core-K sweeps at 1, 2 and 4 km in results/)
CORE_K = (8, 16, 24)    # core K of the inviscid curves; mantle and inner core K 6 / N 24, core N 30
STEP = 0.0005          # [cpsd] frequency step of the fine sweeps (P1 v2)
CORE_K_VISC = (96,)     # viscous: K 96 only (K 72 within 5e-8 in h2 at delta 1 km, invisible here)
GAP = 0.004            # [cpsd] off-scale values closer than this share one label
BAND_VISC = 12          # banded angular coupling of the K 96 sweep (TidalSolver(band=12))


LIMIT_DELTAS = (1, 0.75, 0.5)   # [km] quadratic extrapolation to delta -> 0, as for the stored tables


def limit_curve(vis):
    """The limit delta -> 0 of the K 96 viscous core in the O1 window: the delta = 1 km sweep and the window sweeps
    at 0.75 and 0.5 km (scripts/convergence_viscous_coreK.py ... --window 0.90 0.95, cupra 2026-11-26), Lagrange
    through the three deltas at each frequency (weights 3, -8, 6). Rows m, sigma, ..., h0, h2 as the sweeps."""
    files = [Path(fc.tagged(RES / f'convergence_viscous_coreK96_N30_d{d:g}_s{STEP}_b{BAND_VISC}_w0.9-0.95.txt'))
             for d in LIMIT_DELTAS[1:]]
    if not all(f.exists() for f in files):
        print('limit curve: window sweeps not (yet) in results/, skipped')
        return None
    rows = [vis[(vis[:, 0] == 1) & (vis[:, 1] >= 0.9 - 1e-9) & (vis[:, 1] <= 0.95 + 1e-9)]]
    rows += [np.genfromtxt(f, skip_header=1, usecols=range(9)) for f in files]
    key = lambda r: (int(r[0]), round(r[1], 6))
    tabs = [{key(r): r for r in R if not np.isnan(r[4])} for R in rows]
    common = sorted(set(tabs[0]) & set(tabs[1]) & set(tabs[2]))
    w = np.array([3.0, -8.0, 6.0])          # Lagrange to 0 through 1, 0.75, 0.5 km
    out = np.array([[*k, *(w @ np.array([tabs[i][k][4:6] for i in range(3)]))] for k in common])
    print(f'limit curve: {len(out)} frequencies')
    v1 = {k: r for k, r in tabs[0].items()}
    for lo, hi in ((0.900, 0.915), (0.915, 0.950)):   # quoted in the caption of Fig. 4 (2026-11-27)
        sel = [r for r in out if lo - 1e-9 <= r[1] < hi - 1e-9 or (hi == 0.95 and abs(r[1] - hi) < 1e-9)]
        d = np.array([[abs(r[2] - v1[(1, round(r[1], 6))][4]), abs(r[3] - v1[(1, round(r[1], 6))][5])] for r in sel])
        print(f'  {lo:.3f}-{hi:.3f} cpsd: max |limit - delta 1 km|: h0 {d[:, 0].max():.1e}, h2 {d[:, 1].max():.1e}')
    return out                               # columns m, sigma, h0, h2


def sweep():
    # inviscid and viscous core at the same per-layer resolution (Machiel: compare like with like)
    def load(d, Ks, band=None):   # the fine frequency step (0.0005 cpsd) where it exists, else the 0.0025 grid
        b = f'_b{band}' if band else ''
        f = lambda K: next(q for q in (Path(fc.tagged(RES / f'convergence_viscous_coreK{K}_N30_d{d}_s{STEP}{b}.txt')),
                                       Path(fc.tagged(RES / f'convergence_viscous_coreK{K}_N30_d{d}{b}.txt'))) if q.exists())
        return np.vstack([np.genfromtxt(f(K), skip_header=1, usecols=range(9)) for K in Ks])
    inv, vis = load(0, CORE_K), load(DELTA_SWEEP, CORE_K_VISC, BAND_VISC)
    lim0 = limit_curve(vis)          # the limit delta -> 0 in the O1 window (2026-11-26; None if not computed)
    # 2026-11-18 (Machiel): h(0) - 0.6 above h(2): the spikes have the same absolute size in both; h(2) only
    # looks so variable because it is a small number. h(0) axis = viscous range + 25 % (at O1 the FCN slope).
    fig, axs = plt.subplots(2, 2, figsize=(W2COL, 4.8), sharex='col')
    for j, (m, tide, ft) in enumerate(((2, 'M$_2$', 1.92700), (1, 'O$_1$', 0.92700))):
        v = vis[vis[:, 0] == m]
        for i, (col, off, ylab) in enumerate(((4, 0.6, r'$h^{(0)}-0.6$ ($10^{-4}$)'),
                                              (5, 0.0, r'$h^{(2)}$ ($10^{-4}$)'))):
            ax = axs[i, j]
            if col == 5:
                lim = (-5.6, -4.3)
            else:
                y = (v[:, col] - off) * 1e4
                span = max(y.max() - y.min(), 1.3)
                lim = (y.min() - 0.25 * span, y.max() + 0.25 * span)
            offs = []
            for d, Ks, c, lw, lab in ((inv, CORE_K, C2, 0.8, 'inviscid'), (vis, CORE_K_VISC, C1, 1.6, 'viscous')):
                for st, K in zip(STYLES, Ks):
                    s = d[(d[:, 0] == m) & (d[:, 2] == K) & (d[:, 3] == 30) & (d[:, 1] < 2.4)]
                    s = s[np.argsort(s[:, 1])]
                    y = (s[:, col] - off) * 1e4
                    ax.plot(s[:, 1], y, ls=st, color=c, lw=lw, label=f'{lab}, core $K$={K}')
                    o = (y < lim[0]) | (y > lim[1])
                    offs += [(x, yy, c) for x, yy in zip(s[o, 1], y[o])]
            # off-scale values: one label per cluster (points closer than GAP, pooled over the curves), the most
            # extreme value, kept inside the axes (2026-11-15: labels overlapped and ran outside the panel)
            x0, x1 = ax.get_xlim()
            for top in (False, True):
                pts, groups = sorted(p for p in offs if (p[1] > lim[1]) == top), []
                for p in pts:
                    if groups and p[0] - groups[-1][-1][0] < GAP:
                        groups[-1].append(p)
                    else:
                        groups.append([p])
                for g in groups:
                    x, y, c = max(g, key=lambda q: abs(q[1]))
                    right = x > x0 + 0.85 * (x1 - x0)
                    ax.annotate(f'{y:.1f}', (x, lim[1] if top else lim[0]),
                                xytext=(-3 if right else 3, -4 if top else 4), textcoords='offset points',
                                ha='right' if right else 'left', va='top' if top else 'bottom', fontsize=6,
                                color=c, annotation_clip=True)
            if lim0 is not None and m == 1:     # the limit delta -> 0 (what the tables give)
                c0 = 2 if col == 4 else 3
                ax.plot(lim0[:, 1], (lim0[:, c0] - off) * 1e4, '-', color=C3, lw=0.9,
                        label=r'viscous, $\delta\to0$')
            ax.axvline(ft, color=MUTED, lw=0.6, ls=':')
            ax.text(ft, lim[0] + 0.05 * (lim[1] - lim[0]), ' ' + tide, va='bottom', ha='left', fontsize=7,
                    color=MUTED)
            ax.set_ylim(*lim)
            ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel('frequency (cycles per sidereal day)')
    axs[0, 0].set_title('(a) $h^{(0)}$ around M$_2$, $m=2$', loc='left', fontsize=8)
    axs[0, 1].set_title('(b) $h^{(0)}$ around O$_1$, $m=1$', loc='left', fontsize=8)
    axs[1, 0].set_title('(c) $h^{(2)}$ around M$_2$, $m=2$', loc='left', fontsize=8)
    axs[1, 1].set_title('(d) $h^{(2)}$ around O$_1$, $m=1$', loc='left', fontsize=8)
    axs[1, 1].legend(fontsize=6, loc='upper right', ncol=1, borderaxespad=0.8)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_core_sweep.pdf')


def ekman():
    from earthtides.model import EarthModel
    md = EarthModel(str(ROOT / 'data' / 'PREM.dat'))
    oc = [i for i in range(md.n_layers) if abs(md.mu[i](0.5 * (md.r0[i] + md.r1[i]))) < 1.0][0]
    cmb, N, delta = md.r1[oc], 30, 1.0e3
    xk = np.cos(np.pi * np.arange(N) / (N - 1))

    def nodes(r0, r1):
        return cmb - (r0 + (xk + 1) / 2 * (r1 - r0))
    sets = [nodes(md.r0[oc], cmb),
            np.concatenate([nodes(md.r0[oc], cmb - 40e3), nodes(cmb - 40e3, cmb)]),
            np.concatenate([nodes(md.r0[oc], cmb - 40e3), nodes(cmb - 40e3, cmb - 5 * delta),
                            nodes(cmb - 5 * delta, cmb)])]
    fig, axs = plt.subplots(1, 2, figsize=(W2COL, 3.0), gridspec_kw=dict(width_ratios=[1, 1.6]))
    ax = axs[0]
    for x, z in enumerate(sets):
        z = z[z > 0] / 1e3
        ax.plot(np.full_like(z, x), z, '_', ms=10, mew=1.0, color=C1)
    for d, lab in ((delta, r'$\delta$'), (5 * delta, r'5$\delta$'), (40e3, '40 km')):
        ax.axhline(d / 1e3, color=MUTED, lw=0.6, ls=':')
        ax.text(2.5, d / 1e3, lab, va='center', fontsize=7, color=MUTED)
    ax.set_yscale('log')
    ax.set_ylim(2300, 0.01)
    ax.set_xlim(-0.5, 3.3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['one layer', '+40 km', '+40 km\n+5$\\delta$'])
    ax.set_ylabel('depth below the CMB (km)')
    ax.set_title('(a) Chebyshev nodes, $N=30$ per layer', loc='left', fontsize=8)

    ax = axs[1]
    p = np.load(RES / 'ekman_profile.npz')
    z = p['z'] / p['delta']
    iq = int(p['iq'])
    for k, col in ((1, C1), (2, C3)):
        q, a = p['qm'][:, k], p['am'][k]
        Q = q[iq]
        lab = f"{np.degrees(p['th'][k]):.0f}$^\\circ$"
        ax.plot(z, (q / Q).real, '-', color=col, label=f'Re, colatitude {lab}')
        ax.plot(z, (q / Q).imag, '--', color=col, label=f'Im, colatitude {lab}')
        ax.plot(z, (a / Q).real, '-', color=INK, lw=0.5)
        ax.plot(z, (a / Q).imag, '--', color=INK, lw=0.5)
    nz = p['nodes'] / p['delta']
    ax.plot(nz[nz < 12], np.full((nz < 12).sum(), -0.25), '|', color=MUTED, ms=5)
    ax.set_xlim(0, 12)
    ax.set_xlabel(r'depth below the CMB / $\delta$')
    ax.set_ylabel('flow relative to the mantle / interior value')
    ax.set_title(r'(b) Ekman layer at $\psi_1$, $\delta$ = 1 km', loc='left', fontsize=8)
    ax.plot([], [], color=INK, lw=0.5, label='Ekman solution')
    ax.legend(fontsize=6, loc='center right', bbox_to_anchor=(1.0, 0.62))   # clear of the Im curves near 0
    fig.tight_layout()
    fig.savefig(FIG / 'fig_core_ekman.pdf')


if __name__ == '__main__':
    sweep()
    if (RES / 'ekman_profile.npz').exists():
        ekman()
