# Changelog of earth-tides

## 1.1.4 (in preparation, 2026-12-26)

**Ocean loading time series.** New program `otide` and module `earthtides.otide`, a successor of the IERS program HARDISP:
displacement or gravity from amplitudes and phase lags in a BLQ or JSON file (for example of otl.teromovigo.com), with the Tamura
(1987) potential and an admittance interpolated in frequency. M3 and the non-linear tides (M4, MS4, MN4, M6, ...) of a JSON file
are included, with their 18.6-year modulation; `--no-nonlinear` leaves the non-linear ones out. `--catalog hardisp` uses the 342 waves of HARDISP and
reproduces its output to 0.001 mm.

**Body tide of gravity.** `etide.gravity()` and `etide --gravity`: Tamura waves with the gravimetric factors of
Dehant et al. (1999), or a rigid Earth.

**Manual.** New tutorial section on ocean loading and gravity, the program `otide`, and the formulas in the appendix.
The manual stays version 1.1.

**Speed.** `etide.displacement()` sums the waves as one matrix product per block of epochs: about three times faster with all
waves, the same result to 1e-12.

**Unchanged.** The Love numbers, their tables, the solver and the scripts of the paper are those of 1.1.3.

## 1.1.3 (2026-11-22, with the manual version 1.1)

**Reproduction package.** New jobs in `paper_scripts/run_all.py` for the scripts behind the numbers added to
the paper since 1.1.2: quick `wahr1981_to_iers`, `l1_published`, `ddw_offset_candidates`, `table_resonance`
(Table S2, poles and residues), `surface_vs_geoid`; full `load_sensitivity` (the stress effect for other load
shells); heavy, with stored results, `viscous_s1_diurnal` (Q1, O1, OO1 of Table S1), `mhb_style_comparison`,
`viscous_form_spread`, `viscous_delta_triplet`, `viscous_delta_dependence` (Fig. S7) and the spherical-shell
sweep `sweep_K72_sphere`. `make_table_recommended.py` and `make_table_anelastic.py` read
`results/viscous_s1_diurnal.json`, now shipped.

**Packaging.** `sympy` added to the `test` extra (two tests need it). The manual (version 1.1) gains the
stored tables of the viscous core, the `resonance` metadata and the convention of k; its JSON examples are
regenerated with 1.1.3.

**The resonance in the table metadata.** Next to the FCN the stored values follow a two-pole resonance with the
anelastic damping of the mantle only. Its poles and residues are stored in
`metadata['viscous']['bands']['1']['resonance']`, and `love.resonance_with_pole(value, f_cpd, table, key,
damping=...)` replaces the damping, for example by the observed one of the FCN.

**k at the equatorial radius.** With `norm = "equatorial"` (the default) k now compares the induced and the
tidal potential at the equatorial radius, as the IERS Conventions do (Chapter 6, eq. 6.6), like h and l
already did; before, k referred to the mean radius. Every k of the stored tables is 1.66e-3 smaller
(factor (a / a_e)^5); `norm = "mean"` gives the old values. Solves cached by `earthtides.viscous` before this
change are converted when read.

**The stored tables now use the viscous core.** The four stored tables (`love_PREM.json`,
`love_PREM_allwaves.json` and their hydrostatic versions) used the inviscid (slipping) core, as the median
over four core resolutions. At a few waves (M2 in the non-hydrostatic tables, waves near 1.93, 1.86 and
1.82 cycles per day) this median sat on a pseudo-mode of the inviscid core. The tables are now hybrid:

* the viscous core in the limit of vanishing Ekman layers (`core = "viscous"`, layers of 1000, 750 and
  500 m, core K 72, extrapolated to zero thickness) in the long-period band, the semidiurnal band and the
  diurnal band within 0.98-1.02 cycles per sidereal day (there with layers of 750, 500 and 350 m) (the FCN, tilt-over and FICN resonances, fitted
  per thickness with two poles; the damping of the poles is that of the slipping core, the anelastic
  damping the limit reaches when the Ekman damping goes to zero);
* the slipping core, as before, in the rest of the diurnal band, for degrees 3 and 4 and the permanent tide.

Changes against 1.1.2 (besides k, see above): M2 h(2) by -2.8e-5 (non-hydrostatic tables, where the old
median sat on a pseudo-mode; 1.9e-6 hydrostatic), K1 h(0) by +6e-6, psi1 h(0) by -1.6e-4 (both states),
long-period waves by less than 1e-6 (hydrostatic) and 7e-6 (non-hydrostatic). The non-hydrostatic tables are the hydrostatic
viscous limit plus the non-hydrostatic correction: in the long-period and semidiurnal bands computed with
the viscous core and one K in every layer (the solver does not combine K per layer with a non-hydrostatic
state; converged to 1e-6), in the FCN window that of the slipping core at each wave (the one-K viscous
correction scatters there by up to 1e-4). New set-up files: `tools/stored_tables/love_PREM_viscous.toml` and
`love_PREM_hydrostatic_viscous.toml`. A few small semidiurnal waves inside narrow inertial-mode features of
the viscous core (near 1.80 and 1.88 cycles per day) are uncertain by about 1e-5.

## 1.1.2 (2026-11, with the manual version 1.1)

**Fix: PREM inner-core Q_mu.** `data/PREM.dat` and `PREMs.dat` gave the inner core Q_mu = 86.4; PREM
(Dziewonski & Anderson 1981, Table I) has 84.6. The four stored tables (`love_PREM.json`,
`love_PREM_allwaves.json` and their hydrostatic versions) are recomputed with the corrected model. Their
values change by less than 2e-7 for 99 per cent of the waves; a few waves next to a pseudo-mode of the
inviscid core (near 0.748 and 1.93 cycles per day), where the median over the core resolutions moves, by up
to 5e-6. A new quick job, `check_prem_table1`, compares every layer of `PREM.dat` and `PREMs.dat`
with Table I of PREM.

The reproduction package follows the current version of the paper:

* New quick job `displacement_scale`: the Love-number differences of the comparison tables as station
  displacement in millimetres (the error budget, Table 2 of the paper).
* New quick jobs for the error budget and the supplement of the current version: `figure_same_period`
  and `stress_same_period` (level against first-order figure, and the deviatoric stress, at the same FCN
  period), `viscous_limit_uncertainty` (the limit delta -> 0), `wall_fields_un_check` and
  `wall_pressure_check` (the bumped wall of Hough's Earth), `fcn_share_level` and
  `fcn_share_level_slipterm` (resonant shares on the level figure), `tables_viscous_fo` and
  `table_nonhydro_love_fo` (first-order-figure versions of the tables). Tables S3 and S7 are now written
  by scripts (`table_ddw`, `table_slipshare`) from stored results. One new heavy job:
  `fcn_extrapolation_fo` (FCN resonance at delta -> 0 on the first-order figure, core K 12).
* Fig. 4 (core sweep) shows h(0) over h(2).
* `paper_scripts/README.md` lists the jobs under the section, figure and table numbers of the current
  version of the paper.

## 1.1.1 (2026-11, with the manual version 1.1)

**Changed default: the stored Love-number tables.** `data/love_PREM.json` and `love_PREM_allwaves.json`
(`etide --love prem`, `prem-allwaves`) now hold the recommended values of the paper: anelastic PREM on the
level figure, made non-hydrostatic (excess J2 of Chambat et al. 2010, elastic support) so that the free core
nutation lies at the observed 431.4 sidereal days instead of the 459 of hydrostatic PREM. This changes h0 by
2.9e-3 at K1, 0.12 at psi1 and up to 0.25 at the small lines closest to the free core nutation;
outside 0.99-1.02 cycles per day by at most 2.5e-4. The set-up file is
`tools/stored_tables/love_PREM.toml`. The hydrostatic tables of 1.1.0 remain as `love_PREM_hydrostatic.json`
and `love_PREM_allwaves_hydrostatic.json` (`--love prem-hydrostatic`, `prem-allwaves-hydrostatic`).
`earthtides-love` itself still computes the hydrostatic Earth unless its set-up file has a
`[nonhydrostatic]` table. `etide` still defaults to the IERS Conventions.

The reproduction package of the paper is completed:

* The scripts of the heavy runs of the viscous core that the Supplementary Material quotes
  (`converge_resolution.py`, `share_vs_delta.py`, `strat_share_test.py`, `wall_fields.py`) are shipped with
  their stored results and provenance records; they are not rerun by `run_all.py` (core degree 48 to 96).
* Five new quick jobs: `table4_spread` (Table S13 against the core resolution and the linear solver),
  `ef_vs_cmb_fcn` (the free core nutation follows the excess dynamical ellipticity of the core, not the
  flattening of its boundary), `mathews1995_factor2` (the defining equation of Mathews et al. 1995a against
  the Conventions for m = 0, 1, 2, and their l(1) against ours), `table_recommended` (Table S1, the
  recommended Love numbers, an excerpt of the stored table) and `widmer_qm1_test` (the anelastic comparison
  with the shear Q of Widmer et al. 1991, as used by the Conventions).
* The anelastic comparison (Table S5) has its imaginary parts in a second table (Table S6).
* The paper scripts and examples use the exact frequencies of psi1 and phi1 (1.005475688 and 1.008213728
  cycles per day) instead of rounded ones; at psi1, 1e-7 cycles per day moves h0 by 1e-4.
* Windows: the paper scripts no longer need the POSIX module `resource`; a solver test allows for
  platform round-off.
* CI: the paper reproduction runs once, on macOS.

## 1.1.0 (2026-11, with the manual version 1.1)

The release that goes with the paper "Body tides of a flattened, rotating, non-hydrostatic Earth:
a transparent numerical model" (Bos, in preparation for Physics of the Earth and Planetary Interiors).

**Changed default: the level figure.** The flattened Earth is now built from surfaces that are level
surfaces of its own reference potential (`figure='level'`, `geometry.figure(model, 'level')`), to all
orders in the flattening, instead of the first-order (Clairaut) map of 1.0. The free core nutation of
hydrostatic PREM moves from 457.3 to 456.2 sidereal days (elastic), angular momentum balances to 5e-9 of
the tidal torque instead of 8e-4, and away from the resonance the Love numbers change by at most 3e-5
(h0 at O1 in the anelastic table; 4.8e-3 at psi1, where the resonance moves).
The stored tables (`love_PREM.json`, `love_PREM_allwaves.json`) are recomputed with it. The first-order
figure remains an option (`--figure first-order`, `figure='first-order'`), for comparison with
first-order theories.

**New**

* A viscous liquid core with no-slip boundaries, Ekman sub-layers with their own Chebyshev nodes, and the
  limit of vanishing viscosity: the forced response of an inviscid core inside a shell with an inner core
  is ill-posed, the viscous limit is the reference.
* The slip condition of a fluid core at a boundary that is not a level surface (pressure term of the
  normal traction; `slip_nonlevel`, on by default).
* A non-hydrostatic Earth (`earthtides.nonhydro`; `[nonhydrostatic]` table of the set-up file): zonal
  mantle loads supported elastically or by instantaneous viscous flow, fitted to targets (excess J2,
  flattening of the core-mantle boundary or the surface, excess dynamical ellipticity of the core), with
  the deviatoric stress of the support and the slip terms of the non-level boundaries in the tidal
  equations.
* Robust Love-number tables: `earthtides-love` solves every wave with N = 16, 20, 24 and 30 in the liquid
  core and takes the median of each parameter (`--core-median`, `core_median`; `--single-core` for one
  solve). An inviscid core puts pseudo-modes on some waves at any resolution, on different waves at each;
  the median rejects them, and `core_spread` in every entry records the deviation. The stored tables are
  made this way.
* `love.Options(t0=...)`, `earthtides-love --t0`: the reference period of the Earth model's moduli (1 s for PREM; 200 s
  reproduces the dispersion assumed for the anelastic values of the IERS Conventions).
* The scalar equations of Smith (1974), first order in the flattening (`earthtides.smith1974`), with the
  corrected sign of the radial rho_2 term of his eq. (5.26).
* Solvers for large angular resolution: dense layer blocks, banded coupling between degrees
  (`band=`), a direct layer-by-layer solver (`linear_solver='layers'`) and a pressure unknown in the
  fluid for thin Ekman layers.
* `paper_scripts/run_all.py`: the jobs of the PEPI paper (`--paper v3`, default), per-job environments,
  `--report-only` for platforms other than the reference machine.
* Examples ex7 (the non-hydrostatic Earth), ex8 (towards the viscous limit) and ex9 (level against
  first-order figure).

**Fixed**

* `etide` now applies h', l' and the zonal l(1) of a Love table (1.0 used them only from the IERS
  model), so a table of `earthtides-love` and the IERS model are treated alike.
* A liquid layer is a true fluid only when its shear modulus is exactly zero (1.0: |mu| < 1 Pa, which
  turned a very weakly viscous core into an inviscid one).
* Static runs (weak-solid core, rigid-rotation constraints) solve the border system by an equilibrated
  Schur complement and route rotation regions to SuperLU; the result is the same, the conditioning better.

**Faster, with less memory**

* Sparse assembly, dense layer blocks and a block-tridiagonal LAPACK solver with iterative refinement
  (a K8/N44 solve about 4 s on a laptop, was 15 s); per-layer K and N (`--resolution FILE`,
  `--fluidcore_N`, `--fluidcore_K`).

## 1.0.0 (2026-10-10)

First release: Love numbers of a rotating, flattened (first-order figure), layered, anelastic,
self-gravitating Earth with an inviscid liquid core; `etide`, `earthtides-love`, `earthtides-examples`;
examples ex1-ex5 and the manual version 1.0.
