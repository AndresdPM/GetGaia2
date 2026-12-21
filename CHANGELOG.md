# Changelog

## Unreleased

* `catalogs_dr3/`: the member catalogs and run summaries of the systems of
  del Pino (2026), all from Gaia DR3 (see its README).
* The paper is cited as accepted (A&A, in press), and the calibration of Gaia
  DR4 as del Pino et al. (2026, arXiv:2612.13680). The help of the quality
  options gives the defaults of both releases, and that of
  `--no-quality-cut` says what it does: the stars above the threshold that
  fail the screening are flagged as members too, while the model is still
  fitted on the clean stars.
* **Corrected flux excess in Gaia DR4.** DR4 lists neither
  `phot_bp_rp_excess_factor` nor its corrected value C\*; the archive computes
  C\* with the function `gaia_phot_bp_rp_excess_factor_corr`. GetGaia now
  asks the archive for it with the rest of the columns
  (`GaiaRelease.computed_columns`; column `corrected_flux_excess_factor`,
  until now empty in DR4; `flux_excess_origin` tells where each value comes
  from). The polynomial behind that function is not published, and GetGaia
  has no copy of it: a source without a value from the archive has no C\*.
  The expected scatter
  (`releases.dr4_flux_excess_scatter`) is that of de Bruijne et al. (2026,
  Sect. 8.1) up to G = 19; beyond it, where the published relation falls short
  (1.4 times at G = 20, 3.8 times at G = 21), a cubic of G fitted to 426 538
  isolated stars of 28 sparse fields at |b| = 45 and 60 deg, constant beyond
  G = 21. The screening on C\* stays **off by default in DR4** and is
  switched on with `--flux-excess-sigma N` (`quality.flux_excess_sigma`).
  `--flux-excess-sigma 0` switches the screening off in any release.
* Fix: `--flux-excess-sigma` had no effect. The screening always used the
  limit of the release (3) instead of the thresholds of the run.

* **Colour-magnitude density with Gaia DR4.** A few faint DR4 sources have
  colour errors of hundreds of magnitudes (BP or RP fluxes compatible with
  zero). The kernel width of a class of stars is the rms of its members, so
  one such source gave the whole class of the faintest stars a kernel of
  thousands of pixels: none of them had any colour information, and every
  smoothing took tens of seconds, which was most of the run time of the DR4
  runs. The kernel width of a star is now capped at 1 mag
  (`cmd.MAX_KERNEL_WIDTH`). DR3 has a few such sources as well.
  **DR4 memberships of the faint stars change**: runs made
  before this fix should be repeated.
* `--reject-unreliable`: rejects the sources flagged `unreliable_astrometry` or
  `unreliable_g_photometry` in Gaia DR4 before the membership model. Off by
  default: both flags are warnings (see the DR4 entry below). It is an option of
  `PipelineConfig` (`reject_unreliable`), so it can be set from Python and is
  written to the `config` block of the summary; `examples/run_tiers.py` passes
  it to every run, and `examples/run_local_group.py` takes it after `--`.
* Logo: "GetGaia" with a superscript 2 instead of "GetGaia 2.0", so that it
  stands for every 2.x version.
* **Runs that took hours** on systems whose spatial profile the data do not
  constrain (found with Gaia DR4 on distant dwarf galaxies). Three changes,
  which apply to every release. They can change the profile that a run
  adopts, and with it part of the members: of 30 Gaia DR3 runs of
  del Pino (2026) repeated with them and with the cap on the colour kernels
  above, 17 give identical results and 13 change, with systemic proper
  motions within 1.3 statistical errors of the published ones (the largest
  change: Antlia II, which is then classified as contaminated). The catalogs
  of the paper (`catalogs_dr3/`) were made before these changes.
  * `SkyProfile.fit`: a profile that runs to its upper size bound has no
    optimum, and the simplex only stopped at its maximum number of iterations
    (about a minute per fit). The search now stops once the scale radius has
    stayed at the bound for 150 evaluations in a row; the profile is flagged
    `at_bound` as before.
  * `SkyProfile.fit`: a fit that starts from a previous solution (every step
    of the EM after the first) is limited to 500 simplex iterations instead
    of 4000. With few or weak members some directions of the profile are
    flat and the simplex used all its iterations at every step; the EM
    converges all the same with a partial maximisation.
  * Membership EM: with a fixed (literature or circular) shape the free
    profile was tried at every one of the up to 200 iterations, even when it
    was rejected every time or adopted and rejected in turn, which also kept
    the EM from converging. It is now given up after 20 rejections in a row
    or 3 adoptions followed by a rejection
    (`MembershipConfig.refit_max_rejections`, `refit_max_reversals`), and the
    fixed shape is kept.
* **Gaia DR4** (`--release dr4`), checked against the archive on the day of the
  release (2 December 2026) and calibrated on its data, as described in
  del Pino et al. (2026, arXiv:2612.13680). DR3 keeps its own corrections and
  thresholds.
  * Columns of `gaiadr4.gaia_source`: `astrometric_params` (copied to
    `astrometric_params_solved`), no `astrometric_excess_noise_sig`, no
    `phot_bp_rp_excess_factor` (recomputed from the fluxes), plus
    `astrometry_origin`, `unreliable_astrometry`, `tentative_parallax_bias`,
    `astrometric_gof_al` and other quality fields.
  * Parallax bias: `tentative_parallax_bias` of the catalogue, subtracted
    (Lindegren et al. 2026).
  * Screening: `astrometric_gof_al` <= 3 in place of RUWE and of the excess
    noise significance (Hernández et al. 2026), `ipd_gof_harmonic_amplitude`
    <= 2, at least 8 visibility periods. No flux-excess screening.
  * Error inflation measured with 2.4 million quasars of Gaia-CRF4: 1.057 for
    the proper motions and 1.050 for the parallaxes of the six-parameter
    solutions. A release can now give the parallaxes their own factors
    (`error_inflation_parallax_5p`, `error_inflation_parallax_6p`); the
    catalogue has the new column `error_inflation_parallax`.
  * Angular covariance and floors measured with the same quasars and with
    members of globular clusters, outside crowded regions: proper motions
    4.0 (muas/yr)^2 with a 13 deg scale plus 6.6 with 0.24 deg; parallaxes
    8.6 muas^2 with 5 deg plus 3.5 with 0.3 deg; floors of 5.4 muas/yr and
    3.5 muas per source.
  * Acceleration of the solar system (new `solar_acceleration` of a release;
    DR4: 5.83 muas/yr towards (268.5, -32.2) deg, Gaia Collaboration, Klioner
    et al. 2026). This apparent motion of every source is removed from the
    quasars before their systematics are interpolated to the system, and its
    value over the footprint of the system is part of the offset of the
    reference frame (`<q>_solar_acceleration` in the `quasars` block).
* `--login` keeps the archive session for the whole run. It used to cover only
  the download of the catalogue, so the quasars were still queried
  anonymously and could be rejected when the queue of the anonymous users was
  full ("maximum number of jobs allowed per user in the queue").
* The quasars of a field are downloaded in pages. Without `TOP` the archive
  cuts a synchronous query at 2000 rows without warning, so fields with more
  quasars than that were incomplete (a cached list of exactly 2000 quasars is
  downloaded again).

* **Output names made consistent and self-explanatory** (summary keys and
  catalogue columns; see `docs/manual/`). A measured quantity is
  `<quantity>_<what>`: `pmra_systemic`, `pmra_systemic_error_statistical`
  (was `pmra_systemic_error`), `pmra_systemic_error_systematic`,
  `pmra_systemic_error_total`, `pmra_intrinsic_dispersion` (was
  `pmra_dispersion`), for `pmra`, `pmdec`, `parallax` and `vlos`. The
  matrices carry the same words: `systemic_covariance_statistical`,
  `_systematic`, `_total` (were `systemic_cov_*`), in the order of the new
  `systemic_covariance_labels`; with velocities,
  `systemic_covariance_with_vlos_*` (were `*_4d`) plus the systematic one.
  Member statistics are `<quantity>_members_<statistic>` (`pmra_members_weighted_mean`
  was `pmra_wmean`; the velocity ones are now computed on `vlos`, not on
  the Gaia column alone) and `n_members_effective`. The profile keys are
  `profile_*` (were `sky_*`) and `preliminary_profile_*` in the `regions`
  block (`object_boundary_radius`, `preliminary_profile_source`, `n_passes`,
  `profile_light_in_annulus`). The finder is called `finder` everywhere
  (`--no-finder`, config `run_finder`, source value `finder`; the
  `pm_peak_radius` duplicate is gone), its block has
  `aperture_radius` and `pm_members_minus_finder[_sigma]`, and the
  `distance_estimate` block (`aperture_radius`, `n_in_aperture`,
  `parallax_excess`, `trgb_gmag`, `n_tip_stars`) is no longer duplicated
  inside it. Velocities: `vlos_systemic_error_statistical`,
  `vlos_intrinsic_dispersion[_error]`, `vlos_field_dispersion`,
  `n_vlos_fitted`, `n_vlos_members_expected`, `vlos_members_by_source`
  (the members without a velocity are `none`, not an empty key). Quasars:
  `<q>_offset_field[_error]`, `<q>_scatter_field`, `<q>_offset_local[_error]`,
  `<q>_offset_local_prior_error`, `offset_field_covariance`,
  `scatter_field_covariance`, `offset_local_covariance`, `covariance_labels`;
  the error budget they produce is reported at the top level only. Other
  keys: `archive_table`, `em_converged`, `em_iterations`,
  `n_field_in_aperture_expected`, `systematic_error_source`,
  `quasar_offset_subtracted`, `<q>_systemic_unconstrained`,
  `target.position_source`. With `--quasar-correct`, `<q>_systemic` is now
  the corrected value and `<q>_systemic_before_quasar_correction` keeps the
  other one. Catalogue columns: `separation` (was `r`),
  `membership_prob_<term>` and `log_likelihood_ratio_<term>` (were
  `prob_<term>`, `log_ratio_<term>`, with `vlos` for the velocity term);
  `vlos_source` is `none` instead of empty. `getgaia.upgrade_summary`,
  `getgaia.upgrade_catalogue` and `getgaia.load_summary` translate the
  files written before the renaming (November 2026); `reselect` and `rebudget` accept them.
* Machine-wide cap on concurrent archive queries: `getgaia.archive.archive_slot`
  holds one of `GETGAIA_ARCHIVE_SLOTS` lock-file slots (in
  `GETGAIA_ARCHIVE_SLOTS_DIR`, default a `getgaia-archive-slots` folder of the
  temporary directory) around every query, shared by all the `getgaia`
  processes of a batch. Unset, nothing changes.
* Batch drivers (`examples/run_local_group.py`, `examples/run_tiers.py`) sized
  to the machine through the new `examples/batch_resources.py`: one
  single-threaded run per physical core at most (`--jobs`), admitted by a
  memory-aware scheduler that estimates each cone from a previous batch
  (`--sizes-from`; 0.5 GB plus 3.5 GB per million sources) within
  `--memory-budget` (85 % of the memory by default), the largest systems first;
  `--archive-slots` (16) and `--release` options; `--cache-from` now creates the
  missing cache directories so that one tree serves every batch and release.
* List of Local Group systems (`examples/local_group_catalogue.py`): Leo
  Minor I and Virgo II (Cerny et al. 2023) and the two candidate dwarf
  galaxies found in UNIONS by Smith et al. (2026, arXiv:2611.34775), Boötes VI
  and Draco III. `examples/run_tiers.py` takes the tier 2 distance of a dwarf
  galaxy that the LVDB tables lack from that list.

## 2.0.0 (2026-10)

Complete rewrite of GetGaia as an installable package (`pip install -e .`,
command `getgaia`). The method and its validation are described in
[del Pino (2026, A&A, in press; arXiv:2611.07227)](https://arxiv.org/abs/2611.07227).

* Release registry (`getgaia.releases`) with Gaia DR3 fully configured and
  DR4 pre-registered (table `gaiadr4.gaia_source`, epoch J2017.5,
  calibration values pending). Every correction can be disabled.
* Membership model fitted by expectation maximisation combining extreme
  deconvolution in proper motion-parallax space (full covariance matrices,
  systematic floors), error-aware colour-magnitude densities with
  leave-one-out correction, and an elliptical exponential/Plummer profile.
* Downloads through the synchronous interface as `source_id` intervals of
  the HEALPix pixels covering the cone (`archive.healpix_pixels`,
  `plan_units`), paginated by `source_id`, concurrent and cached; anonymous
  access. The intervals keep the archive on its primary-key index: with
  proper-motion or parallax filters a plain cone search may abandon the
  positional index, and anonymous asynchronous jobs are aborted after 60 s
  of execution and truncated at 50 000 rows (archive release 3.15).
* Removed dependencies: `mgefit`, `vorbin`, `scikit-learn`, the DR2 RUWE
  tables, `multiprocessing` pools. Removed Gaia DR2/EDR3-only code paths
  (DR2 RUWE normalisation, EDR3 G-band correction, which DR3 already
  includes). The Voronoi sigma-clipping step was dropped: contaminants are
  handled by the mixture model.
* Full covariance matrix of the systemic motion (inverse Fisher
  information plus the quasar systematic covariance) in the summary; when
  the quasar analysis is not available the release's systematic floors are
  used instead (`systematics_source`).
* Optional measurement of the local astrometric systematics on Gaia-CRF3
  quasars. The quasars within `--quasar-radius` (3 deg) are interpolated
  to the footprint of the members with a Gaussian process whose prior is
  the angular covariance function of the release (`AngularCovariance`,
  Lindegren et al. 2021 for DR3): the posterior mean is the local offset
  of the reference frame and the posterior covariance the systematic term,
  which tends to the all-sky floor without nearby quasars; the offset is
  added in quadrature unless `--quasar-correct`. `--quasar-cone-only`
  keeps the earlier estimator (cone mean and deconvolved scatter).
  `pipeline.rebudget()` recomputes the budget of a finished run.
* Object/field regions from a preliminary elliptical profile fit of the
  proper-motion pre-selected stars: the field annulus follows the shape of
  the system. Per-term probability columns in the output catalogue.
* Literature-guided region fit: the literature shape (`--half-light-radius`,
  `--ellipticity`, `--position-angle`) is the starting point and the
  reference of the validation (size bound, target inside the fitted
  half-light ellipse, size within a factor of three); a failed fit is
  repeated with the centre fixed, then replaced by the literature shape, or
  by a 0.15 deg circle without literature; the summary records the
  `shape_source`. The contrast boundary is capped at 5 half-light radii.
  Without members the systemic motion is reported as NaN. The cone is
  enlarged until the control annulus holds `--min-annulus-stars` (500)
  clean stars, up to `--max-field-radius` (3 deg).
* Detection test: the members found within 2.5 half-light radii are
  compared with the number the model would select among the control-annulus
  stars placed in that aperture (full astrometric and CMD likelihood); the
  summary also gives the field stars expected above the threshold, i.e. the
  expected contamination of the member list. The spatial profile is refitted
  during the EM whenever at least 30 members are expected
  (`min_sky_members`). When the preliminary fit had failed, the
  probability-weighted refit is adopted if it passes the validation of the
  preliminary fit and keeps the half-light radius within a factor 1.5 of the
  literature one (`refit_max_size_ratio`), otherwise the fixed shape is kept;
  when the fitted profile leaves more than 2 per cent of its light in the
  control annulus and the boundary drawn from it moves by more than 10 per
  cent, the regions are redrawn from it and the model refitted
  (second pass; `--no-iterate-regions`, summary keys `passes`, `light_outside`); the summary records
  the origin of the final profile (`sky_source`).
* The finder returns up to five candidates (`regions.proper_motion_candidates`); with a
  distance, candidates faster than `--max-velocity` (1000 km/s) or with an incompatible
  parallax are rejected, and on a terminal the user chooses among the rest. The thresholds
  of the finder and of the detection test are options (`--finder-threshold`,
  `--detection-threshold`, 3 sigma each); the automatic 2-sigma second attempt is gone.
  The summary records `detected` and `result_class` (M / F / N). With a distance, the
  velocity bound is applied again to the systemic proper motion of the final membership
  (summary `velocity_exceeded`), and in blind mode a membership without a finder candidate
  is not reported as a detection: in both cases the model has followed a population that
  is not the target.
* The cone is enlarged (up to `--max-field-radius`) when the object boundary drawn from the
  preliminary profile fit exceeds `--max-object-fraction` of the cone radius (0.5), so that
  an extended system (Fornax, Sextans) keeps a proper control annulus.
* Without a literature line-of-sight velocity, the object velocity component starts from
  the stars of the object region that share the proper-motion guess, with a broad initial
  dispersion (a tight start at the field velocity excluded fast clusters outright).
* The finder-level measurement (proper motion with errors, parallax, significance,
  half-excess radius, distance) is reported in the summary (`finder`) next to the
  member-based one, with a warning when they disagree (`finder_consistent`).
* `regions.estimate_distance`: distance from the data (significant parallax at the
  proper-motion peak, or the onset of the giant-branch luminosity function as the TRGB) for
  runs without a proper-motion guess, used to cap the dispersion (summary `distance_estimate`).
* `--lock-dispersion CAP`: optional two-stage fit (tight cap, then released) from a peak.
* `--blind` (`PipelineConfig.blind`): position only; growing search radius
  (`blind_max_search_radius`); summary key `blind`. The batch driver takes `--blind` too,
  and `examples/run_tiers.py` runs a batch through the quality tiers (position only, plus the
  literature distance, plus the literature proper motion, dedicated runs) and writes
  `tiers.csv` with the first tier that recovers each system.
* On a terminal, the code asks for a proper-motion guess when Simbad lists none
  (`--no-ask`, `PipelineConfig.ask_pm`); `Target.pm_source` and the summary key
  `pm_guess_source` record where the guess came from.
* The distance of a known system comes from Simbad when the user gives none (median of the
  `mesdistance` measurements, `Target.distance_kpc`, `distance_source`, `distance_n`) and
  enables the dispersion cap and the velocity bound in the default mode; not in blind mode.
  The Simbad query falls back to the Harvard mirror on the last attempt.
* `--pm-fallback PMRA PMDEC` (`PipelineConfig.pm_fallback`): a proper-motion guess used
  only when Simbad gives none; the Local Group driver passes the LVDB proper motion.
* Without a proper-motion guess the EM starts from the densest excess of the inner
  region over the field in proper-motion space, with each star spread by its own
  error, over a growing aperture (`regions.proper_motion_peak`; `--no-pm-peak`;
  summary keys `pm_guess`, `pm_guess_source`, `pm_peak_radius`); the radius that
  holds half of the excess is a size guess used to validate the preliminary
  profile and as the fallback shape (`shape_source` / `sky_source` "pm-peak").
* `--max-fit-stars` (300 000): in denser cones the control annulus is
  subsampled for the fit and the remaining stars are evaluated afterwards.
* `getgaia.reselect` re-applies a membership threshold to a saved catalogue
  (member count, expected contamination, mean motion) without refitting.
* Probabilities are evaluated for every star with astrometry; the quality
  screening only decides which stars train the model and (by default)
  which ones are flagged as members. Thresholds configurable from the CLI.
* `AngularCovariance` in the release registry (DR3: Lindegren et al. 2021a
  large-scale terms plus a 0.25 deg small-scale term, V_mu(0) = 550
  (muas/yr)^2, V_plx(0) = 700 muas^2); `--quasar-radius` defaults to 3 deg;
  `--quasar-cone-only` keeps the cone estimator. The quasar block of the
  summary reports the local offset, its error, the prior floor over the
  footprint and the chi-square of the residuals; `quasar_offset_applied`
  records whether the offset was subtracted.
* `pipeline.rebudget(run_dir)` recomputes the error budget of a finished
  run with the quasar field (no refit); the previous budget is kept under
  `error_budget_previous`. `examples/run_local_group.py` collects the
  quasar columns (`n_quasars`, `quasar_offset_*`, `quasar_chi2`,
  `systematics_source`).
* `tests/synthetic.py`: `make_catalogue(max_gmag=...)`.
* `--no-sky` no longer confines the object to the object region: without
  the spatial term the object density is uniform over the cone and members
  may lie anywhere (extended structures); the regions only define the
  control field.
* Test suite on synthetic data plus network tests (Simbad, archive, Fornax).
* Line-of-sight velocities in the membership model (`getgaia.rv`): the
  Gaia RVS velocities and, with `--rv-catalog`, an external catalogue
  matched by `source_id` or by position (`--rv-match-radius`, `--rv-epoch`)
  enter as a velocity term for the stars that have one (object: systemic
  velocity and deconvolved dispersion; field: broad Gaussian from the reflex
  solar motion, refined on the control-annulus stars). Stars without a
  velocity are unaffected. The summary reports `vlos_systemic`, its
  statistical, systematic and total errors, the intrinsic dispersion with its
  statistical error (`vlos_dispersion_error`, from the Fisher information of
  the variance) and the joint 4x4 covariance matrices (`systemic_cov_*_4d`).
