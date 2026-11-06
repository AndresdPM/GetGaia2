# GetGaia 2.0

GetGaia downloads Gaia data around a stellar system (dwarf galaxy, globular
cluster, ...) and selects its member stars with a probabilistic model that
uses the full astrometric covariance matrix, the photometric uncertainties
and the spatial distribution of the system. It returns per-star membership
probabilities, the systemic proper motion and parallax with uncertainties,
the structural parameters of the system, and diagnostic figures.

Version 2.0 is a complete rewrite of the original
[GetGaia](https://github.com/AndresdPM/GetGaia) used in
[del Pino et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021ApJ...908..244D/abstract)
and [Martínez-García et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021arXiv210400662M/abstract).

## What is new in 2.0

* **Gaia DR3 and DR4 ready.** Everything release-specific (table name,
  reference epoch, systematic floors, angular covariance of the reference
  frame, error inflation, flux-excess calibration, parallax zero point,
  quality thresholds, quasar table) lives in one registry
  (`getgaia/releases.py`). DR4 is pre-registered with the table
  name and epoch of the draft data model; its calibration values are left
  empty and the corresponding steps are skipped with a warning until the DR4
  papers are published. Each correction can also be switched off from the
  command line.
* **Membership by extreme deconvolution.** The proper motions and parallax
  of every star enter with their own covariance matrix built from the Gaia
  errors and correlation coefficients (plus optional systematic floors). The
  object is a Gaussian with free mean and intrinsic dispersion; the field is
  a Gaussian mixture. Both are deconvolved from the measurement errors
  (Bovy, Hogg & Roweis 2011).
* **Photometric uncertainties in the CMD term.** The colour-magnitude
  densities of object and field are non-parametric kernel estimates whose
  kernel is, for each star, its own photometric error (plus a smoothing
  floor). The likelihood of every star is the density convolved with the
  star's own error, with a leave-one-out correction.
* **Spatial term.** An elliptical exponential (or Plummer) profile fitted
  jointly with the rest of the model replaces the previous multi-Gaussian
  expansion (no `mgefit` dependency). Members are allowed anywhere in the
  downloaded region.
* **All three terms are fitted together by expectation maximisation**, so
  the output probability is a proper posterior rather than a sequence of
  cuts.
* **Systematic errors measured in each field.** The Gaia-CRF3 quasars
  within 3 deg of the system are interpolated to the footprint of the
  members with a Gaussian process whose prior is the angular covariance
  function of the reference frame: the result is the local offset of the
  frame and the systematic covariance of the systemic motion, reported in
  full (statistical, systematic and total 3x3 matrices).
* **A detection test and a contamination estimate** that do not rely on
  the probabilities being calibrated: the members found around the system
  are compared with what the model would select among the control-field
  stars placed at the same position.
* **Archive-aware downloads.** The cone is covered with HEALPix pixels
  (one quick query) and downloaded as `source_id` intervals through the
  synchronous interface, in pages ordered by `source_id`. The intervals
  keep the archive on its primary-key index, so a page of 20 000 rows
  returns in a few seconds, whereas a filtered cone search through the
  asynchronous interface may take minutes and is aborted at the 60 s
  execution limit of anonymous jobs (and truncated at 50 000 rows).
  Intervals are fetched concurrently and cached, and interrupted runs
  resume. No login is required.
* **Clean, documented, tested code** with a Python API, a command line
  interface, and no dependencies beyond the standard scientific stack
  (`numpy`, `scipy`, `pandas`, `matplotlib`, `astropy`, `astroquery`). The
  DR3 parallax zero point needs the optional `gaiadr3-zeropoint` package.
* The interactive refinement (probability slider and CMD lasso) is still
  available with `--interactive`.

## Installation

```bash
git clone https://github.com/AndresdPM/GetGaia2.git
cd GetGaia2
pip install -e .[dr3]        # the [dr3] extra installs gaiadr3-zeropoint
```

Python 3.10 or later is required.

## Usage

### Command line

```bash
getgaia --name "Fornax dSph"
getgaia --name "NGC 5466" --quasars                     # with the quasar-based systematics
getgaia --name "Hercules" --quasars --threshold 0.9 --distance 132 --half-light-radius 0.094 --ellipticity 0.69 --position-angle 107
getgaia --name "Sculptor dSph" --release dr4          # once DR4 is available
getgaia --name "MyObject" --no-simbad --ra 40.0 --dec -34.4 --pmra 0.38 --pmdec -0.36
getgaia --help
```

The object is resolved with Simbad (coordinates, proper motion, size);
every value can be overridden. By default the search radius is twice the
angular diameter listed in Simbad and the downloaded cone has three times
the search radius. The results go to `./<name>/`:

| File | Content |
| --- | --- |
| `<name>_catalogue.csv` | every downloaded star with the corrected quantities, quality flags, tangent-plane and elliptical coordinates, the probability of each term (`prob_astrometry`, `prob_cmd`, `prob_sky`), the total `membership_prob`, the `member` flag and the log-likelihood ratios of each term |
| `<name>_members.csv` | the members only |
| `<name>_summary.json` | target, configuration, systemic proper motion and parallax (model value, error-weighted mean, mean, median) with their statistical, systematic and total covariance matrices, detection significance and expected contamination, structural parameters, quasar analysis |
| `<name>_quasars.csv` | the corrected and screened Gaia-CRF3 quasars of the field (with `--quasars`) |

The catalogue also carries `vlos`, `vlos_error` and `vlos_source` (`gaia`, `external` or `combined`) for the stars with a line-of-sight velocity, and `log_ratio_rv`/`prob_rv` for the velocity term.
| `<name>_selection.png` | CMD, proper-motion plane and sky positions of members and non-members |
| `<name>_diagnostics.png` | probability histogram, parallax and proper motion versus magnitude, EM convergence |
| `<name>_raw.csv`, `cache/` | the raw download and its slices (reused on the next run) |
| `<name>_query.adql`, `<name>.log` | the ADQL query and the log |

Useful options: `--quasars` (local systematics from the quasars of the
field, see below), `--distance D` (kpc; caps the intrinsic dispersion at
`--sigma-v-max`, 30 km/s by default), `--half-light-radius`,
`--ellipticity` and `--position-angle` (literature shape, degrees),
`--no-sky` (no spatial term: positions carry no information and members
may lie anywhere in the cone, e.g. to look for extended structures),
`--no-cmd`, `--no-parallax`, `--field-components N`,
`--no-systematics` or `--pm-systematic X`, `--threshold P` (0.5 by
default; 0.9 for the automatic runs on known systems), `--max-gmag G`,
`--pm-halfwidth W` (size of the proper-motion box sent to the archive),
`--interactive`.

### Object and field regions

The downloaded cone is split into an *object region* and a *field annulus*
that follows the shape of the system, so that elongated galaxies do not
leak members into the control field:

1. Stars within `--pm-tolerance` (default 1 mas/yr, plus 3 sigma) of the
   systemic proper motion are pre-selected.
2. An elliptical profile plus a uniform background is fitted to their
   positions (expectation maximisation).
3. The object region is the ellipse where the profile exceeds
   `--annulus-contrast` (default 10 %) times the field density; the rest of
   the cone is the field annulus. `--annulus-inner R` fixes the semi-major
   axis of the boundary instead. The boundary is drawn as a dashed ellipse
   in the selection figure and reported in the summary.

In very dense fields (more than `--max-fit-stars`, 300 000 by default,
screened stars in the cone) the control annulus is randomly subsampled for
the fit; the object region is always kept whole, the areas are scaled
accordingly, and the stars left out are evaluated afterwards like the
unclean ones, so the output catalogue is complete.

When a literature shape is given (`--half-light-radius`, `--ellipticity`
and `--position-angle`, degrees), it is the starting point of the
preliminary fit and the reference of its validation. The fit fails when
the profile reaches its size bound, when the target falls outside the
fitted half-light ellipse or farther than the literature half-light radius
from the fitted centre, or when the fitted size differs from the literature
one by more than a factor of three (fields with strong density gradients,
e.g. near the Magellanic Clouds or M31, pull the free fit away). A failed
fit is repeated with the centre fixed on the target; if that fails too, the
literature shape is used as it is. Without a literature shape the fallback
is a circle of 0.15 deg. The summary records which was used
(`shape_source`: `fit`, `fixed-centre`, `literature` or `circle`). During
the membership fit the profile is refitted at every EM step with the
membership probabilities as weights whenever at least 30 members are
expected (`min_sky_members`), also when the preliminary fit had been
replaced: the probability-weighted fit is much better conditioned, so the
free profile is tried again and adopted while it passes the same
validation and, with a literature shape, keeps its half-light radius within
a factor `refit_max_size_ratio` (1.5) of the literature one; otherwise the
fixed shape is kept. The summary records the
origin of the final profile (`sky_source`: `fit`, `em-fit`, or the fixed
shape). The regions themselves are drawn from the preliminary profile; if the
profile fitted by the membership model leaves more than 2 per cent of its light
in the control annulus and the boundary drawn from it moves by more than
10 per cent, the regions are redrawn from that profile (a boundary
given with `--annulus-inner` stays a lower bound) and the model is refitted
(`--no-iterate-regions` disables this second pass; the summary records
`passes` and `light_outside`). The
boundary from the contrast rule is capped at 5 half-light radii (an
exponential profile holds 99 per cent of its light within 4), so that the
object region does not fill with field stars.

Two layers of measurement. A run that found the system itself reports,
besides the systemic motion of the members, the finder-level measurement
made before any star was assigned (summary key `finder`): the candidates
in proper-motion space (local maxima of the excess above
`--finder-threshold`, 3 sigma by default, up to five), each with its proper
motion and error (excess-weighted, error-weighted iterative mean),
parallax, significance, half-excess radius and number of stars, and which
one was used. With a distance (`--distance`), the candidates whose proper
motion implies a tangential velocity above `--max-velocity` (1000 km/s)
at that distance, allowing for their errors, or whose parallax is
incompatible with it, are rejected; on a terminal the user is asked to
choose among the remaining ones, the strongest being the default. When the
members' motion differs from the finder's by more than three sigma and
0.1 mas/yr the run warns that the membership may be contaminated
(`finder_consistent`). The summary classifies the result (`result_class`):
M, members isolated (detected at `--detection-threshold`, 3 sigma by
default, and consistent with the finder when one ran; the contamination
is reported separately); F, only the finder-level measurement; N, nothing.

`--blind` runs from the position alone: Simbad (or `--ra/--dec`) gives the
coordinates and nothing else, no guess of any kind is accepted, the
proper motion, parallax and size come from the proper-motion excess, the
search radius grows from 0.5 to 1 deg while no excess is found or the
excess extends to the search radius, and if nothing is detected at the
3 sigma level of the excess the run is repeated from the best excess above
2 sigma (`pm_guess_source` "pm-peak-2sigma"). The batch driver has the same
switch for a blind run of the whole sample.

Simbad is the only database the code queries: the coordinates, the
proper motion (when listed) and the angular size of the target come from
it, and `--pmra/--pmdec` override them. When Simbad lists no proper motion
and the run is on a terminal, the code asks for a guess (for example from
McConnachie & Venn 2020, Battaglia et al. 2022 or the Local Volume
Database); pressing Enter lets it search for the system itself, and
`--no-ask` silences the question (batch runs are never asked). The summary
records where the guess came from (`pm_guess_source`: simbad, user,
prompt, fallback, pm-peak, or none).

`--pm-fallback PMRA PMDEC` gives a proper-motion guess that is used only
when Simbad lists none (the batch driver passes the LVDB value this way, so
that a compiled proper motion is never ignored while the Simbad one keeps
precedence; the summary records `pm_guess_source` "fallback").

Without a proper-motion guess (no Simbad value and none supplied), the
code first locates the system in proper-motion space: the stars within a
growing aperture (a tenth of the search radius to the whole of it) are
spread on a map of the proper-motion plane, each by its own error (plus a
0.35 mas/yr floor), the map of the stars beyond the search radius is
subtracted, scaled by the areas, and the densest excess in units of its
Poisson error gives the proper-motion and parallax guess; the radius that
holds half of that excess is a size guess that replaces the literature
shape in the validation of the preliminary profile and in the fallback
(`--no-pm-peak` disables this; the summary records `pm_guess`,
`pm_guess_source` and `pm_peak_radius`). The significance of the excess is
a ranking statistic, not a detection: the field-based detection test
decides afterwards. Hercules (32 members among 63 000 sources) is
recovered from its coordinates alone this way.

This happens even with `--no-sky`, because the regions define the control
field; in that case the object density is uniform over the whole cone, so
the spatial term carries no information and members may lie anywhere in
the field. With the sky term the preliminary profile is the starting point
of the profile fitted jointly with the membership.

A control annulus with too few stars cannot constrain the field model
(the object component then absorbs the field, which happened for the
tiny, nearby Ursa Major III in a cone of 92 stars). The cone is therefore
enlarged, and downloaded again, until the annulus holds
`--min-annulus-stars` clean stars (500 by default), up to
`--max-field-radius` (3 deg); an explicit `--field-radius` disables this. The cone is also enlarged, up to the same limit, when the object boundary drawn from the
preliminary profile fit exceeds `--max-object-fraction` of the cone radius (0.5 by default), so that an
extended system does not leave only a thin ring for the control annulus.

When no star passes the threshold, the systemic proper motion and
parallax are reported as NaN (the object component then sits on its prior
and is not a measurement; its value is kept under `*_systemic_model`), and
the selection figure draws its marker in grey.

### Covariance of the systemic motion

The systemic proper motion and parallax come with their full covariance
matrix: the statistical part is the inverse Fisher information of the
object mean, which inherits the correlations of the individual Gaia
astrometric solutions, and the systematic part comes from the quasars of
the field (see below). The summary stores
`systemic_cov_statistical`, `systemic_cov_systematic` and
`systemic_cov_total` (3x3 for pmra, pmdec, parallax), so that the
correlation between the two PM components can be propagated into orbit
integrations instead of being ignored.

### Detection test and purity estimate

The summary reports a detection significance that does not rely on the
EM assignment being right. The members found within 2.5 half-light radii
of the profile (or the whole object region if smaller) are compared with
the number of members the model *would* select among the stars of the
control annulus, had they been placed in that aperture (same astrometric
and CMD likelihoods, spatial ratio of the aperture, scaled by the area
ratio). The excess in units of its Poisson error is `detection_significance`;
`n_field_members_expected` is the number of annulus stars that would pass
the membership threshold, i.e. the expected contamination of the member
list, estimated from the field itself rather than from the probabilities.
A significance below 3 triggers a warning: the members are then not
reliable, typically because the system is embedded in a population that
shares its proper motion (Carina II in the LMC halo, the Sagittarius
clusters) or has no stars above the Gaia limit.

### Systematic errors from background quasars

With `--quasars`, GetGaia downloads the Gaia-CRF3 quasars within
`--quasar-radius` (3 deg by default, never less than the field radius;
`gaiadr3.qso_candidates` with `gaia_crf_source`), applies the same
corrections and quality cuts as to the stars, clips the outliers with a
one-component extreme deconvolution, and interpolates their astrometry to
the footprint of the members with a Gaussian process whose prior is the
angular covariance function of the release (`AngularCovariance` in the
registry; for DR3 the large-scale terms of Lindegren et al. 2021 plus a
0.25-deg small-scale term that brings the zero-separation values to the
measured 550 (muas/yr)^2 and 700 muas^2). Since quasars have no true
motion, the posterior mean is the local offset of the reference frame at
the system, and the posterior covariance is the systematic uncertainty that
the quasars leave: with a thousand quasars the offset is measured to about
0.01 mas/yr, and without quasars near the system the posterior tends to the
all-sky floor. The small-scale scatter is not measured locally (a few
hundred faint quasars cannot constrain a 0.02 mas/yr term) but taken from
the prior. If the quasar residuals exceed their errors (reduced chi-square
above one), the errors are scaled up before the final solution.

The summary then contains, as full matrices, `systemic_cov_statistical`,
`systemic_cov_systematic` and `systemic_cov_total`, the per-axis
`*_systemic_error_systematic` and `*_systemic_error_total`, and under
`quasars` the local offsets (`*_local_offset`, `*_local_offset_error`),
the prior floor over the footprint (`*_prior_floor`), the cone mean and
scatter of the one-component fit, the number of quasars and the
chi-square. Unless `--quasar-correct` is given (the offset is then
subtracted and the result reported as `*_systemic_corrected`), the offset
is added in quadrature to the systematic covariance, so that the quoted
total error covers the expected squared error of the uncorrected value.
`--quasar-cone-only` reverts to the quasars of the cone alone, with their
mean and deconvolved scatter as the systematic term; `--quasar-floors`
uses that scatter as the systematic floors of the membership model. The
quasar table name, purity condition and angular covariance are release
attributes (empty for DR4 until its tables and validation are published;
without an angular covariance the cone estimator is used).
`getgaia.pipeline.rebudget(run_dir)` recomputes the budget of a finished
run with the quasar field, without repeating the fit.

### Line-of-sight velocities

Radial velocities enter the model for the stars that have one: the Gaia
RVS velocities that come with the download (bright stars only) and, with
`--rv-catalog FILE`, an external catalogue (CSV, FITS or VOTable) matched
to the Gaia sources by `source_id` or, without an id column, by position
within `--rv-match-radius` (1 arcsec; the Gaia positions are propagated to
`--rv-epoch` when given). Column names are set with `--rv-columns
ra,dec,id,rv,err`; stars with both a Gaia and an external velocity are
combined by inverse variance (`--rv-prefer combine|external|gaia`), and
`--rv-systematic` adds the zero-point uncertainty of the catalogue (km/s)
in quadrature. The object is a Gaussian in velocity (systemic velocity and
intrinsic dispersion, deconvolved from the errors, capped by
`--sigma-v-max`); the field is a broad Gaussian centred on the reflex of
the solar motion along the line of sight (100 km/s wide, refined on the
Gaia RVS stars of the control annulus when there are at least 30), never
fitted on the object region, where an external catalogue is usually
targeted at likely members. Only the value of a velocity is used, never
its presence, and stars without one are evaluated exactly as before, so a
run without velocities is unchanged. The summary reports `vlos_systemic`
with its statistical, systematic and total errors, `vlos_dispersion` with its statistical error `vlos_dispersion_error`, the
number of velocities used and their sources, and the joint 4x4 covariance
matrices `systemic_cov_statistical_4d` and `systemic_cov_total_4d` (PM,
parallax, velocity; block diagonal, since the velocity term factorises
from the astrometry). `--no-rv` disables the term.

### Quality screening and membership

The model is fitted on the stars that pass the quality screening (RUWE,
`ipd_gof_harmonic_amplitude`, `visibility_periods_used`,
`astrometric_excess_noise_sig`, corrected flux excess factor C*), but the
membership probability is evaluated for **every** star with astrometry and
stored in `membership_prob`. By default a star is flagged as `member` only
if it passes the screening as well; in crowded systems many faint members
fail the excess-noise or C* cuts, so check the orange points in the
selection figure and the `clean`, `clean_astrometry` and `clean_photometry`
columns. The member list can be re-selected at another threshold without
refitting, from the saved catalogue:

```python
import pandas as pd
from getgaia import reselect
catalogue = pd.read_csv("Fornax_dSph_catalogue.csv")
selection = reselect(catalogue, 0.9)      # member mask, n_members, expected contaminants, mean motion
```

Use `--no-quality-cut` to flag every star above the threshold, or
relax individual thresholds with `--max-ruwe`, `--max-excess-noise-sig`,
`--max-ipd-amplitude`, `--min-visibility-periods` and `--flux-excess-sigma`.
The `log_ratio_astrometry`, `log_ratio_cmd` and `log_ratio_sky` columns
give the log-likelihood ratio (object over field) of each term, which
tells why a star was accepted or rejected.

### Python

```python
from getgaia import PipelineConfig, MembershipConfig, run

config = PipelineConfig(name="Fornax dSph", max_gmag=20.5,
                        membership=MembershipConfig(field_components=3, use_sky=True))
result = run(config)
print(result.summary["pmra_systemic"], result.summary["pmdec_systemic"])
members = result.members                     # pandas DataFrame
```

The membership model can also be used on any table with the required
columns (`x`, `y`, `pmra`, `pmdec`, `parallax`, their errors, the three
correlation coefficients, `gmag`, `bp_rp` and their errors):

```python
from getgaia.membership import MembershipModel, MembershipConfig
from getgaia.regions import Regions, define_regions
regions = define_regions(table, field_radius=2.5, pm_guess=(0.38, -0.36))   # or Regions.circular(1.0, 2.5)
result = MembershipModel(MembershipConfig()).fit(table, regions, pm_guess=(0.38, -0.36))
result.probability, result.object_mean, result.object_mean_error, result.sky.to_dict()
```

## The membership model

For every star `i` with astrometric vector `a_i` (pmra, pmdec, parallax),
covariance `S_i`, CMD position `c_i` and sky position `r_i`, the posterior
membership probability is

```
P_i = N_obj f_obj(r_i) N(a_i | mu, V + S_i) K_obj(c_i)
      / [ N_obj f_obj(r_i) N(a_i | mu, V + S_i) K_obj(c_i) + N_field / A  sum_k alpha_k N(a_i | mu_k, V_k + S_i) K_field(c_i) ]
```

where `f_obj` is the normalised spatial profile, `A` the area of the
region, `K` the error-aware CMD densities and `N_obj = sum_i P_i`. All
parameters (`mu`, `V`, the field mixture, the profile, the densities) are
updated from the current probabilities until convergence. The statistical
uncertainty of the systemic motion is the inverse Fisher information
`[sum_i P_i (V + S_i)^-1]^-1`.

## Adding or updating a Gaia release

```python
from getgaia.releases import DR4, AngularCovariance, register_release, Systematics

dr4 = DR4.with_changes(
    systematics=Systematics(pmra=0.02, pmdec=0.02, parallax=0.01, gmag=0.002, bp_rp=0.02),
    # angular covariance V(theta) = sum a_k exp(-theta/theta_k): (amplitude [(mas/yr)^2 or mas^2], scale [deg])
    angular_covariance=AngularCovariance(pm=((150e-6, 12.0), (120e-6, 0.25)), parallax=((70e-6, 16.0), (250e-6, 0.25))),
    error_inflation_5p=1.0, error_inflation_6p=1.1,
    flux_excess_correction=my_cstar_function,      # f(bp_rp, excess_factor) -> C*
    flux_excess_scatter=my_sigma_function,         # f(gmag) -> sigma_C*
    parallax_zero_point=my_zero_point,             # f(table) -> zero point [mas]
)
register_release(dr4, overwrite=True)
```

## Tests

```bash
pytest                 # offline tests on synthetic data
pytest -m network      # Simbad, a small archive download and a full Fornax run
```

## Citing

If you use GetGaia please cite
[del Pino et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021ApJ...908..244D/abstract) and
[Martínez-García et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021arXiv210400662M/abstract).
The extreme deconvolution follows
[Bovy, Hogg & Roweis (2011)](https://ui.adsabs.harvard.edu/abs/2011AnApS...5.1657B/abstract).
The DR3 calibrations are from Lindegren et al. (2021a, b), Fabricius et al. (2021)
and Riello et al. (2021); the angular covariance of the reference frame
follows Lindegren et al. (2021a), with a small-scale term of the kind
introduced by Vasiliev & Baumgardt (2021).

## License

BSD 2-clause, see `LICENSE`.
