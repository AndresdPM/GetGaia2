<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/getgaia_banner_dark.svg">
    <img alt="GetGaia 2" src="docs/logo/getgaia_banner_light.svg" width="620">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.07227"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.07227-b31b1b.svg"></a>
  <a href="https://github.com/AndresdPM/GetGaia2/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/AndresdPM/GetGaia2/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-BSD--2--Clause-green.svg"></a>
</p>

GetGaia finds the member stars of a stellar system in Gaia and measures its
systemic proper motion, parallax and line-of-sight velocity. Give it a name
or a position. The code downloads the field, locates the system in
proper-motion space, fits a probabilistic model of the system and of the
Milky Way foreground, and returns membership probabilities for every star,
the systemic motion with its full error budget, the structural parameters,
a detection significance and an estimate of the contamination.

It works on dwarf galaxies and on globular and open clusters, from the
position alone or from literature values, and it needs no login to the
Gaia archive. The method and its validation on 103 Local Group dwarfs and
95 globular clusters are described in
[del Pino (2026, A&A, in press)](https://arxiv.org/abs/2611.07227), and the
support for Gaia DR4 in
[del Pino et al. (2026)](https://arxiv.org/abs/2612.13680). Version 2.0 is a
complete rewrite of the original
[GetGaia](https://github.com/AndresdPM/GetGaia), used to measure the
internal rotation of the Sagittarius dwarf in
[del Pino et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021ApJ...908..244D/abstract)
and of the classical dwarf spheroidals in
[Martínez-García et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.505.5884M/abstract).

The [user manual](docs/manual/getgaia2_manual.pdf) documents every option
and its effect, organized by the stages of the method, and every output:
the columns added to the catalogs and every key of the summary.

The member catalogs and run summaries of the systems of the paper, all
from Gaia DR3, are in [`catalogs_dr3/`](catalogs_dr3/).

## Installation

```bash
git clone https://github.com/AndresdPM/GetGaia2.git
cd GetGaia2
pip install -e .[dr3]        # [dr3] adds the gaiadr3-zeropoint package
```

Python 3.10 or later. The dependencies are `numpy`, `scipy`, `pandas`,
`matplotlib`, `astropy` and `astroquery`.

## Quick start

```bash
getgaia --name "NGC 5466" --quasars                  # known system: Simbad gives the starting values
getgaia --name "Hercules" --blind                    # position only: the code finds the system itself
getgaia --name "Hercules" --quasars --distance 132 --half-light-radius 0.094 --ellipticity 0.69 --position-angle 107
getgaia --name "MyObject" --no-simbad --ra 40.0 --dec -34.4 --pmra 0.38 --pmdec -0.36 --distance 147
getgaia --help
```

Simbad resolves the name into coordinates, proper motion and angular size;
every value can be overridden. `--quasars` measures the local systematics
of the Gaia reference frame on the quasars of the field. `--blind` uses
the position only. `--distance` (kpc) caps the internal dispersion of the
system and rejects unphysical solutions. A run takes a few minutes. The
blind run of NGC 5466 in the paper
(`getgaia --name "NGC 5466" --blind --quasars --threshold 0.9`) ends with

```
------------------------------ RESULTS -------------------------------
Members: 3205 (4757 above the threshold, 3245.9 expected among the fitted stars)
Detection significance: 1050.7 (7 stars predicted by the field in the object volume)
      pmra (model) = -5.347 +- 0.004 (stat) +- 0.022 (sys)   intrinsic dispersion 0.030
     pmdec (model) = -0.818 +- 0.003 (stat) +- 0.016 (sys)   intrinsic dispersion 0.024
  parallax (model) = 0.061 +- 0.003 (stat) +- 0.022 (sys)   intrinsic dispersion 0.022
      vlos (model) = 108.11 +- 0.50 (stat) +- 0.30 (sys) km/s   intrinsic dispersion 0.94 +- 0.69   (30.0 expected members with a velocity of 439; field -16 +- 40)
   quasars: 1729/1729 used; field offsets pmra -0.0176 +- 0.0089 (scatter 0.0434), pmdec +0.0038 +- 0.0075 (scatter 0.0457), parallax +0.0106 +- 0.0082 (scatter 0.0376)
      ...
   profile: centre offset (-0.0011, -0.0004) deg, ellipticity 0.090, PA 106.3 deg, half-light radius 0.0603 deg
   regions: object ellipse semi-major 0.279 deg (0.23 deg^2), field annulus 6.84 deg^2
----------------------------------------------------------------------
```

## Outputs

Everything goes to `./<name>/`:

| File | Content |
| --- | --- |
| `<name>_catalogue.csv` | every downloaded star: corrected astrometry and photometry, quality flags, tangent-plane and elliptical coordinates, the probability of each term (`membership_prob_astrometry`, `membership_prob_cmd`, `membership_prob_sky`, `membership_prob_vlos`), the total `membership_prob` and the `member` flag |
| `<name>_members.csv` | the members only |
| `<name>_summary.json` | the systemic proper motion, parallax and velocity with their statistical, systematic and total errors and covariance matrices, the structural parameters, the detection test, the quasar analysis and the full configuration |
| `<name>_selection.png`, `<name>_diagnostics.png` | the selection figure (all, rejected and member stars in the color-magnitude diagram, the proper-motion plane and the sky) and the diagnostics of the fit |
| `<name>_quasars.csv` | the quasars of the Gaia celestial reference frame in the field (Gaia-CRF3 in DR3, Gaia-CRF4 in DR4; with `--quasars`) |
| `<name>_raw.csv`, `cache/`, `<name>_query.adql`, `<name>.log` | the raw download (reused by the next run), the ADQL query and the log |

<p align="center">
  <img alt="Membership selection in the Fornax dwarf spheroidal galaxy" src="docs/images/fornax_selection.png" width="820">
</p>

*Membership selection in the Fornax dwarf spheroidal galaxy, the figure of
the paper, from a run that was given the position only and the
line-of-sight velocities of Walker et al. (2009). Rows: all the sources
of the cone, the rejected stars and the members; columns: color-magnitude
diagram, proper-motion plane and tangent-plane positions, as logarithmic
density maps. The orange dot is the systemic proper motion, the filled
ellipse its 1-sigma statistical covariance and the outline the total one,
with the quasar systematics added; the blue bars are the literature value
of Pace et al. (2022), and the insets zoom on both. The dashed ellipse is
the boundary of the object region and the solid one the half-light
ellipse of the fitted profile. The brick-red points are the stars with a
velocity. The isochrone is drawn for illustration only.*

The keys of the summary that matter most:

| Key | Meaning |
| --- | --- |
| `pmra_systemic`, `pmdec_systemic`, `parallax_systemic`, `vlos_systemic` | systemic motion of the members (mas/yr, mas, km/s) |
| `*_systemic_error_statistical`, `*_systemic_error_systematic`, `*_systemic_error_total` | statistical, systematic and total errors |
| `systemic_covariance_total` | covariance matrix of the systemic proper motion and parallax, in the order of `systemic_covariance_labels` (use it in orbit integrations) |
| `n_members`, `n_field_members_expected` | members above the threshold and how many of them the field is expected to contribute |
| `detection_significance`, `result_class` | the field-based detection test and its verdict (below) |
| `profile_half_light_radius`, `profile_ellipticity`, `profile_position_angle` | fitted structural parameters (deg) |
| `quasars` | local offset of the reference frame and the systematic covariance it leaves |
| `pm_guess_source`, `profile_source` | where the starting proper motion and the profile came from |

Every column and key is described in the
[manual](docs/manual/getgaia2_manual.pdf). Summaries and catalogs written
before November 2026 used other names; `getgaia.load_summary(path)` and
`getgaia.upgrade_catalogue(table)` translate them (see the changelog).

### Reading the result

The detection test does not trust the probabilities. The members found
around the system are compared with the number of members the model would
select among the stars of the control field, had they been placed at the
same position. The excess in units of its Poisson error is the detection
significance, and the number of field stars that would pass the threshold
is the expected contamination of the member list. `result_class` sums it
up:

* **M** – members isolated: detected at `--detection-threshold` (3 sigma)
  with an expected contamination below `--max-contamination` (10 %);
* **C** – contaminated: detected, but the field is expected to contribute
  more than that fraction of the member list;
* **F** – only the proper-motion finder saw the system; no reliable members;
* **N** – nothing detected.

The member list can be re-selected at another threshold from the saved
catalog, without refitting:

```python
import pandas as pd
from getgaia import reselect
catalog = pd.read_csv("NGC_5466/NGC_5466_catalogue.csv")
selection = reselect(catalog, 0.9)     # member mask, n_members, expected contaminants, mean motion
```

## From Python

```python
from getgaia import PipelineConfig, MembershipConfig, run

config = PipelineConfig(name="Fornax dSph", max_gmag=20.5, quasars=True,
                        membership=MembershipConfig(membership_threshold=0.9))
result = run(config)
print(result.summary["pmra_systemic"], result.summary["pmra_systemic_error_total"])
members = result.members                 # pandas DataFrame
```

`getgaia.membership.MembershipModel` runs the membership model alone on any
table with Gaia-like columns; `getgaia.pipeline.rebudget(run_dir)` recomputes
the error budget of a finished run with the quasar field, without refitting.

## How it works

1. **Download.** The cone around the target is covered with HEALPix pixels
   and fetched as `source_id` intervals through the synchronous archive
   interface, in parallel and cached. Interrupted runs resume.
2. **Finder.** Without a proper-motion guess, the excess of the inner
   region over the surrounding field in the proper-motion plane locates
   the system and gives its proper motion, parallax and size.
3. **Regions.** An elliptical profile fitted to the pre-selected stars
   defines the object region and a control annulus that follows the shape
   of the system.
4. **Membership model.** The system is a Gaussian in proper motion and
   parallax, deconvolved from the covariance matrix of every star, times an
   error-aware color-magnitude density, a spatial profile and, for the stars
   that have a velocity, a Gaussian in line-of-sight velocity. The field is
   a Gaussian mixture with its own color-magnitude density. Everything is
   fitted together by expectation maximization, and the output is the
   posterior membership probability of each star.
5. **Detection and contamination.** The members are compared with what the
   model would select among the control-field stars placed at the same
   position (above).
6. **Systematics.** With `--quasars`, the quasars of the Gaia celestial
   reference frame (Gaia-CRF3 in DR3, Gaia-CRF4 in DR4) within 3 deg are
   interpolated to the footprint of the members with a Gaussian process
   whose prior is the angular covariance function of the reference frame.
   The result is the local offset of the frame and the systematic covariance
   of the systemic motion, reported next to the statistical one.

The [paper](https://arxiv.org/abs/2611.07227) describes each step, the
tests on mock catalogs and the comparison with the literature.

## Gaia releases

Gaia DR3 is the default; `--release dr4` selects Gaia DR4. Everything
release-specific (table, columns, epoch, systematic floors, angular
covariance of the reference frame, error inflation, flux-excess calibration,
parallax zero point, quality thresholds, quasar table) lives in
`getgaia/releases.py`, and `register_release` adds or updates a release
without touching the rest of the code.

The DR4 entry follows the data model of the archive and was calibrated on
the DR4 data on the day of the release (2 December 2026), as described in
[del Pino et al. (2026, arXiv:2612.13680)](https://arxiv.org/abs/2612.13680):

* The parallax bias (`tentative_parallax_bias`, Lindegren et al. 2026) and
  the quality criteria (`astrometric_gof_al` <= 3 in place of RUWE,
  Hernández et al. 2026) come from the papers of the release.
* The error inflation (1.057 for the proper motions and 1.050 for the
  parallaxes), the angular covariance and the floors were measured with 2.4
  million quasars of Gaia-CRF4 and with member stars of globular clusters,
  outside crowded regions. The inflation grows with crowding, so an analysis
  that subtracts the errors (an internal velocity dispersion, for instance)
  should fit its own factor.
* The apparent motion that the acceleration of the solar system gives to
  every source (5.83 muas/yr, Gaia Collaboration, Klioner et al. 2026) is
  removed from the quasars, and its value at the system is part of the
  correction of the reference frame.
* DR4 lists neither the flux excess factor nor its corrected value C\*.
  GetGaia asks the archive for C\* together with the rest of the columns
  (function `gaia_phot_bp_rp_excess_factor_corr`) and saves it with the stars
  (column `corrected_flux_excess_factor`; `flux_excess_origin` tells where
  each value comes from). The polynomial behind that function is not
  published, and GetGaia has no copy of it: a source for which the archive
  gives no value has no C\*. The photometric screening on C\* is off by default in DR4 and is switched on
  with `--flux-excess-sigma` (e.g. 3, as in DR3). The expected scatter is
  that of de Bruijne et al. (2026) up to G = 19. Beyond it, GetGaia uses the
  scatter measured on 426 538 isolated stars of 28 sparse fields at high
  Galactic latitude, which is larger: 1.4 times at G = 20 and 3.8 times at
  G = 21 (constant beyond).

The calibration holds for the astrometry of the global solution
(`astrometry_origin = 'all_source_astrometry'`); in the crowded fields of
some globular clusters part of the sources carry crowded-field astrometry,
which it does not cover.

## Tests

```bash
pytest                 # offline tests on synthetic data
pytest -m network      # Simbad, a small archive download and a full Fornax run
```

## Citing

If you use GetGaia, please cite
[del Pino (2026), A&A, in press; arXiv:2611.07227](https://arxiv.org/abs/2611.07227):

```bibtex
@ARTICLE{delPino2026,
  author        = {{del Pino}, Andr{\'e}s},
  title         = "{GetGaia 2.0: automatic membership and systemic motions of stellar systems with Gaia}",
  journal       = {Astronomy \& Astrophysics},
  year          = 2026,
  note          = {in press},
  archivePrefix = {arXiv},
  eprint        = {2611.07227},
  primaryClass  = {astro-ph.GA}
}
```

If you use GetGaia with Gaia DR4 (`--release dr4`), please also cite
[del Pino et al. (2026), arXiv:2612.13680](https://arxiv.org/abs/2612.13680),
which describes the support for DR4 and its calibration:

```bibtex
@ARTICLE{delPino2026b,
  author        = {{del Pino}, Andr{\'e}s and {Mart{\'\i}nez-Garc{\'\i}a}, A.~M. and {Watkins}, L.~L. and
                   {van der Marel}, R.~P. and {Arroyo-Polonio}, J.~M. and {McKinnon}, K.~A. and
                   {Alzate-Trujillo}, J.~A.},
  title         = "{Motions of the Local Group dwarf galaxies with Gaia DR4. Systemic proper motions and internal velocity dispersions}",
  journal       = {arXiv e-prints},
  year          = 2026,
  month         = dec,
  eid           = {arXiv:2612.13680},
  archivePrefix = {arXiv},
  eprint        = {2612.13680}
}
```

The original GetGaia and its sequential selection were introduced and
applied in
[del Pino et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021ApJ...908..244D/abstract)
and
[Martínez-García et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.505.5884M/abstract);
please cite them if you use that version or its member lists.

The extreme deconvolution follows
[Bovy, Hogg & Roweis (2011)](https://ui.adsabs.harvard.edu/abs/2011AnApS...5.1657B/abstract).
The DR3 calibrations are from Lindegren et al. (2021a, b), Fabricius et al.
(2021) and Riello et al. (2021); the angular covariance of the reference
frame follows Lindegren et al. (2021a), with a small-scale term of the kind
introduced by Vasiliev & Baumgardt (2021).

## License

BSD 2-clause, see `LICENSE`.
