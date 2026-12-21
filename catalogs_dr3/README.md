# Gaia DR3 membership catalogs of GetGaia 2.0

Member stars, systemic motions and run summaries for the Local Group dwarf
galaxies and the Milky Way globular clusters of
[del Pino (2026), A&A, in press; arXiv:2611.07227](https://arxiv.org/abs/2611.07227),
obtained with GetGaia 2.0 from **Gaia DR3**: every file in this folder comes
from Gaia DR3 data. These are the files used in the paper: one member list
and one run summary for each system listed in its Tables D.1 (dwarf
galaxies) and E.1 (globular clusters), and for the open cluster M67 of its
Sect. 4.1 and Table 2.

## Contents

```
dwarf_galaxies/
    dwarf_galaxies.csv              one row per system of Table D.1 of the paper (58)
    <Name>_members.csv.gz           member stars of each system
    <Name>_summary.json             systemic motion, errors, structural parameters and configuration of the run
globular_clusters/
    globular_clusters.csv           one row per system of Table E.1 of the paper (94)
    <Name>_members.csv.gz           member stars
    <Name>_summary.json
open_clusters/
    open_clusters.csv               one row: M67, the open cluster of Table 2 of the paper
    NGC_2682_members.csv.gz         member stars
    NGC_2682_summary.json
```

The member lists are the ones used in the paper: the stars with a
membership probability above the threshold of the run (0.9; 0.95 in the
three dedicated dwarf runs) that pass the Gaia quality screening, and each
list holds the number of members given in the paper. In the densest
fields (38 systems with more than 300 000 clean stars), where the model was
fitted on a random subset of the control annulus, the lists hold the
members among the fitted stars, which are those counted in the paper. Every star in
these files is therefore a member in the sense of the paper, and the
columns below let you tighten the selection. Each run is the one of the
paper, from the first tier that recovered the system:

| Tier | Input besides the position |
| --- | --- |
| 1 | nothing: the code finds the system itself in proper-motion space |
| 2 | the literature distance |
| 3 | the literature distance, proper motion and structural parameters |
| 4 | dedicated run with settings tuned for that system |

The systems that were not recovered are not included. The flag `marginal`
marks a detection between 2 and 3 sigma (Boötes IV, Tucana IV, NGC 185 and
the Crater cluster, listed as marginal in the paper: their member lists are
given but should be used with care; their `result_class` is N, and M for
all the other systems), and `contaminated` marks the tier-4 runs whose
member lists are expected to contain 10 to 20 percent of field stars
(Boötes III, Tucana II and NGC 6715, whose `contamination_fraction` column
gives the fraction).

## Names

The systems are named as they were given to the code, which for four dwarf
galaxies is their Simbad identifier (and M67 is named NGC 2682):

| Name in these files | Name in the paper |
| --- | --- |
| `NAME Coma Dwarf Galaxy` | Coma Berenices |
| `NAME Hercules Dwarf Galaxy` | Hercules |
| `NAME Pic I` | Pictor I |
| `NAME Phoenix Dwarf Galaxy` | Phoenix |
| `NGC 2682` | M67 |

The file names replace the spaces with underscores
(`NAME_Pic_I_members.csv.gz`). The other names are those of the paper,
except that Sculptor, Fornax, Carina, Sextans, Leo I, Leo II, Draco and
Ursa Minor carry the suffix dSph (`Sculptor dSph`) and Boötes is written
Bootes.

The names of the columns and keys follow one scheme: a quantity is
`<quantity>_<what>` (`pmra_systemic`, `pmra_systemic_error_statistical`,
`pmra_systemic_error_total`, `pmra_intrinsic_dispersion`), the covariance
matrices carry the same words (`systemic_covariance_total`, in the order
of `systemic_covariance_labels`), the member statistics are
`<quantity>_members_<statistic>`, the fitted profile is `profile_*`, and
the per-term columns of the catalogs are `membership_prob_<term>`. The
full description of every column and key is in the
[manual of the code](../docs/manual/getgaia2_manual.pdf).

## Columns to look at

Each `<Name>_members.csv.gz` is a gzipped CSV with one row per star and the
Gaia DR3 columns of the download followed by the ones added by GetGaia.
The columns that matter for selecting members:

| Column | Meaning |
| --- | --- |
| `source_id` | Gaia DR3 identifier |
| `ra`, `dec` | ICRS position at epoch J2016.0 (deg) |
| `membership_prob` | posterior membership probability from the full model (astrometry, color-magnitude diagram, spatial profile and, for the stars that have one, line-of-sight velocity) |
| `member` | the selection of the paper: `membership_prob` above the threshold and `clean` (always true in these files) |
| `clean`, `clean_astrometry`, `clean_photometry`, `clean_classification` | Gaia quality screening (RUWE, astrometric excess noise, image-parameter amplitude, visibility periods, corrected flux excess C*); `clean_classification` sets aside the Gaia-CRF3 quasars of the field (the Gaia classifications of extragalactic sources are not used); always true here |
| `membership_prob_astrometry`, `membership_prob_cmd`, `membership_prob_sky`, `membership_prob_vlos` | probability of membership from each term alone; `log_likelihood_ratio_<term>` are the corresponding log-likelihood ratios (system over field). A star with a high `membership_prob` but a low `membership_prob_cmd`, for instance, is kept by its astrometry rather than by its photometry |
| `x`, `y`, `separation` | tangent-plane coordinates from the center of the system (deg, `x` toward East and `y` toward North) and the angular separation from it |
| `elliptical_radius` | semi-major axis of the fitted ellipse that passes through the star (deg); compare it with `profile_half_light_radius` in the summary |
| `pmra`, `pmdec`, `parallax` and their errors and correlations | Gaia DR3 astrometry (`pmra` includes the cos δ factor). The parallax is corrected for the zero point (`parallax_raw` and `parallax_zero_point` are kept) and the errors are multiplied by `error_inflation` |
| `gmag`, `bpmag`, `rpmag`, `bp_rp` and their errors | Gaia DR3 photometry; `corrected_flux_excess_factor` is C* |
| `vlos`, `vlos_error`, `vlos_source` | line-of-sight velocity used in the fit (km/s), from the Gaia RVS (`gaia`); `none` for the stars without one. No external velocities were used in these runs |

The summary of each run (`<Name>_summary.json`) holds the systemic proper
motion, parallax and velocity (`pmra_systemic`, `pmdec_systemic`,
`parallax_systemic`, `vlos_systemic`) with their statistical, systematic
and total errors (`pmra_systemic_error_statistical`,
`pmra_systemic_error_systematic`, `pmra_systemic_error_total`) and
covariance matrices (`systemic_covariance_statistical`,
`systemic_covariance_systematic`, `systemic_covariance_total`, rows and
columns in the order of `systemic_covariance_labels`), the intrinsic
dispersions (`pmra_intrinsic_dispersion`, `vlos_intrinsic_dispersion`),
the structural parameters (`profile_half_light_radius`,
`profile_ellipticity`, `profile_position_angle`, deg), the detection
significance, the expected contamination (`n_field_members_expected`), the
quasar analysis and the full configuration of the run.

For relative proper motions of the stars (internal kinematics), subtract
`pmra_systemic` and `pmdec_systemic` from `pmra` and `pmdec`; the
uncertainty of that zero point is `systemic_covariance_statistical`. For
the absolute motion of a system (orbits, comparisons), use
`systemic_covariance_total`, which includes the systematic errors of the
Gaia reference frame.

The per-class tables (`dwarf_galaxies.csv`, `globular_clusters.csv`,
`open_clusters.csv`) give,
for every system, the class and tier, the number of members, the systemic
proper motion with its total errors (`pmra_systemic`,
`pmra_systemic_error_total`, mas/yr), the detection significance, the
expected contamination fraction and the names of its files (relative to
this folder).

## Example

```python
import json
import pandas as pd

members = pd.read_csv("catalogs_dr3/dwarf_galaxies/Fornax_dSph_members.csv.gz")
summary = json.load(open("catalogs_dr3/dwarf_galaxies/Fornax_dSph_summary.json"))

strict = members[(members.membership_prob > 0.95)
                 & (members.elliptical_radius < 2 * summary["profile_half_light_radius"])]
with_velocity = members[members.vlos.notna()]
print(len(members), len(strict), len(with_velocity), summary["pmra_systemic"], summary["pmdec_systemic"])
```
