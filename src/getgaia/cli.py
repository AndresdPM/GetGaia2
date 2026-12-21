"""Command line interface: ``getgaia --name "Fornax dSph"``."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .membership import MembershipConfig
from .pipeline import PipelineConfig, run
from .releases import RELEASES, QualityThresholds, Systematics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="getgaia",
        description="Download Gaia data for a stellar system and select its member stars.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--version", action="version", version=f"getgaia {__version__}")

    target = parser.add_argument_group("target")
    target.add_argument("--name", required=True, help="object name (resolved with Simbad) and output label")
    target.add_argument("--ra", type=float, help="central right ascension [deg]")
    target.add_argument("--dec", type=float, help="central declination [deg]")
    target.add_argument("--pmra", type=float, help="systemic pmra guess [mas/yr]")
    target.add_argument("--pmdec", type=float, help="systemic pmdec guess [mas/yr]")
    target.add_argument("--parallax", type=float, help="systemic parallax guess [mas]")
    target.add_argument("--distance", type=float, help="distance of the system [kpc]; caps the intrinsic dispersion")
    target.add_argument("--sigma-v-max", type=float, default=30.0, help="largest plausible internal velocity dispersion [km/s]")
    target.add_argument("--search-radius", type=float, help="radius expected to contain the system [deg]")
    target.add_argument("--field-radius", type=float, help="outer radius of the downloaded region [deg]")
    target.add_argument("--no-simbad", action="store_true", help="do not query Simbad")

    data = parser.add_argument_group("download")
    data.add_argument("--release", default="dr3", choices=sorted(RELEASES), help="Gaia data release")
    data.add_argument("--min-gmag", type=float, help="brightest G magnitude")
    data.add_argument("--max-gmag", type=float, default=21.0, help="faintest G magnitude")
    data.add_argument("--pm-halfwidth", type=float, default=5.0,
                      help="half-width of the proper-motion box around the guess [mas/yr]; <=0 disables")
    data.add_argument("--parallax-range", type=float, nargs=2, default=(-5.0, 2.0), metavar=("MIN", "MAX"),
                      help="parallax range sent to the archive [mas]")
    data.add_argument("--max-pm-error", type=float, help="maximum listed proper-motion error [mas/yr]")
    data.add_argument("--max-parallax-error", type=float, help="maximum listed parallax error [mas]")
    data.add_argument("--max-rows", type=int, default=20_000,
                      help="rows per archive query (synchronous pages ordered by source_id)")
    data.add_argument("--workers", type=int, default=4, help="concurrent archive queries")
    data.add_argument("--no-resume", action="store_true", help="ignore cached downloads")
    data.add_argument("--login", action="store_true",
                      help="log in to the Gaia archive for the whole run (GAIA_USER and GAIA_PASSWORD, or a prompt): "
                           "the queries then use the quotas of the user instead of the queue shared by the anonymous users")

    regions = parser.add_argument_group("object and field regions")
    regions.add_argument("--no-preselect", action="store_true",
                         help="skip the proper-motion pre-selection before the preliminary sky fit")
    regions.add_argument("--pm-fallback", nargs=2, type=float, metavar=("PMRA", "PMDEC"),
                         help="proper-motion guess [mas/yr] used only when Simbad gives none (e.g. from a compilation)")
    target.add_argument("--blind", action="store_true",
                        help="use only the position of the target (name or coordinates), and optionally its distance: the proper motion, "
                             "parallax, size and regions are found from the data; no other guess is accepted")
    regions.add_argument("--lock-dispersion", type=float, metavar="CAP",
                         help="when the run starts from a proper-motion peak, fit first with the object dispersion capped at CAP [mas/yr], then release the cap and refit from that solution")
    regions.add_argument("--no-ask", action="store_true",
                         help="never ask for a proper-motion guess on the terminal when Simbad lists none")
    regions.add_argument("--finder-threshold", type=float, default=3.0, metavar="SIGMA",
                         help="significance of the proper-motion excess needed for a candidate system (default: 3)")
    regions.add_argument("--detection-threshold", type=float, default=3.0, metavar="SIGMA",
                         help="significance of the field-based test needed for a detection (default: 3)")
    regions.add_argument("--max-velocity", type=float, default=1000.0, metavar="KMS",
                         help="candidates whose proper motion implies a faster tangential velocity at the given distance are rejected (default: 1000)")
    parser.add_argument("--max-contamination", type=float, default=0.10,
                        help="expected contamination fraction of the member list above which the result is reported as "
                             "contaminated (class C) rather than recovered (default 0.10)")
    regions.add_argument("--no-finder", "--no-pm-peak", dest="no_finder", action="store_true",
                         help="without a proper-motion guess, do not run the finder (the proper-motion excess of the inner "
                              "region over the field); the model then starts from the median motion of the search region")
    regions.add_argument("--pm-tolerance", type=float, default=1.0,
                         help="pre-selection tolerance around the systemic proper motion [mas/yr]")
    regions.add_argument("--annulus-contrast", type=float, default=0.1,
                         help="object region ends where its density drops below this fraction of the field")
    regions.add_argument("--min-annulus-stars", type=int, default=500,
                         help="enlarge the cone (up to --max-field-radius) until the control annulus holds this many clean stars")
    regions.add_argument("--max-field-radius", type=float, default=3.0, help="largest cone radius of that enlargement [deg]")
    regions.add_argument("--max-object-fraction", type=float, default=0.5,
                         help="enlarge the cone (up to --max-field-radius) when the object boundary of the preliminary "
                              "profile fit exceeds this fraction of the cone radius")
    regions.add_argument("--max-fit-stars", type=int, default=300_000,
                         help="stars that train the model; above this the control annulus is randomly subsampled")
    regions.add_argument("--half-light-radius", type=float,
                         help="literature half-light radius [deg]: starting point and reference of the profile fit, "
                              "and the shape used if the fit fails")
    regions.add_argument("--ellipticity", type=float, help="literature ellipticity (1 - b/a)")
    regions.add_argument("--position-angle", type=float, help="literature position angle [deg, N through E]")
    regions.add_argument("--annulus-inner", type=float,
                         help="semi-major axis of the object/field boundary [deg] (overrides the contrast)")
    regions.add_argument("--no-iterate-regions", action="store_true",
                         help="do not redraw the regions from the fitted profile and refit when more than 2%% of "
                              "the profile falls in the control annulus")

    quasars = parser.add_argument_group("quasar systematics")
    quasars.add_argument("--no-quasar-flag", action="store_true",
                         help="do not exclude the Gaia-CRF quasars of the field from the fit")
    quasars.add_argument("--quasars", action="store_true",
                         help="measure the local astrometric systematics on background quasars")
    quasars.add_argument("--quasar-radius", type=float, default=3.0,
                         help="radius of the quasar field [deg], interpolated to the system with a Gaussian process "
                              "(default 3; never smaller than the field radius)")
    quasars.add_argument("--quasar-cone-only", action="store_true",
                         help="use only the quasars of the cone, with their mean and scatter as the systematic term")
    quasars.add_argument("--quasar-correct", action="store_true", help="subtract the quasar offset from the systemic motion")
    quasars.add_argument("--quasar-floors", action="store_true",
                         help="use the quasar dispersion as the systematic floors of the membership model")

    proc = parser.add_argument_group("processing")
    proc.add_argument("--no-zero-point", action="store_true", help="do not correct the parallax zero point")
    proc.add_argument("--no-inflate-errors", action="store_true", help="do not inflate the astrometric errors")
    proc.add_argument("--no-quality-cut", action="store_true",
                      help="flag as members also the stars above the threshold that fail the quality screening "
                           "(the model is always fitted on the clean stars)")
    proc.add_argument("--require-5p", action="store_true", help="use only 5-parameter solutions")
    proc.add_argument("--max-ruwe", type=float,
                      help="RUWE threshold (release default: 1.4 for DR3; 1.15 for DR4, used only without "
                           "astrometric_gof_al)")
    proc.add_argument("--reject-unreliable", action="store_true",
                      help="reject the sources flagged unreliable_astrometry or unreliable_g_photometry (Gaia DR4; "
                           "these flags are warnings and are not used by default)")
    proc.add_argument("--max-excess-noise-sig", type=float,
                      help="astrometric_excess_noise_sig threshold (release default: 2 for DR3; the column is not in DR4)")
    proc.add_argument("--max-ipd-amplitude", type=float,
                      help="ipd_gof_harmonic_amplitude threshold (release default: 0.2 for DR3, 2 for DR4)")
    proc.add_argument("--min-visibility-periods", type=int,
                      help="visibility_periods_used minimum (release default: 9 for DR3, 8 for DR4)")
    proc.add_argument("--flux-excess-sigma", type=float,
                      help="photometric screening: |C*| within this many times its expected scatter "
                           "(default: 3 for DR3; off for DR4, where it has to be asked for; 0 switches it off)")
    proc.add_argument("--max-extragalactic-prob", type=float,
                      help="exclude sources with DSC quasar+galaxy probability above this value (off by default; "
                           "DSC-Combmod labels faint members of distant systems as quasars)")

    rv = parser.add_argument_group("radial velocities")
    rv.add_argument("--no-rv", action="store_true", help="do not use line-of-sight velocities in the model")
    rv.add_argument("--rv-catalog", help="external velocity catalogue (CSV, FITS or VOTable) matched to the Gaia sources")
    rv.add_argument("--rv-columns", default="ra,dec,source_id,rv,rv_error",
                    help="column names of the catalogue: ra,dec,id,rv,err (an existing id column matches by source_id, "
                         "otherwise the match is by position)")
    rv.add_argument("--rv-match-radius", type=float, default=1.0, help="maximum separation of a positional match [arcsec]")
    rv.add_argument("--rv-epoch", type=float, help="epoch [yr] of the catalogue positions (Gaia positions are propagated to it)")
    rv.add_argument("--rv-prefer", default="combine", choices=("combine", "external", "gaia"),
                    help="what to use for stars with both a Gaia and an external velocity")
    rv.add_argument("--rv-systematic", type=float, default=0.0, help="zero-point uncertainty of the external catalogue [km/s]")

    model = parser.add_argument_group("membership model")
    model.add_argument("--no-parallax", action="store_true", help="2-D proper-motion likelihood only")
    model.add_argument("--no-cmd", action="store_true", help="disable the colour-magnitude term")
    model.add_argument("--no-sky", action="store_true", help="disable the spatial profile term (positions carry no information; members may lie anywhere in the cone)")
    model.add_argument("--sky-profile", default="exponential", choices=("exponential", "plummer"))
    model.add_argument("--max-scale-fraction", type=float, default=0.15,
                       help="upper bound of the profile scale radius as a fraction of the field radius")
    model.add_argument("--field-components", type=int, default=4, help="free Gaussian components of the field")
    model.add_argument("--field-from-all", action="store_true",
                       help="refit the field models on all stars weighted by 1-P instead of fitting them once on the field region")
    model.add_argument("--no-extragalactic-component", action="store_true",
                       help="do not add the zero-motion field component for quasars and galaxies")
    model.add_argument("--no-systematics", action="store_true", help="do not add the systematic floors")
    model.add_argument("--pm-systematic", type=float, help="proper-motion systematic floor [mas/yr]")
    model.add_argument("--parallax-systematic", type=float, help="parallax systematic floor [mas]")
    model.add_argument("--max-dispersion", type=float, default=1.0,
                       help="cap on the intrinsic dispersion of the object [mas/yr] when no distance is given")
    model.add_argument("--pm-prior", type=float, default=0.5,
                       help="width [mas/yr] of the Gaussian prior on the systemic proper motion around the guess; <=0 disables")
    model.add_argument("--threshold", type=float, default=0.5, help="membership probability threshold")
    model.add_argument("--max-iter", type=int, default=200, help="maximum EM iterations")

    out = parser.add_argument_group("output")
    out.add_argument("--output-dir", default=".", help="parent directory of the results")
    out.add_argument("--interactive", action="store_true", help="refine the selection interactively")
    out.add_argument("--no-plots", action="store_true", help="skip the figures")
    out.add_argument("--verbose", action="store_true", help="debug logging")
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    systematics = None
    if args.pm_systematic is not None or args.parallax_systematic is not None:
        base = RELEASES[args.release].systematics or Systematics()
        systematics = Systematics(
            pmra=args.pm_systematic if args.pm_systematic is not None else base.pmra,
            pmdec=args.pm_systematic if args.pm_systematic is not None else base.pmdec,
            parallax=args.parallax_systematic if args.parallax_systematic is not None else base.parallax,
            gmag=base.gmag, bp_rp=base.bp_rp)
    quality = None
    overrides = {"ruwe_max": args.max_ruwe, "astrometric_excess_noise_sig_max": args.max_excess_noise_sig,
                 "ipd_gof_harmonic_amplitude_max": args.max_ipd_amplitude,
                 "visibility_periods_min": args.min_visibility_periods,
                 "flux_excess_sigma": args.flux_excess_sigma,
                 "extragalactic_prob_max": args.max_extragalactic_prob}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if overrides:
        base = RELEASES[args.release].quality
        quality = QualityThresholds(**{**base.__dict__, **overrides})
    membership = MembershipConfig(
        use_parallax=not args.no_parallax, use_cmd=not args.no_cmd, use_sky=not args.no_sky,
        sky_profile=args.sky_profile, max_scale_fraction=args.max_scale_fraction,
        field_components=args.field_components,
        extragalactic_component=not args.no_extragalactic_component, field_from_region=not args.field_from_all,
        use_systematics=not args.no_systematics, systematics=systematics,
        membership_threshold=args.threshold, max_iter=args.max_iter,
        pm_prior_sigma=args.pm_prior if args.pm_prior > 0 else None,
        max_object_dispersion=args.max_dispersion if args.max_dispersion > 0 else None)
    return PipelineConfig(
        name=args.name, release=args.release, ra=args.ra, dec=args.dec, pmra=args.pmra, pmdec=args.pmdec,
        parallax=args.parallax, distance_kpc=args.distance, sigma_v_max=args.sigma_v_max,
        search_radius=args.search_radius, field_radius=args.field_radius,
        use_simbad=not args.no_simbad, min_gmag=args.min_gmag, max_gmag=args.max_gmag,
        pm_halfwidth=args.pm_halfwidth if args.pm_halfwidth > 0 else None,
        parallax_range=tuple(args.parallax_range), max_pm_error=args.max_pm_error,
        max_parallax_error=args.max_parallax_error, max_rows=args.max_rows, workers=args.workers,
        resume=not args.no_resume, archive_login=args.login,
        preselect=not args.no_preselect, run_finder=not args.no_finder, finder_threshold=args.finder_threshold, detection_threshold=args.detection_threshold, max_velocity=args.max_velocity, max_contamination=args.max_contamination, ask_pm=not args.no_ask, lock_dispersion=args.lock_dispersion, blind=args.blind, pm_fallback=tuple(args.pm_fallback) if args.pm_fallback else None, pm_tolerance=args.pm_tolerance,
        annulus_contrast=args.annulus_contrast, annulus_inner=args.annulus_inner, iterate_regions=not args.no_iterate_regions,
        max_fit_stars=args.max_fit_stars, min_annulus_stars=args.min_annulus_stars, max_field_radius=args.max_field_radius, max_object_fraction=args.max_object_fraction,
        half_light_radius=args.half_light_radius, ellipticity=args.ellipticity, position_angle=args.position_angle,
        use_rv=not args.no_rv, rv_catalog=args.rv_catalog,
        rv_columns=dict(zip(("ra", "dec", "id", "rv", "err"), [c.strip() for c in args.rv_columns.split(",")])),
        rv_match_radius=args.rv_match_radius, rv_epoch=args.rv_epoch, rv_prefer=args.rv_prefer, rv_systematic=args.rv_systematic,
        flag_quasars=not args.no_quasar_flag, quasars=args.quasars, quasar_radius=None if args.quasar_cone_only else args.quasar_radius, quasar_correct=args.quasar_correct,
        quasar_floors=args.quasar_floors,
        parallax_zero_point=not args.no_zero_point, inflate_errors=not args.no_inflate_errors,
        quality_cut=not args.no_quality_cut, require_5p=args.require_5p, reject_unreliable=args.reject_unreliable, quality=quality, membership=membership,
        interactive=args.interactive, plots=not args.no_plots, output_dir=args.output_dir)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.interactive:
        import matplotlib
        matplotlib.use("Agg")
    run(config_from_args(args), verbose=args.verbose)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
