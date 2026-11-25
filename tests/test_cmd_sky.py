import numpy as np
import pandas as pd

from getgaia.cmd import CMDDensity
from getgaia.sky import SkyProfile, elliptical_radius


def test_cmd_density_is_normalised_and_evaluates_gaussian():
    rng = np.random.default_rng(0)
    n = 20000
    color = rng.normal(1.0, 0.2, n)
    mag = rng.normal(18.0, 1.0, n)
    err = np.full(n, 0.05)
    density = CMDDensity(color_range=(-1, 4), mag_range=(10, 24)).fit(color, mag, err, err)
    mass = density.grid.sum() * density.pixel[0] * density.pixel[1]
    assert np.isclose(mass, 1.0, atol=0.01)

    value = density.evaluate([1.0], [18.0], [0.05], [0.05])[0]
    kernel = 0.05 ** 2 + 0.02 ** 2
    expected = 1.0 / (2 * np.pi * np.sqrt((0.2 ** 2 + 2 * kernel) * (1.0 + 2 * kernel)))
    assert abs(value - expected) / expected < 0.15
    # Far from the data only the background floor remains.
    far = density.evaluate([3.5], [12.0], [0.05], [0.05])[0]
    assert far < 1e-3 * expected


def test_cmd_leave_one_out_removes_self_contribution():
    density = CMDDensity().fit([1.0], [18.0], [0.05], [0.05])
    with_self = density.evaluate([1.0], [18.0], [0.05], [0.05])[0]
    without = density.evaluate([1.0], [18.0], [0.05], [0.05], fit_weights=[1.0])[0]
    assert with_self > 10.0
    assert without < 1e-3


def test_cmd_handles_missing_photometry():
    density = CMDDensity().fit([1.0, np.nan], [18.0, 18.0], [0.05, 0.05], [0.05, 0.05])
    values = density.evaluate([1.0, np.nan], [18.0, 18.0], [0.05, 0.05], [0.05, 0.05])
    assert np.isfinite(values[0]) and np.isnan(values[1])


def test_elliptical_radius_orientation():
    # Position angle 90 deg: major axis along +x (East).
    assert np.isclose(elliptical_radius(1.0, 0.0, 0, 0, 0.5, 90.0), 1.0)
    assert np.isclose(elliptical_radius(0.0, 1.0, 0, 0, 0.5, 90.0), 2.0)


def test_sky_profile_fit_recovers_parameters():
    rng = np.random.default_rng(3)
    n, scale, radius = 15000, 0.15, 1.5
    r = -scale * (np.log(rng.random(n)) + np.log(rng.random(n)))   # 2-D exponential
    theta = rng.random(n) * 2 * np.pi
    x_major, x_minor = r * np.sin(theta), 0.6 * r * np.cos(theta)
    pa = np.deg2rad(30.0)
    x = x_major * np.sin(pa) + x_minor * np.cos(pa) + 0.05
    y = x_major * np.cos(pa) - x_minor * np.sin(pa) - 0.02
    # Add uniform field stars with zero weight and some soft contamination.
    xf, yf = rng.uniform(-radius, radius, 20000), rng.uniform(-radius, radius, 20000)
    keep = xf ** 2 + yf ** 2 < radius ** 2
    X, Y = np.concatenate([x, xf[keep]]), np.concatenate([y, yf[keep]])
    weights = np.concatenate([np.ones(n), np.zeros(keep.sum())])

    profile = SkyProfile(region_radius=radius).fit(X, Y, weights)
    assert abs(profile.x0 - 0.05) < 0.01 and abs(profile.y0 + 0.02) < 0.01
    assert abs(profile.ellipticity - 0.4) < 0.03
    assert abs(profile.position_angle - 30.0) < 3.0
    assert abs(profile.scale - scale) / scale < 0.05

    # The normalised profile integrates to one over the region.
    edge = np.linspace(-radius, radius, 601)
    centre = 0.5 * (edge[1:] + edge[:-1])
    gx, gy = np.meshgrid(centre, centre, indexing="ij")
    inside = gx ** 2 + gy ** 2 <= radius ** 2
    integral = np.exp(profile.log_pdf(gx[inside], gy[inside])).sum() * (edge[1] - edge[0]) ** 2
    assert abs(integral - 1.0) < 0.01


def test_define_regions_falls_back_when_the_fit_fails(monkeypatch):
    """A preliminary fit at its size bound, or centred far from the target,
    is replaced by the literature shape (or a circle) centred on the target."""
    from getgaia import regions as regions_module
    from getgaia.regions import define_regions
    rng = np.random.default_rng(1)
    n = 2000
    r = np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    table = pd.DataFrame({"x": r * np.cos(phi), "y": r * np.sin(phi)})

    def failed_fit(x, y, region_radius, kind, weights, scale=0.1, **kw):
        profile = SkyProfile(kind=kind, x0=0.3, y0=-0.2, ellipticity=0.6, position_angle=100.0,
                             scale=0.15 * region_radius, region_radius=region_radius, fitted=True, at_bound=True)
        return profile, 0.02

    monkeypatch.setattr(regions_module, "fit_with_background", failed_fit)
    regions = define_regions(table, 1.0, None, literature_shape=(0.05, 0.4, 30.0), fallback_radius=0.15)
    assert regions.source == "literature"
    assert regions.profile.ellipticity == 0.4 and regions.profile.position_angle == 30.0
    assert abs(regions.profile.half_light_radius - 0.05) < 1e-6
    assert regions.profile.x0 == 0.0 and regions.profile.y0 == 0.0 and not regions.profile.at_bound
    assert regions.inner_radius >= 0.15
    assert regions.to_dict()["preliminary_profile_source"] == "literature"

    circle = define_regions(table, 1.0, None, fallback_radius=0.15)
    assert circle.source == "circle" and abs(circle.profile.half_light_radius - 0.15) < 1e-6
    assert circle.profile.ellipticity == 0.0

    def offset_fit(x, y, region_radius, kind, weights, scale=0.1, **kw):
        profile = SkyProfile(kind=kind, x0=0.5, y0=0.0, ellipticity=0.1, position_angle=10.0,
                             scale=0.02, region_radius=region_radius, fitted=True)
        return profile, 0.1

    monkeypatch.setattr(regions_module, "fit_with_background", offset_fit)
    assert define_regions(table, 1.0, None, fallback_radius=0.15).source == "circle"

    def good_fit(x, y, region_radius, kind, weights, scale=0.1, **kw):
        profile = SkyProfile(kind=kind, x0=0.01, y0=0.0, ellipticity=0.1, position_angle=10.0,
                             scale=0.02, region_radius=region_radius, fitted=True)
        return profile, 0.1

    monkeypatch.setattr(regions_module, "fit_with_background", good_fit)
    assert define_regions(table, 1.0, None, literature_shape=(0.05, 0.4, 30.0)).source == "fit"


def test_define_regions_clips_explicit_boundary_to_the_cone(monkeypatch):
    from getgaia import regions as regions_module
    from getgaia.regions import define_regions
    rng = np.random.default_rng(3)
    r = np.sqrt(rng.uniform(0, 1, 500))
    phi = rng.uniform(0, 2 * np.pi, 500)
    table = pd.DataFrame({"x": r * np.cos(phi), "y": r * np.sin(phi)})

    def good_fit(x, y, region_radius, kind, weights, scale=0.1, **kw):
        return SkyProfile(kind=kind, scale=0.05, region_radius=region_radius, fitted=True), 0.1

    monkeypatch.setattr(regions_module, "fit_with_background", good_fit)
    regions = define_regions(table, 1.0, None, inner_radius=3.0)
    assert regions.inner_radius == 0.9
