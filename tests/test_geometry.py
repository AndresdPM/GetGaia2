import numpy as np

from getgaia.geometry import angular_separation, annulus_area, cone_area, tangent_plane


def test_tangent_plane_at_centre_is_zero():
    x, y = tangent_plane(40.0, -34.0, 40.0, -34.0)
    assert abs(x) < 1e-12 and abs(y) < 1e-12


def test_tangent_plane_directions():
    # One degree north -> y = +1, x = 0; east of centre -> positive x.
    x, y = tangent_plane(40.0, -33.0, 40.0, -34.0)
    assert np.isclose(y, 1.0, atol=1e-4) and abs(x) < 1e-6
    x, y = tangent_plane(40.5, -34.0, 40.0, -34.0)
    assert x > 0


def test_angular_separation_matches_tangent_plane_for_small_offsets():
    ra = np.array([40.1, 39.7, 40.0])
    dec = np.array([-34.2, -33.9, -34.0])
    sep = angular_separation(ra, dec, 40.0, -34.0)
    x, y = tangent_plane(ra, dec, 40.0, -34.0)
    assert np.allclose(sep, np.hypot(x, y), rtol=1e-4)


def test_areas():
    assert np.isclose(cone_area(1.0), np.pi, rtol=1e-3)
    assert np.isclose(annulus_area(1.0, 2.0), 3 * np.pi, rtol=1e-3)
