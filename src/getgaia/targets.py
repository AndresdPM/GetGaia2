"""Resolution of the target object (coordinates, proper motion, size) via Simbad."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Target:
    """
    Basic properties of the stellar system under study.

    Angles in degrees, proper motions in mas/yr, parallax in mas, radial
    velocity in km/s. ``None`` means unknown.
    """

    name: str
    ra: float
    dec: float
    pmra: Optional[float] = None
    pmdec: Optional[float] = None
    pm_error: Optional[float] = None
    parallax: Optional[float] = None
    radial_velocity: Optional[float] = None
    major_axis: Optional[float] = None   # angular diameter from Simbad (deg)
    pm_source: Optional[str] = None      # 'simbad', 'user', 'fallback' or 'prompt' (None: no proper motion)
    distance_kpc: Optional[float] = None     # median of the distance measurements listed by Simbad, or the user's value
    distance_source: Optional[str] = None    # 'simbad' or 'user' (None: unknown)
    distance_n: Optional[int] = None         # number of Simbad distance measurements behind the median
    object_type: Optional[str] = None
    main_id: Optional[str] = None
    position_source: str = "user"       # "simbad" or "user": where the coordinates came from

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def pm_known(self) -> bool:
        return self.pmra is not None and self.pmdec is not None


def _value(row, column) -> Optional[float]:
    """Return a float from an astropy table row, or ``None`` if masked/invalid."""
    try:
        value = row[column]
    except KeyError:
        return None
    if np.ma.is_masked(value):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(value) else value


_DISTANCE_TO_KPC = {"pc": 1e-3, "kpc": 1.0, "Mpc": 1e3}


def _simbad_distance(table) -> tuple[Optional[float], int]:
    """
    Median, in kpc, of the distance measurements of Simbad (``mesdistance``, one
    row per measurement) and their number; ``(None, 0)`` when there is none.
    """
    if "mesdistance.dist" not in table.colnames:
        return None, 0
    values = []
    for row in table:
        dist, unit = _value(row, "mesdistance.dist"), row["mesdistance.unit"]
        unit = None if np.ma.is_masked(unit) else str(unit).strip()
        if dist is not None and dist > 0 and unit in _DISTANCE_TO_KPC:
            values.append(dist * _DISTANCE_TO_KPC[unit])
    return (float(np.median(values)), len(values)) if values else (None, 0)


def query_simbad(name: str, server: Optional[str] = None) -> Optional[Target]:
    """
    Look ``name`` up in Simbad; return ``None`` if it is not found. ``server``
    selects a mirror (e.g. ``simbad.harvard.edu``) instead of the default one.
    """
    from astroquery.simbad import Simbad, conf

    if server is not None:
        conf.server = server       # must precede the instantiation: the instance keeps the server it was built with
    simbad = Simbad()
    simbad.add_votable_fields("pmra", "pmdec", "pm_err_maj", "plx_value", "otype",
                              "rvz_radvel", "galdim_majaxis", "mesdistance")
    table = simbad.query_object(name)
    if table is None or len(table) == 0:
        return None
    row = table[0]          # the basic data repeat on every measurement row
    distance_kpc, distance_n = _simbad_distance(table)
    major_axis = _value(row, "galdim_majaxis")
    target = Target(
        name=name,
        ra=float(row["ra"]),
        dec=float(row["dec"]),
        pmra=_value(row, "pmra"),
        pmdec=_value(row, "pmdec"),
        pm_error=_value(row, "pm_err_maj"),
        parallax=_value(row, "plx_value"),
        radial_velocity=_value(row, "rvz_radvel"),
        major_axis=major_axis / 60.0 if major_axis is not None else None,  # arcmin -> deg
        distance_kpc=distance_kpc, distance_source="simbad" if distance_kpc is not None else None, distance_n=distance_n,
        object_type=str(row["otype"]) if "otype" in table.colnames else None,
        main_id=str(row["main_id"]),
        position_source="simbad",
    )
    return target


def resolve_target(name: str, ra: Optional[float] = None, dec: Optional[float] = None,
                   pmra: Optional[float] = None, pmdec: Optional[float] = None,
                   parallax: Optional[float] = None, use_simbad: bool = True) -> Target:
    """
    Build a :class:`Target` from user-provided values, completing the missing
    ones from Simbad when possible. User values always take precedence.
    """
    target: Optional[Target] = None
    if use_simbad:
        # Simbad occasionally refuses or drops connections (rate limiting,
        # maintenance): retry with increasing waits before giving up.
        # The second attempt goes to the Harvard mirror, for the days on which Strasbourg is unreachable.
        for attempt, (wait, server) in enumerate(((0, None), (5, "simbad.harvard.edu"), (30, None)), start=1):
            time.sleep(wait)
            try:
                target = query_simbad(name, server=server)
                break
            except Exception as exc:  # no network, Simbad down, ...
                log.warning("Simbad query for '%s' failed (attempt %d/3%s): %s", name, attempt,
                            f", {server}" if server else "", exc)
        if target is None:
            log.warning("Object '%s' not found in Simbad.", name)
        else:
            log.info("Simbad: %s at (%.5f, %.5f), pm=(%s, %s) mas/yr, size=%s deg, distance=%s kpc (%d measurements)",
                     target.main_id, target.ra, target.dec, target.pmra, target.pmdec,
                     None if target.major_axis is None else round(target.major_axis, 3),
                     None if target.distance_kpc is None else round(target.distance_kpc, 1), target.distance_n or 0)

    if target is None:
        if ra is None or dec is None:
            raise ValueError(f"Could not resolve '{name}'; please provide ra and dec.")
        target = Target(name=name, ra=ra, dec=dec)

    if ra is not None:
        target.ra = ra
    if dec is not None:
        target.dec = dec
    if target.pm_known and target.pm_source is None:
        target.pm_source = "simbad"
    if pmra is not None:
        target.pmra = pmra
    if pmdec is not None:
        target.pmdec = pmdec
    if pmra is not None or pmdec is not None:
        target.pm_source = "user" if target.pm_known else None
    if parallax is not None:
        target.parallax = parallax
    return target


def default_radii(target: Target, search_radius: Optional[float] = None,
                  field_radius: Optional[float] = None) -> tuple[float, float]:
    """
    Choose the search radius (region expected to contain the system) and the
    outer radius of the surrounding control annulus.

    By default the search radius is twice the angular diameter listed in
    Simbad (which encloses the bulk of a dwarf galaxy or cluster), and the
    downloaded cone has three times that radius so that it contains a large
    area of control field around the object.
    """
    if search_radius is None:
        if target.major_axis is not None:
            search_radius = max(2.0 * round(target.major_axis, 2), 0.1)
        else:
            search_radius = 0.5
            log.warning("Unknown object size; adopting a search radius of %.2f deg.", search_radius)
    if field_radius is None:
        field_radius = float(3.0 * search_radius)
    if field_radius < search_radius:
        raise ValueError("field_radius must be >= search_radius")
    return float(search_radius), float(field_radius)
