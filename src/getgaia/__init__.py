"""
GetGaia 2.0
===========

Download Gaia data for a stellar system (dwarf galaxy, globular cluster, ...)
and select its member stars with a probabilistic model that uses the full
astrometric covariance matrix (extreme deconvolution), the photometric
uncertainties (heteroscedastic colour-magnitude density) and, optionally, the
spatial distribution of the system. The method and its validation are
described in del Pino (2026, A&A, in press; arXiv:2611.07227).

The public entry points are:

* :func:`getgaia.pipeline.run` – run the complete pipeline from Python.
* :func:`getgaia.pipeline.reselect` – re-apply a threshold to a saved catalogue.
* ``getgaia`` command line tool (see :mod:`getgaia.cli`).
* :class:`getgaia.membership.MembershipModel` – the membership model on its own.
"""

__version__ = "2.0.0"

from .releases import GaiaRelease, get_release, register_release, RELEASES
from .pipeline import PipelineConfig, PipelineResult, reselect, run
from .membership import MembershipConfig, MembershipModel, MembershipResult
from .names import load_summary, upgrade_catalogue, upgrade_summary

__all__ = [
    "GaiaRelease",
    "get_release",
    "register_release",
    "RELEASES",
    "PipelineConfig",
    "PipelineResult",
    "run",
    "reselect",
    "MembershipConfig",
    "MembershipModel",
    "MembershipResult",
    "load_summary",
    "upgrade_catalogue",
    "upgrade_summary",
    "__version__",
]
