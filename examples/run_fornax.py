"""Fornax dSph from Python, with the parallax term disabled and a Plummer profile."""

from getgaia import MembershipConfig, PipelineConfig, run

config = PipelineConfig(
    name="Fornax dSph",
    max_gmag=20.5,
    membership=MembershipConfig(use_parallax=False, sky_profile="plummer", field_components=3),
)
result = run(config)
print(f"{result.summary['n_members']} members; "
      f"pmra = {result.summary['pmra_systemic']:.4f} +- {result.summary['pmra_systemic_error_statistical']:.4f}, "
      f"pmdec = {result.summary['pmdec_systemic']:.4f} +- {result.summary['pmdec_systemic_error_statistical']:.4f}")
print(result.members[["source_id", "ra", "dec", "pmra", "pmdec", "membership_prob"]].head())
