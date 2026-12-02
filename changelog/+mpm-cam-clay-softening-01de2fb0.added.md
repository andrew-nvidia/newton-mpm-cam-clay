Add the per-particle `mpm:cam_clay_softening_factor` attribute (default `1`) to the Modified Cam-Clay model in `SolverImplicitMPM`:

  - It multiplies the reduction of the preconsolidation pressure under plastic dilation, `d ln p_c = factor * v / (lambda - kappa) d(-tr eps_p)`; hardening under compaction is unchanged.
  - The default of `1` is the volume law, so existing materials behave as before.
  - Larger values let heavily overconsolidated soils soften towards the critical state faster than their compression slopes allow, following the separate softening rate of Gaume et al. (2018).
