Add `SolverImplicitMPM.Config.min_node_fraction` (keyword-only, default `0`, off), a floor on the particle volume fraction that sets grid-node inertia:

  - A velocity node whose particles fill less than the fraction of its support gets the mass of a node filled to it at the same density; nodes filled beyond it are unchanged.
  - Nodes that hold a sliver of a particle, where a free surface crosses a grid plane next to a moving collider, otherwise have a very large inverse mass that can stall the implicit rheology solve and, with Modified Cam-Clay, leave invalid caps.
  - A value of `0.02` removed these stalls in triaxial tests with a moving platen at no measurable cost.
