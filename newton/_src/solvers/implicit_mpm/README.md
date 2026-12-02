# Implicit MPM: Modified Cam-Clay

This folder holds `SolverImplicitMPM`. This note documents the experimental Modified Cam-Clay soil model added to it:
what changed, where it lives in the code, and why each change was made. It is written for developers of the solver;
user-facing documentation is in `docs/concepts/usd_parsing.rst` (*Modified Cam-Clay materials*), the
`SolverImplicitMPM.Config` docstrings and the changelog fragments `changelog/+mpm-cam-clay-*.added.md` and
`changelog/+mpm-node-inertia-floor-*.added.md`.

## Why

The solver's soil model is Drucker–Prager, which is perfectly plastic: once a particle yields its strength is fixed, it
dilates at a constant rate forever, and nothing depends on density or stress history. Triaxial tests against
laboratory data (dense sand, normally consolidated Kaolin clay, a lunar regolith simulant) showed the consequences: no
softening after the peak, dilation that never stops, early and low peaks in clay, and parameters that must be refitted
for every density and confining pressure. Modified Cam-Clay ties strength to the soil's state through the
preconsolidation pressure (the cap) p_c, so hardening, peak, softening and critical state follow from a few physical
parameters.

## The model

Stresses are compression-positive here: p = −tr(σ)/3, q = √(3/2) |dev σ|.

| Part | Form | Inputs |
|---|---|---|
| Yield surface | ellipse q² = M² p (p_c − p), through the origin and the cap | M (`mpm:cam_clay_critical_state_ratio`) |
| Flow rule | associated: compaction for p > p_c/2 (wet side), dilation below it (dry side) | — |
| Elasticity | incremental; bulk modulus K = v p / κ frozen at the start of each step; constant shear modulus G | κ (`..._swelling_index`), G (`..._shear_modulus`) |
| Hardening | d ln p_c = v / (λ − κ) d(−tr ε_p), with v the specific volume | λ (`..._compression_index`) |
| Softening factor | multiplies the cap reduction under plastic dilation only; 1 is the volume law | `mpm:cam_clay_softening_factor` (default 1) |
| Initial state | isotropic p₀, cap p_c0, specific volume v₀ | `..._initial_pressure`, `..._initial_preconsolidation_pressure`, `..._initial_specific_volume` |

Each particle carries its own parameters (model attributes `mpm:cam_clay_*`) and history (state attributes
`mpm:cam_clay_preconsolidation_pressure`, `mpm:cam_clay_specific_volume`). The first step initialises fresh
histories from the material; `reset()` restores them per world.

```python
solver = SolverImplicitMPM(
    model,
    SolverImplicitMPM.Config(
        constitutive_model="modified_cam_clay",  # for every material particle
        strain_basis="pic",
        integration_scheme="gimp",  # or "pic"
        min_node_fraction=0.02,  # recommended next to moving colliders
    ),
)
```

USD: the scene token `newton:mpm:constitutiveModel = "modified_cam_clay"` on the `NewtonMPMSceneAPI` prim and the
material properties `newton:mpm:camClay*` (custom attributes until the schema package declares them; the softening
factor is Python-only).

## Where it lives

| File | Cam-Clay code |
|---|---|
| `cam_clay.py` | `CamClayMaterial` and its binding and validation (`cam_clay_material`); state initialisation and reset (`prepare_cam_clay_state`, `reset_cam_clay_state`); the pressure-dependent compliance (`cam_clay_compliance`, `cam_clay_strain_rhs`, `cam_clay_compliance_form`); per-node yield parameters with the hardening modulus (`cam_clay_yield_parameters`); the per-particle history and stress update (`accumulate_cam_clay_history`, `update_cam_clay_history`, `update_cam_clay_stress`) |
| `rheology_solver_kernels.py` | The local return: `solve_flow_rule_camclay` (implicit cap hardening) and `_project_camclay` (projection on the ellipse in the Delassus metric); the `use_cam_clay` switch through `make_solve_flow_rule`, `make_solve_local_stress` and the GS and Jacobi kernel factories; `project_stress` |
| `solve_rheology.py` | `RheologyData.use_cam_clay`; after the solve, an unconverged Cam-Clay solve is logged and only a non-finite residual raises |
| `solver_implicit_mpm.py` | `Config.constitutive_model` and `Config.min_node_fraction`; attribute registration; validation in `__init__`; `_solve_cam_clay`, called from `_step_impl` in place of the Drucker–Prager elasticity and rheology solve; the skipped generic particle strain update; the regularization cap `_CAM_CLAY_MAX_DELASSUS_SCALE`; the node-inertia floor in `_compute_unconstrained_velocity` |
| `implicit_mpm_solver_kernels.py` | The node-inertia floor in `free_velocity` |
| `implicit_mpm_model.py` | `ImplicitMPMModel.use_cam_clay` |
| `newton/_src/usd/particles.py`, `utils.py` | USD properties, their validation, and acceptance of the scene token |

## One step with Cam-Clay

`_step_impl` runs the usual transfer, unconstrained velocity and strain-space setup, then `_solve_cam_clay`:

1. **State:** `prepare_cam_clay_state` gives the start-of-step stress, cap and specific volume (from the material on
   the first step).
2. **Elasticity:** the compliance (1/2G deviatoric, 1/(3K) volumetric, K = v p / κ at the start-of-step pressure, with
   a small pressure floor near the origin) and its right-hand side are assembled into the solver's padded compliance
   matrix, and the step is marked compliant.
3. **Yield parameters:** `cam_clay_yield_parameters` writes, per strain node, the ellipse (cap and shear radius
   M p_c / √3) and in slot 2 the hardening modulus H = d ln p_c / d(−u_N), derived from the volume law and the node's
   particle volume fraction (the solver's strain is integrated over the node).
4. **Rheology solve:** the standard nonlinear Gauss–Seidel or Jacobi iteration, with the Cam-Clay local return at
   every strain node:
   - `_project_camclay` maps the ellipse to a unit ball and projects the trial stress −b/D in the metric D·radius², with
     the plastic multiplier found by bisection, so the plastic increment is the associated normal and independent of
     the iteration's starting stress.
   - Under plastic compaction `solve_flow_rule_camclay` finds the hardened cap with ln(p_c/p_c,n) = −H u_N by a bounded
     Illinois regula falsi (a bisection step every third iteration, as the residual has a kink where the trial enters
     the grown ellipse). The returned stress lies on the cap implied by its own plastic strain.
   - Under plastic dilation the start-of-step cap is kept.
5. **History:** `accumulate_cam_clay_history` sums, per particle, each quadrature point's weighted log volume change
   and plastic compression (weight 1 with PIC, overlap volume / particle volume with GIMP);
   `update_cam_clay_history` then updates the specific volume and the cap (the same law, with the softening factor
   when the cap shrinks) and flags invalid values.
6. **Stress:** `update_cam_clay_stress` adds each quadrature point's share of the stress rotated with the incremental
   deformation, the elastic deformation and the plastic volume ratio. The generic particle strain update is skipped.

## Design decisions

| Change | Why |
|---|---|
| Associated return in the Delassus metric (fix of the earlier experimental return) | The earlier ellipse return built its trial from the current stress guess and ignored the anisotropic metric, so its result depended on where Gauss–Seidel started and the plastic increment was not the associated normal. |
| Implicit hardening in the local return (replacing an outer cap iteration) | The first version re-solved each step up to 32 times until the cap matched the converged plastic strain; that multiplied the cost and stopped converging for stiff soils (small λ − κ). Hardening inside the return needs one solve. |
| Explicit softening under dilation | An implicit cap reduction snaps back and stalls the grid solve when λ − κ is small; the cap therefore shrinks after the step (first order in dt). |
| Log, do not raise, on an unconverged solve | Stress, plastic strain and cap agree at every local visit, so an unconverged solve leaves only an equilibrium residual, as with Drucker–Prager. Raising stopped long runs on isolated hard steps. Non-finite residuals still raise. |
| GIMP support | With PIC, undrained tests showed the particles' own volume drifting from the volume of the material they represent; Cam-Clay's p follows the particle volume, so strength fell 15–35 % below the constitutive response by the peak. Only GIMP removed the drift. |
| `min_node_fraction` | Nodes holding a sliver of a particle where a free surface crosses a grid plane next to a moving collider have a huge inverse mass; the solve stalled there and caps went invalid. A floor of 0.02 removed every such failure at no measurable cost. |
| Softening factor | One ratio v/(λ − κ) sets both compaction hardening and post-peak softening, which softens heavily overconsolidated granular soil too slowly. A separate rate follows Gaume et al. (2018). |
| Cap on the proximal regularization | The rheology solve regularizes the Delassus diagonal with 1e-2 × dt²/(ρ dx²); with only kinematic (zero-density) particles ρ falls back to 1 kg/m³ and the term can exceed the Cam-Clay compliance, stalling the iteration. Cam-Clay caps it at 1e-6 1/Pa, the fixed value the model was validated with; soil densities stay far below the cap. |
| Own compliance, skipped strain update | Cam-Clay's elasticity depends on the particle's pressure and specific volume, and its stress, elastic deformation and J_p are written in `_solve_cam_clay`; the Young's-modulus elasticity system and the generic strain update would overwrite them. |

## Restrictions

A particle strain basis (`"pic"`), a nonlinear final rheology solver, eager stepping (each step reads the cap check
back to the host, so no CUDA graph capture), `critical_fraction=0`, `carry_residual_strain="none"` and
`enable_compliance=True`. Violations raise in `__init__` or `step`.

Cost: stiff soils need many Gauss–Seidel iterations per step; Cam-Clay runs were 10–30 times slower than
Drucker–Prager on the same specimen, and GIMP 3–10 times slower than PIC. A better preconditioner is the main lever.

## Tests

| Test | Covers |
|---|---|
| `newton/tests/test_implicit_mpm_flow_rule.py`: `test_flow_rule_camclay_*` | the return: anisotropic metric and independence of the stress guess, elastic, sliding, clamping and zero-yield cases, implicit hardening |
| `newton/tests/implicit_mpm/test_implicit_mpm_cam_clay.py` | consolidation and swelling against the analytic compression lines; drained and constant-volume paths to critical state; rotation and retry after a failed step; particles with mass; GIMP-split particles; the softening factor |
| `newton/tests/test_import_usd_mpm.py`: `test_imports_modified_cam_clay` | USD authoring and validation |
| `newton/tests/test_implicit_mpm.py`: `test_min_node_fraction_bounds_inverse_mass` | the node-inertia floor |

```bash
uv run --extra dev -m newton.tests -k cam_clay -k camclay -k test_min_node_fraction
```

## Validation

Full MPM triaxial runs against laboratory data: normally consolidated Kaolin (five pressures, 50–400 kPa) with one
parameter set and GIMP, mean q error 0.036 of the measured peak against 0.32 for Drucker–Prager with the hardening
cap; drained dense sand 0.07–0.09 against 0.22–0.39. Cam-Clay does not help undrained dense sand, and the Kaolin
stress paths still build pore pressure later than measured (a flatter wet-side yield surface would be the next model
step). These runs used the same changes on an earlier `main` (`fd974893`).
