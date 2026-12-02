# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material state and particle integration for Modified Cam-Clay."""

import numpy as np
import warp as wp
import warp.fem as fem

import newton

from ...core.reset import reset_world_selected
from .rheology_solver_kernels import YieldParamVec

wp.set_module_options({"enable_backward": False})


@wp.struct
class CamClayMaterial:
    """Per-particle Modified Cam-Clay inputs in SI units."""

    critical_state_ratio: wp.array[float]
    compression_index: wp.array[float]
    swelling_index: wp.array[float]
    shear_modulus: wp.array[float]
    initial_pressure: wp.array[float]
    initial_preconsolidation_pressure: wp.array[float]
    initial_specific_volume: wp.array[float]
    softening_factor: wp.array[float]


MATERIAL_NAMES = (
    "critical_state_ratio",
    "compression_index",
    "swelling_index",
    "shear_modulus",
    "initial_pressure",
    "initial_preconsolidation_pressure",
    "initial_specific_volume",
    "softening_factor",
)

MATERIAL_DEFAULTS = {"softening_factor": 1.0}
"""Defaults of the Cam-Clay material attributes; the others default to zero and must be authored."""


def cam_clay_material(model, particle_flags):
    """Bind and validate Modified Cam-Clay parameters on active material particles."""
    material = CamClayMaterial()
    active = (particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    values = {}
    for name in MATERIAL_NAMES:
        attribute = f"cam_clay_{name}"
        array = getattr(model.mpm, attribute)
        setattr(material, name, array)
        values[name] = array.numpy()[active]
        if not np.all(np.isfinite(values[name]) & (values[name] > 0.0)):
            raise ValueError(f"Modified Cam-Clay requires finite, positive mpm:{attribute} on active particles.")

    if np.any(values["swelling_index"] >= values["compression_index"]):
        raise ValueError("Modified Cam-Clay requires the swelling index to be smaller than the compression index.")
    if np.any(values["initial_pressure"] > values["initial_preconsolidation_pressure"]):
        raise ValueError("Modified Cam-Clay initial pressure cannot exceed the initial preconsolidation pressure.")
    if np.any(values["initial_specific_volume"] <= 1.0):
        raise ValueError("Modified Cam-Clay requires an initial specific volume greater than one.")
    return material


@wp.kernel
def prepare_cam_clay_state(
    material: CamClayMaterial,
    particle_flags: wp.array[int],
    stress: wp.array[wp.mat33],
    preconsolidation_pressure: wp.array[float],
    specific_volume: wp.array[float],
    previous_stress: wp.array[wp.mat33],
    previous_cap: wp.array[float],
    previous_volume: wp.array[float],
):
    i = wp.tid()
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0 or preconsolidation_pressure[i] != 0.0:
        previous_stress[i] = stress[i]
        previous_cap[i] = preconsolidation_pressure[i]
        previous_volume[i] = specific_volume[i]
    else:
        previous_stress[i] = material.initial_pressure[i] * wp.identity(n=3, dtype=float)
        previous_cap[i] = material.initial_preconsolidation_pressure[i]
        previous_volume[i] = material.initial_specific_volume[i]


@wp.kernel
def reset_cam_clay_state(
    material: CamClayMaterial,
    particle_flags: wp.array[int],
    particle_world: wp.array[int],
    world_mask: wp.array[wp.bool],
    world_count: int,
    stress: wp.array[wp.mat33],
    preconsolidation_pressure: wp.array[float],
    specific_volume: wp.array[float],
):
    i = wp.tid()
    if not world_mask or reset_world_selected(particle_world[i], world_mask, world_count):
        if (particle_flags[i] & newton.ParticleFlags.ACTIVE) != 0:
            stress[i] = material.initial_pressure[i] * wp.identity(n=3, dtype=float)
            preconsolidation_pressure[i] = material.initial_preconsolidation_pressure[i]
            specific_volume[i] = material.initial_specific_volume[i]
        else:
            preconsolidation_pressure[i] = 0.0
            specific_volume[i] = 0.0


@wp.func
def cam_clay_compliance(
    stress: wp.mat33, i: int, material: CamClayMaterial, previous_stress: wp.mat33, specific_volume: float
):
    # Regularize the tangent near the origin without changing the yield surface.
    pressure = wp.max(wp.trace(previous_stress) / 3.0, 1.0e-6 * material.initial_pressure[i])
    bulk_modulus = specific_volume * pressure / material.swelling_index[i]
    isotropic_stress = (wp.trace(stress) / 3.0) * wp.identity(n=3, dtype=float)
    return (stress - isotropic_stress) * (0.5 / material.shear_modulus[i]) + isotropic_stress * (
        1.0 / (3.0 * bulk_modulus)
    )


@fem.integrand
def cam_clay_strain_rhs(
    s: fem.Sample,
    tau: fem.Field,
    inv_cell_volume: float,
    particle_flags: wp.array[int],
    material: CamClayMaterial,
    previous_stress: wp.array[wp.mat33],
    previous_volume: wp.array[float],
):
    i = s.qp_index
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return 0.0
    stress = previous_stress[i]
    return -wp.ddot(tau(s), cam_clay_compliance(stress, i, material, stress, previous_volume[i])) * inv_cell_volume


@fem.integrand
def cam_clay_compliance_form(
    s: fem.Sample,
    tau: fem.Field,
    sig: fem.Field,
    inv_cell_volume: float,
    particle_flags: wp.array[int],
    material: CamClayMaterial,
    previous_stress: wp.array[wp.mat33],
    previous_volume: wp.array[float],
):
    i = s.qp_index
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return 0.0
    compliance = cam_clay_compliance(sig(s), i, material, previous_stress[i], previous_volume[i])
    return wp.ddot(tau(s), compliance) * inv_cell_volume


@wp.kernel
def cam_clay_yield_parameters(
    space_node_indices: wp.array[int],
    cell_particle_indices: wp.array[int],
    cap: wp.array[float],
    specific_volume: wp.array[float],
    node_volume_fraction: wp.array[float],
    material: CamClayMaterial,
    particle_flags: wp.array[int],
    yield_params: wp.array[YieldParamVec],
):
    node = wp.tid()
    space_node = space_node_indices[node]
    yield_params[node] = YieldParamVec(0.0)
    if space_node != fem.NULL_NODE_INDEX:
        i = cell_particle_indices[space_node]
        if (particle_flags[i] & newton.ParticleFlags.ACTIVE) != 0:
            # With r_N = sqrt(3/2) p and q = sqrt(3) |r_T|, the shear diameter is M p_c / sqrt(3).
            # The third slot carries the hardening modulus d ln p_c / d(-u_N) of the local return.
            # The solver's strain u is integrated over the node: u = 2 w eps_p, with w the node's particle
            # volume fraction (the factor 2 as in inverse_scale_sym_tensor). tr(eps_p) = sqrt(6) eps_p,N,
            # and d ln p_c = v / (lambda - kappa) d(-tr(eps_p)).
            hardening = float(0.0)
            if node_volume_fraction[node] > 0.0:
                hardening = wp.sqrt(6.0) * specific_volume[i] / (2.0 * node_volume_fraction[node])
                hardening /= material.compression_index[i] - material.swelling_index[i]
            yield_params[node] = YieldParamVec.from_values(
                material.critical_state_ratio[i] / wp.sqrt(3.0), cap[i], 0.0, hardening, 1.0, 0.0
            )


@fem.integrand
def accumulate_cam_clay_history(
    s: fem.Sample,
    domain: fem.Domain,
    grid_velocity: fem.Field,
    plastic_strain: fem.Field,
    dt: float,
    gimp: bool,
    particle_volume: wp.array[float],
    particle_flags: wp.array[int],
    history_sum: wp.array[wp.vec3],
):
    """Sum, per particle, the weighted log volume change and plastic compression of its quadrature points."""
    i = s.qp_index
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return
    # Share of the particle carried by this quadrature point: 1 with PIC, the overlap fraction with GIMP.
    weight = float(1.0)
    if gimp:
        weight = s.qp_weight * fem.measure(domain, s) / particle_volume[i]
    log_volume_change = dt * fem.div(grid_velocity, s)
    plastic_compression = -wp.trace(plastic_strain(s))
    wp.atomic_add(history_sum, i, wp.vec3(weight, weight * log_volume_change, weight * plastic_compression))


@wp.kernel
def update_cam_clay_history(
    material: CamClayMaterial,
    particle_flags: wp.array[int],
    history_sum: wp.array[wp.vec3],
    previous_cap: wp.array[float],
    previous_volume: wp.array[float],
    next_cap: wp.array[float],
    next_volume: wp.array[float],
    error: wp.array[int],
):
    i = wp.tid()
    weight = history_sum[i][0]
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0 or weight <= 0.0:
        return  # particles outside the grid keep their history

    volume = previous_volume[i] * wp.exp(history_sum[i][1] / weight)
    # Same hardening law as the local return (start-of-step specific volume). Under
    # compaction the cap recovered from the converged plastic strain is the one the
    # stress lies on; under dilation the cap shrinks here, after the step.
    delta_log_cap = previous_volume[i] * (history_sum[i][2] / weight)
    delta_log_cap /= material.compression_index[i] - material.swelling_index[i]
    if delta_log_cap < 0.0:
        # Under dilation the cap may shrink faster than the volume law (softening rate, Gaume et al. 2018)
        delta_log_cap *= material.softening_factor[i]
    cap = previous_cap[i] * wp.exp(delta_log_cap)
    if not (wp.isfinite(cap) and cap > 0.0 and wp.isfinite(volume) and volume > 1.0):
        error[0] = 1
        return
    next_cap[i] = cap
    next_volume[i] = volume


@fem.integrand
def update_cam_clay_stress(
    s: fem.Sample,
    domain: fem.Domain,
    grid_velocity: fem.Field,
    grid_stress: fem.Field,
    grid_elastic_strain: fem.Field,
    grid_plastic_strain: fem.Field,
    dt: float,
    gimp: bool,
    particle_volume: wp.array[float],
    particle_flags: wp.array[int],
    previous_elastic_deformation: wp.array[wp.mat33],
    previous_plastic_volume_ratio: wp.array[float],
    stress: wp.array[wp.mat33],
    elastic_deformation: wp.array[wp.mat33],
    plastic_volume_ratio: wp.array[float],
):
    """Add this quadrature point's share of the particle stress and deformation; the outputs start at zero."""
    i = s.qp_index
    if (particle_flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return
    # Share of the particle carried by this quadrature point: 1 with PIC, the overlap fraction with GIMP.
    weight = float(1.0)
    if gimp:
        weight = s.qp_weight * fem.measure(domain, s) / particle_volume[i]

    # Rotate the spatial stress with the incremental deformation.
    F = wp.identity(n=3, dtype=float) + dt * fem.grad(grid_velocity, s)
    U, _singular_values, V = wp.svd3(F)
    rotation = U @ wp.transpose(V)
    wp.atomic_add(stress, i, weight * (rotation @ grid_stress(s) @ wp.transpose(rotation)))
    wp.atomic_add(
        elastic_deformation, i, weight * ((rotation + grid_elastic_strain(s)) @ previous_elastic_deformation[i])
    )
    wp.atomic_add(
        plastic_volume_ratio,
        i,
        weight * (previous_plastic_volume_ratio[i] * wp.exp(wp.trace(grid_plastic_strain(s)))),
    )
