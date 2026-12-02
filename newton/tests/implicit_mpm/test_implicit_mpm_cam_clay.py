# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM
from newton.tests.unittest_utils import add_function_test, get_test_devices

M = 1.02
LAMBDA = 0.2
KAPPA = 0.05
G = 250_000.0
P0 = 5_000.0
DT = 0.01


def _specific_volume(p, cap):
    # Itasca's normal consolidation line and swelling line, with p_ref = 1 kPa.
    return 3.32 - LAMBDA * np.log(cap / 1_000.0) + KAPPA * np.log(cap / p)


def _build_specimen(
    device, ocrs, *, solver_name="gs", mass=0.0, integration_scheme="pic", offset=0.05, softening_factors=None
):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for i, ocr in enumerate(ocrs):
        cap = ocr * P0
        attributes = {
            "mpm:cam_clay_critical_state_ratio": M,
            "mpm:cam_clay_compression_index": LAMBDA,
            "mpm:cam_clay_swelling_index": KAPPA,
            "mpm:cam_clay_shear_modulus": G,
            "mpm:cam_clay_initial_pressure": P0,
            "mpm:cam_clay_initial_preconsolidation_pressure": cap,
            "mpm:cam_clay_initial_specific_volume": _specific_volume(P0, cap),
        }
        # None leaves the softening factor at its registered default.
        if softening_factors is not None and softening_factors[i] is not None:
            attributes["mpm:cam_clay_softening_factor"] = softening_factors[i]
        # Massless MPM particles prescribe an affine grid velocity through APIC.
        # Separate cells give the material points independent strain histories.
        builder.add_particle(
            wp.vec3(offset + 0.3 * i, offset, offset),
            wp.vec3(0.0),
            mass,
            radius=0.03,
            custom_attributes=attributes,
        )
    model = builder.finalize(device=device)
    config = SolverImplicitMPM.Config(
        voxel_size=0.1,
        grid_type="dense",
        strain_basis="pic",
        constitutive_model="modified_cam_clay",
        solver=solver_name,
        tolerance=1.0e-7,
        integration_scheme=integration_scheme,
    )
    return model, SolverImplicitMPM(model, config)


def _step(solver, state, volumetric_strain, shear_strain, state_out=None):
    # Triaxial compression-positive strain invariants converted to velocity gradients.
    radial = -(volumetric_strain / 3.0 - shear_strain / 2.0) / DT
    axial = -(volumetric_strain / 3.0 + shear_strain) / DT
    gradients = np.zeros((len(radial), 3, 3), dtype=np.float32)
    gradients[:, 0, 0] = gradients[:, 1, 1] = radial
    gradients[:, 2, 2] = axial
    state.particle_qd.zero_()
    state.mpm.particle_qd_grad.assign(gradients)
    solver.step(state, state if state_out is None else state_out, None, None, DT)


def _state_invariants(state):
    stress = state.mpm.particle_stress.numpy().astype(np.float64)
    p = np.trace(stress, axis1=1, axis2=2) / 3.0
    q = stress[:, 2, 2] - 0.5 * (stress[:, 0, 0] + stress[:, 1, 1])
    return (
        p,
        q,
        state.mpm.cam_clay_preconsolidation_pressure.numpy().copy(),
        state.mpm.cam_clay_specific_volume.numpy().copy(),
    )


def test_cam_clay_isotropic(test, device):
    """Recover consolidation and swelling slopes and reset the material state."""
    model, solver = _build_specimen(device, (1.0,))
    state = model.state()
    output = model.state()
    zero_shear = np.zeros(1)
    _step(solver, state, np.full(1, 0.001), zero_shear, output)
    np.testing.assert_array_equal(state.mpm.particle_stress.numpy(), 0.0)
    p, q, cap, v = _state_invariants(output)
    v0 = _specific_volume(P0, P0)
    # The stress lies on the implicitly hardened cap to the grid solve tolerance.
    np.testing.assert_allclose(p, cap, rtol=1.0e-5)
    np.testing.assert_allclose(q, 0.0, atol=1.0e-2)
    test.assertGreater(float(cap[0]), P0)
    np.testing.assert_allclose((v0 - v) / np.log(p / P0), LAMBDA, rtol=0.01)

    _step(solver, output, np.full(1, -0.00005), zero_shear)
    p_unload, _, cap_unload, v_unload = _state_invariants(output)
    np.testing.assert_array_equal(cap_unload, cap)
    np.testing.assert_allclose((v_unload - v) / np.log(p / p_unload), KAPPA, rtol=0.01)

    _step(solver, output, np.full(1, 0.00005), zero_shear)
    p_reload, _, cap_reload, v_reload = _state_invariants(output)
    np.testing.assert_allclose(p_reload, p, rtol=3.0e-5)
    # Reloading to the cap is elastic; float32 rounding in the GPU solve may move it by a few ulp.
    np.testing.assert_allclose(cap_reload, cap, rtol=1.0e-6)
    np.testing.assert_allclose(v_reload, v, rtol=1.0e-6)

    solver.reset(output)
    p_reset, q_reset, cap_reset, v_reset = _state_invariants(output)
    np.testing.assert_array_equal(p_reset, P0)
    np.testing.assert_array_equal(q_reset, 0.0)
    np.testing.assert_array_equal(cap_reset, P0)
    np.testing.assert_allclose(v_reset, v0, rtol=1.0e-6)


def _drained_path(ocrs, step_scale=1):
    """Integrate strain increments from the analytic constant-confinement path."""
    cap0 = P0 * ocrs
    # First yield is the upper root of f(p, 3 (p - p0)) = 0.
    coefficient = 18.0 * P0 + M**2 * cap0
    p_yield = (coefficient + np.sqrt(coefficient**2 - 36.0 * (9.0 + M**2) * P0**2)) / (2.0 * (9.0 + M**2))
    p_critical = 3.0 * P0 / (3.0 - M)
    p_elastic = np.linspace(np.full_like(ocrs, P0), p_yield, 24 * step_scale + 1)
    p_plastic = p_critical + np.geomspace(1.0, 0.001, 64 * step_scale + 1)[:, None] * (p_yield - p_critical)
    p = np.concatenate((p_elastic, p_plastic[1:]))
    q = 3.0 * (p - P0)
    cap = p + q**2 / (M**2 * p)
    cap[: len(p_elastic)] = cap0
    volume = _specific_volume(p, cap)

    volumetric_strain = -np.diff(np.log(volume), axis=0)
    shear_strain = np.diff(q, axis=0) / (3.0 * G)
    middle_p = 0.5 * (p_plastic[1:] + p_plastic[:-1])
    middle_q = 3.0 * (middle_p - P0)
    middle_cap = middle_p + middle_q**2 / (M**2 * middle_p)
    middle_v = _specific_volume(middle_p, middle_cap)
    plastic_volumetric_strain = (LAMBDA - KAPPA) * np.diff(np.log(cap[len(p_elastic) - 1 :]), axis=0) / middle_v
    shear_strain[len(p_elastic) - 1 :] += plastic_volumetric_strain * (
        2.0 * middle_q / (M**2 * (2.0 * middle_p - middle_cap))
    )
    return volumetric_strain, shear_strain, p, q, volume


def test_cam_clay_drained(test, device):
    """Follow both drained triaxial paths to their common critical state."""
    ocrs = np.array([1.6, 8.0])
    model, solver = _build_specimen(device, ocrs)
    state = model.state()
    volumetric, shear, p_ref, q_ref, v_ref = _drained_path(ocrs, step_scale=2)
    p_history = []
    q_history = []
    v_history = []
    for strain_v, strain_q in zip(volumetric, shear, strict=True):
        _step(solver, state, strain_v, strain_q)
        p, q, cap, v = _state_invariants(state)
        p_history.append(p)
        q_history.append(q)
        v_history.append(v)
    p_critical = 3.0 * P0 / (3.0 - M)
    np.testing.assert_allclose(p, p_critical, rtol=0.02)
    np.testing.assert_allclose(q, M * p_critical, rtol=0.02)
    np.testing.assert_allclose(v, _specific_volume(p_critical, 2.0 * p_critical), rtol=0.002)
    np.testing.assert_allclose(p_history, p_ref[1:], atol=200.0, rtol=0.02)
    np.testing.assert_allclose(q_history, q_ref[1:], atol=280.0, rtol=0.03)
    np.testing.assert_allclose(v_history, v_ref[1:], rtol=2.0e-5)
    test.assertGreater(float(cap[0]), ocrs[0] * P0)
    test.assertLess(float(cap[1]), ocrs[1] * P0)
    test.assertGreater(float(np.max(np.array(q_history)[:, 1])), float(q[1]) * 1.3)
    test.assertLess(float(np.min(np.array(v_history)[:, 1])), float(v[1]))


def test_cam_clay_constant_volume(test, device):
    """Reach the constant-volume critical states for both consolidation ratios."""
    ocrs = np.array([1.6, 8.0])
    model, solver = _build_specimen(device, ocrs)
    state = model.state()
    for _i in range(72):
        _step(solver, state, np.zeros(2), np.full(2, 0.0025))
    p, q, cap, v = _state_invariants(state)
    p_critical = P0 * (ocrs / 2.0) ** ((LAMBDA - KAPPA) / LAMBDA)
    np.testing.assert_allclose(p, p_critical, rtol=0.02)
    np.testing.assert_allclose(q, M * p_critical, rtol=0.02)
    np.testing.assert_allclose(cap, 2.0 * p_critical, rtol=0.02)
    np.testing.assert_allclose(v, _specific_volume(P0, ocrs * P0), rtol=1.0e-5)


def test_cam_clay_softening_factor(test, device):
    """Scale the cap reduction under plastic dilation only, leaving the default and compaction unchanged."""
    factor = 3.0
    # Dry side (OCR 8) softens with plastic dilation; wet side (OCR 1.6) hardens with plastic compaction.
    ocrs = np.array([8.0, 8.0, 8.0, 1.6, 1.6])
    model, solver = _build_specimen(device, ocrs, softening_factors=(None, 1.0, factor, None, factor))
    np.testing.assert_array_equal(model.mpm.cam_clay_softening_factor.numpy(), [1.0, 1.0, factor, 1.0, factor])
    state = model.state()
    cap0 = ocrs * P0
    first_softening = None
    for _i in range(72):
        _step(solver, state, np.zeros(len(ocrs)), np.full(len(ocrs), 0.0025))
        p, q, cap, _ = _state_invariants(state)
        if first_softening is None and cap[0] < cap0[0]:
            first_softening = (p, q, cap)
    test.assertIsNotNone(first_softening)
    p_first, q_first, cap_first = first_softening
    # The cap shrinks after the step, so the first softening step returns the same stress for both factors
    # and only the cap reduction is scaled.
    np.testing.assert_allclose(p_first[2], p_first[0], rtol=1.0e-5)
    np.testing.assert_allclose(q_first[2], q_first[0], rtol=1.0e-5)
    np.testing.assert_allclose(np.log(cap_first[2] / cap0[2]), factor * np.log(cap_first[0] / cap0[0]), rtol=1.0e-3)

    p, q, cap, v = _state_invariants(state)
    # The default factor is the volume law.
    np.testing.assert_allclose(cap[1], cap[0], rtol=1.0e-5)
    np.testing.assert_allclose(q[1], q[0], rtol=1.0e-5)
    # Faster softening ends weaker; the specific volume follows the imposed strain only.
    test.assertLess(float(cap[2]), 0.9 * float(cap[0]))
    test.assertLess(float(q[2]), 0.9 * float(q[0]))
    np.testing.assert_allclose(v[2], v[0], rtol=1.0e-6)
    # Under compaction the factor has no effect.
    test.assertGreater(float(cap[3]), cap0[3])
    np.testing.assert_allclose(cap[4], cap[3], rtol=1.0e-5)
    np.testing.assert_allclose(q[4], q[3], rtol=1.0e-5)


def test_cam_clay_rotation_and_retry(test, device):
    """Rotate the prestress and leave accepted particle history intact on failure."""
    model, solver = _build_specimen(device, (1.6,), solver_name="jacobi")
    state = model.state()
    solver.reset(state)
    original_stress = np.diag([5_000.0, 5_000.0, 5_500.0])
    state.mpm.particle_stress.assign(original_stress[None].astype(np.float32))
    angular_increment = 0.03
    velocity_gradient = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    state.mpm.particle_qd_grad.assign(velocity_gradient[None] * (angular_increment / DT))
    solver.step(state, state, None, None, DT)
    angle = np.arctan(angular_increment)
    sine, cosine = np.sin(angle), np.cos(angle)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    actual_stress = state.mpm.particle_stress.numpy().copy()
    np.testing.assert_allclose(actual_stress[0], rotation @ original_stress @ rotation.T, atol=0.01)
    _, _, cap, v = _state_invariants(state)
    np.testing.assert_array_equal(cap, 1.6 * P0)
    np.testing.assert_allclose(v, _specific_volume(P0, 1.6 * P0), rtol=1.0e-6)

    # The implicit cap search is bounded, so this step fails in the volume check (or diverges).
    with test.assertRaisesRegex(RuntimeError, "specific volume|diverged"):
        _step(solver, state, np.array([1.5]), np.zeros(1))
    np.testing.assert_array_equal(state.mpm.particle_stress.numpy(), actual_stress)
    np.testing.assert_array_equal(state.mpm.cam_clay_preconsolidation_pressure.numpy(), cap)
    np.testing.assert_array_equal(state.mpm.cam_clay_specific_volume.numpy(), v)
    _step(solver, state, np.zeros(1), np.zeros(1))
    np.testing.assert_allclose(state.mpm.particle_stress.numpy(), actual_stress, atol=0.01)


def test_cam_clay_dynamic_particle(test, device):
    """Use elastic prestress to drive grid momentum in a dynamic PIC step."""
    model, solver = _build_specimen(device, (1.6,), mass=0.432)
    state = model.state()
    solver.step(state, state, None, None, 1.0e-3)
    p, _, cap, v = _state_invariants(state)
    test.assertGreater(float(p[0]), 0.0)
    test.assertLess(float(p[0]), P0)
    test.assertGreater(float(v[0]), _specific_volume(P0, 1.6 * P0))
    np.testing.assert_array_equal(cap, 1.6 * P0)
    test.assertGreater(float(np.trace(state.mpm.particle_qd_grad.numpy()[0])), 0.0)


def test_cam_clay_gimp(test, device):
    """Combine a particle's GIMP sub-points into one history that reaches the constant-volume critical state."""
    ocrs = np.array([1.6, 8.0])
    p_critical = P0 * (ocrs / 2.0) ** ((LAMBDA - KAPPA) / LAMBDA)
    plastic_volume_ratio = {}
    for scheme, offset in (("pic", 0.05), ("gimp", 0.1)):
        # At offset 0.1 each GIMP particle domain (edge 0.06) is split over the 8 cells around a grid node.
        # A kinematic particle split this way imposes a smaller velocity gradient than requested, so the
        # check uses the critical state, which does not depend on the amount of shear.
        model, solver = _build_specimen(device, ocrs, integration_scheme=scheme, offset=offset)
        state = model.state()
        for _i in range(90):
            _step(solver, state, np.zeros(2), np.full(2, 0.0025))
        if scheme == "gimp":
            cells = solver._scratchpad.particle_cells.numpy()
            np.testing.assert_array_equal((cells >= 0).sum(axis=1), 8)
        p, q, cap, v = _state_invariants(state)
        np.testing.assert_allclose(p, p_critical, rtol=0.02)
        np.testing.assert_allclose(q, M * p, rtol=1.0e-3)
        np.testing.assert_allclose(cap, 2.0 * p, rtol=1.0e-3)
        np.testing.assert_allclose(v, _specific_volume(P0, ocrs * P0), rtol=1.0e-6)
        # Elastic and plastic volume changes cancel at constant volume; summing a sub-point's update more
        # than once would break this.
        jp = state.mpm.particle_Jp.numpy().astype(np.float64)
        fe = state.mpm.particle_elastic_strain.numpy().astype(np.float64)
        np.testing.assert_allclose(np.linalg.det(fe) * jp, 1.0, atol=1.0e-3)
        plastic_volume_ratio[scheme] = jp
    test.assertTrue(np.all(np.abs(plastic_volume_ratio["pic"] - 1.0) > 2.0e-3))
    np.testing.assert_allclose(plastic_volume_ratio["gimp"], plastic_volume_ratio["pic"], rtol=1.0e-3)


class TestImplicitMPMCamClay(unittest.TestCase):
    pass


add_function_test(
    TestImplicitMPMCamClay, "test_cam_clay_isotropic", test_cam_clay_isotropic, devices=get_test_devices()
)
add_function_test(TestImplicitMPMCamClay, "test_cam_clay_drained", test_cam_clay_drained, devices=["cpu"])
add_function_test(
    TestImplicitMPMCamClay, "test_cam_clay_constant_volume", test_cam_clay_constant_volume, devices=["cpu"]
)
add_function_test(
    TestImplicitMPMCamClay, "test_cam_clay_softening_factor", test_cam_clay_softening_factor, devices=["cpu"]
)
add_function_test(
    TestImplicitMPMCamClay, "test_cam_clay_rotation_and_retry", test_cam_clay_rotation_and_retry, devices=["cpu"]
)
add_function_test(
    TestImplicitMPMCamClay, "test_cam_clay_dynamic_particle", test_cam_clay_dynamic_particle, devices=["cpu"]
)
add_function_test(TestImplicitMPMCamClay, "test_cam_clay_gimp", test_cam_clay_gimp, devices=["cpu"])
