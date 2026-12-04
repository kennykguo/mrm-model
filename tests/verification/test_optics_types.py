# verify safe rejection of incompatible ring workspace buffers.
from __future__ import annotations

import numpy as np
import pytest

from mrm.plant import optics


@pytest.fixture
def workspace_buffers():
    complex_workspace, real_workspace, _ = optics.assembly_ring_field_workspace(2)
    delays = np.full(2, 1e-12, dtype=np.float64)
    response = np.zeros((optics.RING_RESPONSE_ROW_COUNT, 2), dtype=np.float64)
    return (
        complex_workspace,
        real_workspace,
        delays,
        response,
    )


@pytest.mark.parametrize('position', range(4))
def test_workspace_validation_rejects_wrong_precision(workspace_buffers, position):
    buffers = list(workspace_buffers)
    dtype = np.complex64 if position == 0 else np.float32
    buffers[position] = buffers[position].astype(dtype)
    with pytest.raises(TypeError, match='storage'):
        optics._validation_ring_workspace_buffers(2, *buffers)


@pytest.mark.parametrize('position', range(4))
def test_workspace_validation_rejects_wrong_rank(workspace_buffers, position):
    buffers = list(workspace_buffers)
    buffers[position] = buffers[position][None] if position == 2 else buffers[position].ravel()
    with pytest.raises(ValueError, match='dimensional'):
        optics._validation_ring_workspace_buffers(2, *buffers)


@pytest.mark.parametrize('position', range(4))
def test_workspace_validation_rejects_short_line_capacity(workspace_buffers, position):
    buffers = list(workspace_buffers)
    buffers[position] = buffers[position][:1] if position == 2 else buffers[position][:, :1]
    with pytest.raises(ValueError, match='capacity'):
        optics._validation_ring_workspace_buffers(2, *buffers)


@pytest.mark.parametrize('position', [0, 1, 3])
def test_workspace_validation_rejects_missing_rows(workspace_buffers, position):
    buffers = list(workspace_buffers)
    buffers[position] = buffers[position][:-1]
    with pytest.raises(ValueError, match='rows'):
        optics._validation_ring_workspace_buffers(2, *buffers)


# valid strided views and reusable larger allocations keep working.
def test_workspace_validation_accepts_strided_capacity():
    complex_workspace, real_workspace, _ = optics.assembly_ring_field_workspace(6)
    delays = np.full(6, 1e-12, dtype=np.float64)
    response = np.zeros((optics.RING_RESPONSE_ROW_COUNT, 6), dtype=np.float64)
    optics._validation_ring_workspace_buffers(
        2,
        complex_workspace[:, ::2],
        real_workspace[:, ::2],
        delays[::2],
        response[:, ::2],
    )


@pytest.mark.parametrize('kernel', [optics.solver_ring_fields_at_all_laser_wavelengths, optics.solver_ring_fields_and_loss_phase_derivative_at_all_laser_wavelengths])
def test_staged_solver_checks_capacity_before_writing(workspace_buffers, kernel):
    complex_workspace, real_workspace, delays, response = workspace_buffers
    complex_workspace.fill(7 + 3j)
    real_workspace.fill(17)
    with pytest.raises(ValueError, match='capacity'):
        kernel(2, complex_workspace, real_workspace, delays, response[:, :1])
    np.testing.assert_array_equal(complex_workspace, 7 + 3j)
    np.testing.assert_array_equal(real_workspace, 17)


# the row entry point must check buffers before it populates workspace rows.
def test_ring_row_input_checks_capacity_before_writing(workspace_buffers):
    complex_workspace, real_workspace, delays, response = workspace_buffers
    complex_workspace.fill(7 + 3j)
    real_workspace.fill(17)
    with pytest.raises(ValueError, match='capacity'):
        optics.physics_evaluate_ring_response_per_input_watt(
            np.zeros(2),
            np.zeros(2),
            np.full(2, 0.1),
            np.full(2, 0.02),
            np.full(2, 0.95),
            delays,
            np.zeros(1, dtype=np.complex128),
            True,
            complex_workspace,
            real_workspace,
            response[:, :1],
        )
    np.testing.assert_array_equal(complex_workspace, 7 + 3j)
    np.testing.assert_array_equal(real_workspace, 17)
