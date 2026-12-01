# Convert time, sample tables and random increments into the units used by the tick evaluator.
from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from mrm.core.timing import TICK_ATOL

from ..components import Component
from ..signals import ScenarioError
from .layout import ComponentRun


# Keep true fractional ticks. Correct only round-off introduced by the seconds-to-ticks conversion.
def packing_profile_ticks(
    seconds: ArrayLike,  # seconds = times (s) - physical times with the scalar or array shape supplied by the author - type ArrayLike
    dt_s: float,  # dt_s = dt (s) - elapsed physical time per plant tick - type float scalar
) -> (
    np.ndarray  # return = times (ticks) - float64 array with the same shape as seconds, including a zero-dimensional array for a scalar - type np.ndarray
):
    # Divide each physical time by the plant period. Fractional results describe events between consecutive plant samples.
    ticks = np.asarray(seconds, dtype=np.float64) / dt_s
    nearest = np.rint(ticks)
    difference = np.zeros_like(ticks)
    np.subtract(ticks, nearest, out=difference, where=np.isfinite(ticks))
    tolerance = TICK_ATOL + 4.0 * np.finfo(np.float64).eps * np.abs(ticks)
    return np.where((nearest != 0.0) & (np.abs(difference) <= tolerance), nearest, ticks)


# Change only the parameter slots representing a duration. Optical wavelengths, sampled levels and gains keep their units.
def packing_profile_parameters(
    component: Component,  # component = waveform (signal units) - shape, physical signal, samples and timing of this disturbance - type Component
    dt_s: float,  # dt_s = dt (s) - elapsed physical time per plant tick - type float scalar
) -> (
    np.ndarray  # return = parameters (kind units) - five waveform settings of shape (5,) with time slots converted to the plant clock - type np.ndarray
):
    parameters = np.array(component.params)
    # A trapezoid and an optical wavelength scan reserve their first three parameters for rise, high and fall durations.
    if component.kind in ("trapezoid", "wavelength_sweep"):
        parameters[:3] = packing_profile_ticks(parameters[:3], dt_s)
        period_ticks = float(packing_profile_ticks(component.period_s, dt_s))
        # Independent roundoff at the three boundaries can make their sum slightly exceed the period.
        excess = sum(parameters[:3]) - period_ticks
        # Only remove an excess. A positive remainder represents a real low plateau.
        if excess > 0:
            # Shorten the last ramp by the excess without giving it negative duration.
            parameters[2] = max(0.0, parameters[2] - excess)
    # A walk advances once per knot. Its physical drift and diffusion must be expressed per such increment.
    elif component.kind == "random_walk":
        knot = float(packing_profile_ticks(parameters[0], dt_s))
        # Standard deviation grows with the square root of elapsed time, whereas mean drift grows in proportion to that time.
        parameters[:3] = (knot, parameters[1] * math.sqrt(knot * dt_s), parameters[2] * knot * dt_s)
    # A smooth step, held random level or regularly sampled table stores a single time interval in slot zero.
    elif component.kind in ("smooth_step", "random_levels", "sampled"):
        parameters[0] = packing_profile_ticks(parameters[0], dt_s)
    return parameters


# Pack the time and value columns for one contiguous group of addressed elements.
def packing_component_table(
    run: ComponentRun,  # run = selection (1) - one component and its contiguous group of addressed elements - type ComponentRun
    rows: int,  # rows = rows (worlds) - one for shared inputs or the number of worlds with distinct values - type int scalar
    dt_s: float,  # dt_s = dt (s) - elapsed physical time per plant tick - type float scalar
) -> tuple[
    np.ndarray | None,  # return[0] = table (mixed units) - packed shape (rows, columns) where rows is the number of physical input rows and columns counts sample times and values, or None for an analytic profile - type np.ndarray | None
    int,  # return[1] = points (samples) - count of knots, regular samples or random choices in each series - type int scalar
    bool,  # return[2] = per_element (1) - whether different physically addressed elements have distinct samples - type bool scalar
]:
    component = run.component
    # A discrete random level needs the list of allowed values but no sample timestamps.
    if component.kind == "random_levels" and component.dist == "choice":
        choices = np.asarray(component.table_v).ravel()
        # All worlds share the choice list and use their own stream keys to select from it.
        return (
            np.broadcast_to(choices, (rows, choices.size)),
            choices.size,
            False,
        )
    # A formula-driven waveform stores its few parameters directly in the component record.
    if component.kind not in ("pwl", "sampled"):
        # A null table and length zero tell the compiler to allocate no table space.
        return (
            None,
            0,
            False,
        )
    values = np.asarray(component.table_v, dtype=np.float64)
    # One-dimensional values describe time samples shared by all worlds and elements.
    if values.ndim == 1:
        values = values[None, None, :]
    # Two dimensions represent worlds and time with one common trace for the addressed elements.
    elif values.ndim == 2:
        values = values[:, None, :]
    per_element = values.shape[1] > 1
    # Separate element rows must follow the author's selection order when physical columns are grouped by address.
    if per_element:
        # Check the table against the original selection, which can be wider than the contiguous group being packed.
        if values.shape[1] != run.selection_count:
            # Without an exact match there is no unique time series for every selected element.
            raise ScenarioError(f"{component.label or component.kind}: per-element table has {values.shape[1]} rows "
                                f"but the component covers {run.selection_count} elements")
        values = values[:, run.positions, :]
    points = values.shape[-1]
    packed = np.broadcast_to(values, (rows, *values.shape[1:])).reshape(rows, -1)
    # An irregular table stores its times first. A regularly sampled trace already stores its spacing in the parameter record.
    if component.kind == "pwl":
        ticks = packing_profile_ticks(component.table_t, dt_s)
        packed = np.concatenate((np.broadcast_to(ticks, (rows, points)), packed), axis=1)
    return (
        packed,
        points,
        per_element,
    )
