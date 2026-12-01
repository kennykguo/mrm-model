"""Convert each device's hardware delays to the plant clock and verify the stored tick counts."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from mrm.params.device_relations.quantities import (
    LATENCY_OWNERS, OverdeterminedError, RelationContext, UnderdeterminedError,
)


# Apply the manufactured timing scale before rounding to the nearest edge of the plant clock.
def packing_scaled_delay_ticks(
    delay_s: ArrayLike,  # delay_s = delay (s) - nominal physical latency, scalar or broadcast across devices and channels - type ArrayLike
    scale: ArrayLike,  # scale = factor (1) - manufacturing multiplier broadcast against the nominal latency - type ArrayLike
    tick_s: float,  # tick_s = period (s) - duration of one plant step - type float scalar
    channel: str,  # channel = link (1) - channel named in a delay error - type str scalar
) -> (
    np.ndarray  # return = delivery (ticks) - signed integer edge counts with the broadcast shape of the delay and scale - type np.ndarray
):
    delay = np.asarray(delay_s, dtype=float)
    multiplier = np.asarray(scale, dtype=float)
    # A physical delay and its multiplier may be zero. A clock period must span positive time.
    if not (np.isfinite(tick_s) and tick_s > 0 and np.all(np.isfinite(delay) & (delay >= 0))
            and np.all(np.isfinite(multiplier) & (multiplier >= 0))):
        raise ValueError(f"{channel}: expected a finite nonnegative delay and latency scale and a positive finite plant tick")
    # A half-tick is equidistant from two clock edges. Use the even edge, as in the device timing specification.
    with np.errstate(over="ignore"):
        # Scale the nominal seconds for this world, divide by seconds per tick and round once.
        rounded = np.rint(delay * multiplier / tick_s)
    # 2**63 is the first positive tick that signed 64-bit storage cannot represent.
    if np.any(rounded >= 2**63):
        raise ValueError(f"{channel}: delay exceeds the int64 plant tick range")
    return rounded.astype(np.int64)


# Store the delivery delay on every configured converter or actuator of each device.
def assembly_channel_delays(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - store one clock delay and its inputs for each configured link - type None
):
    name = "R5_latency"
    # Delay in seconds becomes a number of clock edges only after the plant step is known.
    if ctx.dt is None:
        raise UnderdeterminedError(f"{name}: sim.dt_plant_s is required")
    # Retain the clock and the actual draw so the reported closure can be checked from the saved values alone.
    ctx.vals["sim.dt_plant_s"] = np.full_like(np.asarray(ctx.latency_scale, dtype=float), ctx.dt)
    ctx.vals["timing.latency_scale"] = np.asarray(ctx.latency_scale, dtype=float)
    owners: dict[str, str] = {}
    # One converter delay belongs to exactly one link. Temperature sensors have their own channel table.
    for channel, key in LATENCY_OWNERS.items():
        # A delay may contribute only once to the end-to-end path.
        if key in owners:
            # Two named owners would apply the same latency twice.
            raise OverdeterminedError(f"{name}: {key} owns two channels ({owners[key]}, {channel})")
        owners[key] = channel
        # Devices can omit optional links such as the heater readback converter.
        if ctx.helper_has_value(key):
            ticks = packing_scaled_delay_ticks(ctx.vals[key], ctx.latency_scale, ctx.dt, channel)
            ctx.packing_derived_value(f"derived.timing.{channel}.latency_ticks", ticks, name,
                (key, "timing.latency_scale", "sim.dt_plant_s"), "round(latency_s * latency_scale / dt_plant_s)",
                tex=r"\mathrm{round}\!\left(\frac{\text{latency} \times \text{latency scale}}{\Delta t}\right)")


# Compare saved channel delays with an independent conversion using the saved world scale and clock.
def validation_latency_residual(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - zero when all saved delays match their clock, one for an incorrect edge - type float scalar
):
    tick = v["sim.dt_plant_s"]
    scale = v["timing.latency_scale"]
    # Delay errors are discrete. A single wrong edge fails the closure check even on a very long schedule.
    for channel, key in LATENCY_OWNERS.items():
        # Optional channels contribute a delay check only on hardware that includes them.
        if key in v:
            # Multiplying measured seconds by the world scale and dividing by the saved clock locates the expected delivery edge.
            expected = np.rint(v[key] * scale / tick)
            # The entire batch must have the expected tick counts and physical channel shape.
            if not np.array_equal(v[f"derived.timing.{channel}.latency_ticks"], expected):
                # One differing edge already violates the discrete timing constraint.
                return 1.0
    return 0.0
