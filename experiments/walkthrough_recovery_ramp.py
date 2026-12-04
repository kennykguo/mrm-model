"""A drive interruption followed by a gradual recovery. Times are in seconds."""
from mrm.scenarios import generators


def gradual_recovery(*, rings, t_on_s, t_off_s, residual_swing, recovery_s=0.002):
    """Use the pulse experiment's ring, timing and swing settings. Add a linear recovery."""
    if not 0 <= t_on_s < t_off_s or recovery_s <= 0:
        raise ValueError("use 0 <= t_on_s < t_off_s and a positive recovery_s")
    if not 0 <= residual_swing <= 1:
        raise ValueError("residual_swing is a fraction between zero and one")

    # Two values at the same time make a vertical edge. Distinct times make a ramp.
    swing = generators.assembly_linear_table(
        "data.swing_scale",
        [0.0, t_on_s, t_on_s, t_off_s, t_off_s + recovery_s],
        [1.0, 1.0, residual_swing, residual_swing, 1.0],
        absolute=True,
        elements=tuple(rings),
        label="drive_recovery",
        note="Assumed recovery shape for the worked experiment.",
    )
    return generators.Scenario(name="gradual_recovery", components=(swing,))
