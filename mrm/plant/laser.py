# Laser frequencies, powers and repeatable source noise.
# frequency includes its grid value, static device error, slow linear/random drift, scenario offset, and optional laser.tune correction.
# power includes drift, scenario scaling, white relative intensity noise (RIN), and line enable.
# a controller must follow its assigned line even when that frequency changes.
# Brownian drift is evaluated from counter-RNG midpoint nodes on a fixed scenario-time grid.
# the path does not depend on stepping order, batch size, or thread count.
# rho_f and rho_p set the random-walk variance shared by lines from one module.
# RIN is independent between lines — an assumption.
# time compression speeds up slow drift, not RIN.
# RIN is averaged over the actual plant tick, with variance RIN/(2*dt_s).
# averaging it over a longer fixed window therefore preserves noise variance.
# drift uses the scenario seed and LASER_DRIFT stream.
# RIN uses the noise seed and LASER_RIN stream.
# static errors and per-line drift rates use the device seed and VARIATION stream.
# each draw retains its own tag or slot.
# LaserBank.cache_reset_laser_noise_paths does not redraw static device errors.
# 24-hour drift bounds are not measured rates.
# physics_drift_coefficients_from_daily_bound describes the assumed split into linear and random-walk components.
# assembly_interleaved_lightmatter_2026_grid records the published plan and unresolved grid limits.
# units are absolute optical frequency in Hz, power in W, and time in s.
# B denotes worlds and L lines.

# Channel directions, published laser limits and random stream identifiers.
from mrm.plant.light_source.constants import (
    DIRECTIONS, DIR_RX, DIR_TX, DRIFT_GRID_S_DEFAULT, LIGHTMATTER_2026_CENTER_M, LIGHTMATTER_2026_LINES_PER_DIRECTION,
    LIGHTMATTER_2026_OFFSET_HZ, LIGHTMATTER_2026_SPACING_HZ, L20_LAMBDAS_M, LASER_ACCURACY_DEMONSTRATED_HZ,
    LASER_ACCURACY_ROADMAP_HZ, LASER_ACCURACY_SPEC_HZ, LASER_DRIFT_24H_M, LASER_POWER_DRIFT_24H_FRAC,
    LEVY_DEPTH, POLS, POL_TE, POL_TM, SECONDS_PER_24H,
)

# Build line grids and map optical carriers to directions and source modules.
from mrm.plant.light_source.grid import (
    LineTable, assembly_duplex_l20_grid, assembly_interleaved_lightmatter_2026_grid, assembly_uniform_frequency_grid,
)

# Evaluate a repeatable Brownian drift path at a given scenario time.
from mrm.plant.light_source.drift import (
    cache_brownian_grid_endpoint, physics_brownian_path_at_node,
)

# Calculate each line’s frequency and emitted power at this tick.
from mrm.plant.light_source.emission import (
    physics_emit_laser_lines, physics_emit_laser_lines_for_world, physics_emit_laser_lines_parallel,
)

# Realize static line errors, drift rates and independent seed streams.
from mrm.plant.light_source.variation import (
    assembly_world_stream_keys, helper_broadcast_line_values, helper_broadcast_world_values,
    helper_device_uniform_draws, physics_drift_coefficients_from_daily_bound,
    physics_static_frequency_errors,
)

# Construct the laser hardware and advance its cached noise state.
from mrm.plant.light_source.hardware import (
    LaserBank, LaserHw,
)

__all__ = [
    'DIR_TX', 'DIR_RX', 'POL_TE', 'POL_TM', 'DIRECTIONS', 'POLS', 'LIGHTMATTER_2026_CENTER_M', 'LIGHTMATTER_2026_SPACING_HZ',
    'LIGHTMATTER_2026_OFFSET_HZ', 'LIGHTMATTER_2026_LINES_PER_DIRECTION', 'L20_LAMBDAS_M', 'LASER_ACCURACY_SPEC_HZ',
    'LASER_ACCURACY_DEMONSTRATED_HZ', 'LASER_ACCURACY_ROADMAP_HZ', 'LASER_DRIFT_24H_M',
    'LASER_POWER_DRIFT_24H_FRAC', 'SECONDS_PER_24H', 'DRIFT_GRID_S_DEFAULT', 'LEVY_DEPTH', 'LineTable',
    'assembly_interleaved_lightmatter_2026_grid', 'assembly_duplex_l20_grid', 'assembly_uniform_frequency_grid',
    'physics_brownian_path_at_node', 'physics_emit_laser_lines_for_world', 'physics_emit_laser_lines',
    'physics_emit_laser_lines_parallel', 'physics_static_frequency_errors',
    'physics_drift_coefficients_from_daily_bound', 'LaserHw', 'LaserBank',
    'cache_brownian_grid_endpoint', 'helper_broadcast_world_values', 'helper_broadcast_line_values',
    'assembly_world_stream_keys', 'helper_device_uniform_draws',
]
