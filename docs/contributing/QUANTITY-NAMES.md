# Physical quantity names

How to name a physical quantity in the code. General naming rules are in the [code style](CODE-STYLE.md).

## Rules

- Name the quantity that the expression gives. State its symbol and units in the comment.
- Use the same name for the same quantity in the scalar, staged, cached and reference calculations.
- Prefer a long name to an abbreviation that the reader must decode from a comment.
- Keep equation symbols in the input and output comments, even when code names are longer.
- Keep conventional matrix names when their state-space role is clear.

## Derivatives

- Name both the numerator and the differentiation variable. `d_absorbed_power_d_ring_temp` differs from `d_absorbed_power_d_detuning`.
- Use a bound name when the value bounds a derivative and does not evaluate it.

## Storage layouts

- A row constant names both the row and the stored quantity, such as `RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION`.
- Workspace row constants distinguish `COMPLEX_WORKSPACE` from `CLOCKWISE`.
- Derivative row constants identify round-trip phase as the independent variable.
- Packed-header names include `HEADER_INDEX`, cache indices include `CACHE_FIELD`, and view indices include `VIEW_INDEX`.
- Group the storage layouts and their counts at the top of the module, after the imports.
- The index cast is `_as_unsigned_array_index`. It keeps the original unsigned 64-bit representation.

## Compatibility

- Keep public keyword arguments, recorded field names, configuration keys and packed array layouts compatible.
- Reflow long code expressions without changing operation order or wrapping comment statements.

## Reference names

| Quantity | Code name | Meaning |
| --- | --- | --- |
| $`p=e^{-(\xi+i\phi)/4}`$ | `quarter_propagation` | Complex field propagation factor |
| $`\partial p/\partial\phi`$ | `d_quarter_propagation_dphi` | Propagation derivative per radian |
| $`\xi=-\ln(a_{\mathrm{rt}})`$ | `round_trip_field_loss_exponent` | Dimensionless field attenuation exponent |
| $`a_{\mathrm{rt}}=e^{-\xi}`$ | `round_trip_field_transmission` | Retained field amplitude per trip |
| $`\rho`$ | `scatterer_reflection` | Complex field reflection coefficient |
| $`\lvert\rho\rvert^2`$ | `scatterer_reflectance` | Reflected power fraction |
| $`b_{\mathrm{cw}}`$ | `cw_derivative_rhs` | Clockwise right-hand-side entry in the field phase derivative equation |
| $`b_{\mathrm{ccw}}`$ | `ccw_derivative_rhs` | Counter-clockwise entry in the same equation |
| $`\kappa/2+i\Delta`$ | `complex_mode_decay_rate_per_s` | Field decay and phase evolution |
| $`P_{\mathrm{circ}}/P_{\mathrm{in}}`$ | `circulating_power_ratio` | Circulating power relative to input power |
| $`e^{-h/\tau}`$ | `state_retention` | Thermal state fraction retained over a step |
| $`S_{\mathrm{shot}}`$ | `shot_noise_psd_a2_per_hz` | One-sided shot noise power density |
