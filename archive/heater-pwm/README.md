# archived heater driver

the G26 slides show a stabilizer command near 49,300. that requires at least 16 command bits. the slides do not identify the analog circuit or measure its effective resolution. the nominal simulator maps each 16-bit command to one voltage, including the configured DAC errors, latency, slew and settling time.

patent US11409045B2 describes another way to obtain fine control. an 8-bit DAC switches between two adjacent voltage levels for different fractions of a 2.56 μs period. the former model computed the time average of squared voltage because a resistor dissipates power in proportion to voltage squared. it could also resolve the fraction of each tick spent at the higher voltage. the nominal G26 simulation did not use this path.

- [original driver calculations](driver.py) — code transfer, clock counting and estimated temperature ripple
- [historical controller comparisons](controller-rankings.json.gz) — the two original mixed-world rankings, including their run metadata. the stored population averages cannot be separated by driver
- [restoration patch](restore.patch.gz) — the removed integration, presets, checks and documentary references

to inspect or recover the integration, use a separate checkout of the commit that archived this driver. run `gzip -dc archive/heater-pwm/restore.patch.gz | git apply --check` before applying it. the patch also restores the prior report caches. after applying it, regenerate the parameter table, variable map and source index.
