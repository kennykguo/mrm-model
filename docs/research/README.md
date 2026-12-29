# Research notes

These are working notes from October 2026. They hold the evidence behind the device values: what was read, what it said, and where sources disagree. They are long, dense and written for checking a specific number. **They are not an introduction.** For that, use the [learning pages](../README.md#learn-the-model).

| Note | What it covers | Main findings |
| --- | --- | --- |
| [01 Published device data](01_LIGHTMATTER_PUBLIC.md) | Everything public about Lightmatter's rings, heaters and monitors, and the foundry process | The process is GlobalFoundries 45SPCLO, with a 160 nm silicon layer. Many device values are not public. |
| [02 Materials](02_MATERIALS.md) | Silicon, oxide, germanium and metals near 1310 nm, 0 to 125 °C | Silicon's index change per degree is larger than the commonly quoted value, and grows 17% over this range |
| [03 Ring equations](03_MRM_COMPACT_MODELS.md) | Simplified models of a ring modulator | Which simplifications hold, and how large their errors are |
| [04 Heat and control](04_THERMAL_AND_CONTROL.md) | Measured heat speeds, disturbances and published locking methods | The source of the heat speeds and controllers used here |
| [05 Tools](05_TOOLS.md) | Free optical and thermal solvers, installed and compared | Solvers agree on simple shapes and differ on tight bends |
| [06 Audit of the starting model](06_TEXTBOOK_AUDIT.md) | Checks of the private course notes this model grew from | Which formulas were kept, corrected or dropped |
| [07 Design review](07_DESIGN_CRITIQUE.md) | Four reviews of the first design, merged | Why self-heating is always on, and why eight measurements were set aside |

## Shorthand used in the notes

| You see | It means |
| --- | --- |
| Lightmatter 2025, Lightmatter 2026 | Lightmatter's 2025 test chip and 2026 eight-ring transmitter |
| `REF`, "the textbook" | The private course notes the project started from |
| `[R01]` to `[R06]` | Notes 01 to 06 in this folder |
| `P0`, `P1`, `P2` | Priority of a suggestion: essential, important, optional |
| `D1`, `D2`, ... | Numbered decisions in note 07 |
| `[PHY]`, `[CTRL]`, `[ARCH]`, `[VAL]` | Which reviewer said it: physics, control, software or validation |
| `VAL-…`, `CAL-…`, `BND-…` | Measurement codes. [Glossary](../GLOSSARY.md#measurement-codes) |

Some notes mention scripts and files that were removed from the repository or kept only on the author's machine.
