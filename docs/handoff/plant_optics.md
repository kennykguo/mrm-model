# Which phase does the ring solver use?

The optical field accumulates phase as it travels around a ring. A coupler can also change the phase of the light that stays in the ring. The model adds the two couplers’ phase contributions, `psi`, to the propagation phase, `phi`. A resonance occurs when their sum equals an integer number of full turns. [Ring field equations](../../mrm/plant/optical/fields.py)

The extraction compares the ring-side transmission with propagation through an uncoupled bend of the same length. With the field convention used by this solver, the additional phase in radians is `-angle(t_ring)` for each coupler. The saved coupler table records this convention. [Extraction](../../mrm/params/extraction/coupling.py) · [Mode and coupler evidence](../guide/evidence/main.pdf)

The October integration note lists earlier Python entry points and the retired optical model. [Archived integration note](../../archive/docs/handoff/plant_optics.md)
