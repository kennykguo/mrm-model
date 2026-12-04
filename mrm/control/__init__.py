# build controllers that read sensor codes and return device commands.
# reset receives ControllerSpec with hardware limits, timing, and permitted device information.
# each update receives Observation with sensor readings and applied settings.
# the controller returns integer commands, such as heater and bias DAC codes.
# api.py defines observations, actions, checks, adapters, and the compiled interface.
# registry.py selects controllers.
# knowledge.py limits their device information.
# calibration.py runs startup heater sweeps and identifies laser lines.
# models.py predicts small heater changes from the nominal design.
# baselines/ contains acquisition, lock, and bank-supervision controllers.
# fxp.py implements fixed-point arithmetic and the reference PI controller.
# lfsr.py generates repeatable test sequences.
# cli.py serves golden, bridge, and vectors commands.
# use sensors and device properties allowed by ControllerSpec.
# do not read hidden simulation state.
# interface, registry, knowledge, fixed-point, and sequence modules do not import the plant, simulator, or validation oracle.
# models.py uses static plant equations with nominal parameters only.
