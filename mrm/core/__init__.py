# share timing, channel layouts, and repeatable random draws across the model.
# read timing.py first for integer ticks, controller-edge order, and delayed samples.
# channels.py defines named plant/controller ports and the flat int64 compiled interface.
# rng.py supplies Philox draws keyed by seed, stream, ring, tick, and slot.
# these foundations do not import plant, simulation, or controller modules.
