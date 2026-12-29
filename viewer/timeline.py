"""Summarize programmed waveforms on the plant clock so even a one-tick fault remains visible."""
import numpy as np


def record_programmed_inputs(plant, record, inputs):
    """Save min, mean and max per target per window, plus the programmed value at reset."""
    signals = inputs["signals"]
    active = [s for s in signals if s["active"]]
    width = record["sd"]["dec"]
    frames = len(record["t_s"])
    arrays = plant.scen_arrays
    initial = arrays.assembly_disturbance_frame(ticks=np.array([0])).signals
    for s in signals:
        s["initial"] = np.asarray(initial[s["name"]][0, 0], float).tolist()
    names = [s["name"] for s in active]
    if names:
        for s in active:
            for stat in ("min", "max", "mean"):
                s[stat] = []
            s.pop("constant", None)
        for first in range(0, frames, max(1, 4096 // width)):
            count = min(frames - first, max(1, 4096 // width))
            ticks = np.arange(first * width + 1, (first + count) * width + 1)
            block = arrays.assembly_disturbance_frame(ticks=ticks, signals=names).signals
            for s in active:
                values = block[s["name"]][:, 0].reshape(count, width, -1)
                for stat in ("min", "max", "mean"):
                    s[stat].extend(getattr(values, stat)(axis=1).tolist())
        for s in active:
            low = np.minimum(np.min(s["min"], axis=0), s["initial"])
            high = np.maximum(np.max(s["max"], axis=0), s["initial"])
            if np.array_equal(low, high):
                s["constant"] = low.tolist()
                for stat in ("min", "max", "mean"):
                    del s[stat]
            else:
                s["range"] = [float(low.min()), float(high.max())]
    inputs["note"] = "Programmed values at reset and over each frame. Ranges include every plant tick."
    return inputs
