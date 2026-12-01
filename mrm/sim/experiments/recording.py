"""Choose which physical signals and time windows an experiment records."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .settings import ExperimentError
from mrm.sim.scoring.fields import TR, TRUTH_FIELDS
from mrm.sim.scoring.records import REDUCERS, RecordSpec, validation_record_window_ticks

# records
# the standard record of a run - (Truth field, reducer)
_STANDARD_RECORDS = (("detuning_m", "mean"), ("detuning_m", "min"), ("detuning_m", "max"), ("reloma", "mean"),
                     ("oracle_reloma", "mean"), ("heater_code", "last"), ("monitor_code", "last"),
                     ("i_monitor_a", "mean"), ("t_ring_k", "mean"), ("line_on", "last"))


# smallest multiple of the controller period that keeps a record at <= max_samples windows.
def helper_record_window_ticks(
    n_ticks: int,  # n_ticks = duration (ticks) - number of plant clock intervals in the complete experiment - type int scalar
    period_ticks: int,  # period_ticks = period (ticks) - plant clock intervals between controller updates - type int scalar
    max_samples: int = 10000,  # max_samples = limit (windows) - upper bound on the number of completed samples for one channel - type int scalar
) -> (
    int  # return = width (ticks) - smallest whole-controller-period width that meets the sample limit - type int scalar
):
    # The recorder closes only complete windows. Round the requested span up to whole controller periods.
    period = validation_record_window_ticks(period_ticks)
    limit = validation_record_window_ticks(max_samples)
    span = max(1, n_ticks)
    # Integer ceiling division stays exact even for runs longer than a floating-point tick count could represent.
    periods_per_window = (span + period * limit - 1) // (period * limit)
    # Return the corresponding number of plant ticks for the recording table.
    return period * periods_per_window


# build the standard Truth records for a run.
# record detuning in m with mean, min and max reducers.
# Also record relOMA, oracle relOMA, heater and monitor codes, monitor current in A, ring temperature in K and line identity.
# use a whole number of controller periods per window and keep at most 10 000 windows.
def assembly_standard_records(
    n_ticks: int,  # n_ticks = duration (ticks) - number of plant clock intervals in the complete experiment - type int scalar
    period_ticks: int,  # period_ticks = period (ticks) - plant clock intervals between controller updates - type int scalar
) -> (
    list[RecordSpec]  # return = channels (1) - default experiment channels and how each completes its recording windows - type list[RecordSpec]
):
    dec = helper_record_window_ticks(n_ticks, period_ticks)
    return [RecordSpec(ch, dec, red) for ch, red in _STANDARD_RECORDS]


# convert experiment.record entries to RecordSpec objects.
# accept channel/decimation/reducer mappings or 'field@dec:reducer' strings.
# Decimation is in plant ticks.
# `auto` chooses whole controller periods and at most 10 000 windows.
# `envelope` creates min and max records.
def assembly_experiment_records(
    spec: Sequence[str | Mapping[str, Any]] | None,  # spec = requests (1) - experiment entries naming a channel, window width and reduction - type Sequence[str | Mapping[str, Any]] | None
    *,
    n_ticks: int,  # n_ticks = duration (ticks) - number of plant clock intervals in the complete experiment - type int scalar
    period_ticks: int,  # period_ticks = period (ticks) - plant clock intervals between controller updates - type int scalar
) -> (
    list[RecordSpec]  # return = channels (1) - unique recording requests with exact integer widths and explicit reducers - type list[RecordSpec]
):
    out: list[RecordSpec] = []
    seen = set()
    # Each entry requests an independently named signal and averaging window.
    for r in spec or []:
        # YAML mappings can spell out the signal, number of ticks and treatment of their samples.
        if isinstance(r, Mapping):
            # Check supplied keys against the three fields the recorder actually reads.
            unknown = r.keys() - {"channel", "decimation", "reducer"}
            # An extra key may be a misspelled sampling choice.
            if unknown:
                # Report that field before accepting defaults and plotting a different quantity.
                raise ExperimentError(f"experiment.record: unknown fields {sorted(map(str, unknown))}")
            ch, dec, red = r.get("channel"), r.get("decimation", "auto"), r.get("reducer", "mean")
        # Short strings encode the same choices as channel@ticks:reducer.
        elif isinstance(r, str):
            ch, _, rest = r.partition("@")
            # Without an explicit window, align the samples with the controller period and use their mean.
            dec, _, red = rest.partition(":") if rest else ("auto", "", "mean")
            red = red or "mean"
            dec = dec or "auto"
        else:
            # The recorder needs a channel name or a mapping that identifies a channel.
            raise ExperimentError(f"experiment.record entry {r!r}: a 'field@dec:reducer' string or a mapping")
        # Only named physical Truth fields are available at every recording tick.
        if not isinstance(ch, str) or ch not in TR:
            # Show the valid signal names so the requested experiment can be corrected.
            raise ExperimentError(f"experiment.record: {ch!r} is not a Truth field; known: {list(TRUTH_FIELDS)}")
        # Convert the width before starting the simulation so invalid windows fail at the input file.
        try:
            # Automatic width targets at most 10,000 samples. A supplied width is an exact tick count.
            d = helper_record_window_ticks(n_ticks, period_ticks) if dec in ("auto", None) else validation_record_window_ticks(dec)
        except ValueError as error:
            # Preserve the numerical reason while identifying the experiment section containing the error.
            raise ExperimentError(f"experiment.record: {error}") from error
        # An envelope stores both extrema because a mean can hide a short excursion.
        reds = ("min", "max") if red == "envelope" else (red,)
        # A minimum and maximum occupy separate named channels in the trace.
        for rr in reds:
            # The native recorder has a fixed set of reductions for completed windows.
            if rr not in REDUCERS:
                # Report the requested spelling alongside the supported choices.
                raise ExperimentError(f"experiment.record: reducer {red!r} (mean | min | max | last | envelope)")
            rs = RecordSpec(ch, d, rr)
            # Overlapping requests can name the same signal, interval and reduction. Store it once.
            if rs.packing_record_key not in seen:
                seen.add(rs.packing_record_key)
                out.append(rs)
    return out
