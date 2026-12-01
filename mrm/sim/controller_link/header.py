# Emit the matching channel declarations for an external controller.
from __future__ import annotations

from typing import Sequence

import numpy as np

from mrm.control.api import ControllerSpec
from mrm.sim.controller_link.wire import (
    _HELLO_FIXED,
    _READY,
    KIND,
    PROTOCOL_VERSION,
    BridgeError,
    FrameLayout,
)


# return the interface with only framed sensors visible and channel IDs retained.
# keep actuators unchanged.
# a compiled controller then packs only sensor fields that its observation frame can supply.
def assembly_framed_spec(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    sensors: Sequence[str],  # sensors = names (1) - sensor channels carried by the observation frame - type Sequence[str]
) -> ControllerSpec:  # return = spec (mixed units) - interface exposing only the framed sensors and every actuator, with the original channel IDs - type ControllerSpec
    import dataclasses

    from mrm.core.channels import assembly_packet_layout
    keep = set(sensors)
    channels = {n: c for n, c in spec.channels.items() if c.kind == "actuator" or n in keep}
    # when the frame carries every sensor, the original interface already matches.
    if len(channels) == len(spec.channels):
        return spec
    # rebuild the packet layout for the remaining channels with their original channel IDs.
    abi =assembly_packet_layout(channels, spec.helper_dimensions, spec.bindings, obs_ids={f.name: f.ch_id for f in spec.layout.obs},
                          act_ids={f.name: f.ch_id for f in spec.layout.act})
    return dataclasses.replace(spec, channels=channels, layout=abi)


# build the unsampled controller interface using the same rules as the runner.
# include scenario drives and offsets because they determine actuator ownership.
# both peers need the same config, scenario, and batch for matching fingerprints.
# scenario may be None for the config selection, a registry name, or a Scenario.
def assembly_controller_spec(
    cfg: object,  # cfg = design (mixed units) - preset name or YAML path to load, or an already loaded device configuration - type object
    scenario: object = None,  # scenario = scenario (1) - None for the configured scenario, a registry name, or a Scenario - type object
    batch: int = 1,  # batch = B (worlds) - number of independent simulated devices - type int scalar
) -> ControllerSpec:  # return = spec (mixed units) - checked interface description for this configuration and scenario - type ControllerSpec
    from mrm import params
    from mrm.scenarios import registry as scenario_registry
    from mrm.scenarios.generators import Scenario
    # a string names a configuration to load, while a loaded configuration is used as given.
    cfg_loaded = params.io_load_device(cfg) if isinstance(cfg, str) else cfg
    # None selects the scenario that the configuration declares.
    if scenario is None:
        scenario_object = scenario_registry.assembly_scenario_from_config(cfg_loaded)
    elif isinstance(scenario, str):  # a string names a registered scenario.
        scenario_object = scenario_registry.assembly_named_scenario(scenario)
    elif isinstance(scenario, Scenario):  # a scenario object is used as given.
        scenario_object = scenario
    else:  # no other value identifies a scenario.
        raise TypeError(f"scenario must be None, a name or a Scenario, got {type(scenario).__name__}")
    # scenario drives and offsets determine actuator ownership.
    return ControllerSpec.assembly_from_config(cfg_loaded, n_batch=int(batch), nominal=cfg_loaded,
        scenario_drives=scenario_object.helper_owned_actuators,
                                      scenario_offsets=scenario_object.helper_offset_actuators)


# C side
# a channel name as a C macro name part — 'tx.heater.applied' -> 'TX_HEATER_APPLIED'.
def _helper_c_macro_name(
    name: str,  # name = channel (1) - dotted channel name such as tx.heater.applied - type str
) -> str:  # return = macro (1) - upper-case name with each non-alphanumeric character replaced by an underscore - type str
    # letters and digits are valid in a C identifier, while dots and other punctuation are not.
    return "".join(ch if ch.isalnum() else "_" for ch in name).upper()


# generate C protocol constants, field macros, and little-endian accessors.
# include byte offsets, element sizes and counts, signedness, channel ranges, flag bits, and write-mask bits.
# `spec_fingerprint` also binds the generated header to interface timing and knowledge settings, beyond the frame layout.
# the C example checks that optional fingerprint during HELLO.
def assembly_c_header(
    layout: FrameLayout,  # layout = frame (bytes) - wire layout of the observation and action records - type FrameLayout
    *,
    guard: str = "MRM_BRIDGE_H",  # guard = macro (1) - include-guard macro name of the generated header - type str
    spec_fingerprint: str | None = None,  # spec_fingerprint = fingerprint (1) - ControllerSpec fingerprint for the C peer to compare during HELLO, or None to omit it - type str | None
) -> str:  # return = header (1) - text of the generated C header - type str
    lines = [f"/* generated by mrm.sim.bridge: protocol {PROTOCOL_VERSION}, layout {layout.helper_layout_fingerprint()} "
             f"(profile {layout.profile}). Do not edit; regenerate with `mrm bridge c-header`. */",
             f"#ifndef {guard}", f"#define {guard}", "#include <stdint.h>", "#include <string.h>", "",
             f"#define MRMB_VERSION {PROTOCOL_VERSION}", "#define MRMB_MAGIC0 0x4D /* 'M' */",
             "#define MRMB_MAGIC1 0x42 /* 'B' */", "#define MRMB_HEADER_BYTES 8"]
    lines += [f"#define MRMB_KIND_{k} {v}" for k, v in KIND.items()]
    # the spec fingerprint is optional; without it the C peer checks only the layout fingerprint.
    if spec_fingerprint is not None:
        spec_fp = str(spec_fingerprint)
        # the fingerprint must fit the 16-byte spec fingerprint field of HELLO.
        if len(spec_fp.encode()) > 16 or not spec_fp.isalnum():
            raise BridgeError(f"spec fingerprint {spec_fp!r}: expected at most 16 hex digits")
        lines.append(f'#define MRMB_SPEC_FP "{spec_fp}"')
    lines += [f'#define MRMB_LAYOUT_FP "{layout.helper_layout_fingerprint()}"', f"#define MRMB_B {layout.n_batch}",
              f"#define MRMB_N {layout.n_rings}", f"#define MRMB_OBS_RECORD_BYTES {layout.obs_record_bytes}",
              f"#define MRMB_ACT_RECORD_BYTES {layout.act_record_bytes}",
              f"#define MRMB_OBS_PAYLOAD_BYTES {layout.packing_obs_payload_bytes} /* u64 tick + B records */",
              f"#define MRMB_ACT_PAYLOAD_BYTES {layout.packing_act_payload_bytes} /* u64 tick, u32 mask, u32 0, B records */",
              f"#define MRMB_HELLO_FIXED_BYTES {_HELLO_FIXED.size}", f"#define MRMB_READY_BYTES {_READY.size}", "",
              "/* observation fields: byte offset in a world record, element count, bytes per element, signed */"]
    # each observation field publishes its byte offset, element count, element size and signedness.
    for field_info in layout.obs_fields:
        macro = _helper_c_macro_name(field_info.name)
        wire = np.dtype(field_info.dtype)
        lines += [f"#define MRMB_OBS_{macro}_OFF {field_info.offset}",
            f"#define MRMB_OBS_{macro}_COUNT {field_info.count}",
                  f"#define MRMB_OBS_{macro}_BYTES {wire.itemsize}",
                  f"#define MRMB_OBS_{macro}_SIGNED {int(wire.kind == 'i')}"]
        # the flags and dflags words are not channels, so only channel fields have a range.
        if field_info.name in layout.channels:
            channel = layout.channels[field_info.name]
            lines += [f"#define MRMB_OBS_{macro}_MIN INT64_C({int(channel.min)})",
                      f"#define MRMB_OBS_{macro}_MAX INT64_C({int(channel.max)})"]
    lines += ["", "/* flag bits (group FLAGS: one word per ring; DFLAGS: one word per world) */"]
    # each bit macro names its word group, channel and role as a value or new-sample bit.
    for b in layout.flag_bits:
        lines.append(f"#define MRMB_{b.group.upper()}_{_helper_c_macro_name(b.channel)}_{b.what.upper()}_BIT {b.bit}")
    lines += ["", "/* action fields; MRMB_ACT_<X>_MASK_BIT is its bit in write_mask */"]
    # action fields also publish their range, and field position j is their write-mask bit.
    for j, field_info in enumerate(layout.act_fields):
        macro = _helper_c_macro_name(field_info.name)
        wire = np.dtype(field_info.dtype)
        lines += [f"#define MRMB_ACT_{macro}_OFF {field_info.offset}",
            f"#define MRMB_ACT_{macro}_COUNT {field_info.count}",
                  f"#define MRMB_ACT_{macro}_BYTES {wire.itemsize}",
                  f"#define MRMB_ACT_{macro}_SIGNED {int(wire.kind == 'i')}",
                  f"#define MRMB_ACT_{macro}_MIN INT64_C({int(layout.channels[field_info.name].min)})",
                  f"#define MRMB_ACT_{macro}_MAX INT64_C({int(layout.channels[field_info.name].max)})",
                  f"#define MRMB_ACT_{macro}_MASK_BIT {j}"]
    lines += ["",
              "static inline uint64_t mrmb_get_u(const uint8_t *p, int nbytes) {",
              "    uint64_t v = 0; for (int i = nbytes - 1; i >= 0; --i) v = (v << 8) | p[i]; return v; }",
              "static inline int64_t mrmb_get(const uint8_t *p, int nbytes, int is_signed) {",
              "    uint64_t v = mrmb_get_u(p, nbytes);",
              "    if (is_signed && nbytes < 8 && (v >> (8 * nbytes - 1)) & 1u) "
              "v |= ~((UINT64_C(1) << (8 * nbytes)) - 1u);",
              "    return (int64_t)v; }",
              "static inline void mrmb_put(uint8_t *p, int nbytes, int64_t x) {",
              "    uint64_t v = (uint64_t)x; for (int i = 0; i < nbytes; ++i) { p[i] = (uint8_t)(v & 0xFFu); "
              "v >>= 8; } }",
              "/* element i of field X of a world record: mrmb_get(rec + MRMB_OBS_X_OFF + i * MRMB_OBS_X_BYTES, "
              "MRMB_OBS_X_BYTES, MRMB_OBS_X_SIGNED) */",
              f"#endif /* {guard} */", ""]
    return "\n".join(lines)


# a complete external controller in C99 - the twin of mrm.control.fxp.FxpPi (helper_fixed_pi_update, capture mode or one set-point), speaking the bridge protocol on stdin / stdout.
# build - `cc -O2 -std=c99 -I<dir of mrm_bridge.h>`.
# Arguments - kp_raw ki_raw frac_bits acc_bits rounding [setpoint] - rounding as mrm.control.fxp.Rounding (0 floor, 1 half_up, 2 half_even, 3 toward_zero, 4 half_away).
# Needs tx.monitor.latest (+ its new bit), tx.heater.applied and tx.heater in the frame (profiles minimal and full have them) - monitor_valid is used when present.
C_FXP_PI_SOURCE = r"""/* Fixed-point PI external controller: C twin of mrm.control.fxp.FxpPi. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include "mrm_bridge.h"

#ifndef MRMB_FLAGS_MONITOR_VALID_VALUE_BIT
#define MRMB_FLAGS_MONITOR_VALID_VALUE_BIT (-1)
#endif

static int read_exact(void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf; size_t got = 0;
    while (got < n) { ssize_t k = read(0, p + got, n - got); if (k <= 0) return -1; got += (size_t)k; }
    return 0;
}
static int write_all(const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf; size_t put = 0;
    while (put < n) { ssize_t k = write(1, p + put, n - put); if (k <= 0) return -1; put += (size_t)k; }
    return 0;
}
static int send_frame(int kind, const uint8_t *payload, uint32_t n) {
    uint8_t h[8] = {MRMB_MAGIC0, MRMB_MAGIC1, MRMB_VERSION, (uint8_t)kind, 0, 0, 0, 0};
    mrmb_put(h + 4, 4, (int64_t)n);
    return write_all(h, 8) || (n && write_all(payload, n));
}
static void fail(const char *msg) {
    send_frame(MRMB_KIND_ERROR, (const uint8_t *)msg, (uint32_t)strlen(msg));
    fprintf(stderr, "fxp_pi_c: %s\n", msg); exit(2);
}
/* arithmetic shift right without implementation-defined behaviour */
static int64_t asr(int64_t x, int s) { return x >= 0 ? (x >> s) : ~((~x) >> s); }
static int64_t sat_bits(int64_t x, int bits) {
    int64_t hi = (int64_t)((UINT64_C(1) << (bits - 1)) - 1), lo = -hi - 1;
    return x < lo ? lo : (x > hi ? hi : x);
}
/* mrm.control.fxp.fx_round_shift */
static int64_t round_shift(int64_t x, int s, int rnd) {
    if (s == 0) return x;
    int64_t half = (int64_t)1 << (s - 1), q, r;
    switch (rnd) {
    case 0: return asr(x, s);
    case 1: return asr(x + half, s);
    case 4: return x >= 0 ? asr(x + half, s) : -asr(half - x, s);
    default:
        q = asr(x, s); r = x - q * ((int64_t)1 << s);
        if (rnd == 2) { if (r > half || (r == half && (q & 1))) q += 1; return q; }
        if (rnd == 3) { if (x < 0 && r != 0) q += 1; return q; }
        fail("unknown rounding mode"); return 0;
    }
}
/* mrm.control.fxp.fx_pi_update */
static int64_t pi_update(int64_t e, int64_t *integ, int64_t kp, int64_t ki, int64_t u0, int frac, int acc_bits,
                         int64_t lo, int64_t hi, int rnd) {
    int64_t a = sat_bits(*integ + e * ki, acc_bits);
    int64_t ilo = (lo - u0) * ((int64_t)1 << frac), ihi = (hi - u0) * ((int64_t)1 << frac);
    if (a < ilo) a = ilo; else if (a > ihi) a = ihi;
    int64_t v = u0 * ((int64_t)1 << frac) + e * kp + a;
    int64_t u = round_shift(v, frac, rnd);
    *integ = a;
    return u < lo ? lo : (u > hi ? hi : u);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: fxp_pi_c kp_raw ki_raw frac acc_bits rounding [setpoint]\n"); return 1; }
    int64_t kp = strtoll(argv[1], 0, 10), ki = strtoll(argv[2], 0, 10);
    int frac = atoi(argv[3]), acc_bits = atoi(argv[4]), rnd = atoi(argv[5]);
    int have_sp = argc > 6; int64_t sp_arg = have_sp ? strtoll(argv[6], 0, 10) : 0;
    const int64_t lo = MRMB_ACT_TX_HEATER_MIN, hi = MRMB_ACT_TX_HEATER_MAX;   /* the heater code range */
    static uint8_t obs[MRMB_OBS_PAYLOAD_BYTES], act[MRMB_ACT_PAYLOAD_BYTES], buf[65536];
    int64_t cap[MRMB_B][MRMB_N], yset[MRMB_B][MRMB_N], u0[MRMB_B][MRMB_N], integ[MRMB_B][MRMB_N],
            u[MRMB_B][MRMB_N];
    int started = 0;
    for (;;) {
        uint8_t h[8];
        if (read_exact(h, 8)) return 0;                          /* plant closed the stream */
        if (h[0] != MRMB_MAGIC0 || h[1] != MRMB_MAGIC1) fail("bad magic");
        if (h[2] != MRMB_VERSION) fail("protocol version mismatch");
        uint32_t n = (uint32_t)mrmb_get_u(h + 4, 4);
        int kind = h[3];
        if (kind == MRMB_KIND_BYE) return 0;
        if (kind == MRMB_KIND_HELLO) {
            if (n > sizeof buf || read_exact(buf, n)) fail("bad HELLO");
            if (memcmp(buf, MRMB_LAYOUT_FP, 16) != 0) fail("frame layout fingerprint differs from mrm_bridge.h");
#ifdef MRMB_SPEC_FP
            if (memcmp(buf + 16, MRMB_SPEC_FP, strlen(MRMB_SPEC_FP)) != 0)
                fail("ControllerSpec fingerprint differs from mrm_bridge.h (regenerate it for this config)");
#endif
            /* HELLO bytes 48 and 52: B and N; byte 88: the plant's controller latency_ticks */
            if (mrmb_get_u(buf + 48, 4) != MRMB_B || mrmb_get_u(buf + 52, 4) != MRMB_N) fail("B or N differs");
            if ((int32_t)mrmb_get_u(buf + 88, 4) != 0) fail("this controller has latency_ticks = 0");
            uint8_t ready[MRMB_READY_BYTES];
            /* READY payload (56 bytes): layout fingerprint [0], latency_ticks = 0 [16], flags = 0 [20], name [24] */
            memset(ready, 0, sizeof ready);
            memcpy(ready, MRMB_LAYOUT_FP, 16);
            memcpy(ready + 24, "fxp_pi_c", 8);
            if (send_frame(MRMB_KIND_READY, ready, sizeof ready)) return 3;
            started = 0;
            continue;
        }
        if (kind != MRMB_KIND_OBS || n != MRMB_OBS_PAYLOAD_BYTES) fail("expected an OBS frame");
        if (read_exact(obs, n)) return 3;
        memset(act, 0, sizeof act);
        memcpy(act, obs, 8);                                     /* echo the tick */
        mrmb_put(act + 8, 4, (int64_t)1 << MRMB_ACT_TX_HEATER_MASK_BIT);
        for (int b = 0; b < MRMB_B; ++b) {
            const uint8_t *rec = obs + 8 + (size_t)b * MRMB_OBS_RECORD_BYTES;
            uint8_t *arec = act + 16 + (size_t)b * MRMB_ACT_RECORD_BYTES;
            for (int i = 0; i < MRMB_N; ++i) {
                if (!started) {
                    u0[b][i] = mrmb_get(rec + MRMB_OBS_TX_HEATER_APPLIED_OFF + i * MRMB_OBS_TX_HEATER_APPLIED_BYTES,
                                        MRMB_OBS_TX_HEATER_APPLIED_BYTES, MRMB_OBS_TX_HEATER_APPLIED_SIGNED);
                    u[b][i] = u0[b][i]; integ[b][i] = 0; cap[b][i] = have_sp; yset[b][i] = sp_arg;
                }
                uint64_t fl = mrmb_get_u(rec + MRMB_OBS_FLAGS_OFF + i * MRMB_OBS_FLAGS_BYTES, MRMB_OBS_FLAGS_BYTES);
                int fresh = (int)((fl >> MRMB_FLAGS_TX_MONITOR_LATEST_NEW_BIT) & 1u);
                int valid = MRMB_FLAGS_MONITOR_VALID_VALUE_BIT < 0 ? 1
                            : (int)((fl >> (MRMB_FLAGS_MONITOR_VALID_VALUE_BIT < 0 ? 0 : MRMB_FLAGS_MONITOR_VALID_VALUE_BIT)) & 1u);
                if (fresh && valid) {
                    int64_t y = mrmb_get(rec + MRMB_OBS_TX_MONITOR_LATEST_OFF + i * MRMB_OBS_TX_MONITOR_LATEST_BYTES,
                                         MRMB_OBS_TX_MONITOR_LATEST_BYTES, MRMB_OBS_TX_MONITOR_LATEST_SIGNED);
                    if (!cap[b][i]) { yset[b][i] = y; cap[b][i] = 1; }
                    else u[b][i] = pi_update(y - yset[b][i], &integ[b][i], kp, ki, u0[b][i], frac, acc_bits, lo, hi,
                                             rnd);
                }
                mrmb_put(arec + MRMB_ACT_TX_HEATER_OFF + i * MRMB_ACT_TX_HEATER_BYTES, MRMB_ACT_TX_HEATER_BYTES,
                         u[b][i]);
            }
        }
        started = 1;
        if (send_frame(MRMB_KIND_ACT, act, MRMB_ACT_PAYLOAD_BYTES)) return 3;
    }
}
"""
