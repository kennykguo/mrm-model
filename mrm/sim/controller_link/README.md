# controller_link

Lets a controller run outside the simulator process: another Python process, a C program, a hardware-description-language (RTL) simulator or hardware behind a socket. At each controller edge the plant sends one observation frame and waits for one action frame for the same tick. [../bridge.py](../bridge.py) is the command line. This folder is wire formats and byte layouts; there is no physics.

## Files

| File | What it does |
| --- | --- |
| [wire.py](wire.py) | Frame kinds, the header and HELLO/READY structs, and `FrameLayout`: which channels a frame carries, their integer widths, byte offsets and flag bits, plus encode and decode of OBS and ACT payloads. |
| [transport.py](transport.py) | Byte streams with exact reads over pipes (`StreamTransport`) or TCP (`SocketTransport`), peer spawn and connect helpers, and `io_write_frame` / `io_read_frame`. |
| [handshake.py](handshake.py) | `Hello`, `BridgeController` (the plant side, used through the runner's Python controller path) and `io_serve_controller` (the controller side). |
| [header.py](header.py) | Builds the controller spec both peers need, trims it to the framed sensors, and emits a C header with offsets, sizes, ranges, flag bits and write-mask bits. |

## Frames

Every frame is an 8-byte little-endian header followed by its payload (`_HEADER`, `<2sBBI`):

| Bytes | Field |
| --- | --- |
| 0..1 | magic `MB` |
| 2 | protocol version, 1 |
| 3 | kind: HELLO 1, READY 2, OBS 3, ACT 4, BYE 5, ERROR 6 |
| 4..7 | payload length, u32, at most $`2^{24}`$ bytes |

`io_read_frame` rejects a wrong magic, another version, an unknown kind or a longer payload. An ERROR frame carries a UTF-8 message.

| Payload | Layout (little-endian, byte offsets in brackets) |
| --- | --- |
| HELLO | 104 fixed bytes: layout fingerprint [0], spec fingerprint [16], profile [32], each 16-byte zero-padded ASCII; u32 n_batch [48], n_rings [52], n_lines [56], n_temp [60], samples_per_step [64], period_ticks [68], obs_record_bytes [72], act_record_bytes [76], obs_payload_bytes [80], act_payload_bytes [84]; i32 latency_ticks [88]; f64 tick_s [92]; u32 length of the layout JSON [100]; then the layout JSON |
| READY | 56 bytes: layout fingerprint [0], i32 latency_ticks [16], u32 flags = 0 [20], controller name as 32-byte ASCII [24] |
| OBS | u64 tick, then one observation record per world: $`8 + B \cdot n_\mathrm{obs}`$ bytes |
| ACT | u64 tick, u32 write mask, u32 zero, then one action record per world: $`16 + B \cdot n_\mathrm{act}`$ bytes |

The handshake fails unless the READY fingerprint equals the plant's layout fingerprint and the latency matches.

## wire.py

| Function | Rule |
| --- | --- |
| `_helper_wire_int_type` | each integer channel uses the narrowest type that holds its range $`[lo, hi]`$: u8, u16, u32 or u64 when $`lo \ge 0`$, otherwise i8, i16, i32 or i64 |
| `_helper_flag_word_type` | a flag word is the narrowest of u8, u16, u32, u64 with at least as many bits as flags |
| `FrameLayout.assembly_from_spec` | observation record: value fields in spec order at increasing byte offsets, then one `flags` word per ring and one `dflags` word per world. Boolean channels and the new-sample flag of every channel take one bit each, numbered in order of appearance. Action record: one field per actuator in spec order. At most 32 action fields. |
| `packing_encode_obs` | values are range-checked, then narrowed; each flag word is $`\sum_j b_j \, 2^{j}`$ over its bits |
| `packing_encode_act`, `packing_decode_act` | write mask $`= \sum_j 2^{j}`$ over the action fields j that were written; a field that is not written keeps the plant's previous command; a mask bit at or above the field count is refused |
| `helper_layout_fingerprint` | first 16 hex digits of the SHA-256 of the layout description as sorted JSON (types, counts, offsets, shapes, ranges, flag bits, channel lists) |

## handshake.py

`BridgeController.helper_mean_round_trip_us` is $`10^6 \cdot t_\mathrm{rt} / \max(1, n_\mathrm{steps})`$, the mean wall time from OBS write to ACT read in microseconds. Socket timeouts only guard against a silent peer; simulation timing runs on ticks.
