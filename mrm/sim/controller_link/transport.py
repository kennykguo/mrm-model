# Read and write controller frames through a socket or subprocess.
from __future__ import annotations

import os
import socket
import subprocess
import sys
from typing import IO, Mapping, Sequence

from mrm.sim.controller_link.wire import (
    _HEADER,
    _KIND_NAME,
    _MAX_PAYLOAD,
    KIND,
    MAGIC,
    PROTOCOL_VERSION,
    BridgeError,
)


# transports
# byte stream with exact reads.
# Subclasses implement `send`, `recv_exact` and `close`.
class Transport:

    # send all of `data`.
    # a lost peer raises BridgeError.
    def send(
        self: Transport,  # self = stream (bytes) - byte stream connected to the bridge peer - type Transport
        data: bytes,  # data = frame (bytes) - encoded frame header and payload to deliver in full - type bytes
    ) -> None:  # return = None - every byte reached the stream, or BridgeError reports a lost peer - type None
        raise NotImplementedError

    # read exactly n bytes or raise BridgeError.
    # with eof_ok, allow an empty result only when the stream ends before any byte.
    def recv_exact(
        self: Transport,  # self = stream (bytes) - byte stream connected to the bridge peer - type Transport
        n: int,  # n = length (bytes) - number of bytes the caller needs - type int scalar
        eof_ok: bool = False,  # eof_ok = end allowed (1) - return empty bytes when the stream ends before the first byte - type bool
    ) -> bytes:  # return = data (bytes) - exactly n bytes, or empty bytes for an allowed end of stream - type bytes

        raise NotImplementedError

    # release the connection. the base stream holds nothing to release.
    def close(
        self: Transport,  # self = stream (bytes) - byte stream connected to the bridge peer - type Transport
    ) -> None:  # return = None - the connection is released and the stream must not be used again - type None
        pass

    # return this stream so a with block closes it on exit.
    def __enter__(
        self: Transport,  # self = stream (bytes) - byte stream connected to the bridge peer - type Transport
    ) -> Transport:  # return = stream (bytes) - this same stream for the with block - type Transport
        return self

    # close the stream when the with block ends, including on an exception.
    def __exit__(
        self: Transport,  # self = stream (bytes) - byte stream connected to the bridge peer - type Transport
        *exc: object,  # exc = exception (1) - exception type, value and traceback leaving the with block, each None on a normal exit - type object
    ) -> None:  # return = None - the stream is closed and any exception propagates - type None
        self.close()


# unbuffered pipe ends (file descriptors).
# `proc` — a child process to wait for on close.
class StreamTransport(Transport):
    # store the descriptors and the optional child process that owns them.
    def __init__(
        self: StreamTransport,  # self = stream (bytes) - pipe pair connected to the bridge peer - type StreamTransport
        rfd: int,  # rfd = read end (1) - file descriptor from which peer frames are read - type int scalar
        wfd: int,  # wfd = write end (1) - file descriptor to which frames for the peer are written - type int scalar
        *,
        proc: subprocess.Popen | None = None,  # proc = child (1) - spawned peer process to wait for on close, or None for plain descriptors - type subprocess.Popen | None
        own_fds: bool = False,  # own_fds = ownership (1) - close rfd and wfd on close when no child process is attached - type bool
    ) -> None:  # return = None - store the descriptors without exchanging any bytes - type None
        self.rfd, self.wfd, self.proc, self.own_fds = int(rfd), int(wfd), proc, own_fds
        self._closed = False

    # write the whole frame to the write descriptor.
    def send(
        self: StreamTransport,  # self = stream (bytes) - pipe pair connected to the bridge peer - type StreamTransport
        data: bytes,  # data = frame (bytes) - encoded frame header and payload to deliver in full - type bytes
    ) -> None:  # return = None - every byte reached the pipe, or BridgeError reports a lost peer - type None
        remaining = memoryview(data)
        # os.write can accept fewer bytes than offered, so repeat until nothing remains.
        while remaining:
            # a closed reader end appears as BrokenPipeError on write.
            try:
                written = os.write(self.wfd, remaining)
            except BrokenPipeError:  # the peer closed its read end, so the frame cannot be delivered.
                raise BridgeError(self._helper_lost_peer_message("write")) from None
            remaining = remaining[written:]

    # read exactly n bytes from the read descriptor.
    def recv_exact(
        self: StreamTransport,  # self = stream (bytes) - pipe pair connected to the bridge peer - type StreamTransport
        n: int,  # n = length (bytes) - number of bytes the caller needs - type int scalar
        eof_ok: bool = False,  # eof_ok = end allowed (1) - return empty bytes when the stream ends before the first byte - type bool
    ) -> bytes:  # return = data (bytes) - exactly n bytes, or empty bytes for an allowed end of stream - type bytes
        buffer = bytearray(n)
        view = memoryview(buffer)
        received = 0
        # os.read can return fewer bytes than requested, so read until n bytes have arrived.
        while received < n:
            # request only the bytes still missing.
            chunk = os.read(self.rfd, n - received)
            # an empty read means the writer closed the pipe.
            if not chunk:
                # an end before the first byte lies on a frame boundary, which the caller may accept.
                if eof_ok and received == 0:
                    return b""
                # an end after some bytes leaves a truncated read.
                raise BridgeError(self._helper_lost_peer_message("read") + f" ({received} of {n} bytes)")
            # place the chunk after the bytes already received.
            view[received:received + len(chunk)] = chunk
            received += len(chunk)
        return bytes(buffer)

    # the message for a peer that closed the stream (with the child's exit code when it has exited).
    def _helper_lost_peer_message(
        self: StreamTransport,  # self = stream (bytes) - pipe pair connected to the bridge peer - type StreamTransport
        what: str,  # what = operation (1) - stream operation that found the peer gone, read or write - type str
    ) -> str:  # return = message (1) - lost-peer description with the child's exit code when known - type str
        # plain descriptors have no child, and poll gives None while the child is still running.
        exit_code = None if self.proc is None else self.proc.poll()
        # append the exit code only when the child has exited.
        return f"bridge peer closed the stream during {what}" + ("" if exit_code is None else f" (exit code {exit_code})")

    # close the pipe ends and wait for a spawned peer to exit.
    def close(
        self: StreamTransport,  # self = stream (bytes) - pipe pair connected to the bridge peer - type StreamTransport
    ) -> None:  # return = None - the pipes are closed and a spawned child has exited - type None
        # a repeated close finds the stream already released.
        if self._closed:
            return
        self._closed = True
        # a spawned peer is reached through the pipes of its process.
        if self.proc is not None:
            # closing the child's stdin ends its input stream.
            for f in (self.proc.stdin,):
                # a pipe that is already broken can raise on close.
                try:
                    f.close()
                except OSError:  # the broken pipe is unusable, so there is nothing left to close.
                    pass
            # wait a bounded time for the child to exit after its input ends.
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:  # a child still running after 30 s is killed so close cannot block.
                self.proc.kill()
                self.proc.wait()
            # release this side's end of the child's stdout.
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        elif self.own_fds:  # descriptors handed to this transport for ownership are closed here.
            # the set closes a shared read and write descriptor only once.
            for fd in {self.rfd, self.wfd}:
                # a descriptor that is already closed raises OSError.
                try:
                    os.close(fd)
                except OSError:  # the descriptor is already released.
                    pass


# connected socket transport with optional wall-clock timeout protection.
# use TCP_NODELAY for TCP sockets.
# `timeout_s` bounds socket operations so a silent peer fails instead of blocking forever.
# None retains the socket setting.
# timeouts do not change simulation tick timing.
class SocketTransport(Transport):
    # configure the connected socket for frame exchange.
    def __init__(
        self: SocketTransport,  # self = stream (bytes) - socket connected to the bridge peer - type SocketTransport
        sock: socket.socket,  # sock = connection (1) - connected stream socket to the bridge peer - type socket.socket
        *,
        timeout_s: float | None = None,  # timeout_s = timeout (s) - wall-clock limit for each socket operation, or None to keep the socket setting - type float | None
    ) -> None:  # return = None - store the configured socket - type None
        self.sock = sock
        # only IPv4 and IPv6 sockets carry the TCP option that sends each small frame without delay.
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # None keeps whatever timeout the socket already has.
        if timeout_s is not None:
            sock.settimeout(float(timeout_s))

    # the BridgeError for a peer that stayed silent for longer than `timeout_s`.
    def _helper_timeout_error(
        self: SocketTransport,  # self = stream (bytes) - socket connected to the bridge peer - type SocketTransport
        what: str,  # what = operation (1) - socket operation that timed out, with its progress - type str
    ) -> BridgeError:  # return = error (1) - error naming the configured timeout and the stalled operation - type BridgeError
        # report the socket's timeout so the message states how long the peer was silent.
        return BridgeError(f"bridge peer silent for {self.sock.gettimeout()} s during {what} (timeout_s)")

    # write the whole frame to the socket.
    def send(
        self: SocketTransport,  # self = stream (bytes) - socket connected to the bridge peer - type SocketTransport
        data: bytes,  # data = frame (bytes) - encoded frame header and payload to deliver in full - type bytes
    ) -> None:  # return = None - every byte reached the socket, or BridgeError reports a lost or silent peer - type None
        # sendall repeats partial sends until the frame is delivered.
        try:
            self.sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError):  # either error means the peer closed its end.
            raise BridgeError("bridge peer closed the socket during write") from None
        except TimeoutError:  # the socket accepted no data within timeout_s.
            raise self._helper_timeout_error("write") from None

    # read exactly n bytes from the socket.
    def recv_exact(
        self: SocketTransport,  # self = stream (bytes) - socket connected to the bridge peer - type SocketTransport
        n: int,  # n = length (bytes) - number of bytes the caller needs - type int scalar
        eof_ok: bool = False,  # eof_ok = end allowed (1) - return empty bytes when the stream ends before the first byte - type bool
    ) -> bytes:  # return = data (bytes) - exactly n bytes, or empty bytes for an allowed end of stream - type bytes
        buffer = bytearray(n)
        view = memoryview(buffer)
        received = 0
        # recv_into can return fewer bytes than requested, so read until n bytes have arrived.
        while received < n:
            # a silent or aborted peer raises during the read.
            try:
                # fill only the part of the buffer that is still missing.
                read_count = self.sock.recv_into(view[received:], n - received)
            except TimeoutError:  # the peer sent nothing within timeout_s.
                raise self._helper_timeout_error(f"read ({received} of {n} bytes)") from None
            except ConnectionResetError:  # the peer aborted the connection.
                raise BridgeError(f"bridge peer reset the connection during read ({received} of {n} bytes)") from None
            # a zero-byte read means the peer closed the socket.
            if read_count == 0:
                # an end before the first byte lies on a frame boundary, which the caller may accept.
                if eof_ok and received == 0:
                    return b""
                # an end after some bytes leaves a truncated read.
                raise BridgeError(f"bridge peer closed the socket during read ({received} of {n} bytes)")
            received += read_count
        return bytes(buffer)

    # close the socket.
    def close(
        self: SocketTransport,  # self = stream (bytes) - socket connected to the bridge peer - type SocketTransport
    ) -> None:  # return = None - the socket is closed - type None
        # closing a socket that is already broken can raise OSError.
        try:
            self.sock.close()
        except OSError:  # the broken socket is unusable, so there is nothing left to close.
            pass


# start an external controller process.
# frames go over its stdin / stdout (unbuffered).
def io_spawn_peer(
    cmd: Sequence[str],  # cmd = command (1) - program and arguments of the external controller - type Sequence[str]
    *,
    env: Mapping[str, str] | None = None,  # env = environment (1) - child environment variables, or None to inherit this process's environment - type Mapping[str, str] | None
    cwd: str | None = None,  # cwd = directory (1) - working directory of the child, or None for the current directory - type str | None
    stderr: int | IO | None = None,  # stderr = error stream (1) - child's standard error as passed to subprocess.Popen, such as a descriptor, subprocess.DEVNULL or a file object, or None to inherit this process's stderr - type int | IO | None
) -> StreamTransport:  # return = stream (bytes) - pipes to the child's stdout and stdin that wait for the child on close - type StreamTransport
    # copy a caller mapping into a dict for Popen, while None lets the child inherit this environment.
    proc = subprocess.Popen(list(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, bufsize=0,
                            env=None if env is None else dict(env), cwd=cwd)
    return StreamTransport(proc.stdout.fileno(), proc.stdin.fileno(), proc=proc)


# use stdin for frames and a private duplicate of stdout for replies.
# redirect ordinary stdout to stderr so controller prints cannot corrupt frames.
def io_stdio_transport() -> StreamTransport:  # return = stream (bytes) - stdin for frames and a private copy of the original stdout for replies - type StreamTransport
    sys.stdout.flush()
    wfd = os.dup(1)
    os.dup2(2, 1)
    return StreamTransport(0, wfd, own_fds=False)


# connect to a listening peer (TCP).
# `timeout_s` bounds connect and every read (a lost-peer guard. it never affects the lockstep, which runs on ticks).
def io_connect_peer(
    host: str,  # host = address (1) - host name or IP address of the listening peer - type str
    port: int,  # port = port (1) - TCP port of the listening peer - type int scalar
    *,
    timeout_s: float | None = None,  # timeout_s = timeout (s) - wall-clock limit for connect and each socket operation, or None for no limit - type float | None
) -> SocketTransport:  # return = stream (bytes) - connected socket transport to the peer - type SocketTransport
    connection = socket.create_connection((host, int(port)), timeout=timeout_s)
    connection.settimeout(timeout_s)
    return SocketTransport(connection, timeout_s=timeout_s)


# a listening TCP socket (port 0 picks a free port — `sock.getsockname()[1]`).
# Accept with `SocketTransport(sock.accept()[0])`.
def io_listen_socket(
    host: str = "127.0.0.1",  # host = address (1) - local address on which to listen - type str
    port: int = 0,  # port = port (1) - TCP port to bind, or 0 for a free port - type int scalar
) -> socket.socket:  # return = listener (1) - bound socket listening for one pending peer connection - type socket.socket
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, int(port)))
    listener.listen(1)
    return listener


# send one frame.
def io_write_frame(
    tr: Transport,  # tr = stream (bytes) - connection to the bridge peer - type Transport
    kind: int,  # kind = code (1) - frame kind code from KIND - type int scalar
    payload: bytes = b"",  # payload = body (bytes) - frame payload, empty for a frame such as BYE - type bytes
) -> None:  # return = None - the header and payload were sent as one write - type None
    # prefix the payload with the eight-byte header that carries its kind and length.
    tr.send(_HEADER.pack(MAGIC, PROTOCOL_VERSION, int(kind), len(payload)) + payload)


# read one frame — (kind, payload).
# an ERROR frame raises BridgeError with the peer's message.
# with `eof_ok`, an end of stream at a frame boundary returns None.
def io_read_frame(
    tr: Transport,  # tr = stream (bytes) - connection to the bridge peer - type Transport
    *,
    eof_ok: bool = False,  # eof_ok = end allowed (1) - return None instead of raising when the stream ends before a header - type bool
) -> tuple[
    int,  # return[0] = kind (1) - frame kind code from KIND - type int scalar
    bytes,  # return[1] = payload (bytes) - frame body that follows the header - type bytes
] | None:  # return = None - the stream ended at a frame boundary and eof_ok was set - type None
    header = tr.recv_exact(_HEADER.size, eof_ok=eof_ok)
    # an empty header means the stream ended at a frame boundary, which eof_ok permits.
    if not header:
        return None
    magic, version, kind, n_payload = _HEADER.unpack(header)
    # every frame starts with the magic bytes, so another value means the reader lost the frame start.
    if magic != MAGIC:
        raise BridgeError(f"bad frame magic {magic!r} (expected {MAGIC!r}); the stream is out of sync")
    # both peers must use this frame version.
    if version != PROTOCOL_VERSION:
        raise BridgeError(f"peer speaks bridge protocol {version}, this side {PROTOCOL_VERSION}")
    # a kind code outside KIND has no meaning in this protocol.
    if kind not in _KIND_NAME:
        raise BridgeError(f"unknown frame kind {kind}")
    # the payload cap makes a corrupted length word fail at once instead of allocating.
    if n_payload > _MAX_PAYLOAD:
        raise BridgeError(f"frame payload of {n_payload} bytes is implausible")
    # a frame with a zero length word has no payload bytes to read.
    payload = tr.recv_exact(n_payload) if n_payload else b""
    # an ERROR frame carries the peer's UTF-8 failure message.
    if kind == KIND["ERROR"]:
        raise BridgeError("peer error: " + payload.decode("utf-8", "replace"))
    return (
        kind,
        payload,
    )


# read one frame, check that it is of `kind` ('READY', 'ACT', ...) and return its payload.
def _io_read_expected_frame(
    tr: Transport,  # tr = stream (bytes) - connection to the bridge peer - type Transport
    kind: str,  # kind = name (1) - name of the frame kind that must arrive next, such as READY or ACT - type str
) -> bytes:  # return = payload (bytes) - body of the expected frame - type bytes
    got_kind, payload = io_read_frame(tr)
    # the lockstep exchange fixes which frame kind must arrive next.
    if got_kind != KIND[kind]:
        raise BridgeError(f"expected a {kind} frame, got {_KIND_NAME[got_kind]}")
    return payload


# send an ERROR frame with `msg` (at most 4096 bytes).
# a peer that is already gone is ignored.
def _io_send_error_frame(
    tr: Transport,  # tr = stream (bytes) - connection to the bridge peer - type Transport
    msg: str,  # msg = message (1) - failure description for the peer - type str
) -> None:  # return = None - the report was sent, or the peer was already gone - type None
    # a failed report must not replace the error that the caller raises next.
    try:
        io_write_frame(tr, KIND["ERROR"], msg.encode("utf-8")[:4096])
    except (BridgeError, OSError):  # a peer that is already gone cannot receive the report.
        pass
