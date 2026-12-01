# Read and write controller frames through a socket or subprocess.
from __future__ import annotations

import os
import socket
import subprocess
import sys
from typing import Mapping, Sequence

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
        self: Transport,
        data: bytes,
    ) -> None:
        raise NotImplementedError

    # read exactly n bytes or raise BridgeError.
    # with eof_ok, allow an empty result only when the stream ends before any byte.
    def recv_exact(
        self: Transport,
        n: int,
        eof_ok: bool = False,
    ) -> bytes:

        raise NotImplementedError

    def close(self: Transport) -> None:
        pass

    def __enter__(self: Transport):
        return self

    def __exit__(
        self: Transport,
        *exc,
    ) -> None:
        self.close()


# unbuffered pipe ends (file descriptors).
# `proc` — a child process to wait for on close.
class StreamTransport(Transport):
    def __init__(
        self: StreamTransport,
        rfd: int,
        wfd: int,
        *,
        proc: subprocess.Popen | None = None,
        own_fds: bool = False,
    ) -> None:
        self.rfd, self.wfd, self.proc, self.own_fds = int(rfd), int(wfd), proc, own_fds
        self._closed = False

    def send(
        self: StreamTransport,
        data: bytes,
    ) -> None:
        remaining = memoryview(data)
        while remaining:
            try:
                written = os.write(self.wfd, remaining)
            except BrokenPipeError:
                raise BridgeError(self._helper_lost_peer_message("write")) from None
            remaining = remaining[written:]

    def recv_exact(
        self: StreamTransport,
        n: int,
        eof_ok: bool = False,
    ) -> bytes:
        buffer = bytearray(n)
        view = memoryview(buffer)
        received = 0
        while received < n:
            chunk = os.read(self.rfd, n - received)
            if not chunk:
                if eof_ok and received == 0:
                    return b""
                raise BridgeError(self._helper_lost_peer_message("read") + f" ({received} of {n} bytes)")
            view[received:received + len(chunk)] = chunk
            received += len(chunk)
        return bytes(buffer)

    # the message for a peer that closed the stream (with the child's exit code when it has exited).
    def _helper_lost_peer_message(
        self: StreamTransport,
        what: str,
    ) -> str:
        exit_code = None if self.proc is None else self.proc.poll()
        return f"bridge peer closed the stream during {what}" + ("" if exit_code is None else f" (exit code {exit_code})")

    def close(self: StreamTransport) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc is not None:
            for f in (self.proc.stdin,):
                try:
                    f.close()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        elif self.own_fds:
            for fd in {self.rfd, self.wfd}:
                try:
                    os.close(fd)
                except OSError:
                    pass


# connected socket transport with optional wall-clock timeout protection.
# use TCP_NODELAY for TCP sockets.
# `timeout_s` bounds socket operations so a silent peer fails instead of blocking forever.
# None retains the socket setting.
# timeouts do not change simulation tick timing.
class SocketTransport(Transport):
    def __init__(
        self: SocketTransport,
        sock: socket.socket,
        *,
        timeout_s: float | None = None,
    ) -> None:
        self.sock = sock
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if timeout_s is not None:
            sock.settimeout(float(timeout_s))

    # the BridgeError for a peer that stayed silent for longer than `timeout_s`.
    def _helper_timeout_error(
        self: SocketTransport,
        what: str,
    ) -> BridgeError:
        return BridgeError(f"bridge peer silent for {self.sock.gettimeout()} s during {what} (timeout_s)")

    def send(
        self: SocketTransport,
        data: bytes,
    ) -> None:
        try:
            self.sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError):
            raise BridgeError("bridge peer closed the socket during write") from None
        except TimeoutError:
            raise self._helper_timeout_error("write") from None

    def recv_exact(
        self: SocketTransport,
        n: int,
        eof_ok: bool = False,
    ) -> bytes:
        buffer = bytearray(n)
        view = memoryview(buffer)
        received = 0
        while received < n:
            try:
                read_count = self.sock.recv_into(view[received:], n - received)
            except TimeoutError:
                raise self._helper_timeout_error(f"read ({received} of {n} bytes)") from None
            except ConnectionResetError:
                raise BridgeError(f"bridge peer reset the connection during read ({received} of {n} bytes)") from None
            if read_count == 0:
                if eof_ok and received == 0:
                    return b""
                raise BridgeError(f"bridge peer closed the socket during read ({received} of {n} bytes)")
            received += read_count
        return bytes(buffer)

    def close(self: SocketTransport) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# start an external controller process.
# frames go over its stdin / stdout (unbuffered).
def io_spawn_peer(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    stderr=None,
) -> StreamTransport:
    proc = subprocess.Popen(list(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, bufsize=0,
                            env=None if env is None else dict(env), cwd=cwd)
    return StreamTransport(proc.stdout.fileno(), proc.stdin.fileno(), proc=proc)


# use stdin for frames and a private duplicate of stdout for replies.
# redirect ordinary stdout to stderr so controller prints cannot corrupt frames.
def io_stdio_transport() -> StreamTransport:
    sys.stdout.flush()
    wfd = os.dup(1)
    os.dup2(2, 1)
    return StreamTransport(0, wfd, own_fds=False)


# connect to a listening peer (TCP).
# `timeout_s` bounds connect and every read (a lost-peer guard. it never affects the lockstep, which runs on ticks).
def io_connect_peer(
    host: str,
    port: int,
    *,
    timeout_s: float | None = None,
) -> SocketTransport:
    connection = socket.create_connection((host, int(port)), timeout=timeout_s)
    connection.settimeout(timeout_s)
    return SocketTransport(connection, timeout_s=timeout_s)


# a listening TCP socket (port 0 picks a free port — `sock.getsockname()[1]`).
# Accept with `SocketTransport(sock.accept()[0])`.
def io_listen_socket(
    host: str = "127.0.0.1",
    port: int = 0,
) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, int(port)))
    listener.listen(1)
    return listener


# send one frame.
def io_write_frame(
    tr: Transport,
    kind: int,
    payload: bytes = b"",
) -> None:
    tr.send(_HEADER.pack(MAGIC, PROTOCOL_VERSION, int(kind), len(payload)) + payload)


# read one frame — (kind, payload).
# an ERROR frame raises BridgeError with the peer's message.
# with `eof_ok`, an end of stream at a frame boundary returns None.
def io_read_frame(
    tr: Transport,
    *,
    eof_ok: bool = False,
) -> tuple[
    int,
    bytes,
] | None:
    header = tr.recv_exact(_HEADER.size, eof_ok=eof_ok)
    if not header:
        return None
    magic, version, kind, n_payload = _HEADER.unpack(header)
    if magic != MAGIC:
        raise BridgeError(f"bad frame magic {magic!r} (expected {MAGIC!r}); the stream is out of sync")
    if version != PROTOCOL_VERSION:
        raise BridgeError(f"peer speaks bridge protocol {version}, this side {PROTOCOL_VERSION}")
    if kind not in _KIND_NAME:
        raise BridgeError(f"unknown frame kind {kind}")
    if n_payload > _MAX_PAYLOAD:
        raise BridgeError(f"frame payload of {n_payload} bytes is implausible")
    payload = tr.recv_exact(n_payload) if n_payload else b""
    if kind == KIND["ERROR"]:
        raise BridgeError("peer error: " + payload.decode("utf-8", "replace"))
    return (
        kind,
        payload,
    )


# read one frame, check that it is of `kind` ('READY', 'ACT', ...) and return its payload.
def _io_read_expected_frame(
    tr: Transport,
    kind: str,
) -> bytes:
    got_kind, payload = io_read_frame(tr)
    if got_kind != KIND[kind]:
        raise BridgeError(f"expected a {kind} frame, got {_KIND_NAME[got_kind]}")
    return payload


# send an ERROR frame with `msg` (at most 4096 bytes).
# a peer that is already gone is ignored.
def _io_send_error_frame(
    tr: Transport,
    msg: str,
) -> None:
    try:
        io_write_frame(tr, KIND["ERROR"], msg.encode("utf-8")[:4096])
    except (BridgeError, OSError):
        pass
