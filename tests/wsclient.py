"""A minimal RFC 6455 WebSocket CLIENT for the e2e tests.

The server side is lava's own hand-rolled subset (lava/web/server.py:
unmasked server frames, masked client frames, text/binary/close/ping).
This is its mirror image: connect, handshake, send masked text/binary
frames, receive frames of any length, close. One client per connection;
``recv_text``/``recv_bytes`` fail the test on timeout (a hung read is a
failed test, not a slow one).
"""

from __future__ import annotations

import base64
import json
import os
import socket
import time


class WSClient:
    def __init__(self, port: int, path: str = "/ws",
                 timeout: float = 10.0) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("handshake died")
            response += chunk
        head = response.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        if " 101 " not in head.splitlines()[0]:
            raise ConnectionError(f"handshake refused: {head.splitlines()[0]}")
        self._leftover = response.split(b"\r\n\r\n", 1)[1]

    # ------------------------------------------------------------------ #

    def send_text(self, text: str) -> None:
        self._send(0x1, text.encode("utf-8"))

    def send_json(self, obj) -> None:
        self.send_text(json.dumps(obj, ensure_ascii=False))

    def send_bytes(self, data: bytes) -> None:
        self._send(0x2, data)

    def _send(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        frame = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            frame.append(0x80 | n)
        elif n < 1 << 16:
            frame.append(0x80 | 126)
            frame += n.to_bytes(2, "big")
        else:
            frame.append(0x80 | 127)
            frame += n.to_bytes(8, "big")
        frame += mask
        frame += bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(frame))

    def recv(self) -> tuple[int, bytes]:
        """(opcode, payload) for the next frame; ping answers inline."""
        while True:
            opcode, payload = self._recv_one()
            if opcode == 0x9:                  # ping -> pong
                self._send(0xA, payload)
                continue
            return opcode, payload

    def _recv_one(self) -> tuple[int, bytes]:
        def read(n: int) -> bytes:
            data = b""
            if self._leftover:
                data, self._leftover = (self._leftover[:n],
                                        self._leftover[n:])
                if len(data) == n:
                    return data
            while len(data) < n:
                chunk = self.sock.recv(n - len(data))
                if not chunk:
                    raise ConnectionError("read died")
                data += chunk
            return data

        b1, b2 = read(2)
        opcode, length = b1 & 0x0F, b2 & 0x7F
        if length == 126:
            length = int.from_bytes(read(2), "big")
        elif length == 127:
            length = int.from_bytes(read(8), "big")
        return opcode, read(length)

    def recv_json(self, timeout: float = 10.0) -> dict:
        """The next TEXT frame parsed as JSON (binary frames ride a
        different path; tests call ``recv`` for those)."""
        deadline = time.monotonic() + timeout
        self.sock.settimeout(max(0.1, deadline - time.monotonic()))
        opcode, payload = self.recv()
        if opcode != 0x1:
            raise AssertionError(f"expected a text frame, got opcode {opcode}")
        return json.loads(payload.decode("utf-8"))

    def wait_for(self, predicate, timeout: float = 20.0) -> dict:
        """Read events until one matches; returns it (skipping the
        rest — the tests care about the milestone, not the chatter)."""
        deadline = time.monotonic() + timeout
        seen = []
        while time.monotonic() < deadline:
            try:
                event = self.recv_json(timeout=deadline - time.monotonic())
            except (socket.timeout, TimeoutError):
                break
            seen.append(event)
            if predicate(event):
                return event
        raise AssertionError(
            f"no matching event; saw: "
            f"{[e.get('type') for e in seen]}")

    def close(self) -> None:
        try:
            self._send(0x8, b"")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def drain(self, quiet_s: float = 0.3) -> None:
        """Read frames until a short timeout proves none are pending —
        the server replays recent bus history to every fresh
        connection, and a test's first events would be earlier tests'
        leftovers."""
        end = time.monotonic() + quiet_s
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            try:
                self.sock.settimeout(remaining)
                self.recv()
            except (TimeoutError, OSError):
                return
