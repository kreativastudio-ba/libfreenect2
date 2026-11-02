# SPDX-License-Identifier: GPL-3.0-or-later
"""VMC protocol (OSC 1.0 over UDP) receiving, pure Python (no bpy, no external modules).

VMC sends Unity HumanBodyBones local rotations in Unity's left-handed space; they are turned back into the rig space
of libfreenect2's body_rig.h (right-handed, Y up, the person facing +Z): position (-x, y, z), rotation (x, -y, -z, w),
the same flip both ways.
"""
import socket
import struct
import time
from collections import deque


def _string(b, i):
    end = b.index(b'\0', i)
    return b[i:end].decode('utf-8', 'replace'), (end + 4) & ~3


def parse(packet):
    """OSC packet (message or bundle, nested) -> [(address, [args])]."""
    if packet.startswith(b'#bundle\0'):
        out, i = [], 16
        while i + 4 <= len(packet):
            n = struct.unpack_from('>i', packet, i)[0]
            out += parse(packet[i + 4:i + 4 + n])
            i += 4 + n
        return out
    addr, i = _string(packet, 0)
    if i >= len(packet):
        return [(addr, [])]
    tags, i = _string(packet, i)
    args = []
    for t in tags[1:]:
        if t in 'fi':
            args.append(struct.unpack_from('>' + t, packet, i)[0]); i += 4
        elif t in 'dh':
            args.append(struct.unpack_from('>' + ('d' if t == 'd' else 'q'), packet, i)[0]); i += 8
        elif t == 's':
            s, i = _string(packet, i); args.append(s)
        elif t == 'b':
            n = struct.unpack_from('>i', packet, i)[0]; args.append(packet[i + 4:i + 4 + n]); i += 4 + ((n + 3) & ~3)
        elif t in 'TF':
            args.append(t == 'T')
    return [(addr, args)]


def _pad(b):
    return b + b'\0' * (4 - len(b) % 4)


def message(addr, *args):
    """OSC message: str -> s, int -> i, float -> f."""
    tags, data = ',', b''
    for a in args:
        if isinstance(a, str):
            tags += 's'; data += _pad(a.encode())
        elif isinstance(a, int):
            tags += 'i'; data += struct.pack('>i', a)
        else:
            tags += 'f'; data += struct.pack('>f', a)
    return _pad(addr.encode()) + _pad(tags.encode()) + data


def bundle(*messages):
    return b'#bundle\0' + struct.pack('>Q', 1) + b''.join(struct.pack('>i', len(m)) + m for m in messages)


def to_unity(pos, rot):
    """Rig space position (x, y, z) and quaternion (x, y, z, w) -> Unity's; the flip is its own inverse."""
    return (-pos[0], pos[1], pos[2]), (rot[0], -rot[1], -rot[2], rot[3])


from_unity = to_unity


class Receiver:
    """Non-blocking VMC receiver. poll() drains the socket and keeps the newest pose:

    rot[name]: local rotation (x, y, z, w), rig space; offset[name]: the bone's local position (offset from its
    parent; the hips: their position), rig space; root: /VMC/Ext/Root/Pos position.
    """

    def __init__(self, host='0.0.0.0', port=39539):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.rot, self.offset, self.root = {}, {}, (0.0, 0.0, 0.0)
        self.frames = 0            # bundles with bones
        self.arrivals = deque(maxlen=60)
        self.last_arrival = 0.0
        self.calibration = None    # /VMC/Ext/OK's calibration state (3: done)

    def poll(self, max_packets=1000):
        """Reads what is waiting; True if a new pose came."""
        new = False
        for _ in range(max_packets):
            try:
                packet = self.sock.recv(65536)
            except (BlockingIOError, InterruptedError):
                break
            try:
                msgs = parse(packet)
            except (ValueError, struct.error, IndexError):
                continue  # not OSC: ignore
            bones = False
            for addr, a in msgs:
                if addr == '/VMC/Ext/Bone/Pos' and len(a) >= 8 and isinstance(a[0], str):
                    p, q = from_unity(a[1:4], a[4:8])
                    self.offset[a[0]], self.rot[a[0]] = p, q
                    bones = True
                elif addr == '/VMC/Ext/Root/Pos' and len(a) >= 4:
                    self.root = from_unity(a[1:4], (0, 0, 0, 1))[0]
                elif addr == '/VMC/Ext/OK' and len(a) >= 2:
                    self.calibration = a[1]
            if bones:
                now = time.perf_counter()
                self.frames += 1
                self.arrivals.append(now)
                self.last_arrival = now
                new = True
        return new

    def hips(self):
        # shortcut: the root's rotation is ignored (Stipple keeps the root at the origin); upgrade for senders that turn it
        h = self.offset.get('Hips', (0.0, 0.0, 0.0))
        return tuple(r + x for r, x in zip(self.root, h))

    def fps(self):
        a = self.arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) > 2 and a[-1] > a[0] else 0.0

    def close(self):
        self.sock.close()
