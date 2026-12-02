#!/usr/bin/env python3
"""Generate the fixture of `tests/layout_unknown_chunk_flag.rs`: a version-4
chunked layout whose flags byte carries 0x04, a bit libhdf5 does not define.

  layout_unknown_chunk_flag.h5 : "d" is int32 1..=10 in chunks of 4, gzip,
                                 under a fixed array, its layout flags
                                 patched from 0x00 to 0x04; "ok" is the same
                                 dataset left as written.

Regenerate with:  python3 gen_layout_unknown_chunk_flag.py  (from this dir)
"""
import struct

import h5py
import numpy as np

M = 0xFFFFFFFF


def rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M


def lookup3(key):
    """Jenkins lookup3 hashlittle, the checksum of v2+ metadata blocks."""
    n = len(key)
    a = b = c = (0xDEADBEEF + n) & M
    i = 0
    while n > 12:
        a = (a + int.from_bytes(key[i:i + 4], "little")) & M
        b = (b + int.from_bytes(key[i + 4:i + 8], "little")) & M
        c = (c + int.from_bytes(key[i + 8:i + 12], "little")) & M
        a = (a - c) & M; a ^= rot(c, 4); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 6); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 8); b = (b + a) & M
        a = (a - c) & M; a ^= rot(c, 16); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 19); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 4); b = (b + a) & M
        n -= 12
        i += 12
    if n == 0:
        return c
    tail = bytes(key[i:i + n]) + bytes(12 - n)
    a = (a + int.from_bytes(tail[0:4], "little")) & M
    b = (b + int.from_bytes(tail[4:8], "little")) & M
    c = (c + int.from_bytes(tail[8:12], "little")) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c


def patch(b, at, new):
    """Overwrite b[at:] with `new` and reseal the OHDR chunk holding it."""
    start = bytes(b).rfind(b"OHDR", 0, at)
    end = next(e for e in range(at + len(new), start + 65536)
               if struct.unpack("<I", bytes(b[e:e + 4]))[0] == lookup3(bytes(b[start:e])))
    b[at:at + len(new)] = new
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[start:end])))


NAME = "layout_unknown_chunk_flag.h5"
DATA = np.arange(1, 11, dtype="<i4")
with h5py.File(NAME, "w", libver="latest") as f:
    f.create_dataset("d", data=DATA, chunks=(4,), compression="gzip")
    f.create_dataset("ok", data=DATA, chunks=(4,), compression="gzip")
    addr = h5py.h5o.get_info(f["d"].id).addr

b = bytearray(open(NAME, "rb").read())
# Layout v4, chunked, flags 0, two 1-byte dimensions (the chunk's 4 and the
# element size 4), fixed array: the first such message past "d"'s header
# address is its own.
at = bytes(b).index(b"\x04\x02\x00\x02\x01\x04\x04\x03", addr)
patch(b, at, b"\x04\x02\x04")
open(NAME, "wb").write(b)

with h5py.File(NAME, "r") as f:
    assert f["ok"][...].tolist() == DATA.tolist()
    try:
        f["d"]
    except KeyError as e:
        assert "bad flag value for message" in str(e), e
    else:
        raise SystemExit("d opened")
