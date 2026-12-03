#!/usr/bin/env python3
"""Generate `lz4_decompress_safe.bin`: LZ4 blocks with what lz4 1.10.0's
LZ4_decompress_safe, as hdf5plugin 6.0.0 builds it, returns for each.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_lz4_decompress_safe.py tests/fixtures/lz4_decompress_safe.bin

The blocks are LZ4_compress_default and LZ4_compress_HC level 9 output at
several destination sizes, their truncations, single bit flips and byte
overwrites, and streams of random sequences, which hold offsets 0 to 7 and
lengths past either end. Each is decoded into a buffer of 0xA5 bytes.

Layout, little-endian: b"LZ4S", u32 count, then per case u32 dst size,
u32 src size, src, i32 return value, u64 FNV-1a of the whole dst buffer.
"""
import ctypes
import os
import random
import struct
import sys

import hdf5plugin

L4 = ctypes.CDLL(os.path.join(hdf5plugin.PLUGIN_PATH, "libh5lz4.so"))
B2 = ctypes.CDLL(os.path.join(hdf5plugin.PLUGIN_PATH, "libh5blosc2.so"))
for f in (L4.LZ4_compress_default, L4.LZ4_decompress_safe):
    f.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
B2.LZ4_compress_HC.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]

R = random.Random(20261204)


def fnv1a(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def compress(data, hc):
    room = len(data) + len(data) // 255 + 16
    out = ctypes.create_string_buffer(room)
    src = bytes(data) or b"\0"
    if hc:
        n = B2.LZ4_compress_HC(src, out, len(data), room, 9)
    else:
        n = L4.LZ4_compress_default(src, out, len(data), room)
    return out.raw[:n]


def inputs():
    words = b"the quick brown fox \0\0\0\0xyxyxy"
    for n in (0, 1, 13, 20, 64, 65, 200, 1000):
        yield bytes(n)
        yield bytes([7]) * n
        p = 1 + R.randrange(9)
        pat = bytes(R.randrange(256) for _ in range(p))
        yield (pat * (n // p + 1))[:n]
        yield bytes(i // 9 * 7 % 256 for i in range(n))
        if n < 1000:
            yield bytes(words[R.randrange(len(words))] for _ in range(n))
            yield bytes(R.randrange(256) for _ in range(n))


def crafted():
    s = bytearray()
    for _ in range(R.randrange(8)):
        lit, ml = R.randrange(20), R.randrange(20)
        s.append(min(lit, 15) << 4 | min(ml, 15))
        if lit >= 15:
            s.append(R.randrange(40))
        s += bytes(R.randrange(256) for _ in range(min(lit, 30)))
        off = R.choice((R.randrange(8), R.randrange(20), R.randrange(70), R.randrange(65536)))
        s += struct.pack("<H", off)
        if ml >= 15:
            s.append(R.randrange(300) % 256)
    last = R.randrange(20)
    s.append(min(last, 15) << 4)
    if last >= 15:
        s.append(last - 15)
    s += bytes(R.randrange(256) for _ in range(last))
    if R.randrange(3) == 0:
        del s[R.randrange(len(s)):]
    return bytes(s)


def cases():
    for data in inputs():
        n = len(data)
        for hc in (False, True):
            s = compress(data, hc)
            for cap in {n, max(n - 1, 0), n + 1, 0, 64}:
                yield s, cap
            for _ in range(6):
                yield s[:R.randrange(len(s))], n
            for i in range(10):
                m = bytearray(s)
                at = R.randrange(len(m))
                if i % 2:
                    m[at] ^= 1 << R.randrange(8)
                else:
                    m[at] = R.randrange(256)
                yield bytes(m), n + (40 if i % 5 == 0 else 0)
    for _ in range(600):
        yield crafted(), R.choice((R.randrange(64), 64 + R.randrange(64), R.randrange(600)))


def main(path):
    records = []
    for src, cap in cases():
        dst = ctypes.create_string_buffer(b"\xa5" * cap, cap)
        rc = L4.LZ4_decompress_safe(src or b"\0", dst, len(src), cap)
        records.append(struct.pack("<II", cap, len(src)) + src + struct.pack("<iQ", rc, fnv1a(dst.raw)))
    with open(path, "wb") as f:
        f.write(b"LZ4S" + struct.pack("<I", len(records)) + b"".join(records))
    ok = sum(1 for r in records if struct.unpack_from("<i", r, len(r) - 12)[0] >= 0)
    print(len(records), "cases,", ok, "decoded")


if __name__ == "__main__":
    main(sys.argv[1])
