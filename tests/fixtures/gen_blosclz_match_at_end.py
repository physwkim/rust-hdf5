#!/usr/bin/env python3
"""Generate `blosclz_match_at_end.h5`: Blosc chunks whose BloscLZ stream
ends on a match, which c-blosc's blosclz_decompress will not decode, next
to controls that end the same bytes on a one-byte literal.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_blosclz_match_at_end.py tests/fixtures/blosclz_match_at_end.h5
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins ~/micromamba/envs/h5py316/bin/python -I \
      tests/fixtures/gen_blosclz_match_at_end.py tests/fixtures/blosclz_match_at_end.h5 --check

Each chunk is written through hdf5plugin 6.0.0's Blosc filter (c-blosc
1.21.6, BloscLZ 2.5.1), then the literals ending its one stream are
re-encoded as a match `D` back, the data repeating at that distance:

  near_end  a match at D = 128, its distance byte the stream's last
  far_end   a match at D = 8300, its 16-bit distance the stream's last
  *_ctl     the same match one byte shorter, then that byte as a literal

c-blosc 1.21.6's blosclz_decompress (blosclz.c:700-736) reads no byte
of a match without another after it, returning 0, and stops before
copying a far match whose distance takes the stream's last two bytes, so
blosc_d's size check fails both *_end chunks. --check reads the file on another
libhdf5: every *_ctl reads as `ref/<n>`, every *_end fails.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np

import plugin_filters

plugin_filters.register()

MAX_DISTANCE = 8191


def repeating(n, period, seed):
    """`period` bytes, 16 random ones each said 4 times over, repeated."""
    rows = np.random.default_rng(seed).integers(0, 256, (-(-period // 64), 16), dtype=np.uint8)
    return np.resize(np.tile(rows, 4).ravel()[:period], n)


# name: (length, period); each is written as <name>_end and <name>_ctl
CASES = {"near": (4096, 128), "far": (16384, 8300)}


def tokens(stream):
    """The stream's tokens as (start, end, bytes decoded so far after it)."""
    out, ip, toks = 0, 0, []
    while ip < len(stream):
        start, ctrl = ip, stream[ip] & (31 if ip == 0 else 255)
        ip += 1
        if ctrl < 32:
            ip += ctrl + 1
            out += ctrl + 1
        else:
            length = (ctrl >> 5) - 1
            if length == 6:
                while True:
                    length += stream[ip]
                    ip += 1
                    if stream[ip - 1] != 255:
                        break
            code = stream[ip]
            ip += 1
            if code == 255 and ctrl & 31 == 31:
                ip += 2
            out += length + 3
        toks.append((start, ip, out))
    return toks


def match(length, distance):
    """A BloscLZ match `length` bytes long `distance` back."""
    back = distance - 1
    far = back >= MAX_DISTANCE
    hi = 31 if far else back >> 8
    if length < 9:
        token = bytes([((length - 2) << 5) | hi])
    else:
        rest, ext = length - 9, bytearray()
        while rest >= 255:
            ext.append(255)
            rest -= 255
        token = bytes([(7 << 5) | hi]) + bytes(ext) + bytes([rest])
    if far:
        far_ofs = distance - MAX_DISTANCE - 1
        return token + bytes([255, far_ofs >> 8, far_ofs & 255])
    return token + bytes([back & 255])


def reencode(stream, data, period, end_on_match):
    """`stream` with the bytes after its last token ending at or before
    `len(data) - 8` encoded as a match `period` back."""
    n = len(data)
    keep = max(t for t in tokens(stream) if t[2] <= n - 8 and t[2] >= period)
    tail = n - keep[2]
    if end_on_match:
        return stream[:keep[1]] + match(tail, period)
    return stream[:keep[1]] + match(tail - 1, period) + bytes([0, data[-1]])


def generate(path):
    with h5py.File(path, "w") as f:
        for case, (n, period) in CASES.items():
            data = repeating(n, period, n)
            f[f"ref/{case}"] = data
            for suffix in ("end", "ctl"):
                name = f"{case}_{suffix}"
                d = f.create_dataset(name, data=data, chunks=(n,), compression=32001,
                                     compression_opts=(2, 2, 1, n, 5, 0, 0))
                mask, chunk = d.id.read_direct_chunk((0,))
                nbytes, blocksize, cbytes = (int.from_bytes(chunk[i:i + 4], "little")
                                             for i in (4, 8, 12))
                assert chunk[2] & 0x02 == 0 and nbytes == blocksize == n, (name, chunk[:16])
                size = int.from_bytes(chunk[20:24], "little")
                assert 24 + size == cbytes == len(chunk), name
                stream = reencode(chunk[24:], data, period, suffix == "end")
                assert tokens(stream)[-1][2] == n, name
                head = bytearray(chunk[:24])
                head[12:16] = (24 + len(stream)).to_bytes(4, "little")
                head[20:24] = len(stream).to_bytes(4, "little")
                d.id.write_direct_chunk((0,), bytes(head) + stream, mask)
    check(path)


def check(path):
    with h5py.File(path, "r") as f:
        for case in CASES:
            assert (f[f"{case}_ctl"][()] == f[f"ref/{case}"][()]).all(), case
            try:
                f[f"{case}_end"][()]
            except OSError:
                pass
            else:
                raise AssertionError(f"{case}_end read")
            print(h5py.version.hdf5_version, f"{case}_ctl reads as ref, {case}_end fails")


if __name__ == "__main__":
    if sys.argv[2:] == ["--check"]:
        check(sys.argv[1])
    else:
        generate(sys.argv[1])
