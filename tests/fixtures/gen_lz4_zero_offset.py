#!/usr/bin/env python3
"""Generate `lz4_zero_offset.h5`: chunks whose LZ4 stream holds a match at
offset 0, each next to `ref/<name>`, the values libhdf5 reads through
hdf5plugin 6.0.0's filters.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_lz4_zero_offset.py tests/fixtures/lz4_zero_offset.h5
  HDF5PLUGIN_PLUGINS=<hdf5plugin>/plugins ~/micromamba/envs/h5py316/bin/python -I \
      tests/fixtures/gen_lz4_zero_offset.py tests/fixtures/lz4_zero_offset.h5 --check

Each dataset is written through its filter, then the first offset-1 match
of its LZ4 stream that repeats a nonzero byte gets offset 0. Bitshuffle,
Blosc and Blosc2 decode with LZ4_decompress_safe, whose match copy at
offset 0 stores zeros (lz4.c LZ4_memcpy_using_offset_base and the
`offset<8` branch of LZ4_decompress_generic, lz4 1.10.0), so the values
differ from those written. --check reads the file on another libhdf5 and
compares it with ref.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np

import plugin_filters

plugin_filters.register()

N = 4096
DATA = np.concatenate([
    np.arange(64, dtype=np.uint8),
    np.full(1500, 0x5A, np.uint8),
    (np.arange(1000) // 9 * 7).astype(np.uint8),
    np.full(N - 2564, 0x33, np.uint8),
])
# name: (filter id, cd_values, bytes before the first stream's length)
DATASETS = {
    "bshuf_lz4": (32008, (0, 2), 12),
    "blosc_lz4": (32001, (2, 2, 1, N, 5, 0, 1), None),
    "blosc_lz4hc": (32001, (2, 2, 1, N, 5, 0, 2), None),
    "blosc2_lz4": (32026, (1, 0, 1, N, 5, 0, 1), None),
}


def stream_start(name, chunk):
    """Where the first block's first stream begins: after its u32 length.
    A Blosc2 filter chunk is a frame whose header, of the big-endian length
    at its byte 11, comes before its one Blosc2 chunk."""
    if name.startswith("bshuf"):
        return 16
    base, header = 0, 16
    if name.startswith("blosc2"):
        assert chunk[2:10] == b"b2frame\0", name
        base, header = int.from_bytes(chunk[11:15], "big"), 32
    chunk = chunk[base:]
    nbytes, blocksize = (int.from_bytes(chunk[i:i + 4], "little") for i in (4, 8))
    nblocks = -(-nbytes // blocksize)
    first = int.from_bytes(chunk[header:header + 4], "little")
    assert first == header + 4 * nblocks, (name, first)
    return base + first + 4


def zero_an_offset(stream):
    """Offset 0 for the first offset-1 match that repeats a nonzero byte."""
    out = bytearray()
    ip = 0
    while True:
        token = stream[ip]
        ip += 1
        lit = token >> 4
        if lit == 15:
            while True:
                lit += stream[ip]
                ip += 1
                if stream[ip - 1] != 255:
                    break
        out += stream[ip:ip + lit]
        ip += lit
        if ip == len(stream):
            raise ValueError("no offset-1 match over a nonzero byte")
        offset = int.from_bytes(stream[ip:ip + 2], "little")
        at = ip
        ip += 2
        ml = token & 15
        if ml == 15:
            while True:
                ml += stream[ip]
                ip += 1
                if stream[ip - 1] != 255:
                    break
        ml += 4
        if offset == 1 and out[-1] != 0:
            patched = bytearray(stream)
            patched[at:at + 2] = b"\0\0"
            return bytes(patched)
        for _ in range(ml):
            out.append(out[-offset])


def generate(path):
    with h5py.File(path, "w") as f:
        for name, (fid, cd, _) in DATASETS.items():
            d = f.create_dataset(name, data=DATA, chunks=(N,), compression=fid,
                                 compression_opts=cd)
            mask, chunk = d.id.read_direct_chunk((0,))
            at = stream_start(name, chunk)
            size = int.from_bytes(chunk[at - 4:at], "big" if name.startswith("bshuf") else "little")
            stream = zero_an_offset(chunk[at:at + size])
            d.id.write_direct_chunk((0,), chunk[:at] + stream + chunk[at + size:], mask)
        for name in DATASETS:
            values = f[name][()]
            assert (values != DATA).any(), name
            f[f"ref/{name}"] = values
            print(h5py.version.hdf5_version, name, int((values != DATA).sum()), "bytes zeroed")


def check(path):
    with h5py.File(path, "r") as f:
        for name in DATASETS:
            assert (f[name][()] == f[f"ref/{name}"][()]).all(), name
            print(h5py.version.hdf5_version, name, "reads as ref")


if __name__ == "__main__":
    if sys.argv[2:] == ["--check"]:
        check(sys.argv[1])
    else:
        generate(sys.argv[1])
