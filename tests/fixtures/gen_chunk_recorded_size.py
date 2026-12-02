#!/usr/bin/env python3
"""Generate the fixtures of `tests/chunk_recorded_size.rs`: chunks whose index
records a stored size libhdf5 reads as is.

  chunk_size_zero.h5     : int32[64] in chunks of 16, 1..=64, gzip, under a
                           fixed array ("fa"), an extensible array ("ea") and a
                           v2 B-tree ("bt2", 8x8 in 4x4 chunks); each first
                           chunk's index entry then records 0 stored bytes.
                           "single_short" is an unfiltered int32[5] of max 10
                           in one chunk of 10, left as written.
  chunk_size_zero_v1.h5  : the same 1-D data under a v1 B-tree, "filtered"
                           (gzip) and "unfiltered", first chunk recorded at 0.
  single_unflagged.h5    : a gzip single chunk int32[10] whose layout message
                           has its "single index with filter" flag cleared, so
                           the index records no size and the chunk is read at
                           the chunk's own size, which runs past the file.

Regenerate with:  python3 gen_chunk_recorded_size.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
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


def patch(b, at, new, sig):
    """Overwrite b[at:] with `new`, then reseal the checksummed block with
    signature `sig` that holds it (None for an unchecksummed v1 node)."""
    if sig is None:
        b[at:at + len(new)] = new
        return
    start = bytes(b).rfind(sig, 0, at)
    end = next(e for e in range(at + len(new), start + 65536)
               if struct.unpack("<I", bytes(b[e:e + 4]))[0] == lookup3(bytes(b[start:e])))
    b[at:at + len(new)] = new
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[start:end])))


def first_chunk(name, ds):
    with h5py.File(name, "r") as f:
        return f[ds].id.get_chunk_info(0)


def zero_filtered_size(b, chunk, sig):
    """The filtered entry naming `chunk` in the `sig` block just before it:
    address, then its size in the fewest bytes that hold it, then a zero
    mask."""
    addr = struct.pack("<Q", chunk.byte_offset)
    hits = [i for i in range(len(b) - 8) if b[i:i + 8] == addr
            and 0 <= i - bytes(b).rfind(sig, 0, i) < 512]
    assert len(hits) == 1, hits
    at = hits[0] + 8
    width = next(w for w in range(1, 9)
                 if int.from_bytes(b[at:at + w], "little") == chunk.size
                 and b[at + w:at + w + 4] == bytes(4))
    patch(b, at, bytes(width), sig)


DATA = np.arange(1, 65, dtype="i4")

with h5py.File("chunk_size_zero.h5", "w", libver="latest") as f:
    f.create_dataset("fa", data=DATA, chunks=(16,), compression="gzip")
    f.create_dataset("ea", data=DATA, maxshape=(None,), chunks=(16,), compression="gzip")
    f.create_dataset("bt2", data=DATA.reshape(8, 8), maxshape=(None, None), chunks=(4, 4),
                     compression="gzip")
    d = f.create_dataset("single_short", shape=(5,), maxshape=(10,), chunks=(10,), dtype="i4")
    d[...] = DATA[:5]
b = bytearray(open("chunk_size_zero.h5", "rb").read())
zero_filtered_size(b, first_chunk("chunk_size_zero.h5", "fa"), b"FADB")
zero_filtered_size(b, first_chunk("chunk_size_zero.h5", "ea"), b"EAIB")
zero_filtered_size(b, first_chunk("chunk_size_zero.h5", "bt2"), b"BTLF")
open("chunk_size_zero.h5", "wb").write(b)

with h5py.File("chunk_size_zero_v1.h5", "w", libver="earliest") as f:
    f.create_dataset("filtered", data=DATA, chunks=(16,), compression="gzip")
    f.create_dataset("unfiltered", data=DATA, chunks=(16,))
b = bytearray(open("chunk_size_zero_v1.h5", "rb").read())
for ds in ["filtered", "unfiltered"]:
    chunk = first_chunk("chunk_size_zero_v1.h5", ds)
    # A v1 B-tree key of a 1-D chunk: size(4), mask(4), two offsets(8 each),
    # then the child address.
    addr = struct.pack("<Q", chunk.byte_offset)
    hits = [i for i in range(len(b) - 8) if b[i:i + 8] == addr and i != chunk.byte_offset]
    assert len(hits) == 1, hits
    at = hits[0] - 24
    assert int.from_bytes(b[at:at + 4], "little") == chunk.size
    patch(b, at, bytes(4), None)
open("chunk_size_zero_v1.h5", "wb").write(b)

with h5py.File("single_unflagged.h5", "w", libver="latest") as f:
    f.create_dataset("d", data=DATA[:10], chunks=(10,), compression="gzip")
chunk = first_chunk("single_unflagged.h5", "d")
assert chunk.byte_offset + chunk.size == os.path.getsize("single_unflagged.h5")
b = bytearray(open("single_unflagged.h5", "rb").read())
# Layout v4, chunked, flags 0x02, rank 2, 1-byte dims (10, 4), single index,
# then the size, the mask and the address: clear the flag and move the
# address up to where the size was.
fields = struct.pack("<QIQ", chunk.size, 0, chunk.byte_offset)
at = bytes(b).index(b"\x04\x02\x02\x02\x01\x0a\x04\x01" + fields)
patch(b, at, b"\x04\x02\x00\x02\x01\x0a\x04\x01" + struct.pack("<Q", chunk.byte_offset)
      + bytes(12), b"OHDR")
open("single_unflagged.h5", "wb").write(b)

for name, ds in [("chunk_size_zero.h5", "fa"), ("chunk_size_zero.h5", "ea"),
                 ("chunk_size_zero.h5", "bt2"), ("chunk_size_zero_v1.h5", "filtered"),
                 ("single_unflagged.h5", "d")]:
    with h5py.File(name, "r") as f:
        try:
            f[ds][...]
        except OSError:
            continue
        raise SystemExit(f"{name}/{ds} read")
with h5py.File("chunk_size_zero.h5", "r") as f:
    assert f["single_short"][...].tolist() == DATA[:5].tolist()
    assert len(f["single_short"].id.read_direct_chunk((0,))[1]) == 40
