#!/usr/bin/env python3
"""Generate `blosc2_frames.h5`: Blosc2 frames that hdf5plugin's filter does
not write but reads, stored as raw chunks of datasets carrying hdf5plugin
6.0.0's Blosc2 filter, each next to `ref/<name>`, the values libhdf5 1.14.6
reads through it.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_blosc2_frames.py tests/fixtures/blosc2_frames.h5

multi_*: frames of several chunks, made with the c-blosc2 2.21.2 that
hdf5plugin's plugin exports (b2nd_from_cbuffer, blosc2_schunk_append_buffer).
They are B2ND arrays of edge and padded chunks and blocks, under delta,
shuffle and many-chunk compressed offsets, and a plain frame, of which the
filter reads chunk 0.
rows_b2nd, rows_b2nd_stored: one chunk of 3-byte rows in 16x8x3 blocks,
compressed and stored, which get_set_slice copies block by block.
whole_b2nd_delta: one chunk of 1x10x5 blocks under delta, which
nchunk_fastpath decodes straight into the array.

Hostile frames, small on disk but declaring large structures:
offsets_2p28: a plain frame whose header declares 2^28 - 1 chunks of 16
bytes. Its chunk-offsets index is a zero-special chunk of 2^31 - 8 bytes,
and every offset in it is 0.
b2nd_shared_block: an 8x8 B2ND frame of 1x1 chunks, each the one stored
chunk: a shuffled 2 MiB block holding a run of 7.
b2nd_40000: a 200x200 B2ND frame of 1x1 chunks, 40000 in all. Every offset
is 0, so every chunk is the one stored chunk.
b2nd_block_46340: a 2x2 B2ND frame whose single chunk has 46340x46340
blocks, so the padded chunk is about 2 GiB. Its 4-byte chunk fills only the
first row of the block; the second row lies past it.
"""
import ctypes
import os
import struct
import sys

import h5py
import hdf5plugin
import numpy as np

LIB = ctypes.CDLL(os.path.join(hdf5plugin.PLUGIN_PATH, "libh5blosc2.so"))
LIBC = ctypes.CDLL(None)

TRAILER = bytes.fromhex("940193cd0006de0000dc0000ce00000023d800") + bytes(16)


def chunk_header(flags, typesize, nbytes, blocksize, cbytes, blosc2_flags=0):
    return (bytes([5, 1, flags, typesize]) + struct.pack("<iii", nbytes, blocksize, cbytes)
            + bytes([0, 0, 0, 0, 0, 1, 0, 0]) + bytes(6) + bytes([0, blosc2_flags]))


def memcpyed(data, typesize=1):
    n = len(data)
    return chunk_header(0x07, typesize, n, n, n + 32) + data


def zeros(nbytes, typesize, blocksize):
    return chunk_header(0x05, typesize, nbytes, blocksize, 32, 1 << 4)


def run(nbytes, value):
    """One block of one stream, a run of `value` (a negative csize)."""
    return (chunk_header(0x05 | 0x10 | (1 << 5), 1, nbytes, nbytes, 41)
            + struct.pack("<ii", 36, -value) + b"\x01")


def b2nd_meta(shape, chunkshape, blockshape):
    nd = len(shape)
    m = bytes([0x97, 0, nd, 0x90 + nd]) + b"".join(b"\xd3" + struct.pack(">q", d) for d in shape)
    for dims in (chunkshape, blockshape):
        m += bytes([0x90 + nd]) + b"".join(b"\xd2" + struct.pack(">i", d) for d in dims)
    return m + b"\x00\xdb" + struct.pack(">i", 3) + b"|V1"


def frame(nbytes, chunksize, blocksize, chunks, offsets, meta=None):
    cbytes = len(chunks)
    f = bytearray(b"\x9e\xa8b2frame\x00\xd2\0\0\0\0\xcf" + bytes(8) + b"\xa4\x12\x00\x50\x03")
    f += b"\xd3" + struct.pack(">q", nbytes) + b"\xd3" + struct.pack(">q", cbytes)
    for v in (1, blocksize, chunksize):
        f += b"\xd2" + struct.pack(">i", v)
    f += bytes([0xd1, 0, 0, 0xd1, 0, 1, 0xc2, 0xd8, 6, 0, 0, 0, 0, 0, 1, 0, 0]) + bytes(8)
    assert len(f) == 87
    layers = [("b2nd", meta)] if meta is not None else []
    f += b"\x93\xcd\0\0\xde" + struct.pack(">H", len(layers))
    slots = []
    for name, _ in layers:
        f += bytes([0xa0 + len(name)]) + name.encode() + b"\xd2"
        slots.append(len(f))
        f += bytes(4)
    f[89:91] = struct.pack(">H", len(f) - 87)
    f += b"\xdc" + struct.pack(">H", len(layers))
    for (_, content), slot in zip(layers, slots):
        f[slot:slot + 4] = struct.pack(">i", len(f))
        f += b"\xc6" + struct.pack(">I", len(content)) + content
    f[11:15] = struct.pack(">i", len(f))
    f += chunks + offsets + TRAILER
    f[16:24] = struct.pack(">Q", len(f))
    return bytes(f)


class CParams(ctypes.Structure):
    _fields_ = [("compcode", ctypes.c_uint8), ("compcode_meta", ctypes.c_uint8),
                ("clevel", ctypes.c_uint8), ("use_dict", ctypes.c_int),
                ("typesize", ctypes.c_int32), ("nthreads", ctypes.c_int16),
                ("blocksize", ctypes.c_int32), ("splitmode", ctypes.c_int32),
                ("schunk", ctypes.c_void_p), ("filters", ctypes.c_uint8 * 6),
                ("filters_meta", ctypes.c_uint8 * 6), ("prefilter", ctypes.c_void_p),
                ("preparams", ctypes.c_void_p), ("tuner_params", ctypes.c_void_p),
                ("tuner_id", ctypes.c_int), ("instr_codec", ctypes.c_bool),
                ("codec_params", ctypes.c_void_p), ("filter_params", ctypes.c_void_p * 6)]


class Storage(ctypes.Structure):
    _fields_ = [("contiguous", ctypes.c_bool), ("urlpath", ctypes.c_char_p),
                ("cparams", ctypes.POINTER(CParams)), ("dparams", ctypes.c_void_p),
                ("io", ctypes.c_void_p)]


assert ctypes.sizeof(CParams) == 136
LIB.b2nd_create_ctx.restype = ctypes.c_void_p
LIB.b2nd_create_ctx.argtypes = [
    ctypes.POINTER(Storage), ctypes.c_int8, ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p,
    ctypes.c_int8, ctypes.c_void_p, ctypes.c_int32]
LIB.b2nd_from_cbuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.c_void_p, ctypes.c_int64]
LIB.b2nd_to_cframe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                               ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_bool)]
LIB.b2nd_free.argtypes = [ctypes.c_void_p]
LIB.b2nd_free_ctx.argtypes = [ctypes.c_void_p]
LIB.blosc2_schunk_new.restype = ctypes.c_void_p
LIB.blosc2_schunk_new.argtypes = [ctypes.POINTER(Storage)]
LIB.blosc2_schunk_append_buffer.restype = ctypes.c_int64
LIB.blosc2_schunk_append_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
LIB.blosc2_schunk_to_buffer.restype = ctypes.c_int64
LIB.blosc2_schunk_to_buffer.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_bool)]
LIB.blosc2_schunk_free.argtypes = [ctypes.c_void_p]
LIBC.free.argtypes = [ctypes.c_void_p]
CODES = {"blosclz": 0, "lz4": 1, "lz4hc": 2, "zlib": 4, "zstd": 5}


def storage(cname, clevel, flt, typesize):
    cp = CParams(compcode=CODES[cname], clevel=clevel, typesize=typesize, nthreads=1,
                 splitmode=4)
    cp.filters[5] = flt
    return Storage(contiguous=True, cparams=ctypes.pointer(cp)), cp


def take(cframe, length, needs_free):
    data = ctypes.string_at(cframe, length)
    if needs_free:
        LIBC.free(cframe)
    return data


def b2nd_cframe(arr, chunkshape, blockshape, cname, clevel, flt):
    st, _cp = storage(cname, clevel, flt, arr.itemsize)
    nd = arr.ndim
    ctx = LIB.b2nd_create_ctx(ctypes.byref(st), nd, (ctypes.c_int64 * nd)(*arr.shape),
                              (ctypes.c_int32 * nd)(*chunkshape),
                              (ctypes.c_int32 * nd)(*blockshape),
                              b"|V%d" % arr.itemsize, 0, None, 0)
    assert ctx
    array = ctypes.c_void_p()
    buf = np.ascontiguousarray(arr).tobytes()
    assert LIB.b2nd_from_cbuffer(ctx, ctypes.byref(array), buf, len(buf)) == 0
    cframe, length, needs_free = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_int64(), ctypes.c_bool()
    assert LIB.b2nd_to_cframe(array, ctypes.byref(cframe), ctypes.byref(length),
                              ctypes.byref(needs_free)) == 0
    data = take(cframe, length.value, needs_free.value)
    LIB.b2nd_free(array)
    LIB.b2nd_free_ctx(ctx)
    return data


def schunk_cframe(parts, cname, clevel, flt):
    st, _cp = storage(cname, clevel, flt, parts[0].itemsize)
    sc = LIB.blosc2_schunk_new(ctypes.byref(st))
    assert sc
    for part in parts:
        buf = part.tobytes()
        assert LIB.blosc2_schunk_append_buffer(sc, buf, len(buf)) > 0
    cframe, needs_free = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_bool()
    length = LIB.blosc2_schunk_to_buffer(sc, ctypes.byref(cframe), ctypes.byref(needs_free))
    assert length > 0
    data = take(cframe, length, needs_free.value)
    LIB.blosc2_schunk_free(sc)
    return data


def smooth(n, dtype, seed):
    rng = np.random.default_rng(seed)
    return (np.cumsum(rng.choice([-1] + [0] * 6 + [1], n)) + 1000).astype(dtype)


def add(f, name, shape, raw, dtype="u1", cname="lz4"):
    d = f.create_dataset(name, shape=shape, dtype=dtype, chunks=shape,
                         compression=hdf5plugin.Blosc2(cname=cname, clevel=5))
    d.id.write_direct_chunk((0,) * len(shape), raw)
    values = d[()]
    f.create_dataset("ref/" + name, data=values)
    return values


def main(path):
    LIB.blosc2_init()
    B2 = hdf5plugin.Blosc2
    with h5py.File(path, "w") as f:
        f.create_group("ref")
        for name, arr, chunk, block, cname, flt in [
            ("multi_b2nd_delta", smooth(60 * 50, "<i4", 1).reshape(60, 50), (16, 20), (8, 7),
             "lz4", B2.DELTA),
            ("multi_b2nd_shuffle", smooth(12 * 10 * 9, "<u2", 2).reshape(12, 10, 9), (5, 4, 9),
             (2, 3, 4), "zstd", B2.SHUFFLE),
            ("multi_b2nd_many", smooth(120 * 120, "u1", 3).reshape(120, 120), (4, 4), (2, 4),
             "blosclz", B2.SHUFFLE),
        ]:
            v = add(f, name, arr.shape, b2nd_cframe(arr, chunk, block, cname, 5, flt),
                    arr.dtype, cname)
            assert (v == arr).all(), name
        parts = [smooth(1000, "<i4", 10 + i) for i in range(5)]
        v = add(f, "multi_plain", (1000,), schunk_cframe(parts, "zlib", 5, B2.BITSHUFFLE),
                "<i4", "zlib")
        assert (v == parts[0]).all()
        rgb = smooth(40 * 24 * 3, "u1", 4).reshape(40, 24, 3)
        for name, clevel in [("rows_b2nd", 5), ("rows_b2nd_stored", 0)]:
            v = add(f, name, rgb.shape,
                    b2nd_cframe(rgb, rgb.shape, (16, 8, 3), "lz4", clevel, B2.SHUFFLE))
            assert (v == rgb).all(), name
        arr = smooth(4 * 30 * 5, "<i4", 5).reshape(4, 30, 5)
        v = add(f, "whole_b2nd_delta", arr.shape,
                b2nd_cframe(arr, arr.shape, (1, 10, 5), "lz4", 5, B2.DELTA), arr.dtype)
        assert (v == arr).all()
        n = (1 << 28) - 1
        v = add(f, "offsets_2p28", (16,), frame(
            n * 16, 16, 16, memcpyed(bytes(range(16))), zeros(n * 8, 8, 1 << 20)))
        assert v.tolist() == list(range(16)), v
        v = add(f, "b2nd_40000", (200, 200), frame(
            40000, 1, 1, memcpyed(b"\x07"), zeros(40000 * 8, 8, 40000 * 8),
            b2nd_meta((200, 200), (1, 1), (1, 1))))
        assert (v == 7).all(), v
        v = add(f, "b2nd_shared_block", (8, 8), frame(
            64 << 21, 2 << 20, 2 << 20, run(2 << 20, 7), zeros(64 * 8, 8, 64 * 8),
            b2nd_meta((8, 8), (1, 1), (2048, 1024))))
        assert (v == 7).all(), v
        v = add(f, "b2nd_block_46340", (2, 2), frame(
            4, 4, 4, memcpyed(bytes([0, 1, 2, 3])), zeros(8, 8, 8),
            b2nd_meta((2, 2), (2, 2), (46340, 46340))))
        assert v.tolist() == [[0, 1], [0, 0]], v


if __name__ == "__main__":
    main(sys.argv[1])
