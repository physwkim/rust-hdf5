#!/usr/bin/env python3
"""Generate `blosc2.h5`: datasets hdf5plugin 6.0.0's Blosc2 filter (c-blosc2
2.21.2) wrote, each next to `ref/<name>`, the same values stored with gzip.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_blosc2.py tests/fixtures/blosc2.h5

Every codec with every filter on 1-D chunks (plain frames, several blocks,
a leftover block, split and unsplit streams); 2-D and 3-D chunks (B2ND
frames, blocks padded past the chunk); clevel 0 and incompressible chunks
(memcpyed), a chunk under 32 bytes, zero and constant runs, an all-zero
chunk (a special offset), element sizes 1, 2, 4, 8, 12, 16 and 300; and
the cases the filter writes as plain frames although the chunk is N-D
(Fletcher32 before it; an array type). TRUNC_PREC with its default meta fails
the compressor, so that dataset's chunks are stored unfiltered.
"""
import sys

import h5py
import hdf5plugin
import numpy as np

B2 = hdf5plugin.Blosc2
CODECS = ["blosclz", "lz4", "lz4hc", "zlib", "zstd"]
FILTERS = {"none": B2.NOFILTER, "shuf": B2.SHUFFLE, "bit": B2.BITSHUFFLE, "delta": B2.DELTA}


def smooth(n, dtype, seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.choice([-1] + [0] * 30 + [1], n)) + 1000
    return x.astype(dtype)


def add(f, name, data, chunks, compression, fletcher_first=False, dtype=None):
    shape = data.shape[:len(chunks)]
    dtype = np.dtype(dtype or data.dtype)
    if fletcher_first:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk(chunks)
        dcpl.set_fletcher32()
        dcpl.set_filter(compression.filter_id, h5py.h5z.FLAG_OPTIONAL, compression.filter_options)
        space = h5py.h5s.create_simple(shape)
        tid = h5py.h5t.py_create(dtype, logical=True)
        d = h5py.Dataset(h5py.h5d.create(f.id, name.encode(), tid, space, dcpl=dcpl))
    else:
        d = f.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks,
                             compression=compression)
    d[...] = data
    r = f.create_dataset("ref/" + name, shape=shape, dtype=dtype, chunks=chunks,
                         compression="gzip", compression_opts=9, shuffle=True)
    r[...] = data
    assert d[()].tobytes() == np.ascontiguousarray(data).tobytes(), name


def main(path):
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("ref")
        seed = 0
        for ci, cname in enumerate(CODECS):
            for fi, (fname, flt) in enumerate(FILTERS.items()):
                clevel = 1 + (ci * 4 + fi) % 9
                seed += 1
                add(f, f"d1_i4_{cname}_{fname}", smooth(18000, "<i4", seed), (9000,),
                    B2(cname=cname, clevel=clevel, filters=flt))
        for ci, cname in enumerate(CODECS):
            seed += 1
            data = smooth(100 * 60, "<f4", seed).reshape(100, 60) / 7
            add(f, f"d2_f4_{cname}", data, (50, 30),
                B2(cname=cname, clevel=5, filters=list(FILTERS.values())[ci % 4]))
        add(f, "d3_i2_pad", smooth(14 * 18 * 22, "<i2", 90).reshape(14, 18, 22), (7, 9, 11),
            B2(cname="zstd", clevel=3, filters=B2.SHUFFLE))
        add(f, "d2_u1_bit", smooth(64 * 64, "u1", 91).reshape(64, 64), (32, 64),
            B2(cname="lz4", clevel=9, filters=B2.BITSHUFFLE))
        add(f, "d2_zero_chunk", np.zeros((40, 40), "<f8"), (20, 40), B2())
        add(f, "d2_fletcher", smooth(40 * 40, "<i4", 92).reshape(40, 40), (20, 20),
            B2(cname="lz4", filters=B2.SHUFFLE), fletcher_first=True)
        arr = np.dtype(("<u2", (3,)))
        add(f, "d2_array_type", smooth(20 * 10 * 3, "<u2", 93).reshape(20, 10, 3), (10, 5),
            B2(cname="zlib", filters=B2.SHUFFLE), dtype=arr)
        add(f, "d1_u2_split_leftover", smooth(36000, "<u2", 94), (36000,),
            B2(cname="blosclz", clevel=1, filters=B2.SHUFFLE))
        add(f, "d1_u1_split_leftover", smooth(70000, "u1", 95), (70000,),
            B2(cname="lz4", clevel=2, filters=B2.SHUFFLE))
        add(f, "d1_clevel0", smooth(5000, "<i4", 96), (2500,), B2(clevel=0))
        rng = np.random.default_rng(97)
        add(f, "d1_random", rng.integers(0, 256, 6000, dtype="u1"), (3000,),
            B2(cname="lz4", filters=B2.NOFILTER))
        add(f, "d1_tiny", np.arange(20, dtype="u1"), (20,), B2())
        add(f, "d1_zero_runs", np.zeros(8000, "<i8"), (8000,), B2(filters=B2.NOFILTER))
        runs = np.full(9000, 0x0303, "<u2")
        runs[4500:] = 0x0700
        add(f, "d1_const_runs", runs, (9000,), B2(cname="zstd", filters=B2.SHUFFLE))
        c16 = smooth(6000, "<f8", 98).view("<c16")
        add(f, "d1_c16_delta", c16, (3000,), B2(cname="zlib", clevel=7, filters=B2.DELTA))
        t12 = np.dtype([("a", "<f4"), ("b", "<f4"), ("c", "<f4")])
        add(f, "d1_t12_delta", smooth(9000, "<f4", 99).view(t12), (3000,),
            B2(cname="blosclz", clevel=9, filters=B2.DELTA))
        add(f, "d1_u2_delta", smooth(20000, "<u2", 100), (20000,),
            B2(cname="lz4", clevel=1, filters=B2.DELTA))
        s300 = np.array([(b"row %d " % i) * 30 for i in range(60)], dtype="S300")
        add(f, "d1_s300", s300, (30,), B2(cname="zstd", clevel=5, filters=B2.SHUFFLE))
        add(f, "d1_f4_trunc", smooth(4000, "<f4", 101) / 3, (2000,),
            B2(filters=B2.TRUNC_PREC))


if __name__ == "__main__":
    main(sys.argv[1])
