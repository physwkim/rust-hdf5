#!/usr/bin/env python3
"""Generate `blosc2_codec_bytes.h5`: datasets hdf5plugin 6.0.0's Blosc2
filter (c-blosc2 2.21.2, lz4 1.10.0) compressed with BloscLZ, LZ4 and
LZ4HC. The clevels make BloscLZ probe a different share of each block (1,
2, 4, 7) or hash twice (9), and pick LZ4HC's LZ4MID (1), hash chains (4)
and pattern analysis (9); LZ4, whose acceleration Blosc2 fixes at 1, runs
at one. Every filter runs over text, a smooth walk, a 2-D image (B2ND edge
chunks) and runs; unfiltered, noise (stored), noise repeated past
BloscLZ's near distance, and runs past 64 KiB, where LZ4HC's chain table
wraps.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_blosc2_codec_bytes.py tests/fixtures/blosc2_codec_bytes.h5
"""
import sys

import h5py
import hdf5plugin
import numpy as np

B2 = hdf5plugin.Blosc2
CODECS = {"blosclz": [1, 2, 4, 7, 9], "lz4": [5], "lz4hc": [1, 4, 9]}
FILTERS = {"none": B2.NOFILTER, "shuf": B2.SHUFFLE, "bit": B2.BITSHUFFLE, "delta": B2.DELTA}


def inputs():
    rng = np.random.default_rng(20261203)
    words = [b"alpha", b"beta", b"gamma", b"delta", b"pixel", b"frame", b"x"]
    text = b" ".join(rng.choice(words, 3000))[:12288]
    yield "text", np.frombuffer(text, "u1"), (12288,), FILTERS
    smooth = np.cumsum(rng.choice([-1] + [0] * 30 + [1], 3072)) + 1000
    yield "smooth", smooth.astype("<i4"), (3072,), FILTERS
    img = rng.poisson(np.add.outer(np.arange(64), np.arange(56)) % 50 + 10).astype("<u2")
    yield "img", img, (48, 40), FILTERS
    runs = np.repeat(rng.integers(0, 4, 100), rng.integers(1, 300, 100))
    yield "runs", np.resize(runs, 4096).astype("<u2"), (4096,), FILTERS
    unfiltered = {"none": B2.NOFILTER}
    yield "noise", rng.integers(0, 256, 1500, dtype="u1"), (1500,), unfiltered
    far = rng.integers(0, 256, 9000, dtype="u1")
    yield "far", np.concatenate([far, far[:3000]]), (12000,), unfiltered
    long = np.repeat(rng.integers(0, 4, 1500), rng.integers(1, 200, 1500))
    yield "long", np.resize(long, 150000).astype("<u2"), (150000,), unfiltered


def main(path):
    with h5py.File(path, "w", libver="latest") as f:
        for iname, data, chunks, filters in inputs():
            for cname, clevels in CODECS.items():
                for clevel in clevels:
                    for fname, flt in filters.items():
                        name = f"{iname}_{cname}_c{clevel}_{fname}"
                        comp = B2(cname=cname, clevel=clevel, filters=flt)
                        d = f.create_dataset(name, data=data, chunks=chunks, compression=comp)
                        assert d[()].tobytes() == data.tobytes(), name


main(sys.argv[1])
