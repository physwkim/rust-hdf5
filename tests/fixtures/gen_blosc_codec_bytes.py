#!/usr/bin/env python3
"""Generate `blosc_codec_bytes.h5`: datasets hdf5plugin 6.0.0's blosc
filter (c-blosc 1.21.6, BloscLZ 2.5.1, lz4 1.10.0, zstd 1.5.7) compressed.

Over a smooth walk, BloscLZ and LZ4HC run at clevels that pick every block
size compute_blocksize makes, under every shuffle, LZ4 at two (each its
own acceleration), and zstd, never split, at three; int64 past 1 MiB takes
a split block to its 1 MiB cap. Text (BloscLZ's probe under 4: 3-byte
matches), a noisy image (the probe refusing a block), a compound wider
than 16 bytes and strings wider than 255 (one unsplit stream) run at a few
clevels; noise, a chunk under 128 bytes and clevel 0 are stored
unfiltered.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_blosc_codec_bytes.py tests/fixtures/blosc_codec_bytes.h5
"""
import sys

import h5py
import hdf5plugin
import numpy as np

B = hdf5plugin.Blosc
SHUFFLES = {"none": B.NOSHUFFLE, "byte": B.SHUFFLE, "bit": B.BITSHUFFLE}
ALL = list(SHUFFLES)


def inputs():
    """(name, data, chunks, {cname: clevels}, shuffles)"""
    rng = np.random.default_rng(20261204)
    walk = np.cumsum(rng.choice([-1] + [0] * 600 + [1], 300000)) + 5000
    every = {
        "blosclz": [1, 2, 3, 4, 6, 9],
        "lz4": [1, 9],
        "lz4hc": [1, 3, 5, 9],
        "zstd": [1, 5, 9],
    }
    yield "walk", walk.astype("<i4"), (300000,), every, ALL
    top = {"blosclz": [6, 9], "lz4hc": [9], "zstd": [9]}
    yield "walk8", np.resize(walk, 140000).astype("<i8"), (140000,), top, ["byte"]
    words = [b"alpha", b"beta", b"gamma", b"delta", b"pixel", b"frame", b"x"]
    text = b" ".join(rng.choice(words, 12000))[:40000]
    few = {"blosclz": [1, 4, 9], "lz4hc": [1, 9]}
    yield "text", np.frombuffer(text, "u1"), (40000,), few, ["none"]
    img = rng.poisson(np.add.outer(np.arange(100), np.arange(120)) % 50 + 10)
    yield "img", img.astype("<u2"), (100, 120), few, ["none", "byte"]
    yield "img", img.astype("<u2"), (100, 120), {"lz4": [9]}, ["none"]
    wide = np.zeros(1500, [("a", "<f8"), ("b", "<f8"), ("c", "<f8")])
    for k, name in enumerate("abc"):
        wide[name] = np.cumsum(rng.choice([-1, 0, 0, 0, 1], 1500)) * (k + 1)
    codecs = {"blosclz": [1, 5, 9], "lz4": [5], "lz4hc": [5], "zstd": [5]}
    yield "wide", wide, (1500,), codecs, ["byte"]
    strings = np.array([w * 60 for w in rng.choice(words, 120)], "S300")
    yield "str300", strings, (120,), {"blosclz": [5], "lz4hc": [5]}, ["byte"]


def stored():
    rng = np.random.default_rng(7)
    yield "noise_blosclz_c5_byte", rng.integers(0, 256, 5000, dtype="u1"), "blosclz", 5
    yield "noise_lz4_c5_byte", rng.integers(0, 256, 5000, dtype="u1"), "lz4", 5
    yield "tiny_blosclz_c5_byte", np.arange(100, dtype="u1"), "blosclz", 5
    yield "count_lz4hc_c0_byte", np.arange(5000, dtype="<i4"), "lz4hc", 0


def main(path):
    with h5py.File(path, "w", libver="latest") as f:
        for iname, data, chunks, codecs, shuffles in inputs():
            for cname, clevels in codecs.items():
                for clevel in clevels:
                    for sname in shuffles:
                        if cname == "zstd" and sname != "byte":
                            continue
                        name = f"{iname}_{cname}_c{clevel}_{sname}"
                        comp = B(cname=cname, clevel=clevel, shuffle=SHUFFLES[sname])
                        d = f.create_dataset(name, data=data, chunks=chunks, compression=comp)
                        assert d[()].tobytes() == data.tobytes(), name
        for name, data, cname, clevel in stored():
            comp = B(cname=cname, clevel=clevel, shuffle=B.SHUFFLE)
            f.create_dataset(name, data=data, chunks=data.shape, compression=comp)


main(sys.argv[1])
